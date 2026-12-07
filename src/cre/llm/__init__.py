"""Small LLM wrapper: Claude via the Anthropic API or Amazon Bedrock, with cost tracking.

The 'heuristic' provider means no LLM at all: agents fall back to deterministic,
offline implementations so the whole system runs and is testable without keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, TypeVar

from pydantic import BaseModel

from cre.config import get_settings

T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (input, output), first-party API list prices.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    by_model: dict[str, float] = field(default_factory=dict)

    def add(self, model: str, input_tokens: int, output_tokens: int) -> float:
        pin, pout = PRICES.get(model, (0.0, 0.0))
        cost = input_tokens / 1e6 * pin + output_tokens / 1e6 * pout
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += cost
        self.calls += 1
        self.by_model[model] = self.by_model.get(model, 0.0) + cost
        return cost


class LLMRefusal(RuntimeError):
    pass


def provider() -> str:
    return os.getenv("CRE_LLM_PROVIDER", get_settings().llm_provider)


def is_offline() -> bool:
    return provider() == "heuristic"


@lru_cache(maxsize=2)
def get_client(name: str | None = None) -> Any:
    name = name or provider()
    import anthropic

    if name == "anthropic":
        return anthropic.Anthropic()
    if name == "bedrock":
        return anthropic.AnthropicBedrockMantle(aws_region=get_settings().aws_region)
    raise ValueError(f"provider '{name}' has no LLM client")


def model_id(model: str) -> str:
    return f"anthropic.{model}" if provider() == "bedrock" else model


def _fallback_kwargs() -> dict[str, Any]:
    # Server-side refusal fallback exists on the first-party API only.
    if provider() == "anthropic":
        return {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    return {}


def parse_structured(
    *,
    model: str,
    system: str,
    user: str | list[dict[str, Any]],
    output: type[T],
    usage: Usage,
    max_tokens: int = 16000,
    effort: str = "low",
) -> T:
    """One structured-output call; returns a validated pydantic instance."""
    client = get_client()
    content = user if isinstance(user, list) else [{"type": "text", "text": user}]
    resp = client.beta.messages.parse(
        model=model_id(model),
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=output,
        output_config={"effort": effort},
        **_fallback_kwargs(),
    )
    usage.add(model, resp.usage.input_tokens, resp.usage.output_tokens)
    if resp.stop_reason == "refusal":
        raise LLMRefusal(str(getattr(resp, "stop_details", None)))
    if resp.parsed_output is None:
        raise ValueError(f"no structured output (stop_reason={resp.stop_reason})")
    return resp.parsed_output


def tool_turn(
    *,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    usage: Usage,
    max_tokens: int = 8000,
    effort: str = "low",
) -> Any:
    """One turn of a manual tool-use loop (the caller runs tools and enforces caps)."""
    client = get_client()
    resp = client.beta.messages.create(
        model=model_id(model),
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        tools=tools,
        tool_choice={"type": "auto"},
        output_config={"effort": effort},
        **_fallback_kwargs(),
    )
    usage.add(model, resp.usage.input_tokens, resp.usage.output_tokens)
    if resp.stop_reason == "refusal":
        raise LLMRefusal(str(getattr(resp, "stop_details", None)))
    return resp
