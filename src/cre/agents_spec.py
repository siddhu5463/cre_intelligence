"""Agents defined as code: agents/*.yaml specs plus versioned prompts with labels."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from cre.config import get_settings


class Budgets(BaseModel):
    max_steps: int = 8
    max_tool_calls: int = 20
    max_cost_usd: float = 0.10
    max_tokens: int = 200_000


class AgentSpec(BaseModel):
    name: str
    version: str
    description: str = ""
    pattern: str
    model: str
    model_candidates: list[str] = Field(default_factory=list)
    prompt: str = Field(description="prompt name in prompts/registry.yaml")
    prompt_label: str = "production"
    effort: str = "low"
    tools: list[str] = Field(default_factory=list)
    budgets: Budgets = Field(default_factory=Budgets)
    thresholds: dict[str, float] = Field(default_factory=dict)
    escalation: list[str] = Field(default_factory=list)


@lru_cache
def load_agent(name: str) -> AgentSpec:
    path = get_settings().agents_dir / f"{name}.yaml"
    return AgentSpec.model_validate(yaml.safe_load(path.read_text()))


def registry_path() -> Path:
    return get_settings().prompts_dir / "registry.yaml"


def load_registry() -> dict:
    return yaml.safe_load(registry_path().read_text())


def prompt_version(prompt: str, label: str = "production") -> str:
    import os

    override = os.getenv(f"CRE_PROMPT_VERSION_{prompt.upper()}")
    return override or load_registry()["prompts"][prompt]["labels"][label]


def load_prompt(prompt: str, label: str = "production") -> tuple[str, str]:
    """Return (version, text). Langfuse prompt management can replace this file registry."""
    version = prompt_version(prompt, label)
    text = (get_settings().prompts_dir / prompt / f"{version}.md").read_text()
    return version, text
