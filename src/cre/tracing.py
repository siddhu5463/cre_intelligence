"""Tracing: every graph node, tool call and LLM call becomes a span.

Spans always go to a local list stored with the job (so the API and review UI can show them).
When LANGFUSE_PUBLIC_KEY/SECRET_KEY are set they are also sent to Langfuse.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from functools import lru_cache
from typing import Any

from cre.config import get_settings


@lru_cache(maxsize=1)
def _langfuse() -> Any | None:
    if not get_settings().langfuse_enabled:
        return None
    try:
        from langfuse import get_client

        return get_client()
    except Exception:  # pragma: no cover - optional dependency
        return None


def _summ(value: Any, limit: int = 400) -> Any:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


class Tracer:
    def __init__(self, job_id: str | None = None):
        self.job_id = job_id
        self.spans: list[dict[str, Any]] = []
        self.trace_url: str | None = None

    @contextmanager
    def span(self, name: str, kind: str = "span", input: Any = None, **meta: Any) -> Iterator[dict[str, Any]]:
        rec: dict[str, Any] = {"name": name, "kind": kind, "input": _summ(input), "meta": meta}
        start = time.perf_counter()
        lf = _langfuse()
        cm = (
            lf.start_as_current_observation(
                name=name,
                as_type=kind
                if kind in {"span", "tool", "generation", "agent", "chain", "retriever", "evaluator"}
                else "span",
                input=input,
                metadata={"job_id": self.job_id, **meta},
            )
            if lf
            else None
        )
        obs = cm.__enter__() if cm else None
        try:
            yield rec
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = "error"
            rec["error"] = str(exc)
            raise
        finally:
            rec["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
            rec["output"] = _summ(rec.get("output"))
            self.spans.append(rec)
            if obs is not None and lf is not None and cm is not None:
                try:
                    obs.update(
                        output=rec.get("output"),
                        metadata={"status": rec["status"]},
                        cost_details={"total": rec["cost_usd"]} if rec.get("cost_usd") else None,
                    )
                    if self.trace_url is None:
                        self.trace_url = lf.get_trace_url()
                except Exception:  # pragma: no cover
                    pass
                cm.__exit__(None, None, None)

    def score(self, name: str, value: float) -> None:
        lf = _langfuse()
        if lf:  # pragma: no cover
            with suppress(Exception):
                lf.score_current_trace(name=name, value=value)


def flush() -> None:
    lf = _langfuse()
    if lf:  # pragma: no cover
        lf.flush()
