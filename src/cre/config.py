"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./cre.db"))
    llm_provider: str = field(default_factory=lambda: os.getenv("CRE_LLM_PROVIDER", "heuristic"))
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    inline_worker: bool = field(default_factory=lambda: _env_bool("CRE_INLINE_WORKER"))
    upload_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CRE_UPLOAD_DIR", ROOT / "data" / "uploads"))
    )
    agents_dir: Path = field(default_factory=lambda: Path(os.getenv("CRE_AGENTS_DIR", ROOT / "agents")))
    prompts_dir: Path = field(default_factory=lambda: Path(os.getenv("CRE_PROMPTS_DIR", ROOT / "prompts")))
    sample_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CRE_SAMPLE_DIR", ROOT / "data" / "sample"))
    )
    checkpoint_path: str = field(default_factory=lambda: os.getenv("CRE_CHECKPOINT_PATH", "checkpoints.db"))
    langfuse_enabled: bool = field(
        default_factory=lambda: bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
    )
    bootstrap_admin_key: str | None = field(default_factory=lambda: os.getenv("CRE_BOOTSTRAP_ADMIN_KEY"))
    max_job_attempts: int = 3

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    get_settings.cache_clear()
