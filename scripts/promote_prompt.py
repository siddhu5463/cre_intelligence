"""Move prompt labels: promote staging -> production, or roll production back to previous.

  python scripts/promote_prompt.py promote lease_extractor
  python scripts/promote_prompt.py rollback lease_extractor
  python scripts/promote_prompt.py set lease_extractor staging v4

Edits prompts/registry.yaml (the source of truth in git). When LANGFUSE_* is set it also moves
the same labels in Langfuse prompt management.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

REGISTRY = Path(__file__).resolve().parents[1] / "prompts" / "registry.yaml"


def sync_langfuse(prompt: str, version: str, label: str) -> None:  # pragma: no cover - optional
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return
    from langfuse import get_client

    lf = get_client()
    text = (REGISTRY.parent / prompt / f"{version}.md").read_text()
    lf.create_prompt(name=prompt, prompt=text, labels=[label], tags=[version])
    print(f"langfuse: {prompt} {version} -> {label}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["promote", "rollback", "set"])
    ap.add_argument("prompt")
    ap.add_argument("label", nargs="?")
    ap.add_argument("version", nargs="?")
    args = ap.parse_args()
    reg = yaml.safe_load(REGISTRY.read_text())
    labels = reg["prompts"][args.prompt]["labels"]
    if args.action == "promote":
        if labels["staging"] != labels["production"]:
            labels["previous"] = labels["production"]
        labels["production"] = labels["staging"]
    elif args.action == "rollback":
        labels["production"], labels["previous"] = labels["previous"], labels["production"]
    else:
        if not (args.label and args.version):
            ap.error("set needs <label> <version>")
        if not (REGISTRY.parent / args.prompt / f"{args.version}.md").exists():
            ap.error(f"prompts/{args.prompt}/{args.version}.md does not exist")
        labels[args.label] = args.version
    REGISTRY.write_text(yaml.safe_dump(reg, sort_keys=False))
    sync_langfuse(args.prompt, labels["production"], "production")
    print(f"{args.prompt}: {labels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
