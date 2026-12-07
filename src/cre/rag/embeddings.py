"""Embeddings. Offline default: feature-hashed bag of words + character trigrams (no download).
Set CRE_EMBEDDINGS=bge-small to use BAAI/bge-small-en-v1.5 via sentence-transformers."""

from __future__ import annotations

import hashlib
import math
import os
import re
from functools import lru_cache

DIM = 512
TOKEN_RE = re.compile(r"[a-z0-9$.]+")


def _h(token: str) -> tuple[int, float]:
    d = hashlib.md5(token.encode()).digest()
    return int.from_bytes(d[:4], "little") % DIM, 1.0 if d[4] & 1 else -1.0


def hashing_embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    tokens = TOKEN_RE.findall(text.lower())
    feats = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
    for tok in tokens:
        padded = f"#{tok}#"
        feats += [padded[i : i + 3] for i in range(len(padded) - 2)]
    for f in feats:
        idx, sign = _h(f)
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@lru_cache(maxsize=1)
def _st_model():  # pragma: no cover - optional heavy dependency
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-small-en-v1.5")


def embed(texts: list[str]) -> list[list[float]]:
    if os.getenv("CRE_EMBEDDINGS") == "bge-small":  # pragma: no cover
        return [list(map(float, v)) for v in _st_model().encode(texts, normalize_embeddings=True)]
    return [hashing_embed(t) for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))
