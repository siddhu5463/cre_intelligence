"""Hybrid search: BM25 keyword + vector similarity, merged with Reciprocal Rank Fusion,
then reranked. Modes exist so the README experiment can compare them."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel

from cre.rag.chunking import TextChunk
from cre.rag.embeddings import cosine, embed

Mode = Literal["vector", "keyword", "hybrid", "hybrid_rerank"]
WORD_RE = re.compile(r"[a-z0-9]+")
STOP = {
    "how",
    "many",
    "much",
    "long",
    "does",
    "do",
    "did",
    "get",
    "gets",
    "pay",
    "pays",
    "receive",
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "to",
    "in",
    "for",
    "is",
    "what",
    "which",
    "on",
    "by",
    "at",
    "be",
    "shall",
    "this",
    "that",
    "with",
    "as",
    "per",
    "from",
    "lease",
    "tenant",
    "landlord",
}


def tokenize(text: str) -> list[str]:
    return [t for t in WORD_RE.findall(text.lower()) if t not in STOP]


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    section: str | None
    text: str
    score: float


class HybridIndex:
    def __init__(self, chunks: list[TextChunk], embeddings: list[list[float]] | None = None):
        self.chunks = chunks
        self.tokens = [tokenize(c.index_text) for c in chunks]
        self.vectors = embeddings or embed([c.index_text for c in chunks])
        self.df: Counter[str] = Counter()
        for toks in self.tokens:
            self.df.update(set(toks))
        self.avgdl = sum(len(t) for t in self.tokens) / max(len(self.tokens), 1)

    def _filter(self, doc_id: str | None) -> list[int]:
        return [i for i, c in enumerate(self.chunks) if doc_id is None or c.doc_id == doc_id]

    def bm25(self, query: str, idx: list[int], k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        q = tokenize(query)
        n = len(self.chunks)
        out = []
        for i in idx:
            tf = Counter(self.tokens[i])
            dl = len(self.tokens[i])
            s = 0.0
            for t in q:
                if tf[t]:
                    idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / self.avgdl))
            out.append((i, s))
        return sorted(out, key=lambda t: t[1], reverse=True)

    def vector(self, query: str, idx: list[int]) -> list[tuple[int, float]]:
        qv = embed([query])[0]
        return sorted(((i, cosine(qv, self.vectors[i])) for i in idx), key=lambda t: t[1], reverse=True)

    @staticmethod
    def rrf(*rankings: list[tuple[int, float]], k: int = 60) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, (i, _) in enumerate(ranking):
                scores[i] = scores.get(i, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda t: t[1], reverse=True)

    def idf(self, term: str) -> float:
        n = len(self.chunks)
        return math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))

    def rerank(
        self, query: str, cands: list[tuple[int, float]], keyword_scores: dict[int, float] | None = None
    ) -> list[tuple[int, float]]:
        """Lightweight cross-scorer: IDF-weighted query-term coverage (rare terms such as tenant
        names count most), phrase overlap and section-title match. Swap in a cross-encoder
        (bge-reranker-base, Cohere Rerank) for production."""
        q = tokenize(query)
        qset = set(q)
        weights = {t: self.idf(t) for t in qset}
        total_w = sum(weights.values()) or 1.0
        bigrams = set(zip(q, q[1:], strict=False))
        out = []
        for rank, (i, _) in enumerate(cands):
            toks = set(self.tokens[i])
            coverage = sum(w for t, w in weights.items() if t in toks) / total_w
            tok_list = self.tokens[i]
            bi = (
                len(bigrams & set(zip(tok_list, tok_list[1:], strict=False))) / len(bigrams)
                if bigrams
                else 0.0
            )
            sec = self.chunks[i].section or ""
            sec_hit = 1.0 if sec and set(tokenize(sec)) & qset else 0.0
            if keyword_scores:
                prior = keyword_scores.get(i, 0.0) / (max(keyword_scores.values()) or 1.0)
            else:
                prior = 1.0 / (rank + 1)
            out.append((i, 0.5 * coverage + 0.15 * bi + 0.15 * sec_hit + 0.2 * prior))
        return sorted(out, key=lambda t: t[1], reverse=True)

    def search(
        self, query: str, k: int = 5, doc_id: str | None = None, mode: Mode = "hybrid_rerank"
    ) -> list[SearchHit]:
        idx = self._filter(doc_id)
        if not idx:
            return []
        if mode == "vector":
            ranked = self.vector(query, idx)
        elif mode == "keyword":
            ranked = self.bm25(query, idx)
        else:
            kw, vec = self.bm25(query, idx), self.vector(query, idx)
            ranked = self.rrf(kw, vec)
            if mode == "hybrid_rerank":
                # candidate pool: union of keyword and vector top 30, in fused order
                pool = {i for i, _ in kw[:30]} | {i for i, _ in vec[:30]}
                ranked = self.rerank(query, [c for c in ranked if c[0] in pool], keyword_scores=dict(kw))
        return [
            SearchHit(
                chunk_id=self.chunks[i].id,
                doc_id=self.chunks[i].doc_id,
                page=self.chunks[i].page,
                section=self.chunks[i].section,
                text=self.chunks[i].text,
                score=round(s, 4),
            )
            for i, s in ranked[:k]
        ]
