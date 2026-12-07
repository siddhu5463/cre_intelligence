"""Document tools: ingest (parse + chunk + embed + store) and hybrid search with citations."""

from __future__ import annotations

import shutil
from pathlib import Path

from cre.config import get_settings
from cre.db import Chunk, Document, session_scope
from cre.models import ToolError, ToolErrorCode
from cre.parsing import Page, ParsedDocument, doc_id_for, file_sha256, parse_document
from cre.rag.chunking import TextChunk, chunk_document
from cre.rag.embeddings import embed
from cre.rag.search import HybridIndex, Mode, SearchHit


def ingest_document(path: str | Path, copy: bool = True) -> ParsedDocument:
    """Parse, chunk, embed and store a document. Idempotent on file content (sha256)."""
    path = Path(path)
    doc_id = doc_id_for(path)
    with session_scope() as s:
        existing = s.get(Document, doc_id)
        if existing is not None:
            return parsed_from_db(doc_id)
    stored = path
    if copy:
        upload_dir = get_settings().upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        stored = upload_dir / f"{doc_id}{path.suffix.lower()}"
        if not stored.exists():
            shutil.copyfile(path, stored)
    doc = parse_document(stored, doc_id=doc_id)
    chunks = chunk_document(doc)
    vectors = embed([c.index_text for c in chunks])
    with session_scope() as s:
        s.add(
            Document(
                id=doc_id,
                filename=path.name,
                path=str(stored),
                sha256=file_sha256(stored),
                num_pages=len(doc.pages),
            )
        )
        s.flush()
        for c, v in zip(chunks, vectors, strict=True):
            s.add(
                Chunk(
                    id=c.id,
                    doc_id=doc_id,
                    page=c.page,
                    section=c.section,
                    text=c.text,
                    context=c.context,
                    embedding=v,
                )
            )
    return doc


def parsed_from_db(doc_id: str) -> ParsedDocument:
    with session_scope() as s:
        doc = s.get(Document, doc_id)
        if doc is None:
            raise ToolError(ToolErrorCode.NOT_FOUND, f"document {doc_id} not found")
        path, filename = doc.path, doc.filename
    parsed = parse_document(path, doc_id=doc_id)
    parsed.filename = filename
    return parsed


def get_page(doc_id: str, page: int) -> Page:
    doc = parsed_from_db(doc_id)
    for p in doc.pages:
        if p.page == page:
            return p
    raise ToolError(ToolErrorCode.NOT_FOUND, f"page {page} not in {doc_id}")


def search_documents(
    query: str, k: int = 5, doc_id: str | None = None, mode: Mode = "hybrid_rerank"
) -> list[SearchHit]:
    with session_scope() as s:
        q = s.query(Chunk)
        if doc_id:
            q = q.filter(Chunk.doc_id == doc_id)
        rows = q.all()
        chunks = [
            TextChunk(
                id=r.id, doc_id=r.doc_id, page=r.page, section=r.section, text=r.text, context=r.context or ""
            )
            for r in rows
        ]
        vectors = [r.embedding or [] for r in rows]
    if not chunks:
        return []
    return HybridIndex(chunks, vectors).search(query, k=k, mode=mode)
