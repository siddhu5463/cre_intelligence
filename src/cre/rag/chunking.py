"""Split pages into chunks by lease section heading when found, else by size with overlap."""

from __future__ import annotations

import re

from pydantic import BaseModel

from cre.parsing import ParsedDocument

SECTION_RE = re.compile(
    r"^(?:\d+\.\s*|ARTICLE\s+\w+[.:]?\s*|Section\s+\d+[.:]?\s*)?"
    r"(BASE RENT|RENT|TERM|LEASE TERM|FREE RENT|RENT ABATEMENT|ABATEMENT|PREMISES|DEMISED PREMISES|"
    r"TENANT IMPROVEMENT[S]?(?: ALLOWANCE)?|WORK LETTER|PARTIES|COMMENCEMENT DATE|OPERATING EXPENSES|"
    r"ESCALATIONS?|AMENDMENT|USE|SECURITY DEPOSIT)\b",
    re.I | re.M,
)


class TextChunk(BaseModel):
    id: str
    doc_id: str
    page: int
    section: str | None
    text: str
    context: str = ""

    @property
    def index_text(self) -> str:
        return f"{self.context}\n{self.text}" if self.context else self.text


def _windows(words: list[str], size: int, overlap: int) -> list[str]:
    if len(words) <= size:
        return [" ".join(words)]
    out, start = [], 0
    while start < len(words):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def document_context(doc: ParsedDocument, words: int = 40) -> str:
    """Contextual chunk header: the opening words of the document (title, parties, premises).
    Prepended to every chunk at index time so a 'Base Rent' chunk can still be found by tenant name."""
    first = " ".join(doc.pages[0].text.split()[:words]) if doc.pages else ""
    return f"[{doc.filename}] {first}"


def chunk_document(
    doc: ParsedDocument, size: int = 380, overlap: int = 60, contextual: bool = True
) -> list[TextChunk]:
    """~500 tokens ~= 380 words; 80 tokens ~= 60 words."""
    chunks: list[TextChunk] = []
    context = document_context(doc) if contextual else ""
    for page in doc.pages:
        starts = [m.start() for m in SECTION_RE.finditer(page.text)]
        if not starts or starts[0] != 0:
            starts = [0, *starts]
        bounds = list(zip(starts, [*starts[1:], len(page.text)], strict=True))
        for s, e in bounds:
            body = page.text[s:e].strip()
            if not body:
                continue
            m = SECTION_RE.match(body)
            section = m.group(1).upper() if m else None
            for piece in _windows(body.split(), size, overlap):
                chunks.append(
                    TextChunk(
                        id=f"{doc.doc_id}:{page.page}:{len(chunks)}",
                        doc_id=doc.doc_id,
                        page=page.page,
                        section=section,
                        text=piece,
                        context=context,
                    )
                )
    return chunks
