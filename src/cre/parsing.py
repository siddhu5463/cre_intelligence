"""Document parsing: PDFs via PyMuPDF, plus plain-text emails (.txt / .eml)."""

from __future__ import annotations

import hashlib
import re
from email import policy
from email.parser import BytesParser
from pathlib import Path

from pydantic import BaseModel

from cre.models import ToolError, ToolErrorCode


class Page(BaseModel):
    page: int
    text: str


class ParsedDocument(BaseModel):
    doc_id: str
    filename: str
    pages: list[Page]
    needs_ocr: bool = False


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def doc_id_for(path: Path) -> str:
    return "doc_" + file_sha256(path)[:16]


def _clean(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_document(path: str | Path, doc_id: str | None = None) -> ParsedDocument:
    path = Path(path)
    if not path.exists():
        raise ToolError(ToolErrorCode.NOT_FOUND, f"file not found: {path}")
    doc_id = doc_id or doc_id_for(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pymupdf

        pages = []
        with pymupdf.open(path) as pdf:
            for i, pg in enumerate(pdf, start=1):
                pages.append(Page(page=i, text=_clean(pg.get_text("text"))))
        needs_ocr = all(len(p.text) < 20 for p in pages)
        # Scanned PDFs (no text layer) would go to OCR (docling / Textract) here.
        return ParsedDocument(doc_id=doc_id, filename=path.name, pages=pages, needs_ocr=needs_ocr)
    if suffix == ".eml":
        msg = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
        body = msg.get_body(preferencelist=("plain",))
        text = f"Subject: {msg['subject']}\nFrom: {msg['from']}\n\n{body.get_content() if body else ''}"
        return ParsedDocument(doc_id=doc_id, filename=path.name, pages=[Page(page=1, text=_clean(text))])
    if suffix in {".txt", ".md"}:
        return ParsedDocument(
            doc_id=doc_id, filename=path.name, pages=[Page(page=1, text=_clean(path.read_text()))]
        )
    raise ToolError(ToolErrorCode.INVALID_INPUT, f"unsupported file type: {suffix}")
