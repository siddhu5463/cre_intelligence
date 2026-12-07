"""MCP server exposing the same tools the agents use, so they also work from Claude Desktop.

Run:  cre mcp      (stdio transport)
Tool groups: search, document parsing, entity lookup, address matching, safe write-backs.
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from cre.db import init_db
from cre.models import ToolError
from cre.tools import address, documents, ownership, properties, writeback

mcp = FastMCP("cre-intelligence")


def _safe(fn, *args, **kwargs) -> Any:
    try:
        out = fn(*args, **kwargs)
    except ToolError as exc:
        return exc.to_dict()
    if isinstance(out, list):
        return [o.model_dump() if hasattr(o, "model_dump") else o for o in out]
    return out.model_dump() if hasattr(out, "model_dump") else out


@mcp.tool()
def search_documents(query: str, k: int = 5, doc_id: str | None = None) -> Any:
    """Hybrid (keyword + vector) search over ingested lease documents, reranked.
    Every hit carries doc_id and page so answers can cite them."""
    return _safe(documents.search_documents, query, k=k, doc_id=doc_id)


@mcp.tool()
def parse_document(path: str | None = None, doc_id: str | None = None) -> Any:
    """Parse a lease PDF / email into pages with page numbers. Give a file path (ingests it) or a doc_id."""
    if doc_id:
        return _safe(documents.parsed_from_db, doc_id)
    if path:
        return _safe(documents.ingest_document, path)
    return {"error": "INVALID_INPUT", "message": "give path or doc_id"}


@mcp.tool()
def lookup_property(address_or_bbl: str) -> Any:
    """PLUTO tax-lot record for a Manhattan address or 10-digit BBL."""
    return _safe(properties.lookup_property, address_or_bbl)


@mcp.tool()
def match_address(raw_address: str) -> Any:
    """Normalize an address and match it to a BBL. Below 0.85 confidence returns candidates, not a guess."""
    return _safe(address.match_address, raw_address)


@mcp.tool()
def lookup_deeds(bbl: str) -> Any:
    """Recent ACRIS deeds for a BBL (newest first) with grantee and document id."""
    return _safe(ownership.lookup_deeds, bbl)


@mcp.tool()
def lookup_entity(name: str) -> Any:
    """NY Department of State record for an entity, with aliases and related entities."""
    return _safe(ownership.lookup_entity, name)


@mcp.tool()
def search_sec_filings(query: str) -> Any:
    """SEC EDGAR filing snippets that mention a company or LLC, with URLs."""
    return _safe(ownership.search_sec_filings, query)


@mcp.tool()
def propose_writeback(
    record_type: str, record_id: str, change_set: dict, evidence: list[dict], reason: str | None = None
) -> Any:
    """Propose a change. Never writes directly: creates a pending review task (idempotent)."""
    try:
        task = writeback.propose_writeback(
            record_type=record_type,
            record_id=record_id,
            change_set=change_set,
            evidence=evidence,
            reason=reason,
            agent_name="mcp-client",
        )
    except ToolError as exc:
        return exc.to_dict()
    return {"review_task_id": task.id, "status": task.status, "idempotency_key": task.idempotency_key}


@mcp.tool()
def apply_writeback(review_task_id: str) -> Any:
    """Apply an APPROVED review task exactly once and write the audit log. Refuses anything not approved."""
    return _safe(writeback.apply_writeback, review_task_id)


def main() -> None:
    init_db()
    mcp.run()


if __name__ == "__main__":
    main()
