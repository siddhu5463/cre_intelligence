"""Ownership research tools: ACRIS deeds, NY DOS entities, SEC EDGAR filings.

Backed by the bundled sample files (data/sample/). The same interfaces can be pointed at
the live NYC Open Data / data.ny.gov / EDGAR APIs; see docs/data.md.
"""

from __future__ import annotations

import csv
import json
import re
from functools import lru_cache

from pydantic import BaseModel
from rapidfuzz import fuzz

from cre.config import get_settings
from cre.models import ToolError, ToolErrorCode


class Deed(BaseModel):
    document_id: str
    bbl: str
    doc_type: str
    doc_date: str
    grantor: str
    grantee: str
    source: str


class EntityRecord(BaseModel):
    name: str
    dos_id: str
    filing_date: str
    process_address: str
    related: list[dict[str, str]]
    aliases: list[str]
    source: str


class FilingHit(BaseModel):
    company: str
    form: str
    url: str
    snippet: str
    source: str


def normalize_entity(name: str) -> str:
    """'Atlas Holdings, L.L.C.' -> 'ATLAS HOLDINGS LLC'."""
    s = name.upper()
    s = re.sub(r"\bL\.?\s?L\.?\s?C\.?", "LLC", s)
    s = re.sub(r"\bINC(ORPORATED)?\.?", "INC", s)
    s = re.sub(r"\bCORP(ORATION)?\.?", "CORP", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=1)
def _deeds() -> dict[str, list[Deed]]:
    out: dict[str, list[Deed]] = {}
    with (get_settings().sample_dir / "deeds.csv").open() as f:
        for row in csv.DictReader(f):
            out.setdefault(row["bbl"], []).append(Deed(**row, source=f"ACRIS:{row['document_id']}"))
    return out


@lru_cache(maxsize=1)
def _entities() -> dict[str, dict]:
    data = json.loads((get_settings().sample_dir / "entities.json").read_text())
    return {normalize_entity(e["name"]): e for e in data}


@lru_cache(maxsize=1)
def _filings() -> list[dict]:
    return json.loads((get_settings().sample_dir / "sec_filings.json").read_text())


def clear_caches() -> None:
    _deeds.cache_clear()
    _entities.cache_clear()
    _filings.cache_clear()


def lookup_deeds(bbl: str, limit: int = 5) -> list[Deed]:
    """Most recent deeds first."""
    if not (bbl.isdigit() and len(bbl) == 10):
        raise ToolError(ToolErrorCode.INVALID_INPUT, f"BBL must be 10 digits, got '{bbl}'")
    deeds = _deeds().get(bbl)
    if not deeds:
        raise ToolError(ToolErrorCode.NOT_FOUND, f"no deeds recorded for BBL {bbl}")
    return sorted(deeds, key=lambda d: d.doc_date, reverse=True)[:limit]


def lookup_entity(name: str) -> EntityRecord:
    key = normalize_entity(name)
    ents = _entities()
    rec = ents.get(key)
    if rec is None:
        scored = sorted(((fuzz.ratio(key, k), k) for k in ents), reverse=True)[:3]
        if scored and scored[0][0] >= 95:
            rec = ents[scored[0][1]]
        else:
            raise ToolError(
                ToolErrorCode.NOT_FOUND,
                f"no NY DOS entity named '{name}'",
                {"closest": [ents[k]["name"] for _, k in scored]},
            )
    return EntityRecord(
        name=rec["name"],
        dos_id=rec["dos_id"],
        filing_date=rec["filing_date"],
        process_address=rec["process_address"],
        related=rec["related"],
        aliases=sorted({rec["name"], normalize_entity(rec["name"])}),
        source=f"NYDOS:{rec['dos_id']}",
    )


def search_sec_filings(query: str, limit: int = 3) -> list[FilingHit]:
    q = normalize_entity(query)
    hits = []
    for f in _filings():
        text = normalize_entity(f["snippet"] + " " + f["company"])
        score = 100 if q in text else fuzz.partial_ratio(q, text)
        if score >= 90:
            hits.append((score, f))
    hits.sort(key=lambda t: t[0], reverse=True)
    return [FilingHit(**f, source=f["url"]) for _, f in hits[:limit]]
