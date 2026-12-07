"""Address normalization and matching (usaddress + rapidfuzz, optional US Census Geocoder)."""

from __future__ import annotations

import os
import re

import usaddress
from pydantic import BaseModel
from rapidfuzz import fuzz, process

from cre.models import ToolError, ToolErrorCode

SUFFIXES = {
    "AVENUE": "AVE",
    "AV": "AVE",
    "AVE": "AVE",
    "STREET": "ST",
    "ST": "ST",
    "STR": "ST",
    "BOULEVARD": "BLVD",
    "BLVD": "BLVD",
    "PLACE": "PL",
    "PL": "PL",
    "PLAZA": "PLZ",
    "PLZ": "PLZ",
    "ROAD": "RD",
    "RD": "RD",
    "LANE": "LN",
    "DRIVE": "DR",
    "SQUARE": "SQ",
    "SQ": "SQ",
    "BROADWAY": "BROADWAY",
    "PARKWAY": "PKWY",
    "TERRACE": "TER",
    "COURT": "CT",
}
DIRECTIONS = {"WEST": "W", "EAST": "E", "NORTH": "N", "SOUTH": "S", "W": "W", "E": "E", "N": "N", "S": "S"}
ORDINAL_WORDS = {
    "FIRST": "1ST",
    "SECOND": "2ND",
    "THIRD": "3RD",
    "FOURTH": "4TH",
    "FIFTH": "5TH",
    "SIXTH": "6TH",
    "SEVENTH": "7TH",
    "EIGHTH": "8TH",
    "NINTH": "9TH",
    "TENTH": "10TH",
    "ELEVENTH": "11TH",
    "TWELFTH": "12TH",
}
NUMBER_WORDS = {
    "ONE": "1",
    "TWO": "2",
    "THREE": "3",
    "FOUR": "4",
    "FIVE": "5",
    "SIX": "6",
    "SEVEN": "7",
    "EIGHT": "8",
    "NINE": "9",
    "TEN": "10",
}
DROP_TOKENS = {"NEW", "YORK", "NY", "NYC", "MANHATTAN", "USA"}
UNIT_RE = re.compile(r"\b(SUITE|STE|FLOOR|FL|UNIT|RM|ROOM)\b\.?\s*[\w-]+", re.I)


def _ordinal(token: str) -> str:
    if token in ORDINAL_WORDS:
        return ORDINAL_WORDS[token]
    m = re.fullmatch(r"(\d+)(ST|ND|RD|TH)?", token)
    if not m:
        return token
    n = int(m.group(1))
    suffix = "TH" if 10 <= n % 100 <= 20 else {1: "ST", 2: "ND", 3: "RD"}.get(n % 10, "TH")
    return f"{n}{suffix}"


def normalize_address(raw: str) -> str:
    """Return a canonical 'NUMBER STREET' form, e.g. '350 Fifth Avenue, NY' -> '350 5TH AVE'."""
    text = UNIT_RE.sub(" ", raw.upper())
    text = re.sub(r",\s*(NEW YORK|NYC|MANHATTAN|NY)\b.*$", " ", text)  # drop city/state tail
    text = re.sub(r"[.,#]", " ", text)
    text = re.sub(r"\b\d{5}(-\d{4})?\b", " ", text)  # zip codes
    first, _, rest = text.strip().partition(" ")
    if first in NUMBER_WORDS:
        text = f"{NUMBER_WORDS[first]} {rest}"
    try:
        tagged, _ = usaddress.tag(text)
        number = tagged.get("AddressNumber", "")
        parts = [
            tagged.get("StreetNamePreDirectional", ""),
            tagged.get("StreetNamePreType", ""),
            tagged.get("StreetName", ""),
            tagged.get("StreetNamePostType", ""),
            tagged.get("StreetNamePostDirectional", ""),
        ]
        street = " ".join(p for p in parts if p)
        if not number or not street:
            raise usaddress.RepeatedLabelError(text, [], "")
        tokens = [number, *street.split()]
    except (usaddress.RepeatedLabelError, ValueError):
        tokens = text.split()
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if tok in DROP_TOKENS:
            continue
        if i == 0 and re.fullmatch(r"\d+(-\d+)?", tok):
            out.append(tok)
            continue
        tok = DIRECTIONS.get(tok, tok)
        tok = SUFFIXES.get(tok, tok)
        tok = _ordinal(tok)
        out.append(tok)
    # 'AVE OF THE AMERICAS' == '6TH AVE'
    joined = " ".join(out)
    joined = re.sub(r"\bAVE OF THE AMERICAS\b", "6TH AVE", joined)
    return re.sub(r"\s+", " ", joined).strip()


class AddressCandidate(BaseModel):
    bbl: str
    address: str
    score: float


class AddressMatch(BaseModel):
    input: str
    normalized: str
    bbl: str | None
    matched_address: str | None
    confidence: float
    candidates: list[AddressCandidate]
    source: str = "properties"


MATCH_THRESHOLD = 0.85


_INDEX: dict[str, tuple[str, str]] | None = None


def clear_index() -> None:
    global _INDEX
    _INDEX = None


def _index() -> dict[str, tuple[str, str]]:
    """norm_address -> (bbl, display address), loaded lazily from the properties table."""
    global _INDEX
    if _INDEX is None:
        from cre.db import Property, session_scope

        with session_scope() as s:
            _INDEX = {p.norm_address: (p.bbl, p.address) for p in s.query(Property).all()}
    return _INDEX


def match_address(raw: str) -> AddressMatch:
    if not raw or not raw.strip():
        raise ToolError(ToolErrorCode.INVALID_INPUT, "address is empty")
    norm = normalize_address(raw)
    index = _index()
    if norm in index:
        bbl, addr = index[norm]
        return AddressMatch(
            input=raw,
            normalized=norm,
            bbl=bbl,
            matched_address=addr,
            confidence=1.0,
            candidates=[AddressCandidate(bbl=bbl, address=addr, score=1.0)],
        )
    if not index:
        raise ToolError(ToolErrorCode.NOT_FOUND, "property table is empty; run `cre seed`")
    number = norm.split(" ", 1)[0]
    results = process.extract(norm, list(index), scorer=fuzz.token_sort_ratio, limit=5)
    candidates = []
    for cand, score, _ in results:
        s = score / 100.0
        if cand.split(" ", 1)[0] != number:  # a different house number is a different building
            s *= 0.7
        bbl, addr = index[cand]
        candidates.append(AddressCandidate(bbl=bbl, address=addr, score=round(s, 3)))
    candidates.sort(key=lambda c: c.score, reverse=True)
    best = candidates[0]
    runner_up = candidates[1].score if len(candidates) > 1 else 0.0
    if best.score >= MATCH_THRESHOLD and best.score - runner_up >= 0.03:
        return AddressMatch(
            input=raw,
            normalized=norm,
            bbl=best.bbl,
            matched_address=best.address,
            confidence=best.score,
            candidates=candidates,
        )
    # Below threshold: return candidates, never a guess.
    return AddressMatch(
        input=raw,
        normalized=norm,
        bbl=None,
        matched_address=None,
        confidence=best.score,
        candidates=candidates,
    )


def census_geocode(raw: str) -> dict | None:  # pragma: no cover - network
    """Optional US Census Geocoder lookup (free, no key). Enabled with CRE_USE_CENSUS=1."""
    if os.getenv("CRE_USE_CENSUS") != "1":
        return None
    import httpx

    resp = httpx.get(
        "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress",
        params={"address": raw, "benchmark": "Public_AR_Current", "format": "json"},
        timeout=10,
    )
    if resp.status_code == 429:
        raise ToolError(ToolErrorCode.RATE_LIMITED, "census geocoder rate limited")
    matches = resp.json().get("result", {}).get("addressMatches", [])
    if not matches:
        return None
    m = matches[0]
    return {"matched": m["matchedAddress"], "lat": m["coordinates"]["y"], "lon": m["coordinates"]["x"]}
