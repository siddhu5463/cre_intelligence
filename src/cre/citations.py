"""Citation verification in code, not by the LLM.

A quote counts as verified when it appears on the cited page (exact match after whitespace
and case normalization, or fuzzy partial match >= 0.9 with every number matching exactly). Unverified quotes are treated as
possible fabricated evidence.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

FUZZY_THRESHOLD = 90.0
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def quote_on_page(quote: str | None, page_text: str) -> bool:
    if not quote or len(quote.strip()) < 3:
        return False
    q, t = _norm(quote), _norm(page_text)
    if q in t:
        return True
    # Fuzzy matching forgives OCR noise in words, never in numbers: every number in the
    # quote must appear exactly on the page, or a changed figure would pass as "close enough".
    if not set(NUM_RE.findall(q)) <= set(NUM_RE.findall(t)):
        return False
    return fuzz.partial_ratio(q, t) >= FUZZY_THRESHOLD


def value_in_quote(value: str | None, quote: str | None) -> bool:
    """The value the model reported should be visible inside its own quote."""
    if value is None or quote is None:
        return False
    v, q = _norm(value), _norm(quote)
    if v in q:
        return True
    digits = re.sub(r"[^\d.]", "", v)
    return bool(digits) and digits in re.sub(r"[^\d.]", "", q)
