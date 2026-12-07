"""Turn raw extracted strings into typed lease comp values. Units and math live in code."""

from __future__ import annotations

import re
from datetime import date, datetime

WORD_NUMS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "eighteen": 18,
    "twenty-four": 24,
}
ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "twenty-first": 21,
    "twenty-second": 22,
    "twenty-third": 23,
    "twenty-fourth": 24,
    "twenty-fifth": 25,
}
MONEY_RE = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)")
NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)")


def _num(s: str) -> float | None:
    m = NUM_RE.search(s)
    return float(m.group(1).replace(",", "")) if m else None


def money(s: str | None) -> float | None:
    if not s:
        return None
    m = MONEY_RE.search(s)
    return float(m.group(1).replace(",", "")) if m else _num(s)


def square_feet(s: str | None) -> int | None:
    if not s:
        return None
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(k)?\b", s, re.I)
    if not m:
        return None
    val = float(m.group(1).replace(",", ""))
    if m.group(2):
        val *= 1000
    return int(round(val))


def months(s: str | None) -> float | None:
    """'ten (10) years' -> 120, '60 months' -> 60, '9 mo' -> 9, 'zero (0) months' -> 0."""
    if not s:
        return None
    low = s.lower()
    m = re.search(r"\((\d+(?:\.\d+)?)\)", low) or re.search(r"(\d+(?:\.\d+)?)", low)
    if m:
        n = float(m.group(1))
    else:
        word = next((w for w in sorted(WORD_NUMS, key=len, reverse=True) if w in low), None)
        if word is None:
            if re.search(r"\b(none|no free rent|not entitled)\b", low):
                return 0.0
            return None
        n = float(WORD_NUMS[word])
    if re.search(r"\b(year|years|yrs?)\b", low):
        n *= 12
    return n


def _per_sf(s: str) -> bool:
    return bool(re.search(r"(per\s+(rentable\s+)?(square\s+f(oo|ee)t|rsf|sf)|psf|/\s*(rsf|sf))", s, re.I))


def base_rent_psf(raw: str | None, rsf: int | None) -> float | None:
    if not raw:
        return None
    amount = money(raw)
    if amount is None:
        return None
    low = raw.lower()
    monthly = bool(re.search(r"per month|monthly|/\s*mo\b", low))
    if _per_sf(low):
        psf = amount * 12 if monthly else amount
    elif amount > 1000:
        if not rsf:
            return None
        psf = amount * 12 / rsf if monthly else amount / rsf
    else:
        psf = amount
    return round(psf, 2)


def ti_psf(raw: str | None, rsf: int | None) -> float | None:
    if not raw:
        return None
    amount = money(raw)
    if amount is None:
        return 0.0 if re.search(r"\bas is\b|\bno\b", raw, re.I) else None
    if _per_sf(raw) or amount <= 1000:
        return round(amount, 2)
    return round(amount / rsf, 2) if rsf else None


def lease_type(raw: str | None) -> str | None:
    if not raw:
        return None
    low = raw.lower()
    for t in ("modified gross", "full service", "gross", "net"):
        if t in low:
            return t
    return low.strip()


def floor(raw: str | None) -> str | None:
    if not raw:
        return None
    low = raw.lower()
    for word, n in sorted(ORDINALS.items(), key=lambda kv: len(kv[0]), reverse=True):
        if re.search(rf"\b{word}\b", low):
            return str(n)
    m = re.search(r"\d+", low)
    return m.group(0) if m else raw.strip()


def parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    s = raw.strip().rstrip(".")
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y", "%B %Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        return date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
    return None


def net_effective_rent(
    psf: float | None, term_months: int | None, free_months: float | None, ti: float | None
) -> float | None:
    """Simple undiscounted NER per RSF per year: (total rent - free rent - TI) / years."""
    if psf is None or not term_months:
        return None
    years = term_months / 12
    total = psf * years - psf * (free_months or 0) / 12 - (ti or 0)
    return round(total / years, 2)
