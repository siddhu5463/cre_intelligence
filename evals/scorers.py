"""Scorers. Pure functions so they are unit-tested like any other code."""

from __future__ import annotations

import math
import re
from typing import Any

NUMERIC = {"rentable_sf", "base_rent_psf", "term_months", "free_rent_months", "ti_allowance_psf"}
TEXT = {"tenant", "floor", "lease_type", "commencement_date"}
SCORED_FIELDS = [
    "tenant",
    "bbl",
    "floor",
    "rentable_sf",
    "base_rent_psf",
    "term_months",
    "free_rent_months",
    "ti_allowance_psf",
    "lease_type",
    "commencement_date",
]
# comp field -> extraction field (for citation lookups)
CITATION_FIELD = {
    "tenant": "tenant_name",
    "bbl": "premises_address",
    "floor": "floor",
    "rentable_sf": "rentable_square_feet",
    "base_rent_psf": "base_rent",
    "term_months": "lease_term",
    "free_rent_months": "free_rent",
    "ti_allowance_psf": "ti_allowance",
    "lease_type": "lease_type",
    "commencement_date": "commencement_date",
}
LEASE_TYPE_ALIASES = {
    "full service gross": "gross",
    "full service": "gross",
    "triple net": "net",
    "nnn": "net",
}


def norm_text(v: Any) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(v).lower())
    return re.sub(r"\s+", " ", s).strip()


def field_correct(field: str, gold: Any, pred: Any) -> bool:
    """Exact match for text; +/-1% for numbers (after unit normalization). Null gold needs null pred."""
    if gold is None:
        return pred is None
    if pred is None:
        return False
    if field in NUMERIC:
        try:
            g, p = float(gold), float(pred)
        except (TypeError, ValueError):
            return False
        return abs(g - p) <= 0.01 * max(abs(g), 1.0)
    if field == "lease_type":
        return LEASE_TYPE_ALIASES.get(norm_text(pred), norm_text(pred)) == LEASE_TYPE_ALIASES.get(
            norm_text(gold), norm_text(gold)
        )
    return norm_text(gold) == norm_text(pred)


def is_fabrication(field: str, gold: Any, pred: Any, citation_verified: bool | None) -> bool:
    """A claim is fabricated evidence if the document does not contain the value at all
    (gold is null) or its citation fails the code check."""
    if pred is None:
        return False
    return gold is None or citation_verified is False


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]


def precision_recall(pred: set, gold: set) -> tuple[float, float]:
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else 1.0
    recall = tp / len(gold) if gold else 1.0
    return precision, recall


def check_gates(metrics: dict[str, float], gates: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    out = []
    for name, rule in gates.items():
        value = metrics.get(name)
        if value is None:
            out.append({"metric": name, "value": None, "rule": rule, "passed": False})
            continue
        ok = True
        if "min" in rule:
            ok &= value >= rule["min"]
        if "max" in rule:
            ok &= value <= rule["max"]
        out.append({"metric": name, "value": round(value, 4), "rule": rule, "passed": ok})
    return out
