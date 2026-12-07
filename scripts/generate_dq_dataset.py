"""Build 500 clean lease comps, inject known errors, and save the injected list as gold.

Injected error types: duplicate (same deal, address written differently), rent_10x,
sf_exceeds_building, swapped_dates, bbl_mismatch.
Run: python scripts/generate_dq_dataset.py
"""

from __future__ import annotations

import csv
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rng = random.Random(11)


def main(n: int = 500, n_errors: int = 60) -> None:
    props = list(csv.DictReader((ROOT / "data" / "sample" / "properties.csv").open()))
    comps = []
    for i in range(n):
        p = rng.choice(props)
        floors = int(p["num_floors"])
        rsf = int(round(int(p["bldg_area"]) / floors * rng.choice([0.25, 0.5, 1.0]), -2))
        comm = date(rng.randint(2018, 2026), rng.randint(1, 12), 1)
        term = rng.choice([36, 60, 84, 120, 180])
        y, m = divmod(comm.month - 1 + term, 12)
        comps.append(
            {
                "id": f"seed_{i:04d}",
                "bbl": p["bbl"],
                "address": p["address"].title(),
                "tenant": f"Tenant {i:04d} {rng.choice(['LLC', 'Inc.', 'LLP', 'Corp.'])}",
                "floor": str(rng.randint(2, floors)),
                "rentable_sf": rsf,
                "base_rent_psf": round(rng.uniform(55, 140), 2),
                "term_months": term,
                "free_rent_months": float(rng.choice([0, 3, 6, 9])),
                "ti_allowance_psf": float(rng.choice([0, 40, 75, 100])),
                "lease_type": rng.choice(["gross", "net"]),
                "commencement_date": comm.isoformat(),
                "expiration_date": comm.replace(year=comm.year + y, month=m + 1).isoformat(),
            }
        )
    gold = []
    targets = rng.sample(range(n), n_errors)
    kinds = ["duplicate", "rent_10x", "sf_exceeds_building", "swapped_dates", "bbl_mismatch"]
    for k, idx in enumerate(targets):
        c = comps[idx]
        kind = kinds[k % len(kinds)]
        if kind == "duplicate":
            dup = dict(
                c,
                id=f"dup_{idx:04d}",
                address=c["address"].replace("Avenue", "Ave.").replace("Street", "St.") + ", New York, NY",
            )
            comps.append(dup)
            gold.append({"comp_id": dup["id"], "error": "duplicate", "duplicate_of": c["id"]})
            continue
        if kind == "rent_10x":
            c["base_rent_psf"] = round(c["base_rent_psf"] * 10, 2)
        elif kind == "sf_exceeds_building":
            p = next(p for p in props if p["bbl"] == c["bbl"])
            c["rentable_sf"] = int(p["bldg_area"]) * 10 // 10 + rng.randint(5_000, 50_000)
        elif kind == "swapped_dates":
            c["commencement_date"], c["expiration_date"] = c["expiration_date"], c["commencement_date"]
        elif kind == "bbl_mismatch":
            c["bbl"] = rng.choice([p["bbl"] for p in props if p["bbl"] != c["bbl"]])
        gold.append({"comp_id": c["id"], "error": kind})
    base = datetime(2025, 1, 1)
    for k, c in enumerate(comps):  # ingestion order: duplicates arrive after the originals
        c["created_at"] = (base + timedelta(minutes=k)).isoformat()
    rng.shuffle(comps)
    (ROOT / "data" / "sample" / "dq_comps.jsonl").write_text("".join(json.dumps(c) + "\n" for c in comps))
    (ROOT / "evals" / "datasets" / "dq_gold.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gold))
    print(f"wrote {len(comps)} comps with {len(gold)} injected errors")


if __name__ == "__main__":
    main()
