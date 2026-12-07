"""Build the bundled sample datasets in data/sample/.

Everything here is SYNTHETIC but shaped like the real NYC sources:
  properties.csv   PLUTO columns (BBL, address, building class, areas)
  deeds.csv        ACRIS Master + Parties (document id, date, grantor, grantee)
  entities.json    NY DOS Active Corporations (entity, filing date, related entities)
  sec_filings.json EDGAR full-text search hits (company, URL, snippet)
  ownership_gold.jsonl  address -> deed LLC -> ... -> parent company

Street names are real Manhattan streets; house numbers, BBLs, owners and companies
are generated. Use scripts/load_pluto.py to load real PLUTO data instead.

Run: python scripts/make_sample_data.py
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "sample"
rng = random.Random(42)

STREETS = [
    ("Park Avenue", "PARK AVE"),
    ("Madison Avenue", "MADISON AVE"),
    ("Lexington Avenue", "LEXINGTON AVE"),
    ("Fifth Avenue", "5TH AVE"),
    ("Avenue of the Americas", "6TH AVE"),
    ("Seventh Avenue", "7TH AVE"),
    ("Third Avenue", "3RD AVE"),
    ("Broadway", "BROADWAY"),
    ("West 42nd Street", "W 42ND ST"),
    ("East 52nd Street", "E 52ND ST"),
    ("West 57th Street", "W 57TH ST"),
    ("Water Street", "WATER ST"),
    ("Hudson Street", "HUDSON ST"),
    ("Wall Street", "WALL ST"),
    ("Maiden Lane", "MAIDEN LN"),
    ("West 34th Street", "W 34TH ST"),
    ("Varick Street", "VARICK ST"),
    ("Park Avenue South", "PARK AVE S"),
]
ZIPS = ["10017", "10022", "10016", "10036", "10019", "10001", "10004", "10005", "10038", "10013", "10010"]
BLDG_CLASSES = ["O3", "O4", "O5", "O6"]

PARENTS = [
    "Harborline Realty Trust",
    "Meridian Tower Partners REIT",
    "Granite Spire Properties Inc.",
    "Northgate Office REIT",
    "Blue Pier Capital Holdings",
    "Lattice Urban Properties Trust",
    "Cobalt Avenue Realty Corp.",
    "Summit Ledger Office Fund",
]
WORDS = [
    "Atlas",
    "Beacon",
    "Cedar",
    "Delta",
    "Ember",
    "Falcon",
    "Garnet",
    "Harbor",
    "Ivory",
    "Juniper",
    "Keystone",
    "Linden",
    "Monarch",
    "Nimbus",
    "Onyx",
    "Pinnacle",
    "Quarry",
    "Raven",
    "Sterling",
    "Tidal",
]


def title(s: str) -> str:
    """Title-case an address without producing '52Nd'."""
    return re.sub(r"(\d)(St|Nd|Rd|Th)\b", lambda m: m.group(1) + m.group(2).lower(), s.title())


def bbl(block: int, lot: int) -> str:
    return f"1{block:05d}{lot:04d}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    properties, deeds, entities, filings, gold = [], [], {}, [], []
    used = set()
    for i in range(60):
        street, norm_street = STREETS[i % len(STREETS)]
        while True:
            number = rng.choice(range(2, 1600, 2 if "Avenue" in street else 1))
            if (number, street) not in used:
                used.add((number, street))
                break
        floors = rng.randint(12, 60)
        floor_plate = rng.choice(range(12_000, 42_000, 500))
        area = floors * floor_plate
        p = {
            "bbl": bbl(1200 + i * 7, rng.randint(1, 80)),
            "address": f"{number} {street.upper()}",
            "norm_address": f"{number} {norm_street}",
            "zipcode": rng.choice(ZIPS),
            "bldg_class": rng.choice(BLDG_CLASSES),
            "owner_name": "",
            "bldg_area": area,
            "office_area": int(area * rng.uniform(0.82, 0.97)),
            "num_floors": floors,
            "year_built": rng.randint(1905, 2019),
            "lat": round(40.70 + rng.random() * 0.07, 6),
            "lon": round(-74.01 + rng.random() * 0.04, 6),
        }

        # Ownership chain: deed grantee LLC -> 0-2 intermediate LLCs -> parent company
        parent = rng.choice(PARENTS)
        w = WORDS[i % len(WORDS)]
        deed_llc = f"{number} {street} {rng.choice(['Owner', 'Property', 'Fee'])} LLC"
        mids = [
            f"{w} {street.split()[-2] if len(street.split()) > 2 else street.split()[0]} "
            f"{['Holdings', 'Mezz', 'Investor'][k]} {i + 1} LLC"
            for k in range(rng.choice([0, 1, 1, 2]))
        ]
        chain = [deed_llc, *mids]
        p["owner_name"] = deed_llc.upper()
        doc_date = f"20{rng.randint(12, 24):02d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        doc_id = f"20{rng.randint(12, 24)}{rng.randint(10**9, 10**10 - 1)}"
        deeds.append(
            {
                "bbl": p["bbl"],
                "document_id": doc_id,
                "doc_type": "DEED",
                "doc_date": doc_date,
                "grantor": f"{rng.choice(WORDS)} Prior Owner LLC",
                "grantee": deed_llc,
            }
        )
        conflict = i % 15 == 7  # a few lots with two same-day deeds to different grantees
        if conflict:
            deeds.append(
                {
                    "bbl": p["bbl"],
                    "document_id": str(int(doc_id) + 1),
                    "doc_type": "DEED",
                    "doc_date": doc_date,
                    "grantor": f"{rng.choice(WORDS)} Prior Owner LLC",
                    "grantee": f"{number} Alternate Owner LLC",
                }
            )
        # older deed that should be ignored
        deeds.append(
            {
                "bbl": p["bbl"],
                "document_id": str(int(doc_id) - 7_000_000),
                "doc_type": "DEED",
                "doc_date": "2009-06-30",
                "grantor": "Legacy Estates Corp.",
                "grantee": f"{rng.choice(WORDS)} Prior Owner LLC",
            }
        )
        for k, name in enumerate(chain):
            nxt = chain[k + 1] if k + 1 < len(chain) else None
            entities[name] = {
                "name": name,
                "dos_id": str(rng.randint(10**6, 10**7 - 1)),
                "filing_date": f"20{rng.randint(5, 24):02d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                "process_address": f"c/o {(nxt or parent)}, {rng.randint(100, 999)} Park Avenue, New York, NY",
                "related": ([{"name": nxt, "relation": "managing member"}] if nxt else []),
            }
        last = chain[-1]
        filings.append(
            {
                "company": parent,
                "form": rng.choice(["10-K", "8-K"]),
                "url": f"https://www.sec.gov/Archives/edgar/data/{rng.randint(10**6, 10**7)}/{doc_id[-8:]}.htm",
                "snippet": f"{parent} owns {p['address'].title()} through its wholly owned subsidiary {last}.",
            }
        )
        properties.append(p)
        hops = [{"entity": deed_llc, "relation": "deed grantee", "source": f"ACRIS:{doc_id}"}]
        hops += [{"entity": m, "relation": "managing member", "source": "NYDOS"} for m in mids]
        hops.append({"entity": parent, "relation": "parent company", "source": "SEC"})
        gold.append(
            {
                "address": title(p["address"]),
                "bbl": p["bbl"],
                "parent_company": parent,
                "chain": [h["entity"] for h in hops],
                "expect_escalation": conflict,
            }
        )

    with (OUT / "properties.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(properties[0]))
        wr.writeheader()
        wr.writerows(properties)
    with (OUT / "deeds.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(deeds[0]))
        wr.writeheader()
        wr.writerows(deeds)
    (OUT / "entities.json").write_text(json.dumps(list(entities.values()), indent=1))
    (OUT / "sec_filings.json").write_text(json.dumps(filings, indent=1))
    gold_path = OUT.parents[1] / "evals" / "datasets" / "ownership_gold.jsonl"
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    gold_path.write_text("".join(json.dumps(g) + "\n" for g in gold))
    print(
        f"wrote {len(properties)} properties, {len(deeds)} deeds, {len(entities)} entities, "
        f"{len(filings)} filings, {len(gold)} ownership gold rows"
    )


if __name__ == "__main__":
    main()
