"""Load real MapPLUTO data for Manhattan office buildings from NYC Open Data.

  python scripts/load_pluto.py --out data/pluto_manhattan_office.csv
  CRE_SAMPLE_DIR=... cre seed   # or: python -c "from cre.seed import load_properties; ..."

Dataset: PLUTO (64uk-42ks) via the Socrata API. Office building classes start with 'O'.
"""

from __future__ import annotations

import argparse
import csv

import httpx

URL = "https://data.cityofnewyork.us/resource/64uk-42ks.json"
FIELDS = [
    "bbl",
    "address",
    "zipcode",
    "bldgclass",
    "ownername",
    "bldgarea",
    "officearea",
    "numfloors",
    "yearbuilt",
    "latitude",
    "longitude",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/pluto_manhattan_office.csv")
    ap.add_argument("--limit", type=int, default=5000)
    args = ap.parse_args()
    params = {
        "$select": ",".join(FIELDS),
        "$where": "borough='MN' AND starts_with(bldgclass, 'O')",
        "$limit": args.limit,
    }
    rows = httpx.get(URL, params=params, timeout=60).json()
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "bbl",
                "address",
                "zipcode",
                "bldg_class",
                "owner_name",
                "bldg_area",
                "office_area",
                "num_floors",
                "year_built",
                "lat",
                "lon",
            ]
        )
        for r in rows:
            bbl = str(r.get("bbl", "")).split(".")[0]
            w.writerow(
                [
                    bbl,
                    r.get("address"),
                    r.get("zipcode"),
                    r.get("bldgclass"),
                    r.get("ownername"),
                    r.get("bldgarea"),
                    r.get("officearea"),
                    r.get("numfloors"),
                    r.get("yearbuilt"),
                    r.get("latitude"),
                    r.get("longitude"),
                ]
            )
    print(f"wrote {len(rows)} Manhattan office lots to {args.out}")


if __name__ == "__main__":
    main()
