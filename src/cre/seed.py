"""Load sample data into the database and create API keys."""

from __future__ import annotations

import csv
import json
import secrets
from datetime import date, datetime
from pathlib import Path

from cre.config import get_settings
from cre.db import ApiKey, LeaseCompRow, Property, hash_key, init_db, session_scope
from cre.tools.address import clear_index, normalize_address


def load_properties(path: Path | None = None) -> int:
    path = path or get_settings().sample_dir / "properties.csv"
    n = 0
    with session_scope() as s, path.open() as f:
        for row in csv.DictReader(f):
            s.merge(
                Property(
                    bbl=row["bbl"],
                    address=row["address"],
                    norm_address=row.get("norm_address") or normalize_address(row["address"]),
                    zipcode=row.get("zipcode"),
                    bldg_class=row.get("bldg_class"),
                    owner_name=row.get("owner_name"),
                    bldg_area=int(float(row["bldg_area"])) if row.get("bldg_area") else None,
                    office_area=int(float(row["office_area"])) if row.get("office_area") else None,
                    num_floors=int(float(row["num_floors"])) if row.get("num_floors") else None,
                    year_built=int(float(row["year_built"])) if row.get("year_built") else None,
                    lat=float(row["lat"]) if row.get("lat") else None,
                    lon=float(row["lon"]) if row.get("lon") else None,
                )
            )
            n += 1
    clear_index()
    return n


def load_seed_comps(path: Path | None = None) -> int:
    path = path or get_settings().sample_dir / "dq_comps.jsonl"
    if not path.exists():
        return 0
    n = 0
    with session_scope() as s:
        for line in path.read_text().splitlines():
            c = json.loads(line)
            for k in ("commencement_date", "expiration_date"):
                c[k] = date.fromisoformat(c[k]) if c.get(k) else None
            if c.get("created_at"):
                c["created_at"] = datetime.fromisoformat(c["created_at"])
            s.merge(LeaseCompRow(source="seed", citations={}, **c))
            n += 1
    return n


def create_api_key(name: str, role: str, raw: str | None = None) -> str:
    if role not in {"submitter", "reviewer", "admin"}:
        raise ValueError("role must be submitter, reviewer or admin")
    raw = raw or "cre_" + secrets.token_urlsafe(24)
    with session_scope() as s:
        if s.query(ApiKey).filter_by(key_hash=hash_key(raw)).one_or_none() is None:
            s.add(ApiKey(name=name, key_hash=hash_key(raw), role=role))
    return raw


def seed_all(with_comps: bool = True) -> dict[str, int]:
    init_db()
    out = {"properties": load_properties()}
    if with_comps:
        out["seed_comps"] = load_seed_comps()
    admin = get_settings().bootstrap_admin_key
    if admin:
        create_api_key("bootstrap-admin", "admin", admin)
    return out
