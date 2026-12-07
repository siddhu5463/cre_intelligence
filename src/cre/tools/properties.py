"""PLUTO property lookups."""

from __future__ import annotations

from pydantic import BaseModel

from cre.db import Property, session_scope
from cre.models import ToolError, ToolErrorCode
from cre.tools.address import match_address


class PropertyRecord(BaseModel):
    bbl: str
    address: str
    zipcode: str | None
    bldg_class: str | None
    owner_name: str | None
    bldg_area: int | None
    office_area: int | None
    num_floors: int | None
    year_built: int | None
    lat: float | None
    lon: float | None
    source: str = "PLUTO"


def lookup_property(address_or_bbl: str) -> PropertyRecord:
    """Exact BBL match first, then address match (exact, then fuzzy)."""
    key = address_or_bbl.strip()
    with session_scope() as s:
        if key.isdigit() and len(key) == 10:
            prop = s.get(Property, key)
            if prop is None:
                raise ToolError(ToolErrorCode.NOT_FOUND, f"no property with BBL {key}")
        else:
            match = match_address(key)
            if match.bbl is None:
                raise ToolError(
                    ToolErrorCode.AMBIGUOUS,
                    f"address '{key}' did not match confidently",
                    {"candidates": [c.model_dump() for c in match.candidates]},
                )
            prop = s.get(Property, match.bbl)
            assert prop is not None
        return PropertyRecord(
            bbl=prop.bbl,
            address=prop.address,
            zipcode=prop.zipcode,
            bldg_class=prop.bldg_class,
            owner_name=prop.owner_name,
            bldg_area=prop.bldg_area,
            office_area=prop.office_area,
            num_floors=prop.num_floors,
            year_built=prop.year_built,
            lat=prop.lat,
            lon=prop.lon,
        )
