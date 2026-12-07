import pytest

from cre.models import ToolError
from cre.tools.address import match_address, normalize_address
from cre.tools.properties import lookup_property


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("350 Fifth Avenue, New York, NY 10118", "350 5TH AVE"),
        ("1211 Avenue of the Americas, 12th Floor", "1211 6TH AVE"),
        ("11 W. 42nd St", "11 W 42ND ST"),
        ("One Penn Plaza Suite 400", "1 PENN PLZ"),
        ("718 Park Ave. South, New York, NY", "718 PARK AVE S"),
    ],
)
def test_normalize(raw, expected):
    assert normalize_address(raw) == expected


def test_exact_and_variant_match():
    m = match_address("1310 Park Ave., New York, NY")
    assert m.bbl == "1012000036" and m.confidence == 1.0


def test_low_confidence_returns_candidates_not_a_guess():
    m = match_address("99999 Nowhere Boulevard")
    assert m.bbl is None
    assert m.candidates and m.confidence < 0.85


def test_lookup_property_by_bbl_and_ambiguous():
    assert lookup_property("1012000036").address == "1310 PARK AVENUE"
    with pytest.raises(ToolError) as exc:
        lookup_property("99999 Nowhere Boulevard")
    assert exc.value.code == "AMBIGUOUS"
