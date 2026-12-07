from datetime import date

import pytest

from cre import normalize as n
from cre.citations import quote_on_page, value_in_quote


@pytest.mark.parametrize(
    "raw,rsf,expected",
    [
        ("$78.00 per rentable square foot per annum", 10000, 78.0),
        ("$65,000.00 per month", 10000, 78.0),  # monthly total -> annual PSF
        ("$780,000.00", 10000, 78.0),  # annual total
        ("$6.50 per RSF per month", 10000, 78.0),  # monthly PSF
        ("$78", 10000, 78.0),  # broker email shorthand
    ],
)
def test_base_rent_units(raw, rsf, expected):
    assert n.base_rent_psf(raw, rsf) == expected


def test_months_and_sf():
    assert n.months("ten (10) years") == 120
    assert n.months("60 months") == 60
    assert n.months("9 mo") == 9
    assert n.months("zero (0) months") == 0
    assert n.square_feet("12k RSF") == 12000
    assert n.square_feet("7.5k RSF") == 7500
    assert n.square_feet("29,200 rentable square feet") == 29200


def test_ti_dates_floor_type():
    assert n.ti_psf("$750,000.00", 10000) == 75.0
    assert n.ti_psf("$60.00 per rentable square foot", 10000) == 60.0
    assert n.parse_date("March 1, 2025") == date(2025, 3, 1)
    assert n.parse_date("3/1/2025") == date(2025, 3, 1)
    assert n.floor("the entire twenty-first floor") == "21"
    assert n.floor("16th fl") == "16"
    assert n.lease_type("triple net") == "net"


def test_net_effective_rent():
    # 10 yrs at $80, 6 months free, $60 TI -> (800 - 40 - 60) / 10 = 70
    assert n.net_effective_rent(80.0, 120, 6, 60) == 70.0


def test_citation_checks():
    page = "3. BASE RENT. Tenant shall pay\nannual base rent of $1,600,000.00, which equals $80.00 per rentable square foot."
    assert quote_on_page("which equals $80.00 per rentable square foot", page)
    assert quote_on_page("annual base rent of $1,600,000.00", page)  # spans a line break
    assert not quote_on_page("which equals $95.00 per rentable square foot", page)
    assert value_in_quote("$80.00", "which equals $80.00 per rentable square foot")
    assert not value_in_quote("$95.00", "which equals $80.00 per rentable square foot")
