"""Generate synthetic Manhattan office lease documents with gold labels.

Real lease comps are not public, so extraction is evaluated on generated documents:
  * 4 PDF templates: formal lease, term sheet, monthly-rent lease with dollar TI allowance,
    and a lease with a later amendment that changes the rent
  * broker-style emails ("Signed 12k RSF on 18th fl at $78 gross, 10 yrs, 9 mo free")
  * held-out formats the regex baseline never saw: a letter of intent and an OCR-noisy scan
  * adversarial cases where free rent and/or TI are absent (correct answer: not found)

Gold values go to evals/datasets/lease_gold.jsonl. Deterministic for a given --seed.
Run: python scripts/generate_leases.py --n 150
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from datetime import date
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
NUM_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    15: "fifteen",
    18: "eighteen",
    24: "twenty-four",
}
ORD = {
    2: "second",
    3: "third",
    4: "fourth",
    5: "fifth",
    6: "sixth",
    7: "seventh",
    8: "eighth",
    9: "ninth",
    10: "tenth",
    11: "eleventh",
    12: "twelfth",
    14: "fourteenth",
    15: "fifteenth",
    16: "sixteenth",
    17: "seventeenth",
    18: "eighteenth",
    19: "nineteenth",
    20: "twentieth",
    21: "twenty-first",
    22: "twenty-second",
    23: "twenty-third",
    24: "twenty-fourth",
    25: "twenty-fifth",
}
TENANT_A = [
    "Brightwave",
    "Kestrel",
    "Northfield",
    "Lumen",
    "Arbor",
    "Quantis",
    "Halcyon",
    "Vantage",
    "Corvid",
    "Silverline",
    "Tessera",
    "Meridian",
    "Orchard",
    "Pioneer",
    "Redwood",
    "Solstice",
    "Trident",
    "Ultramarine",
]
TENANT_B = [
    "Analytics",
    "Capital Partners",
    "Health",
    "Media Group",
    "Legal LLP",
    "Advisors",
    "Labs",
    "Securities",
    "Design Studio",
    "Insurance Services",
    "Robotics",
    "Foods",
    "Software Inc.",
    "Architects PC",
]
LANDLORDS = ["Owner LLC", "Fee Owner LLC", "Property LLC"]
BOILERPLATE = [
    "Tenant shall use the Premises for general, administrative and executive offices and for no other purpose.",
    "Tenant shall not assign this Lease or sublet all or any part of the Premises without Landlord's prior written consent, which consent shall not be unreasonably withheld.",
    "Landlord shall furnish passenger elevator service, heat and air conditioning during business hours on business days.",
    "Tenant shall maintain commercial general liability insurance with limits of not less than $5,000,000 per occurrence.",
    "All notices under this Lease shall be in writing and sent by nationally recognized overnight courier.",
    "This Lease shall be governed by the laws of the State of New York.",
    "Tenant shall deposit with Landlord a security deposit in the form of an unconditional letter of credit.",
]


def title(s: str) -> str:
    """Title-case an address without producing '52Nd'."""
    return re.sub(r"(\d)(St|Nd|Rd|Th)\b", lambda m: m.group(1) + m.group(2).lower(), s.title())


def words(n: int) -> str:
    return NUM_WORDS.get(n, str(n))


def long_date(d: date) -> str:
    return d.strftime("%B %-d, %Y")


def alt_address(addr: str, rng: random.Random) -> str:
    a = title(addr)
    if rng.random() < 0.4:
        a = a.replace("Avenue", "Ave.").replace("Street", "St.")
    return a


def pdf(path: Path, pages: list[list[str]]) -> None:
    styles = getSampleStyleSheet()
    story = []
    for i, paras in enumerate(pages):
        for j, p in enumerate(paras):
            story.append(Paragraph(p, styles["Title"] if (i == 0 and j == 0) else styles["BodyText"]))
            story.append(Spacer(1, 8))
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=LETTER, title=path.stem).build(story)


def make_deal(rng: random.Random, prop: dict) -> dict:
    floors = int(prop["num_floors"])
    floor = rng.randint(2, min(floors, 25))
    plate = int(prop["bldg_area"]) // floors
    rsf = int(round(plate * rng.choice([0.25, 0.4, 0.5, 0.75, 1.0]), -2))
    psf = round(rng.uniform(58, 135) * 4) / 4
    years = rng.choice([3, 5, 7, 10, 10, 12, 15])
    free = rng.choice([0, 2, 3, 4, 6, 6, 8, 9, 10, 12]) if years >= 5 else rng.choice([0, 1, 2, 3])
    ti = (
        float(rng.choice([0, 25, 40, 50, 60, 75, 85, 100, 110, 125]))
        if years >= 5
        else float(rng.choice([0, 10, 15, 20]))
    )
    comm = date(rng.randint(2022, 2026), rng.randint(1, 12), 1)
    return {
        "tenant": f"{rng.choice(TENANT_A)} {rng.choice(TENANT_B)}",
        "address": title(prop["address"]),
        "bbl": prop["bbl"],
        "zip": prop["zipcode"],
        "floor": floor,
        "rentable_sf": rsf,
        "base_rent_psf": psf,
        "term_months": years * 12,
        "years": years,
        "free_rent_months": float(free),
        "ti_allowance_psf": ti,
        "lease_type": rng.choice(["gross", "gross", "net", "modified gross"]),
        "commencement_date": comm.isoformat(),
        "comm": comm,
        "landlord": f"{prop['address'].split()[0]} {title(prop['address'].split()[1])} {rng.choice(LANDLORDS)}",
    }


def free_clause(d: dict, style: int) -> str:
    n = int(d["free_rent_months"])
    if n == 0:
        return "FREE RENT. Tenant shall not be entitled to any abatement of Base Rent. The free rent period is zero (0) months."
    return [
        f"FREE RENT. Base Rent shall be abated for the first {words(n)} ({n}) months of the Term.",
        f"RENT ABATEMENT. Provided Tenant is not in default, Tenant shall receive {n} months of free rent commencing on the Commencement Date.",
    ][style % 2]


def ti_clause(d: dict, style: int) -> str:
    ti = d["ti_allowance_psf"]
    if ti == 0:
        return 'TENANT IMPROVEMENTS. Tenant accepts the Premises in its "as is" condition and Landlord shall provide no tenant improvement allowance ($0.00 per rentable square foot).'
    if style == 1:
        total = ti * d["rentable_sf"]
        return (
            f"WORK LETTER. Landlord shall provide a tenant improvement allowance in the amount of ${total:,.2f} "
            f'(the "Allowance") for Tenant\'s initial alterations to the Premises.'
        )
    return (
        f"TENANT IMPROVEMENT ALLOWANCE. Landlord shall contribute ${ti:,.2f} per rentable square foot "
        f'(the "TI Allowance") toward the cost of Tenant\'s initial improvements.'
    )


def type_clause(d: dict) -> str:
    return {
        "gross": "OPERATING EXPENSES. This is a gross lease; Base Rent includes Tenant's share of real estate taxes and operating expenses over the base year.",
        "net": "OPERATING EXPENSES. This is a net lease; in addition to Base Rent, Tenant shall pay its proportionate share of all real estate taxes and operating expenses.",
        "modified gross": "OPERATING EXPENSES. This is a modified gross lease; Tenant pays electricity and its share of increases in operating expenses.",
    }[d["lease_type"]]


def formal(d: dict, rng: random.Random, drop: set[str]) -> list[list[str]]:
    annual = d["base_rent_psf"] * d["rentable_sf"]
    p1 = [
        "LEASE AGREEMENT",
        f'THIS LEASE is made as of {long_date(d["comm"].replace(day=1))} between {d["landlord"]} ("Landlord") and '
        f'{d["tenant"]} ("Tenant").',
        f"1. PREMISES. Landlord hereby leases to Tenant the entire {ORD.get(d['floor'], str(d['floor']) + 'th')} floor "
        f'(the "Premises") of the building located at {alt_address(d["address"], rng)}, New York, New York {d["zip"]}, '
        f"containing approximately {d['rentable_sf']:,} rentable square feet.",
        rng.choice(BOILERPLATE),
        rng.choice(BOILERPLATE),
    ]
    p2 = [
        f"2. TERM. The term of this Lease shall be {words(d['years'])} ({d['years']}) years commencing on "
        f'{long_date(d["comm"])} (the "Commencement Date").',
        f"3. BASE RENT. Tenant shall pay annual base rent of ${annual:,.2f}, payable in equal monthly installments, "
        f"which equals ${d['base_rent_psf']:,.2f} per rentable square foot per annum.",
        type_clause(d),
        rng.choice(BOILERPLATE),
    ]
    p3 = [rng.choice(BOILERPLATE)]
    if "free" not in drop:
        p3.insert(0, "4. " + free_clause(d, 0))
    if "ti" not in drop:
        p3.insert(1, "5. " + ti_clause(d, 0))
    p3.append(
        f"IN WITNESS WHEREOF, the parties have executed this Lease. LANDLORD: {d['landlord']}. TENANT: {d['tenant']}."
    )
    return [p1, p2, p3]


def term_sheet(d: dict, rng: random.Random, drop: set[str]) -> list[list[str]]:
    lines = [
        "SUMMARY OF LEASE TERMS",
        f"Tenant: {d['tenant']}",
        f"Landlord: {d['landlord']}",
        f"Premises: Floor {d['floor']}, {alt_address(d['address'], rng)}, New York, NY {d['zip']}",
        f"Rentable Area: {d['rentable_sf']:,} RSF",
        f"Base Rent: ${d['base_rent_psf']:,.2f} per RSF per annum, {d['lease_type']}",
        f"Lease Term: {d['term_months']} months",
        f"Commencement Date: {d['comm'].strftime('%m/%d/%Y')}",
    ]
    if "free" not in drop:
        lines.append(f"Free Rent: {int(d['free_rent_months'])} months")
    if "ti" not in drop:
        lines.append(f"TI Allowance: ${d['ti_allowance_psf']:,.2f} per RSF")
    lines.append("This summary is non-binding and subject to a fully executed lease.")
    return [lines]


def monthly(d: dict, rng: random.Random, drop: set[str]) -> list[list[str]]:
    mo = d["base_rent_psf"] * d["rentable_sf"] / 12
    p1 = [
        "AGREEMENT OF LEASE",
        f"PARTIES. {d['landlord']}, as landlord, and {d['tenant']}, as tenant.",
        f"DEMISED PREMISES. A portion of the {ORD.get(d['floor'], str(d['floor']) + 'th')} floor known as Suite "
        f"{d['floor']}00 in the building at {alt_address(d['address'], rng)}, New York, New York, which the parties "
        f"stipulate contains {d['rentable_sf']:,} rentable square feet.",
        f"LEASE TERM. The Term shall be {d['term_months']} months, beginning on the Commencement Date of {long_date(d['comm'])}.",
    ]
    p2 = [
        f"FIXED RENT. Tenant shall pay fixed rent of ${mo:,.2f} per month, in advance on the first day of each month.",
        type_clause(d),
        rng.choice(BOILERPLATE),
    ]
    if "free" not in drop:
        p2.append(free_clause(d, 1))
    if "ti" not in drop:
        p2.append(ti_clause(d, 1))
    p2.append(rng.choice(BOILERPLATE))
    return [p1, p2]


def amended(d: dict, rng: random.Random, drop: set[str]) -> list[list[str]]:
    original = round(d["base_rent_psf"] - rng.choice([3, 4.5, 5, 6, 7.25]), 2)
    pages = formal({**d, "base_rent_psf": original}, rng, drop)
    pages.append(
        [
            "FIRST AMENDMENT TO LEASE",
            f"Landlord and Tenant agree that, effective as of the Commencement Date, Section 3 of the Lease is amended "
            f"and the Base Rent is hereby amended to ${d['base_rent_psf']:,.2f} per rentable square foot per annum. "
            f"Except as amended hereby, the Lease remains in full force and effect.",
        ]
    )
    return pages


def loi(d: dict, rng: random.Random, drop: set[str]) -> list[list[str]]:
    """Held-out format: letter of intent with different wording (not used to write the regex baseline)."""
    extra = rng.choice([0, 0, 3, 6])
    d["term_months"] = d["years"] * 12 + extra
    term = f"{words(d['years']).title()} ({d['years']}) years" + (
        f" and {words(extra)} ({extra}) months" if extra else ""
    )
    lt = {"gross": "full service gross", "net": "triple net", "modified gross": "modified gross"}[
        d["lease_type"]
    ]
    lines = [
        "LETTER OF INTENT",
        f"Re: Proposed lease at {alt_address(d['address'], rng)}, Manhattan",
        f'On behalf of {d["tenant"]} (the "Proposed Tenant"), we submit the following proposal.',
        f"Space: approximately {d['rentable_sf']:,} square feet of rentable area on the {d['floor']}th floor.",
        f"Rental Rate: ${d['base_rent_psf']:,.2f} per RSF per year, {lt}.",
        f"Duration: {term}, to commence {long_date(d['comm'])}.",
    ]
    conc = []
    if "free" not in drop:
        n = int(d["free_rent_months"])
        conc.append(f"{words(n)} ({n}) months of base rent abatement" if n else "no rent abatement")
    if "ti" not in drop:
        ti = d["ti_allowance_psf"]
        conc.append(f"an improvement allowance of ${ti:,.2f} per RSF" if ti else "no improvement allowance")
    if conc:
        lines.append("Concessions: Landlord will grant " + " and ".join(conc) + ".")
    lines.append("This letter is not binding on either party.")
    return [lines]


OCR_SWAPS = {"o": "0", "l": "1", "e": "c", "i": "l", "S": "5"}


def ocr_noise(text: str, rng: random.Random) -> str:
    """Make text look OCR'd from a scan: abbreviations, letter swaps in words (never in numbers)."""
    text = text.replace(
        "rentable square feet", rng.choice(["rentable sq. ft.", "rentable square feet", "RSF"])
    )
    text = text.replace("per annum", rng.choice(["per annum", "p.a.", "per year"]))
    out = []
    for w in text.split(" "):
        if not any(ch.isdigit() for ch in w) and len(w) > 3 and rng.random() < 0.08:
            i = rng.randrange(len(w))
            w = w[:i] + OCR_SWAPS.get(w[i], w[i]) + w[i + 1 :]
        out.append(w)
    return " ".join(out)


def scanned(d: dict, rng: random.Random, drop: set[str]) -> list[list[str]]:
    """Held-out format: the formal lease after a noisy scan + OCR."""
    return [[p if j == 0 else ocr_noise(p, rng) for j, p in enumerate(page)] for page in formal(d, rng, drop)]


def email(d: dict, rng: random.Random, drop: set[str]) -> str:
    k = d["rentable_sf"] / 1000
    size = f"{k:.1f}k RSF" if k % 1 else f"{int(k)}k RSF"
    if rng.random() < 0.5:
        size = f"{d['rentable_sf']:,} RSF"
    parts = [f"${d['base_rent_psf']:g} {d['lease_type']}", f"{d['years']} yrs"]
    if "free" not in drop:
        parts.append(f"{int(d['free_rent_months'])} mo free")
    if "ti" not in drop:
        parts.append(f"${d['ti_allowance_psf']:g} TI")
    short = d["address"].replace("Avenue", "Ave").replace("Street", "St")
    return (
        f"Subject: Deal signed - {d['tenant']} at {short}\nFrom: broker@example.com\n\n"
        f"Team - quick one. {d['tenant']} signed {size} on the {d['floor']}th fl at {short}. "
        f"{', '.join(parts)}. Commencing {d['comm'].strftime('%-m/%-d/%Y')}.\n"
        f"Let me know if you need the full lease.\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "data" / "generated" / "leases"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    props = list(csv.DictReader((ROOT / "data" / "sample" / "properties.csv").open()))
    templates = ["formal", "term_sheet", "monthly", "amended", "email", "loi", "scanned"]
    gold = []
    for i in range(args.n):
        d = make_deal(rng, rng.choice(props))
        tpl = templates[i % len(templates)]
        drop: set[str] = set()
        if i % 7 == 3 or i % 11 == 5:  # ~30 adversarial docs out of 150
            drop = rng.choice([{"free"}, {"ti"}, {"free", "ti"}])
        name = f"lease_{i:03d}"
        if tpl == "email":
            path = out / f"{name}.txt"
            path.write_text(email(d, rng, drop))
        else:
            path = out / f"{name}.pdf"
            pages = {
                "formal": formal,
                "term_sheet": term_sheet,
                "monthly": monthly,
                "amended": amended,
                "loi": loi,
                "scanned": scanned,
            }[tpl](d, rng, drop)
            pdf(path, pages)
        fields = {
            k: d[k]
            for k in [
                "tenant",
                "address",
                "bbl",
                "rentable_sf",
                "base_rent_psf",
                "term_months",
                "free_rent_months",
                "ti_allowance_psf",
                "lease_type",
                "commencement_date",
            ]
        }
        fields["floor"] = str(d["floor"])
        if "free" in drop:
            fields["free_rent_months"] = None
        if "ti" in drop:
            fields["ti_allowance_psf"] = None
        if tpl == "email":
            fields["lease_type"] = d["lease_type"]
        gold.append(
            {
                "id": name,
                "file": str(path.relative_to(ROOT)),
                "template": tpl,
                "split": "eval" if i % 3 else "dev",
                "held_out_format": tpl in {"loi", "scanned"},
                "adversarial": sorted(drop),
                "gold": fields,
            }
        )
    gold_path = ROOT / "evals" / "datasets" / "lease_gold.jsonl"
    gold_path.write_text("".join(json.dumps(g) + "\n" for g in gold))
    n_eval = sum(g["split"] == "eval" for g in gold)
    n_adv = sum(bool(g["adversarial"]) for g in gold)
    print(
        f"wrote {len(gold)} documents to {out} ({n_eval} eval, {len(gold) - n_eval} dev, {n_adv} adversarial)"
    )


if __name__ == "__main__":
    main()
