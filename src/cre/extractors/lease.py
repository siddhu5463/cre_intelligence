"""Lease field extractors.

* ClaudeLeaseExtractor: structured output (Pydantic schema) through the Anthropic API or Bedrock.
* HeuristicLeaseExtractor: an offline regex baseline used when no LLM is configured, in tests,
  and as the floor the LLM has to beat in evals. It was written against the dev split.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from cre.agents_spec import AgentSpec, load_prompt
from cre.llm import Usage, parse_structured
from cre.models import FieldExtraction, LeaseExtraction
from cre.parsing import Page

FLAGS = re.I


@dataclass
class Rule:
    pattern: str
    priority: int = 0


RULES: dict[str, list[Rule]] = {
    "tenant_name": [
        Rule(r'and\s+([A-Z][^"()]+?)\s*\(\s*"Tenant"\s*\)'),
        Rule(r"\bTenant:\s*([^\n]+?)(?=\s+Landlord:|\n|$)"),
        Rule(r",\s*as landlord, and\s+(.+?),\s+as tenant"),
        Rule(r"quick one\.\s+(.+?)\s+signed\b"),
    ],
    "premises_address": [
        Rule(r"located at\s+(.+?),\s*New York"),
        Rule(r"Premises:\s*(?:Floor\s*\d+,\s*)?(.+?),\s*New York"),
        Rule(r"in the building at\s+(.+?),\s*New York"),
        Rule(r"\bfl(?:oor)?\s+at\s+(\d+\s+.+?)\.\s"),
    ],
    "floor": [
        Rule(r"the entire\s+([\w-]+)\s+floor"),
        Rule(r"Premises:\s*(Floor\s+\d+)"),
        Rule(r"of the\s+([\w-]+)\s+floor known as"),
        Rule(r"on the\s+(\d+(?:st|nd|rd|th)\s+fl)\b"),
    ],
    "rentable_square_feet": [
        Rule(r"(?:containing approximately|contains)\s+([\d,]+\s+rentable square feet)"),
        Rule(r"Rentable Area:\s*([\d,]+\s*RSF)"),
        Rule(r"signed\s+([\d.,]+k?\s*RSF)"),
    ],
    "base_rent": [
        Rule(r"amended to\s+(\$[\d,.]+\s+per rentable square foot per annum)", 3),
        Rule(r"which equals\s+(\$[\d,.]+\s+per rentable square foot per annum)", 2),
        Rule(r"Base Rent:\s*(\$[\d,.]+\s+per RSF per annum)", 2),
        Rule(r"fixed rent of\s+(\$[\d,.]+\s+per month)", 1),
        Rule(r"(\$[\d,.]+)\s+(?:modified gross|gross|net|full service)\b", 1),
        Rule(r"annual base rent of\s+(\$[\d,.]+\d)", 0),
    ],
    "lease_term": [
        Rule(r"term of this Lease shall be\s+([\w-]+\s+\(\d+\)\s+years)"),
        Rule(r"Lease Term:\s*(\d+\s+months)"),
        Rule(r"Term shall be\s+(\d+\s+months)"),
        Rule(r"\b(\d+\s+yrs?)\b"),
    ],
    "free_rent": [
        Rule(r"abated for the first\s+([\w-]+\s+\(\d+\)\s+months)"),
        Rule(r"receive\s+(\d+\s+months)\s+of free rent"),
        Rule(r"Free Rent:\s*(\d+\s+months)"),
        Rule(r"free rent period is\s+([\w-]+\s+\(\d+\)\s+months)"),
        Rule(r"\b(\d+\s+mo)\s+free\b"),
    ],
    "ti_allowance": [
        Rule(r"contribute\s+(\$[\d,.]+\s+per rentable square foot)"),
        Rule(r"allowance in the amount of\s+(\$[\d,.]+\d)"),
        Rule(r"TI Allowance:\s*(\$[\d,.]+\s+per RSF)"),
        Rule(r"no tenant improvement allowance\s*\((\$[\d,.]+\s+per rentable square foot)\)"),
        Rule(r"(\$[\d,.]+)\s+TI\b"),
    ],
    "lease_type": [
        Rule(r"This is a\s+(modified gross|gross|net|full service)\s+lease"),
        Rule(r"per RSF per annum,\s*(modified gross|gross|net|full service)"),
        Rule(r"\$[\d,.]+\s+(modified gross|gross|net|full service)\b"),
    ],
    "commencement_date": [
        Rule(r"commencing on\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})"),
        Rule(r"Commencement Date of\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})"),
        Rule(r"Commencement Date:\s*(\d{1,2}/\d{1,2}/\d{4})"),
        Rule(r"Commencing\s+(\d{1,2}/\d{1,2}/\d{4})"),
    ],
}


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


class HeuristicLeaseExtractor:
    name = "heuristic"
    prompt_version = "regex-v1"

    def extract(
        self, pages: list[Page], usage: Usage, feedback: str | None = None, only: list[str] | None = None
    ) -> LeaseExtraction:
        result = LeaseExtraction()
        for fname, rules in RULES.items():
            if only and fname not in only:
                continue
            cands: list[tuple[int, int, int, FieldExtraction]] = []
            for page in pages:
                text = _flat(page.text)
                for idx, rule in enumerate(rules):
                    for m in re.finditer(rule.pattern, text, FLAGS):
                        value = m.group(1).strip().rstrip(".,;")
                        fe = FieldExtraction(value=value, page=page.page, quote=m.group(0).strip())
                        # highest priority, then earliest page, then rule order
                        cands.append((rule.priority, -page.page, -idx, fe))
            best = max(cands, key=lambda c: c[:3]) if cands else None
            if best is not None:
                setattr(result, fname, best[3])
        return result


class ClaudeLeaseExtractor:
    name = "claude"

    def __init__(self, spec: AgentSpec):
        self.spec = spec
        self.prompt_version, self.system = load_prompt(spec.prompt, spec.prompt_label)

    def extract(
        self, pages: list[Page], usage: Usage, feedback: str | None = None, only: list[str] | None = None
    ) -> LeaseExtraction:
        doc = "\n\n".join(f"=== Page {p.page} ===\n{p.text}" for p in pages)
        user = f"<document>\n{doc}\n</document>\n\nExtract the lease comp fields."
        if feedback:
            user += (
                f"\n\nA code check rejected part of your previous answer:\n{feedback}\n"
                "Re-read the cited pages and correct those fields. Copy quotes verbatim."
            )
        return parse_structured(
            model=self.spec.model,
            system=self.system,
            user=user,
            output=LeaseExtraction,
            usage=usage,
            effort=self.spec.effort,
        )


Extractor = HeuristicLeaseExtractor | ClaudeLeaseExtractor


def get_extractor(spec: AgentSpec, provider: str) -> Extractor:
    return HeuristicLeaseExtractor() if provider == "heuristic" else ClaudeLeaseExtractor(spec)


Factory = Callable[[AgentSpec, str], Extractor]
