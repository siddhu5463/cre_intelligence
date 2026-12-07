"""Domain models shared by tools, agents, API and evals."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Pointer to the exact text that supports a value."""

    doc_id: str
    page: int = Field(description="1-based page number")
    quote: str = Field(description="Exact text copied from the page")
    verified: bool = False


class FieldExtraction(BaseModel):
    """One field as the extractor read it: raw value plus where it came from."""

    value: str | None = Field(None, description="Value exactly as written in the document; null if absent")
    page: int | None = Field(None, description="1-based page the value was read from")
    quote: str | None = Field(None, description="Short exact quote from that page that contains the value")


class LeaseExtraction(BaseModel):
    """Structured output the extractor (LLM or offline) must return."""

    tenant_name: FieldExtraction = Field(default_factory=FieldExtraction)
    premises_address: FieldExtraction = Field(default_factory=FieldExtraction)
    floor: FieldExtraction = Field(default_factory=FieldExtraction)
    rentable_square_feet: FieldExtraction = Field(default_factory=FieldExtraction)
    base_rent: FieldExtraction = Field(default_factory=FieldExtraction)
    lease_term: FieldExtraction = Field(default_factory=FieldExtraction)
    free_rent: FieldExtraction = Field(default_factory=FieldExtraction)
    ti_allowance: FieldExtraction = Field(default_factory=FieldExtraction)
    lease_type: FieldExtraction = Field(default_factory=FieldExtraction)
    commencement_date: FieldExtraction = Field(default_factory=FieldExtraction)

    def fields(self) -> dict[str, FieldExtraction]:
        return {name: getattr(self, name) for name in type(self).model_fields}


LEASE_FIELDS = list(LeaseExtraction.model_fields)


class LeaseComp(BaseModel):
    """Normalized lease comp. Numbers are computed in code, never by the LLM."""

    tenant: str | None = None
    address: str | None = None
    bbl: str | None = None
    floor: str | None = None
    rentable_sf: int | None = None
    base_rent_psf: float | None = Field(None, description="Annual base rent per rentable square foot")
    term_months: int | None = None
    free_rent_months: float | None = None
    ti_allowance_psf: float | None = None
    lease_type: str | None = None
    commencement_date: date | None = None
    net_effective_rent_psf: float | None = None
    citations: dict[str, Citation] = Field(default_factory=dict)


class OwnershipHop(BaseModel):
    entity: str
    relation: str = Field(description="e.g. deed grantee, managing member, subsidiary of")
    source: str = Field(description="Document id or URL that supports this hop")
    quote: str | None = None


class OwnershipChain(BaseModel):
    bbl: str | None = None
    address: str | None = None
    hops: list[OwnershipHop] = Field(default_factory=list)
    parent_company: str | None = None
    conflict: bool = False
    notes: str | None = None


class JobType(StrEnum):
    LEASE_EXTRACTION = "lease_extraction"
    OWNERSHIP_RESEARCH = "ownership_research"
    DATA_QUALITY = "data_quality"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    SUCCEEDED = "succeeded"
    REJECTED = "rejected"
    FAILED = "failed"


class ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    APPLIED = "applied"


class ToolErrorCode(StrEnum):
    NOT_FOUND = "NOT_FOUND"
    AMBIGUOUS = "AMBIGUOUS"
    RATE_LIMITED = "RATE_LIMITED"
    INVALID_INPUT = "INVALID_INPUT"
    FORBIDDEN = "FORBIDDEN"


class ToolError(Exception):
    """Typed tool error the graphs handle with retries or escalation."""

    def __init__(self, code: ToolErrorCode, message: str, details: dict[str, Any] | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code.value, "message": self.message, "details": self.details}
