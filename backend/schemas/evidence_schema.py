from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, HttpUrl


class SourceEvidence(BaseModel):
    source_id: str = "legacy"
    title: str = "Untitled source"
    url: HttpUrl | None = None
    snippet: str = Field(default="", max_length=2400, validation_alias=AliasChoices("snippet", "content"))
    position: int = Field(default=1, ge=1)
    relevance_score: float | None = None


class ResearchClaim(BaseModel):
    claim_id: str
    claim: str
    source_ids: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    summary: str
    claims: list[ResearchClaim] = Field(default_factory=list)


class FactCheckFinding(BaseModel):
    claim_id: str
    claim: str
    verdict: Literal["supported", "unsupported", "conflicting", "uncertain"]
    source_ids: list[str] = Field(default_factory=list)
    rationale: str


class FactCheckReport(BaseModel):
    findings: list[FactCheckFinding] = Field(default_factory=list)


class DecisionPlan(BaseModel):
    selected_claim_ids: list[str] = Field(default_factory=list)


class ClaimCitation(BaseModel):
    claim_id: str
    claim: str
    source_ids: list[str] = Field(default_factory=list)
    sources: list[SourceEvidence] = Field(default_factory=list)
    verdict: Literal["supported", "conflicting", "uncertain"] = "supported"
    uncertainty: str | None = None