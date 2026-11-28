"""
=========================================
Neuralyn AI
sufficiency_schema.py

Phase 7 — Iterative Research & Dispute Resolution
Sufficiency Assessment and Follow-up Planning Schemas

Author: Ishan Kumar
=========================================
"""

from typing import Literal
from pydantic import BaseModel, Field


SufficiencyVerdict = Literal[
    "sufficient",
    "insufficient",
    "conflicting",
    "requires_verification",
    "iteration_exhausted",
]


class EvidenceGap(BaseModel):
    gap_id: str
    description: str
    unresolved_claim_id: str | None = None
    gap_type: Literal["missing_evidence", "contradiction", "uncertainty", "unaddressed_criticism"] = "missing_evidence"
    severity: Literal["critical", "moderate", "minor"] = "critical"


class FollowUpTaskSpec(BaseModel):
    task_id: str = Field(min_length=1, max_length=64)
    objective: str = Field(min_length=1, max_length=2000)
    search_query: str = Field(min_length=1, max_length=1000)
    unresolved_claim_or_question: str
    evidence_gap_id: str | None = None
    expected_evidence: str
    dependencies: list[str] = Field(default_factory=list)


class ResearchSufficiencyAssessment(BaseModel):
    verdict: SufficiencyVerdict
    is_sufficient: bool
    summary: str
    identified_gaps: list[EvidenceGap] = Field(default_factory=list)
    follow_up_tasks: list[FollowUpTaskSpec] = Field(default_factory=list)
    termination_reason: str | None = None


class IterationStateSummary(BaseModel):
    iteration_number: int = Field(ge=1)
    verdict: SufficiencyVerdict
    new_tasks_executed: list[str] = Field(default_factory=list)
    new_sources_count: int = 0
    resolved_disputes: list[str] = Field(default_factory=list)
    remaining_disputes: list[str] = Field(default_factory=list)
    summary: str
