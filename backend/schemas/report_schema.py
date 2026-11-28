"""
=========================================
Neuralyn AI
report_schema.py

Phase 8 — Long-form Research Reports & Export Schemas

Author: Ishan Kumar
=========================================
"""

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


ReportStatus = Literal["pending", "generating", "completed", "partial", "failed"]


class ReportSection(BaseModel):
    key: str
    title: str
    content: str
    subsections: list[dict[str, str]] = Field(default_factory=list)
    claims_cited: list[str] = Field(default_factory=list)
    sources_cited: list[str] = Field(default_factory=list)


class ReportSourceReference(BaseModel):
    source_id: str
    title: str
    url: str | None = None
    domain: str | None = None
    snippet: str | None = None
    position: int = 1


class LongFormResearchReport(BaseModel):
    report_id: str
    session_id: str
    plan_id: str
    execution_id: str | None = None
    execution_generation: int = 0
    conversation_id: int | None = None
    project_id: int | None = None
    title: str
    research_question: str
    status: ReportStatus = "completed"
    is_partial: bool = False
    generated_at: datetime
    executive_summary: str
    sections: list[ReportSection] = Field(default_factory=list)
    references: list[ReportSourceReference] = Field(default_factory=list)
    evidence_coverage: float | None = None
    supported_claim_count: int = 0
    unsupported_claim_count: int = 0
    conflicting_claim_count: int = 0
    uncertain_claim_count: int = 0
    iteration_count: int = 1
    limitations: list[str] = Field(default_factory=list)


class ReportSummaryResponse(BaseModel):
    report_id: str
    session_id: str
    plan_id: str
    execution_generation: int
    title: str
    research_question: str
    status: ReportStatus
    is_partial: bool
    summary: str
    created_at: datetime
    updated_at: datetime


class GenerateReportRequest(BaseModel):
    plan_id: str
    title: str | None = None
    include_appendix: bool = True
