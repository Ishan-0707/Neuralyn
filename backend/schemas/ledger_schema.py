"""
=========================================
Neuralyn AI
ledger_schema.py

Phase 5 — Evidence Ledger Foundation, Provenance Graph & Stage 4 Schemas
Pydantic schemas for evidence sources, records, claims, relationships,
decisions, integrity validation, and provenance retrieval.

Author: Ishan Kumar
=========================================
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# EvidenceSource schemas
# ---------------------------------------------------------------------------

KeyType = Literal["url", "title_domain"]


class EvidenceSourceCreate(BaseModel):
    """Input to register (or look up) a canonical source."""
    original_url: str | None = None
    title: str = Field(default="Untitled source", max_length=300)
    domain: str | None = Field(default=None, max_length=253)
    relevance_score: float | None = None


class EvidenceSourceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    source_key: str
    key_type: KeyType
    original_url: str | None
    title: str
    domain: str | None
    relevance_score: float | None
    created_at: datetime


# ---------------------------------------------------------------------------
# EvidenceRecord schemas
# ---------------------------------------------------------------------------

class EvidenceRecordCreate(BaseModel):
    """Input to register one evidence excerpt for a task execution."""
    session_id: str
    plan_id: str
    task_id: str
    source_id: str
    execution_id: str
    execution_generation: int = Field(ge=0)
    snippet: str = Field(default="", max_length=10_000)
    position: int = Field(default=1, ge=1)
    provider: str | None = Field(default=None, max_length=64)


class EvidenceRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    plan_id: str
    task_id: str
    source_id: str
    execution_id: str
    execution_generation: int
    snippet: str
    position: int
    content_hash: str | None
    normalization_version: int
    provider: str | None
    collected_at: datetime


# ---------------------------------------------------------------------------
# Claim schemas
# ---------------------------------------------------------------------------

ClaimType = Literal["factual", "analytical", "verification"]
VerificationState = Literal[
    "unverified", "supported", "unsupported", "conflicting", "uncertain"
]
OriginatingAgent = Literal[
    "Research Agent",
    "Analysis Agent",
    "Critic Agent",
    "Analysis Agent Defense",
    "Fact Checker Agent",
    "Decision Agent",
]


class ClaimCreate(BaseModel):
    """Input to persist a new claim from any agent."""
    external_claim_id: str | None = Field(default=None, max_length=64)
    idempotency_key: str | None = Field(default=None, max_length=128)
    session_id: str
    plan_id: str
    task_id: str
    execution_id: str
    execution_generation: int = Field(ge=0)
    claim_text: str
    claim_type: ClaimType = "factual"
    originating_agent: OriginatingAgent
    verification_state: VerificationState = "unverified"
    rationale: str | None = None


class ClaimVerificationUpdate(BaseModel):
    """Applied by the Fact Checker or Decision Agent to update verification state."""
    verification_state: VerificationState
    rationale: str | None = None


class ClaimResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    external_claim_id: str | None
    idempotency_key: str | None = None
    session_id: str
    plan_id: str
    task_id: str
    execution_id: str
    execution_generation: int
    claim_text: str
    claim_type: ClaimType
    originating_agent: OriginatingAgent
    verification_state: VerificationState
    rationale: str | None
    created_at: datetime
    verified_at: datetime | None


# ---------------------------------------------------------------------------
# ClaimEvidenceLink schemas
# ---------------------------------------------------------------------------

RelationshipType = Literal[
    "supports",
    "contradicts",
    "qualifies",
    "challenges",
    "verifies",
    "refutes",
    "derived_from",
]


class ClaimEvidenceLinkCreate(BaseModel):
    """Input to record a structured relationship between a claim and an evidence record."""
    claim_id: str
    evidence_record_id: str
    relationship_type: RelationshipType
    agent_role: OriginatingAgent
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    execution_id: str | None = None
    execution_generation: int | None = Field(default=None, ge=0)
    rationale: str | None = None
    metadata_json: dict[str, Any] | None = None


class ClaimEvidenceLinkResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    claim_id: str
    evidence_record_id: str
    relationship_type: RelationshipType
    agent_role: OriginatingAgent
    confidence: float | None
    execution_id: str | None = None
    execution_generation: int | None = None
    rationale: str | None = None
    metadata_json: dict[str, Any] | None = None
    created_at: datetime


# ---------------------------------------------------------------------------
# ClaimRelation schemas (Claim-to-Claim Provenance Graph)
# ---------------------------------------------------------------------------

ClaimRelationType = Literal[
    "derived_from",
    "supports",
    "contradicts",
    "qualifies",
    "challenges",
    "defends",
    "verifies",
    "refutes",
]


class ClaimRelationCreate(BaseModel):
    """Input to record a directed provenance edge between two claims."""
    session_id: str
    plan_id: str
    execution_id: str
    execution_generation: int = Field(ge=0)
    source_claim_id: str
    target_claim_id: str
    relationship_type: ClaimRelationType
    agent_role: OriginatingAgent
    rationale: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    addresses_target: bool | None = None
    metadata_json: dict[str, Any] | None = None


class ClaimRelationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    plan_id: str
    execution_id: str
    execution_generation: int
    source_claim_id: str
    target_claim_id: str
    relationship_type: ClaimRelationType
    agent_role: OriginatingAgent
    rationale: str | None
    confidence: float | None
    addresses_target: bool | None
    metadata_json: dict[str, Any] | None
    created_at: datetime


# ---------------------------------------------------------------------------
# Decision Provenance schemas
# ---------------------------------------------------------------------------

DecisionStatus = Literal["success", "partial", "failed"]
DecisionClaimOutcomeType = Literal["accepted", "rejected", "unresolved", "qualified"]


class DecisionClaimOutcomeInput(BaseModel):
    claim_id: str
    outcome: DecisionClaimOutcomeType
    rationale: str | None = None
    uncertainty_note: str | None = None


class DecisionRecordCreate(BaseModel):
    session_id: str
    plan_id: str
    execution_id: str
    execution_generation: int = Field(ge=0)
    conversation_id: int | None = None
    final_answer: str
    decision_status: DecisionStatus = "success"
    uncertainty_summary: str | None = None
    contradictions_summary: str | None = None
    metadata_json: dict[str, Any] | None = None
    claim_outcomes: list[DecisionClaimOutcomeInput] = Field(default_factory=list)


class DecisionClaimOutcomeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    decision_id: str
    claim_id: str
    outcome: DecisionClaimOutcomeType
    rationale: str | None
    uncertainty_note: str | None
    created_at: datetime


class DecisionRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    plan_id: str
    execution_id: str
    execution_generation: int
    conversation_id: int | None
    final_answer: str
    decision_status: DecisionStatus
    uncertainty_summary: str | None
    contradictions_summary: str | None
    metadata_json: dict[str, Any] | None
    created_at: datetime


# ---------------------------------------------------------------------------
# Stage 4 — Integrity, Retrieval, Diagnostics & Verification schemas
# ---------------------------------------------------------------------------

IssueSeverity = Literal["hard_violation", "recoverable", "warning", "incomplete"]
VerificationStatus = Literal[
    "structurally_valid",
    "incomplete",
    "has_contradictions",
    "has_verification_failures",
    "integrity_violation",
]


class IntegrityIssue(BaseModel):
    severity: IssueSeverity
    code: str
    message: str
    entity_type: str | None = None
    entity_id: str | None = None


class ProvenanceDiagnosticsResponse(BaseModel):
    plan_id: str
    execution_id: str | None = None
    execution_generation: int | None = None
    source_count: int = 0
    evidence_record_count: int = 0
    claim_count: int = 0
    relationship_count: int = 0
    verification_outcome_count: int = 0
    decision_outcome_count: int = 0
    hard_violation_count: int = 0
    recoverable_count: int = 0
    warning_count: int = 0
    incomplete_count: int = 0
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)


class ProvenanceIntegrityResponse(BaseModel):
    plan_id: str
    execution_id: str | None = None
    execution_generation: int | None = None
    verification_status: VerificationStatus
    is_structurally_valid: bool
    has_contradictions: bool
    has_verification_failures: bool
    issues: list[IntegrityIssue] = Field(default_factory=list)
    diagnostics: ProvenanceDiagnosticsResponse


class ProvenanceBundleResponse(BaseModel):
    plan_id: str
    execution_id: str | None = None
    execution_generation: int | None = None
    task_id: str | None = None
    limit: int
    offset: int
    sources: list[EvidenceSourceResponse] = Field(default_factory=list)
    evidence_records: list[EvidenceRecordResponse] = Field(default_factory=list)
    claims: list[ClaimResponse] = Field(default_factory=list)
    evidence_links: list[ClaimEvidenceLinkResponse] = Field(default_factory=list)
    claim_relations: list[ClaimRelationResponse] = Field(default_factory=list)
    decision: DecisionRecordResponse | None = None
    decision_outcomes: list[DecisionClaimOutcomeResponse] = Field(default_factory=list)
    diagnostics: ProvenanceDiagnosticsResponse


class DecisionLineageResponse(BaseModel):
    decision: DecisionRecordResponse
    outcomes: list[DecisionClaimOutcomeResponse] = Field(default_factory=list)
    claims: list[ClaimResponse] = Field(default_factory=list)
    claim_relations: list[ClaimRelationResponse] = Field(default_factory=list)
    evidence_links: list[ClaimEvidenceLinkResponse] = Field(default_factory=list)
    evidence_records: list[EvidenceRecordResponse] = Field(default_factory=list)
    sources: list[EvidenceSourceResponse] = Field(default_factory=list)
    task_ids: list[str] = Field(default_factory=list)
    max_depth: int
    truncated: bool = False
    diagnostics: ProvenanceDiagnosticsResponse
