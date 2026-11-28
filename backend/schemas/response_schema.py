"""
=========================================
Neuralyn AI
response_schema.py

Complete pipeline response schema.

Author: Ishan Kumar
=========================================
"""

from pydantic import BaseModel, Field
from schemas.agent_schema import AgentResponse
from schemas.evidence_schema import ClaimCitation


class DecisionResponse(BaseModel):

    agent: str
    status: str = "success"
    final_answer: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    consensus_score: float | None = Field(default=None, ge=0.0, le=1.0)
    execution_time: float = Field(ge=0.0)
    agent_confidences: dict[str, float] = Field(default_factory=dict)
    score_note: str = "Legacy confidence values are not calibrated factual probabilities."
    metrics_note: str = "Evidence coverage is not an accuracy probability."
    claims: list[ClaimCitation] = Field(default_factory=list)
    evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    supported_claim_count: int = 0
    unsupported_claim_count: int = 0
    conflicting_claim_count: int = 0
    uncertain_claim_count: int = 0


class ConversationSummary(BaseModel):

    id: int
    query: str
    final_answer: str | None
    confidence: float | None
    consensus_score: float | None
    created_at: str
    pipeline_status: str = "success"
    pipeline_execution_time: float | None = None
    chroma_sync_status: str = "unknown"
    chroma_sync_error: str | None = None
    evidence_coverage: float | None = None
    supported_claim_count: int = 0
    unsupported_claim_count: int = 0
    conflicting_claim_count: int = 0
    uncertain_claim_count: int = 0


class ProjectSummary(BaseModel):
    id: int
    name: str
    conversation_count: int
    created_at: str


class ProjectDetail(ProjectSummary):
    description: str | None = None
    updated_at: str


class PipelineResponse(BaseModel):

    query: str

    status: str = "success"

    research: AgentResponse | None = None

    analysis: AgentResponse | None = None

    critic: AgentResponse | None = None

    analysis_defense: AgentResponse | None = None

    fact_check: AgentResponse | None = None

    decision: DecisionResponse | None = None

    pipeline_execution_time: float = Field(ge=0.0)
    evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)

    conversation_id: int | None = None
    memory_status: str = "saved"
    memory_warning: str | None = None
    plan_execution: dict | None = None
    iteration_history: list[dict] | None = None
    sufficiency_assessment: dict | None = None


class ConversationDetail(ConversationSummary):

    agent_runs: list[AgentResponse] = Field(default_factory=list)


class AnalyticsResponse(BaseModel):

    total_conversations: int
    average_execution_time: float | None
    average_score: float | None = None
    score_note: str
    agents: list[dict[str, str | int | float | None]] = Field(default_factory=list)
    average_pipeline_time: float | None = None
    total_supported_claims: int = 0
    total_uncertain_claims: int = 0


class MemorySummary(BaseModel):

    id: str
    text: str
    distance: float | None = None
    conversation_id: int | None = None
    created_at: str | None = None


class SessionTokenResponse(BaseModel):

    access_token: str
    token_type: str = "bearer"
    session_id: str
    expires_at: int


class ChromaSyncStatus(BaseModel):

    pending_or_failed: int
    conversations: list[dict[str, str | int | None]] = Field(default_factory=list)