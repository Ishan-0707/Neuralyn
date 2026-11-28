"""
=========================================
Neuralyn AI
ledger_models.py

Phase 5 — Evidence Ledger Foundation
SQLAlchemy models for the persistent evidence ledger:

  EvidenceSource        — canonical source identity (one per unique URL / title+domain)
  EvidenceRecord        — one excerpt per source per task execution attempt
  Claim                 — a claim derived by any agent in the pipeline
  ClaimEvidenceLink     — structured relationship between a claim and an evidence record

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKeyConstraint,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from database.postgres import Base


# ---------------------------------------------------------------------------
# EvidenceSource
# ---------------------------------------------------------------------------

class EvidenceSource(Base):
    """
    Canonical source identity record.

    One row per unique source, keyed by ``source_key`` — a normalised
    fingerprint of the source URL (preferred) or the title+domain pair.
    Original URL and title are always preserved verbatim.

    A single source may produce many EvidenceRecord rows (one per excerpt).
    Sources are never merged merely because their titles are similar.

    Deduplication rules
    -------------------
    * URL-keyed sources:  SHA-256( scheme + "://" + host.lower() + path.rstrip("/") )
      Tracking-only query parameters (utm_*, fbclid, gclid, ref, source, campaign,
      medium, content, term) are stripped before hashing.  Meaningful query
      parameters (e.g. ``?id=``, ``?page=``, ``?q=``) are retained.
    * Title+domain-keyed sources (URL absent or non-HTTP/S):
      SHA-256( "title:" + title.casefold()[:300] + "|domain:" + domain.casefold() )
    * source_key is globally unique — the same physical source always maps to
      one EvidenceSource row regardless of which session or task found it.
    * Different meaningful URLs always produce distinct rows even if titles match.
    """

    __tablename__ = "evidence_sources"
    __table_args__ = (
        UniqueConstraint("source_key", name="uq_evidence_sources_key"),
        CheckConstraint(
            "key_type IN ('url', 'title_domain')",
            name="ck_evidence_sources_key_type",
        ),
        Index("ix_evidence_sources_domain", "domain"),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    # Normalised fingerprint — SHA-256 hex (64 chars)
    source_key: Mapped[str] = mapped_column(String(64), nullable=False)
    # Discriminates how source_key was produced
    key_type: Mapped[str] = mapped_column(String(16), nullable=False)
    # Original verbatim URL — preserved even when stripped for hashing
    original_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Canonical title (truncated to 300 chars during ingestion)
    title: Mapped[str] = mapped_column(String(300), nullable=False, default="Untitled source")
    # Extracted domain / publisher, e.g. "reuters.com"
    domain: Mapped[str | None] = mapped_column(String(253), nullable=True)
    # Tavily / search-provider relevance score at collection time
    relevance_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


# ---------------------------------------------------------------------------
# EvidenceRecord
# ---------------------------------------------------------------------------

class EvidenceRecord(Base):
    """
    One evidence excerpt (snippet / passage) from a source, observed by a
    specific task execution attempt.

    Multiple EvidenceRecord rows may reference the same EvidenceSource when:
      * The same source contains distinct relevant excerpts.
      * The same source was observed in multiple task executions (each
        execution produces its own row to preserve execution isolation).

    Ownership and execution isolation
    ----------------------------------
    * session_id + plan_id + task_id link to ResearchTask (via FK).
    * execution_id + execution_generation link the record to the precise
      DAG execution attempt that collected it.
    * Records from a failed or stale execution generation are never
      overwritten; they remain for historical provenance.
    * Cross-user leakage is prevented by enforcing session_id on every query.
    """

    __tablename__ = "evidence_records"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "plan_id", "task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_evidence_records_task",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["source_id"],
            ["evidence_sources.id"],
            name="fk_evidence_records_source",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "normalization_version >= 1",
            name="ck_evidence_records_normalization_version",
        ),
        Index(
            "ix_evidence_records_session_plan_task",
            "session_id", "plan_id", "task_id",
        ),
        Index(
            "ix_evidence_records_execution",
            "session_id", "execution_id", "execution_generation",
        ),
        Index("ix_evidence_records_source", "source_id"),
        Index("ix_evidence_records_session", "session_id"),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    # Ownership
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(36), nullable=False)
    task_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # Source identity FK
    source_id: Mapped[str] = mapped_column(String(36), nullable=False)
    # Execution provenance
    execution_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    # Content — verbatim excerpt from the source; not destructively normalised
    snippet: Mapped[str] = mapped_column(Text, nullable=False, default="")
    # Positional rank within the search result page (1-based)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    # Content hash for quick duplicate detection within a task execution
    # SHA-256 hex of snippet.strip()
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Version of the normalization logic that produced this record
    normalization_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    # Retrieval metadata: provider that returned this source
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


# ---------------------------------------------------------------------------
# Claim
# ---------------------------------------------------------------------------

class Claim(Base):
    """
    A persistent claim produced by any agent in the five-agent pipeline.

    Claim lifecycle
    ---------------
    * Research Agent produces factual claims backed by source IDs.
    * Analysis Agent produces analytical claims derived from research.
    * Fact Checker updates verification_state without overwriting the claim.
    * Decision Agent selects and surfaces supported claims.

    A claim generated by one agent is NEVER automatically verified merely
    because a later agent echoes it.  verification_state remains
    'unverified' until the Fact Checker explicitly sets it.

    claim_type values
    ------------------
    'factual'       — directly asserted from a source excerpt
    'analytical'    — inferred or synthesised by the Analysis Agent
    'verification'  — a Fact Checker finding about another claim

    originating_agent values (must match Neuralyn's five-agent names)
    ------------------------------------------------------------------
    'Research Agent', 'Analysis Agent', 'Critic Agent',
    'Analysis Agent Defense', 'Fact Checker Agent', 'Decision Agent'

    verification_state values
    -------------------------
    'unverified', 'supported', 'unsupported', 'conflicting', 'uncertain'
    """

    __tablename__ = "claims"
    __table_args__ = (
        CheckConstraint(
            "claim_type IN ('factual', 'analytical', 'verification')",
            name="ck_claims_claim_type",
        ),
        CheckConstraint(
            "verification_state IN "
            "('unverified', 'supported', 'unsupported', 'conflicting', 'uncertain')",
            name="ck_claims_verification_state",
        ),
        CheckConstraint(
            "originating_agent IN ("
            "'Research Agent', 'Analysis Agent', 'Critic Agent', "
            "'Analysis Agent Defense', 'Fact Checker Agent', 'Decision Agent')",
            name="ck_claims_originating_agent",
        ),
        ForeignKeyConstraint(
            ["session_id", "plan_id", "task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_claims_task",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "session_id",
            "plan_id",
            "task_id",
            "execution_id",
            "execution_generation",
            "idempotency_key",
            name="uq_claims_execution_idempotency",
        ),
        Index("ix_claims_session_plan", "session_id", "plan_id"),
        Index("ix_claims_session_plan_task", "session_id", "plan_id", "task_id"),
        Index("ix_claims_execution", "session_id", "execution_id", "execution_generation"),
        # Stable external claim_id supplied by agent (e.g. "C01")
        Index("ix_claims_external_claim_id", "session_id", "plan_id", "external_claim_id"),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    # Stable agent-assigned identifier (e.g. "C01", "F02"). Not unique globally.
    external_claim_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Optional per-execution idempotency key to prevent duplicate claims on retry
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Ownership
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(36), nullable=False)
    task_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # Execution provenance
    execution_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    # Claim content
    claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    claim_type: Mapped[str] = mapped_column(String(16), nullable=False, default="factual")
    # Agent attribution
    originating_agent: Mapped[str] = mapped_column(String(64), nullable=False)
    # Verification lifecycle — starts unverified; Fact Checker updates it
    verification_state: Mapped[str] = mapped_column(
        String(16), nullable=False, default="unverified"
    )
    # Optional free-text rationale from the verifying agent
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    # Set when verification_state is updated by the Fact Checker or Decision Agent
    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


# ---------------------------------------------------------------------------
# ClaimEvidenceLink
# ---------------------------------------------------------------------------

class ClaimEvidenceLink(Base):
    """
    Structured relationship between a Claim and an EvidenceRecord.

    relationship_type values
    ------------------------
    'supports'      — the evidence directly supports the claim
    'contradicts'   — the evidence directly contradicts the claim
    'qualifies'     — the evidence partially supports with caveats
    'challenges'    — the evidence raises doubt without directly refuting
    'verifies'      — a Fact Checker explicitly verified the claim via evidence
    'refutes'       — a Fact Checker explicitly refuted the claim via evidence
    'derived_from'  — the claim was analytically derived from the evidence
                      (used by Analysis Agent for inferred claims)

    Relationship quality
    --------------------
    * Relationships MUST be established by an agent actively making the
      linkage (e.g. Research Agent citing a source_id, Fact Checker citing
      its rationale).  They are NEVER inferred from textual similarity alone.
    * agent_role identifies which agent established the relationship.
    * confidence is optional and always agent-reported — never inferred.
    """

    __tablename__ = "claim_evidence_links"
    __table_args__ = (
        ForeignKeyConstraint(
            ["claim_id"],
            ["claims.id"],
            name="fk_claim_evidence_links_claim",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["evidence_record_id"],
            ["evidence_records.id"],
            name="fk_claim_evidence_links_evidence",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "claim_id", "evidence_record_id", "relationship_type",
            name="uq_claim_evidence_links_triple",
        ),
        CheckConstraint(
            "relationship_type IN ("
            "'supports', 'contradicts', 'qualifies', 'challenges', "
            "'verifies', 'refutes', 'derived_from')",
            name="ck_claim_evidence_links_relationship_type",
        ),
        CheckConstraint(
            "agent_role IN ("
            "'Research Agent', 'Analysis Agent', 'Critic Agent', "
            "'Analysis Agent Defense', 'Fact Checker Agent', 'Decision Agent')",
            name="ck_claim_evidence_links_agent_role",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_claim_evidence_links_confidence_range",
        ),
        Index("ix_claim_evidence_links_claim", "claim_id"),
        Index("ix_claim_evidence_links_evidence", "evidence_record_id"),
        Index(
            "ix_claim_evidence_links_type",
            "claim_id", "relationship_type",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    claim_id: Mapped[str] = mapped_column(String(36), nullable=False)
    evidence_record_id: Mapped[str] = mapped_column(String(36), nullable=False)
    relationship_type: Mapped[str] = mapped_column(String(16), nullable=False)
    # Agent that established this relationship
    agent_role: Mapped[str] = mapped_column(String(64), nullable=False)
    # Optional agent-reported confidence [0.0, 1.0]
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Optional execution attribution and rationale metadata (Stage 2 provenance)
    execution_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    execution_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


# ---------------------------------------------------------------------------
# ClaimRelation (Claim-to-Claim Provenance Graph Edges)
# ---------------------------------------------------------------------------

class ClaimRelation(Base):
    """
    Directed provenance relationship between two Claims.

    Directionality:
      source_claim_id  --[relationship_type]-->  target_claim_id

    Examples:
      * Derived claim C2  --[derived_from]-->  Source claim C1
      * Critic claim Cc   --[challenges]-->    Target claim C1
      * Defense claim Cd  --[defends]-->       Critic claim Cc (or Target C1)
      * Verifier claim Cv --[verifies/refutes]--> Target claim C1
    """

    __tablename__ = "claim_relations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["source_claim_id"],
            ["claims.id"],
            name="fk_claim_relations_source",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["target_claim_id"],
            ["claims.id"],
            name="fk_claim_relations_target",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "source_claim_id",
            "target_claim_id",
            "relationship_type",
            name="uq_claim_relations_triple",
        ),
        CheckConstraint(
            "source_claim_id != target_claim_id",
            name="ck_claim_relations_no_self_loop",
        ),
        CheckConstraint(
            "relationship_type IN ("
            "'derived_from', 'supports', 'contradicts', 'qualifies', "
            "'challenges', 'defends', 'verifies', 'refutes')",
            name="ck_claim_relations_relationship_type",
        ),
        CheckConstraint(
            "agent_role IN ("
            "'Research Agent', 'Analysis Agent', 'Critic Agent', "
            "'Analysis Agent Defense', 'Fact Checker Agent', 'Decision Agent')",
            name="ck_claim_relations_agent_role",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_claim_relations_confidence_range",
        ),
        Index("ix_claim_relations_session_plan", "session_id", "plan_id"),
        Index("ix_claim_relations_source", "source_claim_id"),
        Index("ix_claim_relations_target", "target_claim_id"),
        Index(
            "ix_claim_relations_execution",
            "session_id",
            "execution_id",
            "execution_generation",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    source_claim_id: Mapped[str] = mapped_column(String(36), nullable=False)
    target_claim_id: Mapped[str] = mapped_column(String(36), nullable=False)
    relationship_type: Mapped[str] = mapped_column(String(16), nullable=False)
    agent_role: Mapped[str] = mapped_column(String(64), nullable=False)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    addresses_target: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


# ---------------------------------------------------------------------------
# DecisionRecord & DecisionClaimOutcome (Final Decision Provenance)
# ---------------------------------------------------------------------------

class DecisionRecord(Base):
    """
    Persistent provenance record for a Decision Agent conclusion on a plan execution.

    Preserves the final answer alongside uncertainty and unresolved contradiction
    summaries, without mutating Claim.verification_state.
    """

    __tablename__ = "decision_records"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "plan_id"],
            ["research_plans.session_id", "research_plans.id"],
            name="fk_decision_records_plan",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_decision_records_conversation",
            ondelete="SET NULL",
        ),
        UniqueConstraint(
            "session_id",
            "plan_id",
            "execution_id",
            "execution_generation",
            name="uq_decision_records_execution",
        ),
        CheckConstraint(
            "decision_status IN ('success', 'partial', 'failed')",
            name="ck_decision_records_status",
        ),
        Index("ix_decision_records_session_plan", "session_id", "plan_id"),
        Index(
            "ix_decision_records_execution",
            "session_id",
            "execution_id",
            "execution_generation",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    conversation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    final_answer: Mapped[str] = mapped_column(Text, nullable=False)
    decision_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="success"
    )
    uncertainty_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    contradictions_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class DecisionClaimOutcome(Base):
    """
    Associates a DecisionRecord with each Claim considered by the Decision Agent.

    Distinguishes accepted, rejected, unresolved, and qualified claims while
    preserving Decision Agent rationale and uncertainty notes.
    """

    __tablename__ = "decision_claim_outcomes"
    __table_args__ = (
        ForeignKeyConstraint(
            ["decision_id"],
            ["decision_records.id"],
            name="fk_decision_claim_outcomes_decision",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["claim_id"],
            ["claims.id"],
            name="fk_decision_claim_outcomes_claim",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "decision_id",
            "claim_id",
            name="uq_decision_claim_outcomes_pair",
        ),
        CheckConstraint(
            "outcome IN ('accepted', 'rejected', 'unresolved', 'qualified')",
            name="ck_decision_claim_outcomes_outcome",
        ),
        Index("ix_decision_claim_outcomes_decision", "decision_id"),
        Index("ix_decision_claim_outcomes_claim", "claim_id"),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    decision_id: Mapped[str] = mapped_column(String(36), nullable=False)
    claim_id: Mapped[str] = mapped_column(String(36), nullable=False)
    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    uncertainty_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
