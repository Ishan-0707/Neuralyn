"""
=========================================
Neuralyn AI
models.py

SQLAlchemy database models.

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import (
    Integer,
    String,
    Text,
    Float,
    DateTime,
    JSON,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    UniqueConstraint,
    CheckConstraint,
    Boolean,
    text,
)

from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship
)

from database.postgres import Base


class Project(Base):
    __tablename__ = "projects"
    __table_args__ = (
        UniqueConstraint("session_id", "name", name="uq_projects_session_name"),
        Index(
            "uq_projects_session_project_id",
            "session_id",
            "id",
            unique=True,
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    conversations: Mapped[list["Conversation"]] = relationship(
        "Conversation",
        back_populates="project",
    )


class Conversation(Base):
    """
    Stores one complete user interaction with Neuralyn.
    """

    __tablename__ = "conversations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "project_id"],
            ["projects.session_id", "projects.id"],
            name="fk_conversations_session_project",
            ondelete="RESTRICT",
        ),
        UniqueConstraint(
            "session_id",
            "id",
            "project_id",
            name="uq_conversations_session_id_project_id_id",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True
    )

    query: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    session_id: Mapped[str] = mapped_column(
        String(36),
        nullable=False,
        index=True
    )

    project_id: Mapped[int] = mapped_column(
        nullable=False,
        index=True,
    )

    final_answer: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    consensus_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    agent_runs: Mapped[list["AgentRun"]] = relationship(
        "AgentRun",
        back_populates="conversation",
        cascade="all, delete-orphan"
    )

    project: Mapped["Project"] = relationship(
        "Project",
        back_populates="conversations",
    )

    pipeline_execution_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    chroma_sync_status: Mapped[str] = mapped_column(String(16), default="pending", nullable=False)
    chroma_sync_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    chroma_sync_attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    evidence_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    supported_claim_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unsupported_claim_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    conflicting_claim_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    uncertain_claim_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class AgentRun(Base):
    """
    Stores the output and metadata of each agent
    participating in a conversation.
    """

    __tablename__ = "agent_runs"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True
    )

    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id"),
        nullable=False,
        index=True
    )

    agent_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    output: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    execution_time: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    sources: Mapped[list | None] = mapped_column(
        JSON,
        nullable=True
    )

    metadata_json: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    conversation: Mapped["Conversation"] = relationship(
        "Conversation",
        back_populates="agent_runs"
    )

    status: Mapped[str] = mapped_column(
        String(16),
        default="success",
        nullable=False
    )


class RateLimitBucket(Base):
    __tablename__ = "rate_limit_buckets"

    bucket_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_start: Mapped[int] = mapped_column(Integer, nullable=False)
    expires_at: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    request_count: Mapped[int] = mapped_column(Integer, nullable=False)


class ResearchPlan(Base):
    __tablename__ = "research_plans"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "id",
            name="uq_research_plans_session_id_id",
        ),
        UniqueConstraint(
            "session_id",
            "generation_request_id",
            name="uq_research_plans_session_generation_request",
        ),
        Index(
            "uq_research_plans_generation_request_global",
            "generation_request_id",
            unique=True,
        ),
        Index(
            "uq_research_plans_generation_request_case_insensitive",
            text("lower(generation_request_id)"),
            unique=True,
            postgresql_where=text("generation_request_id IS NOT NULL"),
            sqlite_where=text("generation_request_id IS NOT NULL"),
        ),
        ForeignKeyConstraint(
            ["session_id", "conversation_id", "project_id"],
            [
                "conversations.session_id",
                "conversations.id",
                "conversations.project_id",
            ],
            name="fk_research_plans_session_conversation_project",
            ondelete="CASCADE",
            onupdate="CASCADE",
        ),
        CheckConstraint(
            "status IN ('draft', 'approved', 'running', 'paused', 'completed', 'failed')",
            name="ck_research_plans_status",
        ),
        CheckConstraint("version >= 1", name="ck_research_plans_version"),
        CheckConstraint(
            "execution_generation >= 0",
            name="ck_research_plans_execution_generation",
        ),
        CheckConstraint(
            "(approved_version IS NULL AND approved_digest IS NULL) OR "
            "(approved_version IS NOT NULL AND approved_digest IS NOT NULL)",
            name="ck_research_plans_approval_pair",
        ),
        CheckConstraint(
            "status NOT IN ('approved', 'running', 'paused', 'completed') OR "
            "(approved_version IS NOT NULL AND approved_digest IS NOT NULL)",
            name="ck_research_plans_approved_state",
        ),
        Index(
            "ix_research_plans_session_updated",
            "session_id",
            "updated_at",
        ),
        Index(
            "uq_research_plans_one_active_review_per_conversation",
            "session_id",
            "conversation_id",
            unique=True,
            postgresql_where=text("status IN ('draft', 'approved')"),
            sqlite_where=text("status IN ('draft', 'approved')"),
        ),
        CheckConstraint(
            "(generation_fallback AND fallback_reason IS NOT NULL) OR "
            "(NOT generation_fallback AND fallback_reason IS NULL)",
            name="ck_research_plans_fallback_reason_pair",
        ),
        CheckConstraint(
            "fallback_reason IS NULL OR fallback_reason = 'structured_output_invalid'",
            name="ck_research_plans_fallback_reason",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    conversation_id: Mapped[int] = mapped_column(Integer, nullable=False)
    project_id: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    generation_request_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    generation_fallback: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    fallback_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="draft", nullable=False)
    content_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    approved_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    approved_digest: Mapped[str | None] = mapped_column(String(64), nullable=True)
    execution_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    execution_generation: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    pause_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

class ResearchTask(Base):
    __tablename__ = "research_tasks"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "plan_id",
            "task_id",
            name="uq_research_tasks_session_plan_task",
        ),
        ForeignKeyConstraint(
            ["session_id", "plan_id"],
            ["research_plans.session_id", "research_plans.id"],
            name="fk_research_tasks_session_plan",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_research_tasks_status",
        ),
        CheckConstraint(
            "status != 'completed' OR result_json IS NOT NULL",
            name="ck_research_tasks_completed_has_result",
        ),
        CheckConstraint(
            "(execution_id IS NULL AND execution_generation IS NULL) OR "
            "(execution_id IS NOT NULL AND execution_generation IS NOT NULL)",
            name="ck_research_tasks_execution_owner_pair",
        ),
        CheckConstraint(
            "status != 'running' OR "
            "(execution_id IS NOT NULL AND execution_generation IS NOT NULL)",
            name="ck_research_tasks_running_has_owner",
        ),
        CheckConstraint("position >= 0", name="ck_research_tasks_position"),
        CheckConstraint("attempt_count >= 0", name="ck_research_tasks_attempt_count"),
        Index(
            "ix_research_tasks_session_plan_position",
            "session_id",
            "plan_id",
            "position",
        ),
        Index(
            "ix_research_tasks_execution_owner",
            "session_id",
            "plan_id",
            "execution_generation",
        ),
    )

    plan_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    objective: Mapped[str] = mapped_column(Text, nullable=False)
    search_query: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="pending", nullable=False)
    result_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    execution_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    execution_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

class ResearchTaskDependency(Base):
    __tablename__ = "research_task_dependencies"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "plan_id", "task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_research_task_dependencies_task",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["session_id", "plan_id", "depends_on_task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_research_task_dependencies_dependency",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "task_id != depends_on_task_id",
            name="ck_research_task_dependencies_not_self",
        ),
        Index(
            "ix_research_task_dependencies_task",
            "session_id",
            "plan_id",
            "task_id",
        ),
    )

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    plan_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    depends_on_task_id: Mapped[str] = mapped_column(String(64), primary_key=True)


class ResearchTaskAttempt(Base):
    __tablename__ = "research_task_attempts"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "plan_id", "task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_research_task_attempts_task",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "session_id",
            "plan_id",
            "task_id",
            "attempt_number",
            name="uq_research_task_attempts_number",
        ),
        CheckConstraint("attempt_number >= 1", name="ck_research_task_attempts_number"),
        CheckConstraint(
            "status IN ('started', 'succeeded', 'failed', 'interrupted')",
            name="ck_research_task_attempts_status",
        ),
        Index(
            "uq_research_task_attempts_one_open",
            "session_id",
            "plan_id",
            "task_id",
            unique=True,
            postgresql_where=text("status = 'started'"),
            sqlite_where=text("status = 'started'"),
        ),
        Index(
            "ix_research_task_attempts_plan_task",
            "session_id",
            "plan_id",
            "task_id",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(36), nullable=False)
    task_id: Mapped[str] = mapped_column(String(64), nullable=False)
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    execution_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="started", nullable=False)
    outcome_unknown: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    response_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

class ResearchReportRecord(Base):
    __tablename__ = "research_reports"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "plan_id",
            "execution_generation",
            name="uq_research_reports_session_plan_generation",
        ),
        Index("ix_research_reports_session_id", "session_id"),
        Index("ix_research_reports_plan_id", "plan_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    execution_generation: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    conversation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    project_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    research_question: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    is_partial: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    content_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

class ResearchDocumentRecord(Base):
    __tablename__ = "research_documents"
    __table_args__ = (
        UniqueConstraint("session_id", "content_hash", name="uq_research_documents_session_hash"),
        Index("ix_research_documents_session_id", "session_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    sanitized_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(64), default="application/pdf", nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="uploaded", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

class DocumentChunkRecord(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_doc_index"),
        Index("ix_document_chunks_session_doc", "session_id", "document_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class SemanticMemoryRecord(Base):
    __tablename__ = "semantic_memories"
    __table_args__ = (
        UniqueConstraint("session_id", "content_hash", name="uq_semantic_memories_session_hash"),
        Index("ix_semantic_memories_session_id", "session_id"),
        Index("ix_semantic_memories_category", "session_id", "category"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="conversation", nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    conversation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    plan_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    execution_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    document_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="active", nullable=False)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    last_accessed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class UsageQuotaRecord(Base):
    __tablename__ = "usage_quota_records"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_usage_quota_records_idempotency_key"),
        CheckConstraint(
            "status IN ('reserved', 'completed', 'released', 'failed', 'expired')",
            name="ck_usage_quota_records_status",
        ),
        CheckConstraint(
            "reserved_amount >= 0",
            name="ck_usage_quota_records_reserved_non_negative",
        ),
        Index("ix_usage_quota_records_session_id", "session_id"),
        Index("ix_usage_quota_records_execution_id", "execution_id"),
        Index(
            "ix_usage_quota_records_provider_category_status",
            "session_id",
            "provider",
            "resource_category",
            "status",
        ),
        Index(
            "ix_usage_quota_records_aggregation",
            "provider",
            "resource_category",
            "created_at",
        ),
    )

    id: Mapped[str] = mapped_column(String(48), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    execution_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    operation: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_category: Mapped[str] = mapped_column(String(32), nullable=False)
    reserved_amount: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    actual_amount: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_amount: Mapped[int | None] = mapped_column(Integer, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="reserved", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )


class BenchmarkRunRecord(Base):
    __tablename__ = "benchmark_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'completed', 'failed')",
            name="ck_benchmark_runs_status",
        ),
        Index("ix_benchmark_runs_session_id", "session_id"),
        Index("ix_benchmark_runs_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(48), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(32), nullable=False)
    system_version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="completed", nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    case_results_json: Mapped[list] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
