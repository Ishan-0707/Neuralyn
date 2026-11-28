"""Add Phase 5 evidence ledger tables: evidence_sources, evidence_records, claims, claim_evidence_links."""

from alembic import op
import sqlalchemy as sa


revision = "0012_evidence_ledger"
down_revision = "0011_case_insensitive_generation_request_uniqueness"
branch_labels = None
depends_on = None


def upgrade():
    # ------------------------------------------------------------------
    # evidence_sources — canonical source identity, globally unique by key
    # ------------------------------------------------------------------
    op.create_table(
        "evidence_sources",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("source_key", sa.String(length=64), nullable=False),
        sa.Column("key_type", sa.String(length=16), nullable=False),
        sa.Column("original_url", sa.Text(), nullable=True),
        sa.Column("title", sa.String(length=300), nullable=False, server_default="Untitled source"),
        sa.Column("domain", sa.String(length=253), nullable=True),
        sa.Column("relevance_score", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "key_type IN ('url', 'title_domain')",
            name="ck_evidence_sources_key_type",
        ),
        sa.UniqueConstraint("source_key", name="uq_evidence_sources_key"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_evidence_sources_domain", "evidence_sources", ["domain"])

    # ------------------------------------------------------------------
    # evidence_records — one excerpt per source per task execution
    # ------------------------------------------------------------------
    op.create_table(
        "evidence_records",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("task_id", sa.String(length=64), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("execution_id", sa.String(length=36), nullable=False),
        sa.Column("execution_generation", sa.Integer(), nullable=False),
        sa.Column("snippet", sa.Text(), nullable=False, server_default=""),
        sa.Column("position", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("content_hash", sa.String(length=64), nullable=True),
        sa.Column("normalization_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("provider", sa.String(length=64), nullable=True),
        sa.Column(
            "collected_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "normalization_version >= 1",
            name="ck_evidence_records_normalization_version",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "plan_id", "task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_evidence_records_task",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["evidence_sources.id"],
            name="fk_evidence_records_source",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_evidence_records_session_plan_task",
        "evidence_records",
        ["session_id", "plan_id", "task_id"],
    )
    op.create_index(
        "ix_evidence_records_execution",
        "evidence_records",
        ["session_id", "execution_id", "execution_generation"],
    )
    op.create_index("ix_evidence_records_source", "evidence_records", ["source_id"])
    op.create_index("ix_evidence_records_session", "evidence_records", ["session_id"])

    # ------------------------------------------------------------------
    # claims — persistent claims from any agent in the pipeline
    # ------------------------------------------------------------------
    op.create_table(
        "claims",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("external_claim_id", sa.String(length=64), nullable=True),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("task_id", sa.String(length=64), nullable=False),
        sa.Column("execution_id", sa.String(length=36), nullable=False),
        sa.Column("execution_generation", sa.Integer(), nullable=False),
        sa.Column("claim_text", sa.Text(), nullable=False),
        sa.Column("claim_type", sa.String(length=16), nullable=False, server_default="factual"),
        sa.Column("originating_agent", sa.String(length=64), nullable=False),
        sa.Column(
            "verification_state",
            sa.String(length=16),
            nullable=False,
            server_default="unverified",
        ),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "claim_type IN ('factual', 'analytical', 'verification')",
            name="ck_claims_claim_type",
        ),
        sa.CheckConstraint(
            "verification_state IN "
            "('unverified', 'supported', 'unsupported', 'conflicting', 'uncertain')",
            name="ck_claims_verification_state",
        ),
        sa.CheckConstraint(
            "originating_agent IN ("
            "'Research Agent', 'Analysis Agent', 'Critic Agent', "
            "'Analysis Agent Defense', 'Fact Checker Agent', 'Decision Agent')",
            name="ck_claims_originating_agent",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "plan_id", "task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_claims_task",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_claims_session_plan", "claims", ["session_id", "plan_id"])
    op.create_index(
        "ix_claims_session_plan_task", "claims", ["session_id", "plan_id", "task_id"]
    )
    op.create_index(
        "ix_claims_execution",
        "claims",
        ["session_id", "execution_id", "execution_generation"],
    )
    op.create_index(
        "ix_claims_external_claim_id",
        "claims",
        ["session_id", "plan_id", "external_claim_id"],
    )

    # ------------------------------------------------------------------
    # claim_evidence_links — structured relationships
    # ------------------------------------------------------------------
    op.create_table(
        "claim_evidence_links",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("claim_id", sa.String(length=36), nullable=False),
        sa.Column("evidence_record_id", sa.String(length=36), nullable=False),
        sa.Column("relationship_type", sa.String(length=16), nullable=False),
        sa.Column("agent_role", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "relationship_type IN ("
            "'supports', 'contradicts', 'qualifies', 'challenges', "
            "'verifies', 'refutes', 'derived_from')",
            name="ck_claim_evidence_links_relationship_type",
        ),
        sa.CheckConstraint(
            "agent_role IN ("
            "'Research Agent', 'Analysis Agent', 'Critic Agent', "
            "'Analysis Agent Defense', 'Fact Checker Agent', 'Decision Agent')",
            name="ck_claim_evidence_links_agent_role",
        ),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_claim_evidence_links_confidence_range",
        ),
        sa.ForeignKeyConstraint(
            ["claim_id"],
            ["claims.id"],
            name="fk_claim_evidence_links_claim",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["evidence_record_id"],
            ["evidence_records.id"],
            name="fk_claim_evidence_links_evidence",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "claim_id", "evidence_record_id", "relationship_type",
            name="uq_claim_evidence_links_triple",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_claim_evidence_links_claim", "claim_evidence_links", ["claim_id"]
    )
    op.create_index(
        "ix_claim_evidence_links_evidence",
        "claim_evidence_links",
        ["evidence_record_id"],
    )
    op.create_index(
        "ix_claim_evidence_links_type",
        "claim_evidence_links",
        ["claim_id", "relationship_type"],
    )


def downgrade():
    # Drop in reverse dependency order
    op.drop_index("ix_claim_evidence_links_type", table_name="claim_evidence_links")
    op.drop_index("ix_claim_evidence_links_evidence", table_name="claim_evidence_links")
    op.drop_index("ix_claim_evidence_links_claim", table_name="claim_evidence_links")
    op.drop_table("claim_evidence_links")

    op.drop_index("ix_claims_external_claim_id", table_name="claims")
    op.drop_index("ix_claims_execution", table_name="claims")
    op.drop_index("ix_claims_session_plan_task", table_name="claims")
    op.drop_index("ix_claims_session_plan", table_name="claims")
    op.drop_table("claims")

    op.drop_index("ix_evidence_records_session", table_name="evidence_records")
    op.drop_index("ix_evidence_records_source", table_name="evidence_records")
    op.drop_index("ix_evidence_records_execution", table_name="evidence_records")
    op.drop_index("ix_evidence_records_session_plan_task", table_name="evidence_records")
    op.drop_table("evidence_records")

    op.drop_index("ix_evidence_sources_domain", table_name="evidence_sources")
    op.drop_table("evidence_sources")
