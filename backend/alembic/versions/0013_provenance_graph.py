"""Add Phase 5 Stage 2 provenance graph extensions: claim idempotency, link metadata, claim_relations, decision_records, decision_claim_outcomes."""

from alembic import op
import sqlalchemy as sa


revision = "0013_provenance_graph"
down_revision = "0012_evidence_ledger"
branch_labels = None
depends_on = None


def upgrade():
    # ------------------------------------------------------------------
    # 1. Extend claims with optional per-execution idempotency_key
    # ------------------------------------------------------------------
    with op.batch_alter_table("claims", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("idempotency_key", sa.String(length=128), nullable=True)
        )
        batch_op.create_unique_constraint(
            "uq_claims_execution_idempotency",
            [
                "session_id",
                "plan_id",
                "task_id",
                "execution_id",
                "execution_generation",
                "idempotency_key",
            ],
        )

    # ------------------------------------------------------------------
    # 2. Extend claim_evidence_links with execution & rationale metadata
    # ------------------------------------------------------------------
    with op.batch_alter_table("claim_evidence_links", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("execution_id", sa.String(length=36), nullable=True)
        )
        batch_op.add_column(
            sa.Column("execution_generation", sa.Integer(), nullable=True)
        )
        batch_op.add_column(sa.Column("rationale", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))

    # ------------------------------------------------------------------
    # 3. Create claim_relations — directed claim-to-claim provenance
    # ------------------------------------------------------------------
    op.create_table(
        "claim_relations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("execution_id", sa.String(length=36), nullable=False),
        sa.Column("execution_generation", sa.Integer(), nullable=False),
        sa.Column("source_claim_id", sa.String(length=36), nullable=False),
        sa.Column("target_claim_id", sa.String(length=36), nullable=False),
        sa.Column("relationship_type", sa.String(length=16), nullable=False),
        sa.Column("agent_role", sa.String(length=64), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("addresses_target", sa.Boolean(), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "source_claim_id != target_claim_id",
            name="ck_claim_relations_no_self_loop",
        ),
        sa.CheckConstraint(
            "relationship_type IN ("
            "'derived_from', 'supports', 'contradicts', 'qualifies', "
            "'challenges', 'defends', 'verifies', 'refutes')",
            name="ck_claim_relations_relationship_type",
        ),
        sa.CheckConstraint(
            "agent_role IN ("
            "'Research Agent', 'Analysis Agent', 'Critic Agent', "
            "'Analysis Agent Defense', 'Fact Checker Agent', 'Decision Agent')",
            name="ck_claim_relations_agent_role",
        ),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_claim_relations_confidence_range",
        ),
        sa.ForeignKeyConstraint(
            ["source_claim_id"],
            ["claims.id"],
            name="fk_claim_relations_source",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["target_claim_id"],
            ["claims.id"],
            name="fk_claim_relations_target",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "source_claim_id",
            "target_claim_id",
            "relationship_type",
            name="uq_claim_relations_triple",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_claim_relations_session_plan",
        "claim_relations",
        ["session_id", "plan_id"],
    )
    op.create_index(
        "ix_claim_relations_source", "claim_relations", ["source_claim_id"]
    )
    op.create_index(
        "ix_claim_relations_target", "claim_relations", ["target_claim_id"]
    )
    op.create_index(
        "ix_claim_relations_execution",
        "claim_relations",
        ["session_id", "execution_id", "execution_generation"],
    )

    # ------------------------------------------------------------------
    # 4. Create decision_records — final decision provenance
    # ------------------------------------------------------------------
    op.create_table(
        "decision_records",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("execution_id", sa.String(length=36), nullable=False),
        sa.Column("execution_generation", sa.Integer(), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=True),
        sa.Column("final_answer", sa.Text(), nullable=False),
        sa.Column(
            "decision_status",
            sa.String(length=16),
            nullable=False,
            server_default="success",
        ),
        sa.Column("uncertainty_summary", sa.Text(), nullable=True),
        sa.Column("contradictions_summary", sa.Text(), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "decision_status IN ('success', 'partial', 'failed')",
            name="ck_decision_records_status",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "plan_id"],
            ["research_plans.session_id", "research_plans.id"],
            name="fk_decision_records_plan",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_decision_records_conversation",
            ondelete="SET NULL",
        ),
        sa.UniqueConstraint(
            "session_id",
            "plan_id",
            "execution_id",
            "execution_generation",
            name="uq_decision_records_execution",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_decision_records_session_plan",
        "decision_records",
        ["session_id", "plan_id"],
    )
    op.create_index(
        "ix_decision_records_execution",
        "decision_records",
        ["session_id", "execution_id", "execution_generation"],
    )

    # ------------------------------------------------------------------
    # 5. Create decision_claim_outcomes — per-claim decision outcomes
    # ------------------------------------------------------------------
    op.create_table(
        "decision_claim_outcomes",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("decision_id", sa.String(length=36), nullable=False),
        sa.Column("claim_id", sa.String(length=36), nullable=False),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column("uncertainty_note", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "outcome IN ('accepted', 'rejected', 'unresolved', 'qualified')",
            name="ck_decision_claim_outcomes_outcome",
        ),
        sa.ForeignKeyConstraint(
            ["decision_id"],
            ["decision_records.id"],
            name="fk_decision_claim_outcomes_decision",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["claim_id"],
            ["claims.id"],
            name="fk_decision_claim_outcomes_claim",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "decision_id",
            "claim_id",
            name="uq_decision_claim_outcomes_pair",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_decision_claim_outcomes_decision",
        "decision_claim_outcomes",
        ["decision_id"],
    )
    op.create_index(
        "ix_decision_claim_outcomes_claim",
        "decision_claim_outcomes",
        ["claim_id"],
    )


def downgrade():
    op.drop_index(
        "ix_decision_claim_outcomes_claim", table_name="decision_claim_outcomes"
    )
    op.drop_index(
        "ix_decision_claim_outcomes_decision", table_name="decision_claim_outcomes"
    )
    op.drop_table("decision_claim_outcomes")

    op.drop_index("ix_decision_records_execution", table_name="decision_records")
    op.drop_index("ix_decision_records_session_plan", table_name="decision_records")
    op.drop_table("decision_records")

    op.drop_index("ix_claim_relations_execution", table_name="claim_relations")
    op.drop_index("ix_claim_relations_target", table_name="claim_relations")
    op.drop_index("ix_claim_relations_source", table_name="claim_relations")
    op.drop_index("ix_claim_relations_session_plan", table_name="claim_relations")
    op.drop_table("claim_relations")

    with op.batch_alter_table("claim_evidence_links", schema=None) as batch_op:
        batch_op.drop_column("metadata_json")
        batch_op.drop_column("rationale")
        batch_op.drop_column("execution_generation")
        batch_op.drop_column("execution_id")

    with op.batch_alter_table("claims", schema=None) as batch_op:
        batch_op.drop_constraint("uq_claims_execution_idempotency", type_="unique")
        batch_op.drop_column("idempotency_key")
