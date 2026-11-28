"""Persist plan-generation metadata and enforce active-plan idempotency."""

from alembic import op
import sqlalchemy as sa


revision = "0009_plan_generation_integrity"
down_revision = "0008_research_exec_integrity"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    duplicate = bind.execute(
        sa.text(
            "SELECT 1 FROM research_plans "
            "WHERE status IN ('draft', 'approved') "
            "GROUP BY session_id, conversation_id "
            "HAVING COUNT(*) > 1 LIMIT 1"
        )
    ).first()
    if duplicate is not None:
        raise RuntimeError(
            "Cannot enforce one active review plan per conversation: "
            "existing duplicate active plans require manual reconciliation."
        )

    op.add_column(
        "research_plans",
        sa.Column("generation_request_id", sa.String(length=36), nullable=True),
    )
    op.add_column(
        "research_plans",
        sa.Column(
            "generation_fallback",
            sa.Boolean(),
            server_default=sa.false(),
            nullable=False,
        ),
    )
    op.add_column(
        "research_plans",
        sa.Column("fallback_reason", sa.String(length=64), nullable=True),
    )
    with op.batch_alter_table("research_plans") as batch_op:
        batch_op.create_unique_constraint(
            "uq_research_plans_session_generation_request",
            ["session_id", "generation_request_id"],
        )
        batch_op.create_check_constraint(
            "ck_research_plans_fallback_reason_pair",
            "(generation_fallback AND fallback_reason IS NOT NULL) OR "
            "(NOT generation_fallback AND fallback_reason IS NULL)",
        )
        batch_op.create_check_constraint(
            "ck_research_plans_fallback_reason",
            "fallback_reason IS NULL OR "
            "fallback_reason = 'structured_output_invalid'",
        )

    op.create_index(
        "uq_research_plans_one_active_review_per_conversation",
        "research_plans",
        ["session_id", "conversation_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('draft', 'approved')"),
        sqlite_where=sa.text("status IN ('draft', 'approved')"),
    )


def downgrade():
    op.drop_index(
        "uq_research_plans_one_active_review_per_conversation",
        table_name="research_plans",
    )
    with op.batch_alter_table("research_plans") as batch_op:
        batch_op.drop_constraint(
            "ck_research_plans_fallback_reason",
            type_="check",
        )
        batch_op.drop_constraint(
            "ck_research_plans_fallback_reason_pair",
            type_="check",
        )
        batch_op.drop_constraint(
            "uq_research_plans_session_generation_request",
            type_="unique",
        )
        batch_op.drop_column("fallback_reason")
        batch_op.drop_column("generation_fallback")
        batch_op.drop_column("generation_request_id")
