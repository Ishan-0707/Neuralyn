"""Enforce globally unique plan-generation request identifiers."""

from alembic import op
import sqlalchemy as sa


revision = "0010_global_generation_request_uniqueness"
down_revision = "0009_plan_generation_integrity"
branch_labels = None
depends_on = None


def upgrade():
    duplicate = op.get_bind().execute(
        sa.text(
            "SELECT generation_request_id FROM research_plans "
            "WHERE generation_request_id IS NOT NULL "
            "GROUP BY generation_request_id "
            "HAVING COUNT(*) > 1 LIMIT 1"
        )
    ).first()
    if duplicate is not None:
        raise RuntimeError(
            "Cannot enforce globally unique plan-generation request identifiers: "
            "existing duplicate identifiers require manual reconciliation."
        )

    op.create_index(
        "uq_research_plans_generation_request_global",
        "research_plans",
        ["generation_request_id"],
        unique=True,
    )


def downgrade():
    op.drop_index(
        "uq_research_plans_generation_request_global",
        table_name="research_plans",
    )
