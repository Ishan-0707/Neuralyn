"""Enforce case-insensitive globally unique plan-generation request identifiers."""

from alembic import op
import sqlalchemy as sa


revision = "0011_case_insensitive_generation_request_uniqueness"
down_revision = "0010_global_generation_request_uniqueness"
branch_labels = None
depends_on = None


def upgrade():
    duplicate = op.get_bind().execute(
        sa.text(
            "SELECT lower(generation_request_id) FROM research_plans "
            "WHERE generation_request_id IS NOT NULL "
            "GROUP BY lower(generation_request_id) "
            "HAVING COUNT(*) > 1 LIMIT 1"
        )
    ).first()
    if duplicate is not None:
        raise RuntimeError(
            "Cannot enforce case-insensitive globally unique plan-generation request identifiers: "
            f"existing duplicate identifiers require manual reconciliation (found conflict for {duplicate[0]!r})."
        )

    op.create_index(
        "uq_research_plans_generation_request_case_insensitive",
        "research_plans",
        [sa.text("lower(generation_request_id)")],
        unique=True,
        postgresql_where=sa.text("generation_request_id IS NOT NULL"),
        sqlite_where=sa.text("generation_request_id IS NOT NULL"),
    )


def downgrade():
    op.drop_index(
        "uq_research_plans_generation_request_case_insensitive",
        table_name="research_plans",
    )

