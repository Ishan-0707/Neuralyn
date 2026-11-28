"""Add Phase 8 research reports persistence.

Revision ID: 0014_research_reports
Revises: 0013_provenance_graph
Create Date: 2026-11-25 13:10:00
"""

from alembic import op
import sqlalchemy as sa


revision = "0014_research_reports"
down_revision = "0013_provenance_graph"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "research_reports",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("execution_id", sa.String(length=36), nullable=True),
        sa.Column("execution_generation", sa.Integer(), nullable=False, default=0),
        sa.Column("conversation_id", sa.Integer(), nullable=True),
        sa.Column("project_id", sa.Integer(), nullable=True),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("research_question", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, default="completed"),
        sa.Column("is_partial", sa.Boolean(), nullable=False, default=False),
        sa.Column("summary_text", sa.Text(), nullable=False),
        sa.Column("content_json", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "session_id", "plan_id", "execution_generation",
            name="uq_research_reports_session_plan_generation"
        ),
    )
    op.create_index(
        "ix_research_reports_session_id",
        "research_reports",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        "ix_research_reports_plan_id",
        "research_reports",
        ["plan_id"],
        unique=False,
    )


def downgrade():
    op.drop_index("ix_research_reports_plan_id", table_name="research_reports")
    op.drop_index("ix_research_reports_session_id", table_name="research_reports")
    op.drop_table("research_reports")
