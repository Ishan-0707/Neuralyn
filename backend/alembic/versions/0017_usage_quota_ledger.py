"""Add Phase 11 usage quota ledger.

Revision ID: 0017_usage_quota_ledger
Revises: 0016_semantic_memory
Create Date: 2026-11-25 15:30:00
"""

from alembic import op
import sqlalchemy as sa


revision = "0017_usage_quota_ledger"
down_revision = "0016_semantic_memory"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "usage_quota_records",
        sa.Column("id", sa.String(length=48), primary_key=True),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("execution_id", sa.String(length=36), nullable=True),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("operation", sa.String(length=64), nullable=False),
        sa.Column("resource_category", sa.String(length=32), nullable=False),
        sa.Column("reserved_amount", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("actual_amount", sa.Integer(), nullable=True),
        sa.Column("estimated_amount", sa.Integer(), nullable=True),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="reserved"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("idempotency_key", name="uq_usage_quota_records_idempotency_key"),
        sa.CheckConstraint(
            "status IN ('reserved', 'completed', 'released', 'failed', 'expired')",
            name="ck_usage_quota_records_status",
        ),
        sa.CheckConstraint(
            "reserved_amount >= 0",
            name="ck_usage_quota_records_reserved_non_negative",
        ),
    )
    op.create_index(
        "ix_usage_quota_records_session_id",
        "usage_quota_records",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        "ix_usage_quota_records_execution_id",
        "usage_quota_records",
        ["execution_id"],
        unique=False,
    )
    op.create_index(
        "ix_usage_quota_records_provider_category_status",
        "usage_quota_records",
        ["session_id", "provider", "resource_category", "status"],
        unique=False,
    )
    op.create_index(
        "ix_usage_quota_records_aggregation",
        "usage_quota_records",
        ["provider", "resource_category", "created_at"],
        unique=False,
    )


def downgrade():
    op.drop_index("ix_usage_quota_records_aggregation", table_name="usage_quota_records")
    op.drop_index("ix_usage_quota_records_provider_category_status", table_name="usage_quota_records")
    op.drop_index("ix_usage_quota_records_execution_id", table_name="usage_quota_records")
    op.drop_index("ix_usage_quota_records_session_id", table_name="usage_quota_records")
    op.drop_table("usage_quota_records")
