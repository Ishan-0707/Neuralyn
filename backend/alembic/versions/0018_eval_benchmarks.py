"""Add Phase 12 evaluation benchmark run records.

Revision ID: 0018_eval_benchmarks
Revises: 0017_usage_quota_ledger
Create Date: 2026-11-25 23:10:00
"""

from alembic import op
import sqlalchemy as sa


revision = "0018_eval_benchmarks"
down_revision = "0017_usage_quota_ledger"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "benchmark_runs",
        sa.Column("id", sa.String(length=48), primary_key=True),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_name", sa.String(length=64), nullable=False),
        sa.Column("dataset_version", sa.String(length=32), nullable=False),
        sa.Column("system_version", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="completed"),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("case_results_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("status IN ('running', 'completed', 'failed')", name="ck_benchmark_runs_status"),
    )
    op.create_index(
        "ix_benchmark_runs_session_id",
        "benchmark_runs",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        "ix_benchmark_runs_created_at",
        "benchmark_runs",
        ["created_at"],
        unique=False,
    )


def downgrade():
    op.drop_index("ix_benchmark_runs_created_at", table_name="benchmark_runs")
    op.drop_index("ix_benchmark_runs_session_id", table_name="benchmark_runs")
    op.drop_table("benchmark_runs")
