"""Add shared persistent rate-limit buckets."""

from alembic import op
import sqlalchemy as sa


revision = "0004_rate_limits"
down_revision = "0003_evidence"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "rate_limit_buckets",
        sa.Column("bucket_key", sa.String(length=64), nullable=False),
        sa.Column("window_start", sa.Integer(), nullable=False),
        sa.Column("expires_at", sa.Integer(), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("bucket_key"),
    )
    op.create_index(
        "ix_rate_limit_buckets_expires_at",
        "rate_limit_buckets",
        ["expires_at"],
    )


def downgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "rate_limit_buckets" in inspector.get_table_names():
        op.drop_table("rate_limit_buckets")
