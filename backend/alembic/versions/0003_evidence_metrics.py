"""Persist structured evidence coverage summaries."""

from alembic import op
import sqlalchemy as sa

revision = "0003_evidence"
down_revision = "0002_session_sync"
branch_labels = None
depends_on = None


def upgrade():
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("conversations")}
    if "evidence_coverage" not in existing:
        op.add_column("conversations", sa.Column("evidence_coverage", sa.Float(), nullable=True))
    for name in (
        "supported_claim_count",
        "unsupported_claim_count",
        "conflicting_claim_count",
        "uncertain_claim_count",
    ):
        if name not in existing:
            op.add_column(
                "conversations",
                sa.Column(name, sa.Integer(), nullable=False, server_default="0"),
            )


def downgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "conversations" in inspector.get_table_names():
        existing = {column["name"] for column in inspector.get_columns("conversations")}
        with op.batch_alter_table("conversations") as batch_op:
            for name in (
                "uncertain_claim_count",
                "conflicting_claim_count",
                "unsupported_claim_count",
                "supported_claim_count",
                "evidence_coverage",
            ):
                if name in existing:
                    batch_op.drop_column(name)
