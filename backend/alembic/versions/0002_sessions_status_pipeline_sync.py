"""Add session ownership, agent status, pipeline timing, and Chroma sync state."""

from alembic import op
import sqlalchemy as sa

revision = "0002_session_sync"
down_revision = "0001_legacy_baseline"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    conversation_columns = {column["name"] for column in inspector.get_columns("conversations")}
    agent_columns = {column["name"] for column in inspector.get_columns("agent_runs")}

    if "session_id" not in conversation_columns:
        op.add_column("conversations", sa.Column("session_id", sa.String(36), nullable=True))
        op.execute("UPDATE conversations SET session_id = 'legacy' WHERE session_id IS NULL")
        with op.batch_alter_table("conversations") as batch_op:
            batch_op.alter_column("session_id", nullable=False)
    if "pipeline_execution_time" not in conversation_columns:
        op.add_column("conversations", sa.Column("pipeline_execution_time", sa.Float(), nullable=True))
    if "chroma_sync_status" not in conversation_columns:
        op.add_column(
            "conversations",
            sa.Column("chroma_sync_status", sa.String(16), nullable=False, server_default="pending"),
        )
    if "chroma_sync_error" not in conversation_columns:
        op.add_column("conversations", sa.Column("chroma_sync_error", sa.Text(), nullable=True))
    if "chroma_sync_attempts" not in conversation_columns:
        op.add_column(
            "conversations",
            sa.Column("chroma_sync_attempts", sa.Integer(), nullable=False, server_default="0"),
        )
    if "status" not in agent_columns:
        op.add_column(
            "agent_runs",
            sa.Column("status", sa.String(16), nullable=False, server_default="success"),
        )

    index_names = {index["name"] for index in inspector.get_indexes("conversations")}
    if "ix_conversations_session_id" not in index_names:
        op.create_index("ix_conversations_session_id", "conversations", ["session_id"])


def downgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "conversations" in inspector.get_table_names():
        indexes = {index["name"] for index in inspector.get_indexes("conversations")}
        if "ix_conversations_session_id" in indexes:
            op.drop_index("ix_conversations_session_id", table_name="conversations")
        existing_conv = {column["name"] for column in inspector.get_columns("conversations")}
        with op.batch_alter_table("conversations") as batch_op:
            for col in (
                "chroma_sync_attempts",
                "chroma_sync_error",
                "chroma_sync_status",
                "pipeline_execution_time",
                "session_id",
            ):
                if col in existing_conv:
                    batch_op.drop_column(col)
    if "agent_runs" in inspector.get_table_names():
        existing_agent = {column["name"] for column in inspector.get_columns("agent_runs")}
        with op.batch_alter_table("agent_runs") as batch_op:
            if "status" in existing_agent:
                batch_op.drop_column("status")
