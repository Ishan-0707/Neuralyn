"""Add Phase 10 semantic memory persistence.

Revision ID: 0016_semantic_memory
Revises: 0015_research_documents
Create Date: 2026-11-25 14:08:00
"""

from alembic import op
import sqlalchemy as sa


revision = "0016_semantic_memory"
down_revision = "0015_research_documents"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "semantic_memories",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False, default="conversation"),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("normalized_content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=True),
        sa.Column("plan_id", sa.String(length=36), nullable=True),
        sa.Column("execution_id", sa.String(length=36), nullable=True),
        sa.Column("document_id", sa.String(length=36), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, default="active"),
        sa.Column("metadata_json", sa.JSON(), nullable=True),
        sa.Column("last_accessed_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.UniqueConstraint("session_id", "content_hash", name="uq_semantic_memories_session_hash"),
    )
    op.create_index("ix_semantic_memories_session_id", "semantic_memories", ["session_id"], unique=False)
    op.create_index("ix_semantic_memories_category", "semantic_memories", ["session_id", "category"], unique=False)


def downgrade():
    op.drop_index("ix_semantic_memories_category", table_name="semantic_memories")
    op.drop_index("ix_semantic_memories_session_id", table_name="semantic_memories")
    op.drop_table("semantic_memories")
