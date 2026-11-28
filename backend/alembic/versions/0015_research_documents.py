"""Add Phase 9 research documents and document chunks persistence.

Revision ID: 0015_research_documents
Revises: 0014_research_reports
Create Date: 2026-11-25 13:30:00
"""

from alembic import op
import sqlalchemy as sa


revision = "0015_research_documents"
down_revision = "0014_research_reports"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "research_documents",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("sanitized_filename", sa.String(length=255), nullable=False),
        sa.Column("content_type", sa.String(length=64), nullable=False, default="application/pdf"),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=False, default=0),
        sa.Column("status", sa.String(length=32), nullable=False, default="uploaded"),
        sa.Column("error_message", sa.Text(), nullable=True),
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
        sa.UniqueConstraint("session_id", "content_hash", name="uq_research_documents_session_hash"),
    )
    op.create_index("ix_research_documents_session_id", "research_documents", ["session_id"], unique=False)

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("document_id", sa.String(length=36), sa.ForeignKey("research_documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_doc_index"),
    )
    op.create_index("ix_document_chunks_session_doc", "document_chunks", ["session_id", "document_id"], unique=False)


def downgrade():
    op.drop_index("ix_document_chunks_session_doc", table_name="document_chunks")
    op.drop_table("document_chunks")
    op.drop_index("ix_research_documents_session_id", table_name="research_documents")
    op.drop_table("research_documents")
