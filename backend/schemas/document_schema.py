"""
=========================================
Neuralyn AI
document_schema.py

Phase 9 — Document Upload, PDF Ingestion & Retrieval Schemas

Author: Ishan Kumar
=========================================
"""

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


DocumentStatus = Literal["uploaded", "processing", "processed", "failed", "deleting", "deleted"]


class DocumentChunkResponse(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int
    content: str
    token_count: int | None = None


class DocumentMetadataResponse(BaseModel):
    document_id: str
    session_id: str
    original_filename: str
    sanitized_filename: str
    content_type: str
    file_size_bytes: int
    content_hash: str
    page_count: int
    status: DocumentStatus
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentRetrievalResult(BaseModel):
    document_id: str
    document_title: str
    chunk_id: str
    page_number: int
    content: str
    distance: float | None = None
    relevance_score: float | None = None
