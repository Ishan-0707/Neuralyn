"""
=========================================
Neuralyn AI
semantic_memory_schema.py

Phase 10 — Semantic Memory & Persistent Context Intelligence Schemas

Author: Ishan Kumar
=========================================
"""

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


MemoryCategory = Literal[
    "user_context",
    "conversation",
    "research",
    "knowledge",
    "working",
]

MemoryStatus = Literal[
    "active",
    "inactive",
    "archived",
    "superseded",
]


class SemanticMemoryCreate(BaseModel):
    category: MemoryCategory = "conversation"
    content: str = Field(min_length=1, max_length=12000)
    conversation_id: int | None = None
    plan_id: str | None = None
    execution_id: str | None = None
    document_id: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: dict[str, Any] | None = None


class SemanticMemoryUpdate(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=12000)
    category: MemoryCategory | None = None
    status: MemoryStatus | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: dict[str, Any] | None = None
    update_reason: str | None = None


class SemanticMemoryResponse(BaseModel):
    id: str
    session_id: str
    category: MemoryCategory
    content: str
    confidence: float | None = None
    status: str
    conversation_id: int | None = None
    plan_id: str | None = None
    execution_id: str | None = None
    document_id: str | None = None
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime | None = None
    metadata: dict[str, Any] | None = None
    update_history: list[dict[str, Any]] = Field(default_factory=list)
    superseded_by: str | None = None
    supersedes: str | None = None


class MemoryConflictPair(BaseModel):
    memory_1: SemanticMemoryResponse
    memory_2: SemanticMemoryResponse
    conflict_reason: str


class MemoryConflictReport(BaseModel):
    conflicts: list[MemoryConflictPair] = Field(default_factory=list)
    total_conflicts: int = 0


class MemoryExtractionItem(BaseModel):
    category: MemoryCategory
    content: str
    confidence: float = 0.8
    rationale: str | None = None


class MemoryExtractionReport(BaseModel):
    items: list[MemoryExtractionItem] = Field(default_factory=list)
