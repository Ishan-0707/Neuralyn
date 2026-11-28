"""
=========================================
Neuralyn AI
usage_schema.py

Phase 11 — Quota & Usage API schemas.

Author: Ishan Kumar
=========================================
"""

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class QuotaLimitItem(BaseModel):
    provider: str
    resource_category: str
    limit: int
    window: str
    used: int
    remaining: int


class QuotaStatusResponse(BaseModel):
    session_id: str
    quotas: list[QuotaLimitItem]
    is_exhausted: bool


class UsageSummaryItem(BaseModel):
    provider: str
    resource_category: str
    operation: str
    total_records: int
    total_actual: int
    total_estimated: int
    total_reserved: int


class UsageRecordItem(BaseModel):
    id: str
    session_id: str
    execution_id: str | None = None
    provider: str
    operation: str
    resource_category: str
    reserved_amount: int
    actual_amount: int | None = None
    estimated_amount: int | None = None
    idempotency_key: str | None = None
    status: str
    created_at: datetime
    completed_at: datetime | None = None


class UsageHistoryResponse(BaseModel):
    session_id: str
    total_records: int
    records: list[UsageRecordItem]


class ExecutionUsageSummary(BaseModel):
    execution_id: str
    session_id: str
    total_tasks: int
    total_searches: int
    total_llm_requests: int
    total_tokens: int
    records: list[UsageRecordItem]
