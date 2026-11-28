"""
=========================================
Neuralyn AI
agent_schema.py

Agent response schema.

Author: Ishan Kumar
=========================================
"""

from typing import Any

from pydantic import BaseModel, Field
from schemas.evidence_schema import FactCheckFinding, SourceEvidence


class AgentResponse(BaseModel):

    agent: str

    status: str = Field(default="success", pattern="^(success|partial|failed)$")

    output: str

    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    execution_time: float = Field(ge=0.0)

    sources: list[SourceEvidence] = Field(default_factory=list)

    metadata: dict[str, Any] = Field(default_factory=dict)

    findings: list[FactCheckFinding] = Field(default_factory=list)