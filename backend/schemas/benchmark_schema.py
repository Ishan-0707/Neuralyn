"""
=========================================
Neuralyn AI
benchmark_schema.py

Phase 12 — Evaluation Lab & Reliability Benchmarks Schemas.

Author: Ishan Kumar
=========================================
"""

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


class BenchmarkTestCase(BaseModel):
    case_id: str
    category: str  # e.g., "scientific", "market", "adversarial", "factual"
    question: str
    reference_answer: str
    reference_sources: list[dict[str, str]] = Field(default_factory=list)  # list of {"source_id": "...", "title": "...", "url": "...", "snippet": "..."}
    verifiable_claims: list[str] = Field(default_factory=list)
    fabricated_or_misleading_claims: list[str] = Field(default_factory=list)


class BaselineStatus(BaseModel):
    mode: Literal["live_model", "stored_baseline", "estimated_offline"] = "estimated_offline"
    model_name: str | None = None
    description: str


class AgentEvaluationResult(BaseModel):
    agent_name: str  # "research", "analysis", "critic", "fact_checker", "decision"
    status: str
    execution_time_seconds: float
    output_summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class BenchmarkRunMetrics(BaseModel):
    citation_recall: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    hallucination_rejection_rate: float = Field(ge=0.0, le=1.0)
    evidence_coverage: float = Field(ge=0.0, le=1.0)
    baseline_status: BaselineStatus
    baseline_citation_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    baseline_hallucination_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    pipeline_latency_seconds: float = Field(ge=0.0)
    baseline_latency_seconds: float | None = Field(default=None, ge=0.0)
    total_test_cases: int = Field(ge=1)
    passed_test_cases: int = Field(ge=0)
    provider_name: str | None = None
    model_name: str | None = None
    structured_validity_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    fallback_count: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ProviderComparisonMetrics(BaseModel):
    provider: str
    model: str
    mode: Literal["live_model", "estimated_offline"] = "estimated_offline"
    structured_validity_rate: float = Field(ge=0.0, le=1.0)
    citation_recall: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    evidence_coverage: float = Field(ge=0.0, le=1.0)
    hallucination_rejection_rate: float = Field(ge=0.0, le=1.0)
    avg_latency_seconds: float = Field(ge=0.0)
    failure_rate: float = Field(ge=0.0, le=1.0)
    total_tokens: int = Field(default=0, ge=0)
    fallback_frequency: int = Field(default=0, ge=0)


class BenchmarkCaseEvaluationResult(BaseModel):
    case_id: str
    question: str
    category: str
    neuralyn_final_answer: str
    baseline_answer: str | None = None
    baseline_mode: str = "estimated_offline"
    citation_recall: float
    citation_precision: float
    hallucination_rejection_rate: float
    supported_claims_count: int
    unsupported_claims_count: int
    conflicting_claims_count: int
    cited_source_ids: list[str]
    latency_seconds: float
    agent_evaluations: list[AgentEvaluationResult] = Field(default_factory=list)
    status: str = "passed"
    error_message: str | None = None


class EvaluatorConfiguration(BaseModel):
    dataset_version: str = "1.0.0"
    evaluator_version: str = "1.1.0"
    algorithm: str = "semantic_overlap_and_citation_graph"
    rejection_keyword_threshold: float = 0.5
    offline_mode: bool = True


class BenchmarkRunSummary(BaseModel):
    run_id: str
    session_id: str
    evaluator_config: EvaluatorConfiguration
    created_at: datetime
    metrics: BenchmarkRunMetrics
    case_results: list[BenchmarkCaseEvaluationResult] = Field(default_factory=list)
    provider_comparisons: list[ProviderComparisonMetrics] = Field(default_factory=list)


class BenchmarkRunRequest(BaseModel):
    dataset_name: str = "default_offline"
    categories: list[str] | None = None
    max_cases: int | None = Field(default=None, ge=1, le=50)
    compare_with_baseline: bool = True
    evaluate_individual_agents: bool = True
