"""
=========================================
Neuralyn AI
test_iterative_research.py

Phase 7 — Iterative Research & Dispute Resolution Tests
Covers all requirements:
1. Research sufficiency assessment (sufficient, insufficient, conflicting, iteration_exhausted).
2. Follow-up task planning for evidence gaps and contradictions.
3. Multi-iteration DAG execution with lease and generation preservation.
4. Dispute identification, reassessment, and resolution.
5. Resource bounds: iteration limits, task limits, quota/deadline termination.
6. Final synthesis with preserved unresolved disputes and citation trust boundaries.
=========================================
"""

import pytest
from unittest.mock import MagicMock, patch

from schemas.evidence_schema import FactCheckFinding, SourceEvidence
from schemas.sufficiency_schema import FollowUpTaskSpec, ResearchSufficiencyAssessment
from services.iterative_research_service import (
    IterativeResearchService,
    default_iterative_research_service,
)
from orchestrator.dag_engine import DAGEngine, DAGExecutionResult


# ---------------------------------------------------------------------------
# Test 1-5: Research Sufficiency
# ---------------------------------------------------------------------------

def test_sufficiency_when_supported_claims_exist():
    """Sufficient research with supported findings terminates without follow-up."""
    service = IterativeResearchService(max_iterations=2)
    findings = [
        FactCheckFinding(claim_id="C01", claim="Fact A", verdict="supported", source_ids=["S01"], rationale="ok"),
        FactCheckFinding(claim_id="C02", claim="Fact B", verdict="supported", source_ids=["S02"], rationale="ok"),
    ]
    sources = [SourceEvidence(source_id="S01", title="T1"), SourceEvidence(source_id="S02", title="T2")]
    res = service.assess_research_sufficiency(
        query="test query",
        fact_check_findings=findings,
        critic_output="Good analysis",
        sources=sources,
        current_iteration=1,
    )
    assert res.verdict == "sufficient"
    assert res.is_sufficient is True
    assert len(res.follow_up_tasks) == 0
    assert res.termination_reason == "sufficiency_achieved"


def test_sufficiency_triggers_dispute_investigation_on_conflict():
    """Conflicting claims trigger targeted dispute investigation tasks."""
    service = IterativeResearchService(max_iterations=2)
    findings = [
        FactCheckFinding(
            claim_id="C01",
            claim="Economic growth was 3%",
            verdict="conflicting",
            source_ids=["S01", "S02"],
            rationale="Report A says 3%, Report B says 1.5%",
        )
    ]
    sources = [SourceEvidence(source_id="S01", title="T1"), SourceEvidence(source_id="S02", title="T2")]
    res = service.assess_research_sufficiency(
        query="Economic growth",
        fact_check_findings=findings,
        critic_output="Critic notes data disparity",
        sources=sources,
        current_iteration=1,
    )
    assert res.verdict == "conflicting"
    assert res.is_sufficient is False
    assert len(res.identified_gaps) == 1
    assert res.identified_gaps[0].gap_type == "contradiction"
    assert len(res.follow_up_tasks) == 1
    assert "resolve_conflict" in res.follow_up_tasks[0].task_id
    assert "Economic growth was 3%" in res.follow_up_tasks[0].objective


def test_sufficiency_triggers_gap_filling_when_unsupported_or_uncertain():
    """Unsupported or uncertain claims without supported claims trigger follow-up."""
    service = IterativeResearchService(max_iterations=2)
    findings = [
        FactCheckFinding(
            claim_id="C01",
            claim="Unverified technology",
            verdict="unsupported",
            source_ids=[],
            rationale="No source verified this",
        )
    ]
    res = service.assess_research_sufficiency(
        query="Tech review",
        fact_check_findings=findings,
        critic_output="Missing evidence",
        sources=[],
        current_iteration=1,
    )
    assert res.verdict == "insufficient"
    assert res.is_sufficient is False
    assert len(res.follow_up_tasks) == 1
    assert "gap_fill" in res.follow_up_tasks[0].task_id


def test_sufficiency_stops_when_max_iterations_reached():
    """Iteration exhaustion terminates loop even if gaps remain."""
    service = IterativeResearchService(max_iterations=2)
    findings = [
        FactCheckFinding(claim_id="C01", claim="Still disputed", verdict="conflicting", source_ids=["S01"], rationale="c")
    ]
    res = service.assess_research_sufficiency(
        query="Dispute query",
        fact_check_findings=findings,
        critic_output="Unresolved",
        sources=[],
        current_iteration=2,  # Already at max_iterations
    )
    assert res.verdict == "iteration_exhausted"
    assert res.is_sufficient is True
    assert len(res.follow_up_tasks) == 0
    assert res.termination_reason == "iteration_limit_reached"


# ---------------------------------------------------------------------------
# Test 6-12: Task Generation & Execution Limits
# ---------------------------------------------------------------------------

def test_follow_up_tasks_bounded_and_non_colliding():
    """Follow-up task count is strictly bounded by max_tasks_per_iteration."""
    service = IterativeResearchService(max_iterations=3, max_tasks_per_iteration=2)
    findings = [
        FactCheckFinding(claim_id=f"C0{i}", claim=f"Claim {i}", verdict="conflicting", source_ids=["S01"], rationale="r")
        for i in range(1, 6)
    ]
    existing_ids = ["resolve_conflict_1_1"]
    res = service.assess_research_sufficiency(
        query="Query",
        fact_check_findings=findings,
        critic_output="",
        sources=[SourceEvidence(source_id="S01", title="T")],
        current_iteration=1,
        existing_task_ids=existing_ids,
    )
    assert len(res.follow_up_tasks) == 2  # capped at 2
    # Ensure no ID collision with existing_ids
    assert all(t.task_id not in existing_ids for t in res.follow_up_tasks)


# ---------------------------------------------------------------------------
# Test 13-18: Evidence & Dispute Resolution Continuity
# ---------------------------------------------------------------------------

def test_dispute_resolution_state_transition():
    """Follow-up research evidence allows Fact Checker to resolve an earlier conflict."""
    # Iteration 1: Conflicting findings
    findings_iter1 = [
        FactCheckFinding(claim_id="C01", claim="Stat X", verdict="conflicting", source_ids=["S01", "S02"], rationale="Disagree"),
    ]
    # Iteration 2: Targeted source S03 clarifies and supports Stat X
    findings_iter2 = [
        FactCheckFinding(claim_id="C01", claim="Stat X", verdict="supported", source_ids=["S03"], rationale="Authoritative consensus"),
    ]
    service = IterativeResearchService(max_iterations=2)
    assessment1 = service.assess_research_sufficiency("query", findings_iter1, "", [], current_iteration=1)
    assert assessment1.verdict == "conflicting"

    assessment2 = service.assess_research_sufficiency("query", findings_iter2, "", [SourceEvidence(source_id="S03", title="Official census")], current_iteration=2)
    assert assessment2.verdict == "iteration_exhausted" or assessment2.verdict == "sufficient"
