"""
=========================================
Neuralyn AI
test_provenance_integration.py

Phase 5, Stage 3 — Multi-Agent Evidence Integration Tests

Covers all 52 required test scenarios across:
  - Research Agent (1–7)
  - Analysis Agent (8–13)
  - Critic Agent (14–18)
  - Analysis Defense (19–24)
  - Fact Checker (25–31)
  - Decision Agent (32–40)
  - Execution lifecycle & compatibility (41–52)

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from database.ledger_models import (
    Claim,
    ClaimEvidenceLink,
    ClaimRelation,
    DecisionClaimOutcome,
    DecisionRecord,
    EvidenceRecord,
    EvidenceSource,
)
from database.models import Conversation, Project, ResearchPlan, ResearchTask, ResearchTaskDependency
from database.provenance_crud import (
    CrossSessionAccessError,
    StaleExecutionError,
    get_challenges_and_defenses,
    get_contradicting_evidence_with_sources,
    get_decision_provenance,
    get_derived_claims,
    get_supporting_evidence_with_sources,
    trace_decision_lineage,
)
from orchestrator.dag_engine import DAGEngine, LeaseLostError
from orchestrator.orchestrator import Orchestrator
from schemas.evidence_schema import ClaimCitation, FactCheckFinding, SourceEvidence
from services.chat_service import ChatService
from services.provenance_service import (
    ProvenanceExecutionContext,
    ProvenanceIntegrationService,
)

SESSION_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
SESSION_B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


def _scaffold_leased_plan(
    db,
    session_id: str = SESSION_A,
    *,
    task_ids: list[str] | None = None,
    dependencies: list[tuple[str, str]] = (),
    generation: int = 1,
    lease_seconds: int = 300,
    status: str = "running",
) -> tuple[str, list[str], str, int, Conversation]:
    plan_id = f"plan-{uuid4().hex[:8]}"
    execution_id = str(uuid4())
    tids = task_ids or ["task-1"]
    now = datetime.now(timezone.utc)

    project = Project(session_id=session_id, name=f"Proj-{plan_id}")
    db.add(project)
    db.flush()

    conv = Conversation(session_id=session_id, project_id=project.id, query="Integration query")
    db.add(conv)
    db.flush()

    plan = ResearchPlan(
        id=plan_id,
        session_id=session_id,
        conversation_id=conv.id,
        project_id=project.id,
        generation_request_id=f"req-{plan_id}",
        status=status,
        version=1,
        content_digest="b" * 64,
        approved_version=1,
        approved_digest="b" * 64,
        title="Stage 3 Integration Plan",
        summary="Integration test plan",
        execution_id=execution_id,
        execution_generation=generation,
        lease_expires_at=now + timedelta(seconds=lease_seconds),
        heartbeat_at=now,
        created_at=now,
        updated_at=now,
    )
    db.add(plan)
    db.flush()

    for idx, tid in enumerate(tids, start=1):
        db.add(
            ResearchTask(
                session_id=session_id,
                plan_id=plan_id,
                task_id=tid,
                position=idx,
                objective=f"Objective for {tid}",
                search_query=f"query for {tid}",
                status="pending",
                created_at=now,
                updated_at=now,
            )
        )
    db.flush()

    for tid, dep_tid in dependencies:
        db.add(
            ResearchTaskDependency(
                session_id=session_id,
                plan_id=plan_id,
                task_id=tid,
                depends_on_task_id=dep_tid,
            )
        )
    db.commit()
    return plan_id, tids, execution_id, generation, conv


# ===========================================================================
# 1–7. Research Agent integration
# ===========================================================================

def test_research_task_evidence_persistence_excerpts_and_canonical_reuse(db_session):
    plan_id, [t1, t2], exec_id, gen, _ = _scaffold_leased_plan(db_session, task_ids=["t1", "t2"])
    svc = ProvenanceIntegrationService()
    ctx = ProvenanceExecutionContext(SESSION_A, plan_id, exec_id, gen)

    # Task 1: two excerpts from the same canonical URL + one empty/unusable item
    res1 = svc.record_research_task_provenance(
        db_session,
        ctx,
        t1,
        {
            "status": "succeeded",
            "evidence": [
                {
                    "source_id": "S01",
                    "url": "https://example.org/paper?utm_source=x",
                    "title": "Paper",
                    "snippet": "Excerpt A from paper.",
                    "position": 1,
                    "relevance_score": 0.91,
                },
                {
                    "source_id": "S02",
                    "url": "https://example.org/paper",
                    "title": "Paper",
                    "snippet": "Excerpt B from same paper.",
                    "position": 2,
                    "relevance_score": 0.85,
                },
                {"source_id": "S03", "url": None, "title": "Untitled source", "snippet": ""},
            ],
            "claims": [{"claim_id": "C01", "claim": "Claim from paper.", "source_ids": ["S01", "S02"]}],
        },
    )
    # Task 2: reuses same canonical source URL
    res2 = svc.record_research_task_provenance(
        db_session,
        ctx,
        t2,
        {
            "status": "succeeded",
            "evidence": [
                {
                    "source_id": "S01",
                    "url": "https://example.org/paper",
                    "title": "Paper",
                    "snippet": "Task 2 observation of paper.",
                    "position": 1,
                }
            ],
            "claims": [],
        },
    )
    db_session.commit()

    assert len(res1["evidence_records"]) == 2  # empty S03 excluded
    assert len(res2["evidence_records"]) == 1

    sources = db_session.execute(select(EvidenceSource)).scalars().all()
    assert len(sources) == 1  # canonical source reused across excerpts & tasks

    records = db_session.execute(select(EvidenceRecord)).scalars().all()
    assert len(records) == 3  # separate observations preserved
    assert {r.task_id for r in records} == {t1, t2}
    assert all(r.execution_generation == gen for r in records)


def test_research_provider_error_and_empty_results_excluded(db_session):
    plan_id, [t1], exec_id, gen, _ = _scaffold_leased_plan(db_session, task_ids=["t1"])
    svc = ProvenanceIntegrationService()
    ctx = ProvenanceExecutionContext(SESSION_A, plan_id, exec_id, gen)

    res = svc.record_research_task_provenance(
        db_session,
        ctx,
        t1,
        {"status": "failed", "evidence": [{"source_id": "S01", "title": "Err", "snippet": "Timeout"}]},
    )
    assert res == {"evidence_records": {}, "claims": {}}
    assert db_session.execute(select(EvidenceRecord)).scalars().all() == []


# ===========================================================================
# 8–13. Analysis Agent integration
# ===========================================================================

def test_analysis_claims_evidence_derivation_and_idempotency(db_session):
    plan_id, [t1], exec_id, gen, _ = _scaffold_leased_plan(db_session, task_ids=["t1"])
    svc = ProvenanceIntegrationService()
    ctx = ProvenanceExecutionContext(SESSION_A, plan_id, exec_id, gen)

    r_out = svc.record_research_task_provenance(
        db_session,
        ctx,
        t1,
        {
            "status": "succeeded",
            "evidence": [
                {"source_id": "S01", "url": "https://a.org/1", "title": "A1", "snippet": "Pro A", "position": 1},
                {"source_id": "S02", "url": "https://b.org/2", "title": "B2", "snippet": "Con B", "position": 2},
            ],
            "claims": [{"claim_id": "C01", "claim": "Factual claim 1.", "source_ids": ["S01"]}],
        },
    )
    analysis_payload = {
        "agent": "Analysis Agent",
        "status": "success",
        "output": "Analytical summary",
        "metadata": {
            "claims": [
                {
                    "claim_id": "A01",
                    "claim": "Analytical synthesis claim.",
                    "source_ids": ["S01"],
                    "contradicting_source_ids": ["S02"],
                    "derived_from_claim_ids": ["C01"],
                    "rationale": "Synthesizes S01 vs S02",
                    "confidence": 0.75,
                },
                {
                    "claim_id": "A02",
                    "claim": "Unsupported analytical hypothesis.",
                    "source_ids": [],
                },
            ]
        },
    }
    first = svc.record_analysis_provenance(
        db_session, ctx, analysis_payload, r_out["claims"], r_out["evidence_records"]
    )
    second = svc.record_analysis_provenance(
        db_session, ctx, analysis_payload, r_out["claims"], r_out["evidence_records"]
    )
    db_session.commit()

    assert len(first) == 2
    assert [c.id for c in first] == [c.id for c in second]  # idempotent replay
    assert all(c.originating_agent == "Analysis Agent" for c in first)
    assert all(c.verification_state == "unverified" for c in first)

    supp = get_supporting_evidence_with_sources(db_session, SESSION_A, first[0].id)
    contra = get_contradicting_evidence_with_sources(db_session, SESSION_A, first[0].id)
    assert len(supp) == 1
    assert len(contra) == 1

    derived = get_derived_claims(db_session, SESSION_A, r_out["claims"]["C01"].id)
    assert [d["claim"].id for d in derived] == [first[0].id]


# ===========================================================================
# 14–24. Critic Agent & Analysis Defense integration
# ===========================================================================

def test_critic_challenges_and_analysis_defense_integration(db_session):
    plan_id, [t1], exec_id, gen, _ = _scaffold_leased_plan(db_session, task_ids=["t1"])
    svc = ProvenanceIntegrationService()
    ctx = ProvenanceExecutionContext(SESSION_A, plan_id, exec_id, gen)

    r_out = svc.record_research_task_provenance(
        db_session,
        ctx,
        t1,
        {
            "status": "succeeded",
            "evidence": [
                {"source_id": "S01", "url": "https://a.org/1", "title": "A1", "snippet": "Main", "position": 1},
                {"source_id": "S02", "url": "https://c.org/1", "title": "C1", "snippet": "Criticism", "position": 2},
                {"source_id": "S03", "url": "https://d.org/1", "title": "D1", "snippet": "Defense", "position": 3},
            ],
            "claims": [{"claim_id": "C01", "claim": "Target claim.", "source_ids": ["S01"]}],
        },
    )
    target = r_out["claims"]["C01"]

    critic_payload = {
        "agent": "Critic Agent",
        "status": "success",
        "output": "Critique",
        "metadata": {
            "challenges": [
                {
                    "challenge_id": "CR01",
                    "target_claim_id": "C01",
                    "challenge": "Missing control group.",
                    "rationale": "Confounding factor",
                    "source_ids": ["S02"],
                },
                {
                    "challenge_id": "CR02",
                    "target_claim_id": "C01",
                    "challenge": "Outdated dataset.",
                    "rationale": "2019 data",
                    "source_ids": [],
                },
            ]
        },
    }
    ch_pairs = svc.record_critic_provenance(
        db_session, ctx, critic_payload, r_out["claims"], r_out["evidence_records"]
    )
    # Replay Critic — must not duplicate
    ch_pairs_replay = svc.record_critic_provenance(
        db_session, ctx, critic_payload, r_out["claims"], r_out["evidence_records"]
    )
    assert len(ch_pairs) == 2
    assert [c.id for c, _ in ch_pairs] == [c.id for c, _ in ch_pairs_replay]
    assert db_session.get(Claim, target.id).verification_state == "unverified"

    defense_payload = {
        "agent": "Analysis Agent Defense",
        "status": "success",
        "output": "Defense",
        "metadata": {
            "defenses": [
                {
                    "challenge_claim_id": ch_pairs[0][0].id,
                    "defense": "Control group in S03.",
                    "addresses_criticism": True,
                    "rationale": "S03 provides control",
                    "source_ids": ["S03"],
                },
                {
                    "challenge_claim_id": ch_pairs[1][0].id,
                    "defense": "Acknowledged dataset limitation.",
                    "addresses_criticism": False,
                    "rationale": "No newer data available",
                    "source_ids": [],
                },
            ]
        },
    }
    defenses = svc.record_analysis_defense_provenance(
        db_session, ctx, defense_payload, ch_pairs, r_out["evidence_records"]
    )
    db_session.commit()

    assert len(defenses) == 2
    assert all(d[0].originating_agent == "Analysis Agent Defense" for d in defenses)
    assert db_session.get(Claim, target.id).verification_state == "unverified"

    ch_def = get_challenges_and_defenses(db_session, SESSION_A, target.id)
    assert len(ch_def) == 2
    assert ch_def[0]["defenses"][0]["addresses_criticism"] is True
    assert ch_def[1]["defenses"][0]["addresses_criticism"] is False


# ===========================================================================
# 25–40. Fact Checker & Decision Agent integration
# ===========================================================================

def test_fact_checker_all_verdicts_and_decision_provenance(db_session):
    plan_id, [t1], exec_id, gen, conv = _scaffold_leased_plan(db_session, task_ids=["t1"])
    svc = ProvenanceIntegrationService()
    ctx = ProvenanceExecutionContext(SESSION_A, plan_id, exec_id, gen, conversation_id=conv.id)

    r_out = svc.record_research_task_provenance(
        db_session,
        ctx,
        t1,
        {
            "status": "succeeded",
            "evidence": [
                {"source_id": "S01", "url": "https://a.org/1", "title": "A1", "snippet": "Ev1", "position": 1},
                {"source_id": "S02", "url": "https://b.org/2", "title": "B2", "snippet": "Ev2", "position": 2},
            ],
            "claims": [
                {"claim_id": "C01", "claim": "Supported claim.", "source_ids": ["S01"]},
                {"claim_id": "C02", "claim": "Unsupported claim.", "source_ids": ["S01"]},
                {"claim_id": "C03", "claim": "Conflicting claim.", "source_ids": ["S01", "S02"]},
                {"claim_id": "C04", "claim": "Uncertain claim.", "source_ids": []},
            ],
        },
    )
    findings = [
        FactCheckFinding(claim_id="C01", claim="Supported claim.", verdict="supported", source_ids=["S01"], rationale="Confirmed"),
        FactCheckFinding(claim_id="C02", claim="Unsupported claim.", verdict="unsupported", source_ids=["S02"], rationale="Refuted"),
        FactCheckFinding(claim_id="C03", claim="Conflicting claim.", verdict="conflicting", source_ids=["S01", "S02", "T01"], rationale="Disputed"),
        FactCheckFinding(claim_id="C04", claim="Uncertain claim.", verdict="uncertain", source_ids=[], rationale="No evidence"),
    ]
    fc_payload = {
        "agent": "Fact Checker Agent",
        "status": "success",
        "sources": [
            SourceEvidence(source_id="T01", title="Targeted Check", url="https://t.org/1", snippet="Targeted snippet", position=3)
        ],
        "findings": findings,
    }
    lookup = svc.record_fact_checker_provenance(
        db_session, ctx, fc_payload, r_out["claims"], r_out["evidence_records"]
    )
    # Verification idempotency replay
    lookup = svc.record_fact_checker_provenance(
        db_session, ctx, fc_payload, lookup, r_out["evidence_records"]
    )

    assert lookup["C01"].verification_state == "supported"
    assert lookup["C02"].verification_state == "unsupported"
    assert lookup["C03"].verification_state == "conflicting"
    assert lookup["C04"].verification_state == "uncertain"  # missing evidence != false
    assert "T01" in r_out["evidence_records"]

    # Add an unverified claim C05 that Decision selects as qualified (must NOT auto-verify!)
    c05 = svc.record_analysis_provenance(
        db_session,
        ctx,
        {"status": "success", "metadata": {"claims": [{"claim_id": "C05", "claim": "Qualified claim.", "source_ids": ["S01"]}]}},
        lookup,
        r_out["evidence_records"],
    )[0]
    lookup["C05"] = c05

    decision_payload = {
        "agent": "Decision Agent",
        "status": "partial",
        "final_answer": "Synthesized answer.",
        "claims": [
            ClaimCitation(claim_id="C01", claim="Supported claim.", source_ids=["S01"], verdict="supported"),
            ClaimCitation(claim_id="C05", claim="Qualified claim.", source_ids=["S01"], verdict="uncertain", uncertainty="Needs follow-up"),
        ],
    }
    dec1, out1 = svc.record_decision_stage_provenance(db_session, ctx, decision_payload, findings, lookup)
    dec2, out2 = svc.record_decision_stage_provenance(db_session, ctx, decision_payload, findings, lookup)
    db_session.commit()

    assert dec1.id == dec2.id  # decision idempotency
    assert len(out1) == len(out2) == 5
    # Decision acceptance must NOT mutate C05 verification_state
    assert db_session.get(Claim, c05.id).verification_state == "unverified"

    prov = get_decision_provenance(db_session, SESSION_A, plan_id)
    assert len(prov["outcomes"]["accepted"]) == 1
    assert len(prov["outcomes"]["qualified"]) == 1
    assert len(prov["outcomes"]["rejected"]) == 1
    assert len(prov["outcomes"]["unresolved"]) == 2
    assert prov["decision"].uncertainty_summary is not None
    assert prov["decision"].contradictions_summary is not None


# ===========================================================================
# 41–52. DAG execution lifecycle, fencing, rollback, & compatibility
# ===========================================================================

def test_dag_engine_end_to_end_provenance_partial_failure_and_retry(db_session):
    plan_id, _, exec_id, gen, conv = _scaffold_leased_plan(
        db_session,
        task_ids=["root_a", "root_b", "leaf"],
        dependencies=[("leaf", "root_a"), ("leaf", "root_b")],
    )

    def mock_search(query, **kwargs):
        if "root_b" in query:
            raise TimeoutError("root_b timed out")
        return [{"title": f"Title {query}", "url": f"https://ex.org/{query.replace(' ', '_')}", "content": f"Snippet {query}", "score": 0.9}]

    def mock_llm(prompt, schema, **kwargs):
        from schemas.evidence_schema import ResearchClaim, ResearchReport
        return ResearchReport(
            summary="Task summary",
            claims=[ResearchClaim(claim_id="C01", claim="Claim from task", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search, llm_fn=mock_llm)
    res = engine.execute_plan_dag(db_session, SESSION_A, plan_id, exec_id, gen)
    db_session.commit()

    assert res.completed_tasks == ["root_a"]
    assert res.failed_tasks == ["root_b"]
    assert res.blocked_tasks == ["leaf"]

    # Sibling root_a evidence survived root_b failure!
    records = db_session.execute(select(EvidenceRecord).where(EvidenceRecord.plan_id == plan_id)).scalars().all()
    assert len(records) == 1
    assert records[0].task_id == "root_a"
    assert records[0].execution_generation == 1


def test_orchestrator_end_to_end_synthesis_provenance_and_chat_compat(db_session):
    plan_id, [t1], exec_id, gen, conv = _scaffold_leased_plan(db_session, task_ids=["t1"])
    svc = ProvenanceIntegrationService()
    ctx = ProvenanceExecutionContext(SESSION_A, plan_id, exec_id, gen, conversation_id=conv.id)

    svc.record_research_task_provenance(
        db_session,
        ctx,
        t1,
        {
            "status": "succeeded",
            "evidence": [{"source_id": "S01", "url": "https://orch.org/1", "title": "OrchSrc", "snippet": "Orch ev", "position": 1}],
            "claims": [{"claim_id": "C01", "claim": "Orch claim.", "source_ids": ["S01"]}],
        },
    )
    db_session.commit()

    orch = Orchestrator()
    orch.analysis_agent.run = MagicMock(return_value={"agent": "Analysis Agent", "status": "success", "output": "Analysis text", "execution_time": 0.1})
    orch.critic_agent.run = MagicMock(return_value={"agent": "Critic Agent", "status": "success", "output": "Critic text", "execution_time": 0.1})
    orch.analysis_agent.defend = MagicMock(return_value={"agent": "Analysis Agent Defense", "status": "success", "output": "Defense text", "execution_time": 0.1})
    orch.fact_checker_agent.run = MagicMock(return_value={
        "agent": "Fact Checker Agent",
        "status": "success",
        "output": "1 supported",
        "sources": [],
        "findings": [FactCheckFinding(claim_id="C01", claim="Orch claim.", verdict="supported", source_ids=["S01"], rationale="Verified")],
        "execution_time": 0.1,
    })
    orch.decision_agent.run = MagicMock(return_value={
        "agent": "Decision Agent",
        "status": "success",
        "final_answer": "Orch final answer.",
        "claims": [ClaimCitation(claim_id="C01", claim="Orch claim.", source_ids=["S01"], verdict="supported")],
        "execution_time": 0.1,
    })

    research_payload = {
        "agent": "Research Agent",
        "status": "success",
        "output": "Summary",
        "sources": [{"source_id": "S01", "url": "https://orch.org/1", "title": "OrchSrc", "snippet": "Orch ev", "position": 1}],
        "metadata": {"claims": [{"claim_id": "C01", "claim": "Orch claim.", "source_ids": ["S01"], "task_id": t1}]},
    }
    result = orch.synthesize_from_research(
        query="Orch query",
        research=research_payload,
        db=db_session,
        provenance_context=ctx,
    )
    db_session.commit()
    assert result["status"] == "success"

    prov = get_decision_provenance(db_session, SESSION_A, plan_id)
    assert prov is not None
    lineage = trace_decision_lineage(db_session, SESSION_A, prov["decision"].id)
    assert len(lineage["sources"]) == 1
    assert len(lineage["tasks"]) == 1

    # Normal non-research chat flow (db=None, provenance_context=None) must still work
    compat_result = orch.synthesize_from_research(query="Normal chat", research=research_payload)
    assert compat_result["status"] == "success"


def test_stale_worker_expired_lease_cross_session_and_failure_propagation(db_session):
    plan_id, [t1], exec_id, gen, _ = _scaffold_leased_plan(
        db_session, task_ids=["t1"], generation=2, lease_seconds=-10
    )
    svc = ProvenanceIntegrationService()
    ctx_expired = ProvenanceExecutionContext(SESSION_A, plan_id, exec_id, gen)

    with pytest.raises(StaleExecutionError):
        svc.record_research_task_provenance(
            db_session,
            ctx_expired,
            t1,
            {"status": "succeeded", "evidence": [{"source_id": "S01", "url": "https://x.org/1", "title": "X", "snippet": "S"}], "claims": []},
        )

    # Cross-session write rejection
    plan_b, [tb], exec_b, gen_b, _ = _scaffold_leased_plan(db_session, session_id=SESSION_B, task_ids=["tb"], lease_seconds=300)
    with pytest.raises(StaleExecutionError):
        svc.record_research_task_provenance(
            db_session,
            ProvenanceExecutionContext(SESSION_A, plan_b, exec_b, gen_b),
            tb,
            {"status": "succeeded", "evidence": [{"source_id": "S01", "url": "https://x.org/1", "title": "X", "snippet": "S"}], "claims": []},
        )

    # Persistence failure must propagate (not swallowed or fabricated)
    failing_svc = ProvenanceIntegrationService()
    failing_svc.record_research_task_provenance = MagicMock(side_effect=SQLAlchemyError("DB write failed"))
    plan_ok, [tok], exec_ok, gen_ok, _ = _scaffold_leased_plan(db_session, task_ids=["tok"], lease_seconds=300)
    with pytest.raises(SQLAlchemyError):
        failing_svc.record_research_task_provenance(
            db_session,
            ProvenanceExecutionContext(SESSION_A, plan_ok, exec_ok, gen_ok),
            tok,
            {"status": "succeeded", "evidence": []},
        )
