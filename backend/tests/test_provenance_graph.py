"""
=========================================
Neuralyn AI
test_provenance_graph.py

Phase 5, Stage 2 — Provenance Graph & Evidence Lineage Tests

Covers all 27 required categories:
  1.  Evidence-to-task lineage
  2.  Evidence-to-source lineage
  3.  Claim-to-evidence relationships
  4.  Supporting evidence retrieval
  5.  Contradicting evidence retrieval
  6.  Claim-to-claim derivation
  7.  Challenge relationships
  8.  Analysis Defense relationships
  9.  Fact Checker verification provenance
  10. Decision provenance
  11. Accepted and rejected claims
  12. Unresolved contradictions
  13. Duplicate relationship prevention
  14. Claim idempotency
  15. Historical execution preservation
  16. Stale-generation write rejection
  17. Cross-session access rejection
  18. Transactional relationship creation
  19. Cyclic claim derivation rejection
  20. Bounded graph traversal
  21. Deterministic graph query results
  22. Meaningful URL query parameter preservation
  23. Tracking parameter normalization
  24. Multiple excerpts from one source
  25. Partial DAG execution lineage
  26. Migration 0013 upgrade / downgrade / re-upgrade
  27. Existing evidence ledger & migration regression compatibility

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from database.ledger_crud import (
    compute_source_key,
    create_claim,
    create_claim_evidence_link,
    create_evidence_record,
    get_or_create_evidence_source,
)
from database.ledger_models import (
    Claim,
    ClaimEvidenceLink,
    ClaimRelation,
    DecisionClaimOutcome,
    DecisionRecord,
    EvidenceRecord,
)
from database.models import Conversation, Project, ResearchPlan, ResearchTask
from database.provenance_crud import (
    CrossSessionAccessError,
    CyclicDerivationError,
    StaleExecutionError,
    assert_active_execution_lease,
    create_claim_idempotent,
    create_claim_relation,
    get_challenges_and_defenses,
    get_claims_for_evidence_observation,
    get_contradicting_evidence_with_sources,
    get_decision_provenance,
    get_derived_claims,
    get_source_with_observations,
    get_supporting_evidence_with_sources,
    get_verification_outcomes,
    record_agent_challenge,
    record_analysis_defense,
    record_claim_evidence_link_fenced,
    record_decision_provenance,
    record_fact_check_verification,
    record_task_evidence_fenced,
    trace_decision_lineage,
)
from schemas.ledger_schema import (
    ClaimCreate,
    ClaimEvidenceLinkCreate,
    ClaimRelationCreate,
    DecisionClaimOutcomeInput,
    DecisionRecordCreate,
    EvidenceRecordCreate,
    EvidenceSourceCreate,
)

SESSION_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
SESSION_B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


def get_alembic_config() -> Config:
    backend_dir = Path(__file__).resolve().parent.parent
    ini_path = (backend_dir / "alembic.ini").as_posix()
    config = Config(ini_path)
    config.set_main_option("script_location", (backend_dir / "alembic").as_posix())
    return config


def _scaffold_running_plan(
    db,
    session_id: str = SESSION_A,
    *,
    status: str = "running",
    generation: int = 1,
    lease_seconds: int = 300,
    task_ids: list[str] | None = None,
) -> tuple[str, list[str], str, int, int]:
    """Create project, conversation, leased plan, and tasks."""
    plan_id = f"plan-{uuid4().hex[:8]}"
    execution_id = str(uuid4())
    tids = task_ids or [f"task-{uuid4().hex[:8]}"]
    now = datetime.now(timezone.utc)

    project = Project(session_id=session_id, name=f"Proj-{plan_id}")
    db.add(project)
    db.flush()

    conv = Conversation(session_id=session_id, project_id=project.id, query="provenance query")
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
        content_digest="a" * 64,
        approved_version=1,
        approved_digest="a" * 64,
        title="Provenance Test Plan",
        summary="Summary",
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
                objective=f"Objective {tid}",
                search_query=f"query {tid}",
                status="pending",
                created_at=now,
                updated_at=now,
            )
        )
    db.commit()
    return plan_id, tids, execution_id, generation, conv.id


# ===========================================================================
# 1 & 2. Evidence-to-task and Evidence-to-source lineage
# ===========================================================================

def test_evidence_to_task_and_source_lineage(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(db_session)
    pairs = record_task_evidence_fenced(
        db_session,
        SESSION_A,
        plan_id,
        task_id,
        exec_id,
        gen,
        [
            (
                EvidenceSourceCreate(
                    original_url="https://example.org/report",
                    title="Primary Report",
                ),
                "Key finding snippet.",
                1,
                "tavily",
            )
        ],
    )
    db_session.commit()
    source, record = pairs[0]

    result = get_source_with_observations(db_session, SESSION_A, source.id)
    assert result is not None
    assert result["source"].id == source.id
    assert len(result["observations"]) == 1
    assert result["observations"][0].id == record.id
    assert result["observations"][0].task_id == task_id
    assert result["observations"][0].execution_id == exec_id
    assert result["observations"][0].execution_generation == gen


# ===========================================================================
# 3, 4, 5. Claim-to-evidence, supporting & contradicting retrieval
# ===========================================================================

def test_claim_to_evidence_supporting_and_contradicting_retrieval(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(db_session)
    pairs = record_task_evidence_fenced(
        db_session,
        SESSION_A,
        plan_id,
        task_id,
        exec_id,
        gen,
        [
            (EvidenceSourceCreate(original_url="https://s1.org/a", title="S1"), "Supports X", 1, "tavily"),
            (EvidenceSourceCreate(original_url="https://s2.org/b", title="S2"), "Contradicts X", 2, "tavily"),
        ],
    )
    rec_support = pairs[0][1]
    rec_contra = pairs[1][1]

    claim = create_claim_idempotent(
        db_session,
        ClaimCreate(
            idempotency_key="C01",
            external_claim_id="C01",
            session_id=SESSION_A,
            plan_id=plan_id,
            task_id=task_id,
            execution_id=exec_id,
            execution_generation=gen,
            claim_text="X is true.",
            claim_type="factual",
            originating_agent="Research Agent",
        ),
        require_active_lease=True,
    )
    record_claim_evidence_link_fenced(
        db_session,
        SESSION_A,
        plan_id,
        ClaimEvidenceLinkCreate(
            claim_id=claim.id,
            evidence_record_id=rec_support.id,
            relationship_type="supports",
            agent_role="Research Agent",
            confidence=0.9,
            execution_id=exec_id,
            execution_generation=gen,
            rationale="Direct match",
        ),
    )
    record_claim_evidence_link_fenced(
        db_session,
        SESSION_A,
        plan_id,
        ClaimEvidenceLinkCreate(
            claim_id=claim.id,
            evidence_record_id=rec_contra.id,
            relationship_type="contradicts",
            agent_role="Critic Agent",
            confidence=0.8,
            execution_id=exec_id,
            execution_generation=gen,
            rationale="Counter-evidence",
        ),
    )
    db_session.commit()

    linked_claims = get_claims_for_evidence_observation(db_session, SESSION_A, rec_support.id)
    assert len(linked_claims) == 1
    assert linked_claims[0]["claim"].id == claim.id

    supporting = get_supporting_evidence_with_sources(db_session, SESSION_A, claim.id)
    contradicting = get_contradicting_evidence_with_sources(db_session, SESSION_A, claim.id)
    assert [s["record"].id for s in supporting] == [rec_support.id]
    assert [c["record"].id for c in contradicting] == [rec_contra.id]
    # Supporting link must NOT auto-verify the claim
    assert db_session.get(Claim, claim.id).verification_state == "unverified"


# ===========================================================================
# 6. Claim-to-claim derivation
# ===========================================================================

def test_claim_to_claim_derivation(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(db_session)
    base_claim = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Base factual claim.", claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    derived_claim = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Analytical synthesis from base claim.", claim_type="analytical",
            originating_agent="Analysis Agent",
        ),
    )
    create_claim_relation(
        db_session,
        ClaimRelationCreate(
            session_id=SESSION_A, plan_id=plan_id,
            execution_id=exec_id, execution_generation=gen,
            source_claim_id=derived_claim.id,
            target_claim_id=base_claim.id,
            relationship_type="derived_from",
            agent_role="Analysis Agent",
            rationale="Synthesized from factual claim",
        ),
        require_active_lease=True,
    )
    db_session.commit()

    derived = get_derived_claims(db_session, SESSION_A, base_claim.id)
    assert len(derived) == 1
    assert derived[0]["claim"].id == derived_claim.id


# ===========================================================================
# 7 & 8. Challenge and Analysis Defense relationships
# ===========================================================================

def test_critic_challenge_and_analysis_defense_provenance(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(db_session)
    pairs = record_task_evidence_fenced(
        db_session, SESSION_A, plan_id, task_id, exec_id, gen,
        [(EvidenceSourceCreate(original_url="https://def.org/1", title="Defense Doc"), "Defense evidence", 1, "tavily")],
    )
    defense_rec = pairs[0][1]

    target_claim = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Analysis claim A.", claim_type="analytical",
            originating_agent="Analysis Agent",
        ),
    )
    critic_claim, _ = record_agent_challenge(
        db_session,
        session_id=SESSION_A,
        plan_id=plan_id,
        task_id=task_id,
        execution_id=exec_id,
        execution_generation=gen,
        target_claim_id=target_claim.id,
        challenge_text="Sample size is too small.",
        rationale="Weak assumption",
        require_active_lease=True,
    )
    defense_claim, def_to_ch, def_to_orig = record_analysis_defense(
        db_session,
        session_id=SESSION_A,
        plan_id=plan_id,
        task_id=task_id,
        execution_id=exec_id,
        execution_generation=gen,
        challenge_claim_id=critic_claim.id,
        challenged_claim_id=target_claim.id,
        defense_text="Follow-up cohort confirms effect.",
        addresses_criticism=True,
        rationale="Addressed with Defense Doc",
        defense_evidence_ids=[defense_rec.id],
        require_active_lease=True,
    )
    db_session.commit()

    pairs_out = get_challenges_and_defenses(db_session, SESSION_A, target_claim.id)
    assert len(pairs_out) == 1
    assert pairs_out[0]["challenge_claim"].id == critic_claim.id
    assert len(pairs_out[0]["defenses"]) == 1
    assert pairs_out[0]["defenses"][0]["defense_claim"].id == defense_claim.id
    assert pairs_out[0]["defenses"][0]["addresses_criticism"] is True
    assert def_to_ch.relationship_type == "defends"
    assert def_to_orig.relationship_type == "supports"


# ===========================================================================
# 9. Fact Checker verification provenance
# ===========================================================================

def test_fact_checker_verification_provenance(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(db_session)
    pairs = record_task_evidence_fenced(
        db_session, SESSION_A, plan_id, task_id, exec_id, gen,
        [(EvidenceSourceCreate(original_url="https://fc.org/1", title="FC Source"), "Verified fact", 1, "tavily")],
    )
    fc_rec = pairs[0][1]
    claim = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Verifiable claim.", claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    updated = record_fact_check_verification(
        db_session,
        session_id=SESSION_A,
        plan_id=plan_id,
        claim_id=claim.id,
        execution_id=exec_id,
        execution_generation=gen,
        verification_state="supported",
        rationale="Confirmed by FC Source",
        evidence_record_ids=[fc_rec.id],
        require_active_lease=True,
    )
    db_session.commit()

    assert updated.verification_state == "supported"
    assert updated.verified_at is not None
    outcomes = get_verification_outcomes(db_session, SESSION_A, plan_id, execution_id=exec_id, execution_generation=gen)
    assert len(outcomes) == 1
    assert outcomes[0].verification_state == "supported"


# ===========================================================================
# 10, 11, 12. Decision provenance, accepted/rejected, unresolved contradictions
# ===========================================================================

def test_decision_provenance_and_full_backwards_lineage_trace(db_session):
    plan_id, [task_id], exec_id, gen, conv_id = _scaffold_running_plan(db_session)
    pairs = record_task_evidence_fenced(
        db_session, SESSION_A, plan_id, task_id, exec_id, gen,
        [
            (EvidenceSourceCreate(original_url="https://src1.org/p", title="Src1"), "Evidence 1", 1, "tavily"),
            (EvidenceSourceCreate(original_url="https://src2.org/q", title="Src2"), "Contradiction 2", 2, "tavily"),
        ],
    )
    rec_1, rec_2 = pairs[0][1], pairs[1][1]

    c_base = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Accepted base claim.", claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    c_derived = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Derived conclusion claim.", claim_type="analytical",
            originating_agent="Analysis Agent",
        ),
    )
    c_rejected = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Rejected unsupported claim.", claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    c_unresolved = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Conflicting unresolved claim.", claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    record_claim_evidence_link_fenced(
        db_session, SESSION_A, plan_id,
        ClaimEvidenceLinkCreate(
            claim_id=c_base.id, evidence_record_id=rec_1.id,
            relationship_type="supports", agent_role="Research Agent",
            execution_id=exec_id, execution_generation=gen,
        ),
    )
    record_claim_evidence_link_fenced(
        db_session, SESSION_A, plan_id,
        ClaimEvidenceLinkCreate(
            claim_id=c_unresolved.id, evidence_record_id=rec_2.id,
            relationship_type="contradicts", agent_role="Fact Checker Agent",
            execution_id=exec_id, execution_generation=gen,
        ),
    )
    create_claim_relation(
        db_session,
        ClaimRelationCreate(
            session_id=SESSION_A, plan_id=plan_id,
            execution_id=exec_id, execution_generation=gen,
            source_claim_id=c_derived.id, target_claim_id=c_base.id,
            relationship_type="derived_from", agent_role="Analysis Agent",
        ),
    )

    decision, _ = record_decision_provenance(
        db_session,
        DecisionRecordCreate(
            session_id=SESSION_A,
            plan_id=plan_id,
            execution_id=exec_id,
            execution_generation=gen,
            conversation_id=conv_id,
            final_answer="Final decision answer.",
            decision_status="partial",
            uncertainty_summary="One unresolved conflict remains.",
            contradictions_summary="Src2 contradicts c_unresolved.",
            claim_outcomes=[
                DecisionClaimOutcomeInput(claim_id=c_derived.id, outcome="accepted", rationale="Grounded in c_base"),
                DecisionClaimOutcomeInput(claim_id=c_rejected.id, outcome="rejected", rationale="No evidence"),
                DecisionClaimOutcomeInput(claim_id=c_unresolved.id, outcome="unresolved", uncertainty_note="Conflicting sources"),
            ],
        ),
        require_active_lease=True,
    )
    db_session.commit()

    # Decision acceptance must NOT auto-verify c_derived!
    assert db_session.get(Claim, c_derived.id).verification_state == "unverified"

    prov = get_decision_provenance(db_session, SESSION_A, plan_id)
    assert prov is not None
    assert prov["decision"].id == decision.id
    assert len(prov["outcomes"]["accepted"]) == 1
    assert len(prov["outcomes"]["rejected"]) == 1
    assert len(prov["outcomes"]["unresolved"]) == 1
    assert len(prov["contradictory_evidence"]) == 1
    assert prov["contradictory_evidence"][0]["record"].id == rec_2.id

    lineage = trace_decision_lineage(db_session, SESSION_A, decision.id)
    assert lineage is not None
    traced_claim_ids = {c.id for c in lineage["claims"]}
    assert {c_derived.id, c_base.id, c_rejected.id, c_unresolved.id}.issubset(traced_claim_ids)
    assert {s.id for s in lineage["sources"]} == {pairs[0][0].id, pairs[1][0].id}
    assert len(lineage["tasks"]) == 1
    assert lineage["truncated"] is False


# ===========================================================================
# 13 & 14. Duplicate relationship prevention & Claim idempotency
# ===========================================================================

def test_duplicate_claim_relation_prevented(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(db_session)
    c1 = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="C1", claim_type="factual", originating_agent="Research Agent",
        ),
    )
    c2 = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="C2", claim_type="analytical", originating_agent="Analysis Agent",
        ),
    )
    rel = ClaimRelationCreate(
        session_id=SESSION_A, plan_id=plan_id,
        execution_id=exec_id, execution_generation=gen,
        source_claim_id=c2.id, target_claim_id=c1.id,
        relationship_type="derived_from", agent_role="Analysis Agent",
    )
    create_claim_relation(db_session, rel)
    with pytest.raises(IntegrityError):
        create_claim_relation(db_session, rel)


def test_claim_idempotency_prevents_duplicates_on_retry_without_overwriting(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(db_session)
    first = create_claim_idempotent(
        db_session,
        ClaimCreate(
            idempotency_key="Research Agent:C01",
            external_claim_id="C01",
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Original claim text.", claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    second = create_claim_idempotent(
        db_session,
        ClaimCreate(
            idempotency_key="Research Agent:C01",
            external_claim_id="C01",
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="Mutated retry text that must not overwrite.",
            claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    assert second.id == first.id
    assert second.claim_text == "Original claim text."


# ===========================================================================
# 15 & 16. Historical execution preservation & Stale-generation write rejection
# ===========================================================================

def test_stale_generation_and_expired_lease_rejected(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(
        db_session, generation=2, lease_seconds=300
    )
    # Wrong generation rejected
    with pytest.raises(StaleExecutionError):
        record_task_evidence_fenced(
            db_session, SESSION_A, plan_id, task_id, exec_id, 1,
            [(EvidenceSourceCreate(original_url="https://stale.org/1", title="Stale"), "x", 1, "tavily")],
        )
    # Wrong execution_id rejected
    with pytest.raises(StaleExecutionError):
        assert_active_execution_lease(db_session, SESSION_A, plan_id, str(uuid4()), 2)

    # Expired lease rejected
    future = datetime.now(timezone.utc) + timedelta(seconds=600)
    with pytest.raises(StaleExecutionError):
        assert_active_execution_lease(db_session, SESSION_A, plan_id, exec_id, 2, now=future)


def test_historical_execution_preserved_across_generations(db_session):
    plan_id, [task_id], exec_id_1, gen_1, _ = _scaffold_running_plan(db_session, generation=1)
    c1 = create_claim_idempotent(
        db_session,
        ClaimCreate(
            idempotency_key="C01",
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id_1, execution_generation=gen_1,
            claim_text="Gen 1 claim.", claim_type="factual", originating_agent="Research Agent",
        ),
    )
    # Advance plan to generation 2
    plan = db_session.get(ResearchPlan, plan_id)
    exec_id_2 = str(uuid4())
    plan.execution_id = exec_id_2
    plan.execution_generation = 2
    db_session.commit()

    c2 = create_claim_idempotent(
        db_session,
        ClaimCreate(
            idempotency_key="C01",
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id_2, execution_generation=2,
            claim_text="Gen 2 claim.", claim_type="factual", originating_agent="Research Agent",
        ),
        require_active_lease=True,
    )
    db_session.commit()
    assert c1.id != c2.id
    assert db_session.get(Claim, c1.id).claim_text == "Gen 1 claim."


# ===========================================================================
# 17 & 18. Cross-session access rejection & Transactional creation
# ===========================================================================

def test_cross_session_linking_and_queries_rejected(db_session):
    plan_a, [task_a], exec_a, gen_a, _ = _scaffold_running_plan(db_session, SESSION_A)
    plan_b, [task_b], exec_b, gen_b, _ = _scaffold_running_plan(db_session, SESSION_B)

    claim_a = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_a, task_id=task_a,
            execution_id=exec_a, execution_generation=gen_a,
            claim_text="A", claim_type="factual", originating_agent="Research Agent",
        ),
    )
    claim_b = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_B, plan_id=plan_b, task_id=task_b,
            execution_id=exec_b, execution_generation=gen_b,
            claim_text="B", claim_type="factual", originating_agent="Research Agent",
        ),
    )
    with pytest.raises(CrossSessionAccessError):
        create_claim_relation(
            db_session,
            ClaimRelationCreate(
                session_id=SESSION_A, plan_id=plan_a,
                execution_id=exec_a, execution_generation=gen_a,
                source_claim_id=claim_a.id, target_claim_id=claim_b.id,
                relationship_type="derived_from", agent_role="Analysis Agent",
            ),
        )
    assert get_decision_provenance(db_session, SESSION_B, plan_a) is None


def test_transactional_decision_creation_rolls_back_on_error(db_session):
    plan_id, [task_id], exec_id, gen, conv_id = _scaffold_running_plan(db_session)
    with pytest.raises(CrossSessionAccessError):
        record_decision_provenance(
            db_session,
            DecisionRecordCreate(
                session_id=SESSION_A,
                plan_id=plan_id,
                execution_id=exec_id,
                execution_generation=gen,
                conversation_id=conv_id,
                final_answer="Should roll back",
                claim_outcomes=[
                    DecisionClaimOutcomeInput(claim_id="nonexistent-claim", outcome="accepted")
                ],
            ),
        )
    assert get_decision_provenance(db_session, SESSION_A, plan_id) is None


# ===========================================================================
# 19, 20, 21. Cyclic derivation rejection, bounded traversal, deterministic order
# ===========================================================================

def test_cyclic_claim_derivation_rejected(db_session):
    plan_id, [task_id], exec_id, gen, _ = _scaffold_running_plan(db_session)
    c1 = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="C1", claim_type="factual", originating_agent="Research Agent",
        ),
    )
    c2 = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            execution_id=exec_id, execution_generation=gen,
            claim_text="C2", claim_type="analytical", originating_agent="Analysis Agent",
        ),
    )
    create_claim_relation(
        db_session,
        ClaimRelationCreate(
            session_id=SESSION_A, plan_id=plan_id,
            execution_id=exec_id, execution_generation=gen,
            source_claim_id=c2.id, target_claim_id=c1.id,
            relationship_type="derived_from", agent_role="Analysis Agent",
        ),
    )
    with pytest.raises(CyclicDerivationError):
        create_claim_relation(
            db_session,
            ClaimRelationCreate(
                session_id=SESSION_A, plan_id=plan_id,
                execution_id=exec_id, execution_generation=gen,
                source_claim_id=c1.id, target_claim_id=c2.id,
                relationship_type="derived_from", agent_role="Analysis Agent",
            ),
        )


def test_bounded_graph_traversal_respects_max_depth_and_is_deterministic(db_session):
    plan_id, [task_id], exec_id, gen, conv_id = _scaffold_running_plan(db_session)
    claims = [
        create_claim_idempotent(
            db_session,
            ClaimCreate(
                session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
                execution_id=exec_id, execution_generation=gen,
                claim_text=f"Chain {i}", claim_type="analytical", originating_agent="Analysis Agent",
            ),
        )
        for i in range(4)
    ]
    for i in range(1, 4):
        create_claim_relation(
            db_session,
            ClaimRelationCreate(
                session_id=SESSION_A, plan_id=plan_id,
                execution_id=exec_id, execution_generation=gen,
                source_claim_id=claims[i].id, target_claim_id=claims[i - 1].id,
                relationship_type="derived_from", agent_role="Analysis Agent",
            ),
        )
    decision, _ = record_decision_provenance(
        db_session,
        DecisionRecordCreate(
            session_id=SESSION_A, plan_id=plan_id,
            execution_id=exec_id, execution_generation=gen,
            conversation_id=conv_id, final_answer="Chain decision",
            claim_outcomes=[DecisionClaimOutcomeInput(claim_id=claims[3].id, outcome="accepted")],
        ),
    )
    db_session.commit()

    bounded = trace_decision_lineage(db_session, SESSION_A, decision.id, max_depth=1)
    assert bounded["truncated"] is True
    assert {c.id for c in bounded["claims"]} == {claims[3].id, claims[2].id}

    full_a = trace_decision_lineage(db_session, SESSION_A, decision.id, max_depth=10)
    full_b = trace_decision_lineage(db_session, SESSION_A, decision.id, max_depth=10)
    assert full_a["truncated"] is False
    assert [c.id for c in full_a["claims"]] == [c.id for c in full_b["claims"]]


# ===========================================================================
# 22 & 23. URL normalization hardening
# ===========================================================================

def test_meaningful_query_params_including_ref_and_source_preserved():
    k_main, _ = compute_source_key("https://github.com/org/repo/blob?ref=main", "Repo", None)
    k_v1, _ = compute_source_key("https://github.com/org/repo/blob?ref=v1.0", "Repo", None)
    assert k_main != k_v1

    k_src1, _ = compute_source_key("https://api.example.org/data?source=census", "Data", None)
    k_src2, _ = compute_source_key("https://api.example.org/data?source=imf", "Data", None)
    assert k_src1 != k_src2

    k_redir1, _ = compute_source_key("https://redirect.example.org/go?q=https://a.org", "R", None)
    k_redir2, _ = compute_source_key("https://redirect.example.org/go?q=https://b.org", "R", None)
    assert k_redir1 != k_redir2


def test_tracking_params_fragments_ports_and_scheme_normalization():
    k1, _ = compute_source_key("https://Example.ORG:443/doc/?utm_source=x&fbclid=y&id=7#sec2", "Doc", None)
    k2, _ = compute_source_key("https://example.org/doc?id=7", "Doc", None)
    assert k1 == k2

    # http vs https remain distinct
    k_http, _ = compute_source_key("http://example.org/doc?id=7", "Doc", None)
    assert k_http != k2


# ===========================================================================
# 24 & 25. Multiple excerpts & Partial DAG execution lineage
# ===========================================================================

def test_multiple_excerpts_and_partial_dag_lineage_preserved(db_session):
    plan_id, [task_ok, task_fail], exec_id, gen, _ = _scaffold_running_plan(
        db_session, task_ids=["task-ok", "task-fail"]
    )
    pairs = record_task_evidence_fenced(
        db_session, SESSION_A, plan_id, task_ok, exec_id, gen,
        [
            (EvidenceSourceCreate(original_url="https://multi.org/p", title="Multi"), "Excerpt 1", 1, "tavily"),
            (EvidenceSourceCreate(original_url="https://multi.org/p", title="Multi"), "Excerpt 2", 2, "tavily"),
        ],
    )
    assert pairs[0][0].id == pairs[1][0].id
    assert pairs[0][1].id != pairs[1][1].id

    # Mark sibling failed; good task's evidence remains intact
    t_fail = db_session.execute(
        text("UPDATE research_tasks SET status='failed' WHERE plan_id=:p AND task_id=:t"),
        {"p": plan_id, "t": task_fail},
    )
    db_session.commit()
    obs = get_source_with_observations(db_session, SESSION_A, pairs[0][0].id, plan_id=plan_id)
    assert len(obs["observations"]) == 2


# ===========================================================================
# 26. Migration 0013 upgrade, downgrade, re-upgrade
# ===========================================================================

def test_migration_0013_upgrade_downgrade_reupgrade(tmp_path, monkeypatch):
    db_path = tmp_path / "mig_0013.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine = create_engine(db_url)
    tables_up = set(inspect(engine).get_table_names())
    assert {"claim_relations", "decision_records", "decision_claim_outcomes"}.issubset(tables_up)
    claim_cols = {c["name"] for c in inspect(engine).get_columns("claims")}
    link_cols = {c["name"] for c in inspect(engine).get_columns("claim_evidence_links")}
    assert "idempotency_key" in claim_cols
    assert {"execution_id", "execution_generation", "rationale", "metadata_json"}.issubset(link_cols)

    # Seed pre-existing Stage 1 evidence_sources row to confirm downgrade preserves it
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO evidence_sources (id, source_key, key_type, title, created_at) "
                "VALUES ('src-keep', 'key-keep', 'url', 'Kept Source', CURRENT_TIMESTAMP)"
            )
        )

    command.downgrade(config, "0012_evidence_ledger")
    tables_down = set(inspect(engine).get_table_names())
    assert "claim_relations" not in tables_down
    assert "decision_records" not in tables_down
    assert "decision_claim_outcomes" not in tables_down
    assert "idempotency_key" not in {c["name"] for c in inspect(engine).get_columns("claims")}

    with engine.connect() as conn:
        kept = conn.execute(
            text("SELECT title FROM evidence_sources WHERE id = 'src-keep'")
        ).scalar_one()
    assert kept == "Kept Source"

    command.upgrade(config, "head")
    tables_reup = set(inspect(engine).get_table_names())
    assert {"claim_relations", "decision_records", "decision_claim_outcomes"}.issubset(tables_reup)
    engine.dispose()
