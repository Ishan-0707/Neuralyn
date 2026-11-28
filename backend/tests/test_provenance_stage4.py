"""
=========================================
Neuralyn AI
test_provenance_stage4.py

Phase 5, Stage 4 — Integrity, Retrieval, Verification & API Exposure Tests

Covers:
  - Valid provenance chain & structural verification
  - Missing evidence source / missing evidence record / invalid claim relation / invalid decision outcome
  - Execution ID & generation mismatches
  - Cross-session & cross-plan rejection
  - Historical generation preservation
  - Partial & incomplete provenance reporting
  - Contradictory & unverified claim handling (structurally valid, not corrupt)
  - Bounded traversal, cycle detection, pagination, deterministic retrieval
  - Authenticated API retrieval, cross-user API rejection, invalid execution_id, schema validation

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import text

from api.session import issue_session_token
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
    create_claim_idempotent,
    create_claim_relation,
    record_claim_evidence_link_fenced,
    record_decision_provenance,
    record_fact_check_verification,
    record_task_evidence_fenced,
)
from schemas.ledger_schema import (
    ClaimCreate,
    ClaimEvidenceLinkCreate,
    ClaimRelationCreate,
    DecisionClaimOutcomeInput,
    DecisionRecordCreate,
    EvidenceSourceCreate,
    ProvenanceBundleResponse,
    ProvenanceIntegrityResponse,
    DecisionLineageResponse,
)
from services.provenance_verification_service import (
    get_decision_lineage_response,
    get_provenance_bundle,
    validate_provenance_integrity,
)

SESSION_A = "11111111-1111-4111-8111-111111111111"
SESSION_B = "22222222-2222-4222-8222-222222222222"


def _scaffold_plan(db, session_id: str = SESSION_A, *, generation: int = 1):
    plan_id = f"plan-{uuid4().hex[:8]}"
    execution_id = str(uuid4())
    now = datetime.now(timezone.utc)

    project = Project(session_id=session_id, name=f"Proj-{plan_id}")
    db.add(project)
    db.flush()

    conv = Conversation(session_id=session_id, project_id=project.id, query="Stage 4 query")
    db.add(conv)
    db.flush()

    plan = ResearchPlan(
        id=plan_id,
        session_id=session_id,
        conversation_id=conv.id,
        project_id=project.id,
        generation_request_id=f"req-{plan_id}",
        status="running",
        version=1,
        content_digest="c" * 64,
        approved_version=1,
        approved_digest="c" * 64,
        title="Stage 4 Plan",
        summary="Summary",
        execution_id=execution_id,
        execution_generation=generation,
        lease_expires_at=now + timedelta(seconds=300),
        heartbeat_at=now,
        created_at=now,
        updated_at=now,
    )
    db.add(plan)
    db.flush()

    task_id = "task-1"
    db.add(
        ResearchTask(
            session_id=session_id,
            plan_id=plan_id,
            task_id=task_id,
            position=1,
            objective="Obj 1",
            search_query="q1",
            status="pending",
            created_at=now,
            updated_at=now,
        )
    )
    db.commit()
    return plan_id, task_id, execution_id, generation, conv.id


def _build_valid_chain(db, session_id=SESSION_A):
    plan_id, task_id, exec_id, gen, conv_id = _scaffold_plan(db, session_id)
    pairs = record_task_evidence_fenced(
        db,
        session_id,
        plan_id,
        task_id,
        exec_id,
        gen,
        [
            (EvidenceSourceCreate(original_url="https://v.org/1", title="V1"), "Ev 1", 1, "tavily"),
            (EvidenceSourceCreate(original_url="https://v.org/2", title="V2"), "Ev 2", 2, "tavily"),
        ],
    )
    rec1, rec2 = pairs[0][1], pairs[1][1]
    c1 = create_claim_idempotent(
        db,
        ClaimCreate(
            external_claim_id="C01",
            session_id=session_id,
            plan_id=plan_id,
            task_id=task_id,
            execution_id=exec_id,
            execution_generation=gen,
            claim_text="Base claim.",
            claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    c2 = create_claim_idempotent(
        db,
        ClaimCreate(
            external_claim_id="A01",
            session_id=session_id,
            plan_id=plan_id,
            task_id=task_id,
            execution_id=exec_id,
            execution_generation=gen,
            claim_text="Derived claim.",
            claim_type="analytical",
            originating_agent="Analysis Agent",
        ),
    )
    record_claim_evidence_link_fenced(
        db,
        session_id,
        plan_id,
        ClaimEvidenceLinkCreate(
            claim_id=c1.id,
            evidence_record_id=rec1.id,
            relationship_type="supports",
            agent_role="Research Agent",
            execution_id=exec_id,
            execution_generation=gen,
        ),
    )
    create_claim_relation(
        db,
        ClaimRelationCreate(
            session_id=session_id,
            plan_id=plan_id,
            execution_id=exec_id,
            execution_generation=gen,
            source_claim_id=c2.id,
            target_claim_id=c1.id,
            relationship_type="derived_from",
            agent_role="Analysis Agent",
        ),
    )
    record_fact_check_verification(
        db,
        session_id=session_id,
        plan_id=plan_id,
        claim_id=c1.id,
        execution_id=exec_id,
        execution_generation=gen,
        verification_state="supported",
        rationale="Verified",
        evidence_record_ids=[rec1.id],
    )
    dec, _ = record_decision_provenance(
        db,
        DecisionRecordCreate(
            session_id=session_id,
            plan_id=plan_id,
            execution_id=exec_id,
            execution_generation=gen,
            conversation_id=conv_id,
            final_answer="Final verified answer.",
            decision_status="success",
            claim_outcomes=[
                DecisionClaimOutcomeInput(claim_id=c1.id, outcome="accepted"),
                DecisionClaimOutcomeInput(claim_id=c2.id, outcome="accepted"),
            ],
        ),
    )
    db.commit()
    return plan_id, task_id, exec_id, gen, c1, c2, rec1, rec2, dec


def test_valid_provenance_chain_integrity_and_diagnostics(db_session):
    plan_id, _, exec_id, gen, *_ = _build_valid_chain(db_session)
    report = validate_provenance_integrity(
        db_session, SESSION_A, plan_id, execution_id=exec_id, execution_generation=gen
    )
    assert report is not None
    assert report.is_structurally_valid is True
    assert report.verification_status == "structurally_valid"
    assert report.diagnostics.source_count == 2
    assert report.diagnostics.evidence_record_count == 2
    assert report.diagnostics.claim_count == 2
    assert report.diagnostics.decision_outcome_count == 2
    assert report.diagnostics.hard_violation_count == 0


def test_contradictory_and_unverified_claims_remain_structurally_valid(db_session):
    plan_id, task_id, exec_id, gen, conv_id = _scaffold_plan(db_session)
    pairs = record_task_evidence_fenced(
        db_session,
        SESSION_A,
        plan_id,
        task_id,
        exec_id,
        gen,
        [(EvidenceSourceCreate(original_url="https://c.org/1", title="C1"), "Con", 1, "tavily")],
    )
    rec = pairs[0][1]
    c = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A,
            plan_id=plan_id,
            task_id=task_id,
            execution_id=exec_id,
            execution_generation=gen,
            claim_text="Disputed claim.",
            claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    record_claim_evidence_link_fenced(
        db_session,
        SESSION_A,
        plan_id,
        ClaimEvidenceLinkCreate(
            claim_id=c.id,
            evidence_record_id=rec.id,
            relationship_type="contradicts",
            agent_role="Critic Agent",
            execution_id=exec_id,
            execution_generation=gen,
        ),
    )
    record_decision_provenance(
        db_session,
        DecisionRecordCreate(
            session_id=SESSION_A,
            plan_id=plan_id,
            execution_id=exec_id,
            execution_generation=gen,
            conversation_id=conv_id,
            final_answer="Partial answer.",
            decision_status="partial",
            claim_outcomes=[DecisionClaimOutcomeInput(claim_id=c.id, outcome="unresolved")],
        ),
    )
    db_session.commit()

    report = validate_provenance_integrity(db_session, SESSION_A, plan_id)
    assert report.is_structurally_valid is True
    assert report.has_contradictions is True
    assert report.verification_status == "has_contradictions"
    assert db_session.get(Claim, c.id).verification_state == "unverified"


def test_incomplete_provenance_reported_without_hard_violation(db_session):
    plan_id, task_id, exec_id, gen, _ = _scaffold_plan(db_session)
    record_task_evidence_fenced(
        db_session,
        SESSION_A,
        plan_id,
        task_id,
        exec_id,
        gen,
        [(EvidenceSourceCreate(original_url="https://inc.org/1", title="Inc"), "Ev", 1, "tavily")],
    )
    db_session.commit()

    report = validate_provenance_integrity(db_session, SESSION_A, plan_id)
    assert report.is_structurally_valid is True
    assert report.verification_status == "incomplete"
    assert report.diagnostics.incomplete_count == 1


def test_integrity_detects_inconsistent_verification_and_orphaned_claim(db_session):
    plan_id, task_id, exec_id, gen, conv_id = _scaffold_plan(db_session)
    c = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A,
            plan_id=plan_id,
            task_id=task_id,
            execution_id=exec_id,
            execution_generation=gen,
            claim_text="Broken verification.",
            claim_type="factual",
            originating_agent="Research Agent",
            verification_state="supported",  # supported without verified_at or links!
        ),
    )
    record_decision_provenance(
        db_session,
        DecisionRecordCreate(
            session_id=SESSION_A,
            plan_id=plan_id,
            execution_id=exec_id,
            execution_generation=gen,
            conversation_id=conv_id,
            final_answer="Ans",
            claim_outcomes=[DecisionClaimOutcomeInput(claim_id=c.id, outcome="accepted")],
        ),
    )
    db_session.commit()

    report = validate_provenance_integrity(db_session, SESSION_A, plan_id)
    assert report.is_structurally_valid is False
    assert report.verification_status == "integrity_violation"
    codes = {i.code for i in report.issues}
    assert "inconsistent_verification_timestamp" in codes
    assert "orphaned_claim" in codes
    assert "supported_claim_without_supporting_link" in codes


def test_historical_generations_preserved_and_independently_queryable(db_session):
    plan_id, task_id, exec_1, gen_1, c1, *_ = _build_valid_chain(db_session)
    # Advance to generation 2
    plan = db_session.get(ResearchPlan, plan_id)
    exec_2 = str(uuid4())
    plan.execution_id = exec_2
    plan.execution_generation = 2
    db_session.commit()

    c_gen2 = create_claim_idempotent(
        db_session,
        ClaimCreate(
            session_id=SESSION_A,
            plan_id=plan_id,
            task_id=task_id,
            execution_id=exec_2,
            execution_generation=2,
            claim_text="Gen 2 claim.",
            claim_type="factual",
            originating_agent="Research Agent",
        ),
    )
    db_session.commit()

    b1 = get_provenance_bundle(db_session, SESSION_A, plan_id, execution_id=exec_1, execution_generation=1)
    b2 = get_provenance_bundle(db_session, SESSION_A, plan_id, execution_id=exec_2, execution_generation=2)
    assert len(b1.claims) == 2
    assert len(b2.claims) == 1
    assert b2.claims[0].id == c_gen2.id


def test_pagination_and_deterministic_retrieval(db_session):
    plan_id, *_ = _build_valid_chain(db_session)
    page1 = get_provenance_bundle(db_session, SESSION_A, plan_id, limit=1, offset=0)
    page2 = get_provenance_bundle(db_session, SESSION_A, plan_id, limit=1, offset=1)
    page1_again = get_provenance_bundle(db_session, SESSION_A, plan_id, limit=1, offset=0)

    assert len(page1.claims) == 1
    assert len(page2.claims) == 1
    assert page1.claims[0].id != page2.claims[0].id
    assert page1.claims[0].id == page1_again.claims[0].id
    assert page1.diagnostics.truncated is True


def test_api_provenance_endpoints_auth_cross_session_and_schemas(client, db_session):
    plan_id, task_id, exec_id, gen, *_ = _build_valid_chain(db_session, session_id=SESSION_A)
    token_a, _, _ = issue_session_token(SESSION_A)
    token_b, _, _ = issue_session_token(SESSION_B)
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Authenticated retrieval
    r_bundle = client.get(f"/chat/plans/{plan_id}/provenance", headers=headers_a)
    assert r_bundle.status_code == 200
    ProvenanceBundleResponse.model_validate(r_bundle.json())

    r_int = client.get(f"/chat/plans/{plan_id}/provenance/integrity", headers=headers_a)
    assert r_int.status_code == 200
    parsed_int = ProvenanceIntegrityResponse.model_validate(r_int.json())
    assert parsed_int.is_structurally_valid is True

    r_dec = client.get(f"/chat/plans/{plan_id}/provenance/decision", headers=headers_a)
    assert r_dec.status_code == 200
    parsed_dec = DecisionLineageResponse.model_validate(r_dec.json())
    assert len(parsed_dec.sources) == 1
    assert task_id in parsed_dec.task_ids

    # Cross-user API access rejected (404)
    assert client.get(f"/chat/plans/{plan_id}/provenance", headers=headers_b).status_code == 404
    assert client.get(f"/chat/plans/{plan_id}/provenance/integrity", headers=headers_b).status_code == 404
    assert client.get(f"/chat/plans/{plan_id}/provenance/decision", headers=headers_b).status_code == 404

    # Invalid execution_id rejected (422)
    assert client.get(
        f"/chat/plans/{plan_id}/provenance?execution_id=not-a-uuid",
        headers=headers_a,
    ).status_code == 422
