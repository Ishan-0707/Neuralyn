"""
=========================================
Neuralyn AI
test_evidence_ledger.py

Phase 5, Stage 1 — Evidence Ledger Foundation Tests

Covers:
  1.  Evidence record creation
  2.  Source identity and deduplication
  3.  Multiple excerpts from one source
  4.  Claim creation
  5.  Evidence-to-claim relationships
  6.  Supporting and contradicting relationships
  7.  Referential integrity
  8.  User and conversation isolation
  9.  Research-plan and execution associations
  10. Execution-generation fencing
  11. Preservation of historical evidence
  12. Partial DAG execution persistence
  13. PostgreSQL-compatible model behavior
  14. SQLite persistence behavior
  15. Migration upgrade and downgrade
  16. Existing research-plan regression behavior

Author: Ishan Kumar
=========================================
"""

import hashlib
import pytest
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from database.ledger_crud import (
    compute_content_hash,
    compute_source_key,
    create_claim,
    create_claim_evidence_link,
    create_evidence_record,
    get_claims_for_execution,
    get_claims_for_plan,
    get_claims_for_task,
    get_contradicting_evidence_for_claim,
    get_evidence_records_for_execution,
    get_evidence_records_for_task,
    get_links_for_claim,
    get_or_create_evidence_source,
    get_supporting_evidence_for_claim,
    update_claim_verification,
)
from database.ledger_models import (
    Claim,
    ClaimEvidenceLink,
    EvidenceRecord,
    EvidenceSource,
)
from database.models import (
    Conversation,
    Project,
    ResearchPlan,
    ResearchTask,
    ResearchTaskDependency,
)
from schemas.ledger_schema import (
    ClaimCreate,
    ClaimEvidenceLinkCreate,
    ClaimVerificationUpdate,
    EvidenceRecordCreate,
    EvidenceSourceCreate,
)


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

SESSION_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
SESSION_B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


def get_alembic_config() -> Config:
    backend_dir = Path(__file__).resolve().parent.parent
    ini_path = (backend_dir / "alembic.ini").as_posix()
    config = Config(ini_path)
    config.set_main_option("script_location", (backend_dir / "alembic").as_posix())
    return config


def make_db_session(database_url: str):
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    return engine, factory


def _scaffold(db, session_id: str = SESSION_A) -> tuple[str, str, str]:
    """Create a project, conversation, plan, and one task. Returns (plan_id, task_id, execution_id)."""
    plan_id = f"plan-{uuid4().hex[:8]}"
    task_id = f"task-{uuid4().hex[:8]}"
    execution_id = str(uuid4())

    project = Project(session_id=session_id, name=f"Proj-{plan_id}")
    db.add(project)
    db.flush()

    conv = Conversation(session_id=session_id, project_id=project.id, query="test query")
    db.add(conv)
    db.flush()

    plan = ResearchPlan(
        id=plan_id,
        session_id=session_id,
        conversation_id=conv.id,
        project_id=project.id,
        generation_request_id=f"req-{plan_id}",
        status="approved",
        version=1,
        content_digest="d" * 64,
        approved_version=1,
        approved_digest="d" * 64,
        title="Test Plan",
        summary="Test summary",
        execution_id=execution_id,
        execution_generation=1,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db.add(plan)
    db.flush()

    task = ResearchTask(
        session_id=session_id,
        plan_id=plan_id,
        task_id=task_id,
        position=1,
        objective="Test objective",
        search_query="test query",
        status="pending",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db.add(task)
    db.commit()
    return plan_id, task_id, execution_id


def _make_source(db, url: str | None = "https://example.org/article-1", title: str = "Test Source") -> EvidenceSource:
    return get_or_create_evidence_source(
        db,
        EvidenceSourceCreate(original_url=url, title=title, domain="example.org"),
    )


def _make_record(
    db,
    source: EvidenceSource,
    plan_id: str,
    task_id: str,
    execution_id: str,
    session_id: str = SESSION_A,
    snippet: str = "Evidence snippet.",
    generation: int = 1,
) -> EvidenceRecord:
    return create_evidence_record(
        db,
        EvidenceRecordCreate(
            session_id=session_id,
            plan_id=plan_id,
            task_id=task_id,
            source_id=source.id,
            execution_id=execution_id,
            execution_generation=generation,
            snippet=snippet,
            position=1,
            provider="tavily",
        ),
    )


def _make_claim(
    db,
    plan_id: str,
    task_id: str,
    execution_id: str,
    session_id: str = SESSION_A,
    generation: int = 1,
    claim_text: str = "The sky is blue.",
    claim_type: str = "factual",
    agent: str = "Research Agent",
    external_id: str | None = "C01",
) -> Claim:
    return create_claim(
        db,
        ClaimCreate(
            external_claim_id=external_id,
            session_id=session_id,
            plan_id=plan_id,
            task_id=task_id,
            execution_id=execution_id,
            execution_generation=generation,
            claim_text=claim_text,
            claim_type=claim_type,
            originating_agent=agent,
        ),
    )


# ===========================================================================
# 1. Evidence record creation
# ===========================================================================

def test_evidence_record_created_with_correct_fields(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    record = _make_record(db_session, source, plan_id, task_id, execution_id)

    db_session.refresh(record)
    assert record.id is not None
    assert record.session_id == SESSION_A
    assert record.plan_id == plan_id
    assert record.task_id == task_id
    assert record.source_id == source.id
    assert record.execution_id == execution_id
    assert record.execution_generation == 1
    assert record.snippet == "Evidence snippet."
    assert record.position == 1
    assert record.provider == "tavily"
    assert record.normalization_version == 1
    assert isinstance(record.collected_at, datetime)


def test_evidence_record_content_hash_stored(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    record = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Specific snippet text.")

    expected_hash = hashlib.sha256(b"Specific snippet text.").hexdigest()
    assert record.content_hash == expected_hash


# ===========================================================================
# 2. Source identity and deduplication
# ===========================================================================

def test_same_url_returns_same_source(db_session):
    s1 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url="https://example.org/article-1", title="A"),
    )
    s2 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url="https://example.org/article-1", title="B"),
    )
    assert s1.id == s2.id


def test_tracking_params_stripped_before_hashing(db_session):
    s1 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(
            original_url="https://news.example.org/story?utm_source=twitter&utm_medium=social",
            title="Story",
        ),
    )
    s2 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(
            original_url="https://news.example.org/story?fbclid=abc123",
            title="Story",
        ),
    )
    s_bare = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url="https://news.example.org/story", title="Story"),
    )
    assert s1.id == s2.id == s_bare.id


def test_meaningful_query_params_preserved(db_session):
    s1 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url="https://pub.example.org/article?id=42", title="Article"),
    )
    s2 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url="https://pub.example.org/article?id=99", title="Article"),
    )
    assert s1.id != s2.id


def test_title_domain_fallback_key_used_when_no_url(db_session):
    s1 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url=None, title="Offline Report", domain="academia.edu"),
    )
    s2 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url=None, title="Offline Report", domain="academia.edu"),
    )
    assert s1.id == s2.id
    assert s1.key_type == "title_domain"


def test_different_titles_produce_different_sources(db_session):
    s1 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url=None, title="Report A", domain="pub.org"),
    )
    s2 = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url=None, title="Report B", domain="pub.org"),
    )
    assert s1.id != s2.id


def test_original_url_preserved_verbatim(db_session):
    original = "https://Example.ORG/article-1?utm_source=test&id=7"
    source = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(original_url=original, title="Article"),
    )
    assert source.original_url == original


def test_non_http_url_falls_back_to_title_domain(db_session):
    s = get_or_create_evidence_source(
        db_session,
        EvidenceSourceCreate(
            original_url="ftp://ftp.example.org/file.pdf",
            title="FTP File",
            domain="example.org",
        ),
    )
    assert s.key_type == "title_domain"


# ===========================================================================
# 3. Multiple excerpts from one source
# ===========================================================================

def test_multiple_excerpts_from_one_source_are_separate_records(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)

    r1 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Excerpt one.")
    r2 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Excerpt two.")
    r3 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Excerpt three.")

    assert r1.id != r2.id != r3.id
    assert r1.source_id == r2.source_id == r3.source_id == source.id

    records = get_evidence_records_for_task(db_session, SESSION_A, plan_id, task_id)
    assert len(records) == 3


def test_excerpts_have_independent_hashes(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)

    r1 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Alpha.")
    r2 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Beta.")

    assert r1.content_hash != r2.content_hash
    assert r1.content_hash == compute_content_hash("Alpha.")


# ===========================================================================
# 4. Claim creation
# ===========================================================================

def test_claim_created_with_correct_fields(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    claim = _make_claim(db_session, plan_id, task_id, execution_id)

    assert claim.id is not None
    assert claim.session_id == SESSION_A
    assert claim.plan_id == plan_id
    assert claim.task_id == task_id
    assert claim.execution_id == execution_id
    assert claim.execution_generation == 1
    assert claim.claim_text == "The sky is blue."
    assert claim.claim_type == "factual"
    assert claim.originating_agent == "Research Agent"
    assert claim.verification_state == "unverified"
    assert claim.external_claim_id == "C01"
    assert isinstance(claim.created_at, datetime)
    assert claim.verified_at is None


def test_analytical_claim_from_analysis_agent(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    claim = _make_claim(
        db_session, plan_id, task_id, execution_id,
        claim_type="analytical",
        agent="Analysis Agent",
        claim_text="High temperatures correlate with drought.",
    )
    assert claim.claim_type == "analytical"
    assert claim.originating_agent == "Analysis Agent"
    assert claim.verification_state == "unverified"


def test_verification_claim_from_fact_checker(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    claim = _make_claim(
        db_session, plan_id, task_id, execution_id,
        claim_type="verification",
        agent="Fact Checker Agent",
        claim_text="Claim C01 is supported by S01.",
    )
    assert claim.claim_type == "verification"
    assert claim.originating_agent == "Fact Checker Agent"


# ===========================================================================
# 5. Evidence-to-claim relationships
# ===========================================================================

def test_link_created_between_claim_and_evidence_record(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    record = _make_record(db_session, source, plan_id, task_id, execution_id)
    claim = _make_claim(db_session, plan_id, task_id, execution_id)

    link = create_claim_evidence_link(
        db_session,
        ClaimEvidenceLinkCreate(
            claim_id=claim.id,
            evidence_record_id=record.id,
            relationship_type="supports",
            agent_role="Research Agent",
            confidence=0.95,
        ),
    )
    assert link.id is not None
    assert link.claim_id == claim.id
    assert link.evidence_record_id == record.id
    assert link.relationship_type == "supports"
    assert link.agent_role == "Research Agent"
    assert link.confidence == pytest.approx(0.95)


def test_links_retrieved_by_claim(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    r1 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="E1")
    r2 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="E2")
    claim = _make_claim(db_session, plan_id, task_id, execution_id)

    create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
        claim_id=claim.id, evidence_record_id=r1.id,
        relationship_type="supports", agent_role="Research Agent",
    ))
    create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
        claim_id=claim.id, evidence_record_id=r2.id,
        relationship_type="qualifies", agent_role="Analysis Agent",
    ))
    links = get_links_for_claim(db_session, claim.id)
    assert len(links) == 2
    types = {link.relationship_type for link in links}
    assert types == {"supports", "qualifies"}


# ===========================================================================
# 6. Supporting and contradicting relationships
# ===========================================================================

def test_supporting_vs_contradicting_evidence_filtered_correctly(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    r_support = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="S")
    r_contra = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="C")
    r_verify = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="V")
    claim = _make_claim(db_session, plan_id, task_id, execution_id)

    create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
        claim_id=claim.id, evidence_record_id=r_support.id,
        relationship_type="supports", agent_role="Research Agent",
    ))
    create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
        claim_id=claim.id, evidence_record_id=r_contra.id,
        relationship_type="contradicts", agent_role="Critic Agent",
    ))
    create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
        claim_id=claim.id, evidence_record_id=r_verify.id,
        relationship_type="verifies", agent_role="Fact Checker Agent",
    ))

    supporting = get_supporting_evidence_for_claim(db_session, claim.id)
    contradicting = get_contradicting_evidence_for_claim(db_session, claim.id)

    assert {l.relationship_type for l in supporting} == {"supports", "verifies"}
    assert {l.relationship_type for l in contradicting} == {"contradicts"}


def test_duplicate_link_triple_rejected(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    record = _make_record(db_session, source, plan_id, task_id, execution_id)
    claim = _make_claim(db_session, plan_id, task_id, execution_id)

    create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
        claim_id=claim.id, evidence_record_id=record.id,
        relationship_type="supports", agent_role="Research Agent",
    ))
    with pytest.raises(IntegrityError):
        create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
            claim_id=claim.id, evidence_record_id=record.id,
            relationship_type="supports", agent_role="Research Agent",
        ))


# ===========================================================================
# 7. Referential integrity
# ===========================================================================

def test_evidence_record_rejected_for_nonexistent_source(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    record = EvidenceRecord(
        id=str(uuid4()),
        session_id=SESSION_A,
        plan_id=plan_id,
        task_id=task_id,
        source_id="nonexistent-source-id",
        execution_id=execution_id,
        execution_generation=1,
        snippet="test",
        position=1,
        normalization_version=1,
        collected_at=datetime.now(timezone.utc),
    )
    db_session.add(record)
    with pytest.raises(IntegrityError):
        db_session.flush()


def test_claim_link_rejected_for_nonexistent_claim(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    record = _make_record(db_session, source, plan_id, task_id, execution_id)
    with pytest.raises(IntegrityError):
        create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
            claim_id="nonexistent-claim-id",
            evidence_record_id=record.id,
            relationship_type="supports",
            agent_role="Research Agent",
        ))


def test_cascading_delete_removes_records_on_task_delete(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    record = _make_record(db_session, source, plan_id, task_id, execution_id)
    record_id = record.id

    task = db_session.execute(
        select(ResearchTask)
        .where(ResearchTask.plan_id == plan_id)
    ).scalar_one()
    db_session.delete(task)
    db_session.commit()

    gone = db_session.get(EvidenceRecord, record_id)
    assert gone is None


def test_evidence_source_not_deleted_while_records_reference_it(db_session):
    """RESTRICT FK from evidence_records -> evidence_sources must block deletion."""
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    _make_record(db_session, source, plan_id, task_id, execution_id)
    db_session.refresh(source)

    with pytest.raises(IntegrityError):
        db_session.delete(source)
        db_session.flush()


# ===========================================================================
# 8. User and conversation isolation
# ===========================================================================

def test_session_b_cannot_update_session_a_claim(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session, SESSION_A)
    claim = _make_claim(db_session, plan_id, task_id, execution_id, session_id=SESSION_A)

    result = update_claim_verification(
        db_session,
        claim.id,
        SESSION_B,  # wrong session — must return None
        ClaimVerificationUpdate(verification_state="supported"),
    )
    assert result is None
    # Original claim unchanged
    db_session.refresh(claim)
    assert claim.verification_state == "unverified"


def test_session_b_records_not_returned_for_session_a_task(db_session):
    """get_evidence_records_for_task filters by session_id."""
    plan_a, task_a, exec_a = _scaffold(db_session, SESSION_A)
    plan_b, task_b, exec_b = _scaffold(db_session, SESSION_B)
    source = _make_source(db_session)

    _make_record(db_session, source, plan_a, task_a, exec_a, session_id=SESSION_A)
    _make_record(db_session, source, plan_b, task_b, exec_b, session_id=SESSION_B)

    records_a = get_evidence_records_for_task(db_session, SESSION_A, plan_a, task_a)
    records_b = get_evidence_records_for_task(db_session, SESSION_B, plan_b, task_b)

    assert len(records_a) == 1
    assert len(records_b) == 1
    assert records_a[0].session_id == SESSION_A
    assert records_b[0].session_id == SESSION_B


# ===========================================================================
# 9. Research-plan and execution associations
# ===========================================================================

def test_evidence_records_associated_with_plan_and_task(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    record = _make_record(db_session, source, plan_id, task_id, execution_id)

    assert record.plan_id == plan_id
    assert record.task_id == task_id
    assert record.execution_id == execution_id


def test_claims_associated_with_plan_and_task(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    claim = _make_claim(db_session, plan_id, task_id, execution_id)

    assert claim.plan_id == plan_id
    assert claim.task_id == task_id
    assert claim.execution_id == execution_id


# ===========================================================================
# 10. Execution-generation fencing
# ===========================================================================

def test_records_from_different_generations_stored_independently(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)

    r1 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Gen 1 evidence.", generation=1)
    r2 = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Gen 2 evidence.", generation=2)

    assert r1.execution_generation == 1
    assert r2.execution_generation == 2

    gen1 = get_evidence_records_for_execution(db_session, SESSION_A, execution_id, 1)
    gen2 = get_evidence_records_for_execution(db_session, SESSION_A, execution_id, 2)

    assert len(gen1) == 1 and gen1[0].id == r1.id
    assert len(gen2) == 1 and gen2[0].id == r2.id


def test_claims_from_different_generations_retrieved_independently(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)

    c1 = _make_claim(db_session, plan_id, task_id, execution_id, generation=1)
    c2 = _make_claim(db_session, plan_id, task_id, execution_id, generation=2, external_id="C02")

    gen1_claims = get_claims_for_execution(db_session, SESSION_A, execution_id, 1)
    gen2_claims = get_claims_for_execution(db_session, SESSION_A, execution_id, 2)

    assert len(gen1_claims) == 1 and gen1_claims[0].id == c1.id
    assert len(gen2_claims) == 1 and gen2_claims[0].id == c2.id


# ===========================================================================
# 11. Preservation of historical evidence
# ===========================================================================

def test_historical_evidence_not_deleted_on_new_execution(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    old_record = _make_record(db_session, source, plan_id, task_id, execution_id, snippet="Historical evidence.", generation=1)
    old_id = old_record.id

    new_execution_id = str(uuid4())
    new_record = _make_record(db_session, source, plan_id, task_id, new_execution_id, snippet="New evidence.", generation=2)

    still_there = db_session.get(EvidenceRecord, old_id)
    assert still_there is not None
    assert still_there.snippet == "Historical evidence."


def test_claim_verification_updated_without_replacing_original(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    claim = _make_claim(db_session, plan_id, task_id, execution_id, claim_text="Original factual claim.")
    claim_id = claim.id

    updated = update_claim_verification(
        db_session,
        claim_id,
        SESSION_A,
        ClaimVerificationUpdate(verification_state="supported", rationale="Source S01 directly confirms this."),
    )
    assert updated is not None
    assert updated.verification_state == "supported"
    assert updated.rationale == "Source S01 directly confirms this."
    assert updated.claim_text == "Original factual claim."  # claim_text untouched
    assert isinstance(updated.verified_at, datetime)


# ===========================================================================
# 12. Partial DAG execution persistence
# ===========================================================================

def test_completed_task_evidence_preserved_when_sibling_task_fails(db_session):
    plan_id = f"plan-{uuid4().hex[:8]}"
    task_good = f"task-good-{uuid4().hex[:6]}"
    task_bad = f"task-bad-{uuid4().hex[:6]}"
    execution_id = str(uuid4())

    project = Project(session_id=SESSION_A, name=f"Proj-{plan_id}")
    db_session.add(project)
    db_session.flush()

    conv = Conversation(session_id=SESSION_A, project_id=project.id, query="partial dag test")
    db_session.add(conv)
    db_session.flush()

    plan = ResearchPlan(
        id=plan_id, session_id=SESSION_A, conversation_id=conv.id,
        project_id=project.id, generation_request_id=f"req-{plan_id}",
        status="failed", version=1, content_digest="f" * 64,
        approved_version=1, approved_digest="f" * 64,
        title="Partial DAG Plan", summary="Test partial DAG",
        execution_id=execution_id, execution_generation=1,
        created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
    )
    db_session.add(plan)
    db_session.flush()

    for tid, status in [(task_good, "pending"), (task_bad, "failed")]:
        db_session.add(ResearchTask(
            session_id=SESSION_A, plan_id=plan_id, task_id=tid,
            position=1 if tid == task_good else 2,
            objective=f"Objective {tid}", search_query=f"query {tid}",
            status=status,
            created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
        ))
    db_session.commit()

    source = _make_source(db_session)
    good_record = _make_record(db_session, source, plan_id, task_good, execution_id, snippet="Good task evidence.")

    # Task bad produced no evidence (failed before collecting sources)
    good_records = get_evidence_records_for_task(db_session, SESSION_A, plan_id, task_good)
    bad_records = get_evidence_records_for_task(db_session, SESSION_A, plan_id, task_bad)

    assert len(good_records) == 1
    assert good_records[0].snippet == "Good task evidence."
    assert len(bad_records) == 0


# ===========================================================================
# 13. PostgreSQL-compatible model behavior (SQLite-compatible in test mode)
# ===========================================================================

def test_all_ledger_tables_created_by_migration(tmp_path, monkeypatch):
    database_path = tmp_path / "ledger_model.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    tables = set(inspect(engine).get_table_names())
    engine.dispose()

    assert "evidence_sources" in tables
    assert "evidence_records" in tables
    assert "claims" in tables
    assert "claim_evidence_links" in tables


def test_check_constraints_reject_invalid_key_type(tmp_path, monkeypatch):
    database_path = tmp_path / "ledger_constraints.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    with pytest.raises(Exception):
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO evidence_sources (id, source_key, key_type, title, created_at) "
                "VALUES ('1234', 'aaaa', 'invalid_type', 'Test', CURRENT_TIMESTAMP)"
            ))
    engine.dispose()


def test_check_constraints_reject_invalid_claim_type(tmp_path, monkeypatch):
    database_path = tmp_path / "ledger_claim_constraints.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with factory() as db:
        project = Project(session_id=SESSION_A, name="Check constraint test")
        db.add(project)
        db.flush()
        conv = Conversation(session_id=SESSION_A, project_id=project.id, query="q")
        db.add(conv)
        db.flush()
        plan_id = f"plan-cc-{uuid4().hex[:6]}"
        task_id = "t1"
        plan = ResearchPlan(
            id=plan_id, session_id=SESSION_A, conversation_id=conv.id,
            project_id=project.id, generation_request_id=f"req-{plan_id}",
            status="approved", version=1, content_digest="a" * 64,
            approved_version=1, approved_digest="a" * 64,
            title="T", summary="S", execution_id=str(uuid4()),
            execution_generation=1,
            created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
        )
        db.add(plan)
        db.flush()
        db.add(ResearchTask(
            session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
            position=1, objective="obj", search_query="q", status="pending",
            created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
        ))
        db.flush()
        with pytest.raises(Exception):
            db.add(Claim(
                id=str(uuid4()), session_id=SESSION_A, plan_id=plan_id, task_id=task_id,
                execution_id=str(uuid4()), execution_generation=1,
                claim_text="Test claim", claim_type="invalid_type",
                originating_agent="Research Agent", verification_state="unverified",
                created_at=datetime.now(timezone.utc),
            ))
            db.flush()
    engine.dispose()


# ===========================================================================
# 14. SQLite persistence behavior
# ===========================================================================

def test_sqlite_round_trip_evidence_source(tmp_path, monkeypatch):
    database_path = tmp_path / "sqlite_round_trip.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine, factory = make_db_session(database_url)
    with factory() as db:
        source = get_or_create_evidence_source(
            db,
            EvidenceSourceCreate(
                original_url="https://persist.example.org/doc",
                title="Persisted Source",
                domain="persist.example.org",
            ),
        )
        db.commit()
        source_id = source.id

    with factory() as db:
        reloaded = db.get(EvidenceSource, source_id)
        assert reloaded is not None
        assert reloaded.title == "Persisted Source"
        assert reloaded.key_type == "url"

    engine.dispose()


# ===========================================================================
# 15. Migration upgrade and downgrade
# ===========================================================================

def test_evidence_ledger_migration_upgrade_and_downgrade(tmp_path, monkeypatch):
    database_path = tmp_path / "ledger_migration.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    tables_before = set(inspect(engine).get_table_names())
    source_indexes = {idx["name"] for idx in inspect(engine).get_indexes("evidence_sources")}
    record_indexes = {idx["name"] for idx in inspect(engine).get_indexes("evidence_records")}
    claim_indexes = {idx["name"] for idx in inspect(engine).get_indexes("claims")}
    link_indexes = {idx["name"] for idx in inspect(engine).get_indexes("claim_evidence_links")}

    assert all(t in tables_before for t in [
        "evidence_sources", "evidence_records", "claims", "claim_evidence_links"
    ])
    assert "uq_evidence_sources_key" in {
        c["name"] for c in inspect(engine).get_unique_constraints("evidence_sources")
    }
    assert "ix_evidence_sources_domain" in source_indexes
    assert "ix_evidence_records_session_plan_task" in record_indexes
    assert "ix_evidence_records_execution" in record_indexes
    assert "ix_claims_session_plan" in claim_indexes
    assert "ix_claims_execution" in claim_indexes
    assert "ix_claim_evidence_links_claim" in link_indexes
    assert "ix_claim_evidence_links_type" in link_indexes

    # Seed data to verify downgrade preserves pre-ledger tables
    with engine.begin() as conn:
        conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        conn.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('mig-session', 'Mig Project', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_id = conn.execute(text(
            "SELECT id FROM projects WHERE session_id = 'mig-session'"
        )).scalar_one()
        conn.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('mig query', 'mig-session', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": project_id})
        conversation_id = conn.execute(text(
            "SELECT id FROM conversations WHERE session_id = 'mig-session'"
        )).scalar_one()

    # Downgrade to previous revision — ledger tables must be dropped
    command.downgrade(config, "0011_case_insensitive_generation_request_uniqueness")
    tables_after_down = set(inspect(engine).get_table_names())
    assert "evidence_sources" not in tables_after_down
    assert "evidence_records" not in tables_after_down
    assert "claims" not in tables_after_down
    assert "claim_evidence_links" not in tables_after_down

    # Pre-existing data must still be present
    with engine.connect() as conn:
        retained = conn.execute(text(
            "SELECT query FROM conversations WHERE id = :cid"
        ), {"cid": conversation_id}).scalar_one()
    assert retained == "mig query"

    # Re-upgrade — ledger tables re-created
    command.upgrade(config, "head")
    tables_reupgraded = set(inspect(engine).get_table_names())
    assert all(t in tables_reupgraded for t in [
        "evidence_sources", "evidence_records", "claims", "claim_evidence_links"
    ])
    engine.dispose()


# ===========================================================================
# 16. Existing research-plan regression behavior
# ===========================================================================

def test_existing_research_plan_crud_unaffected(db_session):
    """Verifies ledger migration does not break existing plan/task CRUD."""
    plan_id, task_id, execution_id = _scaffold(db_session)

    plan = db_session.get(ResearchPlan, plan_id)
    assert plan is not None
    assert plan.status == "approved"

    tasks = db_session.execute(
        select(ResearchTask)
        .where(ResearchTask.plan_id == plan_id)
    ).scalars().all()
    assert len(tasks) == 1
    assert tasks[0].task_id == task_id


def test_ledger_tables_do_not_break_plan_cascade_delete(db_session):
    plan_id, task_id, execution_id = _scaffold(db_session)
    source = _make_source(db_session)
    record = _make_record(db_session, source, plan_id, task_id, execution_id)
    claim = _make_claim(db_session, plan_id, task_id, execution_id)
    create_claim_evidence_link(db_session, ClaimEvidenceLinkCreate(
        claim_id=claim.id, evidence_record_id=record.id,
        relationship_type="supports", agent_role="Research Agent",
    ))

    # Deleting the plan cascades to task, evidence records, and claims
    record_id = record.id
    claim_id = claim.id
    plan = db_session.get(ResearchPlan, plan_id)
    db_session.delete(plan)
    db_session.commit()
    db_session.expunge_all()  # clear identity map so deleted rows return None

    assert db_session.get(EvidenceRecord, record_id) is None
    assert db_session.get(Claim, claim_id) is None
