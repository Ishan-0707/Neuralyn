"""
=========================================
Neuralyn AI
provenance_crud.py

Phase 5, Stage 2 — Provenance Graph and Evidence Lineage
Relational provenance graph operations, execution lease fencing,
agent reasoning provenance helpers, decision provenance, and
bounded lineage traversal.

Author: Ishan Kumar
=========================================
"""

from collections import deque
from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import uuid4

from sqlalchemy import and_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database.ledger_crud import (
    create_claim,
    create_claim_evidence_link,
    create_evidence_record,
    get_or_create_evidence_source,
    update_claim_verification,
)
from database.ledger_models import (
    Claim,
    ClaimEvidenceLink,
    ClaimRelation,
    DecisionClaimOutcome,
    DecisionRecord,
    EvidenceRecord,
    EvidenceSource,
)
from database.models import ResearchPlan, ResearchTask
from schemas.ledger_schema import (
    ClaimCreate,
    ClaimEvidenceLinkCreate,
    ClaimRelationCreate,
    ClaimVerificationUpdate,
    DecisionRecordCreate,
    EvidenceRecordCreate,
    EvidenceSourceCreate,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ProvenanceError(Exception):
    """Base exception for provenance graph errors."""
    pass


class StaleExecutionError(ProvenanceError):
    """Raised when a stale or unauthorized execution attempts a fenced write."""
    pass


class CyclicDerivationError(ProvenanceError, ValueError):
    """Raised when a claim relation would introduce a directed cycle."""
    pass


class CrossSessionAccessError(ProvenanceError, PermissionError):
    """Raised when an operation attempts to link across sessions or plans."""
    pass


# ---------------------------------------------------------------------------
# Execution fencing & ownership validation
# ---------------------------------------------------------------------------

def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def assert_active_execution_lease(
    db: Session,
    session_id: str,
    plan_id: str,
    execution_id: str,
    execution_generation: int,
    now: datetime | None = None,
) -> ResearchPlan:
    """
    Validate that (session_id, plan_id) exists and is currently leased to
    (execution_id, execution_generation) with an unexpired lease.

    Raises StaleExecutionError if ownership, status, execution_id,
    execution_generation, or lease expiry fails.
    """
    plan = db.execute(
        select(ResearchPlan).where(
            and_(
                ResearchPlan.session_id == session_id,
                ResearchPlan.id == plan_id,
            )
        )
    ).scalar_one_or_none()
    if plan is None:
        raise StaleExecutionError(
            f"Research plan '{plan_id}' not found for session '{session_id}'."
        )
    if plan.status != "running":
        raise StaleExecutionError(
            f"Research plan '{plan_id}' is not running (status={plan.status!r})."
        )
    if plan.execution_id != execution_id:
        raise StaleExecutionError(
            f"Execution ID mismatch for plan '{plan_id}': "
            f"expected {plan.execution_id!r}, got {execution_id!r}."
        )
    if plan.execution_generation != execution_generation:
        raise StaleExecutionError(
            f"Stale execution generation for plan '{plan_id}': "
            f"active={plan.execution_generation}, got={execution_generation}."
        )
    if plan.lease_expires_at is None:
        raise StaleExecutionError(f"Plan '{plan_id}' has no active execution lease.")

    check_time = _as_utc(now or datetime.now(timezone.utc))
    if _as_utc(plan.lease_expires_at) <= check_time:
        raise StaleExecutionError(
            f"Execution lease expired for plan '{plan_id}' "
            f"(generation={execution_generation})."
        )
    return plan


def _verify_claim_ownership(
    db: Session,
    claim_id: str,
    session_id: str,
    plan_id: str | None = None,
) -> Claim:
    claim = db.get(Claim, claim_id)
    if claim is None or claim.session_id != session_id:
        raise CrossSessionAccessError(
            f"Claim '{claim_id}' does not belong to session '{session_id}'."
        )
    if plan_id is not None and claim.plan_id != plan_id:
        raise CrossSessionAccessError(
            f"Claim '{claim_id}' does not belong to plan '{plan_id}'."
        )
    return claim


def _verify_evidence_ownership(
    db: Session,
    evidence_record_id: str,
    session_id: str,
    plan_id: str | None = None,
) -> EvidenceRecord:
    record = db.get(EvidenceRecord, evidence_record_id)
    if record is None or record.session_id != session_id:
        raise CrossSessionAccessError(
            f"EvidenceRecord '{evidence_record_id}' does not belong to session '{session_id}'."
        )
    if plan_id is not None and record.plan_id != plan_id:
        raise CrossSessionAccessError(
            f"EvidenceRecord '{evidence_record_id}' does not belong to plan '{plan_id}'."
        )
    return record


# ---------------------------------------------------------------------------
# Idempotent & fenced write operations
# ---------------------------------------------------------------------------

def create_claim_idempotent(
    db: Session,
    payload: ClaimCreate,
    *,
    require_active_lease: bool = False,
    now: datetime | None = None,
) -> Claim:
    """
    Persist a claim idempotently within (session_id, plan_id, task_id,
    execution_id, execution_generation).

    If ``payload.idempotency_key`` is set and a matching claim already exists
    in the same execution generation, returns the existing claim without
    overwriting it.  Historical claims in earlier generations are never
    overwritten.
    """
    if require_active_lease:
        assert_active_execution_lease(
            db,
            payload.session_id,
            payload.plan_id,
            payload.execution_id,
            payload.execution_generation,
            now=now,
        )

    if payload.idempotency_key:
        existing = db.execute(
            select(Claim).where(
                and_(
                    Claim.session_id == payload.session_id,
                    Claim.plan_id == payload.plan_id,
                    Claim.task_id == payload.task_id,
                    Claim.execution_id == payload.execution_id,
                    Claim.execution_generation == payload.execution_generation,
                    Claim.idempotency_key == payload.idempotency_key,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing

    try:
        with db.begin_nested():
            return create_claim(db, payload)
    except IntegrityError:
        if payload.idempotency_key:
            existing = db.execute(
                select(Claim).where(
                    and_(
                        Claim.session_id == payload.session_id,
                        Claim.plan_id == payload.plan_id,
                        Claim.task_id == payload.task_id,
                        Claim.execution_id == payload.execution_id,
                        Claim.execution_generation == payload.execution_generation,
                        Claim.idempotency_key == payload.idempotency_key,
                    )
                )
            ).scalar_one_or_none()
            if existing is not None:
                return existing
        raise


def record_task_evidence_fenced(
    db: Session,
    session_id: str,
    plan_id: str,
    task_id: str,
    execution_id: str,
    execution_generation: int,
    observations: Sequence[tuple[EvidenceSourceCreate, str, int, str | None]],
    *,
    now: datetime | None = None,
) -> list[tuple[EvidenceSource, EvidenceRecord]]:
    """
    Transactionally record source identities and evidence observations for a
    task, fenced to an active execution lease.

    Each item in ``observations`` is (source_payload, snippet, position, provider).
    """
    assert_active_execution_lease(
        db, session_id, plan_id, execution_id, execution_generation, now=now
    )
    results: list[tuple[EvidenceSource, EvidenceRecord]] = []
    with db.begin_nested():
        for source_payload, snippet, position, provider in observations:
            source = get_or_create_evidence_source(db, source_payload)
            record = create_evidence_record(
                db,
                EvidenceRecordCreate(
                    session_id=session_id,
                    plan_id=plan_id,
                    task_id=task_id,
                    source_id=source.id,
                    execution_id=execution_id,
                    execution_generation=execution_generation,
                    snippet=snippet,
                    position=position,
                    provider=provider,
                ),
            )
            results.append((source, record))
    return results


def record_claim_evidence_link_fenced(
    db: Session,
    session_id: str,
    plan_id: str,
    payload: ClaimEvidenceLinkCreate,
    *,
    require_active_lease: bool = True,
    idempotent: bool = False,
    now: datetime | None = None,
) -> ClaimEvidenceLink:
    """
    Record a claim-to-evidence link with session/plan ownership checks and
    optional active lease fencing.
    """
    if require_active_lease:
        if payload.execution_id is None or payload.execution_generation is None:
            raise StaleExecutionError(
                "execution_id and execution_generation are required for fenced link writes."
            )
        assert_active_execution_lease(
            db,
            session_id,
            plan_id,
            payload.execution_id,
            payload.execution_generation,
            now=now,
        )

    _verify_claim_ownership(db, payload.claim_id, session_id, plan_id)
    _verify_evidence_ownership(db, payload.evidence_record_id, session_id, plan_id)

    if idempotent:
        existing = db.execute(
            select(ClaimEvidenceLink).where(
                and_(
                    ClaimEvidenceLink.claim_id == payload.claim_id,
                    ClaimEvidenceLink.evidence_record_id == payload.evidence_record_id,
                    ClaimEvidenceLink.relationship_type == payload.relationship_type,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing

    return create_claim_evidence_link(db, payload)


# ---------------------------------------------------------------------------
# Claim-to-Claim Provenance Graph (ClaimRelation)
# ---------------------------------------------------------------------------

def _would_create_cycle(
    db: Session,
    session_id: str,
    plan_id: str,
    source_claim_id: str,
    target_claim_id: str,
    max_depth: int = 50,
) -> bool:
    """
    Return True if adding edge (source_claim_id -> target_claim_id) creates
    a directed cycle in claim_relations (i.e. source_claim_id is already
    reachable from target_claim_id).
    """
    if source_claim_id == target_claim_id:
        return True

    visited: set[str] = {target_claim_id}
    queue: deque[tuple[str, int]] = deque([(target_claim_id, 0)])

    while queue:
        current_id, depth = queue.popleft()
        if depth >= max_depth:
            # Conservative: refuse to create an edge deeper than max_depth
            return True
        next_ids = db.execute(
            select(ClaimRelation.target_claim_id).where(
                and_(
                    ClaimRelation.session_id == session_id,
                    ClaimRelation.plan_id == plan_id,
                    ClaimRelation.source_claim_id == current_id,
                )
            )
        ).scalars().all()
        for nxt in next_ids:
            if nxt == source_claim_id:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))
    return False


def create_claim_relation(
    db: Session,
    payload: ClaimRelationCreate,
    *,
    require_active_lease: bool = False,
    idempotent: bool = False,
    now: datetime | None = None,
) -> ClaimRelation:
    """
    Create a directed provenance relationship between two claims.

    Enforces:
      * No self-loops and no directed cycles (CyclicDerivationError).
      * Both claims belong to (payload.session_id, payload.plan_id)
        (CrossSessionAccessError).
      * Optional active execution lease fencing (StaleExecutionError).
      * Duplicate triple prevention (uq_claim_relations_triple).
    """
    if require_active_lease:
        assert_active_execution_lease(
            db,
            payload.session_id,
            payload.plan_id,
            payload.execution_id,
            payload.execution_generation,
            now=now,
        )

    _verify_claim_ownership(
        db, payload.source_claim_id, payload.session_id, payload.plan_id
    )
    _verify_claim_ownership(
        db, payload.target_claim_id, payload.session_id, payload.plan_id
    )

    if idempotent:
        existing = db.execute(
            select(ClaimRelation).where(
                and_(
                    ClaimRelation.source_claim_id == payload.source_claim_id,
                    ClaimRelation.target_claim_id == payload.target_claim_id,
                    ClaimRelation.relationship_type == payload.relationship_type,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing

    if _would_create_cycle(
        db,
        payload.session_id,
        payload.plan_id,
        payload.source_claim_id,
        payload.target_claim_id,
    ):
        raise CyclicDerivationError(
            f"Adding {payload.relationship_type!r} from '{payload.source_claim_id}' "
            f"to '{payload.target_claim_id}' would create a cycle."
        )

    relation = ClaimRelation(
        id=str(uuid4()),
        session_id=payload.session_id,
        plan_id=payload.plan_id,
        execution_id=payload.execution_id,
        execution_generation=payload.execution_generation,
        source_claim_id=payload.source_claim_id,
        target_claim_id=payload.target_claim_id,
        relationship_type=payload.relationship_type,
        agent_role=payload.agent_role,
        rationale=payload.rationale,
        confidence=payload.confidence,
        addresses_target=payload.addresses_target,
        metadata_json=payload.metadata_json,
        created_at=datetime.now(timezone.utc),
    )
    db.add(relation)
    db.flush()
    return relation


# ---------------------------------------------------------------------------
# Agent Reasoning Provenance Helpers (Section 8)
# ---------------------------------------------------------------------------

def record_agent_challenge(
    db: Session,
    *,
    session_id: str,
    plan_id: str,
    task_id: str,
    execution_id: str,
    execution_generation: int,
    target_claim_id: str,
    challenge_text: str,
    rationale: str | None = None,
    supporting_evidence_ids: Sequence[str] = (),
    idempotency_key: str | None = None,
    require_active_lease: bool = False,
    now: datetime | None = None,
) -> tuple[Claim, ClaimRelation]:
    """
    Record a Critic Agent challenge against an existing claim, optionally
    linking supporting evidence for the criticism.
    """
    if require_active_lease:
        assert_active_execution_lease(
            db, session_id, plan_id, execution_id, execution_generation, now=now
        )
    _verify_claim_ownership(db, target_claim_id, session_id, plan_id)

    with db.begin_nested():
        critic_claim = create_claim_idempotent(
            db,
            ClaimCreate(
                idempotency_key=idempotency_key,
                session_id=session_id,
                plan_id=plan_id,
                task_id=task_id,
                execution_id=execution_id,
                execution_generation=execution_generation,
                claim_text=challenge_text,
                claim_type="analytical",
                originating_agent="Critic Agent",
                rationale=rationale,
            ),
        )
        relation = create_claim_relation(
            db,
            ClaimRelationCreate(
                session_id=session_id,
                plan_id=plan_id,
                execution_id=execution_id,
                execution_generation=execution_generation,
                source_claim_id=critic_claim.id,
                target_claim_id=target_claim_id,
                relationship_type="challenges",
                agent_role="Critic Agent",
                rationale=rationale,
            ),
            idempotent=bool(idempotency_key),
        )
        for ev_id in supporting_evidence_ids:
            record_claim_evidence_link_fenced(
                db,
                session_id,
                plan_id,
                ClaimEvidenceLinkCreate(
                    claim_id=critic_claim.id,
                    evidence_record_id=ev_id,
                    relationship_type="supports",
                    agent_role="Critic Agent",
                    execution_id=execution_id,
                    execution_generation=execution_generation,
                    rationale=rationale,
                ),
                require_active_lease=False,
                idempotent=True,
            )
    return critic_claim, relation


def record_analysis_defense(
    db: Session,
    *,
    session_id: str,
    plan_id: str,
    task_id: str,
    execution_id: str,
    execution_generation: int,
    challenge_claim_id: str,
    challenged_claim_id: str,
    defense_text: str,
    addresses_criticism: bool,
    rationale: str | None = None,
    defense_evidence_ids: Sequence[str] = (),
    idempotency_key: str | None = None,
    require_active_lease: bool = False,
    now: datetime | None = None,
) -> tuple[Claim, ClaimRelation, ClaimRelation]:
    """
    Record an Analysis Defense response (attributed to 'Analysis Agent Defense'
    within the Analysis Agent role) that addresses a Critic Agent challenge and
    defends/qualifies the original claim.
    """
    if require_active_lease:
        assert_active_execution_lease(
            db, session_id, plan_id, execution_id, execution_generation, now=now
        )
    _verify_claim_ownership(db, challenge_claim_id, session_id, plan_id)
    _verify_claim_ownership(db, challenged_claim_id, session_id, plan_id)

    with db.begin_nested():
        defense_claim = create_claim_idempotent(
            db,
            ClaimCreate(
                idempotency_key=idempotency_key,
                session_id=session_id,
                plan_id=plan_id,
                task_id=task_id,
                execution_id=execution_id,
                execution_generation=execution_generation,
                claim_text=defense_text,
                claim_type="analytical",
                originating_agent="Analysis Agent Defense",
                rationale=rationale,
            ),
        )
        defense_to_challenge = create_claim_relation(
            db,
            ClaimRelationCreate(
                session_id=session_id,
                plan_id=plan_id,
                execution_id=execution_id,
                execution_generation=execution_generation,
                source_claim_id=defense_claim.id,
                target_claim_id=challenge_claim_id,
                relationship_type="defends",
                agent_role="Analysis Agent Defense",
                rationale=rationale,
                addresses_target=addresses_criticism,
            ),
            idempotent=bool(idempotency_key),
        )
        defense_to_claim = create_claim_relation(
            db,
            ClaimRelationCreate(
                session_id=session_id,
                plan_id=plan_id,
                execution_id=execution_id,
                execution_generation=execution_generation,
                source_claim_id=defense_claim.id,
                target_claim_id=challenged_claim_id,
                relationship_type="supports" if addresses_criticism else "qualifies",
                agent_role="Analysis Agent Defense",
                rationale=rationale,
                addresses_target=addresses_criticism,
            ),
            idempotent=bool(idempotency_key),
        )
        for ev_id in defense_evidence_ids:
            record_claim_evidence_link_fenced(
                db,
                session_id,
                plan_id,
                ClaimEvidenceLinkCreate(
                    claim_id=defense_claim.id,
                    evidence_record_id=ev_id,
                    relationship_type="supports",
                    agent_role="Analysis Agent Defense",
                    execution_id=execution_id,
                    execution_generation=execution_generation,
                    rationale=rationale,
                ),
                require_active_lease=False,
                idempotent=True,
            )
    return defense_claim, defense_to_challenge, defense_to_claim


def record_fact_check_verification(
    db: Session,
    *,
    session_id: str,
    plan_id: str,
    claim_id: str,
    execution_id: str,
    execution_generation: int,
    verification_state: str,
    rationale: str | None = None,
    evidence_record_ids: Sequence[str] = (),
    require_active_lease: bool = False,
    now: datetime | None = None,
) -> Claim:
    """
    Record Fact Checker verification outcome on a claim and link the
    verification evidence records (using 'verifies' or 'refutes').
    """
    if require_active_lease:
        assert_active_execution_lease(
            db, session_id, plan_id, execution_id, execution_generation, now=now
        )
    _verify_claim_ownership(db, claim_id, session_id, plan_id)

    link_type = "refutes" if verification_state == "unsupported" else "verifies"
    with db.begin_nested():
        updated = update_claim_verification(
            db,
            claim_id,
            session_id,
            ClaimVerificationUpdate(
                verification_state=verification_state,  # type: ignore[arg-type]
                rationale=rationale,
            ),
        )
        if updated is None:
            raise CrossSessionAccessError(
                f"Claim '{claim_id}' not found for session '{session_id}'."
            )
        for ev_id in evidence_record_ids:
            record_claim_evidence_link_fenced(
                db,
                session_id,
                plan_id,
                ClaimEvidenceLinkCreate(
                    claim_id=claim_id,
                    evidence_record_id=ev_id,
                    relationship_type=link_type,  # type: ignore[arg-type]
                    agent_role="Fact Checker Agent",
                    execution_id=execution_id,
                    execution_generation=execution_generation,
                    rationale=rationale,
                ),
                require_active_lease=False,
                idempotent=True,
            )
    return updated


# ---------------------------------------------------------------------------
# Final Decision Provenance (Section 9)
# ---------------------------------------------------------------------------

def record_decision_provenance(
    db: Session,
    payload: DecisionRecordCreate,
    *,
    require_active_lease: bool = False,
    now: datetime | None = None,
) -> tuple[DecisionRecord, list[DecisionClaimOutcome]]:
    """
    Persist a DecisionRecord and its per-claim outcomes (accepted, rejected,
    unresolved, qualified) transactionally.

    IMPORTANT: Never mutates Claim.verification_state — Decision Agent
    acceptance is distinct from Fact Checker verification.
    """
    if require_active_lease:
        assert_active_execution_lease(
            db,
            payload.session_id,
            payload.plan_id,
            payload.execution_id,
            payload.execution_generation,
            now=now,
        )

    plan = db.execute(
        select(ResearchPlan).where(
            and_(
                ResearchPlan.session_id == payload.session_id,
                ResearchPlan.id == payload.plan_id,
            )
        )
    ).scalar_one_or_none()
    if plan is None:
        raise CrossSessionAccessError(
            f"Plan '{payload.plan_id}' does not belong to session '{payload.session_id}'."
        )

    for item in payload.claim_outcomes:
        _verify_claim_ownership(
            db, item.claim_id, payload.session_id, payload.plan_id
        )

    with db.begin_nested():
        decision = DecisionRecord(
            id=str(uuid4()),
            session_id=payload.session_id,
            plan_id=payload.plan_id,
            execution_id=payload.execution_id,
            execution_generation=payload.execution_generation,
            conversation_id=payload.conversation_id,
            final_answer=payload.final_answer,
            decision_status=payload.decision_status,
            uncertainty_summary=payload.uncertainty_summary,
            contradictions_summary=payload.contradictions_summary,
            metadata_json=payload.metadata_json,
            created_at=datetime.now(timezone.utc),
        )
        db.add(decision)
        db.flush()

        outcomes: list[DecisionClaimOutcome] = []
        for item in payload.claim_outcomes:
            outcome = DecisionClaimOutcome(
                id=str(uuid4()),
                decision_id=decision.id,
                claim_id=item.claim_id,
                outcome=item.outcome,
                rationale=item.rationale,
                uncertainty_note=item.uncertainty_note,
                created_at=datetime.now(timezone.utc),
            )
            db.add(outcome)
            outcomes.append(outcome)
        db.flush()
    return decision, outcomes


# ---------------------------------------------------------------------------
# Graph Query & Bounded Traversal Services (Section 12)
# ---------------------------------------------------------------------------

def get_source_with_observations(
    db: Session,
    session_id: str,
    source_id: str,
    *,
    plan_id: str | None = None,
    execution_id: str | None = None,
    execution_generation: int | None = None,
) -> dict[str, Any] | None:
    """
    Retrieve an EvidenceSource and all session-scoped EvidenceRecord
    observations referencing it, deterministically ordered.
    """
    source = db.get(EvidenceSource, source_id)
    if source is None:
        return None

    conditions = [
        EvidenceRecord.session_id == session_id,
        EvidenceRecord.source_id == source_id,
    ]
    if plan_id is not None:
        conditions.append(EvidenceRecord.plan_id == plan_id)
    if execution_id is not None:
        conditions.append(EvidenceRecord.execution_id == execution_id)
    if execution_generation is not None:
        conditions.append(EvidenceRecord.execution_generation == execution_generation)

    observations = db.execute(
        select(EvidenceRecord)
        .where(and_(*conditions))
        .order_by(
            EvidenceRecord.collected_at,
            EvidenceRecord.execution_generation,
            EvidenceRecord.position,
            EvidenceRecord.id,
        )
    ).scalars().all()
    return {"source": source, "observations": list(observations)}


def get_claims_for_evidence_observation(
    db: Session,
    session_id: str,
    evidence_record_id: str,
) -> list[dict[str, Any]]:
    """
    Retrieve all session-scoped claims linked to an EvidenceRecord,
    avoiding N+1 queries via a single join.
    """
    rows = db.execute(
        select(ClaimEvidenceLink, Claim)
        .join(Claim, Claim.id == ClaimEvidenceLink.claim_id)
        .where(
            and_(
                ClaimEvidenceLink.evidence_record_id == evidence_record_id,
                Claim.session_id == session_id,
            )
        )
        .order_by(ClaimEvidenceLink.created_at, Claim.id)
    ).all()
    return [{"link": link, "claim": claim} for link, claim in rows]


def _get_evidence_for_claim_by_types(
    db: Session,
    session_id: str,
    claim_id: str,
    relationship_types: Sequence[str],
) -> list[dict[str, Any]]:
    claim = db.execute(
        select(Claim).where(and_(Claim.id == claim_id, Claim.session_id == session_id))
    ).scalar_one_or_none()
    if claim is None:
        return []

    rows = db.execute(
        select(ClaimEvidenceLink, EvidenceRecord, EvidenceSource)
        .join(
            EvidenceRecord,
            EvidenceRecord.id == ClaimEvidenceLink.evidence_record_id,
        )
        .join(EvidenceSource, EvidenceSource.id == EvidenceRecord.source_id)
        .where(
            and_(
                ClaimEvidenceLink.claim_id == claim_id,
                ClaimEvidenceLink.relationship_type.in_(relationship_types),
                EvidenceRecord.session_id == session_id,
            )
        )
        .order_by(ClaimEvidenceLink.created_at, EvidenceRecord.position, ClaimEvidenceLink.id)
    ).all()
    return [
        {"link": link, "record": record, "source": source}
        for link, record, source in rows
    ]


def get_supporting_evidence_with_sources(
    db: Session,
    session_id: str,
    claim_id: str,
) -> list[dict[str, Any]]:
    """Retrieve supporting/verifying evidence records and their sources for a claim."""
    return _get_evidence_for_claim_by_types(
        db, session_id, claim_id, ("supports", "verifies")
    )


def get_contradicting_evidence_with_sources(
    db: Session,
    session_id: str,
    claim_id: str,
) -> list[dict[str, Any]]:
    """Retrieve contradicting/challenging/refuting evidence records and sources."""
    return _get_evidence_for_claim_by_types(
        db, session_id, claim_id, ("contradicts", "challenges", "refutes")
    )


def get_derived_claims(
    db: Session,
    session_id: str,
    target_claim_id: str,
) -> list[dict[str, Any]]:
    """Retrieve all claims directly derived from ``target_claim_id``."""
    rows = db.execute(
        select(ClaimRelation, Claim)
        .join(Claim, Claim.id == ClaimRelation.source_claim_id)
        .where(
            and_(
                ClaimRelation.session_id == session_id,
                ClaimRelation.target_claim_id == target_claim_id,
                ClaimRelation.relationship_type == "derived_from",
                Claim.session_id == session_id,
            )
        )
        .order_by(ClaimRelation.created_at, Claim.id)
    ).all()
    return [{"relation": rel, "claim": claim} for rel, claim in rows]


def get_challenges_and_defenses(
    db: Session,
    session_id: str,
    claim_id: str,
) -> list[dict[str, Any]]:
    """
    Retrieve all Critic Agent challenges targeting ``claim_id`` along with
    their corresponding Analysis Defense responses (batch-loaded).
    """
    challenge_rows = db.execute(
        select(ClaimRelation, Claim)
        .join(Claim, Claim.id == ClaimRelation.source_claim_id)
        .where(
            and_(
                ClaimRelation.session_id == session_id,
                ClaimRelation.target_claim_id == claim_id,
                ClaimRelation.relationship_type == "challenges",
                Claim.session_id == session_id,
            )
        )
        .order_by(ClaimRelation.created_at, Claim.id)
    ).all()
    if not challenge_rows:
        return []

    challenge_claim_ids = [c.id for _, c in challenge_rows]
    defense_rows = db.execute(
        select(ClaimRelation, Claim)
        .join(Claim, Claim.id == ClaimRelation.source_claim_id)
        .where(
            and_(
                ClaimRelation.session_id == session_id,
                ClaimRelation.target_claim_id.in_(challenge_claim_ids),
                ClaimRelation.relationship_type == "defends",
                Claim.session_id == session_id,
            )
        )
        .order_by(ClaimRelation.created_at, Claim.id)
    ).all()

    defenses_by_challenge: dict[str, list[dict[str, Any]]] = {}
    for rel, def_claim in defense_rows:
        defenses_by_challenge.setdefault(rel.target_claim_id, []).append(
            {
                "relation": rel,
                "defense_claim": def_claim,
                "addresses_criticism": rel.addresses_target,
            }
        )

    return [
        {
            "challenge_relation": rel,
            "challenge_claim": ch_claim,
            "defenses": defenses_by_challenge.get(ch_claim.id, []),
        }
        for rel, ch_claim in challenge_rows
    ]


def get_verification_outcomes(
    db: Session,
    session_id: str,
    plan_id: str,
    *,
    execution_id: str | None = None,
    execution_generation: int | None = None,
) -> list[Claim]:
    """Retrieve all claims for a plan/execution with their verification states."""
    conditions = [Claim.session_id == session_id, Claim.plan_id == plan_id]
    if execution_id is not None:
        conditions.append(Claim.execution_id == execution_id)
    if execution_generation is not None:
        conditions.append(Claim.execution_generation == execution_generation)
    return list(
        db.execute(
            select(Claim)
            .where(and_(*conditions))
            .order_by(Claim.execution_generation, Claim.created_at, Claim.id)
        )
        .scalars()
        .all()
    )


def get_decision_provenance(
    db: Session,
    session_id: str,
    plan_id: str,
    *,
    execution_id: str | None = None,
    execution_generation: int | None = None,
) -> dict[str, Any] | None:
    """
    Retrieve the latest (or execution-specific) DecisionRecord for a plan
    together with categorized claim outcomes (accepted, rejected, unresolved,
    qualified) and contradictory evidence links.
    """
    conditions = [
        DecisionRecord.session_id == session_id,
        DecisionRecord.plan_id == plan_id,
    ]
    if execution_id is not None:
        conditions.append(DecisionRecord.execution_id == execution_id)
    if execution_generation is not None:
        conditions.append(DecisionRecord.execution_generation == execution_generation)

    decision = db.execute(
        select(DecisionRecord)
        .where(and_(*conditions))
        .order_by(
            DecisionRecord.execution_generation.desc(),
            DecisionRecord.created_at.desc(),
            DecisionRecord.id,
        )
    ).scalars().first()
    if decision is None:
        return None

    outcome_rows = db.execute(
        select(DecisionClaimOutcome, Claim)
        .join(Claim, Claim.id == DecisionClaimOutcome.claim_id)
        .where(
            and_(
                DecisionClaimOutcome.decision_id == decision.id,
                Claim.session_id == session_id,
            )
        )
        .order_by(DecisionClaimOutcome.created_at, Claim.id)
    ).all()

    categorized: dict[str, list[dict[str, Any]]] = {
        "accepted": [],
        "rejected": [],
        "unresolved": [],
        "qualified": [],
    }
    claim_ids: list[str] = []
    for outcome, claim in outcome_rows:
        claim_ids.append(claim.id)
        categorized[outcome.outcome].append({"outcome": outcome, "claim": claim})

    contradictions: list[dict[str, Any]] = []
    if claim_ids:
        contra_rows = db.execute(
            select(ClaimEvidenceLink, EvidenceRecord, EvidenceSource)
            .join(
                EvidenceRecord,
                EvidenceRecord.id == ClaimEvidenceLink.evidence_record_id,
            )
            .join(EvidenceSource, EvidenceSource.id == EvidenceRecord.source_id)
            .where(
                and_(
                    ClaimEvidenceLink.claim_id.in_(claim_ids),
                    ClaimEvidenceLink.relationship_type.in_(
                        ("contradicts", "challenges", "refutes")
                    ),
                    EvidenceRecord.session_id == session_id,
                )
            )
            .order_by(ClaimEvidenceLink.created_at, ClaimEvidenceLink.id)
        ).all()
        contradictions = [
            {"link": link, "record": record, "source": source}
            for link, record, source in contra_rows
        ]

    return {
        "decision": decision,
        "outcomes": categorized,
        "contradictory_evidence": contradictions,
    }


def trace_decision_lineage(
    db: Session,
    session_id: str,
    decision_id: str,
    *,
    max_depth: int = 10,
) -> dict[str, Any] | None:
    """
    Bounded backwards lineage traversal from a DecisionRecord through:
      DecisionRecord -> DecisionClaimOutcome -> Claim
        -> ancestor Claims (via ClaimRelation, bounded by max_depth, cycle-safe)
        -> ClaimEvidenceLink -> EvidenceRecord -> EvidenceSource & ResearchTask.

    Avoids N+1 queries by batch-loading relations, evidence links, records,
    sources, and tasks per BFS layer.
    """
    bounded_depth = max(1, min(int(max_depth), 50))
    decision = db.execute(
        select(DecisionRecord).where(
            and_(
                DecisionRecord.id == decision_id,
                DecisionRecord.session_id == session_id,
            )
        )
    ).scalar_one_or_none()
    if decision is None:
        return None

    outcome_rows = db.execute(
        select(DecisionClaimOutcome, Claim)
        .join(Claim, Claim.id == DecisionClaimOutcome.claim_id)
        .where(
            and_(
                DecisionClaimOutcome.decision_id == decision.id,
                Claim.session_id == session_id,
            )
        )
        .order_by(DecisionClaimOutcome.created_at, Claim.id)
    ).all()

    claims_by_id: dict[str, Claim] = {claim.id: claim for _, claim in outcome_rows}
    frontier: list[str] = list(claims_by_id.keys())
    visited_claims: set[str] = set(frontier)
    relations: list[ClaimRelation] = []
    truncated = False

    depth = 0
    while frontier and depth < bounded_depth:
        rel_rows = db.execute(
            select(ClaimRelation)
            .where(
                and_(
                    ClaimRelation.session_id == session_id,
                    ClaimRelation.source_claim_id.in_(frontier),
                )
            )
            .order_by(ClaimRelation.created_at, ClaimRelation.id)
        ).scalars().all()
        if not rel_rows:
            break
        relations.extend(rel_rows)
        next_ids = [
            r.target_claim_id for r in rel_rows if r.target_claim_id not in visited_claims
        ]
        if not next_ids:
            break
        next_claims = db.execute(
            select(Claim)
            .where(and_(Claim.session_id == session_id, Claim.id.in_(next_ids)))
            .order_by(Claim.created_at, Claim.id)
        ).scalars().all()
        frontier = []
        for c in next_claims:
            if c.id not in visited_claims:
                visited_claims.add(c.id)
                claims_by_id[c.id] = c
                frontier.append(c.id)
        depth += 1

    if frontier and depth >= bounded_depth:
        # Check if deeper ancestors exist so caller knows traversal was bounded
        has_more = db.execute(
            select(ClaimRelation.id)
            .where(
                and_(
                    ClaimRelation.session_id == session_id,
                    ClaimRelation.source_claim_id.in_(frontier),
                )
            )
            .limit(1)
        ).scalar_one_or_none()
        truncated = has_more is not None

    all_claim_ids = sorted(claims_by_id.keys())
    evidence_links: list[ClaimEvidenceLink] = []
    evidence_records_by_id: dict[str, EvidenceRecord] = {}
    sources_by_id: dict[str, EvidenceSource] = {}
    tasks_by_key: dict[tuple[str, str], ResearchTask] = {}

    if all_claim_ids:
        link_rows = db.execute(
            select(ClaimEvidenceLink, EvidenceRecord, EvidenceSource)
            .join(
                EvidenceRecord,
                EvidenceRecord.id == ClaimEvidenceLink.evidence_record_id,
            )
            .join(EvidenceSource, EvidenceSource.id == EvidenceRecord.source_id)
            .where(
                and_(
                    ClaimEvidenceLink.claim_id.in_(all_claim_ids),
                    EvidenceRecord.session_id == session_id,
                )
            )
            .order_by(ClaimEvidenceLink.created_at, ClaimEvidenceLink.id)
        ).all()
        for link, rec, src in link_rows:
            evidence_links.append(link)
            evidence_records_by_id[rec.id] = rec
            sources_by_id[src.id] = src

    task_pairs = {
        (c.plan_id, c.task_id) for c in claims_by_id.values()
    } | {
        (r.plan_id, r.task_id) for r in evidence_records_by_id.values()
    }
    if task_pairs:
        plan_ids = sorted({p for p, _ in task_pairs})
        task_ids = sorted({t for _, t in task_pairs})
        task_rows = db.execute(
            select(ResearchTask)
            .where(
                and_(
                    ResearchTask.session_id == session_id,
                    ResearchTask.plan_id.in_(plan_ids),
                    ResearchTask.task_id.in_(task_ids),
                )
            )
            .order_by(ResearchTask.position, ResearchTask.task_id)
        ).scalars().all()
        for t in task_rows:
            if (t.plan_id, t.task_id) in task_pairs:
                tasks_by_key[(t.plan_id, t.task_id)] = t

    return {
        "decision": decision,
        "outcomes": [
            {"outcome": outcome, "claim": claim} for outcome, claim in outcome_rows
        ],
        "claims": [claims_by_id[cid] for cid in all_claim_ids],
        "claim_relations": relations,
        "evidence_links": evidence_links,
        "evidence_records": [
            evidence_records_by_id[rid] for rid in sorted(evidence_records_by_id.keys())
        ],
        "sources": [sources_by_id[sid] for sid in sorted(sources_by_id.keys())],
        "tasks": [tasks_by_key[k] for k in sorted(tasks_by_key.keys())],
        "max_depth": bounded_depth,
        "truncated": truncated,
    }
