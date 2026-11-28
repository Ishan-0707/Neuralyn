"""
=========================================
Neuralyn AI
provenance_verification_service.py

Phase 5, Stage 4 — Integrity, Retrieval, and Verification
Provides:
  - Structural integrity validation (hard violations, recoverable issues,
    warnings, incomplete provenance) without mutating historical records.
  - Bounded, paginated, session-scoped provenance retrieval.
  - Backwards decision lineage traversal and diagnostics.

Author: Ishan Kumar
=========================================
"""

from collections import deque
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from database.ledger_models import (
    Claim,
    ClaimEvidenceLink,
    ClaimRelation,
    DecisionClaimOutcome,
    DecisionRecord,
    EvidenceRecord,
    EvidenceSource,
)
from database.models import ResearchPlan
from database.provenance_crud import get_decision_provenance, trace_decision_lineage
from schemas.ledger_schema import (
    ClaimEvidenceLinkResponse,
    ClaimRelationResponse,
    ClaimResponse,
    DecisionClaimOutcomeResponse,
    DecisionLineageResponse,
    DecisionRecordResponse,
    EvidenceRecordResponse,
    EvidenceSourceResponse,
    IntegrityIssue,
    ProvenanceBundleResponse,
    ProvenanceDiagnosticsResponse,
    ProvenanceIntegrityResponse,
)


def _has_cycle_in_relations(relations: list[ClaimRelation]) -> bool:
    adj: dict[str, list[str]] = {}
    for rel in relations:
        adj.setdefault(rel.source_claim_id, []).append(rel.target_claim_id)

    visiting: set[str] = set()
    visited: set[str] = set()

    for start in adj:
        if start in visited:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        while stack:
            node, state = stack.pop()
            if state == 0:
                if node in visiting:
                    return True
                if node in visited:
                    continue
                visiting.add(node)
                stack.append((node, 1))
                for nxt in adj.get(node, ()):
                    if nxt in visiting:
                        return True
                    if nxt not in visited:
                        stack.append((nxt, 0))
            else:
                visiting.discard(node)
                visited.add(node)
    return False


def _load_plan_entities(
    db: Session,
    session_id: str,
    plan_id: str,
    execution_id: str | None = None,
    execution_generation: int | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    rec_cond = [
        EvidenceRecord.session_id == session_id,
        EvidenceRecord.plan_id == plan_id,
    ]
    claim_cond = [Claim.session_id == session_id, Claim.plan_id == plan_id]
    rel_cond = [ClaimRelation.session_id == session_id, ClaimRelation.plan_id == plan_id]
    dec_cond = [DecisionRecord.session_id == session_id, DecisionRecord.plan_id == plan_id]

    if execution_id is not None:
        rec_cond.append(EvidenceRecord.execution_id == execution_id)
        claim_cond.append(Claim.execution_id == execution_id)
        rel_cond.append(ClaimRelation.execution_id == execution_id)
        dec_cond.append(DecisionRecord.execution_id == execution_id)
    if execution_generation is not None:
        rec_cond.append(EvidenceRecord.execution_generation == execution_generation)
        claim_cond.append(Claim.execution_generation == execution_generation)
        rel_cond.append(ClaimRelation.execution_generation == execution_generation)
        dec_cond.append(DecisionRecord.execution_generation == execution_generation)
    if task_id is not None:
        rec_cond.append(EvidenceRecord.task_id == task_id)
        claim_cond.append(Claim.task_id == task_id)

    records = list(
        db.execute(
            select(EvidenceRecord)
            .where(and_(*rec_cond))
            .order_by(EvidenceRecord.collected_at, EvidenceRecord.position, EvidenceRecord.id)
        )
        .scalars()
        .all()
    )
    source_ids = sorted({r.source_id for r in records})
    sources = (
        list(
            db.execute(
                select(EvidenceSource)
                .where(EvidenceSource.id.in_(source_ids))
                .order_by(EvidenceSource.created_at, EvidenceSource.id)
            )
            .scalars()
            .all()
        )
        if source_ids
        else []
    )
    claims = list(
        db.execute(
            select(Claim)
            .where(and_(*claim_cond))
            .order_by(Claim.created_at, Claim.id)
        )
        .scalars()
        .all()
    )
    claim_ids = [c.id for c in claims]
    evidence_links = (
        list(
            db.execute(
                select(ClaimEvidenceLink)
                .where(ClaimEvidenceLink.claim_id.in_(claim_ids))
                .order_by(ClaimEvidenceLink.created_at, ClaimEvidenceLink.id)
            )
            .scalars()
            .all()
        )
        if claim_ids
        else []
    )
    relations = list(
        db.execute(
            select(ClaimRelation)
            .where(and_(*rel_cond))
            .order_by(ClaimRelation.created_at, ClaimRelation.id)
        )
        .scalars()
        .all()
    )
    decisions = list(
        db.execute(
            select(DecisionRecord)
            .where(and_(*dec_cond))
            .order_by(
                DecisionRecord.execution_generation.desc(),
                DecisionRecord.created_at.desc(),
                DecisionRecord.id,
            )
        )
        .scalars()
        .all()
    )
    decision_ids = [d.id for d in decisions]
    outcomes = (
        list(
            db.execute(
                select(DecisionClaimOutcome)
                .where(DecisionClaimOutcome.decision_id.in_(decision_ids))
                .order_by(DecisionClaimOutcome.created_at, DecisionClaimOutcome.id)
            )
            .scalars()
            .all()
        )
        if decision_ids
        else []
    )

    return {
        "sources": sources,
        "records": records,
        "claims": claims,
        "evidence_links": evidence_links,
        "relations": relations,
        "decisions": decisions,
        "outcomes": outcomes,
    }


def validate_provenance_integrity(
    db: Session,
    session_id: str,
    plan_id: str,
    *,
    execution_id: str | None = None,
    execution_generation: int | None = None,
) -> ProvenanceIntegrityResponse | None:
    """
    Validate structural integrity of stored provenance for a plan/execution
    without mutating or deleting any historical records.
    """
    plan = db.execute(
        select(ResearchPlan).where(
            and_(ResearchPlan.session_id == session_id, ResearchPlan.id == plan_id)
        )
    ).scalar_one_or_none()
    if plan is None:
        return None

    data = _load_plan_entities(
        db,
        session_id,
        plan_id,
        execution_id=execution_id,
        execution_generation=execution_generation,
    )
    sources: list[EvidenceSource] = data["sources"]
    records: list[EvidenceRecord] = data["records"]
    claims: list[Claim] = data["claims"]
    evidence_links: list[ClaimEvidenceLink] = data["evidence_links"]
    relations: list[ClaimRelation] = data["relations"]
    decisions: list[DecisionRecord] = data["decisions"]
    outcomes: list[DecisionClaimOutcome] = data["outcomes"]

    issues: list[IntegrityIssue] = []
    source_map = {s.id: s for s in sources}
    record_map = {r.id: r for r in records}
    claim_map = {c.id: c for c in claims}

    # 1. EvidenceRecord -> EvidenceSource
    for rec in records:
        if rec.source_id not in source_map:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="missing_evidence_source",
                    message=f"EvidenceRecord '{rec.id}' references missing EvidenceSource '{rec.source_id}'.",
                    entity_type="evidence_record",
                    entity_id=rec.id,
                )
            )

    # 2. Claim ownership & verification-state consistency
    links_by_claim: dict[str, list[ClaimEvidenceLink]] = {}
    for link in evidence_links:
        links_by_claim.setdefault(link.claim_id, []).append(link)

    rels_by_claim: dict[str, list[ClaimRelation]] = {}
    for rel in relations:
        rels_by_claim.setdefault(rel.source_claim_id, []).append(rel)
        rels_by_claim.setdefault(rel.target_claim_id, []).append(rel)

    for claim in claims:
        if not claim.task_id or not claim.execution_id:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="missing_claim_ownership",
                    message=f"Claim '{claim.id}' is missing task_id or execution_id.",
                    entity_type="claim",
                    entity_id=claim.id,
                )
            )
        if claim.verification_state in ("supported", "unsupported", "conflicting") and claim.verified_at is None:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="inconsistent_verification_timestamp",
                    message=f"Claim '{claim.id}' has state '{claim.verification_state}' without verified_at.",
                    entity_type="claim",
                    entity_id=claim.id,
                )
            )
        if claim.verification_state == "unverified" and claim.verified_at is not None:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="unverified_with_timestamp",
                    message=f"Claim '{claim.id}' is 'unverified' but has verified_at set.",
                    entity_type="claim",
                    entity_id=claim.id,
                )
            )
        c_links = links_by_claim.get(claim.id, [])
        c_rels = rels_by_claim.get(claim.id, [])
        if not c_links and not c_rels:
            issues.append(
                IntegrityIssue(
                    severity="warning",
                    code="orphaned_claim",
                    message=f"Claim '{claim.id}' has no evidence links or claim relations.",
                    entity_type="claim",
                    entity_id=claim.id,
                )
            )
        if claim.verification_state == "supported" and not any(
            l.relationship_type in ("supports", "verifies") for l in c_links
        ):
            issues.append(
                IntegrityIssue(
                    severity="recoverable",
                    code="supported_claim_without_supporting_link",
                    message=f"Claim '{claim.id}' is marked 'supported' without a supporting/verifying evidence link.",
                    entity_type="claim",
                    entity_id=claim.id,
                )
            )

    # 3. ClaimEvidenceLink integrity
    for link in evidence_links:
        if link.claim_id not in claim_map:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="invalid_link_claim",
                    message=f"ClaimEvidenceLink '{link.id}' references missing or out-of-scope Claim '{link.claim_id}'.",
                    entity_type="claim_evidence_link",
                    entity_id=link.id,
                )
            )
        if link.evidence_record_id not in record_map:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="invalid_link_evidence_record",
                    message=f"ClaimEvidenceLink '{link.id}' references missing or out-of-scope EvidenceRecord '{link.evidence_record_id}'.",
                    entity_type="claim_evidence_link",
                    entity_id=link.id,
                )
            )

    # 4. ClaimRelation integrity & cycle detection
    for rel in relations:
        if rel.source_claim_id == rel.target_claim_id:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="self_loop_claim_relation",
                    message=f"ClaimRelation '{rel.id}' is a self-loop.",
                    entity_type="claim_relation",
                    entity_id=rel.id,
                )
            )
        if rel.source_claim_id not in claim_map or rel.target_claim_id not in claim_map:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="invalid_claim_relation_endpoint",
                    message=f"ClaimRelation '{rel.id}' references a missing or out-of-scope Claim.",
                    entity_type="claim_relation",
                    entity_id=rel.id,
                )
            )
    if _has_cycle_in_relations(relations):
        issues.append(
            IntegrityIssue(
                severity="hard_violation",
                code="cyclic_claim_relations",
                message="Directed cycle detected in claim_relations.",
                entity_type="claim_relation",
                entity_id=None,
            )
        )

    # 5. DecisionRecord & DecisionClaimOutcome integrity
    for dec in decisions:
        if execution_id is not None and dec.execution_id != execution_id:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="decision_execution_mismatch",
                    message=f"DecisionRecord '{dec.id}' execution_id mismatch.",
                    entity_type="decision_record",
                    entity_id=dec.id,
                )
            )
        if execution_generation is not None and dec.execution_generation != execution_generation:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="decision_generation_mismatch",
                    message=f"DecisionRecord '{dec.id}' execution_generation mismatch.",
                    entity_type="decision_record",
                    entity_id=dec.id,
                )
            )
    for out in outcomes:
        if out.claim_id not in claim_map:
            issues.append(
                IntegrityIssue(
                    severity="hard_violation",
                    code="invalid_decision_outcome_claim",
                    message=f"DecisionClaimOutcome '{out.id}' references missing or out-of-scope Claim '{out.claim_id}'.",
                    entity_type="decision_claim_outcome",
                    entity_id=out.id,
                )
            )

    # 6. Incomplete provenance check (valid but missing decision)
    if (records or claims) and not decisions:
        issues.append(
            IntegrityIssue(
                severity="incomplete",
                code="missing_decision_record",
                message="Evidence or claims exist for this scope, but no DecisionRecord has been persisted yet.",
                entity_type="decision_record",
                entity_id=None,
            )
        )

    has_contradictions = any(
        l.relationship_type in ("contradicts", "challenges", "refutes")
        for l in evidence_links
    ) or any(c.verification_state == "conflicting" for c in claims)
    has_verification_failures = any(
        c.verification_state == "unsupported" for c in claims
    )

    hard_count = sum(1 for i in issues if i.severity == "hard_violation")
    rec_count = sum(1 for i in issues if i.severity == "recoverable")
    warn_count = sum(1 for i in issues if i.severity == "warning")
    inc_count = sum(1 for i in issues if i.severity == "incomplete")

    if hard_count > 0:
        v_status = "integrity_violation"
    elif inc_count > 0:
        v_status = "incomplete"
    elif has_verification_failures:
        v_status = "has_verification_failures"
    elif has_contradictions:
        v_status = "has_contradictions"
    else:
        v_status = "structurally_valid"

    diagnostics = ProvenanceDiagnosticsResponse(
        plan_id=plan_id,
        execution_id=execution_id,
        execution_generation=execution_generation,
        source_count=len(sources),
        evidence_record_count=len(records),
        claim_count=len(claims),
        relationship_count=len(evidence_links) + len(relations),
        verification_outcome_count=sum(
            1 for c in claims if c.verification_state != "unverified"
        ),
        decision_outcome_count=len(outcomes),
        hard_violation_count=hard_count,
        recoverable_count=rec_count,
        warning_count=warn_count,
        incomplete_count=inc_count,
        truncated=False,
        warnings=[i.message for i in issues if i.severity in ("warning", "recoverable")],
    )

    return ProvenanceIntegrityResponse(
        plan_id=plan_id,
        execution_id=execution_id,
        execution_generation=execution_generation,
        verification_status=v_status,  # type: ignore[arg-type]
        is_structurally_valid=(hard_count == 0),
        has_contradictions=has_contradictions,
        has_verification_failures=has_verification_failures,
        issues=issues,
        diagnostics=diagnostics,
    )


def get_provenance_bundle(
    db: Session,
    session_id: str,
    plan_id: str,
    *,
    execution_id: str | None = None,
    execution_generation: int | None = None,
    task_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> ProvenanceBundleResponse | None:
    """
    Retrieve paginated, deterministically ordered provenance for a plan,
    execution, or task without exposing raw prompts or internal DB models.
    """
    plan = db.execute(
        select(ResearchPlan).where(
            and_(ResearchPlan.session_id == session_id, ResearchPlan.id == plan_id)
        )
    ).scalar_one_or_none()
    if plan is None:
        return None

    bounded_limit = max(1, min(int(limit), 200))
    bounded_offset = max(0, int(offset))

    data = _load_plan_entities(
        db,
        session_id,
        plan_id,
        execution_id=execution_id,
        execution_generation=execution_generation,
        task_id=task_id,
    )
    sources: list[EvidenceSource] = data["sources"]
    records: list[EvidenceRecord] = data["records"]
    claims: list[Claim] = data["claims"]
    evidence_links: list[ClaimEvidenceLink] = data["evidence_links"]
    relations: list[ClaimRelation] = data["relations"]
    decisions: list[DecisionRecord] = data["decisions"]
    outcomes: list[DecisionClaimOutcome] = data["outcomes"]

    latest_decision = decisions[0] if decisions else None
    latest_outcomes = (
        [o for o in outcomes if o.decision_id == latest_decision.id]
        if latest_decision is not None
        else []
    )

    truncated = (
        len(records) > bounded_offset + bounded_limit
        or len(claims) > bounded_offset + bounded_limit
    )

    diagnostics = ProvenanceDiagnosticsResponse(
        plan_id=plan_id,
        execution_id=execution_id,
        execution_generation=execution_generation,
        source_count=len(sources),
        evidence_record_count=len(records),
        claim_count=len(claims),
        relationship_count=len(evidence_links) + len(relations),
        verification_outcome_count=sum(
            1 for c in claims if c.verification_state != "unverified"
        ),
        decision_outcome_count=len(latest_outcomes),
        truncated=truncated,
    )

    return ProvenanceBundleResponse(
        plan_id=plan_id,
        execution_id=execution_id,
        execution_generation=execution_generation,
        task_id=task_id,
        limit=bounded_limit,
        offset=bounded_offset,
        sources=[EvidenceSourceResponse.model_validate(s) for s in sources[bounded_offset : bounded_offset + bounded_limit]],
        evidence_records=[EvidenceRecordResponse.model_validate(r) for r in records[bounded_offset : bounded_offset + bounded_limit]],
        claims=[ClaimResponse.model_validate(c) for c in claims[bounded_offset : bounded_offset + bounded_limit]],
        evidence_links=[ClaimEvidenceLinkResponse.model_validate(l) for l in evidence_links[bounded_offset : bounded_offset + bounded_limit]],
        claim_relations=[ClaimRelationResponse.model_validate(r) for r in relations[bounded_offset : bounded_offset + bounded_limit]],
        decision=DecisionRecordResponse.model_validate(latest_decision) if latest_decision else None,
        decision_outcomes=[DecisionClaimOutcomeResponse.model_validate(o) for o in latest_outcomes],
        diagnostics=diagnostics,
    )


def get_decision_lineage_response(
    db: Session,
    session_id: str,
    plan_id: str,
    *,
    execution_id: str | None = None,
    execution_generation: int | None = None,
    max_depth: int = 10,
) -> DecisionLineageResponse | None:
    """
    Trace a DecisionRecord backwards to its contributing claims, evidence
    observations, canonical sources, and originating research tasks.
    """
    prov = get_decision_provenance(
        db,
        session_id,
        plan_id,
        execution_id=execution_id,
        execution_generation=execution_generation,
    )
    if prov is None:
        return None

    lineage = trace_decision_lineage(
        db, session_id, prov["decision"].id, max_depth=max_depth
    )
    if lineage is None:
        return None

    decision = lineage["decision"]
    outcomes = [item["outcome"] for item in lineage["outcomes"]]
    claims = lineage["claims"]
    relations = lineage["claim_relations"]
    evidence_links = lineage["evidence_links"]
    records = lineage["evidence_records"]
    sources = lineage["sources"]
    tasks = lineage["tasks"]

    diagnostics = ProvenanceDiagnosticsResponse(
        plan_id=plan_id,
        execution_id=decision.execution_id,
        execution_generation=decision.execution_generation,
        source_count=len(sources),
        evidence_record_count=len(records),
        claim_count=len(claims),
        relationship_count=len(evidence_links) + len(relations),
        verification_outcome_count=sum(
            1 for c in claims if c.verification_state != "unverified"
        ),
        decision_outcome_count=len(outcomes),
        truncated=bool(lineage["truncated"]),
    )

    return DecisionLineageResponse(
        decision=DecisionRecordResponse.model_validate(decision),
        outcomes=[DecisionClaimOutcomeResponse.model_validate(o) for o in outcomes],
        claims=[ClaimResponse.model_validate(c) for c in claims],
        claim_relations=[ClaimRelationResponse.model_validate(r) for r in relations],
        evidence_links=[ClaimEvidenceLinkResponse.model_validate(l) for l in evidence_links],
        evidence_records=[EvidenceRecordResponse.model_validate(r) for r in records],
        sources=[EvidenceSourceResponse.model_validate(s) for s in sources],
        task_ids=[t.task_id for t in tasks],
        max_depth=lineage["max_depth"],
        truncated=bool(lineage["truncated"]),
        diagnostics=diagnostics,
    )
