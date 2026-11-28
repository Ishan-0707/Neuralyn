"""
=========================================
Neuralyn AI
provenance_service.py

Phase 5, Stage 3 — Multi-Agent Evidence Integration
Controlled provenance integration layer coordinating Stage 1 & Stage 2
services (ledger_crud & provenance_crud) across Neuralyn's five-agent
pipeline and DAG execution lifecycle.

Author: Ishan Kumar
=========================================
"""

from dataclasses import dataclass, replace
from typing import Any, Sequence
from urllib.parse import urlsplit

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from database.ledger_crud import (
    compute_content_hash,
    compute_source_key,
    create_evidence_record,
    get_or_create_evidence_source,
)
from database.ledger_models import (
    Claim,
    ClaimRelation,
    DecisionClaimOutcome,
    DecisionRecord,
    EvidenceRecord,
    EvidenceSource,
)
from database.models import ResearchTask
from database.provenance_crud import (
    StaleExecutionError,
    assert_active_execution_lease,
    create_claim_idempotent,
    create_claim_relation,
    record_agent_challenge,
    record_analysis_defense,
    record_claim_evidence_link_fenced,
    record_decision_provenance,
    record_fact_check_verification,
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
from utils.logger import logger


# ---------------------------------------------------------------------------
# Validated Provenance Execution Context
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProvenanceExecutionContext:
    """
    Validated execution context propagated from orchestration / DAG execution
    to provenance recording operations.
    """
    session_id: str
    plan_id: str
    execution_id: str
    execution_generation: int
    task_id: str | None = None
    conversation_id: int | None = None

    def with_task(self, task_id: str) -> "ProvenanceExecutionContext":
        return replace(self, task_id=task_id)


# ---------------------------------------------------------------------------
# Structured Observability (Section 15 — no secrets or large payloads)
# ---------------------------------------------------------------------------

def _log_provenance(
    level: str,
    ctx: ProvenanceExecutionContext,
    agent: str,
    operation: str,
    outcome: str,
    failure_category: str | None = None,
    count: int | None = None,
) -> None:
    msg = (
        "Provenance | session=%s plan=%s task=%s exec=%s gen=%s "
        "agent=%s op=%s outcome=%s"
    )
    args: list[Any] = [
        ctx.session_id,
        ctx.plan_id,
        ctx.task_id or "-",
        ctx.execution_id,
        ctx.execution_generation,
        agent,
        operation,
        outcome,
    ]
    if failure_category:
        msg += " failure=%s"
        args.append(failure_category)
    if count is not None:
        msg += " count=%s"
        args.append(count)
    getattr(logger, level)(msg, *args)


def _extract_domain_safe(url: str | None) -> str | None:
    if not url or not isinstance(url, str):
        return None
    try:
        host = urlsplit(url.strip()).netloc.lower().split(":")[0]
        return host or None
    except Exception:
        return None


def _to_source_dict(item: Any) -> dict[str, Any]:
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json")
    if isinstance(item, dict):
        return item
    return {}


def _is_usable_evidence(ev: dict[str, Any]) -> bool:
    if not ev:
        return False
    snippet = str(ev.get("snippet") or ev.get("content") or "").strip()
    url = str(ev.get("url") or "").strip()
    title = str(ev.get("title") or "").strip()
    if not snippet and not url:
        return False
    if not snippet and title in ("", "Untitled source"):
        return False
    return True


def _resolve_default_task_id(
    db: Session,
    ctx: ProvenanceExecutionContext,
    fallback_claims: Sequence[Claim] | None = None,
) -> str:
    if ctx.task_id:
        return ctx.task_id
    if fallback_claims:
        return fallback_claims[0].task_id
    task_id = db.execute(
        select(ResearchTask.task_id)
        .where(
            and_(
                ResearchTask.session_id == ctx.session_id,
                ResearchTask.plan_id == ctx.plan_id,
            )
        )
        .order_by(ResearchTask.position, ResearchTask.task_id)
        .limit(1)
    ).scalar_one_or_none()
    if task_id is None:
        raise ValueError(
            f"No ResearchTask found for session='{ctx.session_id}' plan='{ctx.plan_id}'."
        )
    return task_id


def _record_evidence_observation_idempotent(
    db: Session,
    ctx: ProvenanceExecutionContext,
    task_id: str,
    source_payload: EvidenceSourceCreate,
    snippet: str,
    position: int,
    provider: str | None,
) -> EvidenceRecord:
    """
    Reuse canonical EvidenceSource and record an EvidenceRecord idempotently
    for (session_id, plan_id, task_id, execution_id, execution_generation,
    source_id, position, content_hash).
    """
    source = get_or_create_evidence_source(db, source_payload)
    content_hash = compute_content_hash(snippet)
    existing = db.execute(
        select(EvidenceRecord).where(
            and_(
                EvidenceRecord.session_id == ctx.session_id,
                EvidenceRecord.plan_id == ctx.plan_id,
                EvidenceRecord.task_id == task_id,
                EvidenceRecord.execution_id == ctx.execution_id,
                EvidenceRecord.execution_generation == ctx.execution_generation,
                EvidenceRecord.source_id == source.id,
                EvidenceRecord.position == position,
                EvidenceRecord.content_hash == content_hash,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    return create_evidence_record(
        db,
        EvidenceRecordCreate(
            session_id=ctx.session_id,
            plan_id=ctx.plan_id,
            task_id=task_id,
            source_id=source.id,
            execution_id=ctx.execution_id,
            execution_generation=ctx.execution_generation,
            snippet=snippet,
            position=position,
            provider=provider,
        ),
    )


# ---------------------------------------------------------------------------
# ProvenanceIntegrationService
# ---------------------------------------------------------------------------

class ProvenanceIntegrationService:
    """
    Coordinates fenced, idempotent, transactional provenance writes for
    Neuralyn's DAG tasks and five-agent collaborative pipeline.
    """

    def build_synthesis_lookup(
        self,
        db: Session,
        ctx: ProvenanceExecutionContext,
        research: dict[str, Any],
    ) -> tuple[dict[str, EvidenceRecord], dict[str, Claim], list[Claim]]:
        """
        Build mappings from aggregated research payload IDs (S01.., C01..)
        to persisted EvidenceRecord and Claim rows for this execution.
        """
        rec_rows = db.execute(
            select(EvidenceRecord, EvidenceSource)
            .join(EvidenceSource, EvidenceSource.id == EvidenceRecord.source_id)
            .where(
                and_(
                    EvidenceRecord.session_id == ctx.session_id,
                    EvidenceRecord.plan_id == ctx.plan_id,
                    EvidenceRecord.execution_id == ctx.execution_id,
                    EvidenceRecord.execution_generation == ctx.execution_generation,
                )
            )
            .order_by(EvidenceRecord.collected_at, EvidenceRecord.position, EvidenceRecord.id)
        ).all()

        records_by_source_key: dict[str, EvidenceRecord] = {}
        records_by_title: dict[str, EvidenceRecord] = {}
        for rec, src in rec_rows:
            records_by_source_key.setdefault(src.source_key, rec)
            records_by_title.setdefault(src.title.casefold(), rec)

        evidence_by_sid: dict[str, EvidenceRecord] = {}
        for idx, raw_src in enumerate(research.get("sources") or [], start=1):
            ev = _to_source_dict(raw_src)
            sid = str(ev.get("source_id") or f"S{idx:02d}")
            url_val = str(ev.get("url")).strip() if ev.get("url") else None
            title_val = str(ev.get("title") or "Untitled source")[:300]
            s_key, _ = compute_source_key(url_val, title_val, _extract_domain_safe(url_val))
            rec = records_by_source_key.get(s_key) or records_by_title.get(title_val.casefold())
            if rec is not None:
                evidence_by_sid[sid] = rec

        claim_rows = list(
            db.execute(
                select(Claim)
                .where(
                    and_(
                        Claim.session_id == ctx.session_id,
                        Claim.plan_id == ctx.plan_id,
                        Claim.execution_id == ctx.execution_id,
                        Claim.execution_generation == ctx.execution_generation,
                        Claim.originating_agent == "Research Agent",
                    )
                )
                .order_by(Claim.created_at, Claim.id)
            )
            .scalars()
            .all()
        )
        claims_by_task_text: dict[tuple[str, str], Claim] = {
            (c.task_id, c.claim_text.strip()): c for c in claim_rows
        }
        claims_by_ext_id: dict[str, Claim] = {}
        for idx, raw_claim in enumerate((research.get("metadata") or {}).get("claims") or [], start=1):
            if not isinstance(raw_claim, dict):
                continue
            ext_id = str(raw_claim.get("claim_id") or f"C{idx:02d}")
            tid = str(raw_claim.get("task_id") or "")
            text_val = str(raw_claim.get("claim") or "").strip()
            match = claims_by_task_text.get((tid, text_val))
            if match is None:
                match = next((c for c in claim_rows if c.claim_text.strip() == text_val), None)
            if match is not None:
                claims_by_ext_id[ext_id] = match

        for c in claim_rows:
            if c.external_claim_id and c.external_claim_id not in claims_by_ext_id:
                claims_by_ext_id[c.external_claim_id] = c

        return evidence_by_sid, claims_by_ext_id, claim_rows

    def record_research_task_provenance(
        self,
        db: Session,
        ctx: ProvenanceExecutionContext,
        task_id: str,
        task_result: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Persist Research Agent evidence observations and factual claims for a
        completed DAG task under active execution lease fencing.
        """
        task_ctx = ctx.with_task(task_id)
        if not isinstance(task_result, dict) or task_result.get("status") not in ("succeeded", "success", "partial"):
            _log_provenance("info", task_ctx, "Research Agent", "record_task", "skipped")
            return {"evidence_records": {}, "claims": {}}

        try:
            assert_active_execution_lease(
                db,
                task_ctx.session_id,
                task_ctx.plan_id,
                task_ctx.execution_id,
                task_ctx.execution_generation,
            )
            evidence_by_local_sid: dict[str, EvidenceRecord] = {}
            claims_by_ext_id: dict[str, Claim] = {}

            with db.begin_nested():
                raw_evidence = task_result.get("evidence") or []
                for idx, raw_ev in enumerate(raw_evidence, start=1):
                    ev = _to_source_dict(raw_ev)
                    if not _is_usable_evidence(ev):
                        continue
                    url_val = str(ev.get("url")).strip() if ev.get("url") else None
                    title_val = str(ev.get("title") or "Untitled source")[:300]
                    snippet_val = str(ev.get("snippet") or ev.get("content") or "")
                    position_val = int(ev.get("position") or idx)
                    score_val = ev.get("relevance_score")
                    local_sid = str(ev.get("source_id") or f"S{idx:02d}")

                    record = _record_evidence_observation_idempotent(
                        db,
                        task_ctx,
                        task_id,
                        EvidenceSourceCreate(
                            original_url=url_val,
                            title=title_val,
                            domain=_extract_domain_safe(url_val),
                            relevance_score=score_val if isinstance(score_val, (int, float)) else None,
                        ),
                        snippet_val,
                        position_val,
                        str(ev.get("provider") or "tavily"),
                    )
                    evidence_by_local_sid[local_sid] = record

                raw_claims = task_result.get("claims") or []
                for idx, raw_claim in enumerate(raw_claims, start=1):
                    if not isinstance(raw_claim, dict):
                        continue
                    claim_text = str(raw_claim.get("claim") or "").strip()
                    if not claim_text:
                        continue
                    ext_id = str(raw_claim.get("claim_id") or f"C{idx:02d}")
                    claim = create_claim_idempotent(
                        db,
                        ClaimCreate(
                            external_claim_id=ext_id,
                            idempotency_key=f"research:{task_id}:{ext_id}",
                            session_id=task_ctx.session_id,
                            plan_id=task_ctx.plan_id,
                            task_id=task_id,
                            execution_id=task_ctx.execution_id,
                            execution_generation=task_ctx.execution_generation,
                            claim_text=claim_text,
                            claim_type="factual",
                            originating_agent="Research Agent",
                        ),
                    )
                    claims_by_ext_id[ext_id] = claim

                    for sid in raw_claim.get("source_ids") or []:
                        rec = evidence_by_local_sid.get(str(sid))
                        if rec is None:
                            continue
                        record_claim_evidence_link_fenced(
                            db,
                            task_ctx.session_id,
                            task_ctx.plan_id,
                            ClaimEvidenceLinkCreate(
                                claim_id=claim.id,
                                evidence_record_id=rec.id,
                                relationship_type="supports",
                                agent_role="Research Agent",
                                execution_id=task_ctx.execution_id,
                                execution_generation=task_ctx.execution_generation,
                            ),
                            require_active_lease=False,
                            idempotent=True,
                        )

            _log_provenance(
                "info",
                task_ctx,
                "Research Agent",
                "record_task",
                "succeeded",
                count=len(evidence_by_local_sid) + len(claims_by_ext_id),
            )
            return {
                "evidence_records": evidence_by_local_sid,
                "claims": claims_by_ext_id,
            }
        except StaleExecutionError as err:
            _log_provenance(
                "warning", task_ctx, "Research Agent", "record_task", "rejected",
                failure_category=type(err).__name__,
            )
            raise
        except Exception as err:
            _log_provenance(
                "error", task_ctx, "Research Agent", "record_task", "failed",
                failure_category=type(err).__name__,
            )
            raise

    def record_analysis_provenance(
        self,
        db: Session,
        ctx: ProvenanceExecutionContext,
        analysis_result: dict[str, Any],
        research_claims: Sequence[Claim] | dict[str, Claim],
        evidence_by_source_id: dict[str, EvidenceRecord],
        default_task_id: str | None = None,
    ) -> list[Claim]:
        """
        Persist Analysis Agent analytical claims, supporting/contradicting
        evidence links, and derived_from claim relations.
        """
        research_list = (
            list(research_claims.values())
            if isinstance(research_claims, dict)
            else list(research_claims)
        )
        research_by_ext = (
            research_claims
            if isinstance(research_claims, dict)
            else {
                c.external_claim_id: c
                for c in research_list
                if c.external_claim_id
            }
        )
        task_id = default_task_id or _resolve_default_task_id(db, ctx, research_list)
        stage_ctx = ctx.with_task(task_id)
        if not isinstance(analysis_result, dict) or analysis_result.get("status") == "failed":
            _log_provenance("info", stage_ctx, "Analysis Agent", "record_analysis", "skipped")
            return []

        try:
            assert_active_execution_lease(
                db,
                stage_ctx.session_id,
                stage_ctx.plan_id,
                stage_ctx.execution_id,
                stage_ctx.execution_generation,
            )
            created: list[Claim] = []
            structured_claims = (analysis_result.get("metadata") or {}).get("claims") or []

            with db.begin_nested():
                if structured_claims:
                    for idx, item in enumerate(structured_claims, start=1):
                        if not isinstance(item, dict):
                            continue
                        text_val = str(item.get("claim") or "").strip()
                        if not text_val:
                            continue
                        ext_id = str(item.get("claim_id") or f"A{idx:02d}")
                        claim_task_id = str(item.get("task_id") or task_id)
                        claim = create_claim_idempotent(
                            db,
                            ClaimCreate(
                                external_claim_id=ext_id,
                                idempotency_key=f"analysis:{claim_task_id}:{ext_id}",
                                session_id=stage_ctx.session_id,
                                plan_id=stage_ctx.plan_id,
                                task_id=claim_task_id,
                                execution_id=stage_ctx.execution_id,
                                execution_generation=stage_ctx.execution_generation,
                                claim_text=text_val,
                                claim_type="analytical",
                                originating_agent="Analysis Agent",
                                rationale=item.get("rationale"),
                            ),
                        )
                        created.append(claim)
                        conf = item.get("confidence")
                        for sid in item.get("source_ids") or []:
                            rec = evidence_by_source_id.get(str(sid))
                            if rec is not None:
                                record_claim_evidence_link_fenced(
                                    db,
                                    stage_ctx.session_id,
                                    stage_ctx.plan_id,
                                    ClaimEvidenceLinkCreate(
                                        claim_id=claim.id,
                                        evidence_record_id=rec.id,
                                        relationship_type="supports",
                                        agent_role="Analysis Agent",
                                        confidence=conf if isinstance(conf, (int, float)) else None,
                                        execution_id=stage_ctx.execution_id,
                                        execution_generation=stage_ctx.execution_generation,
                                        rationale=item.get("rationale"),
                                    ),
                                    require_active_lease=False,
                                    idempotent=True,
                                )
                        for sid in item.get("contradicting_source_ids") or []:
                            rec = evidence_by_source_id.get(str(sid))
                            if rec is not None:
                                record_claim_evidence_link_fenced(
                                    db,
                                    stage_ctx.session_id,
                                    stage_ctx.plan_id,
                                    ClaimEvidenceLinkCreate(
                                        claim_id=claim.id,
                                        evidence_record_id=rec.id,
                                        relationship_type="contradicts",
                                        agent_role="Analysis Agent",
                                        confidence=conf if isinstance(conf, (int, float)) else None,
                                        execution_id=stage_ctx.execution_id,
                                        execution_generation=stage_ctx.execution_generation,
                                        rationale=item.get("rationale"),
                                    ),
                                    require_active_lease=False,
                                    idempotent=True,
                                )
                        for parent_ext in item.get("derived_from_claim_ids") or []:
                            parent = research_by_ext.get(str(parent_ext))
                            if parent is not None and parent.id != claim.id:
                                create_claim_relation(
                                    db,
                                    ClaimRelationCreate(
                                        session_id=stage_ctx.session_id,
                                        plan_id=stage_ctx.plan_id,
                                        execution_id=stage_ctx.execution_id,
                                        execution_generation=stage_ctx.execution_generation,
                                        source_claim_id=claim.id,
                                        target_claim_id=parent.id,
                                        relationship_type="derived_from",
                                        agent_role="Analysis Agent",
                                        rationale=item.get("rationale"),
                                        confidence=conf if isinstance(conf, (int, float)) else None,
                                    ),
                                    idempotent=True,
                                )
                else:
                    output_text = str(analysis_result.get("output") or "").strip()
                    if output_text:
                        claim = create_claim_idempotent(
                            db,
                            ClaimCreate(
                                external_claim_id="A01",
                                idempotency_key=f"analysis:{task_id}:synthesis",
                                session_id=stage_ctx.session_id,
                                plan_id=stage_ctx.plan_id,
                                task_id=task_id,
                                execution_id=stage_ctx.execution_id,
                                execution_generation=stage_ctx.execution_generation,
                                claim_text=output_text[:4000],
                                claim_type="analytical",
                                originating_agent="Analysis Agent",
                            ),
                        )
                        created.append(claim)
                        for parent in research_list[:10]:
                            if parent.id != claim.id:
                                create_claim_relation(
                                    db,
                                    ClaimRelationCreate(
                                        session_id=stage_ctx.session_id,
                                        plan_id=stage_ctx.plan_id,
                                        execution_id=stage_ctx.execution_id,
                                        execution_generation=stage_ctx.execution_generation,
                                        source_claim_id=claim.id,
                                        target_claim_id=parent.id,
                                        relationship_type="derived_from",
                                        agent_role="Analysis Agent",
                                    ),
                                    idempotent=True,
                                )

            _log_provenance(
                "info", stage_ctx, "Analysis Agent", "record_analysis", "succeeded",
                count=len(created),
            )
            return created
        except StaleExecutionError as err:
            _log_provenance(
                "warning", stage_ctx, "Analysis Agent", "record_analysis", "rejected",
                failure_category=type(err).__name__,
            )
            raise
        except Exception as err:
            _log_provenance(
                "error", stage_ctx, "Analysis Agent", "record_analysis", "failed",
                failure_category=type(err).__name__,
            )
            raise

    def record_critic_provenance(
        self,
        db: Session,
        ctx: ProvenanceExecutionContext,
        critic_result: dict[str, Any],
        target_claims: Sequence[Claim] | dict[str, Claim],
        evidence_by_source_id: dict[str, EvidenceRecord],
        default_task_id: str | None = None,
    ) -> list[tuple[Claim, ClaimRelation]]:
        """
        Persist Critic Agent challenges against target claims without mutating
        target claim verification_state.
        """
        target_list = (
            list(target_claims.values())
            if isinstance(target_claims, dict)
            else list(target_claims)
        )
        target_by_key = (
            target_claims
            if isinstance(target_claims, dict)
            else {
                (c.external_claim_id or c.id): c
                for c in target_list
            }
        )
        task_id = default_task_id or _resolve_default_task_id(db, ctx, target_list)
        stage_ctx = ctx.with_task(task_id)
        if not isinstance(critic_result, dict) or critic_result.get("status") == "failed":
            _log_provenance("info", stage_ctx, "Critic Agent", "record_critic", "skipped")
            return []
        if not target_list:
            _log_provenance("info", stage_ctx, "Critic Agent", "record_critic", "skipped_no_targets")
            return []

        try:
            assert_active_execution_lease(
                db,
                stage_ctx.session_id,
                stage_ctx.plan_id,
                stage_ctx.execution_id,
                stage_ctx.execution_generation,
            )
            challenges: list[tuple[Claim, ClaimRelation]] = []
            structured = (critic_result.get("metadata") or {}).get("challenges") or []

            with db.begin_nested():
                if structured:
                    for idx, item in enumerate(structured, start=1):
                        if not isinstance(item, dict):
                            continue
                        target_key = str(item.get("target_claim_id") or "")
                        target = target_by_key.get(target_key) or next(
                            (c for c in target_list if c.id == target_key or c.external_claim_id == target_key),
                            None,
                        )
                        if target is None:
                            continue
                        challenge_text = str(item.get("challenge") or "").strip()
                        if not challenge_text:
                            continue
                        ext_id = str(item.get("challenge_id") or f"CR{idx:02d}")
                        ev_ids = [
                            evidence_by_source_id[str(sid)].id
                            for sid in (item.get("source_ids") or [])
                            if str(sid) in evidence_by_source_id
                        ]
                        pair = record_agent_challenge(
                            db,
                            session_id=stage_ctx.session_id,
                            plan_id=stage_ctx.plan_id,
                            task_id=target.task_id,
                            execution_id=stage_ctx.execution_id,
                            execution_generation=stage_ctx.execution_generation,
                            target_claim_id=target.id,
                            challenge_text=challenge_text,
                            rationale=item.get("rationale"),
                            supporting_evidence_ids=ev_ids,
                            idempotency_key=f"critic:{target.task_id}:{ext_id}",
                        )
                        challenges.append(pair)
                else:
                    output_text = str(critic_result.get("output") or "").strip()
                    primary_target = target_list[0]
                    if output_text:
                        pair = record_agent_challenge(
                            db,
                            session_id=stage_ctx.session_id,
                            plan_id=stage_ctx.plan_id,
                            task_id=primary_target.task_id,
                            execution_id=stage_ctx.execution_id,
                            execution_generation=stage_ctx.execution_generation,
                            target_claim_id=primary_target.id,
                            challenge_text=output_text[:4000],
                            rationale="Critic Agent stage evaluation",
                            idempotency_key=f"critic:{primary_target.task_id}:{primary_target.id}:summary",
                        )
                        challenges.append(pair)

            _log_provenance(
                "info", stage_ctx, "Critic Agent", "record_critic", "succeeded",
                count=len(challenges),
            )
            return challenges
        except StaleExecutionError as err:
            _log_provenance(
                "warning", stage_ctx, "Critic Agent", "record_critic", "rejected",
                failure_category=type(err).__name__,
            )
            raise
        except Exception as err:
            _log_provenance(
                "error", stage_ctx, "Critic Agent", "record_critic", "failed",
                failure_category=type(err).__name__,
            )
            raise

    def record_analysis_defense_provenance(
        self,
        db: Session,
        ctx: ProvenanceExecutionContext,
        defense_result: dict[str, Any],
        challenge_pairs: Sequence[tuple[Claim, ClaimRelation]],
        evidence_by_source_id: dict[str, EvidenceRecord],
        default_task_id: str | None = None,
    ) -> list[tuple[Claim, ClaimRelation, ClaimRelation]]:
        """
        Persist Analysis Defense responses (attributed to 'Analysis Agent Defense'
        within the Analysis Agent) linked to Critic challenges and original claims.
        """
        task_id = default_task_id or _resolve_default_task_id(
            db, ctx, [ch for ch, _ in challenge_pairs] if challenge_pairs else None
        )
        stage_ctx = ctx.with_task(task_id)
        if not isinstance(defense_result, dict) or defense_result.get("status") == "failed":
            _log_provenance("info", stage_ctx, "Analysis Agent Defense", "record_defense", "skipped")
            return []
        if not challenge_pairs:
            _log_provenance(
                "info", stage_ctx, "Analysis Agent Defense", "record_defense", "skipped_no_challenges"
            )
            return []

        try:
            assert_active_execution_lease(
                db,
                stage_ctx.session_id,
                stage_ctx.plan_id,
                stage_ctx.execution_id,
                stage_ctx.execution_generation,
            )
            defenses: list[tuple[Claim, ClaimRelation, ClaimRelation]] = []
            structured = (defense_result.get("metadata") or {}).get("defenses") or []

            with db.begin_nested():
                if structured:
                    challenge_by_id = {ch.id: (ch, rel) for ch, rel in challenge_pairs}
                    for idx, item in enumerate(structured, start=1):
                        if not isinstance(item, dict):
                            continue
                        ch_id = str(item.get("challenge_claim_id") or "")
                        match = challenge_by_id.get(ch_id)
                        if match is None:
                            continue
                        ch_claim, ch_rel = match
                        def_text = str(item.get("defense") or "").strip()
                        if not def_text:
                            continue
                        ev_ids = [
                            evidence_by_source_id[str(sid)].id
                            for sid in (item.get("source_ids") or [])
                            if str(sid) in evidence_by_source_id
                        ]
                        res = record_analysis_defense(
                            db,
                            session_id=stage_ctx.session_id,
                            plan_id=stage_ctx.plan_id,
                            task_id=ch_claim.task_id,
                            execution_id=stage_ctx.execution_id,
                            execution_generation=stage_ctx.execution_generation,
                            challenge_claim_id=ch_claim.id,
                            challenged_claim_id=ch_rel.target_claim_id,
                            defense_text=def_text,
                            addresses_criticism=bool(item.get("addresses_criticism", True)),
                            rationale=item.get("rationale"),
                            defense_evidence_ids=ev_ids,
                            idempotency_key=f"defense:{ch_claim.task_id}:{ch_claim.id}:{idx}",
                        )
                        defenses.append(res)
                else:
                    output_text = str(defense_result.get("output") or "").strip()
                    ch_claim, ch_rel = challenge_pairs[0]
                    if output_text:
                        res = record_analysis_defense(
                            db,
                            session_id=stage_ctx.session_id,
                            plan_id=stage_ctx.plan_id,
                            task_id=ch_claim.task_id,
                            execution_id=stage_ctx.execution_id,
                            execution_generation=stage_ctx.execution_generation,
                            challenge_claim_id=ch_claim.id,
                            challenged_claim_id=ch_rel.target_claim_id,
                            defense_text=output_text[:4000],
                            addresses_criticism=True,
                            rationale="Analysis Agent Defense stage response",
                            idempotency_key=f"defense:{ch_claim.task_id}:{ch_claim.id}:summary",
                        )
                        defenses.append(res)

            _log_provenance(
                "info", stage_ctx, "Analysis Agent Defense", "record_defense", "succeeded",
                count=len(defenses),
            )
            return defenses
        except StaleExecutionError as err:
            _log_provenance(
                "warning", stage_ctx, "Analysis Agent Defense", "record_defense", "rejected",
                failure_category=type(err).__name__,
            )
            raise
        except Exception as err:
            _log_provenance(
                "error", stage_ctx, "Analysis Agent Defense", "record_defense", "failed",
                failure_category=type(err).__name__,
            )
            raise

    def record_fact_checker_provenance(
        self,
        db: Session,
        ctx: ProvenanceExecutionContext,
        fact_check_result: dict[str, Any],
        claim_lookup: dict[str, Claim],
        evidence_by_source_id: dict[str, EvidenceRecord],
        default_task_id: str | None = None,
    ) -> dict[str, Claim]:
        """
        Persist Fact Checker verification verdicts and verification evidence
        links, including any targeted verification sources (T01, T02, ...).
        """
        task_id = default_task_id or _resolve_default_task_id(
            db, ctx, list(claim_lookup.values()) if claim_lookup else None
        )
        stage_ctx = ctx.with_task(task_id)
        if not isinstance(fact_check_result, dict) or fact_check_result.get("status") == "failed":
            _log_provenance("info", stage_ctx, "Fact Checker Agent", "record_fact_check", "skipped")
            return claim_lookup

        try:
            assert_active_execution_lease(
                db,
                stage_ctx.session_id,
                stage_ctx.plan_id,
                stage_ctx.execution_id,
                stage_ctx.execution_generation,
            )
            updated_lookup = dict(claim_lookup)
            findings = (
                fact_check_result.get("findings")
                or (fact_check_result.get("metadata") or {}).get("findings")
                or []
            )

            with db.begin_nested():
                # Persist any targeted verification sources (e.g. T01, T02)
                for idx, raw_src in enumerate(fact_check_result.get("sources") or [], start=1):
                    ev = _to_source_dict(raw_src)
                    sid = str(ev.get("source_id") or "")
                    if not sid or sid in evidence_by_source_id or not _is_usable_evidence(ev):
                        continue
                    url_val = str(ev.get("url")).strip() if ev.get("url") else None
                    rec = _record_evidence_observation_idempotent(
                        db,
                        stage_ctx,
                        task_id,
                        EvidenceSourceCreate(
                            original_url=url_val,
                            title=str(ev.get("title") or "Untitled source")[:300],
                            domain=_extract_domain_safe(url_val),
                            relevance_score=ev.get("relevance_score")
                            if isinstance(ev.get("relevance_score"), (int, float))
                            else None,
                        ),
                        str(ev.get("snippet") or ev.get("content") or ""),
                        int(ev.get("position") or idx),
                        "tavily_targeted",
                    )
                    evidence_by_source_id[sid] = rec

                for raw_finding in findings:
                    finding = _to_source_dict(raw_finding)
                    ext_id = str(finding.get("claim_id") or "").strip()
                    claim_text = str(finding.get("claim") or "").strip()
                    verdict = str(finding.get("verdict") or "uncertain")
                    if verdict not in ("supported", "unsupported", "conflicting", "uncertain"):
                        verdict = "uncertain"
                    if not ext_id or not claim_text:
                        continue

                    claim = updated_lookup.get(ext_id)
                    if claim is None:
                        claim = create_claim_idempotent(
                            db,
                            ClaimCreate(
                                external_claim_id=ext_id,
                                idempotency_key=f"fact_check:{task_id}:{ext_id}",
                                session_id=stage_ctx.session_id,
                                plan_id=stage_ctx.plan_id,
                                task_id=task_id,
                                execution_id=stage_ctx.execution_id,
                                execution_generation=stage_ctx.execution_generation,
                                claim_text=claim_text,
                                claim_type="factual",
                                originating_agent="Fact Checker Agent",
                            ),
                        )
                        updated_lookup[ext_id] = claim

                    ev_ids = [
                        evidence_by_source_id[str(sid)].id
                        for sid in (finding.get("source_ids") or [])
                        if str(sid) in evidence_by_source_id
                    ]
                    updated = record_fact_check_verification(
                        db,
                        session_id=stage_ctx.session_id,
                        plan_id=stage_ctx.plan_id,
                        claim_id=claim.id,
                        execution_id=stage_ctx.execution_id,
                        execution_generation=stage_ctx.execution_generation,
                        verification_state=verdict,
                        rationale=finding.get("rationale"),
                        evidence_record_ids=ev_ids,
                    )
                    updated_lookup[ext_id] = updated

            _log_provenance(
                "info", stage_ctx, "Fact Checker Agent", "record_fact_check", "succeeded",
                count=len(findings),
            )
            return updated_lookup
        except StaleExecutionError as err:
            _log_provenance(
                "warning", stage_ctx, "Fact Checker Agent", "record_fact_check", "rejected",
                failure_category=type(err).__name__,
            )
            raise
        except Exception as err:
            _log_provenance(
                "error", stage_ctx, "Fact Checker Agent", "record_fact_check", "failed",
                failure_category=type(err).__name__,
            )
            raise

    def record_decision_stage_provenance(
        self,
        db: Session,
        ctx: ProvenanceExecutionContext,
        decision_result: dict[str, Any],
        fact_check_findings: Sequence[Any],
        claim_lookup: dict[str, Claim],
        challenge_pairs: Sequence[tuple[Claim, ClaimRelation]] = (),
    ) -> tuple[DecisionRecord, list[DecisionClaimOutcome]]:
        """
        Persist DecisionRecord and DecisionClaimOutcome rows idempotently for
        the current execution generation without mutating Claim.verification_state.
        """
        try:
            assert_active_execution_lease(
                db,
                ctx.session_id,
                ctx.plan_id,
                ctx.execution_id,
                ctx.execution_generation,
            )
            existing = db.execute(
                select(DecisionRecord).where(
                    and_(
                        DecisionRecord.session_id == ctx.session_id,
                        DecisionRecord.plan_id == ctx.plan_id,
                        DecisionRecord.execution_id == ctx.execution_id,
                        DecisionRecord.execution_generation == ctx.execution_generation,
                    )
                )
            ).scalar_one_or_none()
            if existing is not None:
                existing_outcomes = list(
                    db.execute(
                        select(DecisionClaimOutcome).where(
                            DecisionClaimOutcome.decision_id == existing.id
                        )
                    )
                    .scalars()
                    .all()
                )
                _log_provenance(
                    "info", ctx, "Decision Agent", "record_decision", "idempotent_replay",
                    count=len(existing_outcomes),
                )
                return existing, existing_outcomes

            raw_status = str(decision_result.get("status") or "success")
            decision_status = raw_status if raw_status in ("success", "partial", "failed") else "partial"
            final_answer = str(
                decision_result.get("final_answer")
                or "No final factual answer is available."
            )

            outcomes_input: list[DecisionClaimOutcomeInput] = []
            seen_claim_db_ids: set[str] = set()
            uncertainty_notes: list[str] = []
            contradiction_notes: list[str] = []

            for raw_cit in decision_result.get("claims") or []:
                cit = _to_source_dict(raw_cit)
                ext_id = str(cit.get("claim_id") or "")
                claim = claim_lookup.get(ext_id)
                if claim is None or claim.id in seen_claim_db_ids:
                    continue
                seen_claim_db_ids.add(claim.id)
                unc = cit.get("uncertainty")
                if unc:
                    uncertainty_notes.append(f"{ext_id}: {unc}")
                outcomes_input.append(
                    DecisionClaimOutcomeInput(
                        claim_id=claim.id,
                        outcome="qualified" if unc else "accepted",
                        rationale=f"Selected by Decision Agent (verdict={cit.get('verdict', 'supported')})",
                        uncertainty_note=str(unc) if unc else None,
                    )
                )

            for raw_finding in fact_check_findings:
                finding = _to_source_dict(raw_finding)
                ext_id = str(finding.get("claim_id") or "")
                claim = claim_lookup.get(ext_id)
                if claim is None or claim.id in seen_claim_db_ids:
                    continue
                seen_claim_db_ids.add(claim.id)
                verdict = str(finding.get("verdict") or "uncertain")
                rationale = str(finding.get("rationale") or "")
                if verdict == "conflicting":
                    contradiction_notes.append(f"{ext_id}: {rationale}")
                    outcome_type = "unresolved"
                elif verdict == "uncertain":
                    uncertainty_notes.append(f"{ext_id}: {rationale}")
                    outcome_type = "unresolved"
                else:
                    outcome_type = "rejected"
                outcomes_input.append(
                    DecisionClaimOutcomeInput(
                        claim_id=claim.id,
                        outcome=outcome_type,  # type: ignore[arg-type]
                        rationale=rationale or f"Not selected (fact-check verdict={verdict})",
                        uncertainty_note=rationale if outcome_type == "unresolved" else None,
                    )
                )

            decision, outcomes = record_decision_provenance(
                db,
                DecisionRecordCreate(
                    session_id=ctx.session_id,
                    plan_id=ctx.plan_id,
                    execution_id=ctx.execution_id,
                    execution_generation=ctx.execution_generation,
                    conversation_id=ctx.conversation_id,
                    final_answer=final_answer,
                    decision_status=decision_status,  # type: ignore[arg-type]
                    uncertainty_summary="; ".join(uncertainty_notes) if uncertainty_notes else None,
                    contradictions_summary="; ".join(contradiction_notes) if contradiction_notes else None,
                    metadata_json={
                        "metrics_note": decision_result.get("metrics_note"),
                        "supported_claim_count": decision_result.get("supported_claim_count"),
                        "unsupported_claim_count": decision_result.get("unsupported_claim_count"),
                        "conflicting_claim_count": decision_result.get("conflicting_claim_count"),
                        "uncertain_claim_count": decision_result.get("uncertain_claim_count"),
                        "challenge_count": len(challenge_pairs),
                    },
                    claim_outcomes=outcomes_input,
                ),
                require_active_lease=False,
            )
            _log_provenance(
                "info", ctx, "Decision Agent", "record_decision", "succeeded",
                count=len(outcomes),
            )
            return decision, outcomes
        except StaleExecutionError as err:
            _log_provenance(
                "warning", ctx, "Decision Agent", "record_decision", "rejected",
                failure_category=type(err).__name__,
            )
            raise
        except Exception as err:
            _log_provenance(
                "error", ctx, "Decision Agent", "record_decision", "failed",
                failure_category=type(err).__name__,
            )
            raise


provenance_service = ProvenanceIntegrationService()
