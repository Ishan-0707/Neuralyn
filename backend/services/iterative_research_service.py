"""
=========================================
Neuralyn AI
iterative_research_service.py

Phase 7 — Iterative Research & Dispute Resolution Service
Coordinates sufficiency assessment, targeted follow-up generation,
DAG iteration execution, and dispute resolution.

Author: Ishan Kumar
=========================================
"""

import json
import re
from typing import Any, Sequence
from sqlalchemy.orm import Session

from schemas.evidence_schema import (
    FactCheckFinding,
    FactCheckReport,
    SourceEvidence,
)
from schemas.sufficiency_schema import (
    EvidenceGap,
    FollowUpTaskSpec,
    IterationStateSummary,
    ResearchSufficiencyAssessment,
    SufficiencyVerdict,
)
from schemas.research_plan_schema import ResearchTaskSpec
from database import crud
from database.models import ResearchPlan, ResearchTask, ResearchTaskDependency
from orchestrator.dag_engine import DAGEngine, DAGExecutionResult, LeaseLostError
from services.provenance_service import (
    ProvenanceExecutionContext,
    ProvenanceIntegrationService,
    provenance_service as default_provenance_service,
)
from tools.llm_client import generate_structured_response, GeminiQuotaError
from services.quota_service import quota_service, QuotaExhaustedError
from utils.logger import logger
from utils.request_budget import RequestDeadlineExceeded, ensure_time_remaining


class IterativeResearchService:
    """
    Manages iterative research loops:
    1. Assesses research sufficiency across fact-check findings, critic challenges, and evidence.
    2. Plans bounded, targeted follow-up DAG tasks for identified gaps.
    3. Executes follow-up tasks via DAGEngine with execution lease preservation.
    4. Evaluates dispute resolution and compiles iteration history.
    """

    def __init__(
        self,
        max_iterations: int = 2,
        max_tasks_per_iteration: int = 3,
        dag_engine: DAGEngine | None = None,
        provenance_adapter: ProvenanceIntegrationService | None = None,
    ):
        self.max_iterations = max(1, max_iterations)
        self.max_tasks_per_iteration = max(1, max_tasks_per_iteration)
        self.dag_engine = dag_engine or DAGEngine()
        self.provenance_adapter = provenance_adapter or default_provenance_service

    def assess_research_sufficiency(
        self,
        query: str,
        fact_check_findings: Sequence[FactCheckFinding | dict[str, Any]],
        critic_output: str,
        sources: Sequence[SourceEvidence | dict[str, Any]],
        current_iteration: int = 1,
        existing_task_ids: Sequence[str] = (),
    ) -> ResearchSufficiencyAssessment:
        """
        Assesses whether the current research state is sufficient or requires targeted follow-up.
        """
        if current_iteration >= self.max_iterations:
            return ResearchSufficiencyAssessment(
                verdict="iteration_exhausted",
                is_sufficient=True,
                summary=f"Iteration limit ({self.max_iterations}) reached; synthesizing available evidence.",
                identified_gaps=[],
                follow_up_tasks=[],
                termination_reason="iteration_limit_reached",
            )

        # Normalize findings
        normalized_findings: list[FactCheckFinding] = []
        for f in fact_check_findings:
            if isinstance(f, dict):
                try:
                    normalized_findings.append(FactCheckFinding.model_validate(f))
                except Exception:
                    pass
            elif isinstance(f, FactCheckFinding):
                normalized_findings.append(f)

        supported_count = sum(1 for f in normalized_findings if f.verdict == "supported")
        conflicting_findings = [f for f in normalized_findings if f.verdict == "conflicting"]
        unsupported_findings = [f for f in normalized_findings if f.verdict == "unsupported"]
        uncertain_findings = [f for f in normalized_findings if f.verdict == "uncertain"]

        # Rule 1: If there are conflicting claims, we need dispute investigation
        if conflicting_findings:
            gaps: list[EvidenceGap] = []
            follow_ups: list[FollowUpTaskSpec] = []
            for idx, cf in enumerate(conflicting_findings[:self.max_tasks_per_iteration], start=1):
                gap_id = f"gap_conflict_{idx}"
                task_id = f"resolve_conflict_{current_iteration}_{idx}"
                # Ensure no collision with existing tasks
                while task_id in existing_task_ids:
                    task_id += "_f"

                gaps.append(
                    EvidenceGap(
                        gap_id=gap_id,
                        description=f"Conflicting evidence on claim: {cf.claim}. Rationale: {cf.rationale}",
                        unresolved_claim_id=cf.claim_id,
                        gap_type="contradiction",
                        severity="critical",
                    )
                )
                clean_query = f"{query}: {cf.claim} evidence comparison"[:1000]
                follow_ups.append(
                    FollowUpTaskSpec(
                        task_id=task_id,
                        objective=f"Investigate dispute and contradictory evidence regarding: {cf.claim}",
                        search_query=clean_query,
                        unresolved_claim_or_question=cf.claim,
                        evidence_gap_id=gap_id,
                        expected_evidence="Primary or corroborating sources resolving conflicting claims.",
                    )
                )

            return ResearchSufficiencyAssessment(
                verdict="conflicting",
                is_sufficient=False,
                summary=f"Found {len(conflicting_findings)} conflicting claim(s) requiring targeted dispute investigation.",
                identified_gaps=gaps,
                follow_up_tasks=follow_ups,
            )

        # Rule 2: If there are zero supported claims and there are unsupported/uncertain claims or critic highlighted gaps
        if supported_count == 0 and (unsupported_findings or uncertain_findings or not sources):
            gaps = []
            follow_ups = []
            unresolved = (unsupported_findings + uncertain_findings)[:self.max_tasks_per_iteration]
            if unresolved:
                for idx, uf in enumerate(unresolved, start=1):
                    gap_id = f"gap_unresolved_{idx}"
                    task_id = f"gap_fill_{current_iteration}_{idx}"
                    while task_id in existing_task_ids:
                        task_id += "_f"
                    gaps.append(
                        EvidenceGap(
                            gap_id=gap_id,
                            description=f"Missing evidence for factual claim: {uf.claim}",
                            unresolved_claim_id=uf.claim_id,
                            gap_type="missing_evidence",
                            severity="critical",
                        )
                    )
                    clean_query = f"{query}: {uf.claim}"[:1000]
                    follow_ups.append(
                        FollowUpTaskSpec(
                            task_id=task_id,
                            objective=f"Locate direct evidence to verify: {uf.claim}",
                            search_query=clean_query,
                            unresolved_claim_or_question=uf.claim,
                            evidence_gap_id=gap_id,
                            expected_evidence="Authoritative sources directly supporting or refuting the claim.",
                        )
                    )
            elif not sources:
                gap_id = "gap_no_sources"
                task_id = f"broad_discovery_{current_iteration}"
                while task_id in existing_task_ids:
                    task_id += "_f"
                gaps.append(
                    EvidenceGap(
                        gap_id=gap_id,
                        description="Zero sources found during initial discovery.",
                        gap_type="missing_evidence",
                        severity="critical",
                    )
                )
                follow_ups.append(
                    FollowUpTaskSpec(
                        task_id=task_id,
                        objective=f"Alternative source investigation for: {query}",
                        search_query=query[:1000],
                        unresolved_claim_or_question=query,
                        evidence_gap_id=gap_id,
                        expected_evidence="Any valid source addressing the core question.",
                    )
                )

            return ResearchSufficiencyAssessment(
                verdict="insufficient",
                is_sufficient=False,
                summary="Initial research did not yield supported factual findings; generating targeted gap-filling tasks.",
                identified_gaps=gaps,
                follow_up_tasks=follow_ups,
            )

        # Rule 3: Sufficient research
        return ResearchSufficiencyAssessment(
            verdict="sufficient",
            is_sufficient=True,
            summary=f"Research is sufficient with {supported_count} supported factual findings.",
            identified_gaps=[],
            follow_up_tasks=[],
            termination_reason="sufficiency_achieved",
        )

    def append_and_execute_follow_up_tasks(
        self,
        db: Session,
        session_id: str,
        plan_id: str,
        execution_id: str,
        generation: int,
        follow_up_tasks: Sequence[FollowUpTaskSpec],
        lease_seconds: int = 300,
    ) -> list[ResearchTask]:
        """
        Appends validated follow-up tasks to the existing ResearchPlan in DB
        and returns the newly created ResearchTask rows.
        """
        if not follow_up_tasks:
            return []

        # Get current max position
        existing_tasks = crud.get_research_plan_tasks(db, session_id, plan_id)
        current_max_pos = max((t.position for t in existing_tasks), default=0)
        existing_task_ids = {t.task_id for t in existing_tasks}

        created_tasks: list[ResearchTask] = []
        try:
            iter_reservation_id = quota_service.reserve(
                db=db,
                session_id=session_id,
                provider="internal",
                operation="research_iteration",
                resource_category="iteration",
                amount=1,
                execution_id=execution_id,
            )
        except QuotaExhaustedError:
            logger.warning("Research iteration quota exhausted for execution %s", execution_id)
            return []

        with db.begin_nested():
            for idx, spec in enumerate(follow_up_tasks, start=1):
                tid = spec.task_id
                if tid in existing_task_ids:
                    continue
                pos = current_max_pos + idx
                task_row = ResearchTask(
                    plan_id=plan_id,
                    task_id=tid,
                    session_id=session_id,
                    position=pos,
                    objective=spec.objective,
                    search_query=spec.search_query,
                    status="pending",
                )
                db.add(task_row)
                existing_task_ids.add(tid)
                created_tasks.append(task_row)

                # Add dependencies if specified and exist
                for dep in spec.dependencies:
                    if dep in existing_task_ids and dep != tid:
                        db.add(
                            ResearchTaskDependency(
                                session_id=session_id,
                                plan_id=plan_id,
                                task_id=tid,
                                depends_on_task_id=dep,
                            )
                        )

            quota_service.record_usage(
                db=db,
                reservation_id=iter_reservation_id,
                actual_amount=1,
            )
            db.flush()

        logger.info(
            "IterativeResearch | Appended %s follow-up tasks to plan %s",
            len(created_tasks),
            plan_id,
        )
        return created_tasks


default_iterative_research_service = IterativeResearchService()
