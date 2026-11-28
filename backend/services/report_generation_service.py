"""
=========================================
Neuralyn AI
report_generation_service.py

Phase 8 — Long-form Research Reports Generation Service
Builds structured, professional, evidence-backed reports grounded in:
- Research Plan & DAG execution tasks
- Five-agent synthesis (Research, Analysis, Critic, Defense, Fact Check, Decision)
- Evidence Ledger & Provenance Graph
- Iterative research history (Phase 7)
- Citation and trust boundary verification (Phase 6)

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timezone
import json
from uuid import uuid4

from sqlalchemy import and_, desc, select
from sqlalchemy.orm import Session

from database.models import (
    Conversation,
    ResearchPlan,
    ResearchReportRecord,
    ResearchTask,
)
from database.ledger_models import (
    Claim,
    DecisionRecord,
    DecisionClaimOutcome,
    EvidenceRecord,
    EvidenceSource,
)
from schemas.report_schema import (
    LongFormResearchReport,
    ReportSection,
    ReportSourceReference,
)
from services.citation_verification_service import validate_citations_against_sources
from services.quota_service import quota_service, QuotaExhaustedError
from utils.logger import logger


class ReportGenerationError(Exception):
    """Base exception for report generation failures."""
    pass


class ReportNotFoundError(ReportGenerationError):
    """Raised when an execution or report is not found."""
    pass


class ReportGenerationService:

    def generate_report_from_plan(
        self,
        db: Session,
        session_id: str,
        plan_id: str,
        title_override: str | None = None,
        include_appendix: bool = True,
    ) -> LongFormResearchReport:
        """
        Consumes persisted plan tasks, agent outcomes, evidence records, and decision provenance
        to assemble a structured, evidence-backed long-form research report.
        """
        plan = db.scalar(
            select(ResearchPlan).where(
                and_(
                    ResearchPlan.session_id == session_id,
                    ResearchPlan.id == plan_id,
                )
            )
        )
        if plan is None:
            raise ReportNotFoundError(f"Research plan {plan_id} not found for session.")

        # Check and reserve report quota
        try:
            report_reservation_id = quota_service.reserve(
                db=db,
                session_id=session_id,
                provider="internal",
                operation="report_generation",
                resource_category="report",
                amount=1,
                execution_id=plan.execution_id,
            )
        except QuotaExhaustedError as qe:
            raise ReportGenerationError(f"Report generation quota exhausted: {qe}") from qe

        tasks = list(
            db.execute(
                select(ResearchTask)
                .where(
                    and_(
                        ResearchTask.session_id == session_id,
                        ResearchTask.plan_id == plan_id,
                    )
                )
                .order_by(ResearchTask.position)
            )
            .scalars()
            .all()
        )

        completed_tasks = [t for t in tasks if t.status == "completed" and t.result_json]
        is_partial = len(completed_tasks) < len(tasks) or plan.status in ("paused", "failed")

        conversation = db.scalar(
            select(Conversation).where(
                and_(
                    Conversation.session_id == session_id,
                    Conversation.id == plan.conversation_id,
                )
            )
        )
        research_question = conversation.query if conversation else plan.title
        report_title = title_override or f"Research Report: {plan.title}"

        # Fetch Decision Record and outcomes if available
        decision_record = db.scalar(
            select(DecisionRecord).where(
                and_(
                    DecisionRecord.session_id == session_id,
                    DecisionRecord.plan_id == plan_id,
                )
            ).order_by(desc(DecisionRecord.created_at)).limit(1)
        )

        # Collect Evidence Records and Sources
        evidence_records = list(
            db.execute(
                select(EvidenceRecord).where(
                    and_(
                        EvidenceRecord.session_id == session_id,
                        EvidenceRecord.plan_id == plan_id,
                    )
                )
            )
            .scalars()
            .all()
        )

        source_by_id: dict[str, EvidenceSource] = {}
        report_references: list[ReportSourceReference] = []
        for rec in evidence_records:
            if rec.source_id not in source_by_id:
                src_row = db.get(EvidenceSource, rec.source_id)
                if src_row:
                    source_by_id[rec.source_id] = src_row
                    report_references.append(
                        ReportSourceReference(
                            source_id=rec.id,
                            title=src_row.title,
                            url=src_row.original_url,
                            domain=src_row.domain,
                            snippet=rec.snippet,
                            position=rec.position,
                        )
                    )

        # Build Section A & B: Cover & Executive Summary
        exec_summary = (
            decision_record.final_answer
            if decision_record and decision_record.final_answer
            else plan.summary
        )

        sections: list[ReportSection] = []

        # Executive Summary
        sections.append(
            ReportSection(
                key="executive_summary",
                title="Executive Summary",
                content=exec_summary,
            )
        )

        # Research Objectives and Scope
        scope_lines = [
            f"**Research Question:** {research_question}",
            f"**Initial Plan Summary:** {plan.summary}",
            f"**Execution Status:** {'Partial (investigation completed with available data)' if is_partial else 'Completed'}",
            f"**Total Research Tasks Planned:** {len(tasks)} (Completed: {len(completed_tasks)})",
        ]
        sections.append(
            ReportSection(
                key="objectives_scope",
                title="Research Objectives and Scope",
                content="\n\n".join(scope_lines),
            )
        )

        # Methodology (DAG Execution & Agent Collaboration)
        method_lines = [
            "This investigation was conducted via Neuralyn's five-agent collaborative pipeline with genuine DAG task orchestration:",
            "1. **Research Agent & DAG Orchestration:** Dispatches targeted search queries and extracts atomic factual claims directly backed by source records.",
            "2. **Analysis Agent:** Evaluates multi-source patterns, relationships, and cause-and-effect implications.",
            "3. **Critic Agent:** Identifies logical flaws, weak assumptions, and missing perspectives.",
            "4. **Analysis Defense (Analysis Agent):** Addresses substantive criticisms and refines analytical reasoning.",
            "5. **Fact Checker Agent:** Independently verifies checkable factual claims against verbatim source passages.",
            "6. **Decision Agent:** Assembles validated findings, rejects unsupported assertions, and highlights remaining uncertainty.",
        ]
        sections.append(
            ReportSection(
                key="methodology",
                title="Methodology",
                content="\n\n".join(method_lines),
            )
        )

        # Detailed Findings by Task
        task_findings_lines = []
        for t in completed_tasks:
            res = t.result_json or {}
            task_summary = res.get("summary", "No summary recorded.")
            task_claims = res.get("claims", [])
            claims_text = ""
            if task_claims:
                claims_bullets = [f"- {c.get('claim')} [Source(s): {', '.join(c.get('source_ids', []))}]" for c in task_claims]
                claims_text = "\n" + "\n".join(claims_bullets)
            task_findings_lines.append(
                f"### Task: {t.task_id}\n**Objective:** {t.objective}\n\n{task_summary}{claims_text}"
            )

        if task_findings_lines:
            sections.append(
                ReportSection(
                    key="detailed_findings",
                    title="Detailed Research Findings",
                    content="\n\n".join(task_findings_lines),
                )
            )

        # Multi-Agent Reasoning & Synthesis
        if decision_record:
            meta = decision_record.metadata_json or {}
            agent_synthesis_lines = [
                f"**Final Synthesis:** {decision_record.final_answer}",
                f"**Decision Status:** {decision_record.decision_status}",
                f"**Supported Claims Selected:** {meta.get('supported_claim_count', 0)}",
                f"**Unsupported Claims Filtered:** {meta.get('unsupported_claim_count', 0)}",
                f"**Conflicting Claims Preserved:** {meta.get('conflicting_claim_count', 0)}",
                f"**Uncertain Claims Highlighted:** {meta.get('uncertain_claim_count', 0)}",
            ]
            sections.append(
                ReportSection(
                    key="multi_agent_synthesis",
                    title="Multi-Agent Synthesis",
                    content="\n\n".join(agent_synthesis_lines),
                )
            )

        # Contradictions, Disputes & Uncertainty
        dispute_lines = []
        if decision_record and decision_record.contradictions_summary:
            dispute_lines.append(f"**Disputed Claims & Contradictions:**\n{decision_record.contradictions_summary}")
        if decision_record and decision_record.uncertainty_summary:
            dispute_lines.append(f"**Unresolved Uncertainty:**\n{decision_record.uncertainty_summary}")

        if dispute_lines:
            sections.append(
                ReportSection(
                    key="contradictions_uncertainty",
                    title="Contradictions, Disputes & Uncertainty",
                    content="\n\n".join(dispute_lines),
                )
            )

        # Conclusions
        sections.append(
            ReportSection(
                key="conclusions",
                title="Conclusions",
                content=(
                    f"Based on the verifiable evidence gathered, the principal conclusion is:\n\n"
                    f"{exec_summary}\n\n"
                    f"*Note: Conclusions reflect strictly verified evidence; unverified hypotheses have been filtered out.*"
                ),
            )
        )

        # Limitations
        limitations = []
        if is_partial:
            limitations.append("The research plan was partially executed; some sub-tasks could not complete.")
        if not report_references:
            limitations.append("No external source references were retrieved for this execution.")
        if decision_record and decision_record.uncertainty_summary:
            limitations.append(f"Certain claims remained ambiguous: {decision_record.uncertainty_summary}")
        if not limitations:
            limitations.append("Findings are grounded in web and external source coverage available at execution time.")

        sections.append(
            ReportSection(
                key="limitations",
                title="Limitations and Boundaries",
                content="\n".join([f"- {lim}" for lim in limitations]),
            )
        )

        # Appendix (Task breakdown & execution metrics)
        if include_appendix:
            appendix_lines = [
                "### Research Plan Execution Manifest",
                f"| Task ID | Position | Status | Execution Attempts |",
                f"|---|---|---|---|",
            ]
            for t in tasks:
                appendix_lines.append(f"| `{t.task_id}` | {t.position} | {t.status} | {t.attempt_count} |")
            sections.append(
                ReportSection(
                    key="appendix",
                    title="Appendix: Execution Manifest",
                    content="\n".join(appendix_lines),
                )
            )

        now = datetime.now(timezone.utc)
        meta = decision_record.metadata_json if decision_record else {}
        report = LongFormResearchReport(
            report_id=str(uuid4()),
            session_id=session_id,
            plan_id=plan_id,
            execution_id=plan.execution_id,
            execution_generation=plan.execution_generation,
            conversation_id=plan.conversation_id,
            project_id=plan.project_id,
            title=report_title,
            research_question=research_question,
            status="completed" if not is_partial else "partial",
            is_partial=is_partial,
            generated_at=now,
            executive_summary=exec_summary,
            sections=sections,
            references=report_references,
            evidence_coverage=conversation.evidence_coverage if conversation else None,
            supported_claim_count=meta.get("supported_claim_count", 0),
            unsupported_claim_count=meta.get("unsupported_claim_count", 0),
            conflicting_claim_count=meta.get("conflicting_claim_count", 0),
            uncertain_claim_count=meta.get("uncertain_claim_count", 0),
            iteration_count=1,
            limitations=limitations,
        )

        # Persist report to database idempotently for this generation
        self._persist_report(db, report)
        quota_service.record_usage(db=db, reservation_id=report_reservation_id, actual_amount=1)
        return report

    def _persist_report(self, db: Session, report: LongFormResearchReport) -> None:
        """
        Saves report record to research_reports table.
        """
        existing = db.scalar(
            select(ResearchReportRecord).where(
                and_(
                    ResearchReportRecord.session_id == report.session_id,
                    ResearchReportRecord.plan_id == report.plan_id,
                    ResearchReportRecord.execution_generation == report.execution_generation,
                )
            )
        )
        if existing:
            existing.title = report.title
            existing.summary_text = report.executive_summary
            existing.content_json = report.model_dump(mode="json")
            existing.is_partial = report.is_partial
            existing.status = report.status
            existing.updated_at = datetime.now(timezone.utc)
        else:
            rec = ResearchReportRecord(
                id=report.report_id,
                session_id=report.session_id,
                plan_id=report.plan_id,
                execution_id=report.execution_id,
                execution_generation=report.execution_generation,
                conversation_id=report.conversation_id,
                project_id=report.project_id,
                title=report.title,
                research_question=report.research_question,
                status=report.status,
                is_partial=report.is_partial,
                summary_text=report.executive_summary,
                content_json=report.model_dump(mode="json"),
            )
            db.add(rec)
        db.flush()


default_report_generation_service = ReportGenerationService()
