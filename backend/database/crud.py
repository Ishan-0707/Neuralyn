"""
=========================================
Neuralyn AI
crud.py

Database operations for conversations
and agent executions.

Author: Ishan Kumar
=========================================
"""

import hashlib
import json
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import and_, case, delete, exists, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased, selectinload

from database.models import (
    AgentRun,
    Conversation,
    Project,
    ResearchPlan,
    ResearchTask,
    ResearchTaskAttempt,
    ResearchTaskDependency,
)
from schemas.evidence_schema import SourceEvidence
from schemas.research_plan_schema import (
    ResearchPlanFallbackReason,
    ResearchPlanContent,
    ResearchPlanResponse,
    ResearchTaskAttemptSummary,
    ResearchTaskResponse,
)


GENERAL_PROJECT_NAME = "General Research"


class ResearchPlanRequestConflict(Exception):
    """Raised when a generation request identifier is reused across contexts."""


@contextmanager
def _rollback_on_error(db: Session):
    try:
        yield
    except Exception:
        db.rollback()
        raise


def _database_clock(db: Session):
    return (
        func.clock_timestamp()
        if db.get_bind().dialect.name == "postgresql"
        else func.current_timestamp()
    )


def _lease_timestamps(
    db: Session,
    lease_seconds: int,
    now: datetime | None,
):
    if now is not None:
        return now, now + timedelta(seconds=lease_seconds)
    if db.get_bind().dialect.name == "postgresql":
        started_at = func.clock_timestamp()
        return started_at, started_at + func.make_interval(
            0,
            0,
            0,
            0,
            0,
            0,
            lease_seconds,
        )
    started_at = datetime.now(timezone.utc)
    return started_at, started_at + timedelta(seconds=lease_seconds)


def _valid_lease_predicate(
    db: Session,
    execution_id: str,
    generation: int,
    now: datetime | None = None,
):
    if now is not None:
        lease_time = now
    else:
        lease_time = _database_clock(db)
    return (
        (ResearchPlan.status == "running")
        & (ResearchPlan.execution_id == execution_id)
        & (ResearchPlan.execution_generation == generation)
        & (ResearchPlan.lease_expires_at > lease_time)
    )


def _lock_active_research_execution(
    db: Session,
    session_id: str,
    plan_id: str,
    execution_id: str,
    generation: int,
    now: datetime | None = None,
) -> bool:
    result = db.execute(
        update(ResearchPlan)
        .execution_options(synchronize_session=False)
        .where(
            ResearchPlan.session_id == session_id,
            ResearchPlan.id == plan_id,
            _valid_lease_predicate(db, execution_id, generation, now),
        )
        .values(
            heartbeat_at=ResearchPlan.heartbeat_at,
            updated_at=ResearchPlan.updated_at,
        )
    )
    return result.rowcount == 1


def ensure_general_project(db: Session, session_id: str) -> Project:
    project = db.scalar(
        select(Project).where(
            Project.session_id == session_id,
            Project.name == GENERAL_PROJECT_NAME,
        )
    )
    if project is not None:
        return project

    project = Project(
        session_id=session_id,
        name=GENERAL_PROJECT_NAME,
        description="Default workspace for conversations without a selected project.",
    )
    db.add(project)
    try:
        db.commit()
        db.refresh(project)
    except Exception:
        db.rollback()
        project = db.scalar(
            select(Project).where(
                Project.session_id == session_id,
                Project.name == GENERAL_PROJECT_NAME,
            )
        )
        if project is None:
            raise
    return project


def list_projects(db: Session, session_id: str):
    ensure_general_project(db, session_id)
    return list(
        db.execute(
            select(Project, func.count(Conversation.id))
            .outerjoin(Conversation, Conversation.project_id == Project.id)
            .where(Project.session_id == session_id)
            .group_by(Project.id)
            .order_by(Project.created_at, Project.id)
        )
    )


def get_project(db: Session, session_id: str, project_id: int):
    return db.execute(
        select(Project, func.count(Conversation.id))
        .outerjoin(Conversation, Conversation.project_id == Project.id)
        .where(Project.session_id == session_id, Project.id == project_id)
        .group_by(Project.id)
    ).one_or_none()


def create_project(
    db: Session,
    session_id: str,
    name: str,
    description: str | None,
) -> Project:
    project = Project(session_id=session_id, name=name, description=description)
    db.add(project)
    try:
        db.commit()
        db.refresh(project)
    except Exception:
        db.rollback()
        raise
    return project


def delete_project(
    db: Session,
    session_id: str,
    project_id: int,
) -> int | None:
    project = db.scalar(
        select(Project).where(
            Project.session_id == session_id,
            Project.id == project_id,
        )
    )
    if project is None:
        return None
    if project.name == GENERAL_PROJECT_NAME:
        raise ValueError("The General Research project cannot be deleted.")

    general_project = ensure_general_project(db, session_id)
    conversation_count = db.scalar(
        select(func.count(Conversation.id)).where(
            Conversation.project_id == project.id,
        )
    ) or 0
    try:
        if conversation_count:
            db.execute(
                update(Conversation)
                .where(Conversation.project_id == project.id)
                .values(project_id=general_project.id)
            )
        db.delete(project)
        db.commit()
    except Exception:
        db.rollback()
        raise
    return conversation_count


def create_conversation(
    db: Session,
    session_id: str,
    project_id: int,
    query: str,
    final_answer: str | None,
    confidence: float | None,
    consensus_score: float | None
):
    """
    Creates and stores a conversation record.
    """

    conversation = Conversation(
        query=query,
        session_id=session_id,
        project_id=project_id,
        final_answer=final_answer,
        confidence=confidence,
        consensus_score=consensus_score
    )

    db.add(conversation)
    try:
        db.flush()
    except Exception:
        db.rollback()
        raise

    return conversation


def create_agent_run(
    db: Session,
    conversation_id: int,
    agent_name: str,
    output: str,
    status: str,
    confidence: float | None,
    execution_time: float | None,
    sources=None,
    metadata=None
):
    """
    Stores the execution result of one agent/stage.
    """

    normalized_sources = [
        item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        for item in (sources or [])
    ]
    agent_run = AgentRun(
        conversation_id=conversation_id,
        agent_name=agent_name,
        output=output,
        status=status,
        confidence=confidence,
        execution_time=execution_time,
        sources=normalized_sources,
        metadata_json=metadata if metadata else {}
    )

    db.add(agent_run)

    return agent_run


def save_complete_conversation(
    db: Session,
    session_id: str,
    query: str,
    pipeline_result: dict,
    project_id: int | None = None,
    conversation_id: int | None = None,
):
    """
    Saves the complete Neuralyn pipeline result.

    Stores:
    - final conversation
    - every agent execution
    """

    decision = pipeline_result.get("decision") or {}

    if project_id is None:
        project_id = ensure_general_project(db, session_id).id

    conversation = None
    if conversation_id is not None:
        conversation = get_conversation(db, session_id, conversation_id)
        if conversation is not None:
            conversation.final_answer = decision.get("final_answer")
            conversation.confidence = decision.get("confidence")
            conversation.consensus_score = decision.get("consensus_score")
            conversation.query = query
            conversation.project_id = project_id
            db.flush()

    if conversation is None:
        conversation = create_conversation(
            db=db,
            session_id=session_id,
            project_id=project_id,
            query=query,
            final_answer=decision.get("final_answer"),
            confidence=decision.get("confidence"),
            consensus_score=decision.get("consensus_score")
        )
    conversation.pipeline_execution_time = pipeline_result.get("pipeline_execution_time")
    if (
        pipeline_result.get("status", "success") != "success"
        or decision.get("status", "success") != "success"
    ):
        conversation.chroma_sync_status = "excluded"
    for field_name in (
        "evidence_coverage",
        "supported_claim_count",
        "unsupported_claim_count",
        "conflicting_claim_count",
        "uncertain_claim_count",
    ):
        default = 0 if field_name.endswith("_count") else None
        setattr(conversation, field_name, decision.get(field_name, default))

    agent_stages = [
        pipeline_result.get("research"),
        pipeline_result.get("analysis"),
        pipeline_result.get("critic"),
        pipeline_result.get("analysis_defense"),
        pipeline_result.get("fact_check")
    ]

    for stage in agent_stages:

        if not stage:
            continue

        stage_metadata = dict(stage.get("metadata") or {})
        stage_metadata["pipeline_status"] = pipeline_result.get("status", "success")

        create_agent_run(
            db=db,
            conversation_id=conversation.id,
            agent_name=stage.get(
                "agent",
                "Unknown Agent"
            ),
            output=stage.get(
                "output",
                ""
            ),
            status=stage.get("status", "success"),
            confidence=stage.get(
                "confidence"
            ),
            execution_time=stage.get(
                "execution_time"
            ),
            sources=stage.get(
                "sources",
                []
            ),
            metadata=stage_metadata
        )

    if decision:
        create_agent_run(
            db=db,
            conversation_id=conversation.id,
            agent_name="Decision Agent",
            output=decision.get("final_answer", ""),
            status=decision.get("status", "success"),
            confidence=decision.get("confidence"),
            execution_time=decision.get("execution_time"),
            sources=[],
            metadata={
                "pipeline_status": pipeline_result.get("status", "success"),
                "metrics_note": decision.get("metrics_note"),
                "consensus_score": decision.get("consensus_score"),
                "agent_confidences": decision.get("agent_confidences", {}),
                "claims": decision.get("claims", []),
                "evidence_coverage": decision.get("evidence_coverage"),
                "supported_claim_count": decision.get("supported_claim_count", 0),
                "unsupported_claim_count": decision.get("unsupported_claim_count", 0),
                "conflicting_claim_count": decision.get("conflicting_claim_count", 0),
                "uncertain_claim_count": decision.get("uncertain_claim_count", 0),
                "score_note": decision.get("score_note"),
            },
        )

    try:
        db.commit()
        db.refresh(conversation)
    except Exception:
        db.rollback()
        raise

    return conversation


def set_chroma_sync_status(
    db: Session,
    conversation_id: int,
    session_id: str,
    sync_status: str,
    error: str | None = None,
):
    if sync_status not in {"pending", "failed", "synced", "excluded"}:
        raise ValueError("Unsupported Chroma synchronization state.")
    conversation = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.session_id == session_id,
        )
    )
    if conversation is None:
        return False
    conversation.chroma_sync_status = sync_status
    conversation.chroma_sync_error = error[:1000] if error else None
    if sync_status in {"synced", "failed"}:
        conversation.chroma_sync_attempts += 1
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    return True


def list_chroma_sync_failures(db: Session, session_id: str, limit: int = 25):
    return list(db.scalars(
        select(Conversation)
        .where(
            Conversation.session_id == session_id,
            Conversation.chroma_sync_status.in_(["pending", "failed"]),
        )
        .order_by(Conversation.created_at.asc(), Conversation.id.asc())
        .limit(limit)
    ))


def list_conversations(
    db: Session,
    session_id: str,
    limit: int = 50,
    offset: int = 0,
    project_id: int | None = None,
):
    statement = (
        select(Conversation)
        .options(selectinload(Conversation.agent_runs))
        .where(Conversation.session_id == session_id)
    )
    if project_id is not None:
        statement = statement.where(Conversation.project_id == project_id)
    return list(
        db.scalars(
            statement
            .order_by(Conversation.created_at.desc(), Conversation.id.desc())
            .limit(limit)
            .offset(offset)
        )
    )


def get_conversation(db: Session, session_id: str, conversation_id: int):
    return db.scalar(
        select(Conversation)
        .options(selectinload(Conversation.agent_runs))
        .where(
            Conversation.id == conversation_id,
            Conversation.session_id == session_id
        )
    )


def delete_conversation(db: Session, session_id: str, conversation_id: int) -> bool:
    conversation = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.session_id == session_id
        )
    )
    if conversation is None:
        return False
    db.delete(conversation)
    try:
        db.commit()
    except Exception:
        db.rollback()
        retained = db.scalar(select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.session_id == session_id,
        ))
        if retained is not None:
            retained.chroma_sync_status = "excluded"
            retained.chroma_sync_error = "Memory was deleted, but SQL history deletion failed."
            db.commit()
        raise
    return True


def get_session_analytics(
    db: Session,
    session_id: str,
    project_id: int | None = None,
):
    conversation_filter = [Conversation.session_id == session_id]
    if project_id is not None:
        conversation_filter.append(Conversation.project_id == project_id)
    result = db.execute(
        select(
            func.count(Conversation.id),
            func.avg(Conversation.pipeline_execution_time),
        ).where(*conversation_filter)
    ).one()
    return {
        "total_conversations": result[0],
        "average_pipeline_time": round(result[1], 3) if result[1] is not None else None,
        "average_score": None,
        "total_supported_claims": db.scalar(
            select(func.coalesce(func.sum(Conversation.supported_claim_count), 0))
            .where(*conversation_filter)
        ),
        "total_uncertain_claims": db.scalar(
            select(func.coalesce(func.sum(Conversation.uncertain_claim_count), 0))
            .where(*conversation_filter)
        ),
    }


def get_agent_analytics(
    db: Session,
    session_id: str,
    project_id: int | None = None,
):
    conversation_filter = [Conversation.session_id == session_id]
    if project_id is not None:
        conversation_filter.append(Conversation.project_id == project_id)
    rows = db.execute(
        select(
            AgentRun.agent_name,
            func.count(AgentRun.id),
            func.avg(AgentRun.execution_time),
            func.sum(case((AgentRun.status == "success", 1), else_=0)),
            func.sum(case((AgentRun.status == "partial", 1), else_=0)),
            func.sum(case((AgentRun.status == "failed", 1), else_=0)),
        )
        .join(Conversation)
        .where(*conversation_filter)
        .group_by(AgentRun.agent_name)
        .order_by(AgentRun.agent_name)
    ).all()
    return [
        {
            "agent": row[0],
            "runs": row[1],
            "average_execution_time": round(row[2], 3) if row[2] is not None else None,
            "success_runs": row[3],
            "partial_runs": row[4],
            "failed_runs": row[5],
        }
        for row in rows
    ]


def _research_plan_content_digest(content: ResearchPlanContent) -> str:
    canonical_content = json.dumps(
        content.model_dump(mode="json"),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical_content.encode("utf-8")).hexdigest()


def _insert_research_plan_tasks(
    db: Session,
    session_id: str,
    plan_id: str,
    content: ResearchPlanContent,
) -> None:
    with _rollback_on_error(db):
        for position, task in enumerate(content.tasks):
            db.add(
                ResearchTask(
                    session_id=session_id,
                    plan_id=plan_id,
                    task_id=task.task_id,
                    position=position,
                    objective=task.objective,
                    search_query=task.search_query,
                )
            )
        db.flush()
        for task in content.tasks:
            for dependency_id in task.dependencies:
                db.add(
                    ResearchTaskDependency(
                        session_id=session_id,
                        plan_id=plan_id,
                        task_id=task.task_id,
                        depends_on_task_id=dependency_id,
                    )
                )


def canonical_generation_request_id(value: str | UUID | None) -> str:
    if value is None:
        raise ValueError("Generation request identifier must be a UUID.")
    if isinstance(value, UUID):
        return str(value).lower()
    value_str = str(value).strip()
    if not re.fullmatch(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        value_str,
    ):
        raise ValueError("Generation request identifier must be a UUID.")
    try:
        parsed = UUID(value_str)
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError("Generation request identifier must be a UUID.") from exc
    return str(parsed).lower()


def research_plan_request_id_used_by_other_session(
    db: Session,
    session_id: str,
    generation_request_id: str,
) -> bool:
    canonical_id = canonical_generation_request_id(generation_request_id)
    return db.scalar(
        select(ResearchPlan.id)
        .where(
            func.lower(ResearchPlan.generation_request_id) == canonical_id,
            ResearchPlan.session_id != session_id,
        )
        .limit(1)
    ) is not None


def create_research_plan(
    db: Session,
    session_id: str,
    conversation_id: int,
    content: ResearchPlanContent,
    generation_request_id: str | None = None,
    fallback_reason: ResearchPlanFallbackReason | None = None,
) -> ResearchPlan | None:
    """Create one review plan per conversation, returning an existing active plan."""
    request_id = (
        canonical_generation_request_id(generation_request_id)
        if generation_request_id is not None
        else str(uuid4())
    )
    try:
        with _rollback_on_error(db):
            db.execute(
                update(Conversation)
                .where(
                    Conversation.id == conversation_id,
                    Conversation.session_id == session_id,
                )
                .values(project_id=Conversation.project_id)
            )
            conversation = db.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.session_id == session_id,
                )
            )
            if conversation is None:
                db.rollback()
                return None

            existing_request = get_research_plan_by_request_id(
                db,
                session_id,
                request_id,
            )
            if existing_request is not None:
                if existing_request.conversation_id != conversation_id:
                    raise ResearchPlanRequestConflict
                db.rollback()
                return get_research_plan_by_request_id(db, session_id, request_id)

            request_in_other_session = research_plan_request_id_used_by_other_session(
                db,
                session_id,
                request_id,
            )
            if request_in_other_session:
                raise ResearchPlanRequestConflict

            existing_active = get_active_research_plan(
                db,
                session_id,
                conversation_id,
            )
            if existing_active is not None:
                db.commit()
                db.refresh(existing_active)
                return existing_active

            plan = ResearchPlan(
                session_id=session_id,
                conversation_id=conversation.id,
                project_id=conversation.project_id,
                title=content.title,
                summary=content.summary,
                generation_request_id=request_id,
                generation_fallback=fallback_reason is not None,
                fallback_reason=fallback_reason,
                content_digest=_research_plan_content_digest(content),
            )
            db.add(plan)
            db.flush()
            _insert_research_plan_tasks(db, session_id, plan.id, content)
            db.commit()
            db.refresh(plan)
        return plan
    except IntegrityError:
        db.rollback()
        existing_request = get_research_plan_by_request_id(db, session_id, request_id)
        if existing_request is not None:
            if existing_request.conversation_id != conversation_id:
                raise ResearchPlanRequestConflict from None
            return existing_request

        request_in_other_session = research_plan_request_id_used_by_other_session(
            db,
            session_id,
            request_id,
        )
        if request_in_other_session:
            raise ResearchPlanRequestConflict from None
        raise


def get_research_plan_by_request_id(
    db: Session,
    session_id: str,
    generation_request_id: str,
) -> ResearchPlan | None:
    canonical_id = canonical_generation_request_id(generation_request_id)
    return db.scalar(
        select(ResearchPlan).where(
            ResearchPlan.session_id == session_id,
            func.lower(ResearchPlan.generation_request_id) == canonical_id,
        )
    )


def get_active_research_plan(
    db: Session,
    session_id: str,
    conversation_id: int,
) -> ResearchPlan | None:
    return db.scalar(
        select(ResearchPlan)
        .where(
            ResearchPlan.session_id == session_id,
            ResearchPlan.conversation_id == conversation_id,
            ResearchPlan.status.in_(("draft", "approved")),
        )
        .order_by(ResearchPlan.updated_at.desc(), ResearchPlan.id.desc())
        .limit(1)
    )


def get_research_plan(
    db: Session,
    session_id: str,
    plan_id: str,
) -> ResearchPlan | None:
    return db.scalar(
        select(ResearchPlan).where(
            ResearchPlan.session_id == session_id,
            ResearchPlan.id == plan_id,
        )
    )


def _derive_task_execution_state(
    task: ResearchTask,
    dependencies: list[str],
    tasks_by_id: dict[str, ResearchTask],
) -> tuple[str, list[str], str]:
    error_msg = task.error_message or ""
    if task.status == "failed" and error_msg.startswith("Blocked by failed upstream dependency:"):
        blocked_by = [
            dep for dep in dependencies
            if dep in tasks_by_id and tasks_by_id[dep].status == "failed"
        ]
        if not blocked_by:
            suffix = error_msg.split(":", 1)[1].rstrip(".").strip()
            blocked_by = [item.strip() for item in suffix.split(",") if item.strip()]
        return "blocked", blocked_by, "blocked"
    if task.status == "completed":
        outcome = "succeeded"
        if isinstance(task.result_json, dict) and task.result_json.get("status"):
            outcome = str(task.result_json["status"])
        return "completed", [], outcome
    return task.status, [], task.status


def get_research_plan_response(
    db: Session,
    session_id: str,
    plan_id: str,
) -> ResearchPlanResponse | None:
    plan = get_research_plan(db, session_id, plan_id)
    if plan is None:
        return None

    tasks = list(
        db.scalars(
            select(ResearchTask)
            .where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
            )
            .order_by(ResearchTask.position, ResearchTask.task_id)
        )
    )
    dependencies_by_task = {task.task_id: [] for task in tasks}
    for task_id, dependency_id in db.execute(
        select(
            ResearchTaskDependency.task_id,
            ResearchTaskDependency.depends_on_task_id,
        ).where(
            ResearchTaskDependency.session_id == session_id,
            ResearchTaskDependency.plan_id == plan_id,
        )
    ):
        dependencies_by_task[task_id].append(dependency_id)

    attempts_by_task: dict[str, list[ResearchTaskAttemptSummary]] = {
        task.task_id: [] for task in tasks
    }
    for attempt in db.scalars(
        select(ResearchTaskAttempt)
        .where(
            ResearchTaskAttempt.session_id == session_id,
            ResearchTaskAttempt.plan_id == plan_id,
        )
        .order_by(ResearchTaskAttempt.attempt_number, ResearchTaskAttempt.id)
    ):
        provider_ops: list[dict] = []
        if isinstance(attempt.response_json, dict):
            raw_ops = attempt.response_json.get("provider_operations")
            if isinstance(raw_ops, list):
                provider_ops = [dict(op) for op in raw_ops if isinstance(op, dict)]
        attempts_by_task.setdefault(attempt.task_id, []).append(
            ResearchTaskAttemptSummary(
                attempt_number=attempt.attempt_number,
                execution_generation=attempt.execution_generation,
                provider=attempt.provider,
                status=attempt.status,
                outcome_unknown=attempt.outcome_unknown,
                error_code=attempt.error_code,
                provider_operations=provider_ops,
                started_at=attempt.started_at,
                completed_at=attempt.completed_at,
            )
        )

    tasks_by_id = {task.task_id: task for task in tasks}
    task_responses = []
    for task in tasks:
        deps = dependencies_by_task[task.task_id]
        exec_state, blocked_by, outcome_status = _derive_task_execution_state(
            task, deps, tasks_by_id
        )
        task_responses.append(
            ResearchTaskResponse(
                task_id=task.task_id,
                position=task.position,
                objective=task.objective,
                search_query=task.search_query,
                dependencies=deps,
                status=task.status,
                execution_state=exec_state,
                blocked_by=blocked_by,
                outcome_status=outcome_status,
                attempt_count=task.attempt_count,
                attempts=attempts_by_task[task.task_id],
                result=task.result_json,
                error_message=task.error_message,
            )
        )

    return ResearchPlanResponse(
        plan_id=plan.id,
        conversation_id=plan.conversation_id,
        project_id=plan.project_id,
        estimated_steps=len(tasks),
        title=plan.title,
        summary=plan.summary,
        version=plan.version,
        status=plan.status,
        approved_version=plan.approved_version,
        execution_id=plan.execution_id,
        execution_generation=plan.execution_generation,
        last_error=plan.last_error,
        generation_fallback=plan.generation_fallback,
        fallback_reason=plan.fallback_reason,
        generation_warning=(
            "The planner response could not be validated. This is a one-task fallback; "
            "review it before approval."
            if plan.generation_fallback
            else None
        ),
        created_at=plan.created_at,
        updated_at=plan.updated_at,
        tasks=task_responses,
    )


def get_research_plan_execution_summary(
    db: Session,
    session_id: str,
    plan_id: str,
    execution_id: str | None = None,
) -> dict | None:
    plan_resp = get_research_plan_response(db, session_id, plan_id)
    if plan_resp is None:
        return None
    payload = plan_resp.model_dump(mode="json")
    tasks_data = payload["tasks"]
    return {
        "plan_id": payload["plan_id"],
        "execution_id": payload["execution_id"] or execution_id,
        "execution_generation": payload["execution_generation"],
        "plan_status": payload["status"],
        "last_error": payload["last_error"],
        "completed_tasks": [t["task_id"] for t in tasks_data if t["execution_state"] == "completed"],
        "failed_tasks": [t["task_id"] for t in tasks_data if t["execution_state"] == "failed"],
        "blocked_tasks": [t["task_id"] for t in tasks_data if t["execution_state"] == "blocked"],
        "pending_tasks": [t["task_id"] for t in tasks_data if t["execution_state"] == "pending"],
        "running_tasks": [t["task_id"] for t in tasks_data if t["execution_state"] == "running"],
        "tasks": tasks_data,
    }


def get_research_plan_tasks(
    db: Session,
    session_id: str,
    plan_id: str,
) -> list[ResearchTask]:
    tasks = list(
        db.scalars(
            select(ResearchTask)
            .where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
            )
            .order_by(ResearchTask.position, ResearchTask.task_id)
        )
    )
    dependencies_by_task = {task.task_id: [] for task in tasks}
    for task_id, dependency_id in db.execute(
        select(
            ResearchTaskDependency.task_id,
            ResearchTaskDependency.depends_on_task_id,
        ).where(
            ResearchTaskDependency.session_id == session_id,
            ResearchTaskDependency.plan_id == plan_id,
        )
    ):
        dependencies_by_task[task_id].append(dependency_id)

    task_map = {t.task_id: t for t in tasks}
    visited: set[str] = set()
    visiting: set[str] = set()
    sorted_tasks: list[ResearchTask] = []

    def visit(tid: str) -> None:
        if tid in visited:
            return
        if tid in visiting:
            return
        visiting.add(tid)
        for dep in dependencies_by_task.get(tid, []):
            if dep in task_map:
                visit(dep)
        visiting.remove(tid)
        visited.add(tid)
        if tid in task_map:
            sorted_tasks.append(task_map[tid])

    for t in tasks:
        visit(t.task_id)
    return sorted_tasks


def get_latest_research_plan_response(
    db: Session,
    session_id: str,
    conversation_id: int,
) -> ResearchPlanResponse | None:
    plan_id = db.scalar(
        select(ResearchPlan.id)
        .where(
            ResearchPlan.session_id == session_id,
            ResearchPlan.conversation_id == conversation_id,
        )
        .order_by(
            ResearchPlan.updated_at.desc(),
            ResearchPlan.created_at.desc(),
            ResearchPlan.id.desc(),
        )
        .limit(1)
    )
    if plan_id is None:
        return None
    return get_research_plan_response(db, session_id, plan_id)


def update_research_plan(
    db: Session,
    session_id: str,
    plan_id: str,
    expected_version: int,
    content: ResearchPlanContent,
    generation_request_id: str | None = None,
    fallback_reason: ResearchPlanFallbackReason | None = None,
) -> bool:
    with _rollback_on_error(db):
        values = {
            "title": content.title,
            "summary": content.summary,
            "content_digest": _research_plan_content_digest(content),
            "version": ResearchPlan.version + 1,
            "status": "draft",
            "approved_version": None,
            "approved_digest": None,
            "updated_at": datetime.now(timezone.utc),
        }
        if generation_request_id is not None:
            values["generation_request_id"] = canonical_generation_request_id(generation_request_id)
            values["generation_fallback"] = fallback_reason is not None
            values["fallback_reason"] = fallback_reason
        result = db.execute(
            update(ResearchPlan)
            .execution_options(synchronize_session=False)
            .where(
                ResearchPlan.session_id == session_id,
                ResearchPlan.id == plan_id,
                ResearchPlan.version == expected_version,
                ResearchPlan.status.in_(("draft", "approved")),
            )
            .values(**values)
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.execute(
            delete(ResearchTaskDependency).where(
                ResearchTaskDependency.session_id == session_id,
                ResearchTaskDependency.plan_id == plan_id,
            )
        )
        db.execute(
            delete(ResearchTask).where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
            )
        )
        _insert_research_plan_tasks(db, session_id, plan_id, content)
        db.commit()
    return True


def approve_research_plan(
    db: Session,
    session_id: str,
    plan_id: str,
    expected_version: int,
) -> bool:
    with _rollback_on_error(db):
        result = db.execute(
            update(ResearchPlan)
            .execution_options(synchronize_session=False)
            .where(
                ResearchPlan.session_id == session_id,
                ResearchPlan.id == plan_id,
                ResearchPlan.version == expected_version,
                ResearchPlan.status == "draft",
                ResearchPlan.content_digest.is_not(None),
            )
            .values(
                status="approved",
                approved_version=ResearchPlan.version,
                approved_digest=ResearchPlan.content_digest,
                updated_at=datetime.now(timezone.utc),
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.commit()
    return True


def claim_research_plan_execution(
    db: Session,
    session_id: str,
    plan_id: str,
    expected_version: int,
    execution_id: str,
    lease_seconds: int = 60,
    now: datetime | None = None,
) -> int | None:
    if lease_seconds < 1:
        raise ValueError("Execution leases must last at least one second.")
    try:
        UUID(execution_id)
    except ValueError as exc:
        raise ValueError("Execution identifier must be a UUID.") from exc

    lease_started_at, lease_expires_at = _lease_timestamps(db, lease_seconds, now)
    claim_time = lease_started_at
    claimable = (
        ResearchPlan.status.in_(("approved", "paused", "failed"))
        | (
            (ResearchPlan.status == "running")
            & ResearchPlan.lease_expires_at.is_not(None)
            & (ResearchPlan.lease_expires_at <= claim_time)
        )
    )
    with _rollback_on_error(db):
        result = db.execute(
            update(ResearchPlan)
            .execution_options(synchronize_session=False)
            .where(
                ResearchPlan.session_id == session_id,
                ResearchPlan.id == plan_id,
                ResearchPlan.version == expected_version,
                ResearchPlan.approved_version == expected_version,
                ResearchPlan.approved_digest == ResearchPlan.content_digest,
                claimable,
            )
            .values(
                status="running",
                execution_id=execution_id,
                execution_generation=ResearchPlan.execution_generation + 1,
                lease_expires_at=lease_expires_at,
                heartbeat_at=lease_started_at,
                pause_requested=False,
                last_error=None,
                updated_at=lease_started_at,
            )
            .returning(ResearchPlan.execution_generation)
        )
        claimed_generation = result.scalar_one_or_none()
        if claimed_generation is None:
            db.rollback()
            return None
        previous_generation = claimed_generation - 1
        db.execute(
            update(ResearchTaskAttempt)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTaskAttempt.session_id == session_id,
                ResearchTaskAttempt.plan_id == plan_id,
                ResearchTaskAttempt.execution_generation == previous_generation,
                ResearchTaskAttempt.status == "started",
            )
            .values(
                status="interrupted",
                outcome_unknown=True,
                error_code="execution_reclaimed",
                completed_at=lease_started_at,
            )
        )
        db.execute(
            update(ResearchTask)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
                (
                    (ResearchTask.execution_generation == previous_generation)
                    & (ResearchTask.status == "running")
                )
                | (ResearchTask.status == "failed"),
            )
            .values(
                status="pending",
                execution_id=None,
                execution_generation=None,
                error_message=None,
                result_json=None,
                updated_at=lease_started_at,
            )
        )
        db.commit()
    return claimed_generation


def renew_research_plan_lease(
    db: Session,
    session_id: str,
    plan_id: str,
    execution_id: str,
    generation: int,
    lease_seconds: int = 60,
    now: datetime | None = None,
) -> bool:
    if lease_seconds < 1:
        raise ValueError("Execution leases must last at least one second.")
    lease_renewed_at, lease_expires_at = _lease_timestamps(
        db,
        lease_seconds,
        now,
    )
    with _rollback_on_error(db):
        result = db.execute(
            update(ResearchPlan)
            .execution_options(synchronize_session=False)
            .where(
                ResearchPlan.session_id == session_id,
                ResearchPlan.id == plan_id,
                _valid_lease_predicate(db, execution_id, generation, now),
            )
            .values(
                lease_expires_at=lease_expires_at,
                heartbeat_at=lease_renewed_at,
                updated_at=lease_renewed_at,
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.commit()
    return True


def request_research_plan_pause(
    db: Session,
    session_id: str,
    plan_id: str,
) -> bool:
    with _rollback_on_error(db):
        result = db.execute(
            update(ResearchPlan)
            .execution_options(synchronize_session=False)
            .where(
                ResearchPlan.session_id == session_id,
                ResearchPlan.id == plan_id,
                ResearchPlan.status == "running",
                ResearchPlan.lease_expires_at > _database_clock(db),
            )
            .values(
                pause_requested=True,
                updated_at=datetime.now(timezone.utc),
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.commit()
    return True


def transition_research_plan_execution(
    db: Session,
    session_id: str,
    plan_id: str,
    execution_id: str,
    generation: int,
    target_status: str,
    error: str | None = None,
    now: datetime | None = None,
) -> bool:
    if target_status not in {"paused", "completed", "failed"}:
        raise ValueError("Unsupported execution state transition.")

    predicates = [
        ResearchPlan.session_id == session_id,
        ResearchPlan.id == plan_id,
        _valid_lease_predicate(db, execution_id, generation, now),
    ]
    if target_status == "paused":
        predicates.append(ResearchPlan.pause_requested.is_(True))
    if target_status == "completed":
        has_tasks = exists(
            select(ResearchTask.task_id).where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
            )
        )
        incomplete_tasks = exists(
            select(ResearchTask.task_id).where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
                ResearchTask.status != "completed",
            )
        )
        predicates.extend((has_tasks, ~incomplete_tasks))

    finished_at = now or datetime.now(timezone.utc)
    with _rollback_on_error(db):
        result = db.execute(
            update(ResearchPlan)
            .execution_options(synchronize_session=False)
            .where(*predicates)
            .values(
                status=target_status,
                execution_id=None,
                lease_expires_at=None,
                heartbeat_at=None,
                pause_requested=False,
                last_error=error[:4000] if error else None,
                updated_at=finished_at,
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False

        if target_status in {"paused", "failed"}:
            db.execute(
                update(ResearchTaskAttempt)
                .execution_options(synchronize_session=False)
                .where(
                    ResearchTaskAttempt.session_id == session_id,
                    ResearchTaskAttempt.plan_id == plan_id,
                    ResearchTaskAttempt.execution_id == execution_id,
                    ResearchTaskAttempt.execution_generation == generation,
                    ResearchTaskAttempt.status == "started",
                )
                .values(
                    status="interrupted",
                    outcome_unknown=True,
                    error_code="execution_stopped",
                    completed_at=finished_at,
                )
            )
            db.execute(
                update(ResearchTask)
                .execution_options(synchronize_session=False)
                .where(
                    ResearchTask.session_id == session_id,
                    ResearchTask.plan_id == plan_id,
                    ResearchTask.execution_id == execution_id,
                    ResearchTask.execution_generation == generation,
                    ResearchTask.status == "running",
                )
                .values(
                    status="pending" if target_status == "paused" else "failed",
                    execution_id=None,
                    execution_generation=None,
                    error_message=(
                        error[:4000]
                        if target_status == "failed" and error
                        else "Execution paused; provider outcome may be unknown."
                        if target_status == "paused"
                        else "Execution failed before task completion."
                    ),
                    updated_at=finished_at,
                )
            )
        db.commit()
    return True


def _active_research_execution(
    db: Session,
    session_id: str,
    plan_id: str,
    execution_id: str,
    generation: int,
    now: datetime | None = None,
):
    return exists(
        select(1).select_from(ResearchPlan).where(
            ResearchPlan.session_id == session_id,
            ResearchPlan.id == plan_id,
            _valid_lease_predicate(db, execution_id, generation, now),
        )
    )


def start_research_task(
    db: Session,
    session_id: str,
    plan_id: str,
    task_id: str,
    execution_id: str,
    generation: int,
    now: datetime | None = None,
) -> bool:
    dependency_task = aliased(ResearchTask)
    unmet_dependency = exists(
        select(1)
        .select_from(ResearchTaskDependency)
        .join(
            dependency_task,
            and_(
                dependency_task.session_id == ResearchTaskDependency.session_id,
                dependency_task.plan_id == ResearchTaskDependency.plan_id,
                dependency_task.task_id
                == ResearchTaskDependency.depends_on_task_id,
            ),
        )
        .where(
            ResearchTaskDependency.session_id == ResearchTask.session_id,
            ResearchTaskDependency.plan_id == ResearchTask.plan_id,
            ResearchTaskDependency.task_id == ResearchTask.task_id,
            dependency_task.status != "completed",
        )
    )
    with _rollback_on_error(db):
        if not _lock_active_research_execution(
            db,
            session_id,
            plan_id,
            execution_id,
            generation,
            now,
        ):
            db.rollback()
            return False
        result = db.execute(
            update(ResearchTask)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
                ResearchTask.task_id == task_id,
                ResearchTask.status == "pending",
                ~unmet_dependency,
                _active_research_execution(
                    db,
                    session_id,
                    plan_id,
                    execution_id,
                    generation,
                    now,
                ),
            )
            .values(
                status="running",
                execution_id=execution_id,
                execution_generation=generation,
                error_message=None,
                updated_at=datetime.now(timezone.utc),
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.commit()
    return True


def _validated_task_result(
    task_id: str,
    result_json: dict,
) -> dict:
    if (
        not isinstance(result_json, dict)
        or result_json.get("status") not in {"succeeded", "no_evidence"}
        or not isinstance(result_json.get("evidence"), list)
        or (result_json.get("status") == "succeeded" and not result_json["evidence"])
        or (result_json.get("status") == "no_evidence" and len(result_json["evidence"]) > 0)
    ):
        raise ValueError(
            "A completed task requires persisted successful evidence output or an explicit empty evidence result."
        )

    result_task_id = result_json.get("task_id")
    if result_task_id is not None and result_task_id != task_id:
        raise ValueError("Evidence result task_id does not match the task.")

    seen_source_ids: set[str] = set()
    for source in result_json["evidence"]:
        if not isinstance(source, dict):
            raise ValueError("Each evidence source must be an object.")
        source_id = source.get("source_id")
        title = source.get("title")
        url = source.get("url")
        if (
            not isinstance(source_id, str)
            or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", source_id) is None
            or source_id.casefold() == "legacy"
        ):
            raise ValueError("Each evidence source requires a valid source_id.")
        if source_id in seen_source_ids:
            raise ValueError("Evidence source_id values must be unique per task.")
        seen_source_ids.add(source_id)
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Each evidence source requires a non-empty title.")
        try:
            SourceEvidence.model_validate(source)
        except ValueError as exc:
            raise ValueError("Evidence source metadata is invalid.") from exc

    validated_result = dict(result_json)
    validated_result["task_id"] = task_id
    validated_result["evidence"] = [dict(source) for source in result_json["evidence"]]
    return validated_result


def complete_research_task(
    db: Session,
    session_id: str,
    plan_id: str,
    task_id: str,
    execution_id: str,
    generation: int,
    result_json: dict,
    now: datetime | None = None,
) -> bool:
    validated_result = _validated_task_result(task_id, result_json)
    with _rollback_on_error(db):
        if not _lock_active_research_execution(
            db,
            session_id,
            plan_id,
            execution_id,
            generation,
            now,
        ):
            db.rollback()
            return False
        result = db.execute(
            update(ResearchTask)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
                ResearchTask.task_id == task_id,
                ResearchTask.status == "running",
                ResearchTask.execution_id == execution_id,
                ResearchTask.execution_generation == generation,
                ~exists(
                    select(ResearchTaskAttempt.id).where(
                        ResearchTaskAttempt.session_id == session_id,
                        ResearchTaskAttempt.plan_id == plan_id,
                        ResearchTaskAttempt.task_id == task_id,
                        ResearchTaskAttempt.execution_id == execution_id,
                        ResearchTaskAttempt.execution_generation == generation,
                        ResearchTaskAttempt.status == "started",
                    )
                ),
                _active_research_execution(
                    db,
                    session_id,
                    plan_id,
                    execution_id,
                    generation,
                    now,
                ),
            )
            .values(
                status="completed",
                result_json=validated_result,
                error_message=None,
                execution_id=None,
                execution_generation=None,
                updated_at=datetime.now(timezone.utc),
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.commit()
    return True


def fail_research_task(
    db: Session,
    session_id: str,
    plan_id: str,
    task_id: str,
    execution_id: str,
    generation: int,
    error: str,
    now: datetime | None = None,
) -> bool:
    failed_at = now or datetime.now(timezone.utc)
    with _rollback_on_error(db):
        if not _lock_active_research_execution(
            db,
            session_id,
            plan_id,
            execution_id,
            generation,
            now,
        ):
            db.rollback()
            return False
        result = db.execute(
            update(ResearchTask)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
                ResearchTask.task_id == task_id,
                ResearchTask.status == "running",
                ResearchTask.execution_id == execution_id,
                ResearchTask.execution_generation == generation,
                _active_research_execution(
                    db,
                    session_id,
                    plan_id,
                    execution_id,
                    generation,
                    now,
                ),
            )
            .values(
                status="failed",
                error_message=error[:4000],
                execution_id=None,
                execution_generation=None,
                updated_at=failed_at,
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.execute(
            update(ResearchTaskAttempt)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTaskAttempt.session_id == session_id,
                ResearchTaskAttempt.plan_id == plan_id,
                ResearchTaskAttempt.task_id == task_id,
                ResearchTaskAttempt.execution_id == execution_id,
                ResearchTaskAttempt.execution_generation == generation,
                ResearchTaskAttempt.status == "started",
            )
            .values(
                status="interrupted",
                outcome_unknown=True,
                error_code="task_failed",
                completed_at=failed_at,
            )
        )
        db.commit()
    return True


def begin_research_task_attempt(
    db: Session,
    session_id: str,
    plan_id: str,
    task_id: str,
    provider: str,
    execution_id: str,
    generation: int,
    now: datetime | None = None,
) -> ResearchTaskAttempt | None:
    with _rollback_on_error(db):
        if not _lock_active_research_execution(
            db,
            session_id,
            plan_id,
            execution_id,
            generation,
            now,
        ):
            db.rollback()
            return None
        open_attempt = db.scalar(
            select(ResearchTaskAttempt.id).where(
                ResearchTaskAttempt.session_id == session_id,
                ResearchTaskAttempt.plan_id == plan_id,
                ResearchTaskAttempt.task_id == task_id,
                ResearchTaskAttempt.status == "started",
            )
        )
        if open_attempt is not None:
            db.rollback()
            return None

        result = db.execute(
            update(ResearchTask)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
                ResearchTask.task_id == task_id,
                ResearchTask.status == "running",
                ResearchTask.execution_id == execution_id,
                ResearchTask.execution_generation == generation,
                _active_research_execution(
                    db,
                    session_id,
                    plan_id,
                    execution_id,
                    generation,
                    now,
                ),
            )
            .values(attempt_count=ResearchTask.attempt_count + 1)
            .returning(ResearchTask.attempt_count)
        )
        attempt_number = result.scalar_one_or_none()
        if attempt_number is None:
            db.rollback()
            return None

        attempt = ResearchTaskAttempt(
            session_id=session_id,
            plan_id=plan_id,
            task_id=task_id,
            attempt_number=attempt_number,
            execution_id=execution_id,
            execution_generation=generation,
            provider=provider,
        )
        db.add(attempt)
        db.flush()
        db.commit()
        db.refresh(attempt)
    return attempt


def finish_research_task_attempt(
    db: Session,
    session_id: str,
    attempt_id: int,
    execution_id: str,
    generation: int,
    status: str,
    response_json: dict | None = None,
    error_code: str | None = None,
    outcome_unknown: bool = False,
    now: datetime | None = None,
    provider: str | None = None,
) -> bool:
    if status not in {"succeeded", "failed", "interrupted"}:
        raise ValueError("Unsupported provider attempt result.")
    with _rollback_on_error(db):
        attempt_plan_id = db.scalar(
            select(ResearchTaskAttempt.plan_id).where(
                ResearchTaskAttempt.id == attempt_id,
                ResearchTaskAttempt.session_id == session_id,
            )
        )
        if attempt_plan_id is None:
            db.rollback()
            return False
        if not _lock_active_research_execution(
            db,
            session_id,
            attempt_plan_id,
            execution_id,
            generation,
            now,
        ):
            db.rollback()
            return False
        owns_running_task = exists(
            select(ResearchTask.task_id).where(
                ResearchTask.session_id == ResearchTaskAttempt.session_id,
                ResearchTask.plan_id == ResearchTaskAttempt.plan_id,
                ResearchTask.task_id == ResearchTaskAttempt.task_id,
                ResearchTask.status == "running",
                ResearchTask.execution_id == execution_id,
                ResearchTask.execution_generation == generation,
            )
        )
        result = db.execute(
            update(ResearchTaskAttempt)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTaskAttempt.id == attempt_id,
                ResearchTaskAttempt.session_id == session_id,
                ResearchTaskAttempt.execution_id == execution_id,
                ResearchTaskAttempt.execution_generation == generation,
                ResearchTaskAttempt.status == "started",
                owns_running_task,
                _active_research_execution(
                    db,
                    session_id,
                    attempt_plan_id,
                    execution_id,
                    generation,
                    now,
                ),
            )
            .values(
                **({"provider": provider} if provider is not None else {}),
                status=status,
                response_json=response_json,
                error_code=error_code,
                outcome_unknown=outcome_unknown,
                completed_at=now or datetime.now(timezone.utc),
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.commit()
    return True


def fail_pending_task(
    db: Session,
    session_id: str,
    plan_id: str,
    task_id: str,
    execution_id: str,
    generation: int,
    error: str,
    now: datetime | None = None,
) -> bool:
    failed_at = now or datetime.now(timezone.utc)
    with _rollback_on_error(db):
        if not _lock_active_research_execution(
            db,
            session_id,
            plan_id,
            execution_id,
            generation,
            now,
        ):
            db.rollback()
            return False
        result = db.execute(
            update(ResearchTask)
            .execution_options(synchronize_session=False)
            .where(
                ResearchTask.session_id == session_id,
                ResearchTask.plan_id == plan_id,
                ResearchTask.task_id == task_id,
                ResearchTask.status == "pending",
                _active_research_execution(
                    db,
                    session_id,
                    plan_id,
                    execution_id,
                    generation,
                    now,
                ),
            )
            .values(
                status="failed",
                error_message=error[:4000],
                execution_id=None,
                execution_generation=None,
                updated_at=failed_at,
            )
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.commit()
    return True
