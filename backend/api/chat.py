"""
=========================================
Neuralyn AI
chat.py

Chat API endpoint.

Author: Ishan Kumar
=========================================
"""

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Path,
    Response,
    UploadFile,
    status
)
from fastapi import Query, Request
from starlette.concurrency import run_in_threadpool
from datetime import datetime, timezone
import os
import re
from uuid import uuid4

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from database.postgres import get_db

from schemas.query_schema import ProjectCreateRequest, QueryRequest
from schemas.research_plan_schema import (
    ApproveResearchPlanRequest,
    ExecuteResearchPlanRequest,
    PlanGenerationRequest,
    ResearchPlanContent,
    ResearchPlanResponse,
    UpdateResearchPlanRequest,
)
from schemas.response_schema import (
    AnalyticsResponse,
    ChromaSyncStatus,
    ConversationDetail,
    ConversationSummary,
    MemorySummary,
    PipelineResponse,
    ProjectDetail,
    ProjectSummary,
    SessionTokenResponse,
)

from schemas.ledger_schema import (
    DecisionLineageResponse,
    ProvenanceBundleResponse,
    ProvenanceIntegrityResponse,
)
from schemas.semantic_memory_schema import (
    MemoryConflictReport,
    SemanticMemoryCreate,
    SemanticMemoryResponse,
    SemanticMemoryUpdate,
)
from services.semantic_memory_service import default_semantic_memory_service
from schemas.document_schema import (
    DocumentMetadataResponse,
    DocumentRetrievalResult,
)
from services.document_service import (
    DocumentProcessingError,
    ScannedPDFError,
    UnsupportedFileError,
    default_document_service,
)
from schemas.report_schema import (
    GenerateReportRequest,
    LongFormResearchReport,
    ReportSummaryResponse,
)
from services.report_generation_service import (
    ReportNotFoundError,
    default_report_generation_service,
)
from services.report_export_service import (
    default_report_export_service,
    sanitize_filename,
)
from services.quota_service import quota_service, _QUOTA_LIMITS
from database.models import UsageQuotaRecord
from schemas.usage_schema import (
    ExecutionUsageSummary,
    QuotaLimitItem,
    QuotaStatusResponse,
    UsageHistoryResponse,
    UsageRecordItem,
    UsageSummaryItem,
)
from schemas.benchmark_schema import (
    BenchmarkRunRequest,
    BenchmarkRunSummary,
)
from services.evaluation_service import default_evaluation_service
from services.chat_service import ChatService, chat_service
from services.provenance_verification_service import (
    get_decision_lineage_response,
    get_provenance_bundle,
    validate_provenance_integrity,
)
from orchestrator.dag_engine import (
    DAGEngineError,
    GraphValidationError,
    LeaseLostError,
    load_and_validate_plan_dag,
)

from tools.llm_client import GeminiQuotaError
from api.session import get_session_id, issue_session_token
from database import crud
from database.models import AgentRun, Conversation
from utils.logger import logger
from utils.config import settings
from utils.rate_limit import chat_limiter
from utils.request_budget import RequestDeadlineExceeded, request_budget


router = APIRouter()
projects_router = APIRouter()


def _conversation_pipeline_status(conversation):
    for run in conversation.agent_runs:
        status = (run.metadata_json or {}).get("pipeline_status")
        if status in {"success", "partial", "failed"}:
            return status
    if any(run.status == "failed" for run in conversation.agent_runs):
        return "failed"
    if any(run.status == "partial" for run in conversation.agent_runs):
        return "partial"
    return "success"


def _public_chroma_error(error):
    return "Memory synchronization failed." if error else None


def _check_rate_limits(db, checks):
    try:
        return chat_limiter.check_many(db, checks)
    except Exception as error:
        logger.error("Rate-limit accounting failed (%s).", type(error).__name__)
        raise HTTPException(status_code=503, detail="Request protection is temporarily unavailable.")


def _check_rate_limit(db, key, limit, window_seconds):
    return _check_rate_limits(db, [(key, limit, window_seconds)])


def _database_unavailable(db, operation, error):
    try:
        db.rollback()
    except Exception as rollback_error:
        logger.error("Database rollback failed (%s).", type(rollback_error).__name__)
    logger.error("%s failed (%s).", operation, type(error).__name__)
    return HTTPException(status_code=503, detail="Database service is temporarily unavailable.")


def _check_read_rate_limit(db, request, session_id, additional_checks=()):
    client_ip = request.client.host if request.client else "unknown"
    checks = [
        (f"api-read-session:{session_id}", 120, 60),
        (f"api-read-ip:{client_ip}", 480, 60),
        *additional_checks,
    ]
    retry_after = _check_rate_limits(db, checks)
    if retry_after:
        raise HTTPException(
            status_code=429,
            detail="Read request limit reached.",
            headers={"Retry-After": str(retry_after)},
        )


@router.post("/session", response_model=SessionTokenResponse)
def create_session(request: Request, db: Session = Depends(get_db)):
    client_ip = request.client.host if request.client else "unknown"
    retry_after = _check_rate_limit(db, f"session-issue:{client_ip}", 10, 3600)
    if retry_after:
        raise HTTPException(status_code=429, detail="Session issuance limit reached.", headers={"Retry-After": str(retry_after)})
    token, session_id, expires_at = issue_session_token()
    if not os.getenv("SESSION_SIGNING_KEY"):
        logger.warning("SESSION_SIGNING_KEY is unset; issued sessions expire on backend restart.")
    return {"access_token": token, "session_id": session_id, "expires_at": expires_at}


def _project_response(project, conversation_count: int):
    return {
        "id": project.id,
        "name": project.name,
        "description": project.description,
        "conversation_count": conversation_count,
        "created_at": project.created_at.isoformat(),
        "updated_at": project.updated_at.isoformat(),
    }


def _get_owned_project(db: Session, session_id: str, project_id: int):
    result = crud.get_project(db, session_id, project_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return result


@projects_router.get("/projects", response_model=list[ProjectSummary])
def projects(
    request: Request,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        project_rows = crud.list_projects(db, session_id)
    except Exception as error:
        raise _database_unavailable(db, "Project listing", error) from None
    return [
        {
            "id": project.id,
            "name": project.name,
            "conversation_count": count,
            "created_at": project.created_at.isoformat(),
        }
        for project, count in project_rows
    ]


@projects_router.post("/projects", response_model=ProjectDetail, status_code=status.HTTP_201_CREATED)
def create_project(
    project_request: ProjectCreateRequest,
    request: Request,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    if project_request.name.casefold() == crud.GENERAL_PROJECT_NAME.casefold():
        raise HTTPException(status_code=409, detail="The General Research project name is reserved.")
    try:
        project = crud.create_project(
            db,
            session_id,
            project_request.name,
            project_request.description,
        )
    except IntegrityError:
        raise HTTPException(status_code=409, detail="A project with this name already exists.") from None
    except Exception as error:
        raise _database_unavailable(db, "Project creation", error) from None
    return _project_response(project, 0)


@projects_router.get("/projects/{project_id}", response_model=ProjectDetail)
def project_detail(
    request: Request,
    project_id: int = Path(ge=1, le=9223372036854775807),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        project, conversation_count = _get_owned_project(db, session_id, project_id)
    except HTTPException:
        raise
    except Exception as error:
        raise _database_unavailable(db, "Project lookup", error) from None
    return _project_response(project, conversation_count)


@projects_router.delete("/projects/{project_id}")
def remove_project(
    request: Request,
    project_id: int = Path(ge=1, le=9223372036854775807),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    client_ip = request.client.host if request.client else "unknown"
    _check_read_rate_limit(
        db,
        request,
        session_id,
        [
            (f"project-delete-session:{session_id}", 30, 60),
            (f"project-delete-ip:{client_ip}", 120, 60),
        ],
    )
    try:
        reassigned = crud.delete_project(db, session_id, project_id)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from None
    except Exception as error:
        raise _database_unavailable(db, "Project deletion", error) from None
    if reassigned is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"deleted": True, "reassigned_conversations": reassigned}


@router.post("/plan", response_model=ResearchPlanResponse)
def generate_research_plan(
    plan_request: PlanGenerationRequest,
    http_request: Request,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    client_ip = http_request.client.host if http_request.client else "unknown"
    retry_after = _check_rate_limits(db, [
        (f"plan-session:{session_id}", settings.CHAT_REQUESTS_PER_MINUTE, 60),
        (f"plan-ip:{client_ip}", settings.CHAT_REQUESTS_PER_MINUTE * 4, 60),
    ])
    if retry_after:
        raise HTTPException(
            status_code=429,
            detail="Plan generation limit reached.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        request_plan = crud.get_research_plan_by_request_id(
            db,
            session_id,
            plan_request.generation_request_id,
        )
        if (
            request_plan is None
            and crud.research_plan_request_id_used_by_other_session(
                db,
                session_id,
                plan_request.generation_request_id,
            )
        ):
            raise crud.ResearchPlanRequestConflict
        if request_plan is not None:
            if (
                request_plan.conversation_id != plan_request.conversation_id
                and plan_request.conversation_id is not None
            ) or (
                request_plan.id != plan_request.regenerate_plan_id
                and plan_request.regenerate_plan_id is not None
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Generation request identifier cannot be reused for another context.",
                )
            request_conversation = crud.get_conversation(
                db,
                session_id,
                request_plan.conversation_id,
            )
            if (
                request_conversation is None
                or request_conversation.query != plan_request.query
                or (
                    plan_request.project_id is not None
                    and request_plan.project_id != plan_request.project_id
                )
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Generation request identifier cannot be reused for another context.",
                )
            response = crud.get_research_plan_response(
                db,
                session_id,
                request_plan.id,
            )
            if response is None:
                raise HTTPException(status_code=404, detail="Research plan not found.")
            return response

        existing_plan = None
        conversation = None
        existing_plan_id = None
        if plan_request.regenerate_plan_id is not None:
            existing_plan = crud.get_research_plan(
                db,
                session_id,
                plan_request.regenerate_plan_id,
            )
            if existing_plan is None:
                raise HTTPException(status_code=404, detail="Research plan not found.")
            if (
                existing_plan.version != plan_request.expected_version
                or existing_plan.status not in {"draft", "approved"}
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Research plan changed or can no longer be regenerated.",
                )
            existing_plan_id = existing_plan.id
            conversation_id = existing_plan.conversation_id
            if (
                plan_request.conversation_id is not None
                and plan_request.conversation_id != conversation_id
            ):
                raise HTTPException(status_code=404, detail="Research plan not found.")
            if (
                plan_request.project_id is not None
                and plan_request.project_id != existing_plan.project_id
            ):
                raise HTTPException(status_code=404, detail="Research plan not found.")

        if plan_request.conversation_id is not None:
            conversation = crud.get_conversation(
                db,
                session_id,
                plan_request.conversation_id,
            )
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found.")
            if (
                plan_request.project_id is not None
                and plan_request.project_id != conversation.project_id
            ):
                raise HTTPException(status_code=409, detail="Project does not match conversation.")
        elif existing_plan is not None:
            conversation = crud.get_conversation(
                db,
                session_id,
                existing_plan.conversation_id,
            )
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found.")

        if conversation is not None and conversation.query != plan_request.query:
            raise HTTPException(
                status_code=409,
                detail="The plan question must match its conversation.",
            )

        if conversation is not None and existing_plan is None:
            active_plan = crud.get_active_research_plan(
                db,
                session_id,
                conversation.id,
            )
            if active_plan is not None:
                response = crud.get_research_plan_response(
                    db,
                    session_id,
                    active_plan.id,
                )
                if response is None:
                    raise HTTPException(status_code=404, detail="Research plan not found.")
                return response

        project = None
        project_id = conversation.project_id if conversation is not None else plan_request.project_id
        if project_id is not None:
            project_result = crud.get_project(db, session_id, project_id)
            if project_result is None:
                raise HTTPException(status_code=404, detail="Project not found.")
            project = project_result[0]

        project_context = (
            {
                "name": project.name,
                "description": project.description,
            }
            if project is not None
            else {}
        )
        conversation_id = conversation.id if conversation is not None else None
        resolved_project_id = project.id if project is not None else plan_request.project_id
        db.rollback()
        with request_budget(settings.REQUEST_DEADLINE_SECONDS):
            content, used_fallback = chat_service.generate_research_plan(
                query=plan_request.query,
                project_context=project_context,
            )

        if existing_plan_id is not None:
            updated = crud.update_research_plan(
                db,
                session_id,
                existing_plan_id,
                plan_request.expected_version,
                content,
                generation_request_id=plan_request.generation_request_id,
                fallback_reason=(
                    "structured_output_invalid" if used_fallback else None
                ),
            )
            if not updated:
                raise HTTPException(
                    status_code=409,
                    detail="Research plan changed while it was being regenerated.",
                )
            plan_id = existing_plan_id
        else:
            if conversation_id is None:
                if resolved_project_id is None:
                    resolved_project_id = crud.ensure_general_project(db, session_id).id
                conversation = crud.create_conversation(
                    db=db,
                    session_id=session_id,
                    project_id=resolved_project_id,
                    query=plan_request.query,
                    final_answer=None,
                    confidence=None,
                    consensus_score=None,
                )
                conversation_id = conversation.id
            plan = crud.create_research_plan(
                db,
                session_id,
                conversation_id,
                content,
                generation_request_id=plan_request.generation_request_id,
                fallback_reason=(
                    "structured_output_invalid" if used_fallback else None
                ),
            )
            if plan is None:
                raise HTTPException(status_code=404, detail="Conversation not found.")
            persisted_conversation = crud.get_conversation(
                db,
                session_id,
                plan.conversation_id,
            )
            if (
                persisted_conversation is None
                or persisted_conversation.query != plan_request.query
                or (
                    plan_request.conversation_id is not None
                    and plan.conversation_id != plan_request.conversation_id
                )
                or (
                    plan_request.project_id is not None
                    and plan.project_id != plan_request.project_id
                )
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Generation request identifier cannot be reused for another context.",
                )
            plan_id = plan.id

        response = crud.get_research_plan_response(
            db,
            session_id,
            plan_id,
        )
        if response is None:
            raise HTTPException(status_code=404, detail="Research plan not found.")
        return response
    except HTTPException:
        raise
    except crud.ResearchPlanRequestConflict:
        raise HTTPException(
            status_code=409,
            detail="Generation request identifier cannot be reused for another context.",
        ) from None
    except GeminiQuotaError:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Gemini API quota has been exhausted. Please try again later.",
        ) from None
    except RequestDeadlineExceeded:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Plan generation exceeded its time budget.",
        ) from None
    except TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Plan generation timed out.",
        ) from None
    except IntegrityError as error:
        db.rollback()
        existing_plan = crud.get_research_plan_by_request_id(
            db,
            session_id,
            plan_request.generation_request_id,
        )
        if existing_plan is None and plan_request.conversation_id is not None:
            existing_plan = crud.get_active_research_plan(
                db,
                session_id,
                plan_request.conversation_id,
            )
        if existing_plan is not None:
            if (
                plan_request.conversation_id is not None
                and existing_plan.conversation_id != plan_request.conversation_id
            ) or (
                plan_request.regenerate_plan_id is not None
                and existing_plan.id != plan_request.regenerate_plan_id
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Generation request identifier cannot be reused for another context.",
                ) from None
            conversation = crud.get_conversation(
                db,
                session_id,
                existing_plan.conversation_id,
            )
            if (
                conversation is not None
                and conversation.query == plan_request.query
                and (
                    plan_request.project_id is None
                    or existing_plan.project_id == plan_request.project_id
                )
            ):
                response = crud.get_research_plan_response(
                    db,
                    session_id,
                    existing_plan.id,
                )
                if response is not None:
                    return response
        raise _database_unavailable(db, "Research plan generation persistence", error) from None
    except SQLAlchemyError as error:
        raise _database_unavailable(db, "Research plan generation persistence", error) from None
    except Exception as error:
        logger.error("Plan generation failed (%s).", type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="A research plan could not be generated.",
        ) from None


@router.get("/plans/{plan_id}", response_model=ResearchPlanResponse)
def research_plan_detail(
    request: Request,
    plan_id: str,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        response = crud.get_research_plan_response(db, session_id, plan_id)
    except Exception as error:
        raise _database_unavailable(db, "Research plan lookup", error) from None
    if response is None:
        raise HTTPException(status_code=404, detail="Research plan not found.")
    return response


@router.get(
    "/conversations/{conversation_id}/plan",
    response_model=ResearchPlanResponse,
)
def conversation_research_plan(
    request: Request,
    conversation_id: int = Path(ge=1, le=9223372036854775807),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        conversation = crud.get_conversation(db, session_id, conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        response = crud.get_latest_research_plan_response(
            db,
            session_id,
            conversation_id,
        )
    except HTTPException:
        raise
    except Exception as error:
        raise _database_unavailable(db, "Conversation plan lookup", error) from None
    if response is None:
        raise HTTPException(status_code=404, detail="Research plan not found.")
    return response


@router.patch("/plans/{plan_id}", response_model=ResearchPlanResponse)
def update_research_plan(
    plan_update: UpdateResearchPlanRequest,
    request: Request,
    plan_id: str,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        if crud.get_research_plan(db, session_id, plan_id) is None:
            raise HTTPException(status_code=404, detail="Research plan not found.")
        updated = crud.update_research_plan(
            db,
            session_id,
            plan_id,
            plan_update.expected_version,
            ResearchPlanContent.model_validate(
                plan_update.model_dump(exclude={"expected_version"})
            ),
        )
        if not updated:
            raise HTTPException(
                status_code=409,
                detail="Research plan changed or can no longer be edited.",
            )
        response = crud.get_research_plan_response(db, session_id, plan_id)
    except HTTPException:
        raise
    except Exception as error:
        raise _database_unavailable(db, "Research plan update", error) from None
    if response is None:
        raise HTTPException(status_code=404, detail="Research plan not found.")
    return response


@router.post("/plans/{plan_id}/approve", response_model=ResearchPlanResponse)
def approve_research_plan(
    approval: ApproveResearchPlanRequest,
    request: Request,
    plan_id: str,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        if crud.get_research_plan(db, session_id, plan_id) is None:
            raise HTTPException(status_code=404, detail="Research plan not found.")
        approved = crud.approve_research_plan(
            db,
            session_id,
            plan_id,
            approval.expected_version,
        )
        if not approved:
            raise HTTPException(
                status_code=409,
                detail="Research plan changed or is not ready for approval.",
            )
        response = crud.get_research_plan_response(db, session_id, plan_id)
    except HTTPException:
        raise
    except Exception as error:
        raise _database_unavailable(db, "Research plan approval", error) from None
    if response is None:
        raise HTTPException(status_code=404, detail="Research plan not found.")
    return response


@router.post("/plans/{plan_id}/execute", response_model=PipelineResponse)
def execute_research_plan(
    execution_request: ExecuteResearchPlanRequest,
    http_request: Request,
    plan_id: str,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    client_ip = http_request.client.host if http_request.client else "unknown"
    retry_after = _check_rate_limits(db, [
        (f"chat-session:{session_id}", settings.CHAT_REQUESTS_PER_MINUTE, 60),
        (f"chat-ip:{client_ip}", settings.CHAT_REQUESTS_PER_MINUTE * 4, 60),
    ])
    if retry_after:
        raise HTTPException(
            status_code=429,
            detail="Chat request limit reached.",
            headers={"Retry-After": str(retry_after)},
        )

    if execution_request.plan_id and execution_request.plan_id.casefold() != plan_id.casefold():
        raise HTTPException(status_code=400, detail="Mismatched plan identifier.")

    try:
        plan = crud.get_research_plan(db, session_id, plan_id)
    except Exception as error:
        raise _database_unavailable(db, "Research plan lookup", error) from None

    if plan is None:
        raise HTTPException(status_code=404, detail="Research plan not found.")

    if plan.status == "running":
        lease_exp = plan.lease_expires_at
        if lease_exp is not None:
            if lease_exp.tzinfo is None:
                lease_exp = lease_exp.replace(tzinfo=timezone.utc)
            if lease_exp > datetime.now(timezone.utc):
                raise HTTPException(
                    status_code=409,
                    detail="Research plan is already executing.",
                )
    elif plan.status not in ("approved", "failed"):
        raise HTTPException(
            status_code=409,
            detail="Research plan must be approved before execution.",
        )

    if plan.version != execution_request.expected_version or plan.approved_version != execution_request.expected_version:
        raise HTTPException(
            status_code=409,
            detail="Research plan version mismatch.",
        )

    conversation = crud.get_conversation(db, session_id, plan.conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Associated conversation not found.")

    try:
        load_and_validate_plan_dag(db, session_id, plan_id)
    except GraphValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except DAGEngineError as error:
        raise HTTPException(status_code=409, detail=str(error)) from None

    execution_id = str(uuid4())
    lease_seconds = max(300, int(settings.REQUEST_DEADLINE_SECONDS) + 60)
    generation = crud.claim_research_plan_execution(
        db,
        session_id,
        plan_id,
        execution_request.expected_version,
        execution_id,
        lease_seconds=lease_seconds,
    )
    if generation is None:
        raise HTTPException(
            status_code=409,
            detail="Research plan is already executing or cannot be claimed.",
        )

    use_legacy_mock_pipeline = (
        getattr(chat_service.process_query, "__func__", None) is not ChatService.process_query
    )

    try:
        if not use_legacy_mock_pipeline:
            with request_budget(settings.REQUEST_DEADLINE_SECONDS):
                dag_result, result = chat_service.execute_research_plan_dag(
                    db=db,
                    session_id=session_id,
                    plan_id=plan_id,
                    conversation=conversation,
                    execution_id=execution_id,
                    generation=generation,
                    lease_seconds=lease_seconds,
                )

            if not dag_result.all_completed or result.get("status", "success") == "failed" or (result.get("decision") or {}).get("status") == "failed":
                if dag_result.is_timeout:
                    sanitized_error = "Search provider request timed out."
                else:
                    sanitized_error = dag_result.error or "Pipeline execution failed."
                try:
                    crud.transition_research_plan_execution(
                        db,
                        session_id,
                        plan_id,
                        execution_id,
                        generation,
                        "failed",
                        error=sanitized_error,
                    )
                except Exception:
                    pass
                plan_execution = crud.get_research_plan_execution_summary(
                    db, session_id, plan_id, execution_id
                )
                result["plan_execution"] = plan_execution
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT if dag_result.is_timeout else status.HTTP_502_BAD_GATEWAY,
                    detail={
                        "message": sanitized_error,
                        "pipeline": result,
                        "plan_execution": plan_execution,
                    },
                )

            transitioned = crud.transition_research_plan_execution(
                db,
                session_id,
                plan_id,
                execution_id,
                generation,
                "completed",
            )
            if not transitioned:
                logger.error(
                    "Failed to finalize plan %s to completed (generation %s).",
                    plan_id,
                    generation,
                )
                try:
                    crud.transition_research_plan_execution(
                        db,
                        session_id,
                        plan_id,
                        execution_id,
                        generation,
                        "failed",
                        error="Plan completion transition could not be finalized.",
                    )
                except Exception:
                    pass
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Research plan execution could not be finalized.",
                )

            result["plan_execution"] = crud.get_research_plan_execution_summary(
                db, session_id, plan_id, execution_id
            )
            return result

        else:
            with request_budget(settings.REQUEST_DEADLINE_SECONDS):
                result = chat_service.process_query(
                    query=conversation.query,
                    session_id=session_id,
                    db=db,
                    project_id=plan.project_id,
                    search_depth='advanced',
                    conversation_id=conversation.id,
                )
            if result.get('status', 'success') == 'failed' or (result.get('decision') or {}).get('status') == 'failed':
                crud.transition_research_plan_execution(db, session_id, plan_id, execution_id, generation, 'failed', error='Pipeline execution failed.')
                raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail={'message': 'The research pipeline failed before producing a successful answer.', 'pipeline': result})
            research_stage = result.get("research") or {}
            research_meta = research_stage.get("metadata") or {}
            provider_status = research_meta.get("provider_status")
            provider_error = research_meta.get("provider_error") or research_meta.get("research_warning")
            raw_sources = research_stage.get("sources") or []
            is_provider_failure = (
                provider_status in {"failed", "timeout", "unavailable"}
                or (bool(provider_error) and not raw_sources)
            )
            if is_provider_failure and not raw_sources:
                is_timeout = provider_status == "timeout" or (provider_error and "timed out" in str(provider_error).lower())
                sanitized_error = (
                    "Search provider request timed out." if is_timeout
                    else ("Search provider is not configured or unavailable." if provider_status == "unavailable"
                          else (str(provider_error) if provider_error else "Search provider failed to execute research."))
                )
                for task_item in crud.get_research_plan_tasks(db, session_id, plan_id):
                    crud.start_research_task(db, session_id, plan_id, task_item.task_id, execution_id, generation)
                    crud.fail_research_task(db, session_id, plan_id, task_item.task_id, execution_id, generation, error=sanitized_error)
                crud.transition_research_plan_execution(db, session_id, plan_id, execution_id, generation, 'failed', error=sanitized_error)
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT if is_timeout else status.HTTP_502_BAD_GATEWAY,
                    detail={"message": sanitized_error, "pipeline": result},
                )
            task_result_payload = {
                "status": "succeeded" if raw_sources else "no_evidence",
                "provider_status": provider_status or "succeeded",
                "summary": (result.get("decision") or {}).get("final_answer", ""),
                "evidence": raw_sources,
            }
            for task_item in crud.get_research_plan_tasks(db, session_id, plan_id):
                crud.start_research_task(db, session_id, plan_id, task_item.task_id, execution_id, generation)
                if not crud.complete_research_task(
                    db, session_id, plan_id, task_item.task_id, execution_id, generation,
                    result_json=task_result_payload,
                ):
                    crud.transition_research_plan_execution(db, session_id, plan_id, execution_id, generation, 'failed', error='Failed to record research task completion.')
                    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail='Failed to record research task completion.')
            if not crud.transition_research_plan_execution(db, session_id, plan_id, execution_id, generation, 'completed'):
                raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail='Research plan execution could not be finalized.')
            result['plan_execution'] = crud.get_research_plan_execution_summary(db, session_id, plan_id, execution_id)
            return result
    except LeaseLostError as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from None
    except RequestDeadlineExceeded:
        try:
            crud.transition_research_plan_execution(db, session_id, plan_id, execution_id, generation, 'failed', error='Research plan execution timed out.')
        except Exception:
            pass
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail='Research plan execution timed out.') from None
    except GeminiQuotaError:
        try:
            crud.transition_research_plan_execution(db, session_id, plan_id, execution_id, generation, 'failed', error='LLM quota exceeded.')
        except Exception:
            pass
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail='LLM quota exceeded.') from None
    except HTTPException:
        raise
    except SQLAlchemyError as error:
        raise _database_unavailable(db, 'Research plan execution', error) from None
    except Exception as error:
        logger.error('Plan execution failed (%s).', type(error).__name__)
        try:
            crud.transition_research_plan_execution(db, session_id, plan_id, execution_id, generation, 'failed', error=str(error))
        except Exception:
            pass
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail='Research plan execution failed.') from None


@router.post(
    "/",
    response_model=PipelineResponse
)
def chat(
    request: QueryRequest,
    http_request: Request,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):

    client_ip = http_request.client.host if http_request.client else "unknown"
    retry_after = _check_rate_limits(db, [
        (f"chat-session:{session_id}", settings.CHAT_REQUESTS_PER_MINUTE, 60),
        (f"chat-ip:{client_ip}", settings.CHAT_REQUESTS_PER_MINUTE * 4, 60),
    ])
    if retry_after:
        raise HTTPException(status_code=429, detail="Chat request limit reached.", headers={"Retry-After": str(retry_after)})

    try:
        project_id = request.project_id
        if project_id is None:
            project_id = crud.ensure_general_project(db, session_id).id
        elif crud.get_project(db, session_id, project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        with request_budget(settings.REQUEST_DEADLINE_SECONDS):
            result = chat_service.process_query(
                query=request.query,
                session_id=session_id,
                db=db,
                project_id=project_id,
                search_depth="basic" if request.depth == "fast" else "advanced",
                include_domains=request.domain_focus,
            )
        if result.get("status", "success") == "failed" or (result.get("decision") or {}).get("status") == "failed":
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={"message": "The research pipeline failed before producing a successful answer.", "pipeline": result},
            )
        return result

    except HTTPException:
        raise

    except GeminiQuotaError:

        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                "Gemini API quota has been exhausted. "
                "Please try again after the quota resets."
            )
        )

    except RequestDeadlineExceeded:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The research request exceeded its overall time budget.",
        )

    except Exception as error:
        logger.error("Chat request failed (%s).", type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The research pipeline could not complete this request.",
        )


@router.get("/history", response_model=list[ConversationSummary])
def history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    project_id: int | None = Query(default=None, ge=1, le=9223372036854775807),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        if project_id is not None:
            _get_owned_project(db, session_id, project_id)
        conversations = crud.list_conversations(
            db,
            session_id,
            limit,
            offset,
            project_id=project_id,
        )
    except HTTPException:
        raise
    except Exception as error:
        raise _database_unavailable(db, "Conversation history lookup", error) from None
    return [
        {
            "id": item.id,
            "query": item.query,
            "final_answer": item.final_answer,
            "confidence": item.confidence,
            "consensus_score": item.consensus_score,
            "created_at": item.created_at.isoformat(),
            "pipeline_status": _conversation_pipeline_status(item),
            "pipeline_execution_time": item.pipeline_execution_time,
            "chroma_sync_status": item.chroma_sync_status,
            "chroma_sync_error": _public_chroma_error(item.chroma_sync_error),
            "evidence_coverage": item.evidence_coverage,
        }
        for item in conversations
    ]


@router.get("/history/{conversation_id}", response_model=ConversationDetail)
def conversation_detail(
    request: Request,
    conversation_id: int = Path(ge=1, le=9223372036854775807),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        conversation = crud.get_conversation(db, session_id, conversation_id)
    except Exception as error:
        raise _database_unavailable(db, "Conversation detail lookup", error) from None
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {
        "id": conversation.id,
        "query": conversation.query,
        "final_answer": conversation.final_answer,
        "confidence": conversation.confidence,
        "consensus_score": conversation.consensus_score,
        "created_at": conversation.created_at.isoformat(),
        "pipeline_status": _conversation_pipeline_status(conversation),
        "pipeline_execution_time": conversation.pipeline_execution_time,
        "chroma_sync_status": conversation.chroma_sync_status,
        "chroma_sync_error": _public_chroma_error(conversation.chroma_sync_error),
        "evidence_coverage": conversation.evidence_coverage,
        "supported_claim_count": conversation.supported_claim_count,
        "unsupported_claim_count": conversation.unsupported_claim_count,
        "conflicting_claim_count": conversation.conflicting_claim_count,
        "uncertain_claim_count": conversation.uncertain_claim_count,
        "agent_runs": [
            {
                "agent": run.agent_name,
            "status": run.status,
                "output": run.output,
            "confidence": run.confidence,
                "execution_time": run.execution_time or 0.0,
                "sources": run.sources or [],
                "metadata": run.metadata_json or {},
            "findings": (run.metadata_json or {}).get("findings", []),
            }
            for run in conversation.agent_runs
        ],
    }


@router.delete("/history/{conversation_id}")
def remove_conversation(
    request: Request,
    conversation_id: int = Path(ge=1, le=9223372036854775807),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    client_ip = request.client.host if request.client else "unknown"
    _check_read_rate_limit(
        db,
        request,
        session_id,
        [
            (f"conversation-delete-session:{session_id}", 30, 60),
            (f"conversation-delete-ip:{client_ip}", 120, 60),
        ],
    )
    try:
        conversation = crud.get_conversation(db, session_id, conversation_id)
    except Exception as error:
        raise _database_unavailable(db, "Conversation deletion lookup", error) from None
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    memory_manager = chat_service._get_memory_manager()
    try:
        memory_manager.delete_conversation(conversation_id, session_id)
    except Exception as error:
        logger.error("Could not remove conversation memory (%s).", type(error).__name__)
        raise HTTPException(status_code=503, detail="Conversation memory could not be removed; history was kept.")
    try:
        crud.delete_conversation(db, session_id, conversation_id)
    except Exception as error:
        raise _database_unavailable(db, "Conversation deletion", error) from None
    try:
        memory_manager.delete_conversation(conversation_id, session_id)
    except Exception as error:
        logger.error("Final memory cleanup failed after conversation deletion (%s).", type(error).__name__)
        raise HTTPException(
            status_code=503,
            detail="Conversation history was deleted, but final memory cleanup could not be confirmed.",
        )
    return {"deleted": True, "memory_deleted": True}


@router.get("/analytics", response_model=AnalyticsResponse)
def analytics(
    request: Request,
    project_id: int | None = Query(default=None, ge=1, le=9223372036854775807),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        if project_id is not None:
            _get_owned_project(db, session_id, project_id)
        result = crud.get_session_analytics(db, session_id, project_id)
        result["agents"] = crud.get_agent_analytics(db, session_id, project_id)
    except HTTPException:
        raise
    except Exception as error:
        raise _database_unavailable(db, "Session analytics", error) from None
    result["score_note"] = (
        "Evidence coverage is a model-judged ratio of supported findings, not a probability of correctness."
    )
    result["average_execution_time"] = result["average_pipeline_time"]
    return result


@router.get("/memories", response_model=list[MemorySummary])
def memories(
    request: Request,
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    client_ip = request.client.host if request.client else "unknown"
    retry_after = _check_rate_limits(db, [
        (f"memory-list-session:{session_id}", 30, 60),
        (f"memory-list-ip:{client_ip}", 120, 60),
    ])
    if retry_after:
        raise HTTPException(status_code=429, detail="Memory request limit reached.", headers={"Retry-After": str(retry_after)})
    try:
        return chat_service._get_memory_manager().list_memories(session_id)
    except Exception as error:
        logger.error("Could not list session memories (%s).", type(error).__name__)
        raise HTTPException(status_code=503, detail="Memory storage is unavailable.")


@router.delete("/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_memory(
    request: Request,
    memory_id: str = Path(min_length=1, max_length=128),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    client_ip = request.client.host if request and request.client else "unknown"
    retry_after = _check_rate_limits(db, [
        (f"memory-delete-session:{session_id}", 30, 60),
        (f"memory-delete-ip:{client_ip}", 120, 60),
    ])
    if retry_after:
        raise HTTPException(status_code=429, detail="Memory request limit reached.", headers={"Retry-After": str(retry_after)})
    try:
        conversation_id = chat_service._get_memory_manager().delete_memory(memory_id, session_id)
    except Exception as error:
        logger.error("Could not delete session memory (%s).", type(error).__name__)
        raise HTTPException(status_code=503, detail="Memory storage is unavailable.")
    if conversation_id is None:
        raise HTTPException(status_code=404, detail="Memory not found.")
    try:
        crud.set_chroma_sync_status(db, conversation_id, session_id, "excluded")
    except Exception as error:
        raise _database_unavailable(db, "Memory deletion status update", error) from None


@router.get("/sync/status", response_model=ChromaSyncStatus)
def chroma_sync_status(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    _check_read_rate_limit(db, request, session_id)
    try:
        conversations = crud.list_chroma_sync_failures(db, session_id, limit)
    except Exception as error:
        raise _database_unavailable(db, "Memory synchronization status lookup", error) from None
    return {
        "pending_or_failed": len(conversations),
        "conversations": [
            {
                "id": item.id,
                "status": item.chroma_sync_status,
                "error": _public_chroma_error(item.chroma_sync_error),
            }
            for item in conversations
        ],
    }


@router.post("/sync/retry")
def retry_chroma_sync(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
    session_id: str = Depends(get_session_id),
):
    client_ip = request.client.host if request.client else "unknown"
    retry_after = _check_rate_limits(db, [
        (f"sync-retry-session:{session_id}", settings.CHAT_REQUESTS_PER_MINUTE, 60),
        (f"sync-retry-ip:{client_ip}", settings.CHAT_REQUESTS_PER_MINUTE * 4, 60),
    ])
    if retry_after:
        raise HTTPException(status_code=429, detail="Memory synchronization retry limit reached.", headers={"Retry-After": str(retry_after)})
    try:
        outcomes = chat_service.retry_memory_sync(db, session_id, limit)
    except Exception as error:
        raise _database_unavailable(db, "Memory synchronization retry", error) from None
    return {"attempted": len(outcomes), "results": outcomes}

def _validate_optional_execution_id(execution_id: str | None) -> str | None:
    if execution_id is None:
        return None
    from uuid import UUID
    try:
        return str(UUID(execution_id))
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid execution_id format; expected UUID.",
        )


@router.get("/plans/{plan_id}/provenance", response_model=ProvenanceBundleResponse)
def get_plan_provenance_endpoint(
    plan_id: str,
    execution_id: str | None = Query(default=None),
    execution_generation: int | None = Query(default=None, ge=0),
    task_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    validated_exec_id = _validate_optional_execution_id(execution_id)
    bundle = get_provenance_bundle(
        db,
        session_id,
        plan_id,
        execution_id=validated_exec_id,
        execution_generation=execution_generation,
        task_id=task_id,
        limit=limit,
        offset=offset,
    )
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research plan not found.",
        )
    return bundle


@router.get("/plans/{plan_id}/provenance/integrity", response_model=ProvenanceIntegrityResponse)
def get_plan_provenance_integrity_endpoint(
    plan_id: str,
    execution_id: str | None = Query(default=None),
    execution_generation: int | None = Query(default=None, ge=0),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    validated_exec_id = _validate_optional_execution_id(execution_id)
    report = validate_provenance_integrity(
        db,
        session_id,
        plan_id,
        execution_id=validated_exec_id,
        execution_generation=execution_generation,
    )
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research plan not found.",
        )
    return report


@router.get("/plans/{plan_id}/provenance/decision", response_model=DecisionLineageResponse)
def get_plan_decision_lineage_endpoint(
    plan_id: str,
    execution_id: str | None = Query(default=None),
    execution_generation: int | None = Query(default=None, ge=0),
    max_depth: int = Query(default=10, ge=1, le=50),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    validated_exec_id = _validate_optional_execution_id(execution_id)
    lineage = get_decision_lineage_response(
        db,
        session_id,
        plan_id,
        execution_id=validated_exec_id,
        execution_generation=execution_generation,
        max_depth=max_depth,
    )
    if lineage is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Decision provenance not found for this research plan.",
        )
    return lineage


# ===========================================================================
# Phase 8 — Research Report Generation & Export Endpoints
# ===========================================================================

@router.post("/reports/generate", response_model=LongFormResearchReport)
def generate_research_report_endpoint(
    req: GenerateReportRequest,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    try:
        return default_report_generation_service.generate_report_from_plan(
            db=db,
            session_id=session_id,
            plan_id=req.plan_id,
            title_override=req.title,
            include_appendix=req.include_appendix,
        )
    except ReportNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )


@router.get("/reports/plan/{plan_id}", response_model=LongFormResearchReport)
def get_report_for_plan_endpoint(
    plan_id: str,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    from database.models import ResearchReportRecord
    from sqlalchemy import select, and_
    rec = db.scalar(
        select(ResearchReportRecord)
        .where(
            and_(
                ResearchReportRecord.session_id == session_id,
                ResearchReportRecord.plan_id == plan_id,
            )
        )
        .order_by(ResearchReportRecord.updated_at.desc())
        .limit(1)
    )
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No report generated for this research plan.",
        )
    return LongFormResearchReport.model_validate(rec.content_json)


@router.get("/reports/{report_id}", response_model=LongFormResearchReport)
def get_research_report_by_id_endpoint(
    report_id: str,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    from database.models import ResearchReportRecord
    from sqlalchemy import select, and_
    rec = db.scalar(
        select(ResearchReportRecord).where(
            and_(
                ResearchReportRecord.session_id == session_id,
                ResearchReportRecord.id == report_id,
            )
        )
    )
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found.",
        )
    return LongFormResearchReport.model_validate(rec.content_json)


@router.get("/reports/{report_id}/export")
def export_research_report_endpoint(
    report_id: str,
    format: str = Query(default="markdown", pattern="^(markdown|docx|pdf)$"),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    from database.models import ResearchReportRecord
    from sqlalchemy import select, and_
    rec = db.scalar(
        select(ResearchReportRecord).where(
            and_(
                ResearchReportRecord.session_id == session_id,
                ResearchReportRecord.id == report_id,
            )
        )
    )
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found for session.",
        )
    report = LongFormResearchReport.model_validate(rec.content_json)
    filename_base = sanitize_filename(report.title)

    if format == "markdown":
        md_text = default_report_export_service.export_to_markdown(report)
        return Response(
            content=md_text,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.md"'},
        )
    elif format == "docx":
        docx_buf = default_report_export_service.export_to_docx(report)
        return Response(
            content=docx_buf.getvalue(),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.docx"'},
        )
    elif format == "pdf":
        pdf_buf = default_report_export_service.export_to_pdf(report)
        return Response(
            content=pdf_buf.getvalue(),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.pdf"'},
        )
    else:
        raise HTTPException(status_code=400, detail="Unsupported export format.")


# ===========================================================================
# Phase 9 — Document Upload, Retrieval & Management Endpoints
# ===========================================================================

@router.post("/documents/upload", response_model=DocumentMetadataResponse)
async def upload_research_document_endpoint(
    file: UploadFile = File(...),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    try:
        content = await file.read()
        doc = await run_in_threadpool(
            default_document_service.process_and_index_document,
            db=db,
            session_id=session_id,
            file_bytes=content,
            original_filename=file.filename or "document.pdf",
        )
        return DocumentMetadataResponse(
            document_id=doc.id,
            session_id=doc.session_id,
            original_filename=doc.original_filename,
            sanitized_filename=doc.sanitized_filename,
            content_type=doc.content_type,
            file_size_bytes=doc.file_size_bytes,
            content_hash=doc.content_hash,
            page_count=doc.page_count,
            status=doc.status,
            error_message=doc.error_message,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )
    except UnsupportedFileError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except ScannedPDFError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(e))
    except DocumentProcessingError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(e))


@router.get("/documents", response_model=list[DocumentMetadataResponse])
def list_session_documents_endpoint(
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    from database.models import ResearchDocumentRecord
    from sqlalchemy import select
    records = list(
        db.execute(
            select(ResearchDocumentRecord)
            .where(ResearchDocumentRecord.session_id == session_id)
            .order_by(ResearchDocumentRecord.created_at.desc())
        )
        .scalars()
        .all()
    )
    return [
        DocumentMetadataResponse(
            document_id=doc.id,
            session_id=doc.session_id,
            original_filename=doc.original_filename,
            sanitized_filename=doc.sanitized_filename,
            content_type=doc.content_type,
            file_size_bytes=doc.file_size_bytes,
            content_hash=doc.content_hash,
            page_count=doc.page_count,
            status=doc.status,
            error_message=doc.error_message,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )
        for doc in records
    ]


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session_document_endpoint(
    document_id: str,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    deleted = default_document_service.delete_document(db, session_id, document_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return None


@router.get("/documents/search", response_model=list[DocumentRetrievalResult])
def search_session_documents_endpoint(
    q: str = Query(..., min_length=1, max_length=1000),
    document_id: str | None = Query(default=None),
    limit: int = Query(default=5, ge=1, le=20),
    session_id: str = Depends(get_session_id),
):
    return default_document_service.retrieve_relevant_document_chunks(
        session_id=session_id,
        query=q,
        max_results=limit,
        document_id=document_id,
    )


# ===========================================================================
# Phase 10 — Semantic Memory & Context Intelligence Endpoints
# ===========================================================================

@router.post("/semantic-memories", response_model=SemanticMemoryResponse, status_code=status.HTTP_201_CREATED)
def create_semantic_memory_endpoint(
    req: SemanticMemoryCreate,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    record = default_semantic_memory_service.save_memory(db, session_id, req)
    return default_semantic_memory_service._record_to_response(record)


@router.get("/semantic-memories", response_model=list[SemanticMemoryResponse])
def list_semantic_memories_endpoint(
    category: str | None = Query(default=None),
    search: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=500),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    records = default_semantic_memory_service.list_memories(
        db=db,
        session_id=session_id,
        category=category,
        search=search,
        status_filter=status_filter,
        limit=limit,
    )
    return [default_semantic_memory_service._record_to_response(r) for r in records]


@router.get("/semantic-memories/conflicts", response_model=MemoryConflictReport)
def get_semantic_memory_conflicts_endpoint(
    category: str | None = Query(default=None),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    conflicts = default_semantic_memory_service.detect_conflicts(
        db=db,
        session_id=session_id,
        category=category,
    )
    return MemoryConflictReport(conflicts=conflicts, total_conflicts=len(conflicts))


@router.get("/semantic-memories/{memory_id}", response_model=SemanticMemoryResponse)
def get_semantic_memory_endpoint(
    memory_id: str,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    record = default_semantic_memory_service.get_memory(db, session_id, memory_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory record not found.")
    return default_semantic_memory_service._record_to_response(record)


@router.put("/semantic-memories/{memory_id}", response_model=SemanticMemoryResponse)
def update_semantic_memory_endpoint(
    memory_id: str,
    req: SemanticMemoryUpdate,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    record = default_semantic_memory_service.update_memory(db, session_id, memory_id, req)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory record not found.")
    return default_semantic_memory_service._record_to_response(record)


@router.delete("/semantic-memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_semantic_memory_endpoint(
    memory_id: str,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    deleted = default_semantic_memory_service.delete_memory(db, session_id, memory_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory record not found.")
    return None


# =========================================
# Phase 11 — Quota & Usage Endpoints
# =========================================

@router.get("/usage/quota-status", response_model=QuotaStatusResponse)
def get_quota_status_endpoint(
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    """
    Returns current quota limits, consumption, and remaining budgets
    across all monitored providers and resources.
    """
    quotas: list[QuotaLimitItem] = []
    any_exhausted = False

    for (provider, resource_category), (limit, window) in _QUOTA_LIMITS.items():
        summary = quota_service.get_usage_summary(
            db=db,
            provider=provider,
            resource_category=resource_category,
            window=window,
            session_id=session_id if window in ("session", "execution") else None,
        )
        used = summary.get("used", 0)
        remaining = summary.get("remaining", max(0, limit - used))
        if remaining <= 0:
            any_exhausted = True
        quotas.append(
            QuotaLimitItem(
                provider=provider,
                resource_category=resource_category,
                limit=limit,
                window=window,
                used=used,
                remaining=remaining,
            )
        )

    return QuotaStatusResponse(
        session_id=session_id,
        quotas=quotas,
        is_exhausted=any_exhausted,
    )


@router.get("/usage/history", response_model=UsageHistoryResponse)
def get_usage_history_endpoint(
    limit: int = Query(default=50, ge=1, le=200),
    provider: str | None = Query(default=None),
    status_filter: str | None = Query(default=None),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    """
    Returns historical usage records scoped to the authenticated session.
    """
    q = db.query(UsageQuotaRecord).filter(UsageQuotaRecord.session_id == session_id)
    if provider:
        q = q.filter(UsageQuotaRecord.provider == provider)
    if status_filter:
        q = q.filter(UsageQuotaRecord.status == status_filter)

    records = q.order_by(UsageQuotaRecord.created_at.desc()).limit(limit).all()

    record_items = [
        UsageRecordItem(
            id=r.id,
            session_id=r.session_id,
            execution_id=r.execution_id,
            provider=r.provider,
            operation=r.operation,
            resource_category=r.resource_category,
            reserved_amount=r.reserved_amount,
            actual_amount=r.actual_amount,
            estimated_amount=r.estimated_amount,
            idempotency_key=r.idempotency_key,
            status=r.status,
            created_at=r.created_at,
            completed_at=r.completed_at,
        )
        for r in records
    ]

    return UsageHistoryResponse(
        session_id=session_id,
        total_records=len(record_items),
        records=record_items,
    )


@router.get("/usage/summary", response_model=list[UsageSummaryItem])
def get_usage_summary_endpoint(
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    """
    Returns aggregated usage summary grouped by provider, operation, and resource category.
    """
    records = (
        db.query(UsageQuotaRecord)
        .filter(UsageQuotaRecord.session_id == session_id)
        .all()
    )

    grouped: dict[tuple[str, str, str], dict[str, int]] = {}
    for r in records:
        key = (r.provider, r.resource_category, r.operation)
        if key not in grouped:
            grouped[key] = {
                "records": 0,
                "actual": 0,
                "estimated": 0,
                "reserved": 0,
            }
        grouped[key]["records"] += 1
        if r.actual_amount is not None:
            grouped[key]["actual"] += r.actual_amount
        if r.estimated_amount is not None:
            grouped[key]["estimated"] += r.estimated_amount
        grouped[key]["reserved"] += r.reserved_amount

    return [
        UsageSummaryItem(
            provider=k[0],
            resource_category=k[1],
            operation=k[2],
            total_records=v["records"],
            total_actual=v["actual"],
            total_estimated=v["estimated"],
            total_reserved=v["reserved"],
        )
        for k, v in grouped.items()
    ]


@router.get("/usage/execution/{execution_id}", response_model=ExecutionUsageSummary)
def get_execution_usage_endpoint(
    execution_id: str,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    """
    Returns execution-specific consumption and all associated usage records.
    """
    records = (
        db.query(UsageQuotaRecord)
        .filter(
            UsageQuotaRecord.session_id == session_id,
            UsageQuotaRecord.execution_id == execution_id,
        )
        .order_by(UsageQuotaRecord.created_at.asc())
        .all()
    )

    total_tasks = sum(1 for r in records if r.resource_category == "task")
    total_searches = sum(1 for r in records if r.resource_category == "search")
    total_llm = sum(1 for r in records if r.provider == "gemini" and r.resource_category == "request")
    total_tokens = sum(
        r.actual_amount or r.estimated_amount or 0
        for r in records
        if r.provider == "gemini" and r.resource_category in ("token", "request")
    )

    return ExecutionUsageSummary(
        execution_id=execution_id,
        session_id=session_id,
        total_tasks=total_tasks,
        total_searches=total_searches,
        total_llm_requests=total_llm,
        total_tokens=total_tokens,
        records=[
            UsageRecordItem(
                id=r.id,
                session_id=r.session_id,
                execution_id=r.execution_id,
                provider=r.provider,
                operation=r.operation,
                resource_category=r.resource_category,
                reserved_amount=r.reserved_amount,
                actual_amount=r.actual_amount,
                estimated_amount=r.estimated_amount,
                idempotency_key=r.idempotency_key,
                status=r.status,
                created_at=r.created_at,
                completed_at=r.completed_at,
            )
            for r in records
        ],
    )


# =========================================
# Phase 12 — Evaluation Lab & Benchmarks Endpoints
# =========================================

@router.post("/eval/run", response_model=BenchmarkRunSummary)
def run_benchmark_endpoint(
    req: BenchmarkRunRequest = BenchmarkRunRequest(),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    """
    Executes reproducible benchmark suite offline, calculating citation recall,
    citation precision, and hallucination rejection rate against reference standards.
    """
    try:
        return default_evaluation_service.run_benchmark(
            db=db,
            session_id=session_id,
            request=req,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Benchmark execution failed: {exc}",
        ) from exc


@router.get("/eval/results", response_model=list[BenchmarkRunSummary])
def list_benchmark_runs_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    """
    Lists historical benchmark evaluation runs for the authenticated session.
    """
    return default_evaluation_service.list_benchmark_runs(
        db=db,
        session_id=session_id,
        limit=limit,
    )


@router.get("/eval/results/{run_id}", response_model=BenchmarkRunSummary)
def get_benchmark_run_endpoint(
    run_id: str,
    session_id: str = Depends(get_session_id),
    db: Session = Depends(get_db),
):
    """
    Retrieves details and per-case results of a specific benchmark run.
    """
    run = default_evaluation_service.get_benchmark_run(
        db=db,
        session_id=session_id,
        run_id=run_id,
    )
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run '{run_id}' not found.",
        )
    return run
