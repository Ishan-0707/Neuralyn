"""
=========================================
Neuralyn AI
chat_service.py

Chat orchestration, memory retrieval
and persistence service.

Author: Ishan Kumar
=========================================
"""

from threading import RLock
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from schemas.evidence_schema import SourceEvidence
from schemas.research_plan_schema import ResearchPlanContent
from database import crud
from database.crud import (
    list_chroma_sync_failures,
    save_complete_conversation,
    set_chroma_sync_status,
)
from orchestrator.dag_engine import DAGEngine, DAGExecutionResult, LeaseLostError
from services.provenance_service import ProvenanceExecutionContext
from services.iterative_research_service import (
    IterativeResearchService,
    default_iterative_research_service,
)
from utils.config import settings
from utils.helpers import build_agent_response, start_timer, stop_timer
from utils.logger import logger
from utils.request_budget import RequestDeadlineExceeded
from tools.llm_client import GeminiQuotaError


class ChatService:

    def __init__(self):

        self.orchestrator = None
        self.memory_manager = None
        self._initialization_lock = RLock()

    def _get_orchestrator(self):
        with self._initialization_lock:
            if self.orchestrator is None:
                from orchestrator.orchestrator import Orchestrator
                self.orchestrator = Orchestrator()
        return self.orchestrator

    def _get_memory_manager(self):
        with self._initialization_lock:
            if self.memory_manager is None:
                from memory.memory_manager import MemoryManager
                self.memory_manager = MemoryManager()
        return self.memory_manager

    def generate_research_plan(
        self,
        query: str,
        project_context: dict | None = None,
    ) -> tuple[ResearchPlanContent, bool]:
        return self._get_orchestrator().generate_research_plan(
            query=query,
            project_context=project_context,
        )

    @staticmethod
    def _is_successful_memory_candidate(conversation):
        runs = conversation.agent_runs
        if not runs or not conversation.final_answer:
            return False
        created_at = conversation.created_at
        if not isinstance(created_at, datetime):
            return False
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        else:
            created_at = created_at.astimezone(timezone.utc)
        if created_at < datetime.now(timezone.utc) - timedelta(days=settings.MEMORY_RETENTION_DAYS):
            return False
        if any(run.status != "success" for run in runs):
            return False
        pipeline_statuses = {
            (run.metadata_json or {}).get("pipeline_status")
            for run in runs
            if (run.metadata_json or {}).get("pipeline_status") is not None
        }
        if pipeline_statuses and pipeline_statuses != {"success"}:
            return False
        decision_runs = [run for run in runs if run.agent_name == "Decision Agent"]
        return bool(decision_runs)

    @staticmethod
    def _remove_orphaned_memory(memory_manager, conversation_id, session_id):
        try:
            memory_manager.delete_conversation(conversation_id, session_id)
        except Exception as error:
            logger.error(
                "Could not clean up Chroma memory for deleted conversation (%s).",
                type(error).__name__,
            )

    def retrieve_memories_for_query(
        self,
        query: str,
        session_id: str,
        db: Session | None = None,
        conversation_id: int | None = None,
    ) -> tuple[list, object | None, str | None]:
        memory_manager = None
        memory_warning = None
        memories: list = []
        try:
            memory_manager = self._get_memory_manager()
            memories = memory_manager.retrieve_memories(
                query=query,
                session_id=session_id,
                top_k=settings.CHROMA_TOP_K,
            )
        except (RequestDeadlineExceeded, GeminiQuotaError):
            raise
        except Exception as error:
            logger.warning(
                "Memory retrieval failed (%s); continuing without historical context.",
                type(error).__name__,
            )
            memories = []
            memory_warning = "Historical memory was unavailable for this request."

        if db is not None:
            try:
                from services.semantic_memory_service import default_semantic_memory_service
                semantic_ctx = default_semantic_memory_service.retrieve_context_memories(
                    db=db,
                    session_id=session_id,
                    query=query,
                    top_k=settings.CHROMA_TOP_K,
                    conversation_id=conversation_id,
                )
                for sc in semantic_ctx:
                    memories.append({
                        "text": f"[{sc['category'].upper()}] {sc['text']}",
                        "source": "semantic_memory",
                        "category": sc["category"],
                        "confidence": sc.get("confidence"),
                        "plan_id": sc.get("plan_id"),
                        "execution_id": sc.get("execution_id"),
                        "document_id": sc.get("document_id"),
                    })
            except Exception as sem_err:
                logger.warning("Semantic memory retrieval error: %s", sem_err)

        return memories, memory_manager, memory_warning

    @staticmethod
    def _normalize_pipeline_status(pipeline_result: dict) -> dict:
        fact_check_failed = (pipeline_result.get("fact_check") or {}).get("status") == "failed"
        if fact_check_failed and isinstance(pipeline_result.get("decision"), dict):
            decision = pipeline_result["decision"]
            if decision.get("status") != "failed":
                decision["status"] = "failed"
                decision["claims"] = []
                decision["final_answer"] = "Fact Checker Agent failed. No verified final answer is available."
                decision["metrics_note"] = "Fact Checker Agent failed; no verified final decision is available."
        stage_statuses = [
            stage.get("status", "success")
            for name, stage in pipeline_result.items()
            if name in {"research", "analysis", "critic", "analysis_defense", "fact_check"}
            and isinstance(stage, dict)
        ]
        decision_status = (pipeline_result.get("decision") or {}).get("status", "success")
        all_statuses = [pipeline_result.get("status", "success"), decision_status, *stage_statuses]
        if "failed" in all_statuses:
            pipeline_result["status"] = "failed"
        elif "partial" in all_statuses:
            pipeline_result["status"] = "partial"
        else:
            pipeline_result["status"] = "success"
        return pipeline_result

    def finalize_pipeline_result(
        self,
        query: str,
        session_id: str,
        db: Session,
        pipeline_result: dict,
        project_id: int | None = None,
        conversation_id: int | None = None,
        memory_manager=None,
        memory_warning: str | None = None,
    ) -> dict:
        self._normalize_pipeline_status(pipeline_result)
        conversation = save_complete_conversation(
            db=db,
            session_id=session_id,
            query=query,
            pipeline_result=pipeline_result,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        conversation_id = conversation.id

        pipeline_status = pipeline_result.get("status", "success")
        decision_status = (pipeline_result.get("decision") or {}).get("status", "success")
        memory_eligible = pipeline_status == "success" and decision_status == "success"

        if not memory_eligible:
            set_chroma_sync_status(db, conversation_id, session_id, "excluded")
            pipeline_result["conversation_id"] = conversation_id
            pipeline_result["memory_status"] = "excluded"
            pipeline_result["memory_warning"] = (
                "This result was not indexed because the pipeline did not complete successfully."
            )
            return pipeline_result

        try:
            if memory_manager is None:
                memory_manager = self._get_memory_manager()
            memory_manager.save_memory(
                query=query,
                response=pipeline_result["decision"]["final_answer"],
                session_id=session_id,
                conversation_id=conversation_id,
                timestamp=conversation.created_at,
            )
            status_updated = set_chroma_sync_status(db, conversation_id, session_id, "synced")
            if not status_updated:
                self._remove_orphaned_memory(memory_manager, conversation_id, session_id)
                pipeline_result["conversation_id"] = conversation_id
                pipeline_result["memory_status"] = "excluded"
                pipeline_result["memory_warning"] = (
                    "The conversation was removed before its memory could be synchronized."
                )
                return pipeline_result
            memory_status = "synced"
            # Phase 10: Extract and persist structured semantic memory
            try:
                from services.semantic_memory_service import default_semantic_memory_service
                extracted = default_semantic_memory_service.extract_memories_from_interaction(
                    query=query,
                    response_text=pipeline_result["decision"]["final_answer"],
                    conversation_id=conversation_id,
                )
                for item in extracted:
                    default_semantic_memory_service.save_memory(db, session_id, item)
            except Exception as e:
                logger.warning("Semantic memory extraction warning: %s", e)
        except Exception as error:
            error_type = type(error).__name__
            logger.error("Chroma synchronization failed (%s).", error_type)
            try:
                set_chroma_sync_status(
                    db, conversation_id, session_id, "failed", error_type
                )
            except Exception as status_error:
                db.rollback()
                logger.error(
                    "Could not persist Chroma failure state (%s).",
                    type(status_error).__name__,
                )
            memory_status = "failed"
            memory_warning = "The answer is saved; historical memory indexing needs retry."

        pipeline_result["conversation_id"] = conversation_id
        pipeline_result["memory_status"] = memory_status
        pipeline_result["memory_warning"] = memory_warning
        pipeline_result["evidence_coverage"] = (pipeline_result.get("decision") or {}).get("evidence_coverage")
        return pipeline_result

    def process_query(
        self,
        query: str,
        session_id: str,
        db: Session,
        project_id: int | None = None,
        search_depth: str = "advanced",
        include_domains: list[str] | None = None,
        conversation_id: int | None = None,
    ):
        logger.info("Processing chat request (%s characters).", len(query))
        try:
            memories, memory_manager, memory_warning = self.retrieve_memories_for_query(
                query=query,
                session_id=session_id,
                db=db,
                conversation_id=conversation_id,
            )
            orchestrator = self._get_orchestrator()
            if search_depth == "advanced" and not include_domains:
                pipeline_result = orchestrator.run(query=query, memories=memories)
            else:
                pipeline_result = orchestrator.run(
                    query=query,
                    memories=memories,
                    search_depth=search_depth,
                    include_domains=include_domains,
                )
            return self.finalize_pipeline_result(
                query=query,
                session_id=session_id,
                db=db,
                pipeline_result=pipeline_result,
                project_id=project_id,
                conversation_id=conversation_id,
                memory_manager=memory_manager,
                memory_warning=memory_warning,
            )
        except Exception as error:
            db.rollback()
            logger.error("Chat processing failed (%s).", type(error).__name__)
            raise

    @staticmethod
    def _build_research_stage_from_dag(dag_result: DAGExecutionResult) -> dict:
        global_sid_by_key: dict[tuple[str, str], str] = {}
        sources: list[dict] = []
        for ev in dag_result.all_evidence:
            url_key = str(ev.get("url") or "").strip().casefold()
            title_key = str(ev.get("title") or "").strip().casefold()
            if url_key:
                global_sid_by_key[(url_key, title_key)] = ev["source_id"]
            sources.append(SourceEvidence.model_validate(ev).model_dump(mode="json"))

        aggregated_claims: list[dict] = []
        total_task_time = 0.0
        task_outcomes: dict[str, str] = {}

        for tid in dag_result.completed_tasks:
            res = dag_result.task_results.get(tid, {})
            total_task_time += float(res.get("execution_time") or 0.0)
            task_outcomes[tid] = res.get("status", "succeeded")

            local_to_global: dict[str, str] = {}
            for ev in res.get("evidence", []):
                local_sid = ev.get("source_id")
                url_key = str(ev.get("url") or "").strip().casefold()
                title_key = str(ev.get("title") or "").strip().casefold()
                global_sid = global_sid_by_key.get((url_key, title_key))
                if not global_sid and local_sid:
                    # Match non-URL source by exact title
                    for g_ev in dag_result.all_evidence:
                        if (g_ev.get("title") or "").strip().casefold() == title_key:
                            global_sid = g_ev["source_id"]
                            break
                if local_sid and global_sid:
                    local_to_global[local_sid] = global_sid

            for claim in res.get("claims", []):
                mapped_sids = list(
                    dict.fromkeys(
                        local_to_global[sid]
                        for sid in claim.get("source_ids", [])
                        if sid in local_to_global
                    )
                )
                if mapped_sids and (claim.get("claim") or "").strip():
                    aggregated_claims.append(
                        {
                            "claim_id": f"C{len(aggregated_claims) + 1:02d}",
                            "claim": claim["claim"],
                            "source_ids": mapped_sids,
                            "task_id": tid,
                        }
                    )

        stage_status = "success" if dag_result.all_completed else "partial"
        if not dag_result.completed_tasks:
            stage_status = "failed"

        return build_agent_response(
            agent="Research Agent",
            output=dag_result.combined_summary
            or "No external sources were found across research plan tasks.",
            confidence=None,
            execution_time=round(total_task_time, 3),
            sources=sources,
            status=stage_status,
            metadata={
                "claims": aggregated_claims,
                "provider_status": "failed" if dag_result.is_provider_failure else "succeeded",
                "execution_mode": "dag",
                "completed_tasks": list(dag_result.completed_tasks),
                "failed_tasks": list(dag_result.failed_tasks),
                "blocked_tasks": list(dag_result.blocked_tasks),
                "task_outcomes": task_outcomes,
                "heartbeat_renewals": dag_result.heartbeat_renewals,
            },
        )

    def execute_research_plan_dag(
        self,
        db: Session,
        session_id: str,
        plan_id: str,
        conversation,
        execution_id: str,
        generation: int,
        lease_seconds: int = 300,
        max_concurrency: int = 3,
        search_fn=None,
        llm_fn=None,
        heartbeat_interval: float | None = None,
    ) -> tuple[DAGExecutionResult, dict]:
        pipeline_start = start_timer()
        memories, memory_manager, memory_warning = self.retrieve_memories_for_query(
            query=conversation.query,
            session_id=session_id,
        )

        engine = DAGEngine(
            max_concurrency=max_concurrency,
            search_fn=search_fn,
            llm_fn=llm_fn,
        )
        dag_result = engine.execute_plan_dag(
            db=db,
            session_id=session_id,
            plan_id=plan_id,
            execution_id=execution_id,
            generation=generation,
            search_depth="advanced",
            lease_seconds=lease_seconds,
            heartbeat_interval=heartbeat_interval,
        )

        research_stage = self._build_research_stage_from_dag(dag_result)

        if not dag_result.all_completed:
            partial_status = "partial" if dag_result.completed_tasks else "failed"
            partial_pipeline = {
                "query": conversation.query,
                "status": partial_status,
                "conversation_id": conversation.id,
                "research": research_stage,
                "decision": {
                    "agent": "Decision Agent",
                    "status": partial_status,
                    "final_answer": (
                        dag_result.combined_summary
                        if dag_result.completed_tasks
                        else (dag_result.error or "Research plan execution failed.")
                    ),
                    "confidence": None,
                    "consensus_score": None,
                    "execution_time": 0.0,
                    "claims": [],
                },
                "pipeline_execution_time": stop_timer(pipeline_start),
                "memory_status": "excluded",
            }
            return dag_result, partial_pipeline

        # Renew lease before multi-agent synthesis
        if not crud.renew_research_plan_lease(
            db,
            session_id,
            plan_id,
            execution_id,
            generation,
            lease_seconds=lease_seconds,
        ):
            raise LeaseLostError("Execution lease expired or was superseded before synthesis.")

        orchestrator = self._get_orchestrator()
        provenance_context = ProvenanceExecutionContext(
            session_id=session_id,
            plan_id=plan_id,
            execution_id=execution_id,
            execution_generation=generation,
            conversation_id=conversation.id,
        )
        pipeline_result = orchestrator.synthesize_from_research(
            query=conversation.query,
            research=research_stage,
            memories=memories,
            pipeline_start=pipeline_start,
            db=db,
            provenance_context=provenance_context,
        )

        # -------------------------------------------------------------------
        # Phase 7 — Iterative Research & Sufficiency Assessment Loop
        # -------------------------------------------------------------------
        fact_check_stage = pipeline_result.get("fact_check", {})
        findings = fact_check_stage.get("findings") or (fact_check_stage.get("metadata") or {}).get("findings") or []
        critic_stage = pipeline_result.get("critic", {})
        critic_output = critic_stage.get("output", "")

        existing_plan_tasks = crud.get_research_plan_tasks(db, session_id, plan_id)
        existing_task_ids = [t.task_id for t in existing_plan_tasks]

        sufficiency_assessment = default_iterative_research_service.assess_research_sufficiency(
            query=conversation.query,
            fact_check_findings=findings,
            critic_output=critic_output,
            sources=research_stage.get("sources", []),
            current_iteration=1,
            existing_task_ids=existing_task_ids,
        )

        iteration_history = [
            {
                "iteration_number": 1,
                "verdict": sufficiency_assessment.verdict,
                "summary": sufficiency_assessment.summary,
                "tasks_executed": list(dag_result.completed_tasks),
                "is_sufficient": sufficiency_assessment.is_sufficient,
            }
        ]

        if not sufficiency_assessment.is_sufficient and sufficiency_assessment.follow_up_tasks:
            logger.info(
                "IterativeResearch | Iteration 1 insufficient (%s); executing %s follow-up task(s)",
                sufficiency_assessment.verdict,
                len(sufficiency_assessment.follow_up_tasks),
            )
            # Append follow-up tasks to the research plan
            new_tasks = default_iterative_research_service.append_and_execute_follow_up_tasks(
                db=db,
                session_id=session_id,
                plan_id=plan_id,
                execution_id=execution_id,
                generation=generation,
                follow_up_tasks=sufficiency_assessment.follow_up_tasks,
                lease_seconds=lease_seconds,
            )

            if new_tasks:
                # Execute remaining uncompleted tasks with existing engine & lease
                dag_result_iter2 = engine.execute_plan_dag(
                    db=db,
                    session_id=session_id,
                    plan_id=plan_id,
                    execution_id=execution_id,
                    generation=generation,
                    search_depth="advanced",
                    lease_seconds=lease_seconds,
                    heartbeat_interval=heartbeat_interval,
                )
                if dag_result_iter2.completed_tasks:
                    dag_result = dag_result_iter2
                    research_stage = self._build_research_stage_from_dag(dag_result)

                    # Re-synthesize with consolidated evidence
                    pipeline_result = orchestrator.synthesize_from_research(
                        query=conversation.query,
                        research=research_stage,
                        memories=memories,
                        pipeline_start=pipeline_start,
                        db=db,
                        provenance_context=provenance_context,
                    )

                iteration_history.append({
                    "iteration_number": 2,
                    "verdict": "iteration_exhausted",
                    "summary": f"Follow-up research completed. Tasks: {list(dag_result_iter2.completed_tasks)}",
                    "tasks_executed": list(dag_result_iter2.completed_tasks),
                    "is_sufficient": True,
                })

        pipeline_result["iteration_history"] = iteration_history
        pipeline_result["sufficiency_assessment"] = sufficiency_assessment.model_dump(mode="json")

        pipeline_result = self.finalize_pipeline_result(
            query=conversation.query,
            session_id=session_id,
            db=db,
            pipeline_result=pipeline_result,
            project_id=conversation.project_id,
            conversation_id=conversation.id,
            memory_manager=memory_manager,
            memory_warning=memory_warning,
        )
        return dag_result, pipeline_result

    def retry_memory_sync(self, db: Session, session_id: str, limit: int = 25):
        manager = self._get_memory_manager()
        conversations = list_chroma_sync_failures(db, session_id, limit)
        outcomes = []
        for conversation in conversations:
            if not self._is_successful_memory_candidate(conversation):
                set_chroma_sync_status(db, conversation.id, session_id, "excluded")
                outcomes.append({"conversation_id": conversation.id, "status": "excluded"})
                continue
            try:
                manager.save_memory(
                    query=conversation.query,
                    response=conversation.final_answer or "",
                    session_id=session_id,
                    conversation_id=conversation.id,
                    timestamp=conversation.created_at,
                )
                status_updated = set_chroma_sync_status(db, conversation.id, session_id, "synced")
                if not status_updated:
                    self._remove_orphaned_memory(manager, conversation.id, session_id)
                    outcomes.append({"conversation_id": conversation.id, "status": "excluded"})
                    continue
                outcomes.append({"conversation_id": conversation.id, "status": "synced"})
            except Exception as error:
                error_type = type(error).__name__
                logger.error("Chroma retry failed (%s).", error_type)
                db.rollback()
                try:
                    set_chroma_sync_status(db, conversation.id, session_id, "failed", error_type)
                except Exception as status_error:
                    db.rollback()
                    logger.error(
                        "Could not persist Chroma retry failure (%s).",
                        type(status_error).__name__,
                    )
                outcomes.append({"conversation_id": conversation.id, "status": "failed"})
        return outcomes


chat_service = ChatService()