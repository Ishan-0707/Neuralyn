"""
=========================================
Neuralyn AI
test_dag_engine.py

Unit and Integration Tests for Phase 4 DAG Engine
Author: Ishan Kumar
=========================================
"""

import threading
import time
import pytest
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from database import crud
from database.models import (
    Conversation,
    Project,
    ResearchPlan,
    ResearchTask,
    ResearchTaskAttempt,
    ResearchTaskDependency,
)
from orchestrator.dag_engine import (
    CyclicDependencyError,
    DAGEngine,
    DAGEngineError,
    GraphValidationError,
    LeaseHeartbeat,
    LeaseLostError,
    MissingDependencyError,
    ProviderExecutionError,
    TaskContext,
    TaskExecutionError,
    execute_single_task,
    validate_dag_graph,
)
from tools.llm_client import GeminiQuotaError
from utils.request_budget import RequestDeadlineExceeded
from schemas.evidence_schema import ResearchClaim, ResearchReport


# ============================================================================
# Helpers & Fixtures
# ============================================================================

SESSION_ID = "11111111-1111-4111-8111-111111111111"


def create_test_plan(
    db_session,
    tasks_def: list[dict],
    plan_id: str | None = None,
    session_id: str = SESSION_ID,
) -> tuple[ResearchPlan, str]:
    """Helper to create a project, conversation, plan, and tasks in DB."""
    plan_uuid = plan_id or f"plan-{uuid4().hex[:8]}"

    project = Project(
        session_id=session_id,
        name=f"Test Project {plan_uuid}",
    )
    db_session.add(project)
    db_session.flush()

    conv = Conversation(
        session_id=session_id,
        project_id=project.id,
        query="Test DAG Query",
    )
    db_session.add(conv)
    db_session.flush()

    plan = ResearchPlan(
        id=plan_uuid,
        session_id=session_id,
        conversation_id=conv.id,
        project_id=project.id,
        generation_request_id=f"req-{plan_uuid}",
        status="approved",
        version=1,
        content_digest="test_digest",
        approved_version=1,
        approved_digest="test_digest",
        title="Test DAG Plan",
        summary="Test DAG Engine Summary",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(plan)
    db_session.flush()

    for idx, tdef in enumerate(tasks_def, start=1):
        task = ResearchTask(
            session_id=session_id,
            plan_id=plan_uuid,
            task_id=tdef["task_id"],
            position=idx,
            objective=tdef.get("objective", f"Objective for {tdef['task_id']}"),
            search_query=tdef.get("search_query", f"Query for {tdef['task_id']}"),
            status="pending",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        db_session.add(task)
        db_session.flush()

        for dep_id in tdef.get("dependencies", []):
            dep = ResearchTaskDependency(
                session_id=session_id,
                plan_id=plan_uuid,
                task_id=tdef["task_id"],
                depends_on_task_id=dep_id,
            )
            db_session.add(dep)

    db_session.commit()
    return plan, plan_uuid


# ============================================================================
# 1. Graph Validation & Cycle Detection Tests
# ============================================================================

def test_validate_dag_graph_valid_linear():
    tasks = [
        {"task_id": "T1", "dependencies": []},
        {"task_id": "T2", "dependencies": ["T1"]},
        {"task_id": "T3", "dependencies": ["T2"]},
    ]
    validate_dag_graph(tasks)  # should not raise


def test_validate_dag_graph_valid_diamond():
    tasks = [
        {"task_id": "root", "dependencies": []},
        {"task_id": "branch_a", "dependencies": ["root"]},
        {"task_id": "branch_b", "dependencies": ["root"]},
        {"task_id": "join", "dependencies": ["branch_a", "branch_b"]},
    ]
    validate_dag_graph(tasks)  # should not raise


def test_validate_dag_graph_independent_nodes():
    tasks = [
        {"task_id": "A", "dependencies": []},
        {"task_id": "B", "dependencies": []},
        {"task_id": "C", "dependencies": []},
    ]
    validate_dag_graph(tasks)  # should not raise


def test_validate_dag_graph_self_dependency():
    tasks = [
        {"task_id": "A", "dependencies": ["A"]},
    ]
    with pytest.raises(CyclicDependencyError, match="cannot depend on itself"):
        validate_dag_graph(tasks)


def test_validate_dag_graph_direct_cycle():
    tasks = [
        {"task_id": "A", "dependencies": ["B"]},
        {"task_id": "B", "dependencies": ["A"]},
    ]
    with pytest.raises(CyclicDependencyError, match="cycle"):
        validate_dag_graph(tasks)


def test_validate_dag_graph_indirect_cycle():
    tasks = [
        {"task_id": "A", "dependencies": ["C"]},
        {"task_id": "B", "dependencies": ["A"]},
        {"task_id": "C", "dependencies": ["B"]},
    ]
    with pytest.raises(CyclicDependencyError, match="cycle"):
        validate_dag_graph(tasks)


def test_validate_dag_graph_missing_dependency():
    tasks = [
        {"task_id": "A", "dependencies": ["NON_EXISTENT"]},
    ]
    with pytest.raises(MissingDependencyError, match="unknown dependency"):
        validate_dag_graph(tasks)


def test_validate_dag_graph_duplicate_task_id():
    tasks = [
        {"task_id": "A", "dependencies": []},
        {"task_id": "A", "dependencies": []},
    ]
    with pytest.raises(GraphValidationError, match="Duplicate"):
        validate_dag_graph(tasks)


def test_validate_dag_graph_missing_task_id():
    tasks = [
        {"dependencies": []},
    ]
    with pytest.raises(GraphValidationError, match="missing required task_id"):
        validate_dag_graph(tasks)


# ============================================================================
# 2. execute_single_task Tests
# ============================================================================

def test_execute_single_task_success():
    ctx = TaskContext(
        task_id="T1",
        objective="Investigate quantum computing milestones",
        search_query="quantum computing latest milestones",
    )

    mock_search = lambda query, **kw: [
        {"title": "Quantum Paper", "url": "https://example.com/quantum", "content": "Breakthrough in 2026."}
    ]

    mock_llm = lambda prompt, schema: ResearchReport(
        summary="Quantum computing reached significant milestones.",
        claims=[
            ResearchClaim(
                claim_id="C1",
                claim="Quantum breakthrough occurred in 2026.",
                source_ids=["S01"],
            )
        ],
    )

    res = execute_single_task(ctx, search_fn=mock_search, llm_fn=mock_llm)
    assert res["status"] == "succeeded"
    assert res["task_id"] == "T1"
    assert len(res["evidence"]) == 1
    assert res["evidence"][0]["source_id"] == "S01"
    assert res["provider_status"] == "succeeded"
    assert "milestones" in res["summary"]
    assert len(res["claims"]) == 1


def test_execute_single_task_no_evidence_clean_outcome():
    """Verify empty search results produce 'no_evidence' status, not provider failure."""
    ctx = TaskContext(
        task_id="T_empty",
        objective="Find obscure unpublished manuscript",
        search_query="obscure manuscript nonexistent query",
    )

    mock_search = lambda query, **kw: []

    res = execute_single_task(ctx, search_fn=mock_search)
    assert res["status"] == "no_evidence"
    assert res["task_id"] == "T_empty"
    assert res["evidence"] == []
    assert res["claims"] == []
    assert res["provider_status"] == "succeeded"


def test_execute_single_task_provider_timeout():
    ctx = TaskContext(
        task_id="T_timeout",
        objective="Search timeout scenario",
        search_query="timeout test",
    )

    def mock_timeout(query, **kw):
        raise TimeoutError("Connection to search provider timed out.")

    with pytest.raises(ProviderExecutionError) as exc_info:
        execute_single_task(ctx, search_fn=mock_timeout)
    assert exc_info.value.provider_status == "timeout"
    assert exc_info.value.task_id == "T_timeout"


def test_execute_single_task_provider_unavailable():
    ctx = TaskContext(
        task_id="T_unavail",
        objective="Search unavailable scenario",
        search_query="unavail test",
    )

    def mock_unavailable(query, **kw):
        raise ValueError("TAVILY_API_KEY is not set.")

    with pytest.raises(ProviderExecutionError) as exc_info:
        execute_single_task(ctx, search_fn=mock_unavailable)
    assert exc_info.value.provider_status == "unavailable"


def test_execute_single_task_upstream_context_injected():
    ctx = TaskContext(
        task_id="T2",
        objective="Deep dive into battery chemistry",
        search_query="solid state battery chemistry",
        upstream_results={
            "T1": {"summary": "T1 established lithium metal anodes as prerequisite."}
        },
    )

    captured_prompt = []

    def mock_search(query, **kw):
        return [{"title": "Solid State", "url": "https://example.com/battery", "content": "Electrolyte details."}]

    def mock_llm(prompt, schema):
        captured_prompt.append(prompt)
        return ResearchReport(
            summary="Solid state electrolyte chemistry analyzed.",
            claims=[ResearchClaim(claim_id="C1", claim="Solid state uses ceramic separator.", source_ids=["S01"])],
        )

    res = execute_single_task(ctx, search_fn=mock_search, llm_fn=mock_llm)
    assert res["status"] == "succeeded"
    assert len(captured_prompt) == 1
    assert "T1 established lithium metal anodes" in captured_prompt[0]


# ============================================================================
# 3. DAGEngine Integration & Persistence Tests
# ============================================================================

def test_dag_engine_linear_execution(db_session):
    """Linear dependency: T1 -> T2 -> T3 executes in order, all succeed."""
    tasks_def = [
        {"task_id": "T1", "search_query": "query 1", "dependencies": []},
        {"task_id": "T2", "search_query": "query 2", "dependencies": ["T1"]},
        {"task_id": "T3", "search_query": "query 3", "dependencies": ["T2"]},
    ]
    plan, plan_id = create_test_plan(db_session, tasks_def)

    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )
    assert generation is not None

    def mock_search(query, **kw):
        return [{"title": f"Source for {query}", "url": f"https://example.com/{query.replace(' ', '_')}", "content": "Facts."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Report for task.",
            claims=[ResearchClaim(claim_id="C1", claim="Factual claim.", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search, llm_fn=mock_llm)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is True
    assert result.completed_tasks == ["T1", "T2", "T3"]
    assert result.failed_tasks == []
    assert result.blocked_tasks == []
    assert len(result.all_evidence) == 3
    assert [ev["source_id"] for ev in result.all_evidence] == ["S01", "S02", "S03"]

    # Check database persistence
    db_tasks = crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)
    assert len(db_tasks) == 3
    for dt in db_tasks:
        assert dt.status == "completed"
        assert dt.result_json is not None
        assert dt.result_json["status"] == "succeeded"

    # Check attempt records
    attempts = db_session.query(ResearchTaskAttempt).filter_by(plan_id=plan_id).all()
    assert len(attempts) == 3
    for att in attempts:
        assert att.status == "succeeded"


def test_dag_engine_diamond_dependency_execution(db_session):
    """Diamond: Root -> [BranchA, BranchB] -> Join. Concurrency=2."""
    tasks_def = [
        {"task_id": "root", "search_query": "root query", "dependencies": []},
        {"task_id": "branch_a", "search_query": "branch a query", "dependencies": ["root"]},
        {"task_id": "branch_b", "search_query": "branch b query", "dependencies": ["root"]},
        {"task_id": "join", "search_query": "join query", "dependencies": ["branch_a", "branch_b"]},
    ]
    plan, plan_id = create_test_plan(db_session, tasks_def)

    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    execution_order = []

    def mock_search(query, **kw):
        execution_order.append(query)
        return [{"title": "Data", "url": f"https://example.com/{query}", "content": "Content."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Branch summary",
            claims=[ResearchClaim(claim_id="C1", claim="Branch claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search, llm_fn=mock_llm)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is True
    # root must be first, join must be last
    assert execution_order[0] == "root query"
    assert execution_order[-1] == "join query"


def test_dag_engine_failure_containment_and_blocked_propagation(db_session):
    """
    Graph:
      RootA (fails) -> DownstreamA (should be blocked)
      RootB (independent, succeeds)
    """
    tasks_def = [
        {"task_id": "RootA", "search_query": "query root A", "dependencies": []},
        {"task_id": "DownstreamA", "search_query": "query down A", "dependencies": ["RootA"]},
        {"task_id": "RootB", "search_query": "query root B", "dependencies": []},
    ]
    plan, plan_id = create_test_plan(db_session, tasks_def)

    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    def mock_search(query, **kw):
        if "root A" in query:
            raise ConnectionError("Upstream search provider crashed.")
        return [{"title": "Root B data", "url": "https://example.com/b", "content": "Facts B."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Root B summary",
            claims=[ResearchClaim(claim_id="C1", claim="B claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search, llm_fn=mock_llm)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is False
    assert "RootB" in result.completed_tasks
    assert "RootA" in result.failed_tasks
    assert "DownstreamA" in result.blocked_tasks

    # Verify DownstreamA is persisted as failed with blocked error message
    db_tasks = {t.task_id: t for t in crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)}
    assert db_tasks["RootA"].status == "failed"
    assert db_tasks["RootB"].status == "completed"
    assert db_tasks["DownstreamA"].status == "failed"
    assert "Blocked by failed upstream" in db_tasks["DownstreamA"].error_message


def test_dag_engine_provider_failure_reporting(db_session):
    """Provider failure flags is_provider_failure and is_timeout accurately."""
    tasks_def = [
        {"task_id": "T_prov", "search_query": "prov timeout query", "dependencies": []},
    ]
    plan, plan_id = create_test_plan(db_session, tasks_def)

    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    def mock_timeout(query, **kw):
        raise TimeoutError("Search provider gateway timeout.")

    engine = DAGEngine(max_concurrency=1, search_fn=mock_timeout)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is False
    assert result.is_provider_failure is True
    assert result.is_timeout is True
    assert "T_prov" in result.failed_tasks


def test_dag_engine_skips_already_completed_tasks_on_retry(db_session):
    """When a plan is retried, already completed tasks are skipped."""
    tasks_def = [
        {"task_id": "T1", "search_query": "query 1", "dependencies": []},
        {"task_id": "T2", "search_query": "query 2", "dependencies": ["T1"]},
    ]
    plan, plan_id = create_test_plan(db_session, tasks_def)

    execution_id_1 = str(uuid4())
    gen1 = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id_1, lease_seconds=300
    )

    executed_queries = []

    def mock_search(query, **kw):
        executed_queries.append(query)
        if "query 2" in query:
            raise ConnectionError("Temporary glitch on T2.")
        return [{"title": "Data", "url": f"https://example.com/{query}", "content": "Facts."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Report",
            claims=[ResearchClaim(claim_id="C1", claim="Claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=1, search_fn=mock_search, llm_fn=mock_llm)
    res1 = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id_1, gen1)
    assert res1.completed_tasks == ["T1"]
    assert res1.failed_tasks == ["T2"]
    crud.transition_research_plan_execution(db_session, SESSION_ID, plan_id, execution_id_1, gen1, "failed", error="T2 failed")

    # Retry the plan: claim with generation 2
    executed_queries.clear()
    execution_id_2 = str(uuid4())
    gen2 = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id_2, lease_seconds=300
    )
    assert gen2 == gen1 + 1

    # On retry, mock_search succeeds for all
    def mock_search_retry(query, **kw):
        executed_queries.append(query)
        return [{"title": "Data", "url": f"https://example.com/{query}", "content": "Facts."}]

    engine2 = DAGEngine(max_concurrency=1, search_fn=mock_search_retry, llm_fn=mock_llm)
    res2 = engine2.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id_2, gen2)

    assert res2.all_completed is True
    # Only T2 should have executed in the retry, T1 was already completed!
    assert executed_queries == ["query 2"]


def test_dag_engine_bounded_concurrency_and_parallel_roots(db_session):
    """Independent root tasks execute concurrently without exceeding max_concurrency."""
    tasks_def = [
        {"task_id": "R1", "search_query": "q1", "dependencies": []},
        {"task_id": "R2", "search_query": "q2", "dependencies": []},
        {"task_id": "R3", "search_query": "q3", "dependencies": []},
        {"task_id": "R4", "search_query": "q4", "dependencies": []},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    lock = threading.Lock()
    active = 0
    peak_active = 0

    def mock_search(query, **kw):
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        return [{"title": f"Src {query}", "url": f"https://example.com/{query}", "content": "Info."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Done",
            claims=[ResearchClaim(claim_id="C1", claim="Claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search, llm_fn=mock_llm)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is True
    assert len(result.completed_tasks) == 4
    assert peak_active == 2


def test_dag_engine_task_isolation_and_selective_upstream_propagation(db_session):
    """
    Two independent branches:
      A1 -> A2
      B1 -> B2
    Verifies each node runs its own search query, persists its own evidence,
    and downstream nodes receive ONLY their own upstream dependencies' outputs.
    """
    tasks_def = [
        {"task_id": "A1", "objective": "Obj A1", "search_query": "query alpha one", "dependencies": []},
        {"task_id": "B1", "objective": "Obj B1", "search_query": "query beta one", "dependencies": []},
        {"task_id": "A2", "objective": "Obj A2", "search_query": "query alpha two", "dependencies": ["A1"]},
        {"task_id": "B2", "objective": "Obj B2", "search_query": "query beta two", "dependencies": ["B1"]},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    seen_queries = []
    prompts_by_query = {}
    lock = threading.Lock()

    def mock_search(query, **kw):
        with lock:
            seen_queries.append(query)
        slug = query.replace(" ", "_")
        return [{"title": f"Doc {query}", "url": f"https://example.com/{slug}", "content": f"Body for {query}."}]

    def mock_llm(prompt, schema):
        if "query alpha one" in prompt:
            return ResearchReport(
                summary="ALPHA_ROOT_FINDING",
                claims=[ResearchClaim(claim_id="C1", claim="Alpha root", source_ids=["S01"])],
            )
        if "query beta one" in prompt:
            return ResearchReport(
                summary="BETA_ROOT_FINDING",
                claims=[ResearchClaim(claim_id="C1", claim="Beta root", source_ids=["S01"])],
            )
        with lock:
            if "query alpha two" in prompt:
                prompts_by_query["A2"] = prompt
                return ResearchReport(
                    summary="ALPHA_CHILD_FINDING",
                    claims=[ResearchClaim(claim_id="C1", claim="Alpha child", source_ids=["S01"])],
                )
            prompts_by_query["B2"] = prompt
            return ResearchReport(
                summary="BETA_CHILD_FINDING",
                claims=[ResearchClaim(claim_id="C1", claim="Beta child", source_ids=["S01"])],
            )

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search, llm_fn=mock_llm)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is True
    assert set(seen_queries) == {"query alpha one", "query beta one", "query alpha two", "query beta two"}
    assert "ALPHA_ROOT_FINDING" in prompts_by_query["A2"]
    assert "BETA_ROOT_FINDING" not in prompts_by_query["A2"]
    assert "BETA_ROOT_FINDING" in prompts_by_query["B2"]
    assert "ALPHA_ROOT_FINDING" not in prompts_by_query["B2"]

    db_tasks = {t.task_id: t for t in crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)}
    assert db_tasks["A1"].result_json["evidence"][0]["url"] == "https://example.com/query_alpha_one"
    assert db_tasks["B1"].result_json["evidence"][0]["url"] == "https://example.com/query_beta_one"
    assert len(result.all_evidence) == 4


def test_dag_engine_multihop_blocking_reverse_task_order(db_session):
    """Multi-hop failure blocks all transitive dependents regardless of DB task order."""
    tasks_def = [
        {"task_id": "C_leaf", "search_query": "qC", "dependencies": ["B_mid"]},
        {"task_id": "B_mid", "search_query": "qB", "dependencies": ["A_root"]},
        {"task_id": "A_root", "search_query": "qA", "dependencies": []},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    def mock_search(query, **kw):
        raise ConnectionError("Provider down")

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is False
    assert result.failed_tasks == ["A_root"]
    assert set(result.blocked_tasks) == {"B_mid", "C_leaf"}

    db_tasks = {t.task_id: t for t in crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)}
    assert db_tasks["A_root"].status == "failed"
    assert db_tasks["B_mid"].status == "failed"
    assert db_tasks["C_leaf"].status == "failed"
    assert "Blocked by failed upstream" in db_tasks["B_mid"].error_message
    assert "Blocked by failed upstream" in db_tasks["C_leaf"].error_message


def test_dag_engine_empty_evidence_distinct_from_sanitized_provider_failure(db_session):
    """
    Task with empty search completes as 'no_evidence'; sibling task with provider failure
    fails without leaking raw credentials or error details.
    """
    tasks_def = [
        {"task_id": "T_empty", "search_query": "empty query", "dependencies": []},
        {"task_id": "T_secret_fail", "search_query": "secret fail query", "dependencies": []},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    def mock_search(query, **kw):
        if "secret fail" in query:
            raise RuntimeError("HTTP 502 with api_key=tvly-SECRET-DO-NOT-LEAK")
        return []

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is False
    assert result.completed_tasks == ["T_empty"]
    assert result.failed_tasks == ["T_secret_fail"]
    assert result.is_provider_failure is True
    assert "tvly-SECRET-DO-NOT-LEAK" not in (result.error or "")

    db_tasks = {t.task_id: t for t in crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)}
    assert db_tasks["T_empty"].status == "completed"
    assert db_tasks["T_empty"].result_json["status"] == "no_evidence"
    assert db_tasks["T_empty"].result_json["evidence"] == []
    assert db_tasks["T_secret_fail"].status == "failed"
    assert "tvly-SECRET-DO-NOT-LEAK" not in (db_tasks["T_secret_fail"].error_message or "")


def test_dag_engine_dependent_task_waits_for_upstream_finish(db_session):
    """Dependent task starts strictly after upstream dependency finishes."""
    tasks_def = [
        {"task_id": "Parent", "search_query": "q_parent", "dependencies": []},
        {"task_id": "Child", "search_query": "q_child", "dependencies": ["Parent"]},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    events = []

    def mock_search(query, **kw):
        events.append((query, "start"))
        time.sleep(0.05)
        events.append((query, "end"))
        return [{"title": f"Src {query}", "url": f"https://example.com/{query}", "content": "Data."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Summary",
            claims=[ResearchClaim(claim_id="C1", claim="Claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search, llm_fn=mock_llm)
    result = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert result.all_completed is True
    assert events == [
        ("q_parent", "start"),
        ("q_parent", "end"),
        ("q_child", "start"),
        ("q_child", "end"),
    ]


def test_dag_engine_lease_fencing_blocks_stale_execution(db_session):
    """A stale generation cannot start tasks or overwrite newer generation results."""
    tasks_def = [
        {"task_id": "T1", "search_query": "q1", "dependencies": []},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)

    stale_exec_id = str(uuid4())
    t0 = datetime.now(timezone.utc) - timedelta(seconds=600)
    gen1 = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=stale_exec_id, lease_seconds=10, now=t0
    )
    assert gen1 == 1

    # Newer execution reclaims expired lease -> generation increments to 2
    fresh_exec_id = str(uuid4())
    gen2 = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=fresh_exec_id, lease_seconds=300
    )
    assert gen2 == 2

    # Stale worker attempts to execute under gen1 while T1 is still pending
    stale_search_called = False

    def stale_search(query, **kw):
        nonlocal stale_search_called
        stale_search_called = True
        return [{"title": "Stale Result", "url": "https://example.com/stale", "content": "Stale."}]

    def fresh_search(query, **kw):
        return [{"title": "Fresh Result", "url": "https://example.com/fresh", "content": "Fresh."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Fresh summary",
            claims=[ResearchClaim(claim_id="C1", claim="Fresh claim", source_ids=["S01"])],
        )

    stale_engine = DAGEngine(max_concurrency=1, search_fn=stale_search, llm_fn=mock_llm)
    with pytest.raises(LeaseLostError):
        stale_engine.execute_plan_dag(db_session, SESSION_ID, plan_id, stale_exec_id, gen1)

    assert stale_search_called is False

    # T1 must remain pending in DB so gen2 can execute it cleanly
    db_tasks_before_fresh = crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)
    assert db_tasks_before_fresh[0].status == "pending"

    fresh_engine = DAGEngine(max_concurrency=1, search_fn=fresh_search, llm_fn=mock_llm)
    fresh_res = fresh_engine.execute_plan_dag(db_session, SESSION_ID, plan_id, fresh_exec_id, gen2)
    assert fresh_res.all_completed is True

    db_tasks = crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)
    assert db_tasks[0].status == "completed"
    assert db_tasks[0].result_json["summary"] == "Fresh summary"
    assert db_tasks[0].result_json["evidence"][0]["url"] == "https://example.com/fresh"


def test_dag_engine_heartbeat_renewal_and_cleanup_on_completion(db_session, monkeypatch):
    """Lease heartbeat renews active lease while tasks run and stops upon completion."""
    tasks_def = [
        {"task_id": "T1", "search_query": "slow query", "dependencies": []},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=5
    )

    renew_calls = []
    real_renew = crud.renew_research_plan_lease

    def spy_renew(*args, **kwargs):
        res = real_renew(*args, **kwargs)
        renew_calls.append(res)
        return res

    monkeypatch.setattr(crud, "renew_research_plan_lease", spy_renew)

    def slow_search(query, **kw):
        time.sleep(0.18)
        return [{"title": "Slow Doc", "url": "https://example.com/slow", "content": "Slow data."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Slow done",
            claims=[ResearchClaim(claim_id="C1", claim="Slow claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=1, search_fn=slow_search, llm_fn=mock_llm)
    result = engine.execute_plan_dag(
        db_session,
        SESSION_ID,
        plan_id,
        execution_id,
        generation,
        lease_seconds=5,
        heartbeat_interval=0.05,
    )

    assert result.all_completed is True
    assert result.heartbeat_renewals >= 2
    assert len(renew_calls) >= 2
    assert all(renew_calls)


def test_dag_engine_heartbeat_renewal_failure_aborts_and_prevents_writes(db_session, monkeypatch):
    """If lease renewal fails mid-execution, engine raises LeaseLostError and skips writing results."""
    tasks_def = [
        {"task_id": "T1", "search_query": "q1", "dependencies": []},
        {"task_id": "T2", "search_query": "q2", "dependencies": ["T1"]},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=5
    )

    monkeypatch.setattr(crud, "renew_research_plan_lease", lambda *args, **kwargs: False)

    t2_called = False

    def slow_search(query, **kw):
        nonlocal t2_called
        if query == "q2":
            t2_called = True
        time.sleep(0.12)
        return [{"title": "Doc", "url": f"https://example.com/{query}", "content": "Data."}]

    def mock_llm(prompt, schema):
        return ResearchReport(
            summary="Summary",
            claims=[ResearchClaim(claim_id="C1", claim="Claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=1, search_fn=slow_search, llm_fn=mock_llm)
    with pytest.raises(LeaseLostError):
        engine.execute_plan_dag(
            db_session,
            SESSION_ID,
            plan_id,
            execution_id,
            generation,
            lease_seconds=5,
            heartbeat_interval=0.04,
        )

    assert t2_called is False
    db_tasks = {t.task_id: t for t in crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)}
    assert db_tasks["T1"].status != "completed"
    assert db_tasks["T2"].status == "pending"


def test_dag_engine_concurrent_fatal_deadline_drains_and_cleans_up_running_tasks(db_session):
    """
    When one concurrent branch raises RequestDeadlineExceeded:
    - No new tasks are scheduled.
    - In-flight branches finish/drain cleanly without staying 'running'.
    - Completed independent branch work is preserved; unstarted pending work stays 'pending'.
    """
    tasks_def = [
        {"task_id": "T_ok", "search_query": "fast ok", "dependencies": []},
        {"task_id": "T_deadline", "search_query": "slow deadline", "dependencies": []},
        {"task_id": "T_cooperate", "search_query": "cooperate", "dependencies": []},
        {"task_id": "T_downstream", "search_query": "downstream", "dependencies": ["T_ok", "T_cooperate"]},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    def mock_search(query, **kw):
        if query == "fast ok":
            return [{"title": "Fast", "url": "https://example.com/fast", "content": "Fast."}]
        if query == "slow deadline":
            time.sleep(0.05)
            raise RequestDeadlineExceeded("Deadline hit")
        # T_cooperate stays in search slightly longer so cancel_event is set before its LLM stage
        time.sleep(0.15)
        return [{"title": "Coop", "url": "https://example.com/coop", "content": "Coop."}]

    llm_calls = []

    def mock_llm(prompt, schema):
        llm_calls.append(prompt)
        return ResearchReport(
            summary="Done",
            claims=[ResearchClaim(claim_id="C1", claim="Claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=3, search_fn=mock_search, llm_fn=mock_llm)
    with pytest.raises(RequestDeadlineExceeded):
        engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    # T_cooperate stopped before calling LLM, T_downstream was never scheduled
    assert len(llm_calls) == 1

    db_tasks = {t.task_id: t for t in crud.get_research_plan_tasks(db_session, SESSION_ID, plan_id)}
    assert db_tasks["T_ok"].status == "completed"
    assert db_tasks["T_deadline"].status == "failed"
    assert db_tasks["T_cooperate"].status == "failed"
    assert db_tasks["T_downstream"].status == "pending"
    assert all(t.status != "running" for t in db_tasks.values())

    attempts = db_session.query(ResearchTaskAttempt).filter_by(plan_id=plan_id).all()
    assert all(att.status != "started" for att in attempts)


def test_dag_engine_provider_attribution_distinguishes_tavily_and_gemini(db_session):
    """Attempts record 'tavily', 'tavily+gemini', and 'gemini' accurately per execution path."""
    tasks_def = [
        {"task_id": "T_both", "search_query": "q_both", "dependencies": []},
        {"task_id": "T_tavily_only", "search_query": "q_empty", "dependencies": []},
        {"task_id": "T_gemini_fail", "search_query": "q_gem_fail", "dependencies": []},
    ]
    _, plan_id = create_test_plan(db_session, tasks_def)
    execution_id = str(uuid4())
    generation = crud.claim_research_plan_execution(
        db_session, SESSION_ID, plan_id, expected_version=1, execution_id=execution_id, lease_seconds=300
    )

    def mock_search(query, **kw):
        if query == "q_empty":
            return []
        return [{"title": f"Src {query}", "url": f"https://example.com/{query}", "content": "Data."}]

    def mock_llm(prompt, schema):
        if "q_gem_fail" in prompt:
            raise RuntimeError("Gemini structured parsing error")
        return ResearchReport(
            summary="Report",
            claims=[ResearchClaim(claim_id="C1", claim="Claim", source_ids=["S01"])],
        )

    engine = DAGEngine(max_concurrency=2, search_fn=mock_search, llm_fn=mock_llm)
    res = engine.execute_plan_dag(db_session, SESSION_ID, plan_id, execution_id, generation)

    assert set(res.completed_tasks) == {"T_both", "T_tavily_only"}
    assert res.failed_tasks == ["T_gemini_fail"]

    attempts = {
        att.task_id: att
        for att in db_session.query(ResearchTaskAttempt).filter_by(plan_id=plan_id).all()
    }
    assert attempts["T_both"].provider == "tavily+gemini"
    assert attempts["T_both"].status == "succeeded"
    assert [op["provider"] for op in attempts["T_both"].response_json["provider_operations"]] == ["tavily", "gemini"]

    assert attempts["T_tavily_only"].provider == "tavily"
    assert attempts["T_tavily_only"].status == "succeeded"
    assert [op["provider"] for op in attempts["T_tavily_only"].response_json["provider_operations"]] == ["tavily"]

    assert attempts["T_gemini_fail"].provider == "gemini"
    assert attempts["T_gemini_fail"].status == "failed"
    assert [op["status"] for op in attempts["T_gemini_fail"].response_json["provider_operations"]] == ["succeeded", "failed"]
