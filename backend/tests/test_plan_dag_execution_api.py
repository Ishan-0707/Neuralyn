"""
=========================================
Neuralyn AI
test_plan_dag_execution_api.py

Phase 4 Stage 2 Integration Tests:
API Lifecycle, Real DAG Engine Invocation, Lease Heartbeat,
Concurrent Failure Cleanup, Provider Attribution & Blocked Semantics
=========================================
"""

from datetime import datetime, timedelta, timezone
import threading
import time
from uuid import uuid4

import pytest

from agents import analysis_agent, critic_agent, decision_agent, fact_checker_agent
from api import chat as chat_api
from api.session import issue_session_token
from database import crud
from database.models import ResearchTaskAttempt
from orchestrator import dag_engine as dag_engine_module
from schemas.evidence_schema import DecisionPlan, FactCheckFinding, FactCheckReport, ResearchClaim, ResearchReport
from schemas.research_plan_schema import ResearchPlanContent
from tools.llm_client import GeminiQuotaError
from utils.request_budget import RequestDeadlineExceeded


class _NoopMemoryManager:
    def retrieve_memories(self, **kwargs):
        return []

    def save_memory(self, **kwargs):
        return {"id": "mem-1"}


def _stub_downstream_agents(monkeypatch, final_decision_claims=None):
    monkeypatch.setattr(chat_api.chat_service, "_get_memory_manager", lambda: _NoopMemoryManager())
    monkeypatch.setattr(
        analysis_agent,
        "generate_response",
        lambda prompt, **kwargs: "Synthesized multi-task analysis.",
    )
    monkeypatch.setattr(
        critic_agent,
        "generate_response",
        lambda prompt, **kwargs: "Critic verified evidence coverage.",
    )

    def mock_structured(prompt, schema, **kwargs):
        if schema is ResearchReport:
            return ResearchReport(
                summary="Task report summary.",
                claims=[
                    ResearchClaim(
                        claim_id="C1",
                        claim="Task-grounded finding.",
                        source_ids=["S01"],
                    )
                ],
            )
        if schema is FactCheckReport:
            return FactCheckReport(
                findings=[
                    FactCheckFinding(
                        claim_id="C01",
                        claim="Task-grounded finding.",
                        verdict="supported",
                        source_ids=["S01"],
                        rationale="Verified against source S01.",
                    )
                ]
            )
        if schema is DecisionPlan:
            return DecisionPlan(selected_claim_ids=final_decision_claims or ["C01"])
        raise AssertionError(f"Unexpected schema {schema}")

    monkeypatch.setattr(dag_engine_module, "generate_structured_response", mock_structured)
    monkeypatch.setattr(fact_checker_agent, "generate_structured_response", mock_structured)
    monkeypatch.setattr(decision_agent, "generate_structured_response", mock_structured)


def _create_and_approve_plan(client, monkeypatch, headers, tasks_def, query="Evaluate battery tech"):
    content = ResearchPlanContent(
        title="DAG Integration Plan",
        summary="Verify task-aware DAG execution via API.",
        tasks=tasks_def,
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )
    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": query,
            "generation_request_id": str(uuid4()),
        },
        headers=headers,
    )
    assert plan_resp.status_code == 200
    plan_data = plan_resp.json()
    plan_id = plan_data["plan_id"]
    version = plan_data["version"]

    approve_resp = client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=headers,
    )
    assert approve_resp.status_code == 200
    return plan_id, version, plan_data["conversation_id"]


def test_api_approved_plan_invokes_real_dag_engine_and_persists_task_outputs(
    client, db_session, monkeypatch, session_identity
):
    """
    Covers:
    1. Approved plan invokes DAGEngine (without mocking process_query).
    5. Successful multi-task DAG execution.
    6. Independent task execution & task-specific evidence persistence.
    7. Dependency-aware execution & upstream context propagation through API.
    18. Provider attribution accuracy ('tavily+gemini').
    20. Final plan state consistency.
    """
    _stub_downstream_agents(monkeypatch)
    monkeypatch.setattr(chat_api.chat_limiter, "check_many", lambda *args, **kwargs: None)

    tasks_def = [
        {
            "task_id": "collect-a",
            "objective": "Find solid-state cathode papers",
            "search_query": "solid state cathode materials 2026",
            "dependencies": [],
        },
        {
            "task_id": "collect-b",
            "objective": "Find lithium anode safety studies",
            "search_query": "lithium metal anode thermal runaway",
            "dependencies": [],
        },
        {
            "task_id": "compare",
            "objective": "Synthesize cathode and anode findings",
            "search_query": "solid state cathode anode compatibility",
            "dependencies": ["collect-a", "collect-b"],
        },
    ]
    plan_id, version, conversation_id = _create_and_approve_plan(
        client, monkeypatch, session_identity[1], tasks_def, query="Broad conversation query"
    )

    events = []
    captured_prompts = {}
    lock = threading.Lock()

    def mock_search(query, **kwargs):
        with lock:
            events.append((query, "start"))
        time.sleep(0.03)
        with lock:
            events.append((query, "end"))
        slug = query.replace(" ", "_")
        return [
            {
                "title": f"Paper for {query}",
                "url": f"https://research.example.org/{slug}",
                "content": f"Evidence specific to {query}.",
            }
        ]

    def mock_task_llm(prompt, schema, **kwargs):
        if "solid state cathode materials 2026" in prompt:
            return ResearchReport(
                summary="CATHODE_FINDING_X",
                claims=[ResearchClaim(claim_id="C1", claim="Cathode finding.", source_ids=["S01"])],
            )
        if "lithium metal anode thermal runaway" in prompt:
            return ResearchReport(
                summary="ANODE_FINDING_Y",
                claims=[ResearchClaim(claim_id="C1", claim="Anode finding.", source_ids=["S01"])],
            )
        captured_prompts["compare"] = prompt
        return ResearchReport(
            summary="COMBINED_DAG_SYNTHESIS",
            claims=[ResearchClaim(claim_id="C1", claim="Combined finding.", source_ids=["S01"])],
        )

    monkeypatch.setattr(dag_engine_module, "search_web", mock_search)
    monkeypatch.setattr(dag_engine_module, "generate_structured_response", mock_task_llm)

    # Ensure global process_query is NOT invoked when running DAG path
    monkeypatch.setattr(
        chat_api.ChatService,
        "process_query",
        lambda *args, **kwargs: pytest.fail("Global process_query must not be invoked."),
    )
    # Note: api/chat.py checks getattr(chat_service.process_query, "__func__", None) is not ChatService.process_query;
    # patching on the class preserves that identity check while asserting process_query is never called!

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"plan_id": plan_id, "expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 200
    body = exec_resp.json()
    assert body["conversation_id"] == conversation_id
    assert body["status"] == "success"
    assert body["research"]["metadata"]["execution_mode"] == "dag"
    assert len(body["research"]["sources"]) == 3

    # Dependency verification: compare ran strictly after both roots ended and saw both findings
    end_a = events.index(("solid state cathode materials 2026", "end"))
    end_b = events.index(("lithium metal anode thermal runaway", "end"))
    start_cmp = events.index(("solid state cathode anode compatibility", "start"))
    assert start_cmp > end_a and start_cmp > end_b
    assert "CATHODE_FINDING_X" in captured_prompts["compare"]
    assert "ANODE_FINDING_Y" in captured_prompts["compare"]

    # Verify plan_execution payload & GET /chat/plans/{plan_id} consistency
    plan_exec = body["plan_execution"]
    assert plan_exec["plan_status"] == "completed"
    assert plan_exec["execution_generation"] == 1
    assert set(plan_exec["completed_tasks"]) == {"collect-a", "collect-b", "compare"}
    assert plan_exec["failed_tasks"] == []
    assert plan_exec["blocked_tasks"] == []

    detail_resp = client.get(f"/chat/plans/{plan_id}", headers=session_identity[1])
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["status"] == "completed"
    assert detail["execution_generation"] == 1
    by_id = {t["task_id"]: t for t in detail["tasks"]}
    assert by_id["collect-a"]["result"]["evidence"][0]["url"] == "https://research.example.org/solid_state_cathode_materials_2026"
    assert by_id["collect-b"]["result"]["evidence"][0]["url"] == "https://research.example.org/lithium_metal_anode_thermal_runaway"
    assert by_id["compare"]["execution_state"] == "completed"
    assert by_id["compare"]["attempts"][0]["provider"] == "tavily+gemini"


def test_api_unapproved_unauthorized_and_duplicate_execution_guards(
    client, monkeypatch, session_identity
):
    """Covers #2 (unapproved), #3 (unauthorized session), and #4 (duplicate execution)."""
    _stub_downstream_agents(monkeypatch)
    monkeypatch.setattr(chat_api.chat_limiter, "check_many", lambda *args, **kwargs: None)

    content = ResearchPlanContent(
        title="Guard check plan",
        summary="Test auth and approval checks.",
        tasks=[{"task_id": "t1", "objective": "Obj", "search_query": "q1", "dependencies": []}],
    )
    monkeypatch.setattr(chat_api.chat_service, "generate_research_plan", lambda **kwargs: (content, False))
    plan_resp = client.post(
        "/chat/plan",
        json={"query": "Guard query", "generation_request_id": str(uuid4())},
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    # 2. Unapproved draft plan cannot execute
    draft_exec = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert draft_exec.status_code == 409

    # Approve plan
    client.post(f"/chat/plans/{plan_id}/approve", json={"expected_version": version}, headers=session_identity[1])

    # 3. Unauthorized other session gets 404
    other_token, _, _ = issue_session_token("22222222-2222-4222-8222-222222222222")
    unauth_exec = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers={"Authorization": f"Bearer {other_token}"},
    )
    assert unauth_exec.status_code == 404

    # 4. Execute once successfully, then duplicate execution is rejected with 409
    monkeypatch.setattr(
        dag_engine_module,
        "search_web",
        lambda q, **kw: [{"title": "Doc", "url": "https://example.org/1", "content": "Fact"}],
    )
    first = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert first.status_code == 200
    dup = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert dup.status_code == 409


def test_api_empty_evidence_execution_uses_tavily_only_attribution(
    client, db_session, monkeypatch, session_identity
):
    """Covers #8 (empty evidence) and #18 (provider attribution='tavily' without Gemini)."""
    _stub_downstream_agents(monkeypatch, final_decision_claims=[])
    monkeypatch.setattr(chat_api.chat_limiter, "check_many", lambda *args, **kwargs: None)

    tasks_def = [
        {"task_id": "t-empty", "objective": "Search empty topic", "search_query": "zero source query", "dependencies": []},
    ]
    plan_id, version, _ = _create_and_approve_plan(client, monkeypatch, session_identity[1], tasks_def)

    monkeypatch.setattr(dag_engine_module, "search_web", lambda q, **kw: [])
    monkeypatch.setattr(
        dag_engine_module,
        "generate_structured_response",
        lambda *args, **kwargs: pytest.fail("Gemini task report must not be called when 0 sources found."),
    )
    monkeypatch.setattr(
        fact_checker_agent,
        "generate_structured_response",
        lambda *args, **kwargs: FactCheckReport(findings=[]),
    )
    monkeypatch.setattr(
        decision_agent,
        "generate_structured_response",
        lambda *args, **kwargs: DecisionPlan(selected_claim_ids=[]),
    )

    resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert resp.status_code == 200
    body = resp.json()
    task_info = body["plan_execution"]["tasks"][0]
    assert task_info["execution_state"] == "completed"
    assert task_info["outcome_status"] == "no_evidence"
    assert task_info["result"]["evidence"] == []
    assert task_info["attempts"][0]["provider"] == "tavily"
    assert task_info["attempts"][0]["provider_operations"] == [
        {"provider": "tavily", "operation": "web_search", "status": "succeeded", "source_count": 0}
    ]


def test_api_partial_failure_and_blocked_task_semantics_and_retry(
    client, db_session, monkeypatch, session_identity
):
    """
    Covers #9 (provider failure propagation), #10 (partial results),
    #17 (blocked task semantics), #18 (provider attribution on failure), #19 (retry).
    Graph:
      root-ok (independent, succeeds)
      root-fail (fails on attempt 1) -> blocked-child (blocked on attempt 1)
    Retry succeeds for root-fail and blocked-child while skipping root-ok.
    """
    _stub_downstream_agents(monkeypatch)
    monkeypatch.setattr(chat_api.chat_limiter, "check_many", lambda *args, **kwargs: None)

    tasks_def = [
        {"task_id": "root-ok", "objective": "Independent ok", "search_query": "query root ok", "dependencies": []},
        {"task_id": "root-fail", "objective": "Failing root", "search_query": "query root fail", "dependencies": []},
        {"task_id": "blocked-child", "objective": "Blocked child", "search_query": "query child", "dependencies": ["root-fail"]},
    ]
    plan_id, version, _ = _create_and_approve_plan(client, monkeypatch, session_identity[1], tasks_def)

    executed_queries = []

    def search_attempt_1(q, **kw):
        executed_queries.append(q)
        if "fail" in q:
            raise ConnectionError("Tavily upstream 503 with secret=tvly-hidden")
        return [{"title": f"Src {q}", "url": f"https://example.org/{q.replace(' ', '_')}", "content": "Good."}]

    monkeypatch.setattr(dag_engine_module, "search_web", search_attempt_1)

    fail_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert fail_resp.status_code == 502
    detail = fail_resp.json()["detail"]
    assert "tvly-hidden" not in str(detail)
    assert detail["pipeline"]["status"] == "partial"
    assert len(detail["pipeline"]["research"]["sources"]) == 1

    plan_exec = detail["plan_execution"]
    assert plan_exec["plan_status"] == "failed"
    assert plan_exec["completed_tasks"] == ["root-ok"]
    assert plan_exec["failed_tasks"] == ["root-fail"]
    assert plan_exec["blocked_tasks"] == ["blocked-child"]

    # Verify blocked semantics on GET /chat/plans/{plan_id}
    plan_detail = client.get(f"/chat/plans/{plan_id}", headers=session_identity[1]).json()
    tasks_by_id = {t["task_id"]: t for t in plan_detail["tasks"]}
    assert tasks_by_id["root-ok"]["execution_state"] == "completed"
    assert tasks_by_id["root-fail"]["execution_state"] == "failed"
    assert tasks_by_id["root-fail"]["attempts"][0]["provider"] == "tavily"
    assert tasks_by_id["root-fail"]["attempts"][0]["error_code"] == "failed"
    assert tasks_by_id["blocked-child"]["status"] == "failed"  # DB status constraint preserved
    assert tasks_by_id["blocked-child"]["execution_state"] == "blocked"
    assert tasks_by_id["blocked-child"]["blocked_by"] == ["root-fail"]
    assert tasks_by_id["blocked-child"]["attempt_count"] == 0

    # Retry: root-ok must be skipped, root-fail and blocked-child execute!
    executed_queries.clear()
    monkeypatch.setattr(
        dag_engine_module,
        "search_web",
        lambda q, **kw: executed_queries.append(q) or [
            {"title": f"Retry {q}", "url": f"https://example.org/{q.replace(' ', '_')}", "content": "Recovered."}
        ],
    )
    retry_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert retry_resp.status_code == 200
    assert set(executed_queries) == {"query root fail", "query child"}
    retry_exec = retry_resp.json()["plan_execution"]
    assert retry_exec["plan_status"] == "completed"
    assert retry_exec["execution_generation"] == 2
    assert retry_exec["blocked_tasks"] == []


def test_api_fatal_deadline_and_gemini_quota_failures_clean_up_running_state(
    client, db_session, monkeypatch, session_identity
):
    """Covers #11 (deadline -> 504), #12 (GeminiQuotaError -> 429), #16 (no lingering running/started rows)."""
    _stub_downstream_agents(monkeypatch)
    monkeypatch.setattr(chat_api.chat_limiter, "check_many", lambda *args, **kwargs: None)

    tasks_def = [
        {"task_id": "t1", "objective": "Obj 1", "search_query": "q1", "dependencies": []},
        {"task_id": "t2", "objective": "Obj 2", "search_query": "q2", "dependencies": []},
    ]
    plan_id, version, _ = _create_and_approve_plan(client, monkeypatch, session_identity[1], tasks_def)

    # 11. RequestDeadlineExceeded -> 504
    monkeypatch.setattr(
        dag_engine_module,
        "search_web",
        lambda q, **kw: (_ for _ in ()).throw(RequestDeadlineExceeded("Budget exhausted")),
    )
    deadline_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert deadline_resp.status_code == 504

    # Verify plan is failed and no tasks/attempts remain running/started
    plan_after_deadline = client.get(f"/chat/plans/{plan_id}", headers=session_identity[1]).json()
    assert plan_after_deadline["status"] == "failed"
    assert all(t["status"] != "running" for t in plan_after_deadline["tasks"])
    attempts_1 = db_session.query(ResearchTaskAttempt).filter_by(plan_id=plan_id).all()
    assert all(a.status != "started" for a in attempts_1)

    # 12. GeminiQuotaError -> 429 on retry
    monkeypatch.setattr(
        dag_engine_module,
        "search_web",
        lambda q, **kw: [{"title": f"Src {q}", "url": f"https://example.org/{q}", "content": "Body"}],
    )
    monkeypatch.setattr(
        dag_engine_module,
        "generate_structured_response",
        lambda *args, **kwargs: (_ for _ in ()).throw(GeminiQuotaError("Quota exceeded")),
    )
    quota_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert quota_resp.status_code == 429

    plan_after_quota = client.get(f"/chat/plans/{plan_id}", headers=session_identity[1]).json()
    assert plan_after_quota["status"] == "failed"
    assert all(t["status"] != "running" for t in plan_after_quota["tasks"])
    attempts_2 = db_session.query(ResearchTaskAttempt).filter_by(plan_id=plan_id).all()
    assert all(a.status != "started" for a in attempts_2)
    assert any(a.provider == "gemini" and a.error_code == "GeminiQuotaError" for a in attempts_2)


def test_api_lease_heartbeat_renewal_and_renewal_failure_returns_409(
    client, db_session, monkeypatch, session_identity
):
    """Covers #13 (lease heartbeat renewal via API) and #14 (lease renewal failure -> 409)."""
    _stub_downstream_agents(monkeypatch)
    monkeypatch.setattr(chat_api.chat_limiter, "check_many", lambda *args, **kwargs: None)

    tasks_def = [
        {"task_id": "t1", "objective": "Long task", "search_query": "long query", "dependencies": []},
    ]
    plan_id, version, _ = _create_and_approve_plan(client, monkeypatch, session_identity[1], tasks_def)

    # Force short heartbeat interval inside DAGEngine so renewal fires during task execution
    real_execute_dag = dag_engine_module.DAGEngine.execute_plan_dag

    def fast_heartbeat_dag(self, *args, **kwargs):
        kwargs["heartbeat_interval"] = 0.04
        return real_execute_dag(self, *args, **kwargs)

    monkeypatch.setattr(dag_engine_module.DAGEngine, "execute_plan_dag", fast_heartbeat_dag)
    monkeypatch.setattr(
        dag_engine_module,
        "search_web",
        lambda q, **kw: (time.sleep(0.14), [{"title": "Doc", "url": "https://example.org/h", "content": "Ok"}])[1],
    )

    ok_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["research"]["metadata"]["heartbeat_renewals"] >= 1

    # Now test renewal failure mid-flight -> 409 Conflict
    plan_id_2, version_2, _ = _create_and_approve_plan(client, monkeypatch, session_identity[1], tasks_def)
    monkeypatch.setattr(chat_api.crud, "renew_research_plan_lease", lambda *args, **kwargs: False)

    lost_resp = client.post(
        f"/chat/plans/{plan_id_2}/execute",
        json={"expected_version": version_2},
        headers=session_identity[1],
    )
    assert lost_resp.status_code == 409
    assert "lease" in lost_resp.json()["detail"].lower()


def test_api_stale_execution_fencing_protects_newer_generation(
    client, db_session, monkeypatch, session_identity
):
    """Covers #15: Stale generation worker cannot overwrite newer generation results through API/engine."""
    _stub_downstream_agents(monkeypatch)
    monkeypatch.setattr(chat_api.chat_limiter, "check_many", lambda *args, **kwargs: None)

    tasks_def = [
        {"task_id": "t1", "objective": "Fenced task", "search_query": "fenced query", "dependencies": []},
    ]
    plan_id, version, _ = _create_and_approve_plan(client, monkeypatch, session_identity[1], tasks_def)

    stale_exec_id = str(uuid4())
    t_old = datetime.now(timezone.utc) - timedelta(seconds=600)
    gen1 = crud.claim_research_plan_execution(
        db_session, session_identity[0], plan_id, expected_version=version, execution_id=stale_exec_id, lease_seconds=5, now=t_old
    )
    assert gen1 == 1

    # Reclaim via API execute (claims gen2 on expired lease!)
    monkeypatch.setattr(
        dag_engine_module,
        "search_web",
        lambda q, **kw: [{"title": "Gen2 Doc", "url": "https://example.org/gen2", "content": "Gen2"}],
    )
    gen2_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert gen2_resp.status_code == 200
    assert gen2_resp.json()["plan_execution"]["execution_generation"] == 2

    # Attempting to finalize gen1 on the already-completed plan must fail harmlessly
    stale_finalize = crud.transition_research_plan_execution(
        db_session, session_identity[0], plan_id, stale_exec_id, gen1, "failed", error="stale failure"
    )
    assert stale_finalize is False
    persisted = crud.get_research_plan_response(db_session, session_identity[0], plan_id)
    assert persisted.status == "completed"
    assert persisted.execution_generation == 2
