from datetime import datetime, timezone, timedelta
import pytest
from uuid import uuid4
from sqlalchemy.exc import IntegrityError
from fastapi import HTTPException
from types import SimpleNamespace
from google.genai.errors import ServerError

from api import chat as chat_api
from api import session as session_api
from utils.config import settings
from utils.rate_limit import chat_limiter
from utils.request_budget import RequestDeadlineExceeded, ensure_time_remaining, request_budget
from tools.llm_client import GeminiQuotaError
from api.session import issue_session_token, validate_session_token
from schemas.research_plan_schema import ResearchPlanContent


GENERATION_REQUEST_ID = "123e4567-e89b-42d3-a456-426614174001"


def test_chat_validates_blank_queries_and_requires_server_session(client, session_identity):
    _, headers = session_identity
    blank = client.post("/chat/", json={"query": "   "}, headers=headers)
    missing_session = client.post("/chat/", json={"query": "A valid question"})

    assert blank.status_code == 422
    assert missing_session.status_code == 401


def test_plan_generation_persists_draft_without_running_research(
    client,
    monkeypatch,
    session_identity,
):
    general_project = client.get("/projects", headers=session_identity[1]).json()[0]
    observed = {}
    content = ResearchPlanContent(
        title="A reviewable plan",
        summary="Check primary sources before synthesizing the answer.",
        tasks=[
            {
                "task_id": "sources",
                "objective": "Find primary sources.",
                "search_query": "primary sources",
            },
            {
                "task_id": "synthesis",
                "objective": "Compare the source findings.",
                "search_query": "compare source findings",
                "dependencies": ["sources"],
            },
        ],
    )

    def generate_research_plan(**kwargs):
        observed.update(kwargs)
        return content, False

    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        generate_research_plan,
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "process_query",
        lambda **kwargs: pytest.fail("Plan generation must not execute the research pipeline."),
    )

    response = client.post(
        "/chat/plan",
        json={
            "query": "Compare recent primary evidence",
            "project_id": general_project["id"],
            "generation_request_id": GENERATION_REQUEST_ID,
        },
        headers=session_identity[1],
    )

    assert response.status_code == 200
    plan = response.json()
    assert plan["estimated_steps"] == 2
    assert plan["status"] == "draft"
    assert plan["approved_version"] is None
    assert [task["status"] for task in plan["tasks"]] == ["pending", "pending"]
    assert plan["tasks"][1]["dependencies"] == ["sources"]
    assert observed["query"] == "Compare recent primary evidence"
    assert observed["project_context"]["name"] == "General Research"
    detail = client.get(
        f"/chat/history/{plan['conversation_id']}",
        headers=session_identity[1],
    )
    assert detail.status_code == 200
    assert detail.json()["final_answer"] is None
    assert detail.json()["agent_runs"] == []


def test_plan_regeneration_update_and_approval_are_versioned_and_review_only(
    client,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Initial plan",
        summary="Initial summary.",
        tasks=[{
            "task_id": "research",
            "objective": "Collect evidence.",
            "search_query": "relevant evidence",
        }],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )
    created = client.post(
        "/chat/plan",
        json={
            "query": "Question for the plan",
            "generation_request_id": GENERATION_REQUEST_ID,
        },
        headers=session_identity[1],
    ).json()

    regenerated_content = content.model_copy(update={"title": "Regenerated plan"})
    regeneration_payload = {
        "query": "Question for the plan",
        "conversation_id": created["conversation_id"],
        "regenerate_plan_id": created["plan_id"],
        "expected_version": created["version"],
        "generation_request_id": "123e4567-e89b-42d3-a456-426614174002",
    }
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (regenerated_content, False),
    )
    regenerated = client.post(
        "/chat/plan",
        json=regeneration_payload,
        headers=session_identity[1],
    )
    regeneration_retry = client.post(
        "/chat/plan",
        json=regeneration_payload,
        headers=session_identity[1],
    )
    assert regenerated.status_code == 200
    assert regeneration_retry.status_code == 200
    assert regenerated.json()["plan_id"] == created["plan_id"]
    assert regeneration_retry.json()["plan_id"] == created["plan_id"]
    assert regenerated.json()["version"] == 2
    assert regeneration_retry.json()["version"] == 2
    assert regenerated.json()["title"] == "Regenerated plan"

    update = client.patch(
        f"/chat/plans/{created['plan_id']}",
        json={
            "expected_version": 2,
            "title": "User-edited plan",
            "summary": "Reviewed and refined.",
            "tasks": [{
                "task_id": "research",
                "objective": "Collect and compare primary sources.",
                "search_query": "primary source comparison",
                "dependencies": [],
            }],
        },
        headers=session_identity[1],
    )
    assert update.status_code == 200
    assert update.json()["status"] == "draft"
    assert update.json()["version"] == 3
    assert update.json()["estimated_steps"] == 1

    approved = client.post(
        f"/chat/plans/{created['plan_id']}/approve",
        json={"expected_version": 3},
        headers=session_identity[1],
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"
    assert approved.json()["approved_version"] == 3
    assert approved.json()["tasks"][0]["status"] == "pending"
    assert client.post("/chat/execute-plan", json={},
                       headers=session_identity[1]).status_code == 404


def test_plan_generation_marks_fallback_and_scopes_plan_reads(
    client,
    monkeypatch,
    session_identity,
):
    fallback = ResearchPlanContent(
        title="Fallback research plan",
        summary="A one-task fallback plan needs review.",
        tasks=[{
            "task_id": "research",
            "objective": "Investigate the question.",
            "search_query": "safe fallback query",
        }],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (fallback, True),
    )
    created = client.post(
        "/chat/plan",
        json={
            "query": "A question with malformed planner output",
            "generation_request_id": GENERATION_REQUEST_ID,
        },
        headers=session_identity[1],
    )

    assert created.status_code == 200
    body = created.json()
    assert body["generation_warning"]
    assert body["generation_fallback"] is True
    assert body["fallback_reason"] == "structured_output_invalid"
    assert body["status"] == "draft"
    latest = client.get(
        f"/chat/conversations/{body['conversation_id']}/plan",
        headers=session_identity[1],
    )
    assert latest.status_code == 200
    assert latest.json()["plan_id"] == body["plan_id"]
    assert latest.json()["generation_fallback"] is True
    assert latest.json()["fallback_reason"] == "structured_output_invalid"
    assert latest.json()["generation_warning"] == body["generation_warning"]
    other_token, _, _ = issue_session_token("dddddddd-dddd-4ddd-8ddd-dddddddddddd")
    hidden = client.get(
        f"/chat/plans/{body['plan_id']}",
        headers={"Authorization": f"Bearer {other_token}"},
    )
    assert hidden.status_code == 404


def test_plan_generation_retries_return_the_same_persisted_plan(
    client,
    monkeypatch,
    session_identity,
):
    calls = []
    content = ResearchPlanContent(
        title="Idempotent plan",
        summary="The same request must not create another plan.",
        tasks=[{
            "task_id": "research",
            "objective": "Review the evidence.",
            "search_query": "primary evidence",
        }],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: calls.append(kwargs) or (content, False),
    )
    payload = {
        "query": "Retry-safe plan generation",
        "generation_request_id": GENERATION_REQUEST_ID,
    }

    first = client.post("/chat/plan", json=payload, headers=session_identity[1])
    retry = client.post("/chat/plan", json=payload, headers=session_identity[1])

    assert first.status_code == retry.status_code == 200
    assert first.json()["plan_id"] == retry.json()["plan_id"]
    assert first.json()["conversation_id"] == retry.json()["conversation_id"]
    assert len(calls) == 1


def test_plan_generation_request_id_is_bound_to_its_conversation_and_session(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Scoped plan",
        summary="Request identifiers are bound to their original context.",
        tasks=[{
            "task_id": "research",
            "objective": "Review the evidence.",
            "search_query": "primary evidence",
        }],
    )
    calls = []
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: calls.append(kwargs) or (content, False),
    )
    request_id = "123e4567-e89b-42d3-a456-426614174011"
    first = client.post(
        "/chat/plan",
        json={"query": "Bound request", "generation_request_id": request_id},
        headers=session_identity[1],
    )
    same_conversation_retry = client.post(
        "/chat/plan",
        json={
            "query": "Bound request",
            "conversation_id": first.json()["conversation_id"],
            "generation_request_id": request_id,
        },
        headers=session_identity[1],
    )
    other_conversation = chat_api.crud.create_conversation(
        db_session,
        session_identity[0],
        first.json()["project_id"],
        "Bound request",
        None,
        None,
        None,
    )
    db_session.commit()
    different_conversation_retry = client.post(
        "/chat/plan",
        json={
            "query": "Bound request",
            "conversation_id": other_conversation.id,
            "generation_request_id": request_id,
        },
        headers=session_identity[1],
    )
    other_session_token, _, _ = issue_session_token(
        "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
    )
    other_session_retry = client.post(
        "/chat/plan",
        json={"query": "Bound request", "generation_request_id": request_id},
        headers={"Authorization": f"Bearer {other_session_token}"},
    )

    assert first.status_code == same_conversation_retry.status_code == 200
    assert same_conversation_retry.json()["plan_id"] == first.json()["plan_id"]
    assert different_conversation_retry.status_code == 409
    assert different_conversation_retry.json()["detail"] == (
        "Generation request identifier cannot be reused for another context."
    )
    assert first.json()["plan_id"] not in different_conversation_retry.text
    assert other_session_retry.status_code == 409
    assert other_session_retry.json()["detail"] == (
        "Generation request identifier cannot be reused for another context."
    )
    assert first.json()["plan_id"] not in other_session_retry.text
    assert len(calls) == 1


def test_plan_generation_lookup_race_rejects_another_conversation(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Scoped plan",
        summary="A request key cannot cross conversation boundaries.",
        tasks=[{
            "task_id": "research",
            "objective": "Review the evidence.",
            "search_query": "same query",
        }],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )
    request_id = "123e4567-e89b-42d3-a456-426614174012"
    original = client.post(
        "/chat/plan",
        json={"query": "Same query", "generation_request_id": request_id},
        headers=session_identity[1],
    ).json()
    project_id = original["project_id"]
    other_conversation = chat_api.crud.create_conversation(
        db_session,
        session_identity[0],
        project_id,
        "Same query",
        None,
        None,
        None,
    )
    db_session.commit()

    real_lookup = chat_api.crud.get_research_plan_by_request_id
    lookup_count = 0

    def miss_first_lookup(db, session_id, generation_request_id):
        nonlocal lookup_count
        lookup_count += 1
        if lookup_count == 1:
            return None
        return real_lookup(db, session_id, generation_request_id)

    monkeypatch.setattr(
        chat_api.crud,
        "get_research_plan_by_request_id",
        miss_first_lookup,
    )
    response = client.post(
        "/chat/plan",
        json={
            "query": "Same query",
            "conversation_id": other_conversation.id,
            "generation_request_id": request_id,
        },
        headers=session_identity[1],
    )

    assert response.status_code == 409
    assert response.json()["detail"] == (
        "Generation request identifier cannot be reused for another context."
    )
    assert original["plan_id"] not in response.text
    assert lookup_count >= 2


def test_plan_generation_returns_existing_review_plan_for_same_conversation(
    client,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Existing review plan",
        summary="One active review plan per conversation.",
        tasks=[{
            "task_id": "research",
            "objective": "Review the evidence.",
            "search_query": "primary evidence",
        }],
    )
    calls = []
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: calls.append(kwargs) or (content, False),
    )
    first = client.post(
        "/chat/plan",
        json={
            "query": "One active review plan",
            "generation_request_id": GENERATION_REQUEST_ID,
        },
        headers=session_identity[1],
    )
    repeated = client.post(
        "/chat/plan",
        json={
            "query": "One active review plan",
            "conversation_id": first.json()["conversation_id"],
            "generation_request_id": "123e4567-e89b-42d3-a456-426614174003",
        },
        headers=session_identity[1],
    )

    assert first.status_code == repeated.status_code == 200
    assert repeated.json()["plan_id"] == first.json()["plan_id"]
    assert len(calls) == 1


def test_plan_generation_keeps_separate_conversations_and_checks_ownership(
    client,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Independent plan",
        summary="Conversations remain independent.",
        tasks=[{
            "task_id": "research",
            "objective": "Review the evidence.",
            "search_query": "independent evidence",
        }],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )
    first = client.post(
        "/chat/plan",
        json={
            "query": "Independent conversation",
            "generation_request_id": GENERATION_REQUEST_ID,
        },
        headers=session_identity[1],
    )
    second = client.post(
        "/chat/plan",
        json={
            "query": "Independent conversation",
            "generation_request_id": "123e4567-e89b-42d3-a456-426614174004",
        },
        headers=session_identity[1],
    )
    other_token, _, _ = issue_session_token("dddddddd-dddd-4ddd-8ddd-dddddddddddd")
    other_headers = {"Authorization": f"Bearer {other_token}"}
    foreign_conversation = client.post(
        "/chat/plan",
        json={
            "query": "Independent conversation",
            "conversation_id": first.json()["conversation_id"],
            "generation_request_id": "123e4567-e89b-42d3-a456-426614174005",
        },
        headers=other_headers,
    )
    foreign_project = client.post(
        "/projects",
        json={"name": "Foreign project", "description": None},
        headers=other_headers,
    )
    foreign_project_plan = client.post(
        "/chat/plan",
        json={
            "query": "Project ownership boundary",
            "project_id": foreign_project.json()["id"],
            "generation_request_id": "123e4567-e89b-42d3-a456-426614174006",
        },
        headers=session_identity[1],
    )

    assert first.status_code == second.status_code == 200
    assert first.json()["conversation_id"] != second.json()["conversation_id"]
    assert first.json()["plan_id"] != second.json()["plan_id"]
    assert foreign_conversation.status_code == 404
    assert foreign_project.status_code == 201
    assert foreign_project_plan.status_code == 404


def test_plan_generation_handles_uppercase_and_mixedcase_request_ids_idempotently(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Case invariant plan",
        summary="Request id casing does not bypass idempotency.",
        tasks=[{
            "task_id": "research",
            "objective": "Review the evidence.",
            "search_query": "primary evidence",
        }],
    )
    calls = []
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: calls.append(kwargs) or (content, False),
    )
    raw_lower = "a1b2c3d4-e5f6-4a1b-8c2d-3e4f5a6b7c8d"
    raw_upper = raw_lower.upper()
    raw_mixed = "".join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(raw_lower))

    first = client.post(
        "/chat/plan",
        json={
            "query": "Case invariant review",
            "generation_request_id": raw_lower,
        },
        headers=session_identity[1],
    )
    assert first.status_code == 200
    plan_first = first.json()
    conversation_id = plan_first["conversation_id"]

    repeat_upper = client.post(
        "/chat/plan",
        json={
            "query": "Case invariant review",
            "conversation_id": conversation_id,
            "generation_request_id": raw_upper,
        },
        headers=session_identity[1],
    )
    assert repeat_upper.status_code == 200
    assert repeat_upper.json()["plan_id"] == plan_first["plan_id"]

    repeat_mixed = client.post(
        "/chat/plan",
        json={
            "query": "Case invariant review",
            "conversation_id": conversation_id,
            "generation_request_id": raw_mixed,
        },
        headers=session_identity[1],
    )
    assert repeat_mixed.status_code == 200
    assert repeat_mixed.json()["plan_id"] == plan_first["plan_id"]
    assert len(calls) == 1

    persisted_plan = chat_api.crud.get_research_plan(
        db_session,
        session_identity[0],
        plan_first["plan_id"],
    )
    assert persisted_plan is not None
    assert persisted_plan.generation_request_id == raw_lower


def test_plan_generation_cross_session_and_cross_conversation_uppercase_conflict(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Cross context plan",
        summary="Casing differences cannot cross conversation or session boundaries.",
        tasks=[{
            "task_id": "research",
            "objective": "Review the evidence.",
            "search_query": "cross context evidence",
        }],
    )
    calls = []
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: calls.append(kwargs) or (content, False),
    )
    base_id = "b2c3d4e5-f6a1-4b2c-8d3e-4f5a6b7c8d9e"
    upper_id = base_id.upper()
    mixed_id = "".join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(base_id))

    first = client.post(
        "/chat/plan",
        json={
            "query": "Initial context",
            "generation_request_id": base_id,
        },
        headers=session_identity[1],
    )
    assert first.status_code == 200
    plan_id = first.json()["plan_id"]
    project_id = first.json()["project_id"]

    other_conv = chat_api.crud.create_conversation(
        db_session,
        session_identity[0],
        project_id,
        "Another conversation",
        None,
        None,
        None,
    )
    db_session.commit()

    diff_conv_resp = client.post(
        "/chat/plan",
        json={
            "query": "Different conversation query",
            "conversation_id": other_conv.id,
            "generation_request_id": upper_id,
        },
        headers=session_identity[1],
    )
    assert diff_conv_resp.status_code == 409
    assert diff_conv_resp.json()["detail"] == (
        "Generation request identifier cannot be reused for another context."
    )
    assert plan_id not in diff_conv_resp.text

    other_session_token, _, _ = issue_session_token("ffffffff-ffff-4fff-8fff-ffffffffffff")
    other_session_resp = client.post(
        "/chat/plan",
        json={
            "query": "Cross session query",
            "generation_request_id": mixed_id,
        },
        headers={"Authorization": f"Bearer {other_session_token}"},
    )
    assert other_session_resp.status_code == 409
    assert other_session_resp.json()["detail"] == (
        "Generation request identifier cannot be reused for another context."
    )
    assert plan_id not in other_session_resp.text
    assert len(calls) == 1


def test_plan_generation_rejects_malformed_uuids(client, session_identity):
    malformed_ids = [
        "not-a-uuid",
        "12345",
        "123e4567-e89b-42d3-a456-42661417400g",
        "123e4567-e89b-42d3-a456",
        "   ",
        "../../etc/passwd",
    ]
    for bad_id in malformed_ids:
        response = client.post(
            "/chat/plan",
            json={
                "query": "Malformed request id query",
                "generation_request_id": bad_id,
            },
            headers=session_identity[1],
        )
        assert response.status_code == 422, f"Expected 422 for bad id {bad_id!r}, got {response.status_code}"


def test_oversized_query_validation_does_not_echo_user_input(client, session_identity):
    marker = "private-query-marker"
    response = client.post(
        "/chat/",
        json={"query": marker + ("x" * 5000)},
        headers=session_identity[1],
    )

    assert response.status_code == 422
    assert marker not in response.text


def test_request_body_limit_returns_413_before_route_processing(client):
    response = client.post(
        "/chat/",
        content=b"x" * 65537,
        headers={"Content-Type": "application/json", "Origin": "http://localhost:3000"},
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "Request body is too large."}
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"


def test_cors_is_exact_and_does_not_enable_credentials(client):
    allowed = client.get("/health", headers={"Origin": "http://localhost:3000"})
    denied = client.get("/health", headers={"Origin": "https://untrusted.example"})
    patch_preflight = client.options(
        "/chat/plans/example-plan",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert allowed.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
    assert "Access-Control-Allow-Credentials" not in allowed.headers
    assert allowed.headers["Access-Control-Expose-Headers"] == "Retry-After"
    assert "Access-Control-Allow-Origin" not in denied.headers
    assert patch_preflight.status_code == 200
    assert "PATCH" in patch_preflight.headers["Access-Control-Allow-Methods"]


def test_production_responses_include_minimal_security_headers(client, monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")

    response = client.get("/health")

    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "Strict-Transport-Security" not in response.headers


def test_health_and_ready_endpoints_return_typed_json(client, monkeypatch):
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok", "project": "Neuralyn AI"}

    # Readiness when database schema is verified
    monkeypatch.setattr("main.verify_database_schema", lambda: None)
    ready_resp = client.get("/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json() == {"status": "ready", "project": "Neuralyn AI"}

    # Readiness when database schema check fails
    def fail_schema():
        raise RuntimeError("schema mismatch")
    monkeypatch.setattr("main.verify_database_schema", fail_schema)
    unready_resp = client.get("/ready")
    assert unready_resp.status_code == 503
    assert unready_resp.json() == {"detail": "Database schema is not at the required migration revision."}


def test_project_crud_is_scoped_to_the_signed_session(client, session_identity):
    session_id, owner_headers = session_identity
    projects = client.get("/projects", headers=owner_headers)
    assert projects.status_code == 200
    general = projects.json()[0]
    assert general["name"] == "General Research"

    created = client.post(
        "/projects",
        json={"name": "Climate Review", "description": "Regional evidence review"},
        headers=owner_headers,
    )
    assert created.status_code == 201
    project = created.json()
    assert project["name"] == "Climate Review"
    assert project["description"] == "Regional evidence review"
    assert project["conversation_count"] == 0

    other_token, _, _ = issue_session_token("dddddddd-dddd-4ddd-8ddd-dddddddddddd")
    other_headers = {"Authorization": f"Bearer {other_token}"}
    hidden = client.get(f"/projects/{project['id']}", headers=other_headers)
    other_projects = client.get("/projects", headers=other_headers)
    protected_default = client.delete(f"/projects/{general['id']}", headers=owner_headers)

    assert hidden.status_code == 404
    assert [item["name"] for item in other_projects.json()] == ["General Research"]
    assert protected_default.status_code == 409


def test_project_delete_reassigns_conversations_and_history_is_project_scoped(
    client,
    db_session,
    session_identity,
):
    session_id, headers = session_identity
    general = client.get("/projects", headers=headers).json()[0]
    project = client.post(
        "/projects",
        json={"name": "Archive"},
        headers=headers,
    ).json()
    conversation = chat_api.crud.save_complete_conversation(
        db_session,
        session_id,
        "A project-specific conversation",
        {
            "status": "success",
            "research": {"agent": "Research Agent", "status": "success", "output": "evidence"},
            "decision": {"agent": "Decision Agent", "status": "success", "final_answer": "answer"},
        },
        project_id=project["id"],
    )

    project_history = client.get(
        f"/chat/history?project_id={project['id']}",
        headers=headers,
    )
    removed = client.delete(f"/projects/{project['id']}", headers=headers)
    general_history = client.get(
        f"/chat/history?project_id={general['id']}",
        headers=headers,
    )
    deleted_project = client.get(f"/projects/{project['id']}", headers=headers)

    assert project_history.status_code == 200
    assert [item["id"] for item in project_history.json()] == [conversation.id]
    assert removed.status_code == 200
    assert removed.json() == {"deleted": True, "reassigned_conversations": 1}
    assert [item["id"] for item in general_history.json()] == [conversation.id]
    assert deleted_project.status_code == 404


def test_conversation_project_assignment_requires_the_same_session(db_session):
    session_id = "11111111-1111-4111-8111-111111111111"
    other_session_id = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
    project = chat_api.crud.create_project(
        db_session,
        session_id,
        "Owned project",
        None,
    )
    valid_conversation = chat_api.crud.save_complete_conversation(
        db_session,
        session_id,
        "A same-session question",
        {"decision": {"final_answer": "A valid answer"}},
        project_id=project.id,
    )

    assert valid_conversation.project_id == project.id
    assert valid_conversation.session_id == session_id

    with pytest.raises(IntegrityError):
        chat_api.crud.save_complete_conversation(
            db_session,
            other_session_id,
            "A cross-session question",
            {"decision": {"final_answer": "Must not persist"}},
            project_id=project.id,
        )

    db_session.rollback()


def test_chat_assigns_project_and_validates_research_controls(client, monkeypatch, session_identity):
    _, headers = session_identity
    project = client.post(
        "/projects",
        json={"name": "Sources"},
        headers=headers,
    ).json()
    observed = {}

    def process_query(**kwargs):
        observed.update(kwargs)
        return {
            "query": kwargs["query"],
            "research": {
                "agent": "Research Agent", "output": "sources",
                "confidence": None, "execution_time": 0.1, "sources": [], "metadata": {},
            },
            "analysis": {
                "agent": "Analysis Agent", "output": "analysis",
                "confidence": None, "execution_time": 0.1, "sources": [], "metadata": {},
            },
            "critic": {
                "agent": "Critic Agent", "output": "critique",
                "confidence": None, "execution_time": 0.1, "sources": [], "metadata": {},
            },
            "analysis_defense": {
                "agent": "Analysis Agent Defense", "output": "defense",
                "confidence": None, "execution_time": 0.1, "sources": [], "metadata": {},
            },
            "fact_check": {
                "agent": "Fact Checker Agent", "output": "checked",
                "confidence": None, "execution_time": 0.1, "sources": [], "metadata": {},
            },
            "decision": {
                "agent": "Decision Agent",
                "final_answer": "A considered answer.",
                "confidence": None,
                "consensus_score": None,
                "execution_time": 0.1,
                "agent_confidences": {},
            },
            "pipeline_execution_time": 0.5,
            "conversation_id": 8,
            "memory_status": "excluded",
        }

    monkeypatch.setattr(chat_api.chat_service, "process_query", process_query)
    response = client.post(
        "/chat/",
        json={
            "query": "A testable question",
            "project_id": project["id"],
            "depth": "fast",
            "domain_focus": ["example.org", "arxiv.org"],
        },
        headers=headers,
    )
    invalid_domain = client.post(
        "/chat/",
        json={"query": "A testable question", "domain_focus": ["https://example.org"]},
        headers=headers,
    )

    assert response.status_code == 200
    assert observed["project_id"] == project["id"]
    assert observed["search_depth"] == "basic"
    assert observed["include_domains"] == ["example.org", "arxiv.org"]
    assert invalid_domain.status_code == 422


def test_chat_returns_typed_pipeline_response(client, monkeypatch, session_identity):
    expected = {
        "query": "A testable question",
        "research": {"agent": "Research Agent", "output": "sources", "confidence": 0.7, "execution_time": 0.2, "sources": [], "metadata": {}},
        "analysis": {"agent": "Analysis Agent", "output": "analysis", "confidence": 0.6, "execution_time": 0.1},
        "critic": {"agent": "Critic Agent", "output": "critique", "confidence": 0.6, "execution_time": 0.1},
        "analysis_defense": {"agent": "Analysis Agent Defense", "output": "defense", "confidence": 0.7, "execution_time": 0.1},
        "fact_check": {"agent": "Fact Checker Agent", "output": "verified", "confidence": 0.8, "execution_time": 0.1},
        "decision": {"agent": "Decision Agent", "final_answer": "A considered answer.", "confidence": 0.68, "consensus_score": 0.68, "execution_time": 0.2, "agent_confidences": {}, "score_note": "Heuristic only."},
        "pipeline_execution_time": 1.1,
        "conversation_id": 9,
        "memory_status": "saved",
    }
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: expected)
    response = client.post(
        "/chat/",
        json={"query": " A testable question "},
        headers=session_identity[1],
    )

    assert response.status_code == 200
    assert response.json()["decision"]["final_answer"] == "A considered answer."
    assert response.json()["research"]["status"] == "success"
    assert response.json()["decision"]["score_note"] == "Heuristic only."


def test_failed_pipeline_returns_structured_502(client, monkeypatch):
    token, _, _ = issue_session_token("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: {
        "query": "A failed question",
        "status": "failed",
        "research": {
            "agent": "Research Agent", "status": "failed",
            "output": "Research Agent could not complete this stage.",
            "confidence": None, "execution_time": 0.1,
            "metadata": {"error_type": "RuntimeError"},
        },
        "pipeline_execution_time": 0.1,
        "conversation_id": 12,
        "memory_status": "excluded",
    })

    response = client.post(
        "/chat/", json={"query": "A failed question"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 502
    assert response.json()["detail"]["pipeline"]["status"] == "failed"
    assert response.json()["detail"]["pipeline"]["research"]["metadata"]["error_type"] == "RuntimeError"


def test_unexpected_gemini_server_error_is_redacted_at_api_boundary(client, monkeypatch):
    provider_marker = "provider-detail-secret-marker"
    provider_error = ServerError(503, {
        "error": {"code": 503, "message": provider_marker, "status": "UNAVAILABLE"}
    })
    logged = []
    monkeypatch.setattr(chat_api.chat_limiter, "check", lambda *args: None)
    monkeypatch.setattr(chat_api.logger, "error", lambda *args: logged.append(args))
    monkeypatch.setattr(
        chat_api.chat_service,
        "process_query",
        lambda **kwargs: (_ for _ in ()).throw(provider_error),
    )
    token, _, _ = issue_session_token("cccccccc-cccc-4ccc-8ccc-cccccccccccc")

    response = client.post(
        "/chat/", json={"query": "A safe test query"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 502
    assert provider_marker not in response.text
    assert provider_marker not in repr(logged)
    assert "ServerError" in repr(logged)


def test_partial_pipeline_remains_structured_and_marked_partial(client, monkeypatch):
    token, _, _ = issue_session_token("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: {
        "query": "A partially supported question",
        "status": "partial",
        "research": {
            "agent": "Research Agent", "status": "partial", "output": "Limited sources.",
            "confidence": None, "execution_time": 0.1,
        },
        "analysis": None,
        "critic": None,
        "analysis_defense": None,
        "fact_check": None,
        "decision": {
            "agent": "Decision Agent", "status": "success",
            "final_answer": "A qualified answer.", "execution_time": 0.1,
        },
        "pipeline_execution_time": 0.2,
        "memory_status": "excluded",
    })

    response = client.post(
        "/chat/", json={"query": "A partially supported question"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "partial"
    assert response.json()["research"]["status"] == "partial"
    assert response.json()["memory_status"] == "excluded"


def test_history_and_details_are_private_to_the_session(client, sample_conversation, session_identity):
    owner, owner_headers = session_identity
    other_token, _, _ = issue_session_token("22222222-2222-4222-8222-222222222222")
    other = {"Authorization": f"Bearer {other_token}"}
    history = client.get("/chat/history", headers=owner_headers)
    hidden_history = client.get("/chat/history", headers=other)
    hidden_detail = client.get(f"/chat/history/{sample_conversation.id}", headers=other)
    owner_detail = client.get(f"/chat/history/{sample_conversation.id}", headers=owner_headers)

    assert history.status_code == 200 and len(history.json()) == 1
    assert hidden_history.json() == []
    assert hidden_detail.status_code == 404
    assert owner_detail.status_code == 200
    assert owner_detail.json()["pipeline_status"] == "partial"
    assert owner_detail.json()["agent_runs"][0]["status"] == "partial"
    assert owner_detail.json()["agent_runs"][0]["sources"][0]["url"].rstrip("/") == "https://example.test"


def test_chroma_sync_status_redacts_stored_error_details(client, monkeypatch, session_identity):
    marker = "private-storage-path-marker"
    monkeypatch.setattr(chat_api.crud, "list_chroma_sync_failures", lambda *args: [
        SimpleNamespace(id=123, chroma_sync_status="failed", chroma_sync_error=marker)
    ])

    response = client.get("/chat/sync/status", headers=session_identity[1])

    assert response.status_code == 200
    assert marker not in response.text
    assert response.json()["conversations"][0]["error"] == "Memory synchronization failed."


def test_analytics_are_session_scoped(client, sample_conversation, session_identity):
    _, owner_headers = session_identity
    other = {"Authorization": f"Bearer {issue_session_token('22222222-2222-4222-8222-222222222222')[0]}"}
    response = client.get("/chat/analytics", headers=owner_headers)
    empty = client.get("/chat/analytics", headers=other)

    assert response.status_code == 200
    assert response.json()["total_conversations"] == 1
    assert response.json()["agents"][0]["agent"] == "Research Agent"
    assert response.json()["average_pipeline_time"] is None
    assert empty.json()["total_conversations"] == 0


def test_database_exception_details_are_redacted_at_api_boundary(client, monkeypatch, session_identity, caplog):
    marker = "postgres://private-user:private-password@db.internal/private"

    def raise_database_error(*args):
        raise RuntimeError(marker)

    monkeypatch.setattr(chat_api.crud, "get_session_analytics", raise_database_error)
    response = client.get("/chat/analytics", headers=session_identity[1])

    assert response.status_code == 503
    assert marker not in response.text
    assert marker not in caplog.text
    assert "RuntimeError" in caplog.text


def test_delete_cannot_remove_another_sessions_conversation(client, sample_conversation, db_session):
    token, _, _ = issue_session_token("33333333-3333-4333-8333-333333333333")
    response = client.delete(
        f"/chat/history/{sample_conversation.id}",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404
    assert db_session.get(type(sample_conversation), sample_conversation.id) is not None


def test_memory_and_sync_operations_use_only_the_authenticated_session(client, monkeypatch):
    other_session = "33333333-3333-4333-8333-333333333333"
    token, _, _ = issue_session_token(other_session)
    headers = {"Authorization": f"Bearer {token}"}
    observed = []

    class Memory:
        def list_memories(self, session_id):
            observed.append(("list", session_id))
            return [{"id": "conversation-1", "text": "private memory", "metadata": {}}]

        def delete_memory(self, memory_id, session_id):
            observed.append(("delete", memory_id, session_id))
            return None

    monkeypatch.setattr(chat_api.chat_service, "_get_memory_manager", lambda: Memory())
    monkeypatch.setattr(
        chat_api.chat_service,
        "retry_memory_sync",
        lambda db, session_id, limit: observed.append(("retry", session_id, limit)) or [],
    )

    listed = client.get("/chat/memories", headers=headers)
    deleted = client.delete("/chat/memories/conversation-1", headers=headers)
    retried = client.post("/chat/sync/retry?limit=7", headers=headers)

    assert listed.status_code == 200
    assert listed.json()[0]["id"] == "conversation-1"
    assert deleted.status_code == 404
    assert retried.status_code == 200
    assert observed == [
        ("list", other_session),
        ("delete", "conversation-1", other_session),
        ("retry", other_session, 7),
    ]


def test_invalid_memory_id_and_excessive_pagination_are_rejected(client, session_identity):
    oversized_id = "x" * 129
    memory = client.delete(f"/chat/memories/{oversized_id}", headers=session_identity[1])
    pagination = client.get("/chat/history?limit=101", headers=session_identity[1])

    assert memory.status_code == 422
    assert pagination.status_code == 422


def test_malformed_session_token_is_a_safe_unauthorized_response(client):
    response = client.get(
        "/chat/history",
        headers={"Authorization": "Bearer not-a-valid-token"},
    )

    assert response.status_code == 401
    assert "not-a-valid-token" not in response.text


def test_delete_repeats_chroma_cleanup_after_sql_commit(client, monkeypatch, sample_conversation, db_session):
    class Memory:
        delete_calls = 0
        memories = {sample_conversation.id}

        def delete_conversation(self, conversation_id, session_id):
            self.delete_calls += 1
            self.memories.discard(conversation_id)
            if self.delete_calls == 1:
                self.memories.add(conversation_id)

    memory = Memory()
    monkeypatch.setattr(chat_api.chat_limiter, "check", lambda *args: None)
    monkeypatch.setattr(chat_api.chat_service, "_get_memory_manager", lambda: memory)
    token, _, _ = issue_session_token(sample_conversation.session_id)
    headers = {"Authorization": f"Bearer {token}"}

    response = client.delete(
        f"/chat/history/{sample_conversation.id}",
        headers=headers,
    )

    assert response.status_code == 200
    assert memory.delete_calls == 2
    assert memory.memories == set()
    assert db_session.get(type(sample_conversation), sample_conversation.id) is None


def test_session_tokens_are_signed_and_expire(monkeypatch):
    token, session_id, _ = issue_session_token("44444444-4444-4444-8444-444444444444")
    assert validate_session_token(token) == session_id
    session_part, expiry_part, signature_part = token.split(".")
    tampered_session = f"{session_part[:-1]}5.{expiry_part}.{signature_part}"
    with pytest.raises(HTTPException) as error:
        validate_session_token(tampered_session)
    assert error.value.status_code == 401

    monkeypatch.setattr(settings, "SESSION_TOKEN_TTL_SECONDS", -1)
    expired, _, _ = issue_session_token()
    with pytest.raises(HTTPException) as expired_error:
        validate_session_token(expired)
    assert expired_error.value.status_code == 401


def test_session_token_survives_settings_recreation_but_not_key_rotation(monkeypatch):
    stable_test_key = "test-only-stable-signing-key-not-a-secret"
    monkeypatch.setattr(settings, "SESSION_SIGNING_KEY", stable_test_key)
    token, session_id, _ = issue_session_token(
        "99999999-9999-4999-8999-999999999999"
    )

    recreated_settings = SimpleNamespace(
        SESSION_SIGNING_KEY=stable_test_key,
        SESSION_TOKEN_TTL_SECONDS=settings.SESSION_TOKEN_TTL_SECONDS,
    )
    monkeypatch.setattr(session_api, "settings", recreated_settings)
    assert session_api.validate_session_token(token) == session_id

    recreated_settings.SESSION_SIGNING_KEY = "different-test-key"
    with pytest.raises(HTTPException) as error:
        session_api.validate_session_token(token)
    assert error.value.status_code == 401


def test_session_endpoint_issues_a_server_signed_token(client):
    response = client.post("/chat/session")

    assert response.status_code == 200
    payload = response.json()
    assert session_api.validate_session_token(payload["access_token"]) == payload["session_id"]
    assert payload["token_type"] == "bearer"


def test_chat_rate_limit_is_scoped_and_returns_retry_after(client, monkeypatch):
    session_id = "55555555-5555-4555-8555-555555555555"
    token, _, _ = issue_session_token(session_id)
    headers = {"Authorization": f"Bearer {token}"}
    monkeypatch.setattr(settings, "CHAT_REQUESTS_PER_MINUTE", 1)
    monkeypatch.setattr(
        chat_api.chat_service,
        "process_query",
        lambda **kwargs: {
            "query": "rate limited",
            "research": {"agent": "Research", "output": "text", "confidence": None, "execution_time": 0, "sources": []},
            "analysis": {"agent": "Analysis", "output": "text", "confidence": None, "execution_time": 0},
            "critic": {"agent": "Critic", "output": "text", "confidence": None, "execution_time": 0},
            "analysis_defense": {"agent": "Defense", "output": "text", "confidence": None, "execution_time": 0},
            "fact_check": {"agent": "Fact Check", "output": "text", "confidence": None, "execution_time": 0},
            "decision": {"agent": "Decision", "final_answer": "", "execution_time": 0},
            "pipeline_execution_time": 0,
        },
    )

    first = client.post("/chat/", json={"query": "first"}, headers=headers)
    second = client.post("/chat/", json={"query": "second"}, headers=headers)

    assert first.status_code == 200
    assert second.status_code == 429
    assert int(second.headers["Retry-After"]) >= 1


def test_chat_client_limit_cannot_be_bypassed_by_rotating_session_ids(client, monkeypatch):
    monkeypatch.setattr(settings, "CHAT_REQUESTS_PER_MINUTE", 1)
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: {
        "query": "A rate-limited question",
        "research": {"agent": "Research", "output": "", "confidence": None, "execution_time": 0, "sources": []},
        "analysis": {"agent": "Analysis", "output": "", "confidence": None, "execution_time": 0},
        "critic": {"agent": "Critic", "output": "", "confidence": None, "execution_time": 0},
        "analysis_defense": {"agent": "Defense", "output": "", "confidence": None, "execution_time": 0},
        "fact_check": {"agent": "Fact Check", "output": "", "confidence": None, "execution_time": 0},
        "decision": {"agent": "Decision", "final_answer": "", "execution_time": 0},
        "pipeline_execution_time": 0,
    })

    responses = []
    for session_number in range(5):
        session_id = f"{session_number:08d}-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        token, _, _ = issue_session_token(session_id)
        responses.append(client.post(
            "/chat/",
            json={"query": "A rate-limited question"},
            headers={"Authorization": f"Bearer {token}"},
        ))

    assert [response.status_code for response in responses].count(200) == 4
    assert responses[-1].status_code == 429
    assert int(responses[-1].headers["Retry-After"]) >= 1


def test_overall_request_budget_raises_after_deadline():
    with request_budget(-1):
        with pytest.raises(RequestDeadlineExceeded):
            ensure_time_remaining()


def test_provider_quota_and_deadline_map_to_http_statuses(client, monkeypatch):
    quota_token, _, _ = issue_session_token("77777777-7777-4777-8777-777777777777")
    deadline_token, _, _ = issue_session_token("88888888-8888-4888-8888-888888888888")

    def raise_quota(**kwargs):
        raise GeminiQuotaError("quota")

    monkeypatch.setattr(chat_api.chat_service, "process_query", raise_quota)
    quota = client.post("/chat/", json={"query": "quota"}, headers={"Authorization": f"Bearer {quota_token}"})

    def raise_deadline(**kwargs):
        raise RequestDeadlineExceeded("deadline")

    monkeypatch.setattr(chat_api.chat_service, "process_query", raise_deadline)
    deadline = client.post("/chat/", json={"query": "deadline"}, headers={"Authorization": f"Bearer {deadline_token}"})

    assert quota.status_code == 429
    assert deadline.status_code == 504


def test_execute_approved_research_plan_success(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Execution integration test plan",
        summary="A test plan to verify end-to-end execution.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Collect primary sources.",
                "search_query": "primary sources test",
                "dependencies": [],
            },
            {
                "task_id": "step-2",
                "objective": "Synthesize the source evidence.",
                "search_query": "synthesize source evidence",
                "dependencies": ["step-1"],
            },
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "How does Neuralyn integrate plan execution?",
            "generation_request_id": "c3d4e5f6-a1b2-4c3d-8e4f-5a6b7c8d9e0f",
        },
        headers=session_identity[1],
    )
    assert plan_resp.status_code == 200
    plan_data = plan_resp.json()
    plan_id = plan_data["plan_id"]
    version = plan_data["version"]

    approve_resp = client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["status"] == "approved"

    mock_sources = [
        {
            "source_id": "S01",
            "title": "Neuralyn Architecture Documentation",
            "url": "https://neuralyn.internal/docs",
            "snippet": "Execution engine directly runs the approved plan.",
            "position": 1,
        }
    ]
    mock_pipeline_result = {
        "query": "How does Neuralyn integrate plan execution?",
        "status": "success",
        "conversation_id": plan_data["conversation_id"],
        "research": {
            "agent": "Research Agent",
            "status": "success",
            "output": "Found architectural evidence.",
            "sources": mock_sources,
            "execution_time": 0.5,
        },
        "analysis": {
            "agent": "Analysis Agent",
            "status": "success",
            "output": "Analyzed findings.",
            "execution_time": 0.4,
        },
        "critic": {
            "agent": "Critic Agent",
            "status": "success",
            "output": "Critiqued findings.",
            "execution_time": 0.3,
        },
        "analysis_defense": {
            "agent": "Analysis Agent Defense",
            "status": "success",
            "output": "Defended findings.",
            "execution_time": 0.3,
        },
        "fact_check": {
            "agent": "Fact Checker Agent",
            "status": "success",
            "output": "Fact-checked findings.",
            "sources": mock_sources,
            "execution_time": 0.4,
        },
        "decision": {
            "agent": "Decision Agent",
            "status": "success",
            "final_answer": "Neuralyn connects plan approval directly to five-agent execution.",
            "confidence": 0.95,
            "consensus_score": 0.92,
            "execution_time": 0.6,
            "claims": [
                {
                    "claim_id": "C1",
                    "claim": "Execution integration connects plan approval to pipeline.",
                    "source_ids": ["S01"],
                    "sources": mock_sources,
                    "verdict": "supported",
                }
            ],
            "evidence_coverage": 1.0,
        },
        "pipeline_execution_time": 2.2,
    }

    monkeypatch.setattr(
        chat_api.chat_service,
        "process_query",
        lambda **kwargs: mock_pipeline_result,
    )

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 200
    exec_result = exec_resp.json()
    assert exec_result["status"] == "success"
    assert exec_result["decision"]["final_answer"] == "Neuralyn connects plan approval directly to five-agent execution."

    persisted_plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert persisted_plan.status == "completed"

    plan_detail = client.get(f"/chat/plans/{plan_id}", headers=session_identity[1])
    assert plan_detail.status_code == 200
    tasks = plan_detail.json()["tasks"]
    assert len(tasks) == 2
    for task in tasks:
        assert task["status"] == "completed"
        assert task["result"] is not None
        assert task["result"]["status"] == "succeeded"


def test_execute_unapproved_draft_plan_rejected(
    client,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Draft plan",
        summary="A draft plan not yet approved.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Preliminary check.",
                "search_query": "preliminary check",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Testing draft rejection",
            "generation_request_id": "d4e5f6a1-b2c3-4d4e-8f5a-6b7c8d9e0f1a",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 409
    assert "must be approved" in exec_resp.json()["detail"]


def test_execute_duplicate_execution_rejected(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Concurrency test plan",
        summary="Plan for verifying duplicate execution rejection.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Concurrency check.",
                "search_query": "concurrency check",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Testing concurrency rejection",
            "generation_request_id": "e5f6a1b2-c3d4-4e5f-8a1b-7c8d9e0f1a2b",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    approve_resp = client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert approve_resp.status_code == 200

    claimed_gen = chat_api.crud.claim_research_plan_execution(
        db_session,
        session_identity[0],
        plan_id,
        version,
        "11111111-2222-4333-8444-555555555555",
        lease_seconds=300,
    )
    assert claimed_gen is not None

    dup_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert dup_resp.status_code == 409
    assert "already executing" in dup_resp.json()["detail"]


def test_execute_plan_not_found_and_version_mismatch(
    client,
    monkeypatch,
    session_identity,
):
    missing_id = "00000000-0000-4000-8000-000000000000"
    missing_resp = client.post(
        f"/chat/plans/{missing_id}/execute",
        json={"expected_version": 1},
        headers=session_identity[1],
    )
    assert missing_resp.status_code == 404

    content = ResearchPlanContent(
        title="Version test plan",
        summary="Plan for verifying version mismatch rejection.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Version check.",
                "search_query": "version check",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Testing version mismatch",
            "generation_request_id": "f6a1b2c3-d4e5-4f6a-8b2c-8d9e0f1a2b3c",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    mismatched_id_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"plan_id": missing_id, "expected_version": version},
        headers=session_identity[1],
    )
    assert mismatched_id_resp.status_code == 400

    mismatched_ver_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": 999},
        headers=session_identity[1],
    )
    assert mismatched_ver_resp.status_code == 409


def test_execute_plan_failure_marks_plan_failed(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Failure test plan",
        summary="Plan for verifying execution failure handling.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Failure test step.",
                "search_query": "failure test query",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Testing failure state transition",
            "generation_request_id": "a1b2c3d4-e5f6-4a1b-8c2d-9e0f1a2b3c4d",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    def mock_fail(**kwargs):
        raise RuntimeError("Simulated pipeline failure during execution")

    monkeypatch.setattr(chat_api.chat_service, "process_query", mock_fail)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 502

    persisted_plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert persisted_plan.status == "failed"
    assert "Simulated pipeline failure" in (persisted_plan.last_error or "")


def test_execute_failed_plan_retry_succeeds(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Retry test plan",
        summary="A plan that failed and will be retried.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "First task to retry.",
                "search_query": "retry step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Testing failed plan retry",
            "generation_request_id": "b2c3d4e5-f6a1-4b2c-8d3e-0f1a2b3c4d5e",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    # First attempt: failure
    def mock_fail(**kwargs):
        raise RuntimeError("Transient network outage")

    monkeypatch.setattr(chat_api.chat_service, "process_query", mock_fail)

    fail_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert fail_resp.status_code == 502

    plan_after_fail = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert plan_after_fail.status == "failed"
    assert "Transient network outage" in (plan_after_fail.last_error or "")

    # Second attempt (Retry): success
    mock_sources = [
        {
            "source_id": "S01",
            "title": "Recovered Documentation",
            "url": "https://example.com/recovered",
            "snippet": "Retry succeeded.",
            "position": 1,
        }
    ]
    mock_success_result = {
        "query": "Testing failed plan retry",
        "status": "success",
        "conversation_id": plan_after_fail.conversation_id,
        "research": {
            "agent": "Research Agent",
            "status": "success",
            "output": "Found evidence.",
            "sources": mock_sources,
            "execution_time": 0.5,
        },
        "analysis": {"status": "success", "agent": "Analysis Agent", "output": "ok", "execution_time": 0.1},
        "critic": {"status": "success", "agent": "Critic Agent", "output": "ok", "execution_time": 0.1},
        "analysis_defense": {"status": "success", "agent": "Defense Agent", "output": "ok", "execution_time": 0.1},
        "fact_check": {"status": "success", "agent": "Fact Check Agent", "sources": mock_sources, "output": "ok", "execution_time": 0.1},
        "decision": {
            "agent": "Decision Agent",
            "status": "success",
            "final_answer": "Verified retry answer.",
            "confidence": 0.9,
            "consensus_score": 0.9,
            "execution_time": 0.2,
            "claims": [
                {
                    "claim_id": "C1",
                    "claim": "Verified retry answer.",
                    "source_ids": ["S01"],
                    "sources": mock_sources,
                    "verdict": "supported",
                }
            ],
            "evidence_coverage": 1.0,
        },
        "pipeline_execution_time": 1.1,
    }

    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: mock_success_result)

    retry_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert retry_resp.status_code == 200
    assert retry_resp.json()["decision"]["final_answer"] == "Verified retry answer."

    plan_after_retry = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert plan_after_retry.status == "completed"
    assert plan_after_retry.last_error is None

    tasks = chat_api.crud.get_research_plan_tasks(db_session, session_identity[0], plan_id)
    assert len(tasks) == 1
    assert tasks[0].status == "completed"
    assert tasks[0].result_json["status"] == "succeeded"


def test_execute_failed_plan_concurrent_retries_rejected(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Concurrent retry plan",
        summary="Plan for verifying duplicate retry rejection.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Task 1",
                "search_query": "query 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Testing concurrent retry rejection",
            "generation_request_id": "c3d4e5f6-a1b2-4c3d-8e4f-1a2b3c4d5e6f",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    # Put plan into failed state
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("Outage")))
    client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert plan.status == "failed"

    # Simulate Request 1 claiming the retry lease
    claimed_gen = chat_api.crud.claim_research_plan_execution(
        db_session,
        session_identity[0],
        plan_id,
        version,
        "22222222-3333-4444-8555-666666666666",
        lease_seconds=300,
    )
    assert claimed_gen is not None

    # Request 2 arrives while Request 1 holds the retry lease
    dup_retry_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert dup_retry_resp.status_code == 409
    assert "already executing" in dup_retry_resp.json()["detail"]


def test_previous_generation_cannot_finalize_newer_execution(
    db_session,
    session_identity,
):
    project = chat_api.crud.ensure_general_project(db_session, session_identity[0])
    conv = chat_api.crud.create_conversation(
        db_session, session_identity[0], project.id, "Generation fencing test", None, None, None
    )
    content = ResearchPlanContent(
        title="Generation test plan",
        summary="A plan to verify generation fencing.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    plan = chat_api.crud.create_research_plan(
        db_session, session_identity[0], conv.id, content, generation_request_id="d4e5f6a1-b2c3-4d4e-8f5a-2b3c4d5e6f7a"
    )
    chat_api.crud.approve_research_plan(db_session, session_identity[0], plan.id, 1)

    # Generation 1 claimed
    gen1_id = "11111111-1111-4111-8111-111111111111"
    gen1 = chat_api.crud.claim_research_plan_execution(
        db_session, session_identity[0], plan.id, 1, gen1_id, lease_seconds=300
    )
    assert gen1 == 1

    # Transition to failed
    chat_api.crud.transition_research_plan_execution(
        db_session, session_identity[0], plan.id, gen1_id, gen1, "failed", error="Failure 1"
    )

    # Generation 2 claimed (retry)
    gen2_id = "22222222-2222-4222-8222-222222222222"
    gen2 = chat_api.crud.claim_research_plan_execution(
        db_session, session_identity[0], plan.id, 1, gen2_id, lease_seconds=300
    )
    assert gen2 == 2

    # Stale generation 1 attempts to start or complete tasks
    stale_start = chat_api.crud.start_research_task(
        db_session, session_identity[0], plan.id, "step-1", gen1_id, gen1
    )
    assert stale_start is False

    stale_complete = chat_api.crud.complete_research_task(
        db_session, session_identity[0], plan.id, "step-1", gen1_id, gen1,
        {"status": "succeeded", "task_id": "step-1", "evidence": [{"source_id": "S1", "title": "Stale", "position": 1}]}
    )
    assert stale_complete is False

    # Stale generation 1 attempts to finalize plan
    stale_finalize = chat_api.crud.transition_research_plan_execution(
        db_session, session_identity[0], plan.id, gen1_id, gen1, "completed"
    )
    assert stale_finalize is False

    # Verify plan is still running under generation 2
    reloaded_plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan.id)
    assert reloaded_plan.status == "running"
    assert reloaded_plan.execution_generation == 2
    assert reloaded_plan.execution_id == gen2_id


def test_execute_zero_sources_persists_no_fabricated_evidence(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Zero source test plan",
        summary="A plan that yields zero search results.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Search for nonexistent topic.",
                "search_query": "nonexistent topic query",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Query yielding zero sources",
            "generation_request_id": "e5f6a1b2-c3d4-4e5f-8a1b-3c4d5e6f7a8b",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    mock_empty_pipeline_result = {
        "query": "Query yielding zero sources",
        "status": "partial",
        "conversation_id": plan_resp.json()["conversation_id"],
        "research": {
            "agent": "Research Agent",
            "status": "partial",
            "output": "No sources found.",
            "sources": [],
            "execution_time": 0.2,
        },
        "analysis": {"status": "partial", "agent": "Analysis Agent", "output": "", "execution_time": 0.1},
        "critic": {"status": "partial", "agent": "Critic Agent", "output": "", "execution_time": 0.1},
        "analysis_defense": {"status": "partial", "agent": "Defense Agent", "output": "", "execution_time": 0.1},
        "fact_check": {"status": "partial", "agent": "Fact Check Agent", "sources": [], "output": "", "execution_time": 0.1},
        "decision": {
            "agent": "Decision Agent",
            "status": "partial",
            "final_answer": "The available sources did not support a factual answer to this query.",
            "confidence": None,
            "consensus_score": None,
            "execution_time": 0.1,
            "claims": [],
            "evidence_coverage": 0.0,
        },
        "pipeline_execution_time": 0.6,
    }

    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: mock_empty_pipeline_result)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 200

    tasks = chat_api.crud.get_research_plan_tasks(db_session, session_identity[0], plan_id)
    assert len(tasks) == 1
    task = tasks[0]
    assert task.status == "completed"
    assert task.result_json["status"] == "no_evidence"
    assert task.result_json["evidence"] == []

    # Verify no fabricated URL or title in the database
    task_json_str = str(task.result_json)
    assert "neuralyn.internal" not in task_json_str
    assert "Verified research execution evidence" not in task_json_str


def test_task_transition_failure_returns_500_and_does_not_complete_plan(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Task failure test plan",
        summary="A plan where task completion fails.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Testing task failure transition",
            "generation_request_id": "f6a1b2c3-d4e5-4f6a-8b2c-4d5e6f7a8b9c",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: {
        "status": "success",
        "decision": {"status": "success", "final_answer": "ok"},
        "research": {"sources": [{"source_id": "S1", "title": "Real source", "position": 1}]},
    })

    # Force complete_research_task to fail
    monkeypatch.setattr(chat_api.crud, "complete_research_task", lambda *args, **kwargs: False)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 500
    assert "Failed to record research task completion" in exec_resp.json()["detail"]

    persisted = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert persisted.status == "failed"


def test_plan_transition_failure_returns_500(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Plan transition failure test",
        summary="A plan where final transition fails.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Testing plan transition failure",
            "generation_request_id": "a1b2c3d4-e5f6-4a1b-8c2d-5e6f7a8b9c0d",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: {
        "status": "success",
        "decision": {"status": "success", "final_answer": "ok"},
        "research": {"sources": [{"source_id": "S1", "title": "Real source", "position": 1}]},
    })

    real_transition = chat_api.crud.transition_research_plan_execution

    def mock_transition(db, session_id, pid, exec_id, gen, target_status, **kwargs):
        if target_status == "completed":
            return False
        return real_transition(db, session_id, pid, exec_id, gen, target_status, **kwargs)

    monkeypatch.setattr(chat_api.crud, "transition_research_plan_execution", mock_transition)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 500
    assert "Research plan execution could not be finalized" in exec_resp.json()["detail"]


def test_lease_renewal_and_expiry(
    db_session,
    session_identity,
):
    project = chat_api.crud.ensure_general_project(db_session, session_identity[0])
    conv = chat_api.crud.create_conversation(
        db_session, session_identity[0], project.id, "Lease renewal test", None, None, None
    )
    content = ResearchPlanContent(
        title="Lease renewal plan",
        summary="A plan for verifying lease renewal and expiration.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    plan = chat_api.crud.create_research_plan(
        db_session, session_identity[0], conv.id, content, generation_request_id="b2c3d4e5-f6a1-4b2c-8d3e-6f7a8b9c0d1e"
    )
    chat_api.crud.approve_research_plan(db_session, session_identity[0], plan.id, 1)

    exec_id = str(uuid4())
    gen = chat_api.crud.claim_research_plan_execution(
        db_session, session_identity[0], plan.id, 1, exec_id, lease_seconds=10
    )
    assert gen == 1

    # Successful renewal
    renewed = chat_api.crud.renew_research_plan_lease(
        db_session, session_identity[0], plan.id, exec_id, gen, lease_seconds=30
    )
    assert renewed is True

    # Renewal with wrong generation fails
    stale_renew = chat_api.crud.renew_research_plan_lease(
        db_session, session_identity[0], plan.id, exec_id, generation=99, lease_seconds=30
    )
    assert stale_renew is False

    # Renewal with wrong execution_id fails
    wrong_id_renew = chat_api.crud.renew_research_plan_lease(
        db_session, session_identity[0], plan.id, str(uuid4()), gen, lease_seconds=30
    )
    assert wrong_id_renew is False

    # Renewal on expired lease fails
    past_time = datetime.now(timezone.utc) + timedelta(seconds=100)
    expired_renew = chat_api.crud.renew_research_plan_lease(
        db_session, session_identity[0], plan.id, exec_id, gen, lease_seconds=30, now=past_time
    )
    assert expired_renew is False


def test_execute_plan_search_provider_exception_fails_tasks_and_plan(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Provider exception plan",
        summary="Verifying provider exception handling.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Provider failure test query",
            "generation_request_id": "a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    mock_provider_failed_result = {
        "query": "Provider failure test query",
        "status": "partial",
        "conversation_id": plan_resp.json()["conversation_id"],
        "research": {
            "agent": "Research Agent",
            "status": "partial",
            "output": "No sources.",
            "sources": [],
            "execution_time": 0.1,
            "metadata": {
                "provider_status": "failed",
                "provider_error": "Web search unavailable: ConnectionError.",
                "research_warning": "Web search unavailable: ConnectionError.",
            },
        },
        "analysis": {"status": "partial", "agent": "Analysis Agent", "output": "", "execution_time": 0.1},
        "critic": {"status": "partial", "agent": "Critic Agent", "output": "", "execution_time": 0.1},
        "analysis_defense": {"status": "partial", "agent": "Defense Agent", "output": "", "execution_time": 0.1},
        "fact_check": {"status": "partial", "agent": "Fact Check Agent", "sources": [], "output": "", "execution_time": 0.1},
        "decision": {
            "agent": "Decision Agent",
            "status": "partial",
            "final_answer": "Research could not be completed because the search provider was unavailable.",
            "claims": [],
            "execution_time": 0.1,
        },
        "pipeline_execution_time": 0.5,
    }
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: mock_provider_failed_result)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 502
    assert "ConnectionError" in exec_resp.json()["detail"]["message"]

    plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert plan.status == "failed"
    assert "ConnectionError" in (plan.last_error or "")

    tasks = chat_api.crud.get_research_plan_tasks(db_session, session_identity[0], plan_id)
    assert len(tasks) == 1
    task = tasks[0]
    assert task.status == "failed"
    assert "ConnectionError" in (task.error_message or "")
    assert task.result_json is None


def test_execute_plan_search_provider_timeout_fails_tasks_and_plan(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Provider timeout plan",
        summary="Verifying provider timeout handling.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Provider timeout test query",
            "generation_request_id": "b2c3d4e5-f6a7-4b8c-9d0e-1f2a3b4c5d6e",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    mock_timeout_result = {
        "query": "Provider timeout test query",
        "status": "partial",
        "conversation_id": plan_resp.json()["conversation_id"],
        "research": {
            "agent": "Research Agent",
            "status": "partial",
            "output": "No sources.",
            "sources": [],
            "execution_time": 0.1,
            "metadata": {
                "provider_status": "timeout",
                "provider_error": "Web search timed out: TimeoutError.",
                "research_warning": "Web search timed out: TimeoutError.",
            },
        },
        "analysis": {"status": "partial", "agent": "Analysis Agent", "output": "", "execution_time": 0.1},
        "critic": {"status": "partial", "agent": "Critic Agent", "output": "", "execution_time": 0.1},
        "analysis_defense": {"status": "partial", "agent": "Defense Agent", "output": "", "execution_time": 0.1},
        "fact_check": {"status": "partial", "agent": "Fact Check Agent", "sources": [], "output": "", "execution_time": 0.1},
        "decision": {
            "agent": "Decision Agent",
            "status": "partial",
            "final_answer": "Research could not be completed because the search provider timed out.",
            "claims": [],
            "execution_time": 0.1,
        },
        "pipeline_execution_time": 0.5,
    }
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: mock_timeout_result)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 504
    assert "timed out" in exec_resp.json()["detail"]["message"].lower()

    plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert plan.status == "failed"
    assert "timed out" in (plan.last_error or "").lower()

    tasks = chat_api.crud.get_research_plan_tasks(db_session, session_identity[0], plan_id)
    assert len(tasks) == 1
    assert tasks[0].status == "failed"
    assert "timed out" in (tasks[0].error_message or "").lower()
    assert tasks[0].result_json is None


def test_execute_plan_successful_empty_search_persists_no_evidence(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Empty search plan",
        summary="Verifying legitimate empty search handling.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Empty search query",
            "generation_request_id": "c3d4e5f6-a7b8-4c9d-0e1f-2a3b4c5d6e7f",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    mock_empty_search_result = {
        "query": "Empty search query",
        "status": "partial",
        "conversation_id": plan_resp.json()["conversation_id"],
        "research": {
            "agent": "Research Agent",
            "status": "success",
            "output": "No sources found on topic.",
            "sources": [],
            "execution_time": 0.1,
            "metadata": {
                "provider_status": "succeeded",
                "search_queries_attempted": 1,
                "search_queries_succeeded": 1,
            },
        },
        "analysis": {"status": "partial", "agent": "Analysis Agent", "output": "", "execution_time": 0.1},
        "critic": {"status": "partial", "agent": "Critic Agent", "output": "", "execution_time": 0.1},
        "analysis_defense": {"status": "partial", "agent": "Defense Agent", "output": "", "execution_time": 0.1},
        "fact_check": {"status": "partial", "agent": "Fact Check Agent", "sources": [], "output": "", "execution_time": 0.1},
        "decision": {
            "agent": "Decision Agent",
            "status": "partial",
            "final_answer": "The available sources did not support a factual answer to this query.",
            "claims": [],
            "execution_time": 0.1,
        },
        "pipeline_execution_time": 0.5,
    }
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: mock_empty_search_result)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 200

    plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert plan.status == "completed"

    tasks = chat_api.crud.get_research_plan_tasks(db_session, session_identity[0], plan_id)
    assert len(tasks) == 1
    assert tasks[0].status == "completed"
    assert tasks[0].result_json["status"] == "no_evidence"
    assert tasks[0].result_json["evidence"] == []
    assert tasks[0].result_json["provider_status"] == "succeeded"


def test_execute_plan_successful_search_with_sources_persists_succeeded(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Sources search plan",
        summary="Verifying search with sources.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Search with sources query",
            "generation_request_id": "d4e5f6a7-b8c9-4d0e-1f2a-3b4c5d6e7f8a",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    mock_sources = [
        {"source_id": "S1", "title": "Verified source", "url": "https://example.com/verified", "position": 1}
    ]
    mock_success_result = {
        "query": "Search with sources query",
        "status": "success",
        "conversation_id": plan_resp.json()["conversation_id"],
        "research": {
            "agent": "Research Agent",
            "status": "success",
            "output": "Found sources.",
            "sources": mock_sources,
            "execution_time": 0.2,
            "metadata": {"provider_status": "succeeded"},
        },
        "analysis": {"status": "success", "agent": "Analysis Agent", "output": "ok", "execution_time": 0.1},
        "critic": {"status": "success", "agent": "Critic Agent", "output": "ok", "execution_time": 0.1},
        "analysis_defense": {"status": "success", "agent": "Defense Agent", "output": "ok", "execution_time": 0.1},
        "fact_check": {"status": "success", "agent": "Fact Check Agent", "sources": mock_sources, "output": "ok", "execution_time": 0.1},
        "decision": {
            "agent": "Decision Agent",
            "status": "success",
            "final_answer": "Verified answer.",
            "claims": [{"claim_id": "C1", "claim": "Verified answer.", "source_ids": ["S1"], "sources": mock_sources, "verdict": "supported"}],
            "execution_time": 0.2,
        },
        "pipeline_execution_time": 0.7,
    }
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: mock_success_result)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 200

    plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert plan.status == "completed"

    tasks = chat_api.crud.get_research_plan_tasks(db_session, session_identity[0], plan_id)
    assert len(tasks) == 1
    assert tasks[0].status == "completed"
    assert tasks[0].result_json["status"] == "succeeded"
    assert len(tasks[0].result_json["evidence"]) == 1
    assert tasks[0].result_json["evidence"][0]["source_id"] == "S1"


def test_execute_plan_partial_provider_failure_returns_partial_status(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="Partial failure plan",
        summary="Verifying partial failure handling.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "Partial provider failure query",
            "generation_request_id": "e5f6a7b8-c9d0-4e1f-2a3b-4c5d6e7f8a9b",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    mock_sources = [
        {"source_id": "S1", "title": "Initial source", "url": "https://example.com/initial", "position": 1}
    ]
    mock_partial_result = {
        "query": "Partial provider failure query",
        "status": "partial",
        "conversation_id": plan_resp.json()["conversation_id"],
        "research": {
            "agent": "Research Agent",
            "status": "success",
            "output": "Found initial source.",
            "sources": mock_sources,
            "execution_time": 0.2,
            "metadata": {"provider_status": "succeeded"},
        },
        "analysis": {"status": "success", "agent": "Analysis Agent", "output": "ok", "execution_time": 0.1},
        "critic": {"status": "success", "agent": "Critic Agent", "output": "ok", "execution_time": 0.1},
        "analysis_defense": {"status": "success", "agent": "Defense Agent", "output": "ok", "execution_time": 0.1},
        "fact_check": {
            "agent": "Fact Checker Agent",
            "status": "partial",
            "sources": mock_sources,
            "output": "Partial check.",
            "execution_time": 0.2,
            "metadata": {
                "targeted_verification_warning": "Targeted verification unavailable: TimeoutError.",
            },
        },
        "decision": {
            "agent": "Decision Agent",
            "status": "partial",
            "final_answer": "Verified with limitations.",
            "claims": [{"claim_id": "C1", "claim": "Verified claim.", "source_ids": ["S1"], "sources": mock_sources, "verdict": "supported"}],
            "execution_time": 0.2,
        },
        "pipeline_execution_time": 0.8,
    }
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: mock_partial_result)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 200
    assert exec_resp.json()["status"] == "partial"
    assert exec_resp.json()["fact_check"]["status"] == "partial"

    plan = chat_api.crud.get_research_plan(db_session, session_identity[0], plan_id)
    assert plan.status == "completed"

    tasks = chat_api.crud.get_research_plan_tasks(db_session, session_identity[0], plan_id)
    assert len(tasks) == 1
    assert tasks[0].status == "completed"
    assert tasks[0].result_json["status"] == "succeeded"


def test_no_fabricated_evidence_under_any_provider_failure(
    client,
    db_session,
    monkeypatch,
    session_identity,
):
    content = ResearchPlanContent(
        title="No fabrication on failure plan",
        summary="Verifying no synthetic evidence on failure.",
        tasks=[
            {
                "task_id": "step-1",
                "objective": "Step 1",
                "search_query": "step 1",
                "dependencies": [],
            }
        ],
    )
    monkeypatch.setattr(
        chat_api.chat_service,
        "generate_research_plan",
        lambda **kwargs: (content, False),
    )

    plan_resp = client.post(
        "/chat/plan",
        json={
            "query": "No fabrication query",
            "generation_request_id": "f6a7b8c9-d0e1-4f2a-3b4c-5d6e7f8a9b0c",
        },
        headers=session_identity[1],
    )
    plan_id = plan_resp.json()["plan_id"]
    version = plan_resp.json()["version"]

    client.post(
        f"/chat/plans/{plan_id}/approve",
        json={"expected_version": version},
        headers=session_identity[1],
    )

    mock_failed_result = {
        "query": "No fabrication query",
        "status": "partial",
        "conversation_id": plan_resp.json()["conversation_id"],
        "research": {
            "agent": "Research Agent",
            "status": "partial",
            "output": "No sources.",
            "sources": [],
            "execution_time": 0.1,
            "metadata": {
                "provider_status": "failed",
                "provider_error": "Web search failed: HTTPError.",
                "research_warning": "Web search failed: HTTPError.",
            },
        },
        "analysis": {"status": "partial", "agent": "Analysis Agent", "output": "", "execution_time": 0.1},
        "critic": {"status": "partial", "agent": "Critic Agent", "output": "", "execution_time": 0.1},
        "analysis_defense": {"status": "partial", "agent": "Defense Agent", "output": "", "execution_time": 0.1},
        "fact_check": {"status": "partial", "agent": "Fact Check Agent", "sources": [], "output": "", "execution_time": 0.1},
        "decision": {
            "agent": "Decision Agent",
            "status": "partial",
            "final_answer": "Research could not be completed because the search provider was unavailable.",
            "claims": [],
            "execution_time": 0.1,
        },
        "pipeline_execution_time": 0.5,
    }
    monkeypatch.setattr(chat_api.chat_service, "process_query", lambda **kwargs: mock_failed_result)

    exec_resp = client.post(
        f"/chat/plans/{plan_id}/execute",
        json={"expected_version": version},
        headers=session_identity[1],
    )
    assert exec_resp.status_code == 502

    # Check tasks in database
    tasks = chat_api.crud.get_research_plan_tasks(db_session, session_identity[0], plan_id)
    assert len(tasks) == 1
    task = tasks[0]
    assert task.status == "failed"
    assert task.result_json is None

    # Verify no fabricated URLs in the response or DB
    body_str = str(exec_resp.json())
    assert "neuralyn.internal/verified" not in body_str
    assert "Verified research execution" not in body_str