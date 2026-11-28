import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from database.models import Project, Conversation, UsageQuotaRecord
from services.quota_service import quota_service, QuotaExhaustedError, _QUOTA_LIMITS
from services.document_service import default_document_service, DocumentProcessingError
from services.report_generation_service import default_report_generation_service, ReportGenerationError
from services.semantic_memory_service import default_semantic_memory_service
from schemas.semantic_memory_schema import SemanticMemoryCreate
from schemas.sufficiency_schema import FollowUpTaskSpec
from services.iterative_research_service import default_iterative_research_service
from orchestrator.dag_engine import DAGEngine, TaskContext, execute_single_task


def test_api_quota_status_endpoint(client, session_identity):
    session_id, headers = session_identity
    res = client.get("/chat/usage/quota-status", headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["session_id"] == session_id
    assert "quotas" in data
    assert len(data["quotas"]) > 0
    assert "is_exhausted" in data


def test_api_usage_history_and_summary(client, session_identity, db_session):
    session_id, headers = session_identity

    # Seed a usage quota record
    res_id = quota_service.reserve(
        db=db_session,
        session_id=session_id,
        provider="gemini",
        operation="generate_response",
        resource_category="request",
        amount=1,
    )
    quota_service.record_usage(db_session, res_id, actual_amount=50)
    db_session.commit()

    # Get history
    hist_res = client.get("/chat/usage/history", headers=headers)
    assert hist_res.status_code == 200
    hist_data = hist_res.json()
    assert hist_data["total_records"] >= 1
    assert any(r["id"] == res_id for r in hist_data["records"])

    # Get summary
    sum_res = client.get("/chat/usage/summary", headers=headers)
    assert sum_res.status_code == 200
    sum_data = sum_res.json()
    assert len(sum_data) >= 1
    assert any(item["provider"] == "gemini" for item in sum_data)


def test_api_execution_usage(client, session_identity, db_session):
    session_id, headers = session_identity
    exec_id = "exec-test-123"

    res_id = quota_service.reserve(
        db=db_session,
        session_id=session_id,
        provider="internal",
        operation="dag_task",
        resource_category="task",
        amount=1,
        execution_id=exec_id,
    )
    db_session.commit()

    res = client.get(f"/chat/usage/execution/{exec_id}", headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["execution_id"] == exec_id
    assert data["total_tasks"] == 1
    assert len(data["records"]) == 1


def test_api_session_isolation_on_usage(client, session_identity, db_session):
    session_id, headers = session_identity
    other_session = "22222222-2222-4222-8222-222222222222"

    # Seed record for other session
    quota_service.reserve(
        db=db_session,
        session_id=other_session,
        provider="gemini",
        operation="other_op",
        resource_category="request",
        amount=1,
    )
    db_session.commit()

    # User should only see their own records
    hist_res = client.get("/chat/usage/history", headers=headers)
    assert hist_res.status_code == 200
    for r in hist_res.json()["records"]:
        assert r["session_id"] == session_id


def test_document_chunk_quota_exhaustion(db_session, monkeypatch):
    monkeypatch.setitem(_QUOTA_LIMITS, ("internal", "chunk"), (0, "session"))
    session_id = "doc-sess-exhaust"

    fake_pdf = b"%PDF-1.4 mock pdf content"
    with patch.object(default_document_service, "validate_and_hash_pdf", return_value=("hash123", "test.pdf", 100)), \
         patch.object(default_document_service, "extract_pdf_pages", return_value=[(1, "Sample extracted text from PDF")]):
        with pytest.raises(DocumentProcessingError, match="chunk quota exhausted"):
            default_document_service.process_and_index_document(
                db=db_session,
                session_id=session_id,
                file_bytes=fake_pdf,
                original_filename="test.pdf",
            )


def test_semantic_memory_quota_exhaustion(db_session, monkeypatch):
    monkeypatch.setitem(_QUOTA_LIMITS, ("internal", "memory"), (0, "session"))
    session_id = "mem-sess-exhaust"

    with patch.object(default_semantic_memory_service, "_index_in_chroma"):
        with pytest.raises(QuotaExhaustedError):
            default_semantic_memory_service.save_memory(
                db=db_session,
                session_id=session_id,
                mem_in=SemanticMemoryCreate(
                    category="conversation",
                    content="A memorable fact",
                ),
            )


def test_iterative_research_quota_exhaustion(db_session, monkeypatch):
    monkeypatch.setitem(_QUOTA_LIMITS, ("internal", "iteration"), (0, "execution"))
    session_id = "iter-sess-exhaust"
    exec_id = "exec-iter-exhaust"

    # Appending tasks should return empty list when quota exhausted
    created = default_iterative_research_service.append_and_execute_follow_up_tasks(
        db=db_session,
        session_id=session_id,
        plan_id="plan-123",
        execution_id=exec_id,
        generation=1,
        follow_up_tasks=[
            FollowUpTaskSpec(
                task_id="follow-1",
                objective="Obj",
                search_query="Query",
                unresolved_claim_or_question="Question",
                evidence_gap_id="gap-1",
                expected_evidence="Evidence",
            )
        ],
    )
    assert created == []
