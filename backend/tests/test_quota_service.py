import pytest
import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from database.models import UsageQuotaRecord
from services.quota_service import QuotaService, QuotaExhaustedError, _QUOTA_LIMITS, _build_quota_limits
from tools.llm_client import LLMClient, GeminiQuotaError
from tools.web_search import WebSearchClient
from utils.config import settings


@pytest.fixture
def quota_svc():
    return QuotaService()


def test_quota_configuration_defaults():
    assert settings.QUOTA_GEMINI_REQUESTS_PER_DAY >= 1
    assert settings.QUOTA_GEMINI_TOKENS_PER_DAY >= 1
    assert settings.QUOTA_TAVILY_SEARCHES_PER_DAY >= 1
    assert settings.QUOTA_TAVILY_SEARCHES_PER_MONTH >= 1
    assert settings.QUOTA_RESEARCH_TASKS_PER_EXECUTION >= 1
    assert settings.QUOTA_RESEARCH_ITERATIONS_PER_EXECUTION >= 1
    assert settings.QUOTA_DOCUMENT_CHUNKS_PER_SESSION >= 1
    assert settings.QUOTA_MEMORY_RECORDS_PER_SESSION >= 1
    assert settings.QUOTA_REPORTS_PER_DAY >= 1
    assert settings.QUOTA_CONCURRENT_REQUESTS >= 1
    assert settings.QUOTA_RESERVATION_EXPIRY_SECONDS >= 1


def test_reserve_and_check_quota(db_session, quota_svc):
    session_id = "test-session-1"
    # Check quota initially
    can_proceed = quota_svc.check_quota(db_session, "gemini", "request", 1)
    assert can_proceed is True

    # Reserve 1 request
    res_id = quota_svc.reserve(
        db_session,
        session_id=session_id,
        provider="gemini",
        operation="generate_response",
        resource_category="request",
        amount=1,
    )
    assert res_id.startswith("uql_")

    record = db_session.get(UsageQuotaRecord, res_id)
    assert record is not None
    assert record.status == "reserved"
    assert record.reserved_amount == 1
    assert record.provider == "gemini"


def test_quota_exhaustion_rejection(db_session, quota_svc, monkeypatch):
    session_id = "test-session-exhaust"
    # Temporarily set limit to 2
    monkeypatch.setitem(_QUOTA_LIMITS, ("gemini", "request"), (2, "day"))

    # Reserve 1
    res1 = quota_svc.reserve(db_session, session_id, "gemini", "op", "request", 1)
    assert res1

    # Reserve 2nd
    res2 = quota_svc.reserve(db_session, session_id, "gemini", "op", "request", 1)
    assert res2

    # 3rd should be rejected
    assert quota_svc.check_quota(db_session, "gemini", "request", 1) is False
    with pytest.raises(QuotaExhaustedError):
        quota_svc.reserve(db_session, session_id, "gemini", "op", "request", 1)


def test_record_actual_and_estimated_usage(db_session, quota_svc):
    session_id = "test-session-usage"
    res_id = quota_svc.reserve(db_session, session_id, "gemini", "op", "token", 100)

    # Record actual
    quota_svc.record_usage(db_session, res_id, actual_amount=150, estimated_amount=120)

    record = db_session.get(UsageQuotaRecord, res_id)
    assert record.status == "completed"
    assert record.actual_amount == 150
    assert record.estimated_amount == 120
    assert record.completed_at is not None


def test_idempotent_reservation(db_session, quota_svc):
    session_id = "test-session-idem"
    key = "unique-key-12345"

    res1 = quota_svc.reserve(
        db_session,
        session_id=session_id,
        provider="tavily",
        operation="search",
        resource_category="search",
        amount=1,
        idempotency_key=key,
    )

    # Calling with same key should return the exact same reservation ID
    res2 = quota_svc.reserve(
        db_session,
        session_id=session_id,
        provider="tavily",
        operation="search",
        resource_category="search",
        amount=1,
        idempotency_key=key,
    )
    assert res1 == res2

    records = db_session.query(UsageQuotaRecord).filter(UsageQuotaRecord.idempotency_key == key).all()
    assert len(records) == 1


def test_release_reservation(db_session, quota_svc, monkeypatch):
    session_id = "test-session-release"
    monkeypatch.setitem(_QUOTA_LIMITS, ("tavily", "search"), (1, "day"))

    res_id = quota_svc.reserve(db_session, session_id, "tavily", "search", "search", 1)
    assert quota_svc.check_quota(db_session, "tavily", "search", 1) is False

    # Release it
    quota_svc.release_reservation(db_session, res_id)
    record = db_session.get(UsageQuotaRecord, res_id)
    assert record.status == "released"

    # Now quota should be free again
    assert quota_svc.check_quota(db_session, "tavily", "search", 1) is True


def test_record_failure(db_session, quota_svc):
    session_id = "test-session-fail"
    res_id = quota_svc.reserve(db_session, session_id, "tavily", "search", "search", 1)
    quota_svc.record_failure(db_session, res_id)

    record = db_session.get(UsageQuotaRecord, res_id)
    assert record.status == "failed"


def test_stale_reservation_expiry(db_session, quota_svc):
    session_id = "test-session-stale"
    res_id = quota_svc.reserve(db_session, session_id, "gemini", "op", "request", 1)
    record = db_session.get(UsageQuotaRecord, res_id)

    # Backdate created_at past expiry
    record.created_at = datetime.now(timezone.utc) - timedelta(seconds=settings.QUOTA_RESERVATION_EXPIRY_SECONDS + 10)
    db_session.flush()

    expired_count = quota_svc.expire_stale_reservations(db_session)
    assert expired_count >= 1
    assert record.status == "expired"


def test_concurrent_reservations(db_session, quota_svc, monkeypatch):
    monkeypatch.setitem(_QUOTA_LIMITS, ("internal", "task"), (5, "execution"))
    execution_id = "exec-concurrent-1"

    success_ids = []
    failed_exceptions = []
    lock = threading.Lock()

    # Note: SQLAlchemy sessions are not thread-safe, but QuotaService itself has self._lock
    # protecting reserve() critical sections.
    def worker():
        try:
            r = quota_svc.reserve(
                db_session,
                session_id="session-concurrent",
                provider="internal",
                operation="run_task",
                resource_category="task",
                amount=1,
                execution_id=execution_id,
            )
            with lock:
                success_ids.append(r)
        except QuotaExhaustedError as e:
            with lock:
                failed_exceptions.append(e)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 5 should succeed, 3 should fail
    assert len(success_ids) == 5
    assert len(failed_exceptions) == 3


def test_llm_client_integration_with_quota(db_session, monkeypatch):
    client = LLMClient.__new__(LLMClient)
    client.max_retries = 0
    client.retry_delay = 0
    client.api_key = "fake_key"

    mock_response = MagicMock()
    mock_response.text = "Hello world"
    mock_response.usage_metadata = MagicMock(total_token_count=42, prompt_token_count=12, candidates_token_count=30)

    mock_genai_client = MagicMock()
    mock_genai_client.models.generate_content.return_value = mock_response
    client.client = mock_genai_client

    out = client.generate_response(
        prompt="Hi",
        db=db_session,
        session_id="sess-llm-1",
    )
    assert out == "Hello world"

    records = db_session.query(UsageQuotaRecord).filter(UsageQuotaRecord.session_id == "sess-llm-1").all()
    assert len(records) == 2
    by_cat = {r.resource_category: r for r in records}
    assert by_cat["request"].status == "completed"
    assert by_cat["request"].actual_amount == 1
    assert by_cat["token"].status == "completed"
    assert by_cat["token"].actual_amount == 42


def test_llm_client_high_token_count_does_not_exhaust_request_quota(db_session, monkeypatch):
    client = LLMClient.__new__(LLMClient)
    client.max_retries = 0
    client.api_key = "fake_key"

    mock_response = MagicMock()
    mock_response.text = "Detailed answer"
    mock_response.usage_metadata = MagicMock(total_token_count=3500, prompt_token_count=2500, candidates_token_count=1000)

    mock_genai_client = MagicMock()
    mock_genai_client.models.generate_content.return_value = mock_response
    client.client = mock_genai_client

    monkeypatch.setitem(_QUOTA_LIMITS, ("gemini", "request"), (5, "day"))
    monkeypatch.setitem(_QUOTA_LIMITS, ("gemini", "token"), (50000, "day"))

    # Even with 3500 tokens per call, 2 consecutive requests must succeed under a 5-request limit
    assert client.generate_response(prompt="Q1", db=db_session, session_id="sess-llm-high-tok") == "Detailed answer"
    assert client.generate_response(prompt="Q2", db=db_session, session_id="sess-llm-high-tok") == "Detailed answer"


def test_llm_client_quota_rejection(db_session, monkeypatch):
    client = LLMClient.__new__(LLMClient)
    client.max_retries = 0
    client.api_key = "fake_key"
    client.client = MagicMock()

    monkeypatch.setitem(_QUOTA_LIMITS, ("gemini", "request"), (0, "day"))

    with pytest.raises(GeminiQuotaError):
        client.generate_response(
            prompt="Hi",
            db=db_session,
            session_id="sess-llm-exhaust",
        )


def test_tavily_search_integration_with_quota(db_session, monkeypatch):
    search_client = WebSearchClient()
    mock_tavily = MagicMock()
    mock_tavily.search.return_value = {"results": [{"title": "Doc", "url": "https://example.com"}]}
    search_client.client = mock_tavily

    res = search_client.search(
        query="test query",
        db=db_session,
        session_id="sess-search-1",
    )
    assert len(res) == 1

    records = db_session.query(UsageQuotaRecord).filter(UsageQuotaRecord.session_id == "sess-search-1").all()
    assert len(records) == 1
    assert records[0].status == "completed"
    assert records[0].actual_amount == 1


def test_tavily_search_failure_records_quota_failure(db_session, monkeypatch):
    search_client = WebSearchClient()
    mock_tavily = MagicMock()
    mock_tavily.search.side_effect = RuntimeError("Network error")
    search_client.client = mock_tavily

    with pytest.raises(RuntimeError):
        search_client.search(
            query="test query",
            db=db_session,
            session_id="sess-search-fail",
        )

    records = db_session.query(UsageQuotaRecord).filter(UsageQuotaRecord.session_id == "sess-search-fail").all()
    assert len(records) == 1
    assert records[0].status == "failed"


def test_semantic_memory_quota_recorded_as_completed(db_session):
    from unittest.mock import MagicMock
    from schemas.semantic_memory_schema import SemanticMemoryCreate
    from services.semantic_memory_service import SemanticMemoryService

    svc = SemanticMemoryService(retrieval_engine=MagicMock())
    svc.save_memory(
        db=db_session,
        session_id="sess-mem-quota",
        mem_in=SemanticMemoryCreate(
            category="user_context",
            content="Prefer concise bullet summaries.",
            confidence=0.9,
        ),
    )

    records = db_session.query(UsageQuotaRecord).filter(UsageQuotaRecord.session_id == "sess-mem-quota").all()
    assert len(records) == 1
    assert records[0].status == "completed"
    assert records[0].actual_amount == 1


def test_quota_service_acquires_postgres_advisory_lock():
    from services.quota_service import QuotaService

    mock_db = MagicMock()
    mock_db.get_bind.return_value.dialect.name = "postgresql"
    QuotaService._acquire_db_lock(mock_db, "gemini", "request", session_id="s1")
    mock_db.execute.assert_called_once()
    sql_arg = str(mock_db.execute.call_args[0][0])
    assert "pg_advisory_xact_lock" in sql_arg


def test_llm_client_fallback_on_server_error_and_fence_stripping():
    from pydantic import BaseModel
    from tools.llm_client import generate_structured_response
    import tools.llm_client as llm_mod

    class SampleSchema(BaseModel):
        answer: str

    calls = []

    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == "primary-model":
                raise RuntimeError("503 Service Unavailable")
            return MagicMock(text='```json\n{"answer": "ok"}\n```', usage_metadata=None)

    client = LLMClient.__new__(LLMClient)
    client.api_key = "fake"
    client.model = "primary-model"
    client.fallback_models = ["fallback-model"]
    client.max_retries = 0
    client.retry_delay = 0
    client.client = type("Client", (), {"models": Models()})()

    prev = llm_mod.llm
    llm_mod.llm = client
    try:
        res = generate_structured_response("prompt", SampleSchema)
    finally:
        llm_mod.llm = prev

    assert res.answer == "ok"
    assert calls == ["primary-model", "fallback-model"]


def test_llm_client_read_timeout_retries_and_falls_back_and_cooldown_skips_429():
    import httpx
    import tools.llm_client as llm_mod

    calls = []

    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == "m-quota":
                raise RuntimeError("429 RESOURCE_EXHAUSTED You exceeded your current quota")
            if kwargs["model"] == "m-slow":
                raise httpx.ReadTimeout("The read operation timed out")
            return MagicMock(text="Recovered answer", usage_metadata=None)

    client = LLMClient.__new__(LLMClient)
    client.api_key = "fake"
    client.model = "m-quota"
    client.fallback_models = ["m-slow", "m-healthy"]
    client._model_cooldowns = {}
    client.max_retries = 0
    client.retry_delay = 0
    client.client = type("Client", (), {"models": Models()})()

    assert client.generate_response("Q1") == "Recovered answer"
    assert calls == ["m-quota", "m-slow", "m-healthy"]

    # Second call should skip m-quota due to 120s cooldown
    calls.clear()
    assert client.generate_response("Q2") == "Recovered answer"
    assert calls == ["m-slow", "m-healthy"]
