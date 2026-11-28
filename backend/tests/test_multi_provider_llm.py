from types import SimpleNamespace
import pytest
from sqlalchemy import select

from database.models import UsageQuotaRecord
from schemas.evidence_schema import DecisionPlan, FactCheckReport, ResearchReport
from tools import llm_client
from tools.llm_client import LLMClient, pydantic_to_groq_strict_schema


def test_missing_groq_api_key_does_not_break_startup(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-only")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(llm_client.settings, "GROQ_API_KEY", None)
    monkeypatch.setattr(llm_client.genai, "Client", lambda **kwargs: SimpleNamespace(models=object()))

    client = LLMClient()
    assert client.groq_client is None
    chain = client._build_candidate_chain()
    assert all(prov == "gemini" for prov, _ in chain)
    assert chain[0][1] == llm_client.settings.GEMINI_MODEL


@pytest.mark.parametrize("schema_cls", [FactCheckReport, ResearchReport, DecisionPlan])
def test_groq_strict_schema_adapter_enforces_strict_json_schema(schema_cls):
    strict = pydantic_to_groq_strict_schema(schema_cls)
    assert strict["name"] == schema_cls.__name__
    assert strict["strict"] is True

    def _assert_strict_objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False
                props = node.get("properties", {})
                assert set(node.get("required", [])) == set(props.keys())
            assert "$defs" not in node
            for val in node.values():
                _assert_strict_objects(val)
        elif isinstance(node, list):
            for item in node:
                _assert_strict_objects(item)

    _assert_strict_objects(strict["schema"])


def test_gemini_to_groq_fallback_and_isolated_quota_accounting(db_session, monkeypatch):
    session_id = "44444444-4444-4444-4444-444444444444"
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)

    gemini_calls = []
    groq_calls = []

    class FakeGeminiModels:
        def generate_content(self, **kwargs):
            gemini_calls.append(kwargs["model"])
            err = RuntimeError("503 service unavailable")
            err.code = 503
            raise err

    class FakeGeminiClient:
        def __init__(self, api_key=None, http_options=None):
            self.models = FakeGeminiModels()

        def close(self):
            pass

    class FakeGroqCompletions:
        def create(self, **kwargs):
            groq_calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"selected_claim_ids": ["C1"]}'))],
                usage=SimpleNamespace(prompt_tokens=42, completion_tokens=11, total_tokens=53),
            )

    monkeypatch.setattr(llm_client.genai, "Client", FakeGeminiClient)
    client = LLMClient.__new__(LLMClient)
    client.api_key = "test-gemini"
    client.client = FakeGeminiClient()
    client.model = "gemini-3.8-flash"
    client.fallback_models = ["gemini-3.1-flash-lite"]
    client.groq_api_key = "test-groq"
    client.groq_model = "openai/gpt-oss-120b"
    client.groq_fallback_models = ["openai/gpt-oss-20b"]
    client.groq_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeGroqCompletions()))
    client.groq_max_retries = 0
    client.max_retries = 0
    client.retry_delay = 0
    client._model_cooldowns = {}
    client._circuit_failures = {}
    client._circuit_threshold = 3
    client.last_telemetry = None
    monkeypatch.setattr(llm_client, "llm", client)

    result = llm_client.generate_structured_response(
        "Pick claim",
        DecisionPlan,
        db=db_session,
        session_id=session_id,
    )

    assert result.selected_claim_ids == ["C1"]
    assert gemini_calls == ["gemini-3.8-flash", "gemini-3.1-flash-lite"]
    assert len(groq_calls) == 1
    assert groq_calls[0]["model"] == "openai/gpt-oss-120b"
    assert groq_calls[0]["response_format"]["type"] == "json_schema"
    assert client.last_telemetry["provider"] == "groq"
    assert client.last_telemetry["model"] == "openai/gpt-oss-120b"
    assert client.last_telemetry["fallback_occurred"] is True
    assert client.last_telemetry["total_tokens"] == 53

    rows = db_session.scalars(
        select(UsageQuotaRecord).where(UsageQuotaRecord.session_id == session_id)
    ).all()
    gemini_rows = [r for r in rows if r.provider == "gemini"]
    groq_req_rows = [r for r in rows if r.provider == "groq" and r.resource_category == "request"]
    groq_tok_rows = [r for r in rows if r.provider == "groq" and r.resource_category == "token"]
    assert len(gemini_rows) == 1 and gemini_rows[0].status == "failed"
    assert len(groq_req_rows) == 1 and groq_req_rows[0].status == "completed" and groq_req_rows[0].actual_amount == 1
    assert len(groq_tok_rows) == 1 and groq_tok_rows[0].status == "completed" and groq_tok_rows[0].actual_amount == 53


def test_non_retryable_client_error_does_not_switch_providers(monkeypatch):
    groq_called = []

    class FakeGeminiModels:
        def generate_content(self, **kwargs):
            err = ValueError("invalid argument")
            err.code = 400
            raise err

    class FakeGeminiClient:
        def __init__(self, api_key=None, http_options=None):
            self.models = FakeGeminiModels()

        def close(self):
            pass

    monkeypatch.setattr(llm_client.genai, "Client", FakeGeminiClient)
    client = LLMClient.__new__(LLMClient)
    client.api_key = "test-gemini"
    client.client = FakeGeminiClient()
    client.model = "gemini-3.8-flash"
    client.fallback_models = ["gemini-3.1-flash-lite"]
    client.groq_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: groq_called.append(kw)))
    )
    client.groq_model = "openai/gpt-oss-120b"
    client.groq_fallback_models = []
    client.groq_max_retries = 0
    client.max_retries = 1
    client.retry_delay = 0
    client._model_cooldowns = {}
    client._circuit_failures = {}
    client._circuit_threshold = 3

    with pytest.raises(ValueError, match="invalid argument"):
        client.generate_response("bad input")

    assert groq_called == []


def test_circuit_breaker_opens_after_repeated_failures():
    client = LLMClient.__new__(LLMClient)
    client._model_cooldowns = {}
    client._circuit_failures = {}
    client._circuit_threshold = 3

    client._record_circuit_failure("gemini", "gemini-3.8-flash")
    client._record_circuit_failure("gemini", "gemini-3.8-flash")
    assert "gemini:gemini-3.8-flash" not in client._model_cooldowns

    client._record_circuit_failure("gemini", "gemini-3.8-flash")
    assert "gemini:gemini-3.8-flash" in client._model_cooldowns

    client._reset_circuit_failure("gemini", "gemini-3.8-flash")
    assert "gemini:gemini-3.8-flash" not in client._circuit_failures
