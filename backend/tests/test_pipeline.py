import pytest
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from google.genai.errors import ServerError

from agents import analysis_agent, critic_agent, research_agent
from orchestrator.orchestrator import Orchestrator
from services.chat_service import ChatService
from tools.llm_client import GeminiQuotaError, LLMClient, StructuredResponseError
from tools import llm_client, web_search
from memory.retrieval_engine import RetrievalEngine
from utils.config import settings
from utils.request_budget import request_budget, RequestDeadlineExceeded
from agents.fact_checker_agent import FactCheckerAgent
from agents.decision_agent import DecisionAgent
from schemas.evidence_schema import (
    FactCheckFinding,
    FactCheckReport,
    DecisionPlan,
    ResearchClaim,
    ResearchReport,
    SourceEvidence,
)


def test_research_marks_tavily_outage_as_partial(monkeypatch):
    monkeypatch.setattr(research_agent, "search_web", lambda query: (_ for _ in ()).throw(TimeoutError()))
    monkeypatch.setattr(research_agent, "generate_structured_response", lambda prompt, schema: ResearchReport(summary="No external sources were available."))

    result = research_agent.ResearchAgent().run("test question")

    assert result["status"] == "partial"
    assert result["sources"] == []
    assert "TimeoutError" in result["metadata"]["research_warning"]


def test_research_propagates_request_deadline_from_tavily(monkeypatch):
    monkeypatch.setattr(
        research_agent,
        "search_web",
        lambda query: (_ for _ in ()).throw(RequestDeadlineExceeded("deadline")),
    )
    monkeypatch.setattr(
        research_agent,
        "generate_structured_response",
        lambda *args: pytest.fail("Gemini must not run after the request deadline"),
    )

    with pytest.raises(RequestDeadlineExceeded):
        research_agent.ResearchAgent().run("question")


def test_empty_tavily_results_do_not_crash_research(monkeypatch):
    monkeypatch.setattr(research_agent, "search_web", lambda query: [])
    monkeypatch.setattr(
        research_agent,
        "generate_structured_response",
        lambda prompt, schema: ResearchReport(summary="No sources found.", claims=[]),
    )

    result = research_agent.ResearchAgent().run("question")

    assert result["sources"] == []
    assert result["metadata"]["claims"] == []


def test_normalized_sources_deduplicate_urls_and_keep_ids_contiguous():
    results = [
        {"title": "First", "url": "https://example.test/article/", "content": "First snippet", "score": 0.9},
        {"title": "Duplicate", "url": "https://example.test/article", "content": "Duplicate snippet", "score": 0.8},
        {"title": "Second", "url": "https://other.test/article", "content": "Second snippet"},
    ]

    sources = research_agent.normalize_sources(results)

    assert [source.source_id for source in sources] == ["S01", "S02"]
    assert [source.position for source in sources] == [1, 2]
    assert str(sources[0].url) == "https://example.test/article/"


def test_normalized_sources_skips_malformed_records_and_nonfinite_scores():
    sources = research_agent.normalize_sources([
        None,
        {"title": "Usable", "url": "https://usable.test", "content": "Text", "score": float("nan")},
        {"title": "Unsafe URL", "url": "javascript:alert(1)", "content": "Text", "score": True},
    ])

    assert len(sources) == 2
    assert sources[0].relevance_score is None
    assert sources[1].url is None
    assert sources[1].relevance_score is None


def test_missing_provider_configuration_fails_with_clear_messages(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY is required"):
        LLMClient()
    with pytest.raises(ValueError, match="TAVILY_API_KEY is required"):
        web_search.WebSearchClient()._get_client()


def test_gemini_retry_count_has_a_hard_cap(monkeypatch):
    class FakeClient:
        def __init__(self, api_key, http_options):
            self.models = object()

    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    monkeypatch.setattr(llm_client.settings, "GEMINI_MAX_RETRIES", 100)
    monkeypatch.setattr(llm_client.genai, "Client", FakeClient)

    client = LLMClient()

    assert client.max_retries == 1


def test_malformed_gemini_structured_output_is_classified(monkeypatch):
    monkeypatch.setattr(llm_client, "generate_response", lambda *args, **kwargs: "not-json")

    with pytest.raises(StructuredResponseError, match="did not match DecisionPlan"):
        llm_client.generate_structured_response("prompt", DecisionPlan)


def test_realistic_tavily_response_reaches_structured_research_model(monkeypatch):
    tavily_payload = {
        "query": "What is the difference between TCP and UDP?",
        "results": [{
            "title": "Transport protocols",
            "url": "https://example.test/networking",
            "content": "TCP is connection-oriented; UDP is connectionless.",
            "score": 0.92,
            "raw_content": None,
        }],
        "response_time": 0.4,
    }

    class FakeTavilyClient:
        def search(self, **kwargs):
            return tavily_payload

    class FakeGemini:
        client = object()
        api_key = "test-only"

        def generate_response(self, prompt, **kwargs):
            assert kwargs["response_schema"] is ResearchReport
            assert '"source_id": "S01"' in prompt
            return '{"summary":"TCP is connection-oriented; UDP is connectionless.","claims":[{"claim_id":"C1","claim":"TCP is connection-oriented.","source_ids":["S01"]}]}'

    client = web_search.WebSearchClient()
    client.client = FakeTavilyClient()
    monkeypatch.setattr(research_agent, "search_web", lambda query: client.search(query))
    monkeypatch.setattr(llm_client, "llm", FakeGemini())

    result = research_agent.ResearchAgent().run("What is the difference between TCP and UDP?")

    assert result["status"] == "success"
    assert result["sources"][0].source_id == "S01"
    assert result["sources"][0].relevance_score == 0.92
    assert result["metadata"]["claims"] == [{
        "claim_id": "C1", "claim": "TCP is connection-oriented.", "source_ids": ["S01"]
    }]


def test_gemini_provider_exception_message_is_not_logged(monkeypatch):
    logged = []
    monkeypatch.setattr(llm_client.logger, "error", lambda *args: logged.append(args))

    class Models:
        def generate_content(self, **kwargs):
            raise RuntimeError("provider-secret-marker")

    client = LLMClient.__new__(LLMClient)
    client.client = type("Client", (), {"models": Models()})()
    client.max_retries = 0

    with pytest.raises(RuntimeError):
        client.generate_response("prompt")

    assert logged
    assert "provider-secret-marker" not in repr(logged)
    assert "RuntimeError" in repr(logged)


def test_gemini_server_error_503_retries_once_then_reraises_safely(monkeypatch):
    provider_marker = "provider-detail-secret-marker"
    provider_error = ServerError(503, {
        "error": {"code": 503, "message": provider_marker, "status": "UNAVAILABLE"}
    })
    calls = []
    logged = []
    monkeypatch.setattr(llm_client.time, "sleep", lambda delay: None)
    monkeypatch.setattr(llm_client.logger, "error", lambda *args: logged.append(args))
    monkeypatch.setattr(llm_client.logger, "warning", lambda *args: logged.append(args))

    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            raise provider_error

    client = LLMClient.__new__(LLMClient)
    client.client = type("Client", (), {"models": Models()})()
    client.max_retries = 1
    client.retry_delay = 1

    with pytest.raises(ServerError) as raised:
        client.generate_response("prompt")

    assert raised.value is provider_error
    assert len(calls) == 2
    assert client._is_retryable_error(provider_error)
    assert provider_marker not in repr(logged)
    assert "ServerError" in repr(logged)


@pytest.mark.parametrize(
    "provider_error",
    [TimeoutError("provider timeout"), RuntimeError("503 service unavailable")],
)
def test_gemini_transient_provider_errors_retry_once(monkeypatch, provider_error):
    calls = []

    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise provider_error
            return type("Response", (), {"text": "ok"})()

    class FakeClient:
        def __init__(self, api_key, http_options):
            self.models = Models()

    monkeypatch.setattr(llm_client.genai, "Client", FakeClient)
    client = LLMClient.__new__(LLMClient)
    client.api_key = "test-only"
    client.client = FakeClient("test-only", None)
    client.max_retries = 1
    client.retry_delay = 0

    assert client.generate_response("prompt") == "ok"
    assert len(calls) == 2


def test_tavily_query_and_provider_error_are_not_logged(monkeypatch):
    logged = []
    monkeypatch.setattr(web_search.logger, "info", lambda *args: logged.append(args))
    monkeypatch.setattr(web_search.logger, "error", lambda *args: logged.append(args))

    class FakeTavilyClient:
        def __init__(self, api_key):
            pass

        def search(self, **kwargs):
            raise RuntimeError("provider-secret-marker")

    monkeypatch.setenv("TAVILY_API_KEY", "test-only")
    monkeypatch.setattr(web_search, "TavilyClient", FakeTavilyClient)
    client = web_search.WebSearchClient()

    with pytest.raises(RuntimeError):
        client.search("sensitive query marker")

    assert "provider-secret-marker" not in repr(logged)
    assert "sensitive query marker" not in repr(logged)


def test_tavily_unavailable_is_a_partial_research_result(monkeypatch):
    monkeypatch.setattr(
        research_agent,
        "search_web",
        lambda query: (_ for _ in ()).throw(RuntimeError("503 provider unavailable")),
    )
    monkeypatch.setattr(
        research_agent,
        "generate_structured_response",
        lambda prompt, schema: ResearchReport(summary="No external sources available."),
    )

    result = research_agent.ResearchAgent().run("question")

    assert result["status"] == "partial"
    assert result["sources"] == []
    assert result["metadata"]["research_warning"] == "Web search unavailable: RuntimeError."


def test_research_preserves_normalized_evidence_and_filters_unknown_ids(monkeypatch):
    monkeypatch.setattr(research_agent, "search_web", lambda query: [{
        "title": "Evidence source",
        "url": "https://example.test/path",
        "content": "A claim supported by this source.",
        "score": 0.91,
    }])
    monkeypatch.setattr(research_agent, "generate_structured_response", lambda prompt, schema: ResearchReport(
        summary="One supported source.",
        claims=[
            ResearchClaim(claim_id="R1", claim="Supported statement", source_ids=["S01"]),
            ResearchClaim(claim_id="R2", claim="Uncited statement", source_ids=["S99"]),
        ],
    ))

    result = research_agent.ResearchAgent().run("question")

    assert result["sources"][0].source_id == "S01"
    assert result["sources"][0].position == 1
    assert result["sources"][0].relevance_score == 0.91
    assert result["metadata"]["claims"] == [{
        "claim_id": "R1", "claim": "Supported statement", "source_ids": ["S01"]
    }]


def test_fact_checker_downgrades_support_without_real_source_ids(monkeypatch):
    evidence = SourceEvidence(
        source_id="S01", title="Evidence", url="https://example.test",
        snippet="Source text", position=1,
    )
    findings = FactCheckReport(findings=[
        FactCheckFinding(claim_id="C1", claim="Evidence-backed", verdict="supported", source_ids=["S01"], rationale="Direct support."),
        FactCheckFinding(claim_id="C2", claim="No evidence", verdict="supported", source_ids=["S99"], rationale="No source supplied."),
    ])
    monkeypatch.setattr("agents.fact_checker_agent.generate_structured_response", lambda prompt, schema: findings)

    result = FactCheckerAgent().run(
        "query",
        {"output": "summary", "sources": [evidence], "metadata": {"claims": []}},
        {"output": "analysis"},
        {"output": "critique"},
        {"output": "defense"},
    )

    assert result["findings"][0].verdict == "supported"
    assert result["findings"][1].verdict == "unsupported"
    assert result["findings"][1].source_ids == []


def test_fact_checker_empty_evidence_is_partial_and_does_not_search(monkeypatch):
    monkeypatch.setattr(
        "agents.fact_checker_agent.generate_structured_response",
        lambda prompt, schema: FactCheckReport(findings=[]),
    )
    monkeypatch.setattr(
        "agents.fact_checker_agent.search_web",
        lambda *args, **kwargs: pytest.fail("No conflict means no targeted search"),
    )

    result = FactCheckerAgent().run(
        "query",
        {"output": "No sources", "sources": [], "metadata": {"claims": []}},
        {"output": "analysis"},
        {"output": "critique"},
        {"output": "defense"},
    )

    assert result["status"] == "partial"
    assert result["findings"] == []
    assert "No checkable" in result["output"]


def test_fact_checker_does_not_target_search_non_conflicting_findings(monkeypatch):
    evidence = SourceEvidence(source_id="S01", title="Evidence", snippet="A", position=1)
    monkeypatch.setattr(
        "agents.fact_checker_agent.generate_structured_response",
        lambda prompt, schema: FactCheckReport(findings=[FactCheckFinding(
            claim_id="C1", claim="Supported", verdict="supported",
            source_ids=["S01"], rationale="Direct evidence.",
        )]),
    )
    monkeypatch.setattr(
        "agents.fact_checker_agent.search_web",
        lambda *args, **kwargs: pytest.fail("Targeted search is reserved for conflicts"),
    )

    result = FactCheckerAgent().run(
        "query",
        {"output": "summary", "sources": [evidence], "metadata": {"claims": []}},
        {"output": "analysis"},
        {"output": "critique"},
        {"output": "defense"},
    )

    assert result["findings"][0].verdict == "supported"


def test_fact_checker_targets_only_a_disputed_claim(monkeypatch):
    first_report = FactCheckReport(findings=[FactCheckFinding(
        claim_id="C1", claim="Disputed claim", verdict="conflicting",
        source_ids=["S01", "S02"], rationale="The sources disagree.",
    )])
    second_report = FactCheckReport(findings=[FactCheckFinding(
        claim_id="C1", claim="Disputed claim", verdict="supported",
        source_ids=["T03"], rationale="Targeted evidence resolves it.",
    )])
    responses = iter([first_report, second_report])
    searches = []
    monkeypatch.setattr(
        "agents.fact_checker_agent.generate_structured_response",
        lambda prompt, schema: next(responses),
    )
    monkeypatch.setattr(
        "agents.fact_checker_agent.search_web",
        lambda query, max_results, search_depth: searches.append((query, max_results, search_depth)) or [{
            "title": "Targeted source", "url": "https://target.test", "content": "Clarifying text."
        }],
    )
    sources = [
        SourceEvidence(source_id="S01", title="Source one", snippet="A", position=1),
        SourceEvidence(source_id="S02", title="Source two", snippet="B", position=2),
    ]

    result = FactCheckerAgent().run(
        "query",
        {"output": "summary", "sources": sources, "metadata": {"claims": []}},
        {"output": "analysis"},
        {"output": "critique"},
        {"output": "defense"},
    )

    assert len(searches) == 1
    assert searches[0][1:] == (2, "basic")
    assert result["findings"][0].verdict == "supported"
    assert result["findings"][0].source_ids == ["T03"]
    assert result["sources"][-1].source_id == "T03"


def test_targeted_source_id_survives_fact_check_and_decision(monkeypatch):
    first = FactCheckReport(findings=[FactCheckFinding(
        claim_id="C1", claim="Disputed fact", verdict="conflicting",
        source_ids=["S01", "S02"], rationale="Evidence conflicts.",
    )])
    verified = FactCheckReport(findings=[FactCheckFinding(
        claim_id="C1", claim="Disputed fact", verdict="supported",
        source_ids=["T03"], rationale="Targeted source resolves conflict.",
    )])
    reports = iter([first, verified])
    monkeypatch.setattr(
        "agents.fact_checker_agent.generate_structured_response",
        lambda prompt, schema: next(reports),
    )
    monkeypatch.setattr(
        "agents.fact_checker_agent.search_web",
        lambda *args, **kwargs: [{
            "title": "Targeted evidence", "url": "https://target.test",
            "content": "Direct evidence.",
        }],
    )
    research = {
        "output": "Summary",
        "sources": [
            SourceEvidence(source_id="S01", title="One", snippet="A", position=1),
            SourceEvidence(source_id="S02", title="Two", snippet="B", position=2),
        ],
        "metadata": {"claims": []},
    }
    fact_check = FactCheckerAgent().run(
        "query", research, {"output": "analysis"}, {"output": "critique"}, {"output": "defense"}
    )
    monkeypatch.setattr(
        "agents.decision_agent.generate_structured_response",
        lambda prompt, schema: schema(selected_claim_ids=["C1"]),
    )

    decision = DecisionAgent().run(
        "query", research, {"output": "analysis"}, {"output": "critique"},
        {"output": "defense"}, fact_check,
    )

    assert fact_check["findings"][0].source_ids == ["T03"]
    assert decision["claims"][0]["source_ids"] == ["T03"]
    assert decision["claims"][0]["sources"][0]["url"] == "https://target.test/"


def test_decision_only_selects_supported_claims_with_sources(monkeypatch):
    evidence = SourceEvidence(
        source_id="S01", title="Evidence", url="https://example.test",
        snippet="Supports claim", position=1,
    )
    monkeypatch.setattr("agents.decision_agent.generate_structured_response", lambda prompt, schema: schema(selected_claim_ids=["C1", "C2", "C3"]))
    agent = DecisionAgent()
    result = agent.run(
        "query",
        {"sources": [evidence]},
        {"output": "analysis"},
        {"output": "critique"},
        {"output": "defense"},
        {"findings": [
            FactCheckFinding(claim_id="C1", claim="Supported", verdict="supported", source_ids=["S01"], rationale="Evidence."),
            FactCheckFinding(claim_id="C2", claim="Unsupported", verdict="unsupported", source_ids=[], rationale="None."),
            FactCheckFinding(claim_id="C3", claim="Forged reference", verdict="supported", source_ids=["S99"], rationale="Invalid source."),
        ]},
    )

    assert result["final_answer"] == "Supported"
    assert result["claims"][0]["sources"][0]["source_id"] == "S01"
    assert result["confidence"] is None


def test_gemini_quota_error_is_not_retried_or_hidden():
    calls = []

    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            raise RuntimeError("quota exceeded for metric generate_content_free_tier_requests")

    client = LLMClient.__new__(LLMClient)
    client.client = type("Client", (), {"models": Models()})()
    client.max_retries = 3

    with pytest.raises(GeminiQuotaError):
        client.generate_response("prompt")
    assert len(calls) == 1


def test_gemini_timeout_is_clipped_to_remaining_request_budget(monkeypatch):
    constructed = []

    class FakeClient:
        def __init__(self, api_key, http_options):
            constructed.append(http_options.timeout)
            self.models = type("Models", (), {
                "generate_content": lambda self, **kwargs: type("Response", (), {"text": "ok"})()
            })()

        def close(self):
            pass

    monkeypatch.setattr(llm_client.genai, "Client", FakeClient)
    client = LLMClient.__new__(LLMClient)
    client.api_key = "test-key"
    client.client = None
    client.max_retries = 0

    with request_budget(3):
        assert client.generate_response("prompt") == "ok"

    assert len(constructed) == 1
    assert 1000 <= constructed[0] <= min(settings.GEMINI_TIMEOUT_MS, 3000)


def test_expired_request_budget_stops_before_model_call():
    client = LLMClient.__new__(LLMClient)
    client.client = type("Client", (), {"models": type("Models", (), {"generate_content": lambda self, **kwargs: pytest.fail("Provider should not be called")})()})()
    client.max_retries = 0

    with request_budget(-1), pytest.raises(RequestDeadlineExceeded):
        client.generate_response("prompt")


def test_orchestrator_passes_prior_analysis_to_defense():
    observed = {}

    class Research:
        def run(self, query):
            return {"agent": "Research Agent", "output": "research", "confidence": None}

    class Analysis:
        def run(self, query, research, memories=None):
            observed["analysis_memory"] = memories
            return {"agent": "Analysis Agent", "output": "original analysis", "confidence": None}

        def defend(self, query, analysis, critic):
            assert analysis["output"] == "original analysis"
            return {"agent": "Analysis Agent Defense", "output": "defense", "confidence": None}

    class Critic:
        def run(self, query, analysis, research=None):
            observed["critic_research"] = research
            return {"agent": "Critic Agent", "output": "critique", "confidence": None}

    class FactChecker:
        def run(self, query, research, analysis, critic, defense):
            return {"agent": "Fact Checker Agent", "output": "check", "confidence": 0.8}

    class Decision:
        def run(self, *args):
            return {"agent": "Decision Agent", "final_answer": "final"}

    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.research_agent = Research()
    orchestrator.analysis_agent = Analysis()
    orchestrator.critic_agent = Critic()
    orchestrator.fact_checker_agent = FactChecker()
    orchestrator.decision_agent = Decision()

    memories = [{"text": "session-only context"}]
    result = orchestrator.run("query", memories=memories)

    assert result["analysis_defense"]["output"] == "defense"
    assert result["decision"]["final_answer"] == "final"
    assert observed["analysis_memory"] is memories
    assert observed["critic_research"]["output"] == "research"


def test_analysis_and_critic_prompts_receive_bounded_context(monkeypatch):
    prompts = []
    monkeypatch.setattr(analysis_agent, "generate_response", lambda prompt: prompts.append(prompt) or "analysis")
    monkeypatch.setattr(critic_agent, "generate_response", lambda prompt: prompts.append(prompt) or "critique")
    evidence = SourceEvidence(
        source_id="S01", title="Evidence", snippet="Relevant evidence", position=1,
    )
    research = {
        "output": "Research summary",
        "sources": [evidence],
        "metadata": {"claims": [{"claim_id": "R1", "claim": "Claim", "source_ids": ["S01"]}]},
    }
    memories = [{"text": "Allowed previous context"}, {"text": "x" * 3000}]

    analysis_agent.AnalysisAgent().run("original query", research, memories)
    critic_agent.CriticAgent().run("original query", {"output": "analysis"}, research)

    assert '"original query"' in prompts[0]
    assert "Allowed previous context" in prompts[0]
    assert "x" * 1801 not in prompts[0]
    assert '"S01"' in prompts[1]
    assert "Relevant evidence" in prompts[1]


def test_memory_search_counts_only_the_current_session():
    class Collection:
        def __init__(self):
            self.query_args = None

        def get(self, **kwargs):
            assert kwargs["where"] == {"session_id": "session-a"}
            return {"ids": ["one", "two"]}

        def count(self):
            return 4

        def delete(self, **kwargs):
            return None

        def query(self, **kwargs):
            self.query_args = kwargs
            return {
                "ids": [["one"]],
                "documents": [["session memory"]],
                "metadatas": [[{"session_id": "session-a"}]],
                "distances": [[0.2]],
            }

    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.collection = Collection()
    engine.relevance_threshold = 0.75
    engine._create_embedding = lambda text: [0.0, 1.0]

    results = engine.search("question", session_id="session-a", top_k=5)

    assert len(results) == 1
    assert engine.collection.query_args["n_results"] == 4
    assert engine.collection.query_args["where"] == {"session_id": "session-a"}


def test_chat_service_persists_sql_and_indexes_memory_in_the_same_session(db_session):
    session_id = "22222222-2222-4222-8222-222222222222"
    saved_memories = []

    class Memory:
        def retrieve_memories(self, query, session_id, top_k):
            assert session_id == "22222222-2222-4222-8222-222222222222"
            return []

        def save_memory(self, query, response, session_id, conversation_id, source="conversation", timestamp=None):
            assert session_id == "22222222-2222-4222-8222-222222222222"
            assert conversation_id > 0
            saved_memories.append((query, response, conversation_id))

    class Pipeline:
        def run(self, query, memories):
            assert memories == []
            return {
                "query": query,
                "research": {"agent": "Research Agent", "output": "research"},
                "analysis": {"agent": "Analysis Agent", "output": "analysis"},
                "critic": {"agent": "Critic Agent", "output": "critic"},
                "analysis_defense": {"agent": "Analysis Agent Defense", "output": "defense"},
                "fact_check": {"agent": "Fact Checker Agent", "output": "checked"},
                "decision": {
                    "final_answer": "Saved answer",
                    "confidence": 0.7,
                    "consensus_score": 0.7,
                    "execution_time": 0.1,
                    "agent_confidences": {},
                },
                "pipeline_execution_time": 1.0,
            }

    service = ChatService()
    service.memory_manager = Memory()
    service.orchestrator = Pipeline()
    response = service.process_query("Persist this", session_id, db_session)

    assert response["conversation_id"] > 0
    assert response["memory_status"] == "synced"
    assert saved_memories == [("Persist this", "Saved answer", response["conversation_id"])]
    from database.crud import list_conversations
    conversation = list_conversations(db_session, session_id)[0]
    assert conversation.final_answer == "Saved answer"
    assert conversation.pipeline_execution_time == 1.0
    assert conversation.chroma_sync_status == "synced"
    assert conversation.chroma_sync_attempts == 1
    from database.models import AgentRun
    assert db_session.query(AgentRun).filter_by(
        conversation_id=conversation.id,
        agent_name="Research Agent",
        status="success",
    ).count() == 1


def test_chroma_failure_is_persisted_and_can_be_retried(db_session):
    session_id = "66666666-6666-4666-8666-666666666666"

    class Memory:
        fail = True

        def retrieve_memories(self, query, session_id, top_k):
            return []

        def save_memory(self, query, response, session_id, conversation_id, source="conversation", timestamp=None):
            if self.fail:
                raise RuntimeError("Chroma unavailable")

    class Pipeline:
        def run(self, query, memories):
            empty_stage = {"output": "stage", "status": "success", "confidence": None, "execution_time": 0.1}
            return {
                "query": query,
                "status": "success",
                "research": {**empty_stage, "agent": "Research Agent", "sources": []},
                "analysis": {**empty_stage, "agent": "Analysis Agent"},
                "critic": {**empty_stage, "agent": "Critic Agent"},
                "analysis_defense": {**empty_stage, "agent": "Analysis Agent Defense"},
                "fact_check": {**empty_stage, "agent": "Fact Checker Agent"},
                "decision": {
                    "agent": "Decision Agent", "status": "success",
                    "final_answer": "Persisted answer", "confidence": None,
                    "consensus_score": None, "execution_time": 0.2,
                    "claims": [], "supported_claim_count": 0,
                    "unsupported_claim_count": 0, "conflicting_claim_count": 0,
                    "uncertain_claim_count": 0,
                },
                "pipeline_execution_time": 1.3,
            }

    memory = Memory()
    service = ChatService()
    service.memory_manager = memory
    service.orchestrator = Pipeline()
    response = service.process_query("Retry indexing", session_id, db_session)

    from database.crud import list_chroma_sync_failures, list_conversations
    conversation = list_conversations(db_session, session_id)[0]
    assert response["status"] == "success"
    assert response["memory_status"] == "failed"
    assert conversation.chroma_sync_status == "failed"
    assert conversation.chroma_sync_attempts == 1
    assert list_chroma_sync_failures(db_session, session_id)[0].id == conversation.id
    assert conversation.pipeline_execution_time == 1.3
    assert db_session.query(type(conversation.agent_runs[0])).filter_by(status="success").count() == 6

    failed_retry = service.retry_memory_sync(db_session, session_id)
    assert failed_retry == [{"conversation_id": conversation.id, "status": "failed"}]
    assert conversation.chroma_sync_status == "failed"
    assert conversation.chroma_sync_attempts == 2

    memory.fail = False
    outcomes = service.retry_memory_sync(db_session, session_id)

    assert outcomes == [{"conversation_id": conversation.id, "status": "synced"}]
    assert conversation.chroma_sync_status == "synced"
    assert conversation.chroma_sync_attempts == 3


def test_chroma_failure_details_are_redacted_before_persistence_and_logging(db_session, monkeypatch):
    from database.crud import list_conversations
    from services import chat_service as chat_service_module

    error_marker = "private-storage-path-marker"
    logged = []
    monkeypatch.setattr(chat_service_module.logger, "exception", lambda *args: logged.append(args))
    monkeypatch.setattr(chat_service_module.logger, "error", lambda *args: logged.append(args))

    class Memory:
        def retrieve_memories(self, **kwargs):
            return []

        def save_memory(self, **kwargs):
            raise RuntimeError(error_marker)

    class Pipeline:
        def run(self, query, memories):
            return {
                "status": "success",
                "research": {"agent": "Research Agent", "status": "success", "output": "evidence"},
                "decision": {
                    "agent": "Decision Agent", "status": "success",
                    "final_answer": "answer", "execution_time": 0.1,
                },
                "pipeline_execution_time": 0.2,
            }

    service = ChatService()
    service.memory_manager = Memory()
    service.orchestrator = Pipeline()
    result = service.process_query(
        "query", "eeeeeeee-5555-4555-8555-eeeeeeeeeeee", db_session
    )
    conversation = list_conversations(db_session, "eeeeeeee-5555-4555-8555-eeeeeeeeeeee")[0]

    assert result["status"] == "success"
    assert result["memory_status"] == "failed"
    assert conversation.chroma_sync_error == "RuntimeError"
    assert error_marker not in repr(logged)


@pytest.mark.parametrize("failure_point", ["commit", "agent_run_flush"])
def test_sql_persistence_failure_rolls_back_and_skips_chroma(db_session, failure_point):
    from sqlalchemy import event, text
    from database.models import AgentRun, Conversation

    class Memory:
        save_calls = 0

        def retrieve_memories(self, **kwargs):
            return []

        def save_memory(self, **kwargs):
            self.save_calls += 1

    class Pipeline:
        def run(self, query, memories):
            stage = {"agent": "Research Agent", "status": "success", "output": "evidence"}
            return {
                "query": query,
                "status": "success",
                "research": stage,
                "decision": {
                    "agent": "Decision Agent", "status": "success",
                    "final_answer": "Answer", "execution_time": 0.1,
                },
                "pipeline_execution_time": 0.2,
            }

    def fail_before_commit(session):
        raise RuntimeError("injected SQL commit failure")

    def fail_agent_run_flush(session, flush_context, instances):
        if any(isinstance(item, AgentRun) for item in session.new):
            raise RuntimeError("injected AgentRun persistence failure")

    event_name = "before_commit" if failure_point == "commit" else "before_flush"
    listener = fail_before_commit if failure_point == "commit" else fail_agent_run_flush
    event.listen(db_session, event_name, listener)
    memory = Memory()
    service = ChatService()
    service.memory_manager = memory
    service.orchestrator = Pipeline()

    try:
        with pytest.raises(RuntimeError):
            service.process_query(
                "Do not index SQL failure",
                "99999999-9999-4999-8999-999999999999",
                db_session,
            )
    finally:
        event.remove(db_session, event_name, listener)

    assert memory.save_calls == 0
    assert db_session.query(Conversation).count() == 0
    assert db_session.query(AgentRun).count() == 0
    assert db_session.execute(text("SELECT 1")).scalar_one() == 1


def test_two_independent_conversations_persist_concurrently(tmp_path):
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker
    from database.models import Conversation
    from database.postgres import Base

    database_url = f"sqlite:///{(tmp_path / 'parallel-sessions.db').as_posix()}"
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    saved_memories = []
    memory_lock = Lock()

    class Memory:
        def retrieve_memories(self, **kwargs):
            return []

        def save_memory(self, query, response, session_id, conversation_id, source="conversation", timestamp=None):
            with memory_lock:
                saved_memories.append((session_id, conversation_id))

    class Pipeline:
        def run(self, query, memories):
            return {
                "status": "success",
                "research": {"agent": "Research Agent", "status": "success", "output": "evidence"},
                "decision": {
                    "agent": "Decision Agent", "status": "success",
                    "final_answer": f"answer for {query}", "execution_time": 0.1,
                },
                "pipeline_execution_time": 0.2,
            }

    service = ChatService()
    service.memory_manager = Memory()
    service.orchestrator = Pipeline()

    def process(index):
        session = session_factory()
        try:
            return service.process_query(
                f"query-{index}",
                f"{index:08d}-0000-4000-8000-{index:012d}",
                session,
            )
        finally:
            session.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(process, (1, 2)))

    verification = session_factory()
    try:
        conversations = list(verification.scalars(select(Conversation)))
    finally:
        verification.close()
        engine.dispose()

    restarted_engine = create_engine(database_url)
    restarted_session = sessionmaker(bind=restarted_engine)()
    try:
        persisted = list(restarted_session.scalars(select(Conversation)))
    finally:
        restarted_session.close()
        restarted_engine.dispose()

    assert len(conversations) == 2
    assert len(persisted) == 2
    assert len({result["conversation_id"] for result in results}) == 2
    assert len(saved_memories) == 2
    assert {result["memory_status"] for result in results} == {"synced"}


def test_memory_retrieval_failure_is_nonfatal_and_does_not_skip_successful_write(db_session):
    session_id = "cccccccc-3333-4333-8333-333333333333"

    class Memory:
        saved = 0

        def retrieve_memories(self, **kwargs):
            raise RuntimeError("embedding unavailable")

        def save_memory(self, **kwargs):
            self.saved += 1

    class Pipeline:
        def run(self, query, memories):
            assert memories == []
            return {
                "status": "success",
                "research": {"agent": "Research Agent", "status": "success", "output": "evidence"},
                "decision": {
                    "agent": "Decision Agent", "status": "success",
                    "final_answer": "answer", "execution_time": 0.1,
                },
                "pipeline_execution_time": 0.2,
            }

    memory = Memory()
    service = ChatService()
    service.memory_manager = memory
    service.orchestrator = Pipeline()

    result = service.process_query("query", session_id, db_session)

    assert memory.saved == 1
    assert result["memory_status"] == "synced"
    assert result["memory_warning"] == "Historical memory was unavailable for this request."


def test_retry_never_indexes_a_non_success_pipeline_left_pending(db_session):
    from database.crud import save_complete_conversation, set_chroma_sync_status

    session_id = "aaaaaaaa-1111-4111-8111-111111111111"
    conversation = save_complete_conversation(
        db_session,
        session_id,
        "partial run",
        {
            "status": "partial",
            "research": {"agent": "Research Agent", "status": "partial", "output": "limited"},
            "decision": {"agent": "Decision Agent", "status": "partial", "final_answer": "limited answer"},
        },
    )
    set_chroma_sync_status(db_session, conversation.id, session_id, "pending")

    class Memory:
        save_calls = 0

        def save_memory(self, **kwargs):
            self.save_calls += 1

    memory = Memory()
    service = ChatService()
    service.memory_manager = memory

    outcomes = service.retry_memory_sync(db_session, session_id)

    assert outcomes == [{"conversation_id": conversation.id, "status": "excluded"}]
    assert memory.save_calls == 0
    assert conversation.chroma_sync_status == "excluded"


def test_retry_excludes_conversations_past_memory_retention(db_session):
    from datetime import datetime, timedelta, timezone
    from database.crud import save_complete_conversation, set_chroma_sync_status

    session_id = "dddddddd-4444-4444-8444-444444444444"
    conversation = save_complete_conversation(
        db_session,
        session_id,
        "old successful run",
        {
            "status": "success",
            "research": {"agent": "Research Agent", "status": "success", "output": "evidence"},
            "decision": {"agent": "Decision Agent", "status": "success", "final_answer": "old answer"},
        },
    )
    conversation.created_at = datetime.now(timezone.utc) - timedelta(days=settings.MEMORY_RETENTION_DAYS + 1)
    db_session.commit()
    set_chroma_sync_status(db_session, conversation.id, session_id, "failed")

    class Memory:
        save_calls = 0

        def save_memory(self, **kwargs):
            self.save_calls += 1

    memory = Memory()
    service = ChatService()
    service.memory_manager = memory

    outcomes = service.retry_memory_sync(db_session, session_id)

    assert outcomes == [{"conversation_id": conversation.id, "status": "excluded"}]
    assert memory.save_calls == 0
    assert conversation.chroma_sync_status == "excluded"


def test_concurrent_conversation_deletion_cleans_up_new_chroma_memory(db_session):
    from database.crud import delete_conversation, list_conversations

    session_id = "bbbbbbbb-2222-4222-8222-222222222222"

    class Memory:
        memories = set()

        def retrieve_memories(self, **kwargs):
            return []

        def save_memory(self, query, response, session_id, conversation_id, source="conversation", timestamp=None):
            self.memories.add((session_id, conversation_id))
            delete_conversation(db_session, session_id, conversation_id)

        def delete_conversation(self, conversation_id, session_id):
            self.memories.discard((session_id, conversation_id))

    class Pipeline:
        def run(self, query, memories):
            stage = {"agent": "Research Agent", "status": "success", "output": "evidence"}
            return {
                "status": "success",
                "research": stage,
                "decision": {
                    "agent": "Decision Agent", "status": "success",
                    "final_answer": "answer", "execution_time": 0.1,
                },
                "pipeline_execution_time": 0.2,
            }

    memory = Memory()
    service = ChatService()
    service.memory_manager = memory
    service.orchestrator = Pipeline()

    response = service.process_query("race with deletion", session_id, db_session)

    assert response["memory_status"] == "excluded"
    assert response["memory_warning"]
    assert list_conversations(db_session, session_id) == []
    assert memory.memories == set()


def test_orchestrator_stops_after_research_failure():
    calls = []

    class Research:
        def run(self, query):
            calls.append("research")
            raise RuntimeError("provider unavailable")

    class Downstream:
        def run(self, *args):
            pytest.fail("Downstream agent should not execute")

        def defend(self, *args):
            pytest.fail("Defense should not execute")

    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.research_agent = Research()
    orchestrator.analysis_agent = Downstream()
    orchestrator.critic_agent = Downstream()
    orchestrator.fact_checker_agent = Downstream()
    orchestrator.decision_agent = Downstream()

    result = orchestrator.run("query")

    assert result["status"] == "failed"
    assert result["research"]["status"] == "failed"
    assert result["research"]["metadata"]["error_type"] == "RuntimeError"
    assert "analysis" not in result and "decision" not in result
    assert calls == ["research"]


def test_orchestrator_stops_after_analysis_returns_failed():
    calls = []

    class Research:
        def run(self, query):
            calls.append("research")
            return {"agent": "Research Agent", "output": "evidence", "status": "success"}

    class Analysis:
        def run(self, query, research, memories=None):
            calls.append("analysis")
            return {"agent": "Analysis Agent", "output": "incomplete", "status": "failed"}

    class Downstream:
        def run(self, *args):
            pytest.fail("Downstream agent should not execute")

        def defend(self, *args):
            pytest.fail("Defense should not execute")

    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.research_agent = Research()
    orchestrator.analysis_agent = Analysis()
    orchestrator.critic_agent = Downstream()
    orchestrator.fact_checker_agent = Downstream()
    orchestrator.decision_agent = Downstream()

    result = orchestrator.run("query")

    assert result["status"] == "failed"
    assert [result[key]["status"] for key in ("research", "analysis")] == ["success", "failed"]
    assert "critic" not in result and "analysis_defense" not in result and "decision" not in result
    assert calls == ["research", "analysis"]


def test_orchestrator_stops_after_fact_checker_exception():
    calls = []

    class Research:
        def run(self, query):
            calls.append("research")
            return {"agent": "Research Agent", "output": "evidence"}

    class Analysis:
        def run(self, query, research, memories=None):
            calls.append("analysis")
            return {"agent": "Analysis Agent", "output": "analysis"}

        def defend(self, query, analysis, critic):
            calls.append("defense")
            return {"agent": "Analysis Agent Defense", "output": "defense"}

    class Critic:
        def run(self, query, analysis, research=None):
            calls.append("critic")
            return {"agent": "Critic Agent", "output": "critique"}

    class FactChecker:
        def run(self, *args):
            calls.append("fact_check")
            raise RuntimeError("checker unavailable")

    class Decision:
        def run(self, *args):
            pytest.fail("Decision must not run without fact-check results")

    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.research_agent = Research()
    orchestrator.analysis_agent = Analysis()
    orchestrator.critic_agent = Critic()
    orchestrator.fact_checker_agent = FactChecker()
    orchestrator.decision_agent = Decision()

    result = orchestrator.run("query")

    assert result["status"] == "failed"
    assert result["fact_check"]["status"] == "failed"
    assert "decision" not in result
    assert calls == ["research", "analysis", "critic", "defense", "fact_check"]


def test_orchestrator_marks_decision_exception_failed():
    class Stage:
        def run(self, *args):
            return {"agent": "stage", "output": "completed"}

        def defend(self, *args):
            return {"agent": "Analysis Agent Defense", "output": "defense"}

    class Decision:
        def run(self, *args):
            raise RuntimeError("decision unavailable")

    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.research_agent = Stage()
    orchestrator.analysis_agent = Stage()
    orchestrator.critic_agent = Stage()
    orchestrator.fact_checker_agent = Stage()
    orchestrator.decision_agent = Decision()

    result = orchestrator.run("query")

    assert result["status"] == "failed"
    assert result["decision"]["status"] == "failed"
    assert result["decision"]["final_answer"].startswith("The decision stage failed")


def test_orchestrator_preserves_partial_status_without_failing_pipeline():
    class Stage:
        def run(self, *args):
            return {"agent": "stage", "output": "usable", "status": "success"}

        def defend(self, *args):
            return {"agent": "Analysis Agent Defense", "output": "usable", "status": "success"}

    class PartialResearch:
        def run(self, query):
            return {"agent": "Research Agent", "output": "limited evidence", "status": "partial"}

    class Decision:
        def run(self, *args):
            return {"agent": "Decision Agent", "final_answer": "Qualified answer", "status": "success"}

    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.research_agent = PartialResearch()
    orchestrator.analysis_agent = Stage()
    orchestrator.critic_agent = Stage()
    orchestrator.fact_checker_agent = Stage()
    orchestrator.decision_agent = Decision()

    result = orchestrator.run("query")

    assert result["status"] == "partial"
    assert result["research"]["status"] == "partial"
    assert result["decision"]["status"] == "success"


@pytest.mark.parametrize(
    ("pipeline_status", "decision_status", "expected_status"),
    [("failed", "success", "failed"), ("partial", "success", "partial"), ("success", "failed", "failed")],
)
def test_non_success_pipeline_is_persisted_but_never_indexed(
    db_session, pipeline_status, decision_status, expected_status
):
    session_id = "77777777-7777-4777-8777-777777777777"

    class Memory:
        save_calls = 0

        def retrieve_memories(self, query, session_id, top_k):
            return []

        def save_memory(self, **kwargs):
            self.save_calls += 1

    class Pipeline:
        def run(self, query, memories):
            return {
                "query": query,
                "status": pipeline_status,
                "research": {
                    "agent": "Research Agent", "output": "stage output",
                    "status": {"failed": "failed", "partial": "partial", "success": "success"}[pipeline_status],
                },
                "decision": {
                    "agent": "Decision Agent", "status": decision_status,
                    "final_answer": "Diagnostic fallback", "execution_time": 0.1,
                },
                "pipeline_execution_time": 0.2,
            }

    memory = Memory()
    service = ChatService()
    service.memory_manager = memory
    service.orchestrator = Pipeline()
    response = service.process_query("Do not index", session_id, db_session)

    from database.crud import list_conversations
    from database.models import AgentRun

    conversation = list_conversations(db_session, session_id)[0]
    run = db_session.query(AgentRun).filter_by(conversation_id=conversation.id).first()
    assert memory.save_calls == 0
    assert response["memory_status"] == "excluded"
    assert conversation.chroma_sync_status == "excluded"
    assert conversation.final_answer == "Diagnostic fallback"
    assert run.status == {"failed": "failed", "partial": "partial", "success": "success"}[pipeline_status]
    assert run.metadata_json["pipeline_status"] == expected_status


@pytest.mark.parametrize("error", [RequestDeadlineExceeded("deadline"), GeminiQuotaError("quota")])
def test_chat_service_propagates_deadline_and_quota_from_memory_retrieval(db_session, error):
    class Memory:
        def retrieve_memories(self, **kwargs):
            raise error

    service = ChatService()
    service.memory_manager = Memory()

    with pytest.raises(type(error)):
        service.process_query("query", "88888888-8888-4888-8888-888888888888", db_session)

    from database.crud import list_conversations
    assert list_conversations(db_session, "88888888-8888-4888-8888-888888888888") == []


def test_plan_generation_topologically_orders_tasks_without_running_agents(monkeypatch):
    observed = {}

    def generate(prompt, schema, max_output_tokens):
        observed["prompt"] = prompt
        observed["max_output_tokens"] = max_output_tokens
        return schema(
            title="Ordered plan",
            summary="Investigate then synthesize.",
            tasks=[
                {
                    "task_id": "synthesis",
                    "objective": "Synthesize findings.",
                    "search_query": "synthesize findings",
                    "dependencies": ["sources"],
                },
                {
                    "task_id": "sources",
                    "objective": "Find primary sources.",
                    "search_query": "primary sources",
                },
            ],
        )

    monkeypatch.setattr("orchestrator.orchestrator.generate_structured_response", generate)
    orchestrator = Orchestrator.__new__(Orchestrator)
    content, used_fallback = orchestrator.generate_research_plan(
        "A research question",
        {"name": "Climate", "description": "Compare regional data."},
    )

    assert not used_fallback
    assert [task.task_id for task in content.tasks] == ["sources", "synthesis"]
    assert content.tasks[1].dependencies == ["sources"]
    assert "A research question" in observed["prompt"]
    assert "Compare regional data." in observed["prompt"]
    assert observed["max_output_tokens"] == 1400


def test_plan_generation_falls_back_only_for_invalid_structured_output(monkeypatch):
    def invalid_response(*args, **kwargs):
        raise StructuredResponseError("invalid output")

    monkeypatch.setattr(
        "orchestrator.orchestrator.generate_structured_response",
        invalid_response,
    )
    orchestrator = Orchestrator.__new__(Orchestrator)
    content, used_fallback = orchestrator.generate_research_plan("A safe question")

    assert used_fallback
    assert content.title == "Fallback research plan"
    assert len(content.tasks) == 1
    assert content.tasks[0].search_query == "A safe question"
    assert "fallback" in content.summary


def test_save_complete_conversation_serializes_source_evidence_models(db_session):
    from database.crud import save_complete_conversation
    from schemas.evidence_schema import SourceEvidence

    conv = save_complete_conversation(
        db=db_session,
        session_id="11111111-1111-4111-8111-111111111111",
        query="Serialize test",
        pipeline_result={
            "status": "failed",
            "research": {
                "agent": "Research Agent",
                "output": "Summary",
                "status": "success",
                "confidence": None,
                "execution_time": 0.2,
                "sources": [SourceEvidence(source_id="S01", title="Example", url="https://example.test", snippet="Text")],
                "metadata": {},
            },
        },
    )
    db_session.commit()
    assert conv.id is not None
    assert len(conv.agent_runs) == 1
    assert conv.agent_runs[0].sources[0]["source_id"] == "S01"


# =========================================
# Fact Checker Reliability & Correctness Regression Suite
# =========================================


def _sample_fc_inputs(num_claims: int = 2):
    from schemas.evidence_schema import SourceEvidence

    sources = [
        SourceEvidence(
            source_id="S01",
            title="Primary Source",
            url="https://example.test/source-1",
            snippet="Direct evidence supporting the claims.",
            position=1,
        )
    ]
    claims = [
        {"claim_id": f"C{idx}", "claim": f"Factual claim {idx}.", "source_ids": ["S01"]}
        for idx in range(1, num_claims + 1)
    ]
    research = {
        "agent": "Research Agent",
        "output": "Research summary",
        "sources": sources,
        "metadata": {"claims": claims},
    }
    analysis = {"agent": "Analysis Agent", "output": "Analysis output"}
    critic = {"agent": "Critic Agent", "output": "Critic output"}
    defense = {"agent": "Analysis Agent Defense", "output": "Defense output"}
    return research, analysis, critic, defense


def test_fact_checker_success_and_large_claim_batching(monkeypatch):
    from schemas.evidence_schema import FactCheckFinding, FactCheckReport

    research, analysis, critic, defense = _sample_fc_inputs(num_claims=24)
    batch_calls = []

    def mock_structured(prompt, schema):
        assert schema is FactCheckReport
        batch_calls.append(prompt)
        # Extract claim_ids from prompt to return matching findings for each batch
        import re
        ids = re.findall(r'"claim_id":\s*"(C\d+)"', prompt)
        return FactCheckReport(
            findings=[
                FactCheckFinding(
                    claim_id=cid,
                    claim=f"Factual claim {cid}.",
                    verdict="supported",
                    source_ids=["S01"],
                    rationale="Backed by S01.",
                )
                for cid in ids
            ]
        )

    monkeypatch.setattr("agents.fact_checker_agent.generate_structured_response", mock_structured)
    result = FactCheckerAgent().run("Explain topic", research, analysis, critic, defense)

    assert result["status"] == "success"
    assert len(batch_calls) == 3  # 24 claims batched as 10 + 10 + 4
    assert len(result["findings"]) == 24
    assert "24 supported" in result["output"]


def test_fact_checker_structured_output_validation_failure(monkeypatch):
    research, analysis, critic, defense = _sample_fc_inputs(num_claims=1)
    monkeypatch.setattr(llm_client, "generate_response", lambda *args, **kwargs: "{bad-json")

    with pytest.raises(StructuredResponseError, match="did not match FactCheckReport"):
        FactCheckerAgent().run("Explain topic", research, analysis, critic, defense)


def test_fact_checker_provider_timeout_and_retry(monkeypatch):
    from schemas.evidence_schema import FactCheckFinding, FactCheckReport

    research, analysis, critic, defense = _sample_fc_inputs(num_claims=1)
    calls = []
    valid_json = FactCheckReport(
        findings=[
            FactCheckFinding(
                claim_id="C1",
                claim="Factual claim 1.",
                verdict="supported",
                source_ids=["S01"],
                rationale="Supported by S01.",
            )
        ]
    ).model_dump_json()

    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise TimeoutError("Read timed out")
            return type("Response", (), {"text": valid_json, "usage_metadata": None})()

    class FakeClient:
        def __init__(self, api_key, http_options):
            self.models = Models()

        def close(self):
            pass

    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)
    monkeypatch.setattr(llm_client.genai, "Client", FakeClient)
    client = LLMClient.__new__(LLMClient)
    client.api_key = "test-only"
    client.client = FakeClient("test-only", None)
    client.model = "gemini-2.5-flash"
    client.fallback_models = ("gemini-3.1-flash-lite",)
    client._model_cooldowns = {}
    client.max_retries = 1
    client.retry_delay = 1
    monkeypatch.setattr(llm_client, "llm", client)

    result = FactCheckerAgent().run("Explain topic", research, analysis, critic, defense)

    assert len(calls) == 2
    assert result["status"] == "success"
    assert result["findings"][0].verdict == "supported"


def test_fact_checker_provider_exhaustion_across_fallback_models(monkeypatch):
    from google.genai.errors import ClientError

    research, analysis, critic, defense = _sample_fc_inputs(num_claims=1)
    attempted_models = []

    class Models:
        def generate_content(self, **kwargs):
            attempted_models.append(kwargs["model"])
            raise ClientError(429, {"error": {"code": 429, "message": "You exceeded your current quota", "status": "RESOURCE_EXHAUSTED"}})

    class FakeClient:
        def __init__(self, api_key, http_options):
            self.models = Models()

        def close(self):
            pass

    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)
    monkeypatch.setattr(llm_client.genai, "Client", FakeClient)
    client = LLMClient.__new__(LLMClient)
    client.api_key = "test-only"
    client.client = FakeClient("test-only", None)
    client.model = "gemini-2.5-flash"
    client.fallback_models = ("gemini-3.1-flash-lite", "gemini-flash-lite-latest")
    client._model_cooldowns = {}
    client.max_retries = 1
    client.retry_delay = 0
    monkeypatch.setattr(llm_client, "llm", client)

    with pytest.raises(GeminiQuotaError):
        FactCheckerAgent().run("Explain topic", research, analysis, critic, defense)

    assert attempted_models == ["gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]


def test_fact_checker_missing_or_empty_evidence(monkeypatch):
    from schemas.evidence_schema import FactCheckFinding, FactCheckReport

    _, analysis, critic, defense = _sample_fc_inputs(num_claims=0)
    empty_research = {"agent": "Research Agent", "output": "No sources found.", "sources": [], "metadata": {"claims": []}}
    monkeypatch.setattr(
        "agents.fact_checker_agent.generate_structured_response",
        lambda prompt, schema: FactCheckReport(
            findings=[
                FactCheckFinding(
                    claim_id="C1",
                    claim="Unverified claim",
                    verdict="supported",
                    source_ids=["S99"],
                    rationale="Fabricated source.",
                )
            ]
        ),
    )
    monkeypatch.setattr(
        "agents.fact_checker_agent.search_web",
        lambda *args, **kwargs: pytest.fail("search_web must not run without conflicting verdict"),
    )

    result = FactCheckerAgent().run("Explain topic", empty_research, analysis, critic, defense)

    assert result["status"] == "partial"
    assert result["findings"][0].verdict == "unsupported"
    assert result["findings"][0].source_ids == []


def test_fact_checker_persistence_failure_propagates_cleanly(db_session, monkeypatch):
    from services.chat_service import ChatService

    service = ChatService()
    monkeypatch.setattr(
        "services.chat_service.save_complete_conversation",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("db write failed")),
    )
    pipeline_result = {
        "query": "Persist test",
        "status": "failed",
        "fact_check": {"agent": "Fact Checker Agent", "output": "Fact Checker Agent could not complete this stage.", "status": "failed"},
    }

    with pytest.raises(RuntimeError, match="db write failed"):
        service.finalize_pipeline_result(
            query="Persist test",
            session_id="11111111-1111-4111-8111-111111111111",
            db=db_session,
            pipeline_result=pipeline_result,
        )


def test_decision_agent_refuses_completed_decision_when_fact_checker_failed():
    from agents.decision_agent import DecisionAgent
    from services.chat_service import ChatService

    research, analysis, critic, defense = _sample_fc_inputs(num_claims=1)
    failed_fact_check = {
        "agent": "Fact Checker Agent",
        "status": "failed",
        "output": "Fact Checker Agent could not complete this stage.",
        "findings": [
            {"claim_id": "C1", "claim": "Factual claim 1.", "verdict": "supported", "source_ids": ["S01"], "rationale": "x"}
        ],
    }

    decision = DecisionAgent().run("Explain topic", research, analysis, critic, defense, failed_fact_check)
    assert decision["status"] == "failed"
    assert decision["claims"] == []
    assert "Fact Checker Agent failed" in decision["final_answer"]

    normalized = ChatService._normalize_pipeline_status({
        "status": "success",
        "fact_check": {"agent": "Fact Checker Agent", "status": "failed"},
        "decision": {"agent": "Decision Agent", "status": "success", "final_answer": "Unverified", "claims": [{"claim_id": "C1"}]},
    })
    assert normalized["status"] == "failed"
    assert normalized["decision"]["status"] == "failed"
    assert normalized["decision"]["claims"] == []


def test_pipeline_final_status_reflects_fact_checker_outcome():
    research, analysis, critic, defense = _sample_fc_inputs(num_claims=1)

    class AnalysisStub:
        def run(self, *args, **kwargs):
            return analysis

        def defend(self, *args, **kwargs):
            return defense

    class CriticStub:
        def run(self, *args, **kwargs):
            return critic

    class FailingFactChecker:
        def run(self, *args, **kwargs):
            raise StructuredResponseError("invalid report")

    class DecisionStub:
        def run(self, *args, **kwargs):
            pytest.fail("Decision Agent must not run when Fact Checker fails")

    orch = Orchestrator.__new__(Orchestrator)
    orch.analysis_agent = AnalysisStub()
    orch.critic_agent = CriticStub()
    orch.fact_checker_agent = FailingFactChecker()
    orch.decision_agent = DecisionStub()

    failed_result = orch.synthesize_from_research("Explain topic", research)
    assert failed_result["status"] == "failed"
    assert failed_result["fact_check"]["status"] == "failed"
    assert "decision" not in failed_result

    class PassingFactChecker:
        def run(self, *args, **kwargs):
            return {"agent": "Fact Checker Agent", "status": "success", "output": "1 supported", "findings": []}

    class PassingDecision:
        def run(self, *args, **kwargs):
            return {"agent": "Decision Agent", "status": "success", "final_answer": "Verified.", "claims": []}

    orch.fact_checker_agent = PassingFactChecker()
    orch.decision_agent = PassingDecision()
    ok_result = orch.synthesize_from_research("Explain topic", research)
    assert ok_result["status"] == "success"


def test_fact_checker_quota_reservation_cleanup_on_failure(db_session, monkeypatch):
    from database.models import UsageQuotaRecord
    from sqlalchemy import select

    research, analysis, critic, defense = _sample_fc_inputs(num_claims=1)
    session_id = "22222222-2222-4222-8222-222222222222"

    class Models:
        def generate_content(self, **kwargs):
            raise RuntimeError("provider unavailable")

    class FakeClient:
        def __init__(self, api_key, http_options):
            self.models = Models()

        def close(self):
            pass

    monkeypatch.setattr(llm_client.genai, "Client", FakeClient)
    client = LLMClient.__new__(LLMClient)
    client.api_key = "test-only"
    client.client = FakeClient("test-only", None)
    client.model = "gemini-2.5-flash"
    client.fallback_models = ()
    client._model_cooldowns = {}
    client.max_retries = 0
    client.retry_delay = 0
    monkeypatch.setattr(llm_client, "llm", client)

    with pytest.raises(RuntimeError, match="provider unavailable"):
        llm_client.generate_structured_response(
            "Verify claim",
            __import__("schemas.evidence_schema", fromlist=["FactCheckReport"]).FactCheckReport,
            db=db_session,
            session_id=session_id,
        )

    rows = db_session.scalars(
        select(UsageQuotaRecord).where(UsageQuotaRecord.session_id == session_id)
    ).all()
    assert len(rows) == 1
    assert rows[0].status == "failed"
    assert all(row.status != "reserved" for row in rows)


def test_fact_checker_structured_output_truncation_raises_structured_error(monkeypatch):
    research, analysis, critic, defense = _sample_fc_inputs(num_claims=1)
    truncated_json = '{"findings":[{"claim_id":"C1","claim":"Truncated'
    monkeypatch.setattr(llm_client, "generate_response", lambda *args, **kwargs: truncated_json)

    with pytest.raises(StructuredResponseError, match="did not match FactCheckReport"):
        FactCheckerAgent().run("Explain topic", research, analysis, critic, defense)


def test_fact_checker_malformed_evidence_handled_without_crash(monkeypatch):
    from schemas.evidence_schema import FactCheckFinding, FactCheckReport

    _, analysis, critic, defense = _sample_fc_inputs(num_claims=1)
    malformed_research = {
        "agent": "Research Agent",
        "sources": [{"title": "Missing source id"}],
        "metadata": {"claims": [{"claim_id": "C1", "claim": "Claim 1", "source_ids": []}]},
    }
    monkeypatch.setattr(
        "agents.fact_checker_agent.generate_structured_response",
        lambda prompt, schema: FactCheckReport(
            findings=[
                FactCheckFinding(
                    claim_id="C1",
                    claim="Claim 1",
                    verdict="supported",
                    source_ids=["S01"],
                    rationale="Unverified.",
                )
            ]
        ),
    )

    result = FactCheckerAgent().run("Explain topic", malformed_research, analysis, critic, defense)
    assert result["status"] == "partial"
    assert result["findings"][0].verdict == "unsupported"


def test_fact_checker_preserves_contradicted_claims_with_two_sources(monkeypatch):
    from schemas.evidence_schema import FactCheckFinding, FactCheckReport, SourceEvidence

    research, analysis, critic, defense = _sample_fc_inputs(num_claims=1)
    research["sources"].append(
        SourceEvidence(
            source_id="S02",
            title="Conflicting Source",
            url="https://example.test/source-2",
            snippet="Disputes the claim.",
            position=2,
        )
    )
    monkeypatch.setattr(
        "agents.fact_checker_agent.generate_structured_response",
        lambda prompt, schema: FactCheckReport(
            findings=[
                FactCheckFinding(
                    claim_id="C1",
                    claim="Disputed claim",
                    verdict="conflicting",
                    source_ids=["S01", "S02"],
                    rationale="S01 and S02 disagree.",
                )
            ]
        ),
    )
    monkeypatch.setattr("agents.fact_checker_agent.search_web", lambda *args, **kwargs: [])

    result = FactCheckerAgent().run("Explain topic", research, analysis, critic, defense)
    assert result["status"] == "success"
    assert result["findings"][0].verdict == "conflicting"
    assert result["findings"][0].source_ids == ["S01", "S02"]


def test_partial_pipeline_preserves_outputs_and_historical_failed_recovery(db_session):
    from database.crud import get_conversation, save_complete_conversation

    conv = save_complete_conversation(
        db=db_session,
        session_id="33333333-3333-4333-8333-333333333333",
        query="Historical failed FC query",
        pipeline_result={
            "status": "failed",
            "research": {"agent": "Research Agent", "output": "Research", "status": "success", "sources": [], "metadata": {}},
            "fact_check": {"agent": "Fact Checker Agent", "output": "Fact Checker Agent could not complete this stage.", "status": "failed", "metadata": {}},
        },
    )
    db_session.commit()
    loaded = get_conversation(db_session, "33333333-3333-4333-8333-333333333333", conv.id)
    assert loaded is not None
    assert loaded.final_answer is None
    assert all(run.agent_name != "Decision Agent" for run in loaded.agent_runs)
    assert any(run.agent_name == "Fact Checker Agent" and run.status == "failed" for run in loaded.agent_runs)