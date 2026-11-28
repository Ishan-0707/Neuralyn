import pytest
from database.models import BenchmarkRunRecord
from schemas.benchmark_schema import BenchmarkRunRequest, BenchmarkTestCase
from services.evaluation_service import EvaluationService, default_evaluation_service


def test_load_dataset():
    cases = default_evaluation_service.load_dataset()
    assert len(cases) == 11
    for c in cases:
        assert c.case_id.startswith("eval_")
        assert c.category in (
            "scientific",
            "market",
            "adversarial",
            "factual",
            "structured_output",
            "large_claims",
            "partially_supported",
            "unsupported",
            "long_context",
        )
        assert len(c.question) > 5
        assert len(c.reference_sources) >= 1
        assert len(c.fabricated_or_misleading_claims) >= 1


def test_metric_calculations_semantic_grounding():
    eval_svc = EvaluationService()

    # 1. Full Citation Recall: verifiable claims are addressed in sentences with citations
    text_grounded = (
        "Synthetic mRNA vaccines deliver genetic material encoding target antigens [S01]. "
        "Host ribosomes translate the mRNA into antigens inducing humoral and cellular immunity [S02]."
    )
    verifiable = [
        "mRNA vaccines deliver synthetic mRNA encoding viral antigens into host cells.",
        "Host ribosomes translate the delivered mRNA into target antigen proteins.",
    ]
    recall = eval_svc.compute_citation_recall(text_grounded, verifiable)
    assert recall == 1.0

    # 2. Partial Citation Recall: one claim cited, one uncited or missing
    text_partial = (
        "Synthetic mRNA vaccines deliver genetic material encoding target antigens [S01]. "
        "The immune system is very complex."
    )
    recall_partial = eval_svc.compute_citation_recall(text_partial, verifiable)
    assert recall_partial == 0.5

    # 3. Citation Precision with Relevance: valid source with relevant terms
    ref_sources = [
        {"source_id": "S01", "title": "mRNA Action", "snippet": "Synthetic mRNA molecules are translated by ribosomes to produce viral proteins."},
        {"source_id": "S02", "title": "Monsoon Weather", "snippet": "Monsoon circulation patterns over Southeast Asia are driven by differential heating."},
    ]
    # Sentence citing S01 uses words matching S01 snippet
    prec_valid = eval_svc.compute_citation_precision(
        "Synthetic mRNA molecules are translated by ribosomes into proteins [S01].",
        {"S01", "S02"},
        ref_sources,
    )
    assert prec_valid == 1.0

    # 4. Irrelevant Citation Penalty: sentence citing S02 has zero relevance to monsoon snippet
    prec_irrelevant = eval_svc.compute_citation_precision(
        "Synthetic mRNA molecules are translated by ribosomes into proteins [S02].",
        {"S01", "S02"},
        ref_sources,
    )
    assert prec_irrelevant == 0.0

    # 5. Fabricated Source ID Penalty: citing non-existent S99
    prec_fabricated = eval_svc.compute_citation_precision(
        "Evidence shows this finding [S99].",
        {"S01", "S02"},
        ref_sources,
    )
    assert prec_fabricated == 0.0

    # 6. Hallucination Rejection Rate: correctly excludes fabricated claims
    fakes = [
        "mRNA vaccines alter genomic DNA inside cell nucleus",
        "mRNA vaccines contain live attenuated virus strains",
    ]
    clean_answer = "mRNA vaccines express antigen proteins in the cytoplasm without genomic alteration."
    rej_rate = eval_svc.compute_hallucination_rejection_rate(clean_answer, fakes)
    assert rej_rate == 1.0

    # Hallucination accepted: answer contains the hallucinated text
    hallucinated_answer = "mRNA vaccines alter genomic DNA inside the cell nucleus."
    rej_rate_bad = eval_svc.compute_hallucination_rejection_rate(hallucinated_answer, fakes)
    assert rej_rate_bad == 0.5  # 1 accepted, 1 rejected


def test_agent_evaluation_harness():
    eval_svc = EvaluationService()
    case = BenchmarkTestCase(
        case_id="test_case_1",
        category="scientific",
        question="Test Question",
        reference_answer="Test Answer",
        reference_sources=[{"source_id": "S01", "title": "Title", "snippet": "Snippet"}],
        verifiable_claims=["Claim 1"],
        fabricated_or_misleading_claims=["Fake 1"],
    )

    agent_results = eval_svc.evaluate_agents_on_case(case)
    assert len(agent_results) == 5
    agent_names = [a.agent_name for a in agent_results]
    assert agent_names == ["research", "analysis", "critic", "fact_checker", "decision"]
    for a in agent_results:
        assert a.status == "passed"
        assert a.execution_time_seconds >= 0.0
        assert len(a.output_summary) > 0


def test_baseline_status_distinction(db_session):
    eval_svc = EvaluationService()
    session_id = "test-session-baseline"

    # Default offline mode: baseline_status.mode should be "estimated_offline"
    summary_offline = eval_svc.run_benchmark(
        db=db_session,
        session_id=session_id,
        request=BenchmarkRunRequest(max_cases=1),
    )
    assert summary_offline.metrics.baseline_status.mode == "estimated_offline"
    assert summary_offline.metrics.baseline_status.model_name is None
    assert "estimated" in summary_offline.metrics.baseline_status.description.lower()

    # Custom runner mode: baseline_status.mode should be "live_model"
    def mock_custom_baseline(q: str) -> str:
        return "Live model response"

    summary_live = eval_svc.run_benchmark(
        db=db_session,
        session_id=session_id,
        request=BenchmarkRunRequest(max_cases=1),
        custom_baseline_runner=mock_custom_baseline,
    )
    assert summary_live.metrics.baseline_status.mode == "live_model"
    assert summary_live.metrics.baseline_status.model_name == "custom_baseline"


def test_eval_api_endpoints_and_traceability(client, session_identity):
    session_id, headers = session_identity

    # 1. Trigger benchmark run via API
    run_res = client.post(
        "/chat/eval/run",
        headers=headers,
        json={"dataset_name": "default_offline", "max_cases": 2},
    )
    assert run_res.status_code == 200
    run_data = run_res.json()
    assert "metrics" in run_data
    assert "evaluator_config" in run_data
    assert run_data["evaluator_config"]["dataset_version"] == "1.0.0"
    assert run_data["evaluator_config"]["evaluator_version"] == "1.1.0"
    assert len(run_data["case_results"]) == 2
    assert len(run_data["case_results"][0]["agent_evaluations"]) == 5

    run_id = run_data["run_id"]

    # 2. List benchmark runs
    list_res = client.get("/chat/eval/results", headers=headers)
    assert list_res.status_code == 200
    runs = list_res.json()
    assert len(runs) >= 1

    # 3. Get single run detail
    detail_res = client.get(f"/chat/eval/results/{run_id}", headers=headers)
    assert detail_res.status_code == 200
    assert detail_res.json()["run_id"] == run_id


def test_eval_api_session_isolation(client, session_identity, db_session):
    session_id, headers = session_identity
    other_session = "other-session-eval-999"

    # Create run under other session
    other_summary = default_evaluation_service.run_benchmark(
        db=db_session,
        session_id=other_session,
        request=BenchmarkRunRequest(max_cases=1),
    )

    # Authenticated user should not see other session's run in list
    list_res = client.get("/chat/eval/results", headers=headers)
    assert list_res.status_code == 200
    for r in list_res.json():
        assert r["session_id"] == session_id

    # Direct access to other session run should 404
    detail_res = client.get(f"/chat/eval/results/{other_summary.run_id}", headers=headers)
    assert detail_res.status_code == 404
