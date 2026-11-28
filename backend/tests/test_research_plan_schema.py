import pytest
from pydantic import ValidationError

from schemas.research_plan_schema import (
    ExecuteResearchPlanRequest,
    PlanGenerationRequest,
    ResearchPlanContent,
)


def task(task_id, dependencies=None):
    return {
        "task_id": task_id,
        "objective": f"Research {task_id}",
        "search_query": f"query for {task_id}",
        "dependencies": dependencies or [],
    }


def test_plan_contract_accepts_dag_and_normalizes_query():
    request = PlanGenerationRequest(
        query="  Compare claims  ",
        project_id=4,
        generation_request_id="123e4567-e89b-42d3-a456-426614174000",
    )
    content = ResearchPlanContent(
        title="Comparison",
        summary="Compare the sources.",
        tasks=[task("sources"), task("analysis", ["sources"])],
    )

    assert request.query == "Compare claims"
    assert content.tasks[1].dependencies == ["sources"]


def test_plan_regeneration_requires_a_valid_plan_and_version_pair():
    request = PlanGenerationRequest(
        query="Question",
        generation_request_id="123e4567-e89b-42d3-a456-426614174001",
        regenerate_plan_id="123e4567-e89b-12d3-a456-426614174000",
        expected_version=2,
    )
    assert request.expected_version == 2
    with pytest.raises(ValidationError):
        PlanGenerationRequest(
            query="Question",
            generation_request_id="123e4567-e89b-42d3-a456-426614174001",
            regenerate_plan_id="not-a-uuid",
        )
    with pytest.raises(ValidationError):
        PlanGenerationRequest(
            query="Question",
            generation_request_id="123e4567-e89b-42d3-a456-426614174001",
            regenerate_plan_id="123e4567-e89b-12d3-a456-426614174000",
        )


def test_plan_generation_requires_a_uuid_request_identifier():
    with pytest.raises(ValidationError):
        PlanGenerationRequest(query="Question")
    with pytest.raises(ValidationError):
        PlanGenerationRequest(
            query="Question",
            generation_request_id="not-a-uuid",
        )


@pytest.mark.parametrize(
    "tasks",
    [
        [task("duplicate"), task("duplicate")],
        [task("first", ["missing"])],
        [task("first", ["second"]), task("second", ["first"])],
        [task("self", ["self"])],
    ],
)
def test_plan_contract_rejects_invalid_dependency_graphs(tasks):
    with pytest.raises(ValidationError):
        ResearchPlanContent(title="Plan", summary="Summary", tasks=tasks)


def test_execute_contract_requires_uuid_and_version():
    request = ExecuteResearchPlanRequest(
        plan_id="123e4567-e89b-12d3-a456-426614174000",
        expected_version=2,
    )
    assert request.expected_version == 2
    with pytest.raises(ValidationError):
        ExecuteResearchPlanRequest(plan_id="not-a-uuid", expected_version=2)


def test_plan_generation_canonicalizes_uppercase_and_mixedcase_uuid_request_identifier():
    upper_uuid = "123E4567-E89B-42D3-A456-426614174000"
    mixed_uuid = "123e4567-E89B-42d3-A456-426614174000"
    expected = "123e4567-e89b-42d3-a456-426614174000"

    req_upper = PlanGenerationRequest(
        query="Question",
        generation_request_id=upper_uuid,
    )
    assert req_upper.generation_request_id == expected

    req_mixed = PlanGenerationRequest(
        query="Question",
        generation_request_id=mixed_uuid,
    )
    assert req_mixed.generation_request_id == expected


def test_plan_regeneration_and_execute_canonicalize_uuid_identifiers():
    upper_plan_id = "A1B2C3D4-E5F6-47A8-B9C0-D1E2F3A4B5C6"
    expected = "a1b2c3d4-e5f6-47a8-b9c0-d1e2f3a4b5c6"

    req = PlanGenerationRequest(
        query="Question",
        generation_request_id="123E4567-E89B-42D3-A456-426614174001",
        regenerate_plan_id=upper_plan_id,
        expected_version=1,
    )
    assert req.regenerate_plan_id == expected

    exec_req = ExecuteResearchPlanRequest(
        plan_id=upper_plan_id,
        expected_version=1,
    )
    assert exec_req.plan_id == expected


@pytest.mark.parametrize(
    "invalid_uuid",
    [
        "not-a-uuid",
        "123g4567-e89b-42d3-a456-426614174000",
        "123e4567-e89b-42d3-a456-42661417400",  # 35 chars
        "123e4567-e89b-42d3-a456-4266141740000", # 37 chars
        "123e4567e89b42d3a456426614174000",     # no hyphens
        "{123e4567-e89b-42d3-a456-426614174000}",
    ],
)
def test_plan_generation_rejects_malformed_uuids(invalid_uuid):
    with pytest.raises(ValidationError):
        PlanGenerationRequest(
            query="Question",
            generation_request_id=invalid_uuid,
        )

