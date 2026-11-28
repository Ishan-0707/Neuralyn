"""Contracts for persisted research plans and their future API workflow."""

import re
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

ResearchPlanStatus = Literal[
    "draft",
    "approved",
    "running",
    "paused",
    "completed",
    "failed",
]
ResearchTaskStatus = Literal["pending", "running", "completed", "failed"]
ResearchTaskExecutionState = Literal[
    "pending",
    "running",
    "completed",
    "failed",
    "blocked",
]
ResearchPlanFallbackReason = Literal["structured_output_invalid"]


class PlanGenerationRequest(BaseModel):
    query: str = Field(min_length=1, max_length=5000)
    generation_request_id: str = Field(min_length=36, max_length=36)
    project_id: int | None = Field(default=None, ge=1)
    conversation_id: int | None = Field(default=None, ge=1)
    regenerate_plan_id: str | None = Field(default=None, min_length=36, max_length=36)
    expected_version: int | None = Field(default=None, ge=1)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be blank.")
        return value

    @field_validator("generation_request_id")
    @classmethod
    def request_id_must_be_uuid(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("Generation request identifier must be a UUID.")
        if not re.fullmatch(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
            value,
        ):
            raise ValueError("Generation request identifier must be a UUID.")
        try:
            parsed = UUID(value)
        except (ValueError, TypeError) as exc:
            raise ValueError("Generation request identifier must be a UUID.") from exc
        return str(parsed).lower()

    @model_validator(mode="after")
    def validate_regeneration_context(self):
        if (self.regenerate_plan_id is None) != (self.expected_version is None):
            raise ValueError(
                "regenerate_plan_id and expected_version must be provided together."
            )
        if self.regenerate_plan_id is not None:
            if not re.fullmatch(
                r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
                self.regenerate_plan_id,
            ):
                raise ValueError("Plan identifier must be a UUID.")
            try:
                self.regenerate_plan_id = str(UUID(self.regenerate_plan_id)).lower()
            except (ValueError, TypeError) as exc:
                raise ValueError("Plan identifier must be a UUID.") from exc
        return self


class ResearchTaskSpec(BaseModel):
    task_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    objective: str = Field(min_length=1, max_length=2000)
    search_query: str = Field(min_length=1, max_length=1000)
    dependencies: list[str] = Field(default_factory=list, max_length=4)

    @field_validator("task_id", "objective", "search_query")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Task text must not be blank.")
        return value


class ResearchPlanContent(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=5000)
    tasks: list[ResearchTaskSpec] = Field(min_length=1, max_length=5)

    @field_validator("title", "summary")
    @classmethod
    def plan_text_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Plan text must not be blank.")
        return value

    @model_validator(mode="after")
    def validate_task_graph(self):
        task_ids = [task.task_id for task in self.tasks]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("Task identifiers must be unique within a plan.")

        known_ids = set(task_ids)
        dependencies: dict[str, list[str]] = {}
        for task in self.tasks:
            if len(set(task.dependencies)) != len(task.dependencies):
                raise ValueError(f"Task {task.task_id!r} has duplicate dependencies.")
            unknown_ids = set(task.dependencies) - known_ids
            if unknown_ids:
                raise ValueError(
                    f"Task {task.task_id!r} references unknown dependencies: "
                    f"{', '.join(sorted(unknown_ids))}."
                )
            dependencies[task.task_id] = task.dependencies

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task_id: str) -> None:
            if task_id in visiting:
                raise ValueError("Task dependencies must not contain a cycle.")
            if task_id in visited:
                return
            visiting.add(task_id)
            for dependency_id in dependencies[task_id]:
                visit(dependency_id)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in task_ids:
            visit(task_id)
        return self


class UpdateResearchPlanRequest(ResearchPlanContent):
    expected_version: int = Field(ge=1)


class ApproveResearchPlanRequest(BaseModel):
    expected_version: int = Field(ge=1)


class ExecuteResearchPlanRequest(BaseModel):
    plan_id: str | None = Field(default=None, min_length=36, max_length=36)
    expected_version: int = Field(ge=1)

    @field_validator("plan_id")
    @classmethod
    def plan_id_must_be_uuid(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not re.fullmatch(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
            value,
        ):
            raise ValueError("Plan identifier must be a UUID.")
        try:
            return str(UUID(value)).lower()
        except (ValueError, TypeError) as exc:
            raise ValueError("Plan identifier must be a UUID.") from exc


class ResearchTaskAttemptSummary(BaseModel):
    attempt_number: int = Field(ge=1)
    execution_generation: int = Field(ge=0)
    provider: str
    status: str
    outcome_unknown: bool = False
    error_code: str | None = None
    provider_operations: list[dict] = Field(default_factory=list)
    started_at: datetime | None = None
    completed_at: datetime | None = None


class ResearchTaskResponse(BaseModel):
    task_id: str
    position: int = Field(ge=0)
    objective: str
    search_query: str
    dependencies: list[str] = Field(default_factory=list)
    status: ResearchTaskStatus
    execution_state: ResearchTaskExecutionState = "pending"
    blocked_by: list[str] = Field(default_factory=list)
    outcome_status: str | None = None
    attempt_count: int = Field(default=0, ge=0)
    attempts: list[ResearchTaskAttemptSummary] = Field(default_factory=list)
    result: dict | None = None
    error_message: str | None = None


class ResearchPlanResponse(BaseModel):
    plan_id: str
    conversation_id: int
    project_id: int
    estimated_steps: int = Field(ge=1, le=5)
    title: str
    summary: str
    version: int = Field(ge=1)
    status: ResearchPlanStatus
    approved_version: int | None = None
    execution_id: str | None = None
    execution_generation: int = Field(default=0, ge=0)
    last_error: str | None = None
    generation_fallback: bool = False
    fallback_reason: ResearchPlanFallbackReason | None = None
    generation_warning: str | None = None
    created_at: datetime
    updated_at: datetime
    tasks: list[ResearchTaskResponse] = Field(default_factory=list)
