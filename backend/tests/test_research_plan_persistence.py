from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from database.crud import (
    approve_research_plan,
    begin_research_task_attempt,
    canonical_generation_request_id,
    claim_research_plan_execution,
    complete_research_task,
    create_research_plan,
    fail_research_task,
    finish_research_task_attempt,
    get_research_plan,
    get_research_plan_by_request_id,
    get_research_plan_response,
    get_active_research_plan,
    renew_research_plan_lease,
    research_plan_request_id_used_by_other_session,
    ResearchPlanRequestConflict,
    request_research_plan_pause,
    start_research_task,
    transition_research_plan_execution,
    update_research_plan,
)
from database.models import (
    Conversation,
    Project,
    ResearchPlan,
    ResearchTask,
    ResearchTaskAttempt,
    ResearchTaskDependency,
)
from database.postgres import Base
from schemas.research_plan_schema import ResearchPlanContent


SESSION_ID = "11111111-1111-4111-8111-111111111111"
VALID_EVIDENCE = [
    {
        "source_id": "S01",
        "title": "Primary source",
        "url": "https://sources.example.test/primary",
        "snippet": "Relevant finding",
        "position": 1,
    }
]


def plan_content(title="Evidence plan", analysis_dependency=True):
    tasks = [
        {
            "task_id": "sources",
            "objective": "Find primary evidence.",
            "search_query": "primary evidence",
        },
        {
            "task_id": "analysis",
            "objective": "Compare the evidence.",
            "search_query": "compare evidence",
            "dependencies": ["sources"] if analysis_dependency else [],
        },
    ]
    return ResearchPlanContent(
        title=title,
        summary="Research the question using independent evidence.",
        tasks=tasks,
    )


def test_plan_persistence_is_session_scoped_and_edit_invalidates_approval(
    db_session,
    sample_conversation,
):
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
        fallback_reason="structured_output_invalid",
    )

    assert plan is not None
    assert plan.project_id == sample_conversation.project_id
    assert get_research_plan(db_session, "another-session", plan.id) is None
    response = get_research_plan_response(db_session, SESSION_ID, plan.id)
    assert [task.task_id for task in response.tasks] == ["sources", "analysis"]
    assert response.tasks[1].dependencies == ["sources"]
    assert response.generation_fallback is True
    assert response.fallback_reason == "structured_output_invalid"
    assert response.generation_warning

    assert create_research_plan(
        db_session,
        "another-session",
        sample_conversation.id,
        plan_content(),
    ) is None
    assert approve_research_plan(db_session, SESSION_ID, plan.id, 1)

    edited = plan_content(title="Revised evidence plan", analysis_dependency=False)
    assert update_research_plan(db_session, SESSION_ID, plan.id, 1, edited)
    db_session.refresh(plan)
    assert plan.status == "draft"
    assert plan.version == 2
    assert plan.approved_version is None
    assert plan.approved_digest is None
    edited_response = get_research_plan_response(db_session, SESSION_ID, plan.id)
    assert edited_response.generation_fallback is True
    assert edited_response.fallback_reason == "structured_output_invalid"
    assert not approve_research_plan(db_session, SESSION_ID, plan.id, 1)
    assert not update_research_plan(db_session, "another-session", plan.id, 2, edited)
    assert approve_research_plan(db_session, SESSION_ID, plan.id, 2)


def test_execution_claim_is_atomic_and_stale_owner_is_fenced(
    db_session,
    sample_conversation,
):
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
    )
    assert approve_research_plan(db_session, SESSION_ID, plan.id, 1)

    now = datetime.now(timezone.utc)
    first_execution = str(uuid4())
    first_generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        first_execution,
        lease_seconds=1,
        now=now,
    )
    assert first_generation == 1
    assert claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        str(uuid4()),
        now=now,
    ) is None

    resumed_execution = str(uuid4())
    resumed_generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        resumed_execution,
        now=now + timedelta(seconds=2),
    )
    assert resumed_generation == 2
    assert not renew_research_plan_lease(
        db_session,
        SESSION_ID,
        plan.id,
        first_execution,
        first_generation,
        now=now + timedelta(seconds=2),
    )
    assert renew_research_plan_lease(
        db_session,
        SESSION_ID,
        plan.id,
        resumed_execution,
        resumed_generation,
        now=now + timedelta(seconds=3),
    )


def test_expired_execution_is_fenced_and_reclaimed_state_is_recoverable(
    db_session,
    sample_conversation,
):
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
    )
    assert approve_research_plan(db_session, SESSION_ID, plan.id, 1)

    now = datetime.now(timezone.utc)
    old_execution = str(uuid4())
    old_generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        old_execution,
        lease_seconds=1,
        now=now,
    )
    assert old_generation == 1
    active_now = now + timedelta(milliseconds=500)
    assert start_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        old_execution,
        old_generation,
        now=active_now,
    )
    attempt = begin_research_task_attempt(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        "tavily",
        old_execution,
        old_generation,
        now=active_now,
    )
    assert attempt is not None

    expired_now = now + timedelta(seconds=2)
    assert begin_research_task_attempt(
        db_session,
        SESSION_ID,
        plan.id,
        "analysis",
        "tavily",
        old_execution,
        old_generation,
        now=expired_now,
    ) is None
    assert not renew_research_plan_lease(
        db_session,
        SESSION_ID,
        plan.id,
        old_execution,
        old_generation,
        now=expired_now,
    )
    assert not transition_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        old_execution,
        old_generation,
        "failed",
        now=expired_now,
    )
    assert not complete_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        old_execution,
        old_generation,
        {"status": "succeeded", "evidence": VALID_EVIDENCE},
        now=expired_now,
    )
    assert not fail_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        old_execution,
        old_generation,
        "stale failure",
        now=expired_now,
    )
    assert not finish_research_task_attempt(
        db_session,
        SESSION_ID,
        attempt.id,
        old_execution,
        old_generation,
        "succeeded",
        now=expired_now,
    )

    new_execution = str(uuid4())
    new_generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        new_execution,
        now=expired_now,
    )
    assert new_generation == 2
    db_session.refresh(attempt)
    task = db_session.scalar(
        select(ResearchTask).where(
            ResearchTask.plan_id == plan.id,
            ResearchTask.task_id == "sources",
        )
    )
    assert task.status == "pending"
    assert task.execution_id is None
    assert attempt.status == "interrupted"
    assert attempt.outcome_unknown

    assert not transition_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        old_execution,
        old_generation,
        "failed",
        now=expired_now + timedelta(seconds=1),
    )
    assert not finish_research_task_attempt(
        db_session,
        SESSION_ID,
        attempt.id,
        old_execution,
        old_generation,
        "succeeded",
        now=expired_now + timedelta(seconds=1),
    )
    assert begin_research_task_attempt(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        "tavily",
        old_execution,
        old_generation,
        now=expired_now + timedelta(seconds=1),
    ) is None
    assert start_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        new_execution,
        new_generation,
        now=expired_now + timedelta(seconds=1),
    )
    reclaimed_attempt = begin_research_task_attempt(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        "tavily",
        new_execution,
        new_generation,
        now=expired_now + timedelta(seconds=1),
    )
    assert reclaimed_attempt is not None
    assert reclaimed_attempt.attempt_number == 2


def test_task_start_enforces_all_dependencies_and_failed_dependencies(
    db_session,
    sample_conversation,
):
    content = ResearchPlanContent(
        title="Multiple dependencies",
        summary="All inputs are required.",
        tasks=[
            {
                "task_id": "first",
                "objective": "First source.",
                "search_query": "first source",
            },
            {
                "task_id": "second",
                "objective": "Second source.",
                "search_query": "second source",
            },
            {
                "task_id": "synthesis",
                "objective": "Synthesize both sources.",
                "search_query": "synthesize",
                "dependencies": ["first", "second"],
            },
        ],
    )
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        content,
    )
    assert approve_research_plan(db_session, SESSION_ID, plan.id, 1)
    execution_id = str(uuid4())
    generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        execution_id,
    )
    assert start_research_task(
        db_session, SESSION_ID, plan.id, "first", execution_id, generation
    )
    assert not start_research_task(
        db_session, SESSION_ID, plan.id, "synthesis", execution_id, generation
    )
    assert complete_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "first",
        execution_id,
        generation,
        {"status": "succeeded", "evidence": VALID_EVIDENCE},
    )
    assert not start_research_task(
        db_session, SESSION_ID, plan.id, "synthesis", execution_id, generation
    )
    assert start_research_task(
        db_session, SESSION_ID, plan.id, "second", execution_id, generation
    )
    assert complete_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "second",
        execution_id,
        generation,
        {"status": "succeeded", "evidence": VALID_EVIDENCE},
    )
    assert start_research_task(
        db_session, SESSION_ID, plan.id, "synthesis", execution_id, generation
    )
    assert not start_research_task(
        db_session, SESSION_ID, plan.id, "synthesis", execution_id, generation
    )

    failed_plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
    )
    assert approve_research_plan(db_session, SESSION_ID, failed_plan.id, 1)
    failed_execution = str(uuid4())
    failed_generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        failed_plan.id,
        1,
        failed_execution,
    )
    assert start_research_task(
        db_session,
        SESSION_ID,
        failed_plan.id,
        "sources",
        failed_execution,
        failed_generation,
    )
    failed_attempt = begin_research_task_attempt(
        db_session,
        SESSION_ID,
        failed_plan.id,
        "sources",
        "tavily",
        failed_execution,
        failed_generation,
    )
    assert failed_attempt is not None
    assert fail_research_task(
        db_session,
        SESSION_ID,
        failed_plan.id,
        "sources",
        failed_execution,
        failed_generation,
        "provider failed",
    )
    db_session.refresh(failed_attempt)
    assert failed_attempt.status == "interrupted"
    assert failed_attempt.outcome_unknown
    assert not start_research_task(
        db_session,
        SESSION_ID,
        failed_plan.id,
        "analysis",
        failed_execution,
        failed_generation,
    )


@pytest.mark.parametrize(
    "result_json",
    [
        {"status": "succeeded", "evidence": []},
        {"status": "failed", "evidence": VALID_EVIDENCE},
        {"status": "succeeded", "evidence": [{"title": "Missing source ID", "url": "https://x.test"}]},
        {"status": "succeeded", "evidence": [{"source_id": "S1", "url": "https://x.test"}]},
        {"status": "succeeded", "evidence": [{"source_id": "S1", "title": "Invalid URL", "url": "not a URL"}]},
        {"status": "succeeded", "evidence": [VALID_EVIDENCE[0], VALID_EVIDENCE[0]]},
        {"status": "succeeded", "task_id": "another-task", "evidence": VALID_EVIDENCE},
    ],
)
def test_task_completion_rejects_invalid_evidence(
    db_session,
    sample_conversation,
    result_json,
):
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(analysis_dependency=False),
    )
    assert approve_research_plan(db_session, SESSION_ID, plan.id, 1)
    execution_id = str(uuid4())
    generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        execution_id,
    )
    assert start_research_task(
        db_session, SESSION_ID, plan.id, "sources", execution_id, generation
    )
    with pytest.raises(ValueError):
        complete_research_task(
            db_session,
            SESSION_ID,
            plan.id,
            "sources",
            execution_id,
            generation,
            result_json,
        )


@pytest.mark.parametrize(
    "source",
    [
        VALID_EVIDENCE[0],
        {
            "source_id": "S02",
            "title": "Source without a URL",
            "snippet": "The project schema permits URL-less evidence.",
            "position": 2,
        },
    ],
)
def test_task_completion_accepts_evidence_with_optional_url(
    db_session,
    sample_conversation,
    source,
):
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(analysis_dependency=False),
    )
    assert approve_research_plan(db_session, SESSION_ID, plan.id, 1)
    execution_id = str(uuid4())
    generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        execution_id,
    )
    assert start_research_task(
        db_session, SESSION_ID, plan.id, "sources", execution_id, generation
    )
    assert complete_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        execution_id,
        generation,
        {"status": "succeeded", "evidence": [source]},
    )
    persisted = get_research_plan_response(db_session, SESSION_ID, plan.id)
    assert persisted.tasks[0].result["evidence"][0] == source


def test_plan_edit_rolls_back_completely_when_commit_fails(
    db_session,
    sample_conversation,
    monkeypatch,
):
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
    )
    original_commit = db_session.commit

    def fail_commit():
        raise RuntimeError("simulated commit failure")

    monkeypatch.setattr(db_session, "commit", fail_commit)
    with pytest.raises(RuntimeError, match="simulated commit failure"):
        update_research_plan(
            db_session,
            SESSION_ID,
            plan.id,
            1,
            plan_content(title="Should roll back"),
        )
    monkeypatch.setattr(db_session, "commit", original_commit)
    db_session.expire_all()

    persisted = get_research_plan_response(db_session, SESSION_ID, plan.id)
    assert persisted.version == 1
    assert persisted.title == "Evidence plan"
    assert [task.task_id for task in persisted.tasks] == ["sources", "analysis"]
    assert get_research_plan(db_session, SESSION_ID, plan.id) is not None


def test_plan_creation_rolls_back_completely_when_flush_fails(
    db_session,
    sample_conversation,
    monkeypatch,
):
    original_flush = db_session.flush
    flush_count = 0

    def fail_task_flush(*args, **kwargs):
        nonlocal flush_count
        flush_count += 1
        if flush_count == 2:
            raise RuntimeError("simulated task flush failure")
        return original_flush(*args, **kwargs)

    monkeypatch.setattr(db_session, "flush", fail_task_flush)
    with pytest.raises(RuntimeError, match="simulated task flush failure"):
        create_research_plan(
            db_session,
            SESSION_ID,
            sample_conversation.id,
            plan_content(),
        )
    monkeypatch.setattr(db_session, "flush", original_flush)
    db_session.expire_all()

    assert db_session.scalar(select(ResearchPlan.id)) is None
    assert create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
    ) is not None


def test_concurrent_attempt_creation_uses_independent_sessions(tmp_path):
    database_path = tmp_path / "attempt_race.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False, "timeout": 15},
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        del record
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    try:
        with factory() as setup_session:
            project = Project(session_id=SESSION_ID, name="Concurrent")
            setup_session.add(project)
            setup_session.flush()
            conversation = Conversation(
                session_id=SESSION_ID,
                project_id=project.id,
                query="Concurrent attempt test",
            )
            setup_session.add(conversation)
            setup_session.flush()
            plan = create_research_plan(
                setup_session,
                SESSION_ID,
                conversation.id,
                plan_content(analysis_dependency=False),
            )
            assert approve_research_plan(setup_session, SESSION_ID, plan.id, 1)
            execution_id = str(uuid4())
            lease_started_at = datetime.now(timezone.utc)
            generation = claim_research_plan_execution(
                setup_session,
                SESSION_ID,
                plan.id,
                1,
                execution_id,
                lease_seconds=1,
                now=lease_started_at,
            )
            plan_id = plan.id
            assert begin_research_task_attempt(
                setup_session,
                SESSION_ID,
                plan_id,
                "sources",
                "tavily",
                execution_id,
                generation,
                now=lease_started_at + timedelta(milliseconds=500),
            ) is None

        task_start_barrier = Barrier(2)

        def start_task():
            with factory() as independent_session:
                task_start_barrier.wait(timeout=10)
                return start_research_task(
                    independent_session,
                    SESSION_ID,
                    plan_id,
                    "sources",
                    execution_id,
                    generation,
                    now=lease_started_at + timedelta(milliseconds=500),
                )

        with ThreadPoolExecutor(max_workers=2) as executor:
            start_futures = (executor.submit(start_task), executor.submit(start_task))
            starts = [future.result() for future in start_futures]
        assert sum(starts) == 1

        attempt_barrier = Barrier(2)

        def create_attempt():
            with factory() as independent_session:
                attempt_barrier.wait(timeout=10)
                return begin_research_task_attempt(
                    independent_session,
                    SESSION_ID,
                    plan_id,
                    "sources",
                    "tavily",
                    execution_id,
                    generation,
                    now=lease_started_at + timedelta(milliseconds=500),
                )

        with ThreadPoolExecutor(max_workers=2) as executor:
            attempt_futures = (
                executor.submit(create_attempt),
                executor.submit(create_attempt),
            )
            attempts = [future.result() for future in attempt_futures]

        assert sum(attempt is not None for attempt in attempts) == 1
        with factory() as verify_session:
            persisted_attempts = list(
                verify_session.scalars(
                    select(ResearchTaskAttempt).where(
                        ResearchTaskAttempt.session_id == SESSION_ID,
                        ResearchTaskAttempt.plan_id == plan_id,
                        ResearchTaskAttempt.task_id == "sources",
                    )
                )
            )
            assert len(persisted_attempts) == 1
            assert persisted_attempts[0].attempt_number == 1
            attempt_id = persisted_attempts[0].id
            assert not complete_research_task(
                verify_session,
                SESSION_ID,
                plan_id,
                "sources",
                execution_id,
                generation,
                {"status": "succeeded", "evidence": VALID_EVIDENCE},
                now=lease_started_at + timedelta(milliseconds=500),
            )

        takeover_time = lease_started_at + timedelta(seconds=2)
        takeover_barrier = Barrier(2)

        def reclaim_execution():
            with factory() as independent_session:
                takeover_barrier.wait(timeout=10)
                return claim_research_plan_execution(
                    independent_session,
                    SESSION_ID,
                    plan_id,
                    1,
                    str(uuid4()),
                    now=takeover_time,
                )

        def stale_task_write():
            with factory() as independent_session:
                takeover_barrier.wait(timeout=10)
                return complete_research_task(
                    independent_session,
                    SESSION_ID,
                    plan_id,
                    "sources",
                    execution_id,
                    generation,
                    {"status": "succeeded", "evidence": VALID_EVIDENCE},
                    now=takeover_time,
                )

        with ThreadPoolExecutor(max_workers=2) as executor:
            takeover_future = executor.submit(reclaim_execution)
            stale_write_future = executor.submit(stale_task_write)
            reclaimed_generation = takeover_future.result()
            stale_write_succeeded = stale_write_future.result()

        assert reclaimed_generation == generation + 1
        assert stale_write_succeeded is False
        with factory() as verify_session:
            reclaimed_task = verify_session.scalar(
                select(ResearchTask).where(
                    ResearchTask.plan_id == plan_id,
                    ResearchTask.task_id == "sources",
                )
            )
            interrupted_attempt = verify_session.scalar(
                select(ResearchTaskAttempt).where(
                    ResearchTaskAttempt.id == attempt_id,
                )
            )
            assert reclaimed_task.status == "pending"
            assert reclaimed_task.execution_id is None
            assert interrupted_attempt.status == "interrupted"
            assert interrupted_attempt.outcome_unknown
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_pause_task_evidence_and_attempt_persistence(
    db_session,
    sample_conversation,
):
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
    )
    assert approve_research_plan(db_session, SESSION_ID, plan.id, 1)
    execution_id = str(uuid4())
    generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        execution_id,
    )
    assert generation == 1
    assert request_research_plan_pause(db_session, SESSION_ID, plan.id)
    assert transition_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        execution_id,
        generation,
        "paused",
    )
    assert get_research_plan(db_session, SESSION_ID, plan.id).status == "paused"

    resumed_id = str(uuid4())
    resumed_generation = claim_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        1,
        resumed_id,
    )
    assert resumed_generation == 2
    assert start_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        resumed_id,
        resumed_generation,
    )
    attempt = begin_research_task_attempt(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        "tavily",
        resumed_id,
        resumed_generation,
    )
    assert attempt is not None
    assert finish_research_task_attempt(
        db_session,
        SESSION_ID,
        attempt.id,
        resumed_id,
        resumed_generation,
        "interrupted",
        error_code="provider_timeout",
        outcome_unknown=True,
    )
    assert not finish_research_task_attempt(
        db_session,
        SESSION_ID,
        attempt.id,
        resumed_id,
        resumed_generation,
        "succeeded",
    )
    with pytest.raises(ValueError, match="persisted successful evidence"):
        complete_research_task(
            db_session,
            SESSION_ID,
            plan.id,
            "sources",
            resumed_id,
            resumed_generation,
            {"status": "succeeded"},
        )
    assert complete_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "sources",
        resumed_id,
        resumed_generation,
        {
            "status": "succeeded",
            "evidence": VALID_EVIDENCE,
        },
    )
    assert not transition_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        resumed_id,
        resumed_generation,
        "completed",
    )
    assert start_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "analysis",
        resumed_id,
        resumed_generation,
    )
    assert complete_research_task(
        db_session,
        SESSION_ID,
        plan.id,
        "analysis",
        resumed_id,
        resumed_generation,
        {"status": "succeeded", "evidence": VALID_EVIDENCE},
    )
    assert transition_research_plan_execution(
        db_session,
        SESSION_ID,
        plan.id,
        resumed_id,
        resumed_generation,
        "completed",
    )
    response = get_research_plan_response(db_session, SESSION_ID, plan.id)
    assert response.status == "completed"
    assert response.tasks[1].result["evidence"][0]["url"] == VALID_EVIDENCE[0]["url"]
    assert response.tasks[1].result["task_id"] == "analysis"


def test_database_constraints_keep_plan_and_dependency_ownership_aligned(
    db_session,
    sample_conversation,
):
    foreign_project = Project(
        session_id="22222222-2222-4222-8222-222222222222",
        name="Foreign project",
    )
    db_session.add(foreign_project)
    db_session.flush()
    foreign_conversation = Conversation(
        session_id=foreign_project.session_id,
        project_id=foreign_project.id,
        query="Foreign query",
    )
    db_session.add(foreign_conversation)
    db_session.commit()
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
    )

    mismatched_plan = ResearchPlan(
        id=str(uuid4()),
        session_id=SESSION_ID,
        conversation_id=sample_conversation.id,
        project_id=foreign_project.id,
        title="Invalid",
        summary="Invalid ownership",
        content_digest="0" * 64,
    )
    db_session.add(mismatched_plan)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # A dependency cannot refer to a task in another plan, even in the same session.
    plan.status = "failed"
    db_session.commit()
    other_plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(title="Second plan"),
    )
    db_session.add(
        ResearchTaskDependency(
            session_id=SESSION_ID,
            plan_id=plan.id,
            task_id="sources",
            depends_on_task_id="task-from-other-plan",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()
    assert db_session.scalar(
        select(ResearchPlan.id).where(ResearchPlan.id == other_plan.id)
    ) == other_plan.id


def test_database_allows_only_one_active_review_plan_per_conversation(
    db_session,
    sample_conversation,
):
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
    )
    duplicate = ResearchPlan(
        id=str(uuid4()),
        session_id=SESSION_ID,
        conversation_id=sample_conversation.id,
        project_id=sample_conversation.project_id,
        title="Duplicate active review",
        summary="Must be rejected by the database index.",
        generation_request_id=str(uuid4()),
        content_digest="b" * 64,
    )
    db_session.add(duplicate)

    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    assert get_active_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
    ).id == plan.id


def test_generation_request_id_is_bound_to_session_and_conversation(
    db_session,
    sample_conversation,
):
    request_id = "123e4567-e89b-42d3-a456-426614174020"
    original = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
        generation_request_id=request_id,
    )
    same_context_retry = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(title="Retry must not replace the original"),
        generation_request_id=request_id,
    )

    same_session_conversation = Conversation(
        session_id=SESSION_ID,
        project_id=sample_conversation.project_id,
        query=sample_conversation.query,
    )
    other_session_project = Project(
        session_id="22222222-2222-4222-8222-222222222222",
        name="Other session",
    )
    db_session.add_all([same_session_conversation, other_session_project])
    db_session.flush()
    other_session_conversation = Conversation(
        session_id=other_session_project.session_id,
        project_id=other_session_project.id,
        query=sample_conversation.query,
    )
    db_session.add(other_session_conversation)
    db_session.commit()

    assert original is not None
    assert same_context_retry is not None
    assert same_context_retry.id == original.id
    with pytest.raises(ResearchPlanRequestConflict):
        create_research_plan(
            db_session,
            SESSION_ID,
            same_session_conversation.id,
            plan_content(),
            generation_request_id=request_id,
        )
    with pytest.raises(ResearchPlanRequestConflict):
        create_research_plan(
            db_session,
            other_session_project.session_id,
            other_session_conversation.id,
            plan_content(),
            generation_request_id=request_id,
        )
    assert db_session.scalar(
        select(func.count(ResearchPlan.id)).where(
            ResearchPlan.generation_request_id == request_id,
        )
    ) == 1


@pytest.mark.parametrize(
    "request_ids",
    [
        (
            "123e4567-e89b-42d3-a456-426614174101",
            "123e4567-e89b-42d3-a456-426614174101",
        ),
        (
            "123e4567-e89b-42d3-a456-426614174102",
            "123e4567-e89b-42d3-a456-426614174103",
        ),
    ],
)
def test_concurrent_plan_creations_return_one_active_plan(
    tmp_path,
    request_ids,
):
    database_path = tmp_path / "concurrent_plans.db"
    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with factory() as db:
        project = Project(session_id=SESSION_ID, name="Concurrent")
        db.add(project)
        db.flush()
        conversation = Conversation(
            session_id=SESSION_ID,
            project_id=project.id,
            query="Concurrent plan request",
        )
        db.add(conversation)
        db.commit()
        conversation_id = conversation.id

    barrier = Barrier(2)

    def create(request_id):
        with factory() as db:
            barrier.wait(timeout=10)
            plan = create_research_plan(
                db,
                SESSION_ID,
                conversation_id,
                plan_content(),
                generation_request_id=request_id,
            )
            assert plan is not None
            return plan.id

    with ThreadPoolExecutor(max_workers=2) as executor:
        plan_ids = list(executor.map(create, request_ids))

    with factory() as db:
        plan_count = db.scalar(
            select(func.count(ResearchPlan.id)).where(
                ResearchPlan.session_id == SESSION_ID,
                ResearchPlan.conversation_id == conversation_id,
            )
        )
    engine.dispose()

    assert plan_ids[0] == plan_ids[1]
    assert plan_count == 1


@pytest.mark.parametrize(
    "session_ids",
    [
        (SESSION_ID, SESSION_ID),
        (SESSION_ID, "22222222-2222-4222-8222-222222222222"),
    ],
)
def test_concurrent_request_key_reuse_across_conversations_is_rejected(
    tmp_path,
    session_ids,
):
    database_path = tmp_path / "concurrent_request_key.db"
    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with factory() as db:
        projects = {
            session_id: Project(
                session_id=session_id,
                name=f"Concurrent request key {index}",
            )
            for index, session_id in enumerate(dict.fromkeys(session_ids))
        }
        db.add_all(projects.values())
        db.flush()
        conversations = []
        for session_id in session_ids:
            conversations.append(
                Conversation(
                    session_id=session_id,
                    project_id=projects[session_id].id,
                    query="Same generated question",
                )
            )
        db.add_all(conversations)
        db.commit()
        conversation_contexts = [
            (session_id, conversation.id)
            for session_id, conversation in zip(session_ids, conversations)
        ]

    request_id = "123e4567-e89b-42d3-a456-426614174021"
    barrier = Barrier(2)

    def create(context):
        session_id, conversation_id = context
        with factory() as db:
            barrier.wait(timeout=10)
            try:
                plan = create_research_plan(
                    db,
                    session_id,
                    conversation_id,
                    plan_content(),
                    generation_request_id=request_id,
                )
                assert plan is not None
                return ("created", plan.id, plan.conversation_id)
            except ResearchPlanRequestConflict:
                return ("conflict", None, None)

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(create, conversation_contexts))
    with factory() as db:
        persisted = list(
            db.scalars(
                select(ResearchPlan).where(
                    ResearchPlan.generation_request_id == request_id,
                )
            )
        )
    engine.dispose()

    assert sorted(outcome[0] for outcome in outcomes) == ["conflict", "created"]
    assert len(persisted) == 1
    created = next(outcome for outcome in outcomes if outcome[0] == "created")
    assert persisted[0].id == created[1]
    assert persisted[0].conversation_id == created[2]


def test_generation_request_id_canonicalization_and_case_insensitivity(
    db_session,
    sample_conversation,
):
    # 1. Direct validation of canonical_generation_request_id
    lower_uuid = "123e4567-e89b-42d3-a456-426614174090"
    upper_uuid = "123E4567-E89B-42D3-A456-426614174090"
    assert canonical_generation_request_id(upper_uuid) == lower_uuid
    assert canonical_generation_request_id(lower_uuid) == lower_uuid
    with pytest.raises(ValueError, match="must be a UUID"):
        canonical_generation_request_id("invalid-uuid")
    with pytest.raises(ValueError, match="must be a UUID"):
        canonical_generation_request_id(None)

    # 2. Persist with lower_uuid
    plan = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(),
        generation_request_id=lower_uuid,
    )
    assert plan is not None
    assert plan.generation_request_id == lower_uuid

    # 3. Lookup with upper_uuid
    found = get_research_plan_by_request_id(db_session, SESSION_ID, upper_uuid)
    assert found is not None
    assert found.id == plan.id

    # 4. Same context retry with upper_uuid is idempotent
    retry = create_research_plan(
        db_session,
        SESSION_ID,
        sample_conversation.id,
        plan_content(title="Retry"),
        generation_request_id=upper_uuid,
    )
    assert retry is not None
    assert retry.id == plan.id

    # 5. Cross-session lookup with upper_uuid
    assert research_plan_request_id_used_by_other_session(
        db_session,
        "other-session-id",
        upper_uuid,
    ) is True
    assert research_plan_request_id_used_by_other_session(
        db_session,
        SESSION_ID,
        upper_uuid,
    ) is False

    # 6. Reusing request ID with different casing in another conversation is rejected
    other_conv = Conversation(
        session_id=SESSION_ID,
        project_id=sample_conversation.project_id,
        query="Another question",
    )
    db_session.add(other_conv)
    db_session.commit()

    with pytest.raises(ResearchPlanRequestConflict):
        create_research_plan(
            db_session,
            SESSION_ID,
            other_conv.id,
            plan_content(),
            generation_request_id=upper_uuid,
        )

    # 7. Raw SQL insert of uppercase equivalent is rejected by database index
    with pytest.raises(IntegrityError):
        raw_duplicate = ResearchPlan(
            session_id="another-session",
            conversation_id=other_conv.id,
            project_id=other_conv.project_id,
            title="Duplicate casing plan",
            summary="Should be rejected by DB constraint",
            generation_request_id=upper_uuid,
            content_digest="a" * 64,
        )
        db_session.add(raw_duplicate)
        db_session.flush()
    db_session.rollback()


def test_concurrent_request_key_reuse_across_conversations_with_different_casing_is_rejected(
    tmp_path,
):
    database_path = tmp_path / "concurrent_cased_requests.db"
    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"timeout": 30},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    session_ids = [
        "11111111-1111-4111-8111-111111111111",
        "22222222-2222-4222-8222-222222222222",
    ]
    with factory() as db:
        projects = {}
        for session_id in session_ids:
            project = Project(session_id=session_id, name=f"Project {session_id}")
            db.add(project)
            projects[session_id] = project
        db.flush()

        conversations = []
        for session_id in session_ids:
            conversations.append(
                Conversation(
                    session_id=session_id,
                    project_id=projects[session_id].id,
                    query="Same query",
                )
            )
        db.add_all(conversations)
        db.commit()
        conversation_contexts = [
            (session_ids[0], conversations[0].id, "123e4567-e89b-42d3-a456-426614174099"),
            (session_ids[1], conversations[1].id, "123E4567-E89B-42D3-A456-426614174099"),
        ]

    barrier = Barrier(2)

    def create(context):
        session_id, conversation_id, req_id = context
        with factory() as db:
            barrier.wait(timeout=10)
            try:
                plan = create_research_plan(
                    db,
                    session_id,
                    conversation_id,
                    plan_content(),
                    generation_request_id=req_id,
                )
                assert plan is not None
                return ("created", plan.id, plan.conversation_id)
            except ResearchPlanRequestConflict:
                return ("conflict", None, None)

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(create, conversation_contexts))

    with factory() as db:
        persisted = list(
            db.scalars(
                select(ResearchPlan).where(
                    func.lower(ResearchPlan.generation_request_id) == "123e4567-e89b-42d3-a456-426614174099"
                )
            )
        )
    engine.dispose()

    assert sorted(outcome[0] for outcome in outcomes) == ["conflict", "created"]
    assert len(persisted) == 1

