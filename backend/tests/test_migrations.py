from pathlib import Path
from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from database.crud import (
    begin_research_task_attempt,
    claim_research_plan_execution,
    start_research_task,
)


def get_alembic_config() -> Config:
    backend_dir = Path(__file__).resolve().parent.parent
    ini_path = (backend_dir / "alembic.ini").as_posix()
    config = Config(ini_path)
    config.set_main_option("script_location", (backend_dir / "alembic").as_posix())
    return config


def test_upgrade_preserves_legacy_rows_and_adds_current_columns(tmp_path, monkeypatch):
    database_path = tmp_path / "legacy.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE conversations (id INTEGER PRIMARY KEY, query TEXT NOT NULL, "
            "final_answer TEXT, confidence FLOAT, consensus_score FLOAT, created_at DATETIME NOT NULL)"
        ))
        connection.execute(text(
            "CREATE TABLE agent_runs (id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL, "
            "agent_name VARCHAR(100) NOT NULL, output TEXT NOT NULL, confidence FLOAT, "
            "execution_time FLOAT, sources JSON, metadata_json JSON, created_at DATETIME NOT NULL, "
            "FOREIGN KEY(conversation_id) REFERENCES conversations(id))"
        ))
        connection.execute(text(
            "INSERT INTO conversations (id, query, final_answer, created_at) "
            "VALUES (7, 'legacy query', 'legacy answer', '2025-01-01 00:00:00')"
        ))
        connection.execute(text(
            "INSERT INTO agent_runs (id, conversation_id, agent_name, output, created_at) "
            "VALUES (11, 7, 'Research Agent', 'legacy evidence', '2025-01-01 00:00:00')"
        ))
    engine.dispose()

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        row = connection.execute(text(
            "SELECT id, query, final_answer, session_id, chroma_sync_status, "
            "pipeline_execution_time, supported_claim_count, project_id "
            "FROM conversations WHERE id = 7"
        )).one()
        project = connection.execute(text(
            "SELECT name, session_id FROM projects WHERE id = :project_id"
        ), {"project_id": row.project_id}).one()
        agent_status = connection.execute(text(
            "SELECT status FROM agent_runs WHERE id = 11"
        )).scalar_one()
    with engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
        with pytest.raises(IntegrityError):
            connection.execute(text(
                "UPDATE conversations SET session_id = 'another-session' WHERE id = 7"
            ))
    with engine.connect() as connection:
        session_id = connection.execute(text(
            "SELECT session_id FROM conversations WHERE id = 7"
        )).scalar_one()
    columns = {column["name"] for column in inspect(engine).get_columns("conversations")}
    foreign_keys = inspect(engine).get_foreign_keys("conversations")
    project_fk = next(
        fk for fk in foreign_keys
        if fk["name"] == "fk_conversations_session_project"
    )
    tables = set(inspect(engine).get_table_names())
    engine.dispose()

    assert row.id == 7
    assert row.query == "legacy query"
    assert row.final_answer == "legacy answer"
    assert row.session_id == "legacy"
    assert session_id == "legacy"
    assert row.chroma_sync_status == "pending"
    assert row.pipeline_execution_time is None
    assert row.supported_claim_count == 0
    assert project.name == "General Research"
    assert project.session_id == "legacy"
    assert agent_status == "success"
    assert "chroma_sync_attempts" in columns
    assert "rate_limit_buckets" in tables
    assert "projects" in tables
    assert "project_id" in columns
    assert project_fk["constrained_columns"] == ["session_id", "project_id"]
    assert project_fk["referred_columns"] == ["session_id", "id"]


def test_integrity_migration_refuses_existing_cross_session_assignments(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "mismatched_project.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "0005_research_projects")

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('project-owner', 'Foreign project', "
            "'2025-01-01 00:00:00', '2025-01-01 00:00:00')"
        ))
        project_id = connection.execute(text(
            "SELECT id FROM projects WHERE name = 'Foreign project'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('mismatched', 'conversation-owner', :project_id, "
            "'2025-01-01 00:00:00')"
        ), {"project_id": project_id})
    engine.dispose()

    with pytest.raises(RuntimeError, match="project owned by another session"):
        command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        mismatch = connection.execute(text(
            "SELECT c.session_id, p.session_id FROM conversations c "
            "JOIN projects p ON p.id = c.project_id WHERE c.query = 'mismatched'"
        )).one()
        revision = connection.execute(text(
            "SELECT version_num FROM alembic_version"
        )).scalar_one()
    engine.dispose()

    assert mismatch == ("conversation-owner", "project-owner")
    assert revision == "0005_research_projects"


def test_research_plan_migration_enforces_ownership_and_preserves_legacy_data(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "research_plans.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('owner-a', 'Original', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP), "
            "('owner-a', 'Replacement', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP), "
            "('owner-b', 'Foreign', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_ids = connection.execute(text(
            "SELECT id, name FROM projects ORDER BY id"
        )).all()
        original_project_id = next(row.id for row in project_ids if row.name == "Original")
        replacement_project_id = next(row.id for row in project_ids if row.name == "Replacement")
        foreign_project_id = next(row.id for row in project_ids if row.name == "Foreign")
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('preserved query', 'owner-a', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": original_project_id})
        conversation_id = connection.execute(text(
            "SELECT id FROM conversations WHERE query = 'preserved query'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO agent_runs "
            "(conversation_id, agent_name, output, created_at) "
            "VALUES (:conversation_id, 'Research Agent', 'preserved output', CURRENT_TIMESTAMP)"
        ), {"conversation_id": conversation_id})
        connection.execute(text(
            "INSERT INTO research_plans "
            "(id, session_id, conversation_id, project_id, title, summary, content_digest) "
            "VALUES ('00000000-0000-4000-8000-000000000001', 'owner-a', "
            ":conversation_id, :project_id, 'Valid', 'Valid plan', :digest)"
        ), {
            "conversation_id": conversation_id,
            "project_id": original_project_id,
            "digest": "a" * 64,
        })

    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            connection.execute(text(
                "INSERT INTO research_plans "
                "(id, session_id, conversation_id, project_id, title, summary, content_digest) "
                "VALUES ('00000000-0000-4000-8000-000000000002', 'owner-a', "
                ":conversation_id, :project_id, 'Invalid', 'Wrong project', :digest)"
            ), {
                "conversation_id": conversation_id,
                "project_id": foreign_project_id,
                "digest": "b" * 64,
            })

    with engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
        connection.execute(text(
            "UPDATE conversations SET project_id = :project_id WHERE id = :conversation_id"
        ), {
            "project_id": replacement_project_id,
            "conversation_id": conversation_id,
        })
        retained = connection.execute(text(
            "SELECT rp.project_id, c.project_id FROM research_plans rp "
            "JOIN conversations c ON c.id = rp.conversation_id WHERE rp.id = "
            "'00000000-0000-4000-8000-000000000001'"
        )).one()
    assert retained == (replacement_project_id, replacement_project_id)

    command.downgrade(config, "0006_project_session_integrity")
    tables = set(inspect(engine).get_table_names())
    assert "research_plans" not in tables
    with engine.connect() as connection:
        preserved_conversation = connection.execute(text(
            "SELECT query FROM conversations WHERE id = :conversation_id"
        ), {"conversation_id": conversation_id}).scalar_one()
        preserved_agent_run = connection.execute(text(
            "SELECT output FROM agent_runs WHERE conversation_id = :conversation_id"
        ), {"conversation_id": conversation_id}).scalar_one()
    assert preserved_conversation == "preserved query"
    assert preserved_agent_run == "preserved output"

    command.upgrade(config, "head")
    assert "research_plans" in inspect(engine).get_table_names()
    engine.dispose()


def test_reversible_downgrade_and_reupgrade(tmp_path, monkeypatch):
    database_path = tmp_path / "downgrade_test.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('retained-session', 'General Research', "
            "'2025-01-01 00:00:00', '2025-01-01 00:00:00')"
        ))
        project_id = connection.execute(text(
            "SELECT id FROM projects WHERE session_id = 'retained-session'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations "
            "(query, session_id, project_id, final_answer, created_at) "
            "VALUES ('retained query', 'retained-session', :project_id, "
            "'retained answer', '2025-01-01 00:00:00')"
        ), {"project_id": project_id})
        conversation_id = connection.execute(text(
            "SELECT id FROM conversations WHERE query = 'retained query'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO agent_runs "
            "(conversation_id, agent_name, output, created_at) "
            "VALUES (:conversation_id, 'Research Agent', 'retained evidence', "
            "'2025-01-01 00:00:00')"
        ), {"conversation_id": conversation_id})

    tables_head = set(inspect(engine).get_table_names())
    columns_head = {column["name"] for column in inspect(engine).get_columns("conversations")}
    assert "rate_limit_buckets" in tables_head
    assert "projects" in tables_head
    assert "project_id" in columns_head

    # Remove the new persistence revision before exercising the Phase 2 downgrade.
    command.downgrade(config, "0006_project_session_integrity")
    tables_without_research_plans = set(inspect(engine).get_table_names())
    assert "research_plans" not in tables_without_research_plans
    assert "research_tasks" not in tables_without_research_plans

    # Downgrade -1 should remove only the session/project integrity constraint.
    command.downgrade(config, "-1")
    tables_downgraded = set(inspect(engine).get_table_names())
    columns_downgraded = {column["name"] for column in inspect(engine).get_columns("conversations")}
    assert "rate_limit_buckets" in tables_downgraded
    assert "projects" in tables_downgraded
    assert "project_id" in columns_downgraded
    assert "uq_projects_session_project_id" not in {
        index["name"] for index in inspect(engine).get_indexes("projects")
    }
    with engine.connect() as connection:
        retained = connection.execute(text(
            "SELECT c.query, c.project_id, p.name FROM conversations c "
            "JOIN projects p ON p.id = c.project_id WHERE c.id = :conversation_id"
        ), {"conversation_id": conversation_id}).one()
        retained_agent_run = connection.execute(text(
            "SELECT output FROM agent_runs WHERE conversation_id = :conversation_id"
        ), {"conversation_id": conversation_id}).scalar_one()
    assert retained == ("retained query", project_id, "General Research")
    assert retained_agent_run == "retained evidence"

    # Re-upgrade to head.
    command.upgrade(config, "head")
    tables_reupgraded = set(inspect(engine).get_table_names())
    columns_reupgraded = {column["name"] for column in inspect(engine).get_columns("conversations")}
    with engine.connect() as connection:
        retained_after_reupgrade = connection.execute(text(
            "SELECT c.query, c.project_id, p.name FROM conversations c "
            "JOIN projects p ON p.id = c.project_id WHERE c.id = :conversation_id"
        ), {"conversation_id": conversation_id}).one()
        retained_agent_run_after_reupgrade = connection.execute(text(
            "SELECT output FROM agent_runs WHERE conversation_id = :conversation_id"
        ), {"conversation_id": conversation_id}).scalar_one()
    assert "rate_limit_buckets" in tables_reupgraded
    assert "projects" in tables_reupgraded
    assert "project_id" in columns_reupgraded
    assert retained_after_reupgrade == ("retained query", project_id, "General Research")
    assert retained_agent_run_after_reupgrade == "retained evidence"
    assert "uq_projects_session_project_id" in {
        index["name"] for index in inspect(engine).get_indexes("projects")
    }

    # Downgrading revision 0005 removes project organization but keeps research data.
    command.downgrade(config, "0004_rate_limits")
    tables_after_project_downgrade = set(inspect(engine).get_table_names())
    columns_after_project_downgrade = {
        column["name"] for column in inspect(engine).get_columns("conversations")
    }
    with engine.connect() as connection:
        retained_conversation = connection.execute(text(
            "SELECT query, final_answer FROM conversations WHERE id = :conversation_id"
        ), {"conversation_id": conversation_id}).one()
        retained_agent_run = connection.execute(text(
            "SELECT output FROM agent_runs WHERE conversation_id = :conversation_id"
        ), {"conversation_id": conversation_id}).scalar_one()
    assert "projects" not in tables_after_project_downgrade
    assert "project_id" not in columns_after_project_downgrade
    assert retained_conversation == ("retained query", "retained answer")
    assert retained_agent_run == "retained evidence"

    # Re-upgrading recreates General Research and assigns the surviving conversation.
    command.upgrade(config, "head")
    with engine.connect() as connection:
        reassigned = connection.execute(text(
            "SELECT c.session_id, p.session_id, p.name FROM conversations c "
            "JOIN projects p ON p.id = c.project_id WHERE c.id = :conversation_id"
        ), {"conversation_id": conversation_id}).one()
    assert reassigned == (
        "retained-session",
        "retained-session",
        "General Research",
    )
    engine.dispose()


def test_execution_integrity_migration_recovers_and_reupgrades(tmp_path, monkeypatch):
    database_path = tmp_path / "execution_integrity.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()
    command.upgrade(config, "0007_research_tasks")

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('execution-session', 'Research', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_id = connection.execute(text(
            "SELECT id FROM projects WHERE session_id = 'execution-session'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('execution query', 'execution-session', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": project_id})
        conversation_id = connection.execute(text(
            "SELECT id FROM conversations WHERE query = 'execution query'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO research_plans "
            "(id, session_id, conversation_id, project_id, title, summary, "
            "version, status, content_digest, approved_version, approved_digest, "
            "execution_id, execution_generation, lease_expires_at) "
            "VALUES ('00000000-0000-4000-8000-000000000008', 'execution-session', "
            ":conversation_id, :project_id, 'Interrupted', 'Recovery test', "
            "1, 'running', :digest, 1, :digest, "
            "'00000000-0000-4000-8000-000000000009', 1, datetime('now', '-1 day'))"
        ), {
            "conversation_id": conversation_id,
            "project_id": project_id,
            "digest": "c" * 64,
        })
        connection.execute(text(
            "INSERT INTO research_tasks "
            "(plan_id, task_id, session_id, position, objective, search_query, status) "
            "VALUES ('00000000-0000-4000-8000-000000000008', 'interrupted', "
            "'execution-session', 0, 'Recover task', 'recover', 'running')"
        ))
        connection.execute(text(
            "INSERT INTO research_tasks "
            "(plan_id, task_id, session_id, position, objective, search_query, status) "
            "VALUES ('00000000-0000-4000-8000-000000000008', 'no-history', "
            "'execution-session', 1, 'No history', 'new task', 'pending')"
        ))
        connection.execute(text(
            "INSERT INTO research_task_attempts "
            "(session_id, plan_id, task_id, attempt_number, provider, status) "
            "VALUES ('execution-session', '00000000-0000-4000-8000-000000000008', "
            "'interrupted', 1, 'tavily', 'started')"
        ))
        connection.execute(text(
            "INSERT INTO research_task_attempts "
            "(session_id, plan_id, task_id, attempt_number, provider, status) "
            "VALUES ('execution-session', '00000000-0000-4000-8000-000000000008', "
            "'interrupted', 3, 'tavily', 'failed')"
        ))
        connection.execute(text(
            "INSERT INTO agent_runs "
            "(conversation_id, agent_name, output, created_at) "
            "VALUES (:conversation_id, 'Research Agent', 'retained run', CURRENT_TIMESTAMP)"
        ), {"conversation_id": conversation_id})

    command.upgrade(config, "0008_research_exec_integrity")
    task_columns = {column["name"] for column in inspect(engine).get_columns("research_tasks")}
    attempt_columns = {
        column["name"] for column in inspect(engine).get_columns("research_task_attempts")
    }
    task_indexes = {index["name"] for index in inspect(engine).get_indexes("research_tasks")}
    attempt_indexes = {
        index["name"] for index in inspect(engine).get_indexes("research_task_attempts")
    }
    with engine.connect() as connection:
        recovered_task = connection.execute(text(
            "SELECT status, execution_id, execution_generation, attempt_count "
            "FROM research_tasks WHERE task_id = 'interrupted'"
        )).one()
        recovered_attempt = connection.execute(text(
            "SELECT status, outcome_unknown, execution_id, execution_generation "
            "FROM research_task_attempts WHERE task_id = 'interrupted'"
            " AND attempt_number = 1"
        )).one()
        attempt_counts = dict(connection.execute(text(
            "SELECT task_id, attempt_count FROM research_tasks "
            "WHERE plan_id = '00000000-0000-4000-8000-000000000008'"
        )).all())
    assert {
        "execution_id",
        "execution_generation",
        "attempt_count",
    }.issubset(task_columns)
    assert {"execution_id", "execution_generation"}.issubset(attempt_columns)
    assert "ix_research_tasks_execution_owner" in task_indexes
    assert "uq_research_task_attempts_one_open" in attempt_indexes
    assert recovered_task == ("pending", None, None, 3)
    assert recovered_attempt == (
        "interrupted",
        True,
        "00000000-0000-0000-0000-000000000000",
        0,
    )
    assert attempt_counts == {"interrupted": 3, "no-history": 0}

    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with factory() as db:
        execution_id = "00000000-0000-4000-8000-000000000012"
        generation = claim_research_plan_execution(
            db,
            "execution-session",
            "00000000-0000-4000-8000-000000000008",
            1,
            execution_id,
        )
        assert generation == 2
        assert start_research_task(
            db,
            "execution-session",
            "00000000-0000-4000-8000-000000000008",
            "interrupted",
            execution_id,
            generation,
        )
        historical_attempt = begin_research_task_attempt(
            db,
            "execution-session",
            "00000000-0000-4000-8000-000000000008",
            "interrupted",
            "tavily",
            execution_id,
            generation,
        )
        assert historical_attempt.attempt_number == 4
        assert start_research_task(
            db,
            "execution-session",
            "00000000-0000-4000-8000-000000000008",
            "no-history",
            execution_id,
            generation,
        )
        new_task_attempt = begin_research_task_attempt(
            db,
            "execution-session",
            "00000000-0000-4000-8000-000000000008",
            "no-history",
            "tavily",
            execution_id,
            generation,
        )
        assert new_task_attempt.attempt_number == 1

    command.downgrade(config, "0007_research_tasks")
    task_columns_after_downgrade = {
        column["name"] for column in inspect(engine).get_columns("research_tasks")
    }
    attempt_columns_after_downgrade = {
        column["name"] for column in inspect(engine).get_columns("research_task_attempts")
    }
    with engine.connect() as connection:
        preserved_task = connection.execute(text(
            "SELECT task_id, status FROM research_tasks WHERE plan_id = "
            "'00000000-0000-4000-8000-000000000008' AND task_id = 'interrupted'"
        )).one()
        preserved_attempt = connection.execute(text(
            "SELECT attempt_number, status, outcome_unknown FROM research_task_attempts "
            "WHERE task_id = 'interrupted' AND attempt_number = 1"
        )).one()
        preserved_agent_run = connection.execute(text(
            "SELECT output FROM agent_runs WHERE conversation_id = :conversation_id"
        ), {"conversation_id": conversation_id}).scalar_one()
    assert "execution_id" not in task_columns_after_downgrade
    assert "execution_generation" not in task_columns_after_downgrade
    assert "attempt_count" not in task_columns_after_downgrade
    assert "execution_id" not in attempt_columns_after_downgrade
    assert "execution_generation" not in attempt_columns_after_downgrade
    assert preserved_task == ("interrupted", "running")
    assert preserved_attempt == (1, "interrupted", 1)
    assert preserved_agent_run == "retained run"

    command.upgrade(config, "head")
    task_indexes_after_reupgrade = {
        index["name"] for index in inspect(engine).get_indexes("research_tasks")
    }
    attempt_indexes_after_reupgrade = {
        index["name"] for index in inspect(engine).get_indexes("research_task_attempts")
    }
    assert "ix_research_tasks_execution_owner" in task_indexes_after_reupgrade
    assert "uq_research_task_attempts_one_open" in attempt_indexes_after_reupgrade
    with engine.connect() as connection:
        retained_after_reupgrade = connection.execute(text(
            "SELECT rt.status, rta.status, rta.outcome_unknown "
            "FROM research_tasks rt JOIN research_task_attempts rta "
            "ON rta.session_id = rt.session_id AND rta.plan_id = rt.plan_id "
            "AND rta.task_id = rt.task_id WHERE rt.task_id = 'interrupted' "
            "AND rta.attempt_number = 1"
        )).one()
    assert retained_after_reupgrade == ("pending", "interrupted", 1)

    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO research_task_attempts "
            "(session_id, plan_id, task_id, attempt_number, execution_id, "
            "execution_generation, provider, status) "
            "VALUES ('execution-session', '00000000-0000-4000-8000-000000000008', "
            "'no-history', 2, '00000000-0000-4000-8000-000000000010', "
            "2, 'tavily', 'started')"
        ))
    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO research_task_attempts "
                "(session_id, plan_id, task_id, attempt_number, execution_id, "
                "execution_generation, provider, status) "
                "VALUES ('execution-session', '00000000-0000-4000-8000-000000000008', "
                "'no-history', 3, '00000000-0000-4000-8000-000000000011', "
                "2, 'tavily', 'started')"
            ))
    engine.dispose()


def _insert_legacy_review_plan(connection, plan_id, conversation_id, project_id):
    connection.execute(text(
        "INSERT INTO research_plans "
        "(id, session_id, conversation_id, project_id, title, summary, "
        "version, status, content_digest, execution_generation) "
        "VALUES (:id, 'plan-session', :conversation_id, :project_id, "
        "'Existing plan', 'Existing summary', 1, 'draft', :digest, 0)"
    ), {
        "id": plan_id,
        "conversation_id": conversation_id,
        "project_id": project_id,
        "digest": "a" * 64,
    })


def _create_pre_generation_metadata_database(database_url, config, plan_count=1):
    command.upgrade(config, "0008_research_exec_integrity")
    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('plan-session', 'Research', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_id = connection.execute(text(
            "SELECT id FROM projects WHERE session_id = 'plan-session'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('Existing question', 'plan-session', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": project_id})
        conversation_id = connection.execute(text(
            "SELECT id FROM conversations WHERE session_id = 'plan-session'"
        )).scalar_one()
        for index in range(plan_count):
            _insert_legacy_review_plan(
                connection,
                f"00000000-0000-4000-8000-00000000010{index}",
                conversation_id,
                project_id,
            )
    return engine, conversation_id


def test_plan_generation_migration_preserves_rows_and_reupgrades(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "plan_generation.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = get_alembic_config()
    engine, conversation_id = _create_pre_generation_metadata_database(
        database_url,
        config,
    )

    command.upgrade(config, "head")
    columns = {
        column["name"] for column in inspect(engine).get_columns("research_plans")
    }
    indexes = {
        index["name"] for index in inspect(engine).get_indexes("research_plans")
    }
    with engine.connect() as connection:
        migrated = connection.execute(text(
            "SELECT id, conversation_id, generation_request_id, "
            "generation_fallback, fallback_reason FROM research_plans"
        )).one()
    assert {
        "generation_request_id",
        "generation_fallback",
        "fallback_reason",
    }.issubset(columns)
    assert "uq_research_plans_session_generation_request" in {
        constraint["name"] for constraint in inspect(engine).get_unique_constraints("research_plans")
    }
    assert "uq_research_plans_one_active_review_per_conversation" in indexes
    assert "uq_research_plans_generation_request_global" in indexes
    assert migrated == (
        "00000000-0000-4000-8000-000000000100",
        conversation_id,
        None,
        0,
        None,
    )

    command.downgrade(config, "0008_research_exec_integrity")
    columns_after_downgrade = {
        column["name"] for column in inspect(engine).get_columns("research_plans")
    }
    with engine.connect() as connection:
        retained = connection.execute(text(
            "SELECT id, conversation_id, title FROM research_plans"
        )).one()
    assert "generation_request_id" not in columns_after_downgrade
    assert "uq_research_plans_generation_request_global" not in {
        index["name"] for index in inspect(engine).get_indexes("research_plans")
    }
    assert retained == (
        "00000000-0000-4000-8000-000000000100",
        conversation_id,
        "Existing plan",
    )

    command.upgrade(config, "head")
    with engine.connect() as connection:
        reupgraded = connection.execute(text(
            "SELECT id, generation_fallback, fallback_reason FROM research_plans"
        )).one()
    assert reupgraded == (
        "00000000-0000-4000-8000-000000000100",
        0,
        None,
    )
    assert "uq_research_plans_generation_request_global" in {
        index["name"] for index in inspect(engine).get_indexes("research_plans")
    }
    engine.dispose()


def test_global_generation_request_index_rejects_cross_session_duplicates(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "global_request_key.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = get_alembic_config()
    engine, conversation_id = _create_pre_generation_metadata_database(
        database_url,
        config,
    )
    command.upgrade(config, "head")
    request_id = "123e4567-e89b-42d3-a456-426614174030"

    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE research_plans SET generation_request_id = :request_id "
                "WHERE conversation_id = :conversation_id"
            ),
            {"request_id": request_id, "conversation_id": conversation_id},
        )
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('other-session', 'Other project', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_id = connection.execute(text(
            "SELECT id FROM projects WHERE session_id = 'other-session'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('Other question', 'other-session', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": project_id})
        other_conversation_id = connection.execute(text(
            "SELECT id FROM conversations WHERE session_id = 'other-session'"
        )).scalar_one()

    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO research_plans "
                "(id, session_id, conversation_id, project_id, title, summary, "
                "version, status, content_digest, execution_generation, "
                "generation_request_id, generation_fallback, fallback_reason) "
                "VALUES ('00000000-0000-4000-8000-000000000130', "
                "'other-session', :conversation_id, :project_id, 'Other plan', "
                "'Other summary', 1, 'failed', :digest, 0, :request_id, 0, NULL)"
            ), {
                "conversation_id": other_conversation_id,
                "project_id": project_id,
                "digest": "b" * 64,
                "request_id": request_id,
            })

    with engine.connect() as connection:
        persisted = connection.execute(text(
            "SELECT COUNT(*) FROM research_plans "
            "WHERE generation_request_id = :request_id"
        ), {"request_id": request_id}).scalar_one()
    assert persisted == 1
    engine.dispose()


def test_global_request_key_migration_refuses_duplicates_without_data_loss(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "duplicate_global_request_key.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = get_alembic_config()
    engine, conversation_id = _create_pre_generation_metadata_database(
        database_url,
        config,
    )
    command.upgrade(config, "0009_plan_generation_integrity")
    request_id = "123e4567-e89b-42d3-a456-426614174031"

    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE research_plans SET generation_request_id = :request_id "
                "WHERE conversation_id = :conversation_id"
            ),
            {"request_id": request_id, "conversation_id": conversation_id},
        )
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('other-session', 'Other project', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_id = connection.execute(text(
            "SELECT id FROM projects WHERE session_id = 'other-session'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('Other question', 'other-session', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": project_id})
        other_conversation_id = connection.execute(text(
            "SELECT id FROM conversations WHERE session_id = 'other-session'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO research_plans "
            "(id, session_id, conversation_id, project_id, title, summary, "
            "version, status, content_digest, execution_generation, "
            "generation_request_id, generation_fallback, fallback_reason) "
            "VALUES ('00000000-0000-4000-8000-000000000131', "
            "'other-session', :conversation_id, :project_id, 'Other plan', "
            "'Other summary', 1, 'failed', :digest, 0, :request_id, 0, NULL)"
        ), {
            "conversation_id": other_conversation_id,
            "project_id": project_id,
            "digest": "b" * 64,
            "request_id": request_id,
        })

    with pytest.raises(RuntimeError, match="globally unique"):
        command.upgrade(config, "head")

    with engine.connect() as connection:
        duplicate_rows = connection.execute(text(
            "SELECT id FROM research_plans WHERE generation_request_id = :request_id "
            "ORDER BY id"
        ), {"request_id": request_id}).scalars().all()
        revision = connection.execute(text(
            "SELECT version_num FROM alembic_version"
        )).scalar_one()
    indexes = {
        index["name"] for index in inspect(engine).get_indexes("research_plans")
    }

    assert duplicate_rows == [
        "00000000-0000-4000-8000-000000000100",
        "00000000-0000-4000-8000-000000000131",
    ]
    assert revision == "0009_plan_generation_integrity"
    assert "uq_research_plans_generation_request_global" not in indexes
    engine.dispose()


def test_plan_generation_migration_refuses_duplicate_active_review_plans(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "duplicate_review_plans.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = get_alembic_config()
    engine, _ = _create_pre_generation_metadata_database(
        database_url,
        config,
        plan_count=2,
    )

    with pytest.raises(RuntimeError, match="duplicate active plans"):
        command.upgrade(config, "head")

    columns = {
        column["name"] for column in inspect(engine).get_columns("research_plans")
    }
    with engine.connect() as connection:
        count = connection.execute(text(
            "SELECT COUNT(*) FROM research_plans"
        )).scalar_one()
        revision = connection.execute(text(
            "SELECT version_num FROM alembic_version"
        )).scalar_one()
    assert count == 2
    assert revision == "0008_research_exec_integrity"
    assert "generation_request_id" not in columns
    engine.dispose()


def test_case_insensitive_request_key_migration_refuses_duplicates_without_data_loss(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "duplicate_case_insensitive_key.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = get_alembic_config()

    command.upgrade(config, "0010_global_generation_request_uniqueness")
    engine = create_engine(database_url)

    request_id_lower = "123e4567-e89b-42d3-a456-426614174099"
    request_id_upper = request_id_lower.upper()

    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('session-1', 'Project 1', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_1_id = connection.execute(text(
            "SELECT id FROM projects WHERE session_id = 'session-1'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('Query 1', 'session-1', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": project_1_id})
        conv_1_id = connection.execute(text(
            "SELECT id FROM conversations WHERE session_id = 'session-1'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO research_plans "
            "(id, session_id, conversation_id, project_id, title, summary, "
            "version, status, content_digest, execution_generation, "
            "generation_request_id, generation_fallback, fallback_reason) "
            "VALUES ('00000000-0000-4000-8000-000000000201', "
            "'session-1', :conversation_id, :project_id, 'Plan 1', "
            "'Summary 1', 1, 'draft', :digest, 0, :request_id, 0, NULL)"
        ), {
            "conversation_id": conv_1_id,
            "project_id": project_1_id,
            "digest": "1" * 64,
            "request_id": request_id_lower,
        })

        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('session-2', 'Project 2', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_2_id = connection.execute(text(
            "SELECT id FROM projects WHERE session_id = 'session-2'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('Query 2', 'session-2', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": project_2_id})
        conv_2_id = connection.execute(text(
            "SELECT id FROM conversations WHERE session_id = 'session-2'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO research_plans "
            "(id, session_id, conversation_id, project_id, title, summary, "
            "version, status, content_digest, execution_generation, "
            "generation_request_id, generation_fallback, fallback_reason) "
            "VALUES ('00000000-0000-4000-8000-000000000202', "
            "'session-2', :conversation_id, :project_id, 'Plan 2', "
            "'Summary 2', 1, 'draft', :digest, 0, :request_id, 0, NULL)"
        ), {
            "conversation_id": conv_2_id,
            "project_id": project_2_id,
            "digest": "2" * 64,
            "request_id": request_id_upper,
        })

    with pytest.raises(RuntimeError, match="Cannot enforce case-insensitive globally unique plan-generation request identifiers"):
        command.upgrade(config, "head")

    with engine.connect() as connection:
        revision = connection.execute(text(
            "SELECT version_num FROM alembic_version"
        )).scalar_one()
        persisted = connection.execute(text(
            "SELECT id, generation_request_id FROM research_plans ORDER BY id"
        )).all()
        index_names = connection.execute(text(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        )).scalars().all()

    assert revision == "0010_global_generation_request_uniqueness"
    assert len(persisted) == 2
    assert persisted[0] == ("00000000-0000-4000-8000-000000000201", request_id_lower)
    assert persisted[1] == ("00000000-0000-4000-8000-000000000202", request_id_upper)
    assert "uq_research_plans_generation_request_case_insensitive" not in index_names
    engine.dispose()


def test_case_insensitive_request_key_migration_upgrade_downgrade_reupgrade(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "case_insensitive_upgrade_downgrade.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = get_alembic_config()

    command.upgrade(config, "0010_global_generation_request_uniqueness")
    engine = create_engine(database_url)

    request_id = "123e4567-e89b-42d3-a456-426614174090"
    plan_id = "00000000-0000-4000-8000-000000000301"

    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO projects (session_id, name, created_at, updated_at) "
            "VALUES ('upgrade-session', 'Upgrade Project', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))
        project_id = connection.execute(text(
            "SELECT id FROM projects WHERE session_id = 'upgrade-session'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO conversations (query, session_id, project_id, created_at) "
            "VALUES ('Upgrade Query', 'upgrade-session', :project_id, CURRENT_TIMESTAMP)"
        ), {"project_id": project_id})
        conversation_id = connection.execute(text(
            "SELECT id FROM conversations WHERE session_id = 'upgrade-session'"
        )).scalar_one()
        connection.execute(text(
            "INSERT INTO research_plans "
            "(id, session_id, conversation_id, project_id, title, summary, "
            "version, status, content_digest, execution_generation, "
            "generation_request_id, generation_fallback, fallback_reason) "
            "VALUES (:plan_id, 'upgrade-session', :conversation_id, :project_id, "
            "'Upgrade Plan', 'Upgrade Summary', 1, 'draft', :digest, 0, :request_id, 0, NULL)"
        ), {
            "plan_id": plan_id,
            "conversation_id": conversation_id,
            "project_id": project_id,
            "digest": "3" * 64,
            "request_id": request_id,
        })
        connection.execute(text(
            "INSERT INTO research_tasks "
            "(plan_id, task_id, session_id, position, objective, search_query, status, result_json) "
            "VALUES (:plan_id, 'task_1', 'upgrade-session', 0, 'Obj 1', 'query 1', 'completed', '{\"findings\": []}'), "
            "(:plan_id, 'task_2', 'upgrade-session', 1, 'Obj 2', 'query 2', 'pending', NULL)"
        ), {"plan_id": plan_id})
        connection.execute(text(
            "INSERT INTO research_task_dependencies "
            "(session_id, plan_id, task_id, depends_on_task_id) "
            "VALUES ('upgrade-session', :plan_id, 'task_2', 'task_1')"
        ), {"plan_id": plan_id})
        connection.execute(text(
            "INSERT INTO research_task_attempts "
            "(session_id, plan_id, task_id, attempt_number, provider, status, outcome_unknown, "
            "execution_id, execution_generation, started_at, completed_at) "
            "VALUES ('upgrade-session', :plan_id, 'task_1', 1, 'tavily', 'succeeded', 0, "
            "'exec-1', 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ), {"plan_id": plan_id})

    # Upgrade to 0011
    command.upgrade(config, "0011_case_insensitive_generation_request_uniqueness")

    with engine.connect() as connection:
        indexes_0011 = connection.execute(text(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        )).scalars().all()
        rev_0011 = connection.execute(text(
            "SELECT version_num FROM alembic_version"
        )).scalar_one()
    assert rev_0011 == "0011_case_insensitive_generation_request_uniqueness"
    assert "uq_research_plans_generation_request_case_insensitive" in indexes_0011

    # Verify case-insensitive uniqueness is actively enforced
    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO research_plans "
                "(id, session_id, conversation_id, project_id, title, summary, "
                "version, status, content_digest, execution_generation, "
                "generation_request_id, generation_fallback, fallback_reason) "
                "VALUES ('00000000-0000-4000-8000-000000000302', "
                "'other-session', :conversation_id, :project_id, 'Conflict Plan', "
                "'Conflict Summary', 1, 'draft', :digest, 0, :request_id_upper, 0, NULL)"
            ), {
                "conversation_id": conversation_id,
                "project_id": project_id,
                "digest": "4" * 64,
                "request_id_upper": request_id.upper(),
            })

    # Downgrade to 0010 (-1)
    command.downgrade(config, "-1")

    with engine.connect() as connection:
        rev_0010 = connection.execute(text(
            "SELECT version_num FROM alembic_version"
        )).scalar_one()
        indexes_0010 = connection.execute(text(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        )).scalars().all()
        plan_row = connection.execute(text(
            "SELECT id, title, generation_request_id FROM research_plans WHERE id = :plan_id"
        ), {"plan_id": plan_id}).one()
        task_rows = connection.execute(text(
            "SELECT task_id, status FROM research_tasks WHERE plan_id = :plan_id ORDER BY position"
        ), {"plan_id": plan_id}).all()
        dep_rows = connection.execute(text(
            "SELECT task_id, depends_on_task_id FROM research_task_dependencies WHERE plan_id = :plan_id"
        ), {"plan_id": plan_id}).all()
        attempt_rows = connection.execute(text(
            "SELECT task_id, attempt_number, status FROM research_task_attempts WHERE plan_id = :plan_id"
        ), {"plan_id": plan_id}).all()

    assert rev_0010 == "0010_global_generation_request_uniqueness"
    assert "uq_research_plans_generation_request_case_insensitive" not in indexes_0010
    assert plan_row == (plan_id, "Upgrade Plan", request_id)
    assert task_rows == [("task_1", "completed"), ("task_2", "pending")]
    assert dep_rows == [("task_2", "task_1")]
    assert attempt_rows == [("task_1", 1, "succeeded")]

    # Re-upgrade to 0011
    command.upgrade(config, "0011_case_insensitive_generation_request_uniqueness")

    with engine.connect() as connection:
        rev_reup = connection.execute(text(
            "SELECT version_num FROM alembic_version"
        )).scalar_one()
        indexes_reup = connection.execute(text(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        )).scalars().all()
        reup_plan = connection.execute(text(
            "SELECT id, title, generation_request_id FROM research_plans WHERE id = :plan_id"
        ), {"plan_id": plan_id}).one()
        reup_tasks = connection.execute(text(
            "SELECT task_id, status FROM research_tasks WHERE plan_id = :plan_id ORDER BY position"
        ), {"plan_id": plan_id}).all()
        reup_deps = connection.execute(text(
            "SELECT task_id, depends_on_task_id FROM research_task_dependencies WHERE plan_id = :plan_id"
        ), {"plan_id": plan_id}).all()
        reup_attempts = connection.execute(text(
            "SELECT task_id, attempt_number, status FROM research_task_attempts WHERE plan_id = :plan_id"
        ), {"plan_id": plan_id}).all()

    assert rev_reup == "0011_case_insensitive_generation_request_uniqueness"
    assert "uq_research_plans_generation_request_case_insensitive" in indexes_reup
    assert reup_plan == (plan_id, "Upgrade Plan", request_id)
    assert reup_tasks == [("task_1", "completed"), ("task_2", "pending")]
    assert reup_deps == [("task_2", "task_1")]
    assert reup_attempts == [("task_1", 1, "succeeded")]
    engine.dispose()


def test_usage_quota_ledger_migration_upgrade_and_downgrade(tmp_path, monkeypatch):
    """
    Tests migration 0017_usage_quota_ledger:
    - Upgrade to head creates usage_quota_records table, indexes, constraints
    - Records can be inserted and queried
    - Downgrade to 0016 drops usage_quota_records cleanly
    - Re-upgrade to head recreates table successfully
    """
    database_path = tmp_path / "quota_migration.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()

    # Upgrade to 0017
    command.upgrade(config, "0017_usage_quota_ledger")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        version = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert version == "0017_usage_quota_ledger"

        # Check table exists and can accept rows
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        assert "usage_quota_records" in tables

        columns = {col["name"] for col in inspector.get_columns("usage_quota_records")}
        expected_cols = {
            "id", "session_id", "execution_id", "provider", "operation",
            "resource_category", "reserved_amount", "actual_amount",
            "estimated_amount", "idempotency_key", "status", "created_at", "completed_at"
        }
        assert expected_cols.issubset(columns)

        # Insert a sample row
        connection.execute(text(
            "INSERT INTO usage_quota_records (id, session_id, provider, operation, resource_category, reserved_amount, status) "
            "VALUES ('uql_test1', 'sess_test', 'gemini', 'generate', 'request', 1, 'reserved')"
        ))
        connection.commit()

        row_count = connection.execute(text("SELECT count(*) FROM usage_quota_records")).scalar_one()
        assert row_count == 1

    # Downgrade to 0016
    command.downgrade(config, "0016_semantic_memory")

    with engine.connect() as connection:
        rev_down = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert rev_down == "0016_semantic_memory"

        inspector_down = inspect(engine)
        tables_down = inspector_down.get_table_names()
        assert "usage_quota_records" not in tables_down

    # Re-upgrade to 0017
    command.upgrade(config, "0017_usage_quota_ledger")

    with engine.connect() as connection:
        rev_reup = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert rev_reup == "0017_usage_quota_ledger"

        inspector_reup = inspect(engine)
        assert "usage_quota_records" in inspector_reup.get_table_names()

    engine.dispose()


def test_eval_benchmarks_migration_upgrade_and_downgrade(tmp_path, monkeypatch):
    """
    Tests migration 0018_eval_benchmarks:
    - Upgrade to head creates benchmark_runs table, indexes, constraints
    - Records can be inserted and queried
    - Downgrade to 0017 drops benchmark_runs cleanly
    - Re-upgrade to head recreates table successfully
    """
    database_path = tmp_path / "eval_migration.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    config = get_alembic_config()

    # Upgrade to head
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        version = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert version == "0018_eval_benchmarks"

        inspector = inspect(engine)
        tables = inspector.get_table_names()
        assert "benchmark_runs" in tables

        columns = {col["name"] for col in inspector.get_columns("benchmark_runs")}
        expected_cols = {
            "id", "session_id", "dataset_name", "dataset_version", "system_version",
            "status", "metrics_json", "case_results_json", "created_at", "completed_at"
        }
        assert expected_cols.issubset(columns)

        # Insert a sample row
        connection.execute(text(
            "INSERT INTO benchmark_runs (id, session_id, dataset_name, dataset_version, system_version, status, metrics_json, case_results_json) "
            "VALUES ('run_test1', 'sess_test', 'default_offline', '1.0.0', '1.0.0', 'completed', '{}', '[]')"
        ))
        connection.commit()

        row_count = connection.execute(text("SELECT count(*) FROM benchmark_runs")).scalar_one()
        assert row_count == 1

    # Downgrade to 0017
    command.downgrade(config, "0017_usage_quota_ledger")

    with engine.connect() as connection:
        rev_down = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert rev_down == "0017_usage_quota_ledger"

        inspector_down = inspect(engine)
        tables_down = inspector_down.get_table_names()
        assert "benchmark_runs" not in tables_down

    # Re-upgrade to head
    command.upgrade(config, "head")

    with engine.connect() as connection:
        rev_reup = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert rev_reup == "0018_eval_benchmarks"

        inspector_reup = inspect(engine)
        assert "benchmark_runs" in inspector_reup.get_table_names()

    engine.dispose()


def test_postgres_migration_head_matches_alembic_head():
    from alembic.script import ScriptDirectory
    from database.postgres import MIGRATION_HEAD

    script = ScriptDirectory.from_config(get_alembic_config())
    heads = script.get_heads()
    assert heads == [MIGRATION_HEAD]
