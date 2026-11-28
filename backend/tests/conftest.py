import os
import sys
from pathlib import Path

os.environ["DATABASE_URL"] = "postgresql+psycopg://test:test@localhost/neuralyn_test"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from database.models import AgentRun, Conversation, Project
from database.postgres import Base, get_db
import database.ledger_models  # noqa: F401 — registers ledger tables with Base.metadata
from main import app
from api.session import issue_session_token


_CACHED_EMBEDDER = None


@pytest.fixture(autouse=True)
def isolated_chroma_storage(tmp_path, monkeypatch):
    """Isolate ChromaDB vector storage per test so tests never touch production data/chroma."""
    global _CACHED_EMBEDDER
    from services.semantic_memory_service import default_semantic_memory_service
    from utils.config import settings

    chroma_dir = tmp_path / "chroma_test_store"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "CHROMA_PATH", str(chroma_dir))
    if default_semantic_memory_service._retrieval_engine is not None and _CACHED_EMBEDDER is None:
        _CACHED_EMBEDDER = default_semantic_memory_service._retrieval_engine.embedding_model
    default_semantic_memory_service._retrieval_engine = None
    if _CACHED_EMBEDDER is not None:
        # Pre-seed only the embedder on lazy init without touching disk persistence
        orig_prop = type(default_semantic_memory_service).retrieval_engine
        def _fast_engine(self):
            eng = orig_prop.fget(self)
            if eng.embedding_model is None:
                eng.embedding_model = _CACHED_EMBEDDER
            return eng
        monkeypatch.setattr(type(default_semantic_memory_service), "retrieval_engine", property(_fast_engine))
    yield
    if default_semantic_memory_service._retrieval_engine is not None:
        if default_semantic_memory_service._retrieval_engine.embedding_model is not None:
            _CACHED_EMBEDDER = default_semantic_memory_service._retrieval_engine.embedding_model
        default_semantic_memory_service._retrieval_engine = None


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture
def client(db_session):
    def override_database():
        yield db_session

    app.dependency_overrides[get_db] = override_database
    test_client = TestClient(app)
    yield test_client
    test_client.close()
    app.dependency_overrides.clear()


@pytest.fixture
def sample_conversation(db_session):
    project = Project(
        session_id="11111111-1111-4111-8111-111111111111",
        name="General Research",
    )
    db_session.add(project)
    db_session.flush()
    conversation = Conversation(
        session_id="11111111-1111-4111-8111-111111111111",
        project_id=project.id,
        query="A testable question",
        final_answer="An evidence-based answer.",
        confidence=0.72,
        consensus_score=0.72,
    )
    db_session.add(conversation)
    db_session.flush()
    db_session.add(AgentRun(
        conversation_id=conversation.id,
        agent_name="Research Agent",
        status="partial",
        output="Evidence summary",
        confidence=0.7,
        execution_time=0.25,
        sources=[{"title": "Source", "url": "https://example.test"}],
        metadata_json={},
    ))
    db_session.commit()
    return conversation


@pytest.fixture
def session_identity():
    session_id = "11111111-1111-4111-8111-111111111111"
    token, _, _ = issue_session_token(session_id)
    return session_id, {"Authorization": f"Bearer {token}"}