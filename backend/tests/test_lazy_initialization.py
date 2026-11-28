from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from threading import Lock
from time import sleep
from pathlib import Path

import pytest

from memory import retrieval_engine
from database import postgres
from services.chat_service import ChatService
from tools import web_search


def run_concurrently(operation, workers=12):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda _: operation(), range(workers)))


def test_chat_service_initializes_singletons_once(monkeypatch):
    from orchestrator import orchestrator as orchestrator_module
    from memory import memory_manager as memory_module

    for module, symbol, factory_name in (
        (orchestrator_module, "Orchestrator", "orchestrator"),
        (memory_module, "MemoryManager", "memory"),
    ):
        created = []
        created_lock = Lock()

        def factory():
            sleep(0.02)
            instance = object()
            with created_lock:
                created.append(instance)
            return instance

        monkeypatch.setattr(module, symbol, factory)
        service = ChatService()
        getter = service._get_orchestrator if factory_name == "orchestrator" else service._get_memory_manager

        results = run_concurrently(getter)

        assert len(created) == 1
        assert all(result is created[0] for result in results)


def test_web_search_client_initializes_once_concurrently(monkeypatch):
    created = []
    created_lock = Lock()

    class FakeTavilyClient:
        def __init__(self, api_key):
            sleep(0.02)
            with created_lock:
                created.append(self)

    monkeypatch.setenv("TAVILY_API_KEY", "test-only")
    monkeypatch.setattr(web_search, "TavilyClient", FakeTavilyClient)
    client = web_search.WebSearchClient()

    results = run_concurrently(client._get_client)

    assert len(created) == 1
    assert all(result is created[0] for result in results)


def test_embedding_model_loads_once_concurrently(monkeypatch):
    created = []
    created_lock = Lock()

    class FakeEmbeddingModel:
        def __init__(self, model_name):
            sleep(0.02)
            with created_lock:
                created.append(self)

        def encode(self, text, normalize_embeddings):
            return type("Embedding", (), {"tolist": lambda self: [0.5, 0.5]})()

    monkeypatch.setattr(retrieval_engine, "SentenceTransformer", FakeEmbeddingModel)
    engine = retrieval_engine.RetrievalEngine.__new__(retrieval_engine.RetrievalEngine)
    engine.embedding_model = None
    engine._embedding_initialization_lock = Lock()

    embeddings = run_concurrently(lambda: engine._create_embedding("same input"))

    assert len(created) == 1
    assert embeddings == [[0.5, 0.5]] * 12


def test_database_dependency_closes_session_on_request_cleanup(monkeypatch):
    class FakeSession:
        closed = False

        def close(self):
            self.closed = True

    session = FakeSession()
    monkeypatch.setattr(postgres, "SessionLocal", lambda: session)

    dependency = postgres.get_db()
    assert next(dependency) is session
    dependency.close()

    assert session.closed


def test_production_requires_absolute_chroma_path(tmp_path):
    workspace = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.update({
        "ENVIRONMENT": "production",
        "GEMINI_API_KEY": "test-only-gemini",
        "TAVILY_API_KEY": "test-only-tavily",
        "FRONTEND_ORIGINS": "https://app.example.test",
        "SESSION_SIGNING_KEY": "test-only-stable-signing-key-for-config",
        "CHROMA_PATH": "data/chroma",
    })
    relative = subprocess.run(
        [sys.executable, "-c", "import utils.config"],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert relative.returncode != 0
    assert "CHROMA_PATH must be an absolute persistent path" in relative.stderr

    environment["CHROMA_PATH"] = str(tmp_path / "durable" / "chroma")
    absolute = subprocess.run(
        [sys.executable, "-c", "from utils.config import settings; assert settings.CHROMA_PATH"],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert absolute.returncode == 0, absolute.stderr


@pytest.mark.parametrize(
    ("setting", "value", "expected_error"),
    [
        ("ENVIRONMENT", "prod", "ENVIRONMENT must be either development or production"),
        ("GEMINI_API_KEY", "", "GEMINI_API_KEY is required in production"),
        ("TAVILY_API_KEY", "", "TAVILY_API_KEY is required in production"),
        ("SESSION_SIGNING_KEY", "", "SESSION_SIGNING_KEY is required in production"),
        ("SESSION_SIGNING_KEY", "short", "SESSION_SIGNING_KEY must be at least 32 characters in production"),
        ("FRONTEND_ORIGINS", "", "FRONTEND_ORIGINS must be explicitly configured in production"),
        ("FRONTEND_ORIGINS", ",,", "FRONTEND_ORIGINS must be explicitly configured in production"),
        ("FRONTEND_ORIGINS", "*", "Wildcard CORS origins are not allowed in production"),
        ("FRONTEND_ORIGINS", "https://app.example.test/path", "FRONTEND_ORIGINS entries must be exact http(s) origins"),
        ("FRONTEND_ORIGINS", "https://user@app.example.test", "FRONTEND_ORIGINS entries must be exact http(s) origins"),
        ("FRONTEND_ORIGINS", "https://*.example.test", "FRONTEND_ORIGINS entries must be exact http(s) origins"),
    ],
)
def test_production_provider_and_cors_settings_fail_closed(setting, value, expected_error, tmp_path):
    workspace = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.update({
        "ENVIRONMENT": "production",
        "GEMINI_API_KEY": "test-only-gemini",
        "TAVILY_API_KEY": "test-only-tavily",
        "FRONTEND_ORIGINS": "https://app.example.test",
        "SESSION_SIGNING_KEY": "test-only-stable-signing-key-for-config",
        "CHROMA_PATH": str(tmp_path / "persistent-chroma"),
        setting: value,
    })

    result = subprocess.run(
        [sys.executable, "-c", "import utils.config"],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert expected_error in result.stderr


def test_production_disables_interactive_api_docs(tmp_path):
    workspace = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.update({
        "ENVIRONMENT": "production",
        "GEMINI_API_KEY": "test-only-gemini",
        "TAVILY_API_KEY": "test-only-tavily",
        "FRONTEND_ORIGINS": "https://app.example.test",
        "SESSION_SIGNING_KEY": "test-only-stable-signing-key-for-config",
        "CHROMA_PATH": str(tmp_path / "persistent-chroma"),
        "DATABASE_URL": "postgresql+psycopg://test:test@127.0.0.1/neuralyn_test",
    })
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from main import app; print(app.docs_url,app.redoc_url,app.openapi_url)",
        ],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "None None None"