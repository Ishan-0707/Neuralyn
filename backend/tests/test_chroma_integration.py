from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import chromadb
import pytest

from memory.memory_manager import MemoryManager
from memory.memory_manager import MAX_MEMORY_TEXT_LENGTH
from memory.retrieval_engine import RetrievalEngine
from memory import retrieval_engine
from utils.config import settings


def test_real_chroma_filters_sessions_and_prunes_expired_memory(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="memory_test")
    now = datetime.now(timezone.utc)
    collection.add(
        ids=["current-a", "current-b", "other-session", "expired"],
        documents=["current a", "current b", "other", "old"],
        embeddings=[[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]],
        metadatas=[
            {"session_id": "session-a", "timestamp": now.isoformat(), "conversation_id": 1},
            {"session_id": "session-a", "timestamp": now.isoformat(), "conversation_id": 2},
            {"session_id": "session-b", "timestamp": now.isoformat(), "conversation_id": 3},
            {"session_id": "session-a", "timestamp": (now - timedelta(days=500)).isoformat(), "conversation_id": 4},
        ],
    )

    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.collection = collection
    engine.relevance_threshold = 2.0
    engine._create_embedding = lambda text: [1.0, 0.0]

    results = engine.search("question", session_id="session-a", top_k=5)
    listed = engine.list_for_session("session-a")
    deleted_id = engine.delete_memory("current-a", "session-a")
    still_owned = engine.collection.get(ids=["current-a"], where={"session_id": "session-a"}, include=[])
    still_other = engine.collection.get(ids=["other-session"], where={"session_id": "session-b"}, include=[])

    assert {item["id"] for item in results} == {"current-a", "current-b"}
    assert {item["id"] for item in listed} == {"current-a", "current-b"}
    assert deleted_id == 1
    assert still_owned["ids"] == []
    assert still_other["ids"] == ["other-session"]


def test_conversation_memory_upsert_is_idempotent_and_survives_reopen(tmp_path, monkeypatch):
    class FakeEmbeddingModel:
        def __init__(self, model_name):
            pass

        def encode(self, text, normalize_embeddings):
            return type("Embedding", (), {"tolist": lambda self: [1.0, 0.0]})()

    chroma_path = tmp_path / "persistent-chroma"
    monkeypatch.setattr(settings, "CHROMA_PATH", str(chroma_path))
    monkeypatch.setattr(retrieval_engine, "SentenceTransformer", FakeEmbeddingModel)

    manager = MemoryManager()
    created_at = datetime.now(timezone.utc).replace(microsecond=0)
    first = manager.save_memory("query", "answer", "session-a", 42, timestamp=created_at)
    second = manager.save_memory("query", "answer", "session-a", 42, timestamp=created_at)

    assert first["id"] == second["id"] == "conversation-42"
    assert manager.get_memory_count("session-a") == 1
    stored = manager.retrieval_engine.collection.get(
        ids=["conversation-42"], include=["metadatas"]
    )["metadatas"][0]
    assert stored["timestamp"] == created_at.isoformat()
    assert stored["timestamp_epoch"] == created_at.timestamp()

    reopened = MemoryManager()
    listed = reopened.list_memories("session-a")
    assert len(listed) == 1
    assert listed[0]["id"] == "conversation-42"
    assert listed[0]["conversation_id"] == 42

    restart_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import chromadb,sys; c=chromadb.PersistentClient(path=sys.argv[1]); "
            "r=c.get_or_create_collection(name='neuralyn_memory').get(" 
            "where={'session_id':'session-a'},include=['metadatas']); "
            "print(len(r['ids']),r['ids'][0])",
            str(chroma_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert restart_probe.returncode == 0, restart_probe.stderr
    assert restart_probe.stdout.strip() == "1 conversation-42"


def test_concurrent_upserts_for_same_conversation_keep_one_memory(tmp_path, monkeypatch):
    class FakeEmbeddingModel:
        def __init__(self, model_name):
            pass

        def encode(self, text, normalize_embeddings):
            return type("Embedding", (), {"tolist": lambda self: [0.0, 1.0]})()

    monkeypatch.setattr(settings, "CHROMA_PATH", str(tmp_path / "parallel-chroma"))
    monkeypatch.setattr(retrieval_engine, "SentenceTransformer", FakeEmbeddingModel)
    manager = MemoryManager()

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(
            lambda _: manager.save_memory("same query", "same answer", "session-a", 99),
            range(8),
        ))

    assert {result["id"] for result in results} == {"conversation-99"}
    assert manager.get_memory_count("session-a") == 1


def test_concurrent_retrievals_remain_session_scoped(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "parallel-retrieval"))
    collection = client.get_or_create_collection(name="session_retrieval")
    collection.add(
        ids=["a-memory", "b-memory"],
        documents=["session a text", "session b text"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadatas=[
            {"session_id": "session-a", "timestamp_epoch": datetime.now(timezone.utc).timestamp()},
            {"session_id": "session-b", "timestamp_epoch": datetime.now(timezone.utc).timestamp()},
        ],
    )
    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.collection = collection
    engine.relevance_threshold = 2.0
    engine._create_embedding = lambda query: [1.0, 0.0]

    def retrieve(session_id):
        return engine.search("query", session_id=session_id, top_k=5)

    with ThreadPoolExecutor(max_workers=2) as executor:
        session_a, session_b = list(executor.map(retrieve, ["session-a", "session-b"]))

    assert {item["id"] for item in session_a} == {"a-memory"}
    assert {item["id"] for item in session_b} == {"b-memory"}


def test_malformed_chroma_metadata_is_skipped_without_losing_session_filter():
    class Collection:
        def get(self, **kwargs):
            return {"ids": [], "metadatas": []}

        def count(self):
            return 3

        def query(self, **kwargs):
            self.where = kwargs["where"]
            return {
                "ids": [["valid", "missing-meta", "other-session"]],
                "documents": [["valid text", "bad metadata text", "private text"]],
                "metadatas": [[
                    {"session_id": "session-a"}, None, {"session_id": "session-b"},
                ]],
                "distances": [[0.1, 0.2, 0.3]],
            }

    collection = Collection()
    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.collection = collection
    engine.relevance_threshold = 1.0
    engine._create_embedding = lambda query: [1.0, 0.0]

    results = engine.search("query", session_id="session-a", top_k=5)

    assert [item["id"] for item in results] == ["valid"]
    assert collection.where == {"session_id": "session-a"}


def test_failed_or_partial_chroma_records_are_not_retrieved_and_are_pruned():
    class Collection:
        deleted = []

        def get(self, **kwargs):
            return {
                "ids": ["failed", "partial", "successful"],
                "metadatas": [
                    {"session_id": "session-a", "pipeline_status": "failed"},
                    {"session_id": "session-a", "pipeline_status": "partial"},
                    {"session_id": "session-a"},
                ],
            }

        def delete(self, ids):
            self.deleted.extend(ids)

        def count(self):
            return 3

        def query(self, **kwargs):
            return {
                "ids": [["failed", "partial", "successful"]],
                "documents": [["bad", "partial", "good"]],
                "metadatas": [[
                    {"session_id": "session-a", "pipeline_status": "failed"},
                    {"session_id": "session-a", "pipeline_status": "partial"},
                    {"session_id": "session-a"},
                ]],
                "distances": [[0.1, 0.2, 0.3]],
            }

    collection = Collection()
    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.collection = collection
    engine.relevance_threshold = 1.0
    engine._create_embedding = lambda query: [1.0, 0.0]

    results = engine.search("query", session_id="session-a", top_k=5)

    assert [item["id"] for item in results] == ["successful"]
    assert set(collection.deleted) == {"failed", "partial"}
    assert engine.count("session-a") == 1


def test_retrieval_order_and_count_are_bounded():
    class Collection:
        def get(self, **kwargs):
            return {"ids": [], "metadatas": []}

        def count(self):
            return 100

        def query(self, **kwargs):
            self.n_results = kwargs["n_results"]
            ids = [f"memory-{index:02d}" for index in range(25)]
            return {
                "ids": [ids],
                "documents": [[f"text-{index}" for index in range(25)]],
                "metadatas": [[{"session_id": "session-a"} for _ in ids]],
                "distances": [[float(25 - index) for index in range(25)]],
            }

    collection = Collection()
    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.collection = collection
    engine.relevance_threshold = 100.0
    engine._create_embedding = lambda query: [1.0, 0.0]

    results = engine.search("query", session_id="session-a", top_k=1000)

    assert len(results) == 20
    assert collection.n_results == 80
    assert results[0]["id"] == "memory-24"


def test_memory_write_bounds_embedding_text_and_stores_safe_metadata():
    class CaptureEngine:
        def add_memory(self, memory_id, text, metadata, session_id):
            self.values = (memory_id, text, {**metadata, "session_id": session_id}, session_id)

    manager = MemoryManager.__new__(MemoryManager)
    manager.retrieval_engine = CaptureEngine()

    manager.save_memory(
        "query" * 1000,
        "answer" * 10000,
        "session-a",
        123,
    )
    memory_id, text, metadata, session_id = manager.retrieval_engine.values

    assert memory_id == "conversation-123"
    assert len(text) == MAX_MEMORY_TEXT_LENGTH
    assert session_id == "session-a"
    assert metadata["session_id"] == "session-a"
    assert metadata["conversation_id"] == 123
    assert metadata["pipeline_status"] == "success"
    assert isinstance(metadata["timestamp"], str)
    assert isinstance(metadata["timestamp_epoch"], float)
    assert "provider_error" not in metadata
    assert "source_ids" not in metadata