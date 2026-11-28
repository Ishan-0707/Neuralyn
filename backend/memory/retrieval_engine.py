"""
=========================================
Neuralyn AI
retrieval_engine.py

Semantic retrieval from ChromaDB.

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from threading import Lock

from utils.logger import logger
from utils.config import settings
from utils.request_budget import ensure_time_remaining


MAX_MEMORY_RESULTS = 20
SentenceTransformer = None


def _query_column(results: dict, key: str) -> list:
    values = results.get(key)
    if not isinstance(values, list) or not values:
        return []
    first = values[0]
    return first if isinstance(first, list) else []


class RetrievalEngine:

    def __init__(self):

        logger.info(
            "========== Initializing Retrieval Engine =========="
        )

        import chromadb

        if getattr(settings, "CHROMA_API_KEY", None):
            cloud_kwargs = {"api_key": settings.CHROMA_API_KEY}
            if getattr(settings, "CHROMA_TENANT", None):
                cloud_kwargs["tenant"] = settings.CHROMA_TENANT
            if getattr(settings, "CHROMA_DATABASE", None):
                cloud_kwargs["database"] = settings.CHROMA_DATABASE
            self.client = chromadb.CloudClient(**cloud_kwargs)
            self.persist_directory = None
        elif getattr(settings, "CHROMA_SERVER_HOST", None):
            self.client = chromadb.HttpClient(
                host=settings.CHROMA_SERVER_HOST,
                port=getattr(settings, "CHROMA_SERVER_PORT", 8000),
                ssl=getattr(settings, "CHROMA_SERVER_SSL", True),
            )
            self.persist_directory = None
        else:
            self.persist_directory = Path(settings.CHROMA_PATH).expanduser().resolve()
            self.persist_directory.mkdir(
                parents=True,
                exist_ok=True
            )
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory)
            )

        self.embedding_model = None
        self._embedding_initialization_lock = Lock()

        # Conversation memory collection
        self.collection = self.client.get_or_create_collection(
            name="neuralyn_memory"
        )

        # Maximum ChromaDB distance considered relevant
        self.relevance_threshold = settings.CHROMA_RELEVANCE_THRESHOLD

        logger.info(
            "Retrieval Engine Initialized Successfully"
        )

    def _create_embedding(
        self,
        text: str
    ):

        if self.embedding_model is None:
            with self._embedding_initialization_lock:
                if self.embedding_model is None:
                    model_cls = SentenceTransformer
                    if model_cls is None:
                        from sentence_transformers import SentenceTransformer as _SentenceTransformer
                        model_cls = _SentenceTransformer

                    self.embedding_model = model_cls(
                        "all-MiniLM-L6-v2"
                    )

        embedding = self.embedding_model.encode(
            text,
            normalize_embeddings=True
        )

        return embedding.tolist()

    def add_memory(
        self,
        memory_id: str,
        text: str,
        metadata: dict,
        session_id: str
    ):

        if not text.strip():

            logger.warning(
                "Empty memory was not stored."
            )

            return

        embedding = self._create_embedding(
            text
        )

        self.collection.upsert(
            ids=[memory_id],
            documents=[text],
            embeddings=[embedding],
            metadatas=[{**metadata, "session_id": session_id}]
        )

        logger.info(
            f"Memory stored in ChromaDB | ID={memory_id}"
        )

    def search(
        self,
        query: str,
        session_id: str,
        top_k: int = settings.CHROMA_TOP_K
    ):

        if not isinstance(query, str) or not query.strip():

            return []

        top_k = min(max(int(top_k), 0), MAX_MEMORY_RESULTS)
        if top_k == 0:
            return []

        self.prune_expired(session_id)
        total_memories = self.collection.count()

        if total_memories == 0:

            logger.info(
                "No memories available for retrieval."
            )

            return []

        top_k = min(
            top_k,
            total_memories
        )

        query_embedding = self._create_embedding(
            query
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k * 4, total_memories),
            where={"session_id": session_id},
        )

        memories = []

        documents = _query_column(results, "documents")
        metadatas = _query_column(results, "metadatas")
        distances = _query_column(results, "distances")
        ids = _query_column(results, "ids")

        for index, memory_id in enumerate(ids):
            if index >= len(documents) or not isinstance(documents[index], str):
                continue
            metadata = metadatas[index] if index < len(metadatas) else None
            if not isinstance(metadata, dict) or metadata.get("session_id") != session_id:
                continue
            if metadata.get("pipeline_status", "success") != "success":
                continue
            if not self._is_recent(metadata):
                continue

            distance = distances[index] if index < len(distances) else None
            if not isinstance(distance, (int, float)) or not isfinite(distance):
                distance = None

            # =========================================
            # Relevance Filtering
            # =========================================

            if distance is not None and distance > self.relevance_threshold:

                logger.info("Memory %s filtered out by relevance (distance=%s).", index + 1, distance)

                continue

            memory = {
                "id": memory_id,
                "text": documents[index],
                "metadata": metadata,
                "distance": distance
            }

            memories.append(
                memory
            )

            logger.info("Memory %s accepted (distance=%s).", index + 1, distance)

        memories.sort(key=lambda item: (
            item["distance"] if item["distance"] is not None else float("inf"),
            item["id"],
        ))

        logger.info(
            f"Retrieved {len(memories)} relevant memories "
            f"after relevance filtering."
        )

        return memories[:top_k]

    def list_for_session(self, session_id: str, limit: int = 100):
        limit = min(max(int(limit), 0), 100)
        if limit == 0:
            return []
        self.prune_expired(session_id)
        results = self.collection.get(
            where={"session_id": session_id},
            limit=limit,
            include=["documents", "metadatas"]
        )
        memories = []
        ids = results.get("ids")
        metadatas = results.get("metadatas")
        documents = results.get("documents")
        if not isinstance(ids, list):
            return memories
        for index, memory_id in enumerate(ids):
            metadata = metadatas[index] if isinstance(metadatas, list) and index < len(metadatas) else None
            document = documents[index] if isinstance(documents, list) and index < len(documents) else None
            if not isinstance(metadata, dict) or metadata.get("session_id") != session_id:
                continue
            if metadata.get("pipeline_status", "success") != "success":
                continue
            if not isinstance(document, str):
                continue
            if not self._is_recent(metadata):
                continue
            memories.append({
                "id": memory_id,
                "text": document,
                "conversation_id": metadata.get("conversation_id"),
                "created_at": metadata.get("timestamp"),
            })
        return memories

    def delete_memory(self, memory_id: str, session_id: str) -> int | None:
        result = self.collection.get(
            ids=[memory_id],
            where={"session_id": session_id},
            include=["metadatas"]
        )
        if not result.get("ids"):
            return None
        metadatas = result.get("metadatas") or []
        metadata = metadatas[0] if metadatas else {}
        conversation_id = metadata.get("conversation_id") if isinstance(metadata, dict) else None
        self.collection.delete(ids=[memory_id])
        return conversation_id

    def delete_conversation(self, conversation_id: int, session_id: str) -> None:
        results = self.collection.get(
            where={
                "$and": [
                    {"session_id": session_id},
                    {"conversation_id": conversation_id},
                ]
            },
            include=[]
        )
        ids = results.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)

    def count(self, session_id: str):
        self.prune_expired(session_id)
        result = self.collection.get(
            where={"session_id": session_id},
            include=["metadatas"]
        )
        ids = result.get("ids")
        metadatas = result.get("metadatas")
        if not isinstance(ids, list) or not isinstance(metadatas, list):
            return 0
        return sum(
            isinstance(metadata, dict)
            and metadata.get("session_id") == session_id
            and metadata.get("pipeline_status", "success") == "success"
            and self._is_recent(metadata)
            for metadata in metadatas[:len(ids)]
        )

    def _is_recent(self, metadata: dict) -> bool:
        if not isinstance(metadata, dict):
            return False
        cutoff = datetime.now(timezone.utc) - timedelta(days=settings.MEMORY_RETENTION_DAYS)
        epoch = metadata.get("timestamp_epoch")
        if isinstance(epoch, (int, float)):
            return epoch >= cutoff.timestamp()
        timestamp = metadata.get("timestamp")
        if not timestamp:
            return True
        if not isinstance(timestamp, str):
            return False
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return True
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed >= cutoff

    def prune_expired(self, session_id: str):
        ensure_time_remaining()
        results = self.collection.get(
            where={"session_id": session_id},
            limit=200,
            include=["metadatas"],
        )
        stale_ids = [
            memory_id
            for memory_id, metadata in zip(results.get("ids", []), results.get("metadatas", []))
            if (
                isinstance(metadata, dict)
                and metadata.get("session_id") == session_id
                and (
                    metadata.get("pipeline_status", "success") != "success"
                    or not self._is_recent(metadata)
                )
            )
        ]
        if stale_ids:
            self.collection.delete(ids=stale_ids)