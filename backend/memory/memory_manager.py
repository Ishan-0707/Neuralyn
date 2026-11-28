"""
=========================================
Neuralyn AI
memory_manager.py

Manages persistent conversational memory.

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timezone

from memory.retrieval_engine import RetrievalEngine
from schemas.memory_schema import MemoryRecord

from utils.logger import logger

MAX_MEMORY_TEXT_LENGTH = 12000


class MemoryManager:

    def __init__(self):

        logger.info(
            "========== Initializing Memory Manager =========="
        )

        self.retrieval_engine = RetrievalEngine()

        logger.info(
            "Memory Manager Initialized Successfully"
        )

    def save_memory(
        self,
        query: str,
        response: str,
        session_id: str,
        conversation_id: int,
        source: str = "conversation",
        timestamp: datetime | None = None,
    ):

        timestamp = timestamp or datetime.now(timezone.utc)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        else:
            timestamp = timestamp.astimezone(timezone.utc)

        memory = MemoryRecord(
            query=query,
            response=response,
            timestamp=timestamp,
            source=source
        )

        memory_id = f"conversation-{conversation_id}"

        memory_text = (
            f"User Query:\n"
            f"{memory.query}\n\n"
            f"Neuralyn Response:\n"
            f"{memory.response}"
        )[:MAX_MEMORY_TEXT_LENGTH]

        metadata = {
            "query": memory.query,
            "timestamp": memory.timestamp.isoformat(),
            "timestamp_epoch": memory.timestamp.timestamp(),
            "source": memory.source or "conversation",
            "conversation_id": conversation_id,
            "pipeline_status": "success",
        }

        self.retrieval_engine.add_memory(
            memory_id=memory_id,
            text=memory_text,
            metadata=metadata,
            session_id=session_id
        )

        logger.info("Conversation memory saved.")

        return {
            "id": memory_id,
            "query": memory.query,
            "response": memory.response,
            "timestamp": memory.timestamp.isoformat(),
            "source": memory.source
        }

    def retrieve_memories(
        self,
        query: str,
        session_id: str,
        top_k: int = 5
    ):

        memories = self.retrieval_engine.search(
            query=query,
            session_id=session_id,
            top_k=top_k
        )

        return memories

    def get_memory_count(self, session_id: str):
        return self.retrieval_engine.count(session_id)

    def list_memories(self, session_id: str, limit: int = 100):
        return self.retrieval_engine.list_for_session(session_id, limit)

    def delete_memory(self, memory_id: str, session_id: str):
        return self.retrieval_engine.delete_memory(memory_id, session_id)

    def delete_conversation(self, conversation_id: int, session_id: str):
        self.retrieval_engine.delete_conversation(conversation_id, session_id)