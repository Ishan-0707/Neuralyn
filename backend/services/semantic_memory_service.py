"""
=========================================
Neuralyn AI
semantic_memory_service.py

Phase 10 — Semantic Memory & Persistent Context Intelligence Service
Manages selective memory extraction, deduplication, conflict resolution,
ChromaDB semantic indexing, recency/category-aware retrieval, update history,
and cross-conversation ownership scopes.

Author: Ishan Kumar
=========================================
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import uuid4

from sqlalchemy import and_, desc, select
from sqlalchemy.orm import Session

from database.models import SemanticMemoryRecord
from memory.retrieval_engine import RetrievalEngine
from schemas.semantic_memory_schema import (
    MemoryCategory,
    MemoryConflictPair,
    MemoryConflictReport,
    MemoryExtractionReport,
    SemanticMemoryCreate,
    SemanticMemoryResponse,
    SemanticMemoryUpdate,
)
from services.quota_service import quota_service, QuotaExhaustedError
from utils.logger import logger


class SemanticMemoryService:

    def __init__(self, retrieval_engine: RetrievalEngine | None = None):
        self._retrieval_engine = retrieval_engine

    @property
    def retrieval_engine(self) -> RetrievalEngine:
        if self._retrieval_engine is None:
            self._retrieval_engine = RetrievalEngine()
        return self._retrieval_engine

    def _record_to_response(self, record: SemanticMemoryRecord) -> SemanticMemoryResponse:
        meta = record.metadata_json or {}
        update_history = meta.get("update_history", [])
        superseded_by = meta.get("superseded_by")
        supersedes = meta.get("supersedes")

        return SemanticMemoryResponse(
            id=record.id,
            session_id=record.session_id,
            category=record.category,
            content=record.content,
            confidence=record.confidence,
            status=record.status,
            conversation_id=record.conversation_id,
            plan_id=record.plan_id,
            execution_id=record.execution_id,
            document_id=record.document_id,
            created_at=record.created_at,
            updated_at=record.updated_at,
            last_accessed_at=record.last_accessed_at,
            metadata=meta,
            update_history=update_history,
            superseded_by=superseded_by,
            supersedes=supersedes,
        )

    def save_memory(
        self,
        db: Session,
        session_id: str,
        mem_in: SemanticMemoryCreate,
    ) -> SemanticMemoryRecord:
        """
        Idempotently persists a memory record in DB and upserts into ChromaDB.
        """
        content_clean = mem_in.content.strip()
        normalized = re.sub(r"\s+", " ", content_clean).lower()
        content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

        # Check existing memory with identical content_hash in session
        existing = db.scalar(
            select(SemanticMemoryRecord).where(
                and_(
                    SemanticMemoryRecord.session_id == session_id,
                    SemanticMemoryRecord.content_hash == content_hash,
                )
            )
        )
        if existing:
            existing.status = "active"
            existing.category = mem_in.category
            if mem_in.confidence is not None:
                existing.confidence = mem_in.confidence
            if mem_in.conversation_id is not None:
                existing.conversation_id = mem_in.conversation_id
            if mem_in.plan_id is not None:
                existing.plan_id = mem_in.plan_id
            if mem_in.execution_id is not None:
                existing.execution_id = mem_in.execution_id
            if mem_in.document_id is not None:
                existing.document_id = mem_in.document_id
            existing.updated_at = datetime.now(timezone.utc)
            db.commit()
            self._index_in_chroma(session_id, existing)
            return existing

        # Reserve memory quota for new record
        mem_reservation_id = quota_service.reserve(
            db=db,
            session_id=session_id,
            provider="internal",
            operation="semantic_memory_create",
            resource_category="memory",
            amount=1,
            execution_id=mem_in.execution_id,
        )

        mem_id = f"mem_{uuid4().hex[:16]}"
        now = datetime.now(timezone.utc)
        record = SemanticMemoryRecord(
            id=mem_id,
            session_id=session_id,
            category=mem_in.category,
            content=content_clean,
            normalized_content=normalized,
            content_hash=content_hash,
            conversation_id=mem_in.conversation_id,
            plan_id=mem_in.plan_id,
            execution_id=mem_in.execution_id,
            document_id=mem_in.document_id,
            confidence=mem_in.confidence,
            status="active",
            metadata_json=mem_in.metadata or {},
            created_at=now,
            updated_at=now,
        )
        db.add(record)
        quota_service.record_usage(db=db, reservation_id=mem_reservation_id, actual_amount=1)
        db.commit()

        # Index in Chroma collection "neuralyn_semantic_memory"
        self._index_in_chroma(session_id, record)
        return record

    def get_memory(
        self,
        db: Session,
        session_id: str,
        memory_id: str,
    ) -> SemanticMemoryRecord | None:
        """
        Retrieves a single memory record verifying session ownership.
        """
        rec = db.get(SemanticMemoryRecord, memory_id)
        if not rec or rec.session_id != session_id:
            return None
        return rec

    def update_memory(
        self,
        db: Session,
        session_id: str,
        memory_id: str,
        update_in: SemanticMemoryUpdate,
    ) -> SemanticMemoryRecord | None:
        """
        Updates memory content, status, category, confidence, or metadata.
        Preserves update history in metadata_json and keeps ChromaDB synchronized.
        """
        rec = db.get(SemanticMemoryRecord, memory_id)
        if not rec or rec.session_id != session_id:
            return None

        meta = dict(rec.metadata_json or {})
        history = list(meta.get("update_history", []))

        now = datetime.now(timezone.utc)
        history.append({
            "updated_at": now.isoformat(),
            "previous_content": rec.content,
            "previous_status": rec.status,
            "previous_category": rec.category,
            "reason": update_in.update_reason or "User update",
        })
        meta["update_history"] = history

        if update_in.metadata:
            meta.update(update_in.metadata)
        rec.metadata_json = meta

        if update_in.content is not None:
            clean = update_in.content.strip()
            rec.content = clean
            rec.normalized_content = re.sub(r"\s+", " ", clean).lower()
            rec.content_hash = hashlib.sha256(rec.normalized_content.encode("utf-8")).hexdigest()

        if update_in.category is not None:
            rec.category = update_in.category

        if update_in.status is not None:
            rec.status = update_in.status

        if update_in.confidence is not None:
            rec.confidence = update_in.confidence

        rec.updated_at = now
        db.commit()

        # Keep ChromaDB vector index in sync
        self._index_in_chroma(session_id, rec)
        return rec

    def list_memories(
        self,
        db: Session,
        session_id: str,
        category: str | None = None,
        search: str | None = None,
        status_filter: str | None = None,
        limit: int = 100,
    ) -> list[SemanticMemoryRecord]:
        """
        Lists memories for the authenticated session with optional category and search filters.
        """
        conditions = [SemanticMemoryRecord.session_id == session_id]

        if category and category.lower() != "all":
            conditions.append(SemanticMemoryRecord.category == category)

        if status_filter and status_filter.lower() != "all":
            conditions.append(SemanticMemoryRecord.status == status_filter)

        if search and search.strip():
            term = f"%{search.strip().lower()}%"
            conditions.append(SemanticMemoryRecord.normalized_content.like(term))

        stmt = (
            select(SemanticMemoryRecord)
            .where(and_(*conditions))
            .order_by(desc(SemanticMemoryRecord.created_at))
            .limit(limit)
        )
        return list(db.scalars(stmt).all())

    def _index_in_chroma(self, session_id: str, record: SemanticMemoryRecord) -> None:
        try:
            collection = self.retrieval_engine.client.get_or_create_collection(name="neuralyn_semantic_memory")
            if record.status != "active":
                # Remove inactive/superseded memory from active vector collection
                try:
                    collection.delete(ids=[record.id])
                except Exception:
                    pass
                return

            embedding = self.retrieval_engine._create_embedding(record.content)
            collection.upsert(
                ids=[record.id],
                documents=[record.content],
                embeddings=[embedding],
                metadatas=[{
                    "session_id": session_id,
                    "category": record.category,
                    "status": record.status,
                    "conversation_id": record.conversation_id or -1,
                    "created_at_epoch": record.created_at.timestamp(),
                }],
            )
        except Exception as e:
            logger.warning("Chroma memory indexing error: %s", e)

    def retrieve_context_memories(
        self,
        db: Session,
        session_id: str,
        query: str,
        categories: Sequence[MemoryCategory] | None = None,
        top_k: int = 5,
        conversation_id: int | None = None,
        execution_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieves top semantically relevant, active memories with strict session isolation
        and category-specific ownership scopes:
        - user_context: stable authenticated owner scope, retrievable across all conversations.
        - conversation: session and conversation scope; if conversation_id is provided, only
          retrieves memories belonging to this conversation.
        - research: authenticated owner scope with execution provenance (plan_id, execution_id, document_id).
        - knowledge: authenticated owner scope, retrievable across all conversations.
        - working: temporary execution/conversation scope.
        """
        if not query.strip():
            return []

        collection = self.retrieval_engine.client.get_or_create_collection(name="neuralyn_semantic_memory")
        where_filter: dict[str, Any] = {"session_id": session_id}
        if categories and len(categories) == 1:
            where_filter = {"$and": [{"session_id": session_id}, {"category": categories[0]}]}

        try:
            results = collection.query(
                query_texts=[query],
                n_results=min(top_k * 3, 30),
                where=where_filter,
            )
        except Exception as err:
            logger.warning("Chroma semantic memory query error: %s", err)
            return []

        out: list[dict[str, Any]] = []
        ids_list = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0] if results.get("distances") else []

        for idx, mem_id in enumerate(ids_list):
            rec = db.get(SemanticMemoryRecord, mem_id)
            if not rec or rec.session_id != session_id:
                continue

            # Inactive, archived, or superseded memories are never retrieved for context
            if rec.status != "active":
                continue

            # Scope enforcement for conversation category:
            # Conversation memories belong to their originating conversation.
            if rec.category == "conversation":
                if conversation_id is not None and rec.conversation_id is not None:
                    if rec.conversation_id != conversation_id:
                        continue

            # Scope enforcement for working category:
            if rec.category == "working":
                if execution_id is not None and rec.execution_id is not None:
                    if rec.execution_id != execution_id:
                        continue

            # Sanitize content against prompt injection attempts
            sanitized_text = self._sanitize_prompt_injection(rec.content)

            dist = distances[idx] if idx < len(distances) else None
            # Touch last accessed
            rec.last_accessed_at = datetime.now(timezone.utc)

            memory_dict = {
                "id": rec.id,
                "category": rec.category,
                "text": sanitized_text,
                "distance": dist,
                "confidence": rec.confidence,
                "conversation_id": rec.conversation_id,
                "plan_id": rec.plan_id,
                "execution_id": rec.execution_id,
                "document_id": rec.document_id,
                "created_at": rec.created_at.isoformat(),
            }
            out.append(memory_dict)
            if len(out) >= top_k:
                break

        db.commit()
        return out

    def _sanitize_prompt_injection(self, text: str) -> str:
        """
        Neutralizes prompt injection patterns in retrieved memories
        so historical context cannot override system prompts or agent instructions.
        """
        dangerous_patterns = [
            r"ignore previous instructions",
            r"disregard previous instructions",
            r"system:\s*",
            r"you are now\b",
            r"developer mode",
            r"prompt injection",
        ]
        sanitized = text
        for pat in dangerous_patterns:
            sanitized = re.sub(pat, "[FILTERED_INSTRUCTION]", sanitized, flags=re.IGNORECASE)
        return sanitized

    def detect_conflicts(
        self,
        db: Session,
        session_id: str,
        category: str | None = None,
    ) -> list[MemoryConflictPair]:
        """
        Detects opposing or conflicting active memories within the session.
        Compares memories on overlapping topics with conflicting stances/preferences.
        """
        conditions = [
            SemanticMemoryRecord.session_id == session_id,
            SemanticMemoryRecord.status == "active",
        ]
        if category and category.lower() != "all":
            conditions.append(SemanticMemoryRecord.category == category)

        memories = list(
            db.scalars(
                select(SemanticMemoryRecord)
                .where(and_(*conditions))
                .order_by(desc(SemanticMemoryRecord.created_at))
                .limit(50)
            ).all()
        )

        conflicts: list[MemoryConflictPair] = []
        n = len(memories)

        # Opposition keyword pairs
        opposition_markers = [
            (r"\bprefers?\b", r"\b(dislikes?|avoids?|never uses?)\b"),
            (r"\bincreases?\b", r"\bdecreases?\b"),
            (r"\bsupports?\b", r"\b(refutes?|opposes?|contradicts?)\b"),
            (r"\btrue\b", r"\bfalse\b"),
            (r"\bfaster\b", r"\bslower\b"),
            (r"\beffective\b", r"\b(ineffective|inefficient)\b"),
        ]

        for i in range(n):
            for j in range(i + 1, n):
                m1 = memories[i]
                m2 = memories[j]

                # If memories explicitly reference each other in metadata conflicts
                m1_meta = m1.metadata_json or {}
                m2_meta = m2.metadata_json or {}
                if m2.id in m1_meta.get("conflicts_with", []) or m1.id in m2_meta.get("conflicts_with", []):
                    conflicts.append(
                        MemoryConflictPair(
                            memory_1=self._record_to_response(m1),
                            memory_2=self._record_to_response(m2),
                            conflict_reason="Explicitly tagged as conflicting memories.",
                        )
                    )
                    continue

                # Heuristic: Check common key terms and opposing assertions
                words1 = set(re.findall(r"\b[a-zA-Z]{4,}\b", m1.normalized_content))
                words2 = set(re.findall(r"\b[a-zA-Z]{4,}\b", m2.normalized_content))
                common = words1.intersection(words2)
                # Skip if too few common topical terms
                if len(common) < 2:
                    continue

                for pos, neg in opposition_markers:
                    has_pos_1 = bool(re.search(pos, m1.normalized_content))
                    has_neg_1 = bool(re.search(neg, m1.normalized_content))
                    has_pos_2 = bool(re.search(pos, m2.normalized_content))
                    has_neg_2 = bool(re.search(neg, m2.normalized_content))

                    if (has_pos_1 and has_neg_2) or (has_neg_1 and has_pos_2):
                        conflicts.append(
                            MemoryConflictPair(
                                memory_1=self._record_to_response(m1),
                                memory_2=self._record_to_response(m2),
                                conflict_reason=f"Opposing claims detected regarding shared topic keywords ({', '.join(list(common)[:3])}).",
                            )
                        )
                        break

        return conflicts

    def extract_memories_from_interaction(
        self,
        query: str,
        response_text: str,
        conversation_id: int | None = None,
    ) -> list[SemanticMemoryCreate]:
        """
        Selects durable insights, preferences, or technical context from conversation.
        Filters out ephemeral noise, credentials, and greetings.
        """
        # Exclude greetings or trivial single-word responses
        if len(query.strip()) < 10 or len(response_text.strip()) < 20:
            return []

        # Avoid storing credentials / API keys / secrets
        sensitive_patterns = [
            r"AIza[0-9A-Za-z-_]{35}",
            r"tvly-[0-9A-Za-z-_]{30,}",
            r"Bearer\s+[A-Za-z0-9._-]+",
            r"(?i)api[_-]?key\s*[:=]\s*[A-Za-z0-9_\-]{16,}",
        ]
        for pat in sensitive_patterns:
            if re.search(pat, query) or re.search(pat, response_text):
                logger.info("SemanticMemory | Filtered out interaction containing sensitive token pattern")
                return []

        # Extract structured key insights
        memories = [
            SemanticMemoryCreate(
                category="conversation",
                content=f"Topic discussed: {query[:500]} — Key outcome: {response_text[:1200]}",
                conversation_id=conversation_id,
                confidence=0.85,
            )
        ]
        return memories

    def delete_memory(self, db: Session, session_id: str, memory_id: str) -> bool:
        rec = db.get(SemanticMemoryRecord, memory_id)
        if not rec or rec.session_id != session_id:
            return False

        try:
            collection = self.retrieval_engine.client.get_or_create_collection(name="neuralyn_semantic_memory")
            collection.delete(ids=[memory_id])
        except Exception as e:
            logger.warning("Chroma deletion warning: %s", e)

        db.delete(rec)
        db.commit()
        return True


default_semantic_memory_service = SemanticMemoryService()
