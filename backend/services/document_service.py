"""
=========================================
Neuralyn AI
document_service.py

Phase 9 — Document Upload, PDF Ingestion, Chunking & Vector Indexing
Securely processes uploaded research documents, extracts page-by-page text,
chunks with configurable overlap, and indexes in ChromaDB with session isolation.

Author: Ishan Kumar
=========================================
"""

import hashlib
import io
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pypdf import PdfReader
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from database.models import DocumentChunkRecord, ResearchDocumentRecord
from memory.retrieval_engine import RetrievalEngine
from schemas.document_schema import (
    DocumentChunkResponse,
    DocumentMetadataResponse,
    DocumentRetrievalResult,
)
from services.quota_service import quota_service, QuotaExhaustedError
from utils.logger import logger


MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


class DocumentProcessingError(Exception):
    """Base exception for document processing errors."""
    pass


class UnsupportedFileError(DocumentProcessingError):
    """Raised when file content or format is unsupported."""
    pass


class ScannedPDFError(DocumentProcessingError):
    """Raised when PDF contains zero extractable text (image/scanned)."""
    pass


def sanitize_filename(filename: str) -> str:
    clean = re.sub(r'[\\/*?:"<>|]', "", filename)
    clean = clean.replace(" ", "_").strip()
    return clean[:100] or f"doc_{uuid4().hex[:8]}.pdf"


class DocumentService:

    def __init__(self, retrieval_engine: RetrievalEngine | None = None):
        self._retrieval_engine = retrieval_engine

    @property
    def retrieval_engine(self) -> RetrievalEngine:
        if self._retrieval_engine is None:
            self._retrieval_engine = RetrievalEngine()
        return self._retrieval_engine

    def validate_and_hash_pdf(self, file_bytes: bytes, original_filename: str) -> tuple[str, str, int]:
        """
        Validates PDF content and returns (content_hash, sanitized_filename, size_bytes).
        """
        if len(file_bytes) == 0:
            raise UnsupportedFileError("Uploaded file is empty.")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise UnsupportedFileError(f"File exceeds maximum upload size of {MAX_UPLOAD_BYTES // (1024 * 1024)}MB.")

        # Validate PDF magic header
        if not file_bytes.startswith(b"%PDF"):
            raise UnsupportedFileError("Invalid file content: not a valid PDF document.")

        content_hash = hashlib.sha256(file_bytes).hexdigest()
        sanitized = sanitize_filename(original_filename)
        return content_hash, sanitized, len(file_bytes)

    def extract_pdf_pages(self, file_bytes: bytes) -> list[tuple[int, str]]:
        """
        Extracts text from PDF page by page.
        Returns list of (page_number, text) tuples (1-indexed).
        """
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to parse PDF: {type(exc).__name__}") from exc

        if reader.is_encrypted:
            raise DocumentProcessingError("Encrypted or password-protected PDFs are not supported.")

        pages_extracted: list[tuple[int, str]] = []
        total_text_chars = 0

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
                # Normalize whitespace while preserving line structure
                normalized_text = re.sub(r"[ \t]+", " ", page_text).strip()
                pages_extracted.append((page_num, normalized_text))
                total_text_chars += len(normalized_text)
            except Exception as e:
                logger.warning("Error extracting page %s: %s", page_num, type(e).__name__)
                pages_extracted.append((page_num, ""))

        if total_text_chars == 0:
            raise ScannedPDFError(
                "PDF contains no extractable text. Scanned or image-only documents require OCR, which is currently unsupported."
            )

        return pages_extracted

    def chunk_extracted_pages(
        self,
        document_id: str,
        session_id: str,
        pages: list[tuple[int, str]],
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> list[DocumentChunkRecord]:
        """
        Generates bounded, overlapping chunks preserving page-level attribution.
        """
        chunks: list[DocumentChunkRecord] = []
        chunk_index = 0

        for page_num, text in pages:
            if not text.strip():
                continue
            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunk_id = f"{document_id}_p{page_num}_c{chunk_index}"
                    content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
                    chunks.append(
                        DocumentChunkRecord(
                            id=chunk_id,
                            document_id=document_id,
                            session_id=session_id,
                            chunk_index=chunk_index,
                            page_number=page_num,
                            content=chunk_text,
                            content_hash=content_hash,
                            token_count=len(chunk_text.split()),
                        )
                    )
                    chunk_index += 1
                start += chunk_size - chunk_overlap
                if start >= len(text) or chunk_size <= chunk_overlap:
                    break

        return chunks

    def process_and_index_document(
        self,
        db: Session,
        session_id: str,
        file_bytes: bytes,
        original_filename: str,
    ) -> ResearchDocumentRecord:
        """
        Uploads, extracts, chunks, and indexes a PDF document under session isolation.
        """
        content_hash, sanitized_filename, file_size = self.validate_and_hash_pdf(file_bytes, original_filename)

        # Check duplicate upload
        existing = db.scalar(
            select(ResearchDocumentRecord).where(
                and_(
                    ResearchDocumentRecord.session_id == session_id,
                    ResearchDocumentRecord.content_hash == content_hash,
                )
            )
        )
        if existing and existing.status == "processed":
            return existing

        doc_id = existing.id if existing else str(uuid4())
        if not existing:
            doc_record = ResearchDocumentRecord(
                id=doc_id,
                session_id=session_id,
                original_filename=original_filename[:255],
                sanitized_filename=sanitized_filename,
                content_type="application/pdf",
                file_size_bytes=file_size,
                content_hash=content_hash,
                status="processing",
            )
            db.add(doc_record)
            db.commit()
        else:
            doc_record = existing
            doc_record.status = "processing"
            doc_record.error_message = None
            db.commit()

        try:
            pages = self.extract_pdf_pages(file_bytes)
            chunks = self.chunk_extracted_pages(doc_id, session_id, pages)

            # Check and reserve document chunk quota
            chunk_reservation_id = None
            if chunks:
                try:
                    chunk_reservation_id = quota_service.reserve(
                        db=db,
                        session_id=session_id,
                        provider="internal",
                        operation="document_chunking",
                        resource_category="chunk",
                        amount=len(chunks),
                    )
                except QuotaExhaustedError as qe:
                    doc_record.status = "failed"
                    doc_record.error_message = f"Document chunk quota exhausted: {qe}"
                    db.commit()
                    raise DocumentProcessingError(f"Document chunk quota exhausted: {qe}") from qe

            # Persist chunks to DB
            with db.begin_nested():
                for chunk in chunks:
                    db.merge(chunk)
                doc_record.page_count = len(pages)
                doc_record.status = "processed"
                doc_record.updated_at = datetime.now(timezone.utc)
                if chunk_reservation_id is not None:
                    quota_service.record_usage(
                        db=db,
                        reservation_id=chunk_reservation_id,
                        actual_amount=len(chunks),
                    )
            db.commit()

            # Index in ChromaDB
            self._index_chunks_in_chroma(session_id, doc_id, sanitized_filename, chunks)
            logger.info("DocumentService | Indexed doc %s (%s chunks) in Chroma", doc_id, len(chunks))
            return doc_record

        except Exception as exc:
            db.rollback()
            doc_record.status = "failed"
            doc_record.error_message = str(exc)[:2000]
            db.commit()
            logger.error("DocumentService | Processing failed for %s: %s", doc_id, exc)
            raise

    def _index_chunks_in_chroma(
        self,
        session_id: str,
        document_id: str,
        document_title: str,
        chunks: list[DocumentChunkRecord],
    ) -> None:
        """
        Indexes chunks into Chroma with document and session metadata.
        """
        if not chunks:
            return
        collection = self.retrieval_engine.client.get_or_create_collection(name="neuralyn_documents")
        ids = [c.id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [
            {
                "session_id": session_id,
                "document_id": document_id,
                "document_title": document_title,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def retrieve_relevant_document_chunks(
        self,
        session_id: str,
        query: str,
        max_results: int = 5,
        document_id: str | None = None,
    ) -> list[DocumentRetrievalResult]:
        """
        Performs session-isolated semantic retrieval against indexed document chunks.
        """
        collection = self.retrieval_engine.client.get_or_create_collection(name="neuralyn_documents")
        where_filter: dict[str, Any] = {"session_id": session_id}
        if document_id:
            where_filter = {"$and": [{"session_id": session_id}, {"document_id": document_id}]}

        try:
            results = collection.query(
                query_texts=[query],
                n_results=min(max_results, 20),
                where=where_filter,
            )
        except Exception as err:
            logger.warning("Chroma document query failed: %s", err)
            return []

        out: list[DocumentRetrievalResult] = []
        ids_list = results.get("ids", [[]])[0]
        docs_list = results.get("documents", [[]])[0]
        metas_list = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0] if results.get("distances") else []

        for idx, chunk_id in enumerate(ids_list):
            meta = metas_list[idx] if idx < len(metas_list) else {}
            dist = distances[idx] if idx < len(distances) else None
            out.append(
                DocumentRetrievalResult(
                    document_id=meta.get("document_id", ""),
                    document_title=meta.get("document_title", "Document"),
                    chunk_id=chunk_id,
                    page_number=meta.get("page_number", 1),
                    content=docs_list[idx] if idx < len(docs_list) else "",
                    distance=dist,
                    relevance_score=round(1.0 - dist, 4) if dist is not None else None,
                )
            )
        return out

    def delete_document(self, db: Session, session_id: str, document_id: str) -> bool:
        """
        Deletes document, chunks, and removes vector index entries.
        """
        doc = db.scalar(
            select(ResearchDocumentRecord).where(
                and_(
                    ResearchDocumentRecord.session_id == session_id,
                    ResearchDocumentRecord.id == document_id,
                )
            )
        )
        if not doc:
            return False

        # Remove from Chroma
        try:
            collection = self.retrieval_engine.client.get_or_create_collection(name="neuralyn_documents")
            collection.delete(where={"$and": [{"session_id": session_id}, {"document_id": document_id}]})
        except Exception as e:
            logger.warning("Chroma deletion error: %s", e)

        db.delete(doc)
        db.commit()
        return True


default_document_service = DocumentService()
