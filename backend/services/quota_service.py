"""
=========================================
Neuralyn AI
quota_service.py

Centralized quota and usage accounting.

PostgreSQL is the source of truth for all
quota reservations and usage records.

Author: Ishan Kumar
=========================================
"""

from datetime import datetime, timedelta, timezone
import hashlib
from threading import Lock
from time import monotonic
from uuid import uuid4

from sqlalchemy import func, and_, or_, text
from sqlalchemy.orm import Session

from database.models import UsageQuotaRecord
from utils.config import settings
from utils.logger import logger


class QuotaExhaustedError(Exception):
    """Raised when a quota limit has been reached."""


# =========================================
# Quota limit registry
#
# Maps (provider, resource_category) to
# (limit, window_name).
#
# window_name is one of:
#   "day"       — rolling 24-hour window
#   "month"     — rolling 30-day window
#   "execution" — per execution_id
#   "session"   — per session_id (no time)
# =========================================

_QUOTA_LIMITS: dict[tuple[str, str], tuple[int, str]] = {}


def _build_quota_limits():
    """Rebuild limits from current settings (call at import and in tests)."""
    global _QUOTA_LIMITS
    _QUOTA_LIMITS = {
        ("gemini", "request"): (settings.QUOTA_GEMINI_REQUESTS_PER_DAY, "day"),
        ("gemini", "token"): (settings.QUOTA_GEMINI_TOKENS_PER_DAY, "day"),
        ("groq", "request"): (settings.QUOTA_GROQ_REQUESTS_PER_DAY, "day"),
        ("groq", "token"): (settings.QUOTA_GROQ_TOKENS_PER_DAY, "day"),
        ("tavily", "search"): (settings.QUOTA_TAVILY_SEARCHES_PER_DAY, "day"),
        ("tavily", "search_monthly"): (settings.QUOTA_TAVILY_SEARCHES_PER_MONTH, "month"),
        ("internal", "task"): (settings.QUOTA_RESEARCH_TASKS_PER_EXECUTION, "execution"),
        ("internal", "iteration"): (settings.QUOTA_RESEARCH_ITERATIONS_PER_EXECUTION, "execution"),
        ("internal", "chunk"): (settings.QUOTA_DOCUMENT_CHUNKS_PER_SESSION, "session"),
        ("internal", "memory"): (settings.QUOTA_MEMORY_RECORDS_PER_SESSION, "session"),
        ("internal", "report"): (settings.QUOTA_REPORTS_PER_DAY, "day"),
    }


_build_quota_limits()


def _window_start(window_name: str) -> datetime:
    """Return the start of the rolling window for aggregation."""
    now = datetime.now(timezone.utc)
    if window_name == "day":
        return now - timedelta(days=1)
    if window_name == "month":
        return now - timedelta(days=30)
    # session / execution scopes have no time boundary
    return datetime.min.replace(tzinfo=timezone.utc)


class QuotaService:
    """
    Central quota service.

    All quota decisions go through the database so that
    concurrent workers (DAG engine threads) see a
    consistent view.
    """

    def __init__(self):
        self._lock = Lock()
        self._last_expiry_sweep = 0.0

    @staticmethod
    def _advisory_lock_key(
        provider: str,
        resource_category: str,
        session_id: str | None = None,
        execution_id: str | None = None,
    ) -> int:
        _, window = _QUOTA_LIMITS.get((provider, resource_category), (0, "day"))
        if window == "session":
            scope = session_id or "global"
        elif window == "execution":
            scope = execution_id or "global"
        else:
            scope = "global"
        raw = f"quota:{provider}:{resource_category}:{scope}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big", signed=True)

    @classmethod
    def _acquire_db_lock(
        cls,
        db: Session,
        provider: str,
        resource_category: str,
        session_id: str | None = None,
        execution_id: str | None = None,
    ) -> None:
        bind = db.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            lock_id = cls._advisory_lock_key(provider, resource_category, session_id, execution_id)
            db.execute(text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": lock_id})

    def _maybe_expire_stale_reservations(self, db: Session) -> None:
        now = monotonic()
        if now - self._last_expiry_sweep < 60.0:
            return
        self._last_expiry_sweep = now
        self.expire_stale_reservations(db)

    # ------------------------------------------
    # Aggregation helper
    # ------------------------------------------

    @staticmethod
    def _aggregate_usage(
        db: Session,
        provider: str,
        resource_category: str,
        since: datetime,
        *,
        session_id: str | None = None,
        execution_id: str | None = None,
    ) -> int:
        """
        Sum consumed + reserved usage for the given
        provider/category since the cutoff.

        Only counts records with status in
        ('reserved', 'completed').
        """
        q = db.query(
            func.coalesce(
                func.sum(
                    func.coalesce(
                        UsageQuotaRecord.actual_amount,
                        UsageQuotaRecord.estimated_amount,
                        UsageQuotaRecord.reserved_amount,
                    )
                ),
                0,
            )
        ).filter(
            UsageQuotaRecord.provider == provider,
            UsageQuotaRecord.resource_category == resource_category,
            UsageQuotaRecord.status.in_(["reserved", "completed"]),
            UsageQuotaRecord.created_at >= since,
        )
        if session_id is not None:
            q = q.filter(UsageQuotaRecord.session_id == session_id)
        if execution_id is not None:
            q = q.filter(UsageQuotaRecord.execution_id == execution_id)
        return int(q.scalar() or 0)

    # ------------------------------------------
    # Check whether a request can proceed
    # ------------------------------------------

    def check_quota(
        self,
        db: Session,
        provider: str,
        resource_category: str,
        amount: int,
        *,
        session_id: str | None = None,
        execution_id: str | None = None,
    ) -> bool:
        """
        Return True if `amount` more units can be consumed
        without exceeding the configured limit.
        """
        key = (provider, resource_category)
        if key not in _QUOTA_LIMITS:
            # No configured limit — always allow
            return True

        limit, window = _QUOTA_LIMITS[key]
        since = _window_start(window)
        used = self._aggregate_usage(
            db,
            provider,
            resource_category,
            since,
            session_id=session_id if window == "session" else None,
            execution_id=execution_id if window == "execution" else None,
        )
        return used + amount <= limit

    # ------------------------------------------
    # Reserve
    # ------------------------------------------

    def reserve(
        self,
        db: Session,
        session_id: str,
        provider: str,
        operation: str,
        resource_category: str,
        amount: int,
        *,
        execution_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> str:
        """
        Create a reservation record.

        Returns the reservation id.

        Raises QuotaExhaustedError if the limit would
        be exceeded.

        When an idempotency_key is provided and a record
        with that key already exists, the existing record
        id is returned without creating a duplicate.
        """
        with self._lock:
            self._acquire_db_lock(
                db,
                provider,
                resource_category,
                session_id=session_id,
                execution_id=execution_id,
            )
            self._maybe_expire_stale_reservations(db)

            # Idempotency guard
            if idempotency_key:
                existing = (
                    db.query(UsageQuotaRecord)
                    .filter(UsageQuotaRecord.idempotency_key == idempotency_key)
                    .first()
                )
                if existing is not None:
                    return existing.id

            if not self.check_quota(
                db,
                provider,
                resource_category,
                amount,
                session_id=session_id,
                execution_id=execution_id,
            ):
                raise QuotaExhaustedError(
                    f"Quota exhausted for {provider}/{resource_category}."
                )

            record_id = f"uql_{uuid4().hex}"
            record = UsageQuotaRecord(
                id=record_id,
                session_id=session_id,
                execution_id=execution_id,
                provider=provider,
                operation=operation,
                resource_category=resource_category,
                reserved_amount=amount,
                idempotency_key=idempotency_key,
                status="reserved",
            )
            db.add(record)
            db.flush()
            return record_id

    # ------------------------------------------
    # Record actual usage
    # ------------------------------------------

    def record_usage(
        self,
        db: Session,
        reservation_id: str,
        *,
        actual_amount: int | None = None,
        estimated_amount: int | None = None,
    ) -> None:
        """
        Mark a reservation as completed and record
        the actual or estimated usage.
        """
        record = db.get(UsageQuotaRecord, reservation_id)
        if record is None:
            logger.warning("Quota record %s not found for usage recording.", reservation_id)
            return
        if record.status != "reserved":
            logger.warning(
                "Quota record %s has status %s; skipping usage update.",
                reservation_id,
                record.status,
            )
            return
        record.status = "completed"
        record.completed_at = datetime.now(timezone.utc)
        if actual_amount is not None:
            record.actual_amount = actual_amount
        if estimated_amount is not None:
            record.estimated_amount = estimated_amount
        db.flush()

    # ------------------------------------------
    # Release unused reservation
    # ------------------------------------------

    def release_reservation(
        self,
        db: Session,
        reservation_id: str,
    ) -> None:
        record = db.get(UsageQuotaRecord, reservation_id)
        if record is None:
            return
        if record.status != "reserved":
            return
        record.status = "released"
        record.completed_at = datetime.now(timezone.utc)
        db.flush()

    # ------------------------------------------
    # Record failure
    # ------------------------------------------

    def record_failure(
        self,
        db: Session,
        reservation_id: str,
    ) -> None:
        record = db.get(UsageQuotaRecord, reservation_id)
        if record is None:
            return
        if record.status != "reserved":
            return
        record.status = "failed"
        record.completed_at = datetime.now(timezone.utc)
        db.flush()

    # ------------------------------------------
    # Expire stale reservations
    # ------------------------------------------

    def expire_stale_reservations(self, db: Session) -> int:
        """
        Mark reserved records older than the configured
        expiry window as expired.

        Returns the number of records expired.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(
            seconds=settings.QUOTA_RESERVATION_EXPIRY_SECONDS,
        )
        rows = (
            db.query(UsageQuotaRecord)
            .filter(
                UsageQuotaRecord.status == "reserved",
                UsageQuotaRecord.created_at < cutoff,
            )
            .all()
        )
        count = 0
        for row in rows:
            row.status = "expired"
            row.completed_at = datetime.now(timezone.utc)
            count += 1
        if count:
            db.flush()
        return count

    # ------------------------------------------
    # Usage summary
    # ------------------------------------------

    def get_usage_summary(
        self,
        db: Session,
        provider: str,
        resource_category: str,
        window: str = "day",
        *,
        session_id: str | None = None,
    ) -> dict:
        since = _window_start(window)
        used = self._aggregate_usage(
            db,
            provider,
            resource_category,
            since,
            session_id=session_id,
        )
        key = (provider, resource_category)
        limit = _QUOTA_LIMITS.get(key, (None, None))[0]
        return {
            "provider": provider,
            "resource_category": resource_category,
            "window": window,
            "used": used,
            "limit": limit,
            "remaining": max(0, limit - used) if limit is not None else None,
        }

    # ------------------------------------------
    # Remaining
    # ------------------------------------------

    def get_remaining(
        self,
        db: Session,
        provider: str,
        resource_category: str,
        *,
        session_id: str | None = None,
        execution_id: str | None = None,
    ) -> int | None:
        key = (provider, resource_category)
        if key not in _QUOTA_LIMITS:
            return None
        limit, window = _QUOTA_LIMITS[key]
        since = _window_start(window)
        used = self._aggregate_usage(
            db,
            provider,
            resource_category,
            since,
            session_id=session_id if window == "session" else None,
            execution_id=execution_id if window == "execution" else None,
        )
        return max(0, limit - used)


quota_service = QuotaService()
