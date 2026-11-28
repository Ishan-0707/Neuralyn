import hashlib
import time
from threading import Lock

from sqlalchemy import case, delete
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from database.models import RateLimitBucket

RATE_LIMIT_CLEANUP_INTERVAL_SECONDS = 300


class DatabaseRateLimiter:
    def __init__(self):
        self._lock = Lock()
        self._last_cleanup = 0

    def check(self, db: Session, key: str, limit: int, window_seconds: int) -> int | None:
        return self.check_many(db, [(key, limit, window_seconds)])

    def check_many(self, db: Session, checks: list[tuple[str, int, int]]) -> int | None:
        now = int(time.time())
        retry_afters = []
        table = RateLimitBucket.__table__
        dialect = db.get_bind().dialect.name
        if dialect == "postgresql":
            insert = postgresql_insert
        elif dialect == "sqlite":
            insert = sqlite_insert
        else:
            raise RuntimeError("The configured database does not support atomic rate limiting.")

        for key, limit, window_seconds in checks:
            retry_after = self._check_bucket(db, insert, table, key, limit, window_seconds, now)
            if retry_after is not None:
                retry_afters.append(retry_after)

        with self._lock:
            should_cleanup = now - self._last_cleanup >= RATE_LIMIT_CLEANUP_INTERVAL_SECONDS
            if should_cleanup:
                self._last_cleanup = now
        if should_cleanup:
            db.execute(delete(table).where(table.c.expires_at <= now))
        db.commit()
        return max(retry_afters) if retry_afters else None

    @staticmethod
    def _check_bucket(db, insert, table, key, limit, window_seconds, now):
        if limit < 1 or window_seconds < 1:
            raise ValueError("Rate-limit values must be positive.")

        window_start = now // window_seconds * window_seconds
        expires_at = window_start + window_seconds
        bucket_key = hashlib.sha256(
            f"{key}\0{limit}\0{window_seconds}".encode()
        ).hexdigest()
        statement = insert(table).values(
            bucket_key=bucket_key,
            window_start=window_start,
            expires_at=expires_at,
            request_count=1,
        )
        statement = statement.on_conflict_do_update(
            index_elements=[table.c.bucket_key],
            set_={
                "window_start": window_start,
                "expires_at": expires_at,
                "request_count": case(
                    (table.c.window_start == window_start, table.c.request_count + 1),
                    else_=1,
                ),
            },
        ).returning(table.c.request_count)

        request_count = db.scalar(statement)
        if request_count > limit:
            return max(1, expires_at - now)
        return None


chat_limiter = DatabaseRateLimiter()