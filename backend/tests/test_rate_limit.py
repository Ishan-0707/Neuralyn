from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from sqlalchemy import create_engine
from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Base, RateLimitBucket
from utils.rate_limit import DatabaseRateLimiter, RATE_LIMIT_CLEANUP_INTERVAL_SECONDS
from utils import rate_limit as rate_limit_module


def test_database_rate_limit_is_atomic_shared_and_survives_limiter_recreation(tmp_path):
    database_path = tmp_path / "shared-limits.sqlite"
    engine = create_engine(
        f"sqlite+pysqlite:///{database_path}",
        connect_args={"timeout": 30},
    )
    Base.metadata.create_all(engine)
    workers = 16
    barrier = Barrier(workers)

    def attempt():
        barrier.wait()
        limiter = DatabaseRateLimiter()
        with Session(engine) as db:
            return limiter.check(db, "chat-ip:127.0.0.1", 5, 60)

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            outcomes = list(executor.map(lambda _: attempt(), range(workers)))

        assert outcomes.count(None) == 5
        assert len([retry_after for retry_after in outcomes if retry_after is not None]) == 11
        with Session(engine) as db:
            assert DatabaseRateLimiter().check(
                db, "chat-ip:127.0.0.1", 5, 60
            ) is not None
        engine.dispose()
        engine = create_engine(
            f"sqlite+pysqlite:///{database_path}",
            connect_args={"timeout": 30},
        )
        with Session(engine) as db:
            assert DatabaseRateLimiter().check(
                db, "chat-ip:127.0.0.1", 5, 60
            ) is not None
    finally:
        engine.dispose()


def test_expired_rate_limit_buckets_are_cleaned_up(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'expiry.sqlite'}")
    Base.metadata.create_all(engine)
    limiter = DatabaseRateLimiter()
    now = [0]
    monkeypatch.setattr(rate_limit_module.time, "time", lambda: now[0])

    try:
        with Session(engine) as db:
            assert limiter.check(db, "expired-bucket", 1, 60) is None
            now[0] = RATE_LIMIT_CLEANUP_INTERVAL_SECONDS
            limiter.check(db, "active", 1, 60)
            expired = db.scalar(
                select(RateLimitBucket).where(RateLimitBucket.window_start == 0)
            )
            assert expired is None
    finally:
        engine.dispose()