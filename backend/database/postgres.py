"""
=========================================
Neuralyn AI
postgres.py

PostgreSQL Database Configuration

Author: Ishan Kumar
=========================================
"""

import os

from dotenv import load_dotenv

from sqlalchemy import create_engine
from sqlalchemy import text

from sqlalchemy.orm import (
    sessionmaker,
    declarative_base
)

load_dotenv()


def normalize_database_url(url: str) -> str:
    """Ensure Render/Heroku postgres:// or postgresql:// URLs use psycopg v3 driver."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


RAW_DATABASE_URL = os.getenv("DATABASE_URL")

if not RAW_DATABASE_URL:
    raise ValueError(
        "DATABASE_URL not found in .env"
    )

DATABASE_URL = normalize_database_url(RAW_DATABASE_URL)


engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10
)


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)


Base = declarative_base()

MIGRATION_HEAD = "0018_eval_benchmarks"


def verify_database_schema():
    with engine.connect() as connection:
        current_revision = connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one_or_none()
    if current_revision != MIGRATION_HEAD:
        raise RuntimeError(
            f"Database schema revision is {current_revision!r}; run `alembic upgrade head` "
            f"from the backend directory (expected {MIGRATION_HEAD!r})."
        )


def get_db():
    """
    Provides a database session for FastAPI
    or service-layer operations.
    """

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
