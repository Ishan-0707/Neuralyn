"""
=========================================
Neuralyn AI
config.py

Central configuration loader.

Author: Ishan Kumar
=========================================
"""

from dotenv import load_dotenv
import os
import secrets
from urllib.parse import urlsplit

load_dotenv()


class Settings:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite").strip()
    GEMINI_FALLBACK_MODELS = tuple(
        m.strip()
        for m in (os.getenv("GEMINI_FALLBACK_MODELS") or "gemini-2.5-flash,gemini-3.8-flash").split(",")
        if m.strip()
    )
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
    GROQ_FALLBACK_MODELS = tuple(
        m.strip()
        for m in (os.getenv("GROQ_FALLBACK_MODELS") or "openai/gpt-oss-20b").split(",")
        if m.strip()
    )
    GROQ_TIMEOUT_MS = int(os.getenv("GROQ_TIMEOUT_MS") or "25000")
    GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES") or "1")
    LLM_FALLBACK_SEQUENCE = tuple(
        item.strip()
        for item in (os.getenv("LLM_FALLBACK_SEQUENCE") or "").split(",")
        if item.strip()
    )
    FRONTEND_ORIGINS = tuple(
        origin.strip()
        for origin in (
            os.getenv("FRONTEND_ORIGINS")
            or "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",")
        if origin.strip()
    )
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
    if ENVIRONMENT not in {"development", "production"}:
        raise ValueError("ENVIRONMENT must be either development or production.")
    if ENVIRONMENT == "production":
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is required in production.")
        if not TAVILY_API_KEY:
            raise ValueError("TAVILY_API_KEY is required in production.")
        if not os.getenv("FRONTEND_ORIGINS", "").strip() or not FRONTEND_ORIGINS:
            raise ValueError("FRONTEND_ORIGINS must be explicitly configured in production.")
        if "*" in FRONTEND_ORIGINS:
            raise ValueError("Wildcard CORS origins are not allowed in production.")
        for origin in FRONTEND_ORIGINS:
            try:
                parsed_origin = urlsplit(origin)
                valid_origin = (
                    parsed_origin.scheme in {"http", "https"}
                    and parsed_origin.hostname is not None
                    and parsed_origin.username is None
                    and parsed_origin.password is None
                    and parsed_origin.path == ""
                    and parsed_origin.query == ""
                    and parsed_origin.fragment == ""
                    and parsed_origin.port != 0
                    and not parsed_origin.netloc.endswith(":")
                    and "*" not in parsed_origin.netloc
                    and origin == f"{parsed_origin.scheme}://{parsed_origin.netloc}"
                    and parsed_origin.hostname == parsed_origin.hostname.lower()
                )
            except ValueError:
                valid_origin = False
            if not valid_origin:
                raise ValueError("FRONTEND_ORIGINS entries must be exact http(s) origins.")
    CHROMA_PATH = os.getenv("CHROMA_PATH") or "data/chroma"
    CHROMA_API_KEY = (os.getenv("CHROMA_API_KEY") or "").strip() or None
    CHROMA_TENANT = (os.getenv("CHROMA_TENANT") or "").strip() or None
    CHROMA_DATABASE = (os.getenv("CHROMA_DATABASE") or "").strip() or None
    CHROMA_SERVER_HOST = (os.getenv("CHROMA_SERVER_HOST") or "").strip() or None
    CHROMA_SERVER_PORT = int(os.getenv("CHROMA_SERVER_PORT") or "8000")
    CHROMA_SERVER_SSL = (os.getenv("CHROMA_SERVER_SSL") or "true").strip().lower() in {"1", "true", "yes"}
    if (
        ENVIRONMENT == "production"
        and not CHROMA_API_KEY
        and not CHROMA_SERVER_HOST
        and not os.path.isabs(os.path.expanduser(CHROMA_PATH))
    ):
        raise ValueError(
            "Production Chroma persistence requires an absolute CHROMA_PATH (persistent disk) "
            "or external Chroma configuration (CHROMA_API_KEY / CHROMA_SERVER_HOST)."
        )
    GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS") or "25000")
    GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES") or "1")
    REQUEST_DEADLINE_SECONDS = int(os.getenv("REQUEST_DEADLINE_SECONDS") or "180")
    MAX_REQUEST_BODY_BYTES = int(os.getenv("MAX_REQUEST_BODY_BYTES") or "65536")
    TAVILY_TIMEOUT_SECONDS = float(os.getenv("TAVILY_TIMEOUT_SECONDS") or "15")
    CHAT_REQUESTS_PER_MINUTE = int(os.getenv("CHAT_REQUESTS_PER_MINUTE") or "5")
    CHROMA_RELEVANCE_THRESHOLD = float(os.getenv("CHROMA_RELEVANCE_THRESHOLD") or "0.75")
    CHROMA_TOP_K = int(os.getenv("CHROMA_TOP_K") or "5")
    MEMORY_RETENTION_DAYS = int(os.getenv("MEMORY_RETENTION_DAYS") or "365")
    SESSION_TOKEN_TTL_SECONDS = int(os.getenv("SESSION_TOKEN_TTL_SECONDS") or "2592000")
    if SESSION_TOKEN_TTL_SECONDS < 1:
        raise ValueError("SESSION_TOKEN_TTL_SECONDS must be positive.")
    if MAX_REQUEST_BODY_BYTES < 1:
        raise ValueError("MAX_REQUEST_BODY_BYTES must be positive.")
    configured_session_signing_key = os.getenv("SESSION_SIGNING_KEY")
    SESSION_SIGNING_KEY = (
        configured_session_signing_key.strip()
        if configured_session_signing_key and configured_session_signing_key.strip()
        else secrets.token_urlsafe(32)
    )
    if ENVIRONMENT == "production":
        if not configured_session_signing_key or not configured_session_signing_key.strip():
            raise ValueError("SESSION_SIGNING_KEY is required in production.")
        if len(SESSION_SIGNING_KEY) < 32:
            raise ValueError("SESSION_SIGNING_KEY must be at least 32 characters in production.")

    # =========================================
    # Quota & Budget Controls (Phase 11)
    # =========================================
    QUOTA_GEMINI_REQUESTS_PER_DAY = int(os.getenv("QUOTA_GEMINI_REQUESTS_PER_DAY") or "1500")
    QUOTA_GEMINI_TOKENS_PER_DAY = int(os.getenv("QUOTA_GEMINI_TOKENS_PER_DAY") or "1000000")
    QUOTA_GROQ_REQUESTS_PER_DAY = int(os.getenv("QUOTA_GROQ_REQUESTS_PER_DAY") or "1000")
    QUOTA_GROQ_TOKENS_PER_DAY = int(os.getenv("QUOTA_GROQ_TOKENS_PER_DAY") or "500000")
    QUOTA_TAVILY_SEARCHES_PER_MONTH = int(os.getenv("QUOTA_TAVILY_SEARCHES_PER_MONTH") or "1000")
    QUOTA_TAVILY_SEARCHES_PER_DAY = int(os.getenv("QUOTA_TAVILY_SEARCHES_PER_DAY") or "100")
    QUOTA_RESEARCH_TASKS_PER_EXECUTION = int(os.getenv("QUOTA_RESEARCH_TASKS_PER_EXECUTION") or "20")
    QUOTA_RESEARCH_ITERATIONS_PER_EXECUTION = int(os.getenv("QUOTA_RESEARCH_ITERATIONS_PER_EXECUTION") or "3")
    QUOTA_DOCUMENT_CHUNKS_PER_SESSION = int(os.getenv("QUOTA_DOCUMENT_CHUNKS_PER_SESSION") or "500")
    QUOTA_MEMORY_RECORDS_PER_SESSION = int(os.getenv("QUOTA_MEMORY_RECORDS_PER_SESSION") or "1000")
    QUOTA_REPORTS_PER_DAY = int(os.getenv("QUOTA_REPORTS_PER_DAY") or "10")
    QUOTA_CONCURRENT_REQUESTS = int(os.getenv("QUOTA_CONCURRENT_REQUESTS") or "2")
    QUOTA_RESERVATION_EXPIRY_SECONDS = int(os.getenv("QUOTA_RESERVATION_EXPIRY_SECONDS") or "300")

    PROJECT_NAME = "Neuralyn AI"
    VERSION = "1.0.0"

    MAX_WEB_RESULTS = 5
    MAX_OUTPUT_TOKENS = 2048
    STRUCTURED_MAX_OUTPUT_TOKENS = int(os.getenv("STRUCTURED_MAX_OUTPUT_TOKENS") or "8192")

    LOG_LEVEL = "INFO"


settings = Settings()