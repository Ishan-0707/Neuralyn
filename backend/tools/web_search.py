"""
=========================================
Neuralyn AI
web_search.py

Tavily Search Wrapper

Author: Ishan Kumar
=========================================
"""

import os
from threading import Lock
from dotenv import load_dotenv
from tavily import TavilyClient

from utils.logger import logger
from utils.config import settings
from utils.request_budget import ensure_time_remaining, seconds_remaining
from services.quota_service import quota_service, QuotaExhaustedError
from database.postgres import SessionLocal

load_dotenv()


class WebSearchClient:

    def __init__(self):

        self.client = None
        self._client_initialization_lock = Lock()

    def _get_client(self):
        if self.client is None:
            with self._client_initialization_lock:
                if self.client is None:
                    api_key = os.getenv("TAVILY_API_KEY")
                    if not api_key:
                        raise ValueError("TAVILY_API_KEY is required for web searches.")
                    self.client = TavilyClient(api_key=api_key)
                    logger.info("Tavily Client Initialized Successfully")
        return self.client

    def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "advanced",
        include_domains: list[str] | None = None,
        include_answer: bool = False,
        timeout: float | None = None,
        db=None,
        session_id: str = "system",
        execution_id: str | None = None,
    ):
        manage_db = False
        db_sess = db
        reservation_id = None
        if db_sess is None:
            try:
                db_sess = SessionLocal()
                manage_db = True
            except Exception:
                db_sess = None

        if db_sess is not None:
            try:
                reservation_id = quota_service.reserve(
                    db=db_sess,
                    session_id=session_id,
                    provider="tavily",
                    operation="search",
                    resource_category="search",
                    amount=1,
                    execution_id=execution_id,
                )
                if manage_db:
                    db_sess.commit()
            except QuotaExhaustedError as e:
                logger.error("Tavily search rejected: %s", str(e))
                if manage_db:
                    db_sess.close()
                raise
            except Exception as e:
                logger.warning("Could not reserve quota for Tavily search: %s", e)

        try:

            logger.info("Searching web query (%s characters).", len(query))

            ensure_time_remaining()
            remaining = seconds_remaining()
            configured_timeout = timeout or settings.TAVILY_TIMEOUT_SECONDS
            request_timeout = min(configured_timeout, remaining) if remaining is not None else configured_timeout
            response = self._get_client().search(

                query=query,

                search_depth=search_depth,

                max_results=min(max_results, settings.MAX_WEB_RESULTS),

                include_domains=include_domains or None,

                include_answer=include_answer,
                timeout=request_timeout

            )

            results = response.get("results", [])
            logger.info(
                f"Retrieved {len(results)} search results."
            )

            if db_sess is not None and reservation_id is not None:
                try:
                    quota_service.record_usage(
                        db=db_sess,
                        reservation_id=reservation_id,
                        actual_amount=1,
                    )
                    if manage_db:
                        db_sess.commit()
                except Exception as ex:
                    logger.warning("Failed to record Tavily usage: %s", ex)

            return results

        except Exception as e:

            logger.error("Tavily search failed | Error type: %s", type(e).__name__)

            if db_sess is not None and reservation_id is not None:
                try:
                    quota_service.record_failure(db=db_sess, reservation_id=reservation_id)
                    if manage_db:
                        db_sess.commit()
                except Exception:
                    pass

            raise
        finally:
            if manage_db and db_sess is not None:
                db_sess.close()


web_client = WebSearchClient()


def search_web(
    query: str,
    max_results: int = settings.MAX_WEB_RESULTS,
    search_depth: str = "advanced",
    include_domains: list[str] | None = None,
    db=None,
    session_id: str = "system",
    execution_id: str | None = None,
):

    return web_client.search(

        query=query,

        max_results=max_results,

        search_depth=search_depth,

        include_domains=include_domains,

        db=db,

        session_id=session_id,

        execution_id=execution_id,

    )