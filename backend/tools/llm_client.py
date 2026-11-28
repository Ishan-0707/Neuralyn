"""
=========================================
Neuralyn AI
llm_client.py

Gemini API Wrapper

Author: Ishan Kumar
=========================================
"""

import json
import os
import time
from typing import Any, TypeVar

from google import genai
from dotenv import load_dotenv
from google.genai import types
try:
    from groq import Groq
except ImportError:  # pragma: no cover - optional runtime fallback if SDK not installed
    Groq = None
from pydantic import BaseModel, ValidationError

from utils.logger import logger
from utils.config import settings
from utils.request_budget import ensure_time_remaining, seconds_remaining
from services.quota_service import quota_service, QuotaExhaustedError
from database.postgres import SessionLocal


load_dotenv()


class GeminiQuotaError(Exception):
    """
    Raised when the Gemini API project quota
    has been exhausted.
    """

    pass


class StructuredResponseError(Exception):
    """The model returned content that did not match the requested schema."""


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


def pydantic_to_groq_strict_schema(schema_cls: type[BaseModel]) -> dict[str, Any]:
    """
    Convert a Pydantic v2 BaseModel into a Groq-compatible strict JSON Schema.
    Resolves $defs/$ref, enforces additionalProperties=False and required=all keys
    on every object, and strips keywords unsupported by strict mode while preserving
    full Pydantic validation on the parsed response.
    """
    raw_schema = schema_cls.model_json_schema()
    defs = raw_schema.get("$defs", {})

    def _transform(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            target = defs.get(ref_name, {})
            return _transform(dict(target))

        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in {"$defs", "title", "default", "format", "maxLength", "minLength", "minimum", "maximum"}:
                continue
            if key == "properties" and isinstance(value, dict):
                out["properties"] = {prop: _transform(sub) for prop, sub in value.items()}
            elif key == "items":
                out["items"] = _transform(value)
            elif key == "anyOf" and isinstance(value, list):
                out["anyOf"] = [_transform(item) for item in value]
            else:
                out[key] = value

        if out.get("type") == "object" or "properties" in out:
            out["type"] = "object"
            props = out.get("properties", {})
            out["properties"] = props
            out["required"] = list(props.keys())
            out["additionalProperties"] = False
        return out

    transformed = _transform(raw_schema)
    return {
        "name": schema_cls.__name__,
        "strict": True,
        "schema": transformed,
    }


class LLMClient:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is required for Gemini requests."
            )

        self.api_key = api_key
        self.model = settings.GEMINI_MODEL
        self.fallback_models = [m for m in settings.GEMINI_FALLBACK_MODELS if m != self.model]
        self._model_cooldowns: dict[str, float] = {}
        self._circuit_failures: dict[str, int] = {}
        self._circuit_threshold = 3
        self.last_telemetry: dict[str, Any] | None = None
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=settings.GEMINI_TIMEOUT_MS),
        )

        self.groq_api_key = os.getenv("GROQ_API_KEY") or settings.GROQ_API_KEY
        self.groq_model = settings.GROQ_MODEL
        self.groq_fallback_models = [m for m in settings.GROQ_FALLBACK_MODELS if m != self.groq_model]
        self.groq_max_retries = min(max(settings.GROQ_MAX_RETRIES, 0), 1)
        if self.groq_api_key and Groq is not None:
            self.groq_client = Groq(
                api_key=self.groq_api_key,
                timeout=max(1.0, settings.GROQ_TIMEOUT_MS / 1000.0),
            )
            logger.info("Groq Client Initialized Successfully")
        else:
            self.groq_client = None

        # Maximum number of retry attempts after
        # the initial Gemini request fails.
        self.max_retries = min(max(settings.GEMINI_MAX_RETRIES, 0), 1)

        # Initial delay between retries.
        self.retry_delay = 1

        logger.info(
            "Gemini Client Initialized Successfully"
        )

    def _is_quota_exhausted(
        self,
        error: Exception
    ) -> bool:
        """
        Determines whether the Gemini error indicates
        that the project's daily/free-tier quota has
        been exhausted.

        These errors should NOT be retried because
        waiting a few seconds will not restore the
        quota.
        """

        error_message = str(error).lower()

        quota_indicators = [
            "generate_content_free_tier_requests",
            "per-day",
            "per day",
            "daily quota",
            "quota exceeded for metric",
            "you exceeded your current quota"
        ]

        for indicator in quota_indicators:

            if indicator in error_message:

                return True

        return False

    def _is_retryable_error(
        self,
        error: Exception
    ) -> bool:
        """
        Determines whether a Gemini error is likely
        temporary and safe to retry.
        """

        error_message = str(error).lower()

        # A permanent quota exhaustion must never
        # enter the retry loop.
        if self._is_quota_exhausted(error):

            return False

        if isinstance(error, TimeoutError) or type(error).__name__ in {
            "ReadTimeout",
            "ConnectTimeout",
            "WriteTimeout",
            "PoolTimeout",
            "TimeoutException",
        }:
            return True

        retryable_status_codes = [
            "429",
            "500",
            "502",
            "503",
            "504"
        ]

        for status_code in retryable_status_codes:

            if status_code in error_message:

                return True

        retryable_messages = [
            "too many requests",
            "rate limit",
            "temporarily unavailable",
            "service unavailable",
            "internal server error",
            "bad gateway",
            "gateway timeout",
            "unavailable",
            "timed out",
            "timeout",
        ]

        for message in retryable_messages:

            if message in error_message:

                return True

        return False

    def generate_response(
        self,
        prompt: str,
        temperature: float = 0.3,
        max_output_tokens: int = 2048,
        response_schema: type[BaseModel] | None = None,
        db=None,
        session_id: str = "system",
        execution_id: str | None = None,
    ) -> str:
        # Pre-execution Quota reservation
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
                    provider="gemini",
                    operation="generate_response",
                    resource_category="request",
                    amount=1,
                    execution_id=execution_id,
                )
                if manage_db:
                    db_sess.commit()
            except QuotaExhaustedError as e:
                logger.error("Gemini request rejected: %s", str(e))
                if manage_db:
                    db_sess.close()
                raise GeminiQuotaError(f"Quota exhausted: {e}") from e
            except Exception as e:
                logger.warning("Could not reserve quota for Gemini request: %s", e)

        try:
            return self._execute_generate_response(
                prompt=prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_schema=response_schema,
                db_sess=db_sess,
                reservation_id=reservation_id,
                manage_db=manage_db,
                session_id=session_id,
                execution_id=execution_id,
            )
        finally:
            if manage_db and db_sess is not None:
                db_sess.close()

    def _build_candidate_chain(self) -> list[tuple[str, str]]:
        configured_seq = getattr(settings, "LLM_FALLBACK_SEQUENCE", ()) or ()
        if configured_seq and not hasattr(self, "_custom_candidates"):
            parsed: list[tuple[str, str]] = []
            for entry in configured_seq:
                if ":" in entry:
                    prov, mod = entry.split(":", 1)
                    prov = prov.strip().lower()
                    mod = mod.strip()
                    if prov == "groq" and getattr(self, "groq_client", None) is None:
                        continue
                    if prov in {"gemini", "groq"} and mod:
                        parsed.append((prov, mod))
            if parsed:
                return parsed

        primary_model = getattr(self, "model", settings.GEMINI_MODEL)
        fallbacks = list(getattr(self, "fallback_models", ()))
        chain: list[tuple[str, str]] = [("gemini", primary_model)]
        for mod in fallbacks:
            if ("gemini", mod) not in chain:
                chain.append(("gemini", mod))

        if getattr(self, "groq_client", None) is not None:
            groq_primary = getattr(self, "groq_model", settings.GROQ_MODEL)
            groq_fallbacks = list(getattr(self, "groq_fallback_models", ()))
            for mod in [groq_primary, *groq_fallbacks]:
                if mod and ("groq", mod) not in chain:
                    chain.append(("groq", mod))
        return chain

    def _record_circuit_failure(self, provider: str, model: str) -> None:
        failures = getattr(self, "_circuit_failures", None)
        cooldowns = getattr(self, "_model_cooldowns", None)
        if failures is None or cooldowns is None:
            return
        key = f"{provider}:{model}"
        failures[key] = failures.get(key, 0) + 1
        threshold = getattr(self, "_circuit_threshold", 3)
        if failures[key] >= threshold:
            cooldowns[key] = time.monotonic() + 120.0
            logger.warning("Circuit breaker opened for %s:%s after %s consecutive failures.", provider, model, failures[key])

    def _reset_circuit_failure(self, provider: str, model: str) -> None:
        failures = getattr(self, "_circuit_failures", None)
        if failures is not None:
            failures.pop(f"{provider}:{model}", None)

    def _execute_generate_response(
        self,
        prompt: str,
        temperature: float,
        max_output_tokens: int,
        response_schema: type[BaseModel] | None,
        db_sess,
        reservation_id: str | None,
        manage_db: bool,
        session_id: str = "system",
        execution_id: str | None = None,
    ) -> str:
        all_candidates = self._build_candidate_chain()
        cooldowns = getattr(self, "_model_cooldowns", None)
        if cooldowns:
            now_mono = time.monotonic()
            active_candidates = [
                (prov, mod)
                for prov, mod in all_candidates
                if cooldowns.get(f"{prov}:{mod}", 0.0) <= now_mono and cooldowns.get(mod, 0.0) <= now_mono
            ]
            candidate_models = active_candidates if active_candidates else [all_candidates[-1]]
        else:
            candidate_models = all_candidates

        active_provider = "gemini"
        active_reservation_id = reservation_id
        fallback_reason: str | None = None
        total_retries = 0

        for model_idx, (active_provider_candidate, active_model) in enumerate(candidate_models):
            if active_provider_candidate != active_provider:
                # Close out previous provider's request reservation before reserving for the new provider
                if db_sess is not None and active_reservation_id is not None:
                    try:
                        quota_service.record_failure(db=db_sess, reservation_id=active_reservation_id)
                        if manage_db:
                            db_sess.commit()
                    except Exception:
                        pass
                    active_reservation_id = None
                active_provider = active_provider_candidate
                if db_sess is not None:
                    try:
                        active_reservation_id = quota_service.reserve(
                            db=db_sess,
                            session_id=session_id,
                            provider=active_provider,
                            operation="generate_response",
                            resource_category="request",
                            amount=1,
                            execution_id=execution_id,
                        )
                        if manage_db:
                            db_sess.commit()
                    except QuotaExhaustedError:
                        logger.warning("Quota exhausted for fallback provider %s.", active_provider)
                        if model_idx < len(candidate_models) - 1:
                            continue
                        raise GeminiQuotaError(f"{active_provider.title()} API quota has been exhausted.")
                    except Exception as e:
                        logger.warning("Could not reserve quota for %s request: %s", active_provider, type(e).__name__)

            max_retries_for_provider = (
                getattr(self, "groq_max_retries", self.max_retries)
                if active_provider == "groq"
                else self.max_retries
            )

            for attempt in range(max_retries_for_provider + 1):
                ensure_time_remaining()
                attempt_start = time.monotonic()
                call_client = self.client
                close_client = False
                remaining = seconds_remaining()
                if active_provider == "gemini" and remaining is not None:
                    timeout_ms = max(1000, min(settings.GEMINI_TIMEOUT_MS, int(remaining * 1000)))
                    call_client = genai.Client(
                        api_key=self.api_key,
                        http_options=types.HttpOptions(timeout=timeout_ms),
                    )
                    close_client = True

                try:
                    if remaining is not None and remaining < 1:
                        ensure_time_remaining()

                    token_cap = (
                        settings.STRUCTURED_MAX_OUTPUT_TOKENS
                        if response_schema is not None
                        else settings.MAX_OUTPUT_TOKENS
                    )
                    capped_tokens = min(max_output_tokens, token_cap)
                    actual_tokens = None
                    prompt_tokens = None
                    completion_tokens = None
                    response_text = ""

                    if active_provider == "groq":
                        groq_kwargs: dict[str, Any] = {
                            "model": active_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": temperature,
                            "max_tokens": capped_tokens,
                        }
                        if response_schema is not None:
                            groq_kwargs["response_format"] = {
                                "type": "json_schema",
                                "json_schema": pydantic_to_groq_strict_schema(response_schema),
                            }
                        groq_resp = self.groq_client.chat.completions.create(**groq_kwargs)
                        choices = getattr(groq_resp, "choices", None) or []
                        if choices:
                            response_text = (getattr(choices[0].message, "content", None) or "").strip()
                        usage = getattr(groq_resp, "usage", None)
                        if usage is not None:
                            prompt_tokens = getattr(usage, "prompt_tokens", None)
                            completion_tokens = getattr(usage, "completion_tokens", None)
                            actual_tokens = getattr(usage, "total_tokens", None)
                            if actual_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
                                actual_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
                    else:
                        config_kwargs = dict(
                            temperature=temperature,
                            max_output_tokens=capped_tokens,
                            response_mime_type="application/json" if response_schema else None,
                            response_schema=response_schema,
                        )
                        if response_schema is not None and hasattr(types, "ThinkingConfig") and (
                            "2.5" in active_model or "gemini-3" in active_model
                        ) and "2.0" not in active_model:
                            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

                        response = call_client.models.generate_content(
                            model=active_model,
                            contents=prompt,
                            config=types.GenerateContentConfig(**config_kwargs),
                        )
                        if getattr(response, "text", None):
                            response_text = response.text.strip()
                        usage_metadata = getattr(response, "usage_metadata", None)
                        if usage_metadata:
                            actual_tokens = getattr(usage_metadata, "total_token_count", None)
                            prompt_tokens = getattr(usage_metadata, "prompt_token_count", None)
                            completion_tokens = getattr(usage_metadata, "candidates_token_count", None)
                            if actual_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
                                actual_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

                    self._reset_circuit_failure(active_provider, active_model)
                    elapsed_ms = round((time.monotonic() - attempt_start) * 1000, 1)
                    estimated_tokens = None
                    if response_text and actual_tokens is None:
                        estimated_tokens = max(1, len(prompt.split()) + len(response_text.split()))

                    self.last_telemetry = {
                        "provider": active_provider,
                        "model": active_model,
                        "fallback_occurred": model_idx > 0,
                        "fallback_reason": fallback_reason,
                        "retry_count": total_retries,
                        "response_time_ms": elapsed_ms,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": actual_tokens if actual_tokens is not None else estimated_tokens,
                        "outcome": "succeeded",
                    }
                    logger.info(
                        "LLM Telemetry | provider=%s | model=%s | fallback=%s | retries=%s | ms=%s | tokens=%s",
                        active_provider,
                        active_model,
                        model_idx > 0,
                        total_retries,
                        elapsed_ms,
                        self.last_telemetry["total_tokens"],
                    )

                    if response_text:
                        if db_sess is not None and active_reservation_id is not None:
                            quota_service.record_usage(
                                db=db_sess,
                                reservation_id=active_reservation_id,
                                actual_amount=1,
                            )
                            token_amount = actual_tokens if actual_tokens is not None else estimated_tokens
                            if token_amount and token_amount > 0:
                                try:
                                    token_res_id = quota_service.reserve(
                                        db=db_sess,
                                        session_id=session_id,
                                        provider=active_provider,
                                        operation="generate_response_tokens",
                                        resource_category="token",
                                        amount=token_amount,
                                        execution_id=execution_id,
                                    )
                                    quota_service.record_usage(
                                        db=db_sess,
                                        reservation_id=token_res_id,
                                        actual_amount=actual_tokens,
                                        estimated_amount=estimated_tokens,
                                    )
                                except QuotaExhaustedError:
                                    logger.warning("%s token quota reached after response completion.", active_provider.title())
                            if manage_db:
                                db_sess.commit()
                        return response_text

                    if db_sess is not None and active_reservation_id is not None:
                        quota_service.record_usage(
                            db=db_sess,
                            reservation_id=active_reservation_id,
                            actual_amount=1,
                        )
                        if manage_db:
                            db_sess.commit()
                    return "No response generated."

                except Exception as e:
                    is_last_model = model_idx >= len(candidate_models) - 1
                    is_quota = self._is_quota_exhausted(e)
                    is_retryable = self._is_retryable_error(e)

                    err_code = getattr(e, "code", None) or getattr(e, "status_code", None)
                    err_status = getattr(e, "status", None)
                    logger.error(
                        "%s request failed | Model: %s | Attempt %s/%s | Error type: %s | Code: %s | Status: %s",
                        active_provider.title(),
                        active_model,
                        attempt + 1,
                        max_retries_for_provider + 1,
                        type(e).__name__,
                        err_code,
                        err_status,
                    )

                    if err_code == 404 and not is_last_model:
                        self._record_circuit_failure(active_provider, active_model)
                        if cooldowns is not None:
                            cooldowns[active_model] = time.monotonic() + 300.0
                            cooldowns[f"{active_provider}:{active_model}"] = time.monotonic() + 300.0
                        fallback_reason = f"{active_provider}:{active_model} returned 404"
                        next_prov, next_mod = candidate_models[model_idx + 1]
                        logger.warning(
                            "%s model %s returned 404; falling back to %s:%s.",
                            active_provider.title(),
                            active_model,
                            next_prov,
                            next_mod,
                        )
                        break

                    if is_quota:
                        self._record_circuit_failure(active_provider, active_model)
                        if cooldowns is not None:
                            cooldowns[active_model] = time.monotonic() + 120.0
                            cooldowns[f"{active_provider}:{active_model}"] = time.monotonic() + 120.0
                        if not is_last_model:
                            fallback_reason = f"{active_provider}:{active_model} quota exhausted"
                            next_prov, next_mod = candidate_models[model_idx + 1]
                            logger.warning(
                                "%s model %s quota exhausted; falling back to %s:%s.",
                                active_provider.title(),
                                active_model,
                                next_prov,
                                next_mod,
                            )
                            break
                        if db_sess is not None and active_reservation_id is not None:
                            try:
                                quota_service.record_failure(db=db_sess, reservation_id=active_reservation_id)
                                if manage_db:
                                    db_sess.commit()
                            except Exception:
                                pass
                        self.last_telemetry = {
                            "provider": active_provider,
                            "model": active_model,
                            "fallback_occurred": model_idx > 0,
                            "fallback_reason": fallback_reason or "quota exhausted",
                            "retry_count": total_retries,
                            "response_time_ms": round((time.monotonic() - attempt_start) * 1000, 1),
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "total_tokens": None,
                            "outcome": "failed_quota",
                        }
                        logger.error(
                            "LLM API quota has been exhausted across all configured providers. "
                            "Retrying will not help."
                        )
                        raise GeminiQuotaError(
                            "Gemini API quota has been exhausted."
                        ) from e

                    if not is_retryable:
                        if db_sess is not None and active_reservation_id is not None:
                            try:
                                quota_service.record_failure(db=db_sess, reservation_id=active_reservation_id)
                                if manage_db:
                                    db_sess.commit()
                            except Exception:
                                pass
                        self.last_telemetry = {
                            "provider": active_provider,
                            "model": active_model,
                            "fallback_occurred": model_idx > 0,
                            "fallback_reason": fallback_reason,
                            "retry_count": total_retries,
                            "response_time_ms": round((time.monotonic() - attempt_start) * 1000, 1),
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "total_tokens": None,
                            "outcome": f"failed_{type(e).__name__}",
                        }
                        raise

                    if attempt >= max_retries_for_provider:
                        self._record_circuit_failure(active_provider, active_model)
                        if not is_last_model:
                            fallback_reason = f"{active_provider}:{active_model} unavailable ({type(e).__name__})"
                            next_prov, next_mod = candidate_models[model_idx + 1]
                            logger.warning(
                                "%s model %s unavailable after retries; falling back to %s:%s.",
                                active_provider.title(),
                                active_model,
                                next_prov,
                                next_mod,
                            )
                            break
                        if db_sess is not None and active_reservation_id is not None:
                            try:
                                quota_service.record_failure(db=db_sess, reservation_id=active_reservation_id)
                                if manage_db:
                                    db_sess.commit()
                            except Exception:
                                pass
                        self.last_telemetry = {
                            "provider": active_provider,
                            "model": active_model,
                            "fallback_occurred": model_idx > 0,
                            "fallback_reason": fallback_reason,
                            "retry_count": total_retries,
                            "response_time_ms": round((time.monotonic() - attempt_start) * 1000, 1),
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "total_tokens": None,
                            "outcome": f"failed_{type(e).__name__}",
                        }
                        logger.error(
                            "LLM request failed after %s attempts.",
                            max_retries_for_provider + 1,
                        )
                        raise

                    delay = self.retry_delay * (2 ** attempt)
                    remaining = seconds_remaining()
                    if remaining is not None and delay + 1 >= remaining:
                        if db_sess is not None and active_reservation_id is not None:
                            try:
                                quota_service.record_failure(db=db_sess, reservation_id=active_reservation_id)
                                if manage_db:
                                    db_sess.commit()
                            except Exception:
                                pass
                        raise

                    total_retries += 1
                    logger.warning(
                        "Retrying %s request in %s seconds...",
                        active_provider.title(),
                        delay,
                    )
                    time.sleep(delay)

                finally:
                    if close_client:
                        call_client.close()


llm = None


def generate_response(
    prompt: str,
    temperature: float = 0.3,
    max_output_tokens: int = settings.MAX_OUTPUT_TOKENS,
    response_schema: type[BaseModel] | None = None,
    db=None,
    session_id: str = "system",
    execution_id: str | None = None,
):

    global llm
    if llm is None:
        llm = LLMClient()
    elif llm.client is None and not llm.api_key:
        llm = LLMClient()

    return llm.generate_response(

        prompt=prompt,

        temperature=temperature,

        max_output_tokens=max_output_tokens,

        response_schema=response_schema,

        db=db,

        session_id=session_id,

        execution_id=execution_id,

    )


def generate_structured_response(
    prompt: str,
    response_schema: type[ResponseModel],
    max_output_tokens: int = settings.STRUCTURED_MAX_OUTPUT_TOKENS,
    db=None,
    session_id: str = "system",
    execution_id: str | None = None,
) -> ResponseModel:
    last_error: ValidationError | None = None
    for attempt in range(2):
        response_text = generate_response(
            prompt,
            max_output_tokens=max_output_tokens,
            response_schema=response_schema,
            db=db,
            session_id=session_id,
            execution_id=execution_id,
        )
        cleaned_text = response_text.strip()
        if cleaned_text.startswith("```"):
            lines = cleaned_text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned_text = "\n".join(lines).strip()
        try:
            return response_schema.model_validate_json(cleaned_text)
        except ValidationError as error:
            last_error = error
            logger.warning(
                "Structured response validation failed | Schema=%s | Attempt=%s/2 | Chars=%s | Errors=%s",
                response_schema.__name__,
                attempt + 1,
                len(cleaned_text),
                len(error.errors()),
            )
    raise StructuredResponseError(
        f"Gemini response did not match {response_schema.__name__}."
    ) from last_error