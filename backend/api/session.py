import base64
import hashlib
import hmac
import time
from uuid import UUID, uuid4

from fastapi import Header, HTTPException

from utils.config import settings


def issue_session_token(session_id: str | None = None) -> tuple[str, str, int]:
    session_id = str(UUID(session_id)) if session_id else str(uuid4())
    expires_at = int(time.time()) + settings.SESSION_TOKEN_TTL_SECONDS
    payload = f"{session_id}.{expires_at}"
    signature = hmac.new(
        settings.SESSION_SIGNING_KEY.encode(), payload.encode(), hashlib.sha256
    ).digest()
    encoded_signature = base64.urlsafe_b64encode(signature).decode().rstrip("=")
    return f"{payload}.{encoded_signature}", session_id, expires_at


def validate_session_token(token: str) -> str:
    if len(token) > 512:
        raise HTTPException(status_code=401, detail="Invalid session token.")
    try:
        session_id, expires_text, supplied_signature = token.split(".")
        UUID(session_id)
        expires_at = int(expires_text)
        payload = f"{session_id}.{expires_at}"
        expected = hmac.new(
            settings.SESSION_SIGNING_KEY.encode(), payload.encode(), hashlib.sha256
        ).digest()
        supplied = base64.urlsafe_b64decode(supplied_signature + "=" * (-len(supplied_signature) % 4))
    except (ValueError, TypeError):
        raise HTTPException(status_code=401, detail="Invalid session token.")
    signature_valid = hmac.compare_digest(expected, supplied)
    if not signature_valid or expires_at <= int(time.time()):
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")
    return session_id


def get_session_id(
    authorization: str | None = Header(default=None),
) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A server-issued bearer session is required.")
    return validate_session_token(authorization.removeprefix("Bearer ").strip())