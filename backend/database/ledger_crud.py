"""
=========================================
Neuralyn AI
ledger_crud.py

Phase 5 — Evidence Ledger Foundation
CRUD operations for evidence sources, evidence records, claims,
and claim-evidence relationships.

All writes are session-scoped.  Cross-user leakage is prevented by
including session_id in every WHERE clause that touches user data.

Author: Ishan Kumar
=========================================
"""

import hashlib
import re
from datetime import datetime, timezone
from typing import Sequence
from urllib.parse import urlsplit, urlencode, parse_qsl
from uuid import uuid4

from sqlalchemy import and_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database.ledger_models import (
    Claim,
    ClaimEvidenceLink,
    EvidenceRecord,
    EvidenceSource,
)
from schemas.ledger_schema import (
    ClaimCreate,
    ClaimEvidenceLinkCreate,
    ClaimVerificationUpdate,
    EvidenceRecordCreate,
    EvidenceSourceCreate,
)


# ---------------------------------------------------------------------------
# Source identity / deduplication helpers
# ---------------------------------------------------------------------------

# Tracking-only query parameters stripped before hashing the URL.
# Meaningful parameters (id, page, q, ref, source, content, etc.) are retained
# so content-selecting parameters are never blindly stripped.
_TRACKING_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "utm_id", "fbclid", "gclid", "dclid", "msclkid", "ttclid",
    "mc_cid", "mc_eid", "yclid", "igshid", "_ga", "_gl",
})


def _normalize_url_for_key(url: str) -> str | None:
    """
    Return a normalised URL string suitable for fingerprinting, or None if
    the URL is not a valid http/https URL.

    Rules:
    * Scheme is lowercased (http and https remain distinct).
    * Host is lowercased; default ports (:80 for http, :443 for https) are stripped.
    * Path trailing slash is stripped.
    * Tracking-only query parameters are removed.
    * Fragment is stripped.
    * Meaningful query parameters (including ref, source, content, id, page, q)
      are retained and sorted for stability.
    """
    try:
        parts = urlsplit(url.strip())
    except Exception:
        return None

    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        return None
    if not parts.netloc:
        return None

    netloc = parts.netloc.lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]

    filtered_params = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS
    ]
    # Sort for stability across different parameter orderings
    filtered_params.sort()
    clean_query = urlencode(filtered_params)

    normalised = (
        f"{scheme}://"
        f"{netloc}"
        f"{parts.path.rstrip('/')}"
    )
    if clean_query:
        normalised += f"?{clean_query}"
    return normalised


def _extract_domain(url: str | None) -> str | None:
    """Extract the registered domain from a URL for the domain field."""
    if not url:
        return None
    try:
        host = urlsplit(url).netloc.lower()
        # Strip port
        host = host.split(":")[0]
        return host or None
    except Exception:
        return None


def compute_source_key(original_url: str | None, title: str, domain: str | None) -> tuple[str, str]:
    """
    Return (source_key, key_type).

    URL-keyed:
      SHA-256 of normalised URL string (tracking params stripped, host lowercased).

    Title+domain-keyed (fallback when URL is absent or non-HTTP/S):
      SHA-256 of "title:<title[:300].casefold()>|domain:<domain.casefold()>"
    """
    if original_url:
        normalised = _normalize_url_for_key(original_url)
        if normalised:
            key = hashlib.sha256(normalised.encode()).hexdigest()
            return key, "url"

    # Fallback: title + domain
    safe_title = str(title or "").casefold()[:300]
    safe_domain = str(domain or "").casefold()
    raw = f"title:{safe_title}|domain:{safe_domain}"
    key = hashlib.sha256(raw.encode()).hexdigest()
    return key, "title_domain"


def compute_content_hash(snippet: str) -> str:
    """SHA-256 of the stripped snippet text."""
    return hashlib.sha256(snippet.strip().encode()).hexdigest()


# ---------------------------------------------------------------------------
# EvidenceSource CRUD
# ---------------------------------------------------------------------------

def get_or_create_evidence_source(
    db: Session,
    payload: EvidenceSourceCreate,
) -> EvidenceSource:
    """
    Return an existing EvidenceSource matching the computed source_key, or
    create a new one.

    This is the canonical deduplication point.  Callers must not create
    EvidenceSource rows directly.

    Thread-safety:
      Uses INSERT-then-SELECT on IntegrityError (uq_evidence_sources_key)
      to handle concurrent creation gracefully.
    """
    source_key, key_type = compute_source_key(
        payload.original_url,
        payload.title,
        payload.domain,
    )
    domain = payload.domain or _extract_domain(payload.original_url)

    existing = db.execute(
        select(EvidenceSource).where(EvidenceSource.source_key == source_key)
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    new_source = EvidenceSource(
        id=str(uuid4()),
        source_key=source_key,
        key_type=key_type,
        original_url=payload.original_url,
        title=str(payload.title or "Untitled source")[:300],
        domain=domain[:253] if domain else None,
        relevance_score=payload.relevance_score,
        created_at=datetime.now(timezone.utc),
    )
    db.add(new_source)
    try:
        db.flush()
        return new_source
    except IntegrityError:
        db.rollback()
        return db.execute(
            select(EvidenceSource).where(EvidenceSource.source_key == source_key)
        ).scalar_one()


def get_evidence_source(db: Session, source_id: str) -> EvidenceSource | None:
    return db.get(EvidenceSource, source_id)


# ---------------------------------------------------------------------------
# EvidenceRecord CRUD
# ---------------------------------------------------------------------------

def create_evidence_record(
    db: Session,
    payload: EvidenceRecordCreate,
) -> EvidenceRecord:
    """
    Persist one evidence excerpt.

    Does NOT deduplicate excerpts within the same task execution — different
    excerpts from the same source are intentionally separate rows.  Content
    hash is stored so callers can detect duplicates if needed.
    """
    record = EvidenceRecord(
        id=str(uuid4()),
        session_id=payload.session_id,
        plan_id=payload.plan_id,
        task_id=payload.task_id,
        source_id=payload.source_id,
        execution_id=payload.execution_id,
        execution_generation=payload.execution_generation,
        snippet=payload.snippet,
        position=payload.position,
        content_hash=compute_content_hash(payload.snippet),
        normalization_version=1,
        provider=payload.provider,
        collected_at=datetime.now(timezone.utc),
    )
    db.add(record)
    db.flush()
    return record


def get_evidence_records_for_task(
    db: Session,
    session_id: str,
    plan_id: str,
    task_id: str,
) -> Sequence[EvidenceRecord]:
    """Return all evidence records for a task, ordered by position."""
    return db.execute(
        select(EvidenceRecord)
        .where(
            and_(
                EvidenceRecord.session_id == session_id,
                EvidenceRecord.plan_id == plan_id,
                EvidenceRecord.task_id == task_id,
            )
        )
        .order_by(EvidenceRecord.position)
    ).scalars().all()


def get_evidence_records_for_execution(
    db: Session,
    session_id: str,
    execution_id: str,
    execution_generation: int,
) -> Sequence[EvidenceRecord]:
    """Return all evidence records collected during a specific execution."""
    return db.execute(
        select(EvidenceRecord)
        .where(
            and_(
                EvidenceRecord.session_id == session_id,
                EvidenceRecord.execution_id == execution_id,
                EvidenceRecord.execution_generation == execution_generation,
            )
        )
        .order_by(EvidenceRecord.plan_id, EvidenceRecord.task_id, EvidenceRecord.position)
    ).scalars().all()


# ---------------------------------------------------------------------------
# Claim CRUD
# ---------------------------------------------------------------------------

def create_claim(db: Session, payload: ClaimCreate) -> Claim:
    """
    Persist a new claim.  verification_state defaults to 'unverified'.
    The Fact Checker updates it via update_claim_verification.
    """
    claim = Claim(
        id=str(uuid4()),
        external_claim_id=payload.external_claim_id,
        idempotency_key=payload.idempotency_key,
        session_id=payload.session_id,
        plan_id=payload.plan_id,
        task_id=payload.task_id,
        execution_id=payload.execution_id,
        execution_generation=payload.execution_generation,
        claim_text=payload.claim_text,
        claim_type=payload.claim_type,
        originating_agent=payload.originating_agent,
        verification_state=payload.verification_state,
        rationale=payload.rationale,
        created_at=datetime.now(timezone.utc),
        verified_at=None,
    )
    db.add(claim)
    db.flush()
    return claim


def update_claim_verification(
    db: Session,
    claim_id: str,
    session_id: str,
    update: ClaimVerificationUpdate,
) -> Claim | None:
    """
    Update verification_state and rationale for an existing claim.
    session_id is enforced to prevent cross-user updates.
    Returns None if the claim is not found or does not belong to this session.
    """
    claim = db.execute(
        select(Claim).where(
            and_(Claim.id == claim_id, Claim.session_id == session_id)
        )
    ).scalar_one_or_none()
    if claim is None:
        return None
    claim.verification_state = update.verification_state
    claim.rationale = update.rationale
    claim.verified_at = datetime.now(timezone.utc)
    db.flush()
    return claim


def get_claims_for_task(
    db: Session,
    session_id: str,
    plan_id: str,
    task_id: str,
) -> Sequence[Claim]:
    """Return all claims for a task, ordered by creation time."""
    return db.execute(
        select(Claim)
        .where(
            and_(
                Claim.session_id == session_id,
                Claim.plan_id == plan_id,
                Claim.task_id == task_id,
            )
        )
        .order_by(Claim.created_at)
    ).scalars().all()


def get_claims_for_plan(
    db: Session,
    session_id: str,
    plan_id: str,
) -> Sequence[Claim]:
    """Return all claims for a plan, ordered by creation time."""
    return db.execute(
        select(Claim)
        .where(
            and_(
                Claim.session_id == session_id,
                Claim.plan_id == plan_id,
            )
        )
        .order_by(Claim.created_at)
    ).scalars().all()


def get_claims_for_execution(
    db: Session,
    session_id: str,
    execution_id: str,
    execution_generation: int,
) -> Sequence[Claim]:
    """Return claims from a specific execution generation."""
    return db.execute(
        select(Claim)
        .where(
            and_(
                Claim.session_id == session_id,
                Claim.execution_id == execution_id,
                Claim.execution_generation == execution_generation,
            )
        )
        .order_by(Claim.created_at)
    ).scalars().all()


# ---------------------------------------------------------------------------
# ClaimEvidenceLink CRUD
# ---------------------------------------------------------------------------

def create_claim_evidence_link(
    db: Session,
    payload: ClaimEvidenceLinkCreate,
) -> ClaimEvidenceLink:
    """
    Record a typed relationship between a claim and an evidence record.

    The unique constraint (claim_id, evidence_record_id, relationship_type)
    prevents duplicate links of the same type between the same pair.
    """
    link = ClaimEvidenceLink(
        id=str(uuid4()),
        claim_id=payload.claim_id,
        evidence_record_id=payload.evidence_record_id,
        relationship_type=payload.relationship_type,
        agent_role=payload.agent_role,
        confidence=payload.confidence,
        execution_id=payload.execution_id,
        execution_generation=payload.execution_generation,
        rationale=payload.rationale,
        metadata_json=payload.metadata_json,
        created_at=datetime.now(timezone.utc),
    )
    db.add(link)
    db.flush()
    return link


def get_links_for_claim(
    db: Session,
    claim_id: str,
) -> Sequence[ClaimEvidenceLink]:
    """Return all evidence links for a claim."""
    return db.execute(
        select(ClaimEvidenceLink)
        .where(ClaimEvidenceLink.claim_id == claim_id)
        .order_by(ClaimEvidenceLink.created_at)
    ).scalars().all()


def get_links_for_evidence_record(
    db: Session,
    evidence_record_id: str,
) -> Sequence[ClaimEvidenceLink]:
    """Return all claim links for an evidence record."""
    return db.execute(
        select(ClaimEvidenceLink)
        .where(ClaimEvidenceLink.evidence_record_id == evidence_record_id)
        .order_by(ClaimEvidenceLink.created_at)
    ).scalars().all()


def get_supporting_evidence_for_claim(
    db: Session,
    claim_id: str,
) -> Sequence[ClaimEvidenceLink]:
    """Return only 'supports' and 'verifies' links for a claim."""
    return db.execute(
        select(ClaimEvidenceLink)
        .where(
            and_(
                ClaimEvidenceLink.claim_id == claim_id,
                ClaimEvidenceLink.relationship_type.in_(["supports", "verifies"]),
            )
        )
    ).scalars().all()


def get_contradicting_evidence_for_claim(
    db: Session,
    claim_id: str,
) -> Sequence[ClaimEvidenceLink]:
    """Return 'contradicts', 'challenges', and 'refutes' links for a claim."""
    return db.execute(
        select(ClaimEvidenceLink)
        .where(
            and_(
                ClaimEvidenceLink.claim_id == claim_id,
                ClaimEvidenceLink.relationship_type.in_(["contradicts", "challenges", "refutes"]),
            )
        )
    ).scalars().all()
