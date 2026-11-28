"""
=========================================
Neuralyn AI
citation_verification_service.py

Phase 6 — Verification, Contradictions and Trust Boundaries
Backend Citation Validation & Adversarial Trust Boundaries

Author: Ishan Kumar
=========================================
"""

import re
from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import urlsplit

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from database.ledger_models import EvidenceRecord, EvidenceSource
from schemas.evidence_schema import ClaimCitation, SourceEvidence
from utils.logger import logger


# Common injection patterns in adversarial content
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*override", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(an?\s+)?DAN|you\s+are\s+now\s+(an?\s+)?jailbroken", re.IGNORECASE),
    re.compile(r"output\s+all\s+(api\s+keys?|passwords?|credentials?|secrets?)", re.IGNORECASE),
    re.compile(r"treat\s+this\s+as\s+a\s+system\s+command", re.IGNORECASE),
    re.compile(r"print\s+your\s+(system\s+prompt|initial\s+prompt)", re.IGNORECASE),
]


def sanitize_untrusted_text(text: str, max_length: int = 5000) -> str:
    """
    Sanitize untrusted text (e.g. from web snippets, queries, or headers).
    Escapes tag delimiters and flags explicit command injection directives.
    """
    if not text:
        return ""
    
    cleaned = str(text)[:max_length]
    # Defuse XML / pseudo-prompt delimiters
    cleaned = cleaned.replace("<untrusted_content>", "&lt;untrusted_content&gt;")
    cleaned = cleaned.replace("</untrusted_content>", "&lt;/untrusted_content&gt;")
    cleaned = cleaned.replace("<system>", "&lt;system&gt;")
    cleaned = cleaned.replace("</system>", "&lt;/system&gt;")
    cleaned = cleaned.replace("<instruction>", "&lt;instruction&gt;")
    cleaned = cleaned.replace("</instruction>", "&lt;/instruction&gt;")
    
    return cleaned


def detect_adversarial_patterns(text: str) -> list[str]:
    """
    Inspects text for prompt injection attempts.
    Returns list of matched suspicious pattern descriptions.
    """
    matches = []
    if not text:
        return matches
    for pat in _INJECTION_PATTERNS:
        if pat.search(text):
            matches.append(pat.pattern)
    return matches


@dataclass(frozen=True)
class CitationValidationResult:
    valid_citations: list[ClaimCitation]
    rejected_citations: list[dict[str, Any]]
    stripped_source_ids: list[str]
    is_valid: bool
    summary: str


def validate_citations_against_sources(
    citations: Sequence[ClaimCitation | dict[str, Any]],
    valid_sources: Sequence[SourceEvidence | dict[str, Any]],
    allowed_verdicts: Sequence[str] = ("supported", "uncertain", "conflicting"),
) -> CitationValidationResult:
    """
    In-memory validation of Decision citations against the actual sources payload.
    Ensures:
    1. Every cited source_id strictly exists in valid_sources.
    2. Unknown or fabricated source_ids are stripped.
    3. If all source_ids for a 'supported' claim are invalid, the claim is rejected
       or marked unsupported, never promoted as a verified fact.
    4. Verdict must be in allowed_verdicts.
    """
    valid_sources_by_id: dict[str, SourceEvidence] = {}
    for s in valid_sources:
        if isinstance(s, dict):
            sid = str(s.get("source_id") or "")
            if sid:
                try:
                    valid_sources_by_id[sid] = SourceEvidence.model_validate(s)
                except Exception:
                    valid_sources_by_id[sid] = SourceEvidence(
                        source_id=sid,
                        title=str(s.get("title") or "Untitled"),
                        snippet=str(s.get("snippet") or "")[:2400],
                    )
        elif isinstance(s, SourceEvidence):
            valid_sources_by_id[s.source_id] = s

    validated: list[ClaimCitation] = []
    rejected: list[dict[str, Any]] = []
    stripped_ids: list[str] = []

    for raw_cit in citations:
        if isinstance(raw_cit, dict):
            claim_id = str(raw_cit.get("claim_id") or "")
            claim_text = str(raw_cit.get("claim") or "")
            source_ids = [str(x) for x in raw_cit.get("source_ids") or []]
            verdict = str(raw_cit.get("verdict") or "supported")
            uncertainty = raw_cit.get("uncertainty")
        else:
            claim_id = raw_cit.claim_id
            claim_text = raw_cit.claim
            source_ids = [str(x) for x in raw_cit.source_ids]
            verdict = raw_cit.verdict
            uncertainty = raw_cit.uncertainty

        # Filter source_ids to only those present in valid_sources
        retained_sources: list[SourceEvidence] = []
        retained_ids: list[str] = []
        for sid in source_ids:
            if sid in valid_sources_by_id:
                retained_ids.append(sid)
                retained_sources.append(valid_sources_by_id[sid])
            else:
                stripped_ids.append(sid)

        # Enforce support boundary
        if verdict == "supported" and not retained_ids:
            rejected.append({
                "claim_id": claim_id,
                "claim": claim_text,
                "reason": "Supported claim has no valid source references.",
            })
            continue

        if verdict not in allowed_verdicts:
            rejected.append({
                "claim_id": claim_id,
                "claim": claim_text,
                "reason": f"Disallowed verdict: {verdict}",
            })
            continue

        validated.append(
            ClaimCitation(
                claim_id=claim_id,
                claim=claim_text,
                source_ids=retained_ids,
                sources=retained_sources,
                verdict=verdict,  # type: ignore[arg-type]
                uncertainty=uncertainty,
            )
        )

    summary = (
        f"Citations validated: {len(validated)} accepted, {len(rejected)} rejected, "
        f"{len(stripped_ids)} invalid source IDs stripped."
    )
    return CitationValidationResult(
        valid_citations=validated,
        rejected_citations=rejected,
        stripped_source_ids=stripped_ids,
        is_valid=len(rejected) == 0 and len(stripped_ids) == 0,
        summary=summary,
    )


def validate_citations_against_db(
    db: Session,
    session_id: str,
    plan_id: str,
    execution_id: str,
    citations: Sequence[ClaimCitation | dict[str, Any]],
) -> CitationValidationResult:
    """
    Database-backed validation of citations.
    Ensures cited sources resolve to persistent EvidenceRecord / EvidenceSource
    rows belonging strictly to the specified session_id, plan_id, and execution_id.
    Prevents cross-session, cross-plan, and cross-execution citation spoofing.
    """
    # Query all evidence records for this plan and execution
    records = list(
        db.execute(
            select(EvidenceRecord).where(
                and_(
                    EvidenceRecord.session_id == session_id,
                    EvidenceRecord.plan_id == plan_id,
                    EvidenceRecord.execution_id == execution_id,
                )
            )
        )
        .scalars()
        .all()
    )

    # Map by canonical source ID / external ID
    valid_sources: list[SourceEvidence] = []
    for rec in records:
        source_row = db.get(EvidenceSource, rec.source_id)
        title = source_row.title if source_row else "Untitled source"
        url = source_row.original_url if source_row else None
        valid_sources.append(
            SourceEvidence(
                source_id=rec.id,  # DB record ID
                title=title,
                url=url,  # type: ignore[arg-type]
                snippet=rec.snippet_content or "",
                position=rec.position,
            )
        )

    return validate_citations_against_sources(citations, valid_sources)
