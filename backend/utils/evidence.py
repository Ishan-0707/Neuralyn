from urllib.parse import urlsplit
from math import isfinite

from schemas.evidence_schema import SourceEvidence


def normalize_sources(results: list[dict], start_position: int = 1, prefix: str = "S") -> list[SourceEvidence]:
    sources = []
    seen_sources = set()
    for result in results:
        if not isinstance(result, dict):
            continue
        raw_url = result.get("url")
        raw_url = raw_url if isinstance(raw_url, str) else ""
        parsed_url = urlsplit(raw_url or "")
        safe_url = raw_url if parsed_url.scheme in {"http", "https"} and parsed_url.netloc else None
        identity = (
            safe_url.rstrip("/").casefold()
            if safe_url
            else (str(result.get("title") or "").casefold(), str(result.get("content") or "").casefold())
        )
        if identity in seen_sources:
            continue
        seen_sources.add(identity)
        score = result.get("score")
        relevance_score = (
            float(score)
            if isinstance(score, (int, float)) and not isinstance(score, bool) and isfinite(score)
            else None
        )
        position = start_position + len(sources)
        sources.append(SourceEvidence(
            source_id=f"{prefix}{position:02d}",
            title=str(result.get("title") or "Untitled source")[:300],
            url=safe_url,
            snippet=str(result.get("content") or "")[:2400],
            position=position,
            relevance_score=relevance_score,
        ))
    return sources