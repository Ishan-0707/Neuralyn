"""
=========================================
Neuralyn AI
helpers.py

Common helper functions.

Author: Ishan Kumar
=========================================
"""

from time import perf_counter

from schemas.evidence_schema import ClaimCitation


def start_timer():
    """
    Starts execution timer.
    """
    return perf_counter()


def stop_timer(start_time):
    """
    Stops execution timer.
    """
    return round(perf_counter() - start_time, 3)


def build_agent_response(
    *,
    agent: str,
    output: str,
    confidence: float | None = None,
    execution_time: float,
    status: str = "success",
    sources=None,
    metadata=None,
    findings=None
):
    """
    Standard response for all intermediate agents.
    """

    return {
        "agent": agent,
        "status": status,
        "output": output,
        "confidence": confidence,
        "execution_time": execution_time,
        "sources": sources if sources else [],
        "metadata": metadata or {},
        "findings": findings or [],
    }


def build_decision_response(
    *,
    claims: list[ClaimCitation],
    execution_time: float,
    fact_check_findings: list[dict],
    status: str | None = None,
    metrics_note: str | None = None,
    final_answer: str | None = None,
):
    """
    Standard response for the Decision Agent.
    """

    def verdict(item):
        return item.get("verdict") if isinstance(item, dict) else item.verdict

    supported = sum(verdict(item) == "supported" for item in fact_check_findings)
    unsupported = sum(verdict(item) == "unsupported" for item in fact_check_findings)
    conflicting = sum(verdict(item) == "conflicting" for item in fact_check_findings)
    uncertain = sum(verdict(item) == "uncertain" for item in fact_check_findings)
    total = len(fact_check_findings)
    if final_answer is None:
        final_answer = "\n\n".join(item.claim for item in claims)
        if not final_answer:
            final_answer = "The available sources did not support a factual answer to this query."

    return {

        "agent": "Decision Agent",

        "status": status or ("success" if claims else "partial"),

        "final_answer": final_answer,

        "confidence": None,

        "consensus_score": None,

        "execution_time": execution_time,

        "agent_confidences": {},
        "score_note": (
            "Legacy confidence is intentionally unset. Evidence coverage is the "
            "share of fact-check findings marked supported, not a probability."
        ),
        "metrics_note": metrics_note or "Evidence coverage is the share of checked findings marked supported; it is not an accuracy probability.",
        "claims": [item.model_dump(mode="json") for item in claims],
        "evidence_coverage": round(supported / total, 3) if total else None,
        "supported_claim_count": supported,
        "unsupported_claim_count": unsupported,
        "conflicting_claim_count": conflicting,
        "uncertain_claim_count": uncertain,

    }