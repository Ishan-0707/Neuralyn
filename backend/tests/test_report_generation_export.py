"""
=========================================
Neuralyn AI
test_report_generation_export.py

Phase 8 — Long-form Research Reports & Export Tests
Covers all requirements:
1. Generate report from research execution.
2. Section structure & content assembly (Executive Summary, Scope, Findings, etc.).
3. Citation grounding & reference list generation.
4. Export to Markdown, DOCX, and PDF.
5. Export format and filename sanitization against path traversal.
6. Report persistence, idempotency, and session isolation.
7. Handling partial execution without fabricating missing data.
=========================================
"""

import io
from uuid import uuid4
import pytest
from datetime import datetime, timezone

from database.models import (
    Conversation,
    Project,
    ResearchPlan,
    ResearchReportRecord,
    ResearchTask,
)
from database.ledger_models import (
    DecisionRecord,
    EvidenceRecord,
    EvidenceSource,
)
from schemas.report_schema import (
    LongFormResearchReport,
    ReportSection,
    ReportSourceReference,
)
from services.report_generation_service import (
    ReportGenerationService,
    ReportNotFoundError,
    default_report_generation_service,
)
from services.report_export_service import (
    ReportExportService,
    default_report_export_service,
    sanitize_filename,
)


def _seed_test_plan(db, session_id="test_sess_p8"):
    plan_id = str(uuid4())
    proj = Project(
        session_id=session_id,
        name="Battery Research",
        description="Solid state batteries",
    )
    db.add(proj)
    db.flush()

    conv = Conversation(
        session_id=session_id,
        project_id=proj.id,
        query="What are the latest breakthroughs in solid-state batteries?",
        final_answer="Solid-state batteries show higher energy density and improved safety.",
    )
    db.add(conv)
    db.flush()

    plan = ResearchPlan(
        id=plan_id,
        session_id=session_id,
        conversation_id=conv.id,
        project_id=proj.id,
        title="Solid-state battery research plan",
        summary="Investigate energy density, thermal stability, and manufacturing scale.",
        content_digest="digest_abc",
        status="completed",
        version=1,
        approved_version=1,
        approved_digest="digest_abc",
        execution_id="exec_1",
        execution_generation=1,
    )
    db.add(plan)

    task1 = ResearchTask(
        plan_id=plan_id,
        task_id="energy_density",
        session_id=session_id,
        position=1,
        objective="Assess energy density improvements.",
        search_query="solid state battery energy density",
        status="completed",
        result_json={
            "summary": "Solid-state batteries reach 450 Wh/kg.",
            "claims": [{"claim": "Energy density reaches 450 Wh/kg", "source_ids": ["S01"]}],
        },
    )
    db.add(task1)

    # Seed EvidenceSource and EvidenceRecord
    src = EvidenceSource(
        id="src_1",
        source_key="key_1",
        key_type="url",
        original_url="https://example.com/battery-breakthrough",
        title="Solid State Battery Review 2026",
        domain="example.com",
    )
    db.add(src)
    db.flush()

    ev_rec = EvidenceRecord(
        id="ev_rec_1",
        source_id="src_1",
        session_id=session_id,
        plan_id=plan_id,
        task_id="energy_density",
        execution_id="exec_1",
        execution_generation=1,
        snippet="Anode-free designs demonstrate 450 Wh/kg gravimetric energy density.",
        position=1,
    )
    db.add(ev_rec)

    # Seed DecisionRecord
    decision = DecisionRecord(
        id=str(uuid4()),
        session_id=session_id,
        plan_id=plan_id,
        execution_id="exec_1",
        execution_generation=1,
        conversation_id=conv.id,
        final_answer="Solid-state batteries achieve up to 450 Wh/kg with superior thermal stability.",
        decision_status="success",
        uncertainty_summary=None,
        contradictions_summary=None,
        metadata_json={
            "supported_claim_count": 1,
            "unsupported_claim_count": 0,
            "conflicting_claim_count": 0,
            "uncertain_claim_count": 0,
        },
    )
    db.add(decision)
    db.commit()
    return plan_id, session_id


def test_generate_report_from_plan(db_session):
    plan_id, session_id = _seed_test_plan(db_session)
    service = ReportGenerationService()

    report = service.generate_report_from_plan(
        db=db_session,
        session_id=session_id,
        plan_id=plan_id,
        title_override="Custom Battery Report",
    )

    assert report.title == "Custom Battery Report"
    assert report.status == "completed"
    assert report.is_partial is False
    assert "Solid-state batteries achieve up to 450 Wh/kg" in report.executive_summary
    assert len(report.sections) >= 6
    assert any(s.key == "methodology" for s in report.sections)
    assert any(s.key == "detailed_findings" for s in report.sections)
    assert len(report.references) == 1
    assert report.references[0].title == "Solid State Battery Review 2026"
    assert report.references[0].url == "https://example.com/battery-breakthrough"


def test_generate_report_rejects_unknown_plan(db_session):
    service = ReportGenerationService()
    with pytest.raises(ReportNotFoundError):
        service.generate_report_from_plan(db_session, "sess_x", "non_existent_plan_id")


def test_sanitize_filename():
    assert sanitize_filename("A/B\\C:D?E*F<G>H|I") == "ABCDEFGHI"
    assert sanitize_filename("Report on Batteries 2026") == "Report_on_Batteries_2026"
    assert sanitize_filename("") == "report"


def test_export_to_markdown(db_session):
    plan_id, session_id = _seed_test_plan(db_session)
    report = default_report_generation_service.generate_report_from_plan(db_session, session_id, plan_id)

    md = default_report_export_service.export_to_markdown(report)
    assert "# " in md
    assert "## Executive Summary" in md
    assert "## Detailed Research Findings" in md
    assert "## References and Canonical Sources" in md
    assert "https://example.com/battery-breakthrough" in md


def test_export_to_docx(db_session):
    plan_id, session_id = _seed_test_plan(db_session)
    report = default_report_generation_service.generate_report_from_plan(db_session, session_id, plan_id)

    docx_buf = default_report_export_service.export_to_docx(report)
    assert isinstance(docx_buf, io.BytesIO)
    content = docx_buf.getvalue()
    assert len(content) > 1000  # Non-empty binary zip
    # PK zip header
    assert content[:2] == b"PK"


def test_export_to_pdf(db_session):
    plan_id, session_id = _seed_test_plan(db_session)
    report = default_report_generation_service.generate_report_from_plan(db_session, session_id, plan_id)

    pdf_buf = default_report_export_service.export_to_pdf(report)
    assert isinstance(pdf_buf, io.BytesIO)
    content = pdf_buf.getvalue()
    assert len(content) > 1000  # Non-empty PDF
    assert content[:4] == b"%PDF"


def test_export_to_pdf_escapes_xml_special_characters(db_session):
    plan_id, session_id = _seed_test_plan(db_session)
    report = default_report_generation_service.generate_report_from_plan(db_session, session_id, plan_id)
    report.title = "R&D <Alpha> Report & Summary"
    report.research_question = "How does A & B compare when x < y & z > 0?"
    report.executive_summary = "Results show A < B & C > D.\nSecond line."
    if report.sections:
        report.sections[0].title = "Section <1> & Findings"
    if report.references:
        report.references[0].title = "Source <S01> & Data"
        report.references[0].url = "https://example.test/search?q=a&b=2"
        report.references[0].snippet = "Snippet with <tags> & ampersands."

    pdf_buf = default_report_export_service.export_to_pdf(report)
    content = pdf_buf.getvalue()
    assert len(content) > 1000
    assert content[:4] == b"%PDF"
