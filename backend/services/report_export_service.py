"""
=========================================
Neuralyn AI
report_export_service.py

Phase 8 — Multi-Format Report Export Service
Exports LongFormResearchReport to:
1. Markdown (.md)
2. DOCX (.docx) via python-docx
3. PDF (.pdf) via reportlab

Author: Ishan Kumar
=========================================
"""

import io
import re
from datetime import datetime
from typing import Literal

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    KeepTogether,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from schemas.report_schema import LongFormResearchReport


ExportFormat = Literal["markdown", "docx", "pdf"]


def _escape_pdf_text(text: str) -> str:
    """Escape XML special characters for ReportLab Paragraph markup."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def sanitize_filename(name: str) -> str:
    """
    Sanitizes title string for safe file downloading.
    Prevents path traversal and illegal characters.
    """
    clean = re.sub(r'[\\/*?:"<>|]', "", name)
    clean = clean.replace(" ", "_")
    return clean[:80] or "report"


class ReportExportService:

    @staticmethod
    def export_to_markdown(report: LongFormResearchReport) -> str:
        """
        Renders report as clean, GitHub-flavored Markdown.
        """
        lines = [
            f"# {report.title}",
            "",
            f"**Research Question:** {report.research_question}  ",
            f"**Generated:** {report.generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')}  ",
            f"**Status:** {report.status.upper()}{' (PARTIAL)' if report.is_partial else ''}  ",
            f"**Report ID:** `{report.report_id}`  ",
            "",
            "---",
            "",
        ]

        # Executive Summary
        lines.extend([
            "## Executive Summary",
            "",
            report.executive_summary,
            "",
            "---",
            "",
        ])

        # Sections
        for sec in report.sections:
            if sec.key == "executive_summary":
                continue
            lines.extend([
                f"## {sec.title}",
                "",
                sec.content,
                "",
            ])

        # References
        if report.references:
            lines.extend([
                "---",
                "",
                "## References and Canonical Sources",
                "",
            ])
            for ref in report.references:
                url_part = f"<{ref.url}>" if ref.url else "No URL recorded"
                lines.append(f"{ref.position}. **{ref.title}** — {url_part}")
                if ref.snippet:
                    lines.append(f"   > \"{ref.snippet[:300]}\"")
                lines.append("")

        return "\n".join(lines)

    @staticmethod
    def export_to_docx(report: LongFormResearchReport) -> io.BytesIO:
        """
        Builds a styled Microsoft Word (.docx) document.
        """
        doc = Document()

        # Document Title
        title_p = doc.add_paragraph()
        title_run = title_p.add_run(report.title)
        title_run.font.size = Pt(24)
        title_run.font.bold = True
        title_run.font.color.rgb = RGBColor(16, 24, 40)
        title_p.paragraph_format.space_after = Pt(8)

        # Metadata
        meta_p = doc.add_paragraph()
        meta_p.add_run(f"Research Question: {report.research_question}\n").bold = True
        meta_p.add_run(f"Generated: {report.generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')} | Status: {report.status.upper()}")
        meta_p.paragraph_format.space_after = Pt(18)

        # Executive Summary
        doc.add_heading("Executive Summary", level=1)
        doc.add_paragraph(report.executive_summary)

        # Sections
        for sec in report.sections:
            if sec.key == "executive_summary":
                continue
            doc.add_heading(sec.title, level=1)
            for paragraph_block in sec.content.split("\n\n"):
                p_text = paragraph_block.strip()
                if not p_text:
                    continue
                if p_text.startswith("### "):
                    doc.add_heading(p_text.replace("### ", ""), level=2)
                elif p_text.startswith("- "):
                    for item in p_text.split("\n"):
                        if item.startswith("- "):
                            doc.add_paragraph(item[2:], style="List Bullet")
                else:
                    doc.add_paragraph(p_text)

        # References
        if report.references:
            doc.add_heading("References and Canonical Sources", level=1)
            for ref in report.references:
                p = doc.add_paragraph()
                p.add_run(f"{ref.position}. {ref.title}").bold = True
                if ref.url:
                    p.add_run(f"\n   URL: {ref.url}")
                if ref.snippet:
                    p.add_run(f"\n   Excerpt: \"{ref.snippet[:250]}...\"").italic = True

        buffer = io.BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        return buffer

    @staticmethod
    def export_to_pdf(report: LongFormResearchReport) -> io.BytesIO:
        """
        Builds a styled PDF document using ReportLab.
        """
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=54,
            leftMargin=54,
            topMargin=54,
            bottomMargin=54,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=22,
            leading=26,
            textColor=colors.HexColor("#0f172a"),
            alignment=0,
            spaceAfter=12,
        )
        h1_style = ParagraphStyle(
            "ReportH1",
            parent=styles["Heading1"],
            fontSize=15,
            leading=18,
            textColor=colors.HexColor("#1e293b"),
            spaceBefore=14,
            spaceAfter=8,
            keepWithNext=True,
        )
        body_style = ParagraphStyle(
            "ReportBody",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#334155"),
            spaceAfter=8,
        )
        meta_style = ParagraphStyle(
            "ReportMeta",
            parent=styles["Italic"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#64748b"),
            spaceAfter=14,
        )

        story = []

        # Title
        story.append(Paragraph(_escape_pdf_text(report.title), title_style))
        meta_text = (
            f"<b>Question:</b> {_escape_pdf_text(report.research_question)}<br/>"
            f"<b>Generated:</b> {report.generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')} | "
            f"<b>Status:</b> {_escape_pdf_text(report.status.upper())}"
        )
        story.append(Paragraph(meta_text, meta_style))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1"), spaceAfter=14))

        # Executive Summary
        story.append(Paragraph("Executive Summary", h1_style))
        exec_summary_html = _escape_pdf_text(report.executive_summary).replace("\n\n", "<br/><br/>").replace("\n", "<br/>")
        story.append(Paragraph(exec_summary_html, body_style))

        # Sections
        for sec in report.sections:
            if sec.key == "executive_summary":
                continue
            story.append(Paragraph(_escape_pdf_text(sec.title), h1_style))
            content_sanitized = _escape_pdf_text(sec.content)
            # Re-convert line breaks
            content_html = content_sanitized.replace("\n\n", "<br/><br/>").replace("\n", "<br/>")
            story.append(Paragraph(content_html, body_style))

        # References
        if report.references:
            story.append(Paragraph("References and Canonical Sources", h1_style))
            for ref in report.references:
                ref_text = f"<b>{ref.position}. {_escape_pdf_text(ref.title)}</b>"
                if ref.url:
                    ref_text += f"<br/>&nbsp;&nbsp;&nbsp;&nbsp;URL: {_escape_pdf_text(ref.url)}"
                if ref.snippet:
                    ref_text += f"<br/>&nbsp;&nbsp;&nbsp;&nbsp;<i>Excerpt: {_escape_pdf_text(ref.snippet[:200])}...</i>"
                story.append(Paragraph(ref_text, body_style))

        doc.build(story)
        buffer.seek(0)
        return buffer


default_report_export_service = ReportExportService()
