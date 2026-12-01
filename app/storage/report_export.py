"""Privacy-safe redaction summary report generators (PDF & JSON)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.verifier import LeakageReport
from app.schemas import AuditRecord


def export_summary_json(record: AuditRecord, output_path: str | Path) -> Path:
    """Write a privacy-safe JSON redaction summary."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(record), indent=2), encoding="utf-8")
    return out


def export_summary_pdf(
    record: AuditRecord,
    leakage_report: LeakageReport,
    output_path: str | Path,
) -> Path:
    """Generate a formatted PDF Redaction & Compliance Summary Certificate."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="Redaction Compliance Summary",
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("OFFLINE PII REDACTION & COMPLIANCE SUMMARY", styles["Title"]),
        Spacer(1, 10),
        Paragraph(
            "This certificate summarizes an offline document sanitization run. "
            "No raw sensitive values or original document contents are stored.",
            styles["Normal"],
        ),
        Spacer(1, 14),
    ]

    meta_rows = [
        ["Document ID", record.document_id],
        ["Source SHA-256", record.document_sha256],
        ["Timestamp (UTC)", record.timestamp_utc],
        ["Total Pages", str(record.page_count)],
        ["Detections Found", str(record.detected_count)],
        ["Approved Redactions", str(record.approved_count)],
        ["Rejected Detections", str(record.rejected_count)],
        ["Processing Duration", f"{record.processing_duration_sec:.2f} s"],
        ["Export Status", record.export_status],
        [
            "Security Leakage Check",
            f"PASSED ({leakage_report.checks_run} checks)"
            if leakage_report.passed
            else f"FAILED ({len(leakage_report.failures)} issue(s))",
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[2.1 * inch, 4.5 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("Detected PII Category Breakdown", styles["Heading2"]))
    story.append(Spacer(1, 6))
    cat_rows = [["PII Category", "Count"]]
    for cat, count in sorted(record.categories_detected.items()):
        cat_rows.append([cat, str(count)])
    if len(cat_rows) == 1:
        cat_rows.append(["None", "0"])

    cat_table = Table(cat_rows, colWidths=[4.0 * inch, 2.6 * inch])
    cat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(cat_table)

    doc.build(story)
    return out
