"""Unit tests for PDF, DOCX, and plain text document parsers."""

from __future__ import annotations

import io

import pytest
from docx import Document as DocxDocument
from reportlab.pdfgen import canvas

from doc_qa.parsers import (
    DocumentParseError,
    UnsupportedFileTypeError,
    parse_document,
)


def _make_pdf_bytes(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    y = 750
    for line in lines:
        pdf.drawString(72, y, line)
        y -= 20
    pdf.showPage()
    pdf.save()
    return buf.getvalue()


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_txt_and_markdown() -> None:
    parsed = parse_document("notes.txt", b"The project deadline is Friday.")
    assert parsed.filename == "notes.txt"
    assert parsed.file_type == "txt"
    assert "Friday" in parsed.text

    parsed_md = parse_document("README.md", "# Title\n\nDetails here.".encode("utf-8-sig"))
    assert parsed_md.file_type == "md"
    assert parsed_md.text.startswith("# Title")


def test_parse_pdf() -> None:
    pdf_bytes = _make_pdf_bytes(["Quarterly revenue reached $4.2 million.", "Retention was 94%."])
    parsed = parse_document("report.pdf", pdf_bytes)

    assert parsed.file_type == "pdf"
    assert parsed.page_count == 1
    assert "[Page 1]" in parsed.text
    assert "4.2 million" in parsed.text


def test_parse_docx_including_tables() -> None:
    docx_bytes = _make_docx_bytes(
        paragraphs=["Employee Handbook Summary"],
        table_rows=[["Benefit", "Allowance"], ["Remote Stipend", "$1,000"]],
    )
    parsed = parse_document("handbook.docx", docx_bytes)

    assert parsed.file_type == "docx"
    assert "Employee Handbook Summary" in parsed.text
    assert "Remote Stipend | $1,000" in parsed.text


def test_parse_rejects_unsupported_and_empty_files() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        parse_document("image.png", b"fake-bytes")

    with pytest.raises(DocumentParseError):
        parse_document("empty.txt", b"")

    with pytest.raises(DocumentParseError):
        parse_document("blank.txt", b"   \n\t  ")
