"""Document parsing utilities for PDF, Word (.docx), and plain text files."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})


class DocumentParseError(ValueError):
    """Raised when a document cannot be parsed or contains no extractable text."""


class UnsupportedFileTypeError(DocumentParseError):
    """Raised when an uploaded file has an unsupported extension."""


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized text extracted from an uploaded document."""

    filename: str
    file_type: str
    text: str
    page_count: int | None = None


def parse_document(filename: str, content: bytes) -> ParsedDocument:
    """Extract clean plain text from PDF, DOCX, TXT, or MD bytes."""
    if not filename:
        raise DocumentParseError("Filename is required.")
    if not content:
        raise DocumentParseError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or 'none'}'. Supported formats: {supported}."
        )

    if ext == ".pdf":
        text, page_count = _parse_pdf(content)
    elif ext == ".docx":
        text = _parse_docx(content)
        page_count = None
    else:
        text = _parse_text(content)
        page_count = None

    cleaned = text.strip()
    if not cleaned:
        raise DocumentParseError(
            "No readable text could be extracted from this file. "
            "If it is a scanned PDF, please run OCR first."
        )

    return ParsedDocument(
        filename=Path(filename).name,
        file_type=ext.lstrip("."),
        text=cleaned,
        page_count=page_count,
    )


def _parse_pdf(content: bytes) -> tuple[str, int]:
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        raise DocumentParseError(f"Failed to read PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            # Attempt empty-password decryption for owner-locked PDFs.
            if reader.decrypt("") == 0:
                raise DocumentParseError("Encrypted PDFs are not supported.")
        except DocumentParseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DocumentParseError("Encrypted PDFs are not supported.") from exc

    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"[Page {idx}]\n{extracted}")

    return "\n\n".join(pages), len(reader.pages)


def _parse_docx(content: bytes) -> str:
    try:
        doc = DocxDocument(io.BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        raise DocumentParseError(f"Failed to read Word (.docx) file: {exc}") from exc

    blocks: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            blocks.append(text)

    # Also extract table contents so structured data in Word documents is searchable.
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    return "\n\n".join(blocks)


def _parse_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")
