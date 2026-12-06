"""Sentence- and boundary-aware overlapping text chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")


@dataclass(frozen=True)
class TextChunk:
    """A single indexed chunk of text from a parsed document."""

    index: int
    text: str


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and collapse excessive whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _HORIZONTAL_SPACE_RE.sub(" ", normalized)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Choose a clean boundary near target_end (paragraph > sentence > word)."""
    window_start = start + (target_end - start) // 2
    window = text[window_start:target_end]

    for separator in ("\n\n", "\n", ". ", "? ", "! ", " "):
        offset = window.rfind(separator)
        if offset != -1:
            candidate = window_start + offset + len(separator)
            if candidate > start:
                return candidate

    return target_end


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split text into overlapping chunks while respecting natural boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [TextChunk(index=0, text=cleaned)]

    chunks: list[TextChunk] = []
    start = 0
    length = len(cleaned)

    while start < length:
        raw_end = min(start + chunk_size, length)
        end = raw_end if raw_end == length else _find_split_point(cleaned, start, raw_end)

        snippet = cleaned[start:end].strip()
        if snippet:
            chunks.append(TextChunk(index=len(chunks), text=snippet))

        if end >= length:
            break

        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks
