"""Unit tests for the overlapping text chunker."""

from __future__ import annotations

import pytest

from doc_qa.chunker import chunk_text, normalize_whitespace


def test_normalize_whitespace_collapses_spaces_and_blank_lines() -> None:
    raw = "Hello   world.\r\n\r\n\r\n\r\nNext\t\tline."
    assert normalize_whitespace(raw) == "Hello world.\n\nNext line."


def test_chunk_text_short_input_returns_single_chunk() -> None:
    chunks = chunk_text("Short document text.", chunk_size=200, chunk_overlap=50)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].text == "Short document text."


def test_chunk_text_empty_input_returns_empty_list() -> None:
    assert chunk_text("   \n\n  ") == []


def test_chunk_text_splits_with_overlap_and_preserves_content() -> None:
    sentences = [f"Sentence number {i} contains important facts." for i in range(30)]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=220, chunk_overlap=50)

    assert len(chunks) > 3
    for expected_idx, chunk in enumerate(chunks):
        assert chunk.index == expected_idx
        assert len(chunk.text) <= 220

    overlap_found = any(
        chunks[i].text[-20:] in chunks[i + 1].text for i in range(len(chunks) - 1)
    )
    assert overlap_found


def test_chunk_text_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=100)
