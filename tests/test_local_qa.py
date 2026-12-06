"""Unit tests for the offline TF-IDF retriever and sentence extractor."""

from __future__ import annotations

from doc_qa.chunker import chunk_text
from doc_qa.local_qa import TfidfVectorizerIndex, extract_best_sentence
from doc_qa.rag import NOT_FOUND_MESSAGE


def test_local_qa_answers_known_question_and_rejects_unknown() -> None:
    text = (
        "Our company headquarters is located in Austin, Texas. "
        "Full-time employees receive 20 days of paid vacation each year. "
        "Support hours run Monday through Friday from 9 AM to 5 PM CST."
    )
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
    vectorizer, matrix = TfidfVectorizerIndex.fit([c.text for c in chunks])

    query_vec = vectorizer.transform_one("How many days of paid vacation do employees receive?")
    scores = matrix @ query_vec
    ranked = sorted(
        [(chunks[i], float(scores[i])) for i in range(len(chunks))],
        key=lambda item: item[1],
        reverse=True,
    )

    answer = extract_best_sentence(
        "How many days of paid vacation do employees receive?",
        ranked,
        vectorizer,
        NOT_FOUND_MESSAGE,
        all_chunks=chunks,
    )
    assert "20 days" in answer

    unknown = extract_best_sentence(
        "What is the stock ticker symbol?",
        ranked,
        vectorizer,
        NOT_FOUND_MESSAGE,
        all_chunks=chunks,
    )
    assert unknown == NOT_FOUND_MESSAGE


def test_local_qa_skips_faq_question_sentence_and_picks_answer() -> None:
    text = (
        "What is the primary focus of health management? "
        "It applies management principles to coordinate healthcare delivery and improve patient outcomes."
    )
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=30)
    vectorizer, matrix = TfidfVectorizerIndex.fit([c.text for c in chunks])

    query_vec = vectorizer.transform_one("What is the primary focus of health management?")
    scores = matrix @ query_vec
    ranked = [(chunks[i], float(scores[i])) for i in range(len(chunks))]

    answer = extract_best_sentence(
        "What is the primary focus of health management?",
        ranked,
        vectorizer,
        NOT_FOUND_MESSAGE,
        all_chunks=chunks,
    )
    assert not answer.endswith("?")
    assert "management principles" in answer


def test_local_qa_resolves_mcq_with_and_without_answer_key() -> None:
    mcq_with_key = (
        "1. What is the primary focus of health management? "
        "A) Financial management B) Application of management principles to healthcare delivery "
        "C) Marketing D) Clinical surgery\n\n"
        "Answer Key:\n1. B"
    )
    chunks = chunk_text(mcq_with_key, chunk_size=140, chunk_overlap=20)
    vectorizer, matrix = TfidfVectorizerIndex.fit([c.text for c in chunks])
    q = "What is the primary focus of health management?"
    scores = matrix @ vectorizer.transform_one(q)
    ranked = sorted(
        [(chunks[i], float(scores[i])) for i in range(len(chunks))],
        key=lambda item: item[1],
        reverse=True,
    )

    resolved = extract_best_sentence(q, ranked, vectorizer, NOT_FOUND_MESSAGE, all_chunks=chunks)
    assert "B)" in resolved
    assert "Application of management principles" in resolved

    mcq_no_key = (
        "1. What is the primary focus of health management? "
        "A) Financial management B) Application of management principles to healthcare delivery"
    )
    chunks_no_key = chunk_text(mcq_no_key, chunk_size=300, chunk_overlap=20)
    vec2, mat2 = TfidfVectorizerIndex.fit([c.text for c in chunks_no_key])
    scores2 = mat2 @ vec2.transform_one(q)
    ranked2 = [(chunks_no_key[i], float(scores2[i])) for i in range(len(chunks_no_key))]

    no_key_ans = extract_best_sentence(
        q, ranked2, vec2, NOT_FOUND_MESSAGE, all_chunks=chunks_no_key
    )
    assert not no_key_ans.endswith("?")
    assert "does not provide an answer key" in no_key_ans
