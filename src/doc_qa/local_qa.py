"""Offline TF-IDF retrieval and single-sentence extractive Q&A (no API key required)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from doc_qa.chunker import TextChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PAGE_MARKER_RE = re.compile(r"\[Page\s+\d+\]\s*", re.IGNORECASE)
_NUMBERED_Q_RE = re.compile(r"(?:^|\n)\s*(\d{1,3})[.)]\s+([^\n?]+\?)")
_OPTION_RE = re.compile(r"\b([A-E])\)\s*([^\n]+?)(?=\s+[A-E]\)|$|\n)")
_INLINE_ANS_RE = re.compile(r"(?:answer|ans|correct(?:\s+answer)?)\s*[:\-]\s*([A-E])\b", re.IGNORECASE)
_ANSWER_KEY_HEADER_RE = re.compile(r"\banswer\s*key\b|\banswers\b", re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
        "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
        "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
        "me", "might", "my", "no", "not", "of", "on", "or", "our", "out", "she",
        "should", "so", "some", "such", "than", "that", "the", "their", "them",
        "then", "there", "these", "they", "this", "those", "to", "up", "was",
        "we", "were", "what", "when", "where", "which", "who", "whom", "why",
        "will", "with", "would", "you", "your",
    }
)


def _stem_token(token: str) -> str:
    """Lightweight suffix stripping so plural/tense variants match."""
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize text into normalized lowercase terms."""
    tokens = [_stem_token(tok) for tok in _TOKEN_RE.findall(text.lower())]
    if remove_stopwords:
        return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return tokens


@dataclass
class TfidfVectorizerIndex:
    """Lightweight pure-NumPy TF-IDF vectorizer fitted on a document's chunks."""

    vocab: dict[str, int]
    idf: np.ndarray

    @classmethod
    def fit(cls, texts: list[str]) -> tuple["TfidfVectorizerIndex", np.ndarray]:
        num_docs = len(texts)
        tokenized_docs = [tokenize(t, remove_stopwords=True) or tokenize(t) for t in texts]

        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            df.update(set(tokens))

        vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        if not vocab:
            empty_idf = np.zeros((1,), dtype=np.float32)
            empty_mat = np.zeros((num_docs, 1), dtype=np.float32)
            return cls(vocab={"_": 0}, idf=empty_idf), empty_mat

        idf = np.array(
            [math.log((num_docs + 1) / (df[term] + 1)) + 1.0 for term in vocab],
            dtype=np.float32,
        )

        matrix = np.zeros((num_docs, len(vocab)), dtype=np.float32)
        for row_idx, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            for term, count in counts.items():
                col_idx = vocab.get(term)
                if col_idx is not None:
                    tf = 1.0 + math.log(count)
                    matrix[row_idx, col_idx] = tf * idf[col_idx]

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return cls(vocab=vocab, idf=idf), (matrix / norms).astype(np.float32)

    def transform_one(self, text: str) -> np.ndarray:
        tokens = tokenize(text, remove_stopwords=True) or tokenize(text)
        vec = np.zeros((len(self.vocab),), dtype=np.float32)
        counts = Counter(tokens)
        for term, count in counts.items():
            col_idx = self.vocab.get(term)
            if col_idx is not None:
                tf = 1.0 + math.log(count)
                vec[col_idx] = tf * self.idf[col_idx]
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec


def _lookup_answer_key(q_num: str, all_chunks: list[TextChunk]) -> str | None:
    """Search document chunks for an answer-key entry matching question number q_num."""
    key_pattern = re.compile(
        rf"(?:^|\s|\n)(?:Q?\s*{re.escape(q_num)}\s*[.):\-]\s*|{re.escape(q_num)}\s+)([A-E])\b",
        re.IGNORECASE,
    )
    # Prefer chunks that explicitly look like an answer key section.
    prioritized = sorted(
        all_chunks,
        key=lambda c: 0 if _ANSWER_KEY_HEADER_RE.search(c.text) else 1,
    )
    for chunk in prioritized:
        if not _ANSWER_KEY_HEADER_RE.search(chunk.text) and "ans" not in chunk.text.lower():
            continue
        match = key_pattern.search(chunk.text)
        if match:
            return match.group(1).upper()
    return None


def _try_resolve_mcq(
    question: str,
    retrieved_chunks: list[tuple[TextChunk, float]],
    all_chunks: list[TextChunk] | None,
) -> str | None:
    """If the best match is a multiple-choice question, return its indicated answer or state none."""
    q_terms = set(tokenize(question, remove_stopwords=True))
    if not q_terms:
        return None

    for chunk, _score in retrieved_chunks:
        cleaned = _PAGE_MARKER_RE.sub("", chunk.text)
        for match in _NUMBERED_Q_RE.finditer(cleaned):
            q_num = match.group(1)
            q_text = match.group(2)
            doc_q_terms = set(tokenize(q_text, remove_stopwords=True))
            if not doc_q_terms:
                continue
            overlap = len(q_terms & doc_q_terms) / len(q_terms)
            if overlap < 0.6:
                continue

            # Inspect the text slice immediately following the matched MCQ up to the next question.
            tail = cleaned[match.end() :]
            next_q = _NUMBERED_Q_RE.search(tail)
            block = tail[: next_q.start()] if next_q else tail
            options = {m.group(1).upper(): " ".join(m.group(2).split()) for m in _OPTION_RE.finditer(block)}
            if len(options) < 2:
                continue

            inline = _INLINE_ANS_RE.search(block)
            ans_letter = inline.group(1).upper() if inline else None
            if ans_letter is None and all_chunks:
                ans_letter = _lookup_answer_key(q_num, all_chunks)

            if ans_letter and ans_letter in options:
                return f"The indicated answer is {ans_letter}) {options[ans_letter]}."

            return (
                "The uploaded document lists this as a multiple-choice question "
                f"with options ({', '.join(f'{k}) {v}' for k, v in options.items())}), "
                "but does not provide an answer key."
            )

    return None


def extract_best_sentence(
    question: str,
    retrieved_chunks: list[tuple[TextChunk, float]],
    vectorizer: TfidfVectorizerIndex,
    not_found_message: str,
    all_chunks: list[TextChunk] | None = None,
) -> str:
    """Select the single most relevant non-question sentence from retrieved chunks."""
    q_terms = set(tokenize(question, remove_stopwords=True))
    if not q_terms:
        q_terms = set(tokenize(question, remove_stopwords=False))
    if not q_terms:
        return not_found_message

    query_vec = vectorizer.transform_one(question)
    if float(np.linalg.norm(query_vec)) == 0.0:
        return not_found_message

    # If the document is an MCQ quiz/exam matching the user's question, resolve its answer key.
    mcq_result = _try_resolve_mcq(question, retrieved_chunks, all_chunks)
    if mcq_result is not None:
        return mcq_result

    q_lower = question.lower()
    wants_number = any(
        cue in q_lower
        for cue in ("how many", "how much", "cost", "price", "percent", "when", "date", "days", "year")
    )

    best_sentence: str | None = None
    best_score = -1.0
    best_overlap_count = 0

    seen: set[str] = set()
    for chunk, chunk_score in retrieved_chunks:
        cleaned_chunk = _PAGE_MARKER_RE.sub("", chunk.text).strip()
        raw_sentences = _SENTENCE_SPLIT_RE.split(cleaned_chunk)

        previous_was_matching_question = False
        for raw_sentence in raw_sentences:
            sentence = _PAGE_MARKER_RE.sub("", raw_sentence).strip()
            if len(sentence) < 3 or sentence in seen:
                previous_was_matching_question = False
                continue
            seen.add(sentence)

            s_terms = set(tokenize(sentence, remove_stopwords=True))
            if not s_terms:
                previous_was_matching_question = False
                continue

            overlap_count = len(q_terms & s_terms)

            # Never return a question sentence from the document as the answer;
            # instead boost the immediately following sentence (FAQ style).
            if sentence.endswith("?"):
                previous_was_matching_question = (overlap_count / len(q_terms)) >= 0.5
                continue

            # Skip standalone MCQ option fragments when no answer key exists.
            if _OPTION_RE.match(sentence) and len(options_in_line := _OPTION_RE.findall(sentence)) >= 2:
                previous_was_matching_question = False
                continue

            # Require the sentence to either match query terms or follow a matching FAQ question,
            # and to contribute at least one non-question content term.
            new_info_terms = len(s_terms - q_terms)
            if overlap_count == 0 and not previous_was_matching_question:
                continue
            if new_info_terms == 0:
                previous_was_matching_question = False
                continue

            coverage = overlap_count / len(q_terms)
            sent_vec = vectorizer.transform_one(sentence)
            tfidf_sim = float(sent_vec @ query_vec)

            faq_bonus = 0.25 if previous_was_matching_question else 0.0
            numeric_bonus = 0.08 if (wants_number and any(ch.isdigit() for ch in sentence)) else 0.0
            score = (
                (0.55 * coverage)
                + (0.35 * tfidf_sim)
                + (0.10 * max(0.0, chunk_score))
                + faq_bonus
                + numeric_bonus
            )

            previous_was_matching_question = False
            if score > best_score:
                best_score = score
                best_sentence = sentence
                best_overlap_count = overlap_count if overlap_count > 0 else 1

    if best_sentence is None or best_overlap_count == 0:
        return not_found_message

    if len(q_terms) >= 3 and best_overlap_count == 1 and best_score < 0.35:
        return not_found_message

    single_line = " ".join(best_sentence.split())
    if single_line[-1] not in ".!?":
        single_line += "."
    return single_line
