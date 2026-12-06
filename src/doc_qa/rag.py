"""Retrieval-Augmented Generation (RAG) core powered by OpenAI with offline TF-IDF fallback."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

import numpy as np
from openai import OpenAI

from doc_qa.chunker import TextChunk, chunk_text
from doc_qa.config import Settings, sanitize_api_key
from doc_qa.local_qa import TfidfVectorizerIndex, extract_best_sentence
from doc_qa.parsers import parse_document

NOT_FOUND_MESSAGE = "That information is not present in the uploaded document."

SYSTEM_PROMPT = (
    "You are a precise document question-answering assistant. "
    "Answer the user's question using ONLY the provided document excerpts.\n"
    "Rules:\n"
    "1. Reply in ONE short, direct sentence—no extra commentary, no bullet points, no preamble.\n"
    "2. Do not guess, extrapolate, or use outside knowledge.\n"
    f"3. If the answer cannot be verified from the excerpts, reply with exactly: {NOT_FOUND_MESSAGE}"
)

_EMBED_BATCH_SIZE = 100
_MAX_STORED_DOCUMENTS = 20


class MissingAPIKeyError(ValueError):
    """Raised when no OpenAI API key is configured or supplied."""


class DocumentNotFoundError(KeyError):
    """Raised when querying a document ID that is no longer in memory."""


class OpenAIRequestError(RuntimeError):
    """Raised when an OpenAI API call fails."""


@dataclass
class DocumentIndex:
    """In-memory vector index for a single uploaded document."""

    doc_id: str
    filename: str
    file_type: str
    page_count: int | None
    char_count: int
    chunks: list[TextChunk]
    embeddings: np.ndarray  # Shape: (num_chunks, dim), L2-normalized float32
    index_time_ms: float
    backend: str = "openai"  # "openai" or "local"
    local_vectorizer: TfidfVectorizerIndex | None = None


@dataclass(frozen=True)
class MatchedChunk:
    """A retrieved chunk with its cosine similarity score."""

    index: int
    score: float
    preview: str


@dataclass(frozen=True)
class AnswerResult:
    """Final response payload for a user question."""

    answer: str
    latency_ms: float
    matched_chunks: list[MatchedChunk]
    backend: str = "openai"


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit length for fast dot-product cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class RAGPipeline:
    """Coordinates document parsing, embedding/TF-IDF indexing, retrieval, and Q&A."""

    def __init__(
        self,
        settings: Settings | None = None,
        client_factory: Callable[[str], OpenAI] | None = None,
        max_documents: int = _MAX_STORED_DOCUMENTS,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._client_factory = client_factory or (lambda api_key: OpenAI(api_key=api_key))
        self._max_documents = max(1, max_documents)
        self._documents: OrderedDict[str, DocumentIndex] = OrderedDict()

    def has_default_api_key(self) -> bool:
        """Return True if a non-placeholder OpenAI API key is configured on the server."""
        return bool(sanitize_api_key(self.settings.openai_api_key))

    def default_backend(self) -> str:
        """Return the active default backend ('openai' or 'local')."""
        if self.settings.qa_mode == "local":
            return "local"
        if self.settings.qa_mode == "openai":
            return "openai"
        return "openai" if self.has_default_api_key() else "local"

    def _resolve_key(self, api_key: str | None = None) -> str:
        return sanitize_api_key(api_key or "") or sanitize_api_key(self.settings.openai_api_key)

    def _choose_backend(self, api_key: str | None = None) -> str:
        if self.settings.qa_mode == "local":
            return "local"
        if self.settings.qa_mode == "openai":
            return "openai"
        return "openai" if self._resolve_key(api_key) else "local"

    def _get_client(self, api_key: str | None = None) -> OpenAI:
        resolved_key = self._resolve_key(api_key)
        if not resolved_key:
            raise MissingAPIKeyError(
                "OpenAI API key is missing or still a placeholder. "
                "Enter your real sk-... key in the API Key field or set OPENAI_API_KEY in .env."
            )
        return self._client_factory(resolved_key)

    def _embed_texts(self, client: OpenAI, texts: list[str]) -> np.ndarray:
        """Embed a list of texts in batches and return L2-normalized vectors."""
        all_vectors: list[list[float]] = []
        try:
            for i in range(0, len(texts), _EMBED_BATCH_SIZE):
                batch = texts[i : i + _EMBED_BATCH_SIZE]
                response = client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=batch,
                )
                ordered = sorted(response.data, key=lambda item: item.index)
                all_vectors.extend(item.embedding for item in ordered)
        except Exception as exc:  # noqa: BLE001
            raise OpenAIRequestError(f"OpenAI embedding request failed: {exc}") from exc

        matrix = np.asarray(all_vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise OpenAIRequestError("Unexpected embedding response shape from OpenAI.")
        return _l2_normalize(matrix)

    def index_document(
        self,
        filename: str,
        content: bytes,
        api_key: str | None = None,
    ) -> DocumentIndex:
        """Parse, chunk, embed (or TF-IDF vectorize), and store a document in memory."""
        start_time = time.perf_counter()
        parsed = parse_document(filename, content)
        chunks = chunk_text(
            parsed.text,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("Document produced no searchable text chunks.")

        backend = self._choose_backend(api_key)
        local_vectorizer: TfidfVectorizerIndex | None = None
        if backend == "openai":
            client = self._get_client(api_key)
            embeddings = self._embed_texts(client, [c.text for c in chunks])
        else:
            local_vectorizer, embeddings = TfidfVectorizerIndex.fit([c.text for c in chunks])

        doc_id = uuid.uuid4().hex[:12]
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

        index = DocumentIndex(
            doc_id=doc_id,
            filename=parsed.filename,
            file_type=parsed.file_type,
            page_count=parsed.page_count,
            char_count=len(parsed.text),
            chunks=chunks,
            embeddings=embeddings,
            index_time_ms=elapsed_ms,
            backend=backend,
            local_vectorizer=local_vectorizer,
        )

        self._documents[doc_id] = index
        self._documents.move_to_end(doc_id)
        while len(self._documents) > self._max_documents:
            self._documents.popitem(last=False)

        return index

    def get_document(self, doc_id: str) -> DocumentIndex:
        """Fetch an indexed document or raise DocumentNotFoundError."""
        doc = self._documents.get(doc_id)
        if doc is None:
            raise DocumentNotFoundError(
                "Document session not found or expired. Please upload the file again."
            )
        self._documents.move_to_end(doc_id)
        return doc

    def retrieve(
        self,
        doc_id: str,
        question: str,
        top_k: int | None = None,
        api_key: str | None = None,
    ) -> list[tuple[TextChunk, float]]:
        """Return the top-k chunks most similar to the question."""
        doc = self.get_document(doc_id)

        if doc.backend == "openai":
            client = self._get_client(api_key)
            query_vec = self._embed_texts(client, [question])[0]
        else:
            if doc.local_vectorizer is None:
                raise RuntimeError("Local vectorizer missing for offline document index.")
            query_vec = doc.local_vectorizer.transform_one(question)

        scores = doc.embeddings @ query_vec
        k = min(top_k or self.settings.top_k, len(doc.chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        return [(doc.chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]

    def answer_question(
        self,
        doc_id: str,
        question: str,
        api_key: str | None = None,
    ) -> AnswerResult:
        """Retrieve relevant context and return a concise one-sentence answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        start_time = time.perf_counter()
        doc = self.get_document(doc_id)
        retrieved = self.retrieve(doc_id, cleaned_question, api_key=api_key)

        if doc.backend == "openai":
            client = self._get_client(api_key)
            context_blocks = [
                f"[Excerpt {rank} | Chunk #{chunk.index + 1}]\n{chunk.text}"
                for rank, (chunk, _score) in enumerate(retrieved, start=1)
            ]
            context_text = "\n\n---\n\n".join(context_blocks)
            user_prompt = (
                f"Document excerpts:\n{context_text}\n\n"
                f"Question: {cleaned_question}\n"
                "Direct one-sentence answer:"
            )
            try:
                completion = client.chat.completions.create(
                    model=self.settings.chat_model,
                    temperature=0.0,
                    max_tokens=150,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                answer = (completion.choices[0].message.content or "").strip()
            except Exception as exc:  # noqa: BLE001
                raise OpenAIRequestError(f"OpenAI chat completion failed: {exc}") from exc

            if not answer:
                answer = NOT_FOUND_MESSAGE
        else:
            if doc.local_vectorizer is None:
                raise RuntimeError("Local vectorizer missing for offline document index.")
            answer = extract_best_sentence(
                question=cleaned_question,
                retrieved_chunks=retrieved,
                vectorizer=doc.local_vectorizer,
                not_found_message=NOT_FOUND_MESSAGE,
                all_chunks=doc.chunks,
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
        matched = [
            MatchedChunk(
                index=chunk.index,
                score=round(score, 3),
                preview=(chunk.text[:180] + "...") if len(chunk.text) > 180 else chunk.text,
            )
            for chunk, score in retrieved
        ]

        return AnswerResult(
            answer=answer,
            latency_ms=elapsed_ms,
            matched_chunks=matched,
            backend=doc.backend,
        )
