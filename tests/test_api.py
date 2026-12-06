"""Integration tests for the RAG pipeline and FastAPI endpoints with mocked OpenAI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from fastapi.testclient import TestClient

from doc_qa.config import Settings
from doc_qa.main import create_app
from doc_qa.rag import NOT_FOUND_MESSAGE, RAGPipeline


@dataclass
class _FakeEmbeddingItem:
    index: int
    embedding: list[float]


@dataclass
class _FakeEmbeddingsResponse:
    data: list[_FakeEmbeddingItem]


@dataclass
class _FakeMessage:
    content: str


@dataclass
class _FakeChoice:
    message: _FakeMessage


@dataclass
class _FakeChatResponse:
    choices: list[_FakeChoice]


class _FakeEmbeddingsAPI:
    def create(self, model: str, input: list[str]) -> _FakeEmbeddingsResponse:  # noqa: A002
        items: list[_FakeEmbeddingItem] = []
        for idx, text in enumerate(input):
            lower = text.lower()
            vec = np.array(
                [
                    1.0 if ("refund" in lower or "return" in lower) else 0.05,
                    1.0 if ("shipping" in lower or "delivery" in lower) else 0.05,
                    1.0 if ("warranty" in lower or "guarantee" in lower) else 0.05,
                    0.1,
                ],
                dtype=np.float32,
            )
            items.append(_FakeEmbeddingItem(index=idx, embedding=vec.tolist()))
        return _FakeEmbeddingsResponse(data=items)


class _FakeCompletionsAPI:
    def create(self, model: str, temperature: float, max_tokens: int, messages: list[dict]) -> _FakeChatResponse:
        user_msg = messages[-1]["content"]
        question_line = ""
        for line in user_msg.splitlines():
            if line.startswith("Question:"):
                question_line = line.lower()
                break

        if "refund" in question_line and "30 days" in user_msg.lower():
            reply = "Customers may request a full refund within 30 days of purchase."
        else:
            reply = NOT_FOUND_MESSAGE
        return _FakeChatResponse(choices=[_FakeChoice(message=_FakeMessage(content=reply))])


class _FakeChatAPI:
    def __init__(self) -> None:
        self.completions = _FakeCompletionsAPI()


class FakeOpenAIClient:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.embeddings = _FakeEmbeddingsAPI()
        self.chat = _FakeChatAPI()


def _build_test_client(api_key: str = "sk-test-key", qa_mode: str = "auto") -> TestClient:
    settings = Settings(
        openai_api_key=api_key,
        embedding_model="text-embedding-3-small",
        chat_model="gpt-4o-mini",
        chunk_size=120,
        chunk_overlap=20,
        top_k=2,
        max_upload_mb=1,
        qa_mode=qa_mode,
    )
    pipeline = RAGPipeline(settings=settings, client_factory=FakeOpenAIClient)
    return TestClient(create_app(pipeline))


def test_health_endpoint_and_homepage() -> None:
    client = _build_test_client()
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["has_server_api_key"] is True

    home = client.get("/")
    assert home.status_code == 200
    assert "Doc Q&amp;A Assistant" in home.text


def test_upload_and_ask_known_and_unknown_questions() -> None:
    client = _build_test_client()
    doc_text = (
        "Standard shipping takes 3 to 5 business days across the continental US. "
        "Customers may request a full refund within 30 days of purchase with a receipt. "
        "All electronics include a one-year manufacturer warranty."
    )

    upload_res = client.post(
        "/api/upload",
        files={"file": ("policy.txt", doc_text.encode("utf-8"), "text/plain")},
    )
    assert upload_res.status_code == 200
    upload_data = upload_res.json()
    doc_id = upload_data["doc_id"]
    assert upload_data["chunk_count"] >= 2

    ask_known = client.post(
        "/api/ask",
        json={"doc_id": doc_id, "question": "What is the refund policy?"},
    )
    assert ask_known.status_code == 200
    assert "30 days" in ask_known.json()["answer"]

    ask_unknown = client.post(
        "/api/ask",
        json={"doc_id": doc_id, "question": "Who is the CEO?"},
    )
    assert ask_unknown.status_code == 200
    assert ask_unknown.json()["answer"] == NOT_FOUND_MESSAGE


def test_error_handling_for_missing_key_bad_doc_and_unsupported_file() -> None:
    client = _build_test_client(api_key="", qa_mode="openai")

    no_key = client.post(
        "/api/upload",
        files={"file": ("doc.txt", b"Some text content.", "text/plain")},
    )
    assert no_key.status_code == 400

    with_key = client.post(
        "/api/upload",
        headers={"X-OpenAI-API-Key": "sk-session-key"},
        files={"file": ("doc.txt", b"Some text content.", "text/plain")},
    )
    assert with_key.status_code == 200
    assert with_key.json()["backend"] == "openai"

    bad_ext = client.post(
        "/api/upload",
        headers={"X-OpenAI-API-Key": "sk-session-key"},
        files={"file": ("archive.zip", b"1234", "application/zip")},
    )
    assert bad_ext.status_code == 415

    bad_doc = client.post(
        "/api/ask",
        headers={"X-OpenAI-API-Key": "sk-session-key"},
        json={"doc_id": "nonexistent", "question": "Anything?"},
    )
    assert bad_doc.status_code == 404


def test_placeholder_api_key_is_treated_as_missing_and_falls_back_in_auto_mode() -> None:
    strict_client = _build_test_client(api_key="sk-your-openai-api-key-here", qa_mode="openai")
    strict_health = strict_client.get("/api/health").json()
    assert strict_health["has_server_api_key"] is False

    res = strict_client.post(
        "/api/upload",
        files={"file": ("doc.txt", b"Some text content.", "text/plain")},
    )
    assert res.status_code == 400
    assert "placeholder" in res.json()["detail"].lower()

    # In default auto mode, missing/placeholder key seamlessly uses Local Offline Mode.
    auto_client = _build_test_client(api_key="sk-your-openai-api-key-here", qa_mode="auto")
    auto_health = auto_client.get("/api/health").json()
    assert auto_health["has_server_api_key"] is False
    assert auto_health["active_backend"] == "local"

    doc_text = (
        "The annual conference starts on October 14 in Seattle. "
        "Tickets cost $250 for early registration."
    )
    up = auto_client.post(
        "/api/upload",
        files={"file": ("event.txt", doc_text.encode("utf-8"), "text/plain")},
    )
    assert up.status_code == 200
    assert up.json()["backend"] == "local"

    ask = auto_client.post(
        "/api/ask",
        json={"doc_id": up.json()["doc_id"], "question": "When does the conference start?"},
    )
    assert ask.status_code == 200
    assert ask.json()["backend"] == "local"
    assert "October 14" in ask.json()["answer"]

    ask_missing = auto_client.post(
        "/api/ask",
        json={"doc_id": up.json()["doc_id"], "question": "What is the Wi-Fi password?"},
    )
    assert ask_missing.status_code == 200
    assert ask_missing.json()["answer"] == NOT_FOUND_MESSAGE
