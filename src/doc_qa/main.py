"""FastAPI web server and REST endpoints for the Document Q&A Assistant."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from doc_qa.parsers import DocumentParseError, UnsupportedFileTypeError
from doc_qa.rag import (
    DocumentNotFoundError,
    MissingAPIKeyError,
    OpenAIRequestError,
    RAGPipeline,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    page_count: int | None
    char_count: int
    chunk_count: int
    index_time_ms: float
    backend: str


class AskRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1, max_length=2000)


class MatchedChunkOut(BaseModel):
    index: int
    score: float
    preview: str


class AskResponse(BaseModel):
    answer: str
    latency_ms: float
    matched_chunks: list[MatchedChunkOut]
    backend: str


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    rag = pipeline or RAGPipeline()
    app = FastAPI(
        title="Python OpenAI Doc Q&A Assistant",
        description="Upload a document and ask natural-language questions for instant one-sentence answers.",
        version="0.1.0",
    )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "has_server_api_key": rag.has_default_api_key(),
            "active_backend": rag.default_backend(),
            "qa_mode": rag.settings.qa_mode,
            "embedding_model": rag.settings.embedding_model,
            "chat_model": rag.settings.chat_model,
            "max_upload_mb": rag.settings.max_upload_mb,
        }

    @app.post("/api/upload", response_model=UploadResponse)
    async def upload_document(
        file: UploadFile = File(...),
        x_openai_api_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    ) -> UploadResponse:
        max_bytes = rag.settings.max_upload_mb * 1024 * 1024
        content = await file.read()
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {rag.settings.max_upload_mb} MB upload limit.",
            )

        try:
            doc_index = rag.index_document(
                filename=file.filename or "",
                content=content,
                api_key=x_openai_api_key,
            )
        except UnsupportedFileTypeError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except (DocumentParseError, MissingAPIKeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OpenAIRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return UploadResponse(
            doc_id=doc_index.doc_id,
            filename=doc_index.filename,
            file_type=doc_index.file_type,
            page_count=doc_index.page_count,
            char_count=doc_index.char_count,
            chunk_count=len(doc_index.chunks),
            index_time_ms=doc_index.index_time_ms,
            backend=doc_index.backend,
        )

    @app.post("/api/ask", response_model=AskResponse)
    async def ask_question(
        payload: AskRequest,
        x_openai_api_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    ) -> AskResponse:
        try:
            result = rag.answer_question(
                doc_id=payload.doc_id,
                question=payload.question,
                api_key=x_openai_api_key,
            )
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (MissingAPIKeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OpenAIRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return AskResponse(
            answer=result.answer,
            latency_ms=result.latency_ms,
            matched_chunks=[
                MatchedChunkOut(index=c.index, score=c.score, preview=c.preview)
                for c in result.matched_chunks
            ],
            backend=result.backend,
        )

    return app


app = create_app()
