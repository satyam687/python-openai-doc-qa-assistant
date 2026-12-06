"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

_PLACEHOLDER_PATTERNS = (
    "sk-your-",
    "your-openai-api-key",
    "your-api-key",
    "your_openai_api_key",
    "replace-with",
)


def sanitize_api_key(raw: str) -> str:
    """Return stripped API key, or empty string if it is a known placeholder."""
    cleaned = raw.strip()
    lower = cleaned.lower()
    if not cleaned or any(pattern in lower for pattern in _PLACEHOLDER_PATTERNS):
        return ""
    return cleaned


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Document Q&A Assistant."""

    openai_api_key: str
    embedding_model: str
    chat_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_upload_mb: int
    qa_mode: str = "auto"

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("QA_MODE", "auto").strip().lower()
        if mode not in {"auto", "openai", "local"}:
            mode = "auto"
        return cls(
            openai_api_key=sanitize_api_key(os.getenv("OPENAI_API_KEY", "")),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip(),
            chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip(),
            chunk_size=max(200, int(os.getenv("CHUNK_SIZE", "800"))),
            chunk_overlap=max(0, int(os.getenv("CHUNK_OVERLAP", "150"))),
            top_k=max(1, int(os.getenv("TOP_K_CHUNKS", "5"))),
            max_upload_mb=max(1, int(os.getenv("MAX_UPLOAD_MB", "20"))),
            qa_mode=mode,
        )
