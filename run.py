"""Local development entry point for the Document Q&A Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

import uvicorn

# Allow running `python run.py` directly without installing the package first.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> None:
    uvicorn.run("doc_qa.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
