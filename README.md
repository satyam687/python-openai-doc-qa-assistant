 <img width="1366" height="636" alt="doc   Ans" src="https://github.com/user-attachments/assets/f4cdcfbf-dd2c-4758-a81b-88e381a7e6e0" />





# Python OpenAI Doc Q&A Assistant

A lightweight Retrieval-Augmented Generation (RAG) web application built with **Python**, **FastAPI**, **JavaScript**, **NumPy**, and the **OpenAI API**. Upload a document (`.pdf`, `.docx`, `.txt`, or `.md`), ask natural-language questions, and receive a concise, one-sentence answer grounded strictly in the document's contents.

## Features & Architecture

- **Multi-format parsing** (`src/doc_qa/parsers.py`): Extracts text from **PDF** (with page markers via `pypdf`), **Word (`.docx`)** (paragraphs and tables via `python-docx`), and **plain text / Markdown (`.txt`, `.md`)**.
- **Boundary-aware chunking** (`src/doc_qa/chunker.py`): Splits normalized text into overlapping ~800-character chunks along paragraph, sentence, and word boundaries so context is preserved.
- **Fast semantic retrieval** (`src/doc_qa/rag.py`, `src/doc_qa/local_qa.py`):
  - **OpenAI Mode** (when an `OPENAI_API_KEY` is provided): Batch-embeds chunks once on upload using `text-embedding-3-small`, runs NumPy cosine similarity retrieval, and generates a one-sentence answer via `gpt-4o-mini`.
  - **Local Offline Mode** (automatic fallback when no OpenAI key is configured): Uses pure-NumPy TF-IDF cosine retrieval and sentence-level extractive Q&A—no API key or external downloads required.
- **Direct, honest answers**: Returns a single direct sentence—or honestly states `"That information is not present in the uploaded document."` when unsupported.
- **Lightweight FastAPI + JS frontend** (`src/doc_qa/main.py`, `src/doc_qa/static/`): Drag-and-drop upload, question box, instant answer card with latency readout, collapsible retrieved excerpts, and an optional **API Key** toggle in the header.

## How to Get an OpenAI API Key

1. Sign in or create an account at [platform.openai.com](https://platform.openai.com/).
2. Open **API keys** from the left sidebar (or visit [platform.openai.com/api-keys](https://platform.openai.com/api-keys)).
3. Click **Create new secret key**, name it (e.g., `doc-qa-local`), and copy the `sk-...` key immediately.
4. Make sure your OpenAI account has billing/credits enabled so API requests succeed.

## Running Locally

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Configure your OpenAI API key

Copy `.env.example` to `.env` and add your key:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Edit `.env`:
```env
OPENAI_API_KEY=sk-your-actual-key-here
```

*(Alternatively, leave `OPENAI_API_KEY` blank in `.env` and paste your key directly into the **API Key** field in the web UI.)*

### 3. Start the server

```bash
python run.py
```

Open **http://127.0.0.1:8000** in your browser, upload a document, and start asking questions.

## Running Tests

The test suite mocks OpenAI API calls so it runs offline and deterministically:

```bash
python -m pytest -v
```

## Project Structure

```text
.
├── .env.example              # Environment configuration template
├── pyproject.toml            # Project metadata & pytest configuration
├── requirements.txt          # Python dependencies
├── run.py                    # Local Uvicorn entry point
├── src/
│   └── doc_qa/
│       ├── config.py         # Environment settings & placeholder key guard
│       ├── parsers.py        # PDF, DOCX, TXT/MD text extraction
│       ├── chunker.py        # Boundary-aware overlapping text chunker
│       ├── rag.py            # OpenAI embeddings, NumPy cosine search, Q&A
│       ├── main.py           # FastAPI routes & static UI serving
│       └── static/
│           ├── index.html    # Minimal browser interface
│           ├── styles.css    # Clean responsive styling
│           └── app.js        # Upload & Q&A client logic
└── tests/
    ├── test_chunker.py
    ├── test_parsers.py
    └── test_api.py
```

## API Endpoints

- `GET /api/health` — Returns server status, active models, and whether a non-placeholder server `OPENAI_API_KEY` is configured.
- `POST /api/upload` — Accepts `multipart/form-data` (`file`) and optional `X-OpenAI-API-Key` header; returns `doc_id`, chunk count, and indexing time.
- `POST /api/ask` — Accepts JSON `{"doc_id": "...", "question": "..."}` and optional `X-OpenAI-API-Key` header; returns `answer`, `latency_ms`, and `matched_chunks`.
