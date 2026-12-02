# Hybrid Enterprise RAG & Forensic Investigator

A local-first hybrid RAG and multi-source forensic investigation system built with **ChromaDB**, **BM25 (RRF)**, **Ollama**, **SQLite + FTS5**, **LangChain**, **Gemini**, and **Streamlit**.

It supports two modes:
1. **Enterprise Investigation Mode** (`MWI Dataset Mode` in UI, or auto-enabled in CLI when `database/mwi_enterprise.db` or `logs/` is present): A multi-turn tool-calling agent that queries documents, emails, Slack threads, SQLite databases, and log files in parallel with strict cross-source citations.
2. **Thread-Scoped Document Chat** (UI): Upload `.pdf`, `.docx`, `.md`, `.txt`, or image files per chat thread for scoped hybrid retrieval and grounded Q&A.

---

## Architecture

```mermaid
flowchart TD
    U[User Query<br/>Streamlit app.py / CLI main.py] --> M{Mode}

    M -->|Uploaded Docs| R1[retrieve<br/>Chroma + BM25 RRF]
    R1 --> SA[stream_answer<br/>Gemini + calculate]

    M -->|MWI Dataset Mode| SI[stream_investigator<br/>Gemini Tool Loop]
    SI -->|Parallel Tool Batch| T1[hybrid_search]
    SI -->|Parallel Tool Batch| T2[query_sqlite]
    SI -->|Parallel Tool Batch| T3[search_logs]
    SI -->|Parallel Tool Batch| T4[query_logs_sql]
    SI -->|Exact Math| T5[calculate]

    T1 --> R2[ChromaDB nomic-embed-text<br/>+ BM25Okapi RRF]
    T2 --> DB1[(mwi_enterprise.db<br/>read-only)]
    T3 --> DB2[(logs_index.db<br/>log_lines + FTS5 trigram)]
    T4 --> DB2
```

### Module Breakdown

| File | Responsibility |
| :--- | :--- |
| [app.py](app.py) | Streamlit chat UI with persistent threads (`threads.json`), `MWI Dataset Mode` toggle, and per-thread file upload/indexing (`uploads/`). |
| [main.py](main.py) | CLI entrypoint with `ingest` (chunk, embed, index logs) and `ask` (interactive streaming Q&A). |
| [rag/loader.py](rag/loader.py) | Loads `.pdf` (page text + embedded images), `.docx` (paragraphs + Markdown tables), `.md`/`.txt`, images, `emails.json` + attachments, and `slack/` threads (`window=8, step=6` joined with `users.json`). Uses `ChatOllama` (`qwen3.5:4b`) for chart/image transcription. |
| [rag/splitter.py](rag/splitter.py) | `RecursiveCharacterTextSplitter` (`chunk_size=900, chunk_overlap=120`) while keeping images, emails, Slack windows, and Markdown tables atomic. |
| [rag/embeddings.py](rag/embeddings.py) | Local `OllamaEmbeddings` (`nomic-embed-text`, `keep_alive=-1`, `trust_env=False` to bypass system HTTP proxies for `127.0.0.1`). |
| [rag/vectorstore.py](rag/vectorstore.py) | Batched ChromaDB persistence (`batch_size=32`), deduplication via `file_hash`, and BM25 cache invalidation on writes. |
| [rag/retriever.py](rag/retriever.py) | Hybrid search combining Chroma semantic similarity and `BM25Okapi` via Reciprocal Rank Fusion (`semantic_weight=0.6`, `k=12`, `retrieval_k=25`), with in-memory BM25/query-vector caching, concurrent vector+BM25 execution, and `source_type` / UTC window filtering. |
| [rag/tools.py](rag/tools.py) | Investigator tools (`hybrid_search`, `query_sqlite`, `search_logs`, `query_logs_sql`, `calculate`) and `build_logs_sqlite` (indexes CSV/NDJSON/raw `.log` files into `logs_index.db` with `timestamp_utc` indexes and FTS5 `trigram` full-text search). |
| [rag/generator.py](rag/generator.py) | `stream_answer` and `stream_investigator` using `ChatGoogleGenerativeAI` (default `gemini-3.5-flash-lite`, `timeout=30`, `max_retries=2`), parallel tool execution, and cross-source corroboration prompts. |

### Citation Formats (Investigator Mode)
- **Documents:** `[DOC: <filename>#p<page>]` (or `[DOC: <filename>]`)
- **SQLite rows:** `[SQL: <table>:<primary_key>]`
- **Log lines:** `[LOG: <filename>:<line_number>]`
- **Emails:** `[EMAIL: <email_id>]`
- **Slack messages:** `[SLACK: <message_id>]`

---

## Prerequisites

1. **Python** (3.11+ recommended; tested on Python 3.13)
2. **Ollama** running locally on `http://127.0.0.1:11434`:
   ```powershell
   ollama pull nomic-embed-text
   ollama pull qwen3.5:4b   # required only if ingesting PDFs with images or image files
   ```
3. **Google Gemini API Key**

---

## Setup

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure `.env` in the project root:**
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
   *(Either `GEMINI_API_KEY` or `GOOGLE_API_KEY` is accepted; `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite` if omitted.)*

---

## Usage

### 1. Ingest the Dataset
Load, chunk, embed into `chroma_db/`, and index `logs/` into `logs_index.db`:
```powershell
python main.py ingest --data dataset/mwi_dataset --reset
```
Optional flags:
- `--data`: Source directory or file (default: `dataset/mwi_dataset`)
- `--db`: ChromaDB persist directory (default: `chroma_db`)
- `--logs-db`: SQLite log index path (default: `logs_index.db`)
- `--reset`: Delete existing `chroma_db` before ingesting

### 2. Run the Streamlit Web UI
```powershell
streamlit run app.py
```
- Use **+ New Chat** to create isolated threads (persisted in `threads.json`).
- Toggle **MWI Dataset Mode (SQLite + Logs)** to investigate the MWI enterprise dataset across docs, emails, Slack, `mwi_enterprise.db`, and `logs/`.
- Or upload `.pdf`, `.docx`, `.md`, `.txt`, `.png`, `.jpg`, `.jpeg` files in the sidebar and click **Upload & Index** for thread-scoped Q&A.

### 3. Run the Interactive CLI
```powershell
python main.py ask
```
Optional flags:
- `--data`: Dataset directory for SQLite/log tools (default: `dataset/mwi_dataset`)
- `--db`: ChromaDB persist directory (default: `chroma_db`)
- `--logs-db`: SQLite log index path (default: `logs_index.db`)
- `--model`: Override `GEMINI_MODEL` (e.g. `--model gemini-3.5-flash`)

Type `exit` or `quit` to leave the interactive loop.

---

## Generated / Ignored Files
`.gitignore` excludes `.env`, `.venv/`, `chroma_db/`, `logs_index.db`, `threads.json`, `uploads/`, and `data/`.
