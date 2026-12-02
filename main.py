import argparse
import shutil
import threading
from pathlib import Path

from rag.embeddings import get_embeddings
from rag.generator import stream_answer, stream_investigator
from rag.loader import load_documents
from rag.retriever import retrieve, warm_retriever
from rag.splitter import split_documents
from rag.tools import build_logs_sqlite
from rag.vectorstore import build_vectorstore, load_vectorstore


def ingest(
    data_dir: str = "dataset/mwi_dataset",
    db_dir: str = "chroma_db",
    logs_db: str = "logs_index.db",
    reset: bool = False,
) -> None:
    if reset and Path(db_dir).exists():
        shutil.rmtree(db_dir)
    docs = load_documents(data_dir)
    if not docs:
        raise ValueError(f"No supported documents found in {data_dir!r}")
    chunks = split_documents(docs)
    build_vectorstore(chunks, get_embeddings(), db_dir)
    print(f"Ingested {len(chunks)} chunks from {len(docs)} source docs into {db_dir!r}.")

    logs_dir = Path(data_dir) / "logs"
    if logs_dir.is_dir():
        build_logs_sqlite(logs_dir, Path(logs_db), force=True)
        print(f"Indexed structured logs into {logs_db!r}.")


def ask_loop(
    data_dir: str = "dataset/mwi_dataset",
    db_dir: str = "chroma_db",
    logs_db: str = "logs_index.db",
    model: str | None = None,
    k: int = 12,
) -> None:
    store = load_vectorstore(get_embeddings(), db_dir)
    threading.Thread(target=warm_retriever, args=(store,), daemon=True).start()
    base = Path(data_dir)
    use_investigator = (base / "database" / "mwi_enterprise.db").is_file() or (base / "logs").is_dir()

    while True:
        try:
            query = input("\nQuestion (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break
        print()
        tokens = (
            stream_investigator(query, store, dataset_dir=base, logs_db_path=logs_db, model=model)
            if use_investigator
            else stream_answer(query, retrieve(store, query, k=k), model=model)
        )
        for token in tokens:
            print(token, end="", flush=True)
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_ingest = subparsers.add_parser("ingest", help="Load, chunk, embed, and store documents")
    p_ingest.add_argument("--data", default="dataset/mwi_dataset", help="Source directory or file")
    p_ingest.add_argument("--db", default="chroma_db", help="ChromaDB persist directory")
    p_ingest.add_argument("--logs-db", default="logs_index.db", help="SQLite index for structured logs")
    p_ingest.add_argument("--reset", action="store_true", help="Delete existing ChromaDB before ingesting")

    p_ask = subparsers.add_parser("ask", help="Ask questions interactively until 'exit'")
    p_ask.add_argument("--data", default="dataset/mwi_dataset", help="Dataset directory for SQLite/log tools")
    p_ask.add_argument("--db", default="chroma_db", help="ChromaDB persist directory")
    p_ask.add_argument("--logs-db", default="logs_index.db", help="SQLite index for structured logs")
    p_ask.add_argument("--model", default=None, help="Gemini model name (defaults to GEMINI_MODEL in .env)")

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(data_dir=args.data, db_dir=args.db, logs_db=args.logs_db, reset=args.reset)
    else:
        ask_loop(data_dir=args.data, db_dir=args.db, logs_db=args.logs_db, model=args.model)
        
#python main.py ingest --data dataset/mwi_dataset --reset