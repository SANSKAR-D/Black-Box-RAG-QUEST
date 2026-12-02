from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rag.retriever import invalidate_bm25_cache


def add_documents_batched(
    store: Chroma,
    chunks: list[Document],
    batch_size: int = 32,
) -> None:
    """Add documents in small batches so Ollama's /api/embed runner is not overloaded."""
    for i in range(0, len(chunks), batch_size):
        store.add_documents(chunks[i : i + batch_size])
    invalidate_bm25_cache(store)


def build_vectorstore(
    chunks: list[Document],
    embeddings: Embeddings,
    persist_dir: str | Path = "chroma_db",
    batch_size: int = 32,
) -> Chroma:
    """Create and persist a Chroma vector store from chunks in batches."""
    store = load_vectorstore(embeddings, persist_dir)
    add_documents_batched(store, chunks, batch_size=batch_size)
    return store


def load_vectorstore(
    embeddings: Embeddings,
    persist_dir: str | Path = "chroma_db",
) -> Chroma:
    """Load an existing persisted Chroma vector store."""
    return Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
    )


def has_document(store: Chroma, thread_id: str, file_hash: str) -> bool:
    """Return True if a file with file_hash is already indexed in thread_id."""
    existing = store.get(
        where={"$and": [{"thread_id": thread_id}, {"file_hash": file_hash}]},
        include=[],
    )
    return bool(existing.get("ids"))
