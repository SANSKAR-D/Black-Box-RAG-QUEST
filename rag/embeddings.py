from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings


def get_embeddings(model_name: str = "nomic-embed-text") -> OllamaEmbeddings:
    """Return a local Ollama embedding model kept alive in memory."""
    return OllamaEmbeddings(
        model=model_name,
        keep_alive=-1,
        client_kwargs={"trust_env": False},
    )


def embed_chunks(
    chunks: list[Document],
    embeddings: Embeddings,
) -> list[list[float]]:
    """Generate embedding vectors for a list of document chunks."""
    return embeddings.embed_documents([chunk.page_content for chunk in chunks])
