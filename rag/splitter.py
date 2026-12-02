import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_TABLE_RE = re.compile(r"((?:^[ \t]*\|[^\n]*\|[ \t]*(?:\r?\n|$)){2,})", re.MULTILINE)
_ATOMIC_SOURCE_TYPES = {"email", "slack"}


def _with_citation(chunk: Document, citation_id: str | None) -> Document:
    if citation_id and not chunk.page_content.startswith(citation_id):
        chunk.page_content = f"{citation_id}\n{chunk.page_content}"
    return chunk


def split_documents(
    documents: list[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Split prose into chunks while keeping images, emails, Slack windows, and Markdown tables atomic."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[Document] = []
    for doc in documents:
        if doc.metadata.get("type") == "image" or doc.metadata.get("source_type") in _ATOMIC_SOURCE_TYPES:
            chunks.append(doc)
            continue

        citation_id = doc.metadata.get("citation_id")
        for part in _TABLE_RE.split(doc.page_content):
            if not part.strip():
                continue
            part_doc = Document(page_content=part.strip(), metadata=dict(doc.metadata))
            if _TABLE_RE.fullmatch(part):
                chunks.append(_with_citation(part_doc, citation_id))
            else:
                for sub in splitter.split_documents([part_doc]):
                    chunks.append(_with_citation(sub, citation_id))
    return chunks
