import re
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

_BM25_CACHE: dict[tuple, tuple[list[Document], BM25Okapi]] = {}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _doc_key(doc: Document) -> tuple[str, tuple[tuple[str, object], ...]]:
    return (doc.page_content, tuple(sorted((doc.metadata or {}).items())))


def _build_where(thread_id: str | None, source_type: str | None) -> dict | None:
    clauses = []
    if thread_id:
        clauses.append({"thread_id": thread_id})
    if source_type:
        clauses.append({"source_type": source_type})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _matches_filters(
    meta: dict,
    source_type: str | None,
    start_utc: str | None,
    end_utc: str | None,
) -> bool:
    if source_type and meta.get("source_type") != source_type:
        return False
    if start_utc or end_utc:
        ts = meta.get("timestamp_utc")
        if ts:
            end_ts = meta.get("end_utc", ts)
            if start_utc and end_ts < start_utc:
                return False
            if end_utc and ts > end_utc:
                return False
    return True


def _get_bm25_corpus(store: Chroma, thread_id: str | None) -> tuple[list[Document], BM25Okapi] | None:
    where = {"thread_id": thread_id} if thread_id else None
    data = store.get(where=where, include=["documents", "metadatas"])
    raw_docs = data.get("documents") or []
    if not raw_docs:
        return None

    cache_key = (id(store), thread_id, len(raw_docs))
    cached = _BM25_CACHE.get(cache_key)
    if cached is not None:
        return cached

    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(raw_docs, data.get("metadatas") or [{}] * len(raw_docs))
    ]
    bm25 = BM25Okapi([_tokenize(d.page_content) for d in all_docs])
    _BM25_CACHE[cache_key] = (all_docs, bm25)
    return all_docs, bm25


def retrieve(
    store: Chroma,
    query: str,
    k: int = 12,
    retrieval_k: int = 25,
    semantic_weight: float = 0.6,
    thread_id: str | None = None,
    source_type: str | None = None,
    start_utc: str | None = None,
    end_utc: str | None = None,
) -> list[Document]:
    """Hybrid search combining Chroma semantic similarity and BM25 via RRF with optional source/UTC filters."""
    source_type = source_type or None
    start_utc = start_utc or None
    end_utc = end_utc or None
    where = _build_where(thread_id, source_type)

    corpus = _get_bm25_corpus(store, thread_id)
    if corpus is None:
        sem = store.similarity_search(query, k=k, filter=where)
        return [d for d in sem if _matches_filters(d.metadata or {}, source_type, start_utc, end_utc)][:k]

    all_docs, bm25 = corpus
    pool_size = min(len(all_docs), max(k, retrieval_k))

    # Over-fetch slightly when UTC pre-filtering is active so post-filter still leaves enough candidates.
    sem_fetch = min(len(all_docs), pool_size * 2) if (start_utc or end_utc) else pool_size
    sem_docs = [
        d
        for d in store.similarity_search(query, k=sem_fetch, filter=where)
        if _matches_filters(d.metadata or {}, source_type, start_utc, end_utc)
    ][:pool_size]

    bm25_scores = bm25.get_scores(_tokenize(query))
    valid_indices = [
        i
        for i, d in enumerate(all_docs)
        if bm25_scores[i] > 0 and _matches_filters(d.metadata or {}, source_type, start_utc, end_utc)
    ]
    valid_indices.sort(key=lambda i: bm25_scores[i], reverse=True)
    bm25_docs = [all_docs[i] for i in valid_indices[:pool_size]]

    fused_scores: dict[tuple, float] = {}
    docs_by_key: dict[tuple, Document] = {}
    for rank, doc in enumerate(sem_docs, start=1):
        key = _doc_key(doc)
        docs_by_key[key] = doc
        fused_scores[key] = fused_scores.get(key, 0.0) + semantic_weight / (60 + rank)

    bm25_weight = 1.0 - semantic_weight
    for rank, doc in enumerate(bm25_docs, start=1):
        key = _doc_key(doc)
        docs_by_key[key] = doc
        fused_scores[key] = fused_scores.get(key, 0.0) + bm25_weight / (60 + rank)

    ranked_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)
    return [docs_by_key[key] for key in ranked_keys[:k]]
