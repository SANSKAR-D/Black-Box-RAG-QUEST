import hashlib
import json
import threading
import uuid
from pathlib import Path

import streamlit as st

from rag.embeddings import get_embeddings
from rag.generator import stream_answer, stream_investigator
from rag.loader import load_documents
from rag.retriever import retrieve, warm_retriever
from rag.splitter import split_documents
from rag.vectorstore import add_documents_batched, has_document, load_vectorstore

THREADS_FILE = Path("threads.json")
UPLOADS_DIR = Path("uploads")


def _load_threads() -> dict:
    if THREADS_FILE.exists():
        raw = THREADS_FILE.read_text(encoding="utf-8").strip()
        if raw:
            data = json.loads(raw)
            if data:
                return data
    tid = uuid.uuid4().hex[:8]
    return {tid: {"title": "Chat 1", "docs": [], "messages": []}}


def _save_threads(threads: dict) -> None:
    THREADS_FILE.write_text(json.dumps(threads, indent=2), encoding="utf-8")


@st.cache_resource
def _get_store():
    store = load_vectorstore(get_embeddings())
    threading.Thread(target=warm_retriever, args=(store,), daemon=True).start()
    return store


def _ingest_files(files, thread_id: str, thread: dict, store) -> tuple[list[str], list[str]]:
    added, skipped = [], []
    known_hashes = {d["hash"] for d in thread["docs"]}
    thread_dir = UPLOADS_DIR / thread_id
    thread_dir.mkdir(parents=True, exist_ok=True)

    for uploaded in files:
        raw = uploaded.getvalue()
        file_hash = hashlib.sha256(raw).hexdigest()
        if file_hash in known_hashes or has_document(store, thread_id, file_hash):
            skipped.append(uploaded.name)
            continue

        file_path = thread_dir / uploaded.name
        file_path.write_bytes(raw)
        docs = load_documents(file_path)
        for doc in docs:
            doc.metadata.update(
                {"thread_id": thread_id, "file_hash": file_hash, "filename": uploaded.name}
            )
        chunks = split_documents(docs)
        if chunks:
            add_documents_batched(store, chunks)

        known_hashes.add(file_hash)
        thread["docs"].append({"name": uploaded.name, "hash": file_hash})
        added.append(f"{uploaded.name} ({len(chunks)} chunks)")
    return added, skipped


st.set_page_config(page_title="Local RAG Chat", layout="wide")

if "threads" not in st.session_state:
    st.session_state.threads = _load_threads()
if "active_thread" not in st.session_state or st.session_state.active_thread not in st.session_state.threads:
    st.session_state.active_thread = next(iter(st.session_state.threads))

threads = st.session_state.threads
store = _get_store()

with st.sidebar:
    st.title("Chat Threads")
    if st.button("+ New Chat", use_container_width=True):
        tid = uuid.uuid4().hex[:8]
        threads[tid] = {"title": f"Chat {len(threads) + 1}", "docs": [], "messages": []}
        st.session_state.active_thread = tid
        _save_threads(threads)
        st.rerun()

    thread_ids = list(threads.keys())
    selected = st.radio(
        "Select a thread",
        thread_ids,
        index=thread_ids.index(st.session_state.active_thread),
        format_func=lambda tid: f"{threads[tid]['title']} ({len(threads[tid]['docs'])} docs)",
        label_visibility="collapsed",
    )
    if selected != st.session_state.active_thread:
        st.session_state.active_thread = selected
        st.rerun()

    active_id = st.session_state.active_thread
    active = threads[active_id]

    st.divider()
    mwi_mode = st.toggle(
        "MWI Dataset Mode (SQLite + Logs)",
        value=active.get("mwi_mode", False),
        key=f"mwi_mode_{active_id}",
    )
    if mwi_mode != active.get("mwi_mode", False):
        active["mwi_mode"] = mwi_mode
        _save_threads(threads)

    st.divider()
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Add PDF, DOCX, Markdown, Text, or Images",
        type=["pdf", "docx", "md", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"uploader_{active_id}",
    )
    if st.button("Upload & Index", use_container_width=True, disabled=not uploaded_files):
        with st.spinner("Indexing documents..."):
            added, skipped = _ingest_files(uploaded_files, active_id, active, store)
            _save_threads(threads)
        if added:
            st.success("Added: " + ", ".join(added))
        if skipped:
            st.warning("Already uploaded (skipped): " + ", ".join(skipped))

    if active["docs"]:
        st.caption("Documents in this thread:")
        for doc_info in active["docs"]:
            st.text(f"• {doc_info['name']}")

active_id = st.session_state.active_thread
active = threads[active_id]
mwi_mode = active.get("mwi_mode", False)

st.header(active["title"])
if mwi_mode:
    st.caption("MWI Dataset Mode: docs, emails, Slack + mwi_enterprise.db + logs/")
elif active["docs"]:
    st.caption("Scoped to: " + ", ".join(d["name"] for d in active["docs"]))
else:
    st.info("Upload documents in the sidebar or enable MWI Dataset Mode to start chatting.")

for msg in active["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question..."):
    if not mwi_mode and not active["docs"]:
        st.warning("Please upload at least one document or enable MWI Dataset Mode.")
    else:
        active["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching & reasoning..."):
                    if mwi_mode:
                        answer = st.write_stream(
                            stream_investigator(prompt, store, dataset_dir="dataset/mwi_dataset")
                        )
                    else:
                        docs = retrieve(store, prompt, thread_id=active_id)
                        answer = st.write_stream(stream_answer(prompt, docs))
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                st.stop()
        active["messages"].append({"role": "assistant", "content": answer})
        _save_threads(threads)
