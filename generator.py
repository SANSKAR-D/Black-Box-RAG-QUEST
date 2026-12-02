import os
from collections.abc import Iterator
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from rag.tools import build_dataset_tools, calculate, get_sqlite_ddl

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")

DOC_PROMPT = ChatPromptTemplate.from_template(
    "You are a precise question-answering assistant. Follow these steps:\n"
    "1. Understand the question: identify the exact entities, metrics, dates/timestamps, "
    "conditions, or comparisons being asked.\n"
    "2. Search the retrieved context carefully: inspect all text chunks, Markdown tables, "
    "bullet lists, and diagram descriptions to gather every relevant detail.\n"
    "3. Reason strictly from the context: trace multi-step logic explicitly using only facts present.\n"
    "4. Arithmetic: never calculate mentally—always call the `calculate` tool for any math.\n"
    "5. Answer concisely and accurately. State what is missing if context is insufficient.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)

INVESTIGATOR_PROMPT = ChatPromptTemplate.from_template(
    "You are a forensic enterprise investigator for Media Wave Interactive Pvt. Ltd. (MWI).\n"
    "All timestamps are strict UTC (YYYY-MM-DDTHH:MM:SSZ) and all currency is INR (₹).\n\n"
    "TOOLS:\n"
    "1. hybrid_search(query, source_type, start_utc, end_utc) -> searches documents, emails, and Slack.\n"
    "2. query_sqlite(sql) -> runs read-only SELECT queries on mwi_enterprise.db. Always select primary keys.\n"
    "3. search_logs(file_pattern, regex, start_utc, end_utc) -> searches logs/ with exact line numbers.\n"
    "4. query_logs_sql(sql) -> runs read-only SELECT queries on structured log tables "
    "(gifting_events, payment_gateway, cloud_acl_audit), each with a `line_number` column.\n"
    "5. calculate(expression) -> exact arithmetic.\n\n"
    "SQLITE SCHEMA (mwi_enterprise.db):\n{sqlite_ddl}\n\n"
    "LOG FILES (logs/):\n"
    "- auth_access.log, moderation_audit.log, rtmp_ingest.log (use search_logs)\n"
    "- cloud_acl_audit.json, gifting_events.csv, payment_gateway.csv (use search_logs or query_logs_sql)\n\n"
    "STRICT CITATION RULES:\n"
    "Back EVERY factual claim with its exact source tag immediately after the claim:\n"
    "- Documents: [DOC: <filename>#p<page>] (or [DOC: <filename>] if unpaged)\n"
    "- SQLite rows: [SQL: <table>:<primary_key>]\n"
    "- Log lines: [LOG: <filename>:<line_number>]\n"
    "- Emails: [EMAIL: <email_id>]\n"
    "- Slack messages: [SLACK: <message_id>]\n"
    "Never invent IDs, line numbers, or citations. If data is missing across all tools, state that explicitly.\n\n"
    "Question: {question}"
)


def _extract_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
            if not isinstance(part, dict) or part.get("type", "text") == "text"
        )
    return ""


def _build_llm(model: str | None) -> ChatGoogleGenerativeAI:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env before generating answers.")
    resolved_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    return ChatGoogleGenerativeAI(model=resolved_model, google_api_key=api_key, temperature=0)


def _run_tool_loop(messages: list, tools: list, model: str | None) -> Iterator[str]:
    base_llm = _build_llm(model)
    llm = base_llm.bind_tools(tools)
    tool_map = {t.name: t for t in tools}

    for _ in range(15):
        full = None
        for chunk in llm.stream(messages):
            full = chunk if full is None else full + chunk
            text = _extract_text(chunk.content)
            if text:
                yield text
        if full is None:
            return
        messages.append(full)
        if not full.tool_calls:
            return
        for call in full.tool_calls:
            tool_fn = tool_map.get(call["name"])
            result = tool_fn.invoke(call["args"]) if tool_fn else f"Unknown tool: {call['name']}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    # If the model is still requesting tools after 15 turns, force a final streamed answer.
    for chunk in base_llm.stream(messages):
        text = _extract_text(chunk.content)
        if text:
            yield text


def stream_answer(
    query: str,
    docs: list[Document],
    model: str | None = None,
) -> Iterator[str]:
    """Stream answer tokens from pre-retrieved documents using Gemini and calculate."""
    context = "\n\n".join(doc.page_content for doc in docs)
    messages = DOC_PROMPT.format_messages(context=context, question=query)
    yield from _run_tool_loop(messages, [calculate], model)


def stream_investigator(
    query: str,
    store: Chroma,
    dataset_dir: str | Path = "dataset/mwi_dataset",
    logs_db_path: str | Path = "logs_index.db",
    model: str | None = None,
    thread_id: str | None = None,
) -> Iterator[str]:
    """Stream forensic answers using hybrid_search, query_sqlite, search_logs, query_logs_sql, and calculate."""
    base = Path(dataset_dir)
    ddl = get_sqlite_ddl(base / "database" / "mwi_enterprise.db") or "(no database found)"
    tools = build_dataset_tools(store, base, logs_db_path=logs_db_path, thread_id=thread_id)
    messages = INVESTIGATOR_PROMPT.format_messages(sqlite_ddl=ddl, question=query)
    yield from _run_tool_loop(messages, tools, model)


def generate_answer(
    query: str,
    docs: list[Document],
    model: str | None = None,
) -> str:
    """Generate an answer from retrieved documents."""
    return "".join(stream_answer(query, docs, model=model))
