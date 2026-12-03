import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from rag.tools import build_dataset_tools, build_logs_sqlite, calculate, get_sqlite_ddl

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=8)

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
    "EFFICIENCY: Issue all independent tool calls (e.g., hybrid_search, query_sqlite, search_logs) "
    "together in the same turn so they execute in parallel and minimize round-trips. "
    "Use WHERE/LIMIT on large tables (e.g., transactions, logs) and avoid repeating identical unfiltered hybrid_search calls.\n\n"
    "COMPLETENESS & ENTITY RESOLUTION:\n"
    "- Resolve every referenced foreign key/ID (e.g., agency_id -> agencies.name & contact_email, emp_id -> employees.name & email) "
    "via SQL JOIN or follow-up query_sqlite; never tell the user to look up a column generically when the value exists in the DB.\n"
    "- Include full entity metadata (e.g., tier, status, dates), table-wide summary counts (e.g., total & GROUP BY status) "
    "for queried status tables, and exact derived intervals/deltas (using `calculate` for any arithmetic or day differences).\n\n"
    "CROSS-SOURCE CORROBORATION:\n"
    "Do NOT stop once SQL/Docs/one Email answer the core facts. Before writing the final answer, "
    "corroborate in parallel across ALL relevant sources using separate `source_type` calls (`'slack'`, `'email'`, `'doc'`) "
    "and `search_logs`/`query_logs_sql`:\n"
    "- Search by concrete resource/asset/bucket/project/employee identifiers (not just `INC-...` IDs), because pre-incident "
    "warnings, overrides, and approvals happen before an incident is logged.\n"
    "- Never restrict `start_utc` to `incidents.detected_at` when searching for prior alarms, overrides, or approvals; "
    "search from the earliest related log/ACL change or leave `start_utc` open.\n"
    "- Query SQLite for any `project_id`, `creator_id`, or `emp_id` discovered in Slack/Emails/Logs (e.g., `projects`, `employees`), "
    "and compute exact elapsed times (e.g., from an override or trigger event to exfiltration) with `calculate`.\n\n"
    "SQLITE SCHEMA (mwi_enterprise.db):\n{sqlite_ddl}\n\n"
    "STRUCTURED LOGS SCHEMA (query_logs_sql):\n{logs_ddl}\n\n"
    "LOG FILES (logs/):\n"
    "- auth_access.log, moderation_audit.log, rtmp_ingest.log (use search_logs)\n"
    "- cloud_acl_audit.json, gifting_events.csv, payment_gateway.csv (prefer query_logs_sql or search_logs)\n\n"
    "STRICT CITATION RULES:\n"
    "Back EVERY factual claim with its exact source tag immediately after the claim:\n"
    "- Documents: [DOC: <filename>#p<page>] (or [DOC: <filename>] if unpaged), plus exact section/clause numbers (e.g., §6.1) in the text when present\n"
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


@lru_cache(maxsize=4)
def _cached_llm(resolved_model: str, api_key: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=api_key,
        temperature=0,
        timeout=30,
        max_retries=2,
    )


def _build_llm(model: str | None) -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env before generating answers.")
    resolved_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    return _cached_llm(resolved_model, api_key)


def _run_tool_loop(messages: list, tools: list, model: str | None) -> Iterator[str]:
    base_llm = _build_llm(model)
    llm = base_llm.bind_tools(tools)
    tool_map = {t.name: t for t in tools}

    def run_call(call: dict) -> ToolMessage:
        tool_fn = tool_map.get(call["name"])
        result = tool_fn.invoke(call["args"]) if tool_fn else f"Unknown tool: {call['name']}"
        return ToolMessage(content=str(result), tool_call_id=call["id"])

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
        if len(full.tool_calls) == 1:
            messages.append(run_call(full.tool_calls[0]))
        else:
            messages.extend(_TOOL_EXECUTOR.map(run_call, full.tool_calls))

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
    logs_dir = base / "logs"
    logs_db = Path(logs_db_path)
    if logs_dir.is_dir():
        build_logs_sqlite(logs_dir, logs_db)
    logs_ddl = get_sqlite_ddl(logs_db, exclude_prefixes=("log_lines",)) or "(no structured log tables)"
    tools = build_dataset_tools(store, base, logs_db_path=logs_db, thread_id=thread_id)
    messages = INVESTIGATOR_PROMPT.format_messages(sqlite_ddl=ddl, logs_ddl=logs_ddl, question=query)
    yield from _run_tool_loop(messages, tools, model)


def generate_answer(
    query: str,
    docs: list[Document],
    model: str | None = None,
) -> str:
    """Generate an answer from retrieved documents."""
    return "".join(stream_answer(query, docs, model=model))
