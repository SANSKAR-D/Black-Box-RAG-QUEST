import ast
import csv
import fnmatch
import json
import operator
import re
import sqlite3
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.tools import tool
from rag.retriever import retrieve

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_UTC_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\b")
_LITERAL_ALT_RE = re.compile(r"^[A-Za-z0-9_.:/@-]{3,}(?:\|[A-Za-z0-9_.:/@-]{3,})*$")


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


@tool
def calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression using +, -, *, /, and parentheses."""
    try:
        value = _eval_node(ast.parse(expression.strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return f"Error: {exc}"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def get_sqlite_ddl(db_path: Path, exclude_prefixes: tuple[str, ...] = ()) -> str:
    """Return compact CREATE TABLE DDL statements for tables in a SQLite database."""
    if not db_path.is_file():
        return ""
    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
        return ";\n".join(
            sql
            for name, sql in rows
            if not any(name.startswith(p) for p in exclude_prefixes)
        )
    finally:
        con.close()


def _run_readonly_sql(db_path: Path, sql: str, max_rows: int = 50) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    upper = cleaned.lstrip("(").upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        return "Error: Only read-only SELECT or WITH queries are allowed."
    if ";" in cleaned:
        return "Error: Multiple SQL statements are not allowed."

    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        con.execute("PRAGMA query_only = ON")
        cur = con.execute(cleaned)
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(max_rows + 1)
    except sqlite3.Error as exc:
        return f"SQL Error: {exc}"
    finally:
        con.close()

    if not rows:
        return "(0 rows)"
    truncated = len(rows) > max_rows
    display = rows[:max_rows]
    lines = [" | ".join(cols), " | ".join("---" for _ in cols)]
    lines.extend(" | ".join("" if v is None else str(v) for v in row) for row in display)
    if truncated:
        lines.append(f"... (truncated at {max_rows} rows; narrow your WHERE/LIMIT)")
    return "\n".join(lines)


def _has_table(db_path: Path, table_name: str) -> bool:
    if not db_path.is_file():
        return False
    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        return row is not None
    finally:
        con.close()


def _fts_trigram_query(regex: str) -> str | None:
    """Return an FTS5 trigram MATCH expression when each branch is a literal (ignoring outer .*)."""
    if not regex:
        return None
    stripped_parts = [re.sub(r"^(?:\.\*)+|(?:\.\*)+$", "", part) for part in regex.split("|")]
    if not all(_LITERAL_ALT_RE.fullmatch(p) for p in stripped_parts):
        return None
    return " OR ".join('"' + p.replace('"', '""') + '"' for p in stripped_parts)


def build_logs_sqlite(logs_dir: Path, out_db: Path, force: bool = False) -> Path:
    """Index structured CSV/NDJSON logs and all log lines (with trigram FTS5) into SQLite."""
    if out_db.exists() and not force and _has_table(out_db, "log_lines_fts"):
        return out_db
    out_db.parent.mkdir(parents=True, exist_ok=True)
    if out_db.exists():
        out_db.unlink()

    con = sqlite3.connect(str(out_db))
    try:
        con.execute("PRAGMA temp_store = MEMORY")
        con.execute("PRAGMA synchronous = NORMAL")
        for csv_name in ("gifting_events.csv", "payment_gateway.csv"):
            csv_path = logs_dir / csv_name
            if not csv_path.is_file():
                continue
            table = csv_path.stem
            with csv_path.open(encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if not header:
                    continue
                col_defs = ", ".join(
                    f'"{c}" REAL' if c == "amount_inr" else f'"{c}" TEXT' for c in header
                )
                con.execute(f'CREATE TABLE "{table}" (line_number INTEGER PRIMARY KEY, {col_defs})')
                placeholders = ", ".join("?" for _ in range(len(header) + 1))
                batch = []
                for line_no, row in enumerate(reader, start=2):
                    vals = [
                        float(v) if (c == "amount_inr" and v) else (None if c == "amount_inr" else v)
                        for c, v in zip(header, row)
                    ]
                    batch.append((line_no, *vals))
                    if len(batch) >= 2000:
                        con.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', batch)
                        batch.clear()
                if batch:
                    con.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', batch)
                if "timestamp_utc" in header:
                    con.execute(f'CREATE INDEX "idx_{table}_ts" ON "{table}" (timestamp_utc)')

        acl_path = logs_dir / "cloud_acl_audit.json"
        if acl_path.is_file():
            acl_cols = ["timestamp_utc", "actor_ip", "resource", "action", "status", "details"]
            col_defs = ", ".join(f'"{c}" TEXT' for c in acl_cols)
            con.execute(f'CREATE TABLE "cloud_acl_audit" (line_number INTEGER PRIMARY KEY, {col_defs})')
            placeholders = ", ".join("?" for _ in range(len(acl_cols) + 1))
            batch = []
            with acl_path.open(encoding="utf-8", errors="replace") as f:
                for line_no, raw in enumerate(f, start=1):
                    raw = raw.strip()
                    if not raw:
                        continue
                    obj = json.loads(raw)
                    batch.append((line_no, *(str(obj.get(c, "")) for c in acl_cols)))
                    if len(batch) >= 2000:
                        con.executemany(f'INSERT INTO "cloud_acl_audit" VALUES ({placeholders})', batch)
                        batch.clear()
            if batch:
                con.executemany(f'INSERT INTO "cloud_acl_audit" VALUES ({placeholders})', batch)
            con.execute('CREATE INDEX "idx_cloud_acl_audit_ts" ON "cloud_acl_audit" (timestamp_utc)')

        con.execute(
            'CREATE TABLE "log_lines" ('
            "id INTEGER PRIMARY KEY, "
            "filename TEXT NOT NULL, "
            "line_number INTEGER NOT NULL, "
            "timestamp_utc TEXT NOT NULL, "
            "line TEXT NOT NULL)"
        )
        line_batch = []
        for p in sorted(logs_dir.iterdir()):
            if not p.is_file():
                continue
            with p.open(encoding="utf-8", errors="replace") as f:
                for line_no, raw in enumerate(f, start=1):
                    line = raw.rstrip("\r\n")
                    m = _UTC_RE.search(line)
                    ts = m.group(1) if m else ""
                    line_batch.append((p.name, line_no, ts, line))
                    if len(line_batch) >= 4000:
                        con.executemany(
                            "INSERT INTO log_lines (filename, line_number, timestamp_utc, line) VALUES (?, ?, ?, ?)",
                            line_batch,
                        )
                        line_batch.clear()
        if line_batch:
            con.executemany(
                "INSERT INTO log_lines (filename, line_number, timestamp_utc, line) VALUES (?, ?, ?, ?)",
                line_batch,
            )
        con.execute('CREATE INDEX "idx_log_lines_file_id" ON "log_lines" (filename, id)')
        con.execute('CREATE INDEX "idx_log_lines_file_ts" ON "log_lines" (filename, timestamp_utc)')
        con.execute(
            "CREATE VIRTUAL TABLE log_lines_fts USING fts5(line, content='log_lines', content_rowid='id', tokenize='trigram')"
        )
        con.execute("INSERT INTO log_lines_fts(log_lines_fts) VALUES('rebuild')")
        con.commit()
    finally:
        con.close()
    return out_db


def build_dataset_tools(
    store: Chroma,
    dataset_dir: str | Path,
    logs_db_path: str | Path = "logs_index.db",
    thread_id: str | None = None,
) -> list:
    """Create bound investigation tools for a dataset workspace."""
    base = Path(dataset_dir)
    db_path = base / "database" / "mwi_enterprise.db"
    logs_dir = base / "logs"
    logs_db = Path(logs_db_path)

    @tool
    def hybrid_search(
        query: str,
        source_type: str = "",
        start_utc: str = "",
        end_utc: str = "",
    ) -> str:
        """Search documents, emails, and Slack threads.
        Optional source_type: 'doc', 'email', or 'slack' (empty searches all).
        Optional start_utc / end_utc: ISO-8601 UTC bounds e.g. '2026-10-01T00:00:00Z'."""
        docs = retrieve(
            store,
            query,
            k=12,
            retrieval_k=25,
            thread_id=thread_id,
            source_type=source_type or None,
            start_utc=start_utc or None,
            end_utc=end_utc or None,
        )
        if not docs:
            return "No matching chunks found."
        return "\n\n---\n\n".join(d.page_content for d in docs)

    @tool
    def query_sqlite(sql: str) -> str:
        """Run a read-only SELECT query against mwi_enterprise.db. Always include primary key columns."""
        if not db_path.is_file():
            return f"Database not found at {db_path}"
        return _run_readonly_sql(db_path, sql)

    @tool
    def search_logs(
        file_pattern: str = "*",
        regex: str = "",
        start_utc: str = "",
        end_utc: str = "",
        max_matches: int = 30,
    ) -> str:
        """Search files in logs/ returning matching lines prefixed with [LOG: <filename>:<line_number>].
        file_pattern supports globs or filename substrings (e.g. '*.log', 'cloud_acl', 'auth_access.log')."""
        if not logs_dir.is_dir():
            return f"Logs directory not found at {logs_dir}"
        if regex in {".*", "^.*$", "^.*"}:
            regex = ""
        try:
            compiled = re.compile(regex, re.IGNORECASE) if regex else None
        except re.error as exc:
            return f"Invalid regex: {exc}"

        pat = file_pattern.strip() or "*"
        files = sorted(
            p
            for p in logs_dir.iterdir()
            if p.is_file() and (fnmatch.fnmatch(p.name, pat) or pat.lower() in p.name.lower())
        )
        if not files:
            return f"No log files matched {file_pattern!r}."

        build_logs_sqlite(logs_dir, logs_db)
        names = [p.name for p in files]
        clauses = [f"l.filename IN ({','.join('?' for _ in names)})"]
        params: list[object] = list(names)
        if start_utc or end_utc:
            clauses.append("l.timestamp_utc != ''")
            if start_utc:
                clauses.append("l.timestamp_utc >= ?")
                params.append(start_utc)
            if end_utc:
                clauses.append("l.timestamp_utc <= ?")
                params.append(end_utc)

        # Let the B-tree timestamp index narrow UTC-bounded queries; use trigram FTS5 for unbounded text scans.
        fts_query = _fts_trigram_query(regex) if (compiled and not (start_utc or end_utc)) else None
        join_sql = "JOIN log_lines_fts ON log_lines_fts.rowid = l.id " if fts_query else ""
        if fts_query:
            clauses.append("log_lines_fts MATCH ?")
            params.append(fts_query)
        where_sql = " AND ".join(clauses)
        order_sql = "ORDER BY l.id" if (len(names) > 1 or fts_query or start_utc or end_utc) else ""

        con = sqlite3.connect(f"file:{logs_db.resolve()}?mode=ro", uri=True)
        try:
            if not compiled:
                total = con.execute(
                    f"SELECT COUNT(*) FROM log_lines l WHERE {where_sql}", params
                ).fetchone()[0]
                rows = con.execute(
                    f"SELECT l.filename, l.line_number, l.line FROM log_lines l "
                    f"WHERE {where_sql} ORDER BY l.id LIMIT ?",
                    (*params, max_matches),
                ).fetchall()
                matches = [f"[LOG: {fn}:{ln}] {line}" for fn, ln, line in rows]
            else:
                matches = []
                total = 0
                cur = con.execute(
                    f"SELECT l.filename, l.line_number, l.line FROM log_lines l {join_sql}"
                    f"WHERE {where_sql} {order_sql}",
                    params,
                )
                for fn, ln, line in cur:
                    if compiled.search(line):
                        total += 1
                        if len(matches) < max_matches:
                            matches.append(f"[LOG: {fn}:{ln}] {line}")
        finally:
            con.close()

        if not matches:
            return "No matching log lines found."
        if total > max_matches:
            matches.append(f"... ({total} total matches; showing first {max_matches})")
        return "\n".join(matches)

    @tool
    def query_logs_sql(sql: str) -> str:
        """Run a read-only SELECT query over structured log tables (gifting_events, payment_gateway, cloud_acl_audit).
        Every table has a `line_number` column for [LOG: <filename>:<line_number>] citations."""
        if not logs_dir.is_dir():
            return f"Logs directory not found at {logs_dir}"
        build_logs_sqlite(logs_dir, logs_db)
        return _run_readonly_sql(logs_db, sql)

    return [hybrid_search, query_sqlite, search_logs, query_logs_sql, calculate]
