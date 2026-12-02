import base64
import json
import mimetypes
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from pypdf import PdfReader

TEXT_EXTS = {".txt", ".md"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
SKIP_DIRS = {"database", "logs", ".git", "__pycache__"}
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _describe_image(
    data: bytes,
    mime: str,
    label: str,
    metadata: dict,
    llm: ChatOllama,
) -> Document:
    """Convert charts/diagrams or describe an image using vision LLM."""
    b64 = base64.b64encode(data).decode()
    msg = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Start with the exact figure title/caption if visible (e.g., 'Figure 1: ...'). "
                    "Convert any chart, graph, or diagram in this image into a complete Markdown table with explicit "
                    "column headers or a bullet list. Include ALL labels, axes, timestamps, months, and exact numeric "
                    "values—do not summarize, skip, or truncate any data points. If there is no chart or diagram, "
                    "concisely describe the visual content."
                ),
            },
            {"type": "image_url", "image_url": f"data:{mime};base64,{b64}"},
        ]
    )
    desc = llm.invoke([msg]).content.strip()
    return Document(page_content=f"[{label}]\n{desc}", metadata=metadata)


def _load_pdf(pdf_path: Path, get_llm) -> list[Document]:
    """Load text pages (with 1-based page citations) and any embedded images from a PDF."""
    docs: list[Document] = []
    for doc in PyPDFLoader(str(pdf_path)).load():
        page_num = int(doc.metadata.get("page", 0)) + 1
        citation_id = f"[DOC: {pdf_path.name}#p{page_num}]"
        doc.metadata.update({"source_type": "doc", "citation_id": citation_id, "page_num": page_num})
        doc.page_content = f"{citation_id}\n{doc.page_content}"
        docs.append(doc)

    reader = PdfReader(str(pdf_path))
    for page_idx, page in enumerate(reader.pages):
        for img in page.images:
            mime = mimetypes.guess_type(img.name)[0] or "image/png"
            citation_id = f"[DOC: {pdf_path.name}#p{page_idx + 1}]"
            docs.append(
                _describe_image(
                    data=img.data,
                    mime=mime,
                    label=f"{citation_id} Image: {img.name}",
                    metadata={
                        "source": str(pdf_path),
                        "page": page_idx,
                        "page_num": page_idx + 1,
                        "type": "image",
                        "source_type": "doc",
                        "citation_id": citation_id,
                    },
                    llm=get_llm(),
                )
            )
    return docs


def _load_docx(docx_path: Path) -> list[Document]:
    """Extract paragraphs and Markdown-formatted tables from a .docx file using stdlib."""
    with zipfile.ZipFile(docx_path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    body = root.find(f"{_W_NS}body")
    if body is None:
        return []

    blocks: list[str] = []
    for child in body:
        if child.tag == f"{_W_NS}p":
            text = "".join(t.text for t in child.iter(f"{_W_NS}t") if t.text).strip()
            if text:
                blocks.append(text)
        elif child.tag == f"{_W_NS}tbl":
            rows: list[list[str]] = []
            for tr in child.findall(f"{_W_NS}tr"):
                cells = [
                    " ".join("".join(t.text for t in tc.iter(f"{_W_NS}t") if t.text).split())
                    for tc in tr.findall(f"{_W_NS}tc")
                ]
                if any(cells):
                    rows.append(cells)
            if rows:
                md = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join("---" for _ in rows[0]) + " |"]
                md.extend("| " + " | ".join(r) + " |" for r in rows[1:])
                blocks.append("\n".join(md))

    citation_id = f"[DOC: {docx_path.name}]"
    content = f"{citation_id}\n" + "\n\n".join(blocks)
    return [
        Document(
            page_content=content,
            metadata={"source": str(docx_path), "source_type": "doc", "citation_id": citation_id},
        )
    ]


def _load_emails(emails_path: Path) -> list[Document]:
    """Load emails.json as atomic email documents plus linked attachment documents."""
    emails = json.loads(emails_path.read_text(encoding="utf-8"))
    att_dir = emails_path.parent / "attachments"
    docs: list[Document] = []
    for em in emails:
        eid = em["email_id"]
        citation_id = f"[EMAIL: {eid}]"
        ts = em.get("timestamp_utc", "")
        atts = em.get("attachments") or []
        header = (
            f"{citation_id} | Thread: {em.get('thread_id', '')} | UTC: {ts}\n"
            f"From: {em.get('sender', '')}\n"
            f"To: {', '.join(em.get('recipients', []))}\n"
            f"CC: {', '.join(em.get('cc', []))}\n"
            f"Subject: {em.get('subject', '')}\n"
            f"Attachments: {', '.join(atts) if atts else 'None'}"
        )
        docs.append(
            Document(
                page_content=f"{header}\n\n{em.get('body', '').strip()}",
                metadata={
                    "source": str(emails_path),
                    "source_type": "email",
                    "citation_id": citation_id,
                    "email_id": eid,
                    "thread_id": em.get("thread_id", ""),
                    "timestamp_utc": ts,
                },
            )
        )
        for att_name in atts:
            att_path = att_dir / att_name
            if att_path.is_file():
                att_cit = f"[DOC: {att_name}]"
                att_text = att_path.read_text(encoding="utf-8", errors="replace").strip()
                docs.append(
                    Document(
                        page_content=f"{att_cit} (Attachment to {citation_id}, UTC: {ts})\n{att_text}",
                        metadata={
                            "source": str(att_path),
                            "source_type": "doc",
                            "citation_id": att_cit,
                            "email_id": eid,
                            "timestamp_utc": ts,
                        },
                    )
                )
    return docs


def _load_slack(slack_dir: Path) -> list[Document]:
    """Load Slack messages pre-joined with user names/roles/departments, grouped by thread window."""
    users = {
        u["user_id"]: f"{u['name']} ({u['emp_id']}, {u['role']}, {u['department']})"
        for u in json.loads((slack_dir / "users.json").read_text(encoding="utf-8"))
    }
    messages = json.loads((slack_dir / "messages.json").read_text(encoding="utf-8"))

    threads: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for msg in messages:
        threads[(msg["channel_id"], msg.get("thread_ts") or msg["message_id"])].append(msg)

    docs: list[Document] = []
    window, step = 8, 6
    for (_, thread_ts), thread_msgs in sorted(threads.items(), key=lambda kv: kv[1][0]["timestamp_utc"]):
        thread_msgs.sort(key=lambda m: m["timestamp_utc"])
        channel_name = thread_msgs[0].get("channel_name", "")
        for i in range(0, len(thread_msgs), step):
            chunk_msgs = thread_msgs[i : i + window]
            lines = [f"Slack {channel_name} | Thread: {thread_ts}"]
            for m in chunk_msgs:
                author = users.get(m["user_id"], f"{m['user_id']} ({m.get('emp_id', '')})")
                lines.append(f"[SLACK: {m['message_id']}] ({m['timestamp_utc']}) {author}: {m['text']}")
            docs.append(
                Document(
                    page_content="\n".join(lines),
                    metadata={
                        "source": str(slack_dir / "messages.json"),
                        "source_type": "slack",
                        "channel_name": channel_name,
                        "timestamp_utc": chunk_msgs[0]["timestamp_utc"],
                        "end_utc": chunk_msgs[-1]["timestamp_utc"],
                        "citation_id": f"[SLACK: {chunk_msgs[0]['message_id']}]",
                    },
                )
            )
            if i + window >= len(thread_msgs):
                break
    return docs


def load_documents(
    source: str | Path = "data",
    vision_model: str = "qwen3.5:4b",
) -> list[Document]:
    """Load .pdf, .docx, .md, .txt, images, emails.json, and slack/ from a file or directory."""
    path = Path(source)
    llm_holder: list[ChatOllama] = []

    def get_llm() -> ChatOllama:
        if not llm_holder:
            llm_holder.append(
                ChatOllama(
                    model=vision_model,
                    temperature=0,
                    reasoning=False,
                    client_kwargs={"trust_env": False},
                )
            )
        return llm_holder[0]

    docs: list[Document] = []
    if path.is_file():
        files = [path]
    else:
        if (path / "emails" / "emails.json").is_file():
            docs.extend(_load_emails(path / "emails" / "emails.json"))
        if (path / "slack" / "messages.json").is_file() and (path / "slack" / "users.json").is_file():
            docs.extend(_load_slack(path / "slack"))
        files = sorted(
            p
            for p in path.rglob("*")
            if p.is_file()
            and not any(part in SKIP_DIRS for part in p.relative_to(path).parts)
            and p.parent.name != "attachments"
            and p.parent.name not in {"emails", "slack"}
        )

    for file_path in files:
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            docs.extend(_load_pdf(file_path, get_llm))
        elif ext == ".docx":
            docs.extend(_load_docx(file_path))
        elif ext in TEXT_EXTS:
            citation_id = f"[DOC: {file_path.name}]"
            for doc in TextLoader(str(file_path), encoding="utf-8").load():
                doc.metadata.update({"source_type": "doc", "citation_id": citation_id})
                doc.page_content = f"{citation_id}\n{doc.page_content}"
                docs.append(doc)
        elif ext in IMAGE_EXTS:
            mime = mimetypes.guess_type(file_path.name)[0] or "image/png"
            docs.append(
                _describe_image(
                    data=file_path.read_bytes(),
                    mime=mime,
                    label=f"Image: {file_path.name}",
                    metadata={"source": str(file_path), "type": "image", "source_type": "doc"},
                    llm=get_llm(),
                )
            )
    return docs
