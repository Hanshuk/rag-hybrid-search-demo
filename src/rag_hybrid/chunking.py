import hashlib
import re
from pathlib import Path

from .models import Chunk, Document
from .tokenize import sentences


def _doc_id(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")


def load_documents(directory) -> list:
    """Ingest .md/.txt files. A real system would add PDF/HTML parsers here."""
    root = Path(directory)
    docs = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = path.stem.replace("-", " ").title()
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        body = re.sub(r"^# .*$", "", text, count=1, flags=re.M).strip()
        docs.append(Document(_doc_id(path), title, body, str(path)))
    return docs


def chunk_document(doc: Document, max_words: int = 70) -> list:
    """Sentence-aware chunking with one sentence of overlap."""
    units = sentences(doc.text) or [doc.text]
    groups, current, count = [], [], 0
    for unit in units:
        words = len(unit.split())
        if current and count + words > max_words:
            groups.append(current)
            current = [current[-1]]  # overlap keeps context across the seam
            count = len(current[0].split())
        current.append(unit)
        count += words
    if current:
        groups.append(current)

    chunks = []
    for i, group in enumerate(groups):
        text = " ".join(group)
        digest = hashlib.sha256(f"{doc.doc_id}:{i}:{text}".encode()).hexdigest()[:10]
        chunks.append(Chunk(f"{doc.doc_id}-{i}-{digest}", doc.doc_id, doc.title,
                            text, doc.source, i))
    return chunks


def chunk_documents(docs, max_words: int = 70) -> list:
    out = []
    for doc in docs:
        out.extend(chunk_document(doc, max_words=max_words))
    return out
