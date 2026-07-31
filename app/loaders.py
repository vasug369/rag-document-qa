"""Turn files on disk into LangChain Documents with citation-friendly metadata.

Every Document carries ``source`` (path relative to the docs directory) and,
where the format has a natural notion of one, a ``page``. Those two fields are
what the answer's citations point back to, so they are set here and never
dropped downstream.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from langchain_core.documents import Document

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".docx"}


def file_fingerprint(path: Path) -> str:
    """Content hash used to skip unchanged files on re-ingest."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            # Scanned/image-only page: nothing to embed without OCR.
            continue
        docs.append(Document(page_content=text, metadata={"page": page_number}))
    return docs


def _load_docx(path: Path) -> list[Document]:
    import docx  # python-docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = "\n".join(parts).strip()
    return [Document(page_content=text, metadata={})] if text else []


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [Document(page_content=text, metadata={})] if text else []


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
    ".markdown": _load_text,
}


def load_file(path: Path, docs_dir: Path) -> list[Document]:
    """Load one file. Returns [] for unsupported types or unreadable content."""
    suffix = path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        log.warning("skipping unsupported file type: %s", path.name)
        return []

    try:
        docs = loader(path)
    except Exception as exc:  # a single corrupt file must not abort the run
        log.error("failed to read %s: %s", path.name, exc)
        return []

    try:
        source = str(path.relative_to(docs_dir))
    except ValueError:
        source = path.name

    for doc in docs:
        doc.metadata["source"] = source
        doc.metadata["title"] = path.stem

    if not docs:
        log.warning("no extractable text in %s (scanned PDF?)", path.name)
    return docs


def discover_files(docs_dir: Path) -> list[Path]:
    """All supported files under docs_dir, recursively, in stable order."""
    if not docs_dir.exists():
        return []
    return sorted(
        p
        for p in docs_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_SUFFIXES
        and not p.name.startswith(".")
    )
