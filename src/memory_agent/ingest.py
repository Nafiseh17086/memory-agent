"""Document ingestion: load → chunk → embed → store."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from memory_agent.chunker import chunk_text
from memory_agent.embeddings.base import Embedder
from memory_agent.stores.base import Document, VectorStore

log = logging.getLogger(__name__)

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst"}


def _doc_id(path: Path, chunk_index: int, text: str) -> str:
    h = hashlib.sha1(f"{path}:{chunk_index}:{text[:64]}".encode()).hexdigest()[:16]
    return f"{path.stem}:{chunk_index}:{h}"


def load_text_file(path: str | Path) -> str:
    p = Path(path)
    return p.read_text(encoding="utf-8", errors="replace")


def discover_files(folder: str | Path) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root}")
    if root.is_file():
        return [root] if root.suffix.lower() in TEXT_EXTS else []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_EXTS
    )


def ingest_files(
    paths: list[Path],
    *,
    store: VectorStore,
    embedder: Embedder,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> int:
    """Chunk → embed → add. Returns total chunks indexed."""
    all_docs: list[Document] = []
    for p in paths:
        text = load_text_file(p)
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
        for i, chunk in enumerate(chunks):
            all_docs.append(
                Document(
                    id=_doc_id(p, i, chunk),
                    text=chunk,
                    metadata={
                        "source": str(p),
                        "filename": p.name,
                        "chunk_index": i,
                    },
                )
            )

    if not all_docs:
        return 0

    log.info("Embedding %d chunks from %d file(s)…", len(all_docs), len(paths))
    vectors = embedder.embed([d.text for d in all_docs])
    store.add(all_docs, vectors)
    store.persist()
    return len(all_docs)


def ingest_folder(
    folder: str | Path,
    *,
    store: VectorStore,
    embedder: Embedder,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> int:
    paths = discover_files(folder)
    if not paths:
        log.warning("No text files found in %s", folder)
        return 0
    return ingest_files(
        paths,
        store=store,
        embedder=embedder,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
