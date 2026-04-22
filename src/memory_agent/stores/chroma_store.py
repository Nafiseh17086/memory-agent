"""Optional Chroma vector store adapter.

Lazy-imports `chromadb`. Only used when config selects `store: chroma`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from memory_agent.stores.base import Document, VectorStore


class ChromaStore(VectorStore):
    name = "chroma"

    def __init__(
        self, persist_dir: str | Path = "./data/chroma", collection: str = "memory_agent"
    ) -> None:
        try:
            import chromadb  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "chromadb is not installed. Install with `pip install chromadb` "
                "or use `store: in_memory` in your config."
            ) from e

        persist_dir = str(persist_dir)
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(name=collection)

    def add(self, docs: list[Document], vectors: np.ndarray) -> None:
        if not docs:
            return
        self._collection.add(
            ids=[d.id for d in docs],
            embeddings=vectors.tolist(),
            documents=[d.text for d in docs],
            metadatas=[d.metadata or {"_": ""} for d in docs],
        )

    def query(self, vector: np.ndarray, top_k: int = 4) -> list[Document]:
        if vector.ndim == 2:
            vector = vector[0]
        res = self._collection.query(
            query_embeddings=[vector.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        texts = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[Document] = []
        for i, doc_id in enumerate(ids):
            # Chroma returns distance; convert to similarity (1 - dist) for cosine
            score = 1.0 - float(dists[i]) if dists else 0.0
            out.append(
                Document(
                    id=str(doc_id),
                    text=str(texts[i]) if i < len(texts) else "",
                    metadata=dict(metas[i]) if i < len(metas) and metas[i] else {},
                    score=score,
                )
            )
        return out

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        name = self._collection.name
        self._client.delete_collection(name=name)
        self._collection = self._client.get_or_create_collection(name=name)

    def persist(self) -> None:
        # Chroma's PersistentClient auto-persists; nothing to do.
        pass
