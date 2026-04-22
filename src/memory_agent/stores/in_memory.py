"""In-memory vector store using pure NumPy.

Cosine similarity via dot product on L2-normalized vectors. Fast enough for
thousands of docs. Persists to a single .npz + JSON pair for reproducibility.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from memory_agent.stores.base import Document, VectorStore


class InMemoryStore(VectorStore):
    name = "in_memory"

    def __init__(self, persist_path: str | Path | None = None) -> None:
        self._docs: list[Document] = []
        self._vectors: np.ndarray | None = None
        self.persist_path = Path(persist_path) if persist_path else None
        if self.persist_path and self.persist_path.exists():
            self._load()

    def add(self, docs: list[Document], vectors: np.ndarray) -> None:
        if not docs:
            return
        if vectors.ndim != 2:
            raise ValueError("vectors must be 2D (N, D)")
        if vectors.shape[0] != len(docs):
            raise ValueError("vectors and docs length mismatch")

        # L2-normalize to make cosine = dot product
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = (vectors / norms).astype(np.float32)

        if self._vectors is None:
            self._vectors = normed
        else:
            if self._vectors.shape[1] != normed.shape[1]:
                raise ValueError(
                    f"embedding dim mismatch: store has {self._vectors.shape[1]}, "
                    f"got {normed.shape[1]}"
                )
            self._vectors = np.vstack([self._vectors, normed])
        self._docs.extend(docs)

    def query(self, vector: np.ndarray, top_k: int = 4) -> list[Document]:
        if self._vectors is None or len(self._docs) == 0:
            return []
        if vector.ndim == 2:
            vector = vector[0]
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            return []
        query_vec = (vector / norm).astype(np.float32)

        scores = self._vectors @ query_vec  # cosine similarity
        k = min(top_k, len(self._docs))
        # argpartition for top-k then sort just those
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        results: list[Document] = []
        for i in idx:
            d = self._docs[int(i)]
            results.append(
                Document(
                    id=d.id,
                    text=d.text,
                    metadata=dict(d.metadata),
                    score=float(scores[int(i)]),
                )
            )
        return results

    def count(self) -> int:
        return len(self._docs)

    def reset(self) -> None:
        self._docs = []
        self._vectors = None
        if self.persist_path and self.persist_path.exists():
            self.persist_path.unlink()
            meta = self.persist_path.with_suffix(".json")
            if meta.exists():
                meta.unlink()

    def persist(self) -> None:
        if not self.persist_path:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        if self._vectors is not None:
            np.savez_compressed(self.persist_path, vectors=self._vectors)
        meta_path = self.persist_path.with_suffix(".json")
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump([asdict(d) for d in self._docs], f, ensure_ascii=False, indent=2)

    def _load(self) -> None:
        assert self.persist_path is not None
        npz_path = self.persist_path
        if not npz_path.exists():
            return
        meta_path = npz_path.with_suffix(".json")
        if not meta_path.exists():
            return
        data = np.load(npz_path)
        self._vectors = data["vectors"].astype(np.float32)
        with meta_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        self._docs = [
            Document(
                id=d["id"],
                text=d["text"],
                metadata=d.get("metadata", {}),
                score=d.get("score", 0.0),
            )
            for d in raw
        ]
