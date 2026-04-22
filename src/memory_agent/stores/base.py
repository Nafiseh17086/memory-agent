"""Vector store abstraction + Document dataclass."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Document:
    """A chunk of text indexed in the vector store."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0  # populated by query results


class VectorStore(ABC):
    """Abstract vector store."""

    name: str = "store"

    @abstractmethod
    def add(self, docs: list[Document], vectors: np.ndarray) -> None:
        """Add docs with their already-embedded vectors. vectors shape: (N, D)."""

    @abstractmethod
    def query(self, vector: np.ndarray, top_k: int = 4) -> list[Document]:
        """Return top-k most similar documents. vector shape: (D,)."""

    @abstractmethod
    def count(self) -> int:
        """Number of documents indexed."""

    def persist(self) -> None:  # noqa: B027
        """Persist to disk if applicable. Default: no-op."""

    def reset(self) -> None:
        """Clear all documents. Override if needed."""
        raise NotImplementedError
