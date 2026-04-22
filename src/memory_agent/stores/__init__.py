"""Vector stores: in-memory NumPy + optional Chroma."""
from memory_agent.stores.base import Document, VectorStore
from memory_agent.stores.in_memory import InMemoryStore

__all__ = ["Document", "VectorStore", "InMemoryStore"]
