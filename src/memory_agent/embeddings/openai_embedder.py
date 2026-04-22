"""OpenAI embeddings backend.

Lazy-imports `openai`. If the SDK isn't installed or no API key is set,
construction raises a RuntimeError with a clear message so the agent can
fall back to HashingEmbedder.
"""
from __future__ import annotations

import os

import numpy as np

from memory_agent.embeddings.base import Embedder


class OpenAIEmbedder(Embedder):
    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY not set")
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise RuntimeError("openai package not installed") from e

        self._client = OpenAI()
        self.model = model
        # text-embedding-3-small is 1536-dim by default
        self.dim = 1536 if "small" in model else 3072

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Batch in groups of 100 to be nice to the API
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 100):
            batch = texts[i : i + 100]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            vectors.extend([d.embedding for d in resp.data])
        arr = np.asarray(vectors, dtype=np.float32)
        # Normalize so cosine == dot product
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms
