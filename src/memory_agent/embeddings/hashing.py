"""Deterministic offline embedder using hashed token features.

Based on the "hashing trick" used in MinHash and feature hashing. Produces
reasonable-quality embeddings for keyword-ish retrieval without any model
download or API key. Quality is much lower than real embeddings but the
interface is identical, so it's perfect for tests and offline demos.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import numpy as np

from memory_agent.embeddings.base import Embedder

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1]


def _hash_token(token: str, dim: int) -> tuple[int, int]:
    """Return (bucket_index, sign) from a stable SHA-1 hash."""
    h = hashlib.sha1(token.encode("utf-8")).digest()
    idx = int.from_bytes(h[:4], "big") % dim
    sign = 1 if (h[4] & 1) else -1
    return idx, sign


class HashingEmbedder(Embedder):
    name = "hashing"

    def __init__(self, dim: int = 384) -> None:
        if dim < 32:
            raise ValueError("dim must be >= 32")
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = _tokens(text)
            if not toks:
                continue
            counts = Counter(toks)
            # Include unigrams and bigrams for a bit more context
            for j, tok in enumerate(toks[:-1]):
                counts[f"{tok}_{toks[j + 1]}"] += 1
            for tok, c in counts.items():
                idx, sign = _hash_token(tok, self.dim)
                vecs[i, idx] += sign * c
            # L2 normalize so cosine similarity behaves predictably
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm
        return vecs
