"""Embedder tests — focus on HashingEmbedder since it's our default."""
from __future__ import annotations

import numpy as np
import pytest

from memory_agent.embeddings.hashing import HashingEmbedder


def test_embed_shape():
    e = HashingEmbedder(dim=64)
    out = e.embed(["hello world", "foo bar baz"])
    assert out.shape == (2, 64)
    assert out.dtype == np.float32


def test_empty_list():
    e = HashingEmbedder(dim=64)
    out = e.embed([])
    assert out.shape == (0, 64)


def test_similar_texts_have_higher_similarity():
    e = HashingEmbedder(dim=256)
    a, b, c = e.embed([
        "retrieval augmented generation uses vector search",
        "vector search and retrieval augmented generation",
        "the cat sat on the mat eating fish",
    ])
    sim_ab = float(np.dot(a, b))
    sim_ac = float(np.dot(a, c))
    assert sim_ab > sim_ac


def test_deterministic():
    e = HashingEmbedder(dim=128)
    a = e.embed(["some text about RAG"])
    b = e.embed(["some text about RAG"])
    np.testing.assert_array_equal(a, b)


def test_rejects_tiny_dim():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=8)
