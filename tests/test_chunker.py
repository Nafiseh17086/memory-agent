"""Chunker tests."""
from __future__ import annotations

import pytest

from memory_agent.chunker import chunk_text


def test_empty_returns_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_shorter_than_size_returns_single():
    assert chunk_text("hello world", chunk_size=500) == ["hello world"]


def test_chunks_with_overlap():
    text = " ".join(f"word{i}" for i in range(200))  # ~1200 chars
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    # Every chunk is at most chunk_size chars
    assert all(len(c) <= 300 for c in chunks)
    # Chunks should overlap a bit
    assert any(chunks[0][-30:] in chunks[1] for chunks_pair in [chunks])


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, overlap=100)


def test_invalid_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=0, overlap=0)
