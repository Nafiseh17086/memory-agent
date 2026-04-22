"""InMemoryStore tests."""
from __future__ import annotations

import numpy as np
import pytest

from memory_agent.stores.base import Document
from memory_agent.stores.in_memory import InMemoryStore


def _mk_docs(n: int):
    return [
        Document(id=f"d{i}", text=f"text {i}", metadata={"i": i}) for i in range(n)
    ]


def test_empty_query_returns_empty():
    s = InMemoryStore()
    out = s.query(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=5)
    assert out == []
    assert s.count() == 0


def test_add_and_query():
    s = InMemoryStore()
    docs = _mk_docs(3)
    vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    s.add(docs, vectors)
    assert s.count() == 3

    results = s.query(np.array([1.0, 0.0], dtype=np.float32), top_k=2)
    assert len(results) == 2
    # The two most-aligned vectors are d0 (1,0) and d1 (0.9,0.1)
    assert {r.id for r in results} == {"d0", "d1"}
    # Scores are in descending order
    assert results[0].score >= results[1].score


def test_dimension_mismatch_raises():
    s = InMemoryStore()
    s.add(_mk_docs(1), np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        s.add(_mk_docs(1), np.array([[1.0, 0.0, 0.0]], dtype=np.float32))


def test_persist_and_reload(tmp_path):
    p = tmp_path / "store.npz"
    s1 = InMemoryStore(persist_path=p)
    s1.add(_mk_docs(2), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    s1.persist()

    s2 = InMemoryStore(persist_path=p)
    assert s2.count() == 2
    results = s2.query(np.array([1.0, 0.0], dtype=np.float32), top_k=1)
    assert results[0].id == "d0"


def test_reset_clears_everything(tmp_path):
    p = tmp_path / "store.npz"
    s = InMemoryStore(persist_path=p)
    s.add(_mk_docs(2), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    s.persist()
    assert p.exists()
    s.reset()
    assert s.count() == 0
    assert not p.exists()


def test_zero_vector_query_returns_empty():
    s = InMemoryStore()
    s.add(_mk_docs(1), np.array([[1.0, 0.0]], dtype=np.float32))
    out = s.query(np.array([0.0, 0.0], dtype=np.float32), top_k=1)
    assert out == []
