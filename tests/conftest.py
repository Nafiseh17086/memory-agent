"""Shared pytest fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest

from memory_agent.config import (
    AgentConfig,
    Config,
    KnowledgeBaseConfig,
    LLMConfig,
    MemoryConfig,
)


@pytest.fixture
def tmp_config(tmp_path: Path) -> Config:
    """A config that writes all state into tmp_path so tests are isolated."""
    return Config(
        knowledge_base=KnowledgeBaseConfig(
            store="in_memory",
            persist_dir=str(tmp_path / "kb"),
            embedder="hashing",
            chunk_size=200,
            chunk_overlap=30,
            top_k=3,
            embed_dim=128,
        ),
        memory=MemoryConfig(
            conversation_window=4,
            long_term_path=str(tmp_path / "long_term.json"),
        ),
        llm=LLMConfig(provider="fallback", model="none"),
        agent=AgentConfig(),
    )


@pytest.fixture
def sample_docs_dir() -> Path:
    return Path(__file__).parent.parent / "data" / "sample_docs"


@pytest.fixture
def configs_dir() -> Path:
    return Path(__file__).parent.parent / "configs"
