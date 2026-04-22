"""End-to-end agent tests using the offline hashing embedder."""
from __future__ import annotations

from memory_agent.agent import MemoryAgent


def test_agent_ingest_and_ask(tmp_config, sample_docs_dir):
    agent = MemoryAgent(tmp_config)
    n = agent.ingest_folder(sample_docs_dir)
    assert n > 0
    assert agent.store.count() == n

    resp = agent.ask("what is retrieval augmented generation?")
    assert resp.answer
    assert resp.retrieved  # at least one doc retrieved
    assert resp.used_llm is False


def test_agent_empty_knowledge_base(tmp_config):
    agent = MemoryAgent(tmp_config)
    resp = agent.ask("any question at all")
    assert resp.answer  # still returns a sensible fallback message
    assert resp.retrieved == []


def test_agent_conversation_memory_updates(tmp_config, sample_docs_dir):
    agent = MemoryAgent(tmp_config)
    agent.ingest_folder(sample_docs_dir)

    agent.ask("first question about RAG")
    agent.ask("second question about embeddings")
    assert len(agent.conversation) == 4  # 2 user + 2 assistant


def test_agent_remember_and_use_fact(tmp_config, sample_docs_dir):
    agent = MemoryAgent(tmp_config)
    agent.ingest_folder(sample_docs_dir)
    agent.remember_fact("user_name", "Nafiseh is working on agentic AI")

    resp = agent.ask("what is Nafiseh working on?")
    # The fact should be retrieved and included
    assert any(f.key == "user_name" for f in resp.facts_used)


def test_agent_reset_knowledge_base(tmp_config, sample_docs_dir):
    agent = MemoryAgent(tmp_config)
    agent.ingest_folder(sample_docs_dir)
    assert agent.store.count() > 0
    agent.reset_knowledge_base()
    assert agent.store.count() == 0
