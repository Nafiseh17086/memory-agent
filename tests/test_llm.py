"""Tests for the extractive fallback answerer and llm_available()."""
from __future__ import annotations

from memory_agent.config import LLMConfig
from memory_agent.llm import extractive_answer, llm_available
from memory_agent.stores.base import Document


def test_llm_available_fallback_false():
    cfg = LLMConfig(provider="fallback")
    assert llm_available(cfg) is False


def test_extractive_answer_no_docs():
    answer = extractive_answer("anything", [])
    assert "don't have information" in answer.lower()


def test_extractive_picks_matching_sentence():
    docs = [
        Document(
            id="d1",
            text=(
                "The weather is sunny today. "
                "RAG means retrieval augmented generation. "
                "Cats are furry animals."
            ),
        )
    ]
    ans = extractive_answer("what is RAG?", docs, max_sentences=1)
    assert "retrieval augmented generation" in ans.lower()
