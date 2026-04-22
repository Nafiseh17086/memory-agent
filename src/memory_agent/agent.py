"""MemoryAgent — the orchestrator.

Ties together: knowledge base (vector store + embedder), conversation memory,
long-term memory, and the LLM. On `ask()`, it retrieves relevant context from
all three memory layers, assembles a prompt, and generates an answer (via
LLM or extractive fallback).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from memory_agent.config import Config
from memory_agent.embeddings.base import Embedder
from memory_agent.embeddings.hashing import HashingEmbedder
from memory_agent.ingest import ingest_folder
from memory_agent.llm import extractive_answer, generate, llm_available
from memory_agent.memory.conversation import ConversationMemory
from memory_agent.memory.long_term import Fact, LongTermMemory
from memory_agent.stores.base import Document, VectorStore
from memory_agent.stores.in_memory import InMemoryStore

log = logging.getLogger(__name__)


@dataclass
class AgentResponse:
    question: str
    answer: str
    retrieved: list[Document] = field(default_factory=list)
    facts_used: list[Fact] = field(default_factory=list)
    used_llm: bool = False


def _build_embedder(cfg: Config) -> Embedder:
    if cfg.knowledge_base.embedder == "openai":
        try:
            from memory_agent.embeddings.openai_embedder import OpenAIEmbedder

            return OpenAIEmbedder(model=cfg.llm.embed_model)
        except Exception as e:  # noqa: BLE001
            log.warning("OpenAIEmbedder unavailable (%s) — falling back to HashingEmbedder", e)
    return HashingEmbedder(dim=cfg.knowledge_base.embed_dim)


def _build_store(cfg: Config, embed_dim: int) -> VectorStore:
    if cfg.knowledge_base.store == "chroma":
        try:
            from memory_agent.stores.chroma_store import ChromaStore

            return ChromaStore(persist_dir=cfg.knowledge_base.persist_dir)
        except Exception as e:  # noqa: BLE001
            log.warning("ChromaStore unavailable (%s) — falling back to InMemoryStore", e)

    # In-memory: persist to a deterministic file in the persist_dir
    persist_path = Path(cfg.knowledge_base.persist_dir) / "in_memory.npz"
    return InMemoryStore(persist_path=persist_path)


class MemoryAgent:
    """Top-level agent: retrieve → assemble → generate → remember."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.embedder = _build_embedder(config)
        self.store = _build_store(config, embed_dim=self.embedder.dim)
        self.conversation = ConversationMemory(window=config.memory.conversation_window)
        self.long_term = LongTermMemory(path=config.memory.long_term_path)

    # ---- ingestion ------------------------------------------------------

    def ingest_folder(self, folder: str | Path) -> int:
        return ingest_folder(
            folder,
            store=self.store,
            embedder=self.embedder,
            chunk_size=self.config.knowledge_base.chunk_size,
            chunk_overlap=self.config.knowledge_base.chunk_overlap,
        )

    def reset_knowledge_base(self) -> None:
        self.store.reset()

    # ---- retrieval ------------------------------------------------------

    def retrieve(self, question: str, top_k: int | None = None) -> list[Document]:
        k = top_k or self.config.knowledge_base.top_k
        if self.store.count() == 0:
            return []
        vec = self.embedder.embed([question])
        return self.store.query(vec[0], top_k=k)

    # ---- long-term memory helpers ---------------------------------------

    def remember_fact(self, key: str, value: str, source: str = "user") -> None:
        self.long_term.add(Fact(key=key, value=value, source=source))
        self.long_term.persist()

    def forget_fact(self, key: str) -> bool:
        removed = self.long_term.remove(key)
        if removed:
            self.long_term.persist()
        return removed

    # ---- main ask loop --------------------------------------------------

    def ask(self, question: str) -> AgentResponse:
        question = question.strip()
        if not question:
            return AgentResponse(question=question, answer="(empty question)")

        retrieved = self.retrieve(question)
        facts = self.long_term.retrieve(question, top_k=3)

        prompt = self._build_prompt(question, retrieved, facts)
        used_llm = False
        answer: str | None = None

        if llm_available(self.config.llm):
            answer = generate(
                prompt, system=self.config.agent.system_prompt, config=self.config.llm
            )
            used_llm = answer is not None

        if not answer:
            answer = extractive_answer(question, retrieved)

        # Update conversation memory
        self.conversation.add_user(question)
        self.conversation.add_assistant(answer)

        return AgentResponse(
            question=question,
            answer=answer,
            retrieved=retrieved,
            facts_used=facts,
            used_llm=used_llm,
        )

    # ---- prompt assembly ------------------------------------------------

    def _build_prompt(
        self, question: str, retrieved: list[Document], facts: list[Fact]
    ) -> str:
        parts: list[str] = []

        if retrieved:
            parts.append("KNOWLEDGE BASE CONTEXT:")
            for i, doc in enumerate(retrieved, 1):
                src = doc.metadata.get("filename") or doc.metadata.get("source") or "unknown"
                parts.append(f"[{i}] (source: {src}, score: {doc.score:.2f})")
                parts.append(doc.text.strip())
                parts.append("")

        if facts:
            parts.append("LONG-TERM FACTS:")
            for f in facts:
                parts.append(f"- {f.key}: {f.value}")
            parts.append("")

        if len(self.conversation) > 0:
            parts.append("RECENT CONVERSATION:")
            parts.append(self.conversation.as_text())
            parts.append("")

        parts.append(f"QUESTION: {question}")
        parts.append("")
        parts.append(
            "Answer using the context above. If the answer isn't supported by the "
            "context, say so clearly rather than making something up."
        )
        return "\n".join(parts)
