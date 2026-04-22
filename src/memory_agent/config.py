"""Configuration models and YAML loader."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class KnowledgeBaseConfig(BaseModel):
    store: Literal["in_memory", "chroma"] = "in_memory"
    persist_dir: str = "./data/chroma"
    embedder: Literal["hashing", "openai"] = "hashing"
    chunk_size: int = Field(500, ge=50, le=5000)
    chunk_overlap: int = Field(50, ge=0, le=500)
    top_k: int = Field(4, ge=1, le=50)
    embed_dim: int = Field(384, ge=64, le=4096)


class MemoryConfig(BaseModel):
    conversation_window: int = Field(8, ge=1, le=100)
    long_term_path: str = "./data/long_term.json"
    extract_facts: bool = False


class LLMConfig(BaseModel):
    provider: Literal["openai", "anthropic", "fallback"] = "fallback"
    model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(512, ge=64, le=8192)


class AgentConfig(BaseModel):
    system_prompt: str = (
        "You are a helpful research assistant with access to a knowledge base, "
        "recent conversation, and long-term facts. Answer based on the provided "
        "context. If the context doesn't contain the answer, say so explicitly "
        "rather than inventing one."
    )


class Config(BaseModel):
    knowledge_base: KnowledgeBaseConfig = Field(default_factory=KnowledgeBaseConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)


def load_config(path: str | Path) -> Config:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.model_validate(raw)
