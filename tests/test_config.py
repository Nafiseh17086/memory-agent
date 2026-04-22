"""Config loading tests."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from memory_agent.config import Config, load_config


def test_load_default_yaml(configs_dir):
    cfg = load_config(configs_dir / "default.yaml")
    assert isinstance(cfg, Config)
    assert cfg.knowledge_base.store == "in_memory"
    assert cfg.knowledge_base.embedder == "hashing"


def test_load_openai_yaml(configs_dir):
    cfg = load_config(configs_dir / "with_openai.yaml")
    assert cfg.llm.provider == "openai"
    assert cfg.knowledge_base.embedder == "openai"


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("/no/such.yaml")


def test_bad_store_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"knowledge_base": {"store": "bogus"}})


def test_defaults():
    cfg = Config()
    assert cfg.knowledge_base.chunk_size == 500
    assert cfg.memory.conversation_window == 8
