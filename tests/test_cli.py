"""CLI smoke tests."""
from __future__ import annotations

from click.testing import CliRunner

from memory_agent.cli import main


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "memory" in result.output.lower()


def test_cli_version():
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0


def test_cli_validate_default(configs_dir):
    runner = CliRunner()
    result = runner.invoke(main, ["validate", "-c", str(configs_dir / "default.yaml")])
    assert result.exit_code == 0
    assert "valid" in result.output.lower()


def test_cli_ingest_and_ask(configs_dir, sample_docs_dir, tmp_path):
    runner = CliRunner()
    # Create a tmp config that uses tmp_path
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(
        f"""
knowledge_base:
  store: in_memory
  persist_dir: {tmp_path}/kb
  embedder: hashing
  chunk_size: 300
  chunk_overlap: 30
  top_k: 2
  embed_dim: 128
memory:
  conversation_window: 4
  long_term_path: {tmp_path}/lt.json
llm:
  provider: fallback
"""
    )
    # Ingest
    r1 = runner.invoke(main, ["ingest", str(sample_docs_dir), "-c", str(cfg_path)])
    assert r1.exit_code == 0, r1.output
    assert "Indexed" in r1.output

    # Ask
    r2 = runner.invoke(
        main, ["ask", "what is RAG?", "-c", str(cfg_path)]
    )
    assert r2.exit_code == 0, r2.output
    assert "Answer" in r2.output
