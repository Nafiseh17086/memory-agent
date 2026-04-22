"""Minimal library-usage example. Runs fully offline."""
from __future__ import annotations

from pathlib import Path

from memory_agent import MemoryAgent, load_config


def main() -> None:
    cfg = load_config(Path(__file__).parent.parent / "configs" / "default.yaml")
    agent = MemoryAgent(cfg)

    # Ingest sample docs
    n = agent.ingest_folder("data/sample_docs")
    print(f"Indexed {n} chunks.\n")

    # Remember a user fact for long-term memory
    agent.remember_fact("user_name", "Nafiseh")

    # Ask some questions
    for q in [
        "What is RAG?",
        "How is it different from fine-tuning?",
        "What kinds of memory do agents need?",
    ]:
        resp = agent.ask(q)
        tag = "LLM" if resp.used_llm else "extractive"
        print(f"Q: {q}")
        print(f"A ({tag}): {resp.answer[:200]}…\n")


if __name__ == "__main__":
    main()
