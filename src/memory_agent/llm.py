"""LLM wrappers + a simple extractive fallback answerer.

When no LLM is available, the fallback builds an answer from the most
relevant retrieved chunks. It's not as good as a real LLM, but it shows
the pipeline working end-to-end.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import re

from memory_agent.config import LLMConfig
from memory_agent.stores.base import Document

log = logging.getLogger(__name__)


def llm_available(config: LLMConfig) -> bool:
    if config.provider == "openai":
        return bool(os.getenv("OPENAI_API_KEY")) and _has("openai")
    if config.provider == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY")) and _has("anthropic")
    return False


def _has(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def generate(prompt: str, *, system: str, config: LLMConfig) -> str | None:
    """One-shot generation. Returns None on any failure."""
    try:
        if config.provider == "openai":
            return _gen_openai(prompt, system, config)
        if config.provider == "anthropic":
            return _gen_anthropic(prompt, system, config)
    except Exception as e:  # noqa: BLE001
        log.warning("LLM call failed: %s", e)
    return None


def _gen_openai(prompt: str, system: str, config: LLMConfig) -> str:
    from openai import OpenAI  # type: ignore

    client = OpenAI()
    resp = client.chat.completions.create(
        model=config.model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def _gen_anthropic(prompt: str, system: str, config: LLMConfig) -> str:
    from anthropic import Anthropic  # type: ignore

    client = Anthropic()
    resp = client.messages.create(
        model=config.model,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    if not resp.content:
        return ""
    return (getattr(resp.content[0], "text", "") or "").strip()


# ---------------------------------------------------------------------------
# Extractive fallback answerer
# ---------------------------------------------------------------------------


def extractive_answer(question: str, retrieved: list[Document], max_sentences: int = 3) -> str:
    """Pick the best sentences from retrieved docs that match the question."""
    if not retrieved:
        return (
            "I don't have information on that in my knowledge base. "
            "Try ingesting relevant documents first."
        )

    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    question_tokens = {t for t in question_tokens if len(t) > 2}

    scored: list[tuple[float, str, str]] = []
    for doc in retrieved:
        for sent in _split_sentences(doc.text):
            tokens = set(re.findall(r"[a-z0-9]+", sent.lower()))
            overlap = len(question_tokens & tokens) if question_tokens else 0
            # Bias towards longer, informative sentences
            length_bonus = min(len(sent) / 200, 1.0)
            score = overlap + 0.3 * length_bonus
            scored.append((score, sent, doc.id))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [s for _, s, _ in scored[:max_sentences] if s.strip()]
    if not top:
        # fall back to first line of first doc
        return retrieved[0].text[:400]
    return " ".join(top)


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]
