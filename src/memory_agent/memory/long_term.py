"""Long-term memory: persistent facts the agent learns about the user or world.

Stored as a JSON list on disk. Facts are keyed by a short description so the
agent can look them up. A tiny keyword scoring function lets us retrieve the
most relevant facts for a given query without needing to re-embed.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Fact:
    key: str
    value: str
    source: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(text) if len(t) > 2}


class LongTermMemory:
    """JSON-backed fact store with keyword retrieval."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._facts: list[Fact] = []
        if self.path.exists():
            self._load()

    def add(self, fact: Fact) -> None:
        # Replace any existing fact with the same key
        self._facts = [f for f in self._facts if f.key != fact.key]
        self._facts.append(fact)

    def remove(self, key: str) -> bool:
        before = len(self._facts)
        self._facts = [f for f in self._facts if f.key != key]
        return len(self._facts) < before

    def all(self) -> list[Fact]:
        return list(self._facts)

    def retrieve(self, query: str, top_k: int = 3) -> list[Fact]:
        """Return facts whose key or value shares keywords with the query."""
        if not self._facts or not query.strip():
            return []
        q_tokens = _tokens(query)
        if not q_tokens:
            return []

        scored: list[tuple[float, Fact]] = []
        for fact in self._facts:
            f_tokens = _tokens(fact.key) | _tokens(fact.value)
            if not f_tokens:
                continue
            overlap = len(q_tokens & f_tokens)
            if overlap == 0:
                continue
            # Jaccard-ish score
            score = overlap / (len(q_tokens | f_tokens) or 1)
            scored.append((score, fact))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:top_k]]

    def persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            json.dump([asdict(x) for x in self._facts], f, ensure_ascii=False, indent=2)

    def clear(self) -> None:
        self._facts = []
        if self.path.exists():
            self.path.unlink()

    def _load(self) -> None:
        try:
            with self.path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            self._facts = [
                Fact(
                    key=d["key"],
                    value=d["value"],
                    source=d.get("source", ""),
                    created_at=d.get(
                        "created_at",
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
                for d in raw
            ]
        except (json.JSONDecodeError, KeyError):
            self._facts = []

    def __len__(self) -> int:
        return len(self._facts)
