"""Sliding-window conversation memory.

Keeps the last N user/assistant turns so the agent can answer follow-ups.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.timestamp is None:
            self.timestamp = datetime.now(timezone.utc)


class ConversationMemory:
    """Bounded conversation history."""

    def __init__(self, window: int = 8) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        # window is in *turns* (user+assistant counted separately)
        self._turns: deque[Turn] = deque(maxlen=window)

    def add_user(self, content: str) -> None:
        self._turns.append(Turn(role="user", content=content))

    def add_assistant(self, content: str) -> None:
        self._turns.append(Turn(role="assistant", content=content))

    def turns(self) -> list[Turn]:
        return list(self._turns)

    def as_messages(self) -> list[dict[str, str]]:
        """Format for OpenAI-style chat APIs."""
        return [{"role": t.role, "content": t.content} for t in self._turns]

    def as_text(self) -> str:
        return "\n".join(f"{t.role.upper()}: {t.content}" for t in self._turns)

    def clear(self) -> None:
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)
