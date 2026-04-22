"""Conversation + long-term memory tests."""
from __future__ import annotations

from memory_agent.memory.conversation import ConversationMemory
from memory_agent.memory.long_term import Fact, LongTermMemory


def test_conversation_window_respected():
    m = ConversationMemory(window=3)
    for i in range(5):
        m.add_user(f"q{i}")
    # Only the last 3 should be retained
    assert len(m) == 3
    turns = m.turns()
    assert [t.content for t in turns] == ["q2", "q3", "q4"]


def test_conversation_as_messages_format():
    m = ConversationMemory(window=4)
    m.add_user("hi")
    m.add_assistant("hello")
    msgs = m.as_messages()
    assert msgs == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_conversation_clear():
    m = ConversationMemory(window=4)
    m.add_user("x")
    m.clear()
    assert len(m) == 0


def test_long_term_add_and_retrieve(tmp_path):
    ltm = LongTermMemory(path=tmp_path / "lt.json")
    ltm.add(Fact(key="name", value="the user's name is Nafiseh"))
    ltm.add(Fact(key="lang", value="prefers Python for ML work"))
    ltm.add(Fact(key="pet", value="has a dog named Max"))

    results = ltm.retrieve("which programming language does the user prefer for Python work?", top_k=1)
    assert len(results) == 1
    assert results[0].key == "lang"


def test_long_term_persist_reload(tmp_path):
    path = tmp_path / "lt.json"
    ltm = LongTermMemory(path=path)
    ltm.add(Fact(key="name", value="Nafiseh"))
    ltm.persist()

    ltm2 = LongTermMemory(path=path)
    assert len(ltm2) == 1
    assert ltm2.all()[0].key == "name"


def test_long_term_remove(tmp_path):
    ltm = LongTermMemory(path=tmp_path / "lt.json")
    ltm.add(Fact(key="a", value="1"))
    ltm.add(Fact(key="b", value="2"))
    assert ltm.remove("a") is True
    assert ltm.remove("missing") is False
    assert len(ltm) == 1


def test_long_term_replace_same_key(tmp_path):
    ltm = LongTermMemory(path=tmp_path / "lt.json")
    ltm.add(Fact(key="name", value="first"))
    ltm.add(Fact(key="name", value="second"))
    assert len(ltm) == 1
    assert ltm.all()[0].value == "second"
