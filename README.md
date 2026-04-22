# Memory Agent 🧠

**Knowledge Bases & Memory for Agentic AI** — inspired by Analytics Vidhya's "Top 5 Agentic AI Projects" (Project #5).

A production-ready reference implementation that demonstrates the three pillars of agent memory:

- **Semantic knowledge bases** — documents chunked, embedded, and retrieved via vector similarity (RAG)
- **Conversational memory** — a sliding window of recent turns the agent carries across messages
- **Long-term memory** — persistent facts the agent extracts and stores across sessions

Everything runs **offline, with no API keys**, thanks to a deterministic hash-based embedder and a pure-NumPy in-memory vector store. Plug in OpenAI or Chroma when you're ready to scale up — the interfaces are the same.

---

## ✨ Features

- **Pluggable vector stores** — `InMemoryStore` (pure NumPy, always works) and `ChromaStore` (local persistent DB via `chromadb`)
- **Pluggable embeddings** — `HashingEmbedder` (deterministic, offline, ~300 dims) and `OpenAIEmbedder` (production-quality)
- **Smart document ingestion** — loads `.txt`, `.md` files, chunks with overlap, attaches metadata
- **Three-layer memory** — `KnowledgeBase` (RAG), `ConversationMemory` (turn history), and `LongTermMemory` (persistent facts)
- **Agent loop** — retrieves context, assembles prompt, calls LLM (or fallback answerer), updates memory
- **CLI + library usage** — `memory-agent ingest docs/`, `memory-agent chat`, or import `MemoryAgent` directly
- **Tested & CI-ready** — full pytest suite, GitHub Actions, ruff configured

---

## 🚀 Quickstart

```bash
pip install -e ".[dev]"

# Ingest some docs into the knowledge base (works offline)
memory-agent ingest data/sample_docs/

# Ask a single question
memory-agent ask "What is retrieval-augmented generation?"

# Interactive chat that remembers
memory-agent chat
```

No API keys needed for any of the above — the hash-based embedder + extractive answerer give a working demo out of the box. For better-quality answers:

```bash
pip install -e ".[all]"
export OPENAI_API_KEY="..."
memory-agent chat              # now uses real embeddings + LLM
```

---

## 🧠 How it works

```
                     ┌─────────────────────────────────────┐
   User question ──► │   MemoryAgent                       │
                     │                                     │
                     │   1. Retrieve from KnowledgeBase    │◄── vector store
                     │      (top-k similar chunks)         │
                     │                                     │
                     │   2. Pull last N turns              │◄── ConversationMemory
                     │                                     │
                     │   3. Pull relevant facts            │◄── LongTermMemory
                     │                                     │
                     │   4. Assemble context + prompt      │
                     │                                     │
                     │   5. Generate answer (LLM or        │
                     │      extractive fallback)           │
                     │                                     │
                     │   6. Update memory                  │
                     └──────────────┬──────────────────────┘
                                    ▼
                              Answer + sources
```

1. **Ingest** — docs are chunked with configurable size + overlap, embedded, and indexed.
2. **Retrieve** — at query time, the question is embedded and the top-k chunks are returned with similarity scores.
3. **Remember** — every turn updates the conversation window; optionally extract key facts to long-term memory.
4. **Generate** — the agent assembles a prompt with retrieved context + conversation + facts, then asks the LLM.

---

## 📁 Project layout

```
memory-agent/
├── src/memory_agent/
│   ├── __init__.py
│   ├── agent.py                # MemoryAgent orchestrator
│   ├── cli.py                  # `memory-agent` entry point
│   ├── config.py               # Pydantic config + YAML loader
│   ├── chunker.py              # Text splitting with overlap
│   ├── ingest.py               # Load + chunk + embed + store
│   ├── llm.py                  # OpenAI/Anthropic wrappers + fallback
│   ├── embeddings/
│   │   ├── base.py             # Embedder ABC
│   │   ├── hashing.py          # Offline deterministic embedder
│   │   └── openai_embedder.py  # OpenAI text-embedding-3-small
│   ├── stores/
│   │   ├── base.py             # VectorStore ABC + Document dataclass
│   │   ├── in_memory.py        # Pure NumPy cosine-sim store
│   │   └── chroma_store.py     # Optional chromadb adapter
│   └── memory/
│       ├── conversation.py     # Sliding-window turn memory
│       └── long_term.py        # Persistent fact memory (JSON-backed)
├── tests/                      # pytest suite
├── configs/default.yaml        # sample config
├── data/sample_docs/           # demo corpus
├── .github/workflows/ci.yml
└── pyproject.toml
```

---

## ⚙️ Configuration

```yaml
knowledge_base:
  store: "in_memory"             # in_memory | chroma
  persist_dir: "./data/chroma"   # used only by chroma
  embedder: "hashing"            # hashing | openai
  chunk_size: 500
  chunk_overlap: 50
  top_k: 4

memory:
  conversation_window: 8         # last N turns to include
  long_term_path: "./data/long_term.json"
  extract_facts: true            # use LLM to extract key facts per turn

llm:
  provider: "openai"             # openai | anthropic | fallback
  model: "gpt-4o-mini"
  temperature: 0.2
  max_tokens: 512

agent:
  system_prompt: |
    You are a helpful research assistant with access to a knowledge base,
    recent conversation, and long-term facts. Answer based on the provided
    context. If the context doesn't contain the answer, say so explicitly
    rather than inventing one.
```

---

## 🧩 Library usage

```python
from memory_agent import MemoryAgent, load_config

cfg = load_config("configs/default.yaml")
agent = MemoryAgent(cfg)

# Ingest a folder of documents
agent.ingest_folder("data/sample_docs")

# Ask questions — conversation memory carries across calls
print(agent.ask("What is RAG?").answer)
print(agent.ask("How does it differ from fine-tuning?").answer)
```

---

## 🧪 Testing

```bash
pytest                 # full suite
pytest --cov           # with coverage
ruff check .           # lint
```

All tests run offline using `HashingEmbedder` + `InMemoryStore` — no API keys required.

---

## 🔌 Extending

**Add a new vector store:** subclass `VectorStore` in `stores/base.py`, implement `add`/`query`/`persist`.

**Add a new embedder:** subclass `Embedder` in `embeddings/base.py`, implement `embed(texts)`.

**Swap the LLM:** edit `llm.py` — OpenAI and Anthropic are supported; the fallback answerer is a simple extractive summarizer.

---

## 📝 License

MIT. See `LICENSE`.

## 🙏 Acknowledgments

Inspired by Analytics Vidhya's "Top 5 Agentic AI Projects" — Project #5: *Knowledge Bases & Memory for Agentic AI*.
