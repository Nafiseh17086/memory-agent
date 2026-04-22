# Agent Memory

Agents often need three kinds of memory:

**Knowledge base memory** stores a body of reference information the
agent can consult. This is typically implemented as a vector store for
retrieval-augmented generation.

**Conversation memory** tracks recent turns in an ongoing dialogue. A
simple sliding window of the last N turns is enough for many use cases.
More sophisticated systems summarize older turns to save tokens.

**Long-term memory** persists facts the agent has learned about the user
or world across sessions. A JSON file of key-value facts is a simple but
effective baseline. More advanced systems use vector stores or graph
databases to enable structured retrieval.

Each memory type has its own update and retrieval pattern. A mature agent
combines all three: it retrieves from the knowledge base, summarizes the
recent conversation, and consults long-term facts to build a rich context
before generating a response.
