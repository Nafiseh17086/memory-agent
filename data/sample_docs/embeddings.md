# Embeddings

Embeddings are dense vector representations of text. A good embedding
places semantically similar texts close together in vector space, so
that cosine similarity between two vectors correlates with how related
their meanings are.

Common embedding models include OpenAI's text-embedding-3-small and
text-embedding-3-large, and open-source models from the Sentence
Transformers library. The dimensionality varies: 384 is common for
small open-source models, 1536 for text-embedding-3-small, and 3072
for text-embedding-3-large.

Embedding quality directly affects retrieval quality. Better embeddings
find more relevant passages for a given query, which in turn leads to
better RAG answers.

For offline work or tests, a simple hashing-based embedder can substitute
for a real model. It produces lower-quality embeddings but requires no
API access and is fully deterministic.
