# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation, or RAG, is a technique that grounds large
language model outputs in external knowledge sources. Rather than relying
solely on the parametric knowledge baked into the model's weights during
training, RAG retrieves relevant documents at inference time and includes
them in the prompt.

The retrieval step typically uses a vector store. Documents are chunked
into passages, each passage is embedded into a dense vector, and the
vectors are indexed for fast nearest-neighbor search. When a user asks
a question, the question is also embedded, and the most similar passages
are returned.

RAG has several advantages over fine-tuning. First, the knowledge base
can be updated without retraining the model — just add new documents to
the index. Second, RAG makes it easy to cite sources, which is valuable
for compliance and trust. Third, RAG is generally cheaper to build and
maintain than a fine-tuned model.

The main limitations are retrieval quality and context-window limits.
If the retriever misses relevant passages, the model can't answer well.
And even with perfect retrieval, very long passages can exceed the
model's context window.
