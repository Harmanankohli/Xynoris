---
title: RAG Fundamentals
tags:
  - genai
  - rag
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# RAG Fundamentals

## TL;DR

RAG is the open-book exam for LLMs — instead of relying only on what the model memorized, it retrieves relevant documents and generates answers grounded in them. This reduces hallucination, keeps answers current without retraining, and lets you cite sources. The canonical pipeline: **Index → Retrieve → Augment → Generate**.

## Intuition

Imagine an open-book exam. A student who memorized a textbook (pure LLM) might confabulate details under pressure. A student with the textbook open (RAG) can flip to the right page and quote it verbatim. The "flipping" is retrieval; the "quoting and synthesizing" is generation. The quality of the answer depends on both how quickly you find the right page (retrieval quality) and how well you synthesize what you read (generation quality).

## How It Works

### The RAG Pipeline

```mermaid
sequenceDiagram
    participant U as User
    participant Q as Query Processor
    participant R as Retriever
    participant V as Vector Store
    participant L as LLM

    U->>Q: Ask question
    Q->>Q: Embed query
    Q->>R: Search similar
    R->>V: Vector similarity
    V-->>R: Top-k chunks
    R-->>Q: Retrieved documents
    Q->>Q: Augment prompt
    Q->>L: Prompt + context
    L-->>U: Grounded answer
```

1. **Indexing (offline)**: Split documents into chunks, embed each chunk into a dense vector via an embedding model, and store the vectors in a vector database alongside the raw text. Store metadata (source, page number, timestamp) as payload.

2. **Query Processing (online)**: Embed the user's question with the same embedding model. Optionally, apply query transformations (rewriting, HyDE, decomposition) first.

3. **Retrieval**: A similarity search (cosine, dot product, or L2) finds the top-$k$ most relevant chunks. Some systems also do sparse retrieval (BM25) and merge results.

4. **Augmentation**: Concatenate retrieved chunks with the original query into a structured prompt. A typical prompt template:

```text
Context: {retrieved_chunks}
Question: {user_query}
Answer based only on the context above.
```

5. **Generation**: The LLM produces an answer conditioned on the augmented prompt. The answer is grounded in the retrieved context rather than the model's parametric memory alone.

### Naive vs. Advanced RAG

| Aspect | Naive RAG | Advanced RAG |
|--------|-----------|--------------|
| Query | Raw user input | Rewritten, decomposed, HyDE |
| Retrieval | Single-pass top-$k$ | Multi-hop, iterative, recursive |
| Chunks | Fixed-size splits | Semantic, agentic, hierarchical |
| Post-retrieval | Concatenate | Rerank, compress, filter |

### Why RAG Over Fine-Tuning?

| | RAG | Fine-Tuning |
|---|-----|-------------|
| Knowledge update | Swap documents, re-index | Retrain or continue-train |
| Cost | Embedding + vector DB | GPU training hours |
| Hallucination | Constrained by context | Still possible |
| Source attribution | Direct (chunk → citation) | None |
| Domain adaptation | Add domain docs | Needs labeled data |

## Key Equations

**Cosine similarity** (most common retrieval metric):

$$\text{sim}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{||\mathbf{q}|| \cdot ||\mathbf{d}||}$$


**Retrieval-augmented generation objective** — the model maximizes:

$$P(y \mid x, \mathcal{D}) = \sum_{d \in \text{top-}k} P(d \mid x) \cdot P(y \mid x, d)$$


where $x$ is the query, $\mathcal{D}$ is the corpus, $d$ is a retrieved document, and $y$ is the generated answer. In practice we approximate this by conditioning on the top-$k$ documents.

???+ eli5 "🧸 Explain Like I'm 5"
    You're taking an open-book exam. Two things determine your score: (1) **Finding the right pages** — if the answer is on page 47 but you search pages 20-30, you fail. (2) **Understanding what you read** — even on the right page, you might misread "1492" as "1942" or miss the key sentence. RAG quality = retrieval accuracy × generation accuracy. Perfect retrieval with poor reading fails. Perfect reading with wrong pages fails. You need both. This is why RAG systems optimize retrieval (better embeddings, reranking) AND generation (better prompts, context compression) separately.

**Chunk relevance score** (used to evaluate retrieval):

$$\text{Precision@}k = \frac{|\{\text{relevant docs in top-}k\}|}{k}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


Precision at k measures the fraction of retrieved documents that are relevant.

## Code Implementation

```python
from openai import OpenAI
import chromadb

# --- Indexing ---
client = chromadb.Client()
collection = client.create_collection("docs")

documents = [
    "RAG combines retrieval with generation to ground LLMs.",
    "Vector databases store embeddings for fast similarity search.",
    "Chunking splits documents into manageable pieces for retrieval.",
]

# In practice, use an embedding model; here ChromaDB uses a default one
collection.add(
    documents=documents,
    ids=[f"doc_{i}" for i in range(len(documents))]
)

# --- Retrieval ---
def retrieve(query: str, k: int = 3) -> list[str]:
    results = collection.query(query_texts=[query], n_results=k)
    return results["documents"][0]

# --- Generation ---
def rag_answer(query: str, context_docs: list[str]) -> str:
    context = "\n\n".join(context_docs)
    prompt = f"""Answer the question based on the context below.
If the answer isn't in the context, say "I don't know."

Context:
{context}

Question: {query}
Answer:"""

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return response.choices[0].message.content

# --- Full pipeline ---
query = "What is RAG?"
docs = retrieve(query)
answer = rag_answer(query, docs)
print(answer)
```

## Interview Angle

- **"Walk me through a RAG pipeline"** — hit all 5 stages (index, query, retrieve, augment, generate) and mention offline vs. online latency tradeoffs.
- **"How do you evaluate RAG?"** — discuss retrieval metrics (Recall@k, MRR, nDCG) and generation metrics (faithfulness, answer relevancy, context recall). Mention RAGAS framework.
- **"RAG vs. fine-tuning?"** — RAG for knowledge that changes frequently, fine-tuning for style/format adaptation. Can combine both.
- **"What causes RAG to fail?"** — bad chunking (answer split across chunks), embedding mismatch (query vs. doc domain gap), retrieval miss (relevant doc not in top-$k$), context window overflow.

## Common Follow-Up Questions

1. How do you handle documents that are too long to embed as a single chunk?
2. What happens when the retrieved context contradicts the model's parametric knowledge?
3. How do you prevent the LLM from ignoring the retrieved context?
4. How would you handle multi-turn conversations in a RAG system?
5. What's the latency budget for each stage of the pipeline?

## Common Mistakes

- **Not testing retrieval separately from generation.** Always evaluate retrieval quality in isolation before blaming the LLM.
- **Using the same embedding model for indexing and querying a different domain.** Domain mismatch degrades retrieval significantly.
- **Ignoring chunk overlap.** Without overlap, sentences at chunk boundaries get lost.
- **Stuffing too many chunks into the prompt.** Degrades generation quality and increases cost/latency. 3-5 chunks is usually the sweet spot.
- **No fallback for low-confidence retrieval.** If nothing scores above a threshold, the system should say "I don't know" rather than hallucinate.

## System Design Angle

In an ML system design interview, RAG comes up whenever the system needs **knowledge-grounded generation** — customer support bots, internal knowledge bases, code assistants, legal research tools.

Key design decisions to discuss:

- **Latency budget**: Embedding lookup (~10-50ms) + LLM generation (~1-3s). Retrieval is fast; generation dominates. Use streaming to mask perceived latency.
- **Index architecture**: Batch indexing (nightly re-index) vs. real-time (CDC + incremental embedding). Trade consistency for freshness.
- **Scaling**: Shard the vector DB by tenant or document category. Use a caching layer for hot queries.
- **Evaluation loop**: Log retrieval results + generated answers. Periodically compute faithfulness and retrieval recall offline. Use human feedback to create a golden test set.
- **Observability**: Track retrieval scores, context utilization rate (does the LLM actually use the retrieved context?), and fallback rate.

A strong answer structures the system as: **Ingestion Pipeline → Vector Store → Query Service → LLM Gateway → Evaluation/Observability**.

## Walkthrough

???+ example "Step 1: Understand the RAG Pipeline — Index, Retrieve, Augment, Generate"
    RAG transforms an LLM from closed-book to open-book. The pipeline has five stages: **Indexing** (offline) splits documents into chunks, embeds them, and stores vectors in a vector DB. **Query Processing** embeds the user's question. **Retrieval** finds top-k similar chunks via cosine similarity. **Augmentation** concatenates the retrieved chunks with the query into a structured prompt. **Generation** produces an answer grounded in the retrieved context. Each stage has distinct offline vs. online latency characteristics — indexing happens once per document, retrieval and generation happen per query.

??? example "Step 2: Indexing — Chunk, Embed, Store"
    Indexing converts raw documents into a searchable vector index. First, split documents into chunks of 256–1024 tokens with 10–20% overlap to preserve boundary content. Second, embed each chunk using a model like `text-embedding-3-small` to produce a dense vector. Third, store the vectors in a vector database (Chroma, Pinecone, Qdrant) alongside metadata (source, page number, timestamp). The embedding dimension determines storage cost — 1536 dimensions cost 4x more than 384 dimensions. For production, batch-process documents through a pipeline: parse → chunk → embed → index.

??? example "Step 3: Retrieval — Finding the Right Context"
    At query time, embed the user's question with the same embedding model used during indexing. Perform a similarity search (cosine, dot product, or L2) to find the top-k most relevant chunks. For normalized embeddings, cosine similarity and dot product are equivalent. The choice of k balances recall vs. noise — k=3-5 is typical for most applications. Production systems add a relevance threshold: if the top result scores below some cutoff, return "I don't know" instead of hallucinating. Common retrieval failure modes: embedding mismatch (query differs from document domain), vocabulary gap (rare terms not captured), and chunk boundary splits.

??? example "Step 4: Augmentation & Generation — Grounding the Answer"
    The augmentation stage builds a prompt that combines the retrieved chunks with the user's query. A typical template: "Context: {chunks}\n\nQuestion: {query}\n\nAnswer based only on the context above." The generation stage passes this prompt to the LLM. Key design choices: temperature (0.0 for factual extraction, higher for creative synthesis), instruction to cite sources, and a fallback response when the context is insufficient. The generation model must respect the retrieved context even when it contradicts the model's parametric knowledge — this is the core of RAG's value proposition.

??? example "Step 5: Evaluation & Optimization"
    Evaluate retrieval and generation separately. For retrieval, measure Recall@k (did the right doc get retrieved?) and Precision@k (are the retrieved docs relevant?). For generation, measure faithfulness (is the answer grounded in the context?) and answer relevancy (does the answer address the question?). The RAGAS framework provides standardized metrics. A/B test embedding models, chunk sizes, retrieval strategies, and prompt templates. Log retrieval scores and generation confidence to detect drift. The highest-ROI improvements are usually: (1) better chunking with overlap, (2) hybrid retrieval (dense + BM25), and (3) reranking the retrieved candidates.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"rag-fundamentals","label":"RAG Fundamentals","url":"./"},"next":[{"id":"chunking-strategies","label":"Chunking Strategies","url":"chunking-strategies.md"},{"id":"embedding-models","label":"Embedding Models","url":"embedding-models.md"},{"id":"vector-databases","label":"Vector Databases","url":"vector-databases.md"},{"id":"retrieval-strategies","label":"Retrieval Strategies","url":"retrieval-strategies.md"},{"id":"reranking","label":"Reranking","url":"reranking.md"},{"id":"advanced-rag","label":"Advanced RAG","url":"advanced-rag.md"}],"related":[{"id":"corrective-rag","label":"Corrective RAG","url":"corrective-rag.md","desc":"Detection and recovery from bad retrieval"},{"id":"conversational-rag","label":"Conversational RAG","url":"conversational-rag.md","desc":"Multi-turn RAG"},{"id":"cache-augmented","label":"Cache-Augmented Generation","url":"cache-augmented-generation.md","desc":"Long-context alternative to RAG"},{"id":"rag-evaluation","label":"RAG Evaluation","url":"rag-evaluation.md","desc":"Metrics and diagnostics"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary advantage of RAG over pure parametric generation?", "options": ["It trains faster than fine-tuning", "It grounds responses in external, up-to-date knowledge to reduce hallucination", "It eliminates the need for an embedding model", "It always produces shorter responses"], "correct": 1, "explanation": "RAG retrieves relevant documents at query time and conditions generation on them, grounding the LLM in external knowledge. This reduces hallucination and keeps answers current without retraining the model."}, {"question": "What are the five stages of the canonical RAG pipeline in order?", "options": ["Embed, Store, Search, Rerank, Generate", "Index, Query, Retrieve, Augment, Generate", "Parse, Chunk, Embed, Retrieve, Answer", "Train, Index, Search, Filter, Output"], "correct": 1, "explanation": "The canonical RAG pipeline is: Index (offline embedding and storage), Query (embed the user question), Retrieve (similarity search), Augment (concatenate chunks with query), and Generate (LLM produces the answer). Each stage has distinct offline vs. online latency characteristics."}, {"question": "Which metric measures what fraction of the top-k retrieved documents are actually relevant?", "options": ["BLEU score", "Recall@k or Precision@k", "F1 score of the generated answer", "Perplexity of the LLM output"], "correct": 1, "explanation": "Precision@k measures the fraction of relevant documents among the top-k retrieved results. Recall@k measures what fraction of all relevant documents were captured in the top-k. These are standard retrieval quality metrics used to evaluate RAG systems independently from generation quality."}, {"question": "What is the recommended approach when retrieved context scores are below a confidence threshold?", "options": ["Generate an answer anyway using parametric knowledge", "Return \"I don&#39;t know\" instead of hallucinating an answer", "Retrieve more documents until confidence improves", "Fall back to fine-tuned model for low-confidence queries"], "correct": 1, "explanation": "When no retrieved document scores above a threshold, the system should say \"I don&#39;t know\" rather than attempt to answer from low-quality context. This prevents hallucination and maintains user trust. Always design a fallback path for low-confidence retrieval."}, {"question": "Which of the following is NOT a common cause of RAG failure?", "options": ["Answer split across chunk boundaries", "Embedding model domain mismatch with query corpus", "Retrieved context contradicting the model&#39;s parametric knowledge", "Using cosine similarity instead of dot product for retrieval"], "correct": 3, "explanation": "Cosine similarity vs dot product is a valid design choice, not a failure mode. Common RAG failures include bad chunking (splitting answers across boundaries), embedding domain mismatch, retrieval misses, and context window overflow from stuffing too many chunks."}]'></div>
<div class="flashcard-deck" data-deck-id="rag-fundamentals" data-cards='[{"front": "What is RAG and why is it useful?", "back": "RAG is the open-book exam for LLMs: it retrieves relevant documents and generates answers grounded in them. This reduces hallucination, keeps answers current without retraining, and enables source citation."}, {"front": "What are the four stages of the RAG pipeline?", "back": "Indexing (chunk and embed documents offline), Retrieve (find top-k relevant chunks via similarity search), Augment (concatenate chunks with the query into a prompt), and Generate (produce an answer grounded in the retrieved context)."}, {"front": "How does the Retrieval-Augmented Generation pipeline reduce hallucination?", "back": "By providing factual context from retrieved documents, the LLM has a ground-truth source to condition on rather than relying on its parametric memory. It also enables the model to cite specific sources."}, {"front": "What is query transformation and why is it useful in RAG?", "back": "Rewriting the user query before retrieval to improve search quality. Techniques include HyDE (generate a hypothetical document and embed that), query decomposition (break complex questions into sub-questions), and query expansion."}, {"front": "What is the difference between dense and sparse retrieval in RAG?", "back": "Dense retrieval uses embedding models to find semantically similar chunks. Sparse retrieval (BM25) uses keyword matching. Hybrid retrieval combines both, often with reciprocal rank fusion, to get the best of both approaches."}, {"front": "How does chunking strategy affect RAG quality?", "back": "Chunk size and overlap directly control retrieval quality. Too large introduces noise; too small loses context. Semantic chunking (by paragraphs or sections) outperforms fixed-size splitting for most use cases."}]'></div>


