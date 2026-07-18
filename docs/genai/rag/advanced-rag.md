---
title: Advanced RAG
tags:
  - genai
  - rag
  - advanced-rag
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Advanced RAG

## TL;DR

Naive RAG fails when queries are vague, complex, or span multiple documents. Advanced techniques — query decomposition, HyDE, RAPTOR, multi-hop RAG, and Graph RAG — each address a specific failure mode. They trade latency and cost for significantly better retrieval quality on hard queries.

## Intuition

Naive RAG is like a student who reads one page of a textbook and hopes it answers the exam question. Advanced RAG is like a skilled researcher: before searching, they **rewrite** the question to be more specific (query rewriting), **imagine** what the answer might look like to guide their search (HyDE), **break** a complex question into simpler sub-questions (decomposition), **skim** summaries before diving into details (RAPTOR), **follow chains** of reasoning across documents (multi-hop), and **consult** a map of how concepts relate (graph RAG). Each technique addresses a specific failure mode.

## How It Works

### Query Transformation

Before retrieval, transform the user's query to improve retrieval quality:

**Query Rewriting**: Rephrase the query for better embedding similarity. "What's the deal with that new AI thing?" → "What are the latest developments in generative AI?"

**Query Expansion**: Generate multiple variations of the query and retrieve for each. "How does backpropagation work?" → also retrieve for "gradient computation in neural networks" and "chain rule in deep learning."

### HyDE (Hypothetical Document Embeddings)

1. Given a query, ask the LLM to generate a *hypothetical answer* (don't worry about correctness).
2. Embed this hypothetical answer instead of the original query.
3. Retrieve documents similar to the hypothetical answer.

**Why it works**: A hypothetical answer is closer in embedding space to real documents than a short query is. The query "What causes Parkinson's disease?" is vague; a hypothetical answer "Parkinson's disease is caused by the loss of dopamine-producing neurons in the substantia nigra..." is much closer to real medical documents.

???+ eli5 "🧸 Explain Like I'm 5"
    HyDE makes retrieval easier by first imagining what a good answer looks like. Picture searching a library for "something about dogs" — a vague title finds nothing, so you first write a fake detailed review describing the book, then search with that review instead. The detailed review sits much closer to real book descriptions than the vague title did. **HyDE** does exactly this: the LLM writes a made-up answer first, then we embed that answer and use it as the search query, so it matches real documents far better.

### Query Decomposition

Break complex multi-part questions into simpler sub-questions:

- **Original**: "Compare the revenue growth and R&D spending of Google and Microsoft over the last 5 years."
- **Sub-questions**:
  1. "What was Google's revenue growth from 2020 to 2025?"
  2. "What was Microsoft's revenue growth from 2020 to 2025?"
  3. "What was Google's R&D spending from 2020 to 2025?"
  4. "What was Microsoft's R&D spending from 2020 to 2025?"

Retrieve and answer each sub-question independently, then synthesize.

### RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)

Build a hierarchical summary tree:
1. Chunk documents into leaf nodes.
2. Cluster similar chunks, summarize each cluster → level 1 nodes.
3. Cluster level-1 summaries, summarize → level 2 nodes.
4. Repeat until you have a root summary.

At query time, retrieve from all levels. A broad question matches the root; a specific question matches a leaf. This gives the system both global context and fine-grained detail.

### Multi-Hop RAG

Iterative retrieval where each hop refines the search:
1. **Hop 1**: Retrieve initial documents for the original query.
2. **Reasoning**: The LLM reads the results and identifies what additional information is needed.
3. **Hop 2**: Formulate a new query based on what's missing, retrieve again.
4. **Repeat** for $n$ hops or until the answer is complete.

**Example**: "Who is the spouse of the director of Inception?"
- Hop 1: "director of Inception" → Christopher Nolan
- Hop 2: "Christopher Nolan spouse" → Emma Thomas

### Graph RAG

Build a knowledge graph from documents, then retrieve entities and relationships:
1. **Indexing**: Extract (subject, relation, object) triples from documents. Store in a graph database.
2. **Retrieval**: Given a query, identify relevant entities, traverse the graph to find connected information.
3. **Generation**: Feed the retrieved subgraph (entities + relationships) as structured context to the LLM.

**When it shines**: Questions requiring multi-entity reasoning ("What drugs interact with the medication prescribed for the condition that causes symptom X?").

## Key Equations

**HyDE pipeline**: Let $g$ be the LLM generator, $f$ be the embedding model, and $\mathcal{D}$ be the corpus.

$$\hat{d} = g(q) \quad \text{(hypothetical document)}$$


The hypothetical document is embedded using the same encoder as the corpus.

$$\mathbf{e} = f(\hat{d}) \quad \text{(embed the hypothetical)}$$


The embedded hypothetical is then matched against the corpus via similarity search.

$$\text{top-}k = \arg\max_{d \in \mathcal{D}} \text{sim}(\mathbf{e}, f(d))$$

???+ eli5 "🧸 Explain Like I'm 5"
    HyDE (Hypothetical Document Embeddings) flips the retrieval problem: instead of embedding
    the user's short question q and searching for matching documents, first ask an LLM to write
    a hypothetical answer d̂ = g(q) — a full paragraph that looks like a real answer. Then embed
    that paragraph e = f(d̂) with the same encoder used on the real corpus. Now the search is
    "find real documents that look like this hypothetical answer," which is a much closer match
    to how the embedding space was trained. The final step top-k = argmax sim(e, f(d)) just
    picks the k corpus documents whose embeddings are nearest to e.

**RAPTOR tree**: At level $\ell$, cluster summaries $S^{(\ell)}$ into groups $C_1^{(\ell)}, \ldots, C_m^{(\ell)}$, then:

$$S_j^{(\ell+1)} = \text{LLM}(\text{summarize}(C_j^{(\ell)}))$$


**Multi-hop retrieval** — at hop $t$:

$$q_t = \text{LLM}(\text{generate next query}(q, d_1, \ldots, d_{t-1}))$$


The generated query is used to retrieve the next relevant document.

$$d_t = \text{Retrieve}(q_t, \mathcal{D})$$

???+ eli5 "🧸 Explain Like I'm 5"
    RAPTOR builds a tree of summaries: cluster all chunk summaries at level ℓ into groups,
    then ask an LLM to write one new summary S^(ℓ+1) for each cluster. Repeat upward — each
    level is a coarser summary of the level below. At query time you can search at any level:
    high levels for broad questions, low levels for specific details. Multi-hop retrieval
    handles questions that need several documents: generate the first query q₁, retrieve d₁,
    then ask the LLM to generate a new query q₂ conditioned on what was learned so far, retrieve
    d₂, and repeat until enough evidence is gathered. The subscript t is just the hop number.

**Graph RAG relevance** — entity relevance score:

$$\text{rel}(e, q) = \text{sim}(\mathbf{e}_{\text{entity}}, \mathbf{e}_{\text{query}}) + \lambda \cdot \text{degree}(e)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Graph RAG builds a knowledge graph of entities and relationships extracted from the corpus.
    To answer a query, score each entity by two things: how semantically similar its embedding
    is to the query (sim term), and how many connections it has in the graph (degree(e)).
    Hub entities — those mentioned many times and connected to many others — get a bonus
    weighted by λ, because they're more likely to be central to the answer. Retrieve the
    highest-scoring entities and their neighborhoods, then pass those subgraphs to the LLM.

where $\lambda$ weights graph centrality (hub entities score higher).

## Code Implementation

```python
from openai import OpenAI
import numpy as np

client = OpenAI()

# --- HyDE ---
def hyde_retrieve(query: str, documents: list[str], model: str = "gpt-4o") -> list[str]:
    """Generate hypothetical answer, embed it, retrieve."""
    # Step 1: Generate hypothetical answer
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": f"Write a short paragraph that answers: {query}. "
                       "It doesn't need to be factually correct.",
        }],
        max_tokens=200,
        temperature=0.7,
    )
    hypothetical = response.choices[0].message.content

    # Step 2: Embed hypothetical answer + documents
    all_texts = [hypothetical] + documents
    emb_response = client.embeddings.create(
        model="text-embedding-3-small", input=all_texts, dimensions=1024
    )
    hyp_emb = np.array(emb_response.data[0].embedding)
    doc_embs = np.array([d.embedding for d in emb_response.data[1:]])

    # Step 3: Retrieve by similarity to hypothetical
    scores = doc_embs @ hyp_emb
    ranked = np.argsort(-scores)
    return [documents[i] for i in ranked[:3]]

# --- Query Decomposition ---
def decompose(query: str, model: str = "gpt-4o") -> list[str]:
    """Break a complex query into sub-questions."""
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": f"Break this question into 2-4 simpler sub-questions:\n\n{query}\n\n"
                       "Return one sub-question per line.",
        }],
        temperature=0.0,
    )
    return [q.strip() for q in response.choices[0].message.content.strip().split("\n") if q.strip()]

# --- Multi-Hop RAG ---
def multi_hop_rag(
    query: str,
    retrieve_fn,
    max_hops: int = 3,
    model: str = "gpt-4o",
) -> str:
    """Iterative retrieval with reasoning."""
    context = ""
    current_query = query

    for hop in range(max_hops):
        # Retrieve
        docs = retrieve_fn(current_query)
        context += f"\n\n--- Hop {hop+1} ({current_query}) ---\n" + "\n".join(docs)

        # Ask LLM if we have enough info
        response = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": f"Based on the context, answer: {query}\n\n"
                           f"Context:\n{context}\n\n"
                           "If you need more information, respond with: "
                           "NEXT_QUERY: <specific follow-up question>\n"
                           "If you can answer fully, provide the answer.",
            }],
            temperature=0.0,
        )
        answer = response.choices[0].message.content
        if "NEXT_QUERY:" not in answer:
            return answer
        current_query = answer.split("NEXT_QUERY:")[1].strip()

    return f"Partial answer after {max_hops} hops:\n{context}"
```

## Interview Angle

- **"Your RAG system works for simple queries but fails on complex ones. What do you do?"** — Query decomposition (break it down) and multi-hop RAG (iterative retrieval). Decomposition handles multi-part questions; multi-hop handles questions requiring chained reasoning.
- **"What is HyDE and when would you use it?"** — Generate a hypothetical answer, embed it, retrieve similar docs. Useful when queries are short/vague and don't match document embedding space well.
- **"How would you handle questions that require information from multiple documents?"** — Multi-hop RAG (iterative retrieval) or graph RAG (traverse entity relationships). Multi-hop is simpler to implement; graph RAG is better for highly relational data.
- **"What is RAPTOR?"** — Build a hierarchical summary tree (cluster → summarize → repeat). Retrieve from all levels. Gives the system both global context and fine-grained detail without stuffing everything into the prompt.

## Common Follow-Up Questions

1. How do you decide between query decomposition and multi-hop RAG?
2. When does HyDE hurt retrieval quality instead of helping?
3. How do you build a knowledge graph for Graph RAG at scale?
4. How do you evaluate whether advanced RAG techniques are actually helping?
5. What's the latency cost of multi-hop RAG and how do you mitigate it?

## Common Mistakes

- **Using HyDE for factual queries.** HyDE generates a hypothetical answer that may contain hallucinated facts. If the LLM generates a plausible but wrong answer, retrieval will find documents supporting the wrong answer. Use HyDE for broad/creative queries, not fact-checking.
- **Too many decomposition sub-questions.** 4-6 sub-questions is usually the sweet spot. More than that increases cost and latency without proportional quality gain.
- **Not evaluating each hop independently.** In multi-hop RAG, an error in hop 1 cascades to all subsequent hops. Evaluate retrieval quality at each hop separately.
- **Building a graph RAG for non-relational data.** Graph RAG shines when entities have rich relationships (medical, legal, financial). For encyclopedic text with mostly independent facts, it's overkill.
- **Ignoring latency.** Multi-hop RAG with 3 hops triples the retrieval + LLM calls. Set a hard latency budget and fall back to single-hop if exceeded.

## System Design Angle

Advanced RAG techniques come up in system design when naive RAG fails on your query distribution:

**When to use which technique**:
| Failure Mode | Technique | Latency Cost |
|-------------|-----------|-------------|
| Vague queries | HyDE | +1 LLM call (~1s) |
| Multi-part questions | Query decomposition | +1 LLM call + $n$ retrievals |
| Chained reasoning | Multi-hop RAG | +$n$ (retrieval + LLM) calls |
| Need global + local context | RAPTOR | Preprocessing only (offline) |
| Entity-relationship queries | Graph RAG | Graph traversal + LLM |

**System architecture for advanced RAG**:
```text
Query → Query Classifier (simple/complex)
  ├── Simple → Naive RAG (fast path, ~2s)
  └── Complex → Query Decomposition → Parallel Sub-Retrieval → Merge → LLM Synthesis (~5-8s)
```

**Cost analysis**:
- Naive RAG: 1 retrieval + 1 LLM call = baseline cost.
- Multi-hop (3 hops): 3 retrievals + 3 LLM calls = ~3x cost.
- Query decomposition (4 sub-questions): 4 retrievals + 1 synthesis LLM call = ~2x cost (parallelizable).
- Graph RAG: Graph query + 1 LLM call = ~1.5x cost.

**Production considerations**:
- **Query complexity classifier**: Use a lightweight model or rule-based system to route simple queries to naive RAG and complex queries to advanced RAG. Avoids wasting cost on easy questions.
- **Fallback chains**: If multi-hop returns low-confidence results after 2 hops, fall back to the best partial answer.
- **Caching**: Cache decomposition results and intermediate retrieval results. Similar queries often decompose the same way.
- **RAPTOR preprocessing**: Build the summary tree offline during ingestion. At query time, retrieval from all levels is the same cost as naive retrieval (just a larger index).

## Walkthrough

???+ example "Step 1: Query Transformation — Rewriting, Expansion, and HyDE"
    Before retrieval, transform the user's raw query to improve embedding similarity. **Query rewriting** rephrases vague queries: "What's that new AI thing?" → "Latest developments in generative AI." **Query expansion** generates multiple variations and retrieves for each. **HyDE (Hypothetical Document Embeddings)** asks the LLM to generate a hypothetical answer, then embeds that answer instead of the query. The hypothetical answer is closer in embedding space to real documents than a short query is. Use HyDE when queries are short or vague; avoid it for factual queries where the hypothetical may hallucinate wrong answers that retrieve supporting documents.

??? example "Step 2: Query Decomposition — Breaking Down Complex Questions"
    For multi-part questions ("Compare Q4 revenue across Google, Microsoft, and Amazon"), decompose into simpler sub-questions. Retrieve and answer each sub-question independently, then synthesize into a comprehensive answer. This converts a single hard retrieval problem into several easy ones. The sweet spot is 4–6 sub-questions — more than that increases cost without proportional quality gain. Implement with an LLM call to generate sub-questions, parallel retrieval for each, then a final synthesis step. Cost is roughly 2x naive RAG (1 decomposition call + n retrievals + 1 synthesis call).

??? example "Step 3: Multi-Hop RAG — Iterative Reasoning Across Documents"
    Multi-hop RAG handles questions that require chained reasoning: "Who is the spouse of the director of Inception?" needs two retrievals (find director → find spouse). At each hop, the LLM reads retrieved results and identifies what additional information is needed, formulates a new query, and retrieves again. Set max_hops=3 to bound cost. The critical failure mode: errors cascade — a wrong answer in hop 1 poisons all subsequent hops. Evaluate retrieval quality at each hop independently. Multi-hop is best for entity-chain questions; use it sparingly because 3 hops means 3x the retrieval + LLM cost.

??? example "Step 4: RAPTOR — Hierarchical Summary Trees"
    RAPTOR builds a multi-level summary tree during indexing: chunk documents into leaf nodes, cluster similar chunks, summarize each cluster to create level-1 nodes, cluster level-1 summaries, summarize to level-2 nodes, and repeat until a root summary. At query time, retrieve from all levels simultaneously — a broad question matches the root summary, a specific question matches a leaf chunk. This gives the system both global context and fine-grained detail without stuffing everything into the prompt. The preprocessing cost is paid once during indexing; query-time retrieval is the same cost as naive RAG (just a larger, multi-level index).

??? example "Step 5: Graph RAG — Entity-Relationship Retrieval"
    Graph RAG extracts (subject, relation, object) triples from documents, builds a knowledge graph, and retrieves by traversing entity relationships. It shines on questions requiring multi-entity reasoning: "What drugs interact with the medication prescribed for the condition causing symptom X?" Build the graph during indexing with an LLM to extract triples, store in a graph DB (Neo4j, Amazon Neptune). At query time, identify relevant entities, traverse connected relationships, and feed the subgraph as structured context. Graph RAG is overkill for encyclopedic text with independent facts — use it for highly relational data (medical, legal, financial, organizational).

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: These techniques build on top of the naive RAG pipeline.
- **→ [Retrieval Strategies](retrieval-strategies.md)**: Each hop in multi-hop RAG can use dense, sparse, or hybrid retrieval.
- **→ [Reranking](reranking.md)**: Reranking is complementary — apply it at each hop for better precision.
- **→ [Agentic RAG](agentic-rag.md)**: An agent that dynamically decides retrieval strategy per query — including when to use advanced techniques vs. simple retrieval.
- **→ [Corrective RAG](corrective-rag.md)**: Verification layers for retrieval and generation quality that complement advanced retrieval strategies.
- **→ [Embedding Models](embedding-models.md)**: HyDE's effectiveness depends on how well the embedding model captures hypothetical-answer semantics.
- **→ [Chunking Strategies](chunking-strategies.md)**: RAPTOR's quality depends on the initial chunking granularity.
- **→ [Vector Databases](vector-databases.md)**: RAPTOR stores all tree levels in the vector DB; graph RAG may use a graph DB alongside the vector DB.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does HyDE (Hypothetical Document Embeddings) improve retrieval quality?", "options": ["By fine-tuning the embedding model on the query domain", "By generating a hypothetical answer and embedding it instead of the short query, which is closer in embedding space to real documents", "By expanding the query with synonyms from a thesaurus", "By retrieving more documents and filtering them with a classifier"], "correct": 1, "explanation": "A hypothetical answer is much closer in embedding space to real documents than a short, often vague query. For example, What causes Parkinson disease is vague, but a generated answer about dopamine-producing neurons is much closer to real medical documents in the embedding space."}, {"question": "What is the key advantage of RAPTOR over naive single-level retrieval?", "options": ["It eliminates the need for an embedding model", "It builds a hierarchical summary tree so the system can retrieve both global context and fine-grained detail from different levels", "It reduces the number of LLM calls needed for generation", "It only works with graph databases"], "correct": 1, "explanation": "RAPTOR builds a hierarchical tree by clustering and summarizing chunks at multiple levels. At query time, a broad question matches the root summary while a specific question matches a leaf chunk. This gives the system both global context and fine-grained detail without stuffing everything into the prompt."}, {"question": "In multi-hop RAG, what happens if an error occurs in the first retrieval hop?", "options": ["The system automatically retries with a different embedding model", "The error cascades to all subsequent hops since each hop depends on prior results", "The system falls back to naive RAG automatically", "The error is isolated to that hop and does not affect later hops"], "correct": 1, "explanation": "In multi-hop RAG, each hop formulates a new query based on what was retrieved in previous hops. An error in hop 1 means the wrong information is used to formulate the hop 2 query, causing the error to cascade through all subsequent hops. This is why evaluating retrieval quality at each hop independently is critical."}, {"question": "When is HyDE likely to hurt rather than help retrieval quality?", "options": ["When the query is very long and detailed", "When used for factual verification queries where the LLM may generate plausible but incorrect hypothetical answers", "When the embedding model supports instruction prefixes", "When the document corpus is very small"], "correct": 1, "explanation": "HyDE generates a hypothetical answer that may contain hallucinated facts. If the LLM generates a plausible but wrong answer, retrieval will find documents supporting the wrong answer rather than the correct one. HyDE is best for broad or creative queries, not fact-checking or factual verification."}, {"question": "What is the recommended system architecture for routing between naive and advanced RAG?", "options": ["Always use advanced RAG for every query to maximize quality", "Use a lightweight query complexity classifier to route simple queries to naive RAG and complex queries to advanced RAG", "Let the user choose which RAG mode to use", "Use multi-hop RAG for all queries since it always produces better results"], "correct": 1, "explanation": "A query complexity classifier (lightweight model or rule-based system) routes simple queries to the fast naive RAG path and complex queries to advanced techniques. This avoids wasting cost and latency on easy questions while still handling hard queries properly. Always using advanced RAG would triple costs unnecessarily."}]'></div>
<div class="flashcard-deck" data-deck-id="advanced-rag" data-cards='[{"front": "What is advanced RAG and how does it extend basic RAG?", "back": "Advanced RAG incorporates pre-retrieval optimization (query rewriting, decomposition), improved retrieval (hybrid search, multi-hop), and post-retrieval optimization (reranking, context compression, filtering) to improve relevance and accuracy."}, {"front": "What is Self-RAG and how does it work?", "back": "The model generates reflection tokens to decide whether retrieval is needed, whether retrieved passages are relevant, and whether the generation is supported. It retrieves only when necessary and can reject irrelevant or unsupported information."}, {"front": "How does context compression work in advanced RAG?", "back": "Retrieved chunks are compressed by extracting only the relevant parts, summarizing them, or filtering out irrelevant content. This reduces the prompt size, lowers cost, and focuses the LLM on pertinent information."}, {"front": "What is iterative/multi-hop retrieval?", "back": "Retrieving in multiple rounds where each round refines the query based on information from previous rounds. Useful for complex questions where the answer requires combining information from multiple documents that cannot be retrieved in one step."}, {"front": "What is the role of knowledge graphs in advanced RAG?", "back": "Knowledge graphs provide structured entity relationships that complement unstructured text retrieval. GraphRAG retrieves both text chunks and related graph entities, enabling multi-hop reasoning over structured and unstructured data."}, {"front": "How does LLM-based evaluation work in RAG systems?", "back": "An LLM judge evaluates each component: retrieval relevance, context fidelity (does the context support the answer?), and answer faithfulness. This can be automated with rubric-based scoring and used to trigger retries or fallbacks."}, {"front": "What is FLARE (Forward-Looking Active Retrieval Augmented Generation)?", "back": "The model generates a sentence, then checks if it is uncertain about tokens. If uncertain, it formulates a retrieval query from the partial sentence, retrieves relevant information, and continues generation with the new context."}]'></div>

