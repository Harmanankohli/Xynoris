---
title: Corrective RAG / Self-RAG
tags:
  - genai
  - rag
  - corrective-rag
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Corrective RAG / Self-RAG

## TL;DR

RAG is only as good as its retrieved documents. When retrieval pulls irrelevant or incorrect content, the LLM either hallucinates or gives a bad answer. Corrective RAG adds verification layers — grade retrieval quality before generation, grade answer quality after generation, and fall back to corrective actions (re-retrieve, web search, or refuse) when quality is low. Self-RAG embeds this judgment directly into the LLM via special reflection tokens. The trade-off: each verification step adds latency and cost, applied selectively it catches the worst failures.

???+ eli5 "🧸 Explain Like I'm 5"
    Normal RAG is like a cook who uses whatever the pantry sends without checking. Corrective RAG is a cook who sniffs each ingredient first — if it smells off, they ask for a replacement before cooking. After cooking, they taste-test before serving. If the result still isn't good, they throw it out and try a different recipe. Each check adds time, but it catches bad answers before they reach the customer.

## Intuition

Naive RAG is a cook who uses whatever ingredients are handed to them without checking. If the pantry sends spoiled tomatoes, the dish is ruined. A corrective RAG cook sniffs each tomato first, tests the sauce before serving, and sends back anything that's off.

Self-RAG and CRAG are the two main approaches to building this verification. Self-RAG teaches the LLM to self-assess using special tokens (`[Retrieve]`, `[IsRel]`, `[IsSup]`, `[IsUse]`) — the model checks its own work as it goes. CRAG uses an external retrieval evaluator that classifies each document as Correct, Ambiguous, or Incorrect and triggers the appropriate response.

## How It Works

### Self-RAG (Asai et al. 2023)

Self-RAG trains the LLM to emit four reflection tokens during generation:

| Token | Meaning | Decision |
|-------|---------|----------|
| `[Retrieve]` | Should I retrieve for this? | Yes/No |
| `[IsRel]` | Is the retrieved passage relevant to the query? | Relevant/Irrelevant |
| `[IsSup]` | Does the passage support the generated claim? | Fully/Partially/No |
| `[IsUse]` | Should I use this passage in the final answer? | Useful/Not useful |

The LLM is trained (via reinforcement learning from preference judgments) to emit these tokens at generation time. During inference, the model:

1. Decides whether to retrieve at all (`[Retrieve]`).
2. If yes, retrieves and scores relevance (`[IsRel]`).
3. Generates an answer passage and checks if the retrieved document supports it (`[IsSup]`).
4. Decides whether to include the passage in the final output (`[IsUse]`).

```mermaid
flowchart TD
    Q[Input Query] --> R{Retrieve?}
    R -->|No| G[Generate Direct Answer]
    R -->|Yes| S[Search / Retrieve]
    S --> Rel{IsRel}
    Rel -->|Irrelevant| Skip[Skip Passage]
    Rel -->|Relevant| Gen[Generate Segment]
    Gen --> Sup{IsSup}
    Sup -->|No| Rev[Revise or Skip]
    Sup -->|Yes| Use{IsUse}
    Use -->|Not useful| Skip
    Use -->|Useful| Out[Add to Output]
    Skip --> Next[Next Passage]
    Out --> Next
    Next --> Done[Final Answer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why this matters**: Self-RAG doesn't just check retrieval — it checks the *generated answer* against the retrieved document. This catches the case where the LLM reads the right document but then ignores it to hallucinate.

### CRAG (Corrective RAG, Yan et al. 2024)

CRAG uses a separate retrieval evaluator (typically a cross-encoder reranker) to score each retrieved document against the query. Documents are classified into three buckets:

```text
Score > 0.8 → Correct → use as-is
0.4 < Score < 0.8 → Ambiguous → decompose and refine
Score < 0.4 → Incorrect → web search fallback
```

**Correct path**: Generate answer from the document directly. Standard RAG.

**Ambiguous path**: The document has relevant content but may be incomplete or partially off-topic. CRAG decomposes the query into sub-queries, refines the search for each, and retrieves additional context. This is lightweight multi-hop triggered only when needed.

**Incorrect path**: The document is not relevant to the query. CRAG falls back to web search, retrieves fresh results from the internet, and generates from those. If web search also fails, the system refuses to answer.

```mermaid
flowchart TD
    Q[Query] --> R[Retrieve Documents]
    R --> E[Retrieval Evaluator]
    E -->|Correct (> 0.8)| G1[Generate from Document]
    E -->|Ambiguous (0.4-0.8)| D[Decompose + Refine]
    D --> R2[Re-retrieve]
    R2 --> G2[Generate]
    E -->|Incorrect (< 0.4)| W[Web Search Fallback]
    W -->|Found| G3[Generate from Web]
    W -->|Not found| RFA[Refuse to Answer]
    G1 --> Out[Return Answer]
    G2 --> Out
    G3 --> Out
    RFA --> Out

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Corrective Retrieval Flow

```mermaid
sequenceDiagram
    participant Q as Query
    participant R as Retriever
    participant E as Evaluator
    participant L as LLM
    participant W as Web Search

    Q->>R: Retrieve documents
    R->>E: Score relevance
    alt Score high
        E->>L: Generate answer
        L-->>Q: Response
    else Score medium
        E->>Q: Decompose query
        Q->>R: Re-retrieve
        R->>L: Generate
        L-->>Q: Response
    else Score low
        E->>W: Web fallback
        W-->>L: Fresh results
        L-->>Q: Response
    end
```

### Speculative RAG

A more recent pattern from 2024. Speculative RAG uses two models:

1. **Specialist drafter** (small model): Receives different subsets of retrieved documents in parallel. Each subset produces a draft answer. Since the drafter is small (e.g., 7B parameters), running multiple drafts in parallel is cheap — each draft covers a different document combination.

2. **Generalist verifier** (large model): Receives all drafts and scores each for faithfulness to the retrieved documents. Selects the best one. The verifier only reads the drafts, not the full documents, so its context is small.

```text
Retrieved docs: D1, D2, D3, D4, D5

Drafter (7B):
  Draft A (from D1, D2) → "Answer A"
  Draft B (from D3, D4) → "Answer B"
  Draft C (from D1, D5) → "Answer C"

Verifier (70B):
  "Draft B is most faithful to source documents. Select B."
```

**Why it works**: The verifier doesn't need to process hundreds of pages of context — just a few candidate answers. Running 5 drafts with a 7B model costs roughly the same as 1 generation with a 70B model, and the verifier's job (ranking short drafts) is much easier than generating from scratch.

### Practical Corrective Patterns

You don't need to implement the full Self-RAG or CRAG paper to get value. Three practical patterns:

**1. Retrieval quality scoring via cross-encoder**: Before passing documents to the LLM, score each (query, document) pair with a cross-encoder. If the top-k scores are below a threshold, trigger a fallback.

**2. Answer grounding check**: After the LLM generates, ask a separate LLM (or the same model with a different prompt): "Does the answer contain claims not supported by the retrieved documents?" If yes, regenerate or refuse.

**3. Fallback chain**: Define a cascade of fallback strategies:

```text
Vector Search → if score < 0.65 → BM25 → if still low → Web Search → if still low → "I don't know"
```

Each fallback level adds ~1-2s latency but may salvage a query that would otherwise get a bad answer.

## Trade-offs

Each verification step adds latency and cost:

| Layer | Latency | Cost | Catches |
|-------|---------|------|---------|
| Cross-encoder retrieval scoring | +100ms | +$0.001 | Irrelevant docs |
| Self-RAG reflection tokens | +500ms (training required) | Minimal at inference | Hallucination early |
| CRAG evaluator + decompose | +2-5s | +$0.01-0.03 | Off-topic + ambiguous docs |
| Answer grounding check | +1-2s | +$0.005 | Post-generation hallucination |
| Speculative RAG (5 drafts) | +3-5s (parallel) | +$0.02 | Best-draft selection |

**Apply selectively.** Don't ground-check every "what's the weather" answer. Use a confidence heuristic — if the retrieval score was high ( > 0.9), skip the expensive checks. If it was borderline, run the fallback chain.

## Code Implementation

### Corrective RAG Pipeline with Retrieval Grading

```python
from openai import OpenAI
from sentence_transformers import CrossEncoder
import numpy as np

client = OpenAI()
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def grade_retrieval(query: str, documents: list[str]) -> tuple[list[str], float]:
    """Score documents with cross-encoder. Return docs + mean score."""
    pairs = [(query, doc) for doc in documents]
    scores = reranker.predict(pairs)
    mean_score = float(np.mean(scores))
    return documents, mean_score

def corrective_rag(query: str, documents: list[str]) -> str:
    """Run corrective RAG with fallback chain."""
    # Step 1: Initial retrieval grading
    docs, score = grade_retrieval(query, documents)

    # Step 2: Decision based on score
    if score > 0.8:
        # Correct — generate directly
        return generate_with_context(query, docs)

    elif score > 0.4:
        # Ambiguous — decompose and refine
        return ambiguous_path(query, docs)

    else:
        # Incorrect — web search fallback
        return web_fallback(query)

def ambiguous_path(query: str, docs: list[str]) -> str:
    """Decompose query into sub-questions, re-retrieve for each."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                f"The retrieved documents are partially relevant. "
                f"Break the question into 2-3 specific sub-questions:\n\n"
                f"Query: {query}\n"
                f"Current docs: {docs[:2]}"
            ),
        }],
        temperature=0.0,
    )
    sub_queries = response.choices[0].message.content.strip().split("\n")
    sub_queries = [q.strip() for q in sub_queries if q.strip()]

    # Retrieve for each sub-query (simulated here)
    all_docs = list(docs)
    for sq in sub_queries:
        additional = retrieve_external(sq)
        all_docs.extend(additional)

    # Re-grade
    _, new_score = grade_retrieval(query, all_docs)
    if new_score > 0.7:
        return generate_with_context(query, all_docs)
    return web_fallback(query)

def web_fallback(query: str) -> str:
    """Fall back to web search if document retrieval fails."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": f"Search the web for: {query}",
        }],
        # In practice, this calls a search API tool
    )
    return response.choices[0].message.content

def generate_with_context(query: str, docs: list[str]) -> str:
    """Generate answer from retrieved context."""
    context = "\n\n".join(docs)
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}",
        }],
    )
    return response.choices[0].message.content

def retrieve_external(query: str) -> list[str]:
    """Retrieve from external source. Replace with real search."""
    return ["search result for: " + query]
```

### Answer Grounding Check

```python
def grounding_check(query: str, answer: str, docs: list[str]) -> bool:
    """Verify answer claims are supported by retrieved documents."""
    context = "\n\n".join(docs)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                f"Documents:\n{context}\n\n"
                f"Answer:\n{answer}\n\n"
                f"Does this answer contain claims NOT supported "
                f"by the documents? Answer only YES or NO."
            ),
        }],
        temperature=0.0,
    )
    result = response.choices[0].message.content.strip().upper()
    return result != "YES"
```

### Speculative RAG (Simplified)

```python
def speculative_rag(
    query: str,
    documents: list[str],
    num_drafts: int = 3,
    drafter_model: str = "gpt-4o-mini",
    verifier_model: str = "gpt-4o",
) -> str:
    """Generate multiple draft answers from document subsets, select best."""
    # Step 1: Partition documents into subsets
    np.random.shuffle(documents)
    subsets = np.array_split(documents, num_drafts)
    subsets = [list(s) for s in subsets if len(s) > 0]

    # Step 2: Generate drafts in parallel
    drafts = []
    for subset in subsets:
        context = "\n\n".join(subset)
        response = client.chat.completions.create(
            model=drafter_model,
            messages=[{
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            }],
            temperature=0.3,
        )
        drafts.append(response.choices[0].message.content)

    # Step 3: Verifier scores each draft
    drafts_text = "\n\n---\n\n".join(
        f"Draft {i+1}: {d}" for i, d in enumerate(drafts)
    )
    response = client.chat.completions.create(
        model=verifier_model,
        messages=[{
            "role": "user",
            "content": (
                f"Query: {query}\n\n"
                f"Draft answers from different document subsets:\n{drafts_text}\n\n"
                f"Which draft is most faithful to source documents "
                f"and best answers the query? "
                f"Return only the draft number."
            ),
        }],
        temperature=0.0,
    )
    best_idx = int(response.choices[0].message.content.strip()) - 1
    return drafts[best_idx]
```

## Interview Angle

- **"How does Self-RAG differ from standard RAG?"** — Self-RAG trains the LLM to emit reflection tokens (`[Retrieve]`, `[IsRel]`, `[IsSup]`, `[IsUse]`) that control retrieval and self-assess relevance, support, and usefulness during generation. Standard RAG retrieves blindly for every query and has no self-assessment mechanism.

- **"What's the difference between Self-RAG and CRAG?"** — Self-RAG embeds the evaluator *inside* the LLM through learned tokens. CRAG uses an *external* retrieval evaluator (typically a cross-encoder) to classify documents as Correct, Ambiguous, or Incorrect, with different corrective actions per class. Self-RAG requires fine-tuning; CRAG works with any LLM.

- **"How does Speculative RAG work and why is it efficient?"** — A small specialist model generates multiple draft answers from different document subsets in parallel. A large generalist verifier scores each draft and selects the best. The verifier only reads short drafts, not full documents, so it's fast. Running 5 drafts with a 7B model costs roughly the same as 1 generation with a 70B model.

- **"How do you decide what threshold to use for the retrieval evaluator?"** — Tune it on your validation set. Start with 0.8 for the "correct" threshold and 0.4 for "incorrect." Adjust based on precision-recall trade-off — higher thresholds catch more bad retrievals but trigger more costly fallbacks.

- **"What happens when web search fallback also fails?"** — The system should refuse to answer gracefully. "I don't have enough information to answer that question confidently." A well-designed system also logs the failure for human review.

- **"Can you add a corrective layer to an existing RAG system without retraining?"** — Yes. CRAG requires no model training — it uses an off-the-shelf cross-encoder as the retrieval evaluator. You can add it to any existing RAG pipeline as a middleware step.

## Common Follow-Up Questions

1. How do you train the Self-RAG model with the reflection tokens?
2. What's the latency impact of running both retrieval grading and answer grounding?
3. How do you evaluate whether corrective RAG is actually improving answer quality?
4. How do you handle the case where the LLM disagrees with the evaluator?
5. Can you cascade multiple corrective strategies?

## Common Mistakes

- **Running verification on every query.** If 90% of your retrievals are high-quality, you waste latency and cost checking the 90%. Use a fast pre-filter (retrieval score) to decide whether to run the expensive checks.

- **Using the same LLM for generation and verification.** The generation LLM may be overconfident in its own output. Use a separate model instance or a smaller model for the grounding check to get an independent assessment.

- **Tight thresholds without tuning.** A 0.85 threshold that works on your dev set may trigger fallbacks on 60% of production queries. Tune thresholds on production data and monitor the fallback rate.

- **Ignoring the fallback quality.** A bad web search fallback is worse than a bad generated answer. Measure fallback quality separately. If web results are consistently poor, invest in improving your primary retrieval instead.

- **Speculative RAG with too many drafts.** Each draft burns tokens. If your document set is small ( < 5 documents), the drafts converge to the same answer and the verifier adds no value.

## System Design Angle

Corrective RAG is a safety net, not a primary strategy. Design it as a separate verification microservice that wraps your core RAG pipeline:

```text
Query → Core RAG Pipeline → Corrective Verifier → Fallback Chain → Response
                                ↑                         ↑
                           Retrieval Evaluator     Web Search / Re-retrieve
```

The verifier runs asynchronously where possible. Generate the answer and verify simultaneously — if the verifier completes first with a low score, cancel the generation and trigger the fallback.

**Monitoring**: Track the rate of corrective actions per route (correct vs. ambiguous vs. incorrect). A sudden spike in "incorrect" classifications means your retrieval pipeline or data freshness has degraded. Set alerts on fallback rate.

**Latency budget**: The corrective verifier adds 100-200ms (cross-encoder inference). The answer grounding check adds another 1-2s (one extra LLM call). Design your SLAs around the fallback path latency, not just the happy path.

## Connections

- **→ [Reranking](reranking.md)**: The retrieval evaluator in CRAG is typically a cross-encoder reranker — the same model architecture used for reranking, repurposed for scoring.
- **→ [RAG Fundamentals](rag-fundamentals.md)**: Corrective RAG is a post-retrieval and post-generation enhancement to the standard RAG pipeline.
- **→ [Advanced RAG](advanced-rag.md)**: Multi-hop and ambiguous-path CRAG use similar decomposition techniques as advanced RAG.
- **→ [Hallucination Detection](../guardrails-safety/hallucination-detection.md)**: The answer grounding check is a specific instance of hallucination detection. Corrective RAG uses it as an action trigger, not just a diagnostic.
- **→ [RAG Evaluation](rag-evaluation.md)**: Measure the corrective actions separately — track precision of the evaluator and the quality of fallback answers.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key architectural difference between Self-RAG and CRAG?", "options": ["Self-RAG uses a separate evaluator model; CRAG embeds evaluation in the LLM", "Self-RAG embeds evaluation tokens inside the LLM through training; CRAG uses an external retrieval evaluator like a cross-encoder", "Self-RAG only works with open-source models; CRAG works with any API", "Self-RAG does not retrieve documents at all"], "correct": 1, "explanation": "Self-RAG trains the LLM to emit reflection tokens ([Retrieve], [IsRel], [IsSup], [IsUse]) that control retrieval and self-assess quality during generation. CRAG uses an external evaluator, typically a cross-encoder, to classify each document as Correct, Ambiguous, or Incorrect with different corrective actions per class."}, {"question": "In CRAG, what happens when a retrieved document is classified as Incorrect?", "options": ["The system generates an answer anyway", "The document is skipped and the system falls back to web search", "The document is added to a retry queue for reprocessing", "The query is rejected and the user is asked to rephrase"], "correct": 1, "explanation": "When a document is classified as Incorrect (score below the threshold), CRAG triggers a web search fallback. If web search also fails to find relevant information, the system refuses to answer rather than generating from irrelevant context."}, {"question": "What is the two-model architecture used in Speculative RAG?", "options": ["A generator and a discriminator", "A small specialist drafter that generates multiple candidate answers from document subsets, and a large generalist verifier that selects the most faithful draft", "A retriever and a reranker", "A planner and an executor"], "correct": 1, "explanation": "Speculative RAG uses a small drafter model (e.g., 7B) to produce multiple draft answers from different document subsets in parallel, then a large verifier model (e.g., 70B) scores each draft for faithfulness and selects the best one. The verifier only reads short drafts, not full documents."}, {"question": "When should you skip the answer grounding check?", "options": ["Always — it adds too much latency", "Never — it should always run", "When the retrieval score is high (e.g., > 0.9) and the query is low-stakes", "When the system is under high load"], "correct": 2, "explanation": "Apply verification selectively. If the retrieval score is high, the documents are almost certainly relevant, so the grounding check adds latency with minimal benefit. Low-stakes queries (what time does the store close) don&#39;t justify the extra LLM call."}]'></div>
<div class="flashcard-deck" data-deck-id="corrective-rag" data-cards='[{"front": "What is Corrective RAG (CRAG)?", "back": "A RAG variant that evaluates retrieved documents for relevance before generation. If the retrieval is deemed irrelevant, the system triggers corrective actions: query rewriting and re-retrieval, web search, or knowledge graph lookup."}, {"front": "How does CRAG evaluate retrieval relevance?", "back": "A lightweight relevance evaluator scores each retrieved chunk. If the score is above a threshold, the chunk is used. If below, corrective actions are triggered. If scores are mixed, relevant chunks are kept and the rest trigger corrections."}, {"front": "What corrective actions can CRAG take when retrieval fails?", "back": "Query reformulation with the LLM to generate a better search query, fallback to web search or knowledge graph, decomposition into sub-queries, or returning a default response when no useful information can be found."}, {"front": "How does CRAG handle partially relevant retrieval results?", "back": "Chunks are split into segments, each segment is evaluated independently for relevance. Relevant segments are kept, irrelevant ones are discarded. This fine-grained evaluation prevents partially relevant chunks from polluting the generation."}, {"front": "What is the relationship between CRAG and Self-RAG?", "back": "Both use retrieval evaluation, but differently. CRAG evaluates chunk relevance externally before generation. Self-RAG generates reflection tokens that evaluate both retrieval necessity and passage relevance as part of the generation process."}, {"front": "When is CRAG most beneficial over standard RAG?", "back": "When retrieval quality is unreliable (noisy corpus, domain shift, query ambiguity). CRAG dynamically adapts: when retrieval is good, it proceeds normally; when bad, it recovers with corrective actions rather than failing silently."}]'></div>

