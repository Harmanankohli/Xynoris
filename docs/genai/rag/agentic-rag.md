---
title: Agentic / Adaptive RAG
tags:
  - genai
  - rag
  - agentic-rag
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Agentic / Adaptive RAG

## RAG Decision Flow

```mermaid
flowchart LR
    Query["User Query"] --> Router["Router"]
    Router --> Simple["Simple Lookup"]
    Router --> Multi["Multi-Hop"]
    Router --> Fusion["Fusion / Hybrid"]
    Simple --> Result["Result"]
    Multi --> Result
    Fusion --> Result
    Result --> Check["Check Sufficiency"]
    Check -->|"Not enough"| Router
    Check -->|"Done"| Answer["Final Answer"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

A single retrieval strategy fails on heterogeneous query distributions — simple lookups waste multi-hop cost, and complex questions get shortchanged by single-shot retrieval. Adaptive RAG uses an LLM agent or lightweight router to decide per-query *whether* to retrieve, *which* method to use, *how many* hops to take, and *when to stop*. You trade 2-10x the token cost for the ability to handle anything from a yes/no fact check to a deep research brief in one system.

## Intuition

Think of a help desk with one script for every incoming call. If the script is "search the FAQ, read the top result, answer," it works for "What are your business hours?" but fails on "Our server is down and the error log shows a null pointer in the auth module — what do we do?" You need a triage nurse, not a script.

Adaptive RAG is that triage nurse. A lightweight classifier (or the LLM itself) looks at the query and decides: direct answer (no retrieval needed), single-shot RAG, RAG Fusion (multiple query formulations), multi-hop graph traversal, or full deep research with iterative refinement. Each path has a different cost and latency profile — you only pay for the complexity the query demands.

## How It Works

### Architecture Patterns

Three main patterns for adaptive retrieval routing:

**1. Query Classifier → Route**

A lightweight classifier (or small LLM) categorizes each query. Categories vary by system but a common split is:

| Category | Example | Route |
|----------|---------|-------|
| No retrieval needed | "What's 2+2?" | Direct LLM answer |
| Simple fact | "Who invented the telephone?" | Single-shot RAG (dense + BM25) |
| Moderate | "Compare RAG and fine-tuning for LLMs" | RAG Fusion or multi-hop |
| Complex | "How does dopamine affect Parkinson's motor symptoms and what treatments target that pathway?" | Multi-hop RAG + Graph RAG |
| Deep research | "Summarize all major AI regulation proposals in the EU from 2022-2026" | Deep research agent |

```mermaid
flowchart TD
    Q[User Query] --> C{Query Classifier}
    C -->|No retrieval needed| DA[Direct LLM Answer]
    C -->|Simple fact| SR[Single-Shot RAG]
    C -->|Moderate| RF[RAG Fusion / Multi-Hop]
    C -->|Complex| MG[Multi-Hop + Graph RAG]
    C -->|Deep research| DR[Deep Research Agent]

    SR --> G[Generate Answer]
    RF --> G
    MG --> G
    DR --> G
    DA --> G
    G --> R[Return Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**2. LLM-as-Controller**

Instead of a separate classifier, the LLM itself decides tool calls. The system prompt gives the LLM a set of tools — `search_dense()`, `search_bm25()`, `search_graph()`, `search_web()` — and lets it iterate until satisfied. The LLM decides which tool to call, when to call it, and when to stop.

This is strictly more flexible than a fixed classifier because the LLM can combine tools, backtrack, and adapt mid-stream. The cost is higher (every "thought" burns tokens) and you need good guardrails to prevent infinite loops.

```text
User: "Did the CEO of the company that owns Instagram comment on the EU Digital Services Act?"

LLM thought: I need to find who owns Instagram → Meta/Facebook.
Action: search_dense("who owns Instagram")
Result: Instagram is owned by Meta Platforms Inc.

LLM thought: Now I need the Meta CEO and their DSA comments.
Action: search_web("Mark Zuckerberg EU Digital Services Act comments 2025")
Result: [relevant articles]

LLM thought: I have enough context. Generate answer.
```

**3. Adaptive Retrieval Budget**

Start with the cheapest option that might work. Score confidence. If confidence is below a threshold, escalate. This cascading approach minimizes cost for easy queries while guaranteeing hard queries get the resources they need.

| Level | Method | Cost | Latency | Confidence Trigger |
|-------|--------|------|---------|-------------------|
| 1 | Single-shot dense retrieval | 1 embedding + 1 LLM call | ~2s | Score > 0.85 → return |
| 2 | Hybrid (dense + BM25) | +1 BM25 search | ~2.5s | Score > 0.8 → return |
| 3 | RAG Fusion (3 query variants) | +3 LLM calls + 3 retrievals | ~5s | Score > 0.75 → return |
| 4 | Multi-hop RAG (up to 3 hops) | +2-3 retrieval cycles | ~8s | Always return (max hops) |

### Agentic Query Routing

```mermaid
sequenceDiagram
    participant U as User
    participant C as Classifier
    participant R as Retriever
    participant L as LLM
    participant W as Web Search

    U->>C: Query
    C->>C: Classify complexity
    alt Simple
        C->>R: Single-shot retrieval
        R-->>L: Top docs
        L-->>U: Answer
    else Complex
        C->>L: Multi-hop plan
        L->>R: Iterative retrieval
        R-->>L: Partial results
        L->>W: Web fallback
        W-->>L: Fresh data
        L-->>U: Synthesized answer
    end
```

### RAG Fusion

RAG Fusion replaces one query with many. Take the user's query, ask the LLM to generate 3-5 reformulations, retrieve for each independently, then merge results via Reciprocal Rank Fusion (RRF).

Why this works: different phrasings of the same question surface different relevant documents. "What causes Parkinson's disease?" and "What is the etiology of Parkinson's?" retrieve overlapping but distinct document sets. RRF merges them.

RRF score for a document $d$ across $m$ ranking lists:

$$\text{RRF}(d) = \sum_{i=1}^{m} \frac{1}{k + r_i(d)}$$

<!-- eli5-skip: explained in prose above -->

Where $r_i(d)$ is the rank of document $d$ in the $i$-th result list and $k$ is a smoothing constant (typically 60).

???+ eli5 "🧸 Explain Like I'm 5"
    RAG Fusion runs the query several ways and merges the results, trusting where they agree. Picture three friends each ranking the best pizza places; RRF scores a place by adding a small reward from every list it appears on — ranked #2 earns more than #5, and a list that omits it earns zero. Each place's position in each list is turned into points using a smoothing constant (default 60). A place several friends like, even at different positions, beats one only a single friend ranked top.

| Symbol | Meaning |
|---|---|
| $r_i(d)$ | rank of document $d$ in result list $i$ |
| $m$ | number of query reformulations |
| $k$ | smoothing constant (default 60) |

**Mini-example**: Three query variants retrieve documents. Doc A is ranked #2 in list 1, #5 in list 2, not in list 3. RRF score = 1/(60+2) + 1/(60+5) + 0 = 0.0161 + 0.0154 = 0.0315.

### Deep Research / Agentic Search

At the far end of the adaptive spectrum: 10-30+ retrieval turns, iteratively refining queries, cross-referencing sources, evaluating evidence quality.

**Architecture**:

```mermaid
flowchart TD
    Q[User Question] --> P[Planner]
    P -->|Research Plan| I[Iterative Loop]

    subgraph I[Research Loop]
        R1[Generate Query] --> R2[Retrieve]
        R2 --> R3[Extract Evidence]
        R3 --> R4{Evaluate Coverage}
        R4 -->|Gaps remain| R1
        R4 -->|Sufficient| S[Synthesis]
    end

    S --> C[Answer with Citations]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The key difference from multi-hop RAG: deep research agents backtrack. They don't follow a linear chain — they explore a search tree, abandon dead ends, circle back to promising leads, and cross-reference contradictory sources. This is 3-10x the token cost of standard RAG, but for questions like "What is the evidence for and against the efficacy of psilocybin for treatment-resistant depression?" it's the only approach that produces a defensible answer.

**Trade-off: thoroughness vs. cost.** Deep research is for high-stakes queries where being wrong costs more than spending $2-5 on LLM calls. Don't use it for "what time does the store close."

### Decision Flow

```mermaid
flowchart LR
    Q[Query] --> C{Classify}
    C -->|Direct| A1[Answer]
    C -->|Simple| A2[Single-Shot RAG]
    C -->|Multi-aspect| A3[RAG Fusion]
    C -->|Entity-chain| A4[Multi-Hop RAG]
    C -->|Relational| A5[Graph RAG]
    C -->|Open-ended| A6[Deep Research]
    C -->|Exhausted| A7[Web Search Fallback]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When to Use vs. When Not To

**Use adaptive RAG when** your query distribution is heterogeneous. If your system serves both "what's the refund policy?" and "analyze the Q3 earnings call transcript for forward-looking statements about AI investment," you need adaptive routing.

**Don't bother if** all your queries are the same type. A customer support bot that only answers "track my order" doesn't need query classification — you're paying for complexity you never use. Fixed-pipeline RAG is cheaper, simpler, and easier to debug.

## Cost / Latency Trade-off Analysis

| Method | LLM Calls | Retrieval Calls | Avg Latency | Cost Multiplier | Best For |
|--------|-----------|-----------------|-------------|-----------------|----------|
| Fixed pipeline RAG | 1 | 1 | ~2s | 1x | Homogeneous queries |
| Adaptive (classifier) | 1-5 | 1-5 | 2-10s | 1-4x | Heterogeneous queries |
| RAG Fusion | 4-6 | 3-5 | ~5s | 4-6x | Multi-aspect single questions |
| Deep Research | 10-30+ | 10-30+ | 30-180s | 10-30x | High-stakes research |

The adaptive classifier adds near-zero cost for simple queries (the classifier call is cheap) and scales up only when needed. RAG Fusion and deep research are expensive by design — use them selectively.

## Code Implementation

### Query Complexity Classifier + Router

```python
from openai import OpenAI
from enum import Enum

client = OpenAI()

class QueryComplexity(Enum):
    DIRECT = "direct"
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    DEEP_RESEARCH = "deep_research"

def classify_query(query: str, model: str = "gpt-4o-mini") -> QueryComplexity:
    """Classify query complexity using a cheap LLM."""
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": (
                f"Classify this query into one of:\n"
                f"- direct (no retrieval needed, e.g. simple math, greeting)\n"
                f"- simple (single fact, one document)\n"
                f"- moderate (comparison, multi-aspect, needs 2-3 docs)\n"
                f"- complex (multi-hop reasoning, entity chains)\n"
                f"- deep_research (broad, needs iterative search, 10+ sources)\n\n"
                f"Query: {query}\n\n"
                f"Return only the category name."
            ),
        }],
        temperature=0.0,
    )
    return QueryComplexity(response.choices[0].message.content.strip())

def adaptive_rag(query: str, documents: list[str]) -> str:
    """Route query to appropriate RAG strategy based on complexity."""
    complexity = classify_query(query)

    if complexity == QueryComplexity.DIRECT:
        return client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": query}],
        ).choices[0].message.content

    elif complexity == QueryComplexity.SIMPLE:
        # Single-shot RAG
        return single_shot_rag(query, documents)

    elif complexity == QueryComplexity.MODERATE:
        # RAG Fusion
        return rag_fusion(query, documents)

    elif complexity == QueryComplexity.COMPLEX:
        # Multi-hop RAG
        return multi_hop_rag(query, documents)

    elif complexity == QueryComplexity.DEEP_RESEARCH:
        return deep_research(query, documents)
```

### RAG Fusion — Multi-Query Generation

```python
def rag_fusion(query: str, documents: list[str], num_variants: int = 3) -> str:
    """Generate query variants, retrieve for each, merge via RRF."""
    # Step 1: Generate query reformulations
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                f"Generate {num_variants} different phrasings of this question "
                f"that would retrieve different but relevant documents:\n\n{query}\n\n"
                f"Return one per line."
            ),
        }],
        temperature=0.7,
    )
    variants = [q.strip() for q in response.choices[0].message.content.strip().split("\n") if q.strip()]

    # Step 2: Retrieve for each variant
    all_results = []
    for v in variants:
        results = retrieve(v, documents, top_k=10)
        all_results.append(results)

    # Step 3: Reciprocal Rank Fusion
    k = 60
    doc_scores = {}
    for ranking in all_results:
        for rank, doc_id in enumerate(ranking, start=1):
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + 1 / (k + rank)

    fused = sorted(doc_scores.items(), key=lambda x: -x[1])
    top_docs = [doc_id for doc_id, _ in fused[:5]]

    # Step 4: Generate answer from fused results
    return generate_with_context(query, top_docs)

def retrieve(query: str, documents: list[str], top_k: int = 10) -> list[str]:
    """Dummy retrieval — replace with real embedding search."""
    return documents[:top_k]

def generate_with_context(query: str, docs: list[str]) -> str:
    """Generate answer with retrieved context."""
    context = "\n\n".join(docs)
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}",
        }],
    )
    return response.choices[0].message.content
```

### LLM-as-Controller (Tool Calling)

```python
def llm_controller_rag(query: str, max_iterations: int = 5) -> str:
    """LLM decides which retrieval tools to call."""
    context = ""
    messages = [{"role": "user", "content": query}]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_dense",
                "description": "Search documents using dense embedding similarity",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"}
                }, "required": ["query"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_bm25",
                "description": "Search documents using keyword BM25",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"}
                }, "required": ["query"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "Search the web for up-to-date information",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"}
                }, "required": ["query"]},
            },
        },
    ]

    for _ in range(max_iterations):
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content

        messages.append(msg)
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            args = json.loads(tc.function.arguments)
            result = execute_tool(fn_name, args["query"])
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })

    return "Max iterations reached. Partial result: " + messages[-1]["content"]
```

## Interview Angle

- **"How would you design a RAG system that handles both simple and complex queries efficiently?"** — Adaptive RAG with a query complexity classifier. Route simple queries to single-shot RAG, complex ones to multi-hop or deep research. The key insight is you pay the cost only for queries that need it.

- **"What is RAG Fusion and how does it differ from query expansion?"** — RAG Fusion generates multiple query reformulations, retrieves for each independently, and merges results via Reciprocal Rank Fusion (RRF). Query expansion just adds terms to a single query. RAG Fusion explores different semantic angles; expansion just widens one angle.

- **"How do you decide which retrieval strategy to use per query?"** — Two approaches: (1) a trained classifier that maps query features to strategies, or (2) LLM-as-controller where the model decides tool calls dynamically. The classifier is cheaper; the controller is more flexible.

- **"What's the difference between multi-hop RAG and deep research / agentic search?"** — Multi-hop follows a linear chain; each hop builds on the previous. Deep research explores a tree — it backtracks, abandons dead ends, cross-references sources, and synthesizes evidence. Deep research is 3-10x more expensive but produces defensible, well-cited answers.

- **"When would you use RAG Fusion vs. standard RAG?"** — Use RAG Fusion for questions where different phrasings surface different relevant documents. Comparison questions ("Compare X and Y") benefit most. Don't use it for factoid questions ("What is the capital of France?") — it wastes cost.

## Common Follow-Up Questions

1. How do you train the query complexity classifier?
2. What confidence threshold do you use for the cascading budget approach?
3. How do you measure whether adaptive routing actually improves quality over fixed RAG?
4. How do you prevent the LLM-as-controller from getting stuck in loops?
5. How does RAG Fusion handle redundant documents across query variants?
6. What's the minimum query volume that justifies building adaptive RAG instead of fixed pipeline?

## Common Mistakes

- **Using adaptive RAG for a homogeneous query distribution.** If 95% of your queries are "track my order," the classifier adds cost and latency with zero benefit. Profile your query distribution first.

- **No fallback for misclassification.** A query classified as "simple" that turns out to be complex produces a bad answer. Always have a fallback — if confidence is low after generation, escalate to the next tier.

- **LLM-as-controller without iteration limits.** The LLM will happily call tools forever. Set `max_iterations` and a hard timeout. You need guardrails because the model lacks temporal awareness.

- **RAG Fusion with too many variants.** 3-5 variants is the sweet spot. More than 5 and you hit diminishing returns — the same documents appear in every variant's results, and you're just burning tokens.

## System Design Angle

Adaptive RAG is the retrieval equivalent of a tiered storage system. Hot queries hit a fast cache (direct answer), warm queries hit SSD (single-shot RAG), cold queries hit spinning disk (deep research). Each tier exists to optimize the cost-performance trade-off for a different access pattern.

**Routing infrastructure**: The query classifier should be a separate microservice you can scale independently. Use a cheap model (GPT-4o-mini, or a fine-tuned DistilBERT) for classification. Route results to different retrieval backends based on the classification. Monitor the classification accuracy — a drift of even 2-3% can cascade into degraded user experience.

**Caching strategy**: Cache RAG Fusion query variants — similar queries often produce similar reformulations. For deep research, cache intermediate results so partial research can be reused across related questions.

**Observability**: Log the classification, the chosen route, the latency per stage, and a user feedback signal. Without this, you can't tell if your routing decisions are correct.

## Walkthrough

???+ example "Step 1: Why Adaptive RAG — Heterogeneous Query Distributions"
    A fixed RAG pipeline that uses the same retrieval strategy for every query fails on heterogeneous query distributions. Simple lookups ("what's the refund policy?") waste cost on unnecessary retrieval steps; complex questions ("analyze Q3 earnings for AI investment signals") lack sufficient context. Adaptive RAG routes each query to the appropriate strategy: direct answer for trivial, single-shot RAG for simple facts, RAG Fusion for multi-aspect comparisons, multi-hop for entity chains, and deep research for open-ended investigation. The key insight: you only pay the cost that the query's complexity demands.

??? example "Step 2: Query Classification & Routing"
    Two approaches to decide which strategy to use. **Classifier-based**: a lightweight model (GPT-4o-mini or fine-tuned DistilBERT) categorizes query complexity into 3–5 tiers. Cheap (~10ms for a small model), but the fixed categories may not cover edge cases. **LLM-as-Controller**: the LLM itself decides tool calls dynamically — `search_dense()`, `search_bm25()`, `search_graph()`, `search_web()`. More flexible (can combine tools, backtrack, adapt mid-stream) but costs more tokens per query. The classifier is better for high-volume systems; the controller is better when query diversity is high and quality matters more than cost.

??? example "Step 3: RAG Fusion — Multi-Query Retrieval"
    RAG Fusion generates 3–5 different phrasings of the user's question, retrieves for each independently, and merges results via Reciprocal Rank Fusion (RRF): score(d) = Σ 1/(k + rankᵢ(d)). Different phrasings surface different relevant documents — "What causes Parkinson's?" and "What is the etiology of Parkinson's?" retrieve overlapping but distinct sets. RRF merges them, giving higher scores to documents that rank well across multiple variants. Cost: 3–5x retrieval calls plus 1 LLM call for reformulations. Use for multi-aspect questions where one phrasing might miss relevant documents; skip for simple factoid queries.

??? example "Step 4: LLM-as-Controller — Dynamic Tool Selection"
    In the LLM-as-Controller pattern, the system prompt gives the LLM a set of retrieval tools and lets it iterate. The LLM thinks about what information it needs, calls the appropriate tool, reads the result, and decides whether to call another tool or generate the final answer. This handles complex queries that don't fit any fixed category. Critical guardrails: set max_iterations (5–10), implement a hard timeout, and provide a fallback answer if the loop doesn't converge. The cost is 2–10x standard RAG because every "thought" and tool call burns tokens. Monitor for infinite loops and backtracking waste.

??? example "Step 5: Deep Research Agents — Tree Search, Not Linear Chain"
    Deep research extends multi-hop RAG from a linear chain to a tree search. The agent maintains a research plan, generates queries, retrieves evidence, evaluates coverage, backtracks from dead ends, cross-references contradictory sources, and synthesizes with citations. Typical runtime: 30–180 seconds with 10–30+ retrieval turns and 10–30x the token cost of standard RAG. Use exclusively for high-stakes questions where being wrong costs more than spending $2–5 on LLM calls. Architecture: Planner → iterative research loop (generate query → retrieve → extract evidence → evaluate coverage) → synthesis with citations. Never use for "what time does the store close."

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: Adaptive RAG builds on the naive RAG pipeline — each route is a different RAG variant.
- **→ [Advanced RAG](advanced-rag.md)**: Multi-hop RAG, Graph RAG, and RAPTOR are the individual strategies that adaptive routing selects between.
- **→ [Reranking](reranking.md)**: Apply reranking within each route for better precision before the LLM generates.
- **→ [Retrieval Strategies](retrieval-strategies.md)**: Dense, sparse, and hybrid retrieval are the primitives your controller chooses between.
- **→ [RAG Evaluation](rag-evaluation.md)**: Measure whether adaptive routing improves quality. Evaluate per route, not just aggregate.
- **→ [Cache-Augmented Generation](cache-augmented-generation.md)**: Cache responses for repeated queries to avoid running the classifier + retrieval every time.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What problem does adaptive RAG solve that fixed-pipeline RAG cannot?", "options": ["It reduces the cost of LLM inference by using smaller models", "It dynamically selects retrieval strategy per query based on complexity, avoiding over-fetching for simple queries and under-fetching for complex ones", "It eliminates the need for a vector database entirely", "It replaces the LLM with a rule-based system for all queries"], "correct": 1, "explanation": "Fixed-pipeline RAG uses the same retrieval strategy for every query. Simple queries waste cost on unnecessary retrieval steps; complex queries get insufficient context. Adaptive RAG matches strategy to query complexity."}, {"question": "How does RAG Fusion improve retrieval quality over single-query retrieval?", "options": ["It retrieves more documents from the same query", "It generates multiple query reformulations, retrieves for each independently, and merges results via Reciprocal Rank Fusion to surface documents different phrasings would miss", "It fine-tunes the embedding model on each query before retrieval", "It removes all duplicate documents from the result set"], "correct": 1, "explanation": "Different phrasings of the same question surface different relevant documents. RAG Fusion generates 3-5 variants, retrieves for each, and uses RRF to merge rankings. A document missed by one phrasing may be ranked highly by another."}, {"question": "What is the primary trade-off when using LLM-as-controller instead of a fixed query classifier?", "options": ["LLM-as-controller is cheaper but less accurate", "LLM-as-controller is more flexible and can adapt mid-stream, but costs more per query (more token usage) and risks infinite loops without guardrails", "LLM-as-controller cannot use web search as a tool", "LLM-as-controller works only with a single retrieval strategy"], "correct": 1, "explanation": "LLM-as-controller lets the model decide tool calls dynamically, enabling flexible multi-step reasoning. The trade-off is higher token cost and the risk of unbounded iteration. Always set max iteration limits."}, {"question": "When is adaptive RAG NOT worth implementing?", "options": ["When the query distribution is homogeneous (all queries are the same type)", "When you have more than 10,000 daily queries", "When using an LLM with a context window larger than 128K tokens", "When you already use a reranker in your pipeline"], "correct": 0, "explanation": "If all queries are the same type (e.g., a support bot that only answers track my order), adaptive routing adds cost and complexity with no benefit. Profile your query distribution first."}, {"question": "What is the distinguishing feature of deep research / agentic search compared to multi-hop RAG?", "options": ["Deep research uses a larger LLM", "Deep research explores a search tree with backtracking and cross-referencing, while multi-hop follows a linear chain", "Deep research only works with web search, not document retrieval", "Deep research requires no retrieval at all"], "correct": 1, "explanation": "Multi-hop RAG follows a single chain of reasoning where each hop builds on the previous one. Deep research explores a tree, backtracking from dead ends and cross-referencing contradictory sources. It is 3-10x more expensive but produces more defensible answers."}]'></div>
<div class="flashcard-deck" data-deck-id="agentic-rag" data-cards='[{"front": "What is agentic RAG and how does it differ from standard RAG?", "back": "Agentic RAG uses an LLM agent that dynamically decides when and how to retrieve. Unlike standard RAG which retrieves once per query, the agent can retrieve multiple times, choose tools, and adapt its strategy based on intermediate results."}, {"front": "What tools does an agentic RAG system typically have?", "back": "Search tools (vector search, web search, code interpreter), data extraction tools, reasoning tools (LLM as calculator, summarizer), and write tools (to files, databases). The agent selects tools based on the task requirements."}, {"front": "How does the agent decide when to retrieve in agentic RAG?", "back": "The agent generates a thinking trace and decides whether it has enough information to answer. If not, it formulates a retrieval query, executes the search, reads results, and continues reasoning. It can retrieve multiple times as needed."}, {"front": "What are the failure modes of agentic RAG compared to standard RAG?", "back": "Agents can over-retrieve (wasting tokens and time), follow rabbit holes (chaining retrievals based on irrelevant information), make poor tool choices, or get stuck in loops. Guardrails and budgets are essential."}, {"front": "How does memory work in agentic RAG?", "back": "Short-term memory holds the current conversation and retrieved context. Long-term memory stores past retrievals, user preferences, and learned strategies. Episodic memory records successful retrieval trajectories for reuse."}, {"front": "What is ReAct in the context of agentic RAG?", "back": "ReAct combines reasoning (thinking step-by-step) with acting (retrieving, computing, searching). The agent alternates between reasoning traces and tool calls, building on previous observations to make progress toward the answer."}]'></div>


