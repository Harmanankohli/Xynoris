---
title: Hybrid Retrieval Architectures
tags:
  - genai
  - structured-grounding
  - retrieval
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Hybrid Retrieval Architectures

## TL;DR

Production retrieval systems rarely use a single grounding paradigm. Hybrid architectures combine vector RAG, text-to-SQL, knowledge graphs, and API calls — routing each query to the right source. Three core patterns: **router** (classify query → send to one source), **fusion** (query all sources → merge results), and **cascading** (try cheapest first → escalate if insufficient). The router is the brain; the sources are the specialists.

**Interview key**: "Design the knowledge infrastructure for an enterprise AI assistant" is a hybrid retrieval question — the answer is identifying which data belongs in which paradigm and how to route queries across them.

???+ eli5 "🧸 Explain Like I'm 5"
    No single retrieval method works best for every question. "Find documents about climate change" suits vector search. "Show all orders over $500 this month" needs SQL. "Who manages the team that owns this codebase?" needs a knowledge graph. A hybrid system is like a hospital switchboard: figure out what kind of question it is, route it to the right specialist, and combine the answers if more than one specialist is needed.

---

## Intuition — The Hospital Switchboard

A hospital has many departments: radiology (imaging), pharmacy (medications), lab (blood work), and billing (payments). When a patient calls, the switchboard operator doesn't send everyone to radiology. They ask what the issue is and route accordingly. Some calls need multiple departments — the operator coordinates.

The hybrid retrieval system is the switchboard. The departments are retrieval sources (vector RAG, SQL, KG, API). The operator is the query router. Multi-department calls are multi-source queries. The quality of the system depends on how well the operator routes and coordinates.

---

## How It Works

### 1. Router Architecture

The simplest hybrid pattern: classify the query and send it to the best source.

```mermaid
flowchart TD
    Q[User Query] → CLS[Query Classifier]
    CLS →|"How many orders?"| SQL[Text-to-SQL]
    CLS →|"What's the refund policy?"| RAG[Vector RAG]
    CLS →|"Who leads Project Alpha?"| KG[Knowledge Graph]
    CLS →|"What's my balance?"| API[API-as-Retrieval]
    SQL → SYN[Answer Synthesis]
    RAG → SYN
    KG → SYN
    API → SYN
    SYN → RESP[Grounded Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The classifier can be:
- **Rule-based**: keyword matching ("how many" → SQL, "who" → KG, "current" → API)
- **LLM-based**: ask the LLM to classify the query intent
- **ML classifier**: trained on labeled routing data (most accurate, needs data)

### 2. Fusion Architecture

Query all sources, merge and rank results, generate from combined context.

```mermaid
flowchart LR
    Q[Query] → VEC[Vector RAG]
    Q → SQL[Text-to-SQL]
    Q → KG[Knowledge Graph]
    Q → API[API Retrieval]
    VEC → MERGE[Result Merger + Ranker]
    SQL → MERGE
    KG → MERGE
    API → MERGE
    MERGE → LLM[LLM Generation]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Fusion is comprehensive but expensive — you pay the latency of the slowest source and the cost of all sources. Best when accuracy matters more than latency.

### 3. Cascading Architecture

Try the cheapest/fastest source first. If confidence is low, escalate to more powerful sources.

```text
Query → Vector RAG (fast, cheap)
  → confidence > threshold? → Generate answer
  → confidence < threshold? → Try text-to-SQL
    → confidence > threshold? → Generate answer
    → confidence < threshold? → Try knowledge graph
      → ... → Generate with best available context
```

Cascading balances cost and quality. Most queries are answered by the first stage; only hard queries escalate.

### 4. Query Decomposition for Multi-Source Queries

Complex queries span multiple sources. Decompose them:

```python
def decompose_and_route(question: str) -> list[dict]:
    """Decompose a complex question into sub-queries routed to appropriate sources."""
    response = llm.generate(
        f"""Break this question into sub-questions, each answerable by one source.
        
Sources: vector_rag (documents), text_to_sql (database), knowledge_graph (relationships), api (real-time)

Question: {question}

Return JSON array of {{"sub_question": "...", "source": "..."}} objects."""
    )
    return json.loads(response)

# Example
# "What's the revenue trend for the team that Project Alpha feeds into?"
# → [
#   {"sub_question": "Which team does Project Alpha feed into?", "source": "knowledge_graph"},
#   {"sub_question": "What is that team's revenue trend?", "source": "text_to_sql"}
# ]
```

### 5. Confidence-Based Fallback

Each source returns a confidence score. If confidence is low, try alternatives:

| Source | Confidence Signal | Low-Confidence Action |
|--------|------------------|----------------------|
| Vector RAG | Retrieval similarity score | Expand search, try different embedding model |
| Text-to-SQL | Execution success + result emptiness | Retry with corrected SQL, try simpler query |
| Knowledge Graph | Entity match rate | Fuzzy match entities, try broader subgraph |
| API | Response status code | Retry, use cache, try alternative API |

---

## Code Implementation

### LLM-Based Query Router

```python
from openai import OpenAI
import json

client = OpenAI()

ROUTER_PROMPT = """You are a query router for an enterprise AI assistant.

Available sources:
- vector_rag: Documents, policies, knowledge base articles. Best for "what is X", "how do I", policy questions.
- text_to_sql: Customer database, orders, analytics. Best for "how many", "what's the average", aggregation queries.
- knowledge_graph: Org structure, project relationships, entity connections. Best for "who manages", "what connects A to B".
- api: Real-time data — account status, inventory, live metrics. Best for "current", "live", "what's my status".

Respond with JSON: {"source": "<source>", "confidence": <0.0-1.0>, "reasoning": "<brief explanation>"}
If the query needs multiple sources, respond with: {"sources": [{"source": "...", "sub_query": "..."}, ...]}"""

def route_query(question: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content": question}
        ],
        response_format={"type": "json_object"},
        temperature=0.0
    )
    return json.loads(response.choices[0].message.content)

# Examples
print(route_query("How many customers churned last quarter?"))
# {"source": "text_to_sql", "confidence": 0.95, "reasoning": "Aggregation query over customer data"}

print(route_query("Who manages the team that built Project Alpha?"))
# {"source": "knowledge_graph", "confidence": 0.9, "reasoning": "Multi-hop relationship query"}

print(route_query("What's the revenue trend for the team that Project Alpha feeds into?"))
# {"sources": [
#   {"source": "knowledge_graph", "sub_query": "Which team does Project Alpha feed into?"},
#   {"source": "text_to_sql", "sub_query": "What is that team's revenue trend?"}
# ]}
```

### Cascading Retrieval with Confidence

```python
def cascading_retrieve(question: str, threshold: float = 0.7) -> tuple[str, str]:
    """Try sources in order of cost. Return (answer, source) once confidence exceeds threshold."""
    
    sources = [
        ("vector_rag", retrieve_from_rag, 0.05),      # cheapest, ~50ms
        ("text_to_sql", retrieve_from_sql, 0.50),      # moderate, ~500ms
        ("knowledge_graph", retrieve_from_kg, 0.30),   # moderate, ~300ms
        ("api", retrieve_from_api, 0.80),              # most expensive, ~1s
    ]
    
    results = []
    for source_name, retrieve_fn, cost in sources:
        try:
            answer, confidence = retrieve_fn(question)
            results.append({"source": source_name, "answer": answer, "confidence": confidence})
            
            if confidence >= threshold:
                return answer, source_name
        except Exception as e:
            results.append({"source": source_name, "error": str(e)})
    
    # No source exceeded threshold — synthesize from all available results
    best = max(results, key=lambda r: r.get("confidence", 0))
    return best.get("answer", "I couldn't find a confident answer."), "fallback"
```

---

## Interview Angle

- **"Design the knowledge infrastructure for an enterprise AI assistant"** — identify data sources (documents, databases, org charts, live systems), map each to a retrieval paradigm, design the routing layer, handle multi-source queries, and specify latency/accuracy tradeoffs.
- **"Router vs. fusion vs. cascading — when do you use each?"** — router for clear intent separation and low latency; fusion for maximum accuracy when latency is acceptable; cascading for cost optimization with quality guarantees.
- **"How do you handle queries that span multiple data sources?"** — query decomposition (break into sub-queries), per-source retrieval, answer fusion with source attribution, and conflict resolution when sources disagree.
- **"How do you train the query router?"** — start with LLM-based classification (zero-shot), collect routing decisions and user feedback, train a lightweight ML classifier for production latency, and continuously evaluate routing accuracy.
- **"What happens when different sources give conflicting information?"** — source priority (authoritative systems win), recency (newer data wins), confidence-weighted fusion, or present the conflict to the user with source attribution.
- **"How do you manage latency budgets across different retrieval sources?"** — set per-source timeouts, use parallel execution for independent sources, cascade for sequential sources, and stream partial results to the user.
- **"How do you evaluate a hybrid retrieval system end-to-end?"** — routing accuracy (did queries go to the right source?), per-source retrieval quality, end-to-end answer correctness, latency budget compliance, and cost per query.
- **"When is a hybrid system over-engineered?"** — when you have one data type (all documents or all structured data), when a single paradigm handles 95% of queries, or when the routing overhead exceeds the retrieval cost savings.

---

## Common Mistakes

- **Building a router before you have multiple sources.** Start with one paradigm. Add hybrid routing only when you genuinely have data that requires different retrieval methods.
- **No fallback when the router is wrong.** The router will misclassify queries. Always have a fallback — try the next-best source, use fusion, or ask for clarification.
- **Ignoring latency budgets.** Fusion architectures that query all sources pay the latency of the slowest one. Set per-source timeouts and total budget caps.
- **No source attribution in responses.** Users need to know where the answer came from. "According to the policy document..." builds trust. Silent sourcing erodes it.
- **Over-engineering the router.** An LLM-based classifier works well for most cases. Don't build a complex ML router until you have thousands of labeled routing examples and a clear accuracy gap.
- **Not handling multi-source queries.** Many real questions span multiple sources. If your system only routes to one source, you'll fail on questions like "What's the revenue for the team that manages Project Alpha?"

---

## Connections

- **→ [RAG Fundamentals](../rag/rag-fundamentals.md)**: Vector RAG is one of the four retrieval sources. Understanding RAG deeply is prerequisite to designing hybrid systems.
- **→ [Tool Use & Function Calling](../agentic-systems/tool-use.md)**: The router and source executors are implemented as tools. Function calling is the mechanism that makes hybrid routing possible.
- **→ [Text-to-SQL](text-to-sql.md)**: Text-to-SQL is the structured data source in a hybrid system. The router sends analytical queries here.
- **→ [Knowledge Graph Grounding](knowledge-graph-grounding.md)**: Knowledge graph is the relationship reasoning source. The router sends multi-hop questions here.
- **→ [API-as-Retrieval](api-as-retrieval.md)**: API retrieval is the real-time data source. The router sends operational and live-data queries here.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "Which hybrid retrieval pattern queries all sources and merges results for maximum accuracy?",
    "options": [
      "Router architecture",
      "Fusion architecture",
      "Cascading architecture",
      "Fallback architecture"
    ],
    "correct": 1,
    "explanation": "Fusion architecture queries all relevant retrieval sources in parallel (or sequentially) and merges the results before generating an answer. This provides comprehensive coverage but pays the latency and cost of all sources. Router sends to one source; cascading tries cheapest first."
  },
  {
    "question": "What is the main advantage of a cascading retrieval architecture over fusion?",
    "options": [
      "Higher accuracy on all queries",
      "Lower average cost and latency by only escalating to expensive sources when cheap ones are insufficient",
      "Simpler implementation",
      "No need for a query classifier"
    ],
    "correct": 1,
    "explanation": "Cascading tries the cheapest and fastest source first (e.g., vector RAG at ~50ms). If confidence is high, it returns immediately. Only queries that fail the confidence threshold escalate to more expensive sources (SQL, KG, API). This keeps average cost and latency low while maintaining quality."
  },
  {
    "question": "How should a hybrid system handle a query that spans multiple data sources, like &#39;What&#39;s the revenue for the team that manages Project Alpha?&#39;",
    "options": [
      "Pick the single most likely source and hope for the best",
      "Decompose the query into sub-queries, route each to the appropriate source, and synthesize the results",
      "Always use fusion and query all sources",
      "Ask the user to split their question into simpler queries"
    ],
    "correct": 1,
    "explanation": "Multi-source queries require decomposition: &#39;Which team manages Project Alpha?&#39; goes to the knowledge graph, and &#39;What is that team&#39;s revenue?&#39; goes to text-to-SQL. The system routes each sub-query independently and synthesizes the final answer from all results."
  },
  {
    "question": "When is a hybrid retrieval system over-engineered?",
    "options": [
      "When you have more than two data sources",
      "When a single retrieval paradigm handles 95%+ of queries, or when you only have one type of data",
      "When you use an LLM-based router",
      "When you implement source attribution"
    ],
    "correct": 1,
    "explanation": "Hybrid systems add complexity (routing, fusion, multi-source evaluation). If vector RAG alone handles 95% of your queries, or if all your data is in one format (all documents or all relational), the overhead of hybrid routing exceeds the benefit. Add hybrid only when you have genuinely different data types requiring different retrieval paradigms."
  },
  {
    "question": "What should happen when different retrieval sources give conflicting information?",
    "options": [
      "Always trust the vector RAG result",
      "Use source priority (authoritative systems win), recency, or present the conflict with attribution to the user",
      "Ignore the conflict and pick the first result",
      "Return an error and refuse to answer"
    ],
    "correct": 1,
    "explanation": "Conflicts need resolution strategy: authoritative systems (APIs, databases) typically override less authoritative ones (documents), newer data overrides older, and in ambiguous cases, presenting the conflict with source attribution lets the user decide. The strategy depends on the domain and trust hierarchy."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="hybrid-retrieval-architectures" data-cards='[{"front": "What are the three core patterns of hybrid retrieval?", "back": "Router (classify query and send to one source), fusion (query all sources and merge results), and cascading (try cheapest first and escalate if insufficient)."}, {"front": "What is the main tradeoff of the fusion architecture?", "back": "Maximum accuracy by querying all sources, but pays the latency of the slowest source and the cost of all sources."}, {"front": "When is a hybrid retrieval system over-engineered?", "back": "When a single paradigm handles 95%+ of queries or you only have one data type. The overhead of hybrid routing exceeds the benefit."}, {"front": "How should a system handle multi-source queries?", "back": "Decompose into sub-queries, route each to the appropriate source, and synthesize the final answer from all results."}, {"front": "What should happen when different sources give conflicting information?", "back": "Use source priority (authoritative systems win), recency, confidence-weighted fusion, or present the conflict with attribution."}, {"front": "How do you train a query router?", "back": "Start with LLM-based zero-shot classification, collect routing feedback, then train a lightweight ML classifier for production."}, {"front": "What is the cascading architecture tradeoff?", "back": "Tries cheapest source first (vector RAG ~50ms). Only hard queries escalate. Optimizes cost while maintaining quality."}]'></div>

