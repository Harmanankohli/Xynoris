---
title: Agentic RAG Production Patterns
tags:
  - genai
  - production-patterns
  - agentic-rag-production
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Agentic RAG Production Patterns

## TL;DR

Agentic RAG replaces the fixed retrieve-then-generate pipeline with an agent that decides *whether* to retrieve, *what* to retrieve, *how* to retrieve it, and *whether the results are good enough*. This turns RAG from a blind lookup into an intelligent research process — but it also introduces new failure modes, harder evaluation, and unpredictable latency and cost. Four production patterns have emerged — RAG-as-tool, multi-source RAG, iterative RAG, and RAG + action — and each trades off retrieval accuracy against cost and complexity differently. The key to productionizing agentic RAG is caching, model routing, retrieval budgets, and evaluation metrics that track not just answer quality but retrieval decisions themselves.

## Intuition

Naive RAG is a junior librarian: you ask a question, they grab the first book that looks relevant, open a random page, and read you the answer. If the book's wrong, you get a wrong answer. If the question is complex, they grab one book and call it done.

Agentic RAG is a senior research assistant. They read your question, decide whether they already know the answer or need to look something up. If they need to search, they decide which source to check — a textbook, a journal, the company wiki, or the open web. They read the results, judge whether those sources actually answer the question, and decide whether to search again with a refined query. Sometimes they need to cross-reference two sources. Sometimes the answer is obvious and they skip searching entirely. The catch: this thoughtful process costs more time and money than grabbing the first book.

## What Agentic RAG Is

An agentic RAG system wraps a language model in a decision loop. The LLM acts as the reasoning core — it decides when to call retrieval tools, which tools to call, and whether the retrieved information is sufficient. This is distinct from both naive RAG (always retrieve) and adaptive RAG (router chooses retrieval strategy once). Agentic RAG makes retrieval decisions per-step, per-query, in a loop.

The core loop is simple:

1. **Decide**: Does this query need retrieval? If so, from which source?
2. **Retrieve**: Call the selected retrieval tool.
3. **Grade**: Evaluate whether the retrieved documents answer the query.
4. **Refine or Generate**: If the results are insufficient, formulate a better query and loop back. If sufficient, generate the answer.
5. **Filter**: Apply output guardrails and post-processing.
6. **Cache**: Store the result for similar future queries.

## Production Architecture Patterns

### RAG-as-Tool

The simplest pattern. The agent has a single `search_knowledge_base()` tool and decides whether to call it. This is the default starting point for most agentic RAG systems.

```text
Thought: Does the user need factual information I might not know?
Action: search_knowledge_base("query")
Observation: [retrieved documents]
Thought: I have enough information to answer.
Action: final_answer("...")
```

**When it works**: The agent avoids unnecessary retrievals for simple, known-in-weights questions. A user asking "What's the weather?" skips retrieval entirely. A user asking "What was our Q3 revenue?" triggers a search.

**When it fails**: The agent retrieves from a single source that lacks the right information. No fallback, no multi-source awareness. You get one shot at retrieval.

**Trade-off**: Simplicity vs. coverage. A single tool is easy to build, test, and monitor. But if your knowledge base doesn't have the answer, the agent has no alternatives — it either hallucinates or returns "I don't know."

### Multi-Source RAG Agent

The agent has multiple retrieval tools — `search_docs()`, `search_code()`, `query_database()`, `search_web()` — and decides which to call based on the query. This is the most common production pattern.

```python
tools = {
    "search_docs": Tool("Search internal documentation", fn=search_docs),
    "search_code": Tool("Search code repository", fn=search_code),
    "query_database": Tool("Query structured data (SQL)", fn=query_database),
    "search_web": Tool("Search the public web", fn=search_web),
}
```

The agent might call multiple tools sequentially (search docs first, then query database to confirm) or in parallel (search web and code simultaneously for a technical question).

**Routing heuristics that work in production**:
- Code-related queries → `search_code` + `search_docs`
- Numerical/factual queries → `query_database` + `search_docs`
- Recent events → `search_web`
- Internal policy → `search_docs` only

**Trade-off**: Coverage vs. decision quality. More tools mean the agent can find answers from more sources. But more tools also mean more decisions to get wrong — the agent might call the wrong tool, call too many tools, or miss the right tool entirely.

### Iterative RAG Agent

Retrieve, evaluate, refine, repeat. The agent retrieves documents, grades their relevance, and if the results are insufficient, formulates a better query and retrieves again. This is agentic RAG combined with corrective RAG.

**Common refinement strategies**:
- **Query expansion**: "Q3 revenue 2024" → "Q3 2024 revenue by region" → "Q3 2024 North America revenue"
- **Source switching**: `search_docs("deployment guide")` → `search_code("deploy_config.yaml")`
- **Multi-hop**: "Who founded the company that makes this product?" → retrieve product info → extract company name → retrieve company founder

**Budgets are essential here**. Without a max-iterations limit, a confused agent can loop 15 times, costing $2+ and 60 seconds for a simple question. Set `max_retrievals = 3` and force a best-effort answer after that.

**Trade-off**: Retrieval quality vs. latency. Each iteration adds 2–5 seconds and an LLM call. On the other hand, a single bad retrieval gives a wrong answer fast. Iterative RAG is for queries where correctness matters more than speed.

### RAG + Action Agent

The agent can retrieve information **and** take actions based on that information — send emails, create tickets, update databases, trigger workflows. This is where RAG meets automation.

```text
Query: "Find all open support tickets from enterprise customers and escalate the high-priority ones."
1. search_docs("enterprise support SLA policy") → retrieved
2. query_database("SELECT * FROM tickets WHERE status = 'open' AND tier = 'enterprise'") → 12 tickets
3. For each high-priority ticket: create_jira_ticket(ticket_id, "Escalated")
```

**Production concerns**:
- **Confirmation gates**: Require user confirmation before destructive actions (send email, update DB).
- **Idempotency tokens**: Prevent duplicate actions if the agent retries.
- **Audit logs**: Every action must be traceable to a specific query and agent decision.
- **Rollback plans**: What happens when an action is based on incorrect retrieval?

**Trade-off**: Capability vs. risk. RAG + action is the most powerful pattern — and the most dangerous. A retrieval error cascades into wrong actions that affect real systems.

## Production Flow

```mermaid
flowchart TD
    Q[User Query] --> A{Agent:<br/>retrieve?<br/>which source?}
    A -->|"yes: docs"| RD[search_docs]
    A -->|"yes: code"| RC[search_code]
    A -->|"yes: web"| RW[search_web]
    A -->|"yes: database"| RDB[query_database]
    A -->|"no"| DA[Direct Answer]

    RD --> Grade{Grade<br/>Retrieval<br/>Quality}
    RC --> Grade
    RW --> Grade
    RDB --> Grade

    Grade -->|"pass"| Gen[Generate Answer]
    Grade -->|"fail"| Refine[Refine Query]
    Refine --> A

    Gen --> Filter[Output Filter]
    DA --> Filter

    Filter --> Cache[Cache Result]
    Cache --> Return[Return to User]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Cost and Latency Management

Agentic RAG is more expensive than naive RAG. Every retrieval decision, grading step, and refinement loop adds LLM calls and latency. Here's how to keep it under control.

### Retrieval Caching

Cache the results of retrieval calls so that similar queries don't trigger redundant searches. Two approaches:

- **Exact-match cache**: Hash the query + source key. TTL of 5–60 minutes depending on data freshness.
- **Semantic cache**: Embed the query, find nearby cached queries within a similarity threshold. More useful, but adds an embedding lookup per query.

Cache hit rates of 30–50% are typical in production agentic RAG systems. That's a 30–50% reduction in retrieval latency and cost.

### Speculative Retrieval

Start retrieving while the LLM generates the query rewrite. In a naive loop, the agent writes a refined query, then the retrieval system processes it. Speculative retrieval overlaps these steps:

1. Agent starts generating refined query.
2. In parallel, retrieve results for the original query (cheap, fast).
3. If the refined query arrives and is different, retrieve for it.
4. If the refined query is similar, use the already-fetched results.

This cuts the per-iteration delay by roughly half. The cost: sometimes you retrieve twice (original + refined) when the cache would have sufficed.

### Retrieval Budgets

Set hard limits per session:

| Budget Type | Typical Value | What Happens at Limit |
|---|---|---|
| Max retrievals per query | 3 | Force best-effort answer |
| Max retrieval + LLM cost per session | $0.10 | Fall back to lightweight model |
| Max latency per query | 15s | Return partial results |
| Max tools called per query | 4 | Skip remaining tool calls |

These budgets prevent runaway costs from a single confused query.

### Model Routing for RAG

Different parts of the agentic RAG loop need different levels of intelligence. Route each step to the cheapest model that can handle it:

- **Query rewriting / refinement**: `gpt-4o-mini` or a fine-tuned small model. This task needs basic language understanding, not deep reasoning.
- **Retrieval grading**: `gpt-4o-mini`. A simple binary classification — do these docs answer the question?
- **Final generation**: `gpt-4o`. The expensive model only touches the final synthesis, where reasoning quality matters most.

This pattern cuts cost by 60–80% compared to using the large model for every step. See [Model Routing](model-routing.md) for a deeper treatment.

## Evaluation for Agentic RAG

Standard RAG evaluation metrics (faithfulness, answer relevance, context precision) are necessary but insufficient for agentic RAG. You also need to evaluate the retrieval *decisions*.

### Retrieval Utilization

**What fraction of retrieved documents are actually cited in the answer?**

Low utilization means the agent retrieved unnecessarily. If the agent grabs 8 documents but only uses 2, it wasted 6 retrievals. A healthy system has utilization above 60%.

$$
\text{utilization} = \frac{\text{docs cited}}{\text{docs retrieved}}
$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Utilization measures whether the documents a system pulls are actually used. Picture a librarian pulling 5 books to answer you but only quoting 2. That's 40% utilization — effort wasted hauling 3 unused books. Utilization is the ratio of docs cited (books quoted in the answer) to docs retrieved (books pulled). A high number means the librarian chose well; a low number means they grab too many and ignore most. It's a quick signal of retrieval precision in production RAG.

### Retrieval Decision Quality

**Did the agent correctly decide when to retrieve?**

This is a binary classification problem per query:
- **True positive**: Agent retrieved and retrieval was necessary.
- **False positive**: Agent retrieved but could have answered without retrieval (wasted latency).
- **False negative**: Agent didn't retrieve but hallucinated or gave wrong answer.
- **True negative**: Agent didn't retrieve and answer was correct.

Track the false positive and false negative rates. False negatives are worse — they mean the agent is confidently wrong.

### End-to-End Task Completion

For RAG + action agents, the ultimate metric is whether the task was completed correctly. Intermediate metrics (faithfulness, relevance) are proxies. The real question: did the escalation ticket get created? Was the email sent with the right information?

### Cost per Correct Answer

The most important business metric. If your agentic RAG system costs $0.20 per query but gets 95% correct, and a naive RAG system costs $0.02 per query but gets 80% correct, which is better? It depends on the cost of a wrong answer.

$$
\text{cost per correct answer} = \frac{\text{average cost per query}}{\text{accuracy}}
$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Cost per correct answer prices each successful result, not each attempt. Imagine two vending machines: A costs 0.20 and is right 95% of the time; B costs 0.02 but is right only 80%. Cost per correct answer divides cost per attempt (average cost per query) by accuracy. Machine A yields 0.20 / 0.95 ≈ 0.21 per correctly delivered soda; B yields 0.02 / 0.80 ≈ 0.025 — cheaper per success, but with more wasted attempts. The formula helps you pick the machine that's actually cheaper once mistakes have consequences.

For high-stakes domains (healthcare, finance), paying 10x more for 15% higher accuracy is easily justified. For a chatbot answering HR FAQs, it's not.

## Failure Modes

### Agent retrieves when unnecessary

The agent treats every query as a retrieval problem. "What's 2+2?" triggers a vector search. This wastes latency and cost. **Fix**: Train the agent with examples of queries where retrieval is skipped. Add a system prompt directive: "If you are confident about the answer, do not retrieve."

### Agent doesn't retrieve when it should

The agent answers from parametric knowledge and hallucinates. This is the most dangerous failure mode — the answer sounds confident but is wrong. **Fix**: Lower the confidence threshold for retrieval. Require retrieval for any query involving named entities, numbers, or recent events.

### Agent retrieves from wrong source

The query is about internal deployment procedures, but the agent searches the web instead of the company wiki. **Fix**: Improve source selection prompts and add fallback routing — if the web results are low-quality, automatically try `search_docs`.

### Agent retrieves but ignores results

The agent retrieves relevant documents, then generates an answer that contradicts them. This is generation not being grounded in the retrieved context. **Fix**: Add a grounding check in the output filter. Compare the generated answer against retrieved documents and flag contradictions.

## Code Implementation

```python
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Optional
from openai import OpenAI

client = OpenAI()

# ---------- Cost Tracking ----------

@dataclass
class CostTracker:
    total_cost: float = 0.0
    llm_calls: int = 0
    retrievals: int = 0
    cache_hits: int = 0

    def log_llm(self, model: str, input_tokens: int, output_tokens: int):
        rates = {
            "gpt-4o": (2.50, 10.00),
            "gpt-4o-mini": (0.15, 0.60),
        }
        input_rate, output_rate = rates.get(model, (2.50, 10.00))
        cost = (input_tokens / 1_000_000 * input_rate) + \
               (output_tokens / 1_000_000 * output_rate)
        self.total_cost += cost
        self.llm_calls += 1

    def log_retrieval(self, cached: bool = False):
        self.retrievals += 1
        if cached:
            self.cache_hits += 1

    def summary(self) -> str:
        return (
            f"Cost: ${self.total_cost:.4f} | "
            f"LLM calls: {self.llm_calls} | "
            f"Retrievals: {self.retrievals} | "
            f"Cache hits: {self.cache_hits}"
        )

# ---------- Retrieval Cache ----------

class RetrievalCache:
    def __init__(self, ttl_seconds: int = 3600):
        self.cache: dict[str, dict] = {}
        self.ttl_seconds = ttl_seconds

    def _key(self, query: str, source: str) -> str:
        return hashlib.sha256(f"{source}:{query}".lower().strip().encode()).hexdigest()

    def get(self, query: str, source: str) -> Optional[list[str]]:
        key = self._key(query, source)
        entry = self.cache.get(key)
        if entry and (time.time() - entry["time"]) < self.ttl_seconds:
            return entry["results"]
        return None

    def set(self, query: str, source: str, results: list[str]):
        key = self._key(query, source)
        self.cache[key] = {"results": results, "time": time.time()}

# ---------- Agentic RAG System ----------

class AgenticRAG:
    def __init__(self, max_retrievals: int = 3, cost_limit: float = 0.10):
        self.cache = RetrievalCache()
        self.cost_tracker = CostTracker()
        self.max_retrievals = max_retrievals
        self.cost_limit = cost_limit
        self.sources = {
            "docs": self._search_docs,
            "code": self._search_code,
            "web": self._search_web,
            "database": self._query_database,
        }

    def _llm_call(self, model: str, messages: list, **kwargs) -> str:
        response = client.chat.completions.create(
            model=model, messages=messages, **kwargs
        )
        usage = response.usage
        self.cost_tracker.log_llm(model, usage.prompt_tokens, usage.completion_tokens)
        return response.choices[0].message.content

    def _search_docs(self, query: str) -> list[str]:
        return [f"[Doc] Internal docs result for: {query}"]

    def _search_code(self, query: str) -> list[str]:
        return [f"[Code] Code search result for: {query}"]

    def _search_web(self, query: str) -> list[str]:
        return [f"[Web] Web search result for: {query}"]

    def _query_database(self, query: str) -> list[str]:
        return [f"[DB] SQL query result for: {query}"]

    def _retrieve(self, query: str, source: str) -> list[str]:
        cached = self.cache.get(query, source)
        if cached:
            self.cost_tracker.log_retrieval(cached=True)
            return cached
        results = self.sources[source](query)
        self.cache.set(query, source, results)
        self.cost_tracker.log_retrieval(cached=False)
        return results

    def _decide_action(self, query: str, history: list[str]) -> dict:
        prompt = (
            f"Given the user query: '{query}'\n\n"
            f"Previous retrieval history: {history if history else 'none'}\n\n"
            "Decide what to do. Respond with a JSON object:\n"
            '- {"action": "retrieve", "source": "docs|code|web|database"}\n'
            '- {"action": "direct_answer"}\n'
            '- {"action": "refine", "query": "refined query"} if you need to search differently'
        )
        result = self._llm_call("gpt-4o-mini", [{"role": "user", "content": prompt}],
                                response_format={"type": "json_object"})
        return json.loads(result)

    def _grade_retrieval(self, query: str, docs: list[str]) -> dict:
        context = "\n".join(docs)
        prompt = (
            f"Query: {query}\n\nRetrieved documents:\n{context}\n\n"
            "Do these documents contain enough information to answer the query?\n"
            'Respond with JSON: {"sufficient": true/false, "reason": "..."}'
        )
        result = self._llm_call("gpt-4o-mini", [{"role": "user", "content": prompt}],
                                response_format={"type": "json_object"})
        return json.loads(result)

    def _generate_answer(self, query: str, context: str) -> str:
        return self._llm_call("gpt-4o", [
            {"role": "system", "content": "Answer using only the provided context. "
             "If the context doesn't contain the answer, say so."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuery: {query}"},
        ])

    def _direct_answer(self, query: str) -> str:
        return self._llm_call("gpt-4o-mini", [{"role": "user", "content": query}])

    def run(self, query: str) -> dict:
        history: list[str] = []
        all_docs: list[str] = []
        total_retrievals = 0

        while total_retrievals <= self.max_retrievals:
            if self.cost_tracker.total_cost > self.cost_limit:
                return {
                    "answer": "Cost limit exceeded. Returning partial result.",
                    "cost_summary": self.cost_tracker.summary(),
                }

            decision = self._decide_action(query, history)
            action = decision.get("action")

            if action == "direct_answer":
                answer = self._direct_answer(query)
                return {"answer": answer, "cost_summary": self.cost_tracker.summary()}

            elif action == "refine":
                query = decision.get("query", query)
                history.append(f"refined to: {query}")
                continue

            elif action == "retrieve":
                source = decision.get("source", "docs")
                docs = self._retrieve(query, source)
                history.append(f"retrieved from {source}: {len(docs)} docs")
                all_docs.extend(docs)
                total_retrievals += 1

                grade = self._grade_retrieval(query, all_docs)
                if grade.get("sufficient"):
                    context = "\n".join(all_docs)
                    answer = self._generate_answer(query, context)
                    return {"answer": answer, "cost_summary": self.cost_tracker.summary()}

                if total_retrievals < self.max_retrievals:
                    history.append(f"insufficient: {grade.get('reason', '')}")

        context = "\n".join(all_docs) if all_docs else "No documents retrieved."
        answer = self._generate_answer(query, context)
        return {
            "answer": answer + "\n\n[Note: Best-effort answer after max retrievals]",
            "cost_summary": self.cost_tracker.summary(),
        }
```

## Interview Angle

Interviewers ask about agentic RAG in several ways — expect to discuss architecture decisions, failure modes, and production trade-offs.

**What Interviewers Want to Hear**
- **When to make RAG agentic**: If your queries are diverse, complex, or multi-source, agentic RAG adds real value. If all queries are simple and single-source, naive RAG is cheaper and faster.
- **The cost-accuracy frontier**: Agentic RAG costs 3–10x more than naive RAG but can boost accuracy from 80% to 95% on hard queries. Whether that's worth it depends on the cost of being wrong.
- **Monitoring is harder**: You can't just track retrieval precision — you need to track whether the agent made the right retrieval *decisions*. False negatives (not retrieving when you should) are the most dangerous failure.

**Common question phrasings:**

- "When would you make RAG agentic instead of using a simple retrieve-then-generate pipeline?"
- "Your RAG system retrieves for every query, even simple ones, wasting latency and cost. How do you fix this?"
- "Design a RAG system that can answer questions from internal docs, code, and a SQL database."
- "The agent in your RAG system retrieves documents but then ignores them in its answer. How do you detect and prevent this?"
- "How would you evaluate an agentic RAG system differently from a standard RAG system?"
- "Your multi-source RAG agent keeps searching the web instead of the company wiki. What's wrong and how do you fix it?"
- "What's the budget and caching strategy for a production agentic RAG system handling 10K queries/day?"
- "How do you handle the case where agentic RAG costs $0.15/query but naive RAG costs $0.02/query? When would you still choose agentic?"

## Common Follow-Up Questions

- **Q: How do you prevent the agent from looping forever?**
  A: Hard limits — max retrievals per query (3), max cost per session ($0.10), max latency (15s). At any limit, force a best-effort answer from whatever context exists. These limits are configurable per query type: high-stakes queries get higher budgets.

- **Q: How do you handle retrieval from a source that's temporarily unavailable?**
  A: Timeout each retrieval call (3s default). On failure, the agent logs the error and tries a different source. If all sources fail, fall back to the agent's parametric knowledge with a disclaimer: "I couldn't verify this against our knowledge base."

- **Q: Can you cache agent decisions, not just retrieval results?**
  A: Yes. For queries that follow common patterns (e.g., "What's the policy on X?"), cache the entire decision chain — which sources to query, in what order, with which refinement queries. This is called plan caching or trajectory caching, and it can cut per-query latency by 50–70% for repeated query types.

- **Q: How do you test an agentic RAG system before deploying?**
  A: Build a query-answer test set with annotated ground truth for each step: expected decision (retrieve or direct answer), expected source, expected documents, expected final answer. Simulate the agent's decisions offline before running it live. See [LLM Observability](llm-observability.md) for testing patterns.

- **Q: How does this relate to the agent architectures?**
  A: Agentic RAG typically uses the ReAct pattern — the agent thinks, acts, and observes in a loop. The "RAG-as-tool" pattern is ReAct with a single retrieval tool. Multi-source RAG and iterative RAG are richer ReAct variants. See [Agent Architectures](../agentic-systems/agent-architectures.md) for the full pattern catalog.

## Common Mistakes

- **No max-iterations limit.** An agent that loops 10+ times on a single query burns $0.50+ and takes 40+ seconds. Always set a budget — max retrievals, max cost, or max latency — and enforce it in code, not just in the prompt.
- **Using the large model for every step.** The retrieval decision and grading steps don't need GPT-4o's full reasoning capability. Route them to a small model and save the expensive model for final generation. This cuts cost by 60–80%.
- **Not tracking false negatives.** Most teams monitor retrieval precision (false positives) — did the agent retrieve useful docs? But false negatives are more dangerous: the agent didn't retrieve when it should have, answered confidently, and was wrong. Track both.
- **Treating all sources equally.** A vector search over docs is 50ms. A web search is 500–2000ms. A SQL query can be 100ms or 10s depending on the query. Budget each source differently and prioritize fast sources.
- **No grounding validation.** The agent retrieves relevant docs, then generates an answer that contradicts them. Add an output filter that checks whether the generated answer is supported by the retrieved context.

## Connections

- **→ [Agentic RAG Concept](../rag/agentic-rag.md)**: The conceptual foundation — how agents dynamically decide retrieval strategies.
- **→ [Corrective RAG](../rag/corrective-rag.md)**: Iterative RAG builds on corrective RAG's self-evaluation loop. The key difference is that iterative RAG uses an agent to refine queries, not just retry retrieval.
- **→ [Agent Architectures](../agentic-systems/agent-architectures.md)**: Agentic RAG is typically implemented using the ReAct pattern. The architecture determines how the agent decides, acts, and observes.
- **→ [Model Routing](model-routing.md)**: Route cheap models for retrieval decisions and grading, expensive models for final generation. This is the single biggest cost-reduction lever for agentic RAG.
- **→ [Caching Strategies](caching-strategies.md)**: Retrieval caching and trajectory caching are essential for production agentic RAG. Both are covered in depth there.
- **→ [LLM Observability](llm-observability.md)**: Monitoring agent decisions, retrieval quality, and cost per query requires observability tooling. Trace each agent step as a span with cost and latency annotations.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What distinguishes agentic RAG from naive RAG?",
    "options": [
      "Agentic RAG uses a larger language model",
      "Agentic RAG decides per query whether to retrieve, what to retrieve, and whether results are sufficient — rather than always retrieving",
      "Agentic RAG replaces retrieval with direct LLM knowledge",
      "Agentic RAG only works with vector databases"
    ],
    "correct": 1,
    "explanation": "Naive RAG always retrieves on every query using a fixed strategy. Agentic RAG wraps the retrieval pipeline in an agent loop that decides whether to retrieve, which source to use, and whether the results are sufficient. This adds latency and cost but dramatically improves retrieval quality on complex queries."
  },
  {
    "question": "Which combination of patterns describes iteratively retrieving, grading results, and refining the query?",
    "options": [
      "RAG-as-tool + model routing",
      "Iterative RAG + corrective RAG",
      "Multi-source RAG + caching",
      "RAG + action + speculative retrieval"
    ],
    "correct": 1,
    "explanation": "Iterative RAG retrieves, grades the results, and refines the query if results are insufficient. This is agentic RAG combined with corrective RAG — the self-evaluation loop from corrective RAG with the agent-driven query refinement capability."
  },
  {
    "question": "What is the primary danger when an agentic RAG system has a high false negative rate on retrieval decisions?",
    "options": [
      "It wastes money on unnecessary retrievals",
      "It retrieves from the wrong source",
      "It answers confidently from parametric knowledge without retrieving, leading to hallucinations",
      "It exceeds the latency budget"
    ],
    "correct": 2,
    "explanation": "A false negative means the agent decided not to retrieve when retrieval was necessary. The agent answers from its parametric knowledge, sounds confident, but hallucinates. This is more dangerous than false positives (unnecessary retrievals, which just waste latency and cost) because the error is invisible to the user."
  },
  {
    "question": "What is the single biggest cost-reduction lever for production agentic RAG?",
    "options": [
      "Using a cheaper vector database",
      "Reducing the chunk size of documents",
      "Model routing — using a small model for retrieval decisions and grading, and a large model only for final generation",
      "Increasing the cache TTL to 24 hours"
    ],
    "correct": 2,
    "explanation": "Model routing routes retrieval decisions and grading (which need basic language understanding) to cheap models like gpt-4o-mini, reserving the expensive model for final generation where reasoning quality matters. This cuts total cost by 60-80%. Cheaper vector databases and caching help too, but none come close to the impact of routing 2-3 steps per query to a cheaper model."
  },
  {
    "question": "In the production flow for agentic RAG, what happens after the &#39;Grade Retrieval Quality&#39; step when results are insufficient?",
    "options": [
      "The system returns &#39;I don&#39;t know&#39; to the user",
      "The system refines the query and loops back to the agent decision step",
      "The system falls back to naive RAG",
      "The system caches the failed result and returns a direct answer"
    ],
    "correct": 1,
    "explanation": "When retrieval quality grading finds the results insufficient, the agent refines the query (using a small model) and loops back to decide the next action. This is the iterative RAG loop: retrieve, grade, refine, retrieve again. The loop is bounded by the max-retrievals budget to prevent runaway iterations."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="agentic-rag-production" data-cards='[{"front": "What distinguishes agentic RAG from naive RAG?", "back": "Agentic RAG decides per query whether to retrieve, what to retrieve, and whether results are sufficient — rather than always retrieving. It wraps the retrieval pipeline in an agent loop."}, {"front": "What are the four production patterns for agentic RAG?", "back": "RAG-as-tool (single search tool), multi-source RAG (multiple retrieval tools per source), iterative RAG (retrieve-grade-refine loop), and RAG + action (retrieve + take actions based on results)."}, {"front": "What is the single biggest cost-reduction lever for production agentic RAG?", "back": "Model routing — use a small model for retrieval decisions and grading, and a large model only for final generation. This cuts total cost by 60-80%."}, {"front": "What is the primary danger of a high false negative rate in retrieval decisions?", "back": "The agent answers confidently from parametric knowledge without retrieving, leading to hallucinations. This is more dangerous than false positives (wasted latency) because errors are invisible."}, {"front": "What are the typical budget limits for production agentic RAG?", "back": "Max retrievals per query (3), max retrieval + LLM cost per session ($0.10), max latency per query (15s), max tools called per query (4). Hard limits prevent runaway costs."}, {"front": "What is retrieval utilization and what is a healthy target?", "back": "The fraction of retrieved documents cited in the answer. Healthy systems have utilization above 60%. Low utilization means the agent retrieved unnecessarily."}]'></div>


