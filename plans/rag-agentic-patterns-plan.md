# RAG Patterns & Agentic Patterns — Implementation Plan

> **Purpose:** Close the remaining gaps in EpochZero's RAG and Agentic Systems coverage. The site already has strong foundations (7 RAG pages, 12 agentic-systems pages), but is missing several important RAG families and agentic design patterns that are now standard interview topics and production patterns.
>
> **Estimated new pages:** ~13 new pages + nav/cross-link updates
> **Task ID prefix:** `RAP` (RAG & Agentic Patterns)
> **Dependencies:** All prior plans complete (initial, genai-deep-dive, content-gaps). This plan only adds; it does not refactor existing pages except where cross-links are inserted.

---

## Conventions (read before starting any task)

- **Templates:** Use the templates in `_templates/` at the repo root (`concept-template.md`, `system-design-template.md`). Follow `docs/contributing.md`.
- **Page anatomy (concept pages):** TL;DR → Intuition → Deep dive sections with Mermaid diagrams → Code Implementation (runnable Python) → Interview Angle (5–8 real question phrasings) → Common Mistakes → Connections (cross-links) → Knowledge Check (5-question quiz using the existing quiz widget format from `docs/assets/javascripts/quiz.js`).
- **Math:** MathJax via `pymdownx.arithmatex` — use `$$...$$` / `$...$`. `\boldsymbol` is available.
- **Code blocks:** Every fence must declare a language (the linter enforces this — see `scripts/lint_content.py`).
- **Mermaid diagrams:** Use ` ```mermaid ` fenced code blocks. Escape special characters in node labels (parentheses, quotes, ampersands).
- **Quality gate for every task:** `mkdocs build --strict` passes with zero warnings, and `python scripts/lint_content.py` passes.
- **Nav:** `mkdocs.yml` has exactly 7 top-level tabs. Do NOT add new tabs. All new sections nest inside existing tabs.
- **Tags:** Add appropriate `tags:` frontmatter to every new page (see existing pages for the taxonomy).

### Writing Style (mandatory — read `plans/writing-style-plan.md` and `_templates/STYLE.md` before writing)

All content must match the site's established "Chip Huyen voice." Key rules:

**Voice and tone:**
- Conversational formality — contractions are fine ("it's", "you'll"). Direct second-person for advice ("you can mitigate this with…"), third person for description ("A router typically consists of…"). Knowledgeable but never patronizing.
- Active voice, present tense by default.
- Opinions are stated, then justified: "Semantic caching's value is more dubious — here's why." Never unexplained hedging.
- Sentence length varies deliberately. Short declaratives carry key claims; longer sentences carry the mechanics.

**Explanation technique:**
- Progressive complexity. Start from the simplest version of the idea, add one layer at a time. Name the pattern before the acronym.
- Analogies ground abstractions, stated as equivalences.
- Concrete before abstract — introduce a mechanism with a real scenario or worked mini-example, then generalize.
- Trade-offs get explicit framing: name the trade-off, present both sides fairly, then weigh in with a recommendation and the reason.

**Mathematics (if the page has equations):**
- Plain-English intuition sentence immediately before every display equation.
- One plain-terms sentence immediately after every display equation stating what it means operationally (vary the framing — no stock phrases).
- Every symbol defined at first use, preferably in prose before the equation.
- A worked numeric example after each load-bearing equation showing what the formula does.
- Keep prose-to-math around 70/30 — equations are supporting evidence, not primary content.

**Exemplar pages to study before writing:**
- For RAG pages: match the style of `docs/genai/rag/advanced-rag.md` and `docs/genai/rag/retrieval-strategies.md`.
- For agentic pages: match the style of `docs/genai/agentic-systems/agent-architectures.md` and `docs/genai/agentic-systems/multi-agent-orchestration.md`.

---

## Gap Analysis: What Exists vs. What's Missing

### RAG Coverage

| Pattern Family | Current Coverage | Gap |
|---|---|---|
| Standard (naive) RAG | `rag/rag-fundamentals.md` | ✅ Covered |
| Hybrid (BM25 + dense) RAG | `rag/retrieval-strategies.md` — BM25, dense, hybrid, RRF, ColBERT, SPLADE | ✅ Covered |
| Graph / Knowledge-Graph RAG | `rag/advanced-rag.md` (Graph RAG section) + `structured-grounding/knowledge-graph-grounding.md` (GraphRAG/Microsoft, subgraph retrieval) | ✅ Covered |
| HyDE | `rag/advanced-rag.md` — full section with code | ✅ Covered |
| Query Decomposition / Multi-Hop | `rag/advanced-rag.md` — RAPTOR, multi-hop, query decomposition | ✅ Covered |
| Reranking | `rag/reranking.md` — bi-encoder vs cross-encoder, ColBERT, lost-in-middle | ✅ Covered |
| Multimodal RAG | `multimodal/multimodal-rag.md` — ColPali, OCR vs image RAG, document intelligence | ✅ Covered |
| Chunking Strategies | `rag/chunking-strategies.md` | ✅ Covered |
| Embedding Models | `rag/embedding-models.md` | ✅ Covered |
| Vector Databases | `rag/vector-databases.md` | ✅ Covered |
| **Agentic / Adaptive RAG** | Not covered — agent dynamically decides whether/how to retrieve | ❌ **Missing** |
| **Corrective RAG / Self-RAG** | Not covered — retrieval grading, answer verification, fallback chains | ❌ **Missing** |
| **Speculative RAG** | Not covered — small drafter generates candidate answers from doc subsets, large model verifies | ❌ **Missing** (subsection in corrective-rag or agentic-rag) |
| **RAG Fusion** | Partially covered (RRF in retrieval-strategies) — but multi-query generation + fusion as a named pattern is not | ❌ **Missing** (subsection in agentic-rag) |
| **RAFT (Retrieval-Augmented Fine-Tuning)** | Not covered — fine-tune LLM on domain docs to boost RAG | ❌ **Missing** (subsection in domain-specific-rag) |
| **Cache-Augmented Generation (CAG)** | Not covered — preload entire corpus into long context, no retrieval at query time | ❌ **Missing** (new page) |
| **Deep Research / Agentic Search** | Not covered — 20+ retrieval turns, multi-step evidence synthesis | ❌ **Missing** (subsection in agentic-rag) |
| **Domain-Specific RAG** | Not covered — vertical tuning for legal/medical/finance | ❌ **Missing** |
| **Conversational / Memory-Augmented RAG** | Not covered — multi-turn context, user memory, session state | ❌ **Missing** |
| **Streaming / Real-Time RAG** | Not covered — near-real-time indexing, cache invalidation | ❌ **Missing** |
| **Federated / Privacy-Preserving RAG** | Not covered — distributed retrieval without centralizing data | ❌ **Missing** |
| **RAG Evaluation & Diagnostics** | Not covered — retrieval quality metrics, hallucination detection, end-to-end eval frameworks | ❌ **Missing** |

### Agentic Systems Coverage

| Pattern | Current Coverage | Gap |
|---|---|---|
| ReAct | `agentic-systems/agent-architectures.md` | ✅ Covered |
| Plan-and-Execute | `agentic-systems/agent-architectures.md` | ✅ Covered |
| Supervisor / Delegation | `agentic-systems/agent-architectures.md` + `multi-agent-orchestration.md` | ✅ Covered |
| Deep Agent (Autonomous Loop) | `agentic-systems/agent-architectures.md` | ✅ Covered |
| Multi-Agent (Sequential, Parallel, Hierarchical, Routing, Debate) | `agentic-systems/multi-agent-orchestration.md` | ✅ Covered |
| Tool Use & Function Calling | `agentic-systems/tool-use.md` | ✅ Covered |
| Memory & State | `agentic-systems/memory-and-state.md` + `memory-architectures.md` + `memory-frameworks.md` | ✅ Covered |
| MCP / A2A | 4 dedicated pages | ✅ Covered |
| Computer-Use Agents | `agentic-systems/computer-use-agents.md` | ✅ Covered |
| Coding Agents | `agentic-systems/coding-agents.md` | ✅ Covered |
| Agent Evaluation | `evaluation/agent-evaluation.md` | ✅ Covered |
| **Reflection & Self-Critique Patterns** | Mentioned briefly in Deep Agent — not a first-class pattern page | ❌ **Missing** |
| **Evaluator-Optimizer Pattern** | Not covered — two separate agents (generator + evaluator) in explicit quality loop; distinct from single-agent reflection | ❌ **Missing** (subsection in reflection-patterns) |
| **Prompt Chaining** | Partially covered (Plan-and-Execute, Sequential Pipeline) — but not named as Anthropic's foundational workflow pattern | ❌ **Missing** (subsection in deterministic-workflows) |
| **Human-in-the-Loop Patterns** | Mentioned in passing — no dedicated treatment | ❌ **Missing** |
| **Controlled / Deterministic Workflows** | Not covered — DAG-based, state-machine agents, when NOT to use autonomy | ❌ **Missing** |
| **Agent Safety & Guardrail Patterns** | Scattered mentions — no unified page on budget, permissions, sandboxing, rollback | ❌ **Missing** |
| **Agentic RAG** | The intersection: agents that orchestrate RAG pipelines — not covered as a dedicated pattern | ❌ **Missing** (bridges RAG + Agents sections) |

---

## Phase Structure

```
RAP-0 (placeholders + nav)
 ├── RAP-1 (Advanced RAG Patterns — 8 pages, including CAG)
 ├── RAP-2 (Agentic Patterns — 4 pages)
 ├── RAP-3 (RAG + Agents intersection — 1 page)
 └── RAP-4 (cross-linking, index updates, QA)  ← requires RAP-1..RAP-3
```

Phases RAP-1, RAP-2, and RAP-3 are independent of each other and can be executed by separate agents in parallel once RAP-0 lands.

---

## Phase RAP-0 — Placeholder Files & Navigation

> **Goal:** Create every new file as a placeholder (title + one-line description + `tags:` frontmatter) and wire up `mkdocs.yml` so parallel content agents never touch the nav again.

### RAP-0.1 — Create placeholder files

**Task:** Create all files listed below with valid frontmatter, an H1, and a one-sentence description. No content yet.

```
docs/genai/rag/
├── agentic-rag.md                      # Agent-orchestrated RAG: adaptive retrieval, RAG fusion, deep research
├── corrective-rag.md                   # Self-RAG, corrective RAG, speculative RAG: retrieval grading + answer verification
├── conversational-rag.md               # Multi-turn RAG with session memory and query contextualization
├── domain-specific-rag.md              # Vertical RAG tuning for legal, medical, finance, code; includes RAFT
├── cache-augmented-generation.md       # CAG: preload corpus into long context, no retrieval at query time; RAG vs CAG decision framework
├── streaming-real-time-rag.md          # Near-real-time indexing, incremental updates, cache invalidation
├── federated-privacy-rag.md            # Privacy-preserving and distributed retrieval patterns
└── rag-evaluation.md                   # End-to-end RAG evaluation: retrieval metrics, generation quality, diagnostics

docs/genai/agentic-systems/
├── reflection-patterns.md              # Reflection, self-critique, and iterative refinement patterns
├── human-in-the-loop.md                # Human oversight patterns: approval gates, escalation, active learning
├── deterministic-workflows.md          # Controlled flows: DAG-based, state-machine, and hybrid agent architectures
└── agent-safety-guardrails.md          # Budget control, permission systems, sandboxing, rollback, kill switches

docs/genai/production-patterns/
└── agentic-rag-production.md           # Production patterns for agentic RAG: routing, fallback, evaluation, cost
```

### RAP-0.2 — Update `mkdocs.yml` nav

**Task:** Insert all new pages into the nav at the following positions:

Under `GenAI > RAG:` (after `genai/rag/advanced-rag.md`):
```yaml
      - genai/rag/agentic-rag.md
      - genai/rag/corrective-rag.md
      - genai/rag/conversational-rag.md
      - genai/rag/domain-specific-rag.md
      - genai/rag/cache-augmented-generation.md
      - genai/rag/streaming-real-time-rag.md
      - genai/rag/federated-privacy-rag.md
      - genai/rag/rag-evaluation.md
```

Under `GenAI > Agentic Systems:` (after `genai/agentic-systems/coding-agents.md`):
```yaml
      - genai/agentic-systems/reflection-patterns.md
      - genai/agentic-systems/human-in-the-loop.md
      - genai/agentic-systems/deterministic-workflows.md
      - genai/agentic-systems/agent-safety-guardrails.md
```

Under `GenAI > Production Patterns:` (after `genai/production-patterns/caching-strategies.md`):
```yaml
      - genai/production-patterns/agentic-rag-production.md
```

**Acceptance Criteria:**
- `mkdocs build --strict` passes; every new page appears in the sidebar; still exactly 7 top-level tabs.

**Dependencies:** None.

---

## Phase RAP-1 — Advanced RAG Patterns (8 pages)

> **Goal:** Cover the RAG pattern families missing from the site. Each addresses a distinct failure mode of standard RAG that comes up in interviews and production.

---

### RAP-1.1 — Agentic / Adaptive RAG

**File:** `docs/genai/rag/agentic-rag.md`

**Content requirements:**
- **What it is:** An LLM agent (or router) that dynamically decides the retrieval strategy per query — whether to retrieve at all, which retrieval method to use (dense, sparse, hybrid, graph, web), how many hops to take, and when to stop.
- **Why it matters:** Queries vary wildly in complexity. A simple factual question doesn't need multi-hop graph traversal; a complex analytical question shouldn't use naive single-shot retrieval. Adaptive RAG avoids over-fetching (cost/latency) and under-fetching (quality).
- **Architecture patterns:**
  - **Query classifier → route:** Lightweight classifier (or LLM) categorizes query complexity (simple/moderate/complex/no-retrieval-needed), routes to the appropriate RAG pipeline.
  - **LLM-as-controller:** The LLM itself decides tool calls — `search_dense()`, `search_bm25()`, `search_graph()`, `search_web()` — and iterates until satisfied.
  - **Adaptive retrieval budget:** Start with cheap retrieval; if confidence is low, escalate to more expensive methods (cascading).
- **RAG Fusion (subsection):** Generate multiple reformulations of the user query (3–5 variants), retrieve for each independently, merge results via Reciprocal Rank Fusion (RRF). The key insight: different phrasings of the same question surface different relevant documents. Builds on the RRF coverage in `retrieval-strategies.md` but wraps it in the multi-query generation step. Code: multi-query generator + parallel retrieval + RRF merge.
- **Deep Research / Agentic Search (subsection):** The bleeding edge of agentic RAG — the agent performs 10–30+ retrieval turns, iteratively refining queries, cross-referencing sources, and synthesizing evidence. Models like Gemini Deep Research and Perplexity's deep search operate this way. Architecture: planner decomposes question → iterative retrieval-reasoning loops → evidence accumulation → synthesis with citations. Key difference from multi-hop RAG: the search tree is much deeper (dozens of steps, not 2–3 hops) and the agent can backtrack. Trade-off: 3–10x token cost of standard RAG; quality lift only justified for complex research questions.
- **Decision flow:** Mermaid diagram showing query → classify → route to {direct answer | single-shot RAG | RAG fusion | multi-hop RAG | deep research | graph RAG | web search}.
- **When to use vs. when not to:** Use when query distribution is heterogeneous. Don't bother if all queries are the same type (e.g., FAQ bot with uniform questions).
- **Cost/latency tradeoff analysis:** Table comparing fixed-pipeline RAG vs adaptive RAG vs RAG fusion vs deep research on different query mixes.
- **Code:** Query complexity classifier + router that dispatches to different retrieval functions. Show the LLM-as-controller variant using tool/function calling. Show RAG Fusion multi-query generation.
- **Interview Angle:** "Your RAG system is too slow for simple queries and too shallow for complex ones — how do you fix this?", "Design a RAG system that adapts its retrieval strategy per query.", "When would you NOT use adaptive RAG?", "What is RAG Fusion and when does it help over single-query retrieval?", "How does deep research differ from standard multi-hop RAG?"

**Dependencies:** RAP-0. Cross-link to `advanced-rag.md`, `retrieval-strategies.md`, `agent-architectures.md`, `production-patterns/model-routing.md`.

---

### RAP-1.2 — Corrective RAG / Self-RAG

**File:** `docs/genai/rag/corrective-rag.md`

**Content requirements:**
- **What it is:** A verification layer that grades retrieval quality and/or generated answer quality before returning results. If quality is low, the system triggers corrective actions (re-retrieve, web search fallback, refuse to answer).
- **Self-RAG (Asai et al. 2023):** The LLM learns special reflection tokens (`[Retrieve]`, `[IsRel]`, `[IsSup]`, `[IsUse]`) to decide whether to retrieve and to self-assess relevance, support, and usefulness. Trained end-to-end with critic model.
- **CRAG (Corrective RAG, Yan et al. 2024):** External retrieval evaluator scores documents as {Correct, Ambiguous, Incorrect}. If Incorrect → web search fallback. If Ambiguous → decompose + refine. If Correct → proceed.
- **Speculative RAG (subsection):** A smaller "specialist" drafter model generates multiple candidate answers from different subsets of retrieved documents in parallel. A larger "generalist" verifier model scores each draft for faithfulness and selects the best one. Key advantage: each draft sees a smaller, focused context (reducing position bias and context noise), and the large model only does one verification pass instead of generation from scratch. Trade-off: requires two models; beneficial only when the drafter is much cheaper than the generator and the task benefits from diverse evidence perspectives.
- **Practical corrective patterns (production-friendly):**
  - **Retrieval quality scoring:** Cross-encoder reranker score as a proxy. If top-k max score < threshold → trigger alternative retrieval or web search.
  - **Answer grounding check:** After generation, verify each claim against retrieved passages. Flag unsupported claims.
  - **Confidence calibration:** LLM self-reports confidence; low confidence triggers re-retrieval or human escalation.
  - **Fallback chain:** Vector search → BM25 → web search → "I don't know" (graceful degradation).
- **Mermaid diagram:** Query → Retrieve → Grade retrieval → {pass: Generate → Grade answer → Return | fail: Corrective action → Re-retrieve → ...}
- **Tradeoffs:** Each verification step adds latency and cost. In production, corrective RAG is typically applied selectively (high-stakes queries only) or with lightweight proxies (reranker scores, not full LLM grading).
- **Code:** Corrective RAG pipeline with retrieval grading (cross-encoder score threshold), web search fallback, and answer grounding check.
- **Interview Angle:** "How do you detect and recover from bad retrieval in a RAG system?", "What is Self-RAG and how does it differ from standard RAG?", "Design a RAG system with graceful degradation for a healthcare chatbot.", "When does adding a verification step hurt more than it helps?"

**Dependencies:** RAP-0. Cross-link to `reranking.md`, `rag-fundamentals.md`, `guardrails-safety/hallucination-detection.md`, `rag-evaluation.md` (RAP-1.8).

---

### RAP-1.3 — Conversational / Memory-Augmented RAG

**File:** `docs/genai/rag/conversational-rag.md`

**Content requirements:**
- **Problem:** Standard RAG treats each query independently. In multi-turn conversations, users say "What about that company's revenue?" — "that company" is undefined without conversation history. Standard RAG retrieves garbage for anaphoric queries.
- **Query contextualization:** Before retrieval, rewrite the user's query to be self-contained by incorporating conversation history. "What about their revenue?" + context="We were discussing Apple" → "What is Apple's revenue?"
  - **Standalone question rewriter:** Prompt the LLM to rewrite the query as a standalone question. Simple, effective, adds one LLM call.
  - **LLM-based contextualization:** Append the last N turns as context to the retrieval query (cheaper but noisier).
- **Session memory for RAG:**
  - **Short-term:** Sliding window of recent turns → used for contextualization.
  - **Medium-term:** Summarized conversation so far → appended to the generation prompt.
  - **Long-term (user memory):** User preferences, prior interactions stored in a vector store → retrieved alongside document chunks for personalization.
- **Memory-augmented retrieval:** Retrieve from two sources in parallel: (1) document corpus and (2) user memory store. Merge results.
- **Architecture patterns:**
  - Simple: History → Rewrite query → RAG → Generate (with history in system prompt).
  - Advanced: History → Rewrite + Retrieve from memory → Merge with doc retrieval → Generate.
- **Pitfalls:** History context window overflow, topic drift (conversation shifts topic but retrieval still anchored to old context), memory staleness.
- **Code:** Conversational RAG with query rewriting and session memory. Show the rewriter prompt and the dual-retrieval merge.
- **Interview Angle:** "How do you handle multi-turn conversations in a RAG system?", "The user asks a follow-up question with a pronoun reference — how does your RAG system resolve it?", "Design a personalized RAG system that remembers user preferences across sessions."

**Dependencies:** RAP-0. Cross-link to `agentic-systems/memory-and-state.md`, `agentic-systems/memory-architectures.md`, `rag-fundamentals.md`, `production-patterns/caching-strategies.md`.

---

### RAP-1.4 — Domain-Specific RAG

**File:** `docs/genai/rag/domain-specific-rag.md`

**Content requirements:**
- **Why domain-specific tuning matters:** General-purpose RAG with off-the-shelf embeddings and generic chunking performs poorly on specialized corpora. Legal documents have different structure than medical records; code has different semantics than prose.
- **Vertical-specific patterns:**
  - **Legal RAG:** Hierarchical document structure (statute → section → subsection), citation linking, temporal versioning (which version of the law was in effect?), jurisdictional filtering, precise quote attribution required.
  - **Medical RAG:** Terminology normalization (SNOMED, ICD codes), evidence grading (RCT > case study > expert opinion), patient safety guardrails (always recommend consulting a physician), drug interaction awareness.
  - **Financial RAG:** Tabular data extraction (10-K, earnings calls), temporal queries ("Q3 2024 revenue"), numerical precision requirements, regulatory disclaimers, real-time market data integration.
  - **Code RAG:** AST-aware chunking (by function/class, not arbitrary token windows), language-specific embeddings, dependency resolution, repository-level context, API documentation structure.
- **Tuning levers:**
  - **Embedding model:** Fine-tune on domain corpus (contrastive learning with domain-specific hard negatives) or use domain-specific models (PubMedBERT, Legal-BERT, CodeBERT).
  - **Chunking strategy:** Domain-aware chunking — by legal section, by clinical note section (HPI, A&P, Labs), by function/class for code.
  - **Metadata filtering:** Date ranges, document type, jurisdiction, department, language.
  - **Prompt engineering:** Domain-specific system prompts with format requirements, citation styles, disclaimer language.
  - **RAFT — Retrieval-Augmented Fine-Tuning (subsection):** Fine-tune the LLM itself on domain-specific documents mixed with retrieval results, teaching it to extract answers from retrieved context and ignore distractor documents. The key insight: if the model can "learn" the documents during training, it performs significantly better when retrieving them at inference time. RAFT trains on a mix of "oracle" documents (containing the answer) and "distractor" documents (irrelevant) so the model learns to distinguish relevant from irrelevant context. Bridges the RAG-vs-fine-tuning divide — you do both. Trade-off: requires fine-tuning infrastructure and domain data; best for stable, bounded domains. Cross-link to `genai/comparisons/rag-vs-fine-tuning.md`.
  - **Evaluation:** Domain-specific eval sets with expert-annotated relevance judgments.
- **Table:** Vertical × tuning lever matrix showing which levers matter most per domain.
- **Code:** Example of domain-aware chunking for legal documents (section-based) and code (AST-based using tree-sitter).
- **Interview Angle:** "How would you build a RAG system for a law firm?", "What changes when you move RAG from a general knowledge base to medical literature?", "How do you evaluate RAG quality in a domain where you're not an expert?"

**Dependencies:** RAP-0. Cross-link to `chunking-strategies.md`, `embedding-models.md`, `genai/comparisons/rag-vs-fine-tuning.md`, `rag-evaluation.md` (RAP-1.8).

---

### RAP-1.5 — Cache-Augmented Generation (CAG)

**File:** `docs/genai/rag/cache-augmented-generation.md`

**Content requirements:**
- **What it is:** Instead of retrieving relevant chunks per query, CAG preloads the entire reference corpus (or a large subset) into the LLM's context window at session start. The model answers every subsequent query from this cached context with no retrieval step at all. It leverages long-context models (128K–1M+ tokens) with provider-level prompt caching (Anthropic, Google) to make this economical.
- **How it works:** Curate the reference corpus → precompute the KV-cache for the full corpus as a system prompt → at query time, append the user question to the cached prompt → the model answers directly. No embedding, no vector DB, no retrieval.
- **CAG vs. RAG — decision framework:**
  - **Corpus size:** CAG works when the corpus fits in the context window (up to ~1M tokens ≈ ~750K words for current models). RAG is needed for larger corpora.
  - **Corpus stability:** CAG is ideal for stable, slowly-changing corpora (product docs, policies, code libraries). RAG is better for fast-changing data (news, logs).
  - **Query volume:** CAG amortizes the upfront caching cost over many queries. For one-off queries, RAG is cheaper.
  - **Precision requirement:** CAG gives the model access to everything — no retrieval misses. But the model may suffer from "lost in the middle" effects on very long contexts.
  - **Infrastructure complexity:** CAG is dramatically simpler — no vector DB, no embedding pipeline, no chunking. Just a long prompt.
- **Comparison table:** RAG vs CAG on dimensions of corpus size limit, latency, infrastructure complexity, retrieval miss risk, cost profile, freshness handling.
- **When CAG wins:** Internal knowledge bases < 500 pages, stable documentation, FAQ systems, compliance/policy Q&A, code repository context.
- **When RAG wins:** Corpora exceeding context window limits, rapidly changing data, need for source-level attribution, multiple data sources, cost-sensitive high-volume applications.
- **Hybrid CAG + RAG:** Preload high-priority documents via CAG; use RAG for the long tail. Route based on query type.
- **Prompt caching economics:** Show the math — Anthropic prompt caching pricing, cache hit rates, break-even analysis vs. RAG with vector DB hosting.
- **Limitations:** Context window limits, lost-in-the-middle problem at scale, cannot handle truly large corpora, cache invalidation when corpus updates.
- **Code:** CAG implementation using Anthropic prompt caching API. Show the corpus preloading, caching, and query pattern. Compare latency and cost against equivalent RAG setup.
- **Interview Angle:** "When would you use long-context models instead of RAG?", "Your knowledge base has 200 pages of product documentation — do you need a vector database?", "What are the limitations of just stuffing everything into the context window?", "Compare RAG vs CAG — when does each approach win?", "How does prompt caching change the economics of long-context approaches?"

**Dependencies:** RAP-0. Cross-link to `rag-fundamentals.md`, `genai/comparisons/rag-vs-fine-tuning.md`, `genai/llm-internals/context-windows.md`, `genai/llm-internals/kv-cache.md`, `production-patterns/caching-strategies.md`.

---

### RAP-1.6 — Streaming / Real-Time RAG

**File:** `docs/genai/rag/streaming-real-time-rag.md`

**Content requirements:**
- **Problem:** Standard RAG assumes a static corpus that's batch-indexed. But many use cases need near-real-time data: news, support tickets, log analysis, social media monitoring, financial data.
- **Incremental indexing:**
  - **Change Data Capture (CDC):** Listen to database/CMS change events → chunk → embed → upsert into vector DB. Latency: seconds to minutes.
  - **Streaming pipelines:** Kafka/Pulsar → embedding service → vector DB write. Batch vs micro-batch vs per-event tradeoffs.
  - **Webhook-driven:** Source system pushes updates → processing queue → embed → index.
- **Index freshness vs. consistency:**
  - **Eventual consistency:** Vector DB may serve stale results during index updates. Acceptable for most use cases.
  - **Read-after-write consistency:** Required for regulated domains. Solutions: versioned indexes, read-your-writes guarantees.
  - **Index versioning:** Blue-green index deployment for bulk updates.
- **Cache invalidation:**
  - **TTL-based:** Cached RAG responses expire after N minutes. Simple but wasteful.
  - **Event-driven invalidation:** When a source document changes, invalidate all cached responses that used that document. Requires tracking provenance.
  - **Hybrid:** Short TTL for time-sensitive content, long TTL for stable content.
- **Real-time retrieval augmentation:**
  - **Hot/cold architecture:** Recent data in a fast, small index; historical data in a large, slower index. Query both, merge results.
  - **Time-weighted retrieval:** Boost recency in retrieval scoring: $\text{score}(d) = \text{relevance}(d) \cdot e^{-\lambda \cdot \text{age}(d)}$.
- **Use cases:** News aggregation, customer support (new tickets reference new product features), incident response (logs streaming in), financial analysis.
- **Mermaid diagram:** Source systems → CDC/webhooks → processing queue → embed → vector DB → query layer with cache.
- **Code:** Incremental indexing pipeline with change detection, time-weighted retrieval scoring.
- **Interview Angle:** "How would you keep a RAG system up to date when the underlying data changes hourly?", "Design a RAG system for a news organization that needs to answer questions about events from the last hour.", "What happens to cached RAG responses when the source documents change?"

**Dependencies:** RAP-0. Cross-link to `vector-databases.md`, `production-patterns/caching-strategies.md`, `production-patterns/streaming-architecture.md`.

---

### RAP-1.7 — Federated / Privacy-Preserving RAG

**File:** `docs/genai/rag/federated-privacy-rag.md`

**Content requirements:**
- **Problem:** Sensitive data (patient records, financial data, classified documents) cannot be centralized into a single vector store. But users need to query across data silos.
- **Federated retrieval patterns:**
  - **Query fan-out:** Send the query to multiple siloed retrieval systems, merge results at the application layer. Each silo retains data sovereignty.
  - **Federated embedding:** Each silo embeds its own data locally. Query embeddings are sent to each silo; only relevance scores (not documents) cross boundaries initially. Documents are fetched only for top-k results, subject to access control.
  - **Hub-and-spoke:** Central query router fans out to department/region-specific RAG instances. Each spoke has its own vector DB, embedding model, and access policies.
- **Privacy techniques for RAG:**
  - **Differential privacy for embeddings:** Add calibrated noise to embeddings before indexing to prevent membership inference. Tradeoff: noise degrades retrieval quality.
  - **Secure retrieval:** Use secure multi-party computation or homomorphic encryption for retrieval (research-stage, not production-ready for most teams).
  - **PII redaction pipeline:** Before indexing, run NER to detect and redact PII. At generation time, redact PII from LLM output. Defense in depth.
  - **Access control at retrieval time:** Metadata filtering by user role/department/clearance level. The vector DB must enforce ACLs.
- **Architecture patterns:**
  - **Per-tenant isolation:** Each tenant has its own vector DB namespace or collection. No cross-tenant retrieval possible.
  - **Row-level security:** Single vector DB, but each document has ACL metadata. Query filters by user permissions.
  - **Encrypted retrieval:** Embeddings encrypted at rest; decrypted only in a trusted execution environment during retrieval.
- **Regulatory considerations:** GDPR right to deletion (must be able to delete embeddings for a specific document), HIPAA (PHI in embeddings is still PHI), data residency (embeddings must stay in the same jurisdiction as source data).
- **Mermaid diagram:** User query → Auth/ACL check → Fan-out to siloed vector DBs → Merge with access filtering → LLM generation with redaction.
- **Code:** Federated retrieval with query fan-out to multiple vector stores, result merging with access control filtering.
- **Interview Angle:** "How would you build a RAG system for a hospital network where patient data can't leave each hospital's systems?", "How do you handle GDPR right-to-deletion for documents that have been embedded in a vector database?", "What are the privacy risks of storing document embeddings?"

**Dependencies:** RAP-0. Cross-link to `ml-fundamentals/privacy-preserving-ml.md`, `vector-databases.md`, `ml-system-design/infrastructure/privacy-and-compliance.md`.

---

### RAP-1.8 — RAG Evaluation & Diagnostics

**File:** `docs/genai/rag/rag-evaluation.md`

**Content requirements:**
- **Why RAG evaluation is hard:** Two coupled components (retriever + generator) with no single end-to-end metric. Improving retrieval can degrade generation and vice versa.
- **Retrieval evaluation:**
  - **Metrics:** Recall@k, Precision@k, MRR (Mean Reciprocal Rank), NDCG, Hit Rate. When each matters.
  - **Building eval sets:** Human-annotated query-document relevance pairs. Synthetic eval sets from LLM-generated questions (seed document → generate question → verify).
  - **Retrieval diagnostics:** "Why did retrieval fail?" — embedding similarity distribution analysis, chunk quality inspection, metadata filtering debugging.
- **Generation evaluation:**
  - **Faithfulness / Groundedness:** Does the answer only contain information from retrieved documents? Metric: fraction of claims supported by passages.
  - **Answer relevance:** Does the answer address the question? Metric: LLM-as-judge scoring.
  - **Completeness:** Does the answer cover all aspects of the question? Metric: checklist coverage.
  - **Hallucination detection:** Claims in the answer not present in any retrieved document. Detection: NLI-based, LLM-based.
- **End-to-end evaluation:**
  - **Answer correctness:** Compare against gold-standard answers (exact match, F1, LLM-as-judge).
  - **RAGAS framework:** Faithfulness, Answer Relevancy, Context Precision, Context Recall — the four RAGAS metrics explained with formulas.
  - **Human evaluation:** When and how to run human evals (pairwise comparison, Likert scale, error categorization).
- **Evaluation frameworks & tools:** RAGAS, DeepEval, LangSmith evaluators, custom eval harnesses. Comparison table.
- **Diagnostic patterns:**
  - **Component isolation:** Test retriever and generator independently to identify which is failing.
  - **Error taxonomy:** Retrieval miss (relevant doc not retrieved), retrieval noise (irrelevant docs retrieved), generation hallucination (answer not grounded), generation incompleteness (answer misses information from retrieved docs).
  - **Regression testing:** Track eval metrics per commit/deployment. Alert on degradation.
- **Mermaid diagram:** Eval pipeline: Test queries → Retriever → Retrieved docs + Relevance labels → Generator → Answer + Gold standard → Metrics dashboard.
- **Code:** Implement faithfulness scoring (NLI-based) and RAGAS-style context precision. Show eval harness structure.
- **Interview Angle:** "How do you evaluate a RAG system end-to-end?", "Your RAG system is hallucinating — how do you diagnose whether it's a retrieval problem or a generation problem?", "What is RAGAS and what does each metric measure?", "How do you build an evaluation dataset for a new RAG use case?"

**Dependencies:** RAP-0. Cross-link to `rag-fundamentals.md`, `guardrails-safety/hallucination-detection.md`, `genai/evaluation/llm-evaluation-frameworks.md`, `nlp/evaluation/llm-as-judge.md`.

---

## Phase RAP-2 — Agentic Patterns (5 pages)

> **Goal:** Cover the agentic design patterns that are mentioned in passing in existing pages but lack dedicated, interview-ready treatment.

---

### RAP-2.1 — Reflection & Self-Critique Patterns

**File:** `docs/genai/agentic-systems/reflection-patterns.md`

**Content requirements:**
- **What it is:** The agent reviews its own output and iteratively improves it before finalizing. Distinct from "just generate" — the agent explicitly evaluates quality and revises.
- **Pattern taxonomy:**
  - **Simple reflection:** Generate → Self-evaluate ("Is this correct? Is this complete? Rate 1-5.") → Revise if needed → Output. Single feedback loop.
  - **Critique-revise loop:** Generate → Separate critic prompt evaluates against criteria → Revise based on critique → Re-evaluate → Iterate until satisfied or max iterations.
  - **Evaluator-Optimizer (Anthropic pattern — subsection):** Distinct from single-agent reflection. Two explicitly separated agents: a **generator** that produces output and an **evaluator** that scores it against predefined criteria. The generator revises based on evaluator feedback in a loop. The critical difference from simple reflection: the evaluator has its own specialized prompt, criteria rubric, and scoring system — it's not the same model "reflecting" on its own work. This separation prevents the rubber-stamping problem where a model approves its own output. When the evaluator is a different (often smaller, specialized) model, cost is lower too. Use when: quality criteria are well-defined and measurable (code correctness, factual accuracy, format compliance). The evaluator can be an LLM, a classifier, a rule-based checker, or even unit tests.
  - **Multi-perspective critique:** Generate → Evaluate from multiple angles (correctness, completeness, tone, safety) with separate prompts → Synthesize feedback → Revise.
  - **Debate / adversarial self-play:** Two LLM "personas" argue for and against the answer. The debater tries to find flaws; the defender tries to justify. Converge on a stronger answer.
  - **Constitutional AI pattern:** Generate → Check against a set of principles/rules → Revise to comply → Output. (Link to `genai/synthetic-data/self-improvement.md`.)
- **When reflection helps vs. hurts:**
  - **Helps:** Writing tasks, code generation (can run tests), analysis (can check logic), any task with verifiable quality criteria.
  - **Hurts:** Simple factual questions (reflection adds latency for no quality gain), when the model doesn't have the knowledge to self-correct (reflection just adds confident-sounding wrong answers).
  - **Self-correction paradox:** LLMs often make answers *worse* when asked to reflect without external grounding. Reflection works best when combined with tool use (run tests, check facts, compute results).
- **Implementation patterns:**
  - Separate system prompts for generator and critic (avoid the model rubber-stamping its own work).
  - Structured critique output (JSON with scores per dimension) for programmatic decision-making.
  - Max iteration limits to prevent infinite loops.
  - Escalation: if quality doesn't improve after N iterations, escalate to human or more capable model.
- **Mermaid diagram:** Generate → Critique (with criteria checklist) → Score > threshold? → {Yes: Output | No: Revise → re-enter loop}
- **Code:** Critique-revise loop for code generation with test execution as the grounding signal. Show the generator prompt, critic prompt, and iteration logic.
- **Interview Angle:** "How does reflection improve agent output quality?", "When does self-correction make outputs worse?", "Design a writing agent that iteratively improves a draft.", "How would you implement a code review agent that critiques its own code?"

**Dependencies:** RAP-0. Cross-link to `agent-architectures.md` (Deep Agent), `multi-agent-orchestration.md` (debate pattern), `genai/reasoning/test-time-compute.md`.

---

### RAP-2.2 — Human-in-the-Loop Patterns

**File:** `docs/genai/agentic-systems/human-in-the-loop.md`

**Content requirements:**
- **Why HITL matters:** Agents make mistakes that are expensive or irreversible (sending emails, deleting data, making purchases, medical recommendations). HITL patterns let agents operate autonomously on safe tasks while pausing for human approval on risky ones.
- **Pattern taxonomy:**
  - **Approval gates:** Agent proposes an action → human approves/rejects/modifies → agent proceeds. Used for high-stakes actions (financial transactions, customer communications, code deployment).
  - **Confidence-based escalation:** Agent executes autonomously when confidence > threshold. Below threshold, escalates to human. Threshold tuned per action risk level.
  - **Review queues:** Agent processes a batch of items, flags uncertain ones for human review. Human reviews the queue. Common in content moderation, data labeling, document processing.
  - **Active learning loop:** Agent identifies examples it's least confident about → sends to human for labeling → uses labels to improve (fine-tune or update prompts) → repeat. Continuously improving agent.
  - **Interrupt and override:** Human can interrupt a running agent at any time, override a decision, and the agent resumes from the corrected state. Requires good state management.
  - **Tiered autonomy:** Different trust levels for different action types. Level 0: human does it. Level 1: agent proposes, human approves. Level 2: agent does it, human is notified. Level 3: fully autonomous. Promote actions to higher levels as trust is established.
- **Implementation concerns:**
  - **Async workflows:** Human review is slow (minutes to hours). The agent must be able to pause, serialize state, and resume later.
  - **Context preservation:** When a human reviewer looks at a flagged item, they need full context (agent reasoning, retrieved documents, confidence scores). Don't just show the action — show why.
  - **Feedback loops:** Human corrections should improve the system over time (logged, analyzed, used for fine-tuning or prompt updates).
  - **SLA management:** Track how long items sit in review queues. Alert if queue backlog grows.
- **Mermaid diagram:** Action classification → Risk assessment → {Low risk: auto-execute | Medium risk: execute + notify | High risk: pause + request approval} → Human decision → Resume.
- **Code:** Approval gate implementation with async state persistence. Show the tiered autonomy config and the escalation logic.
- **Interview Angle:** "How do you decide which agent actions need human approval?", "Design a customer service agent that can handle refunds up to $50 autonomously but escalates larger amounts.", "How do you prevent review queue bottlenecks from blocking agent workflows?", "How do you use human feedback to improve agent performance over time?"

**Dependencies:** RAP-0. Cross-link to `agent-architectures.md`, `agent-safety-guardrails.md` (RAP-2.4), `genai/evaluation/agent-evaluation.md`.

---

### RAP-2.3 — Deterministic / Controlled Workflow Patterns

**File:** `docs/genai/agentic-systems/deterministic-workflows.md`

**Content requirements:**
- **The spectrum:** Fully autonomous agent (LLM decides every step) ↔ Fully deterministic pipeline (no LLM decisions about flow). Most production systems sit in between.
- **Why controlled flows matter:** Autonomous agents are unpredictable. For regulated industries (finance, healthcare), compliance requires auditable, repeatable workflows. Even for non-regulated use cases, deterministic flows are easier to test, debug, and maintain.
- **Pattern taxonomy:**
  - **Prompt Chaining (Anthropic foundational pattern — subsection):** The simplest deterministic workflow. The output of one LLM call becomes the input to the next in a fixed sequence. No branching, no agent decisions about flow — just a linear pipeline. Example: Summarize document → Extract key entities → Generate structured JSON → Validate schema. Each step has its own optimized prompt. Why it matters: prompt chaining is almost always the right starting point before reaching for agents. It's predictable, debuggable, and cheap. Only upgrade to agentic patterns when the task genuinely can't be decomposed into fixed steps upfront.
  - **DAG-based workflows:** Define a directed acyclic graph of steps. Each step may use an LLM, but the flow between steps is fixed. Like Airflow for LLM pipelines. Example: Extract → Validate → Enrich → Route → Generate response. Generalizes prompt chaining to non-linear (but still deterministic) flows with parallel branches.
  - **State machine agents:** Define explicit states and transitions. The LLM decides *within* a state (e.g., what to say in the "gathering information" state) but transitions between states are deterministic or rule-based. Example: Customer service bot with states: {greeting, problem identification, solution lookup, resolution, escalation}.
  - **Hybrid flow:** Fixed structure with LLM flexibility at decision points. "Always do steps 1-3 in order, but at step 2 the LLM decides which of three sub-workflows to follow." The outer flow is deterministic; inner steps use LLM judgment.
  - **Template-driven workflows:** The workflow is defined by a template (YAML, JSON). Agents fill in template slots. The template enforces structure, completeness, and order.
- **When to use each:**
  - **DAG:** Batch processing, ETL-like pipelines, document processing at scale. Predictable cost and latency.
  - **State machine:** Conversational agents with defined flows (customer service, onboarding wizards, guided troubleshooting). Prevents the agent from going off-script.
  - **Hybrid:** Complex but compliance-requiring workflows. The structure satisfies auditors; the LLM flexibility handles edge cases.
  - **Fully autonomous (for contrast):** Open-ended research, creative tasks, novel problem-solving. Accept unpredictability.
- **Implementation with LangGraph:** LangGraph's StateGraph naturally implements state machines. Show how to define states, transitions, and conditional edges.
- **Comparison table:** Autonomous vs State Machine vs DAG vs Hybrid — on dimensions of predictability, flexibility, debuggability, compliance-friendliness, cost predictability.
- **Mermaid diagram:** State machine for a customer service agent: Greeting → Identify Problem → {known issue: Lookup Solution → Present Fix → Confirm Resolution | unknown issue: Escalate to Human}.
- **Code:** State machine agent using LangGraph with explicit state definitions and transition rules. Show how LLM calls happen within states but transitions are deterministic.
- **Interview Angle:** "When would you use a deterministic workflow instead of an autonomous agent?", "Design an agent for a regulated industry — how do you balance LLM flexibility with compliance requirements?", "How do you make an agent's behavior auditable?", "What's the difference between a DAG pipeline and an autonomous agent?"

**Dependencies:** RAP-0. Cross-link to `agent-architectures.md`, `multi-agent-orchestration.md`, `genai/comparisons/agents-vs-pipelines.md`.

---

### RAP-2.4 — Agent Safety & Guardrail Patterns

**File:** `docs/genai/agentic-systems/agent-safety-guardrails.md`

**Content requirements:**
- **Why agent guardrails are different from LLM guardrails:** LLM guardrails filter input/output text. Agent guardrails must also constrain *actions* — tool calls, API requests, file operations, resource consumption. An agent that generates safe text but calls `rm -rf /` is still dangerous.
- **Budget and resource controls:**
  - **Token budget:** Max total tokens (input + output) per agent session. Kill the agent if exceeded.
  - **Cost budget:** Max dollar spend per session. Track cost per LLM call and tool call.
  - **Time budget:** Max wall-clock time per session. Prevents infinite loops.
  - **Iteration limit:** Max number of reasoning-action cycles. The simplest and most important guardrail.
  - **Implementation:** Budget tracker that wraps every LLM call and tool call. Raises `BudgetExceeded` exception.
- **Permission systems:**
  - **Tool-level permissions:** Which tools the agent can use. Principle of least privilege — only give the agent tools it needs for the current task.
  - **Action-level permissions:** Within a tool, what operations are allowed. Example: file tool can read but not write/delete. API tool can GET but not POST/DELETE.
  - **Scope restrictions:** Limit the agent's operational scope. Example: can only access files in a specific directory, can only query specific database tables, can only call specific API endpoints.
  - **Dynamic permission escalation:** Agent can request elevated permissions with justification. Requires human approval (link to RAP-2.2).
- **Sandboxing and isolation:**
  - **Code execution sandboxing:** Run agent-generated code in isolated containers (Docker, gVisor, Firecracker). No network access, limited filesystem, resource limits.
  - **Network isolation:** Agent cannot make arbitrary network requests. Whitelist allowed endpoints.
  - **State isolation:** Each agent session has its own state. No cross-session contamination.
- **Rollback and recovery:**
  - **Action journaling:** Log every action the agent takes with enough detail to undo it.
  - **Checkpointing:** Periodically save agent state so you can roll back to a known-good state.
  - **Undo capability:** For reversible actions, implement undo. For irreversible actions, require confirmation (link to HITL).
  - **Dead man's switch:** If the agent stops reporting progress for N minutes, kill it and alert.
- **Output safety:**
  - **Input/output filtering:** Apply content safety classifiers to all agent inputs and outputs.
  - **PII detection:** Scan agent outputs for PII before returning to users.
  - **Prompt injection defense:** Validate tool outputs before feeding back to the agent — tool results from external sources (web pages, emails) may contain prompt injection attempts.
- **Mermaid diagram:** Agent loop wrapped in guardrail layers: Permission check → Budget check → Execute action → Output filter → Journal → Return.
- **Code:** Budget-aware agent wrapper that tracks token/cost/time limits. Permission system with tool-level and action-level controls.
- **Interview Angle:** "How do you prevent an agent from going rogue?", "Design a guardrail system for an agent that can execute code and make API calls.", "What's the most important single guardrail for a production agent?", "How do you handle prompt injection in agent tool outputs?"

**Dependencies:** RAP-0. Cross-link to `tool-use.md`, `agent-architectures.md`, `genai/security/prompt-injection-deep-dive.md`, `genai/security/output-handling-excessive-agency.md`, `human-in-the-loop.md` (RAP-2.2).

---

### RAP-2.5 — (No additional page needed)

The existing `multi-agent-orchestration.md` already covers parallelization, sequential pipelines, hierarchical delegation, dynamic routing, and collaborative/debate patterns thoroughly. The `memory-and-state.md` covers episodic memory, context management, and externalized state. No new pages needed for these patterns — they are well covered. RAP-2.1–2.4 close the remaining gaps.

---

## Phase RAP-3 — RAG + Agents Intersection (1 page)

> **Goal:** Bridge the RAG and Agents sections with a dedicated production-patterns page covering agentic RAG in production.

---

### RAP-3.1 — Agentic RAG Production Patterns

**File:** `docs/genai/production-patterns/agentic-rag-production.md`

**Content requirements:**
- **What agentic RAG is:** An agent that uses RAG as one of its tools, with the intelligence to decide when to retrieve, how to retrieve, and how to validate retrieval quality — rather than always retrieving on every query.
- **Production architecture patterns:**
  - **RAG-as-tool:** The agent has a `search_knowledge_base()` tool. It decides when to call it (some queries can be answered from the model's knowledge alone). This is the simplest agentic RAG pattern.
  - **Multi-source RAG agent:** The agent has multiple retrieval tools — `search_docs()`, `search_code()`, `query_database()`, `search_web()` — and decides which to use per query. Routing based on query type and available sources.
  - **Iterative RAG agent:** The agent retrieves, evaluates the results, and decides whether to refine the query and retrieve again. Combines agentic RAG (RAP-1.1) with corrective RAG (RAP-1.2).
  - **RAG + action agent:** The agent can both retrieve information AND take actions (send emails, create tickets, update databases). RAG provides context; actions provide value. The trickiest pattern because actions may be irreversible.
- **Cost and latency management:**
  - **Retrieval caching:** Cache retrieval results for identical or semantically similar queries.
  - **Speculative retrieval:** Start retrieving while the LLM is still generating the query rewrite (parallel execution).
  - **Retrieval budgets:** Max number of retrieval calls per session. Prevent the agent from doing 50 retrieval calls for a simple question.
  - **Model routing for RAG:** Use a small model for query rewriting and retrieval grading; use a large model only for final generation.
- **Evaluation for agentic RAG:**
  - **Retrieval utilization:** What fraction of retrieved documents are actually used in the answer? Low utilization = over-retrieval = wasted cost.
  - **Retrieval decision quality:** Did the agent correctly decide when to retrieve vs not retrieve?
  - **End-to-end task completion:** Did the user's question get answered correctly?
  - **Cost per correct answer:** The metric that matters for production.
- **Failure modes:**
  - Agent retrieves when it doesn't need to (latency waste).
  - Agent doesn't retrieve when it should (hallucination).
  - Agent retrieves from the wrong source.
  - Agent retrieves but ignores the results (generation not grounded).
- **Mermaid diagram:** Production agentic RAG architecture: Query → Agent (decision: retrieve? which source?) → {Retrieve → Grade → Generate | Direct answer} → Output filter → Cache → Return.
- **Code:** Complete agentic RAG system with multi-source routing, retrieval caching, and cost tracking.
- **Interview Angle:** "Design a production agentic RAG system that balances quality, cost, and latency.", "How do you evaluate whether an agent is making good retrieval decisions?", "What happens when the agent retrieves but the documents don't help — how do you recover?", "Compare RAG-as-tool vs always-retrieve — when does each win?"

**Dependencies:** RAP-0, benefits from RAP-1 and RAP-2 being done but not blocking. Cross-link to `rag/agentic-rag.md` (RAP-1.1), `rag/corrective-rag.md` (RAP-1.2), `agent-architectures.md`, `production-patterns/model-routing.md`, `production-patterns/caching-strategies.md`, `production-patterns/llm-observability.md`.

---

## Phase RAP-4 — Integration, Cross-Linking & QA

> **Goal:** Make the new content discoverable and keep the site coherent. Run only after RAP-1..RAP-3 are merged.

### RAP-4.1 — Cross-links INTO existing pages

Add "see also" links FROM existing pages TO the new ones:

- `genai/rag/rag-fundamentals.md` → Connections section: add links to `corrective-rag.md`, `conversational-rag.md`, `cache-augmented-generation.md`, `rag-evaluation.md`
- `genai/rag/advanced-rag.md` → Connections section: add links to `agentic-rag.md`, `corrective-rag.md`
- `genai/rag/retrieval-strategies.md` → Connections section: add link to `streaming-real-time-rag.md`, `federated-privacy-rag.md`
- `genai/rag/reranking.md` → Connections section: add link to `corrective-rag.md` (reranker scores as quality proxy)
- `genai/rag/embedding-models.md` → Connections section: add link to `domain-specific-rag.md`
- `genai/rag/chunking-strategies.md` → Connections section: add link to `domain-specific-rag.md`
- `genai/rag/vector-databases.md` → Connections section: add links to `federated-privacy-rag.md`, `streaming-real-time-rag.md`
- `genai/agentic-systems/agent-architectures.md` → Connections section: add links to `reflection-patterns.md`, `deterministic-workflows.md`, `agent-safety-guardrails.md`
- `genai/agentic-systems/multi-agent-orchestration.md` → Connections section: add link to `human-in-the-loop.md`
- `genai/agentic-systems/tool-use.md` → Connections section: add link to `agent-safety-guardrails.md`
- `genai/agentic-systems/memory-and-state.md` → Connections section: add link to `conversational-rag.md`
- `genai/production-patterns/model-routing.md` → Connections section: add link to `agentic-rag-production.md`
- `genai/production-patterns/caching-strategies.md` → Connections section: add link to `streaming-real-time-rag.md`
- `genai/comparisons/agents-vs-pipelines.md` → add link to `deterministic-workflows.md`
- `genai/comparisons/rag-vs-fine-tuning.md` → add link to `cache-augmented-generation.md` (RAG vs CAG is the new comparison axis)
- `genai/llm-internals/context-windows.md` → add link to `cache-augmented-generation.md` (long-context as RAG alternative)

### RAP-4.2 — Index page updates

Update these existing landing pages to mention the new sub-pages:
- `docs/genai/index.md` — add new RAG patterns and agentic patterns to the section descriptions
- `docs/genai/production-patterns/index.md` — add agentic RAG production entry

### RAP-4.3 — Final QA sweep

- `mkdocs build --strict` — zero warnings
- `python scripts/lint_content.py` — zero findings
- Link check: grep for all new page slugs; verify every internal cross-link resolves
- Every new page has: frontmatter tags, TL;DR, at least one Mermaid diagram or table, Interview Angle section, Knowledge Check quiz
- Spot-check 3 random new pages render correctly with `mkdocs serve` (math, mermaid, quiz widget, dark mode)

**Dependencies:** RAP-1 through RAP-3 complete.

---

## Dependency Graph

```
RAP-0 (Placeholders + Nav)
  │
  ├── RAP-1 (RAG Patterns — 7 pages)
  │   ├── RAP-1.1 Agentic RAG
  │   ├── RAP-1.2 Corrective RAG / Self-RAG
  │   ├── RAP-1.3 Conversational / Memory-Augmented RAG
  │   ├── RAP-1.4 Domain-Specific RAG
  │   ├── RAP-1.5 Cache-Augmented Generation (CAG)
  │   ├── RAP-1.6 Streaming / Real-Time RAG
  │   ├── RAP-1.7 Federated / Privacy-Preserving RAG
  │   └── RAP-1.8 RAG Evaluation & Diagnostics
  │
  ├── RAP-2 (Agentic Patterns — 4 pages)
  │   ├── RAP-2.1 Reflection & Self-Critique
  │   ├── RAP-2.2 Human-in-the-Loop
  │   ├── RAP-2.3 Deterministic / Controlled Workflows
  │   └── RAP-2.4 Agent Safety & Guardrails
  │
  ├── RAP-3 (Intersection — 1 page)
  │   └── RAP-3.1 Agentic RAG Production Patterns
  │
  └── RAP-4 (Cross-linking + QA — edits only)
        └── Must land LAST after RAP-1, RAP-2, RAP-3

All pages within each phase are independent and parallelizable.
RAP-1, RAP-2, RAP-3 are independent of each other.
RAP-3 benefits from RAP-1 + RAP-2 being done (for cross-links) but doesn't block on them.
```

---

## Estimated Scope

| Phase | Sub-phases | New Pages | Parallelizable |
|---|---|---|---|
| RAP-0 — Placeholders + Nav | 2 | 0 (placeholders only) | N/A (must land first) |
| RAP-1 — RAG Patterns | 8 | 8 | Yes (all independent) |
| RAP-2 — Agentic Patterns | 4 | 4 | Yes (all independent) |
| RAP-3 — Intersection | 1 | 1 | Yes |
| RAP-4 — Integration + QA | 3 | 0 (edits only) | N/A (must land last) |
| **Total** | **18** | **13 new pages + nav + cross-link edits** | |

---

## Suggested Agent Assignment

| Agent | Phases | Est. pages |
|---|---|---|
| Agent A | RAP-0 (must land first, alone) | 13 placeholders + nav |
| Agent B | RAP-1.1–1.3 (agentic, corrective, conversational RAG) | 3 |
| Agent C | RAP-1.4–1.5 (domain-specific RAG, CAG) | 2 |
| Agent D | RAP-1.6–1.8 (streaming, federated, evaluation RAG) | 3 |
| Agent E | RAP-2.1–2.4 (reflection, HITL, deterministic, safety) | 4 |
| Agent F | RAP-3.1 (agentic RAG production) | 1 |
| Agent G | RAP-4 (must land last, alone) | edits only |

---

## Recommended Implementation Order

For maximum interview-prep impact:

1. **RAP-1.2 (Corrective RAG)** — highest-signal interview topic; "how do you prevent RAG hallucination?" is the #1 RAG follow-up question
2. **RAP-1.1 (Agentic RAG)** — rapidly becoming the default RAG architecture in production
3. **RAP-2.1 (Reflection)** — core reasoning pattern tested at frontier labs
4. **RAP-1.8 (RAG Evaluation)** — "how do you evaluate RAG?" comes up in every RAG system design
5. **RAP-2.4 (Agent Safety)** — critical for Anthropic, Google, any safety-conscious company
6. **RAP-1.3 (Conversational RAG)** — standard for any chat-based RAG product
7. **RAP-2.2 (Human-in-the-Loop)** — production essential, especially regulated industries
8. **RAP-2.3 (Deterministic Workflows)** — important for enterprise/regulated contexts
9. **RAP-1.4 (Domain-Specific RAG)** — valuable for vertical-specific interviews
10. **RAP-3.1 (Agentic RAG Production)** — ties everything together
11. **RAP-1.5 (Cache-Augmented Generation)** — emerging alternative to RAG; "RAG vs long context" is a hot interview question
12. **RAP-1.6 (Streaming RAG)** — niche but asked at real-time data companies
13. **RAP-1.7 (Federated RAG)** — niche but asked at healthcare/finance companies

---

## Agent Handoff Checklist

When assigning a sub-phase to a coding agent, provide:

1. This document (for plan context)
2. The **writing style guide** (`_templates/STYLE.md`) and/or the writing style rules in the Conventions section above — the agent must read these before writing any prose
3. The concept template file (`_templates/concept-template.md`)
4. The contributing guide (`docs/contributing.md`)
5. The `mkdocs.yml` config file
6. One exemplar page from the same section (e.g., `docs/genai/rag/advanced-rag.md` for RAG tasks, `docs/genai/agentic-systems/agent-architectures.md` for agentic tasks) — the agent must match its **tone, depth, structure, and writing voice**
7. Clear instruction: "Output should be a PR with only the files specified in the sub-phase"
8. Reminder: **Writing style is mandatory** — conversational formality, active voice, progressive complexity, concrete-before-abstract, explicit trade-off framing, analogies as equivalences. Read the exemplar page and match its voice exactly.
9. Reminder: All math must use `$...$` for inline and `$$...$$` for block LaTeX. Every display equation needs a plain-English sentence before AND after it, plus a numeric example for load-bearing equations.
10. Reminder: Mermaid diagrams use ` ```mermaid ` fenced code blocks — escape special characters in node labels
11. Reminder: Each page must have an "Interview Angle" section with concrete question examples
12. Reminder: Each page must end with a "Knowledge Check" quiz using the `<div class="quiz" data-questions='...'></div>` format
13. Reminder: Run `mkdocs build --strict` and `python scripts/lint_content.py` before submitting
14. Reminder: If `scripts/check_frozen_content.py` exists, run it to verify no frozen content was accidentally modified
