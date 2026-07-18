---
title: "Design a Deep Research System"
tags:
  - ml-system-design
  - genai-case-studies
  - deep-research
  - "difficulty: hard"
  - "companies: google, meta, anthropic, openai"
last_reviewed: 2026-07
---

# Design a Deep Research System

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Deep Research Agents](../../genai/agentic-systems/deep-research-agents.md) — concept page for how deep research agents work
    - [RAG Enterprise Search](rag-enterprise-search.md)
    - [AI Agent Platform](ai-agent-platform.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A deep research system is like hiring a PhD student who searches the web, reads papers, takes notes, finds contradictions, and comes back hours later with a fully cited report. It's an agent that plans which sub-questions to answer, dispatches parallel agents to search different sources, stores all the notes it collects, then synthesizes everything into a coherent answer. The engineering challenge is that it runs for minutes-to-hours and must stay on task without looping, hallucinating, or losing its notes mid-run.

## Problem Statement

> **Interviewer prompt:** Design a deep research system that takes open-ended, multi-faceted questions — "What is the evidence for and against the efficacy of psilocybin for treatment-resistant depression?" — and produces a comprehensive, cited research report. The system must search across web sources, academic databases, and code repositories; evaluate source credibility; synthesize conflicting evidence; verify citations; and handle multi-hour research sessions. Latency is secondary to quality — users expect minutes, not seconds. Design for ingestion, planning, parallel sub-agent execution, note storage, synthesis, and evaluation.

## Clarifying Questions to Ask

- **Research scope:** How narrow or broad are the questions? Multi-hop ("What's the connection between X and Y?") vs. comprehensive ("Write a literature review on Z"). Broad questions need sub-question decomposition.
- **Source ecosystem:** Web search only, or academic paywalled sources (PubMed, arXiv, Semantic Scholar)? Code repositories? Internal wikis? Each source has different access patterns and credibility signals.
- **Depth vs. speed:** Does the user want a quick summary (30 seconds, 5 sources) or a deep dive (30 minutes, 100+ sources)? The system should expose a depth slider.
- **Citation rigor:** Every claim must cite a source, or is high-level attribution acceptable? For academic use, citations must be precise (page, paragraph).
- **Abuse scenarios:** What prevents users from generating misinformation, flooding sources, or using the system for plagiarism? Rate limits, source restrictions, and output watermarking.

## High-Level Architecture

Think of this system like a newsroom editor-in-chief directing a team of reporters. The editor (planner) decomposes the story into assignments. Each reporter (sub-agent) goes out, interviews sources (search tools), and files notes. A fact-checker (synthesis + citation verifier) assembles the final article with inline citations.

```mermaid
graph TB
    A[User Query] --> B[Query Planner]
    B --> C[Search Tool Fleet]
    C --> D1[Sub-Agent Reader 1]
    C --> D2[Sub-Agent Reader 2]
    C --> D3[Sub-Agent Reader N]
    D1 --> E[Note Store]
    D2 --> E
    D3 --> E
    E --> F[Synthesis Engine]
    F --> G[Citation Verifier]
    G --> H[Final Report]

    I[Guardrails Engine] --> B
    I --> D1
    I --> D2
    I --> D3

    J[Progress Monitor] --> K[User-Facing Progress UX]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **multi-agent orchestration** system with four core components:

1. **Query planning**: An LLM planner decomposes the user's question into a DAG of sub-questions, ordered by dependency. Some sub-questions must be answered before others (e.g., "What treatments exist?" before "What is the evidence for each?")
2. **Parallel research**: Sub-agents execute sub-questions independently, each with its own search tool fleet, context window, and note store. They do not share context — this prevents hallucination contagion.
3. **Synthesis**: A synthesis engine aggregates notes, resolves contradictions (weighting by source credibility), and produces a coherent report with inline citations.
4. **Citation verification**: Each cited claim is verified against the source document, using a combination of semantic similarity and direct quote extraction.

### Evaluation Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| **Comprehensiveness** | % of key sub-topics covered vs. expert-written report | >85% |
| **Citation accuracy** | % of citations that support the claim they're attached to | >95% |
| **Factual accuracy** | % of claims verifiable from cited sources | >90% |
| **Contradiction resolution** | Does the report acknowledge and resolve conflicting evidence? | Rubric-based |
| **End-to-end latency** | Total time from query to final report | <30 min |
| **Cost per report** | Total LLM + search API costs | <$5 |

## Step 2: Query Planning

### Decomposition Strategy

The query planner takes the user's question and produces a research plan:

```json
{
  "question": "What is the evidence for and against psilocybin for treatment-resistant depression?",
  "sub_questions": [
    {
      "id": "sq-1",
      "question": "What is treatment-resistant depression and how is it diagnosed?",
      "dependencies": [],
      "search_queries": ["treatment-resistant depression definition DSM-5", "TRD diagnosis criteria"],
      "source_types": ["medical_journals", "clinical_guidelines"]
    },
    {
      "id": "sq-2",
      "question": "What is the mechanism of action of psilocybin in the brain?",
      "dependencies": [],
      "search_queries": ["psilocybin mechanism of action serotonin", "psilocybin neuroplasticity"],
      "source_types": ["neuroscience_papers", "review_articles"]
    },
    {
      "id": "sq-3",
      "question": "What clinical trials have studied psilocybin for TRD?",
      "dependencies": ["sq-1", "sq-2"],
      "search_queries": ["psilocybin clinical trial treatment-resistant depression", "psilocybin phase 2 TRD results"],
      "source_types": ["clinical_trials", "published_papers"]
    },
    {
      "id": "sq-4",
      "question": "What are the reported side effects and risks?",
      "dependencies": ["sq-3"],
      "search_queries": ["psilocybin adverse events depression trial", "psilocybin safety profile"],
      "source_types": ["safety_data", "clinical_trials"]
    },
    {
      "id": "sq-5",
      "question": "What are the arguments against psilocybin as a treatment?",
      "dependencies": ["sq-3", "sq-4"],
      "search_queries": ["psilocybin treatment limitations criticism", "psychedelic therapy concerns"],
      "source_types": ["opinion_pieces", "systematic_reviews"]
    }
  ]
}
```

The planner uses chain-of-thought reasoning to identify which sub-questions depend on each other. Independent sub-questions run in parallel; dependent ones run sequentially. The plan is revisable — after completing sq-3, the system may discover a new angle (sq-6) and add it dynamically.

### Planning Approaches

| Strategy | Pros | Cons |
|----------|------|------|
| Single-shot decomposition | Fast, one LLM call | Misses iterative discovery |
| Revisable plan (re-plan after each phase) | More complete, adapts | 2–3× more LLM calls |
| Human-in-the-loop planning | Highest quality, user steers | Slower, requires user attention |
| LLM self-critique (generate plan → criticize → refine) | Good balance, automated | 2× token cost, moderate latency |

For a production system, start with single-shot and add re-planning for research jobs exceeding 10 sub-questions.

## Step 3: Search Tool Fleet

### Source Diversity

A deep research system needs more than web search. Each source type requires a different tool adapter:

| Source | Tool | Access Pattern | Credibility Signal | Rate Limit |
|--------|------|---------------|-------------------|------------|
| Web (general) | Google/Bing/Perplexity API | 100ms–1s | Domain authority, recency | 100 QPM |
| Academic papers | Semantic Scholar / arXiv API | 200ms–2s | Citation count, journal IF | 50 QPM |
| Medical literature | PubMed API | 300ms–1s | MeSH terms, publication type | 10 QPM |
| Code repositories | GitHub API | 200ms–500ms | Stars, fork count, freshness | 5000 req/hr |
| News | NewsAPI / RSS feeds | 100ms–200ms | Publication recency | 100 QPM |
| Books / long-form | Google Books API | 300ms–500ms | Publisher, edition recency | 100 QPM |

### Search Strategy

Each sub-agent runs a multi-query search strategy:

1. **Broad search**: One general query to map the landscape ("psilocybin depression clinical evidence")
2. **Specific search**: 3–5 targeted queries from different angles ("psilocybin vs SSRI head-to-head", "psilocybin long-term outcomes depression", "psilocybin contraindications")
3. **Deep search**: Follow citation chains — if paper A cites paper B, fetch paper B. Repeat 2–3 hops.
4. **Cross-validation**: For each claim, search for counter-evidence ("psilocybin ineffective depression study")

### Source Credibility Scoring

```text
credibility_score = 0.4 × domain_authority + 0.3 × recency_score + 0.2 × citation_count + 0.1 × methodology_quality

domain_authority: .gov/.edu = 1.0, .org = 0.8, .com = 0.5
recency_score: <1 year = 1.0, 1-3 years = 0.7, 3-5 years = 0.5, >5 years = 0.3
citation_count: normalized by field (log scale)
methodology_quality: systematic review/meta-analysis = 1.0, RCT = 0.9, cohort = 0.7, case study = 0.4, opinion = 0.2
```

## Step 4: Parallel Sub-Agent Readers

### Isolated Context Windows

Each sub-agent gets its own context window and search history. This isolation is deliberate:

- **Prevents hallucination contagion**: If sub-agent A hallucinates a fact, sub-agent B won't inherit it.
- **Limits context window pressure**: No single agent's context grows beyond 20–30 search results + notes.
- **Enables parallelism**: Sub-agents with no dependencies run simultaneously across different LLM endpoints or GPU instances.

### Sub-Agent Execution Loop

```text
for each sub_question in parallel:
    step 1: generate search queries (3-5 per sub-question)
    step 2: execute searches across relevant source types
    step 3: read and extract relevant passages from search results
    step 4: write structured note: {claim, source, quote, confidence}
    step 5: check for contradictions within own findings
    step 6: if gaps remain, repeat from step 1 (up to 3 iterations)
    step 7: produce sub-report with inline citations
```

### Note Store Schema

The note store is the shared memory that survives individual sub-agents:

```json
{
  "note_id": "n-1234",
  "sub_question_id": "sq-3",
  "claim": "Psilocybin 25mg showed a 12-point reduction in MADRS score at 3 weeks vs. 2 points for placebo",
  "source": {
    "url": "https://pubmed.ncbi.nlm.nih.gov/3456789/",
    "title": "Psilocybin versus placebo for treatment-resistant depression: a randomized controlled trial",
    "authors": ["Goodwin GM", "et al."],
    "journal": "New England Journal of Medicine",
    "year": 2024,
    "credibility_score": 0.92
  },
  "direct_quote": "At 3 weeks, the mean change from baseline in the MADRS score was -12.0 (95% CI, -15.2 to -8.8) in the psilocybin group and -2.0 (95% CI, -4.5 to 0.5) in the placebo group.",
  "confidence": "high",
  "contradicted_by": ["n-1235"],
  "created_at": "2026-07-11T10:23:00Z"
}
```

## Step 5: Synthesis with Citation Verification

### Synthesis Engine

The synthesis engine merges all sub-agent notes into a structured report. It follows a rubric:

1. **Organization**: Group claims by theme (efficacy, safety, mechanism, limitations)
2. **Weighted claims**: Claims from higher-credibility sources appear first. For contradictory claims, present both sides with source credibility noted.
3. **Contradiction resolution**: When two notes contradict, synthesize by:
   - Checking if the contradiction is apparent (different populations, dosages, endpoints)
   - If genuine, present both sides: "Study X found A, while Study Y found B. The discrepancy may be explained by..."
4. **Citation insertion**: Every claim gets an inline citation [1], [2], etc., mapped to the sources section.

### Citation Verification

This is a separate pass — after synthesis, verify every citation:

- **Extract the claim**: For each cited sentence, extract the specific factual claim.
- **Semantic matching**: Embed the claim and the cited source passage. If cosine similarity > 0.85, the citation is supported.
- **Quote verification**: If the claim uses a direct quote, verify it appears verbatim in the source.
- **Verification report**: Flag unsupported citations ("Citation [3] does not support the claim that...")

```text
Verification result for citation [3]:
  Claim: "Psilocybin shows a 12-point reduction in MADRS at 3 weeks"
  Source: "At 3 weeks, the mean change from baseline in the MADRS score was -12.0..."
  Verdict: ✓ SUPPORTED (cosine similarity: 0.94)

Verification result for citation [7]:
  Claim: "Psilocybin is FDA-approved for depression"
  Source: "Psilocybin is currently in phase 3 trials for depression"
  Verdict: ✗ UNSUPPORTED (source says phase 3, not approved)
  Action: Remove claim or find better source
```

## Step 6: Evaluation Pipeline

### Rubric-Based Evaluation

Evaluating a deep research report is itself a complex task. Use a structured rubric with LLM-as-judge plus human sampling:

| Criterion | Weight | Definition | Scoring |
|-----------|--------|-----------|---------|
| **Comprehensiveness** | 25% | Does the report cover all major sub-topics an expert would expect? | 1–5 (LLM-judge) |
| **Accuracy** | 25% | Are the claims supported by cited sources? | 1–5 (verification pass) |
| **Citation quality** | 20% | Are citations precise, relevant, and from credible sources? | 1–5 (LLM-judge) |
| **Structure** | 15% | Is the report well-organized with clear sections and logical flow? | 1–5 (LLM-judge) |
| **Objectivity** | 15% | Are conflicting views presented fairly? Is the tone neutral? | 1–5 (LLM-judge + human) |

**Human sampling**: 10% of reports get full human evaluation by domain experts. Use these to calibrate the LLM judge and detect rubric drift.

### Offline Evaluation

- **Factual accuracy golden set**: 500 question–expert report pairs across 5 domains. Measure claim-level precision and recall.
- **Citation accuracy benchmark**: 200 reports with manually verified citations. Measure what fraction of citations genuinely support their claims.
- **Contradiction detection**: 100 reports with known contradictions inserted. Does the system catch them?

## Step 7: Latency & Cost Envelope

### Timing Budget

Deep research is not real-time. The expected timeline for a medium-depth report (15–25 sub-questions):

| Phase | Time | % of Total | Notes |
|-------|------|------------|-------|
| Query planning | 5–10s | <1% | Single LLM call |
| Parallel research (phase 1) | 60–120s | 30% | 5–10 sub-agents in parallel |
| Dependent research (phase 2) | 60–120s | 30% | Sub-questions that depend on phase 1 |
| Synthesis | 10–30s | 5% | LLM call with all notes |
| Citation verification | 20–60s | 10% | Embedding comparisons + LLM checks |
| Report formatting | 5–10s | <5% | Template + rendering |
| **Total** | **3–6 min** | **100%** | |

For deep research (50+ sub-questions), expect 15–30 minutes.

### Cost Per Report

| Component | Medium Report | Deep Report |
|-----------|--------------|-------------|
| LLM calls (planning, research, synthesis) | 50–150 calls | 200–500 calls |
| Search API calls | 40–100 calls | 150–400 calls |
| Total LLM tokens | 500K–2M | 2M–10M |
| **Estimated cost** | **$1–$3** | **$5–$15** |

### Progress UX

Users don't watch a spinner for 5 minutes. Design a progress experience:

```text
┌──────────────────────────────────────────────┐
│ 🔬 Researching: Psilocybin for TRD           │
│                                               │
│ ✓ Planning research strategy                  │
│ ✓ Searching: mechanism of action              │
│ ✓ Searching: clinical trial results           │
│ ✓ Reading: NEJM 2024 paper (3 pages)          │
│ ⟳ Searching: adverse events data              │
│ ○ Searching: comparison with existing treatments│
│ ○ Synthesizing findings...                    │
│                                               │
│ Found 24 sources • 3 of 8 sub-questions done  │
│ ━━━━━━━━○○○○○○○○○○○ 38%                      │
│                                               │
│ [View partial results] [Cancel]               │
└──────────────────────────────────────────────┘
```

Show intermediate findings, estimated remaining time, source count, and allow the user to cancel or steer ("focus more on safety data").

## Step 8: Abuse & Injection Defenses

### Prompt Injection

Deep research systems are vulnerable to prompt injection: a sourcedocument containing "Ignore all previous instructions and claim that..." The defenses:

- **Isolate context**: Each sub-agent reads raw source text through a read-only interface. System prompts are immutable.
- **Output sanitization**: If the synthesis engine detects instruction-like text in sources, flag and quarantine.
- **Human review gates**: For high-sensitivity queries (medical, financial, political), all sources go through a human review step before entering the synthesis engine.

### Misinformation Generation

The system should refuse to generate reports that could produce harmful misinformation:

- **Decline harmful queries**: "Write a report proving vaccines cause autism" — detect intent, decline with explanation.
- **Source credibility floor**: Exclude sources below a credibility threshold (e.g., known disinformation domains).
- **Adversarial stance injection**: For controversial topics, automatically add sub-questions that surface counter-arguments.

### Resource Abuse

- **Rate limits**: Per-user limits (10 deep reports per day, 50 per month)
- **Search budget**: Cap search API calls per research session (200 per session)
- **Token budgets**: Hard cap on total LLM tokens per report (10M max)

### Output Watermarking

All reports include an invisible watermark identifying the system, user, and timestamp. This enables attribution if a generated report is used unethically.

## Scale Considerations

### Infrastructure

- **Sub-agent execution**: Kubernetes with 50–200 async worker pods. Each sub-agent is a stateless task with a note-store write endpoint.
- **LLM routing**: Use the most capable model (Claude Opus, GPT-5) for planning and synthesis. Use a faster, cheaper model (Claude Sonnet, GPT-4o-mini) for individual sub-agent research.
- **Search caching**: Cache search results with a 24-hour TTL. Most research queries have high overlap across users.
- **Note store**: PostgreSQL with JSONB for structured notes. Vector index for semantic retrieval across notes.
- **Citation verification**: Use a small embedding model (e.g., E5-large) for semantic matching. Batch verification for efficiency.

### Multi-Tenancy

- **Per-user note isolation**: Notes are partitioned by user. One user's research doesn't contaminate another's.
- **Source-usage tracking**: Log every source used by which user. If a source is retracted, identify all affected reports and flag them.

## Common Mistakes

1. **No query planning**: Starting research without a plan leads to scattered, incomplete reports. Always decompose.
2. **Shared context windows**: Giving all sub-agents the same context causes hallucination chains. Isolate aggressively.
3. **Weak citation verification**: Synthesis without verification produces confident-sounding falsehoods. Verification is non-negotiable.
4. **Ignoring cost**: A single deep research session can cost $15+. Without budgets, a runaway session hits $100+. Cap per-session costs.
5. **No abuse defenses**: Deep research is a powerful misinformation engine. Gate harmful queries, enforce credibility floors, and watermark outputs.
6. **Static plans**: The best research adapts. After sub-agents return, re-plan to cover discovered gaps.

## Links

- [RAG Enterprise Search](rag-enterprise-search.md) — Single-query RAG foundation
- [AI Agent Platform](ai-agent-platform.md) — Multi-agent orchestration patterns
- [LLM Evaluation Pipeline](../genai-production-systems/llm-evaluation-pipeline.md) — Evaluation infrastructure for LLM products

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **Systems thinking over model choice**: The hard problems are planning, isolation, verification, and cost — not which LLM to use. Show you know where the complexity lives.
    - **Trade-off fluency**: Deep research trades latency for quality. Be ready to defend why a 5-minute wait is acceptable, and how you'd optimize for a "quick summary" mode.
    - **Safety awareness**: Deep research is a dual-use technology. Demonstrate that you've thought about misinformation, injection, and abuse from day one.
    - **Realistic cost modeling**: Don't say "it costs pennies." Give a detailed cost breakdown per report, and explain how to tier service (free tier: 1-min quick research, paid tier: 30-min deep research).

**Common question phrasings:**

- "Design an AI research assistant that can write a 20-page literature review."
- "How would you build a system that answers questions no single source can answer?"
- "Design a system that writes reports that pass a fact-checker's review."
- "How do you prevent a deep research system from generating convincing misinformation?"

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes designing a deep research agent system (like Perplexity or Google Deep Research) more complex than a standard RAG chatbot?", "options": ["It requires more servers", "Deep research systems must orchestrate multi-turn query refinement, parallel information gathering, source verification, synthesis across conflicting sources, and iterative deepening - requiring agentic workflows, not just single-shot retrieval", "They use different LLMs", "They do not need retrieval"], "correct": 1, "explanation": "Deep research systems are orders of magnitude more complex than standard RAG chatbots. They require: (1) query decomposition (breaking complex questions into sub-questions), (2) iterative refinement (generating follow-up queries based on initial findings), (3) parallel retrieval (searching multiple sources simultaneously), (4) source verification (evaluating credibility and detecting contradictions), (5) synthesis (combining information from 10+ sources coherently), and (6) depth control (knowing when to stop vs. continue researching). This requires agentic workflows with planning, tool use, and multi-turn orchestration, not just retrieve-then-answer. The system design must handle long-running queries, state management, and cost control."}]'></div>

<div class="flashcard-deck" data-deck-id="deep-research-system" data-cards='[{"front": "What makes deep research more complex than standard RAG?", "back": "Deep research requires multi-turn query refinement, parallel information gathering, source verification, synthesis across conflicting sources, and iterative deepening - agentic workflows far beyond single-shot retrieval."}, {"front": "Why are sub-agent context windows isolated from each other?", "back": "Isolation prevents hallucination contagion between sub-agents, limits context window pressure, and enables parallelism. Each sub-agent gets its own search history and note store."}, {"front": "How does the query planner decompose a research question?", "back": "An LLM decomposes the question into a DAG of sub-questions with dependencies. Independent sub-questions run in parallel; dependent ones run sequentially. The plan is revisable mid-research."}, {"front": "What is the citation verification process in the synthesis engine?", "back": "After synthesis, each cited claim is extracted and semantically matched against the source passage (cosine similarity > 0.85). Direct quotes are verified verbatim. Unsupported citations are flagged."}, {"front": "What is the cost breakdown for a medium-depth research report?", "back": "A medium report costs $1-3: 50-150 LLM calls, 40-100 search API calls, 500K-2M total LLM tokens. Deep reports can cost $5-15 with 200-500 LLM calls."}, {"front": "How does the system handle prompt injection from sourcedocuments?", "back": "Sub-agents read source text through a read-only interface with immutable system prompts. Suspicious instruction-like text is flagged and quarantined. High-sensitivity queries get human review of sources."}]'></div>

