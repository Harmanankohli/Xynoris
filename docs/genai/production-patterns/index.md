---
title: "Production LLM Patterns"
tags:
  - genai
  - production
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Production LLM Patterns

## TL;DR

AI Engineering — distinct from ML Engineering — means building products with LLMs. The patterns that separate a prototype from a production system: structured output, streaming, observability, model routing, and caching. This section covers each pattern with production reference architectures, trade-offs, and the failure modes that only emerge at scale.

## The Production Stack

```mermaid
graph TB
    A[User Request] --> B[Model Router]
    B --> C[Caching Layer]
    C --> D[LLM Provider / Self-hosted]
    D --> E[Streaming Response]
    E --> F[Structured Output Parser]
    F --> G[Response to User]

    H[Observability] -.->|traces, logs, metrics| B
    H -.-> C
    H -.-> D
    H -.-> E

    style A fill:#e3f2fd
    style G fill:#e8f5e9
    style H fill:#fff3e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Pages in This Section

- [Structured Output](structured-output.md) — JSON mode, function calling, constrained decoding
- [Streaming Architecture](streaming-architecture.md) — SSE, token streaming, backpressure
- [LLM Observability](llm-observability.md) — Tracing, logging, cost tracking, quality monitoring
- [Model Routing](model-routing.md) — Multi-model architectures, routing strategies, gateways
- [Caching Strategies](caching-strategies.md) — Exact-match, semantic, prefix caching
- [Agentic RAG Production](agentic-rag-production.md) — Production patterns for agent-orchestrated RAG: routing, fallback, evaluation, cost

## Recommended Reading Order

| Order | Page | Why |
|-------|------|-----|
| 1 | [Structured Output](structured-output.md) | Foundation — most LLM apps need structured data |
| 2 | [Streaming Architecture](streaming-architecture.md) | Critical for user-facing applications |
| 3 | [Caching Strategies](caching-strategies.md) | Biggest cost/latency lever |
| 4 | [Model Routing](model-routing.md) | Multi-model cost optimization |
| 5 | [LLM Observability](llm-observability.md) | You can't improve what you can't measure |
| 6 | [Agentic RAG Production](agentic-rag-production.md) | Orchestrating RAG pipelines with agent decision-making |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What distinguishes AI Engineering from ML Engineering?", "options": ["AI Engineering focuses on model training while ML Engineering focuses on deployment", "AI Engineering means building products with LLMs, focusing on patterns like structured output, streaming, and observability rather than model training", "AI Engineering only works with open-source models", "AI Engineering is only for startups, not enterprises"], "correct": 1, "explanation": "AI Engineering is distinct from ML Engineering. While ML Engineering focuses on training, evaluating, and deploying custom models, AI Engineering means building products with pre-trained LLMs. It emphasizes production patterns: structured output parsing, streaming responses, observability, model routing, and caching. The skill set is more about system design and integration than model internals."}, {"question": "According to the recommended reading order, what is the biggest cost and latency optimization lever?", "options": ["Model routing", "Structured output", "Caching strategies", "Streaming architecture"], "correct": 2, "explanation": "Caching is the biggest cost/latency lever. A well-designed cache can reduce costs by 50-90% by avoiding redundant LLM calls. Semantic caching can catch near-duplicate queries, prefix caching can reuse shared prompt prefixes, and exact-match caching handles repeated queries. Caching is listed as #3 in the recommended reading order because it builds on understanding of structured outputs and streaming, but its impact on cost and latency is unmatched."}, {"question": "Why is structured output foundational for most LLM applications?", "options": ["It makes models run faster", "Most LLM apps need to programmatically consume LLM outputs - structured output enables reliable parsing and downstream processing", "It reduces token costs", "It improves model accuracy"], "correct": 1, "explanation": "Most LLM applications need to programmatically consume model outputs. A chatbot might be fine with free-text responses, but an API that extracts entities, a workflow that fills a database, or a tool that generates UI code all require structured data. Structured output (JSON mode, function calling, constrained decoding) ensures the model produces parseable, type-safe responses that your application can reliably consume without brittle string parsing."}]'></div>
