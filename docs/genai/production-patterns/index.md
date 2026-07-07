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
