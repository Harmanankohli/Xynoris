---
title: Generative AI
tags:
  - genai
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Generative AI

The definitive GenAI interview prep section — from LLM internals to production systems.

!!! tip "Preparing for a GenAI Interview at a Big Tech Company?"
    See [Company Interview Guides](../company-guides/index.md) — each big tech guide (Google, Meta, Microsoft, Amazon, Apple, Netflix, TikTok/ByteDance, NVIDIA) now includes GenAI-specific technical topics, preparation checklists, and quiz questions tailored to each company's GenAI products and infrastructure.

## Recently Added

- [Continuous Batching](inference-optimization/continuous-batching.md) — Iteration-level scheduling to maximize GPU utilization during LLM serving
- [Mixture of Experts](llm-internals/mixture-of-experts.md) — Sparse MoE architecture, routing mechanisms, and load balancing
- [GenAI Production Systems](../ml-system-design/genai-production-systems/index.md) — Full system designs for conversational AI, guardrails, multi-agent orchestration, fine-tuning platforms, and more
- [GenAI Case Studies](../ml-system-design/genai-case-studies/index.md) — End-to-end designs for RAG enterprise search, code generation, AI agent platforms, and LLM gateways
- [Agentic RAG](rag/agentic-rag.md) — Adaptive retrieval where an agent dynamically decides strategy per query
- [Corrective RAG / Self-RAG](rag/corrective-rag.md) — Verification layers that grade retrieval and generation quality
- [RAG Evaluation & Diagnostics](rag/rag-evaluation.md) — Metrics and frameworks for measuring RAG quality end-to-end

## Sections

| Section | What It Covers | Pages |
|---------|---------------|-------|
| [LLM Internals](llm-internals/index.md) | What happens inside an LLM: tokenization, positional encodings, attention variants, KV-cache, decoding, context windows, MoE | 8 |
| [Inference Optimization](inference-optimization/index.md) | Quantization, model parallelism, continuous batching, serving frameworks, GPU memory, cost optimization | 7 |
| [Pre-training](pretraining/index.md) | Training objectives, data curation, training infrastructure, training dynamics & scaling laws | 5 |
| [Multimodal AI](multimodal/index.md) | Vision-language models, diffusion models, text-to-image, speech, video understanding, multimodal RAG | 7 |
| [RAG](rag/rag-fundamentals.md) | Retrieval-augmented generation: fundamentals, chunking, embeddings, vector DBs, retrieval, reranking, advanced RAG, agentic RAG, corrective RAG, conversational RAG, domain-specific RAG, CAG, streaming, federated, evaluation | 15 |
| [Prompt Engineering](prompt-engineering/prompting-techniques.md) | Prompting techniques, chain-of-thought, few-shot, prompt security | 4 |
| [Agentic Systems](agentic-systems/tool-use.md) | Tool use, agent architectures, multi-agent orchestration, MCP/A2A protocols (with deep dives), memory & state, reflection, HITL, deterministic workflows, safety guardrails | 12 |
| [Production Patterns](production-patterns/index.md) | Structured output, streaming, LLM observability, model routing, caching strategies, agentic RAG production | 6 |
| [Synthetic Data](synthetic-data/index.md) | Synthetic data generation, LLM data labeling, self-improvement & data flywheels | 4 |
| [Guardrails & Safety](guardrails-safety/hallucination-detection.md) | Hallucination detection, content filtering, alignment, red teaming, bias, copyright, regulation | 7 |
| [Evaluation](evaluation/llm-evaluation-frameworks.md) | LLM evaluation frameworks, human evaluation, benchmarks | 3 |
