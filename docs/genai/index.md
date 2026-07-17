---
title: Generative AI
tags:
  - genai
  - "difficulty: beginner"
last_reviewed: 2026-07
---

## GenAI Landscape

```mermaid
mindmap
  root(("Generative AI"))
    LLM Internals
      Tokenization
      Attention
      KV-Cache
      Decoding
    Inference
      Quantization
      Parallelism
      Speculative Decoding
    Pre-training
      Data Curation
      Objectives
      Scaling Laws
    Post-Training
      RLHF
      DPO
      Model Merging
    RAG & Grounding
      Retrieval
      Agentic RAG
      Text-to-SQL
    Agentic Systems
      Tool Use
      Multi-Agent
      MCP / A2A
    Multimodal
      Vision-Language
      Diffusion
      Speech
    Safety & Security
      Guardrails
      Alignment
      Red Teaming
```

# Generative AI

The definitive GenAI interview prep section — from LLM internals to production systems.

!!! tip "Preparing for a GenAI Interview at a Big Tech Company?"
    See [Company Interview Guides](../company-guides/index.md) — each big tech guide (Google, Meta, Microsoft, Amazon, Apple, Netflix, TikTok/ByteDance, NVIDIA) now includes GenAI-specific technical topics, preparation checklists, and quiz questions tailored to each company's GenAI products and infrastructure.

## Recently Added

- [Synthetic Data](synthetic-data/index.md) — Data generation, LLM labeling, self-improvement flywheels
- [Structured Grounding](structured-grounding/index.md) — Text-to-SQL, knowledge graph grounding, API-based retrieval
- [LLM Security](security/index.md) — Prompt injection, data/model poisoning, supply chain, red teaming
- [Alignment](alignment/index.md) — RLHF failure modes, scalable oversight, open problems
- [Comparisons](comparisons/index.md) — RAG vs. fine-tuning, open vs. closed models, agents vs. pipelines, and more

## Sections

| Section | What It Covers | Pages |
|---------|---------------|-------|
| [LLM Internals](llm-internals/index.md) | Tokenization, positional encodings, attention variants, KV-cache, decoding, context windows, MoE, interpretability, SSMs, diffusion LMs, efficient transformers | 15 |
| [Inference Optimization](inference-optimization/index.md) | Quantization, model parallelism, continuous batching, speculative decoding, serving frameworks, GPU memory, cost optimization, small LMs, long context, KV-cache optimization, prefix caching, hardware | 16 |
| [Pre-training](pretraining/index.md) | Training objectives, data curation, training infrastructure, training dynamics & scaling laws | 5 |
| [Reasoning & Test-Time Compute](reasoning/index.md) | Test-time compute, latent reasoning, reasoning RL, agentic RL, reasoning distillation, reward modeling, PRMs | 8 |
| [Post-Training](post-training/index.md) | Post-training pipeline, advanced preference optimization, model merging | 4 |
| [Multimodal AI](multimodal/index.md) | Vision-language models, diffusion, text-to-image, speech, video, 3D, robotics, multimodal RAG, native multimodal, any-to-any generation, flow matching | 13 |
| [RAG](rag/rag-fundamentals.md) | Fundamentals, chunking, embeddings, vector DBs, retrieval, reranking, advanced RAG, agentic RAG, corrective RAG, conversational RAG, domain-specific RAG, CAG, streaming, federated, evaluation | 15 |
| [Structured Grounding](structured-grounding/index.md) | Text-to-SQL, knowledge graph grounding, API-based retrieval, hybrid retrieval architectures | 5 |
| [Comparisons](comparisons/index.md) | RAG vs. fine-tuning, open vs. closed models, agents vs. pipelines, flow matching vs. diffusion, native vs. modular multimodal, prompt vs. context engineering, autoregressive vs. diffusion LMs | 8 |
| [Prompt Engineering](prompt-engineering/prompting-techniques.md) | Prompting techniques, chain-of-thought, few-shot, prompt security | 4 |
| [Context Engineering](context-engineering/index.md) | Context budgeting, context rot, compaction & memory, agent harness engineering | 5 |
| [Agentic Systems](agentic-systems/tool-use.md) | Tool use, agent architectures, multi-agent orchestration, MCP/A2A protocols, memory & state, computer use, deep research, coding agents, reflection, HITL, deterministic workflows, safety guardrails | 17 |
| [Production Patterns](production-patterns/index.md) | Structured output, streaming, LLM observability, model routing, caching strategies, agentic RAG production | 7 |
| [AI Engineering](ai-engineering/index.md) | LLM app lifecycle, evaluation-driven development, LLMOps platforms, prompt management, production monitoring | 6 |
| [Synthetic Data](synthetic-data/index.md) | Synthetic data generation, LLM data labeling, self-improvement & data flywheels | 4 |
| [Guardrails & Safety](guardrails-safety/hallucination-detection.md) | Hallucination detection, content filtering, alignment, red teaming, bias, copyright, watermarking, unlearning, regulation | 9 |
| [LLM Security](security/index.md) | Prompt injection, data/model poisoning, supply chain security, excessive agency, RAG vector attacks, red teaming, security architecture | 8 |
| [Alignment](alignment/index.md) | RLHF failure modes, scalable oversight, alignment open problems | 4 |
| [Evaluation](evaluation/llm-evaluation-frameworks.md) | LLM evaluation frameworks, human evaluation, benchmarks, agent evaluation, benchmark contamination, dynamic evaluation | 6 |

```mermaid
mindmap
  root(Generative AI)
    LLM Internals
      Tokenization
      KV-Cache
      MoE
    Inference Optimization
      Quantization
      Serving
      GPU Memory
    RAG
      Retrieval
      Generation
      Evaluation
    Agentic Systems
      Tool Use
      Multi-Agent
      Memory
    Safety
      Hallucination
      Alignment
      Red Teaming
```

---

## Learning Paths

### For Beginners (New to GenAI)

1. Start: [LLM Internals](llm-internals/index.md) — understand tokenization, attention, and decoding
2. Then: [Prompt Engineering](prompt-engineering/prompting-techniques.md) — learn to interact with LLMs effectively
3. Next: [RAG](rag/rag-fundamentals.md) — ground LLMs in your data
4. Finally: [Evaluation](evaluation/llm-evaluation-frameworks.md) — measure quality

### For ML Engineers (Building GenAI Systems)

1. [Inference Optimization](inference-optimization/index.md) — serve models efficiently
2. [Production Patterns](production-patterns/index.md) — structured output, streaming, caching
3. [AI Engineering](ai-engineering/index.md) — LLMOps and evaluation-driven development
4. [Guardrails & Safety](guardrails-safety/hallucination-detection.md) — production safety

### For Research Scientists (Pushing Boundaries)

1. [Reasoning & Test-Time Compute](reasoning/index.md) — o1, DeepSeek-R1, inference scaling
2. [Post-Training](post-training/index.md) — RLHF, DPO, preference optimization
3. [Alignment](alignment/index.md) — scalable oversight, open problems
4. [Multimodal AI](multimodal/index.md) — vision-language, diffusion, video

### For Agentic AI Roles

1. [Agentic Systems](agentic-systems/tool-use.md) — tool use, orchestration, memory
2. [Context Engineering](context-engineering/index.md) — manage long contexts effectively
3. [Structured Grounding](structured-grounding/index.md) — text-to-SQL, API retrieval
4. [LLM Security](security/index.md) — prompt injection, data poisoning

<div class="topic-nav" data-graph='{"current":{"id":"genai","label":"GenAI","url":"./"},"related":[{"id":"llm-internals","label":"LLM Internals","url":"llm-internals/index.md","desc":"Tokenization, KV-cache, attention variants, decoding"},{"id":"rag","label":"RAG","url":"rag/rag-fundamentals.md","desc":"Chunking, embeddings, retrieval, reranking"},{"id":"agentic-systems","label":"Agentic Systems","url":"agentic-systems/tool-use.md","desc":"Tool use, multi-agent, memory, orchestration"},{"id":"inference-optimization","label":"Inference Optimization","url":"inference-optimization/index.md","desc":"Quantization, speculative decoding, vLLM, continuous batching"},{"id":"multimodal","label":"Multimodal AI","url":"multimodal/vision-language-models.md","desc":"VLMs, diffusion, video, audio"},{"id":"alignment","label":"Alignment","url":"alignment/index.md","desc":"RLHF failure modes, scalable oversight, frontier safety"},{"id":"deep-learning","label":"Deep Learning","url":"../deep-learning/index.md","desc":"Architectures, optimization, training practices"}]}'></div>
