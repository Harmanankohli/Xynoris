---
title: Generative AI
tags:
  - genai
  - "difficulty: beginner"
last_reviewed: 2026-07
---

## GenAI Landscape

```mermaid
flowchart LR
    ROOT["Generative AI"]

    subgraph SG0["LLM Internals"]
        N0_0["Tokenization"]
        N0_1["Attention"]
        N0_2["KV-Cache"]
        N0_3["Decoding"]
    end

    subgraph SG1["Inference"]
        N1_0["Quantization"]
        N1_1["Parallelism"]
        N1_2["Speculative Decoding"]
    end

    subgraph SG2["Pre-training"]
        N2_0["Data Curation"]
        N2_1["Objectives"]
        N2_2["Scaling Laws"]
    end

    subgraph SG3["Post-Training"]
        N3_0["RLHF"]
        N3_1["DPO"]
        N3_2["Model Merging"]
    end

    subgraph SG4["RAG & Grounding"]
        N4_0["Retrieval"]
        N4_1["Agentic RAG"]
        N4_2["Text-to-SQL"]
    end

    subgraph SG5["Agentic Systems"]
        N5_0["Tool Use"]
        N5_1["Multi-Agent"]
        N5_2["MCP / A2A"]
    end

    subgraph SG6["Multimodal"]
        N6_0["Vision-Language"]
        N6_1["Diffusion"]
        N6_2["Speech"]
    end

    subgraph SG7["Safety & Security"]
        N7_0["Guardrails"]
        N7_1["Alignment"]
        N7_2["Red Teaming"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4
    ROOT --> SG5
    ROOT --> SG6
    ROOT --> SG7

linkStyle default stroke:#888,stroke-width:1.5px;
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
flowchart LR
    ROOT["Generative AI"]

    subgraph SG0["LLM Internals"]
        N0_0["Tokenization"]
        N0_1["KV-Cache"]
        N0_2["MoE"]
    end

    subgraph SG1["Inference Optimization"]
        N1_0["Quantization"]
        N1_1["Serving"]
        N1_2["GPU Memory"]
    end

    subgraph SG2["RAG"]
        N2_0["Retrieval"]
        N2_1["Generation"]
        N2_2["Evaluation"]
    end

    subgraph SG3["Agentic Systems"]
        N3_0["Tool Use"]
        N3_1["Multi-Agent"]
        N3_2["Memory"]
    end

    subgraph SG4["Safety"]
        N4_0["Hallucination"]
        N4_1["Alignment"]
        N4_2["Red Teaming"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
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
