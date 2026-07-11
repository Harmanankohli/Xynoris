---
title: "LLM Inference & Serving"
tags:
  - genai
  - inference
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# LLM Inference & Serving

## TL;DR

Inference cost is the #1 blocker for GenAI adoption at scale — and the hottest hiring area in infrastructure. A model at $0.01/request works for search; $0.10 for customer support; $1.00 only for premium enterprise. Inference optimization is the difference between a demo and a product. This section covers the full stack: serving frameworks, continuous batching, quantization, model parallelism, speculative decoding, GPU memory management, and cost optimization.

## The Inference Optimization Stack

```mermaid
graph TB
    subgraph "Model Optimization"
        A[Quantization] --> B[Model Parallelism]
    end

    subgraph "Serving Infrastructure"
        B --> C[Continuous Batching]
        C --> D[Serving Framework]
    end

    subgraph "Cost Management"
        D --> E[Caching]
        E --> F[Model Routing]
    end

    style A fill:#fff3e0
    style F fill:#e8f5e9
```

Each layer of the stack addresses a different bottleneck:

| Layer | Bottleneck | Solution |
|-------|-----------|----------|
| Quantization | Model too large for GPU memory | Reduce precision (FP16 → INT4) |
| Parallelism | Single GPU too slow | Split across multiple GPUs |
| Batching | Low GPU utilization | Process multiple requests together |
| Serving framework | Manual infrastructure management | Automated scheduling, memory management |
| Caching | Redundant computation | Reuse previous results |
| Routing | Overpaying for simple queries | Match model to query complexity |

## Key Metrics

| Metric | Definition | Why It Matters |
|--------|-----------|----------------|
| **TTFT** (Time to First Token) | Latency from request to first output token | User perception of responsiveness |
| **TBT** (Time Between Tokens) | Latency between consecutive output tokens | Streaming smoothness |
| **Throughput** | Tokens generated per second (across all requests) | Cost efficiency |
| **MFU** (Model FLOPS Utilization) | % of theoretical GPU compute actually used | Hardware efficiency |
| **P99 Latency** | 99th percentile end-to-end latency | SLA compliance |

## Prerequisite Self-Assessment

1. Can you calculate how much GPU memory a 70B model needs at FP16? At INT4?
2. What's the difference between tensor parallelism and pipeline parallelism?
3. Why is LLM decode phase memory-bound while prefill is compute-bound?
4. How does paged attention reduce memory fragmentation?
5. When does self-hosting become cheaper than API calls?

## Recommended Reading Order

| Order | Page | Why |
|-------|------|-----|
| 1 | [Quantization](quantization.md) | Reduce model size — most impactful single optimization |
| 2 | [Model Parallelism](model-parallelism.md) | Distribute across GPUs when one isn't enough |
| 3 | [Continuous Batching](continuous-batching.md) | Maximize GPU utilization |
| 4 | [Serving Frameworks](serving-frameworks.md) | Production infrastructure comparison |
| 5 | [GPU Memory Management](gpu-memory-management.md) | Budget and plan GPU resources |
| 6 | [Cost Optimization](cost-optimization.md) | Reduce spend at the application layer |
| 7 | [Small Language Models](small-language-models.md) | Efficient model deployment, edge inference, distillation |

## Pages in This Section

- [Quantization](quantization.md) — GPTQ, AWQ, GGUF, INT4/INT8/FP8
- [Model Parallelism](model-parallelism.md) — Tensor, pipeline, sequence parallelism, FSDP, ZeRO
- [Continuous Batching](continuous-batching.md) — Iteration-level scheduling, prefill-decode disaggregation
- [Serving Frameworks](serving-frameworks.md) — vLLM, TGI, TensorRT-LLM, Ollama, SGLang
- [GPU Memory Management](gpu-memory-management.md) — Memory budgeting, roofline model, GPU comparison
- [Cost Optimization](cost-optimization.md) — Token economics, caching, routing, distillation
- [Small Language Models](small-language-models.md) — Efficient models for edge deployment, distillation, and domain-specific use cases
- [MoE Offloading & Expert Streaming](moe-inference-offloading.md) — Running MoE models on consumer hardware via expert weight streaming from disk
