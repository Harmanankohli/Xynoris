---
title: "LLM Inference & Serving"
tags:
  - genai
  - inference
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# LLM Inference & Serving

## Why Inference Optimization Matters

The hottest hiring area in GenAI is inference infrastructure. Companies like Anthropic, OpenAI, Google, Amazon (Bedrock), and GPU-cloud startups are all competing on inference efficiency. The reason is simple: **inference cost is the #1 blocker for GenAI adoption at scale**.

A model that costs $0.01 per request is viable for a search engine. At $0.10, it's viable for customer support. At $1.00, only premium enterprise use cases work. Inference optimization is the difference between a demo and a product.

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

## Pages in This Section

- [Quantization](quantization.md) — GPTQ, AWQ, GGUF, INT4/INT8/FP8
- [Model Parallelism](model-parallelism.md) — Tensor, pipeline, sequence parallelism, FSDP, ZeRO
- [Continuous Batching](continuous-batching.md) — Iteration-level scheduling, prefill-decode disaggregation
- [Serving Frameworks](serving-frameworks.md) — vLLM, TGI, TensorRT-LLM, Ollama, SGLang
- [GPU Memory Management](gpu-memory-management.md) — Memory budgeting, roofline model, GPU comparison
- [Cost Optimization](cost-optimization.md) — Token economics, caching, routing, distillation
