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

```mermaid
flowchart LR
    ROOT["Inference Optimization"]

    subgraph SG0["Quantization"]
        N0_0["GPTQ"]
        N0_1["AWQ"]
        N0_2["GGUF"]
    end

    subgraph SG1["Model Parallelism"]
        N1_0["Tensor"]
        N1_1["Pipeline"]
        N1_2["Sequence"]
    end

    SG2["Continuous Batching"]

    subgraph SG3["Serving Frameworks"]
        N3_0["vLLM"]
        N3_1["TGI"]
        N3_2["TensorRT-LLM"]
    end

    SG4["GPU Memory Management"]

    SG5["Cost Optimization"]

    SG6["Small Language Models"]

    SG7["MoE Offloading"]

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the #1 blocker for GenAI adoption at scale according to this section?", "options": ["Model accuracy", "Training time", "Inference cost", "Data availability"], "correct": 2, "explanation": "Inference cost is the #1 blocker for GenAI adoption at scale. A model at $0.01/request works for search; $0.10 for customer support; $1.00 only for premium enterprise. The difference between these cost points determines whether a GenAI feature is a demo or a viable product. Inference optimization is the most in-demand infrastructure skill in 2026."}, {"question": "Why is the LLM decode phase memory-bound while prefill is compute-bound?", "options": ["Decode uses more complicated algorithms", "During decode, we generate one token at a time with full attention over the KV-cache, making memory bandwidth the bottleneck; prefill processes many tokens in parallel, maximizing compute", "Decode always uses quantization while prefill does not", "Prefill loads the model weights while decode does not"], "correct": 1, "explanation": "During prefill, the model processes the entire prompt in parallel — lots of matrix multiplications that saturate GPU compute. During decode, we generate one token at a time, and each token must attend to the entire KV-cache (memory bandwidth bottleneck). This asymmetry is why techniques like continuous batching (maximizing prefill parallelism) and KV-cache optimization (reducing memory traffic) are so important."}, {"question": "What is the purpose of continuous batching in LLM serving?", "options": ["To reduce model size", "To process multiple requests together at the iteration level, maximizing GPU utilization by filling empty compute with shorter sequences", "To cache model weights in GPU memory", "To quantize activations dynamically"], "correct": 1, "explanation": "Continuous batching processes multiple requests together at the iteration level (not request level). When a sequence in the batch finishes, the serving framework immediately swaps in a new request without waiting for the entire batch to complete. This maximizes GPU utilization by ensuring compute cores are always busy, dramatically improving throughput. vLLM pioneered this technique and it&#39;s now standard in production serving."}]'></div>
