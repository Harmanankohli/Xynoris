---
title: "Serving Frameworks Comparison"
tags:
  - ml-system-design
  - comparisons
  - model-serving
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Serving Frameworks Comparison

## TL;DR

**TensorFlow Serving** is the standard for TF models. **Triton** (NVIDIA) is the most versatile — supports multiple frameworks, dynamic batching, and GPU optimization. **vLLM** is the best for LLM serving (PagedAttention). **TGI** (Hugging Face) is the easiest path for HuggingFace models. **Ray Serve** is best for complex multi-model pipelines. Choose based on your model framework, scale requirements, and infrastructure.

## Comparison Table

| Dimension | TF Serving | Triton | vLLM | TGI | Ray Serve |
|-----------|-----------|--------|------|-----|-----------|
| **Framework support** | TensorFlow only | TF, PyTorch, ONNX, TensorRT | Any HF model | HuggingFace models | Any Python model |
| **Dynamic batching** | Yes | Yes (advanced) | Yes (PagedAttention) | Yes | Yes |
| **GPU optimization** | Basic | TensorRT, CUDA graphs | PagedAttention, continuous batching | Quantization, FlashAttention | Basic |
| **Multi-model** | No | Yes (model ensemble) | No | No | Yes (complex DAGs) |
| **Latency** | Low | Lowest (TensorRT) | Low (LLM-optimized) | Low | Medium |
| **Throughput** | High | Highest | Highest (LLM) | High | Medium |
| **Ease of use** | Medium | Complex | Easy (LLM) | Easiest | Medium |
| **Best for** | TF models in production | Multi-framework, max perf | LLM serving | HuggingFace models | Complex pipelines |

## Decision Flowchart

```mermaid
graph TD
    A[What are you serving?] --> B{Model framework?}
    B -->|TensorFlow| C[TensorFlow Serving]
    B -->|PyTorch/ONNX| D{Serving LLMs?}
    B -->|HuggingFace| E{Serving LLMs?}
    D -->|Yes| F[vLLM]
    D -->|No| G[Triton]
    E -->|Yes| H[TGI or vLLM]
    E -->|No| I[TGI]
    B -->|Multiple models/complex DAG| J[Ray Serve]
```

## LLM-Specific Considerations

For LLM serving, the key differentiators are:

- **PagedAttention** (vLLM): Dynamically allocates KV-cache memory, reducing memory waste by 60–80%
- **Continuous batching** (vLLM, TGI): New requests join the batch mid-generation, maximizing GPU utilization
- **Quantization support**: INT8/INT4 for reducing memory and latency
- **Speculative decoding**: Use a small model to draft, large model to verify

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - You understand the trade-offs between frameworks
    - You can choose based on model type, scale, and infrastructure
    - You know why vLLM dominates LLM serving (PagedAttention)
    - You've thought about operational complexity, not just performance

**Common question phrasings:**

- "How would you serve a large language model at scale?"
- "What's the difference between Triton and vLLM?"
- "How do you optimize inference latency for a production model?"

## Connections

- **Related:** [Serving & Inference](../framework/serving-and-inference.md) — serving architecture patterns
- **Related:** [Inference Optimization](../../genai/inference-optimization/index.md) — optimization techniques
- **Related:** [GPU Memory Management](../../genai/inference-optimization/gpu-memory-management.md) — GPU optimization
- **Next:** [Vector DB Comparison](vector-db-comparison.md) — embedding serving

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "Which serving framework is best for LLM inference?",
    "options": [
      "TensorFlow Serving",
      "vLLM — PagedAttention and continuous batching optimize LLM throughput",
      "Ray Serve",
      "A simple Flask API"
    ],
    "correct": 1,
    "explanation": "vLLM'\''s PagedAttention dynamically allocates KV-cache memory, and continuous batching maximizes GPU utilization — making it the best choice for LLM serving."
  },
  {
    "question": "What is PagedAttention?",
    "options": [
      "A new attention mechanism",
      "A memory management technique that dynamically allocates KV-cache in pages, reducing memory waste",
      "A quantization method",
      "A batching strategy"
    ],
    "correct": 1,
    "explanation": "PagedAttention borrows from OS virtual memory — KV-cache is stored in non-contiguous pages, eliminating memory fragmentation and reducing waste by60-80%."
  },
  {
    "question": "When would you choose Triton over vLLM?",
    "options": [
      "Always — Triton is better",
      "When serving non-LLM models (vision, NLP) across multiple frameworks",
      "When serving only LLMs",
      "When you need the easiest setup"
    ],
    "correct": 1,
    "explanation": "Triton supports multiple frameworks (TF, PyTorch, ONNX, TensorRT) and is optimized for general ML models. vLLM is specialized for LLMs."
  },
  {
    "question": "What is the main advantage of Ray Serve over other frameworks?",
    "options": [
      "Lowest latency",
      "Support for complex multi-model pipelines with arbitrary Python logic",
      "Best LLM support",
      "Easiest setup"
    ],
    "correct": 1,
    "explanation": "Ray Serve handles complex DAGs of models, supports arbitrary Python logic, and is ideal for multi-model pipelines (e.g., embedding → ranking → LLM)."
  },
  {
    "question": "Which framework is easiest for serving HuggingFace models?",
    "options": [
      "Triton",
      "TGI (Text Generation Inference) — designed for HuggingFace models",
      "TensorFlow Serving",
      "vLLM"
    ],
    "correct": 1,
    "explanation": "TGI is built by Hugging Face specifically for serving their model ecosystem, with easy deployment, quantization support, and optimized inference."
  }
]'></div>
