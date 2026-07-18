---
title: Model Compression & Edge Deployment
tags:
  - deep-learning
  - model-compression
  - edge-deployment
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Model Compression & Edge Deployment

## Compression Methods

```mermaid
flowchart LR
    Model["Large Model"] --> Quant["Quantization"]
    Model --> Prune["Pruning"]
    Model --> Distill["Knowledge Distillation"]
    Quant --> Efficient["Efficient Deployment"]
    Prune --> Efficient
    Distill --> Efficient

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Model compression reduces the computational and memory requirements of neural networks while preserving accuracy. The four pillars — **pruning**, **quantization**, **knowledge distillation**, and **efficient architecture design** — are often combined in a compound pipeline (prune → distill → quantize → deploy). A well-compressed model achieves 10–100× size reduction with 90–98% accuracy retention. The choice of compression strategy depends on the deployment target: mobile NPUs favor structured pruning and INT8 quantization, microcontrollers demand extreme compression (INT4 or smaller), and cloud GPUs benefit from FP8/INT8 with batch-serving optimizations. This section unifies the full pipeline from training through hardware-specific deployment.

## Intuition

Think of packing a suitcase for a trip. You could bring your entire wardrobe (the full-precision model), but your suitcase has a weight limit (the device's memory and compute budget). Compression is the art of choosing which items to leave behind (pruning), folding them more efficiently (quantization), and buying travel-sized versions that work just as well (distillation). The goal is to arrive with everything you need while staying under the limit.

The key insight: not all parameters contribute equally. A small fraction of weights, channels, or attention heads carry the majority of the model's knowledge. Compression identifies and preserves these critical components while aggressively reducing the rest.

## How It Works

### The Compression Pipeline

A typical compound compression pipeline follows a specific order — each stage builds on the previous one's reductions:

```mermaid
graph LR
    A[Full Model] --> B[Pruning]
    B --> C[Knowledge Distillation]
    C --> D[Quantization]
    D --> E[Hardware Optimization]
    E --> F[Edge Deployment]

    B -->|"Remove redundant<br/>weights/channels"| B1[Sparse Model]
    C -->|"Transfer knowledge<br/>to smaller student"| C1[Compact Model]
    D -->|"Reduce precision<br/>FP32 → INT8/INT4"| D1[Quantized Model]
    E -->|"Operator fusion,<br/>graph optimization"| E1[Optimized Runtime]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Order matters:** Prune first (reduce structure), then distill (transfer knowledge to a smaller model), then quantize (reduce precision). Quantizing before pruning is suboptimal because quantization error compounds with pruning error.

### Compression Techniques at a Glance

| Technique | Compression Ratio | Accuracy Impact | Hardware Speedup | Retraining Needed? |
|-----------|-------------------|-----------------|------------------|--------------------|
| **Unstructured pruning** | 2–10× | Low (with fine-tuning) | Limited (needs sparse HW) | Yes |
| **Structured pruning** | 2–4× | Moderate | Yes (on all HW) | Yes |
| **INT8 quantization** | 4× | Minimal (<1%) | Yes | No (PTQ) |
| **INT4 quantization** | 8× | Low–moderate | Yes (GPU) | Optional (QAT) |
| **Knowledge distillation** | 5–10× | Moderate | Yes (smaller model) | Yes (train student) |
| **NAS / efficient arch** | 2–10× | Designed-in | Yes | N/A (from scratch) |

### Deployment Target Constraints

```mermaid
graph TD
    A[Deployment Target] --> B{Device Type}
    B --> C[Mobile Phone]
    B --> D[IoT / MCU]
    B --> E[Automotive]
    B --> F[Cloud GPU]

    C --> C1["1-6 GB RAM<br/>NPU acceleration<br/>INT8/INT4"]
    D --> D1["256KB-64MB RAM<br/>Real-time constraints<br/>INT8/binary"]
    E --> E1["Safety-critical<br/>Deterministic latency<br/>INT8/FP16"]
    F --> F1["Batch serving<br/>High throughput<br/>FP8/INT8"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Combining Compression with Serving

Compression doesn't exist in isolation — it interacts with [quantization for LLM serving](../../genai/inference-optimization/quantization.md) and [knowledge distillation](../training-practices/knowledge-distillation.md) for model quality. A production pipeline might:

1. Train a large teacher model
2. Distill to a student 5–10× smaller
3. Prune the student (structured for hardware speedup)
4. Quantize to INT8 or INT4 for deployment
5. Deploy with operator fusion and graph optimization

Each stage is covered in depth in the pages that follow.

## Interview Angle

**What interviewers ask:**

- "How would you compress a model for deployment on a mobile phone?" — Start with the target's memory and latency constraints. Use structured pruning to reduce model size with actual speedup, quantize to INT8 (mobile NPUs handle this natively), and consider distilling to a purpose-built efficient architecture (MobileNet, EfficientNet). Benchmark on the target device — theoretical FLOPs reduction doesn't always translate to wall-clock speedup.
- "What is the difference between pruning and quantization?" — Pruning removes parameters entirely (sets weights to zero or removes channels), reducing model size and potentially FLOPs. Quantization reduces the numerical precision of remaining parameters (FP32 → INT8), reducing memory and leveraging faster integer arithmetic. They're complementary — you can do both.
- "Why does the order of compression stages matter?" — Pruning before quantization is better because quantization error compounds with pruning error. If you quantize first, the pruning decision is based on already-degraded weights. Distillation after pruning lets the student learn from a teacher that has already been structurally simplified.
- "When would you choose compression over training a smaller model from scratch?" — When you have a well-performing large model and limited data/compute for training from scratch, when the task requires the large model's knowledge, or when you need to support multiple deployment targets from a single trained model. Training from scratch is better when you have ample data and a clear architecture target.
- "What metrics matter for edge deployment beyond accuracy?" — Latency (cold start and warm), memory peak, power consumption, thermal throttling behavior, and model load time. A model that's 0.5% more accurate but causes thermal throttling after 30 seconds is worse for a phone.

## Common Mistakes

- **Compressing without measuring on target hardware**: FLOPs reduction doesn't guarantee wall-clock speedup. Memory bandwidth, operator fusion support, and hardware-specific optimizations matter more. Always benchmark on the actual deployment device.
- **Applying compression uniformly**: Different layers have different sensitivity. The first and last layers, attention output projections, and skip connections are typically more sensitive to compression. Use sensitivity analysis to assign per-layer compression ratios.
- **Skipping fine-tuning after pruning**: Pruned models without fine-tuning lose significant accuracy. Even a few epochs of fine-tuning on the original training data recovers most of the loss.
- **Ignoring the compression-accuracy Pareto frontier**: Don't optimize for maximum compression — find the point on the Pareto curve where further compression causes disproportionate accuracy loss. This point is task-dependent.
- **Not accounting for quantization overhead**: Quantization requires calibration data, and the quantized model may behave differently on edge cases. Test on representative data from the deployment distribution.

## Connections

- **[Knowledge Distillation](../training-practices/knowledge-distillation.md)**: Distillation is a core compression technique — transfer knowledge from a large teacher to a smaller student optimized for deployment.
- **[Quantization for LLM Serving](../../genai/inference-optimization/quantization.md)**: Detailed coverage of GPTQ, AWQ, SmoothQuant, and GGUF formats for LLM inference.
- **[Mixed Precision Training](../training-practices/mixed-precision.md)**: Understanding FP16/BF16 training is prerequisite to understanding quantization — the precision tradeoffs are the same.
- **[Batch Normalization](../optimization/batch-normalization.md)**: Batch norm layers interact with quantization — their statistics need special handling during QAT.
- **[Transformers](../architectures/transformers.md)**: Transformer architectures have specific compression opportunities (attention head pruning, layer removal) covered in the pruning page.

## Where to go next

- [Pruning](pruning.md) — Unstructured, structured, and semi-structured pruning techniques
- [Quantization Pipeline](quantization-pipeline.md) — PTQ, QAT, mixed-precision, and hardware-specific optimization
- [Compression-Aware Training](compression-aware-training.md) — NAS, efficient architectures, and compound compression
- [Edge Deployment](edge-deployment.md) — Mobile, IoT, automotive targets and runtimes

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the recommended order for a compound compression pipeline?", "options": ["Quantize → Prune → Distill", "Prune → Distill → Quantize", "Distill → Quantize → Prune", "The order does not matter"], "correct": 1, "explanation": "Prune first to remove redundant structure, then distill to transfer knowledge to a compact model, then quantize to reduce precision. Quantizing before pruning is suboptimal because quantization error compounds with pruning error — pruning decisions would be based on already-degraded weights."}, {"question": "Why does FLOPs reduction not always translate to wall-clock speedup on edge devices?", "options": ["FLOPs is an inaccurate theoretical measure", "Memory bandwidth, operator fusion support, and hardware-specific bottlenecks often dominate over raw compute, so reduced FLOPs may not reduce actual latency", "Edge devices do not support floating-point operations", "FLOPs reduction always translates to proportional speedup"], "correct": 1, "explanation": "Edge devices are often memory-bandwidth-bound, not compute-bound. Removing 50% of FLOPs in a pattern that breaks operator fusion or increases memory access patterns can actually slow inference. Always benchmark on the target device."}, {"question": "Which compression technique provides actual hardware speedup on all devices without requiring specialized sparse hardware?", "options": ["Unstructured pruning", "Structured pruning", "INT4 quantization", "Binary quantization"], "correct": 1, "explanation": "Structured pruning removes entire channels, layers, or attention heads, producing a dense smaller model that runs efficiently on all hardware. Unstructured pruning creates sparse matrices that need specialized hardware (sparse tensor cores) for speedup. INT4 quantization also provides speedup but only on hardware with INT4 support."}, {"question": "Why are the first and last layers of a neural network more sensitive to compression?", "options": ["They have more parameters than middle layers", "The first layer processes raw input features and the last layer produces final predictions — errors here propagate to all subsequent layers or directly affect output quality", "They use different activation functions", "They are not more sensitive; all layers compress equally"], "correct": 1, "explanation": "The first layer transforms raw input into the model internal representation — any information lost here cannot be recovered by later layers. The last layer maps to the final output — errors directly affect predictions. Middle layers have more redundancy and can tolerate more compression."}]'