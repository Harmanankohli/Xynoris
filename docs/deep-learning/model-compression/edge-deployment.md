---
title: Edge Deployment
tags:
  - deep-learning
  - model-compression
  - edge-deployment
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Edge Deployment

## TL;DR

Edge deployment brings ML models from cloud servers to devices with strict constraints on memory, compute, power, and latency. Each target — **mobile** (phones, tablets), **IoT/embedded** (microcontrollers, sensors), **automotive** (ADAS, autonomous driving), and **robotics** (real-time control) — has distinct requirements shaping the optimization strategy. The deployment pipeline converts trained models through **ONNX** to target-specific runtimes: **TensorRT** (NVIDIA), **Core ML** (Apple), **TFLite/MediaPipe** (Google), **ExecuTorch** (Meta). On-device LLMs are now practical via **llama.cpp**, **MLX**, and **MediaPipe LLM Inference API**. Benchmarking must measure latency (cold/warm), memory peak, power consumption, and thermal behavior — not just accuracy.

???+ eli5 "🧸 Explain Like I'm 5"
    Training a model on a cloud server is like cooking in a huge industrial kitchen — unlimited gas burners, giant ovens, as many assistants as you want. Edge deployment is repacking that recipe to work on a tiny camp stove. You can't bring the industrial oven, so you simplify the recipe: fewer ingredients (quantization), smaller portions (pruning), and faster prep steps (operator fusion). The goal is the same delicious dish, but using only what fits in a backpack.

## Intuition

Deploying a model to an edge device is like shipping a package internationally. The model (package) must pass through customs (conversion pipeline), fit the destination country's regulations (hardware constraints), and arrive on time (latency budget). A model that runs perfectly on a cloud GPU may be completely impractical on a phone — not because the phone can't run neural networks, but because the specific operators, memory patterns, and precision requirements don't match the device's capabilities.

The critical shift: cloud deployment optimizes for throughput (process many requests in parallel), while edge deployment optimizes for latency (respond to one request as fast as possible) and power (don't drain the battery).

## How It Works

### Deployment Targets and Constraints

```mermaid
graph TD
    A[Edge Deployment Targets] --> B[Mobile]
    A --> C[IoT / Embedded]
    A --> D[Automotive]
    A --> E[Robotics]

    B --> B1["1-6 GB RAM<br/>NPU: Apple ANE, Qualcomm Hexagon<br/>Power: battery-constrained<br/>Frameworks: Core ML, TFLite, NNAPI"]
    C --> C1["256KB-64MB RAM<br/>MCU: ARM Cortex-M, ESP32<br/>Power: ultra-low (mW)<br/>Frameworks: TFLite Micro, ONNX RT"]
    D --> D1["4-32 GB RAM<br/>GPU: NVIDIA Orin, Qualcomm Ride<br/>Safety: ASIL-D, deterministic<br/>Frameworks: TensorRT, TIDL"]
    E --> E1["2-16 GB RAM<br/>GPU: Jetson, custom accelerators<br/>Latency: real-time control loops<br/>Frameworks: TensorRT, ROS2"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Target | Typical Model Size | Latency Budget | Power Budget | Key Constraint |
|--------|-------------------|----------------|--------------|----------------|
| **Mobile phone** | 5–100 MB | <30 ms | <5 W | Battery life, thermal throttling |
| **IoT sensor** | 100 KB–10 MB | <100 ms | <100 mW | Extreme memory/power limits |
| **Automotive ADAS** | 50–500 MB | <20 ms (deterministic) | <50 W | Safety certification, reliability |
| **Robotics** | 10–200 MB | <10 ms (control loop) | <30 W | Real-time, multi-model |

### Model Conversion Pipeline

Models typically flow from training frameworks through an interchange format to target-specific runtimes:

```mermaid
graph LR
    A["PyTorch / TensorFlow"] -->|"torch.onnx.export<br/>tf2onnx"| B[ONNX]
    B -->|"onnx2trt"| C[TensorRT]
    B -->|"coremltools"| D[Core ML]
    B -->|"TFLiteConverter"| E[TFLite]
    A -->|"torch.export"| F[ExecuTorch]
    A -->|"Export + GGUF"| G["llama.cpp / MLX"]

    C --> C1["NVIDIA GPU / Jetson"]
    D --> D1["Apple Neural Engine"]
    E --> E1["Android NNAPI / MCU"]
    F --> F1["Mobile / Edge (Meta)"]
    G --> G1["CPU / Apple Silicon"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Common conversion issues include unsupported operators (custom ops need rewriting), dynamic shapes (some runtimes require fixed shapes), control flow (hard to represent in ONNX), and quantization mismatch (recalibrate after conversion if accuracy drops).

### Runtimes and Frameworks

**ONNX Runtime** is the cross-platform standard — supports CPU, CUDA, TensorRT, OpenVINO, Core ML, and NNAPI as execution providers. **TensorRT** (NVIDIA) delivers 2–5× speedup via layer fusion and kernel auto-tuning. **Core ML** targets Apple Neural Engine. **TFLite** handles mobile/embedded with INT8 support and TFLite Micro for microcontrollers. **ExecuTorch** (Meta) is PyTorch-native with hardware backend delegation.

### On-Device LLMs

Running language models on consumer hardware is now practical. **llama.cpp** is the de facto standard — a C/C++ engine supporting GGUF quantization (Q2_K through Q8_0) on CPU with optional GPU offload. **MLX** (Apple) leverages unified memory on Apple Silicon. **MediaPipe LLM Inference API** provides high-level LLM deployment on Android, iOS, and web. Llama 3 8B at INT4 achieves ~15 tokens/sec on iPhone 15 Pro (~5 GB) and ~30 tokens/sec on Jetson Orin (~6 GB).

### Edge-Specific Optimizations

**Operator fusion** combines multiple operations (e.g., Conv + BatchNorm + ReLU) into a single kernel, eliminating intermediate memory round-trips — critical on memory-bandwidth-limited edge devices. **Memory planning** pre-allocates tensor buffers and reuses memory for non-overlapping tensors. **Streaming inference** processes one token at a time with KV-cache for generative models. **Dynamic inference with early exit** adds exit points at intermediate layers, saving 30–50% of compute for "easy" inputs. **Model caching** avoids cold-start compilation overhead on subsequent launches.

### Benchmarking Methodology

Accurate edge benchmarking requires measuring on the target device. Key metrics: cold-start latency (first inference, includes compilation), warm latency at p50/p95/p99 (steady-state after warmup), memory peak (activations and KV-cache multiply the footprint), power consumption, and thermal behavior over sustained runs.

## Interview Angle

**What interviewers ask:**

- "How would you deploy a model to an iOS device?" — Convert from PyTorch to ONNX to Core ML using `coremltools`. Quantize to INT8 for Neural Engine acceleration. Profile on the target device (not simulator). Handle dynamic shapes carefully — Core ML prefers fixed shapes for ANE.
- "How do you benchmark a model on an edge device accurately?" — Measure cold-start latency separately from warm latency. Warm up the device (10+ inferences) before measuring. Report p50/p95/p99 latency. Profile thermal behavior over sustained runs — devices throttle after 30–60 seconds.
- "What is operator fusion and why does it matter?" — Operator fusion combines multiple operations into a single kernel, eliminating intermediate memory reads/writes. On memory-bandwidth-limited edge devices, this can provide 2–3× speedup.
- "How do you run an LLM on a phone?" — Use llama.cpp (CPU), MLX (Apple Silicon), or ExecuTorch. Quantize to INT4 using GGUF. Use KV-cache for autoregressive generation. Target 10–20 tokens/sec for usable chat.

## Common Mistakes

- **Benchmarking on a laptop, not the target device**: A model that runs at 5ms on a MacBook Pro may take 50ms on a phone. Always benchmark on actual deployment hardware.
- **Ignoring cold-start latency**: The first inference includes compilation and memory allocation — 10–100× slower than subsequent inferences. Pre-warm the model at app launch.
- **Not accounting for the full pipeline**: Pre-processing, post-processing, and CPU↔GPU data transfer can dominate end-to-end latency. Profile the entire pipeline.
- **Forgetting model size vs runtime memory**: A 100 MB model may require 500 MB of runtime memory for activations, KV-cache, and intermediate buffers.

## Connections

- **[Quantization Pipeline](quantization-pipeline.md)**: INT8/INT4 quantization is the primary compression technique for edge deployment.
- **[Pruning](pruning.md)**: Structured pruning produces smaller dense models for edge hardware.
- **[Knowledge Distillation](../training-practices/knowledge-distillation.md)**: Distill to a small student optimized for edge constraints.
- **[Compression-Aware Training](compression-aware-training.md)**: NAS finds architectures optimized for specific hardware targets.

## Where to go next

- [Quantization Pipeline](quantization-pipeline.md) — Precision reduction for deployment
- [Pruning](pruning.md) — Weight removal techniques
- [Compression-Aware Training](compression-aware-training.md) — Design efficient models from scratch
- [Knowledge Distillation](../training-practices/knowledge-distillation.md) — Transfer to smaller models

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is cold-start latency important for mobile app deployment, and how do you mitigate it?", "options": ["Cold-start latency is not important because users only experience it once", "Cold-start latency (first inference) includes model compilation and memory allocation, which can be 10-100x slower than warm inference; mitigate by pre-warming the model at app launch", "Cold-start latency is only relevant for cloud deployment", "Cold-start latency can be eliminated entirely by using quantized models"], "correct": 1, "explanation": "The first inference after loading a model triggers runtime compilation (operator fusion, kernel selection), memory allocation for activation buffers, and hardware initialization. This can take 500ms-5s versus 5-30ms for warm inference. Pre-warming during app startup (before the user needs the model) hides this latency from the user experience."}, {"question": "What is operator fusion and why is it particularly impactful on edge devices?", "options": ["Operator fusion combines model weights to reduce file size", "Operator fusion combines multiple operations (e.g., Conv + BatchNorm + ReLU) into a single kernel, eliminating intermediate memory reads/writes; this is especially impactful on edge devices because they are memory-bandwidth-limited, not compute-limited", "Operator fusion is a training technique that speeds up backpropagation", "Operator fusion merges multiple models into one"], "correct": 1, "explanation": "Edge devices typically have limited memory bandwidth relative to their compute capacity. Each separate operation requires reading input from and writing output to memory. Fusion eliminates these intermediate memory round-trips — Conv+BN+ReLU fused into one kernel reads input once and writes output once instead of three round-trips. This can provide 2-3x speedup on memory-bound devices."}, {"question": "Why should you benchmark on the actual target device rather than a development machine?", "options": ["Development machines and target devices always produce identical performance", "Target devices have different memory bandwidth, compute capabilities, power constraints, and thermal behavior; a model that runs at 5ms on a laptop may take 50ms on a phone due to these hardware differences", "Benchmarking on the target device is only necessary for automotive deployments", "Development machines are always slower than target devices"], "correct": 1, "explanation": "Edge devices have fundamentally different hardware characteristics: lower memory bandwidth, different instruction sets (NEON vs AVX), thermal throttling under sustained load, and power management that reduces clock speeds. A model optimized for a development GPU may have completely different bottlenecks on a mobile NPU. Always profile on the actual deployment hardware."}, {"question": "What is the difference between model file size and runtime memory footprint, and why does it matter?", "options": ["They are always the same value", "Runtime memory includes the model weights plus activation buffers, KV-cache, intermediate tensors, and framework overhead — typically 3-5x the model file size; this matters because edge devices may OOM on the runtime footprint even if the model file fits", "Runtime memory is always smaller than the model file because of compression", "The difference only matters for cloud deployment"], "correct": 1, "explanation": "A 100MB quantized model needs additional memory for activation tensors during inference (proportional to batch size and sequence length), KV-cache for autoregressive models (grows with context length), and framework runtime overhead. For LLMs, KV-cache alone can exceed the model size for long contexts. Always measure peak memory during actual inference, not just model file size."}]'

<div class="flashcard-deck" data-deck-id="edge-deployment" data-cards='[
  {"front": "Why is cold-start latency important for mobile app deployment and how do you mitigate it?", "back": "The first inference includes model compilation and memory allocation, which can be 10-100x slower than warm inference. Mitigate by pre-warming the model at app launch."},
  {"front": "What is operator fusion and why does it matter on edge devices?", "back": "It combines multiple operations into a single kernel, eliminating intermediate memory reads and writes. This is critical on memory-bandwidth-limited edge devices."},
  {"front": "Why should you benchmark on the actual target device rather than a development machine?", "back": "A model running at 5ms on a MacBook Pro may take 50ms on a phone. Edge devices have different memory bandwidth, compute capacity, and thermal characteristics."},
  {"front": "What frameworks are used to run on-device LLMs?", "back": "llama.cpp (CPU with GGUF quantization), MLX (Apple Silicon unified memory), and MediaPipe LLM Inference API (Android, iOS, and web)."},
  {"front": "What is the difference between cloud and edge deployment optimization?", "back": "Cloud optimizes for throughput processing many parallel requests. Edge optimizes for low latency for one request and low power consumption to save battery."},
  {"front": "What key metrics should you measure in edge benchmarking?", "back": "Cold-start latency, warm latency at p50/p95/p99, memory peak usage, power consumption, and thermal behavior over sustained runs."}
]'></div>