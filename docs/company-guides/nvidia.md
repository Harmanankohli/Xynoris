---
title: "NVIDIA ML Interview Guide"
tags:
  - company-guides
  - nvidia
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# NVIDIA ML Interview Guide

NVIDIA is the dominant force in accelerated computing, powering everything from deep learning training clusters to autonomous vehicles. Their ML hiring spans GPU architecture, inference optimization, physical AI (robotics/driving), and the Omniverse simulation platform. Interviews test hardware-aware ML thinking — candidates who understand *why* GPUs are fast, not just how to use them, stand out.

???+ eli5 "🧸 Explain Like I'm 5"
    NVIDIA makes the GPUs that train every major AI model — they're the picks-and-shovels seller in the AI gold rush. Their interviews go deep on why GPUs are fast: thousands of tiny cores running the same operation in parallel, massive memory bandwidth, and clever tricks to keep those cores busy. The question they love is "why is this CUDA kernel slow?" — knowing the hardware well enough to answer that is the bar.

```mermaid
flowchart LR
  A[Application] --> B[Recruiter Screen]
  B --> C[Technical Phone]
  C --> D[Onsite]
  D --> E[Team Match]
  E --> F[Offer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Phone Screen"
    ## Interview Process
    
    | Stage | Format | Duration | Focus |
    |-------|--------|----------|-------|
    | Recruiter Screen | Phone/Video | 30 min | Background, role fit, team matching |
    | Technical Phone Screen | Video + shared editor | 60 min | Coding + ML systems questions |
    | Onsite (Virtual or In-Person) | 4–6 interviews | 45–60 min each | Coding, ML depth, system design, GPU/hardware literacy, hiring manager |
    | Team Match | Conversational | 30–45 min | Alignment with specific team (inference, training, Omniverse, autonomous driving) |
    
    NVIDIA's process is team-specific — the exact bar and topics depend heavily on whether you are interviewing for inference optimization, training infrastructure, or an application team like autonomous driving. Recruiters typically share the team context early; use it to focus your preparation.
    
    ### Technical Phone Screen
    
    A 60-minute interview split between a coding problem and ML systems questions. The coding problem is typically medium difficulty — arrays, strings, or basic algorithms. The ML portion focuses on your understanding of the full training-to-serving pipeline. Expect questions like "How would you optimize a model that needs to run at 30 FPS on an edge GPU?" or "Walk me through the memory bottlenecks in a transformer forward pass."
    
    ### Hiring Manager Round
    
    A conversation about your experience, career trajectory, and fit with the team. NVIDIA values people who are passionate about accelerated computing and can work independently. Expect questions about projects where you optimized ML workloads, dealt with hardware constraints, or shipped models to production.

=== "Onsite Technical"
    ### Coding Rounds (1–2 rounds)
    
    NVIDIA's coding interviews are solid but not as algorithmically brutal as Google or OpenAI. Problems are medium to medium-hard on LeetCode, with an emphasis on practical engineering: memory efficiency, numerical stability, and parallelism. You may be asked to implement a kernel-like operation (e.g., a tiled matrix multiply or a parallel reduction) or solve a standard algorithm problem with attention to cache locality.
    
    ### ML Depth Round
    
    This round tests whether you understand ML beyond high-level APIs. Topics include:
    
    - **Training dynamics**: Learning rate warmup, gradient clipping, mixed-precision training, loss landscape geometry
    - **Model architectures**: Transformer internals, convolution efficiency, attention complexity ($O(n^2)$ vs linear attention)
    - **Optimization**: Why Adam converges faster than SGD in some settings, the role of weight decay, batch size scaling laws
    - **Numerical precision**: FP16 vs BF16 vs FP32, when quantization hurts, the relationship between numerical precision and convergence
    
    ### Hardware Awareness Round (Some Teams)
    
    Some teams — especially inference, GPU architecture, and autonomous driving — include a round that tests hardware literacy. This does not mean you need to write CUDA kernels (unless the role specifically requires it), but you should understand:
    
    - How GPU memory hierarchy works (registers → shared memory → L2 → HBM)
    - Why memory bandwidth, not compute, is often the bottleneck for LLM inference
    - The difference between compute-bound and memory-bound kernels
    - How tensor cores accelerate matrix operations
    - What CUDA graphs are and why they reduce kernel launch overhead
    
    ## Key Technical Topics
    
    ### GPU Architecture Literacy
    
    You do not need to be a hardware engineer, but you should understand the conceptual model:
    
    - **Streaming multiprocessors (SMs)**: The basic compute unit. Each SM has CUDA cores, tensor cores, and shared memory.
    - **Memory hierarchy**: Registers (fastest, per-thread) → shared memory (per-block, programmer-managed) → L2 cache → HBM (high-bandwidth memory, slowest but largest).
    - **Warp execution**: Threads execute in groups of 32 (a warp). Branch divergence within a warp hurts performance.
    - **Tensor cores**: Specialized units for matrix multiply-accumulate. BF16/FP16 operations on tensor cores are 8–16x faster than FP32 CUDA cores.
    - **Memory bandwidth**: For LLM inference, the bottleneck is almost always moving weights from HBM to the SMs, not the arithmetic itself. This is the arithmetic intensity argument.
    
    ### CUDA-Adjacent Questions
    
    You will not typically be asked to write raw CUDA, but you should understand:
    
    - What a kernel is and how kernel launch works (grid, block, thread hierarchy)
    - Why `torch.compile` or ONNX Runtime can speed up PyTorch models (graph capture → kernel fusion)
    - How NCCL performs collective operations (all-reduce, all-gather) for distributed training
    - The concept of CUDA streams and how overlapping compute with memory transfers improves throughput
    
    ### Inference Optimization
    
    This is a major focus area for NVIDIA interviews, given the company's business:
    
    - **Quantization**: INT8, INT4, FP8 — when each is appropriate, the impact on model quality, and the hardware support (e.g., H100 FP8 tensor cores)
    - **KV cache**: Why it exists, how it grows with sequence length, and techniques like paged attention (vLLM) to manage it
    - **Continuous batching**: How it differs from static batching and why it improves GPU utilization for LLM serving
    - **Speculative decoding**: Using a small model to draft tokens and a large model to verify, reducing latency without sacrificing quality
    - **Tensor parallelism**: Splitting model layers across GPUs for inference, communication overhead, and when it is preferable to pipeline parallelism
    - **TensorRT-LLM**: The canonical library for LLM inference on NVIDIA GPUs. Interview-relevant topics include FP8 execution on H100 tensor cores, the Build Engine workflow (model → optimized TRT-LLM engine with fused kernels, paged KV cache, and in-flight batching), and plugin development for custom operators. Know how TensorRT-LLM differs from vanilla TensorRT — it adds LLM-specific optimizations like continuous batching and multi-GPU orchestration on top of the core engine builder.
    - **NVIDIA NIM**: Managed inference microservices that package a TensorRT-LLM engine with an OpenAI-compatible API endpoint. NIM comes up in system design questions about deploying LLMs at scale — it handles model optimization, batching, and scaling so you can focus on the serving architecture above it.
    
    ### Physical AI and Autonomous Driving
    
    For teams working on NVIDIA DRIVE or Isaac (robotics):
    
    - End-to-end autonomous driving architectures (perception → prediction → planning)
    - Sensor fusion: combining camera, lidar, radar with transformer-based architectures
    - Simulation-to-real transfer: domain randomization, synthetic data generation in Omniverse
    - Real-time constraints: latency budgets for safety-critical inference (e.g., braking decisions must happen in < 100ms)
    
    ## Preparation Checklist
    
    - [ ] Study GPU memory hierarchy and understand compute-bound vs memory-bound operations
    - [ ] Review transformer inference: KV cache, attention complexity, memory footprint calculation
    - [ ] Practice ML system design with hardware constraints (latency, memory, throughput)
    - [ ] Understand distributed training: data parallelism, tensor parallelism, pipeline parallelism, NCCL
    - [ ] Study quantization techniques: INT8, FP8, GPTQ, AWQ — trade-offs and hardware support
    - [ ] Review inference serving: continuous batching, paged attention, speculative decoding
    - [ ] Complete 100+ LeetCode problems (medium focus, some hard)
    - [ ] Review TensorRT-LLM APIs and the Build Engine workflow
    - [ ] Read NVIDIA's technical blog posts on TensorRT, Megatron-LM, and NeMo
    - [ ] For autonomous driving teams: study end-to-end driving architectures and sensor fusion
    
    ## Resources
    
    - [NVIDIA Technical Blog](https://developer.nvidia.com/blog)
    - [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
    - [Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)
    - [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)
    - [TensorRT Developer Guide](https://developer.nvidia.com/tensorrt)
    - [NVIDIA NeMo Documentation](https://docs.nvidia.com/nemo-framework/)

=== "System Design"
    ### System Design Round
    
    NVIDIA's design rounds lean toward GPU-aware system design. You are not just designing an ML system — you are designing one that runs efficiently on NVIDIA hardware. Example prompts:
    
    - Design an inference serving system for a 70B parameter LLM on a cluster of 8-GPU nodes
    - Design a distributed training pipeline for a multi-modal model with 100B+ parameters
    - Design a real-time object detection system for autonomous driving that must run at 60 FPS
    
    You should be comfortable discussing: tensor parallelism vs pipeline parallelism, KV cache management, CUDA stream scheduling, NCCL collective operations, and the tradeoffs between model parallelism strategies.

=== "Behavioral"
    ## What They Value
    
    - **Hardware-aware thinking**: Candidates who understand the *why* behind GPU performance, not just the *how* of using PyTorch.
    - **Systems optimization mindset**: Experience profiling, debugging, and optimizing ML workloads — not just training models but making them fast.
    - **End-to-end ownership**: NVIDIA values engineers who can take a model from research to production, including the messy parts (data pipelines, deployment, monitoring).
    - **Passion for accelerated computing**: Genuine interest in GPU architecture, parallel computing, and pushing the boundaries of what hardware can do.
    
    ## Frequently Asked Questions
    
    **Do I need to know CUDA to interview at NVIDIA?**
    Not for most ML roles. You should understand the conceptual model (kernels, memory hierarchy, parallelism) but you are not expected to write CUDA unless the role is specifically for CUDA kernel development or GPU architecture.
    
    **How does NVIDIA's interview differ from FAANG?**
    The biggest difference is hardware awareness. FAANG interviews focus on ML algorithms and system design at a software level. NVIDIA expects you to think about *what happens on the GPU* — memory bandwidth, kernel efficiency, numerical precision.
    
    **What teams are hiring ML engineers at NVIDIA?**
    Major ML hiring teams include: inference optimization (TensorRT, Triton), training infrastructure (Megatron-LM, NeMo), autonomous driving (DRIVE), robotics (Isaac), and Omniverse (simulation, digital twins).
    
    **What is the compensation like?**
    NVIDIA offers competitive base salaries plus RSUs. Given NVIDIA's stock growth in recent years, total compensation has been very strong, though future RSU value depends on stock performance.
    
    **How important is publication history?**
    For research-oriented roles (e.g., NeMo, training infrastructure), publications at top venues are valued. For engineering and application roles, demonstrated ability to optimize and ship ML systems matters more.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "Why is memory bandwidth, not compute, typically the bottleneck for LLM inference?", "options": ["GPUs have insufficient compute for matrix multiplications", "LLM inference involves reading large weight matrices from HBM for each token, and the time to transfer data exceeds the time to compute", "LLM inference does not use tensor cores", "Network bandwidth between GPUs is the limiting factor"], "correct": 1, "explanation": "During LLM inference, each token generation requires reading the full model weights from HBM. The arithmetic intensity (ratio of compute to memory operations) is low for typical batch sizes, making the operation memory-bandwidth-bound. This is the roofline model argument — you hit the memory bandwidth ceiling before the compute ceiling."}, {"question": "What is the key difference between tensor parallelism and pipeline parallelism in distributed training?", "options": ["Tensor parallelism splits data across GPUs while pipeline parallelism splits model layers", "Tensor parallelism splits individual layers across GPUs (requiring frequent communication) while pipeline parallelism splits model layers into stages with less frequent but larger communication", "They are identical strategies with different names", "Pipeline parallelism is faster than tensor parallelism in all cases"], "correct": 1, "explanation": "Tensor parallelism partitions individual layers (e.g., splitting attention heads across GPUs) requiring all-reduce after each layer. Pipeline parallelism splits the model into sequential stages, each on a different GPU, with communication only at stage boundaries. Tensor parallelism needs fast interconnect (NVLink); pipeline parallelism can work with slower links but introduces pipeline bubbles."}, {"question": "Why does BF16 often outperform FP16 for deep learning training?", "options": ["BF16 has more precision than FP16", "BF16 has the same exponent range as FP32 (8 bits) while FP16 has only 5 exponent bits, making BF16 more resistant to overflow/underflow during training", "BF16 is faster on all hardware", "FP16 cannot represent negative numbers"], "correct": 1, "explanation": "BF16 uses 8 exponent bits (same as FP32) with 7 mantissa bits, while FP16 uses 5 exponent bits with 10 mantissa bits. The wider exponent range of BF16 means it can represent the same range of values as FP32, avoiding overflow/underflow in gradients and activations. The trade-off is lower precision (7 vs 10 mantissa bits), but this rarely matters for deep learning."}, {"question": "What problem does speculative decoding solve, and how?", "options": ["It reduces model size by removing redundant parameters", "It reduces LLM inference latency by using a small draft model to generate candidate tokens quickly, then verifying them in parallel with the large model", "It speeds up training by speculatively computing gradients", "It improves quantization accuracy by predicting which weights to keep in FP16"], "correct": 1, "explanation": "Speculative decoding uses a small, fast model (the drafter) to generate a sequence of candidate tokens. The large model then verifies all candidates in a single forward pass (which is efficient because attention computation is parallelizable across positions). If the large model agrees with the draft, multiple tokens are accepted per forward pass, effectively reducing latency per token."}]'></div>

### Technical Phone Screen

A 60-minute interview split between a coding problem and ML systems questions. The coding problem is typically medium difficulty — arrays, strings, or basic algorithms. The ML portion focuses on your understanding of the full training-to-serving pipeline. Expect questions like "How would you optimize a model that needs to run at 30 FPS on an edge GPU?" or "Walk me through the memory bottlenecks in a transformer forward pass."

### Coding Rounds (1–2 rounds)

NVIDIA's coding interviews are solid but not as algorithmically brutal as Google or OpenAI. Problems are medium to medium-hard on LeetCode, with an emphasis on practical engineering: memory efficiency, numerical stability, and parallelism. You may be asked to implement a kernel-like operation (e.g., a tiled matrix multiply or a parallel reduction) or solve a standard algorithm problem with attention to cache locality.

### ML Depth Round

This round tests whether you understand ML beyond high-level APIs. Topics include:

- **Training dynamics**: Learning rate warmup, gradient clipping, mixed-precision training, loss landscape geometry
- **Model architectures**: Transformer internals, convolution efficiency, attention complexity ($O(n^2)$ vs linear attention)
- **Optimization**: Why Adam converges faster than SGD in some settings, the role of weight decay, batch size scaling laws
- **Numerical precision**: FP16 vs BF16 vs FP32, when quantization hurts, the relationship between numerical precision and convergence

### System Design Round

NVIDIA's design rounds lean toward GPU-aware system design. You are not just designing an ML system — you are designing one that runs efficiently on NVIDIA hardware. Example prompts:

- Design an inference serving system for a 70B parameter LLM on a cluster of 8-GPU nodes
- Design a distributed training pipeline for a multi-modal model with 100B+ parameters
- Design a real-time object detection system for autonomous driving that must run at 60 FPS

You should be comfortable discussing: tensor parallelism vs pipeline parallelism, KV cache management, CUDA stream scheduling, NCCL collective operations, and the tradeoffs between model parallelism strategies.

### Hardware Awareness Round (Some Teams)

Some teams — especially inference, GPU architecture, and autonomous driving — include a round that tests hardware literacy. This does not mean you need to write CUDA kernels (unless the role specifically requires it), but you should understand:

- How GPU memory hierarchy works (registers → shared memory → L2 → HBM)
- Why memory bandwidth, not compute, is often the bottleneck for LLM inference
- The difference between compute-bound and memory-bound kernels
- How tensor cores accelerate matrix operations
- What CUDA graphs are and why they reduce kernel launch overhead

### Hiring Manager Round

A conversation about your experience, career trajectory, and fit with the team. NVIDIA values people who are passionate about accelerated computing and can work independently. Expect questions about projects where you optimized ML workloads, dealt with hardware constraints, or shipped models to production.

## Key Technical Topics

### GPU Architecture Literacy

You do not need to be a hardware engineer, but you should understand the conceptual model:

- **Streaming multiprocessors (SMs)**: The basic compute unit. Each SM has CUDA cores, tensor cores, and shared memory.
- **Memory hierarchy**: Registers (fastest, per-thread) → shared memory (per-block, programmer-managed) → L2 cache → HBM (high-bandwidth memory, slowest but largest).
- **Warp execution**: Threads execute in groups of 32 (a warp). Branch divergence within a warp hurts performance.
- **Tensor cores**: Specialized units for matrix multiply-accumulate. BF16/FP16 operations on tensor cores are 8–16x faster than FP32 CUDA cores.
- **Memory bandwidth**: For LLM inference, the bottleneck is almost always moving weights from HBM to the SMs, not the arithmetic itself. This is the arithmetic intensity argument.

### CUDA-Adjacent Questions

You will not typically be asked to write raw CUDA, but you should understand:

- What a kernel is and how kernel launch works (grid, block, thread hierarchy)
- Why `torch.compile` or ONNX Runtime can speed up PyTorch models (graph capture → kernel fusion)
- How NCCL performs collective operations (all-reduce, all-gather) for distributed training
- The concept of CUDA streams and how overlapping compute with memory transfers improves throughput

### Inference Optimization

This is a major focus area for NVIDIA interviews, given the company's business:

- **Quantization**: INT8, INT4, FP8 — when each is appropriate, the impact on model quality, and the hardware support (e.g., H100 FP8 tensor cores)
- **KV cache**: Why it exists, how it grows with sequence length, and techniques like paged attention (vLLM) to manage it
- **Continuous batching**: How it differs from static batching and why it improves GPU utilization for LLM serving
- **Speculative decoding**: Using a small model to draft tokens and a large model to verify, reducing latency without sacrificing quality
- **Tensor parallelism**: Splitting model layers across GPUs for inference, communication overhead, and when it is preferable to pipeline parallelism
- **TensorRT-LLM**: The canonical library for LLM inference on NVIDIA GPUs. Interview-relevant topics include FP8 execution on H100 tensor cores, the Build Engine workflow (model → optimized TRT-LLM engine with fused kernels, paged KV cache, and in-flight batching), and plugin development for custom operators. Know how TensorRT-LLM differs from vanilla TensorRT — it adds LLM-specific optimizations like continuous batching and multi-GPU orchestration on top of the core engine builder.
- **NVIDIA NIM**: Managed inference microservices that package a TensorRT-LLM engine with an OpenAI-compatible API endpoint. NIM comes up in system design questions about deploying LLMs at scale — it handles model optimization, batching, and scaling so you can focus on the serving architecture above it.

### Physical AI and Autonomous Driving

For teams working on NVIDIA DRIVE or Isaac (robotics):

- End-to-end autonomous driving architectures (perception → prediction → planning)
- Sensor fusion: combining camera, lidar, radar with transformer-based architectures
- Simulation-to-real transfer: domain randomization, synthetic data generation in Omniverse
- Real-time constraints: latency budgets for safety-critical inference (e.g., braking decisions must happen in < 100ms)

## What They Value

- **Hardware-aware thinking**: Candidates who understand the *why* behind GPU performance, not just the *how* of using PyTorch.
- **Systems optimization mindset**: Experience profiling, debugging, and optimizing ML workloads — not just training models but making them fast.
- **End-to-end ownership**: NVIDIA values engineers who can take a model from research to production, including the messy parts (data pipelines, deployment, monitoring).
- **Passion for accelerated computing**: Genuine interest in GPU architecture, parallel computing, and pushing the boundaries of what hardware can do.

## Frequently Asked Questions

**Do I need to know CUDA to interview at NVIDIA?**
Not for most ML roles. You should understand the conceptual model (kernels, memory hierarchy, parallelism) but you are not expected to write CUDA unless the role is specifically for CUDA kernel development or GPU architecture.

**How does NVIDIA's interview differ from FAANG?**
The biggest difference is hardware awareness. FAANG interviews focus on ML algorithms and system design at a software level. NVIDIA expects you to think about *what happens on the GPU* — memory bandwidth, kernel efficiency, numerical precision.

**What teams are hiring ML engineers at NVIDIA?**
Major ML hiring teams include: inference optimization (TensorRT, Triton), training infrastructure (Megatron-LM, NeMo), autonomous driving (DRIVE), robotics (Isaac), and Omniverse (simulation, digital twins).

**What is the compensation like?**
NVIDIA offers competitive base salaries plus RSUs. Given NVIDIA's stock growth in recent years, total compensation has been very strong, though future RSU value depends on stock performance.

**How important is publication history?**
For research-oriented roles (e.g., NeMo, training infrastructure), publications at top venues are valued. For engineering and application roles, demonstrated ability to optimize and ship ML systems matters more.

## Preparation Checklist

- [ ] Study GPU memory hierarchy and understand compute-bound vs memory-bound operations
- [ ] Review transformer inference: KV cache, attention complexity, memory footprint calculation
- [ ] Practice ML system design with hardware constraints (latency, memory, throughput)
- [ ] Understand distributed training: data parallelism, tensor parallelism, pipeline parallelism, NCCL
- [ ] Study quantization techniques: INT8, FP8, GPTQ, AWQ — trade-offs and hardware support
- [ ] Review inference serving: continuous batching, paged attention, speculative decoding
- [ ] Complete 100+ LeetCode problems (medium focus, some hard)
- [ ] Review TensorRT-LLM APIs and the Build Engine workflow
- [ ] Read NVIDIA's technical blog posts on TensorRT, Megatron-LM, and NeMo
- [ ] For autonomous driving teams: study end-to-end driving architectures and sensor fusion

## Resources

- [NVIDIA Technical Blog](https://developer.nvidia.com/blog)
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)
- [TensorRT Developer Guide](https://developer.nvidia.com/tensorrt)
- [NVIDIA NeMo Documentation](https://docs.nvidia.com/nemo-framework/)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is memory bandwidth, not compute, typically the bottleneck for LLM inference?", "options": ["GPUs have insufficient compute for matrix multiplications", "LLM inference involves reading large weight matrices from HBM for each token, and the time to transfer data exceeds the time to compute", "LLM inference does not use tensor cores", "Network bandwidth between GPUs is the limiting factor"], "correct": 1, "explanation": "During LLM inference, each token generation requires reading the full model weights from HBM. The arithmetic intensity (ratio of compute to memory operations) is low for typical batch sizes, making the operation memory-bandwidth-bound. This is the roofline model argument — you hit the memory bandwidth ceiling before the compute ceiling."}, {"question": "What is the key difference between tensor parallelism and pipeline parallelism in distributed training?", "options": ["Tensor parallelism splits data across GPUs while pipeline parallelism splits model layers", "Tensor parallelism splits individual layers across GPUs (requiring frequent communication) while pipeline parallelism splits model layers into stages with less frequent but larger communication", "They are identical strategies with different names", "Pipeline parallelism is faster than tensor parallelism in all cases"], "correct": 1, "explanation": "Tensor parallelism partitions individual layers (e.g., splitting attention heads across GPUs) requiring all-reduce after each layer. Pipeline parallelism splits the model into sequential stages, each on a different GPU, with communication only at stage boundaries. Tensor parallelism needs fast interconnect (NVLink); pipeline parallelism can work with slower links but introduces pipeline bubbles."}, {"question": "Why does BF16 often outperform FP16 for deep learning training?", "options": ["BF16 has more precision than FP16", "BF16 has the same exponent range as FP32 (8 bits) while FP16 has only 5 exponent bits, making BF16 more resistant to overflow/underflow during training", "BF16 is faster on all hardware", "FP16 cannot represent negative numbers"], "correct": 1, "explanation": "BF16 uses 8 exponent bits (same as FP32) with 7 mantissa bits, while FP16 uses 5 exponent bits with 10 mantissa bits. The wider exponent range of BF16 means it can represent the same range of values as FP32, avoiding overflow/underflow in gradients and activations. The trade-off is lower precision (7 vs 10 mantissa bits), but this rarely matters for deep learning."}, {"question": "What problem does speculative decoding solve, and how?", "options": ["It reduces model size by removing redundant parameters", "It reduces LLM inference latency by using a small draft model to generate candidate tokens quickly, then verifying them in parallel with the large model", "It speeds up training by speculatively computing gradients", "It improves quantization accuracy by predicting which weights to keep in FP16"], "correct": 1, "explanation": "Speculative decoding uses a small, fast model (the drafter) to generate a sequence of candidate tokens. The large model then verifies all candidates in a single forward pass (which is efficient because attention computation is parallelizable across positions). If the large model agrees with the draft, multiple tokens are accepted per forward pass, effectively reducing latency per token."}]'></div>

<div class="flashcard-deck" data-deck-id="nvidia-company-guide" data-cards='[
  {"front": "Why is memory bandwidth typically the bottleneck for LLM inference?", "back": "Each token generation requires reading full model weights from HBM. The arithmetic intensity is low for typical batch sizes, hitting the memory bandwidth ceiling first."},
  {"front": "What is the key difference between tensor parallelism and pipeline parallelism?", "back": "Tensor parallelism splits individual layers across GPUs (frequent communication). Pipeline parallelism splits layers into stages (larger but less frequent communication)."},
  {"front": "Why does BF16 often outperform FP16 for training?", "back": "BF16 has the same exponent range as FP32 (8 bits) while FP16 has only 5 exponent bits, giving BF16 better numerical stability during training."},
  {"front": "What is TensorRT-LLM?", "back": "NVIDIA's canonical library for LLM inference. It creates an optimized engine with fused kernels, paged KV cache, and in-flight continuous batching."},
  {"front": "What GPU architecture concepts should you understand for NVIDIA interviews?", "back": "Memory hierarchy (registers to HBM), warp execution, tensor cores, compute-bound vs memory-bound operations, and CUDA graphs."},
  {"front": "What inference optimization techniques matter most at NVIDIA?", "back": "Quantization (INT8/INT4/FP8), KV cache management, continuous batching, speculative decoding, and tensor parallelism for serving."},
  {"front": "Do you need to know CUDA for NVIDIA ML roles?", "back": "Not for most ML roles. You should understand the conceptual model (kernels, memory hierarchy, parallelism) but do not need to write CUDA unless the role is kernel-specific."}
]'></div>
