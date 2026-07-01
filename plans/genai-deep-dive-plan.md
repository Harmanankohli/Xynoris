# GenAI Deep-Dive — Implementation Plan

> **Purpose:** Fill the GenAI gaps in the existing plan. The initial plan covers GenAI at the *application layer* (RAG, prompting, agents, guardrails). This plan adds the **LLM internals, inference optimization, production patterns, multimodal AI, GenAI system design, and GenAI coding** content that top companies actually interview on.
>
> **Estimated new pages:** ~75
> **Dependencies:** Phase 0 and Phase 1 of the initial plan must be complete (repo, templates, nav skeleton).

---

## Gap Analysis: What's Missing

| Area | Current Coverage | What's Missing |
|---|---|---|
| LLM internals | Transformers page in deep-learning/architectures | KV-cache, decoding strategies, positional encodings (RoPE/ALiBi), MoE, Flash Attention, context window mechanics |
| LLM inference & serving | Generic model-serving section (4 pages, traditional ML focus) | Quantization (GPTQ/AWQ/GGUF), continuous batching, paged attention, speculative decoding, vLLM/TGI, tensor/pipeline parallelism |
| Pre-training | Scaling laws mentioned in NLP section | Data curation, training objectives, training infrastructure (FSDP/DeepSpeed/Megatron), curriculum learning |
| Multimodal AI | Zero coverage | VLMs (CLIP, LLaVA), diffusion models, speech (Whisper/TTS), multimodal RAG, video understanding |
| Production LLM patterns | Zero coverage | Structured output, streaming, semantic caching, model routing, LLM observability, cost optimization |
| GenAI system design | chatbot-system.md + document-intelligence.md (traditional ML framing) | LLM chatbot, code generation, RAG enterprise search, AI agent platform, LLM gateway, voice AI |
| GenAI coding | attention-mechanism.md + transformer-block.md | BPE tokenizer, KV-cache, sampling (top-k/p), beam search, RoPE, LoRA layer, paged attention, ANN search |
| Responsible AI for GenAI | alignment-techniques.md (1 page) | LLM bias, red teaming, copyright/training data, model cards, EU AI Act |
| Synthetic data | Zero coverage | LLM-generated training data, data labeling with LLMs, self-improvement, Constitutional AI |
| Company GenAI focus | Company guides exist but are generic interview process | Anthropic (Constitutional AI, safety), OpenAI (RLHF pipeline), Google (Gemini), Meta (Llama/open-source), Amazon (Bedrock), Apple (on-device AI) |

---

## New Sections to Add

### Section G1: LLM Internals (New section: `docs/genai/llm-internals/`)

> **Why:** Every frontier lab (Anthropic, OpenAI, Google DeepMind, Meta FAIR) and most L5+ GenAI roles at big tech expect candidates to understand what happens inside an LLM during inference — not just how to prompt one. Questions like "Walk me through what happens when a user sends a message to ChatGPT" or "Explain KV-cache and why it matters" are now standard.

### Section G2: LLM Inference & Serving (New section: `docs/genai/inference-optimization/`)

> **Why:** The hottest hiring area in GenAI is inference infrastructure. Companies like Anthropic, OpenAI, Google, Amazon (Bedrock), and GPU-cloud startups ask detailed questions about quantization, batching strategies, serving frameworks, and GPU memory management. The existing `model-serving/` section covers traditional ML serving (batch vs real-time, model monitoring) but nothing LLM-specific.

### Section G3: Pre-training & Large-Scale Training (New section: `docs/genai/pretraining/`)

> **Why:** Research-heavy roles at DeepMind, Meta FAIR, Google Research, Anthropic, and OpenAI expect understanding of how LLMs are trained from scratch. Even applied roles ask "How would you pre-train a domain-specific LLM?" as a system design question.

### Section G4: Multimodal AI (New section: `docs/genai/multimodal/`)

> **Why:** Every major model is now multimodal (GPT-4o, Gemini, Claude). Companies ask about vision-language models, diffusion, and speech. This is the fastest-growing interview topic area and has zero coverage.

### Section G5: Production LLM Patterns (New section: `docs/genai/production-patterns/`)

> **Why:** The "AI Engineer" role (distinct from ML Engineer) focuses on building products with LLMs. Companies like Stripe, Notion, Cursor, Vercel, Databricks, and applied teams at big tech interview on production concerns: how to cache LLM calls, how to route between models, how to observe and debug LLM behavior in production, how to manage costs.

### Section G6: GenAI System Design Case Studies (New subsection: `docs/ml-system-design/genai-case-studies/`)

> **Why:** The existing system design section has 8 case studies — all traditional ML (recommendations, fraud, ads). In 2025+ interviews, at least half of system design questions are GenAI-themed. Candidates need to design RAG pipelines, LLM gateways, AI agent platforms, and code generation systems.

### Section G7: GenAI Coding — Implement from Scratch (New subsection: `docs/coding/genai-from-scratch/`)

> **Why:** The existing implement-from-scratch section has attention + transformer block. But GenAI coding rounds now ask candidates to implement BPE tokenizers, KV-cache, sampling strategies, LoRA layers, and approximate nearest neighbor search. These are distinct from traditional ML implementations.

### Section G8: Responsible AI for GenAI (Expand existing: `docs/genai/guardrails-safety/`)

> **Why:** The existing section has 3 pages (hallucination, content filtering, alignment). This misses the broader responsible AI topics that come up especially at Anthropic, Google, and Meta: red teaming, bias auditing, copyright, regulation, model documentation.

### Section G9: Synthetic Data & Data Flywheels (New section: `docs/genai/synthetic-data/`)

> **Why:** Using LLMs to generate training data, label data, and create self-improvement loops is a core competency asked about at Anthropic (Constitutional AI), OpenAI, and applied AI teams. It bridges ML engineering and GenAI.

---

## Sub-Phase Definitions

---

### G1 — LLM Internals (8 pages)

**Folder structure:**
```
docs/genai/llm-internals/
├── index.md                        # Section overview: "What happens inside an LLM?"
├── tokenization-deep-dive.md       # BPE, WordPiece, SentencePiece internals, vocabulary design, byte-level BPE
├── positional-encodings.md         # Sinusoidal, RoPE, ALiBi, relative vs absolute, extrapolation
├── attention-variants.md           # Multi-Query Attention, Grouped-Query Attention, Flash Attention, ring attention
├── kv-cache.md                     # What it is, memory math, paged attention, cache eviction, compression
├── decoding-strategies.md          # Greedy, beam search, top-k, top-p (nucleus), temperature, repetition penalty, speculative decoding
├── context-windows.md              # Sliding window, sparse attention, context extension (YaRN, NTK-aware), long-context architectures
└── mixture-of-experts.md           # MoE architecture, routing, load balancing, Switch Transformer, Mixtral
```

#### G1.0 — Placeholder Files & Nav Update

**Task:** Create the `docs/genai/llm-internals/` directory structure with all placeholder files. Update `mkdocs.yml` to add the section under GenAI, **before** RAG (LLM internals are foundational to all other GenAI topics).

**Output:**
- 8 `.md` placeholder files
- Updated `nav:` in `mkdocs.yml`
- Updated `docs/genai/index.md` to reference the new subsection

**Acceptance Criteria:**
- `mkdocs serve` shows LLM Internals in the sidebar under GenAI
- All nav links resolve

**Dependencies:** Phase 0 (0.1, 0.3) complete.

---

#### G1.1 — Tokenization Deep Dive

**Task:** Fill in `docs/genai/llm-internals/tokenization-deep-dive.md`.

**Content requirements:**
- How BPE works step-by-step (merge rules, byte-level BPE as used by GPT)
- WordPiece (BERT) vs. SentencePiece (T5) vs. BPE differences
- Vocabulary size trade-offs (small vocab = longer sequences = more compute vs. large vocab = embedding table cost)
- Tokenization artifacts and failure modes (numbers, code, multilingual text)
- tiktoken and SentencePiece library usage
- How tokenization affects cost (tokens ≈ billing unit for API-based models)
- Interview angle: "Why does GPT sometimes struggle with simple arithmetic?" / "How would you design a tokenizer for a code-focused LLM?"

**Note:** This is deeper than the existing `nlp/text-preprocessing/tokenization.md` which covers tokenization as a preprocessing step. This page covers tokenizer *design* and its downstream impact on LLM behavior.

**Dependencies:** Phase 1 (templates).

---

#### G1.2 — Positional Encodings

**Task:** Fill in `docs/genai/llm-internals/positional-encodings.md`.

**Content requirements:**
- Why positional information is needed (permutation invariance of attention)
- Sinusoidal positional encoding (original Transformer) — math + intuition
- Learned positional embeddings (GPT-2)
- Rotary Position Embedding (RoPE) — how it works, why it enables length extrapolation, mathematical formulation
- ALiBi — linear bias approach, no learned parameters
- Relative vs. absolute position encodings — trade-offs
- Length extrapolation techniques: YaRN, NTK-aware scaling, position interpolation
- Comparison table: which models use which encoding
- Interview angle: "Explain RoPE and why it's preferred over learned positional embeddings" / "How can you extend a model trained on 4K context to handle 128K?"

**Dependencies:** Phase 1 (templates).

---

#### G1.3 — Attention Variants

**Task:** Fill in `docs/genai/llm-internals/attention-variants.md`.

**Content requirements:**
- Standard Multi-Head Attention recap (query, key, value projections, scaled dot-product, concatenation)
- Multi-Query Attention (MQA) — shared KV heads, memory savings, where it's used (PaLM, Falcon)
- Grouped-Query Attention (GQA) — the middle ground, used in Llama 2/3, Mistral
- Memory math: compute exact KV-cache size for MHA vs. MQA vs. GQA given model dimensions
- Flash Attention — IO-aware algorithm, tiling, no materialized attention matrix, O(N) memory instead of O(N²)
- Flash Attention 2 & 3 improvements
- Ring Attention — distributing attention across devices for very long sequences
- Sliding Window Attention (Mistral) — local attention + global tokens
- Interview angle: "Calculate the KV-cache memory for a 70B model with GQA serving 128K context" / "Explain Flash Attention at a high level — what makes it faster?"

**Dependencies:** Phase 1 (templates). Best done alongside or after G1.4 (KV-cache).

---

#### G1.4 — KV-Cache

**Task:** Fill in `docs/genai/llm-internals/kv-cache.md`.

**Content requirements:**
- What is KV-cache: store computed key-value pairs to avoid recomputation during autoregressive generation
- Prefill vs. decode phase — why they have different compute characteristics
- Memory math: exact formulas for cache size given batch_size, seq_len, num_layers, num_heads, head_dim
- Why KV-cache is the bottleneck for LLM serving (memory-bound, not compute-bound during decode)
- Paged Attention (vLLM) — virtual memory analogy, non-contiguous KV blocks, memory fragmentation elimination
- KV-cache compression: quantized KV-cache, H2O (Heavy-Hitter Oracle), sliding window eviction
- Multi-query and grouped-query attention as KV-cache optimization (cross-link to G1.3)
- Prefix caching — sharing KV-cache across requests with common system prompts
- Interview angle: "A 70B model with 32 layers, 32 KV heads, head_dim=128, serving batch_size=64 at 4K context — how much GPU memory does the KV-cache alone require?" / "Explain paged attention and why vLLM uses it"

**Dependencies:** Phase 1 (templates).

---

#### G1.5 — Decoding Strategies

**Task:** Fill in `docs/genai/llm-internals/decoding-strategies.md`.

**Content requirements:**
- Autoregressive generation: one token at a time, why it's sequential
- Greedy decoding — always pick argmax, problems (repetitive, degenerate)
- Beam search — maintain top-k beams, length normalization, when to use (translation, not open-ended chat)
- Temperature scaling — sharpen/flatten the distribution, math of softmax with temperature
- Top-k sampling — truncate to top k tokens, re-normalize
- Top-p (nucleus) sampling — dynamic cutoff based on cumulative probability
- min-p sampling — emerging alternative
- Repetition penalty, frequency penalty, presence penalty
- Speculative decoding — use small "draft" model to propose tokens, large model verifies in parallel, acceptance/rejection, theoretical speedup analysis
- Structured output / constrained decoding — JSON mode, grammar-guided generation, outlines/guidance libraries
- Comparison table: which strategy for which use case (creative writing vs. code vs. factual QA)
- Interview angle: "Implement top-p sampling from scratch" / "Explain speculative decoding — when does it help and when doesn't it?"

**Dependencies:** Phase 1 (templates).

---

#### G1.6 — Context Windows

**Task:** Fill in `docs/genai/llm-internals/context-windows.md`.

**Content requirements:**
- What determines context length: positional encoding + training data + memory
- Attention complexity: O(N²) for standard, O(N) for linear attention
- Sliding window attention — Mistral's approach
- Sparse attention patterns — local + global (Longformer, BigBird)
- Context extension techniques:
  - Position interpolation (Meta)
  - NTK-aware scaling
  - YaRN (Yet Another RoPE ExtensioN)
  - Dynamic NTK scaling
- Long-context architectures: Mamba/state-space models, RWKV, Hyena — linear-time alternatives to attention
- Lost-in-the-middle problem — models struggle with information in the middle of long contexts
- Practical implications: RAG vs. long context (trade-offs), needle-in-a-haystack evaluation
- Interview angle: "How would you extend a 4K context model to 128K?" / "When would you choose RAG over just using a long-context model?"

**Dependencies:** Phase 1 (templates).

---

#### G1.7 — Mixture of Experts

**Task:** Fill in `docs/genai/llm-internals/mixture-of-experts.md`.

**Content requirements:**
- MoE architecture: router + expert feed-forward networks
- Sparse activation: only top-k experts activated per token
- Total params vs. active params (e.g., Mixtral 8x7B: 47B total, ~13B active)
- Router design: top-k gating, noisy top-k, expert choice routing
- Load balancing: auxiliary loss to prevent expert collapse
- Training challenges: instability, router collapse, communication overhead
- Serving challenges: all experts must fit in memory even though only k are active
- Key models: Switch Transformer, GShard, Mixtral, DBRX, Grok, DeepSeek-V2/V3
- DeepSeek's innovations: MLA (Multi-head Latent Attention), shared expert + routed expert
- Interview angle: "Mixtral 8x7B has 47B parameters but runs at ~13B speed — explain how" / "What are the challenges of serving MoE models?"

**Dependencies:** Phase 1 (templates).

---

#### G1.8 — LLM Internals Index Page

**Task:** Write `docs/genai/llm-internals/index.md` as a section landing page.

**Content:**
- "What happens when you call an LLM API?" — end-to-end walkthrough from text input to token output
- Mermaid diagram: tokenize → embed → positional encoding → attention layers → decode → sample → detokenize
- Prerequisite self-assessment (5 questions)
- Reading order recommendation
- Links to all subsection pages

**Dependencies:** G1.1–G1.7 complete.

---

### G2 — LLM Inference & Serving (7 pages)

**Folder structure:**
```
docs/genai/inference-optimization/
├── index.md                        # Section overview
├── quantization.md                 # GPTQ, AWQ, GGUF, INT4/INT8, FP8, round-to-nearest vs calibration-based
├── model-parallelism.md            # Tensor parallelism, pipeline parallelism, sequence parallelism, FSDP
├── continuous-batching.md          # Static vs continuous batching, iteration-level scheduling, inflight batching
├── serving-frameworks.md           # vLLM, TGI, TensorRT-LLM, Ollama, triton — architecture comparison
├── gpu-memory-management.md        # Memory budgeting, memory-bound vs compute-bound, GPU utilization, batch size selection
└── cost-optimization.md            # Token economics, prompt caching, routing, distillation, when to fine-tune vs prompt
```

#### G2.0 — Placeholder Files & Nav Update

**Task:** Create directory structure, placeholder files, update nav.

**Dependencies:** Phase 0.

---

#### G2.1 — Quantization for LLMs

**Task:** Fill in `docs/genai/inference-optimization/quantization.md`.

**Content requirements:**
- Why quantization: FP16 → INT8 halves memory, INT4 halves again
- Post-training quantization (PTQ) vs. Quantization-Aware Training (QAT)
- Round-to-nearest (RTN) — simplest approach, quality loss
- GPTQ — one-shot weight quantization, Hessian-based, per-column quantization
- AWQ — Activation-aware Weight Quantization, protects salient weights
- SmoothQuant — migrates quantization difficulty from activations to weights
- GGUF format — llama.cpp ecosystem, CPU inference
- FP8 training and inference (Hopper GPUs)
- Mixed precision: which layers to quantize (attention vs. FFN), keeping certain layers in higher precision
- Quality degradation analysis: perplexity vs. quantization level
- Interview angle: "You need to serve a 70B model on a single A100 80GB — walk through the math on whether it fits at different quantization levels" / "Compare GPTQ vs AWQ"

**Dependencies:** Phase 1 (templates).

---

#### G2.2 — Model Parallelism

**Task:** Fill in `docs/genai/inference-optimization/model-parallelism.md`.

**Content requirements:**
- Data parallelism recap (batch splitting) — why it's not enough for large models
- Tensor parallelism (TP) — split weight matrices across GPUs, Megatron-style column/row parallel
- Pipeline parallelism (PP) — split layers across GPUs, micro-batching, bubble overhead
- Sequence parallelism (SP) — split along sequence dimension, for long contexts
- Fully Sharded Data Parallel (FSDP) — PyTorch native, shard weights + gradients + optimizer states
- ZeRO stages (ZeRO-1, ZeRO-2, ZeRO-3) — DeepSpeed
- When to use what: TP for inference (latency-sensitive), PP for training (throughput), FSDP/ZeRO for training
- Communication overhead: all-reduce, all-gather, point-to-point — NVLink vs InfiniBand bandwidth
- Practical guidance: TP degree = number of GPUs in a node (fast NVLink), PP across nodes
- Interview angle: "You have 8 H100s in a single node — how would you distribute a 70B model for inference?" / "Explain the difference between tensor and pipeline parallelism"

**Dependencies:** Phase 1 (templates).

---

#### G2.3 — Continuous Batching

**Task:** Fill in `docs/genai/inference-optimization/continuous-batching.md`.

**Content requirements:**
- Static batching: wait for full batch, all requests start and end together, padding waste
- Continuous (in-flight) batching: insert new requests as old ones complete, iteration-level scheduling
- Why it matters: 10-23x throughput improvement in practice
- Prefill vs. decode scheduling: prefill is compute-bound, decode is memory-bound
- Chunked prefill: split long prefill into chunks to avoid blocking decode
- Prefill-decode disaggregation: separate prefill and decode to different GPU pools (Splitwise, DistServe)
- Orca paper — the seminal work on iteration-level scheduling
- How vLLM and TGI implement continuous batching
- Interview angle: "Explain why static batching is inefficient for LLM serving" / "Design a scheduler for an LLM serving system"

**Dependencies:** Phase 1 (templates).

---

#### G2.4 — Serving Frameworks Comparison

**Task:** Fill in `docs/genai/inference-optimization/serving-frameworks.md`.

**Content requirements:**
- vLLM: paged attention, continuous batching, multi-GPU, OpenAI-compatible API, architecture overview
- TGI (Text Generation Inference): Hugging Face's solution, Flash Attention, watermark detection, gRPC
- TensorRT-LLM: NVIDIA's optimized runtime, FP8 support, in-flight batching, Triton integration
- Ollama: local inference, GGUF models, consumer hardware
- SGLang: RadixAttention, prefix caching, structured generation, frontend language
- Comparison table: features, performance, ease of use, supported models, GPU requirements
- When to use what: production (vLLM/TGI/TensorRT-LLM), local dev (Ollama), research (SGLang)
- How to benchmark LLM serving: throughput (tokens/sec), TTFT (time to first token), TBT (time between tokens), latency percentiles
- Interview angle: "You're choosing an LLM serving framework for production — what factors matter?" / "What is TTFT and why does it matter for user experience?"

**Dependencies:** Phase 1 (templates).

---

#### G2.5 — GPU Memory Management

**Task:** Fill in `docs/genai/inference-optimization/gpu-memory-management.md`.

**Content requirements:**
- GPU memory anatomy: model weights + KV-cache + activations + CUDA kernels
- Memory math worksheet: given model size, quantization, batch size, sequence length → required GPU memory
- Compute-bound vs. memory-bound: arithmetic intensity, roofline model intuition
- Prefill is compute-bound (matrix-matrix multiply), decode is memory-bound (matrix-vector multiply)
- GPU utilization: MFU (Model FLOPS Utilization) — how to measure and improve
- Batch size selection: maximize throughput within memory budget
- Multi-GPU memory strategies: tensor parallel (split model), increase batch per GPU, or both
- GPU comparison for LLM inference: A100 vs H100 vs H200 vs B200 — memory bandwidth vs compute
- Interview angle: "A 7B FP16 model — how much GPU memory does it need? What about with KV-cache for batch_size=32, seq_len=2048?" / "Why is decode memory-bound?"

**Dependencies:** Phase 1 (templates).

---

#### G2.6 — Cost Optimization

**Task:** Fill in `docs/genai/inference-optimization/cost-optimization.md`.

**Content requirements:**
- Token economics: input tokens vs output tokens, pricing tiers across providers
- Prompt caching: exact-match caching, semantic caching, prefix caching (sharing system prompts)
- Prompt compression: LLMLingua, removing redundant tokens, shorter system prompts
- Model routing: cheap model for easy queries, expensive model for hard ones (Martian, RouteLLM)
- Model distillation: fine-tune a smaller model on larger model outputs for specific tasks
- When to fine-tune vs. prompt: decision framework based on volume, quality requirements, cost
- Batching API calls: collect requests and send in batches (OpenAI Batch API)
- Self-hosting vs. API: break-even analysis, total cost of ownership
- Interview angle: "Your LLM application costs $50K/month — how would you reduce costs by 80%?" / "When does self-hosting make financial sense?"

**Dependencies:** Phase 1 (templates).

---

#### G2.7 — Inference Optimization Index Page

**Task:** Write `docs/genai/inference-optimization/index.md`.

**Content:**
- "Why inference optimization matters" — cost and latency are the top blockers for GenAI adoption
- The inference optimization stack diagram (Mermaid): quantization → parallelism → batching → serving framework → caching → routing
- Reading order and prerequisite knowledge

**Dependencies:** G2.1–G2.6 complete.

---

### G3 — Pre-training & Large-Scale Training (5 pages)

**Folder structure:**
```
docs/genai/pretraining/
├── index.md                        # Section overview
├── pretraining-objectives.md       # Causal LM, masked LM, prefix LM, UL2, fill-in-the-middle
├── data-curation.md                # Web scraping, deduplication, quality filtering, data mix, The Pile, RedPajama, FineWeb
├── training-infrastructure.md      # FSDP, DeepSpeed, Megatron-LM, GPU clusters, checkpointing, failure recovery
└── training-dynamics.md            # Loss curves, learning rate warmup + cosine decay, gradient clipping, training instability, scaling laws in practice
```

#### G3.0 — Placeholder Files & Nav Update

**Dependencies:** Phase 0.

---

#### G3.1 — Pre-training Objectives

**Task:** Fill in `docs/genai/pretraining/pretraining-objectives.md`.

**Content requirements:**
- Causal Language Modeling (CLM) — next-token prediction, used by GPT family, Llama
- Masked Language Modeling (MLM) — BERT-style, bidirectional, [MASK] token prediction
- Prefix Language Modeling — encode prefix bidirectionally, generate autoregressively (PrefixLM, U-PaLM)
- Unified Language Model (UL2) — mixture of denoisers, combining MLM and CLM
- Fill-in-the-Middle (FIM) — training code models to infill (Codex, StarCoder, DeepSeek-Coder)
- Sequence-to-sequence denoising — T5 style span corruption
- Next-sentence prediction (NSP) — BERT's auxiliary objective, why it was dropped (RoBERTa)
- Comparison table: objective → model family → use case → strengths
- Interview angle: "Why is causal LM preferred over masked LM for generation?" / "What is fill-in-the-middle and why is it important for code models?"

**Dependencies:** Phase 1 (templates).

---

#### G3.2 — Data Curation

**Task:** Fill in `docs/genai/pretraining/data-curation.md`.

**Content requirements:**
- Web crawling: Common Crawl, data extraction pipelines
- Deduplication: exact match (hash-based), fuzzy/near-duplicate (MinHash, SimHash), n-gram overlap
- Quality filtering: perplexity-based (use a smaller LM to score), heuristic rules, classifier-based
- Toxic content removal: classifiers, keyword lists, Perspective API
- Data mixing: proportions of web/books/code/academic/conversation — how ratio affects capability profile
- Key datasets: The Pile, RedPajama, FineWeb, DCLM, Dolma, StarCoderData
- Data contamination: benchmark answers in training data, detection methods
- Domain-specific pre-training: continuing pre-training on specialized corpora (medical, legal, finance)
- Multilingual data: language distribution, curse of multilinguality, language-specific quality filtering
- Data licensing and copyright considerations
- Interview angle: "How would you curate a pre-training dataset for a domain-specific LLM?" / "What is data contamination and how do you detect it?"

**Dependencies:** Phase 1 (templates).

---

#### G3.3 — Training Infrastructure

**Task:** Fill in `docs/genai/pretraining/training-infrastructure.md`.

**Content requirements:**
- GPU cluster topology: nodes, NVLink, NVSwitch, InfiniBand, fat-tree networks
- 3D parallelism: data parallel + tensor parallel + pipeline parallel combined
- FSDP (Fully Sharded Data Parallel) — PyTorch native, sharding strategies (FULL_SHARD, SHARD_GRAD_OP, NO_SHARD)
- DeepSpeed ZeRO stages: ZeRO-1 (optimizer), ZeRO-2 (+ gradients), ZeRO-3 (+ parameters), ZeRO-Infinity (offload to CPU/NVMe)
- Megatron-LM: NVIDIA's framework for large model training, tensor-model-parallel + pipeline-model-parallel
- Activation checkpointing (gradient checkpointing) — trade compute for memory
- Mixed precision training: FP32 master weights, FP16/BF16 compute, loss scaling
- Checkpointing: frequency, async checkpointing, distributed checkpointing (torch.distributed.checkpoint)
- Failure recovery: automatic restart, elastic training, redundant computation
- Training cost estimates: GPU-hours for 7B, 70B, 405B parameter models
- Interview angle: "You have 512 H100 GPUs — design the parallelism strategy for training a 70B model" / "Explain the trade-offs between DeepSpeed ZeRO and FSDP"

**Dependencies:** Phase 1 (templates). Cross-link to G2.2 (model parallelism for inference).

---

#### G3.4 — Training Dynamics

**Task:** Fill in `docs/genai/pretraining/training-dynamics.md`.

**Content requirements:**
- Loss curves: what normal training looks like, what spikes indicate
- Learning rate schedule: warmup phase → cosine/linear decay, why warmup matters
- Gradient clipping: global norm clipping, why large models need it
- Training instability: loss spikes, divergence, causes (bad data, learning rate too high, numerical issues)
- Mitigation strategies: μP (maximal update parameterization), QK-norm, Z-loss
- Scaling laws: Chinchilla scaling laws (compute-optimal training), Kaplan et al. (OpenAI scaling laws)
- Compute-optimal vs. inference-optimal training: Chinchilla says train shorter on more data, but for deployment you may want a smaller model trained longer (Llama approach)
- Chinchilla tax: serving an optimally-trained large model is expensive — over-training smaller models reduces serving cost
- Emergent abilities: phase transitions in capability at scale (debated)
- Interview angle: "Training loss spikes at 60% through a run — what do you do?" / "Explain the Chinchilla scaling laws and their practical implications"

**Dependencies:** Phase 1 (templates).

---

#### G3.5 — Pre-training Index Page

**Task:** Write `docs/genai/pretraining/index.md`.

**Dependencies:** G3.1–G3.4 complete.

---

### G4 — Multimodal AI (7 pages)

**Folder structure:**
```
docs/genai/multimodal/
├── index.md                        # Section overview
├── vision-language-models.md       # CLIP, SigLIP, LLaVA, GPT-4V/4o, Gemini vision, Qwen-VL, contrastive learning
├── diffusion-models.md             # DDPM, score-based models, latent diffusion, Stable Diffusion, DALL-E, classifier-free guidance
├── text-to-image.md                # Stable Diffusion pipeline, ControlNet, IP-Adapter, fine-tuning (DreamBooth, textual inversion)
├── speech-audio.md                 # Whisper, speech-to-text architectures, TTS (VITS, XTTS, ElevenLabs approach), audio tokens
├── video-understanding.md          # Video LLMs, temporal reasoning, video generation (Sora approach), video-text alignment
└── multimodal-rag.md               # Multimodal embeddings, image/document retrieval, ColPali, visually-rich document understanding
```

#### G4.0 — Placeholder Files & Nav Update

**Dependencies:** Phase 0.

---

#### G4.1 — Vision-Language Models

**Task:** Fill in `docs/genai/multimodal/vision-language-models.md`.

**Content requirements:**
- CLIP — contrastive learning, dual encoder, zero-shot classification, image-text similarity
- SigLIP — sigmoid loss instead of softmax, better scaling
- LLaVA — visual instruction tuning architecture, projecting image features into LLM embedding space
- GPT-4V/4o — multimodal from the ground up, image understanding capabilities
- Gemini — natively multimodal, interleaved image-text
- Architecture patterns: dual encoder (CLIP) vs. visual encoder + LLM adapter (LLaVA) vs. native multimodal (Gemini)
- Contrastive learning: InfoNCE loss, hard negative mining, batch size scaling
- Visual encoders: ViT, SigLIP, DINOv2
- Interview angle: "How does CLIP work and what is it used for?" / "Design a visual question answering system" / "Explain the LLaVA architecture"

**Dependencies:** Phase 1 (templates).

---

#### G4.2 — Diffusion Models

**Task:** Fill in `docs/genai/multimodal/diffusion-models.md`.

**Content requirements:**
- Forward diffusion process: gradually adding Gaussian noise
- Reverse diffusion: learning to denoise, the denoising score matching objective
- DDPM (Denoising Diffusion Probabilistic Models) — the foundational paper
- Score-based generative models — connection to DDPM
- Latent diffusion: compress to latent space first (VAE encoder), diffuse in latent space, decode (Stable Diffusion)
- U-Net architecture for denoising (and DiT — Diffusion Transformer replacing U-Net)
- Classifier-free guidance: conditioning strength, trade-off between quality and diversity
- Noise schedules: linear, cosine, their effect on generation quality
- DDIM: faster sampling by skipping steps
- Comparison with GANs, VAEs, and autoregressive image models
- Interview angle: "Explain the forward and reverse diffusion process" / "What is classifier-free guidance?" / "Why did latent diffusion models win over pixel-space diffusion?"

**Dependencies:** Phase 1 (templates). Cross-link to math-foundations information theory (ELBO).

---

#### G4.3 — Text-to-Image

**Task:** Fill in `docs/genai/multimodal/text-to-image.md`.

**Content requirements:**
- Stable Diffusion pipeline: text encoder (CLIP) → latent noise → U-Net/DiT denoising → VAE decode
- ControlNet: adding spatial conditioning (edge maps, depth maps, pose)
- IP-Adapter: image prompt conditioning
- Fine-tuning approaches: DreamBooth (few-shot personalization), Textual Inversion (new token embedding), LoRA for diffusion
- DALL-E series: DALL-E (dVAE + autoregressive), DALL-E 2 (CLIP + diffusion prior + decoder), DALL-E 3 (improved captioning)
- Flux, Midjourney, Ideogram — current SOTA landscape
- Evaluation: FID, CLIP score, human preference
- Safety: NSFW filtering, watermarking, copyright
- Interview angle: "Walk through the Stable Diffusion architecture end to end" / "How would you add control over image generation (e.g., specific poses)?"

**Dependencies:** Phase 1 (templates). Best done after G4.2 (diffusion models).

---

#### G4.4 — Speech & Audio

**Task:** Fill in `docs/genai/multimodal/speech-audio.md`.

**Content requirements:**
- Automatic Speech Recognition (ASR): traditional pipeline (acoustic model + language model) vs. end-to-end
- Whisper: encoder-decoder architecture, trained on 680K hours, multitask (transcription, translation, timestamps)
- Spectrogram representations: Mel spectrogram, log-Mel features
- Text-to-Speech (TTS): VITS, Bark, XTTS, ElevenLabs approach, zero-shot voice cloning
- Audio tokens: EnCodec, SoundStream — neural audio codecs
- Audio LLMs: AudioPaLM, Qwen-Audio, GPT-4o voice
- Real-time voice AI: latency requirements, streaming ASR + LLM + streaming TTS pipeline
- Interview angle: "Design a real-time voice assistant pipeline — what are the latency bottlenecks?" / "How does Whisper handle multiple languages?"

**Dependencies:** Phase 1 (templates).

---

#### G4.5 — Video Understanding

**Task:** Fill in `docs/genai/multimodal/video-understanding.md`.

**Content requirements:**
- Video as sequence of frames: temporal dimension challenges
- Video LLMs: sampling frames, temporal encoding, video-text alignment
- Video generation: Sora approach (spacetime patches, DiT), Runway Gen-3, Kling
- Video understanding tasks: captioning, temporal grounding, action recognition
- Challenges: compute cost (many frames), temporal reasoning, long videos
- Key architectures: Video-LLaVA, InternVideo, VideoMAE
- Interview angle: "How would you design a video understanding system?" / "What are the main challenges in video generation vs image generation?"

**Dependencies:** Phase 1 (templates).

---

#### G4.6 — Multimodal RAG

**Task:** Fill in `docs/genai/multimodal/multimodal-rag.md`.

**Content requirements:**
- Why text-only RAG fails for documents with tables, charts, images
- Multimodal embeddings: CLIP-based, BLIP-2, document-specific embeddings
- ColPali: late-interaction retrieval over document page images, no OCR needed
- Visually-rich document understanding: document layout analysis, table extraction, chart understanding
- Architecture patterns: OCR → text RAG vs. image RAG (embed page as image) vs. hybrid
- Document parsing pipeline: PDF → images → VLM captioning → text embedding vs. PDF → ColPali direct
- Enterprise document intelligence with multimodal RAG
- Interview angle: "Design a RAG system for a knowledge base that includes PDFs with tables and charts" / "Compare OCR-based vs. vision-based approaches to document retrieval"

**Dependencies:** Phase 1 (templates). Cross-link to existing RAG section.

---

#### G4.7 — Multimodal Index Page

**Task:** Write `docs/genai/multimodal/index.md`.

**Dependencies:** G4.1–G4.6 complete.

---

### G5 — Production LLM Patterns (6 pages)

**Folder structure:**
```
docs/genai/production-patterns/
├── index.md                        # Section overview
├── structured-output.md            # JSON mode, function calling, constrained decoding, grammar-guided generation, Pydantic + Instructor
├── streaming-architecture.md       # SSE, WebSockets, token streaming, UI patterns, backpressure
├── llm-observability.md            # Tracing (LangSmith, Arize, Phoenix), logging, debugging chains, cost tracking, prompt versioning
├── model-routing.md                # Multi-model architectures, routing strategies, fallback chains, load balancing across providers
└── caching-strategies.md           # Exact match, semantic cache, prefix caching, KV-cache reuse, cache invalidation
```

#### G5.0 — Placeholder Files & Nav Update

**Dependencies:** Phase 0.

---

#### G5.1 — Structured Output

**Task:** Fill in `docs/genai/production-patterns/structured-output.md`.

**Content requirements:**
- Why structured output: LLM outputs must integrate with downstream systems (APIs, databases, UI components)
- JSON mode: how providers implement it (OpenAI, Anthropic, Google), reliability
- Function calling / tool use protocol: schema definition, extraction, validation
- Constrained decoding: grammar-guided generation, finite state machines over token space
- Libraries: Instructor (Pydantic integration), Outlines (grammar-guided), LMQL (query language)
- Pydantic models as output schemas: type safety, validation, nested structures
- Failure modes: malformed JSON, schema violations, partial outputs
- Retry strategies and validation loops
- Interview angle: "How would you ensure an LLM always returns valid JSON matching a specific schema?" / "Explain constrained decoding"

**Dependencies:** Phase 1 (templates).

---

#### G5.2 — Streaming Architecture

**Task:** Fill in `docs/genai/production-patterns/streaming-architecture.md`.

**Content requirements:**
- Why streaming matters: perceived latency, user experience (seeing tokens appear)
- Server-Sent Events (SSE): protocol, implementation, advantages over WebSockets for LLM output
- Token-by-token streaming: API patterns (OpenAI, Anthropic streaming API)
- Streaming + structured output: challenges of validating incomplete JSON
- Streaming + tool use: how to stream while also parsing function calls
- Backend architecture: async generators, backpressure handling, connection management
- Frontend patterns: React streaming hooks, progressive rendering, typing indicators
- Streaming with RAG: show retrieval results first, then stream generation
- Error handling in streams: partial output recovery, reconnection
- Interview angle: "Design the streaming pipeline for a chat application using LLMs"

**Dependencies:** Phase 1 (templates).

---

#### G5.3 — LLM Observability

**Task:** Fill in `docs/genai/production-patterns/llm-observability.md`.

**Content requirements:**
- Why LLM observability is different from traditional ML monitoring: non-deterministic outputs, no ground truth labels, quality is subjective
- Tracing: tracking multi-step chains/agents end-to-end (spans, traces, parent-child relationships)
- Tools: LangSmith, Arize Phoenix, Langfuse, Weights & Biases Weave, OpenTelemetry for LLMs
- Logging: what to log (prompts, completions, latencies, token counts, costs, model version, temperature)
- Cost tracking: per-request cost attribution, cost dashboards, budget alerts
- Prompt versioning: tracking which prompt versions are in production, A/B testing prompts
- Quality monitoring: LLM-as-judge for production outputs, user feedback signals (thumbs up/down, regeneration rate)
- Debugging chains/agents: identifying which step in a chain failed and why
- Alerting: latency spikes, error rate increases, cost anomalies, quality degradation
- Interview angle: "How would you monitor an LLM application in production?" / "A user reports the chatbot is giving wrong answers — how do you debug it?"

**Dependencies:** Phase 1 (templates).

---

#### G5.4 — Model Routing

**Task:** Fill in `docs/genai/production-patterns/model-routing.md`.

**Content requirements:**
- Why routing: different queries need different model capabilities/costs
- Simple routing: complexity-based (short/simple → small model, long/complex → large model)
- Classifier-based routing: train a classifier on query difficulty, route accordingly
- LLM-as-router: use a fast model to assess difficulty
- Cascading: try cheap model first, escalate to expensive model if confidence is low
- Multi-provider routing: load balance across OpenAI/Anthropic/Google for reliability
- Fallback chains: primary → secondary → tertiary, timeout handling
- LLM gateway pattern: single API endpoint that abstracts model selection (LiteLLM, Portkey, Martian)
- A/B testing different models in production
- Interview angle: "Design a system that routes between GPT-4o-mini and GPT-4o to minimize cost while maintaining quality" / "What is the LLM gateway pattern?"

**Dependencies:** Phase 1 (templates).

---

#### G5.5 — Caching Strategies

**Task:** Fill in `docs/genai/production-patterns/caching-strategies.md`.

**Content requirements:**
- Why caching LLM calls: latency reduction + cost savings (up to 90%)
- Exact-match cache: hash the full prompt, return cached response for identical prompts
- Semantic cache: embed the prompt, find similar prompts in vector store, return cached response if similarity > threshold
- Prefix caching: reuse KV-cache for shared prompt prefixes (system prompts, few-shot examples)
- Provider-level caching: Anthropic prompt caching, OpenAI stored completions
- Cache invalidation: TTL-based, when to invalidate (prompt changes, model updates, context changes)
- Cache key design: what to include (prompt + temperature + model + tool definitions), what to exclude
- Challenges: non-deterministic outputs (temperature > 0), cache poisoning, stale responses
- Cache warming: pre-compute responses for common queries
- Interview angle: "Design a caching layer for an LLM-powered Q&A system" / "When does semantic caching break down?"

**Dependencies:** Phase 1 (templates).

---

#### G5.6 — Production Patterns Index Page

**Task:** Write `docs/genai/production-patterns/index.md`.

**Dependencies:** G5.1–G5.5 complete.

---

### G6 — GenAI System Design Case Studies (8 pages)

**Folder structure:**
```
docs/ml-system-design/genai-case-studies/
├── index.md                        # Section overview: "How GenAI system design differs from traditional ML system design"
├── rag-enterprise-search.md        # Design an enterprise knowledge base with RAG
├── llm-gateway.md                  # Design an LLM gateway / API proxy (routing, caching, rate limiting, observability)
├── code-generation-system.md       # Design a code completion / generation system (GitHub Copilot-style)
├── ai-agent-platform.md            # Design an AI agent platform (tool use, memory, multi-turn, guardrails)
├── content-generation-pipeline.md  # Design a content generation pipeline (marketing, product descriptions, personalized at scale)
├── voice-ai-assistant.md           # Design a real-time voice AI assistant (STT → LLM → TTS, latency optimization)
└── document-understanding.md       # Design an intelligent document processing system (invoices, contracts, reports → structured data)
```

#### G6.0 — Placeholder Files & Nav Update

**Task:** Create directory structure, placeholder files, update nav. Add GenAI Case Studies as a subsection within `ml-system-design/`, after the existing `case-studies/`.

**Dependencies:** Phase 0.

---

#### G6.1 — RAG Enterprise Search

**Task:** Fill in `docs/ml-system-design/genai-case-studies/rag-enterprise-search.md` using the system design template.

**Content requirements:**
- Problem: "Design a search system for a company's internal knowledge base (Confluence, Google Drive, Slack, code repos)"
- Ingestion pipeline: crawling, chunking, embedding, indexing
- Retrieval: hybrid search (dense + sparse), metadata filtering, access control
- Generation: prompt construction, citation/attribution, answer grounding
- Scale: 10M+ documents, 1000+ concurrent users, sub-3s latency
- Advanced features: conversational search (multi-turn), query rewriting, personalization
- Evaluation: retrieval metrics (recall@k, MRR) + generation metrics (faithfulness, relevance)
- Cost analysis: embedding compute, vector DB hosting, LLM inference
- Mermaid architecture diagram
- 30-minute walkthrough outline

**Dependencies:** Phase 1 (templates), G2 concepts.

---

#### G6.2 — LLM Gateway

**Task:** Fill in `docs/ml-system-design/genai-case-studies/llm-gateway.md`.

**Content requirements:**
- Problem: "Design a unified LLM API gateway for your organization"
- Core features: model routing, rate limiting, cost tracking, caching, authentication
- Multi-provider abstraction: OpenAI, Anthropic, Google, self-hosted — unified API
- Request/response transformation: normalize across providers
- Observability: logging, tracing, cost dashboards
- Governance: prompt/response logging for compliance, PII redaction
- Scaling: handle 10K+ requests/second, async processing, queue management
- Guardrails integration: input/output filtering, policy enforcement
- Mermaid architecture diagram

**Dependencies:** Phase 1 (templates).

---

#### G6.3 — Code Generation System

**Task:** Fill in `docs/ml-system-design/genai-case-studies/code-generation-system.md`.

**Content requirements:**
- Problem: "Design a code completion system like GitHub Copilot"
- IDE integration: Language Server Protocol, inline suggestions, tab completion
- Context gathering: current file, open files, project structure, dependencies, git history
- Fill-in-the-middle: infilling vs. completion, FIM training objective
- Model serving: latency < 200ms for inline suggestions, batching across users
- RAG for code: repository-level context, documentation retrieval
- Evaluation: HumanEval, MBPP, completion acceptance rate, user productivity metrics
- Personalization: adapting to user coding style, team conventions
- Safety: license compliance, secret detection, vulnerability prevention
- Mermaid architecture diagram

**Dependencies:** Phase 1 (templates).

---

#### G6.4 — AI Agent Platform

**Task:** Fill in `docs/ml-system-design/genai-case-studies/ai-agent-platform.md`.

**Content requirements:**
- Problem: "Design a platform for building and deploying AI agents that can use tools, maintain memory, and complete multi-step tasks"
- Agent execution engine: tool calling, observation loop, error recovery, timeout handling
- Tool registry: defining tools, schema validation, permission system
- Memory system: conversation history, long-term memory (vector store), working memory
- Multi-agent orchestration: supervisor pattern, handoff, parallel execution
- Guardrails: budget limits (token/cost caps), human-in-the-loop checkpoints, sandboxed execution
- Observability: agent trace visualization, step-by-step debugging
- Scale: concurrent agent sessions, stateful session management
- Protocols: MCP for tool integration, A2A for agent-to-agent communication
- Mermaid architecture diagram

**Dependencies:** Phase 1 (templates). Cross-link to existing agentic systems pages.

---

#### G6.5 — Content Generation Pipeline

**Task:** Fill in `docs/ml-system-design/genai-case-studies/content-generation-pipeline.md`.

**Content requirements:**
- Problem: "Design a system to generate personalized marketing content (emails, product descriptions, social media posts) at scale"
- Pipeline: template selection → variable extraction → LLM generation → quality check → human review → publish
- Personalization: user segments, tone adaptation, A/B testing generated variants
- Quality assurance: automated checks (brand voice, factual accuracy, harmful content), human review queue
- Scale: generate 100K+ pieces per day, batch processing, async queues
- Brand voice fine-tuning: few-shot prompting vs. fine-tuned model
- Evaluation: open rate, click-through rate, conversion, brand consistency scores
- Mermaid architecture diagram

**Dependencies:** Phase 1 (templates).

---

#### G6.6 — Voice AI Assistant

**Task:** Fill in `docs/ml-system-design/genai-case-studies/voice-ai-assistant.md`.

**Content requirements:**
- Problem: "Design a real-time voice AI assistant (like a customer service agent that can handle phone calls)"
- Pipeline: streaming ASR → LLM → streaming TTS, end-to-end latency budget
- Latency optimization: voice activity detection, speculative processing, interruptibility
- Turn-taking: detecting when user is done speaking, barge-in handling
- Telephony integration: SIP, WebRTC, Twilio
- Emotion detection and adaptive responses
- Function calling mid-conversation: database lookups, API calls while maintaining conversation flow
- Evaluation: task completion rate, latency percentiles, user satisfaction
- Scale: concurrent calls, distributed session management
- Mermaid architecture diagram

**Dependencies:** Phase 1 (templates). Cross-link to G4.4 (speech & audio).

---

#### G6.7 — Document Understanding System

**Task:** Fill in `docs/ml-system-design/genai-case-studies/document-understanding.md`.

**Content requirements:**
- Problem: "Design a system to extract structured data from unstructured documents (invoices, contracts, medical records)"
- Document classification: routing to document-type-specific pipelines
- Information extraction: OCR → layout analysis → entity extraction vs. VLM direct extraction
- Template-based vs. LLM-based extraction: trade-offs in accuracy, cost, flexibility
- Structured output: mapping extracted fields to database schemas, validation
- Human-in-the-loop: confidence thresholds, review queues, active learning
- Scale: millions of documents per month, SLA on processing time
- Accuracy requirements: per-field accuracy, document-level accuracy
- Compliance: data privacy, audit trails, redaction
- Mermaid architecture diagram

**Dependencies:** Phase 1 (templates). Cross-link to G4.6 (multimodal RAG).

---

#### G6.8 — GenAI System Design Index Page

**Task:** Write `docs/ml-system-design/genai-case-studies/index.md`.

**Content:**
- How GenAI system design differs from traditional ML: non-deterministic, prompt-dependent, higher cost per inference, different evaluation
- Framework adaptation: the existing ML system design framework still applies, but with GenAI-specific considerations at each step
- When to use GenAI vs. traditional ML for a given problem

**Dependencies:** G6.1–G6.7 complete.

---

### G7 — GenAI Coding: Implement from Scratch (8 pages)

**Folder structure:**
```
docs/coding/genai-from-scratch/
├── index.md                        # Section overview
├── bpe-tokenizer.md                # Implement BPE tokenizer from scratch
├── kv-cache.md                     # Implement KV-cache for transformer inference
├── sampling-strategies.md          # Implement top-k, top-p, temperature sampling
├── beam-search.md                  # Implement beam search with length normalization
├── rope-encoding.md                # Implement Rotary Position Embedding
├── lora-layer.md                   # Implement LoRA adapter layer
└── vector-search.md                # Implement approximate nearest neighbor search (LSH or HNSW simplified)
```

#### G7.0 — Placeholder Files & Nav Update

**Dependencies:** Phase 0.

---

#### G7.1 — BPE Tokenizer

**Task:** Fill in `docs/coding/genai-from-scratch/bpe-tokenizer.md`.

**Content requirements:**
- Complete Python implementation of Byte-Pair Encoding from scratch
- Steps: start with character-level vocabulary → count pair frequencies → merge most frequent pair → repeat
- Handle: encoding (text → token IDs), decoding (token IDs → text), vocabulary building
- Support byte-level BPE (as used by GPT)
- Complexity analysis: O(N × V) where N = text length, V = vocab iterations
- Comparison with the tiktoken library output
- "What the interviewer is testing": string manipulation, algorithm design, understanding of tokenization impact on LLM behavior
- Common bugs: off-by-one in merge, handling unicode, empty string edge case

**Dependencies:** Phase 1 (templates).

---

#### G7.2 — KV-Cache Implementation

**Task:** Fill in `docs/coding/genai-from-scratch/kv-cache.md`.

**Content requirements:**
- Simple transformer attention block with KV-cache
- Show: full attention computation (no cache) vs. incremental computation (with cache)
- Implement both prefill (process all input tokens) and decode (process one new token, reuse cached KV)
- Memory analysis: show how cache grows with sequence length
- Optimization: pre-allocate cache tensor to max_seq_len
- "What the interviewer is testing": understanding of autoregressive generation, matrix dimensions, memory management
- Common bugs: wrong dimension for concatenation, forgetting to update cache, off-by-one on positions

**Dependencies:** Phase 1 (templates).

---

#### G7.3 — Sampling Strategies

**Task:** Fill in `docs/coding/genai-from-scratch/sampling-strategies.md`.

**Content requirements:**
- Implement from logits: greedy (argmax), temperature scaling, top-k, top-p (nucleus), combined top-k + top-p + temperature
- Each function: clean Python, no external libraries (just numpy)
- Show how each strategy affects output distribution with worked examples
- Implement repetition penalty
- Structured output hint: how to mask logits for constrained generation
- "What the interviewer is testing": probability distributions, sorting algorithms, understanding of generation quality trade-offs
- Common bugs: numerical instability in softmax, not re-normalizing after top-k/top-p truncation, temperature=0 division by zero

**Dependencies:** Phase 1 (templates).

---

#### G7.4 — Beam Search

**Task:** Fill in `docs/coding/genai-from-scratch/beam-search.md`.

**Content requirements:**
- Implement beam search with beam_width parameter
- Handle: length normalization, early stopping, n-gram blocking (no-repeat-ngram)
- Data structure: beam as list of (sequence, score) tuples, priority queue variant
- Show how beam search differs from greedy and sampling on the same input
- Complexity analysis: O(B × V × T) where B = beam width, V = vocab, T = max length
- "What the interviewer is testing": search algorithms, dynamic programming intuition, understanding of when beam search is useful (translation) vs. harmful (open-ended chat)
- Common bugs: not normalizing by length (bias toward shorter sequences), incorrect log probability accumulation

**Dependencies:** Phase 1 (templates).

---

#### G7.5 — RoPE Implementation

**Task:** Fill in `docs/coding/genai-from-scratch/rope-encoding.md`.

**Content requirements:**
- Mathematical foundation: rotation matrices in 2D, extending to d-dimensional pairs
- Implement: compute rotation frequencies, apply rotation to query and key vectors
- Show the key property: $q_m^T k_n$ depends only on relative position $m - n$
- Implement position interpolation for extending context length
- Comparison: show same input with sinusoidal vs. RoPE encoding
- "What the interviewer is testing": linear algebra (rotation matrices), understanding of positional encoding design choices, implementation precision
- Common bugs: wrong frequency base, not handling even/odd dimensions, complex number vs. real rotation equivalence

**Dependencies:** Phase 1 (templates).

---

#### G7.6 — LoRA Layer

**Task:** Fill in `docs/coding/genai-from-scratch/lora-layer.md`.

**Content requirements:**
- Implement LoRA as a wrapper around nn.Linear (PyTorch)
- Key components: freeze original weight, add low-rank A and B matrices, forward: $h = Wx + BAx$
- Alpha scaling: $\frac{\alpha}{r}$ scaling factor
- Parameter count calculation: show reduction from $d_{in} \times d_{out}$ to $r \times (d_{in} + d_{out})$
- Implement: merge LoRA weights back into base model for inference (no overhead)
- Show applying LoRA to specific layers (query, value projections) of a transformer
- "What the interviewer is testing": low-rank matrix approximation, parameter efficiency, understanding of fine-tuning trade-offs
- Common bugs: forgetting alpha scaling, wrong matrix dimensions for A and B, not freezing base weights

**Dependencies:** Phase 1 (templates).

---

#### G7.7 — Vector Search (ANN)

**Task:** Fill in `docs/coding/genai-from-scratch/vector-search.md`.

**Content requirements:**
- Brute-force nearest neighbor: cosine similarity, L2 distance, O(N×d) per query
- Locality-Sensitive Hashing (LSH): random hyperplane hashing, hash tables, query-time search
- HNSW (simplified): navigable small-world graph construction, greedy search with layers
- Implement LSH from scratch with numpy
- Product Quantization: compress vectors, approximate distance computation (conceptual + simplified implementation)
- Comparison: exact vs. LSH vs. HNSW vs. PQ — recall vs. speed trade-offs
- Connection to vector databases: Faiss, Qdrant, Pinecone use these algorithms internally
- "What the interviewer is testing": data structures, approximate algorithms, understanding of recall vs. latency trade-offs in retrieval
- Common bugs: not normalizing vectors before cosine similarity, hash collision handling, insufficient number of hash tables for good recall

**Dependencies:** Phase 1 (templates).

---

#### G7.8 — GenAI Coding Index Page

**Task:** Write `docs/coding/genai-from-scratch/index.md`.

**Dependencies:** G7.1–G7.7 complete.

---

### G8 — Responsible AI for GenAI (4 new pages, expand existing section)

**Add to existing folder:**
```
docs/genai/guardrails-safety/
├── ... (existing: hallucination-detection.md, content-filtering.md, alignment-techniques.md)
├── red-teaming.md                  # NEW: Red teaming LLMs, adversarial testing, automated red teaming
├── bias-fairness.md                # NEW: Bias in LLMs, evaluation, mitigation, representation
├── copyright-data-governance.md    # NEW: Training data rights, copyright, opt-out, data governance
└── regulation-compliance.md        # NEW: EU AI Act, NIST AI RMF, model cards, responsible disclosure
```

#### G8.1 — Red Teaming LLMs

**Task:** Fill in `docs/genai/guardrails-safety/red-teaming.md`.

**Content requirements:**
- What is red teaming for LLMs: structured adversarial testing
- Manual red teaming: jailbreak techniques, social engineering prompts, multi-turn attacks
- Automated red teaming: using LLMs to generate adversarial prompts, reinforcement learning for attack generation
- Red teaming categories: harmful content, PII extraction, system prompt leakage, tool misuse
- Building a red team program: scope, documentation, severity classification
- Tools: Garak, Microsoft PyRIT, NVIDIA NeMo Guardrails
- Connection to alignment: red teaming findings → RLHF training data
- Interview angle: "How would you design a red teaming program for an LLM product?" / "What are common jailbreak categories and how do you defend against them?"

**Dependencies:** Phase 1 (templates).

---

#### G8.2 — Bias & Fairness

**Task:** Fill in `docs/genai/guardrails-safety/bias-fairness.md`.

**Content requirements:**
- Sources of bias in LLMs: training data bias, annotator bias, evaluation bias
- Types of bias: representational (stereotypes), allocational (downstream decisions), quality-of-service (performance disparities across demographics)
- Evaluation: benchmarks for bias (BBQ, WinoBias, TruthfulQA), bias probing
- Mitigation strategies: data curation, RLHF/Constitutional AI, output filtering, post-processing
- Fairness metrics adapted for generative models
- Intersectionality and multilingual fairness
- Interview angle: "How would you evaluate an LLM for bias before deployment?" / "Your chatbot performs worse for non-English queries — how do you investigate and fix this?"

**Dependencies:** Phase 1 (templates).

---

#### G8.3 — Copyright & Data Governance

**Task:** Fill in `docs/genai/guardrails-safety/copyright-data-governance.md`.

**Content requirements:**
- Training data copyright: fair use debate, NYT v. OpenAI, Getty v. Stability AI
- Opt-out mechanisms: robots.txt, Do Not Train registries
- Data provenance: tracking what data was used, data cards
- Memorization: when models regurgitate training data, membership inference attacks
- Output copyright: who owns LLM-generated content?
- Data governance frameworks: model cards, datasheets for datasets
- Practical implications for companies: indemnification, enterprise agreements, content attribution
- Interview angle: "Your model is accused of reproducing copyrighted text — how would you investigate?" / "How do you build a training pipeline that respects data rights?"

**Dependencies:** Phase 1 (templates).

---

#### G8.4 — Regulation & Compliance

**Task:** Fill in `docs/genai/guardrails-safety/regulation-compliance.md`.

**Content requirements:**
- EU AI Act: risk tiers, general-purpose AI provisions, compliance requirements, timeline
- NIST AI Risk Management Framework: identify, govern, map, measure, manage
- Model cards: what to include, examples from Anthropic, Google, Meta
- System cards: broader than model cards, include deployment context
- Responsible disclosure for AI vulnerabilities
- AI safety standards: ISO 42001 (AI management system)
- Impact assessments: algorithmic impact assessment frameworks
- Interview angle: "Your company is deploying an LLM in the EU — what compliance requirements apply?" / "What should a model card include and why?"

**Dependencies:** Phase 1 (templates).

---

### G9 — Synthetic Data & Data Flywheels (4 pages)

**Folder structure:**
```
docs/genai/synthetic-data/
├── index.md                        # Section overview
├── synthetic-data-generation.md    # Using LLMs to generate training data: techniques, quality control, diversity
├── llm-data-labeling.md            # LLM-as-annotator, active learning with LLMs, cost comparison with human annotation
└── self-improvement.md             # Constitutional AI, self-play, RLAIF, iterative refinement, data flywheels
```

#### G9.0 — Placeholder Files & Nav Update

**Dependencies:** Phase 0.

---

#### G9.1 — Synthetic Data Generation

**Task:** Fill in `docs/genai/synthetic-data/synthetic-data-generation.md`.

**Content requirements:**
- Why synthetic data: insufficient labeled data, privacy, cost, domain coverage
- Techniques: seed examples → LLM expansion, instruction back-translation (Humpback), Evol-Instruct (WizardLM), Self-Instruct
- Quality control: filtering generated data (perplexity, reward model scoring, decontamination)
- Diversity: ensuring generated data covers the distribution, avoiding mode collapse
- Domain-specific synthetic data: medical, legal, financial — generating realistic examples
- Evaluation: training on synthetic vs. real data, contamination risks
- Tools: Argilla, Distilabel, Bonito
- Interview angle: "How would you generate synthetic training data for a low-resource domain?" / "What are the risks of training on LLM-generated data?"

**Dependencies:** Phase 1 (templates).

---

#### G9.2 — LLM Data Labeling

**Task:** Fill in `docs/genai/synthetic-data/llm-data-labeling.md`.

**Content requirements:**
- LLM-as-annotator: using GPT-4 / Claude to label data instead of human annotators
- Task types well-suited: classification, NER, sentiment, toxicity scoring
- Task types poorly-suited: subjective judgment, cultural context, novel domains
- Active learning with LLMs: prioritize human review where LLM is uncertain
- Cost comparison: human annotation ($1-5/example) vs. LLM annotation ($0.001-0.01/example)
- Quality assurance: inter-annotator agreement (human vs. LLM), calibration, confidence thresholds
- Hybrid pipelines: LLM labels + human spot-check + human correction
- Interview angle: "Your labeling budget is $10K — design a pipeline that maximizes labeled data quality" / "When should you NOT use LLM-generated labels?"

**Dependencies:** Phase 1 (templates).

---

#### G9.3 — Self-Improvement & Data Flywheels

**Task:** Fill in `docs/genai/synthetic-data/self-improvement.md`.

**Content requirements:**
- Constitutional AI (Anthropic): define principles → LLM self-critique → revise → train on revisions
- RLAIF (Reinforcement Learning from AI Feedback): LLM replaces human in RLHF pipeline
- Self-play: model generates both sides, competitive improvement (debate, adversarial)
- Iterative refinement: generate → evaluate → filter → fine-tune → repeat
- Data flywheel: production usage generates data → label/filter → retrain → improve
- Model collapse: risk of training on own outputs, quality degradation over generations
- STaR (Self-Taught Reasoner): use CoT rationales for self-improvement
- Weak-to-strong generalization: using weaker model's supervision to improve stronger model
- Interview angle: "Explain Constitutional AI and how it differs from RLHF" / "What is model collapse and how do you prevent it?"

**Dependencies:** Phase 1 (templates).

---

#### G9.4 — Synthetic Data Index Page

**Task:** Write `docs/genai/synthetic-data/index.md`.

**Dependencies:** G9.1–G9.3 complete.

---

## Company-Specific GenAI Focus Areas

> This section doesn't create new pages — it defines **GenAI-specific content requirements** that should be added to the existing company guide pages in `docs/company-guides/`. This should be done as a follow-up task after the company guides (Phase 5.3) and this GenAI plan are both complete.

### Company Guide GenAI Additions

| Company | GenAI Focus Areas to Add |
|---|---|
| **Anthropic** (`anthropic.md`) | Constitutional AI, RLHF/RLAIF pipeline, interpretability (mechanistic interpretability, sparse autoencoders), safety research (red teaming, alignment), Claude architecture speculation, MCP protocol, responsible scaling policy, "AI Engineer" role focus |
| **OpenAI** (`openai.md`) | GPT architecture evolution, RLHF pipeline, scaling laws, inference optimization at scale, function calling/tool use system, Codex/Copilot, safety (alignment, red teaming), o1/o3 reasoning models |
| **Google DeepMind** (`deepmind.md`) | Gemini (natively multimodal), PaLM/Gemma architecture, Transformer research heritage, AlphaFold/AlphaCode, TPU infrastructure, search integration (AI Overviews), research scientist roles (heavy math/theory) |
| **Meta** (`meta.md`) | Llama open-source models, FAIR research (self-supervised learning, vision), PyTorch ecosystem, training infrastructure (RSC cluster), open-source philosophy, Segment Anything, LLaMA training/fine-tuning details |
| **Amazon** (`amazon.md`) | Bedrock (managed LLM service), model hosting/serving at scale, SageMaker integration, Alexa AI, custom chips (Trainium, Inferentia), enterprise AI, Nova models |
| **Apple** (`apple.md`) | On-device AI (Apple Intelligence), privacy-preserving ML, small/efficient models, Core ML, Private Cloud Compute, Siri/intelligence features, model compression for mobile |
| **Microsoft** (`microsoft.md`) | Azure OpenAI Service, Copilot ecosystem (GitHub, M365, Dynamics), enterprise AI deployment, Phi small models, responsible AI framework, AI infrastructure (custom silicon, data centers) |
| **Netflix** (`netflix.md`) | Recommendation at scale, personalization with GenAI, content understanding, A/B testing culture, large-scale ML infra |
| **Google (Cloud/Core)** (`google.md`) | Vertex AI, Gemini API, AI Studio, search quality (BERT→MUM→Gemini), ads ML + GenAI, Cloud TPU serving, responsible AI principles |

---

## Navigation Structure Update

The following should be added to `mkdocs.yml` nav under the GenAI section:

```yaml
  - GenAI:
    - genai/index.md
    - LLM Internals:                          # NEW (G1)
      - genai/llm-internals/index.md
      - genai/llm-internals/tokenization-deep-dive.md
      - genai/llm-internals/positional-encodings.md
      - genai/llm-internals/attention-variants.md
      - genai/llm-internals/kv-cache.md
      - genai/llm-internals/decoding-strategies.md
      - genai/llm-internals/context-windows.md
      - genai/llm-internals/mixture-of-experts.md
    - Inference Optimization:                  # NEW (G2)
      - genai/inference-optimization/index.md
      - genai/inference-optimization/quantization.md
      - genai/inference-optimization/model-parallelism.md
      - genai/inference-optimization/continuous-batching.md
      - genai/inference-optimization/serving-frameworks.md
      - genai/inference-optimization/gpu-memory-management.md
      - genai/inference-optimization/cost-optimization.md
    - Pre-training:                            # NEW (G3)
      - genai/pretraining/index.md
      - genai/pretraining/pretraining-objectives.md
      - genai/pretraining/data-curation.md
      - genai/pretraining/training-infrastructure.md
      - genai/pretraining/training-dynamics.md
    - Multimodal AI:                           # NEW (G4)
      - genai/multimodal/index.md
      - genai/multimodal/vision-language-models.md
      - genai/multimodal/diffusion-models.md
      - genai/multimodal/text-to-image.md
      - genai/multimodal/speech-audio.md
      - genai/multimodal/video-understanding.md
      - genai/multimodal/multimodal-rag.md
    - RAG:                                     # EXISTING (3.5)
      - ...
    - Prompt Engineering:                      # EXISTING (3.6)
      - ...
    - Agentic Systems:                         # EXISTING (3.7)
      - ...
    - Production Patterns:                     # NEW (G5)
      - genai/production-patterns/index.md
      - genai/production-patterns/structured-output.md
      - genai/production-patterns/streaming-architecture.md
      - genai/production-patterns/llm-observability.md
      - genai/production-patterns/model-routing.md
      - genai/production-patterns/caching-strategies.md
    - Synthetic Data:                          # NEW (G9)
      - genai/synthetic-data/index.md
      - genai/synthetic-data/synthetic-data-generation.md
      - genai/synthetic-data/llm-data-labeling.md
      - genai/synthetic-data/self-improvement.md
    - Guardrails & Safety:                     # EXISTING (3.8) + NEW pages
      - genai/guardrails-safety/hallucination-detection.md
      - genai/guardrails-safety/content-filtering.md
      - genai/guardrails-safety/alignment-techniques.md
      - genai/guardrails-safety/red-teaming.md              # NEW
      - genai/guardrails-safety/bias-fairness.md            # NEW
      - genai/guardrails-safety/copyright-data-governance.md # NEW
      - genai/guardrails-safety/regulation-compliance.md     # NEW
    - Evaluation:                              # EXISTING (3.8)
      - ...
```

And under `ml-system-design/`:

```yaml
  - ML System Design:
    - ml-system-design/index.md
    - ml-system-design/design-framework.md
    - Case Studies:                            # EXISTING (4.2)
      - ...
    - GenAI Case Studies:                      # NEW (G6)
      - ml-system-design/genai-case-studies/index.md
      - ml-system-design/genai-case-studies/rag-enterprise-search.md
      - ml-system-design/genai-case-studies/llm-gateway.md
      - ml-system-design/genai-case-studies/code-generation-system.md
      - ml-system-design/genai-case-studies/ai-agent-platform.md
      - ml-system-design/genai-case-studies/content-generation-pipeline.md
      - ml-system-design/genai-case-studies/voice-ai-assistant.md
      - ml-system-design/genai-case-studies/document-understanding.md
    - Data Engineering:                        # EXISTING
      - ...
```

And under `coding/`:

```yaml
  - Coding:
    - coding/index.md
    - Python for ML:                           # EXISTING
      - ...
    - Implement from Scratch:                  # EXISTING (4.6)
      - ...
    - GenAI from Scratch:                      # NEW (G7)
      - coding/genai-from-scratch/index.md
      - coding/genai-from-scratch/bpe-tokenizer.md
      - coding/genai-from-scratch/kv-cache.md
      - coding/genai-from-scratch/sampling-strategies.md
      - coding/genai-from-scratch/beam-search.md
      - coding/genai-from-scratch/rope-encoding.md
      - coding/genai-from-scratch/lora-layer.md
      - coding/genai-from-scratch/vector-search.md
    - DSA for ML:                              # EXISTING
      - ...
```

---

## Dependency Graph

```
All G*.0 (Placeholders + Nav) ────── depends on Phase 0 (0.1, 0.3)
  │
  ├── G1 (LLM Internals)
  │   ├── G1.1-G1.7 ─────────────── depends on G1.0 + Phase 1 (templates)
  │   └── G1.8 (Index) ──────────── depends on G1.1-G1.7
  │
  ├── G2 (Inference Optimization)
  │   ├── G2.1-G2.6 ─────────────── depends on G2.0 + Phase 1
  │   └── G2.7 (Index) ──────────── depends on G2.1-G2.6
  │
  ├── G3 (Pre-training)
  │   ├── G3.1-G3.4 ─────────────── depends on G3.0 + Phase 1
  │   └── G3.5 (Index) ──────────── depends on G3.1-G3.4
  │
  ├── G4 (Multimodal)
  │   ├── G4.1-G4.6 ─────────────── depends on G4.0 + Phase 1
  │   │   └── G4.3 (text-to-image) ─ best after G4.2 (diffusion)
  │   └── G4.7 (Index) ──────────── depends on G4.1-G4.6
  │
  ├── G5 (Production Patterns)
  │   ├── G5.1-G5.5 ─────────────── depends on G5.0 + Phase 1
  │   └── G5.6 (Index) ──────────── depends on G5.1-G5.5
  │
  ├── G6 (GenAI System Design)
  │   ├── G6.1-G6.7 ─────────────── depends on G6.0 + Phase 1 + 4.1 (design framework)
  │   └── G6.8 (Index) ──────────── depends on G6.1-G6.7
  │
  ├── G7 (GenAI Coding)
  │   ├── G7.1-G7.7 ─────────────── depends on G7.0 + Phase 1
  │   └── G7.8 (Index) ──────────── depends on G7.1-G7.7
  │
  ├── G8 (Responsible AI expansion) ─ depends on Phase 1 (templates)
  │   └── G8.1-G8.4 ─────────────── parallelizable
  │
  └── G9 (Synthetic Data)
      ├── G9.1-G9.3 ─────────────── depends on G9.0 + Phase 1
      └── G9.4 (Index) ──────────── depends on G9.1-G9.3

Cross-section dependencies:
  - G6 (GenAI System Design) benefits from G1, G2, G5 being done first (references their concepts)
  - G7 (GenAI Coding) benefits from G1 being done first (implements concepts from G1)
  - G4.3 (text-to-image) depends on G4.2 (diffusion models)
  - G4.6 (multimodal RAG) cross-links to existing RAG section (3.5)
  - G6.6 (voice AI) cross-links to G4.4 (speech & audio)

All G sections are parallelizable with each other at the section level.
Within each section, content sub-phases are parallelizable (only the index page must come last).
```

---

## Estimated Scope

| Section | Sub-phases | New Pages | Parallelizable |
|---|---|---|---|
| G1 — LLM Internals | 9 | 8 | Yes (within section) |
| G2 — Inference Optimization | 8 | 7 | Yes |
| G3 — Pre-training | 6 | 5 | Yes |
| G4 — Multimodal AI | 8 | 7 | Mostly (G4.3 after G4.2) |
| G5 — Production Patterns | 7 | 6 | Yes |
| G6 — GenAI System Design | 9 | 8 | Yes |
| G7 — GenAI Coding | 9 | 8 | Yes |
| G8 — Responsible AI (expand) | 4 | 4 | Yes |
| G9 — Synthetic Data | 5 | 4 | Yes |
| Company guide updates | 1 | 0 (updates only) | Yes |
| **Total** | **66** | **~57 new pages + 9 index pages + company guide updates** | |

Combined with the initial plan (~140 pages) and math foundations (~16 pages), the full site would have **~230+ pages**.

---

## Recommended Implementation Order

For maximum impact, implement in this order:

1. **G1 (LLM Internals)** — foundational to everything else, most asked in interviews
2. **G2 (Inference Optimization)** — hottest hiring area, builds on G1
3. **G7 (GenAI Coding)** — directly testable in interviews, implements G1/G2 concepts
4. **G5 (Production Patterns)** — critical for "AI Engineer" roles
5. **G4 (Multimodal)** — rapidly growing interview topic
6. **G6 (GenAI System Design)** — ties everything together
7. **G3 (Pre-training)** — important for research roles, less for applied
8. **G9 (Synthetic Data)** — niche but increasingly relevant
9. **G8 (Responsible AI)** — important for Anthropic/Google, supplementary elsewhere

---

## Agent Handoff Checklist

When assigning a sub-phase to a coding agent, provide:

1. This document (for GenAI plan context)
2. The main `initial_plan.md` (for overall project context)
3. The specific sub-phase number and description
4. The concept template file (`docs/_templates/concept-template.md`)
5. The contributing guide (`docs/contributing.md`)
6. The `mkdocs.yml` config file
7. For system design sub-phases (G6): also provide the system design template (`docs/_templates/system-design-template.md`)
8. For coding sub-phases (G7): also provide examples from the existing implement-from-scratch section
9. Clear instruction: "Output should be a PR with only the files specified in the sub-phase"
10. Reminder: All math must use `$...$` for inline and `$$...$$` for block LaTeX
11. Reminder: Mermaid diagrams use ` ```mermaid ` fenced code blocks
12. Reminder: Each concept page must have an "Interview Angle" section with concrete question examples
