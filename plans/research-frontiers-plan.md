# Research Frontiers — Cutting-Edge AI/ML Topics Implementation Plan

> **Purpose:** A comprehensive web research survey (July 2026) of the latest AI/ML research frontiers identified 12 high-impact research areas that are actively shaping 2025–2026 interviews and production systems but are **not covered by any existing Xynoris plan**. This plan closes those gaps, adding both the frontier topics themselves AND prerequisite knowledge pages where readers need foundational context to understand the new material.
>
> **Estimated new pages:** ~62 new pages + ~8 prerequisite pages + nav/cross-reference updates
> **Task ID prefix:** `RF` (Research Frontiers)
> **Dependencies:** All prior plans (initial through advanced-topics). This plan only adds; it does not refactor existing pages except where cross-links are inserted.

---

## Conventions (read before starting any task)

- **Templates:** Use the templates in `_templates/` at the repo root (`concept-template.md`, `question-template.md`, `system-design-template.md`, `company-guide-template.md`). Follow `docs/contributing.md`.
- **Page anatomy (concept pages):** TL;DR → Intuition → Deep dive sections with Mermaid diagrams → Code Implementation (runnable Python) → Interview Angle (5–8 real question phrasings) → Common Mistakes → Connections (cross-links) → Knowledge Check (5-question quiz using the existing quiz widget format from `docs/assets/javascripts/quiz.js`).
- **Math:** MathJax via `pymdownx.arithmatex` — use `$$...$$` / `$...$`. `\boldsymbol` is available.
- **Code blocks:** Every fence must declare a language (the linter enforces this — see `scripts/lint_content.py`).
- **Quality gate for every task:** `mkdocs build --strict` passes with zero warnings, and `python scripts/lint_content.py` passes.
- **Nav:** `mkdocs.yml` has exactly 7 top-level tabs (Home, Foundations, Deep Learning, GenAI, ML System Design, Coding, Interview Prep). Do NOT add new tabs — all new sections nest inside existing tabs.
- **Tags:** Add appropriate `tags:` frontmatter to every new page (see existing pages for the taxonomy).
- **Quizzes:** Every new content page MUST include a 5-question quiz widget at the bottom. Use the existing quiz widget format: `<div class="quiz" data-questions='[JSON]'></div>` with single-quoted HTML attribute. Use typographic apostrophes (`'`, Unicode U+2019) inside JSON strings to avoid breaking the single-quoted attribute wrapper.
- **Cross-links:** Every new page must include a "Connections" section linking to 3–5 related pages on the site. Prefer deep links (to specific sections) over top-level index links.

### Writing Style (mandatory — read `plans/writing-style-plan.md` and `_templates/STYLE.md` before writing)

All content must match the site's established "Chip Huyen voice." Key rules:

**Voice and tone:**
- Conversational formality — contractions are fine ("it's", "you'll"). Direct second-person for advice ("you can mitigate this with…"), third person for description ("A router typically consists of…"). Knowledgeable but never patronizing.
- Active voice, present tense by default.
- Opinions are stated, then justified: "Semantic caching's value is more dubious — here's why." Never unexplained hedging.
- Sentence length varies deliberately. Short declaratives carry key claims; longer sentences carry the mechanics.

**Explanation technique:**
- Progressive complexity. Start from the simplest version of the idea, add one layer at a time. Name the pattern before the acronym.
- Analogies ground abstractions, stated as equivalences.
- Concrete before abstract — introduce a mechanism with a real scenario or worked mini-example, then generalize.
- Trade-offs get explicit framing: name the trade-off, present both sides fairly, then weigh in with a recommendation and the reason.

**Mathematics (if the page has equations):**
- Plain-English intuition sentence immediately before every display equation.
- One plain-terms sentence immediately after every display equation stating what it means operationally (vary the framing — no stock phrases).
- Every symbol defined at first use, preferably in prose before the equation.
- A worked numeric example after each load-bearing equation showing what the formula does.
- Keep prose-to-math around 70/30 — equations are supporting evidence, not primary content.

**Exemplar pages to study before writing:**
- For concept pages: match the style of `docs/genai/llm-internals/attention-variants.md` and `docs/genai/rag/advanced-rag.md`.
- For system design pages: match the style of `docs/ml-system-design/framework/serving-and-inference.md`.

---

## Research Areas Overview

The 12 research areas were identified through a July 2026 web survey of arXiv papers, conference proceedings (NeurIPS 2025, ICLR 2026), industry blog posts, and frontier lab publications. Each area was cross-checked against all 15 existing Xynoris plans to confirm it is **not already owned by another plan**.

| # | Research Area | Why it matters for 2026+ interviews | Prerequisite pages needed |
|---|---|---|---|
| 1 | Test-Time Training (TTT) | Distinct from test-time compute (CG-1); weight updates at inference enabling 35× speedup at 2M tokens; Stanford/NVIDIA breakthrough | Existing: `context-windows.md`, `attention-variants.md` |
| 2 | Native Multimodal / Omni Models | Unified any-to-any models (Qwen-Omni, Gemini natively multimodal) replacing modular VLM pipelines; standard at Google, Meta multimodal teams | Existing: `vision-language-models.md`, `speech-audio.md` |
| 3 | Long Context Engineering | Production-grade million-token inference (Ring Attention, FlashAttention-3, prefix caching, lost-in-the-middle); standard serving question | New prerequisite: `attention-engineering.md` |
| 4 | Flow Matching & Rectified Flow | Replaced DDPM as the dominant generative paradigm (SD3, Flux, Sora 2); 150+ ICLR 2026 submissions | Existing: `diffusion-models.md`, `autoencoders-vaes.md`; New prerequisite: `normalizing-flows-neural-odes.md` |
| 5 | Byte-Level / Tokenizer-Free Models | BLT, EvaByte challenging BPE dominance; better for multilingual/code/robustness; active frontier | Existing: `tokenization-deep-dive.md` |
| 6 | Continual Learning & Catastrophic Forgetting | Critical for production LLMs (fine-tuning without forgetting); ICLR 2026 benchmark MemoryAgentBench | New prerequisite: `transfer-learning-theory.md` |
| 7 | Neuro-Symbolic AI | Combining neural fluency with symbolic rigor; compliance, formal verification, robotics; growing at Anthropic/DeepMind | Existing: `model-explainability.md` |
| 8 | AI for Science | AlphaFold (Nobel Prize 2024), GNoME (materials), protein design; standard at DeepMind, Isomorphic Labs | New prerequisite: `scientific-ml-foundations.md` |
| 9 | Advanced Reward Modeling | PRMs vs ORMs, ThinkPRM, verifiable process rewards, automated supervision; core to reasoning training | Existing: `reasoning-rl.md`, `rlhf-dpo.md` |
| 10 | AI Inference Hardware Landscape | GPUs vs TPUs vs LPUs vs custom ASICs; NVIDIA acquired Groq for $20B; memory bandwidth dominates | Existing: `gpu-infrastructure.md`, `serving-frameworks.md` |
| 11 | Advanced KV Cache & Attention Optimization | PagedAttention, prefix caching (85–95% cost savings), KV quantization, eviction policies; standard serving interview | Existing: `kv-cache.md`, `continuous-batching.md` |
| 12 | Dynamic Evaluation & Benchmark Science | Contamination detection, LiveBench, SWE-bench Pro; "how do you evaluate fairly?" is the meta-question | Existing: `benchmarks.md`, `llm-evaluation-frameworks.md` |

---

## Phase Dependency Graph

```
RF-0 (placeholders + nav)
 ├── RF-1 (Test-Time Training)
 ├── RF-2 (Native Multimodal / Omni Models)
 ├── RF-3 (Long Context Engineering + prerequisite)
 ├── RF-4 (Flow Matching & Rectified Flow)
 ├── RF-5 (Byte-Level Models)
 ├── RF-6 (Continual Learning + prerequisite)
 ├── RF-7 (Neuro-Symbolic AI)
 ├── RF-8 (AI for Science + prerequisite)
 ├── RF-9 (Advanced Reward Modeling)
 ├── RF-10 (AI Inference Hardware)
 ├── RF-11 (Advanced KV Cache & Attention Optimization)
 └── RF-12 (Dynamic Evaluation & Benchmark Science)
       └── RF-13 (cross-linking, study-plan updates, QA)  ← requires RF-1..RF-12
```

Phases RF-1 through RF-12 are independent of each other and can be executed by separate agents in parallel once RF-0 lands.

---

## Phase RF-0 — Placeholder Files & Navigation

> **Goal:** Create every new file as a placeholder (title + one-line description + `tags:` frontmatter) and wire up `mkdocs.yml` so parallel content agents never touch the nav again.

### RF-0.1 — Create placeholder files

**Task:** Create all files listed below with valid frontmatter, an H1, and a one-sentence description. No content yet.

```
# Research Frontier: Test-Time Training
docs/genai/llm-internals/test-time-training.md

# Research Frontier: Native Multimodal / Omni Models
docs/genai/multimodal/native-multimodal-models.md
docs/genai/multimodal/any-to-any-generation.md

# Research Frontier: Long Context Engineering
docs/genai/inference-optimization/long-context-engineering.md
docs/genai/inference-optimization/attention-engineering.md         # prerequisite

# Research Frontier: Flow Matching & Rectified Flow
docs/deep-learning/architectures/normalizing-flows-neural-odes.md  # prerequisite
docs/genai/multimodal/flow-matching.md

# Research Frontier: Byte-Level / Tokenizer-Free Models
docs/genai/llm-internals/byte-level-models.md

# Research Frontier: Continual Learning
docs/deep-learning/training-practices/continual-learning.md
docs/deep-learning/training-practices/transfer-learning-theory.md  # prerequisite (enhances existing transfer-learning.md)

# Research Frontier: Neuro-Symbolic AI
docs/deep-learning/architectures/neuro-symbolic-ai.md

# Research Frontier: AI for Science
docs/deep-learning/ai-for-science/
├── index.md
├── protein-structure-prediction.md
├── molecular-generation-drug-discovery.md
├── materials-discovery.md
└── scientific-ml-foundations.md                                    # prerequisite

# Research Frontier: Advanced Reward Modeling
docs/genai/reasoning/reward-modeling-deep-dive.md
docs/genai/reasoning/process-reward-models.md

# Research Frontier: AI Inference Hardware
docs/genai/inference-optimization/inference-hardware-landscape.md
docs/genai/inference-optimization/hardware-aware-optimization.md

# Research Frontier: Advanced KV Cache & Attention Optimization
docs/genai/inference-optimization/kv-cache-optimization.md
docs/genai/inference-optimization/prefix-caching.md

# Research Frontier: Dynamic Evaluation & Benchmark Science
docs/genai/evaluation/benchmark-contamination.md
docs/genai/evaluation/dynamic-evaluation.md

# System Design Case Studies for Research Frontiers
docs/ml-system-design/genai-case-studies/long-context-system.md
docs/ml-system-design/genai-case-studies/multimodal-pipeline.md
docs/ml-system-design/genai-case-studies/scientific-ml-platform.md

# From-Scratch Coding for Research Frontiers
docs/coding/genai-from-scratch/flow-matching-sampler.md
docs/coding/genai-from-scratch/byte-level-encoder.md
docs/coding/genai-from-scratch/paged-attention.md
docs/coding/genai-from-scratch/process-reward-model.md

# Company Guides (research-heavy)
docs/company-guides/isomorphic-labs.md
docs/company-guides/stability-ai.md

# Comparison Pages
docs/genai/comparisons/flow-matching-vs-diffusion.md
docs/genai/comparisons/native-vs-modular-multimodal.md
docs/deep-learning/comparisons/continual-vs-transfer-learning.md

# Mock Interview
docs/interview-prep/mock-interviews/research-frontiers-deep-dive.md
```

### RF-0.2 — Update `mkdocs.yml` nav

**Task:** Insert all new pages into the nav. Exact placements:

Under `GenAI > LLM Internals:` (after `mechanistic-interpretability.md`):
```yaml
      - genai/llm-internals/test-time-training.md
      - genai/llm-internals/byte-level-models.md
```

Under `Deep Learning > Architectures:` (after `neuro-symbolic-ai.md`):
```yaml
      - deep-learning/architectures/normalizing-flows-neural-odes.md
```

Under `GenAI > Multimodal AI:` (after `multimodal-rag.md`):
```yaml
      - genai/multimodal/native-multimodal-models.md
      - genai/multimodal/any-to-any-generation.md
      - genai/multimodal/flow-matching.md
```

Under `GenAI > Inference Optimization:` (after `cost-optimization.md`):
```yaml
      - genai/inference-optimization/long-context-engineering.md
      - genai/inference-optimization/attention-engineering.md
      - genai/inference-optimization/kv-cache-optimization.md
      - genai/inference-optimization/prefix-caching.md
      - genai/inference-optimization/inference-hardware-landscape.md
      - genai/inference-optimization/hardware-aware-optimization.md
```

Under `GenAI > Reasoning & Test-Time Compute:` (after `reasoning-distillation.md`):
```yaml
      - genai/reasoning/reward-modeling-deep-dive.md
      - genai/reasoning/process-reward-models.md
```

Under `GenAI > Evaluation:` (after `agent-evaluation.md`):
```yaml
      - genai/evaluation/benchmark-contamination.md
      - genai/evaluation/dynamic-evaluation.md
```

Under `GenAI > Comparisons:`:
```yaml
      - Flow Matching vs. Diffusion: genai/comparisons/flow-matching-vs-diffusion.md
      - Native vs. Modular Multimodal: genai/comparisons/native-vs-modular-multimodal.md
```

Under `Deep Learning:` — add a new section `AI for Science:` after `Model Compression:`:
```yaml
    - AI for Science:
      - deep-learning/ai-for-science/index.md
      - deep-learning/ai-for-science/scientific-ml-foundations.md
      - deep-learning/ai-for-science/protein-structure-prediction.md
      - deep-learning/ai-for-science/molecular-generation-drug-discovery.md
      - deep-learning/ai-for-science/materials-discovery.md
```

Under `Deep Learning > Architectures:` (after `state-space-models.md`):
```yaml
      - deep-learning/architectures/neuro-symbolic-ai.md
```

Under `Deep Learning > Training Practices:` (after `self-supervised-learning.md`):
```yaml
      - deep-learning/training-practices/continual-learning.md
      - deep-learning/training-practices/transfer-learning-theory.md
```

Under `Deep Learning > Comparisons:` (create if not exists, or add):
```yaml
    - Comparisons:
      - Continual vs. Transfer Learning: deep-learning/comparisons/continual-vs-transfer-learning.md
```

Under `ML System Design > GenAI Case Studies:` (after `document-understanding.md`):
```yaml
      - ml-system-design/genai-case-studies/long-context-system.md
      - ml-system-design/genai-case-studies/multimodal-pipeline.md
      - ml-system-design/genai-case-studies/scientific-ml-platform.md
```

Under `Coding > GenAI from Scratch:` (after `moe-router.md`):
```yaml
      - coding/genai-from-scratch/flow-matching-sampler.md
      - coding/genai-from-scratch/byte-level-encoder.md
      - coding/genai-from-scratch/paged-attention.md
      - coding/genai-from-scratch/process-reward-model.md
```

Under `Interview Prep > Company Guides:` (after `ai-startups.md` or at end of Frontier Labs):
```yaml
      - company-guides/isomorphic-labs.md
      - company-guides/stability-ai.md
```

Under `Interview Prep > Mock Interviews:` (after last mock):
```yaml
      - interview-prep/mock-interviews/research-frontiers-deep-dive.md
```

**Acceptance Criteria:**
- `mkdocs build --strict` passes; every new page appears in the sidebar; still exactly 7 top-level tabs; no orphaned pages.

---

## Phase RF-1 — Test-Time Training (1 page)

> **Goal:** Cover Test-Time Training (TTT) — a paradigm where model weights are updated at inference time to adapt to specific inputs. Distinct from test-time *compute* (CG-1 covers chain-of-thought, best-of-N, tree search); TTT involves actual gradient-based weight updates.

**Prerequisites the reader needs:** `genai/llm-internals/attention-variants.md`, `genai/llm-internals/context-windows.md` (both exist).

### RF-1.1 — `genai/llm-internals/test-time-training.md`

**Content requirements:**

- **What TTT is and why it differs from test-time compute:**
  - Test-time compute = more inference tokens (chain-of-thought, search); test-time training = gradient updates to model weights during inference
  - Analogy: test-time compute is like thinking harder about a test question; TTT is like studying the textbook briefly before answering

- **Theoretical motivation:**
  - Foundation models are globally underparameterized — they must compress knowledge about everything; TTT provides specialization for the specific input at hand
  - The specialization-after-generalization hypothesis (arXiv 2509.24510): base model generalizes, TTT specializes without forgetting

- **Architecture variants:**
  - TTT with self-supervised objectives: reconstruct masked portions of the input, using the reconstruction loss to update hidden-state parameters
  - TTT layers as replacements for attention: TTT-Linear and TTT-MLP (Sun et al., 2024) where the hidden state is a model that gets updated per-token
  - TTT-E2E: end-to-end test-time training achieving 35× inference speedup over full attention at 2M tokens while matching accuracy (Stanford/NVIDIA/UC Berkeley, December 2025)
  - ViT³ (Vision Test-Time Training): pure TTT architecture for vision achieving linear complexity (arXiv 2512.01643)
  - Relationship to linear attention: TTT with KV binding is secretly linear attention (arXiv 2602.21204)

- **How TTT enables long context:**
  - Standard attention is O(n²) in context length; TTT processes context in O(n) by absorbing it into model weights
  - Comparison: attention stores all context in KV cache (memory-intensive); TTT compresses context into weight updates (lossy but compact)
  - Trade-off: TTT is lossier than attention for verbatim recall but better for tasks requiring integration over long ranges

- **Applications:**
  - Long-context language modeling (2M+ tokens)
  - Video generation and novel view synthesis
  - Spatial intelligence (Spatial-TTT, arXiv 2603.12255)
  - In-context learning enhancement (arXiv 2503.11842: TTT provably improves transformers as in-context learners)

- **Limitations and open questions:**
  - Compute overhead of gradient steps during inference (latency cost)
  - Catastrophic forgetting risk during TTT updates
  - When TTT helps vs hurts: works well for long-range integration, poorly for precise retrieval
  - Hybrid approaches: attention for nearby context + TTT for distant context

- **Code:** Implement a minimal TTT layer that updates its weights on each input via a self-supervised loss, compare recall accuracy vs a standard attention layer on a long-sequence retrieval task

- **Interview Angle:** "What's the difference between test-time training and test-time compute?", "How does TTT achieve linear complexity for long sequences?", "Your model needs to process a 2M-token document — compare attention, SSMs, and TTT approaches", "When would TTT hurt performance?", "Explain why TTT with KV binding reduces to linear attention"

**Sources:**
- [Test-Time Training Provably Improves Transformers as In-context Learners](https://arxiv.org/abs/2503.11842)
- [Specialization after Generalization: Towards Understanding Test-Time Training](https://arxiv.org/abs/2509.24510)
- [TTT-E2E: Test-Time Training Long-Context Inference Breakthrough](https://introl.com/blog/ttt-e2e-test-time-training-long-context-inference-breakthrough-2026)
- [Test-Time Training with KV Binding Is Secretly Linear Attention](https://arxiv.org/pdf/2602.21204)
- [ViT³: Unlocking Test-Time Training in Vision](https://arxiv.org/abs/2512.01643)
- [Spatial-TTT: Streaming Visual-based Spatial Intelligence](https://arxiv.org/pdf/2603.12255)

**Dependencies:** RF-0.

---

## Phase RF-2 — Native Multimodal / Omni Models (2 pages)

> **Goal:** Cover the architectural paradigm shift from modular multimodal systems (separate encoder + LLM backbone) to natively multimodal models trained from scratch on mixed-modality data. This is the dominant trend at Google, Meta, and Alibaba in 2025–2026.

**Prerequisites the reader needs:** `genai/multimodal/vision-language-models.md`, `genai/multimodal/speech-audio.md`, `genai/multimodal/diffusion-models.md` (all exist).

### RF-2.1 — `genai/multimodal/native-multimodal-models.md`

**Content requirements:**

- **The paradigm shift:**
  - **Modular multimodal** (2023–2024): separate vision encoder (CLIP/SigLIP) + frozen or lightly-tuned LLM backbone + projection layers; each modality added as an afterthought
  - **Native multimodal** (2025–2026): single transformer trained from scratch on interleaved text, image, audio, and video tokens; modalities are first-class citizens in the token stream
  - Why the shift: modular approaches hit a ceiling on cross-modal reasoning (can describe images but can't reason jointly across modalities); native training unlocks emergent cross-modal capabilities

- **Architectural approaches:**
  - **Early fusion**: all modalities tokenized and fed into a single transformer from layer 0; shared attention across modalities (Gemini approach)
  - **Late fusion with shared backbone**: modality-specific encoders produce tokens that merge at intermediate layers
  - **Thinker-Talker architecture**: internal "thinker" model processes all modalities → produces text reasoning → separate "talker" generates text/audio/video output (Qwen3.5-Omni approach)
  - **Diffusion/flow-matching heads**: autoregressive backbone for understanding + diffusion or flow-matching decoders for generation (hybrid approach)
  - **Discrete tokenization**: all modalities converted to discrete tokens via VQ-VAE or similar, processed uniformly (Chameleon/NExT-OMNI approach)

- **Key models (by architecture category, not ranking):**
  - Gemini 2.5 Pro: natively multimodal, 2M token context, text/image/audio/video understanding + generation
  - Qwen3.5-Omni: unified text/image/audio/video within a single pipeline; Thinker-Talker for streaming responses
  - GPT-4o: native audio understanding and generation with emotional prosody
  - Baichuan Omni 1.5: open-source 7B omni-modal model

- **Training considerations:**
  - Data mixing: how to balance modalities in training (text-heavy curricula with increasing multimodal data)
  - Tokenization per modality: text BPE, vision patches (ViT-style), audio spectrograms or codec tokens, video as frame sequences
  - Compute trade-offs: native training is more expensive upfront but produces more capable models
  - Evaluation: per-modality benchmarks vs cross-modal benchmarks

- **Mermaid:** Side-by-side architecture diagrams: modular VLM (separate encoder → projector → LLM) vs native multimodal (single early-fused transformer)

- **Interview Angle:** "Compare modular and native approaches to multimodal AI — trade-offs?", "Why is native multimodal training preferred for cross-modal reasoning?", "How would you tokenize video for a multimodal transformer?", "Design the training data pipeline for a native multimodal model", "What's the Thinker-Talker architecture and why does it help with streaming?"

### RF-2.2 — `genai/multimodal/any-to-any-generation.md`

**Content requirements:**

- **Any-to-any models:** models that both understand AND generate across modalities (text → image, audio → text, image → video, etc.)
  - Historical gap: most models could understand multiple modalities but generate only text; any-to-any closes this loop
  - NExT-OMNI: trained on large-scale interleaved data with discrete flow matching for generation across modalities (arXiv 2510.13721)

- **Generation approaches per modality:**
  - Text generation: standard autoregressive decoding
  - Image generation: autoregressive discrete tokens (Parti-style) vs diffusion/flow-matching heads (DALL-E 3/SD3-style)
  - Audio generation: codec-based token generation (SoundStorm) vs continuous waveform generation
  - Video generation: spatiotemporal latent diffusion (Sora/Cosmos approach; link `video-generation-world-models.md`)

- **Unified vs specialized decoders:** trade-off between one model that does everything (convenient but each modality may be weaker) vs specialized generation heads (stronger per-modality but more complex architecture)

- **Real-time interaction:** streaming multimodal output (text + audio simultaneously), interruptibility, emotional response in audio generation

- **Code:** Implement a toy any-to-any routing system: given input modality and desired output modality, select the appropriate encoding/decoding pathway

- **Interview Angle:** "Design the architecture for an any-to-any multimodal model", "What's harder — multimodal understanding or multimodal generation? Why?", "How would you evaluate an any-to-any model fairly across modalities?", "Streaming audio + text simultaneously — what are the architectural challenges?"

**Sources:**
- [NExT-OMNI: Towards Any-to-Any Omnimodal Foundation Models](https://arxiv.org/abs/2510.13721)
- [Unified Multimodal Understanding and Generation Models](https://arxiv.org/pdf/2505.02567)
- [Qwen3.5-Omni: Native Multimodal Model](https://www.marktechpost.com/2026/03/30/alibaba-qwen-team-releases-qwen3-5-omni-a-native-multimodal-model-for-text-audio-video-and-realtime-interaction/)
- [Awesome Multimodal Modeling (GitHub)](https://github.com/OpenEnvision/Awesome-Multimodal-Modeling)
- [vLLM-Omni: Disaggregated Serving for Multimodal Models](https://www.emergentmind.com/papers/2602.02204)

**Dependencies:** RF-0.

---

## Phase RF-3 — Long Context Engineering (2 pages + 1 prerequisite)

> **Goal:** Cover the full engineering stack for million-token context inference — from low-level attention kernels to system-level caching strategies. This extends the existing `context-windows.md` (which covers the concept) with production engineering depth.

**Prerequisites the reader needs:** `genai/llm-internals/attention-variants.md`, `genai/llm-internals/kv-cache.md` (both exist). This phase creates one new prerequisite page.

### RF-3.0 — `genai/inference-optimization/attention-engineering.md` (PREREQUISITE)

**Content requirements:**

- **FlashAttention lineage:**
  - FlashAttention-1: IO-aware tiling, fusing softmax into SRAM, avoiding materializing the N×N attention matrix in HBM
  - FlashAttention-2: better work partitioning across GPU warps, 2× speedup over FA-1
  - FlashAttention-3: asynchronous execution on H100 Tensor Cores, 1.3 PFLOPs/s, FP8 support (June 2024)
  - Why this matters: FlashAttention doesn't change O(n²) complexity but makes the constant factor 2–4× smaller

- **SageAttention:** INT8 quantized attention achieving plug-and-play inference acceleration (arXiv 2410.02367)

- **Sparse attention patterns:**
  - Local/sliding window attention: each token attends to a fixed window of neighbors
  - Dilated attention: attend to every k-th token for long-range dependencies
  - Mixture: local + global (Longformer, BigBird patterns)
  - Radial attention: O(n log n) sparse attention with energy decay for long video generation (arXiv 2506.19852)

- **Ring Attention:** distributing attention computation across multiple devices for sequences that don't fit on a single GPU; each device holds a chunk and attention is pipelined in a ring

- **Connection to linear attention and SSMs:** brief bridge to alternatives that achieve O(n) at the cost of expressiveness (link `state-space-models.md`, `test-time-training.md`)

- **Code:** Implement a simplified FlashAttention-style tiled attention computation in PyTorch, demonstrating the tiling strategy (conceptual, not at CUDA kernel level)

- **Interview Angle:** "Explain why FlashAttention speeds up attention without changing the algorithmic complexity", "Your model needs to handle 1M tokens on a single H100 — walk me through the attention stack", "Compare FlashAttention, sparse attention, and Ring Attention for long sequences", "What's SageAttention and when would you use it?"

### RF-3.1 — `genai/inference-optimization/long-context-engineering.md`

**Content requirements:**

- **The million-token context landscape (2026):**
  - Production models: Gemini 2.5 Pro (2M), Claude Sonnet 4 (1M), GPT-5 (512K), Qwen2.5-1M
  - What changed: RoPE extensions, training on longer sequences, engineering optimizations

- **Position encoding for long context:**
  - RoPE extensions: YaRN (NTK-aware interpolation), position interpolation, dynamic NTK scaling
  - ALiBi and its long-context behavior
  - Periodic RoPE for theoretically infinite context (arXiv 2605.27980)
  - Why position encoding is the first bottleneck for context extension

- **The "Lost in the Middle" problem:**
  - U-shaped performance: models retrieve information better from the beginning and end of long contexts
  - Mitigation strategies: reordering retrieved chunks, attention sinks (arXiv 2604.10098), iterative retrieval
  - Needle-in-a-haystack evaluation methodology and its limitations

- **Long context vs RAG:**
  - When to stuff everything in context vs when to retrieve: cost analysis, accuracy comparison, latency trade-offs
  - The convergence thesis: long context makes simple RAG less necessary but complex RAG (multi-hop, filtering) more important
  - Cache-Augmented Generation (link existing `cache-augmented-generation.md`): preloading entire corpus into context

- **Infrastructure for long context:**
  - Memory management: KV cache grows linearly with context → links to RF-11
  - Prefix caching for long system prompts → links to RF-11
  - Context window management strategies: summarization, compression, selective attention

- **Mermaid:** Decision tree: given context length, retrieval complexity, cost budget → choose attention strategy + KV cache strategy

- **Interview Angle:** "Your application needs to process 500K-token legal documents — design the inference stack", "Explain the lost-in-the-middle problem and how to mitigate it", "Compare YaRN and position interpolation for context extension", "Long context vs RAG — when do you choose each?", "How does Ring Attention enable multi-GPU long-context inference?"

**Sources:**
- [Ultimate Guide - Top LLMs for Long Context Windows 2026](https://www.siliconflow.com/articles/en/top-LLMs-for-long-context-windows)
- [LLM Context Window Management and Long-Context Strategies 2026](https://zylos.ai/research/2026-01-19-llm-context-management/)
- [The Huge Potential Implications of Long-Context Inference](https://epochai.substack.com/p/the-huge-potential-implications-of)
- [Periodic RoPE for Infinite Context LLMs](https://arxiv.org/pdf/2605.27980)
- [Attention Sink in Transformers: A Survey](https://arxiv.org/pdf/2604.10098)
- [SCOUT: Active Information Foraging for Long-Text Understanding](https://arxiv.org/pdf/2605.04496)
- [Efficient Attention Mechanisms for Large Language Models: A Survey](https://arxiv.org/abs/2507.19595)

**Dependencies:** RF-0. RF-3.0 (prerequisite) should land before or alongside RF-3.1.

---

## Phase RF-4 — Flow Matching & Rectified Flow (1 page + 1 comparison)

> **Goal:** Cover the flow matching paradigm that has replaced DDPM-style diffusion as the dominant generative modeling approach for images and video. Over 30 NeurIPS 2025 papers and 150+ ICLR 2026 submissions use flow matching.

**Prerequisites the reader needs:** `genai/multimodal/diffusion-models.md` (exists — covers DDPM/DDIM), `deep-learning/architectures/autoencoders-vaes.md` (exists — covers VAEs and latent spaces). This phase creates one new prerequisite page on normalizing flows and neural ODEs, which are the theoretical foundation of flow matching but don't exist on the site.

### RF-4.0 — `deep-learning/architectures/normalizing-flows-neural-odes.md` (PREREQUISITE)

**Content requirements:**

- **Normalizing flows:**
  - Core idea: learn an invertible transformation from a simple distribution (Gaussian) to a complex data distribution
  - Change-of-variables formula: how to compute exact likelihoods through invertible transformations (MathJax)
  - Architectures: RealNVP (affine coupling layers), Glow (1×1 convolutions), autoregressive flows (MAF/IAF)
  - Trade-off: exact likelihoods but architecturally constrained (must be invertible)
  - Comparison with VAEs: normalizing flows give exact densities, VAEs give approximate ELBO (link `autoencoders-vaes.md`)

- **Neural ODEs:**
  - Core idea: instead of discrete layers, model a continuous transformation as an ordinary differential equation: $\frac{dh}{dt} = f_\theta(h(t), t)$
  - Solve with ODE solvers (Euler, RK4, adaptive step); backpropagate through the ODE solver via adjoint method
  - Advantages: memory-efficient (don't store intermediate activations), continuous-depth models, arbitrary evaluation points
  - Limitations: slow training (sequential ODE solving), numerical precision issues

- **Continuous Normalizing Flows (CNFs):**
  - Combining normalizing flows with neural ODEs: model the transformation as a continuous flow governed by a neural ODE
  - Instantaneous change of variables: trace of the Jacobian instead of full determinant (Hutchinson's trace estimator)
  - Why this matters: CNFs remove the architectural constraints of discrete normalizing flows (don't need invertible layers)
  - This is the direct theoretical foundation of flow matching (link `flow-matching.md`)

- **Code:** Implement a simple normalizing flow (RealNVP) on 2-D toy data: affine coupling layers, exact log-likelihood computation, sampling

- **Interview Angle:** "What's a normalizing flow and how does it differ from a VAE?", "Explain the change-of-variables formula in plain terms", "What's a neural ODE and when would you use one?", "How do continuous normalizing flows relate to flow matching?"

### RF-4.1 — `genai/multimodal/flow-matching.md`

**Content requirements:**

- **From diffusion to flow matching — the conceptual bridge:**
  - Diffusion models: add noise step by step (forward process), learn to reverse it (backward process); the forward process follows a fixed noise schedule
  - Flow matching: instead of a stochastic noising/denoising process, learn a deterministic velocity field that transports samples from noise to data along straight paths
  - Continuous normalizing flows (CNFs): the theoretical foundation — a neural ODE defines a smooth transformation from noise to data

- **Rectified flow:**
  - Core idea: connect data points to noise samples with straight lines; train a model to predict the velocity (direction + speed) along these straight paths
  - Why straight paths: straighter trajectories enable fewer sampling steps; DDPM's curved trajectories require 50–1000 steps, rectified flow needs 1–10
  - Mathematical formulation: the linear interpolation $x_t = (1-t) x_0 + t \epsilon$, the velocity field $v_\theta(x_t, t)$ trained to match $\epsilon - x_0$
  - Reflow: iteratively straightening trajectories by re-training on (start, end) pairs from the current flow

- **Optimal transport perspective:**
  - Why OT matters: minimizing transport cost leads to straight paths and efficient generation
  - Mini-batch OT: practical approximation used in training
  - Relationship to Wasserstein distance and its computational implications

- **Architecture: Diffusion Transformers (DiT) + Flow Matching:**
  - DiT: replacing U-Net with a transformer backbone for the denoising/velocity network
  - SiT: scalable interpolant transformers exploring flow matching configurations with DiT architecture
  - SD3/Flux: production-scale rectified flow models; MMDiT (multi-modal DiT) architecture with text-image joint attention

- **Practical implications:**
  - Faster sampling: 1–4 step generation with adversarial distillation (SD3.5 Turbo)
  - Better training: simpler loss landscape, fewer hyperparameters than diffusion schedules
  - Scalability: flow matching scales better to high resolution and video (link `video-generation-world-models.md`)
  - Guidance: classifier-free guidance works similarly; flow matching + guidance produces state-of-the-art text-to-image

- **Beyond images — flow matching in other domains:**
  - Video generation (Sora 2, Cosmos 3)
  - Speech synthesis
  - Protein structure generation (link RF-8)
  - Tabular data generation (RecTable, arXiv 2503.20731)

- **Code:** Implement a simple rectified flow training loop on 2-D toy data (Swiss roll): linear interpolation, velocity prediction, Euler sampling with 5 vs 50 steps showing the quality/speed trade-off. Compare with DDPM from the existing `diffusion-sampler.md` from-scratch page.

- **Interview Angle:** "Explain flow matching to someone who understands diffusion models", "Why do rectified flow models need fewer sampling steps?", "What is the optimal transport connection in flow matching?", "SD3 uses flow matching instead of DDPM — what's the advantage?", "Compare flow matching and diffusion for video generation", "How does the DiT architecture differ from U-Net for generative modeling?"

### RF-4.2 — `genai/comparisons/flow-matching-vs-diffusion.md`

**Content requirements:**
- Side-by-side comparison table: training objective, forward process, sampling, number of steps, architecture flexibility, scalability, guidance, practical results
- When to use each: diffusion for backward compatibility and established tooling; flow matching for new projects, video, few-step generation
- Honest assessment: flow matching is now the default for new frontier models, but diffusion-trained models (DALL-E 3, Midjourney) remain production-competitive

**Sources:**
- [From U-Nets to DiTs: The Architectural Evolution of Text-to-Image Diffusion Models (ICLR Blogposts 2026)](https://iclr-blogposts.github.io/2026/blog/2026/diffusion-architecture-evolution/)
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/pdf/2403.03206)
- [Text-to-Image Rectified Flow (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/file/2460396f2d0d421885997dd1612ac56b-Paper-Conference.pdf)
- [Flow Matching Meets Biology and Life Science (Nature)](https://www.nature.com/articles/s44387-025-00066-y)
- [ConceptAttention: Diffusion Transformers Learn Highly Interpretable Features](https://arxiv.org/pdf/2502.04320)

**Dependencies:** RF-0. RF-4.0 (prerequisite) should land before or alongside RF-4.1.

---

## Phase RF-5 — Byte-Level / Tokenizer-Free Models (1 page)

> **Goal:** Cover the emerging paradigm of models that operate on raw bytes instead of BPE/SentencePiece tokens. Not yet production-default but no longer fringe — the active research frontier asks "should the model see tokens at all?"

**Prerequisites the reader needs:** `genai/llm-internals/tokenization-deep-dive.md` (exists — covers BPE, SentencePiece, tiktoken). The reader must understand why tokenization exists and its limitations before learning how byte-level models attempt to remove it.

### RF-5.1 — `genai/llm-internals/byte-level-models.md`

**Content requirements:**

- **The case against tokenization:**
  - Language bias: BPE tokenizers trained on English produce longer sequences for non-Latin scripts, making low-resource languages expensive and underrepresented
  - Fragility: typos, casing changes, whitespace variations produce different token sequences → inconsistent model behavior
  - Code and structured data: tokenizers struggle with code syntax, mathematical notation, structured formats
  - Fixed vocabulary: can't handle novel words, domain jargon, or evolving language without retraining the tokenizer

- **Byte Latent Transformer (BLT) — Meta (2024–2025):**
  - Architecture: bytes → entropy-based dynamic patching (variable-length patches where boundaries are determined by information density) → patch encoder → transformer → patch decoder → bytes
  - Key insight: allocate more compute to informationally dense regions (beginning of words, rare tokens) and less to predictable regions
  - Results: 8B-parameter BLT matches Llama-3 8B on standard benchmarks while handling typos, code, and low-resource languages more gracefully
  - Trade-off: longer sequences (bytes > tokens) but patches compress them dynamically

- **EvaByte (Zheng et al., 2025):**
  - Multibyte prediction + linear attention for scalability
  - Improved decoding speed compared to naive byte-level processing
  - Demonstrates that tokenizer-free models can scale more efficiently than subword LLMs

- **Other approaches:**
  - T-FREE (Deiseroth et al., 2024): sparse hashed character-trigrams instead of learned embeddings; vocabulary-free generative LLM
  - MRT5 (ICLR 2025): dynamic token merging for efficient byte-level language models; adaptively merges byte representations during processing

- **Practical implications:**
  - Multilingual: naturally handles all scripts without vocabulary expansion
  - Robustness: insensitive to typos, casing, formatting variations
  - Cross-tokenizer distillation: byte-level interface enables distilling from models with different tokenizers (arXiv 2604.07466)
  - Exact byte-level probabilities: computing per-byte log-probabilities from token-level models (ICLR 2025)

- **Why byte-level isn't default yet:**
  - Sequence length: bytes are 3–5× longer than token sequences, even with patching
  - Training cost: longer sequences mean more FLOPs per training example
  - Inference speed: generating one byte at a time is slow without multibyte prediction
  - Ecosystem: existing tooling, benchmarks, and infrastructure are token-centric

- **Code:** Implement a simple byte-level language model with entropy-based dynamic patching: build the patcher, encode variable-length byte patches into fixed-size embeddings, demonstrate that patch boundaries correlate with token boundaries but adapt to input difficulty

- **Interview Angle:** "What's wrong with BPE tokenization?", "Explain the Byte Latent Transformer architecture", "Your model performs poorly on Japanese text — could byte-level help?", "What's the main engineering challenge for byte-level models?", "How does dynamic patching relate to tokenization?", "Compare BPE, SentencePiece, and byte-level approaches for a multilingual application"

**Sources:**
- [What is Tokenization in LLMs? BPE, SentencePiece, tiktoken in 2026](https://futureagi.com/blog/what-is-tokenization-llms-2026/)
- [Cross-Tokenizer LLM Distillation through a Byte-Level Interface](https://arxiv.org/pdf/2604.07466)
- [Exact Byte-Level Probabilities (ICLR 2025)](https://openreview.net/pdf?id=zGej22CBnS)
- [MRT5: Dynamic Token Merging for Efficient Byte-Level Language Models (ICLR 2025)](https://openreview.net/pdf?id=VYWBMq1L7H)
- [LLM Research Papers: The 2026 List](https://magazine.sebastianraschka.com/p/llm-research-papers-2026-part1)

**Dependencies:** RF-0.

---

## Phase RF-6 — Continual Learning & Catastrophic Forgetting (2 pages + 1 prerequisite)

> **Goal:** Cover continual learning — the ability to learn new tasks/data without forgetting old ones. Critical for production LLMs (fine-tuning without destroying base capabilities) and long-running AI agents.

**Prerequisites the reader needs:** `deep-learning/training-practices/transfer-learning.md` (exists — covers the mechanics). This phase adds a prerequisite deepening the theory.

### RF-6.0 — `deep-learning/training-practices/transfer-learning-theory.md` (PREREQUISITE)

**Content requirements:**
- **When and why transfer works:** task similarity, feature reuse hierarchy (lower layers = general features, upper layers = task-specific)
- **Negative transfer:** when pre-training hurts; domain gap, distribution mismatch
- **Domain adaptation:** covariate shift, label shift; domain-adversarial training (DANN) at interview depth
- **Foundation model adaptation:** pre-train → prompt/fine-tune continuum; when each strategy wins (link `lora-peft.md`, `full-fine-tuning.md`)
- **Code:** Implement feature extraction vs fine-tuning on a small image classification transfer task, compare convergence and final accuracy
- **Interview Angle:** "When does transfer learning fail?", "Explain negative transfer with an example", "How do you decide which layers to freeze vs fine-tune?"

### RF-6.1 — `deep-learning/training-practices/continual-learning.md`

**Content requirements:**

- **The catastrophic forgetting problem:**
  - When a neural network learns task B, it overwrites the weights needed for task A
  - Concrete example: fine-tune an LLM on medical QA → it forgets how to code
  - Why this matters in production: model updates, domain adaptation, personalization, multi-task deployment

- **Continual learning strategies:**
  - **Regularization-based:** constrain weight changes to preserve important parameters
    - EWC (Elastic Weight Consolidation): penalize changes to weights that matter for previous tasks (Fisher information)
    - SI (Synaptic Intelligence): online approximation of parameter importance
    - L2 regularization and KL-anchoring: simple but effective baselines for LLM fine-tuning
    - Hierarchical layer-wise regularization (arXiv 2501.13669): different regularization strength per layer
  - **Replay-based:** maintain a buffer of old examples and interleave them during new task training
    - Experience replay: store and replay old data
    - Generative replay: use a generative model to produce pseudo-examples of old tasks
    - FOREVER (arXiv 2601.03938): forgetting curve-inspired memory replay
    - Data replay in LLM post-training: mixing old capability data during fine-tuning
  - **Architecture-based:** allocate different parameters to different tasks
    - Progressive neural networks: add new columns for new tasks, freeze old ones
    - PackNet: iterative pruning + retraining → pack multiple tasks into one network
    - Parameter-efficient methods as continual learning: separate LoRA adapters per task (link `lora-peft.md`)
  - **Prompt-based continual learning:** learn task-specific prompts without changing model weights (link `prompting-techniques.md`)

- **Continual learning for LLMs specifically:**
  - Continual pre-training: extending an LLM's knowledge with new data without forgetting
  - The Langchain pragmatic framework: use context-window + external memory for user-specific adaptation; reserve weight updates for genuine capability changes
  - Spurious forgetting (arXiv 2501.13453): apparent forgetting that is actually evaluation artifact
  - Self-distillation for continual learning

- **Continual learning for AI agents:**
  - MemoryAgentBench (ICLR 2026): benchmark evaluating retrieval, test-time learning, long-range understanding, and selective forgetting
  - Mem0 and Letta: memory layers enabling continual learning without weight updates
  - letta-ai/learning-sdk (Feb 2026): SDK for adding continual learning to any LLM agent

- **Evaluation:**
  - Metrics: average accuracy, backward transfer (forgetting), forward transfer
  - Permuted vs. domain-incremental vs. class-incremental vs. task-incremental settings
  - The stability-plasticity trade-off: too stable = can't learn new things; too plastic = forgets everything

- **Code:** Implement EWC on a toy multi-task setting (two sequential classification tasks): compute Fisher information matrix, apply EWC penalty during second task training, compare with naive fine-tuning showing catastrophic forgetting

- **Interview Angle:** "You fine-tuned your LLM on customer support data and now it can't do math — what happened and how do you fix it?", "Compare three approaches to preventing catastrophic forgetting", "Design a system where an LLM learns from user interactions without degrading general performance", "What's the stability-plasticity trade-off?", "How does LoRA help with continual learning?", "Your production model needs monthly updates with new data — design the update pipeline"

### RF-6.2 — `deep-learning/comparisons/continual-vs-transfer-learning.md`

**Content requirements:**
- Comparison table: goal, data availability, when weights change, forgetting risk, evaluation
- When to use each: transfer learning for one-time adaptation; continual learning for ongoing updates
- The LLM convergence: pre-train (transfer) → fine-tune (both) → production updates (continual)

**Sources:**
- [Continual Learning and Catastrophic Forgetting Prevention in AI Agents](https://zylos.ai/research/2026-04-09-continual-learning-catastrophic-forgetting-ai-agents/)
- [Continual Learning of Large Language Models: A Comprehensive Survey (CSUR 2025)](https://github.com/Wang-ML-Lab/llm-continual-learning-survey)
- [FOREVER: Forgetting Curve-Inspired Memory Replay](https://arxiv.org/pdf/2601.03938)
- [Spurious Forgetting in Continual Learning of Language Models](https://arxiv.org/pdf/2501.13453)
- [How to Alleviate Catastrophic Forgetting: Hierarchical Regularization](https://arxiv.org/pdf/2501.13669)
- [LLM Evolution as an Industry-Scale Ecosystem](https://arxiv.org/pdf/2606.24901)

**Dependencies:** RF-0. RF-6.0 (prerequisite) should land before or alongside RF-6.1.

---

## Phase RF-7 — Neuro-Symbolic AI (1 page)

> **Goal:** Cover the emerging hybrid of neural networks and symbolic reasoning. Growing in relevance for compliance, formal verification, explainable AI, and agentic systems that need logical guarantees.

**Prerequisites the reader needs:** `ml-fundamentals/model-explainability.md` (exists), `genai/agentic-systems/agent-architectures.md` (exists). The reader should understand why pure neural approaches sometimes lack formal guarantees.

### RF-7.1 — `deep-learning/architectures/neuro-symbolic-ai.md`

**Content requirements:**

- **What neuro-symbolic AI is:**
  - Combines neural networks (pattern recognition, language understanding, perception) with symbolic AI (logical reasoning, knowledge representation, constraint satisfaction)
  - Why: neural networks are fluent but can't guarantee logical consistency; symbolic systems are precise but brittle — the combination gets both

- **Architecture patterns:**
  - **Neural → Symbolic:** neural network extracts information → symbolic reasoner processes it (e.g., LLM extracts entities → knowledge graph + rules engine reasons over them)
  - **Symbolic → Neural:** symbolic knowledge (rules, ontologies, constraints) injected into neural network training or inference (e.g., constraint-guided generation)
  - **Hybrid interleaved:** neural and symbolic components alternate during inference; LLM generates → logic checker validates → LLM revises
  - **Differentiable logic:** making symbolic operations differentiable for end-to-end training (DeepProbLog, Logic Tensor Networks)

- **Applications with interview relevance:**
  - **Compliance and governance:** LLM generates response → symbolic rule engine checks against regulatory constraints → guaranteed compliant output
  - **Formal verification:** ProofNet++ for proof verification with self-correction (arXiv 2505.24230)
  - **Agentic systems:** LLM plans actions → symbolic validator ensures safety constraints before execution (link `agent-safety-guardrails.md`)
  - **Scientific reasoning:** combining neural perception with symbolic physics simulators
  - **Code generation:** LLM generates code → formal verifier checks correctness (link `coding-agents.md`)

- **LLMs as the neural component:**
  - LLMs can act as "soft" reasoners but lack formal guarantees → pairing with symbolic verification
  - Tool use as neuro-symbolic: LLM decides what to compute, calculator/code interpreter provides exact results
  - Structured output as neuro-symbolic: LLM generates JSON/SQL constrained by schemas (link `structured-output.md`)

- **Limitations and open questions:**
  - Symbol grounding problem: how to map neural representations to symbolic concepts reliably
  - Scalability: symbolic reasoning is often NP-hard; combining with neural inference adds complexity
  - The "bitter lesson" counterargument: scaling pure neural approaches might eventually subsume symbolic methods

- **Code:** Implement a simple neuro-symbolic QA system: an LLM extracts predicates from a question, a symbolic reasoner (rule engine in Python) derives the answer from a knowledge base, compare with pure LLM answering

- **Interview Angle:** "When would you add symbolic reasoning to an LLM system?", "Your AI agent needs to guarantee it never violates a regulatory constraint — how?", "Compare pure neural and neuro-symbolic approaches for formal verification", "What's the symbol grounding problem?", "Is neuro-symbolic AI the future or will pure scaling win?", "Design a compliance checking system that combines LLMs with rule engines"

**Sources:**
- [Neuro-Symbolic AI for Agent Reasoning](https://zylos.ai/research/2026-03-21-neuro-symbolic-ai-agent-reasoning/)
- [Comprehensive Review of Neuro-symbolic AI (Springer 2025)](https://link.springer.com/article/10.1007/s13369-025-10887-3)
- [Bridging the Gap: Representation Spaces in Neuro-Symbolic AI](https://arxiv.org/pdf/2411.04393)
- [Call for Papers: Explainable Neurosymbolic AI (X-NeSy)](https://neurosymbolic-ai-journal.com/content/call-papers-special-issue-explainable-neurosymbolic-ai-x-nesy)

**Dependencies:** RF-0.

---

## Phase RF-8 — AI for Science (4 pages + 1 prerequisite)

> **Goal:** Cover the application of deep learning to scientific discovery — the most impactful non-language application of AI. AlphaFold won the Nobel Prize in 2024; GNoME discovered 2.2M new materials. These are now standard interview topics at DeepMind, Isomorphic Labs, and biotech AI companies.

**Prerequisites the reader needs:** `deep-learning/architectures/graph-neural-networks.md` (exists per cross-plan-gaps), `deep-learning/architectures/transformers.md` (exists). This phase creates one prerequisite bridging ML to scientific domains.

### RF-8.0 — `deep-learning/ai-for-science/scientific-ml-foundations.md` (PREREQUISITE)

**Content requirements:**
- **What makes scientific ML different from standard ML:**
  - Physics-informed constraints: models must respect conservation laws, symmetries, boundary conditions
  - Equivariance: predictions must transform correctly under rotations/translations (SE(3) equivariance for 3D molecular data)
  - Data characteristics: small datasets, expensive labels (wet lab experiments), high-dimensional structured inputs (graphs, point clouds, sequences)
  - Evaluation: domain-specific metrics (RMSD for structures, binding affinity for drugs, formation energy for materials)

- **Key architectural building blocks:**
  - Graph Neural Networks for molecular data: atoms as nodes, bonds as edges (link `graph-neural-networks.md`)
  - SE(3)-equivariant networks: ensuring rotational and translational symmetry
  - Evoformer (AlphaFold's block): pair representation + MSA representation with triangular updates
  - Geometric deep learning: operating on manifolds, meshes, and point clouds

- **Learning paradigms for science:**
  - Supervised: predict property from structure (standard ML)
  - Self-supervised: masked pre-training on molecular structures (protein language models like ESM)
  - Generative: generate novel structures with desired properties (inverse design)
  - Simulation: learn surrogate models for expensive physical simulations

- **Code:** Implement a simple message-passing GNN for molecular property prediction on a toy dataset

- **Interview Angle:** "What's SE(3) equivariance and why does it matter for molecular models?", "How is a protein different from a sentence as input to a neural network?", "Why can't you just use a standard transformer for molecular data?"

### RF-8.1 — `deep-learning/ai-for-science/protein-structure-prediction.md`

**Content requirements:**

- **The protein folding problem:**
  - Proteins are chains of amino acids that fold into 3D structures; structure determines function
  - The 50-year problem: predicting 3D structure from amino acid sequence; why it's hard (exponential conformational space)
  - Levinthal's paradox: a protein can't explore all possible folds — it must follow a funnel

- **AlphaFold evolution:**
  - AlphaFold1 (2018): distance prediction + fragment assembly
  - AlphaFold2 (2020): end-to-end structure prediction; Evoformer architecture; pair + MSA representations with triangular updates; iterative structure module with SE(3)-equivariant transformations; Nobel Prize in Chemistry 2024
  - AlphaFold3 (2024): extends to protein-protein, protein-ligand, protein-nucleic acid complexes; uses a diffusion module for structure generation; joint modeling of all biomolecular interactions
  - AlphaFold Server: 200M+ predicted structures publicly available

- **Protein language models:**
  - ESM (Evolutionary Scale Modeling): pre-trained on protein sequences via masked language modeling
  - ESMFold: structure prediction from single sequence (no MSA needed), faster but less accurate than AlphaFold
  - ESM3 (2025): multimodal protein model (sequence + structure + function)

- **De novo protein design:**
  - Inverse problem: given a desired function, design a protein that folds to the right structure
  - RFdiffusion: diffusion model for protein backbone generation
  - ProteinMPNN: sequence design given a backbone structure
  - GENzyme (arXiv 2411.16694): reaction-conditioned enzyme design
  - The generative pipeline: specify function → generate backbone → design sequence → predict structure → validate

- **Impact on drug discovery:**
  - Structure-based drug design: use predicted structures for virtual screening and binding site identification
  - Case study: CDK20 inhibitor discovered in 30 days using AlphaFold + generative chemistry
  - Acceleration: 70% reduction in drug discovery timelines

- **Code:** Visualize a protein structure prediction pipeline conceptually: sequence → MSA retrieval → pair representation → structure prediction → confidence scoring (pLDDT). Implement a simplified message-passing step inspired by the Evoformer.

- **Interview Angle:** "Walk me through how AlphaFold2 predicts protein structure", "What changed between AlphaFold2 and AlphaFold3?", "Compare AlphaFold and ESMFold — when would you use each?", "How is AI changing drug discovery?", "What's the inverse protein folding problem?", "Design a pipeline for de novo enzyme design"

### RF-8.2 — `deep-learning/ai-for-science/molecular-generation-drug-discovery.md`

**Content requirements:**
- **Molecular representation:** SMILES strings, molecular graphs, 3D point clouds, fingerprints; trade-offs for each
- **Generative models for molecules:** VAE, GAN, flow-based, diffusion-based generation; how to enforce chemical validity (valence constraints, ring stability)
- **Property prediction:** QSAR/QSPR models; GNN-based property prediction; multi-task learning across properties
- **Virtual screening:** docking simulations, binding affinity prediction, lead optimization
- **AI-driven drug discovery pipeline:** target identification → hit finding → lead optimization → ADMET prediction → clinical trial design
- **Code:** Implement a simple molecular graph VAE that generates valid SMILES strings from a latent space
- **Interview Angle:** "Design an ML pipeline for drug candidate screening", "How do you ensure generated molecules are chemically valid?", "Compare graph-based and string-based molecular representations"

### RF-8.3 — `deep-learning/ai-for-science/materials-discovery.md`

**Content requirements:**
- **GNoME (Google DeepMind, 2023):** discovered 2.2M new crystal structures; 52K novel lithium-ion conductors; 736 synthesized and validated by external labs
- **Crystal structure prediction:** how it differs from protein folding (periodic boundary conditions, unit cells, space group symmetry)
- **Materials property prediction:** formation energy, band gap, mechanical properties; GNN-based surrogate models
- **Generative design for materials:** inverse design of materials with target properties; composition vs structure generation
- **The materials discovery pipeline:** computational screening → ML prediction → prioritization → experimental synthesis → validation
- **Interview Angle:** "How is materials discovery different from drug discovery for ML?", "What symmetries matter in crystal structure prediction?", "Design a pipeline to discover new battery materials"

**Sources:**
- [AI Protein Folding: From Discovery to Drug Design](https://health.sciencearray.com/ai-protein-folding-revolution-drug-discovery)
- [AlphaFold3: An Overview of Applications and Performance Insights](https://pmc.ncbi.nlm.nih.gov/articles/PMC12027460/)
- [Protein Structure Prediction Powered by AI (Frontiers 2026)](https://www.frontiersin.org/journals/molecular-biosciences/articles/10.3389/fmolb.2026.1767821/full)
- [GENzyme: Reaction-conditioned De Novo Enzyme Design](https://arxiv.org/pdf/2411.16694)
- [AlphaFold Accelerates AI-Powered Drug Discovery](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9906638/)
- [When Artificial Intelligence Meets Protein Research](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12413608/)

**Dependencies:** RF-0. RF-8.0 (prerequisite) should land before RF-8.1–RF-8.3.

---

## Phase RF-9 — Advanced Reward Modeling (2 pages)

> **Goal:** Deep-dive into reward modeling — the critical component that determines reasoning quality in RLVR/RLHF. Process Reward Models (PRMs) vs Outcome Reward Models (ORMs) is now a standard interview question at frontier labs.

**Prerequisites the reader needs:** `genai/reasoning/reasoning-rl.md` (exists — covers GRPO/RLVR), `nlp/fine-tuning/rlhf-dpo.md` (exists — covers RLHF/DPO mechanics). The reader needs these foundations before understanding the reward modeling research frontier.

### RF-9.1 — `genai/reasoning/reward-modeling-deep-dive.md`

**Content requirements:**

- **Reward models as the bottleneck:**
  - The quality of RL training is bounded by the quality of the reward signal
  - Goodhart's Law: "when a measure becomes a target, it ceases to be a good measure" → the model optimizes the reward model, not the true objective
  - Why reward modeling is harder than it seems: human preferences are noisy, context-dependent, and multidimensional

- **Outcome Reward Models (ORMs):**
  - Score the final answer only (correct/incorrect, preferred/rejected)
  - Training: Bradley-Terry model on pairwise preferences; binary cross-entropy on correctness labels
  - Advantages: simple, cheap labels, works for well-defined tasks
  - Limitations: sparse signal (no feedback on reasoning quality), can't distinguish lucky guesses from sound reasoning

- **Process Reward Models (PRMs):**
  - Score each reasoning step independently
  - Training: PRM800K dataset (OpenAI) with per-step human labels; step-level annotation is 10–100× more expensive than outcome annotation
  - Results: step-level verification consistently outperforms outcome-based supervision (PRM800K paper)
  - Why PRMs are better for reasoning: credit assignment (which step went wrong?), denser signal, better generalization

- **Automated PRM training (reducing human annotation cost):**
  - CodePRM: automated tree search for code reasoning step-level supervision without human involvement
  - Monte Carlo tree search (MCTS): roll out from each step to estimate step-level correctness
  - Math-shepherd: using solution trees for process supervision
  - Search-in-Context: uses MCTS to automatically construct intermediate reasoning steps

- **Generative PRMs (ThinkPRM):**
  - Instead of discriminative scoring, the PRM generates a chain-of-thought critique of each step
  - Requires orders of magnitude fewer process labels than discriminative PRMs
  - Leverages the language model's own reasoning to verify reasoning (meta-verification)

- **Verifiable Process Reward Models (ACL 2026 Findings):**
  - Extends PRMs to structured reasoning domains where intermediate steps can be formally verified
  - Bridge between learned reward models and symbolic verification

- **The reward model lifecycle in production:**
  - Training data: human annotation → synthetic augmentation → active learning for hard cases
  - Calibration: ensuring reward scores are well-calibrated, not just ordinal
  - Overoptimization detection: KL divergence monitoring, reward score distribution shift
  - Refresh cycles: reward models go stale as the policy improves; iterative retraining

- **Code:** Implement an ORM and a PRM for a simple math reasoning task: the ORM scores only the final answer; the PRM scores each step; demonstrate that PRM provides better training signal by showing which step introduced the error

- **Interview Angle:** "ORM vs PRM — when would you use each?", "How do you train a process reward model without human step-level labels?", "What's Goodhart's Law and how does it manifest in RLHF?", "Explain ThinkPRM — how can a generative model act as a reward model?", "How do you detect reward model overoptimization?", "Your reasoning model learns to write long solutions that score high but aren't actually better — diagnose"

### RF-9.2 — `genai/reasoning/process-reward-models.md`

**Content requirements:**
- Deep technical treatment of PRM architectures, training, and deployment
- PRM inference: best-of-N reranking with PRM scores, beam search with step-level PRM guidance, MCTS with PRM as value function
- Step-level verifier-guided hybrid test-time scaling (arXiv 2507.15512)
- Linking process to outcome: conditional reward modeling (arXiv 2509.26578)
- Code: Implement PRM-guided beam search for math problem solving, comparing outcome-only vs process-guided selection
- Interview Angle: "Design a test-time scaling strategy using PRMs", "How do you combine PRMs with tree search?", "What's the relationship between PRMs and test-time compute?"

**Sources:**
- [A Survey of Process Reward Models](https://arxiv.org/html/2510.08049v3)
- [Verifiable Process Reward Models for Structured Reasoning (ACL 2026)](https://aclanthology.org/2026.findings-acl.1611.pdf)
- [Process Reward Models That Think (OpenReview)](https://openreview.net/forum?id=V727xqBYIW)
- [Step-level Verifier-guided Hybrid Test-Time Scaling](https://arxiv.org/pdf/2507.15512)
- [Linking Process to Outcome: Conditional Reward Modeling](https://arxiv.org/pdf/2509.26578)
- [Recycling Failures: Fine-Grained Off-Policy Guidance for RLVR](https://arxiv.org/pdf/2602.24110)

**Dependencies:** RF-0.

---

## Phase RF-10 — AI Inference Hardware Landscape (2 pages)

> **Goal:** Cover the hardware landscape for AI inference — GPUs, TPUs, LPUs, and custom ASICs. NVIDIA's $20B Groq acquisition signals that inference hardware is now a first-class interview topic for any ML infrastructure role.

**Prerequisites the reader needs:** `ml-system-design/infrastructure/gpu-infrastructure.md` (exists — covers GPU architecture for training), `genai/inference-optimization/serving-frameworks.md` (exists). The reader needs to understand GPU basics before differentiating inference-specific hardware.

### RF-10.1 — `genai/inference-optimization/inference-hardware-landscape.md`

**Content requirements:**

- **Why inference hardware matters differently than training hardware:**
  - Training is compute-bound (FLOPS matter most); inference is memory-bandwidth-bound (moving data from HBM to compute units is the bottleneck)
  - For LLM inference specifically: the decode phase generates one token at a time, making memory bandwidth the critical resource
  - Metric that matters: tokens/second/dollar, not FLOPS/dollar

- **GPU landscape for inference:**
  - NVIDIA: H100 (80GB HBM3, 3.35 TB/s) → H200 (141GB HBM3e, 4.8 TB/s) → B200 (192GB HBM3e, 8 TB/s); TensorRT-LLM optimizations
  - AMD: MI300X (192GB HBM3, 5.3 TB/s); competitive on memory capacity; ROCm ecosystem maturity
  - NVIDIA commanded ~92% of discrete GPU market as of H1 2025
  - Key specs to compare: HBM capacity, memory bandwidth, interconnect (NVLink, InfiniBand), FP8/INT8 throughput

- **Custom inference accelerators:**
  - **Groq LPU:** deterministic dataflow architecture; no caches, no out-of-order execution; compiler pre-schedules every operation; >460 tok/s on Llama 4 Scout vs 100–150 tok/s on H100; NVIDIA acquired Groq for ~$20B (Dec 2025)
  - **Google TPU:** v5e (cost-optimized inference), v6 (training + inference); ICI interconnect for large-scale serving; tightly integrated with Google Cloud
  - **AWS Inferentia/Trainium:** Inferentia2 for inference, Trainium2 for training; custom Neuron SDK; competitive pricing for specific workloads
  - **Intel Gaudi 3:** transformer-optimized; competitive on price/performance for mid-range inference
  - **Cerebras WSE:** wafer-scale chip; unique for ultra-fast inference on models that fit on chip; OpenAI's $10B+ partnership

- **Emerging architectures:**
  - In-memory compute: processing near memory to reduce data movement (the fundamental bottleneck)
  - Photonic computing: using light for matrix multiplication; potential for extreme energy efficiency
  - Analog compute: approximate computation for inference; trading precision for speed

- **Decision framework for hardware selection:**
  - Factors: model size, batch size, latency requirement, throughput requirement, cost budget, power constraints
  - Decision table: small model (< 7B) → CPU or mobile NPU; medium (7–70B) → single GPU or accelerator; large (70B+) → multi-GPU or specialized hardware
  - Cloud vs on-prem: cost crossover analysis, data sovereignty requirements, burst capacity needs

- **Mermaid:** Hardware landscape map showing GPUs, TPUs, LPUs, specialized ASICs with key differentiators

- **Interview Angle:** "Why is memory bandwidth more important than FLOPS for LLM inference?", "Compare GPU, TPU, and LPU for serving a 70B model at low latency", "Your inference cost is $500K/month — design a hardware strategy to cut it in half", "Why did NVIDIA acquire Groq?", "When would you choose Inferentia over an NVIDIA GPU?"

### RF-10.2 — `genai/inference-optimization/hardware-aware-optimization.md`

**Content requirements:**
- **Matching software optimizations to hardware:** which optimizations matter on which hardware (FP8 quantization on H100 vs INT8 on CPU)
- **Operator fusion:** combining multiple operations into a single kernel to reduce memory transfers; hardware-specific fusion strategies
- **Memory planning:** optimal tensor placement across HBM, SRAM, and CPU memory; offloading strategies
- **Batch size optimization:** finding the optimal batch size for a given hardware configuration (compute-bound vs memory-bound crossover)
- **Profiling and bottleneck identification:** how to profile inference workloads, identify whether you're compute-bound, memory-bound, or communication-bound
- **Code:** Implement a simple inference profiler that measures time spent in compute vs memory transfer for a transformer layer, identify the bottleneck, and demonstrate the effect of batch size
- **Interview Angle:** "Your model runs at 50 tok/s on H100 — walk me through profiling and optimization", "Design a hardware-aware serving strategy for a multi-region deployment", "Explain why the same model runs 3× faster on one GPU vs another despite similar FLOPS"

**Sources:**
- [LLM Inference Hardware: An Enterprise Guide](https://intuitionlabs.ai/articles/llm-inference-hardware-enterprise-guide)
- [AI Accelerators for Large Language Model Inference](https://arxiv.org/pdf/2506.00008)
- [Fast AI Inference Hardware in 2026](https://pinggy.io/blog/fastest_ai_inference_hardware/)
- [Groq's Deterministic Architecture](https://medium.com/the-low-end-disruptor/groqs-deterministic-architecture-is-rewriting-the-physics-of-ai-inference-bb132675dce4)
- [Comparing AI Hardware Architectures: SambaNova, Groq, Cerebras vs NVIDIA](https://medium.com/@laowang_journey/comparing-ai-hardware-architectures-sambanova-groq-cerebras-vs-nvidia-gpus-broadcom-asics-2327631c468e)
- [AI Inference Cost Economics 2026](https://www.spheron.network/blog/ai-inference-cost-economics-2026/)

**Dependencies:** RF-0.

---

## Phase RF-11 — Advanced KV Cache & Attention Optimization (2 pages)

> **Goal:** Deep-dive into KV cache optimization — the single highest-leverage technique for LLM serving cost reduction. Prefix caching alone offers 85–95% cost savings on repeated prompts.

**Prerequisites the reader needs:** `genai/llm-internals/kv-cache.md` (exists — covers the concept), `genai/inference-optimization/continuous-batching.md` (exists). This phase goes deeper into production-grade optimization.

### RF-11.1 — `genai/inference-optimization/kv-cache-optimization.md`

**Content requirements:**

- **KV cache as the serving bottleneck:**
  - Memory formula: KV cache size = 2 × num_layers × num_heads × head_dim × seq_len × batch_size × precision_bytes
  - Worked example: Llama-3-70B at 8K context in FP16 → X GB per request (compute exact number)
  - Traditional inference wastes 60–80% of allocated KV cache memory through fragmentation

- **PagedAttention (vLLM):**
  - Core insight: apply OS-style virtual memory management to KV cache; allocate in small blocks (pages) rather than contiguous chunks
  - How it works: page table maps logical KV positions to physical memory blocks; non-contiguous allocation eliminates fragmentation
  - Results: reduces waste to under 4%, enabling 2–4× throughput improvement
  - Now shipping as default in every production inference stack (vLLM, SGLang, TensorRT-LLM)

- **KV cache compression techniques:**
  - **MQA/GQA/MLA:** architectural changes that reduce KV cache at the model level (link `attention-variants.md`)
  - **KV cache quantization:** INT8 and FP8 quantization of cached keys and values; 2× memory reduction with minimal quality loss
  - **KV cache eviction:** selectively dropping less important KV entries
    - PagedEviction (2025): block-wise eviction algorithm tailored for PagedAttention
    - RocketKV: combines coarse eviction (SnapKV) with dynamic sparse selection (Hybrid Sparse Attention)
    - Attention sink preservation: keeping initial tokens that accumulate disproportionate attention weight (arXiv 2604.10098)
  - **KV cache dimensionality compression:** FDC (Fast KV Dimensionality Compression) — projecting KV cache to lower dimensions (arXiv 2408.04107)

- **Multi-query optimization:**
  - Shared prefix across multiple requests → compute prefix KV once, share across all
  - Tree-structured KV cache: for branching conversations or multi-path generation
  - Cross-request KV sharing in batch inference

- **Code:** Implement a simplified PagedAttention allocator: manage KV cache as fixed-size blocks with a page table, demonstrate allocation/deallocation for variable-length sequences in a batch, show memory utilization improvement vs contiguous allocation

- **Interview Angle:** "Your model serves 10K requests/sec with 32K context — calculate KV cache memory and suggest optimizations", "Explain PagedAttention to a systems engineer", "When does KV cache quantization hurt quality?", "Compare MQA, GQA, and MLA — which reduces KV cache most?", "Design an eviction policy for a KV cache with a fixed memory budget"

### RF-11.2 — `genai/inference-optimization/prefix-caching.md`

**Content requirements:**

- **What prefix caching is and why it matters:**
  - If two requests share the same prefix (system prompt, few-shot examples, reference documents), compute the KV cache for that prefix once and reuse it
  - Cost savings: 85–95% on cache hits for long shared prefixes
  - Real example: 200K-token system prompt + docs + 5K user query → with prefix caching, only the 5K user content requires new computation

- **Implementation approaches:**
  - **Exact prefix matching:** hash-based lookup on exact prefix content; simple but brittle (any change invalidates cache)
  - **RadixAttention (SGLang):** radix tree data structure for prefix sharing; supports shared prefixes with branching; enables tree-structured KV cache for multi-turn conversations
  - **LMCache:** enterprise-grade KV cache layer supporting cross-request, cross-model, and cross-machine KV cache sharing
  - **Provider-level prefix caching:** Anthropic, OpenAI, Google all offer prefix caching as API features with automatic detection

- **Integration with other optimizations:**
  - Prefix caching + continuous batching: how to batch requests with different prefix lengths
  - Prefix caching + speculative decoding: cached prefix → speculative decode the user-specific portion
  - Prefix caching + disaggregated serving: prefill fleet computes prefix KV → transfers to decode fleet

- **Cache management:**
  - Eviction policies: LRU, frequency-based, cost-aware (keep expensive-to-recompute prefixes longer)
  - Cache warming: pre-computing KV cache for anticipated prefixes during off-peak hours
  - Cache invalidation: when system prompts change, when to recompute
  - Multi-tier caching: GPU HBM → CPU RAM → SSD → network storage

- **Agentic workloads and prefix caching:**
  - AI agents make many sequential LLM calls with growing context → prefix caching is critical
  - "Don't break the cache" (arXiv 2601.06007): evaluation of prompt caching for long-horizon agentic tasks

- **Code:** Implement a radix-tree-based prefix cache for a simple multi-turn chat serving system; demonstrate cache hit rate and latency improvement

- **Interview Angle:** "Your system serves 1M requests/day with a 100K-token system prompt — design the caching strategy", "Compare exact prefix matching and RadixAttention", "How does prefix caching interact with continuous batching?", "Design a cache warming strategy for a customer support AI", "Your cache hit rate dropped from 90% to 40% — what happened?"

**Sources:**
- [KV Cache Optimization for LLMs 2026: Engineering Guide](https://www.digitalapplied.com/blog/kv-cache-optimization-techniques-2026-engineering-guide)
- [KV Cache Optimization: Memory Efficiency for Production LLMs](https://introl.com/blog/kv-cache-optimization-memory-efficiency-production-llms-guide)
- [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://lmcache.ai/tech_report.pdf)
- [Don't Break the Cache: Prompt Caching for Long-Horizon Agentic Tasks](https://arxiv.org/pdf/2601.06007)
- [Fast KV Compaction via Attention Matching](https://arxiv.org/pdf/2602.16284)
- [KV Cache Optimization Strategies for Scalable LLM Inference](https://arxiv.org/html/2603.20397v1)
- [Attention Sink in Transformers: A Survey](https://arxiv.org/pdf/2604.10098)

**Dependencies:** RF-0.

---

## Phase RF-12 — Dynamic Evaluation & Benchmark Science (2 pages)

> **Goal:** Cover the meta-problem of LLM evaluation: how do you evaluate models fairly when benchmarks are contaminated, saturated, or gamed? "How do you evaluate fairly?" is increasingly the interview question that matters most.

**Prerequisites the reader needs:** `genai/evaluation/benchmarks.md` (exists — covers standard benchmarks), `genai/evaluation/llm-evaluation-frameworks.md` (exists). The reader needs to understand current benchmarks before learning why they're broken and what's replacing them.

### RF-12.1 — `genai/evaluation/benchmark-contamination.md`

**Content requirements:**

- **The contamination problem:**
  - LLMs are trained on massive web crawls that inevitably include benchmark data
  - Scale of the problem: MMLU is ~29% contaminated; models like Mistral drop 13 points on clean tests
  - Types: exact memorization (model reproduces verbatim answers), distributional contamination (model has seen similar examples), indirect contamination (model trained on analysis/discussion of benchmark questions)

- **Detection methods:**
  - **N-gram overlap:** check training data for exact n-gram matches with benchmark questions
  - **Canary string detection:** embed unique strings in benchmarks; check if model can reproduce them
  - **Membership inference:** statistical tests for whether specific examples were in training data
  - **Performance analysis:** suspiciously high accuracy on specific subsets; inconsistency between similar-difficulty questions
  - **Inference-time decontamination (2026):** techniques that remove contamination effects during inference (Xu et al., 2026), demonstrating 22.9% MMLU score inflation removal

- **Why it's fundamentally hard to solve:**
  - Web-scale training corpora are too large to fully audit
  - Contamination can be indirect (model trained on Stack Overflow answers about benchmark problems)
  - New benchmarks get contaminated quickly once published
  - Benchmark creators face a dilemma: keep benchmarks secret (unverifiable) or publish them (contamination risk)

- **Case study: SWE-bench contamination:**
  - OpenAI audits found that frontier models could reproduce verbatim gold patches for certain tasks
  - Led OpenAI to stop reporting SWE-bench Verified scores and recommend SWE-bench Pro instead
  - Lesson: even "practical" benchmarks with real-world tasks are vulnerable

- **Interview Angle:** "How do you detect benchmark contamination?", "Your model scores 90% on MMLU — how much of that is real?", "Design a benchmark that resists contamination", "What's the difference between memorization and genuine capability?", "Should benchmark datasets be public or private?"

### RF-12.2 — `genai/evaluation/dynamic-evaluation.md`

**Content requirements:**

- **The case for dynamic evaluation:**
  - Static benchmarks saturate (models reach near-perfect scores, making them non-discriminative)
  - Static benchmarks get contaminated (see RF-12.1)
  - Static benchmarks go stale (the capabilities that matter evolve faster than benchmarks)
  - Solution: benchmarks that change over time or are generated dynamically

- **Dynamic evaluation approaches:**
  - **Monthly refresh benchmarks:** LiveBench — challenging questions refreshed monthly; tied to LLM training timestamps to limit contamination
  - **Adversarial generation:** LLMs generate challenging test cases that current models fail on
  - **Self-evolving benchmarks:** Benchmark Self-Evolving (arXiv 2402.11443) — multi-agent framework where one agent generates increasingly difficult questions based on model performance
  - **LLM-as-Interviewer:** dynamic follow-up questions based on model responses (arXiv 2412.10424); adaptive difficulty
  - **Alignment-based dynamic evaluation (AdEval):** dynamically adjust evaluation based on model alignment properties (arXiv 2501.13983)

- **Repository-scale evaluation:**
  - SWE-bench: real GitHub issues requiring working patches validated by unit tests
  - SWE-bench Verified (500 human-validated issues) → SWE-bench Pro (contamination-resistant)
  - Terminal-Bench: evaluating coding agents on terminal-based tasks
  - Why repo-scale benchmarks resist contamination better: combinatorial space of real issues

- **Evaluation methodology best practices:**
  - Separate contamination checks from evaluation
  - Report confidence intervals, not point estimates
  - Ablation: held-out data from known training cutoff dates
  - Multi-benchmark: don't trust any single score
  - Private held-out sets: maintain unpublished evaluation data

- **The meta-question: "how do you evaluate evaluations?"**
  - Human agreement rates as upper bound
  - Evaluation of LLM-as-Judge: when it agrees/disagrees with humans and why
  - Metric reliability: do rankings change with random seeds?

- **Code:** Implement a simple dynamic evaluation pipeline: generate a question from a template with random parameters, evaluate model response, adapt difficulty based on results, track contamination risk score

- **Interview Angle:** "Your model scores 95% on MMLU — is it actually good?", "Design an evaluation pipeline for a production chatbot that resists gaming", "Compare static and dynamic benchmarks — trade-offs?", "How would you build a contamination-resistant coding benchmark?", "What's the fundamental limitation of LLM-as-Judge?", "Your evaluation shows model A beats model B, but users prefer model B — what went wrong?"

**Sources:**
- [LLM Benchmark Contamination: MMLU Data Leakage](https://blog.pebblous.ai/blog/llm-benchmark-contamination/en/)
- [Benchmark Self-Evolving: Multi-Agent Framework for Dynamic LLM Evaluation](https://arxiv.org/pdf/2402.11443)
- [LLM-as-an-Interviewer: Beyond Static Testing](https://arxiv.org/pdf/2412.10424)
- [Benchmarking LLMs Under Data Contamination: Static to Dynamic](https://arxiv.org/html/2502.17521v2)
- [AdEval: Alignment-based Dynamic Evaluation](https://arxiv.org/pdf/2501.13983)
- [LLM Evaluation in 2026 (Medium)](https://medium.com/@nairmilind3/llm-evaluation-in-2026-e631a78c67dc)
- [LLM Benchmark Methodology 2026](https://www.digitalapplied.com/blog/llm-benchmark-methodology-2026-contamination-leaderboard-guide)

**Dependencies:** RF-0.

---

## Phase RF-13 — System Design Cases, From-Scratch Coding, Company Guides & Integration

> **Goal:** Add system design case studies, from-scratch implementations, company guides, and a mock interview that exercise the research frontier topics. Also wire all cross-links and update study plans.

### RF-13.1 — System Design Case Studies (3 pages)

#### `ml-system-design/genai-case-studies/long-context-system.md`
System-design framing (use `system-design-template.md`): "Design a legal document analysis system that processes 500K-token contracts." Covers: attention strategy selection, KV cache management, prefix caching for repeated clauses, chunking vs long-context trade-off, cost estimation. Links: RF-3, RF-11, existing `serving-and-inference.md`.

#### `ml-system-design/genai-case-studies/multimodal-pipeline.md`
"Design a customer support system that handles text, images, audio, and video input." Covers: native multimodal vs modular pipeline decision, modality routing, unified vs specialized processing, real-time constraints for audio/video, evaluation across modalities. Links: RF-2, existing `voice-ai-assistant.md`.

#### `ml-system-design/genai-case-studies/scientific-ml-platform.md`
"Design a platform for AI-driven drug discovery at a biotech startup." Covers: molecular data pipeline, property prediction models, generative screening loop, wet lab validation integration, active learning for experimental prioritization. Links: RF-8, existing `ml-platform-design.md`.

### RF-13.2 — From-Scratch Coding (4 pages)

#### `coding/genai-from-scratch/flow-matching-sampler.md`
Implement rectified flow training + Euler sampling on 2-D toy data. Compare 5-step vs 50-step quality. Demonstrate the straight-path advantage vs DDPM. Links: RF-4, existing `diffusion-sampler.md`.

#### `coding/genai-from-scratch/byte-level-encoder.md`
Implement entropy-based dynamic patching: given a byte sequence, compute per-byte entropy, determine patch boundaries at high-entropy points, encode variable-length patches into fixed embeddings. Compare patch boundaries with BPE token boundaries. Links: RF-5, existing `bpe-tokenizer.md`.

#### `coding/genai-from-scratch/paged-attention.md`
Implement a simplified PagedAttention memory manager: page table, block allocation, KV cache fragmentation measurement, compare with contiguous allocation on a simulated serving workload. Links: RF-11, existing `kv-cache.md` from-scratch page.

#### `coding/genai-from-scratch/process-reward-model.md`
Implement a PRM that scores reasoning steps: given a math problem solution broken into steps, train a model to predict step-level correctness; compare with an ORM that only scores the final answer; demonstrate better error localization with PRM. Links: RF-9, existing `dpo-grpo-loss.md`.

### RF-13.3 — Company Guides (2 pages)

#### `company-guides/isomorphic-labs.md`
Isomorphic Labs (DeepMind spin-off focused on drug discovery): interview loop for ML/research roles; emphasis on protein modeling, molecular generation, scientific ML; AlphaFold expertise expected; connections to RF-8.

#### `company-guides/stability-ai.md`
Stability AI: interview loop for research/engineering roles; emphasis on diffusion/flow matching models, image/video generation, open-source model development; connections to RF-4, existing `diffusion-models.md`.

### RF-13.4 — Comparison Pages (2 pages, already counted in RF-4 and RF-6)

Already specified in RF-4.2 and RF-6.2.

### RF-13.5 — Mock Interview (1 page)

#### `interview-prep/mock-interviews/research-frontiers-deep-dive.md`

Format: 60-minute research frontiers deep-dive (Anthropic, DeepMind, OpenAI research roles). Two sessions:

**Session A (Architecture & Training Frontiers):**
1. "Compare transformers, SSMs, and TTT layers for processing 1M-token sequences" (7 min)
2. "Explain flow matching. How does it differ from DDPM? Why is it preferred now?" (5 min)
3. "Walk me through Process Reward Models vs Outcome Reward Models" (7 min)
4. "What's the case for byte-level models? What's holding them back?" (5 min)
5. "Your LLM needs to learn new knowledge monthly without forgetting — design the pipeline" (7 min)
6. "Explain AlphaFold's architecture at a level sufficient to propose improvements" (7 min)

**Session B (Serving & Evaluation Frontiers):**
1. "Design the inference stack for serving a 70B model at 100 tok/s per user with 128K context" (10 min)
2. "Your company's internal benchmark is contaminated — redesign the evaluation pipeline" (7 min)
3. "Compare PagedAttention, prefix caching, and KV cache quantization — when to apply each" (5 min)
4. "Native multimodal vs modular VLM — trade-offs and when to choose each" (5 min)
5. "GPU vs TPU vs LPU for inference — how do you decide?" (5 min)

### RF-13.6 — Cross-linking existing pages to new content

**Task:** Add "Connections" or "See also" links FROM existing pages TO new ones:
- `genai/llm-internals/attention-variants.md` → `attention-engineering.md`, `test-time-training.md`
- `genai/llm-internals/kv-cache.md` → `kv-cache-optimization.md`, `prefix-caching.md`
- `genai/llm-internals/context-windows.md` → `long-context-engineering.md`
- `genai/llm-internals/tokenization-deep-dive.md` → `byte-level-models.md`
- `genai/multimodal/diffusion-models.md` → `flow-matching.md`, comparison page
- `genai/multimodal/vision-language-models.md` → `native-multimodal-models.md`
- `genai/reasoning/reasoning-rl.md` → `reward-modeling-deep-dive.md`, `process-reward-models.md`
- `genai/evaluation/benchmarks.md` → `benchmark-contamination.md`, `dynamic-evaluation.md`
- `genai/inference-optimization/continuous-batching.md` → `kv-cache-optimization.md`
- `genai/inference-optimization/serving-frameworks.md` → `inference-hardware-landscape.md`
- `deep-learning/training-practices/transfer-learning.md` → `continual-learning.md`, `transfer-learning-theory.md`
- `ml-system-design/infrastructure/gpu-infrastructure.md` → `inference-hardware-landscape.md`
- `company-guides/deepmind.md` → `isomorphic-labs.md`, AI for science pages

### RF-13.7 — Study plan updates

**Task:** Update study plan pages:
- `study-plans/12-week-plan.md`: add research frontiers as advanced optional topics in weeks 10–12
- `study-plans/role-based-tracks.md`: add recommendations:
  - "Research Engineer" track: prioritize RF-1, RF-4, RF-8, RF-9 (TTT, flow matching, AI for science, reward modeling)
  - "ML Infrastructure" track: prioritize RF-10, RF-11, RF-3 (hardware, KV cache, long context)
  - "AI Engineer" track: prioritize RF-3, RF-11, RF-12 (long context, prefix caching, evaluation)
  - "Multimodal Specialist" track: prioritize RF-2, RF-4 (native multimodal, flow matching)

### RF-13.8 — Final QA sweep

- `mkdocs build --strict` — zero warnings
- `python scripts/lint_content.py` — zero findings
- Link check: no broken internal links
- Every new page has: frontmatter tags, TL;DR, at least one Mermaid diagram or table, Interview Angle section, quiz
- Spot-check 5 random new pages render correctly with `mkdocs serve`

**Dependencies:** RF-1 through RF-12 all complete.

---

## Summary Statistics

| Phase | Pages | Topic |
|---|---|---|
| RF-0 | 0 (placeholders + nav) | Scaffolding |
| RF-1 | 1 | Test-Time Training |
| RF-2 | 2 | Native Multimodal / Omni Models |
| RF-3 | 2 + 1 prerequisite | Long Context Engineering |
| RF-4 | 1 + 1 prerequisite + 1 comparison | Flow Matching & Rectified Flow |
| RF-5 | 1 | Byte-Level / Tokenizer-Free Models |
| RF-6 | 1 + 1 prerequisite + 1 comparison | Continual Learning |
| RF-7 | 1 | Neuro-Symbolic AI |
| RF-8 | 3 + 1 prerequisite | AI for Science |
| RF-9 | 2 | Advanced Reward Modeling |
| RF-10 | 2 | AI Inference Hardware |
| RF-11 | 2 | KV Cache & Attention Optimization |
| RF-12 | 2 | Dynamic Evaluation & Benchmark Science |
| RF-13 | 12 (cases + code + guides + mock + integration) | Integration |
| **Total** | **~36 new concept pages + 4 from-scratch + 3 system design + 2 company guides + 4 prerequisite + 3 comparison + 1 mock + integration = ~53 pages** | |

---

## Suggested Agent Assignment

| Agent | Phases | Est. pages |
|---|---|---|
| Agent A | RF-0 (must land first, alone) | placeholders + nav |
| Agent B | RF-1 + RF-5 (LLM internals: TTT + byte-level) | 2 |
| Agent C | RF-2 (native multimodal) | 2 |
| Agent D | RF-3 + RF-11 (attention + KV cache engineering) | 5 + 1 prerequisite |
| Agent E | RF-4 (flow matching) | 2 |
| Agent F | RF-6 (continual learning) | 2 + 1 prerequisite + 1 comparison |
| Agent G | RF-7 + RF-8 (neuro-symbolic + AI for science) | 4 + 1 prerequisite |
| Agent H | RF-9 (reward modeling) | 2 |
| Agent I | RF-10 (inference hardware) | 2 |
| Agent J | RF-12 (dynamic evaluation) | 2 |
| Agent K | RF-13 (system design + coding + guides + mock + integration) | 12 |

Each content agent must re-read the **Conventions** section, `_templates/STYLE.md`, `plans/writing-style-plan.md`, and one exemplar page from the section it's writing into before starting.

---

## Execution Notes for Coding Agents

1. **Parallelism:** After RF-0 lands, phases RF-1 through RF-12 are fully independent and can be assigned to separate agents.
2. **Prerequisite pages first:** Within phases that have prerequisites (RF-3, RF-6, RF-8), land the prerequisite page before or alongside the main content pages so readers can follow the learning path.
3. **Template compliance:** Every concept page MUST follow `_templates/concept-template.md` exactly. Read it before writing any content.
4. **Writing style compliance:** Every page MUST follow `_templates/STYLE.md` (the "Chip Huyen voice"). Read `plans/writing-style-plan.md` for the detailed rules before writing. Key points:
   - Progressive complexity: start simple, add layers
   - Concrete before abstract: real example first, then generalize
   - Trade-offs framed explicitly: name it, present both sides, recommend
   - Math: intuition → equation → plain-terms → worked numeric example
   - Opinions stated and justified; no unexplained hedging
5. **Code quality:** All Python code blocks must be runnable. Use only standard library + numpy + PyTorch (no external dependencies unless already in the project's requirements).
6. **Quiz format:** Follow the exact widget format from `docs/assets/javascripts/quiz.js`. See any existing page with a "Knowledge Check" section for reference.
7. **Mermaid diagrams:** Use `mermaid` code fences. Keep diagrams readable (max 15 nodes). Test that they render in MkDocs Material's Mermaid plugin.
8. **Interview Angle:** This is the most important section for users. Questions should be exact phrasings a real interviewer would use. Include 5–8 per page.
9. **Source attribution:** Every page MUST include a "Sources" section at the bottom linking to the key papers and resources cited in the content.
10. **Build verification:** After completing any phase, run `mkdocs build --strict` before marking the phase complete.
