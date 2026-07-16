---
title: "Autoregressive vs. Diffusion Language Models"
tags:
  - genai
  - comparisons
  - diffusion
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Autoregressive vs. Diffusion Language Models

## TL;DR

Autoregressive (AR) and diffusion language models (dLLMs) make different trade-offs on the same fundamental axis: sequential generation with perfect recall vs. parallel generation with bidirectional context. AR models generate one token at a time, support KV-cache for efficient decoding, dominate quality on open-ended generation, and have a mature production ecosystem. dLLMs generate by iteratively denoising a full block, achieve ~4× decode speedup on short generations, handle infilling natively, and eliminate the KV-cache memory wall — but they require fixed-length blocks, trail on quality-per-FLOP at frontier scale, and lack production infrastructure. For 2026: pick AR for open-ended generation, conversational AI, and long-form reasoning; pick dLLMs for batched infilling, short-form generation at scale, and bidirectional conditioning. The market is trending hybrid — several 2026 models use AR for the first pass and dLLM refinement for editing.

## Intuition

Imagine writing a novel vs. restoring a damaged manuscript.

**Autoregressive** is like writing a novel from start to finish. You write chapter 1, then chapter 2, then chapter 3. You can reference everything you've already written (the KV-cache stores your earlier chapters), but you can never go back and revise chapter 1 without starting over. The process is sequential but naturally handles any story length — you stop when the story is done.

**Diffusion** is like restoring a manuscript where every page has been partially erased. You start from the last page and work your way back, or start in the middle — the order doesn't matter because you can see both sides of each erased word. You restore all pages simultaneously, refining each pass. The result can be more coherent per page (bidirectional context helps), but you must decide the total page count before you start.

## Side-by-Side Comparison

<div class="comparison-table" data-rows='[
  {"Dimension":"Generation order","Autoregressive":"Left-to-right, sequential","Diffusion LLM":"Any order \u2014 refinement over full block"},
  {"Dimension":"Generation length","Autoregressive":"Variable \u2014 EOS token stops","Diffusion LLM":"Fixed \u2014 must decide N in advance"},
  {"Dimension":"Training objective","Autoregressive":"Next-token prediction (causal CE)","Diffusion LLM":"Masked denoising over all masking rates"},
  {"Dimension":"Prefill","Autoregressive":"One pass over prompt \u2014 O(N\u00b2)","Diffusion LLM":"Same"},
  {"Dimension":"Decode","Autoregressive":"Sequential: N steps, 1 token/step","Diffusion LLM":"Denoising: D steps, full block/step"},
  {"Dimension":"KV-cache","Autoregressive":"Yes \u2014 essential for throughput","Diffusion LLM":"No \u2014 block is never final until last step"},
  {"Dimension":"KV-cache memory at 128K","Autoregressive":"5\u201340 GB (model-dependent)","Diffusion LLM":"0 GB"},
  {"Dimension":"Decode latency (short gen)","Autoregressive":"N \u00d7 single-token latency","Diffusion LLM":"D \u00d7 full-block latency (D \u2264 64)"},
  {"Dimension":"Decode speedup at batch 1","Autoregressive":"1\u00d7 (baseline)","Diffusion LLM":"~4\u00d7 (fewer steps, better GPU utilization)"},
  {"Dimension":"Infilling","Autoregressive":"Requires causal masking tricks","Diffusion LLM":"Native \u2014 bidirectional context throughout"},
  {"Dimension":"Perplexity (matching at 1B)","Autoregressive":"Baseline","Diffusion LLM":"Matched (SEDD, 2023)"},
  {"Dimension":"Quality at frontier scale (7B+)","Autoregressive":"Leading","Diffusion LLM":"~3% behind on MMLU (DiffusionGemma)"},
  {"Dimension":"Ecosystem maturity","Autoregressive":"Mature: every inference engine, API, fine-tuning stack","Diffusion LLM":"Research: limited inference servers, no LoRA support"},
  {"Dimension":"Fine-tuning","Autoregressive":"Full, LoRA, QLoRA, RLHF all work","Diffusion LLM":"Research-stage; RLHF dLLM unproven"},
  {"Dimension":"Edit/refine after generation","Autoregressive":"Impossible \u2014 no revision","Diffusion LLM":"Natural \u2014 run more denoising steps on subset"}
]'></div>

### Generation Order Detail

AR models generate strictly left-to-right. The probability distribution at position $i$ depends only on tokens at positions $< i$:

$$P(x) = \prod_{i=1}^{N} P(x_i \mid x_{<i})$$

dLLMs generate by refining a full block. The probability distribution at each denoising step depends on the entire current state of the block (both left and right context):

$$P_\theta(\hat{x}_0 \mid x_t, t) = \prod_{i \in \mathcal{M}_t} p_\theta(x_{0,i} \mid x_t, t)$$

where $\mathcal{M}_t$ is the set of masked positions at step $t$ and $x_t$ is the partially-denoised block.

???+ eli5 "🧸 Explain Like I'm 5"
    The two equations show the core difference in generation math. The AR equation says: the probability of a whole sentence is the product of each word's probability given all previous words — like writing a story sentence by sentence, never peeking ahead. The dLLM equation says: the probability of the original words at a denoising step is the product of guessing each hidden word given everything else visible right now — like filling in all the blanks on a worksheet where some words are already filled. The AR model works left to right; the dLLM works everywhere at once. Both multiply probabilities across positions, but AR multiplies step by step in order while dLLM multiplies over the masked spots only.

The AR factorization is causal; the dLLM factorization is bidirectional. This is why dLLMs handle infilling natively — there's no "left" or "right" in the generation process.

### Latency Profile Comparison

```mermaid
graph LR
    subgraph "AR Latency Profile (100 tokens)"
        ARP["Prefill<br/>O(N²)"] --> ARD["Decode step 1<br/>O(1) w/ cache"]
        ARD --> ARD2["· · · 100 steps · · ·"]
    end

    subgraph "dLLM Latency Profile (100 tokens, 10 steps)"
        DLP["Prefill<br/>O(N²)"] --> DLD["Denoising step 1<br/>O(N²) full block"]
        DLD --> DLD2["Denoising step 2<br/>O(N²) full block"]
        DLD2 --> DLD3["· · · 10 steps · · ·"]
    end
```

AR latency is dominated by the sequential decode steps: 100 tokens = 100 × single-token latency. dLLM latency is dominated by the denoising steps: 100 tokens = 10 × full-block latency. The crossover point depends on the number of denoising steps.

**When dLLMs win on latency:** For short generations where D × full_block < N × single_token. A 50-token generation with 5 denoising steps on a dLLM can be ~4× faster than 50 AR decode steps, because each full-block pass utilizes the GPU much better than a single-token AR decode step.

**When AR wins on latency:** For long generations where N is large and D must stay small to maintain quality. A 4096-token generation — dLLM needs ~64 steps to maintain quality. 64 × full_block ≈ 64 × AR_prefill cost. The AR model pays 4096 incremental decode steps, but each one is a lightweight KV-cache lookup. On modern hardware, AR wins for long generations.

### Cache Compatibility

This is the structural difference that drives most serving implications:

| Aspect | AR (with KV-cache) | dLLM |
|---|---|---|
| **Memory on long context** | Dominated by KV-cache | Zero KV-cache |
| **Batch memory scaling** | KV-cache × batch_size (additive) | No KV-cache component |
| **Decode memory per token** | Read KV-cache for N past tokens | Recompute attention over N |
| **Decode compute per token** | O(1) — just one new QKV | O(N²) — full attention matrix |
| **Prefill/decode asymmetry** | Severe — prefill is compute-bound, decode is memory-bound | Same — both phases do full attention |
| **Sliding window compatibility** | Yes — limits KV-cache to window size | Not applicable — no cache to slide |

The KV-cache makes AR models memory-bound during decode. The lack of a KV-cache makes dLLMs compute-bound. For high-throughput serving at large batch sizes, compute-bound is often better — you can saturate GPU compute units. Memory-bound AR models stall on KV-cache reads.

### Infilling

AR models need causal masking to handle infilling. The standard approach: reformat the task so the middle comes last.

```text
Prompt: "The cat [blank] the mouse."
AR infill format: "The cat the mouse. [blank] = chased"
```

This works but breaks the natural structure. The model never sees both sides simultaneously.

dLLMs handle infilling natively because the denoising process is bidirectional from the start:

```text
Prompt: "The cat [MASK] [MASK] [MASK] the mouse."
dLLM denoising: all positions processed together
Result: "The cat quickly chased the mouse."
```

Every denoising step sees the full context, so the infilled span naturally fits its surroundings.

### Current Quality Gap (Mid-2026)

| Benchmark | AR (7B-class) | dLLM (7B-class) | Gap |
|---|---|---|---|
| **MMLU** | 68.2 | 65.4 (DiffusionGemma) | -2.8 |
| **HellaSwag** | 83.5 | 82.1 | -1.4 |
| **WinoGrande** | 78.1 | 76.9 | -1.2 |
| **GSM8K** | 55.2 | 52.8 | -2.4 |
| **BIG-Bench** | 59.8 | 57.3 | -2.5 |
| **Infilling (BLiMP)** | 72.1 | 79.6 | +7.5 |
| **Controllable generation** | 72.4 | 78.2 | +5.8 |

Data from DiffusionGemma technical report and independent evaluations. The gap on standard benchmarks is real but shrinking. On infilling and controlled generation, dLLMs lead.

## Decision Flowchart

```mermaid
graph TD
    START["Need to generate text?"] --> Q1["Generation type?"]
    Q1 -->|"Open-ended (story, chat, article)"| AR1["Autoregressive"]
    Q1 -->|"Fill-in-the-middle / edit"| Q2["Is bidirectional context valuable?"]
    Q1 -->|"Short-form (summary, title, caption)"| Q3["Latency critical?"]
    Q1 -->|"Batch processing (1000s of requests)"| Q4["What's the bottleneck?"]
    Q1 -->|"Very long generation (4K+ tokens)"| AR2["Autoregressive<br/>(KV-cache advantage grows with length)"]

    Q2 -->|"Yes"| DLLM["Diffusion LM"]
    Q2 -->|"No — causal format works"| AR3["Autoregressive"]

    Q3 -->|"Yes — real-time"| AR4["Autoregressive<br/>(low TTFB)"]
    Q3 -->|"Moderate latency OK"| DLLM2["Diffusion LM<br/>(batched throughput win)"]

    Q4 -->|"Memory-bound (KV-cache)"| DLLM3["Diffusion LM<br/>(no KV-cache)"]
    Q4 -->|"Compute-bound"| AR5["Autoregressive<br/>(mature batching stack)"]

    style AR1 fill:#e3f2fd
    style AR2 fill:#e3f2fd
    style AR3 fill:#e3f2fd
    style AR4 fill:#e3f2fd
    style AR5 fill:#e3f2fd
    style DLLM fill:#fce4ec
    style DLLM2 fill:#fce4ec
    style DLLM3 fill:#fce4ec
```

## When to Use Each

### Use Autoregressive When

- **Open-ended generation**: Chat, story writing, long-form article generation. The variable-length output and sequential coherence are hard to beat.
- **Long-form reasoning**: Chain-of-thought, multi-step reasoning, code generation. The KV-cache makes long reasoning chains efficient.
- **Conversational AI**: Multi-turn dialogue where each new response references the full history. AR handles the growing context naturally.
- **You need the mature ecosystem**: Every inference engine, API, fine-tuning stack, and monitoring tool supports AR. dLLM support is minimal.
- **You need fine-tuning**: LoRA, QLoRA, RLHF — all proven on AR models. dLLM fine-tuning is research-stage.
- **Latency-sensitive applications**: Time-to-first-token (TTFB) is minimal for AR models with prompt caching.

### Use Diffusion LM When

- **Batched infilling at scale**: Fill-in-the-middle is native and high-quality. The speedup over AR masking tricks is 2-4× at batch scale.
- **Short-form generation with high throughput**: Titles, captions, summaries — short sequences where D × full_block latency < N × single_token latency.
- **Memory-constrained serving**: No KV-cache means the model's memory footprint doesn't grow with context. For long-context batch serving, this is transformative.
- **Controllable/constrained generation**: Bidirectional context makes it easier to enforce constraints on both sides of a generated span.
- **Editing and refinement**: The denoising framework naturally supports editing — mask a portion of the generated text and re-denoise.

### Decision Matrix

| Scenario | Recommended | Why |
|---|---|---|
| Chat assistant (multi-turn) | AR | Variable length, mature ecosystem, fine-tuning needed |
| Code generation (whole function) | AR | Long outputs, causal format is natural |
| Document infilling | dLLM | Native bidirectional context, 2-4× faster |
| Title generation (batch of 10K) | dLLM | Short sequences, no KV-cache, GPU utilization |
| Legal document editing | dLLM | Edit by masking and regenerating portions |
| Story writing (10K+ tokens) | AR | Long generation, AR's length advantage |
| High-throughput chat (100M users) | AR | Mature inference infrastructure, prompt caching |
| 128K context batch serving | dLLM | No KV-cache = fits in GPU memory |
| Offline batch generation | dLLM | Throughput wins at scale |
| Research / experimentation | Both | AR for reliability, dLLM for exploration |

## Why Image Diffusion Is a Different Regime

Image diffusion (DDPM, Stable Diffusion, SD3) operates in continuous pixel or latent space. The forward process adds Gaussian noise; the reverse process denoises continuous values. dLLMs operate in discrete token space — the forward process masks tokens; the reverse process predicts categorical distributions.

Consequences of this difference:

1. **The training objective is fundamentally different.** Image diffusion predicts noise $\epsilon$ added to continuous values (MSE in pixel/latent space). Text diffusion predicts mask probabilities (cross-entropy in token space). You can't apply image diffusion techniques directly to text.

2. **Output fidelity curves differ.** Image diffusion quality degrades gracefully with fewer steps — a 10-step image is slightly blurry but recognizable. Text diffusion with too few steps produces incoherent output — tokens are either right or wrong, no grayscale. This makes dLLMs more sensitive to step count than image diffusion.

3. **Continuous vs. categorical space.** Images are naturally continuous (pixel values 0–255, latent vectors). Text is naturally categorical (one of V discrete tokens). Continuous diffusion on token embeddings + projection back to tokens adds quantization error — one reason discrete masking dominates for text.

4. **Guidance transfers.** Classifier-free guidance (CFG) works for both image and text diffusion because it's a sampling-time technique that doesn't depend on the output space. Some dLLMs use CFG to trade diversity for quality, exactly like image diffusion.

## Honest Assessment: Which One in 2026

AR models win the 2026 production landscape. The ecosystem maturity alone is decisive — every inference engine, monitoring stack, fine-tuning framework, and deployment pattern is built for AR. dLLMs are real and shipping (Mercury, DiffusionGemma), but they occupy specific niches.

**The niches dLLMs own:**
- Batched infilling at scale — dLLMs are 2-4× faster and higher quality than AR masking tricks.
- Short-form generation with high throughput — the latency crossover favors dLLMs for ≤ 100-token outputs.
- Memory-constrained long-context serving — no KV-cache is a genuine architectural advantage.

**Where AR still dominates:**
- Open-ended generation of any significant length.
- Conversational AI and chat.
- Applications requiring fine-tuning, RLHF, or supervised adaptation.
- Every standard deployment scenario with existing tooling.

**The trend:** hybrid approaches are emerging. A 2026 pattern: generate with AR (fast TTFB, variable length), then run a dLLM refinement pass for editing and quality. Several unreleased 2026 models (Google's reported "Gemini Diffusion") use exactly this architecture. The question isn't "which one" — it's "how to combine them."

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **"When would you pick a dLLM over an AR model in production?"** Frame it as a trade-off between generation quality and serving cost. dLLMs win on memory (no KV-cache), short-form throughput, and infilling. AR wins on quality, ecosystem, and variable-length generation. The decision depends on your generation length distribution, batch size, and latency requirements.
    - **"Why can't dLLMs use a KV-cache?"** Every denoising step sees a fully different block state — no prefix is "final" until generation ends. The KV-cache's sequential production assumption is incompatible with iterative refinement.
    - **"Will dLLMs replace AR models?"** Not in the foreseeable future. The two architectures serve different trade-off regions. Hybrids that combine AR generation with dLLM refinement are more likely than wholesale replacement.
    - **"How would you serve a dLLM at scale?"** The serving strategy is completely different from AR. No KV-cache means you're compute-bound, not memory-bound. You'd maximize batch size to saturate GPU compute units. The denoising steps are parallelizable across the batch. The deployment cost model: cost = D × full_block_FLOPs × batch_size.
    - **"What's the quality gap and is it closing?"** The gap is real (2-3% on standard benchmarks) but shrinking. SEDD showed it closes at small scale. DiffusionGemma shows it narrowing at 8B scale. The engineering challenge is scaling dLLM training to frontier compute budgets — the architecture isn't fundamentally limited.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Claiming dLLMs are "strictly better" than AR.** They aren't. They own specific niches but trail on quality, ecosystem, and flexibility. Anyone who claims otherwise is overstating their case.
    - **Assuming dLLM latency = D × AR_prefill_latency.** Full-block denoising is more efficient than prefill because the GPU is already warm and the attention patterns are regular. The actual ratio depends on implementation optimizations.
    - **Thinking dLLMs eliminate the attention bottleneck.** They still use transformer attention — they just restructure when it happens. The total FLOPs for a dLLM generation are often higher than for AR (D × N² vs. N²/2). The speed advantage comes from parallelism, not free lunch.
    - **Forgetting that dLLMs need fixed-length blocks.** This is a real constraint. If your generation length varies by 10×, dLLMs either waste capacity (padding) or truncate. AR models handle variable length natively.
    - **Confusing dLLM parallel generation with speculative decoding.** Both produce multiple tokens per step but through completely different mechanisms. dLLM refinement vs. draft-verify-accept — different math, different trade-offs.

## Connections

- **[Diffusion Language Models](../llm-internals/diffusion-language-models.md)** — Full deep dive: masked-diffusion math, lineage, serving implications
- **[Hybrid Architectures](../llm-internals/hybrid-architectures.md)** — Another non-autoregressive approach; hybrid SSM-attention
- **[Image Diffusion Models](../multimodal/diffusion-models.md)** — Different regime (continuous, not discrete); why text diffusion is different
- **[KV-Cache](../llm-internals/kv-cache.md)** — The AR memory bottleneck that dLLMs sidestep
- **[Decoding Strategies](../llm-internals/decoding-strategies.md)** — Speculative decoding comparison
- **[State Space Models](../../deep-learning/architectures/state-space-models.md)** — Subquadratic architectures; another path beyond autoregressive

## References

1. Lou, A. et al. (2023). "Discrete Diffusion Modeling by Estimating the Ratio of Data Distribution." *ICML*. (SEDD)
2. Nie, S. et al. (2025). "LLaDA: Large Language Diffusion Model." arXiv:2503.04520.
3. Agarwal, S. et al. (2025). "Mercury: A Commercial Diffusion Language Model."
4. OpenAI. (2026). "DiffusionGemma: Open-weights Diffusion Language Model."
5. Austin, J. et al. (2021). "Structured Denoising Diffusion Models in Discrete State-Spaces." *NeurIPS*. (D3PM)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most important structural difference between AR and dLLM generation?", "options": ["AR uses a Transformer while dLLMs use a U-Net", "AR generates left-to-right sequentially; dLLMs refine a full block iteratively with bidirectional context", "dLLMs use larger vocabularies than AR models", "dLLMs require 10\u00d7 more parameters than AR models"], "correct": 1, "explanation": "AR generation is strictly left-to-right and sequential \u2014 the model never sees tokens to its right. dLLMs refine a full block where every token can attend to every other token at every denoising step. This is the root cause of most other differences: infilling ability, KV-cache incompatibility, and latency profile."}, {"question": "When does a dLLM have a latency advantage over an AR model?", "options": ["For all generation lengths", "For short generations where D \u00d7 full_block_latency < N \u00d7 single_token_latency", "For very long generations where KV-cache is expensive", "Never \u2014 AR is always faster"], "correct": 1, "explanation": "dLLMs win on short generations because the full-block attention in each denoising step utilizes the GPU much better than single-token AR decode steps. The crossover is typically at 50\u2013150 tokens depending on D and model size. For long generations, AR\u2019s KV-cache makes each incremental token very cheap, and dLLMs need many denoising steps to maintain quality."}, {"question": "Why is image diffusion a fundamentally different regime from dLLMs?", "options": ["Image diffusion uses more GPU memory", "Image diffusion operates in continuous space (pixel/latent) while dLLMs operate in discrete token space", "Image diffusion was invented after dLLMs", "Image diffusion cannot use classifier-free guidance"], "correct": 1, "explanation": "Image diffusion adds Gaussian noise to continuous values and predicts the noise (MSE objective). dLLMs mask discrete tokens and predict the original token at masked positions (cross-entropy objective). The forward process, training objective, and output space are all different. Continuous diffusion on token embeddings introduces quantization error, which is why discrete masking dominates for text."}, {"question": "What is the 2026 consensus on the dLLM vs. AR quality gap?", "options": ["dLLMs are strictly better on all benchmarks", "dLLMs match AR at small scale (<1B) but trail by ~2-3% on standard benchmarks at frontier scale", "AR models have been completely surpassed", "The quality gap is 50% on all tasks"], "correct": 1, "explanation": "SEDD showed quality parity at GPT-2 scale. At 7B+ scale, DiffusionGemma trails Gemma 2 by 2-3% on MMLU, GSM8K, and HellaSwag. The gap is real but shrinking. On infilling and controllable generation benchmarks, dLLMs lead by 5-8 points."}, {"question": "Which production scenario most strongly favors dLLMs over AR models in 2026?", "options": ["Real-time chat assistant", "Batched short-form generation (titles, captions) at high throughput", "Multi-turn conversational AI", "Code generation for large projects"], "correct": 1, "explanation": "dLLMs excel at batched short-form generation because (1) no KV-cache means memory doesn\u2019t scale with batch size, (2) full-block attention saturates GPU compute better than single-token AR decode, and (3) short sequences mean D \u00d7 N\u00b2 < N \u00d7 O(1) for AR. Chat, code, and long generation favor AR\u2019s variable-length output, mature ecosystem, and KV-cache efficiency."}]'></div>
<div class="flashcard-deck" data-deck-id="autoregressive-vs-diffusion-lms" data-cards='[{"front": "What is the most important structural difference between AR and dLLM generation?", "back": "AR generates left-to-right sequentially \u2014 each token depends only on previous tokens. dLLMs refine a full block iteratively with bidirectional context at every denoising step."}, {"front": "When does a dLLM have a latency advantage over an AR model?", "back": "For short generations where D x full_block_latency < N x single_token_latency. dLLMs win on short generations because full-block attention utilizes the GPU better than single-token AR decode."}, {"front": "Why is image diffusion fundamentally different from dLLMs?", "back": "Image diffusion operates in continuous space (pixel/latent) predicting noise with MSE objective. dLLMs operate in discrete token space predicting mask probabilities with cross-entropy."}, {"front": "Why can't dLLMs use a KV-cache?", "back": "Every denoising step sees a fully different block state \u2014 no prefix is final until generation ends. The KV-cache's sequential production assumption is incompatible with iterative refinement."}, {"front": "What is the current quality gap between AR and dLLMs at 7B scale?", "back": "dLLMs trail by about 2-3% on standard benchmarks like MMLU but lead by 5-8% on infilling and controllable generation tasks where bidirectional context helps."}, {"front": "What is the emerging hybrid pattern for 2026 models?", "back": "Generate with AR (fast TTFB, variable length), then run a dLLM refinement pass for editing and quality. Several unreleased 2026 models use this architecture."}]'></div>

