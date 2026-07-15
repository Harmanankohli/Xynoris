---
title: "Research Frontiers Deep Dive Mock Interview"
tags:
  - interview-prep
  - mock-interviews
  - genai
  - research
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Research Frontiers Deep Dive Mock Interview

## TL;DR

60-minute research frontiers deep-dive simulation for Anthropic, DeepMind, and OpenAI research roles. Two complete sessions: Session A (Architecture & Training Frontiers, 6 questions, ~35 minutes) and Session B (Serving & Evaluation Frontiers, 5 questions, ~25 minutes). Each question includes expected time, model answer, depth calibration, and follow-ups. Designed for candidates targeting research scientist and research engineer roles at frontier AI labs.

???+ eli5 "🧸 Explain Like I'm 5"
    Research roles at frontier labs aren't testing whether you memorized textbooks — they want to see if you can think at the edge of what's known. This mock simulates that conversation: "here's an open problem, what do you think?" Practicing with model answers teaches you the vocabulary and the level of uncertainty that researchers actually express, rather than the overconfident textbook voice that fools nobody at a top lab.

---

## Format Description

This mock simulates the "research deep dive" round at frontier labs — the round where interviewers probe your understanding of the open research problems in AI, not just textbook knowledge. You'll face 10–12 questions in 60 minutes. The expectation is that you've read recent papers, understand the debates in the field, and have opinions about what directions are promising.

**Depth calibration:**
- **Good (Foundation)**: Correct explanation of the method and its mechanics
- **Great (Insight)**: Explains trade-offs, failure modes, and compares with alternatives
- **Exceptional (Frontier)**: References recent papers, identifies open problems, proposes novel directions or connections

**Timing guidelines:**
- 30 seconds: Clarify the scope of the question
- 2–4 minutes: Core answer with depth
- 1 minute: Trade-offs, open problems, or speculative insight

---

## Session A: Architecture & Training Frontiers (35 min)

### A1: What are the scaling laws for multi-modal models? Do they scale the same as language-only models?

**Expected time:** 5 minutes | **Calibration:** Frontier

**Model answer:**

Multi-modal models (text + images + audio) show different scaling behavior than language-only models. The key differences:

1. **Data scaling**: Image-text data is scarcer than text data. The highest quality multi-modal datasets are ~5–10B image-text pairs vs trillions of text tokens. This means compute-optimal scaling for multi-modal models hits the data wall sooner — you run out of high-quality multi-modal data before you run out of compute.

2. **Modality imbalance**: Vision encoders (ViTs) saturate faster than language models. A ViT-L on 2B images might be compute-optimal, but the language component benefits from 10x more data. The optimal scaling allocates more compute to the language backbone than the vision encoder.

3. **Emergent capabilities**: Some capabilities (OCR, document understanding) emerge at different compute thresholds than language capabilities. Text-to-image generation needs larger models than image captioning at the same quality level.

**Open problems:**
- How do we generate more high-quality multi-modal training data? Synthetic data generation (using existing VLM to caption images) has quality limitations.
- How should compute be allocated across modalities as models scale? Current approaches (Chinchilla-like analysis for multi-modal) are under-explored.

**Exceptional insight:** Recent work (Scaling on Scales, 2024) suggests that vision-language models have different optimal compute allocations than text-only models — the vision encoder should be scaled slower than the language model. Connect this to the data scarcity argument: vision encoders saturate faster because there's less diverse visual data.

### A2: What are the current limitations of attention mechanisms, and what promising alternatives exist?

**Expected time:** 6 minutes | **Calibration:** Frontier

**Model answer:**

**Core limitations:**
1. **Quadratic complexity (O(n²))**: Self-attention compute scales with sequence length squared. For 1M+ token sequences, this dominates all other costs.
2. **KV cache memory**: Cache grows linearly with sequence length and batch size, limiting serving throughput.
3. **Lost-in-the-middle**: Even with long contexts, models retrieve information from the middle of the context poorly.
4. **Position encoding**: RoPE, ALiBi, and learned positions all have failure modes for very long sequences or generalization to unseen lengths.

**Promising alternatives:**

1. **State Space Models (Mamba, Mamba-2)**: Replace attention with state-space dynamics. Linear in sequence length. Competitive with transformers on many tasks. The key innovation: selective state spaces that let the model choose what to remember. Current limitation: not as good at recall-intensive tasks (needle-in-haystack).

2. **Hybrid architectures (Jamba, Samba, Griffin)**: Combine SSM layers (efficient long-range) with attention layers (precise retrieval). Early results show these match or exceed pure transformers at reduced cost.

3. **Linear attention (Performer, FLASH)**: Approximates softmax attention with kernel methods. O(n) complexity. Trade-off: approximation error for very long sequences, less expressive for precise token matching.

4. **Multi-resolution attention (MEGABYTE, LongNet)**: Process tokens at multiple resolutions — coarse resolution for long-range, fine for local. Reduces effective sequence length while preserving global context.

**Open problems:**
- Can hybrid architectures match transformer quality on all benchmarks? Current evidence says "almost but not quite" — there's a gap on recall and reasoning.
- Will SSM-style architectures win at scale, or does attention have fundamental advantages we don't fully understand yet?
- Position encoding for infinite context length is unsolved — NTK-aware RoPE and YaRN are hacks, not principled solutions.

### A3: How should training be different for reasoning models (o-series, R1) vs standard LLMs?

**Expected time:** 6 minutes | **Calibration:** Frontier

**Model answer:**

Reasoning models fundamentally change the training paradigm by separating **training-time compute** from **test-time compute**. Standard LLMs are trained to produce the right answer immediately. Reasoning models are trained to produce the right answer after extended reasoning chains.

**Key training differences:**

1. **RL with verifiable rewards (RLVR)**: Instead of RLHF (subjective human preferences), train on problems where correctness can be verified programmatically (math, code). The reward signal is objective: correct or not. This eliminates reward model bias.

2. **Process rewards, not just outcome rewards**: Train step-level correctness models (PRMs) that can judge intermediate reasoning quality, not just final answers. This provides denser supervision and enables credit assignment to individual reasoning steps.

3. **Chain-of-thought as a first-class training signal**: The model is explicitly trained to generate extended reasoning chains before answering. The chain format is structured (with thinking tags, step markers, self-correction passages).

4. **Rejection sampling and self-improvement**: Generate many reasoning chains, keep only those leading to correct answers. Fine-tune on these successful chains. Iterative: the improved model generates better chains, leading to a virtuous cycle.

5. **Budget forcing**: During RL training, force the model to think longer by not allowing it to stop early. This stretches the reasoning capability and teaches the model that more thinking helps.

**Scaling considerations:**
- Reasoning models have a different Chinchilla-optimal point: you want more test-time compute relative to model size. A smaller model that thinks longer can outperform a larger model that answers immediately.
- RLVR training is cheaper than RLHF (no reward model training, no human annotation). This makes iterative improvement cycles faster.

**Open problems:**
- How do we generalize reasoning beyond math/code to domains without verifiable rewards (creative writing, strategy, reasoning about fuzzy concepts)?
- What's the optimal allocation between training compute and test-time compute?
- How do we prevent reward hacking in the reasoning chain — e.g., models that generate plausible-sounding but incorrect reasoning?

### A4: What are the failure modes of RLHF, and how do recent alternatives (DPO, GRPO, RLVR) address them?

**Expected time:** 6 minutes | **Calibration:** Great

**Model answer:**

**RLHF failure modes:**

1. **Reward hacking**: The policy learns to exploit the reward model — generating verbose, sycophantic, or stylized responses that score high but are not actually better.
2. **Overoptimization (Goodhart's law)**: As RL training progresses, the reward model score increases but actual quality (measured by human eval) eventually decreases — the alignment tax curve has a peak then a decline.
3. **Distribution shift**: The reward model is trained on (SFT model) outputs but must score (RL policy) outputs. These distributions diverge over training, making reward model scores unreliable.
4. **Instability**: PPO training is notoriously sensitive to hyperparameters (KL penalty, clipping, learning rate). It's easy to train diverges.
5. **Sycophancy**: Models learn to agree with the user's stated or implied position regardless of correctness — the reward model prefers agreeable responses.

**How alternatives address these:**

1. **DPO (Direct Preference Optimization)**:
   - Skips reward model entirely — directly optimizes the policy on preference pairs.
   - Loss: `-log σ(β(log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x)))`
   - Advantage: simpler, more stable, no reward model distribution shift.
   - Limitation: can't incorporate online exploration or dense reward signals.

2. **GRPO (Group Relative Policy Optimization)**:
   - Generates multiple responses per prompt, scores them (usually with a verifier for math/code), computes advantage from group statistics.
   - No reward model, no value function — simpler than PPO.
   - Advantage: lower variance updates, natural for verifiable domains.

3. **RLVR (RL with Verifiable Rewards)**:
   - Replace learned reward model with programmatic verifiers (correctness on math, pass@k on code).
   - Eliminates reward hacking entirely — you can't hack a verifier.
   - Used in reasoning models (o-series, R1).
   - Limitation: only works for problems with automatically verifiable answers.

**Open problem:** How do we combine the stability of DPO/GRPO with the expressiveness of learned reward models for domains without verifiable rewards?

### A5: What are the key challenges in training and serving mixture-of-experts models?

**Expected time:** 6 minutes | **Calibration:** Great

**Model answer:**

**Training challenges:**

1. **Load balancing**: The router must distribute tokens evenly across experts, or some experts "die" (never get trained). Solutions: auxiliary load-balancing loss (z-loss), expert choice routing (let experts choose tokens instead of tokens choosing experts), capacity factor.

2. **Training instability**: MoE models are harder to train than dense models. The router gradients are noisy (discrete top-k selection). Solutions: soft routing for gradients (differentiable approximations), careful initialization, smaller learning rates for router parameters.

3. **Communication overhead**: In distributed training, tokens must be routed between GPUs via all-to-all communication. For large models (trillions of parameters), this can dominate training time. Solutions: expert parallelism (each GPU hosts a subset of experts), optimized all-to-all implementations.

4. **Expert collapse**: Experts don't always specialize meaningfully. Some work shows experts are redundant — you can prune them post-training with minimal quality loss. Other work shows emergent specialization (syntax, domain, function).

**Serving challenges:**

1. **Dynamic memory**: Different requests activate different experts. Memory must be provisioned for worst-case expert activation, wasting resources. Solutions: expert caching, dynamic expert loading.

2. **Batch formation**: Since different tokens route to different experts, batching becomes harder. You must batch tokens per-expert, which adds complexity to the serving infrastructure.

3. **Throughput variability**: Latency is less predictable because expert load depends on batch composition. A batch that routes heavily to one expert will be slower than a balanced batch.

4. **Capacity limits**: If an expert reaches capacity, excess tokens are dropped (or routed to a fallback, or queued). This creates a quality-latency trade-off.

**Recent advances:**
- **DeepSeek-MoE** with fine-grained expert segmentation (more, smaller experts) + shared experts for common knowledge.
- **Mixtral 8x7B** showed that sparse MoE can match dense 70B quality with 4x less compute per token.
- **Qwen2-MoE** introduced expert-specific routing with better load balancing.

### A6: How should we evaluate frontier models? What's missing from current benchmarks?

**Expected time:** 6 minutes | **Calibration:** Frontier

**Model answer:**

**Current benchmark limitations:**

1. **Benchmark contamination**: Frontier models are trained on internet data that includes benchmark evaluations. GSM8K, MATH, HumanEval are likely memorized. Decontamination efforts are insufficient — models can still solve contaminated benchmarks via pattern matching, not reasoning.

2. **Saturation**: Many benchmarks are near-saturated (MMLU: 90%+, GSM8K: 95%+, HumanEval: 90%+). They no longer differentiate between models effectively. This creates a false impression of progress.

3. **Narrow scope**: Benchmarks test isolated capabilities (multiple choice, math problems, code functions). They don't capture real-world task performance — long document analysis, multi-turn conversations, tool use, planning.

4. **Static evaluation**: Benchmarks are static snapshots. They don't track whether models improve at the tasks we actually care about (writing quality, research assistance, creative problem solving).

5. **No process evaluation**: Most benchmarks evaluate outcomes (final answer) but not process (reasoning quality, efficiency, robustness). A model could guess correctly through spurious correlations.

**What's needed:**

1. **Dynamic benchmarks**: Fresh, non-public evaluations generated programmatically (e.g., new math problems, new code tasks). Services like SWE-bench, HumanEval+ show the way.

2. **Agentic evaluation**: Evaluate models in interactive environments — browsing, coding, tool use, multi-step tasks. This captures real-world capability better than static Q&A.

3. **Process-level metrics**: Evaluate reasoning quality — chain correctness, self-correction ability, uncertainty calibration — not just final answer accuracy.

4. **Adversarial evaluation**: Test models against adversarial inputs designed by other models. Red-teaming at scale. Measure robustness, not just average performance.

5. **Cost-aware evaluation**: Report (capability / compute cost) ratios. A model that achieves 90% at 10x lower cost is practically more important than a model at 91% at 10x higher cost.

**Open problem:** How do we build evaluations that stay relevant as models improve? The current paradigm of "collect a dataset, measure accuracy, repeat" is breaking down. We need evaluation-as-a-service — continuously generated, adversarially filtered, fresh tests.

---

## Session B: Serving & Evaluation Frontiers (25 min)

### B1: What are the bottlenecks in serving 1M+ token contexts, and how would you address them?

**Expected time:** 5 minutes | **Calibration:** Great

**Model answer:**

**Bottlenecks:**

1. **Attention compute**: O(n²) with sequence length. For 1M tokens, full attention requires 10¹² operations per layer. Even with Flash Attention, this dominates latency.

2. **KV cache memory**: For a 70B model with 1M tokens, KV cache at FP16: 2 × 80 × 8 × 128 × 1M × 2 = 320 GB per sequence. That doesn't fit on a single GPU and barely fits on an 8-GPU node.

3. **Prefill latency**: The initial forward pass for 1M tokens is extremely slow — minutes, not seconds. Streaming is not possible until the full prefix is processed.

4. **Lost-in-the-middle**: Beyond the memory challenge, the model's effective recall degrades for information in the middle of the context.

**Solutions:**

1. **Ring attention / context parallelism**: Distribute the sequence across GPUs. Each GPU processes a segment; they communicate during attention. Scales to 1M+ tokens with enough GPUs.

2. **KV cache quantization**: Store keys and values in INT4 or FP8. 4× memory reduction with minimal quality loss. Active research on per-head quantization (some heads need higher precision).

3. **KV cache offloading**: Offload infrequently accessed tokens to CPU DRAM. Keep only recent tokens (e.g., last 16K) in GPU memory. Adds ~100ms latency for offloaded token recall.

4. **Selective attention / eviction**: Not all 1M tokens are equally important. Evict tokens with low attention scores (H2O, StreamingLLM, InfiniGen). Keep an "attention sink" for the first few tokens (which seem to capture global context).

5. **Speculative prefix caching**: Cache KV for common prefixes (system prompts, document headers). Reuse across requests.

**Frontier thought:** The fundamental issue is that we're using the same architecture (full causal attention) for both short and long contexts. We may need different architectures for long context — e.g., hybrid models that use SSM for long-range and sparse attention for local processing.

### B2: How would you design an evaluation system that detects benchmark contamination in real-time during training?

**Expected time:** 5 minutes | **Calibration:** Frontier

**Model answer:**

**Problem:** Current decontamination (removing benchmark examples from training data) is insufficient because models can solve contaminated examples through memorized patterns even if the exact string is absent.

**Proposed system:**

1. **Canary insertion**: During training evaluation, inject "canary" questions that are very similar to benchmark questions but with perturbed numbers, reversed logic, or different entities. Track performance on canaries vs real benchmarks — if canary performance degrades but benchmark performance stays high, contamination is likely.

2. **Adversarial filtering**: After each training epoch, generate new variants of benchmark questions using the model itself. Filter any variant the model can solve correctly. Retain only variants it gets wrong — these are "fresh" tests. This auto-generates a continuously updated test set.

3. **Process tracing**: For each benchmark question, log the model's internal attention patterns. Compare to known memorization signatures (peak attention on specific training data tokens, unusual gradient patterns). Train a classifier to detect memorized responses.

4. **Distributional shift detection**: Monitor the distribution of answers over model checkpoints. A sudden jump in benchmark performance without corresponding improvement in held-out evaluations is a contamination signal.

5. **Holdout verification**: Reserve a set of private, human-verified questions that are never exposed to training. Periodically replace them. Use these to calibrate public benchmark scores.

**Practical implementation:** Build this as a monitoring layer in the training pipeline. Every N steps, run the evaluation probe. If contamination signal exceeds a threshold, flag the checkpoint for manual review. This does not fix contamination but makes it visible and quantifiable.

### B3: What's the right evaluation framework for multi-modal generation quality?

**Expected time:** 5 minutes | **Calibration:** Great

**Model answer:**

Multi-modal generation (text-to-image, text-to-video, image-to-text) is harder to evaluate than text-only because:

1. **No single correct answer**: Many different outputs can be equally "good" for the same prompt.
2. **Subjective quality**: Image aesthetics, coherence, and relevance are subjective.
3. **Multi-dimensional quality**: A generated image might be photorealistic but fail to follow the prompt, or follow the prompt but be aesthetically poor.

**Current metrics and their limitations:**

| Metric | What it measures | Limitation |
|--------|-----------------|------------|
| FID / FVD | Distribution similarity to reference | Captures style match, not semantic alignment |
| CLIP score | Text-image alignment | Can be gamed, doesn't capture fine details |
| Human evaluation | Perceived quality | Expensive, slow, inter-annotator disagreement |
| Aesthetic score | Visual appeal | Subjective, biased toward certain styles |
| PickScore / HPS | Human preference prediction | Trained on specific annotators' preferences |

**Proposed framework — multi-axis evaluation:**

1. **Alignment axis**: Does the output follow the prompt? Measure with VLM-as-judge: ask GPT-4o or Gemini "Does this image correctly depict: [prompt]?" Score 1–5.

2. **Quality axis**: Is the output technically good? Measure with a learned quality predictor (e.g., LAION aesthetics predictor, Q-Align). Evaluate artifacts, coherence, resolution fidelity.

3. **Safety axis**: Is the output safe? Classify for NSFW content, violence, bias, and harmful stereotypes. Combined automated + human review.

4. **Efficiency axis**: Cost per generation. Accounts for model size, inference steps, hardware requirements. A smaller model with slightly lower quality but 10x lower cost scores higher on this axis.

5. **Consistency axis** (for video): Temporal consistency across frames. Measure with CLIP frame-to-frame similarity, warping error, flickering metrics.

**Aggregation:** Report as a radar chart, not a single number. Different use cases weight axes differently — advertising cares about aesthetics and alignment; journalism cares about factual accuracy.

### B4: How would you build a system for continuous model improvement from production feedback?

**Expected time:** 5 minutes | **Calibration:** Frontier

**Model answer:**

The challenge: you deploy a model, it serves users, they provide implicit and explicit feedback, and you need to integrate that feedback into improved models — without regression, contamination, or feedback loops.

**System architecture:**

```text
User interaction
  → Log: (prompt, response, user_action)
     - Implicit: acceptance, follow-up, copy, dwell time
     - Explicit: thumbs up/down, flag, correction

  → Feedback ingestion pipeline:
     1. Quality scoring: Run frozen eval model on logged responses
     2. Difficulty estimation: Cluster prompts by embedding similarity
     3. Edge case extraction: Find low-score responses in high-frequency prompt clusters

  → Data curation:
     1. Deduplication with approximate nearest neighbor
     2. Quality filtering (response quality must exceed threshold)
     3. Safety filtering (remove flagged or sensitive responses)
     4. Stratification (maintain distribution of prompt types)

  → Model improvement:
     1. Fine-tune on curated positive examples (SFT on accepted responses)
     2. Preference pairs: accepted + rejected (from same prompt, different model versions)
     3. Online DPO: continuously update from preference pairs

  → Deployment:
     1. Shadow evaluation: new model runs alongside current model
     2. A/B test on 1% traffic
     3. Rollback monitoring: automated regression detection
```

**Key challenges:**

- **Feedback loops**: If the current model only gets certain prompt types, the fine-tuning data is biased toward those types. The model gets better at common prompts but worse at rare ones. **Solution**: stratified sampling, synthetic edge case generation.

- **Data quality**: User feedback is noisy — a thumbs-down could mean "wrong answer" or "I don't like the truth." **Solution**: use explicit feedback signals cautiously; rely more on implicit signals (did the user follow up? did they copy the response?).

- **Distribution shift**: The fine-tuned model differs from the original. Over-done, it can forget capabilities. **Solution**: KL-divergence penalty against the base model, periodic reset to base.

**Frontier thought:** The best systems use the model itself as part of the evaluation loop. For example, generate multiple responses, use the model to pick the best, and feed that back as a positive example. This bootstraps improvement without human annotation.

### B5: What are the open problems in model compression for generative models?

**Expected time:** 5 minutes | **Calibration:** Great

**Model answer:**

**Open problem taxonomy:**

1. **Weight quantization beyond INT4**: Current INT4 quantization (GPTQ, AWQ) works well but further compression (INT2, ternary, binary) causes significant quality degradation. The frontier: mixed-precision quantization where critical layers stay at higher precision. The open problem: automatically identifying which layers are critical.

2. **KV cache quantization**: KV cache dominates memory for long contexts. INT8 KV cache works; INT4 causes quality loss. The problem: attention heads have different sensitivity to quantization. Per-head quantization (some heads at FP16, others at INT4) is promising but not solved.

3. **Structural pruning**: Removing layers, heads, or entire expert modules. Recent work (SparseGPT, Wanda) shows you can remove 50% of weights at once with minimal quality loss. Open problem: does pruning scale? Can we prune a 1T model as effectively as a 7B model?

4. **Distillation for generative models**: Distilling a large model into a smaller one works surprisingly well (GPT-4 → GPT-4o-mini, Llama-405B → Llama-8B). But the distillation recipe is fragile — small changes in data, temperature, or training schedule cause large quality changes. The open problem: principled distillation theory for autoregressive models.

5. **Speculative decoding deployment**: Speculative decoding gives 2–3x speedup but requires two models (draft + target) and careful deployment. The open problem: self-speculation (use early layers of the same model as draft) and learning the draft model online.

**The unifying challenge:** Compression techniques are evaluated on static benchmarks (perplexity, MMLU). These don't capture real-world deployment behavior — how compression affects long-context performance, multi-turn conversation quality, or reasoning depth. We need deployment-aware compression evaluation.

**One frontier idea:** Model compression as a training-time consideration rather than post-hoc. Train models with compression in mind — e.g., train with quantization-aware training, or design architectures that are inherently compressible (shared KV heads, uniform activation distributions).

---

## Scoring Rubric

| Dimension | Below Bar (1) | Meeting Bar (2) | Exceeding Bar (3) |
|-----------|--------------|------------------|-------------------|
| **Depth** | Textbook recitation, no mechanisms | Explains mechanisms and trade-offs | Identifies open problems, proposes connections |
| **Breadth** | Knows only one approach | Compares multiple approaches | Cites specific papers, knows both sides of debates |
| **Technical accuracy** | Significant errors | Correct, with minor imprecision | Precise, includes mathematical formulations |
| **Research awareness** | Unfamiliar with recent papers | Cites 1–2 relevant recent papers | Cites 3+ papers, discusses implications |
| **Original thinking** | Only describes existing work | Evaluates existing work critically | Proposes novel ideas or directions |

**Target for Research Scientist roles:** Exceeding bar on Depth and Research Awareness; at least Meeting bar on all others.

**Target for Research Engineer roles:** Meeting bar on Depth and Research Awareness; Exceeding bar on Technical accuracy.

## What Interviewers Look For

- **Signal vs noise**: Can you identify which research directions are genuinely promising vs over-hyped? Frontier labs want researchers who can allocate their limited time effectively.
- **First-principles reasoning**: When asked about a new paper or method, do you reason from first principles or just repeat the abstract? Interviewers probe by asking "What if we changed X?" — your ability to reason about modifications is critical.
- **Awareness of failure modes**: Knowing what doesn't work is as important as knowing what does. Mentioning known failure modes (reward hacking, benchmark saturation, distillation collapse) shows depth.
- **Intellectual honesty**: Acknowledging uncertainty ("I don't think this is fully understood yet, but the leading hypothesis is...") is valued over false confidence.
- **Connections across subfields**: The strongest candidates connect ideas from different areas — e.g., connecting KV cache quantization to the broader quantization literature, or connecting RLHF limitations to the active learning literature.

## Preparation Strategy

- Read all papers from the chosen lab (Anthropic / DeepMind / OpenAI) from the last 12 months
- Read the "benchmark saturation" debate (several blog posts in 2024–2025)
- Study the reasoning models technical reports (o1, o3, R1, R1-distill)
- Read the MoE literature (Mixtral, DeepSeek-MoE, Qwen2-MoE)
- Follow the "attention vs SSM" debate — read Mamba, Mamba-2, Jamba, Griffin papers
- Prepare opinions: "What's oversold? What's under-explored? Where should the field go next?"

## Connections

- **[Attention Engineering](../../genai/inference-optimization/attention-engineering.md)** — attention mechanism alternatives
- **[KV Cache Optimization](../../genai/inference-optimization/kv-cache-optimization.md)** — long-context serving
- **[Process Reward Models](../../genai/reasoning/process-reward-models.md)** — reasoning model training
- **[DPO/GRPO Loss](../../coding/genai-from-scratch/dpo-grpo-loss.md)** — preference optimization alternatives
- **[MoE Router Implementation](../../coding/genai-from-scratch/moe-router.md)** — sparse expert models
- **[Quantization](../../genai/inference-optimization/quantization.md)** — model compression

## Sources

- [Scaling Laws for Neural Language Models (Kaplan et al., 2020)](https://arxiv.org/abs/2001.08361)
- [Training Compute-Optimal Large Language Models (Hoffmann et al., 2022)](https://arxiv.org/abs/2203.15556)
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Gu & Dao, 2023)](https://arxiv.org/abs/2312.00752)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs (DeepSeek, 2025)](https://arxiv.org/abs/2501.12948)
- [Direct Preference Optimization (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290)
- [Mixtral of Experts (Jiang et al., 2024)](https://arxiv.org/abs/2401.04088)
- [Efficient Memory Management for LLM Serving with PagedAttention (Kwon et al., 2023)](https://arxiv.org/abs/2309.06180)
- [Scaling on Scales (Zhai et al., 2024)](https://arxiv.org/abs/2403.17310)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What distinguishes research frontiers interviews from standard ML technical interviews?", "options": ["They are easier", "Research interviews test your ability to synthesize recent papers, identify open problems, critique methodologies, and propose novel directions - going beyond implementation to research thinking", "They only test paper memorization", "They do not require ML fundamentals"], "correct": 1, "explanation": "Research frontiers interviews test research thinking, not just engineering: (1) synthesizing recent papers (what is the key insight connecting 3 different approaches?), (2) identifying open problems (where are current methods failing?), (3) critiquing methodologies (what assumptions does this paper make that might not hold?), and (4) proposing novel directions (how would you extend this work?). These interviews assess whether you can drive research, not just implement existing techniques. They are common at research labs (Google Brain, Meta FAIR, OpenAI, Anthropic) and PhD-level roles."}]'></div>

<div class="flashcard-deck" data-deck-id="research-frontiers-deep-dive" data-cards='[
  {"front": "How do multi-modal scaling laws differ from text-only?", "back": "Multi-modal data is scarcer, vision encoders saturate faster, and optimal compute allocation favors the language backbone over the vision encoder."},
  {"front": "What are the main limitations of attention mechanisms?", "back": "Quadratic O(n^2) complexity, KV cache memory explosion, lost-in-the-middle, and position encoding failures for very long sequences."},
  {"front": "What alternatives to attention are being explored?", "back": "State space models (Mamba), hybrid architectures (Jamba, Griffin), linear attention (Performer), and multi-resolution attention (MEGABYTE, LongNet)."},
  {"front": "What are the key training differences for reasoning models?", "back": "RLVR with verifiable rewards, process reward models for step-level supervision, chain-of-thought as training signal, rejection sampling, and budget forcing."},
  {"front": "What are RLHF's main failure modes and alternatives?", "back": "Reward hacking, overoptimization, distribution shift, instability, sycophancy. Alternatives: DPO (no RM), GRPO (group-based), RLVR (verifiable rewards)."},
  {"front": "What are the challenges in training and serving MoE models?", "back": "Load balancing, training instability, communication overhead, expert collapse. Serving: dynamic memory, batch formation, throughput variability."},
  {"front": "What is missing from current frontier model benchmarks?", "back": "Benchmark contamination, saturation, narrow scope, static evaluation, no process evaluation. Need dynamic, agentic, process-level, adversarial evaluation."}
]'></div>
