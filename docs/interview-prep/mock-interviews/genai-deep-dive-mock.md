---
title: GenAI Deep-Dive Mock
tags:
  - interview-prep
  - mock-interviews
  - genai
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# GenAI Deep-Dive Mock

## TL;DR

45–60 minute GenAI deep-dive round simulation with two complete sessions: Session A (LLM Internals & Training, 6 questions) and Session B (Production & Serving, 7 questions). Each question includes expected time, model answer, depth calibration (what separates "good" from "great"), and follow-up questions. Format: Anthropic, OpenAI, Google, Meta GenAI teams.

???+ eli5 "🧸 Explain Like I'm 5"
    This mock interview is like a dress rehearsal for a play. You get a script of real questions, a model answer showing the ideal performance, and clues about what the director (interviewer) is watching for. Going through it once before the real thing turns nervousness into confidence — you've already practiced the hardest lines so they come out naturally on stage.

---

## Format Description

The GenAI deep-dive tests deep understanding of LLM architecture, training, inference, and production. You'll face 5–8 questions in 45–60 minutes, going significantly deeper than rapid-fire rounds. The interviewer expects you to explain mechanisms, not just concepts.

**Depth calibration:**
- **Good**: Correct explanation of what and how
- **Great**: Explains why, with trade-offs and limitations
- **Exceptional**: Connects to research, mentions open problems, proposes improvements

---

## Session A: LLM Internals & Training

### Q1: Walk me through the transformer architecture — what's the computational bottleneck and why?

**Expected time:** 5 minutes

**Model answer:**

The transformer has an encoder-decoder structure (or decoder-only for GPT-style models). Each layer has:
1. Multi-head self-attention: O(n²d) where n = sequence length, d = dimension
2. Feed-forward network: O(nd²)
3. Layer normalization and residual connections

**The bottleneck:** Self-attention is O(n²) in sequence length because every token attends to every other token. For n=128K tokens, that's 16B attention computations per layer. This is why long-context models are expensive.

**Why it matters:** This quadratic scaling motivates efficient attention methods (flash attention, sparse attention, linear attention) and context window limitations.

**Follow-ups:**
- How does flash attention reduce the bottleneck? (IO-aware, doesn't materialize the full n² matrix)
- What's the memory bottleneck? (KV cache grows linearly with sequence length and batch size)

### Q2: Explain the attention mechanism. What's the complexity? How do efficient attention methods address it?

**Expected time:** 5 minutes

**Model answer:**

Attention: Q, K, V matrices from input. Attention(Q,K,V) = softmax(QK^T/√d)V.

**Complexity:** QK^T is n×n (O(n²d)), softmax is O(n²), final multiply is O(n²d). Total: O(n²d).

**Efficient attention methods:**
- **Flash Attention**: Doesn't materialize the full n×n matrix. Computes attention in blocks, using GPU SRAM. Same output, less memory, faster.
- **Sparse attention**: Each token attends to a subset (local window, strided, random). O(n√n) or O(n log n).
- **Linear attention**: Approximates softmax with kernel functions. O(nd²) — linear in n but loses some expressiveness.
- **Multi-query/grouped-query attention**: Share K,V heads across Q heads. Reduces KV cache memory.

**Follow-ups:**
- When does linear attention fail? (Tasks requiring precise long-range token matching)
- How does sliding window attention work? (Local attention with fixed window, information propagates through layers)

### Q3: Describe the RLHF pipeline. What are its failure modes?

**Expected time:** 7 minutes

**Model answer:**

**Pipeline:**
1. Supervised fine-tuning (SFT) on demonstrations
2. Train reward model on human preferences (comparisons)
3. Optimize policy with PPO against reward model, with KL penalty to prevent divergence from SFT model

**Failure modes:**
- **Reward hacking**: Model learns to maximize RM score without improving actual quality (verbose, confident-sounding)
- **Sycophancy**: Agreement with user regardless of correctness
- **Mode collapse**: Narrow "safe" style, loss of diversity
- **Distribution shift**: RM trained on SFT model outputs, scoring stronger model outputs OOD
- **Overoptimization**: Too much RL training degrades quality (alignment tax curve)

**Follow-ups:**
- How does DPO avoid the reward model? (Directly optimizes on preference pairs)
- What's the KL penalty for? (Prevents policy from diverging too far from reference)
- How do you detect sycophancy? (Track agreement rates, test on controversial topics)

### Q4: What's the difference between DPO and PPO? When would you choose each?

**Expected time:** 5 minutes

**Model answer:**

**PPO**: RL algorithm that optimizes policy against a reward model. Requires training RM first, then running RL with clipping to prevent large policy updates. Complex: need RM training, value function, KL penalty.

**DPO**: Directly optimizes on preference pairs without a reward model. Loss: -log σ(β(log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x))). Simpler: just supervised learning on preferences.

**When to use:**
- **PPO**: When you need fine-grained reward signal, when you want to combine multiple reward sources, when you have compute for RL training
- **DPO**: When you have preference data, when you want simpler training, when compute is limited
- **Neither**: RLVR when you have verifiable rewards (code execution, math)

**Follow-ups:**
- What's the β parameter in DPO? (Temperature controlling deviation from reference policy)
- Why might PPO outperform DPO? (PPO can explore more, DPO is limited by preference data quality)

### Q5: How do reasoning models (o-series/R1) work? What's different about their training?

**Expected time:** 7 minutes

**Model answer:**

Reasoning models (OpenAI o-series, DeepSeek R1) use test-time compute to "think longer" on hard problems.

**Architecture:** Same transformer, but trained to generate extended reasoning chains (chain-of-thought) before producing a final answer. The reasoning tokens are hidden from the user but consume compute.

**Training differences:**
- **RL with verifiable rewards (RLVR)**: Train on math/code problems where the answer can be verified. The reward is binary: correct or not.
- **Process reward models**: Reward each reasoning step, not just the final answer.
- **Rejection sampling**: Generate many reasoning chains, keep the ones that lead to correct answers.
- **Distillation**: Train smaller models to mimic the reasoning patterns of larger reasoning models.

**Key insight:** Test-time compute scales differently than training compute. A model that "thinks longer" can solve problems that a larger model answering immediately cannot.

**Follow-ups:**
- When does test-time compute NOT help? (When the problem requires knowledge the model doesn't have)
- How do you control reasoning depth? (Budget tokens, early stopping, confidence thresholds)

### Q6: Explain mixture of experts. What are the routing challenges?

**Expected time:** 5 minutes

**Model answer:**

MoE replaces the feed-forward layer with multiple "expert" sub-networks and a router that selects which experts process each token.

**Architecture:** Router(token) → top-k experts → weighted sum of expert outputs. Typically 8-16 experts, activate 1-2 per token.

**Benefits:** More parameters without proportional compute increase. A 1T MoE model might activate only 100B parameters per token.

**Routing challenges:**
- **Load balancing**: Without constraints, router sends all tokens to a few experts ("expert collapse"). Auxiliary loss penalizes imbalanced routing.
- **Expert specialization**: Experts should specialize (syntax, semantics, domain) but don't always.
- **Communication overhead**: In distributed training, tokens must be routed to experts on different GPUs.
- **Training instability**: Router gradients are noisy; training can be unstable.

**Follow-ups:**
- How does Switch Transformer handle routing? (Top-1 routing with capacity factor)
- What happens if an expert is underutilized? (Wasted parameters, poor specialization)

---

## Session B: Production & Serving

### Q1: Your model serves 10K requests/sec. Walk me through the inference optimization stack.

**Expected time:** 7 minutes

**Model answer:**

**Stack from bottom to top:**

1. **Hardware**: GPU selection (A100/H100 for throughput, L4 for cost), memory (VRAM for model + KV cache), interconnect (NVLink for multi-GPU)
2. **Quantization**: INT8/INT4 reduces memory and increases throughput with minimal quality loss. GPTQ/AWQ for LLMs.
3. **Kernel optimization**: Flash Attention for memory-efficient attention, fused kernels for MLP, custom CUDA kernels.
4. **Batching**: Continuous batching (not static) — new requests join running batches. Dynamic batching based on SLA.
5. **KV cache**: PagedAttention (vLLM) for memory-efficient cache management. Prefix caching for shared system prompts.
6. **Model parallelism**: Tensor parallelism (split layers across GPUs), pipeline parallelism (split layers sequentially).
7. **Speculative decoding**: Small model drafts, large model verifies. 2-3× speedup for latency-sensitive workloads.
8. **Routing**: Route simple queries to smaller models, complex to larger. Model cascading.

**Follow-ups:**
- How does continuous batching differ from static batching? (New requests join mid-batch, finished requests leave)
- What's PagedAttention? (Virtual memory for KV cache, reduces fragmentation)

### Q2: Explain KV-cache. How does it affect memory? What happens with long sequences?

**Expected time:** 5 minutes

**Model answer:**

KV cache stores key and value tensors from previous tokens to avoid recomputation during autoregressive generation.

**Memory:** For a model with L layers, H heads, d_head dimension, sequence length n, batch b: KV cache = 2 × L × H × d_head × n × b × bytes_per_param. For Llama-70B with 128K context: ~40GB per sequence.

**Long sequence problems:**
- Memory explosion: KV cache can exceed model weights
- Reduced batch size: Less memory for concurrent requests
- Attention computation: O(n²) attention becomes the bottleneck

**Solutions:**
- **PagedAttention (vLLM)**: Virtual memory for KV cache, reduces fragmentation
- **KV cache quantization**: Store KV in lower precision (FP8, INT8)
- **Sliding window attention**: Only cache recent tokens
- **KV cache eviction**: Drop less important tokens (attention-based)

### Q3: RAG vs fine-tuning vs long context — when do you use each?

**Expected time:** 7 minutes

**Model answer:**

| Approach | When to Use | Trade-offs |
|---|---|---|
| RAG | Dynamic knowledge, need citations, multi-source | Retrieval latency, retrieval quality dependency |
| Fine-tuning | Style/format adaptation, domain expertise, consistent behavior | Training cost, catastrophic forgetting, stale knowledge |
| Long context | Small document set, simple retrieval, one-time analysis | Cost (O(n²) attention), context window limits, lost-in-the-middle |

**Decision framework:**
- Knowledge changes frequently → RAG
- Need consistent style/format → Fine-tune
- Documents fit in context → Long context
- Need all three → Combine (RAG + fine-tune for style, long context for complex reasoning)

**Follow-ups:**
- When does RAG fail? (When retrieval quality is poor, when the answer requires synthesis across many documents)
- When does long context fail? (When documents are too large, when attention cost is prohibitive)

### Q4: Design a guardrail system for a customer-facing LLM.

**Expected time:** 7 minutes

**Model answer:**

**Layers:**
1. **Input validation**: Classify input (benign/suspicious/malicious). Block injection attempts. Rate limiting.
2. **System prompt hardening**: Instruction hierarchy, minimize sensitive info in prompts.
3. **Model-level safety**: RLHF training for refusal behavior.
4. **Output filtering**: PII detection, content safety classification, system prompt leakage detection.
5. **Action authorization**: Confirmation gates for destructive actions.
6. **Monitoring**: Log all interactions, track attack attempts, alert on anomalies.

**For customer-facing:** Add human escalation path, fallback responses for uncertain cases, and A/B testing for guardrail thresholds (balance safety vs helpfulness).

### Q5: Explain speculative decoding. When does it help? When doesn't it?

**Expected time:** 5 minutes

**Model answer:**

Speculative decoding uses a small "draft" model to generate candidate tokens, then the large "target" model verifies them in parallel.

**How:** Draft model generates k tokens autoregressively. Target model evaluates all k tokens in one forward pass. Accept tokens where draft and target agree; reject and resample where they disagree.

**When it helps:**
- Latency-sensitive workloads (reduces wall-clock time)
- When draft model is much faster than target (e.g., 10× smaller)
- When draft and target distributions are similar (high acceptance rate)

**When it doesn't:**
- Throughput-limited (doesn't reduce total compute)
- When draft model quality is poor (low acceptance rate → wasted compute)
- When target model is already fast (small models, optimized serving)

### Q6: How would you evaluate a production RAG system?

**Expected time:** 5 minutes

**Model answer:**

**Retrieval quality:**
- Recall@k: Are relevant documents in the top-k results?
- Precision@k: Of top-k results, how many are relevant?
- MRR: Mean reciprocal rank of first relevant result

**Generation quality:**
- Faithfulness: Does the answer follow from retrieved documents?
- Relevance: Does the answer address the question?
- Completeness: Does the answer cover all aspects?

**End-to-end:**
- Task completion rate: Does the user get what they need?
- User satisfaction: Thumbs up/down, follow-up questions
- Latency: End-to-end response time

**Production:**
- Retrieval drift: Is the knowledge base stale?
- Cost per query: Total cost including retrieval and generation

### Q7: Explain quantization for LLMs. Walk me through GPTQ vs AWQ vs bitsandbytes.

**Expected time:** 5 minutes

**Model answer:**

**GPTQ**: Post-training quantization using second-order information (Hessian). Quantizes weights to INT4 using optimal brain surgeon approach. Needs calibration data. Good quality, slower quantization.

**AWQ (Activation-aware Weight Quantization)**: Identifies important weights by observing activations, not just weights. Protects important weights from quantization error. Better quality than GPTQ at same bit-width.

**bitsandbytes**: Runtime quantization using NF4 (NormalFloat4). Works with LoRA for QLoRA training. Simpler: just replace linear layers with quantized versions. Good for training, less optimized for inference.

**Comparison:**
- GPTQ: Best for inference-only INT4
- AWQ: Best quality at INT4, activation-aware
- bitsandbytes: Best for QLoRA training, simpler setup

---

## Meta-Interview Tips

- **Start with the "what", then "why", then "trade-offs"**
- **Use diagrams**: Describe architectures visually
- **Mention research**: Reference papers when relevant
- **Handle "I'm not sure" gracefully**: State your intuition, acknowledge uncertainty
- **Ask follow-up questions**: Shows depth of understanding

## Connections

- **[Transformer Architecture](../../deep-learning/architectures/transformers.md)**: Core architecture
- **[KV Cache](../../genai/llm-internals/kv-cache.md)**: Inference optimization
- **[Quantization](../../genai/inference-optimization/quantization.md)**: Model compression
- **[RLHF/DPO](../../nlp/fine-tuning/rlhf-dpo.md)**: Training mechanics
- **[Speculative Decoding](../../genai/inference-optimization/speculative-decoding.md)**: Inference optimization

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are GenAI deep dive interviews particularly challenging compared to traditional ML interviews?", "options": ["They require different programming languages", "GenAI interviews test rapidly evolving knowledge (transformers, RAG, agents, prompt engineering) where even experienced ML engineers may lack depth, requiring continuous learning and adaptation", "GenAI is easier than traditional ML", "GenAI interviews do not test fundamentals"], "correct": 1, "explanation": "GenAI deep dives are uniquely challenging because: (1) the field evolves rapidly - techniques from 6 months ago (like basic RAG) are now outdated by multi-hop reasoning and agent orchestration, (2) many experienced ML engineers have limited GenAI production experience, unlike traditional ML where fundamentals are stable, and (3) interviews test both LLM fundamentals (attention, scaling laws) and practical production patterns (cost management, evaluation, safety). You cannot rely solely on traditional ML knowledge; GenAI requires dedicated study of recent techniques."}]'></div>

<div class="flashcard-deck" data-deck-id="genai-deep-dive-mock" data-cards='[
  {"front": "What is the computational bottleneck in transformers?", "back": "Self-attention is O(n^2) in sequence length. For 128K tokens, this is 16B attention computations per layer, making long-context inference expensive."},
  {"front": "Describe the RLHF pipeline and its failure modes.", "back": "SFT on demonstrations, train reward model, optimize with PPO. Failure modes: reward hacking, sycophancy, mode collapse, distribution shift, overoptimization."},
  {"front": "What is the difference between DPO and PPO?", "back": "PPO optimizes against a reward model with RL. DPO directly optimizes on preference pairs without a reward model, simpler and more stable."},
  {"front": "How do reasoning models differ from standard LLMs?", "back": "Reasoning models use RLVR with verifiable rewards and are trained to generate extended reasoning chains. They trade test-time compute for accuracy."},
  {"front": "Explain mixture of experts and its routing challenges.", "back": "MoE replaces FFN layers with multiple experts and a router. Challenges: load balancing, expert collapse, communication overhead, training instability."},
  {"front": "What techniques optimize LLM inference at scale?", "back": "Quantization (INT8/INT4), flash attention, continuous batching, PagedAttention (vLLM), tensor/pipeline parallelism, and speculative decoding."},
  {"front": "When would you choose RAG vs fine-tuning vs long context?", "back": "RAG for dynamic knowledge, fine-tuning for style/format, long context for small document sets. Can combine all three for complex use cases."}
]'></div>
