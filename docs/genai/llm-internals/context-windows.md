---
title: "Context Windows"
tags:
  - genai
  - llm-internals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Context Windows

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Positional Encodings](positional-encodings.md)
    - [KV-Cache](kv-cache.md)

## TL;DR

The **context window** is how many tokens (roughly: word-pieces) an LLM can read and reason about at once. Early models (GPT-2) could handle ~2,000 tokens (~1,500 words). Modern models support 128,000–1,000,000+ tokens. Two things limit context: (1) the model was trained on sequences up to a certain length, so it doesn't know how to handle positions beyond that; (2) the attention computation costs grow quadratically with length — double the context, four times the computation. Techniques like position interpolation and specialized attention patterns extend context without retraining. However, longer context isn't always better: models tend to ignore content in the middle of a very long context (the "lost in the middle" problem), and for retrieval tasks, searching a database (RAG) is often more accurate and cheaper than stuffing everything into the context window.

## Intuition

Think of context window as working memory. A student with a small notepad (2K tokens) can only hold a few paragraphs at once — they'll forget earlier content. A student with a whiteboard (128K tokens) can sketch out an entire chapter. But even with a huge whiteboard, humans tend to focus on what's at the top and bottom, neglecting the middle (lost-in-the-middle). And sometimes it's more efficient to look up specific facts in a textbook (RAG) than to write everything on the whiteboard.

!!! tip "Key Insight"
    Context window size is a necessary but not sufficient condition for long-context performance. A model with 128K context that attends poorly to positions 30K-90K is effectively working with a much shorter window. Always evaluate effective context utilization, not just maximum length.

## How It Works

### What Determines Context Length

Three factors set the maximum context window:

1. **Positional encoding range**: Learned embeddings have a fixed max position. RoPE can be extended but degrades beyond training length.
2. **Attention memory**: $O(N^2)$ attention matrix — at $N = 128K$, the attention matrix alone is $128K^2 \times 2 \text{ bytes} = 32$ GB per head per layer (without Flash Attention).
3. **KV-cache memory**: Grows linearly with $N$. At long contexts, it dominates GPU memory.

| Model | Context Length | Positional Encoding | Key Technique |
|-------|---------------|--------------------| --------------|
| GPT-2 | 1,024 | Learned | — |
| GPT-3 | 2,048 | Learned | — |
| LLaMA 1 | 2,048 | RoPE | — |
| LLaMA 2 | 4,096 | RoPE | — |
| Mistral 7B | 32,768 | RoPE | Sliding window |
| GPT-4 Turbo | 128,000 | Proprietary | — |
| LLaMA 3.1 | 128,000 | RoPE | PI + YaRN |
| Claude 3.5 | 200,000 | Proprietary | — |
| Gemini 1.5 Pro | 1,000,000 | Proprietary | Ring Attention |

### O(N²) vs O(N) Attention

Standard self-attention computes pairwise scores between all tokens:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a classroom where every student whispers to every other student to figure out who to pay attention to. Each student scores every other student for relevance, converts those scores to percentages via softmax, then blends together everyone's notes according to those percentages. The key cost: if there are N students, everyone talks to everyone else — N² whispers. Double the class size and the number of conversations quadruples. Scores are divided by the square root of the head size to prevent them from growing so large that softmax collapses to picking just one person.

The $QK^T$ matrix is $N \times N$, giving:
- **Compute**: $O(N^2 d)$ FLOPs
- **Memory**: $O(N^2)$ for the attention matrix (without Flash Attention)

At $N = 128K$: $N^2 = 16$ billion. This is why naive attention is impractical for long contexts.

Flash Attention reduces memory to $O(N)$ (no attention matrix materialization) but keeps the $O(N^2 d)$ compute. The compute is manageable on modern GPUs; the memory was the real bottleneck.

### Sliding Window Attention

Each layer attends only to a fixed window of $w$ tokens:

$$\text{Attn}(q_i) = \text{softmax}\left(\frac{q_i K_{[i-w:i]}^T}{\sqrt{d_k}}\right) V_{[i-w:i]}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of each student whispering to the whole class, give every student only a fixed-size window of neighbors they can consult. That caps memory at window-size × sequence-length instead of sequence-length squared. The trade-off: distant information doesn't arrive directly — it must "hop" across layers. A token can only reach its window in one layer, but after two layers it's picked up what neighbors' neighbors know, and so on. With 32 layers and a 4,096-token window, information can effectively propagate across the full 131K-token range — without the quadratic cost of full attention.

Information propagates through layers: layer $l$ sees $l \times w$ positions. With 32 layers and $w = 4096$:

$$\text{Effective context} = 32 \times 4096 = 131,072 \text{ tokens}$$

<!-- eli5-skip: notation restatement -->

**Memory**: $O(w \cdot N)$ instead of $O(N^2)$.

**Trade-off**: Direct attention is limited to $w$ tokens. Long-range dependencies must propagate through layers, which may lose information.

### Sparse Attention

Attend to a subset of positions using a fixed or learned pattern:

- **Local window**: Nearby tokens (sliding window).
- **Strided tokens**: Every $k$-th token (captures long-range structure).
- **Global tokens**: Special "anchor" tokens that attend to everything.

**Longformer** combines local + global: each token attends locally, but designated global tokens attend to the entire sequence.

**BigBird** adds random attention patterns to local + global, proven to be Turing-complete.

### Context Extension Techniques

#### Position Interpolation

Scale positions to fit within the training range:

$$f(x) = x \cdot \frac{L_{\text{train}}}{L_{\text{target}}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The model was trained on positions 0 to 4,000. If you now have 32,000 positions, divide every position by 8 so they all fit back in the 0–4,000 range the model knows. Position 32,000 becomes 4,000; position 16,000 becomes 2,000. Like shrinking a poster to fit a frame — content intact, just smaller. The catch: positions 100 and 101, which were easy to tell apart, now map to 12.5 and 12.6 — nearly the same value. The model struggles to distinguish neighboring tokens. A short fine-tuning run of about 1,000 steps helps it re-learn the denser spacing.

For a model trained at $L = 4K$ extended to $L = 32K$, positions 0-32K are mapped to 0-4K. Requires ~1000 steps of fine-tuning.

**Problem**: Uniformly compresses all frequencies. High-frequency (local) information is degraded.

#### NTK-Aware Scaling

Adjust the RoPE base frequency:

$$\theta' = \theta \cdot \alpha^{d/(d-2)}, \quad \alpha = \frac{L_{\text{target}}}{L_{\text{train}}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Position Interpolation squishes all positions equally — but that blurs nearby tokens. NTK-aware scaling is smarter: it slows the rotation clocks non-uniformly. The high-frequency clock dimensions (which track local, neighboring relationships) are left nearly alone. The low-frequency dimensions (which track where you are in the document at a coarse scale) get stretched to cover the longer context. Result: you can tell "this word" from "the very next word" (local precision preserved) while the model gains reach over a much longer sequence. Often works without fine-tuning at all.

This extends the effective range while preserving high-frequency detail. No fine-tuning needed (but better with it).

#### YaRN (Yet another RoPE extensioN)

The most effective approach — combines:
1. **NTK scaling** for low-frequency dimensions (long-range).
2. **No scaling** for high-frequency dimensions (local).
3. **Ramp function** to blend smoothly between the two.
4. **Temperature correction** on attention logits:

$$\text{Attention} = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k} \cdot t}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    After stretching the position encoding to cover a longer context, the attention score distribution shifts — scores become sharper or flatter than the model expects. A temperature correction factor compensates: stretching the context 8× gives a factor of about 1.21, which slightly softens the attention distribution. It's applied by dividing attention scores by a slightly larger number than usual. Without this correction, the model can over-focus on nearby tokens and under-weight distant ones — unbalancing the local versus long-range attention the model learned during training.

where $t = 0.1 \ln(\alpha) + 1$ compensates for the entropy change from scaling.

### Mamba, RWKV, and Hyena (Linear Attention Alternatives)

These architectures replace $O(N^2)$ attention with $O(N)$ alternatives:

**Mamba** (State Space Model):
- Processes tokens sequentially using a state space model: $h_t = \bar{A} h_{t-1} + \bar{B} x_t$, $y_t = C h_t$.
- Selective state spaces: input-dependent $\bar{A}, \bar{B}$ (like attention, but causal only).
- $O(N)$ compute and memory. No KV-cache needed.

**RWKV** (Receptance Weighted Key Value):
- Combines RNN-style recurrence with attention-like mechanisms.
- Linear complexity: $O(N)$ per token.
- Can be parallelized for training (like Transformers) but runs as RNN for inference.

**Hyena**:
- Uses long convolutions (via FFT) instead of attention.
- Subquadratic: $O(N \log N)$.
- Attention-like expressiveness with convolution-like efficiency.

**Trade-offs**: Linear attention models struggle with tasks requiring precise in-context retrieval (e.g., "find the 47th number in this list"). They're better for tasks with smooth, distributed context requirements.

### Lost-in-the-Middle

LLMs attend poorly to information in the middle of long contexts:

```mermaid
graph LR
    A["Beginning: High Attention"] --> B["Middle: Low Attention"] --> C["End: High Attention"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Experiment** (Liu et al., 2023): Place a key fact at different positions in a long context. Performance peaks when the fact is at the beginning or end, dropping significantly in the middle.

**Causes**:
- Attention patterns are biased toward recent tokens (causal masking).
- Training data has recency bias.
- Positional encodings may not uniformly represent all positions.

**Mitigations**:
- Place important information at the beginning or end of the context.
- Use explicit markers or section headers.
- RAG to retrieve and place relevant info at the start.

### RAG vs Long Context

| Aspect | RAG | Long Context |
|--------|-----|-------------|
| Information access | Targeted retrieval | Brute-force full text |
| Latency | Retrieval + short prompt | Long prefill (slow) |
| Cost | Low (short prompts) | High (per-token pricing) |
| Precision | Depends on retrieval quality | Model must find info in context |
| Scalability | Scales to any corpus size | Limited by context window |
| Lost-in-middle | No (relevant chunks at start) | Yes |

**When to use RAG**: Large knowledge bases, frequent updates, cost-sensitive, need source attribution.

**When to use long context**: Document analysis (need full doc), multi-document reasoning, tasks requiring global understanding, when retrieval quality is poor.

**Hybrid**: Use RAG to retrieve relevant chunks, then place them at the beginning of a long context window with the full document also included.

## Key Equations

**Attention complexity**:

$$\text{FLOPs} = O(N^2 d), \quad \text{Memory} = O(N^2) \text{ (standard)}, \quad O(N) \text{ (Flash)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    If N people each shake hands with every other person in the room, that's N² handshakes. Self-attention does the same thing: every token scores every other token. The N² compute is unavoidable — you need every pair-wise comparison. What Flash Attention eliminates is the N² *storage*: instead of writing all those scores to slow GPU memory (HBM) and reading them back, it computes scores in small tiles that fit in fast on-chip memory (SRAM) and discards them immediately. Same math, much less slow-memory traffic — that's what makes long contexts feasible even though the fundamental computation is still quadratic.

**Position interpolation scaling factor**:

$$\alpha = \frac{L_{\text{target}}}{L_{\text{train}}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The model's ruler only goes to 4,000 but you need to measure 32,000. So you shrink everything: divide every position by the extension ratio (32,000 ÷ 4,000 = 8) so the full new range fits onto the old ruler. Position 32,000 becomes 4,000; position 1,000 becomes 125. The model already understands the 0–4,000 range so it can still reason about positional relationships — they're just denser now. The trade-off: positions that were far apart get squeezed close together, making it harder to distinguish nearby tokens from each other.

**YaRN temperature correction**:

$$t = 0.1 \ln(\alpha) + 1$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Stretching the context throws the attention score distribution slightly out of tune — like a guitar string that's been tightened past its target pitch. The temperature correction is a small calibrated nudge that brings it back. Extending 4× adds a factor of about 1.14; extending 8× adds about 1.21. You apply this by dividing attention scores by a slightly larger number than normal, softening the distribution just enough so the model doesn't over-focus on nearby tokens. Small correction, but without it long-range performance degrades noticeably.

**Sliding window effective context**:

$$L_{\text{eff}} = l \times w$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A telephone chain: each person can only pass a message to neighbors within a fixed reach. After one round, information travels one hop. After two rounds, two hops. After many rounds, a message can travel far even though no single person passed it directly. That's how sliding window attention achieves long effective context: each layer looks at a local window, but stacking many layers propagates information across the full sequence. With 32 layers and a 4,096-token window, the model can effectively "see" 131,000 tokens — not directly, but through this layered relay chain. The catch: information can weaken or distort as it hops many layers.

**KV-cache memory at context length $N$**:

$$M_{\text{kv}} = 2 \times L \times n_{\text{kv heads}} \times d_{\text{head}} \times N \times b$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The KV cache is a growing notebook: one entry per token, per key-value group, per layer. Multiply: number of layers × number of key-value groups per layer × head vector size × number of tokens processed × bytes per number × 2 (for keys and values). Every new token adds an entry across every layer and every group simultaneously. That's why long sequences with large batches run out of GPU memory fast — the notebook grows linearly in every dimension at once, and there's no shortcut around it.

## Code Implementation

### Position Interpolation

```python
import torch

def position_interpolation(positions: torch.Tensor, alpha: float) -> torch.Tensor:
    """Scale positions for context extension."""
    return positions / alpha

def apply_rope_with_pi(x, positions, theta_base=10000.0, alpha=1.0):
    """Apply RoPE with position interpolation."""
    scaled_positions = position_interpolation(positions.float(), alpha)
    # ... standard RoPE with scaled_positions ...
    return apply_rope(x, scaled_positions, theta_base)

# Extend from 4K to 32K context
alpha = 32768 / 4096  # = 8
positions = torch.arange(32768)
scaled = position_interpolation(positions, alpha)  # Maps 0-32K to 0-4K
```

### YaRN Scaling

```python
import torch
import math

def yarn_rope(x, positions, theta_base=10000.0, alpha=8.0, d=128):
    """Apply YaRN-scaled RoPE."""
    # Compute dimension-dependent scaling
    i = torch.arange(0, d, 2, device=x.device, dtype=torch.float32)
    freq = theta_base ** (-i / d)

    # Ramp function: blend between scaled and unscaled
    low_freq = theta_base ** (-torch.arange(0, d // 4, device=x.device) / d)
    high_freq = theta_base ** (-torch.arange(d // 4, d // 2, device=x.device) / d)

    # Smooth ramp
    ramp = torch.clamp(
        (i / (d // 2) - 0.0) / (1.0 - 0.0), 0, 1
    )

    # Blend: high-freq unchanged, low-freq scaled
    scaled_freq = freq / alpha
    blended_freq = freq * (1 - ramp) + scaled_freq * ramp

    # Temperature correction
    temperature = 0.1 * math.log(alpha) + 1.0

    # Apply standard RoPE with blended frequencies
    angles = positions.unsqueeze(1).float() * blended_freq.unsqueeze(0)
    cos, sin = angles.cos(), angles.sin()

    # ... rotation logic same as standard RoPE ...
    return x, temperature

# Usage
alpha = 128000 / 4096  # Extend to 128K from 4K training
positions = torch.arange(128000)
```

### Lost-in-the-Middle Evaluation

```python
def evaluate_position_bias(model, tokenizer, fact: str, context_template: str, positions: list[int]):
    """Evaluate model's ability to recall facts at different positions."""
    results = {}

    for pos in positions:
        # Insert fact at position `pos` in a long context
        context = build_context_with_fact(context_template, fact, position=pos)

        # Ask the model to recall the fact
        prompt = f"{context}\n\nWhat is the specific fact mentioned about X?"
        response = generate(model, tokenizer, prompt)

        # Score response
        score = compute_recall_score(response, fact)
        results[pos] = score

    return results  # Typically: high at start/end, low in middle
```

## Interview Angle

- **"What determines a model's context length?"** — Three factors: positional encoding range, attention memory ($O(N^2)$), and KV-cache memory. Modern techniques address each: PI/YaRN for positions, Flash Attention for memory, GQA/paged KV-cache for cache.
- **"Explain the lost-in-the-middle phenomenon."** — LLMs attend disproportionately to the beginning and end of the context. Information placed in the middle is often missed. This is shown empirically by varying the position of key facts in long contexts.
- **"When would you use RAG vs long context?"** — RAG for large, frequently updated knowledge bases where cost matters. Long context for document analysis requiring full-text understanding, or when retrieval quality is poor. Best practice: hybrid — RAG to place relevant chunks at the start of a long context.

## Common Follow-Up Questions

- **Q: How do you evaluate if a model actually uses its full context window?**
  A: Needle-in-a-haystack tests (place a fact at various depths and positions), multi-document QA with varying document positions, and perplexity analysis at different context lengths.

- **Q: Why don't we just always use 1M+ context?**
  A: Cost (quadratic attention, linear KV-cache), latency (long prefill), and quality (lost-in-the-middle). Shorter, targeted context often outperforms brute-force long context.

- **Q: Can Mamba replace Transformers for long context?**
  A: Not yet for all tasks. Mamba excels at long-range dependency tasks and has linear scaling, but struggles with precise in-context retrieval (finding exact information at specific positions). Hybrid architectures (Jamba = Mamba + Transformer layers) show promise.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Assuming context window = effective context. A 128K model may only effectively use 32K-64K of context before quality degrades. Always test effective utilization.
    - **Mistake:** Putting critical information only in the middle of the context. Place it at the beginning or end for reliable retrieval.
    - **Mistake:** Thinking longer context eliminates the need for RAG. RAG is more cost-effective and often more accurate for retrieval tasks. Long context is for tasks requiring holistic document understanding.
    - **Mistake:** Ignoring position interpolation fine-tuning. PI without fine-tuning significantly degrades performance. Even ~1000 steps of adaptation makes a large difference.

## Connections

- **→ [Positional Encodings](positional-encodings.md)**: Context extension techniques (PI, NTK, YaRN) modify positional encodings. The positional encoding scheme determines how far you can extend.
- **→ [Attention Variants](attention-variants.md)**: Flash Attention enables long context by eliminating $O(N^2)$ memory. Sliding window trades global attention for constant memory. Ring Attention distributes context across GPUs.
- **→ [KV-Cache](kv-cache.md)**: KV-cache is the memory bottleneck for long contexts. Compression and paging techniques enable practical long-context serving.
- **→ [Mixture of Experts](mixture-of-experts.md)**: MoE doesn't directly affect context length, but combined with long context, it enables models that are both knowledge-rich (MoE) and context-rich (long window).
- **→ [Cache-Augmented Generation](../rag/cache-augmented-generation.md)**: Long context as a RAG alternative — CAG preloads the corpus into the context window and skips retrieval entirely.
- **→ [Long Context Engineering](../inference-optimization/long-context-engineering.md)**: Production engineering for million-token context — position encoding extensions, lost-in-the-middle mitigation, and infrastructure strategies.
- **→ [Memory & State](../agentic-systems/memory-and-state.md)**: Agent memory architectures extend context management beyond the fixed window, using compaction, retrieval, and hierarchical storage.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three factors that determine a model&#39;s maximum context window?", "options": ["Vocabulary size, embedding dimension, and number of layers", "Positional encoding range, attention memory (O(N²)), and KV-cache memory", "Training data size, batch size, and learning rate", "GPU count, model size, and precision format"], "correct": 1, "explanation": "Context length is bounded by: (1) the positional encoding&#39;s trained range, (2) the O(N²) attention matrix that grows quadratically, and (3) KV-cache memory that grows linearly. Modern techniques address each: PI/YaRN for positions, Flash Attention for memory, and GQA/paged KV-cache for the cache."}, {"question": "What is the \\\"lost in the middle\\\" phenomenon?", "options": ["Models hallucinate more when the context is very long", "Models attend disproportionately to the beginning and end of context, often missing information placed in the middle", "The middle layers of a transformer contribute less to model quality", "Models lose track of conversation history after a certain number of turns"], "correct": 1, "explanation": "Empirical studies show that LLM performance on recall tasks peaks when key information is at the beginning or end of the context, dropping significantly in the middle. This is caused by attention bias toward recent tokens, recency bias in training data, and uneven positional encoding coverage."}, {"question": "When should you prefer RAG over brute-force long context?", "options": ["Always—RAG is strictly superior to long context", "When you have a large, frequently updated knowledge base, need cost efficiency, or require source attribution", "Only when the model doesn&#39;t support long context", "When you need the model to reason over the entire document holistically"], "correct": 1, "explanation": "RAG excels with large corpora, frequent updates, cost-sensitive deployments, and tasks requiring source attribution. Long context is better for document analysis requiring full-text understanding or when retrieval quality is poor. The best practice is often a hybrid approach."}, {"question": "How does YaRN extend RoPE beyond its training length?", "options": ["It adds new dimensions to the position encoding for longer positions", "It combines NTK scaling for low-frequency dimensions, no scaling for high-frequency dimensions, a ramp function to blend them, and temperature correction on attention logits", "It retrains the entire positional encoding from scratch on longer sequences", "It uses linear interpolation uniformly across all frequency dimensions like Position Interpolation"], "correct": 1, "explanation": "YaRN&#39;s key innovation is treating different frequency dimensions differently: low-frequency dimensions (responsible for long-range position) get NTK scaling, while high-frequency dimensions (responsible for local context) are preserved unchanged. A ramp function smoothly blends between the two, and temperature correction compensates for entropy changes from scaling."}, {"question": "What is the primary trade-off of sliding window attention compared to full attention?", "options": ["Sliding window attention uses more memory than full attention", "Direct attention is limited to w neighboring tokens, so long-range dependencies must propagate through layers and may lose information", "Sliding window attention cannot be used with causal masking", "Sliding window attention requires special hardware support not available on standard GPUs"], "correct": 1, "explanation": "Each layer only attends to w tokens directly, so information beyond that window must propagate through subsequent layers. While the effective context grows to l×w, this indirect propagation can lose nuanced information that direct attention would preserve. Full attention computes all pairwise relationships but at O(N²) cost."}]'></div>

<div class="flashcard-deck" data-deck-id="context-windows" data-cards='[
  {"front": "What three factors bound a model&#39;s context window?", "back": "Positional encoding range, O(N^2) attention memory, and linear KV-cache memory. PI/YaRN, Flash Attention, and GQA address each respectively."},
  {"front": "What is the lost-in-the-middle phenomenon?", "back": "LLMs attend disproportionately to the beginning and end of context, often missing information placed in the middle. Performance on recall tasks drops significantly for middle-positioned facts."},
  {"front": "When should you prefer RAG over long context?", "back": "RAG excels for large, frequently updated knowledge bases and cost-sensitive deployments. Long context is better for holistic document understanding or when retrieval quality is poor."},
  {"front": "How does YaRN extend RoPE differently from Position Interpolation?", "back": "YaRN treats frequencies differently: low frequencies get NTK scaling for range extension, high frequencies are preserved for local detail. PI uniformly compresses all frequencies."},
  {"front": "What is the trade-off of sliding window attention?", "back": "Direct attention is limited to w tokens per layer. Long-range dependencies must propagate through layers indirectly, potentially losing nuanced information."},
  {"front": "Why should you not assume context window equals effective context?", "back": "A 128K model may only effectively use 32K-64K before quality degrades. Needle-in-a-haystack tests reveal actual effective utilization."}
]'></div>

