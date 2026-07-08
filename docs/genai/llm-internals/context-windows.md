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

The context window is the maximum number of tokens an LLM can process in a single forward pass. It's determined by the model's **positional encoding** (trained positions) and **attention complexity** ($O(N^2)$ in compute and memory). Modern models push context from 2K (GPT-2) to 128K-1M+ tokens using techniques like **position interpolation**, **NTK-aware scaling**, **YaRN**, **sliding window attention**, and **Ring Attention**. However, longer context isn't always better — models suffer from **"lost in the middle"** (poor utilization of middle-context information), and **RAG** often outperforms brute-force long context for information retrieval tasks.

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

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a classroom where every student (**Q**uery) whispers to every other student (**K**ey) to figure out who to listen to. The whisper strength is **QK^T / √d_k** — a big score means "pay attention to this person." Softmax turns those scores into percentages. Then each student collects a weighted sum of everyone's notes (**V**alue) based on those percentages. The matrix **QK^T** is **N × N** — every student talks to every other student. That's why it's quadratic: doubling the class size quadruples the whispering. Dividing by **√d_k** prevents scores from growing too large as the model dimension increases.

The $QK^T$ matrix is $N \times N$, giving:
- **Compute**: $O(N^2 d)$ FLOPs
- **Memory**: $O(N^2)$ for the attention matrix (without Flash Attention)

At $N = 128K$: $N^2 = 16$ billion. This is why naive attention is impractical for long contexts.

Flash Attention reduces memory to $O(N)$ (no attention matrix materialization) but keeps the $O(N^2 d)$ compute. The compute is manageable on modern GPUs; the memory was the real bottleneck.

### Sliding Window Attention

Each layer attends only to a fixed window of $w$ tokens:

$$\text{Attn}(q_i) = \text{softmax}\left(\frac{q_i K_{[i-w:i]}^T}{\sqrt{d_k}}\right) V_{[i-w:i]}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of every student whispering to the whole class, sliding window limits each student to only the **w** students sitting nearest. The query **q_i** only compares against keys **K_{[i-w:i]}** within a window of size **w**, and collects values **V_{[i-w:i]}** from that same window. The memory drops from **N²** to **w × N** because each student only checks **w** neighbors. The trade-off: information must "hop" across layers to travel far. A token at position 1 can only reach position **w** in one layer, position **2w** in two layers, and so on — like a message passing through a chain of intermediaries.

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

???+ eli5 "🧸 Explain Like I'm 5"
    This is a simple scaling function. Take position **x** (which might be 25,000 in a 32K sequence) and multiply by **L_train / L_target** (e.g., 4K / 32K = 1/8). The result: 25,000 becomes 3,125 — a number the model has seen during training. Every position gets proportionally compressed. It's like shrinking a poster to fit a frame: all the content is there, just smaller. The catch is that positions that were once well-separated (like 100 and 200) are now closer (12.5 and 25), so the model has a harder time distinguishing near neighbors. That's why fine-tuning (~1000 steps) helps the model adapt to the denser position space.

For a model trained at $L = 4K$ extended to $L = 32K$, positions 0-32K are mapped to 0-4K. Requires ~1000 steps of fine-tuning.

**Problem**: Uniformly compresses all frequencies. High-frequency (local) information is degraded.

#### NTK-Aware Scaling

Adjust the RoPE base frequency:

$$\theta' = \theta \cdot \alpha^{d/(d-2)}, \quad \alpha = \frac{L_{\text{target}}}{L_{\text{train}}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    NTK-aware scaling is more surgical than position interpolation. Instead of uniformly compressing all positions, it boosts the base frequency **θ** by a factor **α^{d/(d-2)}**. This mostly affects high-frequency dimensions (which handle local context) while leaving low-frequency dimensions (which handle long-range relationships) nearly untouched. The exponent **d/(d-2)** makes the adjustment depend on the head dimension **d**, ensuring the scaling is proportional. The result: you can attend to 32K positions while still distinguishing tokens that are only 1 or 2 apart. It often works without any fine-tuning, though a short adaptation helps.

This extends the effective range while preserving high-frequency detail. No fine-tuning needed (but better with it).

#### YaRN (Yet another RoPE extensioN)

The most effective approach — combines:
1. **NTK scaling** for low-frequency dimensions (long-range).
2. **No scaling** for high-frequency dimensions (local).
3. **Ramp function** to blend smoothly between the two.
4. **Temperature correction** on attention logits:

$$\text{Attention} = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k} \cdot t}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    YaRN adds a temperature knob **t** to the attention formula. After scaling positions with NTK, the attention score distribution shifts — some scores become too sharp or too flat. The temperature **t = 0.1 ln(α) + 1** counteracts this: if you extended context by 8x, **t ≈ 1.21**, which slightly softens the attention distribution. Dividing the raw scores by **√d_k × t** (instead of just **√d_k**) keeps the softmax output well-calibrated. Without this correction, the model might become overconfident about nearby tokens and underconfident about distant ones — throwing off the balance between local and long-range attention.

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

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine every person in a room shaking hands with every other person. If there are **N** people, that's **N²** handshakes. Self-attention does the same thing — every token "shakes hands" (computes a score) with every other token, giving **N²** work. Flash Attention is clever: it still does **N²** work but never stores the full handshake list at once — it computes chunks on the fly and throws them away, keeping memory at **O(N)**. That's why long contexts are possible with Flash Attention even though the compute is still quadratic.

**Position interpolation scaling factor**:

$$\alpha = \frac{L_{\text{target}}}{L_{\text{train}}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a ruler that only goes up to 12 inches. You need to measure a 36-inch shelf. Position interpolation says: "just squish — call 36 inches '12 inches' by dividing every measurement by **α = 3**." Every position gets scaled down so that the new maximum **L_target** fits into the old range **L_train**. The model already learned patterns for positions 0-4K, so by compressing positions 0-32K into that same 0-4K range, the model can still recognize positional patterns — they're just denser. The trade-off is that local detail gets a bit blurry since positions that were far apart are now squeezed closer.

**YaRN temperature correction**:

$$t = 0.1 \ln(\alpha) + 1$$

???+ eli5 "🧸 Explain Like I'm 5"
    When you stretch a model's context window with position interpolation, the attention scores become slightly "off" — like tuning a guitar string tighter than normal. The temperature **t** compensates for this drift. If **α** is large (you extended context a lot), **t** grows a little, which softens the attention distribution so the model doesn't get overconfident or underconfident. The formula **0.1 ln(α) + 1** is a small, calibrated nudge: at **α = 8** (extending from 4K to 32K), **t ≈ 1.21** — just enough to keep attention well-calibrated without a full retrain.

**Sliding window effective context**:

$$L_{\text{eff}} = l \times w$$

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a game of telephone. Each person (layer) can only whisper to the **w** people directly next to them (sliding window). But after **l** rounds of whispering, the message has traveled through **l × w** people total. So even though each layer only sees a small window **w**, stacking **l** layers gives an effective reach of **L_eff = l × w**. With 32 layers and a window of 4,096 tokens, the model can theoretically "see" 131K tokens — not directly, but through层层 propagation across layers. The catch is that information can fade or distort as it hops through many layers.

**KV-cache memory at context length $N$**:

$$M_{\text{kv}} = 2 \times L \times n_{\text{kv\_heads}} \times d_{\text{head}} \times N \times b$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're keeping a notebook for every student in a class. Each student (batch **b**) has a notebook for each layer (**L**), and each notebook has **n_kv_heads** pages, each page holding **d_head** numbers for keys and another set for values (**× 2**). As the sequence grows longer (**N**), you need more pages. So the total notebook space **M_kv** is everything multiplied together: layers × heads × dimensions × sequence length × batch size. This is why long sequences with big batches eat up GPU memory — the notebook grows linearly with every axis.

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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three factors that determine a model&#39;s maximum context window?", "options": ["Vocabulary size, embedding dimension, and number of layers", "Positional encoding range, attention memory (O(N²)), and KV-cache memory", "Training data size, batch size, and learning rate", "GPU count, model size, and precision format"], "correct": 1, "explanation": "Context length is bounded by: (1) the positional encoding&#39;s trained range, (2) the O(N²) attention matrix that grows quadratically, and (3) KV-cache memory that grows linearly. Modern techniques address each: PI/YaRN for positions, Flash Attention for memory, and GQA/paged KV-cache for the cache."}, {"question": "What is the \\\"lost in the middle\\\" phenomenon?", "options": ["Models hallucinate more when the context is very long", "Models attend disproportionately to the beginning and end of context, often missing information placed in the middle", "The middle layers of a transformer contribute less to model quality", "Models lose track of conversation history after a certain number of turns"], "correct": 1, "explanation": "Empirical studies show that LLM performance on recall tasks peaks when key information is at the beginning or end of the context, dropping significantly in the middle. This is caused by attention bias toward recent tokens, recency bias in training data, and uneven positional encoding coverage."}, {"question": "When should you prefer RAG over brute-force long context?", "options": ["Always—RAG is strictly superior to long context", "When you have a large, frequently updated knowledge base, need cost efficiency, or require source attribution", "Only when the model doesn&#39;t support long context", "When you need the model to reason over the entire document holistically"], "correct": 1, "explanation": "RAG excels with large corpora, frequent updates, cost-sensitive deployments, and tasks requiring source attribution. Long context is better for document analysis requiring full-text understanding or when retrieval quality is poor. The best practice is often a hybrid approach."}, {"question": "How does YaRN extend RoPE beyond its training length?", "options": ["It adds new dimensions to the position encoding for longer positions", "It combines NTK scaling for low-frequency dimensions, no scaling for high-frequency dimensions, a ramp function to blend them, and temperature correction on attention logits", "It retrains the entire positional encoding from scratch on longer sequences", "It uses linear interpolation uniformly across all frequency dimensions like Position Interpolation"], "correct": 1, "explanation": "YaRN&#39;s key innovation is treating different frequency dimensions differently: low-frequency dimensions (responsible for long-range position) get NTK scaling, while high-frequency dimensions (responsible for local context) are preserved unchanged. A ramp function smoothly blends between the two, and temperature correction compensates for entropy changes from scaling."}, {"question": "What is the primary trade-off of sliding window attention compared to full attention?", "options": ["Sliding window attention uses more memory than full attention", "Direct attention is limited to w neighboring tokens, so long-range dependencies must propagate through layers and may lose information", "Sliding window attention cannot be used with causal masking", "Sliding window attention requires special hardware support not available on standard GPUs"], "correct": 1, "explanation": "Each layer only attends to w tokens directly, so information beyond that window must propagate through subsequent layers. While the effective context grows to l×w, this indirect propagation can lose nuanced information that direct attention would preserve. Full attention computes all pairwise relationships but at O(N²) cost."}]'></div>
