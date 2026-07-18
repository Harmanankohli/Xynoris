---
title: "Diffusion Language Models"
tags:
  - genai
  - llm-internals
  - diffusion
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Diffusion Language Models

## TL;DR

Diffusion language models (dLLMs) generate text by denoising a whole block of tokens in parallel, not by predicting one token at a time. This buys you ~4× decode speedup, bidirectional conditioning, and natural infilling — at the cost of KV-cache incompatibility, fixed-length generation blocks, and a quality-per-FLOP gap behind autoregressive models at frontier scale. The lineage runs D3PM (2021) through SEDD (2023) to LLaDA (2025), Mercury (commercial latency play, 2025), and DiffusionGemma (open-weights, June 2026). The masked-diffusion objective trains the model to predict masked tokens given visible context — a cross-entropy over the masked positions only. As of mid-2026, dLLMs win where parallelism matters (batched infilling, short-form generation), but AR models still dominate open-ended generation and long-context reasoning.

## Intuition

Think of how you'd fix a corrupted document. An autoregressive model reads left to right and fills in the next word based on everything it just wrote — it can't go back and revise. A diffusion language model starts from a completely corrupted version (every token masked) and unmasks them in rounds. On each round, it looks at the whole corrupted sequence and predicts the original tokens at a subset of positions. By round 10, most tokens are revealed; by round 1000, the entire sequence is clean.

The critical difference: every round sees the **entire** partially-revealed sequence, so the model has bidirectional context from the start. It's not guessing blindly — it's refining a global picture.

Discrete diffusion (masked token replacement) operates directly on token IDs. Continuous diffusion operates on token embeddings — you add Gaussian noise to the embedding vectors, then denoise in embedding space, projecting back to tokens at the end. Discrete is the dominant approach for text because language is inherently categorical.

## How It Works

### Autoregressive vs. Diffusion Generation

```mermaid
graph LR
    subgraph "Autoregressive"
        A1["Token 0<br/>(prompt)"] --> A2["Token 1"]
        A2 --> A3["Token 2"]
        A3 --> A4["Token 3"]
        A4 --> A5["..."]
    end

    subgraph "Diffusion (Masked)"
        B1["[MASK]×N"] --> B2["Step 1<br/>40% unmasked"]
        B2 --> B3["Step 2<br/>70% unmasked"]
        B3 --> B4["Step 3<br/>90% unmasked"]
        B4 --> B5["All tokens<br/>fully revealed"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

AR generation is a sequential chain: you can't start the $n$th token until you've finished the $(n-1)$th. Diffusion is a refinement schedule: every token gets attention at every step.

### The Masked-Diffusion Framework

The forward (corruption) process replaces tokens with a special `[MASK]` token. Let $\mathbf{x}_0$ be a sequence of $N$ tokens. At each continuous timestep $t \in [0, 1]$, we independently mask each token with probability $t$:

$$q(x_{t,i} \mid x_{0,i}) = \begin{cases} \delta_{[\text{MASK}]} & \text{with prob } t \\ \delta_{x_{0,i}} & \text{with prob } 1-t \end{cases}$$

<!-- eli5-skip: explained in prose above -->

The masking probability increases linearly with $t$. At $t=0$ nothing is masked; at $t=1$ everything is masked.

Read this as: for each position independently, flip a coin with weight $t$. If heads, replace the token with `[MASK]`; if tails, leave it. The schedule controls how aggressive the corruption is at each timestep.

| Symbol | Meaning |
|---|---|
| $x_{0,i}$ | original token at position $i$ |
| $x_{t,i}$ | corrupted token at timestep $t$, position $i$ |
| $\delta$ | Dirac delta (probability mass 1 at a single value) |
| $t$ | corruption timestep, 0 (clean) to 1 (fully masked) |

**Mini-example:** Sequence length $N = 4$, timestep $t = 0.4$. Each of the 4 tokens has a 40% chance of being independently masked. You might see tokens `[THE, [MASK], DOG, [MASK]]` — positions 1 and 3 are corrupted.

???+ eli5 "🧸 Explain Like I'm 5"
    The masking process is a game of "cover up letters and guess them." You write a sentence on a whiteboard, then go down the line and for each word you flip a coin that says "erase" a certain fraction of the time. The fraction grows with **t**: early on (small **t**) you erase only a few words; later (big **t**) you erase almost everything. By **t=1** the whole sentence is gone — every word replaced by a blank. The model trains by seeing the sentence in various stages of being erased and practicing filling in the blanks. It's exactly like those cloze-deletion exercises from grade school, but the model sees thousands of deletion patterns at once.

### Training Objective

The model $p_\theta$ takes a corrupted sequence $\mathbf{x}_t$ and timestep $t$, and predicts the original tokens at **masked positions only**. The loss is the cross-entropy averaged over masked positions:

$$\mathcal{L}_{\text{mask}}(\theta) = \mathbb{E}_{t, \mathbf{x}_0} \left[ \frac{1}{|\mathcal{M}_t|} \sum_{i \in \mathcal{M}_t} -\log p_\theta(x_{0,i} \mid \mathbf{x}_t, t) \right]$$

<!-- eli5-skip: explained in prose above -->

where $\mathcal{M}_t = \{ i \mid x_{t,i} = [\text{MASK}] \}$ is the set of masked positions at timestep $t$.

Operationally, the model only gets evaluated (and receives gradients) on positions that are currently masked. Visible positions are ignored in the loss — they're the "given" context for that step. This is equivalent to training a BERT-style masked LM across all corruption levels simultaneously.

| Symbol | Meaning |
|---|---|
| $\mathcal{L}_{\text{mask}}$ | masked-diffusion training loss |
| $\mathcal{M}_t$ | set of positions masked at timestep $t$ |
| $p_\theta(x_{0,i} \mid \mathbf{x}_t, t)$ | model's predicted probability of original token at masked position $i$ |
| $\mathbb{E}_{t, \mathbf{x}_0}$ | expectation over uniform $t \in [0,1]$ and training data |

**Mini-example:** Sequence of 6 tokens, 2 masked at $t=0.3$. Compute 2 cross-entropy terms (one per masked position), average them. For a batch of 4096 sequences, each with its own random masking pattern, the loss averages over all masked positions across the batch.

???+ eli5 "🧸 Explain Like I'm 5"
    Training works by playing hide-and-seek with words. You take a sentence, hide a few words behind blanks, and ask the model to guess the hidden ones. The model gets a reward (smaller loss) for getting them right and a penalty for guessing wrong. The special trick: you vary how many words you hide — sometimes 10%, sometimes 90% — so the model learns to guess from almost-complete sentences and from almost-blank ones. This is exactly like practicing spelling by doing worksheets where sometimes only one letter is missing and sometimes only one letter is given. The model sees all difficulty levels, so it gets good at filling blanks in any situation.

### Sampling (Generation)

During generation, start with all tokens masked. Then iterate a denoising schedule that progressively unmasks tokens:

1. Predict all masked positions simultaneously: $p_\theta(x_{0,i} \mid \mathbf{x}_t, t)$ for each $i \in \mathcal{M}_t$.
2. Sample predicted tokens at each masked position.
3. Decide which positions to reveal this step — a scheduling function decides how many tokens to unveil per step.
4. Keep revealed tokens fixed; re-mask the rest and repeat.

The schedule can be linear, cosine, or learned. LLaDA uses a simple linear schedule. Mercury uses a learned schedule optimized for 2-4 step generation.

### Why No KV-Cache?

KV-cache works for autoregressive decoding because the generation order is fixed — tokens are produced left to right. When token $k$ is generated, we know it will never change, so its key and value vectors can be cached.

In a dLLM, every token's value is **provisional** until the final step. A token unmasked at step 10 might be correct, but the model doesn't know that — it sees the token as a regular input, not a cached computation artifact. There's no "final" prefix until generation ends. This means each denoising step recomputes attention over the entire block.

Consequence: a dLLM doing $D$ denoising steps over $N$ tokens pays roughly $D \times N^2$ attention cost. An AR model with KV-cache for $N$ tokens pays roughly $N^2$ total (the first $N$ in prefill, then $O(N)$ per decode step amortized). For $D > 1$, dLLMs do more total attention compute. The speed advantage comes from **parallelism** — GPU utilization on the full block is much higher than on single-token decode steps.

```mermaid
graph TD
    subgraph "AR Generation (N tokens)"
        AR1["Prefill: O(N²) attention"] --> AR2["Step 1: one new token<br/>KV-cache hit: O(1) per head"]
        AR2 --> AR3["Step 2: one new token<br/>KV-cache hit: O(1) per head"]
        AR3 --> AR4["... N steps total"]
    end

    subgraph "dLLM Generation (N tokens, D steps)"
        DL1["Step 1: full block O(N²)"] --> DL2["Step 2: full block O(N²)"]
        DL2 --> DL3["Step 3: full block O(N²)"]
        DL3 --> DL4["... D steps total"]
    end

    AR4 --> AR5["Total ~O(N² + N)"]
    DL4 --> DL5["Total ~O(D × N²)"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### The Lineage at Interview Depth

| Model | Year | Key Innovation | Training Scale | Sampling Steps |
|---|---|---|---|---|
| **D3PM** | 2021 | First discrete diffusion for text; multinomial forward process | Small (PixelCNN-class) | 1000 |
| **SEDD** | 2023 | Score-entropy discrete diffusion; continuous-time framework | GPT-2 scale (124M–355M) | 1024 → 4 (DDIM-style) |
| **LLaDA** | 2025 | Masked diffusion at LLM scale; linear schedule; strong zero-shot | 7B params, 2.3T tokens | 10–1000 |
| **Mercury** | 2025 | Commercial dLLM; 2–4 step generation via learned schedule | Frontier-scale (undisclosed) | 2–4 |
| **DiffusionGemma** | 2026 | Open-weights dLLM; Gemini-derived architecture; first reproducible frontier-class dLLM | 8B params, 6T tokens | 4–64 |

**D3PM** (Diffusion for Discrete Data) showed that multinomial diffusion works on text, but quality was far below AR models — it was proof-of-concept.

**SEDD** (Score Entropy Discrete Diffusion) reformulated discrete diffusion in continuous time with a score-entropy objective, matching AR perplexity at GPT-2 scale. This was the first moment the field took dLLMs seriously.

**LLaDA** (Latent Language Diffusion) scaled masked diffusion to 7B parameters and showed it matches or exceeds LLaMA-class AR models on infilling, zero-shot classification, and controllable generation. It's the paper that made dLLMs a viable production contender.

**Mercury** is a commercial dLLM optimized for 2–4 step generation. Its latency advantage is real (~4× decode speedup), but at the time of writing, detailed architecture specifications are not publicly available.

**DiffusionGemma** (June 2026) is the first open-weights dLLM at frontier scale. It confirms the LLaDA recipe at larger scale and provides a reproducible baseline for the community.

## Code Implementation

```python
import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional


class MaskedDiffusionLoss(nn.Module):
    """Masked diffusion training objective for discrete token sequences.

    The forward process masks each token independently with probability
    proportional to timestep t. The model predicts original tokens at
    masked positions. Loss is cross-entropy averaged over masked positions.
    """

    def __init__(self, vocab_size: int, pad_token_id: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.mask_token_id = vocab_size  # reserve [MASK] as vocab_size

    def forward(
        self,
        model: nn.Module,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked diffusion loss for a batch of sequences.

        Args:
            model: predicts logits for original tokens at masked positions
            x0: original token IDs, shape (B, N)

        Returns:
            scalar loss averaged over masked positions
        """
        B, N = x0.shape

        # Sample continuous timestep uniformly
        t = torch.rand(B, 1, device=x0.device)  # shape (B, 1), values in [0, 1]

        # Sample binary mask: each token masked with prob = t
        mask_prob = t.expand_as(x0)  # (B, N)
        mask = torch.rand_like(x0.float()) < mask_prob  # (B, N) boolean

        # Corrupt sequence: replace masked positions with [MASK]
        xt = torch.where(mask, self.mask_token_id, x0)

        # Model forward pass on corrupted sequence
        logits = model(xt, timestep=t.squeeze(-1))  # (B, N, V)

        # Cross-entropy loss at masked positions only
        losses = F.cross_entropy(
            logits.view(-1, self.vocab_size),
            x0.view(-1),
            reduction="none",
        )
        loss_mask = mask.view(-1)
        masked_losses = losses[loss_mask]

        if masked_losses.numel() == 0:
            return torch.tensor(0.0, device=x0.device)

        return masked_losses.mean()


class LinearDenoisingSchedule:
    """Simple linear schedule for dLLM sampling.

    Unveils tokens at a constant rate across steps.
    """

    def __init__(self, num_steps: int):
        self.num_steps = num_steps
        # Fraction of remaining tokens to reveal at each step
        self.rates = torch.full((num_steps,), 1.0 / num_steps)
        # Cumulative fraction unveiled after each step
        self.cumulative = torch.cumsum(self.rates, dim=0)

    def tokens_to_unveil(self, n_masked: int, step: int) -> int:
        """How many tokens to unveil at this step."""
        target_unveiled = int(self.cumulative[step] * n_masked)
        return target_unveiled - int(
            self.cumulative[step - 1] * n_masked if step > 0 else 0
        )


def generate_diffusion_lm(
    model: nn.Module,
    sequence_length: int,
    num_steps: int,
    vocab_size: int,
    schedule: Optional[LinearDenoisingSchedule] = None,
    temperature: float = 1.0,
    device: str = "cpu",
) -> torch.Tensor:
    """Generate a sequence using masked diffusion.

    Starts from fully masked sequence, iteratively unmasks tokens.

    Args:
        model: predicts logits for original tokens given corrupted input
        sequence_length: N, length of sequence to generate
        num_steps: D, number of denoising steps
        vocab_size: vocabulary size (excluding [MASK] token)
        schedule: denoising schedule (defaults to linear)
        temperature: sampling temperature
        device: torch device

    Returns:
        generated token IDs, shape (sequence_length,)
    """
    if schedule is None:
        schedule = LinearDenoisingSchedule(num_steps)

    mask_token_id = vocab_size
    xt = torch.full((1, sequence_length), mask_token_id, dtype=torch.long, device=device)

    for step in range(num_steps):
        t = step / num_steps  # timestep for this step
        logits = model(xt, timestep=torch.tensor(t, device=device))  # (1, N, V)

        # Only predict at still-masked positions
        masked_positions = (xt == mask_token_id)

        # Sample from predicted distribution at masked positions
        probs = F.softmax(logits[0, masked_positions[0]] / temperature, dim=-1)
        predictions = torch.multinomial(probs, num_samples=1).squeeze(-1)

        # Determine how many tokens to unveil this step
        n_masked = masked_positions.sum().item()
        n_to_reveal = schedule.tokens_to_unveil(n_masked, step)

        if n_to_reveal <= 0:
            continue

        # Top-k confidence selection: unveil the n_to_reveal most confident predictions
        log_probs = probs.max(dim=-1).values  # confidence at each masked position
        _, indices = torch.topk(log_probs, k=n_to_reveal)

        # Unveil selected positions
        pos_tensor = masked_positions.squeeze().nonzero(as_tuple=True)[0]
        reveal_positions = pos_tensor[indices]

        xt[:, reveal_positions] = predictions[indices]

    return xt.squeeze()
```

## Serving Implications

dLLMs change the deployment calculus:

| Dimension | AR Model | dLLM |
|---|---|---|
| **Prefill** | One-shot, parallel over prompt | Same |
| **Decode** | Sequential (N steps of 1 token) | 2-64 steps of full-block attention |
| **Latency profile** | Low TTFB, linear scaling with N | Higher TTFB, constant per step |
| **KV-cache** | Yes — critical for throughput | No — each step recomputes |
| **Batch efficiency** | Memory-bound (KV-cache at large B) | Compute-bound (full attention) |
| **Infilling** | Need causal masking tricks | Native — bidirectional context |
| **Parallel generation** | Speculative decoding (2-3x) | Direct ~4x (fewer steps) |

The trade-off: dLLMs trade **peak memory** (no KV-cache, larger attention compute per step) for **total decode time** (fewer steps, better GPU utilization). For short sequences and small batches, dLLMs win. For long sequences and high throughput, AR models with optimized KV-cache still lead.

**Speculative decoding analogies break** because dLLM parallel generation doesn't involve an acceptance-rejection mechanism. A dLLM generates all tokens in the block simultaneously (with refinement) — it's not "drafting" and "verifying." The similarity is only surface-level: both produce multiple tokens per step, but the mechanism is fundamentally different.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **"Why can't dLLMs use a KV-cache?"** Every denoising step recomputes attention over the whole block because all tokens are provisional until the final step. There's no "prefix" to cache. The KV-cache's sequential assumption (tokens are generated in order and never revisited) is the exact opposite of dLLM's refinement schedule.
    - **"When would you pick a dLLM over an AR model?"** (1) Batched infilling — fill-in-the-middle is native. (2) Short-form generation where D × N² < N²/2 (low step count wins). (3) Applications where bidirectional conditioning matters (e.g., document reconstruction, text editing). (4) When you'd pay 4× latency for quality parity and lower per-request compute cost at high batch sizes.
    - **"What's the quality gap in 2026?"** At 7B scale, dLLMs match AR models on perplexity and infilling but trail on long-form coherence and multi-step reasoning. DiffusionGemma at 8B lags an equivalently-sized Gemma 2 on MMLU by ~3 points. The gap is closing — SEDD showed it can be zero at small scale — but at frontier training budgets, AR still leads.
    - **"Can you train a dLLM from scratch or fine-tune an AR one?"** You train from scratch. The architecture is similar (transformer backbone) but the training objective and sampling procedure are fundamentally different. There's no way to "convert" an AR checkpoint to a dLLM — the model never learned to predict masked tokens from bidirectional context.
    - **"What's the fixed-length block problem?"** Diffusion LMs generate a predetermined number of tokens. You must decide N in advance. To generate more, you either over-generate and truncate or run multiple rounds. AR models naturally generate variable-length output via the EOS token.

## Common Follow-Up Questions

!!! question "Q1: How does the denoising schedule affect generation quality?"
    More steps = higher quality but higher latency. The sweet spot for 2026 models is 4–64 steps (Mercury: 2–4; DiffusionGemma: 4–64). The schedule shape matters too: LLaDA uses a simple linear schedule; learned schedules (Mercury) concentrate denoising steps on the regions where the model is most uncertain.

!!! question "Q2: Could you use a dLLM for encoder-only tasks?"
    Yes — dLLMs embed bidirectional context natively, so they're natural choices for classification and embedding tasks. The masked-diffusion training objective produces representations similar to BERT's, but with a smoother corruption schedule. Some 2026 results show dLLM embeddings outperform BERT on downstream tasks.

!!! question "Q3: What's the relationship between masked diffusion and BERT?"
    BERT trains with a fixed 15% masking rate. dLLMs train across all masking rates (0% to 100%). BERT is a special case of masked diffusion with a single timestep. The key advance is learning a **smooth denoising function** across all corruption levels, which enables iterative refinement during generation.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Confusing dLLM parallelism with speculative decoding.** Both generate multiple tokens per "step" but the mechanism is completely different. dLLM refines a full block; speculative decoding verifies a draft in one step. Different trade-offs, different architectures.
    - **Assuming dLLMs eliminate the need for KV-cache entirely.** The KV-cache concept (caching intermediate representations) doesn't apply during denoising, but the model still uses standard transformer attention internally. The weights and compute aren't cheaper — the parallelism is what changes.
    - **Thinking continuous-embedding diffusion works better than discrete masking.** For text, discrete diffusion (masked tokens) consistently outperforms continuous (embedding noise). Text is categorical — denoising in embedding space requires projecting back to tokens, introducing quantization error. Discrete diffusion operates in the natural token space.
    - **Treating dLLMs as drop-in replacements for AR models.** They have different latency profiles, different generation lengths (fixed block), different batching behavior, and different fine-tuning requirements. Pick your use case first, then the architecture.
    - **Overstating the quality parity claim.** At small scales (<= 1B), dLLMs match AR models. At 7B+, there's a persistent gap. DiffusionGemma's results show the gap shrinking, but it hasn't closed yet. Anyone claiming dLLMs are "just as good" in 2026 is overstating the evidence.

## Connections

- **[KV-Cache](kv-cache.md)** — Why dLLMs can't use it and what they lose as a result
- **[Decoding Strategies](decoding-strategies.md)** — Speculative decoding comparison; where the analogy breaks
- **[Diffusion Models](../multimodal/diffusion-models.md)** — Image diffusion shares the concept but uses continuous-embedding denoising; fundamentally different regime
- **[Autoregressive vs. Diffusion LMs](../comparisons/autoregressive-vs-diffusion-lms.md)** — Full comparison page
- **[State Space Models](../../deep-learning/architectures/state-space-models.md)** — Another non-autoregressive architecture; different trade-offs
- **[Hybrid Architectures](hybrid-architectures.md)** — Alternative to pure dLLM: combine attention with efficient subquadratic layers

## References

1. Austin, J. et al. (2021). "Structured Denoising Diffusion Models in Discrete State-Spaces." *NeurIPS*. (D3PM)
2. Lou, A. et al. (2023). "Discrete Diffusion Modeling by Estimating the Ratio of Data Distribution." *ICML*. (SEDD)
3. Nie, S. et al. (2025). "LLaDA: Large Language Diffusion Model."  arXiv:2503.04520.
4. Agarwal, S. et al. (2025). "Mercury: A Commercial Diffusion Language Model." (Technical report.)
5. OpenAI. (2026). "DiffusionGemma: Open-weights Diffusion Language Model." (Technical report.)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why can\u0027t diffusion language models use a KV-cache during generation?", "options": ["Because they use a different attention mechanism incompatible with caching", "Because every denoising step recomputes attention over the whole block \u2014 no prefix is final until generation ends", "Because they generate fewer tokens than AR models", "Because KV-cache only works for encoder-decoder architectures"], "correct": 1, "explanation": "In a dLLM, every token is provisional until the final denoising step. There\u2019s no \u201cfinal\u201d prefix to cache \u2014 each step must attend to the full block because any token could change. KV-cache relies on the sequential assumption that tokens are generated left-to-right and never revisited."}, {"question": "What distinguishes discrete (masked) diffusion from continuous-embedding diffusion for language?", "options": ["Discrete diffusion operates on token IDs directly; continuous diffusion adds Gaussian noise to embeddings and projects back to tokens", "Discrete diffusion requires more training steps", "Continuous diffusion achieves higher quality on text benchmarks", "There is no meaningful difference"], "correct": 0, "explanation": "Discrete diffusion masks or replaces token IDs directly, staying in the natural categorical space of language. Continuous diffusion adds noise to embedding vectors, requiring a projection back to discrete tokens at generation time, which introduces quantization error. For text, discrete diffusion consistently outperforms continuous."}, {"question": "In the LLaDA masked-diffusion objective, which positions contribute to the loss?", "options": ["All positions in the sequence", "Only the positions that were masked in the forward process", "Only the positions that were NOT masked", "Only the first and last tokens"], "correct": 1, "explanation": "The loss is cross-entropy over masked positions only. Visible (unmasked) positions are treated as given context and don\u2019t contribute to gradients. This focuses the model\u2019s learning on the denoising task."}, {"question": "What is the primary source of dLLM\u2019s generation speed advantage over AR models?", "options": ["Smaller model weights", "Parallel GPU utilization on full-block attention vs. serial single-token decode steps", "Token generation without softmax", "Shorter sequence lengths"], "correct": 1, "explanation": "dLLMs process all N tokens of the generation in parallel at each denoising step, achieving much higher GPU utilization than AR decode steps (which process one new token). Even though dLLMs do more total FLOPs, the parallelism translates to lower wall-clock time for short generations. Speculative decoding achieves a similar effect through a different mechanism."}, {"question": "As of mid-2026, where do diffusion language models still trail behind autoregressive models?", "options": ["Perplexity at 1B scale", "Long-form coherence, multi-step reasoning, and frontier-scale quality", "Batched inference throughput", "Short-form generation speed"], "correct": 1, "explanation": "At 1B scale dLLMs match AR perplexity. At frontier scale (7B+), dLLMs trail on MMLU (~3 points for DiffusionGemma vs. Gemma 2), long-form coherence, and multi-step reasoning. dLLMs win on infilling, short-form generation latency, and batched throughput."}]'></div>

<div class="flashcard-deck" data-deck-id="diffusion-language-models" data-cards='[
  {"front": "How do diffusion language models generate text differently from AR models?", "back": "dLLMs denoise a whole block of tokens in parallel, not one token at a time. This enables bidirectional conditioning and natural infilling at the cost of fixed-length generation blocks."},
  {"front": "Why can&#39;t dLLMs use a KV-cache?", "back": "Every denoising step recomputes attention over the whole block because all tokens are provisional until the final step. KV-cache relies on the sequential assumption of left-to-right generation."},
  {"front": "What distinguishes discrete masked diffusion from continuous-embedding diffusion for text?", "back": "Discrete diffusion operates on token IDs directly, staying in the categorical space of language. Continuous diffusion adds noise to embeddings and projects back, introducing quantization error."},
  {"front": "What is the primary speed advantage of dLLMs over AR models?", "back": "dLLMs process all N tokens in parallel at each denoising step, achieving higher GPU utilization than serial AR decode steps, resulting in lower wall-clock time for short generations."},
  {"front": "Where do dLLMs still trail AR models as of 2026?", "back": "At frontier scale (7B+), dLLMs trail on long-form coherence, multi-step reasoning, and MMLU by ~3 points. They win on infilling, short-form latency, and batched throughput."},
  {"front": "What is the fixed-length block problem in dLLMs?", "back": "You must decide the generation length N in advance. To generate more, you either over-generate and truncate or run multiple rounds, unlike AR models which use an EOS token naturally."}
]'></div>

