---
title: "State Space Models"
tags:
  - deep-learning
  - architectures
  - state-space-models
  - mamba
  - ssm
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# State Space Models

State Space Models (SSMs) offer a path beyond the $O(n^2)$ cost of transformers by processing sequences with linear-time recurrence or convolution. The selective state space mechanism in Mamba brought SSMs from niche to competitive, challenging the transformer's dominance on long-sequence tasks.

## TL;DR

Transformers read sequences by letting every word look at every other word — this is powerful but slow: if the sequence is twice as long, the computation takes four times as long. **State Space Models (SSMs)** take an alternative approach inspired by physics: instead of comparing every word to every other word, maintain a compact "state" (summary of what you've read so far) and update it one token at a time. This scales much more smoothly with sequence length. **Mamba** is the most influential SSM: it adds a trick where the state update rules change based on the current input, so the model can choose what to remember and forget (unlike older SSMs which treated all tokens the same way). As of 2025–2026, Transformers still lead on most benchmarks, but SSMs are competitive for very long sequences and actively researched.

## Intuition

Think of how you read a book. A transformer looks at every pair of words simultaneously — powerful but expensive. An SSM is more like reading left to right while maintaining a running mental summary (the state). The state compresses all past context into a fixed-size vector that gets updated at each token.

The catch: if the update rule is the same for every token (linear time-invariant), the model can't selectively attend to specific past tokens. Mamba solves this by making the update rule depend on the current input — "selective" state spaces — so the model can choose to remember or forget information dynamically.

## How It Works

### Why Attention Is $O(n^2)$

Standard self-attention computes:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **Q** (queries), **K** (keys), and **V** (values) are all n×d matrices — one row per token in the sequence of length **n**. **QKᵀ** is an n×n matrix of dot products — every token compared to every other token. Dividing by **√d_k** prevents the dot products from becoming too large. Softmax turns each row into probabilities. Multiplying by **V** produces the output. The n×n matrix is the problem: with **n = 100,000** tokens, that's 10 billion comparisons per layer, requiring ~40GB just to store the attention scores.

The $QK^\top$ matrix is $n \times n$, giving $O(n^2 d)$ compute and $O(n^2)$ memory. For a 100K-token context, this means $10^{10}$ attention scores per layer — prohibitive without specialized hardware.

### The SSM Formulation

An SSM models the sequence as a continuous-time system: a hidden state $h(t)$ evolves over time, driven by the input $x(t)$, and the output $y(t)$ reads from the state. The evolution and output are both linear:

$$h'(t) = \boldsymbol{A} h(t) + \boldsymbol{B} x(t)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Modeling room temperature as a continuous-time system. State h(t) = room temp (scalar). Input x(t) = heater power. A = -0.1 (heat loss: -10% per hour). B = 2 (heater adds 2° per unit power). At t=0: h(0)=20°C, x(0)=5. Derivative h'(0) = Ah(0) + Bx(0) = -0.1×20 + 2×5 = -2 + 10 = +8°/hr (temp rising). At t=1hr: h(1) ≈ 20+8 = 28°C. This differential equation describes smooth evolution. In SSMs: h is high-D state (512-D), A/B are matrices, x(t) is token embeddings flowing in.
The state derivative depends linearly on the current state and input; the output then reads from the state.

$$y(t) = \boldsymbol{C} h(t)$$

<!-- eli5-skip: explained in prose above -->
???+ eli5 "🧸 Explain Like I'm 5"
    The state holds the system's whole memory, and the readout picks out what matters now. The state **h(t)** accumulates everything — like the room's full thermal history. The readout matrix **C** decides which parts of that history matter for the current output; maybe you care about the average temperature, not the exact fluctuations. So **C** picks out the relevant dimensions. Together, **A**, **B**, and **C** form a complete recipe: evolve the state with **A** and **B**, then read it with **C**.
The state $h$ compresses the past, $\boldsymbol{A}$ controls how the state evolves on its own, $\boldsymbol{B}$ maps the input into the state, and $\boldsymbol{C}$ extracts the output.

For discrete tokens, discretize with step size $\Delta$. The continuous update becomes a recurrence: the new state depends on the previous state and the current input:

$$h_t = \bar{\boldsymbol{A}} h_{t-1} + \bar{\boldsymbol{B}} x_t$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Discrete tokens arrive in steps, not smooth time, so we discretize the system. The step size **Δ** controls how much each token influences the state. The discretized matrices **Ā** and **B̄** are computed from the continuous **A** and **B** using an exponential formula — essentially asking 'how much does the state evolve over one step?' The recurrence **hₜ = Āh_{t-1} + B̄xₜ** is the digital version: a new state that blends the old state (scaled by **Ā**) with the current input (scaled by **B̄**).
The discretized output equation mirrors the continuous form.

$$y_t = \boldsymbol{C} h_t$$

<!-- eli5-skip: explained in prose above -->
???+ eli5 "🧸 Explain Like I'm 5"
    The output at each step is just the readout applied to the current state. It is the readout **C** applied to **hₜ**, and the same matrix **C** is reused at every step — this is the linear time-invariant property. Because the system is linear and the parameters are shared across time, the entire sequence can be computed as a convolution, which is why SSMs can be trained in parallel like Transformers.
where $\bar{\boldsymbol{A}} = \exp(\Delta \boldsymbol{A})$ and $\bar{\boldsymbol{B}} = (\Delta \boldsymbol{A})^{-1}(\exp(\Delta \boldsymbol{A}) - I) \cdot \Delta \boldsymbol{B}$. This turns the continuous differential equation into a discrete-step update you can run on a sequence of tokens.

This is a linear recurrence — equivalent to a global convolution with kernel:

$$\bar{K} = (\boldsymbol{C}\bar{\boldsymbol{B}}, \boldsymbol{C}\bar{\boldsymbol{A}}\bar{\boldsymbol{B}}, \boldsymbol{C}\bar{\boldsymbol{A}}^2\bar{\boldsymbol{B}}, \ldots)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Because the recurrence is linear and shared in time, you can unroll it into one big convolution. The kernel **K̄** is a list of weights — **CB̄** for the first step, **CAB̄** for the second, **CA²B̄** for the third, and so on. This kernel can be applied to the entire input at once using FFT, giving O(n log n) training instead of O(n) sequential steps. That is the dual view: recurrent at inference time, convolutional at training time.
This convolution kernel enables parallel training across the entire sequence.

### S4: Structured State Spaces

S4 (Gu et al., 2022) made SSMs practical by solving two problems:

1. **Initialization**: The HiPPO matrix $\boldsymbol{A}$ initializes the state to optimally compress polynomial features of the input history
2. **Efficient computation**: The diagonal-plus-low-rank (DPLR) structure allows computing the convolution kernel in $O(n \log n)$ via FFT

```mermaid
graph LR
    A[Input x_t] --> B["Discretize: ΔA, ΔB"]
    B --> C[Recurrent State Update]
    C --> D[Output y_t]
    B --> E[FFT Convolution]
    E --> D
    style C fill:#e1f5fe
    style E fill:#e8f5e8

linkStyle default stroke:#888,stroke-width:1.5px;
```

The key insight: the recurrence and convolution are dual views of the same operation. Use the convolution view for efficient parallel training; use the recurrence view for autoregressive generation.

### Mamba: Selective State Spaces

Mamba (Gu & Dao, 2023) breaks the LTI constraint by making $\boldsymbol{B}$, $\boldsymbol{C}$, and $\Delta$ input-dependent:

$$\boldsymbol{B}_t = \text{Linear}_B(x_t), \quad \boldsymbol{C}_t = \text{Linear}_C(x_t), \quad \Delta_t = \text{softplus}(\text{Linear}_\Delta(x_t))$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Mamba throws out the one-recipe-fits-all constraint so the system can adapt per token. In a standard SSM the same recipe applies to every token, but now the mixing matrices **Bₜ** and **Cₜ** and the step size **Δₜ** are all computed from the current token **xₜ** through learned linear layers. **softplus** keeps **Δₜ** positive. This lets the model remember important tokens (a large **Δ** absorbs new input) and forget unimportant ones (a small **Δ** preserves the old state). The catch: the convolution kernel changes every step, so the **FFT** trick no longer works — Mamba uses a **parallel scan** instead.
This means:
- **No global convolution**: The kernel changes at every step, so FFT-based convolution doesn't apply
- **Hardware-aware parallel scan**: Mamba implements the selective scan using a parallel prefix scan (associative scan) on GPU, achieving $O(n)$ work with $O(\log n)$ span
- **Selective gating**: $\Delta$ controls how much of the old state to retain. Large $\Delta$ = forget old state, absorb new input. Small $\Delta$ = keep old state, ignore input.

This selectivity lets Mamba perform in-context learning tasks that LTI SSMs struggle with, such as copying, selective recall, and induction.

### S6 Block Architecture

```text
Input → Linear → Conv1d → SiLU → Selective SSM ─┐
                                                  ├→ Multiply → Linear → Output
Input → Linear → SiLU ───────────────────────────┘
```

This is analogous to the gated structure in LSTMs and GLU variants, with the SSM replacing the attention mechanism.

### Hybrid Architectures

```mermaid
graph TD
    subgraph "Jamba-style Hybrid"
        A[Input Tokens] --> B[Mamba Layer x3]
        B --> C[Attention Layer]
        C --> D[Mamba Layer x3]
        D --> E[Attention Layer]
        E --> F[Output]
    end
    subgraph "Ratio"
        G["~7:1 Mamba:Attention layers"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Jamba** (AI21, 2024) interleaves Mamba and attention layers at a roughly 7:1 ratio, with MoE on the attention layers. This captures:
- Long-range dependencies efficiently via Mamba
- Precise in-context retrieval via sparse attention
- Parameter efficiency via MoE

**Zamba** and **Falcon-Mamba** follow similar hybrid patterns.

### Comparison: Transformers vs SSMs

| Aspect | Transformers | SSMs (Mamba) |
|--------|-------------|--------------|
| **Sequence complexity** | $O(n^2)$ | $O(n)$ |
| **Memory (inference)** | $O(n)$ KV cache | $O(1)$ fixed state |
| **In-context learning** | Excellent (direct attention) | Improving, but still behind |
| **Long-range dependencies** | Limited by context window | Naturally handled |
| **Parallel training** | Fully parallel | Parallel scan |
| **Retrieval tasks** | Strong | Weaker (compressed state) |
| **Hardware utilization** | Mature (FlashAttention) | Active development |
| **Scaling laws** | Well-established | Promising, less data |

### Honest Status (2025–2026)

Attention still dominates frontier models (GPT-4, Claude, Gemini). SSMs are competitive in specific niches:

- **Long-context tasks** (>100K tokens): SSMs have an efficiency advantage
- **Streaming/real-time**: Constant-memory inference is a practical win
- **Specialized domains**: Genomics, audio, time series where long-range patterns matter

The most promising direction may be hybrids that use SSMs for most layers and attention where it matters most.

## Key Equations

### Continuous SSM

The continuous-time SSM defines how the hidden state evolves and produces output.

$$h'(t) = \boldsymbol{A} h(t) + \boldsymbol{B} x(t), \quad y(t) = \boldsymbol{C} h(t)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **h(t)** is the hidden state at continuous time **t** — a compressed memory of everything seen so far. **h′(t)** is its rate of change. **A** is the state transition matrix — how the state evolves on its own (like friction or decay). **B** maps the current input **x(t)** into the state. **C** reads out the output **y(t)** from the state. Together: the state drifts according to **A**, gets pushed by **B·x(t)**, and **C** filters out the relevant part for the output.

In practice, we discretize this continuous system for processing token sequences.

### Discretized Recurrence

After discretization, the SSM operates as a recurrent neural network.

$$h_t = \bar{\boldsymbol{A}} h_{t-1} + \bar{\boldsymbol{B}} x_t, \quad y_t = \boldsymbol{C} h_t$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **h_t** and **h_{t-1}** are the discrete hidden states at token **t** and **t−1**. **Ā** (A-bar) and **B̄** (B-bar) are the discretized versions of **A** and **B** — computed once from the continuous parameters and the step size **Δ**. **x_t** is the current input token embedding. At each step, you keep **Ā**'s fraction of the old state and add **B̄**'s fraction of the new input. **C** then extracts the output. This is O(n·d) — linear in sequence length — vs. attention's O(n²·d).

The discretization step size controls how much each token influences the state.

### Discretization (ZOH)

Zero-order hold discretization converts the continuous parameters to discrete form.

$$\bar{\boldsymbol{A}} = \exp(\Delta \boldsymbol{A}), \quad \bar{\boldsymbol{B}} = (\Delta \boldsymbol{A})^{-1}(\exp(\Delta \boldsymbol{A}) - I) \cdot \Delta \boldsymbol{B}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Zero-order hold discretization: continuous → discrete. Continuous A (512×512). Step size Δ=0.01. Matrix exponential Ā=exp(ΔA): If A has eigenvalues [−0.1, −0.2, ...], then Ā has eigenvalues [exp(−0.001), exp(−0.002), ...] ≈ [0.999, 0.998, ...]. Each dimension decays at its own rate. B̄ formula integrates the input push over Δ. Result: Ā is "state persistence per step", B̄ is "input influence per step". Mamba makes Δ learnable and input-dependent → different tokens get different Δₜ → selective forgetting.

These discrete parameters define the recurrence and convolution views.

### Global Convolution Kernel

The recurrence can be unrolled into a convolution kernel for parallel training.

$$\bar{K} = (\boldsymbol{C}\bar{\boldsymbol{B}}, \boldsymbol{C}\bar{\boldsymbol{A}}\bar{\boldsymbol{B}}, \boldsymbol{C}\bar{\boldsymbol{A}}^2\bar{\boldsymbol{B}}, \ldots, \boldsymbol{C}\bar{\boldsymbol{A}}^{n-1}\bar{\boldsymbol{B}})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The k-th element of **K̄** is **CĀ^{k−1}B̄** — the impulse response at lag **k**: "if you inject a unit input **k** steps ago, how much does it contribute to the output now?" **Ā^k** is Ā multiplied by itself **k** times, which exponentially decays for stable systems. The whole kernel **K̄** is a length-n sequence of these weights. Convolving the input with **K̄** (using FFT) is O(n log n) and parallelizable — this is how SSMs train efficiently.

Mamba's selective mechanism breaks this convolution view by making parameters input-dependent.

### Selective Scan (Mamba)

With input-dependent parameters, the SSM becomes selective but loses the convolution view.

$$h_t = \text{diag}(\bar{\boldsymbol{A}}_t) h_{t-1} + \bar{\boldsymbol{B}}_t x_t, \quad y_t = \boldsymbol{C}_t \cdot h_t$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    In standard SSMs, **Ā**, **B̄**, and **C** are fixed matrices — the same for every token. In Mamba, they become **Ā_t**, **B̄_t**, **C_t** — computed from the current input **x_t** by a small learned projection. **diag(Ā_t)** means Ā is now a diagonal matrix (one scalar per state dimension), making the state update element-wise and more efficient. This selectivity lets the model decide per-token how much to keep from the past (**Ā_t**), how much to write from the current input (**B̄_t**), and what to read out (**C_t**) — effectively learning to ignore irrelevant content.

where $\bar{\boldsymbol{A}}_t$, $\bar{\boldsymbol{B}}_t$, $\boldsymbol{C}_t$ depend on $x_t$.

## Code Implementation

### Minimal SSM Layer

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SSMLayer(nn.Module):
    """Minimal selective state space model layer (Mamba-style)."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand

        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Conv1d for local context
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, d_conv,
            padding=d_conv - 1, groups=self.d_inner
        )

        # SSM parameters (input-dependent via projection)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)

        # A parameter (log space for stability)
        A = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A))

        # D parameter (skip connection)
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def selective_scan(self, x, delta, B, C):
        """Parallel selective scan."""
        batch, d_inner, seq_len = x.shape
        d_state = B.shape[-1]

        # Discretize A
        A = -torch.exp(self.A_log)  # (d_inner, d_state)
        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, D, N)

        # Discretize B
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)  # (B, L, D, N)
        BX = deltaB * x.transpose(1, 2).unsqueeze(-1)  # (B, L, D, N)

        # Sequential scan (simplified; real Mamba uses parallel scan)
        h = torch.zeros(batch, d_inner, d_state, device=x.device)
        ys = []
        for t in range(seq_len):
            h = deltaA[:, t] * h + BX[:, t]
            y = (h * C[:, t].unsqueeze(1)).sum(-1)
            ys.append(y)
        y = torch.stack(ys, dim=1)  # (B, L, D)

        return y

    def forward(self, x):
        """x: (batch, seq_len, d_model)"""
        batch, seq_len, _ = x.shape

        # Project and split
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x_proj, z = xz.chunk(2, dim=-1)

        # Conv1d + SiLU
        x_conv = self.conv1d(x_proj.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Input-dependent SSM parameters
        x_db = self.x_proj(x_conv)  # (B, L, 2*N + 1)
        delta, B, C = x_db.split([1, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(delta)  # ensure positive

        # Selective scan
        y = self.selective_scan(x_conv.transpose(1, 2), delta, B, C)

        # Skip connection + gating
        y = y + self.D * x_conv
        y = y * F.silu(z)

        return self.out_proj(y)


# Usage
layer = SSMLayer(d_model=64, d_state=16)
x = torch.randn(2, 100, 64)
out = layer(x)  # (2, 100, 64)
print(f"Input: {x.shape}, Output: {out.shape}")
```

## Interview Angle

**What interviewers ask:**

- "What comes after transformers?" — State space models (Mamba) and hybrids are the leading alternative. They offer linear-time sequence processing and constant-memory inference. The tradeoff is weaker in-context retrieval. Hybrid architectures that combine SSMs with sparse attention layers are the most promising near-term direction.
- "When would you choose an SSM over a transformer?" — When sequence length is very long (>100K tokens), when constant-memory streaming inference is required, or when the task involves long-range pattern matching rather than precise retrieval. For tasks requiring exact in-context lookup (e.g., few-shot with many examples), transformers with attention are still superior.
- "What is the difference between S4 and Mamba?" — S4 uses linear time-invariant (LTI) dynamics — the same $\boldsymbol{A}$, $\boldsymbol{B}$, $\boldsymbol{C}$ for every token. Mamba makes $\boldsymbol{B}$, $\boldsymbol{C}$, and $\Delta$ input-dependent (selective), allowing the model to choose what to remember and forget. This breaks the FFT-based convolution but enables better in-context learning.
- "Why can't you use the convolution view for Mamba?" — Because the convolution kernel changes at every time step when the SSM parameters are input-dependent. The FFT trick requires a fixed kernel (LTI property). Mamba instead uses a parallel prefix scan for efficient GPU computation.
- "What is the HiPPO matrix?" — It's an initialization for $\boldsymbol{A}$ that makes the state optimally compress polynomial features of the input history. Without it, random initialization of $\boldsymbol{A}$ leads to poor long-range memory.
- "Explain the state size vs attention tradeoff." — SSMs compress all past context into a fixed-size state vector ($d_{\text{model}} \times d_{\text{state}}$). This is efficient but lossy — information can be forgotten. Attention has access to the full context via the KV cache but at $O(n)$ memory cost. The hybrid approach tries to get the best of both.

**What they look for:**

- Understanding of why $O(n^2)$ attention is a bottleneck for long sequences
- Knowledge of the LTI vs selective distinction (S4 vs Mamba)
- Ability to articulate the state compression tradeoff
- Honest assessment of where SSMs stand vs transformers

## Common Mistakes & Misconceptions

- **"SSMs replace transformers"**: Not yet. Attention still dominates frontier models. SSMs are competitive in specific niches, particularly long-context tasks. The most practical architectures are hybrids.
- **Confusing S4 and Mamba**: S4 is LTI (fixed parameters), enabling FFT-based convolution. Mamba is selective (input-dependent parameters), requiring a parallel scan. They share the SSM foundation but differ fundamentally in computation.
- **Thinking $O(n)$ means faster in practice**: For short sequences, transformers with FlashAttention can be faster than SSMs due to better hardware utilization. The asymptotic advantage only matters at long sequence lengths.
- **Ignoring the state compression bottleneck**: A fixed-size state cannot perfectly remember all past tokens. For tasks requiring exact retrieval of specific past information, attention is inherently superior.
- **Assuming SSMs don't need KV cache**: Mamba-style models maintain a fixed-size recurrent state, which is much smaller than a KV cache. But for hybrid architectures with attention layers, those layers still need KV caches.

## Connections

- **[Transformers](transformers.md)**: SSMs are positioned as an alternative to the transformer architecture. Hybrids combine both. The $O(n^2)$ attention cost is the primary motivation for SSM research.
- **[Attention Mechanisms](attention-mechanisms.md)**: Linear attention variants (Performer, RWKV) share the goal of reducing attention cost but approach it differently. SSMs provide a more principled framework.
- **[RNNs/LSTMs/GRUs](rnns-lstms-grus.md)**: SSMs are a modern take on recurrence. The selective scan is structurally similar to LSTM gates, but parameterized via continuous-time dynamics rather than ad-hoc gating.
- **[Context Windows](../../genai/llm-internals/context-windows.md)**: SSMs offer constant-memory inference, making them attractive for very long contexts where KV cache size becomes prohibitive.
- **[KV Cache](../../genai/llm-internals/kv-cache.md)**: The fixed state in SSMs replaces the growing KV cache in transformers, which is a key practical advantage for deployment.

## Where to go next

- Continue your journey with [Transformers](transformers.md)
- Explore [Attention Mechanisms](attention-mechanisms.md)
- See [Context Windows & Long Sequences](../../genai/llm-internals/context-windows.md)

## Knowledge Check

??? question "Why is standard self-attention O(n²) and how do SSMs reduce this?"
    Self-attention computes the dot product of every query with every key, producing an $n \times n$ attention matrix. SSMs model sequences as a recurrence over a fixed-size state, giving $O(n)$ per-token computation. The recurrence is equivalent to a convolution (for LTI systems), which can be computed in $O(n \log n)$ via FFT.

??? question "What makes Mamba 'selective' and why does it matter?"
    Mamba makes the SSM parameters $\boldsymbol{B}$, $\boldsymbol{C}$, and $\Delta$ input-dependent, so the model can dynamically choose what to remember and forget at each token. This breaks the LTI property (no more FFT convolution) but enables in-context learning tasks like selective recall and induction that LTI SSMs struggle with.

??? question "What is the HiPPO matrix and why is it important for SSMs?"
    The HiPPO (High-order Polynomial Projection Operator) matrix initializes $\boldsymbol{A}$ so that the state optimally compresses polynomial features of the input history. Without it, random initialization leads to poor long-range memory and the SSM cannot retain information over long sequences.

??? question "What are the tradeoffs of hybrid SSM-attention architectures?"
    Hybrids use SSM layers for efficient long-range processing and sparse attention layers for precise retrieval. The tradeoff: added architectural complexity, the attention layers still require KV cache, and finding the right ratio of SSM-to-attention layers is empirical. Jamba uses ~7:1 Mamba:attention ratio.

??? question "When would you pick an SSM over a transformer for production?"
    When sequence lengths exceed ~100K tokens (attention cost becomes prohibitive), when constant-memory streaming inference is required (real-time transcription, continuous monitoring), or when the task involves long-range pattern matching rather than exact retrieval of specific past tokens.

<div class="flashcard-deck" data-deck-id="state-space-models" data-cards='[
  {"front": "What is the state space representation of a sequence model?", "back": "A state space model maps an input sequence u(t) to output y(t) through a hidden state x(t) using linear differential equations: x˙ = Ax + Bu, y = Cx + Du. The matrix A governs how the state evolves over time."},
  {"front": "What key property makes structured SSMs (S4) efficient for long sequences?", "back": "S4 uses a structured parameterization of the A matrix (HiPPO framework) that captures long-range dependencies and enables the use of efficient convolution and recurrence computations, reducing complexity from O(L²) to near O(L)."},
  {"front": "How does Mamba (S6) differ from S4?", "back": "Mamba makes A, B, and C matrices input-dependent (selective), enabling content-based reasoning. It also uses a hardware-aware parallel scan algorithm that is 2-8x faster than prior SSMs by avoiding materializing the full state."},
  {"front": "What advantage do SSMs have over transformers for inference?", "back": "SSMs have constant-memory and constant-time per-token inference (stateful recurrence), while transformers require O(L) memory and compute per token due to the KV cache. This makes SSMs ideal for streaming and long-context applications."},
  {"front": "What is the selective scan mechanism in Mamba?", "back": "The selective scan makes the state transition matrices input-dependent, allowing the model to selectively remember or forget information based on content. Unlike fixed SSMs, Mamba can perform content-based reasoning like attention."},
  {"front": "When would you pick an SSM over a transformer for production?", "back": "When sequence lengths exceed ~100K tokens (attention cost becomes prohibitive), when constant-memory streaming inference is required, or when the task involves long-range pattern matching rather than exact retrieval."}
]'></div>

