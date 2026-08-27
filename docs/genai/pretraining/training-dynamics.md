---
title: "Training Dynamics"
tags:
  - genai
  - pretraining
  - scaling-laws
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Training Dynamics

## TL;DR

Training dynamics govern how loss, gradients, and model internals evolve during pre-training. **Loss curves** follow predictable patterns with occasional spikes; **learning rate schedules** (warmup + cosine decay) are critical for stability. **Scaling laws** quantify the relationship between parameters, data, and loss — **compute-optimal training** balances the two, while **inference-optimal training** favors smaller models on more data. Training instabilities at scale require mitigations like gradient clipping, μP, QK-norm, and Z-loss.

## Intuition

Training an LLM is like tuning a massive orchestra. Each musician (parameter) needs to adjust their pitch (weight) in harmony with thousands of others. The conductor (optimizer) uses a learning rate to control how aggressively musicians adjust. Too aggressive (high LR) and the orchestra descends into chaos (divergence). Too conservative (low LR) and progress stalls. The warmup period is like the orchestra warming up before a performance — everyone starts at the same tempo before the conductor gradually increases the pace.

Loss spikes are like a musician playing a wrong note loudly — the optimizer overcorrects, destabilizing others. Gradient clipping is the safety net: "no single musician can play more than X times louder than average."

## How It Works

```mermaid
stateDiagram-v2
    [*] --> Warmup: Initialization
    Warmup --> RapidDecay: Loss drops fast
    RapidDecay --> SteadyDecay: Power-law regime
    SteadyDecay --> Plateau: Slow convergence
    Plateau --> LossSpike: Numerical instability
    LossSpike --> SteadyDecay: Gradient clipping
    Plateau --> Convergence: Training complete
    Convergence --> [*]: Model ready
```

### Loss Curves

A typical pre-training loss curve has three distinct phases:

```mermaid
graph LR
    subgraph "Phase 1: Rapid decrease"
        A["Warmup\n(loss drops fast)"]
    end
    subgraph "Phase 2: Steady decay"
        B["Main training\n(power-law decrease)"]
    end
    subgraph "Phase 3: Plateau"
        C["Convergence\n(slow improvement)"]
    end
    A --> B --> C
    style A fill:#d0ffd0
    style B fill:#e0f0ff
    style C fill:#ffe0e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Normal loss curve characteristics:**
- **Steep initial drop** (first 1-5% of training): The model learns basic token distributions (common words, punctuation patterns)
- **Power-law decay** (middle 80%): Loss decreases as $\propto C^{-\alpha}$ where $C$ is compute and $\alpha \approx 0.05$
- **Diminishing returns** (final 15%): Each incremental improvement requires more compute than the last

**Loss spikes:**
- Sudden increases in loss that recover within 50-200 steps
- **Causes**: Bad data batches (corrupted text, sudden domain shift), learning rate too high, gradient explosion, numerical instability in attention softmax
- **Mitigation**: Skip the bad batch, reduce LR temporarily, increase gradient clipping, or restart from a recent checkpoint

!!! info "Rule of Thumb"
    If a loss spike recovers within 100 steps, it's normal — the model self-corrects. If it doesn't recover, the training run may be corrupted and you should revert to a checkpoint before the spike.

### Learning Rate Schedule

The standard schedule is **warmup + cosine decay**:

```mermaid
graph LR
    A["LR=0"] --> B["Linear warmup\n(1-5K steps)"]
    B --> C["Peak LR"]
    C --> D["Cosine decay\n(rest of training)"]
    D --> E["Min LR\n(~10% of peak)"]
    style B fill:#d0ffd0
    style C fill:#ffe0e0
    style D fill:#e0f0ff

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Warmup** (typically 1-5K steps):
- Linearly increase LR from 0 to peak
- At the start, weights are random → gradients are noisy and large
- A high initial LR would cause divergence
- Warmup lets the optimizer estimate gradient statistics before taking large steps

**Cosine decay:**
- After warmup, decay LR following a cosine curve:

$$\eta_t = \eta_{\text{min}} + \frac{1}{2}(\eta_{\text{max}} - \eta_{\text{min}})\left(1 + \cos\left(\frac{t - T_w}{T - T_w}\pi\right)\right)$$


where $\eta_{\text{max}}$ is peak LR, $\eta_{\text{min}}$ is minimum LR (typically $\eta_{\text{max}}/10$), $T_w$ is warmup steps, and $T$ is total steps.

???+ eli5 "🧸 Explain Like I'm 5"
    Think of the learning rate as how big a step the model takes each time it updates its weights. Early in training, weights are random and gradients are noisy, so you start with tiny steps and ramp up gradually — that's the warmup phase (first ~2,000 steps). After hitting the peak learning rate, you let it coast down on a smooth cosine curve rather than cutting it abruptly. A minimum floor (usually 10% of peak) keeps the model taking at least small steps until the very end. Large steps early = rapid rough learning; tiny steps late = careful fine-tuning without overshooting.

**Why cosine over linear decay?** Cosine spends more time at higher LRs in the middle of training (where most learning happens) and decays faster near the end. Empirically matches the loss curve's shape better than linear decay.

**Typical hyperparameters (70B model):**
- Peak LR: $1.5 \times 10^{-4}$
- Min LR: $1.5 \times 10^{-5}$ (10% of peak)
- Warmup: 2000 steps
- Batch size: 4M tokens (ramped up during warmup)

### Gradient Clipping

Gradient clipping prevents individual large gradients from destabilizing training.

**Global norm clipping:**

$$\hat{g} = g \cdot \frac{\text{max norm}}{\max(\|g\|, \text{max norm})}$$


where $\|g\|$ is the global gradient norm (across all parameters and all GPUs). If $\|g\| \leq \text{max norm}$, gradients are unchanged. Otherwise, they're scaled down proportionally.

???+ eli5 "🧸 Explain Like I'm 5"
    Gradient clipping is a safety valve: it limits how large a single training update can be. Picture an orchestra where each musician adjusts volume based on feedback, but occasionally one hits a wrong note and cranks all the way up. The limiter kicks in: if the total gradient vector's length exceeds a threshold, every component gets scaled down proportionally so the whole update fits under the limit. When the gradient is already small, nothing changes. When it's dangerously large, everything shrinks together by the same factor. This stops one bad batch from overwriting hours of training progress.

**Typical threshold:** 1.0 (standard for most LLM training). Some models use 0.5 or 2.0.

**When clipping activates:**
- Rarely during stable training (< 5% of steps)
- Frequently during instabilities (> 50% of steps during a spike)
- A useful diagnostic: if clipping activates on >20% of steps consistently, something is wrong

### Training Instability

Common causes and mitigations:

| Symptom | Likely Cause | Mitigation |
|---------|-------------|------------|
| Loss spikes every ~1000 steps | Bad data batches | Better data filtering, skip corrupted batches |
| Sudden NaN/Inf gradients | Numerical overflow in attention softmax | QK-norm, Z-loss, BF16 range |
| Gradual loss increase | Learning rate too high | Reduce peak LR, longer warmup |
| Loss plateaus early | Learning rate too low | Increase peak LR, check data quality |
| Loss diverges after LR change | LR schedule mismatch | Use μP for transfer from smaller model |

### μP (Maximal Update Parametrization)

Standard hyperparameters (learning rate, initialization scale) that work for a small model don't transfer to larger models — you need to retune for each size. μP solves this by defining a parameterization where optimal hyperparameters *transfer* from a small proxy model to the full model.

**Core idea:** Adjust the initialization scale and learning rate scaling for each layer based on width $d$ so that the feature learning regime is preserved:

| Parameter | Standard (SP) | μP |
|-----------|--------------|-----|
| Init scale (hidden layers) | $\mathcal{O}(1/d)$ | $\mathcal{O}(1/d)$ |
| Init scale (output layer) | $\mathcal{O}(1/d)$ | $\mathcal{O}(1)$ |
| LR (hidden layers) | $\eta$ | $\eta$ |
| LR (embedding) | $\eta$ | $\eta / d$ |
| LR (output) | $\eta$ | $\eta / d$ |

**Practical impact:** Train a 1B model with a hyperparameter sweep, then apply the same hyperparameters to a 70B model — they transfer. Used by Cerebras, some internal Meta training runs.

### QK-Norm

Attention logits $q^T k / \sqrt{d_k}$ can grow large, causing softmax to saturate and gradients to vanish. QK-norm normalizes queries and keys before computing attention:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{\text{norm}(Q) \cdot \text{norm}(K)^T}{\sqrt{d_k}}\right)V$$


where norm is typically RMSNorm or L2 normalization. This keeps attention logits in a stable range regardless of the magnitude of $Q$ and $K$.

**Used by:** Gemma, Chameleon, some DeepSeek variants. Becoming standard for models >7B.

### Z-loss

An auxiliary loss that penalizes large logit magnitudes:

$$\mathcal{L}_z = \alpha \cdot \log^2\left(\sum_i \exp(z_i)\right)$$


where $z_i$ are the output logits and $\alpha$ is a small coefficient (typically $10^{-4}$). This encourages the model to keep logits small, preventing the softmax from saturating and the cross-entropy loss from becoming numerically unstable.

???+ eli5 "🧸 Explain Like I'm 5"
    Z-loss limits how extreme the model's raw prediction scores (logits) can get. When one word's score is astronomically high relative to others, softmax collapses to near-certain confidence — which is unstable during training. Z-loss adds a tiny penalty that grows when any logit gets too large, nudging the model to keep scores in a reasonable range. The coefficient is very small (0.0001), so it barely affects what the model learns — it just prevents the softmax distribution from collapsing into single-token overconfidence that can cascade into training instability.

**Used by:** PaLM, UL2. Adding Z-loss increased training stability significantly in PaLM's 540B training run.

### Scaling Laws

Scaling laws describe how model performance (loss) improves with compute, parameters, and data.

**Kaplan et al. (2020) — OpenAI's scaling laws:**

$$L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}, \quad L(D) = \left(\frac{D_c}{D}\right)^{\alpha_D}, \quad L(C) = \left(\frac{C_c}{C}\right)^{\alpha_C}$$


where $N$ is parameters, $D$ is dataset size (tokens), $C$ is compute (FLOPs), and $\alpha_N \approx 0.076$, $\alpha_D \approx 0.095$, $\alpha_C \approx 0.050$.

???+ eli5 "🧸 Explain Like I'm 5"
    Scaling laws describe how predictably model quality improves as you invest more resources. Three levers: number of parameters (bigger brain), amount of training data (more textbooks), and total compute (study time). Each follows a power-law curve — doubling any one of them drops loss by a consistent fraction. The key insight is that the relationship is predictable enough to extrapolate: researchers can measure a small model's behavior and accurately predict how much better a model 10× larger would be, before spending the compute to train it. This lets teams decide whether to scale parameters, data, or both.

**Kaplan's conclusion:** For a fixed compute budget, scale parameters more than data. A 10× compute increase should go mostly to bigger models.

**Chinchilla (Hoffmann et al., 2022) — DeepMind's correction:**

$$N_{\text{opt}} \propto C^{0.5}, \quad D_{\text{opt}} \propto C^{0.5}$$


**Chinchilla's conclusion:** Parameters and data should scale *equally*. The optimal model for a given compute budget has 20× fewer parameters than Kaplan suggested but is trained on 20× more data.

???+ eli5 "🧸 Explain Like I'm 5"
    Chinchilla's insight: spend your compute budget equally on model size and training data. The earlier "Kaplan" rule said spend mostly on bigger models — 90% brain, 10% textbooks. DeepMind showed this was wrong: the 50/50 split beats it. For a given compute budget, you get optimal performance by training a smaller model on more data, not a giant model on less. The practical upshot: a 70B model trained on 1.4 trillion tokens (20 tokens per parameter) beats a 280B model trained on 300B tokens at the same compute cost.

| Model | Params | Tokens | Tokens/Param | Regime |
|-------|--------|--------|-------------|--------|
| Gopher (280B) | 280B | 300B | ~1 | Undertrained (Kaplan) |
| Chinchilla (70B) | 70B | 1.4T | 20 | Compute-optimal |
| LLaMA 2 70B | 70B | 2T | 29 | Slightly overtrained |
| LLaMA 3 8B | 8B | 15T | 1875 | Heavily overtrained |
| DeepSeek-V3 | 671B | 14.8T | 22 | Near compute-optimal |

### Compute-Optimal vs Inference-Optimal

**Compute-optimal** (Chinchilla): Minimize training loss per FLOP. This gives the best model *during training*.

**Inference-optimal**: Minimize total cost including inference. Since inference costs dominate for deployed models (millions of queries per day), it's often better to:

1. Train a **smaller** model (cheaper to serve)
2. On **much more** data (compensates for fewer parameters)
3. Beyond the Chinchilla-optimal point (overtrain)

**The "Chinchilla tax":** A compute-optimal 70B model needs 1.4T tokens. But if you're deploying it, the inference cost of a 70B model is ~10× that of a 7B model. Training the 7B model on 15T tokens (LLaMA 3 approach) gives competitive quality at 10× lower inference cost.

### Emergent Abilities

Some capabilities appear only at sufficient scale — they're absent in smaller models and then suddenly present above a threshold.

**Examples:**
- **Chain-of-thought reasoning**: Works poorly below ~60B parameters, dramatically improves above
- **Arithmetic**: Multi-digit addition jumps from near-random to near-perfect around 13B parameters
- **Code generation**: Meaningful code synthesis requires ~7B+ parameters

**Controversy:** Schaeffer et al. (2023) argue that "emergence" may be a metric artifact — using continuous metrics (Brier score) instead of discrete accuracy shows smooth, predictable improvement without jumps. The debate continues, but the practical observation holds: certain task performances improve nonlinearly with scale.

**Implications for training:** You can't evaluate whether a model will have a capability by testing a smaller version. Training a frontier model requires committing significant compute before knowing if emergent behaviors will appear.

## Key Equations

**Cosine learning rate schedule:**

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{\pi t}{T}\right)\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


The cosine schedule starts with a high learning rate, decays smoothly, and provides a natural annealing effect during training.

**Gradient clipping:**

$$\hat{g} = \begin{cases} g & \text{if } \|g\| \leq \lambda \\ \frac{\lambda}{\|g\|} g & \text{if } \|g\| > \lambda \end{cases}$$


**Chinchilla scaling law (IsoFLOP approach):**

$$L(N, D) = \frac{A}{N^\alpha} + \frac{B}{D^\beta} + E$$


where $A, B, E, \alpha, \beta$ are fitted constants. $E \approx 1.69$ is the irreducible loss (entropy of natural text). The optimal allocation for compute budget $C = 6ND$:

$$N_{\text{opt}} = G \cdot \left(\frac{C}{6}\right)^a, \quad D_{\text{opt}} = G^{-1} \cdot \left(\frac{C}{6}\right)^b$$

???+ eli5 "🧸 Explain Like I'm 5"
    The cosine schedule η_t = η_min + ½(η_max−η_min)(1+cos(πt/T)) starts high and sweeps down
    smoothly to η_min over T total steps, following the shape of a cosine curve from 0 to π.
    High learning rate early lets the model make large, exploratory updates; low rate late lets
    it fine-tune precisely. Gradient clipping ĝ = g if ‖g‖≤λ else (λ/‖g‖)·g rescales any
    gradient that exceeds length λ — preventing rare explosive gradients from blowing up weights.
    The Chinchilla law L(N,D) = A/N^α + B/D^β + E separates loss into capacity gap + data gap
    + floor. N_opt and D_opt both scale as C^0.5 — meaning each doubling of compute should be
    split equally between more parameters and more tokens.

with $a \approx 0.5$, $b \approx 0.5$, and $G \approx 0.94$.

**Z-loss:**

$$\mathcal{L}_z = \alpha \cdot \left(\log \sum_i e^{z_i}\right)^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    Z-loss penalizes the log-sum-exp of the raw logits: log Σ eᶻⁱ is the log-normalizer of
    the softmax. If the logits drift very large, this log-normalizer grows, which makes the
    softmax numerically unstable (overflow in exp). Squaring it and scaling by α turns it into
    a soft push toward keeping logits small. It's an auxiliary regularizer added to the main
    cross-entropy loss — α is tiny (like 1e-4) so it barely affects accuracy but prevents the
    "runaway logit" instability pattern seen in large-scale training.

This auxiliary loss keeps the logits well-behaved for stable training.

## Code Implementation

### Cosine Learning Rate Scheduler

```python
import math

class CosineWarmupScheduler:
    def __init__(self, optimizer, peak_lr, min_lr, warmup_steps, total_steps):
        self.optimizer = optimizer
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

    def step(self, current_step):
        if current_step < self.warmup_steps:
            # Linear warmup
            lr = self.peak_lr * (current_step / self.warmup_steps)
        else:
            # Cosine decay
            progress = (current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr = self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr

# Usage
optimizer = torch.optim.AdamW(model.parameters(), lr=0, weight_decay=0.1)
scheduler = CosineWarmupScheduler(
    optimizer, peak_lr=3e-4, min_lr=3e-5,
    warmup_steps=2000, total_steps=100_000
)

for step in range(total_steps):
    loss = train_step(model, optimizer, batch)
    lr = scheduler.step(step)
```

### Gradient Clipping

```python
def train_step_with_clipping(model, optimizer, batch, max_norm=1.0):
    """Training step with global gradient clipping."""
    loss = compute_loss(model, batch)
    loss.backward()

    # Compute global gradient norm
    total_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=max_norm
    )

    # Diagnostic: how often is clipping active?
    clipping_ratio = (total_norm > max_norm).float().item() if isinstance(total_norm, torch.Tensor) else float(total_norm > max_norm)

    optimizer.step()
    optimizer.zero_grad()

    return loss.item(), total_norm.item()
```

### Z-loss Implementation

```python
import torch
import torch.nn.functional as F

def compute_loss_with_z_loss(logits, labels, z_loss_coeff=1e-4):
    """Cross-entropy loss with Z-loss regularization."""
    # Standard cross-entropy
    ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))

    # Z-loss: penalize large logit magnitudes
    log_sum_exp = torch.logsumexp(logits, dim=-1)  # (batch, seq_len)
    z_loss = z_loss_coeff * (log_sum_exp ** 2).mean()

    return ce_loss + z_loss
```

### Scaling Law Estimation

```python
import numpy as np
from scipy.optimize import curve_fit

def chinchilla_loss(params, N, D):
    """Chinchilla scaling law: L(N,D) = A/N^alpha + B/D^beta + E."""
    A, alpha, B, beta, E = params
    return A / (N ** alpha) + B / (D ** beta) + E

def fit_scaling_law(train_results):
    """Fit Chinchilla scaling law from (params, tokens, loss) triples."""
    N = np.array([r['params'] for r in train_results])
    D = np.array([r['tokens'] for r in train_results])
    L = np.array([r['loss'] for r in train_results])

    popt, _ = curve_fit(
        chinchilla_loss, (N, D), L,
        p0=[400, 0.34, 400, 0.28, 1.7],  # initial guess
        bounds=([0, 0, 0, 0, 1.0], [np.inf, 1, np.inf, 1, 2.0]),
    )
    return popt  # A, alpha, B, beta, E

def compute_optimal_allocation(compute_budget, fitted_params):
    """Given C FLOPs, find optimal N and D."""
    A, alpha, B, beta, E = fitted_params
    # From Chinchilla: N_opt ∝ C^0.5, D_opt ∝ C^0.5
    # Solve numerically (simplified)
    G = (A * alpha / (B * beta)) ** (1 / (alpha + beta))
    N_opt = G * (compute_budget / 6) ** (alpha / (alpha + beta))
    D_opt = (compute_budget / 6) / N_opt
    return N_opt, D_opt
```

## Interview Angle

- **"What's the difference between compute-optimal and inference-optimal?"** — Compute-optimal (Chinchilla) minimizes training loss per FLOP by balancing parameters and tokens equally. Inference-optimal uses a smaller model trained much longer, because inference cost (per query) scales with model size but is amortized over millions of queries. LLaMA 3 8B trained on 15T tokens is inference-optimal, not compute-optimal.
- **"Why do loss spikes happen and should you worry?"** — Caused by bad data batches, learning rate instability, or numerical overflow. If they recover within ~100 steps, they're benign. If they persist, revert to a pre-spike checkpoint. Mitigations: gradient clipping, QK-norm, Z-loss, better data filtering.
- **"Explain the Chinchilla scaling law."** — For a fixed compute budget, the optimal model allocates compute equally between parameters and tokens: $N \propto C^{0.5}$ and $D \propto C^{0.5}$. Kaplan's earlier law over-invested in parameters. Chinchilla showed that most models (including GPT-3) were undertrained on data.
- **"What is μP and why does it matter?"** — Maximal Update Parametrization ensures that hyperparameters (learning rate, initialization) tuned on a small model transfer to larger models. Without μP, you need a full hyperparameter sweep at each scale, which is prohibitively expensive for 70B+ models.

## Common Follow-Up Questions

- **Q: How do you know when to stop training?**
  A: When the loss on a held-out validation set stops improving, or when the compute cost of further improvement exceeds the value (diminishing returns). Scaling laws can predict this: fit the loss curve early and extrapolate to estimate the loss at the target token count.

- **Q: Why does warmup help?**
  A: At initialization, gradients are noisy and biased. A high learning rate amplifies this noise, causing the optimizer to take wild steps. Warmup lets the Adam optimizer accumulate accurate first and second moment estimates before using large learning rates. Without warmup, loss often spikes and diverges in the first few hundred steps.

- **Q: What's the relationship between batch size and learning rate?**
  A: Linear scaling rule: if you double batch size, double the learning rate. This holds approximately up to a critical batch size (which depends on the loss landscape curvature). Beyond the critical batch size, linear scaling breaks and you get diminishing returns from larger batches.

- **Q: Are emergent abilities real or a measurement artifact?**
  A: The debate is ongoing. Schaeffer et al. showed that using continuous metrics eliminates many apparent "jumps." But practically, certain capabilities (complex reasoning, instruction following) do require minimum model sizes to work at all. The truth likely lies between: smooth underlying improvement with threshold effects on specific task formats.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Not using warmup. Starting at the peak learning rate almost always causes divergence for models >1B parameters. Even 500 steps of warmup makes a dramatic difference.
    - **Mistake:** Using a constant learning rate. Without decay, the model oscillates around the optimum instead of converging. Cosine decay is standard; linear decay also works but is slightly worse.
    - **Mistake:** Setting gradient clipping too aggressively (e.g., 0.1). This prevents the model from making large updates when needed, causing underfitting. A threshold of 1.0 is standard; check that clipping activates <10% of steps.
    - **Mistake:** Ignoring loss spikes. A persistent loss spike (>500 steps without recovery) corrupts training. Always save frequent checkpoints and monitor loss curves in real-time.
    - **Mistake:** Confusing compute-optimal with "the right way to train." For production models, inference cost dominates — overtrain smaller models rather than serving compute-optimal large ones.
    - **Mistake:** Assuming scaling laws are universal. The exponents ($\alpha$, $\beta$) depend on data quality, tokenizer, and architecture. Fit your own scaling laws on early runs for accurate predictions.

## Connections

- **→ [Pre-training Objectives](pretraining-objectives.md)**: The loss function is defined by the pre-training objective. Scaling laws are measured on CLM loss; different objectives may have different scaling behavior.
- **→ [Data Curation](data-curation.md)**: Data quality affects the effective scaling law. Better data shifts the curve — fewer tokens needed for the same loss. Data mixing ratios also affect which capabilities scale fastest.
- **→ [Training Infrastructure](training-infrastructure.md)**: Infrastructure determines the feasible compute budget. Scaling laws tell you what model to train; infrastructure tells you whether you can afford it. Batch size is also constrained by the parallelism strategy.
- **→ [Alignment Techniques](../guardrails-safety/alignment-techniques.md)**: Pre-training dynamics determine the starting point for alignment. A model trained with good dynamics (stable loss, proper scaling) is easier to align than one with training instabilities.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between compute-optimal training (Chinchilla) and inference-optimal training?", "options": ["Compute-optimal uses larger batch sizes while inference-optimal uses smaller ones", "Compute-optimal minimizes training loss per FLOP by balancing parameters and tokens equally, while inference-optimal uses smaller models trained on much more data to reduce per-query serving cost", "Compute-optimal requires more GPUs while inference-optimal requires fewer", "Compute-optimal uses FP32 precision while inference-optimal uses BF16"], "correct": 1, "explanation": "Chinchilla showed that for a fixed compute budget, parameters and data should scale equally (N ∝ C^0.5, D ∝ C^0.5). But for deployed models, inference cost dominates — a 70B model costs ~10x more per query than a 7B model. Training a 7B model on 15T tokens (like LLaMA 3 8B) gives competitive quality at 10x lower inference cost, making it inference-optimal even though it is far past the Chinchilla-optimal point."}, {"question": "Why does the warmup phase in the learning rate schedule prevent divergence at the start of training?", "options": ["Warmup allows the data pipeline to fill its buffer before full-speed training", "At initialization, gradients are noisy and biased — a high initial LR amplifies this noise; warmup lets the optimizer accumulate accurate first and second moment estimates before taking large steps", "Warmup gradually increases batch size rather than learning rate", "Warmup is only needed for distributed training to synchronize GPU clocks"], "correct": 1, "explanation": "At the start of training, model weights are random, producing noisy and high-variance gradients. Adam&#39;s first moment (mean) and second moment (variance) estimates are also unreliable with few steps. A high learning rate amplifies this noise, causing wild parameter updates and divergence. Warmup linearly increases the LR, giving the optimizer time to accumulate stable gradient statistics before taking full-size steps."}, {"question": "What does QK-norm solve in attention computation, and how does it work?", "options": ["QK-norm reduces the number of attention heads to save memory", "QK-norm normalizes queries and keys before computing attention logits, preventing the softmax from saturating and gradients from vanishing when Q and K magnitudes grow large", "QK-norm replaces the softmax with a sigmoid for numerical stability", "QK-norm compresses the key-value cache during inference only"], "correct": 1, "explanation": "Attention logits are computed as q^T k / sqrt(d_k). When Q and K vectors have large magnitudes (which happens during training), these logits become very large, causing softmax to saturate near one-hot distributions. Saturated softmax produces near-zero gradients, stalling learning. QK-norm applies RMSNorm or L2 normalization to Q and K before the dot product, keeping logits in a stable range regardless of vector magnitudes."}, {"question": "In the Chinchilla scaling law L(N,D) = A/N^α + B/D^β + E, what does E represent?", "options": ["The optimizer learning rate", "The irreducible loss — the entropy of natural language that no model can reduce below", "The batch size normalization factor", "The number of training epochs"], "correct": 1, "explanation": "E ≈ 1.69 is the irreducible loss term, representing the entropy of natural text itself. Even a perfect model cannot predict language with loss below the true entropy of the data distribution. This sets a floor on achievable loss — scaling parameters and data can only reduce the first two terms toward zero, but E remains."}, {"question": "If gradient clipping activates on more than 20% of training steps consistently, what does this indicate?", "options": ["The model is converging successfully and clipping is working as intended", "Something is wrong — likely the learning rate is too high, there are data quality issues, or the model architecture has numerical instabilities", "The gradient clipping threshold should be lowered further", "The batch size needs to be increased"], "correct": 1, "explanation": "During stable training, gradient clipping should activate on fewer than 5% of steps. If it activates on more than 20% consistently, the gradients are regularly exceeding the norm threshold, indicating instability. Common causes include a learning rate that is too high, corrupted data batches causing outlier gradients, or numerical issues in attention layers. The fix is to diagnose and address the root cause, not to raise the clipping threshold."}]'></div>

<div class="flashcard-deck" data-deck-id="training-dynamics" data-cards='[
  {"front": "What is the difference between compute-optimal and inference-optimal training?", "back": "Compute-optimal minimizes training loss per FLOP (balanced params and data). Inference-optimal uses smaller models trained on much more data to reduce per-query serving cost."},
  {"front": "Why does learning rate warmup prevent divergence?", "back": "At initialization, gradients are noisy and biased. Warmup lets the optimizer accumulate accurate moment estimates before taking large steps, preventing wild parameter updates."},
  {"front": "What does QK-norm solve and how does it work?", "back": "It normalizes Q and K before computing attention logits, preventing softmax saturation and vanishing gradients when Q/K magnitudes grow large during training."},
  {"front": "What does the E term represent in the Chinchilla scaling law?", "back": "The irreducible loss (~1.69 nats) representing the entropy of natural language that no model can reduce below. It sets a floor on achievable loss."},
  {"front": "What does frequent gradient clipping (>20% of steps) indicate?", "back": "Training instability. Likely causes: learning rate too high, data quality issues, or numerical instabilities in attention layers. Fix the root cause, don&#39;t raise the threshold."},
  {"front": "What is the difference between loss plateauing and loss diverging?", "back": "Plateau: loss stops decreasing but stays stable (suggests LR decay or more capacity needed). Diverging: loss increases (suggests LR too high, batch norm issues, or data corruption)."}
]'></div>

