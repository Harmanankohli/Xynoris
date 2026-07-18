---
title: "Scaling Laws"
tags:
  - nlp
  - language-models
  - scaling-laws
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Scaling Laws

Empirical power-law relationships between model size, dataset size, compute budget, and downstream performance that explain why making models bigger consistently improves them — and why there's an optimal allocation of compute between model and data.

## TL;DR

**Scaling laws** are empirical findings that bigger models trained on more data are predictably better — and the improvements follow a consistent mathematical curve. The key insight: you can look at a small training run and extrapolate how much better a model will be if you spend 10x or 100x more compute. The **Chinchilla finding** (2022) reshaped how the industry trains models: it turned out that most models were undertrained — you should roughly double both model size and training data at the same time. A model twice as large needs roughly twice as much training data to get the best performance for that compute budget. This is why recent models are much larger but trained on much more data than older ones: GPT-3 era models were oversized relative to their training data.

## Intuition

Imagine you're building a library. More books (data) help, but only if you have enough shelves (parameters) to organize them. More shelves help, but only if you have enough books to fill them. At some point, adding shelves without books is wasted space, and adding books without shelves creates clutter.

Scaling laws formalize this trade-off. They tell you: given a fixed budget (compute), how should you split it between buying shelves (parameters) and buying books (data) to maximize how much your patrons learn? Kaplan said "buy more shelves." Chinchilla said "buy them in equal proportion." The industry listened to Chinchilla.

```mermaid
timeline
    title Scaling Laws Research Timeline
    2020 : Kaplan et al. : Original scaling laws proposed
    2022 : Chinchilla : Compute-optimal correction
    2023 : LLaMA : Over-training paradigm
    2024 : Inference-time scaling emerges
```

## How It Works

### Kaplan et al. (2020): The Original Scaling Laws

OpenAI's Kaplan et al. studied how neural language model performance (measured by cross-entropy loss) scales with three factors:

**1. Parameter Scaling ($N$):**

$$L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}, \quad \alpha_N \approx 0.076$$


**2. Data Scaling ($D$):**

$$L(D) = \left(\frac{D_c}{D}\right)^{\alpha_D}, \quad \alpha_D \approx 0.095$$


**3. Compute Scaling ($C$):**

$$L(C) = \left(\frac{C_c}{C}\right)^{\alpha_C}, \quad \alpha_C \approx 0.050$$

???+ eli5 "🧸 Explain Like I'm 5"
    Each of these three formulas says the same thing in a different currency. L(N) = (N_c/N)^0.076
    means: double the number of parameters and loss drops by factor 2^0.076 ≈ 1.054 — a reliable
    but small gain. L(D) = (D_c/D)^0.095 means: double the training data and loss drops a bit
    more per doubling than parameters (exponent 0.095 > 0.076). L(C) = (C_c/C)^0.050 means:
    double the total compute and loss drops the least per doubling (0.050 is the smallest exponent).
    All three are "power laws" — on a log-log plot they become straight lines with slopes -0.076,
    -0.095, and -0.050. The slopes show data is the cheapest lever, compute the most expensive.

These are power laws — straight lines on log-log plots. The key finding: performance improves smoothly and predictably across 7 orders of magnitude in compute, with no sign of saturation.

```mermaid
graph LR
    subgraph "Kaplan et al. Scaling"
        A["More Parameters N"] --> B["Loss ↓ as N^(-0.076)"]
        C["More Data D"] --> D["Loss ↓ as D^(-0.095)"]
        E["More Compute C"] --> F["Loss ↓ as C^(-0.050)"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Kaplan's recommendation:** For a fixed compute budget, allocate most of it to larger models (more parameters), even if it means training on less data. They found that larger models are more sample-efficient — they learn more per token.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that each of three levers lowers test loss by a predictable power-law amount, independently. **L(N)** is the loss you get when you fix data and compute and only grow model size **N** — doubling **N** reduces loss by a factor of **2^α_N ≈ 2^0.076 ≈ 1.054**, a small but reliable improvement. **L(D)** is the loss when you grow only the dataset size **D** — each doubling reduces loss by **2^α_D ≈ 2^0.095 ≈ 1.068**, slightly more gain than parameters. **L(C)** is the loss when you grow only compute **C** — each doubling reduces loss by **2^α_C ≈ 2^0.050 ≈ 1.035**, the slowest lever. Because all three exponents **α_N**, **α_D**, **α_C** are less than 0.1, each lever gives diminishing returns — you need 10× the resource to see roughly 20% better loss. The remarkable finding was that these clean power-law curves held from models with millions of parameters all the way to billions, with no sign of saturation.

### Chinchilla (Hoffmann et al., 2022): The Correction

DeepMind's Chinchilla paper revisited Kaplan's analysis with a crucial methodological improvement: Kaplan used a fixed number of training steps for all model sizes, which meant larger models were undertrained. Chinchilla varied both $N$ and $D$ together, finding the true compute-optimal frontier.

**Chinchilla's key finding:**

$$N_{\text{opt}} \propto C^{0.50}, \quad D_{\text{opt}} \propto C^{0.50}$$


Parameters and data should scale **equally**. For every 10x increase in compute, you should increase both model size and data by ~3.16x ($\sqrt{10}$).

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that with a fixed compute budget, you should split it evenly between model size and data. Imagine you have a set amount of money for a study group to spend on textbooks (**N** parameters) and students (**D** data). Buy a mountain of textbooks but only two students show up and the books gather dust; pack the room with students but hand out one pamphlet and they have nothing to read. Chinchilla's rule is to spend equally on both. The formulas **N_opt ∝ C^0.50** and **D_opt ∝ C^0.50** mean the ideal model size and data size grow at the same pace — roughly 1.4× more of each when you double compute. This overturned Kaplan's "buy more shelves than books" advice, which is why Chinchilla (70B params, 1.4T tokens) beat GPT-3 (175B, 300B tokens) at less than half the size.

```mermaid
graph TD
    subgraph "Compute-Optimal Training"
        A["Fixed Compute Budget C"] --> B["Kaplan: N ∝ C^0.73, D ∝ C^0.27"]
        A --> C["Chinchilla: N ∝ C^0.50, D ∝ C^0.50"]
        B --> D["Larger models, less data"]
        C --> E["Balanced scaling of both"]
        D --> F["Suboptimal: models undertrained"]
        E --> G["Optimal: minimum loss for given C"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**What this means practically:** GPT-3 (175B parameters, 300B tokens) was dramatically undertrained by Chinchilla standards. Chinchilla (70B parameters, 1.4T tokens) achieved better performance with less than half the parameters — by using 4.7x more data.

### The Unified Scaling Law

Combining all three factors into a single equation:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$


where:
- $E$: irreducible loss (entropy of natural language, ~1.69 nats for English)
- $A/N^{\alpha}$: approximation error from finite model capacity
- $B/D^{\beta}$: estimation error from finite training data

The three terms have clear interpretations:
- $E$ is the floor — even a perfect model can't go below this
- The $N$ term captures how well the model can represent the data distribution
- The $D$ term captures how well the model has seen the data distribution

### Compute-Optimal Allocation

Given a fixed compute budget $C \propto N \cdot D$ (FLOPs scale roughly as $6ND$ for Transformers), the optimal split minimizes $L(N, D)$ subject to the compute constraint:

$$N_{\text{opt}} = G \cdot \left(\frac{C}{6}\right)^{a}, \quad D_{\text{opt}} = G^{-1} \cdot \left(\frac{C}{6}\right)^{b}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The unified law L(N,D) = E + A/N^α + B/D^β splits loss into three buckets: E is the floor
    (irreducible noise in natural language — even a perfect model can't go below ~1.69 nats for
    English); A/N^α is how much loss remains because the model isn't big enough to memorize all
    patterns; B/D^β is how much loss remains because the model hasn't seen enough data. To minimize
    the sum with a fixed compute budget C ≈ 6ND (6 multiply-adds per weight per token, forward
    and backward), the math says N_opt and D_opt should both scale as C^0.5 — meaning you get
    the most bang by spending half your compute budget on a bigger model and half on more tokens.
    G is just a proportionality constant; the rule of thumb is roughly 20 tokens per parameter.

where $a \approx 0.50$, $b \approx 0.50$, and $G$ is a scaling constant. The optimal tokens-per-parameter ratio is approximately **20:1** — a 1B parameter model should train on ~20B tokens.

### Beyond Chinchilla: Emergent Abilities and Inference Scaling

**Emergent abilities:** Some capabilities (chain-of-thought reasoning, complex arithmetic) appear suddenly at certain model scales, not gradually. This challenges the smooth power-law narrative — loss decreases smoothly, but capabilities may jump discretely.

**Inference-time scaling:** Recent work (OpenAI o1, DeepSeek-R1) shows that spending more compute at inference time (thinking longer, searching, verifying) can substitute for larger models. This adds a fourth axis: loss also decreases with inference compute $C_{\text{inf}}$.

**Over-training:** LLaMA and subsequent models deliberately violate Chinchilla optimality by training smaller models on far more data (7B model on 1T+ tokens). The rationale: inference cost dominates for deployed models, so a smaller, over-trained model is cheaper to serve even if training is suboptimal.

## Key Equations

1. **Kaplan Scaling Law (single variable):**
   This power law predicts how test loss decreases as model size, data, or compute increases, following a smooth decay governed by the scaling exponent.

$$L(X) = \left(\frac{X_c}{X}\right)^{\alpha_X}$$

   The exponent $\alpha_X$ determines how quickly improvements diminish — a smaller exponent means faster diminishing returns as resources scale.
   - $X \in \{N, D, C\}$ — parameters, data, or compute
   - $X_c$: characteristic constant
   - $\alpha_X$: scaling exponent

2. **Chinchilla Unified Scaling Law:**
   This equation separates loss into three additive components: irreducible noise, capacity error from finite parameters, and estimation error from finite data.

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The single-variable law L(X) = (X_c/X)^α shows how loss drops when you grow just one lever
    (parameters, data, or compute) — a straight line when you plot log loss vs. log resource.
    The two-variable law adds those separate drops together with a floor: E is the minimum
    possible loss (think of it as the unpredictability of real language — even knowing every
    word that came before, you can't always guess the next one). A/N^α is the "capacity gap" —
    how much loss is left because the model is too small. B/D^β is the "data gap" — how much
    loss is left because the model hasn't seen enough text. When one gap is much bigger than the
    other, that's the cheaper lever to pull next.

   The irreducible term $E$ sets a floor no model can beat, while the $N$ and $D$ terms tell you whether adding parameters or adding data would help more.
   - $E \approx 1.69$ nats (irreducible loss)
   - $\alpha \approx 0.34$, $\beta \approx 0.28$ (Chinchilla estimates)

3. **Compute-Optimal Allocation:**
   This relationship shows that for a fixed compute budget, the best strategy scales parameters and data at the same rate.

$$N_{\text{opt}} \propto C^{0.50}, \quad D_{\text{opt}} \propto C^{0.50}$$

   For every 10x increase in compute, both model size and training data should increase by roughly 3.16x, maintaining a 20:1 tokens-to-parameter ratio.
   - Optimal tokens-per-parameter: ~20

4. **FLOPs Estimation:**
   This formula computes the total compute required to train a Transformer, based on the product of model size and data.

$$C \approx 6ND$$

???+ eli5 "🧸 Explain Like I'm 5"
    The compute-optimal formulas N_opt ∝ C^0.5 and D_opt ∝ C^0.5 say: as you grow your compute
    budget, grow both model size and dataset size equally fast. The FLOPs formula C ≈ 6ND
    explains where the budget goes: each of the N model parameters touches each of the D training
    tokens roughly 6 times — 3 multiply-adds in the forward pass and 3 more in the backward pass.
    So total compute is 6 × (number of weights) × (number of tokens). Rearranging, the optimal
    split is D = 20N (about 20 tokens per parameter), so a 7 billion parameter model should see
    roughly 140 billion tokens to be compute-optimal according to Chinchilla.

   The factor of 6 accounts for the three matrix multiplications in the forward pass and three in the backward pass per parameter per token.
   - $N$: non-embedding parameters
   - $D$: training tokens
   - Factor of 6: forward + backward pass (≈3 per token per parameter × 2)

## Code Implementation

### Estimating Compute-Optimal Model Size

```python
def chinchilla_optimal(compute_budget_flops, tokens_per_param=20):
    """
    Estimate optimal model size and data for a given compute budget.

    Chinchilla scaling: N_opt ∝ C^0.5, D_opt ∝ C^0.5
    With the constraint C ≈ 6 * N * D
    """
    # From C = 6 * N * D and D = 20 * N (tokens_per_param ratio)
    # C = 6 * N * 20 * N = 120 * N^2
    # N = sqrt(C / 120)
    N_opt = (compute_budget_flops / (6 * tokens_per_param)) ** 0.5
    D_opt = tokens_per_param * N_opt

    return {
        "optimal_params": N_opt,
        "optimal_tokens": D_opt,
        "optimal_ratio": tokens_per_param,
        "actual_flops": 6 * N_opt * D_opt,
    }

# Example: What model size for 1e24 FLOPs?
result = chinchilla_optimal(1e24)
print(f"Optimal params: {result['optimal_params']:.2e}")
print(f"Optimal tokens: {result['optimal_tokens']:.2e}")
# Output: Optimal params: 9.13e+08, Optimal tokens: 1.83e+10
# ~900M parameters, ~18B tokens
```

### Fitting a Scaling Law

```python
import numpy as np
from scipy.optimize import curve_fit

def scaling_law(log_N, E, A, alpha):
    """L(N) = E + A / N^alpha"""
    N = np.exp(log_N)
    return E + A / N**alpha

# Empirical data: (log(N), loss) pairs from training runs
log_N = np.array([np.log(1e6), np.log(1e7), np.log(1e8), np.log(1e9)])
losses = np.array([3.45, 3.10, 2.85, 2.65])

popt, pcov = curve_fit(scaling_law, log_N, losses, p0=[1.7, 100, 0.1])
E, A, alpha = popt

print(f"Irreducible loss E = {E:.3f} nats")
print(f"Scaling exponent alpha = {alpha:.4f}")
print(f"Predicted loss at 1e10 params: {scaling_law(np.log(1e10), *popt):.3f}")
```

### Compute Budget Calculator

```python
def compute_flops(num_params, num_tokens, factor=6):
    """
    Estimate training FLOPs for a Transformer.
    factor=6 accounts for forward+backward pass (≈3 per FLOP × 2).
    """
    return factor * num_params * num_tokens

def estimate_training_time(flops, gpu_tflops=312, num_gpus=1, utilization=0.4):
    """
    Estimate training wall-clock time.
    gpu_tflops: peak TFLOPS per GPU (e.g., A100: 312 TFLOPS FP16)
    utilization: MFU (model FLOPs utilization), typically 30-50%
    """
    effective_tflops = gpu_tflops * num_gpus * utilization
    effective_flops_per_sec = effective_tflops * 1e12
    seconds = flops / effective_flops_per_sec
    days = seconds / 86400
    return days

# Chinchilla (70B params, 1.4T tokens)
chinchilla_flops = compute_flops(70e9, 1.4e12)
chinchilla_days = estimate_training_time(chinchilla_flops, num_gpus=6144)
print(f"Chinchilla FLOPs: {chinchilla_flops:.2e}")
print(f"Estimated training time: {chinchilla_days:.1f} days")
```

## Interview Angle

**Common question phrasings:**
- "What are scaling laws and why do they matter for LLM development?"
- "What's the difference between Kaplan and Chinchilla scaling?"
- "Given a fixed compute budget, how would you decide model size and data size?"
- "Why do companies train models larger than Chinchilla optimal?"

**What interviewers want to hear:**
- Scaling laws are power-law relationships — loss decreases predictably with N, D, and C
- Kaplan overestimated optimal model size because he undertrained larger models
- Chinchilla corrected this: scale N and D equally, ~20 tokens per parameter
- In practice, companies over-train smaller models for inference efficiency
- Emergent abilities challenge the smooth scaling narrative

## Common Follow-Up Questions

- **Q: Why do companies train models much larger than Chinchilla optimal?**
  A: Chinchilla optimizes for training compute. But deployed models spend far more compute on inference than training. A smaller, over-trained model (e.g., LLaMA-7B on 1T tokens) is cheaper to serve at inference time, even though it's suboptimal during training.

- **Q: What limits scaling laws? Are there fundamental ceilings?**
  A: The irreducible loss $E$ is a ceiling — you can't go below the entropy of natural language. But current models are far from this floor. Practical limits are data availability (we're running out of high-quality text), energy cost, and diminishing returns (each 10x in compute buys less improvement).

- **Q: How do scaling laws relate to emergent abilities?**
  A: Loss scales smoothly, but certain capabilities (chain-of-thought, multi-step reasoning) may emerge abruptly at specific scales. This suggests that smooth loss improvement doesn't guarantee smooth capability improvement — there may be phase transitions in what the model can do.

- **Q: What is model FLOPs utilization (MFU)?**
  A: The ratio of actual FLOPs used to theoretical peak FLOPs. Typical values are 30-50% for large Transformer training. The gap comes from memory bandwidth bottlenecks, communication overhead, and pipeline bubbles. Improving MFU is a major engineering challenge.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Confusing Kaplan and Chinchilla recommendations. Kaplan says "scale parameters faster than data." Chinchilla says "scale them equally." Chinchilla is the corrected, accepted version.
    - **Mistake:** Thinking scaling laws are exact predictions. They're empirical fits to observed data — good for interpolation within the training distribution, unreliable for extrapolation far beyond it.
    - **Mistake:** Assuming scaling laws apply to all metrics. They predict loss (cross-entropy), not downstream task performance. A model with lower loss will generally perform better, but the mapping from loss to task accuracy is not a power law.
    - **Mistake:** Ignoring data quality. Scaling laws assume data is drawn from the same distribution. In practice, data quality matters enormously — a model trained on 1T tokens of low-quality text may underperform one trained on 100B tokens of curated data.

## Connections

- **Prerequisite:** [Transformers](../../deep-learning/architectures/transformers.md) — Scaling laws are studied primarily for Transformer architectures
- **Prerequisite:** [Loss Functions](../../deep-learning/neural-network-basics/loss-functions.md) — Scaling laws predict cross-entropy loss
- **Related:** [GPT Family](gpt-family.md) — GPT-3 was the first model whose training was motivated by scaling laws
- **Related:** [BERT Family](bert-family.md) — ELECTRA's sample efficiency can be understood through the lens of data scaling
- **Related:** [T5 & Encoder-Decoder Models](t5-encoder-decoder.md) — T5's ablations informed scaling law understanding of what design choices matter
- **Next:** [Distributed Training](../../deep-learning/training-practices/distributed-training.md) — Scaling to large models requires distributed training infrastructure

## References

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Kaplan et al., 2020
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Hoffmann et al., 2022 (Chinchilla)
- [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) — Muennighoff et al., 2023
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — Touvron et al., 2023

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between Kaplan and Chinchilla scaling recommendations?", "options": ["Kaplan and Chinchilla agree on all recommendations", "Kaplan recommended scaling parameters faster than data; Chinchilla corrected this to scale parameters and data equally (~20 tokens per parameter)", "Kaplan focused on data scaling while Chinchilla focused on parameter scaling", "Chinchilla found that scaling laws do not actually hold at large scales"], "correct": 1, "explanation": "Kaplan (2020) recommended allocating most compute to larger models, even with less data. Chinchilla (2022) found this was wrong because Kaplan undertrained larger models — the true compute-optimal frontier scales N and D equally. For every 10x increase in compute, both model size and data should increase by ~3.16x (square root of 10)."}, {"question": "What does the irreducible loss E in Chinchilla&#39;s unified scaling law represent?", "options": ["The loss from model architecture limitations", "The entropy of natural language — the floor below which even a perfect model cannot go", "The loss from insufficient training data", "The loss from numerical precision limitations"], "correct": 1, "explanation": "E represents the irreducible loss, approximately 1.69 nats for English text. This is the entropy of natural language itself — the theoretical minimum loss achievable by a perfect model with infinite data. The remaining terms A/N^alpha and B/D^beta capture approximation error (finite model) and estimation error (finite data)."}, {"question": "Why do companies like Meta train models much larger than Chinchilla optimal (e.g., LLaMA-7B on 1T+ tokens)?", "options": ["They are unaware of Chinchilla scaling laws", "Chinchilla optimizes for training compute, but deployed models spend far more on inference — a smaller, over-trained model is cheaper to serve at inference time", "Chinchilla scaling only applies to dense models, not sparse ones", "They use different hardware that changes the optimal allocation"], "correct": 1, "explanation": "Chinchilla optimizes total training FLOPs. But for deployed models, inference cost dominates over training cost over the model&#39;s lifetime. A smaller, over-trained model (e.g., 7B on 1T tokens instead of Chinchilla&#39;s ~140B tokens) is cheaper to serve at scale, even though training was suboptimal. The trade-off favors inference efficiency over training efficiency."}, {"question": "What is the formula for estimating training FLOPs for a Transformer, and what does each term mean?", "options": ["C = N * D, where N is layers and D is dataset size", "C = 6 * N * D, where N is non-embedding parameters, D is training tokens, and 6 accounts for forward + backward pass (approximately 3 FLOPs per token per parameter, times 2)", "C = 2 * N * D, counting only matrix multiplications", "C = N^2 * D, accounting for quadratic attention complexity"], "correct": 1, "explanation": "The standard estimate is C = 6ND. Each token requires approximately 2N FLOPs for the forward pass and 4N for the backward pass (computing gradients w.r.t. both activations and weights), totaling 6N FLOPs per token. Over D tokens, this gives 6ND total FLOPs. This is a widely used rough estimate for planning compute budgets."}, {"question": "What are emergent abilities, and how do they challenge the smooth scaling narrative?", "options": ["Emergent abilities are features explicitly added during fine-tuning", "Emergent abilities are capabilities (like chain-of-thought reasoning) that appear suddenly at certain model scales, even though loss decreases smoothly — suggesting phase transitions in capability", "Emergent abilities refer to the model&#39;s ability to learn from fewer examples as it scales", "Emergent abilities are a myth — all capabilities scale smoothly with loss"], "correct": 1, "explanation": "While loss follows smooth power-law scaling, certain capabilities (chain-of-thought reasoning, complex arithmetic, multi-step planning) may emerge abruptly at specific model scales rather than improving gradually. This suggests that smooth loss improvement doesn&#39;t guarantee smooth capability improvement — there may be discrete phase transitions in what the model can do."}]'></div>

<div class="flashcard-deck" data-deck-id="scaling-laws" data-cards='[
  {"front": "What is the key difference between Kaplan and Chinchilla scaling recommendations?", "back": "Kaplan recommended scaling parameters faster than data (N ∝ C^0.73). Chinchilla corrected this: scale parameters and data equally (N ∝ C^0.50, D ∝ C^0.50) with ~20 tokens per parameter for optimal training."},
  {"front": "What does the irreducible loss E in the Chinchilla unified scaling law represent?", "back": "E represents the entropy of natural language (approx 1.69 nats for English) - the theoretical floor below which even a perfect model cannot go. The remaining terms capture approximation error from finite model and estimation error from finite data."},
  {"front": "Why do companies train models much larger than Chinchilla optimal?", "back": "Chinchilla optimizes for training compute, but deployed models spend far more on inference. A smaller, over-trained model is cheaper to serve at inference time, even though it is suboptimal during training."},
  {"front": "What is the FLOPs estimation formula for Transformers?", "back": "C ≈ 6ND, where N is non-embedding parameters and D is training tokens. The factor of 6 accounts for three matrix multiplications in the forward pass and three in the backward pass per parameter per token."},
  {"front": "How do emergent abilities challenge smooth scaling laws?", "back": "Loss scales smoothly with parameters, but certain capabilities (chain-of-thought, multi-step reasoning) emerge abruptly at specific scales. Smooth loss improvement does not guarantee smooth capability improvement."},
  {"front": "What is model FLOPs utilization (MFU)?", "back": "The ratio of actual FLOPs used to theoretical peak FLOPs, typically 30-50% for large Transformer training. The gap arises from memory bandwidth, communication overhead, and pipeline bubbles."},
  {"front": "What limits scaling laws and are there fundamental ceilings?", "back": "The irreducible loss E is a ceiling (entropy of natural language). Practical limits are data availability (running out of high-quality text), energy cost, and diminishing returns (each 10x compute buys less improvement)."}
]'></div>
