---
title: Pruning
tags:
  - deep-learning
  - model-compression
  - pruning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Pruning

## TL;DR

Pruning removes weights, neurons, or structures that contribute least to model output, reducing model size and accelerating inference. **Unstructured pruning** zeros individual weights (high sparsity, limited speedup without sparse hardware). **Structured pruning** removes entire channels or attention heads (lower sparsity, actual speedup on all hardware). **Semi-structured N:M sparsity** (e.g., 2:4 on NVIDIA Ampere) balances both — hardware-native acceleration with manageable accuracy loss. For LLMs, **SparseGPT** and **Wanda** enable one-shot pruning without retraining by leveraging second-order information or activation-aware saliency. The lottery ticket hypothesis explains why pruning works: large networks contain smaller subnetworks (winning tickets) that can achieve comparable performance when trained in isolation.

## Intuition

Think of a sculptor starting with a block of marble. The statue is already inside — the sculptor's job is to remove everything that isn't the statue. Similarly, a large overparameterized network contains a smaller, efficient subnetwork that solves the task just as well. Pruning finds and removes the redundant material.

Why does redundancy exist? Overparameterization helps training — more parameters create smoother loss landscapes with more paths to good solutions. But at inference time, many of those parameters contribute negligibly to the output. Pruning identifies and removes them.

## How It Works

### Pruning Taxonomy

```mermaid
graph TD
    A[Pruning Methods] --> B[Unstructured]
    A --> C[Structured]
    A --> D[Semi-Structured]

    B --> B1["Individual weights → 0"]
    B --> B2["High sparsity (90-99%)"]
    B --> B3["Needs sparse HW for speedup"]

    C --> C1["Remove channels/heads/layers"]
    C --> C2["Moderate sparsity (50-80%)"]
    C --> C3["Actual speedup on all HW"]

    D --> D1["N:M sparsity (e.g., 2:4)"]
    D --> D2["50% sparsity fixed"]
    D --> D3["Hardware-native on Ampere+"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Unstructured Pruning

Unstructured pruning sets individual weights to zero based on a saliency criterion.

**Magnitude-based pruning** — the simplest and most common approach:

$$\text{mask}_{ij} = \begin{cases} 1 & \text{if } |W_{ij}| > \theta \\ 0 & \text{otherwise} \end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    A neural network has millions of dials (weights). Magnitude pruning is like going through
    a cluttered drawer and throwing out everything smaller than a certain size. Each weight gets
    checked: if its absolute value is bigger than the threshold θ, the mask is 1 (keep it); if
    not, the mask is 0 (zero it out and never update it again). You pick θ to hit your sparsity
    target — say you want 80% of weights gone, so you find the value where 80% of weights fall
    below it. The surprising finding: you can prune 80-90% of weights from large networks with
    barely any accuracy drop, because most weights are very close to zero and contribute little.

where $\theta$ is the threshold chosen to achieve the target sparsity ratio.

???+ eli5 "🧸 Explain Like I'm 5"
    Pruning is a clean sweep: keep only weights loud enough to earn their place, drop the rest. Each entry **W_ij** is judged by its magnitude **|W_ij|** — how strongly that one connection speaks. A threshold **θ** is your cutoff ruler: a weight clearing **θ** survives with **mask_ij = 1**, while any weight falling short is zeroed out with **mask_ij = 0**. Raise **θ** and only the heavy hitters remain; lower it and almost everything stays. Because the whole test is just the absolute size of **W_ij**, this is 'magnitude pruning' — the simplest possible 'is this weight worth keeping?' question, answered one number at a time.
### Structured Pruning

Structured pruning removes entire channels, attention heads, or layers — producing a genuinely smaller model.

**Filter importance scoring** uses criteria like L1-norm of weights (simple, fast), Taylor expansion of weight-gradient product (loss-aware), geometric median (considers inter-filter similarity), or batch norm scaling (very cheap, requires BN layers).

**Channel pruning workflow:**

```mermaid
graph LR
    A[Train Full Model] --> B[Score Channel Importance]
    B --> C[Remove Least Important Channels]
    C --> D[Adjust Adjacent Layers]
    D --> E[Fine-tune]
    E --> F{Accuracy OK?}
    F -->|No| B
    F -->|Yes| G[Final Pruned Model]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Semi-Structured N:M Sparsity

N:M sparsity requires that in every consecutive M weights, at most N are non-zero. The most common is **2:4 sparsity** (50% sparsity):

```text
Original:  [0.3, -0.1, 0.7, 0.02, -0.5, 0.4, 0.01, 0.6]
2:4 mask:  [  1,    0,   1,    0,     1,   0,    0,    1  ]
Pruned:    [0.3,  0.0, 0.7,  0.0,  -0.5, 0.0,  0.0,  0.6]
```

NVIDIA Ampere and Hopper GPUs have **structured sparsity tensor cores** that achieve ~2× speedup with 2:4 sparsity natively — no sparse format conversion needed.

### LLM Pruning: SparseGPT and Wanda

Large language models require special pruning approaches because retraining is prohibitively expensive.

**SparseGPT** (Frantar & Alistarh, 2023):
- One-shot pruning without retraining
- Processes the model layer-by-layer, similar to GPTQ for quantization
- Uses the Hessian $H = 2X^TX$ from calibration data to minimize reconstruction error
- For each weight column, greedily prunes and updates remaining weights to compensate:
  - Prune weight $W_{ij}$: set to zero
  - Compensate: $W_{:,j} \leftarrow W_{:,j} - \frac{W_{ij}}{H_{jj}} H_{:,j}$
- Achieves 50–60% unstructured sparsity with minimal perplexity increase on LLMs up to 175B parameters

**Wanda** (Sun et al., 2024):
- Pruning by Weights and Activations — simpler than SparseGPT
- Saliency score: $\text{score}_{ij} = |W_{ij}| \cdot \|X_j\|_2$
- Weight magnitude scaled by the corresponding input activation norm
- No weight update step — just prune based on the score
- Matches SparseGPT quality at 50% sparsity with orders of magnitude less compute

```python
import torch

def wanda_prune_linear(layer, activations, sparsity=0.5):
    """Wanda: prune linear layer based on weight magnitude × activation norm."""
    W = layer.weight.data  # (out_features, in_features)
    # Compute per-input-feature activation norm
    act_norms = torch.norm(activations, dim=0)  # (in_features,)
    # Saliency: weight magnitude scaled by activation norm
    saliency = torch.abs(W) * act_norms.unsqueeze(0)  # (out, in)
    # Compute per-row threshold for target sparsity
    k = int(W.shape[1] * (1 - sparsity))
    _, indices = torch.topk(saliency, k, dim=1)
    # Create mask: keep top-k per row
    mask = torch.zeros_like(W, dtype=torch.bool)
    mask.scatter_(1, indices, True)
    # Apply mask
    layer.weight.data[~mask] = 0.0
    return mask
```

## Interview Angle

**What interviewers ask:**

- "What is the difference between unstructured and structured pruning?" — Unstructured pruning zeros individual weights, creating sparse matrices that need specialized formats (CSR/CSC) and hardware for speedup. Structured pruning removes entire channels, heads, or layers, producing a dense smaller model that runs efficiently on all hardware. Structured pruning has lower maximum sparsity but actual inference acceleration.
- "Explain the lottery ticket hypothesis." — Frankle & Carlin (2019) showed that dense networks contain sparse subnetworks ("winning tickets") that, when trained in isolation from the same initialization, can match the full network's accuracy. This explains why pruning works: the large network is needed for training, but not for inference.
- "How does SparseGPT prune LLMs without retraining?" — It processes the model layer-by-layer, using Hessian information from calibration data. For each pruned weight, it updates the remaining weights in the same column to compensate for the error, minimizing the layer's output reconstruction error. This is analogous to how GPTQ handles quantization.
- "Why does Wanda work as well as SparseGPT despite being much simpler?" — Wanda's key insight is that activation magnitude matters as much as weight magnitude. The saliency score $|W_{ij}| \cdot \|X_j\|$ captures this without expensive Hessian computation.

## Common Mistakes

- **Assuming unstructured sparsity gives speedup**: On standard GPUs, sparse matrices are actually slower than dense ones due to memory access patterns. You need dedicated sparse hardware (Ampere structured sparsity cores, or specialized sparse accelerators) to benefit.
- **Pruning too aggressively without fine-tuning**: Removing 90% of weights without fine-tuning destroys accuracy. Even a few epochs of fine-tuning recovers most of the loss. For LLMs, SparseGPT and Wanda handle this via calibration-based compensation.
- **Using the same sparsity ratio for all layers**: Different layers have different redundancy. Early layers (processing raw features) and attention output projections are typically more sensitive. Use sensitivity analysis to assign per-layer sparsity.
- **Ignoring the interaction between pruning and quantization**: Pruning and quantization errors can compound. A model pruned to 90% sparsity and then quantized to INT4 may degrade more than the sum of individual degradations. Test the combined pipeline end-to-end.
## Connections

- **[Knowledge Distillation](../training-practices/knowledge-distillation.md)**: Distillation can recover accuracy lost during pruning — train a student on the pruned model's outputs. The compound pipeline (prune → distill) is common in production.
- **[Quantization Pipeline](quantization-pipeline.md)**: Pruning and quantization are complementary compression stages. Pruning reduces the number of parameters; quantization reduces the precision of remaining parameters.
- **[Quantization for LLM Serving](../../genai/inference-optimization/quantization.md)**: SparseGPT uses the same layer-wise Hessian approach as GPTQ — understanding one helps understand the other.
- **[Compression-Aware Training](compression-aware-training.md)**: NAS and efficient architecture design can reduce the need for post-hoc pruning by building efficiency into the model from the start.
- **[Transformers](../architectures/transformers.md)**: Transformer-specific pruning targets (attention heads, FFN neurons, layers) are distinct from CNN pruning (filters, channels).

## Where to go next

- [Quantization Pipeline](quantization-pipeline.md) — Reduce precision of remaining weights
- [Compression-Aware Training](compression-aware-training.md) — Design efficient models from the start
- [Edge Deployment](edge-deployment.md) — Deploy compressed models to target hardware

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does unstructured pruning at 90% sparsity typically not speed up inference on standard GPUs?", "options": ["90% sparsity is below the threshold for any speedup", "Standard GPUs are optimized for dense matrix operations; sparse matrices require irregular memory access patterns that negate compute savings, and dedicated sparse hardware is needed", "Unstructured pruning actually slows down inference because of the overhead of storing the sparsity mask", "GPUs cannot represent sparse matrices at all"], "correct": 1, "explanation": "GPUs achieve high throughput by executing regular, predictable memory access patterns. Sparse matrices break this regularity — the hardware cannot predict which memory locations to access, leading to poor utilization of memory bandwidth and compute units. NVIDIA Ampere+ structured sparsity cores solve this with hardware-native 2:4 sparsity support."}, {"question": "What is the key insight behind Wanda pruning for LLMs?", "options": ["Weights should be pruned based solely on their magnitude", "Activation magnitude matters as much as weight magnitude — the saliency score combines both to identify weights connected to important features", "All layers should be pruned uniformly", "Wanda requires full model retraining to achieve good results"], "correct": 1, "explanation": "Wanda scores each weight as |W_ij| × ||X_j||_2, combining weight magnitude with the norm of the corresponding input feature. A weight of 0.1 connected to high-activation features is more important than a weight of 0.5 connected to near-zero features. This activation-aware scoring matches SparseGPT quality at 50% sparsity with far less computation."}, {"question": "How does SparseGPT minimize quality loss when pruning LLMs without retraining?", "options": ["It randomly prunes weights and relies on the model robustness", "It prunes weights layer-by-layer and uses Hessian information to update remaining weights, compensating for each pruned weight error", "It uses knowledge distillation from the original model", "It applies quantization after pruning to recover accuracy"], "correct": 1, "explanation": "SparseGPT processes the model layer-by-layer (like GPTQ for quantization). For each pruned weight W_ij, it updates the remaining weights in the same column using the inverse Hessian: W_{:,j} ← W_{:,j} - (W_ij / H_jj) × H_{:,j}. This distributes the reconstruction error optimally, minimizing the output change at each layer."}, {"question": "What is the lottery ticket hypothesis and why does it matter for pruning?", "options": ["It states that pruning always produces better models than training from scratch", "It states that dense networks contain sparse subnetworks that can match the full network accuracy when trained from the same initialization, explaining why large models are needed for training but not inference", "It states that the order of pruning is random and does not affect results", "It applies only to convolutional networks, not transformers"], "correct": 1, "explanation": "Frankle & Carlin showed that within a trained dense network, there exists a sparse subnetwork (winning ticket) that, if trained in isolation from the same initialization, matches the full network performance. This explains why overparameterization helps training but is unnecessary for inference — and validates that pruning can find these efficient subnetworks."}]'

<div class="flashcard-deck" data-deck-id="pruning" data-cards='[
  {"front": "What is the difference between unstructured and structured pruning?", "back": "Unstructured pruning zeros individual weights (high sparsity, needs sparse hardware for speedup). Structured pruning removes entire channels or heads (lower sparsity, actual speedup on all hardware)."},
  {"front": "How does Wanda pruning work for LLMs?", "back": "Wanda scores each weight as weight magnitude times the norm of the corresponding input activation, combining both weight and activation importance. It prunes low-scoring weights without retraining."},
  {"front": "How does SparseGPT minimize quality loss when pruning LLMs without retraining?", "back": "It processes layers one by one using Hessian information from calibration data, updating remaining weights in each column to compensate for each pruned weight."},
  {"front": "What is the lottery ticket hypothesis?", "back": "Dense networks contain sparse subnetworks (winning tickets) that can match the full network accuracy when trained in isolation from the same initialization."},
  {"front": "What is 2:4 sparsity and why is it useful?", "back": "In every consecutive 4 weights, at most 2 are non-zero (50% sparsity). NVIDIA Ampere and Hopper GPUs provide hardware-native tensor cores achieving 2x speedup with this format."},
  {"front": "Why does 90% unstructured sparsity not speed up inference on standard GPUs?", "back": "Standard GPUs are optimized for dense matrix operations. Sparse matrices require irregular memory access patterns that negate compute savings without dedicated sparse hardware."}
]'></div>
