---
title: "Model Merging"
tags:
  - genai
  - post-training
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Model Merging

## TL;DR

Model merging combines the capabilities of multiple fine-tuned models into a single model by manipulating their **weights directly** — no additional training required. Techniques range from simple weight averaging to sophisticated methods like **task arithmetic** (adding/subtracting task vectors), **TIES** (trimming, electing, sign-resolving), and **DARE** (randomly dropping and rescaling delta parameters). The key insight: fine-tuned models that started from the same base checkpoint exist in a connected loss landscape where linear interpolation often works surprisingly well. Practical uses: combining a code model and a chat model from the same base, cheap ensembling, and merging LoRA adapters without retraining.

## Intuition

Imagine two chefs who trained at the same culinary school (base model). One specialized in Italian cuisine (code fine-tune), the other in Japanese cuisine (chat fine-tune). Model merging is like combining their recipe notebooks — you take the Italian-specific recipes from chef A and the Japanese-specific recipes from chef B and put them in one notebook. The resulting chef can cook both cuisines.

The reason this works: both chefs started from the same foundation. Their specializations are *additions* to the base skills, not completely different skills. When you merge, you're combining the additions, not averaging the entire skill set.

!!! tip "Key Insight"
    Model merging works because fine-tuning creates a **low-dimensional subspace** of changes from the base model. These changes (task vectors) are often nearly orthogonal — the code skill and the chat skill modify different parts of the weight space. Averaging or adding them preserves most of both capabilities.

## Why Merging Works: Linear Mode Connectivity

### The Loss Landscape

The key theoretical insight is **linear mode connectivity**: for models fine-tuned from the same base, the loss landscape between them is approximately linear (no significant barriers).

```mermaid
graph LR
    A[Base Model θ₀] --> B["Fine-tune A: θ₁ = θ₀ + δ₁"]
    A --> C["Fine-tune B: θ₂ = θ₀ + δ₂"]
    B --> D["Merged: θ_m = α·θ₁ + (1-α)·θ₂"]
    C --> D
    D --> E[Preserves both capabilities]
```

This means the straight line between two fine-tuned models in weight space doesn't pass through high-loss regions. Linear interpolation (averaging) produces a model that's still in a good region of the loss landscape.

### Why Fine-Tuned Models Are Mergeable

1. **Shared initialization**: Both models started from the same base weights. Their differences (task vectors) are relative to the same reference point.
2. **Low-rank changes**: Fine-tuning typically modifies a low-dimensional subspace of the weight space. Most weights barely change.
3. **Sparse specialization**: Different tasks tend to modify different neurons/layers. Code capabilities and chat capabilities don't compete for the same weights.

## Techniques

### Weight Averaging (Model Soups)

The simplest approach: average the weights of multiple models.

$$\theta_{\text{merged}} = \frac{1}{N} \sum_{i=1}^{N} \theta_i$$
<!-- eli5-skip: notation restatement -->

**Uniform soup**: Equal weights for all models. Simple but ignores quality differences.

**Greedy soup**: Add models one at a time, keep the addition only if it improves on a validation set. Quality-aware but requires evaluation.

**Learned soup**: Learn the mixing coefficients $\alpha_i$ on a validation set:

$$\theta_{\text{merged}} = \sum_{i=1}^{N} \alpha_i \theta_i, \quad \alpha_i \geq 0, \quad \sum_i \alpha_i = 1$$
<!-- eli5-skip: notation restatement -->

The learned coefficients determine each model's contribution to the final merged weights.

### Task Arithmetic

Each fine-tuned model is represented as a **task vector** — the difference from the base model:

$$\tau_i = \theta_i - \theta_0$$

where $\theta_0$ is the base model and $\theta_i$ is the fine-tuned model.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a blank canvas (the **base model θ₀**) and two painters. Painter A adds blue strokes (the **code fine-tune**), making the canvas a coding model. Painter B adds red strokes (the **chat fine-tune**), making it a chat model. The **task vector τ** is just the difference — literally the paint that was added. If you look at the finished painting and subtract the blank canvas, what remains is the painter's contribution. That is **τ = θ_finetuned − θ_base**. This simple subtraction lets you isolate what each painter added, so you can later combine the blue strokes and red strokes onto one canvas.

**Task addition**: Combine capabilities by adding task vectors:

$$\theta_{\text{merged}} = \theta_0 + \alpha \sum_{i=1}^{N} \tau_i$$

where $\alpha$ is a scaling coefficient (typically 0.3–1.0).

???+ eli5 "🧸 Explain Like I'm 5"
    Continuing the painter metaphor: you have the blank canvas **θ₀** and two task vectors — **τ₁** (blue strokes for code) and **τ₂** (red strokes for chat). To merge them, you paint both sets of strokes onto the canvas. The **α** coefficient controls how heavily you apply each stroke — **α = 0.5** means half-intensity paint, which keeps the merged model from being overwhelmed by too much change at once. The formula says: start with the blank canvas, add up all the task vectors (scaled by **α**), and you get a merged model that has both code and chat ability. Too high an **α** and the colors become muddy; too low and nothing shows through.

**Task negation**: Remove a capability by subtracting its task vector:

$$\theta_{\text{debiased}} = \theta_0 - \alpha \cdot \tau_{\text{bias}}$$
<!-- eli5-skip: notation restatement -->

This can remove unwanted behaviors (e.g., bias, toxicity) without retraining.

### Spherical Linear Interpolation (SLERP)

Instead of linear interpolation in Euclidean space, interpolate on the **unit hypersphere**:

$$\theta_{\text{merged}} = \frac{\sin((1-\alpha)\omega)}{\sin \omega} \theta_1 + \frac{\sin(\alpha \omega)}{\sin \omega} \theta_2$$
<!-- eli5-skip: notation restatement -->

where $\omega = \arccos\left(\frac{\theta_1 \cdot \theta_2}{\|\theta_1\| \|\theta_2\|}\right)$ is the angle between the weight vectors.

**When to use**: When the two models have very different weight magnitudes. SLERP normalizes the interpolation, preventing one model from dominating.

### TIES-Merging

**Problem**: Naive merging can be hurt by redundant or conflicting parameters. TIES addresses this with three steps:

1. **Trim**: Remove small parameter changes (below a threshold). These are noise, not signal.
2. **Elect**: For each parameter, elect the sign (+ or -) that has the most support across models.
3. **Resolve**: For conflicting parameters, keep only the values that agree with the elected sign.

$$\tau_{\text{TIES}} = \text{Resolve}(\text{Elect}(\text{Trim}(\tau_1, \ldots, \tau_N)))$$
<!-- eli5-skip: notation restatement -->

**When to use**: When merging 3+ models with potential conflicts. TIES removes the noise and resolves conflicts before merging.

### DARE (Drop And REscale)

**Problem**: Fine-tuning creates many small, redundant parameter changes that interfere during merging.

**DARE approach**:
1. **Drop**: Randomly set a large fraction (e.g., 90%) of task vector parameters to zero.
2. **Rescale**: Multiply the remaining parameters by $\frac{1}{1-p}$ (where $p$ is the drop rate) to preserve the expected output.

$$\tau_{\text{DARE}} = \text{Rescale}(\text{Drop}(\tau, p))$$

**Key insight**: Most parameter changes are redundant — the same capability can be achieved with many different weight configurations. Dropping random parameters barely hurts individual model quality but dramatically reduces interference during merging.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a painter's palette with 1,000 colors on it. Most of those colors are nearly identical — you have 50 shades of blue that all look the same. **DARE** is like randomly throwing away 90% of the paint blobs on the palette and then squeezing the remaining ones a bit harder (**rescale by 1/(1−p)**). Surprisingly, the painting looks almost identical because most of the thrown-away paint was redundant. The benefit: when you merge two painters' palettes, the surviving colors from each painter are less likely to clash. The **drop rate p** (typically 0.9, meaning 90% dropped) controls how aggressive the sparsification is. Drop too little and the palettes still fight; drop too much and you lose useful colors.

**When to use**: When merging models with overlapping specializations. DARE's sparsification reduces conflicts.

## Practical Uses

### Combining Capabilities

The most common use: you have a base model fine-tuned for different tasks and want a single model that does everything.

```text
Base model (Llama 3 8B)
├── Fine-tuned for code (CodeLlama-8B)
├── Fine-tuned for chat (Llama-3-8B-Chat)
└── Fine-tuned for math (MathLlama-8B)

Merged model: good at code + chat + math
```

### Cheap Ensembling

Instead of running 3 models at inference time (expensive), merge them into 1 model (same inference cost as a single model). You lose the diversity benefit of ensembling but gain deployment simplicity.

### Merging LoRA Adapters

LoRA adapters are small, task-specific weight deltas. You can merge multiple LoRA adapters into the base model:

$$\theta_{\text{merged}} = \theta_0 + \sum_{i=1}^{N} \alpha_i \cdot \text{LoRA}_i$$
<!-- eli5-skip: notation restatement -->

This is particularly useful for:
- **Multi-task serving**: One base model + multiple LoRA adapters, merged on-demand per request.
- **Adapter composition**: Combine adapters for code + math + chat into a single model.
- **Federated learning**: Each client trains a local LoRA, server merges them.

## Code Implementation

### Task Vector Merge

```python
import torch
from transformers import AutoModelForCausalLM

def task_vector_merge(
    base_model_path: str,
    finetuned_paths: list[str],
    output_path: str,
    scaling_coefficients: list[float] | None = None,
    merge_method: str = "linear",
):
    """Merge fine-tuned models via task arithmetic.
    
    Args:
        base_model_path: Path to the base model.
        finetuned_paths: Paths to fine-tuned model checkpoints.
        output_path: Where to save the merged model.
        scaling_coefficients: Alpha for each task vector. Defaults to uniform 1/N.
        merge_method: "linear", "ties", or "dare".
    """
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16)
    base_state = base_model.state_dict()
    
    # Compute task vectors (deltas from base)
    task_vectors = []
    for path in finetuned_paths:
        ft_model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16)
        ft_state = ft_model.state_dict()
        
        delta = {}
        for key in base_state:
            delta[key] = ft_state[key] - base_state[key]
        task_vectors.append(delta)
        del ft_model  # Free memory
    
    # Default scaling: uniform
    if scaling_coefficients is None:
        scaling_coefficients = [1.0 / len(task_vectors)] * len(task_vectors)
    
    # Merge
    if merge_method == "linear":
        merged_state = linear_merge(base_state, task_vectors, scaling_coefficients)
    elif merge_method == "ties":
        merged_state = ties_merge(base_state, task_vectors, scaling_coefficients)
    elif merge_method == "dare":
        merged_state = dare_merge(base_state, task_vectors, scaling_coefficients)
    else:
        raise ValueError(f"Unknown merge method: {merge_method}")
    
    # Save
    base_model.load_state_dict(merged_state)
    base_model.save_pretrained(output_path)
    print(f"Merged model saved to {output_path}")

def linear_merge(
    base_state: dict,
    task_vectors: list[dict],
    alphas: list[float],
) -> dict:
    """Simple linear merge: base + sum(alpha_i * delta_i)."""
    merged = {}
    for key in base_state:
        delta_sum = sum(alpha * tv[key] for alpha, tv in zip(alphas, task_vectors))
        merged[key] = base_state[key] + delta_sum
    return merged

def ties_merge(
    base_state: dict,
    task_vectors: list[dict],
    alphas: list[float],
    trim_ratio: float = 0.2,
) -> dict:
    """TIES-Merging: Trim, Elect sign, Resolve conflicts."""
    merged = {}
    for key in base_state:
        # Stack all task vectors for this parameter
        stacked = torch.stack([tv[key] for tv in task_vectors])  # (N, ...)
        
        # Step 1: Trim — zero out small changes
        threshold = torch.quantile(stacked.abs().float(), trim_ratio)
        stacked = torch.where(stacked.abs() > threshold, stacked, torch.zeros_like(stacked))
        
        # Step 2: Elect sign — majority sign for each parameter
        signs = torch.sign(stacked)
        majority_sign = torch.sign(signs.sum(dim=0))  # (...)
        
        # Step 3: Resolve — keep only values agreeing with majority sign
        resolved = torch.where(signs == majority_sign, stacked, torch.zeros_like(stacked))
        
        # Weighted sum of resolved deltas
        delta_sum = sum(alpha * resolved[i] for i, alpha in enumerate(alphas))
        merged[key] = base_state[key] + delta_sum
    
    return merged

def dare_merge(
    base_state: dict,
    task_vectors: list[dict],
    alphas: list[float],
    drop_rate: float = 0.9,
) -> dict:
    """DARE: Drop And REscale task vectors before merging."""
    merged = {}
    for key in base_state:
        deltas = []
        for tv in task_vectors:
            delta = tv[key]
            # Random drop
            mask = torch.bernoulli(torch.full_like(delta.float(), 1 - drop_rate))
            # Rescale to preserve expected value
            rescaled = delta * mask / (1 - drop_rate)
            deltas.append(rescaled)
        
        delta_sum = sum(alpha * d for alpha, d in zip(alphas, deltas))
        merged[key] = base_state[key] + delta_sum
    
    return merged
```

### LoRA Adapter Merging

```python
def merge_lora_adapters(
    base_model_path: str,
    adapter_paths: list[str],
    output_path: str,
    adapter_weights: list[float] | None = None,
):
    """Merge multiple LoRA adapters into the base model.
    
    Args:
        base_model_path: Path to the base model.
        adapter_paths: Paths to LoRA adapter directories.
        output_path: Where to save the merged model.
        adapter_weights: Weight for each adapter. Defaults to uniform.
    """
    from peft import PeftModel
    
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16)
    
    if adapter_weights is None:
        adapter_weights = [1.0 / len(adapter_paths)] * len(adapter_paths)
    
    # Load and merge each adapter
    for adapter_path, weight in zip(adapter_paths, adapter_weights):
        model_with_adapter = PeftModel.from_pretrained(base_model, adapter_path)
        
        # Scale the adapter weights
        for name, param in model_with_adapter.named_parameters():
            if "lora" in name:
                param.data *= weight
        
        # Merge adapter into base model
        model_with_adapter = model_with_adapter.merge_and_unload()
        base_model = model_with_adapter
    
    base_model.save_pretrained(output_path)
    print(f"Merged LoRA model saved to {output_path}")
```

## Interview Angle

- **"You have a code model and a chat model from the same base — options to get both capabilities?"** — Three approaches: (1) **Weight averaging**: Average the weights directly. Simplest, works well when the models are close in weight space. (2) **Task arithmetic**: Compute task vectors (deltas from base), add them. More principled, allows scaling. (3) **TIES/DARE**: Better for 3+ models with conflicts. Beyond merging: you could also do multi-task SFT (retrain on both datasets) or use LoRA adapters (swap per request). Merging is the cheapest — no training, no data needed.

- **"Why does model merging work at all?"** — Linear mode connectivity: for models fine-tuned from the same base, the loss landscape between them is approximately flat (no barriers). This means linear interpolation in weight space stays in good regions. The key prerequisite: shared initialization. Models from different base checkpoints generally can't be merged.

- **"When does merging fail?"** — (1) Models from different base checkpoints — no shared initialization, weight spaces are misaligned. (2) Models with very different training objectives — the task vectors conflict heavily. (3) Models fine-tuned with very different learning rates — weight magnitudes diverge. (4) Merging too many models — the combined deltas overwhelm the base model.

- **"TIES vs DARE vs simple averaging?"** — Simple averaging: best for 2 similar models. TIES: best for 3+ models with conflicts (trims noise, resolves sign conflicts). DARE: best for models with overlapping specializations (sparsification reduces interference). In practice, try simple averaging first. If quality drops, try TIES. If you're merging LoRA adapters, DARE works well.

- **"How do you evaluate a merged model?"** — Run the full benchmark suite for each capability you're merging. Compare against: (1) each individual fine-tuned model on its specialty, (2) the base model, (3) a multi-task retrained model. The merged model should be close to each specialist on its specialty (small merge tax) and significantly better than the base model on all tasks.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Merging models from different base checkpoints. Merging requires shared initialization — the weight spaces must be aligned. Models from different base checkpoints (e.g., Llama 3 and Mistral) generally can't be merged.
    - **Mistake:** Using scaling coefficient 1.0 for task addition. The combined deltas can overwhelm the base model. Start with $\alpha = 0.3$–$0.5$ and tune on a validation set. Higher isn't always better.
    - **Mistake:** Not evaluating each capability separately. The merged model might be good at task A but terrible at task B. Always evaluate each capability individually, not just an aggregate score.
    - **Mistake:** Expecting merging to match multi-task training. Merging is a cheap approximation — it preserves most but not all capabilities. If you need maximum quality, multi-task SFT is still better. Merging is for when you can't afford retraining.
    - **Mistake:** Ignoring LoRA rank when merging adapters. Higher-rank LoRA adapters have more parameters and can dominate lower-rank ones. Normalize by rank or use explicit scaling.

## Connections

- **→ [Post-Training Pipeline](post-training-pipeline.md)**: Merging is an alternative to iterative retraining. Instead of retraining on combined data, merge the checkpoints directly.
- **→ [LLM Fine-Tuning](../llm-internals/index.md)**: Merging requires understanding how fine-tuning changes weights. LoRA merging builds on LoRA fine-tuning.
- **→ [RLHF & Alignment](preference-optimization-advanced.md)**: You can merge aligned models with capability models — e.g., merge a safety-aligned model with a reasoning-trained model.
- **→ [Reasoning Distillation](../reasoning/reasoning-distillation.md)**: Distilled reasoning models can be merged with other capability models via task arithmetic.
- **→ [Inference Optimization](../inference-optimization/index.md)**: Merged models have the same inference cost as a single model — much cheaper than running multiple models.

## Knowledge Check

??? question "1. Why does model merging work for fine-tuned models from the same base?"
    Linear mode connectivity: for models sharing the same initialization, the loss landscape between them is approximately flat. Linear interpolation in weight space stays in good regions. The key is shared initialization — the task vectors (deltas from base) are computed relative to the same reference point, so they're in the same coordinate system.

??? question "2. What is a task vector and how is it used in task arithmetic?"
    A task vector is the difference between a fine-tuned model and its base: τ = θ_finetuned - θ_base. Task arithmetic adds task vectors to combine capabilities: θ_merged = θ_base + α·(τ₁ + τ₂). Task vectors can also be subtracted to remove capabilities (task negation).

??? question "3. What problem does TIES-Merging solve?"
    When merging 3+ models, naive averaging is hurt by redundant small parameter changes and conflicting signs. TIES trims small changes (noise), elects the majority sign for each parameter, and resolves conflicts by keeping only sign-agreeing values. This produces cleaner, more compatible merges.

??? question "4. When would you choose model merging over multi-task retraining?"
    When you can't afford retraining (no data, no compute, no time), when you need to combine capabilities from independently trained models, when you want to merge LoRA adapters for multi-task serving, or when you need a quick prototype. Merging is cheaper but has a quality trade-off — it preserves most but not all capabilities.

??? question "5. How do you merge LoRA adapters into a base model?"
    For each adapter: load it onto the base model, scale the LoRA weights by the desired coefficient, then merge-and-unload (this adds the LoRA deltas to the base weights). Repeat for each adapter. The result is a single dense model with all adapter capabilities baked in. This is useful for multi-task serving without adapter swapping overhead.
