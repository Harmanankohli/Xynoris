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

linkStyle default stroke:#888,stroke-width:1.5px;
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

**Uniform soup**: Equal weights for all models. Simple but ignores quality differences.

**Greedy soup**: Add models one at a time, keep the addition only if it improves on a validation set. Quality-aware but requires evaluation.

**Learned soup**: Learn the mixing coefficients $\alpha_i$ on a validation set:

$$\theta_{\text{merged}} = \sum_{i=1}^{N} \alpha_i \theta_i, \quad \alpha_i \geq 0, \quad \sum_i \alpha_i = 1$$

???+ eli5 "🧸 Explain Like I'm 5"
    Weight averaging is exactly what it sounds like: take N fine-tuned models, add up all their
    weight tensors element-by-element, then divide by N. The result is a single model whose
    weights are the average of all parents. This works surprisingly well because fine-tuned models
    that started from the same base tend to live in the same loss basin — averaging stays in that
    basin and often lands at a flatter, more generalizable point. The learned soup generalizes
    this: instead of equal weights 1/N, learn coefficients α_i (with α_i ≥ 0 and Σα_i = 1)
    that minimize validation loss — giving more weight to better models.



The learned coefficients determine each model's contribution to the final merged weights.

### Task Arithmetic

Each fine-tuned model is represented as a **task vector** — the difference from the base model:

$$\tau_i = \theta_i - \theta_0$$


where $\theta_0$ is the base model and $\theta_i$ is the fine-tuned model.

???+ eli5 "🧸 Explain Like I'm 5"
    To merge capabilities, first isolate what each fine-tuning run actually added. Think of the base model as a blank canvas and two painters working independently — one adding code skills, one adding chat skills. Each painter's contribution (the "task vector") is exactly the difference between their finished painting and the blank canvas: fine-tuned weights minus base weights. This subtraction isolates each painter's brushstrokes. Now you can recombine them: add both sets of strokes back onto a fresh blank canvas and get a model with both abilities.

**Task addition**: Combine capabilities by adding task vectors:

$$\theta_{\text{merged}} = \theta_0 + \alpha \sum_{i=1}^{N} \tau_i$$


where $\alpha$ is a scaling coefficient (typically 0.3–1.0).

???+ eli5 "🧸 Explain Like I'm 5"
    Once you've isolated each capability's task vector, merging is just painting all the brushstrokes onto one blank canvas. Start from the base model and add the code task vector plus the chat task vector. A scaling coefficient (typically 0.3–1.0) controls how intensely each set of strokes lands — too high and the colors mix into mud (interference); too low and barely anything shows through. The merged model inherits both abilities. Empirically, models are surprisingly tolerant: you can often combine 3-4 fine-tunes without significant quality loss in any of them.

**Task negation**: Remove a capability by subtracting its task vector:

$$\theta_{\text{debiased}} = \theta_0 - \alpha \cdot \tau_{\text{bias}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Task Arithmetic, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


This can remove unwanted behaviors (e.g., bias, toxicity) without retraining.

### Spherical Linear Interpolation (SLERP)

Instead of linear interpolation in Euclidean space, interpolate on the **unit hypersphere**:

$$\theta_{\text{merged}} = \frac{\sin((1-\alpha)\omega)}{\sin \omega} \theta_1 + \frac{\sin(\alpha \omega)}{\sin \omega} \theta_2$$


where $\omega = \arccos\left(\frac{\theta_1 \cdot \theta_2}{\|\theta_1\| \|\theta_2\|}\right)$ is the angle between the weight vectors.

**When to use**: When the two models have very different weight magnitudes. SLERP normalizes the interpolation, preventing one model from dominating.

### TIES-Merging

**Problem**: Naive merging can be hurt by redundant or conflicting parameters. TIES addresses this with three steps:

1. **Trim**: Remove small parameter changes (below a threshold). These are noise, not signal.
2. **Elect**: For each parameter, elect the sign (+ or -) that has the most support across models.
3. **Resolve**: For conflicting parameters, keep only the values that agree with the elected sign.

$$\tau_{\text{TIES}} = \text{Resolve}(\text{Elect}(\text{Trim}(\tau_1, \ldots, \tau_N)))$$


**When to use**: When merging 3+ models with potential conflicts. TIES removes the noise and resolves conflicts before merging.

### DARE (Drop And REscale)

**Problem**: Fine-tuning creates many small, redundant parameter changes that interfere during merging.

**DARE approach**:
1. **Drop**: Randomly set a large fraction (e.g., 90%) of task vector parameters to zero.
2. **Rescale**: Multiply the remaining parameters by $\frac{1}{1-p}$ (where $p$ is the drop rate) to preserve the expected output.

$$\tau_{\text{DARE}} = \text{Rescale}(\text{Drop}(\tau, p))$$


**Key insight**: Most parameter changes are redundant — the same capability can be achieved with many different weight configurations. Dropping random parameters barely hurts individual model quality but dramatically reduces interference during merging.

???+ eli5 "🧸 Explain Like I'm 5"
    When two models share similar base training, their task vectors have many small, near-redundant updates that interfere during merging. DARE randomly drops 90% of each task vector's entries (sets them to zero), then rescales the surviving 10% upward to preserve the total magnitude. The dropped entries were mostly redundant noise — each model behaves nearly identically with or without them. But when merging, those redundant values from different models conflict. By making each task vector sparse before merging, DARE dramatically reduces interference. The drop rate controls the sparsity: higher = less interference, but also less unique capability retained.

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

???+ eli5 "🧸 Explain Like I'm 5"
    Each LoRA adapter is a small weight delta (ΔW = BA where B and A are low-rank matrices)
    trained for a specific task. LoRA merging adds the deltas back into the base model: θ_merged =
    θ₀ + Σ α_i·LoRA_i. Each α_i controls how much of that task's adapter to include. Set
    α_code=1.0, α_math=0.5 to get a model that's fully specialized for code and half-specialized
    for math. The result is a single set of weights with no extra inference overhead — the adapter
    is baked in. You can recompute the original adapters later by subtracting θ₀ if needed.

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
<div class="flashcard-deck" data-deck-id="model-merging" data-cards='[{"front": "Why does model merging work for fine-tuned models from the same base?", "back": "Linear mode connectivity holds: for models sharing initialization, the loss landscape between them is approximately flat. Task vectors are computed relative to the same reference point in the same coordinate system."}, {"front": "What is a task vector and how is it used?", "back": "A task vector is the difference between a fine-tuned model and its base: theta_finetuned - theta_base. Task arithmetic adds them: theta_merged = theta_base + alpha times (tau_1 + tau_2). Vectors can also be subtracted to remove capabilities."}, {"front": "What problem does TIES-Merging solve?", "back": "When merging 3+ models, naive averaging is hurt by redundant small changes and conflicting signs. TIES trims small changes, elects the majority sign, and resolves conflicts by keeping only sign-agreeing values."}, {"front": "When would you choose model merging over multi-task retraining?", "back": "When you cannot afford retraining due to lack of data, compute, or time. When combining independently trained models or merging LoRA adapters for multi-task serving. Cheaper but has a quality trade-off."}, {"front": "How does DARE improve model merging?", "back": "DARE randomly drops 90% of task vector parameters and rescales the remainder. Most parameter changes are redundant, so dropping them barely hurts individual quality but dramatically reduces interference during merging."}, {"front": "How do you merge multiple LoRA adapters into a base model?", "back": "For each adapter, load it onto the base model, scale the LoRA weights by the desired coefficient, then merge-and-unload. The result is a single dense model with all adapter capabilities baked in."}, {"front": "When does model merging typically fail?", "back": "When models come from different base checkpoints without shared initialization, have very different training objectives causing heavy task vector conflicts, or when merging too many models overwhelms the base model."}]'></div>

