---
title: "Mechanistic Interpretability"
tags:
  - genai
  - llm-internals
  - mechanistic-interpretability
  - interpretability
  - safety
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Mechanistic Interpretability

Mechanistic interpretability (mech interp) reverse-engineers the internal computations of neural networks — not just what they output, but how and why they produce those outputs. Unlike black-box explanations, it aims to understand the actual circuits and features that drive model behavior.

## TL;DR

Mechanistic interpretability seeks to understand neural networks at the level of individual features, circuits, and algorithms. Key findings: individual neurons are not the right unit of analysis — features are distributed across neurons (superposition), and single neurons often represent multiple unrelated concepts. Induction heads are a concrete circuit that implements in-context learning via a "pattern matching" algorithm. Sparse autoencoders (SAEs) decompose model activations into interpretable feature directions. Activation patching and ablation are the primary tools for identifying causal circuits. The field matters for safety: understanding what a model "knows" and how it makes decisions is essential for detecting deception, bias, and misuse.

## Intuition

Imagine you're given a complex machine with no documentation. Mechanistic interpretability is like opening the machine, tracing the wires, and figuring out what each component does. But there's a twist: the machine wasn't designed with neat modules — it was trained, and the "wires" are entangled in ways that don't map to human-understandable components.

The key insight: a single neuron might encode "cat ears" AND "the number 7" AND "the concept of sadness" simultaneously. This is **superposition** — the network uses its limited neurons to encode many more features by spreading them across distributed directions in activation space.

## How It Works

### Features vs Neurons

The naive approach to interpretability: look at individual neurons, see what activates them, call that their "meaning." This fails because of **polysemanticity** — a single neuron responds to multiple unrelated concepts.

The alternative: **features** are directions in activation space, not individual neurons. A feature is a linear combination of neuron activations:

$$f = \mathbf{w}^\top \mathbf{h}$$

???+ eli5 "🧸 Explain Like I'm 5"
    A feature f = w^T h is just a dot product: take the activation vector h (one number per neuron),
    pick a direction w in that space, and the dot product tells you how strongly the feature is
    present. Think of h as a point in a room, and w as a flashlight beam direction — f is the
    length of the shadow cast in that direction. A single neuron only asks "is neuron #42 active?"
    (one coordinate). A feature direction asks "is the activation cloud pointing northeast?" —
    a much richer question. This lets one neuron participate in many features, and one feature
    span many neurons, explaining polysemanticity.

where $\mathbf{h}$ is the activation vector and $\mathbf{w}$ is the feature direction. Features can be more interpretable than neurons because the network encodes them as meaningful directions even when individual neurons are polysemantic.

### Superposition Hypothesis

The superposition hypothesis (Elhage et al., 2022): networks represent more features than they have dimensions by encoding features in nearly-orthogonal directions. This works because:

1. Features are sparse (most features are inactive for any given input)
2. Nearly-orthogonal directions can be approximately recovered even when there are more features than dimensions
3. The cost of interference between features is small when features are sparse

```mermaid
graph TD
    A["n neurons"] --> B["Can represent ~n features naively"]
    A --> C["Can represent >>n features via superposition"]
    C --> D["Features are nearly-orthogonal directions"]
    D --> E["Recoverable via sparse autoencoders"]
    C --> F["Works because features are sparse"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

This explains why neural networks are hard to interpret — the features we care about are not aligned with individual neurons but are distributed across the network.

### Induction Heads

Induction heads (Olsson et al., 2022) are a concrete, interpretable circuit found in transformers. They implement a simple algorithm:

**Pattern**: "A B ... A" → predict "B"

The circuit works in two steps across two attention heads:
1. **Previous token head** (in earlier layers): Copies information from the previous token into the current position
2. **Induction head** (in later layers): Uses the current token's query to find a match in previous positions, then copies the next token from those matches

```text
Sequence: "the cat sat on the [mat]"
              ↑         ↑
         Previous token head copies "the" at position 4
         Induction head matches position 4 "the" with position 0 "the"
         Copies "cat" (token after position 0) → predicts "cat" at position 5
```

Induction heads are causally responsible for a large fraction of in-context learning. When they're ablated, the model's ability to perform in-context tasks drops dramatically.

### Sparse Autoencoders for Feature Extraction

Sparse autoencoders (SAEs) decompose model activations into interpretable features:

$$\text{SAE}: \mathbf{h} \rightarrow \text{Decoder}(\text{Encoder}(\mathbf{h})) \approx \mathbf{h}$$

The encoder maps to a much higher-dimensional space (overcomplete), but with a sparsity penalty:

$$\mathcal{L} = \|\mathbf{h} - W_d(W_e\mathbf{h} + b_e)\|^2 + \lambda \|W_e\mathbf{h} + b_e\|_1$$

???+ eli5 "🧸 Explain Like I'm 5"
    A sparse autoencoder tries to reconstruct the activation h from a small set of "feature lights"
    that are mostly off. The encoder W_e maps h to a much larger space (overcomplete), producing a
    latent code z = W_e·h + b_e. The decoder W_d maps z back to approximately h. The first loss
    term ‖h - W_d·z‖² penalizes reconstruction error — we want to faithfully recover h. The
    second term λ·‖z‖₁ is the L1 sparsity penalty — it pushes most entries of z toward zero,
    so only a few features "light up" per input. Each lit-up dimension becomes an interpretable
    feature: researchers can look at what inputs activate that dimension and label it (e.g.,
    "code with bugs" or "legal language").

Each dimension of the SAE's latent space corresponds to a potential feature direction. By examining what activates each SAE dimension, researchers can identify interpretable features like "code containing bugs," "legal language," "mentions of specific topics," etc.

**Results from scaling SAEs**: Researchers at Anthropic trained SAEs on Claude Sonnet and found thousands of interpretable features, including abstract concepts like "deception," "sycophancy," and specific factual associations.

### Circuits and Activation Patching

A **circuit** is a subgraph of the model's computation that implements a specific behavior. Finding circuits requires causal interventions:

**Activation patching** (also called causal tracing):
1. Run the model on a "clean" input that exhibits the behavior of interest
2. Run on a "corrupted" input where the behavior is different
3. Replace activations at specific positions/layers in the corrupted run with clean activations
4. If the behavior recovers, those activations are causally important

$$\text{Effect}(l, p) = \text{Score}(\text{patch}(l, p)) - \text{Score}(\text{corrupted})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Activation patching answers: "which neurons/positions caused this behavior?" Run the model
    on a clean input where the behavior works, and a corrupted input where it breaks. Then
    transplant one activation (at layer l, token position p) from the clean run into the corrupted
    run — if the behavior comes back, that activation was causally responsible. Effect(l,p) quantifies
    it: the score on the patched run minus the score on the fully corrupted run. A big positive
    Effect means that location matters; near zero means it's irrelevant. Sweeping over all (l,p)
    pairs produces a heatmap of "where the information lives" — the circuits researchers use to
    explain model behavior.

where $\text{patch}(l, p)$ means replacing layer $l$, position $p$ activations from the clean run.

**Ablation**: Setting specific activations to zero (or their mean) and measuring the effect on output. This is less precise than patching but simpler.

```mermaid
graph LR
    A["Clean Input"] --> B["Clean Run: get activations"]
    C["Corrupted Input"] --> D["Corrupted Run"]
    B --> E["Patch activations at (layer, pos)"]
    D --> E
    E --> F["Patched Run"]
    F --> G["Measure behavior recovery"]
    G --> H["Identify causal components"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Probing vs Mech Interp

**Probing**: Train a linear classifier on internal representations to test whether specific information is encoded.
- Simple and well-understood
- Can detect information presence but not how it's used
- Risk: the probe itself may learn the task, not the model

**Mechanistic interpretability**: Trace the actual computation to understand how information flows.
- More labor-intensive
- Provides causal understanding, not just correlational
- Enables intervention (changing the model's behavior by modifying specific circuits)

The key distinction: probing tells you "this information is in the representation." Mech interp tells you "this information flows through this circuit and is used to produce this output."

### Why It Matters: Safety and Steering

Mech interp has concrete applications for AI safety:

**Safety auditing**: Understanding what a model "knows" internally can reveal memorized private data, biased associations, or deceptive behaviors that aren't visible in outputs.

**Steering**: If you identify a feature direction corresponding to "honesty" or "helpfulness," you can add a multiple of that direction to activations during inference, biasing the model toward the desired behavior without fine-tuning.

**Deception detection**: If a model has learned to behave differently when it knows it's being tested vs deployed, mech interp could (in principle) detect the internal features that track this distinction.

**Understanding failures**: When a model fails in unexpected ways, mech interp can identify the circuits responsible, enabling targeted fixes.

## Key Concepts

### Feature Direction

A feature direction in the residual stream can be detected by projecting activations onto a learned vector.

$$f = \mathbf{w}^\top \mathbf{h}$$


Features correspond to interpretable concepts that activate along specific directions.

???+ eli5 "🧸 Explain Like I'm 5"
    A "feature" in a neural network isn't a single neuron — it's a direction in the space of all neuron activations. Imagine a giant spreadsheet where each column is a neuron's activity and each row is one input. A feature is a specific pattern across columns — like "all the neurons that together encode honesty." To measure how strongly that feature fires, take a dot product between the activation vector (the current row) and the feature's direction vector (the pattern). A high result means the feature is strongly present. Multiple features can coexist because each is a different direction — the same neurons can participate in encoding many different features simultaneously.

### Sparse Autoencoder Objective

Sparse autoencoders learn a sparse decomposition of the residual stream into interpretable features.

$$\mathcal{L} = \|\mathbf{h} - W_d \cdot \text{ReLU}(W_e\mathbf{h} + b_e)\|^2 + \lambda \|\text{ReLU}(W_e\mathbf{h} + b_e)\|_1$$


The reconstruction and sparsity terms balance fidelity against interpretability.

???+ eli5 "🧸 Explain Like I'm 5"
    A sparse autoencoder learns to compress activations into a small set of interpretable features and then reconstruct the original. Two competing forces shape this: reconstruction quality (the output should closely match the input — minimize the gap) and sparsity (only a few features should be active at once — penalize having too many non-zero codes). Together they force the learned features to be interpretable: if you need a sparse set to reconstruct "code review context," the sparse features might correspond to concepts like "code bug" or "variable naming" rather than arbitrary blends of neurons. The sparsity penalty strength controls how interpretable vs. accurate the features are.

### Activation Patching

Activation patching measures a component's causal contribution by replacing its activation with a counterfactual.

$$\text{Effect}(l, p) = \text{Score}(\text{corrupted with patch at } l, p) - \text{Score}(\text{fully corrupted})$$


Patching reveals which layers and positions are causally responsible for the model's outputs.

???+ eli5 "🧸 Explain Like I'm 5"
    Activation patching is a causal debugging technique: take a working version of the model and a broken version (corrupted input), then surgically swap one component's activations from the working version into the broken one. If the model's output recovers, that component was causally responsible. The recovery amount measures the causal effect — how much of the output change was due to that specific layer and position. This distinguishes causation from correlation: a component that merely correlates with the right answer won't fix the broken output when patched in; one that drives the answer will.

### Logit Attribution

The final logit can be decomposed into additive contributions from each attention head and MLP layer.

$$\text{logit}_{\text{final}} = \mathbf{W}_{\text{out}} \cdot \left(\sum_{l} \sum_{h} \text{head}_{l,h}(\mathbf{x})\right)$$


Decomposing the final logit into contributions from each attention head and MLP layer reveals which components are responsible for each prediction.

???+ eli5 "🧸 Explain Like I'm 5"
    The final logit (the model's raw preference score for a specific next token) is the sum of contributions from every attention head and MLP layer in the network. Like a group project where each team member adds a piece to the final grade. By computing each component's individual contribution to the final logit, you can see exactly which head at which layer pushed the model toward "cat" versus "dog." This is logit attribution: tracing the model's decision back to the specific circuit elements that drove it. It converts the black box into something you can read like a gradebook.

## Code Implementation

### Simple Activation Patching

```python
import torch
import torch.nn as nn

class ActivationPatcher:
    """Minimal activation patching for a transformer."""

    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.cached_activations = {}

    def cache_activation(self, name):
        """Register a forward hook to cache activations."""
        def hook_fn(module, input, output):
            self.cached_activations[name] = output.detach()
        return hook_fn

    def patch_activation(self, name, cached):
        """Register a forward hook that replaces activations."""
        def hook_fn(module, input, output):
            if name in cached:
                return cached[name]
            return output
        return hook_fn

    def run_with_cache(self, input_ids, layer_name, layer_module):
        """Run the model and cache activations at a specific layer."""
        handle = layer_module.register_forward_hook(self.cache_activation(layer_name))
        with torch.no_grad():
            output = self.model(input_ids)
        handle.remove()
        return output

    def run_with_patch(self, input_ids, layer_name, layer_module, cached_activation):
        """Run the model with patched activations at a specific layer."""
        handle = layer_module.register_forward_hook(
            self.patch_activation(layer_name, {layer_name: cached_activation})
        )
        with torch.no_grad():
            output = self.model(input_ids)
        handle.remove()
        return output


def compute_patching_effect(model, clean_input, corrupt_input, layer_module,
                            layer_name, score_fn):
    """
    Compute activation patching effect for a single layer.

    Args:
        model: The transformer model
        clean_input: Input where behavior works correctly
        corrupt_input: Input where behavior is broken
        layer_module: The nn.Module for the target layer
        layer_name: Name for caching
        score_fn: Function that measures the behavior of interest
    Returns:
        Patching effect score
    """
    patcher = ActivationPatcher(model)

    # Get clean and corrupted outputs
    clean_out = patcher.run_with_cache(clean_input, layer_name, layer_module)
    clean_activation = patcher.cached_activations[layer_name]
    corrupt_score = score_fn(model(corrupt_input))

    # Patch clean activation into corrupted run
    patched_out = patcher.run_with_patch(
        corrupt_input, layer_name, layer_module, clean_activation
    )
    patched_score = score_fn(patched_out)

    return patched_score - corrupt_score
```

## Interview Angle

**What interviewers ask:**

- "What is mechanistic interpretability?" — The study of reverse-engineering the internal computations of neural networks to understand how they produce specific behaviors. Unlike black-box interpretability (SHAP, LIME), mech interp examines the actual weights, activations, and circuits inside the model to identify the algorithms it has learned.
- "How would you audit a model for bias using interpretability?" — Three complementary approaches: (1) Probe internal representations for bias-related features (e.g., gender-directions in embedding space); (2) Use SAEs to find features that correlate with protected attributes; (3) Activation patching to identify circuits that propagate demographic information to outputs. Mech interp can detect biases that are hidden in the model's internal reasoning even when outputs appear neutral.
- "What is the superposition hypothesis and why does it matter?" — Networks represent more features than they have neurons by encoding features in nearly-orthogonal directions in activation space. This works because features are sparse. It matters because it explains why individual neurons are not interpretable — the features we care about are distributed across neurons, not aligned with them. SAEs are the tool for decomposing these superposed representations.
- "What are induction heads and why are they important?" — Induction heads are a two-step circuit that implements "A B ... A → predict B" pattern matching. They consist of a previous-token head and an induction head that matches current tokens to past occurrences and copies the next token. They're causally responsible for a significant fraction of in-context learning — ablating them dramatically reduces the model's few-shot learning ability.
- "How do sparse autoencoders work for feature discovery?" — SAEs project model activations into a much higher-dimensional space with a sparsity penalty. Each dimension of the high-dimensional space corresponds to a potential feature direction. By examining which inputs activate each SAE dimension, researchers can identify interpretable features. The sparsity penalty ensures each input activates only a few features, making them more interpretable than the original polysemantic neurons.
- "What's the difference between probing and mechanistic interpretability?" — Probing trains a linear classifier on internal representations to test if specific information is encoded. It answers "is this information present?" but not "how is it used?" Mech interp traces the actual computation to understand information flow, providing causal rather than just correlational understanding. Probing is faster but less informative.

**What they look for:**

- Understanding that features are directions, not neurons (superposition)
- Knowledge of concrete circuits (induction heads) and their significance
- Familiarity with SAEs as the primary tool for feature discovery
- Appreciation for the safety implications (deception detection, bias auditing)

## Common Mistakes & Misconceptions

- **Interpreting individual neurons as features**: Due to superposition, individual neurons are typically polysemantic. The meaningful units are features — directions in activation space that may span many neurons.
- **Thinking mech interp is just "looking at weights"**: It's primarily about causal interventions (activation patching, ablation) that establish what components actually do, not just what they look like.
- **Assuming SAE features are ground truth**: SAEs learn a decomposition, but the decomposition depends on the SAE's architecture, training data, and sparsity coefficient. Different SAEs can find different features for the same model.
- **Confusing correlation with causation in probing**: A probe finding that a layer encodes gender information doesn't mean the model uses that information for its outputs. Activation patching is needed to establish causal links. A linear probe can extract information from a representation even if the model never routes that information to its output.
- **Thinking mech interp is solved**: The field is early-stage. Current techniques work on small models and simple circuits. Scaling to frontier models with billions of parameters is an open challenge. Current SAEs on frontier models find thousands of features, but the model likely has millions of meaningful features.
- **Over-relying on attention visualization**: Attention weights don't always reflect the model's actual reasoning. Attention can be uniform or focused on irrelevant tokens while the model uses MLPs or residual connections to carry the important information. Always validate attention-based hypotheses with activation patching.
- **Ignoring the residual stream**: In transformers, the residual stream accumulates information across layers. Ablating a single head may not remove its contribution because the information has already been written to the residual stream and copied by later layers.
- **Not distinguishing features from behaviors**: A feature is a direction in activation space; a behavior is an input-output mapping. A single behavior may involve many features, and a single feature may contribute to many behaviors. Don't conflate the two.
- **Scaling SAEs naively**: Training larger SAEs on larger models requires careful tuning of the sparsity coefficient. Too sparse = missing features; too dense = features are not interpretable.

## Connections

- **[Model Explainability](../../ml-fundamentals/model-explainability.md)**: Mech interp is a complement to traditional explainability (SHAP, LIME). SHAP tells you which input features matter; mech interp tells you how the model processes those features internally.
- **[Attention Mechanisms](../../deep-learning/architectures/attention-mechanisms.md)**: Understanding attention patterns is a key tool in mech interp. Attention rollout, attention attribution, and induction head analysis all examine attention matrices.
- **[Transformers](../../deep-learning/architectures/transformers.md)**: Mech interp has been most successful on transformers because the residual stream provides a clear information highway to trace. The residual stream, attention heads, and MLPs are the primary objects of study.
- **[Positional Encodings](positional-encodings.md)**: Mech interp has revealed how positional encodings interact with attention heads to implement algorithms like induction.
- **[Privacy-Preserving ML](../../ml-fundamentals/privacy-preserving-ml.md)**: Mech interp can detect memorized private data in models, connecting to privacy concerns and training-data extraction attacks.
- **[Decoding Strategies](decoding-strategies.md)**: Understanding how the model's internal representations map to token probabilities helps explain why certain decoding strategies (temperature, top-k, nucleus sampling) work differently across model families.

## Knowledge Check

??? question "What is superposition and why does it make interpretability hard?"
    Superposition is the phenomenon where neural networks represent more features than they have dimensions by encoding features in nearly-orthogonal directions in activation space. This works because features are sparse (most are inactive for any given input). It makes interpretability hard because individual neurons are polysemantic — they encode multiple unrelated features simultaneously — so looking at individual neurons doesn't reveal clean, interpretable concepts.

??? question "What are induction heads and how do they work?"
    Induction heads are a two-head circuit that implements "A B ... A → predict B" pattern matching. The first head (previous-token head) copies information from the previous token into the current position. The second head (induction head) uses the current token's query to find matching tokens in the past, then copies the token that followed those matches. They are causally responsible for a significant fraction of in-context learning.

??? question "How do sparse autoencoders discover interpretable features?"
    SAEs project model activations into a much higher-dimensional space (overcomplete) with a sparsity penalty. The sparsity ensures each input activates only a few dimensions. Each dimension of the SAE's latent space corresponds to a feature direction. By examining what inputs activate each dimension, researchers can identify interpretable features like "code containing bugs" or "mentions of specific topics."

??? question "What is activation patching and how does it identify causal circuits?"
    Activation patching runs the model on a clean input and a corrupted input, then replaces activations at specific layers/positions in the corrupted run with clean activations. If the behavior of interest recovers after patching at a specific (layer, position), those activations are causally important for the behavior. This identifies the actual causal pathway, not just correlations.

??? question "How could mechanistic interpretability help with AI safety?"
    Mech interp can: (1) detect memorized private data or biased associations in internal representations; (2) identify features tracking deception or sycophancy, enabling monitoring; (3) enable steering by adding feature directions during inference to bias toward desired behaviors; (4) reveal internal computations that differ between testing and deployment contexts (deception detection). It provides a window into the model's actual reasoning, not just its outputs.

<div class="flashcard-deck" data-deck-id="mechanistic-interpretability" data-cards='[
  {"front": "What is mechanistic interpretability?", "back": "The study of reverse-engineering neural network internal computations to understand how they produce specific behaviors through analyzing weights, activations, and circuits."},
  {"front": "What is superposition and why does it matter?", "back": "Networks represent more features than neurons by encoding them in nearly-orthogonal activation directions. This explains why individual neurons are polysemantic and not the right unit of analysis."},
  {"front": "What are induction heads and what do they do?", "back": "A two-step circuit implementing pattern matching: a previous-token head copies token info, then an induction head matches current tokens to past occurrences and predicts the next token. They enable in-context learning."},
  {"front": "How do sparse autoencoders discover features?", "back": "SAEs project activations into a higher-dimensional space with a sparsity penalty. Each latent dimension corresponds to a feature direction, and examining which inputs activate it reveals interpretable concepts."},
  {"front": "What is activation patching?", "back": "A causal intervention that replaces activations in a corrupted run with clean activations. If the target behavior recovers, those activations are causally important for it."},
  {"front": "What is the difference between probing and mechanistic interpretability?", "back": "Probing tests if information is present in representations (correlational). Mech interp traces actual computation to understand information flow (causal)."}
]'></div>

