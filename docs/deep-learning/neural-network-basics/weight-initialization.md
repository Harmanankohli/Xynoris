---
title: Weight Initialization
tags:
  - neural-networks
  - "difficulty: beginner"
  - "company: google"
  - "company: meta"
last_reviewed: 2026-07
---

# Weight Initialization

## TL;DR

Before training starts, every weight in a neural network needs a starting value. **Bad starting values break training completely**: if weights start too small, signals fade to zero as they pass through layers (the network goes silent). If they start too large, signals explode to infinity (the network goes haywire). **Good initialization** sets weights to carefully chosen small random values so signals stay at a healthy size throughout the entire network. The specific formula depends on which activation function you are using (ReLU networks need different starting values than sigmoid networks).

## Intuition

Imagine building a tower of amplifiers. If each amplifier slightly increases the signal, the tower of 100 amplifiers will produce ear-splitting noise. If each one slightly dampens the signal, the tower produces silence. Weight initialization is about calibrating each amplifier so the signal comes out at roughly the same strength it went in.

!!! tip "Analogy"
    Think of each layer as a relay station in a phone chain. If each station boosts the message volume by 2x, after 20 stations the message is unintelligible static (exploding activations). If each station cuts volume by 50%, after 20 stations you can't hear anything (vanishing activations). Good initialization is like tuning each relay to preserve the message volume — the signal stays clear through the entire chain.

The goal: the variance of the output should be roughly equal to the variance of the input, and the variance of gradients should be roughly equal at every layer during backpropagation.

## How It Works

### The Problem with Naive Initialization

**All zeros:** Every neuron computes the same output, receives the same gradient, and updates identically. The network can never break symmetry — it's equivalent to having one neuron. This is the "symmetry problem."

**Small random (e.g., $\mathcal{N}(0, 0.01^2)$):** Activations shrink toward zero as they pass through layers (each layer multiplies by a small random matrix). Gradients vanish. Training stalls in early layers.

**Large random (e.g., $\mathcal{N}(0, 1^2)$):** Activations explode in magnitude. Sigmoid/tanh saturate. Gradients vanish at saturation or explode if using ReLU.

### Xavier (Glorot) Initialization

Designed to preserve variance through sigmoid and tanh activations.

**Derivation:** For a layer with $n_{\text{in}}$ inputs and $n_{\text{out}}$ outputs, if weights are drawn from a distribution with zero mean and variance $\text{Var}(w) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$, then the variance of the output equals the variance of the input (under assumptions of linearity and independence).

**Uniform variant:**

$$W \sim \mathcal{U}\left[-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, \; \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **n_in** is the number of inputs to this layer (fan-in) and **n_out** is the number of outputs (fan-out). **W** is sampled uniformly at random from the range **[−limit, +limit]** where **limit = √(6 / (n_in + n_out))**. The idea: the bigger the layer (more connections), the smaller each individual weight should be, so the variance of the output stays close to the variance of the input. Using both **n_in** and **n_out** balances the signal in both the forward pass and the backward pass.

**Normal variant:**

$$W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}} + n_{\text{out}}}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Same goal, different shape: weights are drawn from a normal (bell-curve) distribution centered at 0 with variance **2 / (n_in + n_out)**. Larger layers get smaller variance so activations don't explode. The 2 in the numerator comes from the math of variance preservation through symmetric activations like sigmoid and tanh. In practice, the uniform and normal variants perform similarly — PyTorch's `xavier_uniform_` and `xavier_normal_` implement these directly.

**When to use:** Sigmoid, tanh, or linear activations. Not ideal for ReLU (underestimates variance because ReLU zeros out half the activations).

### He (Kaiming) Initialization

Designed specifically for ReLU and its variants. Accounts for the fact that ReLU zeros out roughly half the activations (negative values).

**Derivation:** With ReLU, the effective variance is halved. He initialization compensates by using $\text{Var}(w) = \frac{2}{n_{\text{in}}}$.

**Normal variant:**

$$W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}}}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    ReLU kills roughly half its inputs (the negative ones), which halves the variance of the layer's output. He initialization compensates by doubling the variance target: **2 / n_in** instead of Xavier's **2 / (n_in + n_out)**. Only **n_in** (fan-in) appears because the forward-pass variance depends on how many inputs each neuron receives, not how many outputs it produces. The result: activations stay at a usable scale — not shrinking to zero, not exploding — even in 50+ layer ReLU networks.

**When to use:** ReLU, Leaky ReLU, and their variants. This is the default for modern deep networks.

### Leaky ReLU Variant

For Leaky ReLU with negative slope $a$:

$$\text{Var}(w) = \frac{2}{(1 + a^2) \cdot n_{\text{in}}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **a** is the negative slope of Leaky ReLU (typically 0.01). Standard He uses **2 / n_in** because ReLU kills exactly half the activations (slope = 0 on the negative side). Leaky ReLU keeps a fraction **a** of the signal on the negative side, so it doesn't kill quite half — the effective fraction killed is **(1 − a²) / 2** less. The denominator **(1 + a²) · n_in** adjusts for this: when **a = 0**, it collapses to **2 / n_in** (standard He); when **a = 0.01**, the adjustment is tiny (≈ 2.0001 / n_in).

When $a = 0.01$, this is very close to standard He initialization.

### Orthogonal Initialization

Initializes weight matrices as orthogonal (or semi-orthogonal) matrices. Preserves gradient norms exactly through linear transformations.

**When to use:** RNNs and LSTMs, where preserving gradient magnitude through many time steps is critical.

### Fixup / LSUV

**Layer-sequential unit-variance (LSUV):** After initializing randomly, do a forward pass on a batch, measure the variance of each layer's output, and rescale weights to achieve unit variance. Data-dependent but requires one extra pass.

## Math & Code

=== "Math"

    1. **Xavier (Glorot) uniform:** $W \sim \mathcal{U}\left[-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right]$
       - $n_{\text{in}}$: number of input units (fan-in)
       - $n_{\text{out}}$: number of output units (fan-out)

    2. **He (Kaiming) normal:** $W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}}}\right)$
       - For ReLU: compensates for zeroing half the activations

    3. **Variance preservation (forward):** $\text{Var}(a^{(l)}) \approx \text{Var}(a^{(l-1)})$
       - The core design principle: each layer preserves signal magnitude

    4. **Variance preservation (backward):** $\text{Var}\left(\frac{\partial \mathcal{L}}{\partial z^{(l)}}\right) \approx \text{Var}\left(\frac{\partial \mathcal{L}}{\partial z^{(l+1)}}\right)$
       - Gradients should neither vanish nor explode

    5. **Fan-in vs. fan-out:** Xavier uses both ($\frac{2}{n_{\text{in}} + n_{\text{out}}}$), He uses fan-in only ($\frac{2}{n_{\text{in}}}$)

=== "Code"

    ### Using PyTorch

    ```python
    import torch
    import torch.nn as nn

    # Built-in initializers
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    )

    # Xavier (for sigmoid/tanh layers)
    nn.init.xavier_uniform_(model[0].weight)
    nn.init.xavier_normal_(model[0].weight)

    # He (for ReLU layers) — most common for modern networks
    nn.init.kaiming_normal_(model[0].weight, mode='fan_in', nonlinearity='relu')
    nn.init.kaiming_uniform_(model[0].weight, mode='fan_in', nonlinearity='relu')

    # Apply He initialization to all ReLU layers
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
            nn.init.zeros_(layer.bias)

    # Orthogonal (for RNNs)
    rnn_layer = nn.Linear(128, 128)
    nn.init.orthogonal_(rnn_layer.weight)
    ```

    ### From Scratch (NumPy)

    ```python
    import numpy as np

    class Initializers:
        @staticmethod
        def zeros(shape):
            return np.zeros(shape)

        @staticmethod
        def random_normal(shape, scale=0.01):
            return np.random.randn(*shape) * scale

        @staticmethod
        def xavier_uniform(shape):
            """shape: (n_out, n_in)"""
            n_in, n_out = shape[1], shape[0]
            limit = np.sqrt(6.0 / (n_in + n_out))
            return np.random.uniform(-limit, limit, shape)

        @staticmethod
        def xavier_normal(shape):
            n_in, n_out = shape[1], shape[0]
            std = np.sqrt(2.0 / (n_in + n_out))
            return np.random.randn(*shape) * std

        @staticmethod
        def he_normal(shape):
            """For ReLU layers. shape: (n_out, n_in)"""
            n_in = shape[1]
            std = np.sqrt(2.0 / n_in)
            return np.random.randn(*shape) * std

        @staticmethod
        def he_uniform(shape):
            n_in = shape[1]
            limit = np.sqrt(6.0 / n_in)
            return np.random.uniform(-limit, limit, shape)

        @staticmethod
        def orthogonal(shape):
            """For square or near-square matrices (RNNs)"""
            n_rows, n_cols = shape
            flat = np.random.randn(n_rows, n_cols)
            q, r = np.linalg.qr(flat)
            # Make it a "semi-orthogonal" matrix
            d = np.diag(r)
            ph = np.sign(d)
            q *= ph
            if n_rows < n_cols:
                q = q.T
            return q[:n_rows, :n_cols]

    # Usage
    w1 = Initializers.he_normal((256, 784))  # layer 1: 784 -> 256, ReLU
    w2 = Initializers.he_normal((128, 256))  # layer 2: 256 -> 128, ReLU
    w3 = Initializers.xavier_normal((10, 128))  # output: 128 -> 10, linear

    # Verify variance preservation
    x = np.random.randn(784, 32)  # 32 samples
    h1 = np.maximum(0, w1 @ x)     # ReLU
    h2 = np.maximum(0, w2 @ h1)    # ReLU
    print(f"Input variance:  {np.var(x):.4f}")
    print(f"Layer 1 variance: {np.var(h1):.4f}")
    print(f"Layer 2 variance: {np.var(h2):.4f}")
    ```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Why all-zeros initialization fails (symmetry problem)
    - The difference between Xavier and He and when to use each
    - The variance preservation principle in plain English
    - How initialization interacts with activation functions and batch normalization
    - That initialization matters more for deeper networks

**Common question phrasings:**

- "Why can't you initialize all weights to zero?"
- "What's the difference between Xavier and He initialization?"
- "How does initialization affect training of deep networks?"
- "Does initialization still matter with batch normalization?"

## Common Follow-Up Questions

- **Q: Does initialization matter if we use batch normalization?**
  A: Less, but it still matters. Batch norm normalizes activations, which mitigates the effect of bad initialization. However, the initial weights still affect the optimization landscape and convergence speed. Bad initialization + batch norm is better than bad initialization alone, but good initialization + batch norm is still best.

- **Q: Why does He initialization use only fan-in, not fan-out?**
  A: The derivation for ReLU considers the forward pass: each neuron receives $n_{\text{in}}$ inputs, each multiplied by a weight, and half are zeroed by ReLU. The variance of the output depends on fan-in, not fan-out. Xavier's derivation uses both because it considers symmetric activations where both directions matter.

- **Q: What about biases?**
  A: Initialize biases to zero. Since bias terms are added (not multiplied), they don't affect variance preservation. The symmetry breaking comes from the weight matrices.

- **Q: How do you initialize residual connections?**
  A: Standard He initialization works. Some architectures (Fixup, SkipInit) scale the residual branch by a small constant (e.g., 0.1) to prevent early layers from destabilizing training.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using Xavier initialization with ReLU networks. Xavier underestimates the variance because it doesn't account for ReLU zeroing half the activations. Use He instead.
    - **Mistake:** Using He initialization with sigmoid/tanh networks. He overestimates variance for these activations, pushing outputs into saturation. Use Xavier instead.
    - **Mistake:** Thinking initialization is a one-time concern. If you change the activation function, you should re-examine your initialization strategy. They're tightly coupled.
    - **Mistake:** Ignoring initialization for small networks. For a 2-layer network, almost any reasonable initialization works. For 50+ layers, initialization is critical. Don't let small-network intuitions carry over.
    - **Mistake:** Assuming PyTorch's default initialization is optimal. PyTorch uses Kaiming uniform for `nn.Linear`, which is reasonable for ReLU but may not be best for other activations or architectures. Always verify.

## Connections

- **Prerequisite:** [Perceptrons & MLPs](./perceptrons-mlps.md), [Activation Functions](./activation-functions.md)
- **Related:** [Backpropagation](./backpropagation.md) (initialization affects gradient flow), [Batch Normalization](../optimization/batch-normalization.md) (reduces sensitivity to initialization)
- **Next:** [Dropout Regularization](../training-practices/dropout-regularization.md), [Learning Rate Schedules](../optimization/learning-rate-schedules.md)

## Where to go next

- Continue your journey with [Dropout Regularization](../training-practices/dropout-regularization.md)
- Explore [Learning Rate Schedules](../optimization/learning-rate-schedules.md)
- See [Batch Normalization](../optimization/batch-normalization.md)

## Walkthrough

???+ example "Step 1: Network architecture and dimensions"
    
    Deep MLP: input (784) → hidden 1 (512, ReLU) → hidden 2 (256, ReLU) → hidden 3 (128, ReLU) → output (10, softmax).
    
    Total parameters: 784×512 + 512 + 512×256 + 256 + 256×128 + 128 + 128×10 + 10 = **538,250** parameters.
    
    Input: batch of 64 MNIST images (784 pixels each).
    Target: one-hot digit labels.
    
    Problem: with poor initialization, 4 layers of multiplication can explode or vanish signals.

??? example "Step 2: Zero initialization — symmetry problem"
    
    All weights = 0, all biases = 0.
    
    Forward pass: $\mathbf{z}^{(1)} = \mathbf{0} \cdot \mathbf{x} + \mathbf{0} = \mathbf{0}$, $\mathbf{a}^{(1)} = \text{ReLU}(\mathbf{0}) = \mathbf{0}$
    All subsequent layers also output zeros. Every neuron in layer 1 produces identical output.
    
    Backward pass: all gradients are identical per layer → all neurons update identically → network collapses to 1 neuron per layer.
    Network cannot learn: test accuracy stays at **10%** (random chance for 10 classes).

??? example "Step 3: Small random init ($\sigma = 0.01$)"
    
    $W^{(l)} \sim \mathcal{N}(0, 0.01^2)$:
    
    Forward pass statistics (64 samples):
    ```
    Layer 1 output: mean ≈ 0.0,  std ≈ 0.28
    Layer 2 output: mean ≈ 0.0,  std ≈ 0.04
    Layer 3 output: mean ≈ 0.0,  std ≈ 0.006
    Layer 4 output: mean ≈ 0.0,  std ≈ 0.0008
    ```
    
    Activations shrink to zero by layer 4 — **vanishing signal**.
    Gradients vanish similarly. Network fails to learn meaningful features.

??? example "Step 4: Xavier initialization"
    
    For sigmoid/tanh: $W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}} + n_{\text{out}}}\right)$
    
    Layer 1 (784 → 512): $\sigma = \sqrt{\frac{2}{784 + 512}} = 0.039$
    Layer 2 (512 → 256): $\sigma = \sqrt{\frac{2}{512 + 256}} = 0.051$
    Layer 3 (256 → 128): $\sigma = \sqrt{\frac{2}{256 + 128}} = 0.072$
    
    Forward pass variances: 1.02, 0.98, 1.01 — well-preserved.
    
    Sigmoid network with Xavier init: test accuracy **91.2%** after 20 epochs.
    Same network with $\sigma=0.01$ init: test accuracy **31.5%**.

??? example "Step 5: He initialization for ReLU"
    
    For ReLU: $W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}}}\right)$ (accounts for ReLU zeroing half the activations).
    
    Layer 1: $\sigma = \sqrt{\frac{2}{784}} = 0.051$
    Layer 2: $\sigma = \sqrt{\frac{2}{512}} = 0.062$
    Layer 3: $\sigma = \sqrt{\frac{2}{256}} = 0.088$
    
    Forward pass with He init (batch of 64):
    ```
    Layer 1 output: mean ≈ 0.0, std ≈ 1.03
    Layer 2 output: mean ≈ 0.0, std ≈ 0.99
    Layer 3 output: mean ≈ 0.0, std ≈ 1.01
    Output: mean ≈ 0.0, std ≈ 0.97
    ```
    
    Variance preserved through all layers! Test accuracy after 20 epochs: **96.8%**.
    He init provides a **5.6% absolute improvement** over Xavier for ReLU networks.


## Walkthrough

???+ example "Step 1: Network architecture and dimensions"
    
    Deep MLP: input (784) → hidden 1 (512, ReLU) → hidden 2 (256, ReLU) → hidden 3 (128, ReLU) → output (10, softmax).
    
    Total parameters: 784×512 + 512 + 512×256 + 256 + 256×128 + 128 + 128×10 + 10 = **538,250** parameters.
    
    Input: batch of 64 MNIST images (784 pixels each).
    Target: one-hot digit labels.
    
    Problem: with poor initialization, 4 layers of multiplication can explode or vanish signals.

??? example "Step 2: Zero initialization — symmetry problem"
    
    All weights = 0, all biases = 0.
    
    Forward pass: $\mathbf{z}^{(1)} = \mathbf{0} \cdot \mathbf{x} + \mathbf{0} = \mathbf{0}$, $\mathbf{a}^{(1)} = \text{ReLU}(\mathbf{0}) = \mathbf{0}$
    All subsequent layers also output zeros. Every neuron in layer 1 produces identical output.
    
    Backward pass: all gradients are identical per layer → all neurons update identically → network collapses to 1 neuron per layer.
    Network cannot learn: test accuracy stays at **10%** (random chance for 10 classes).

??? example "Step 3: Small random init ($\sigma = 0.01$)"
    
    $W^{(l)} \sim \mathcal{N}(0, 0.01^2)$:
    
    Forward pass statistics (64 samples):
    ```
    Layer 1 output: mean ≈ 0.0,  std ≈ 0.28
    Layer 2 output: mean ≈ 0.0,  std ≈ 0.04
    Layer 3 output: mean ≈ 0.0,  std ≈ 0.006
    Layer 4 output: mean ≈ 0.0,  std ≈ 0.0008
    ```
    
    Activations shrink to zero by layer 4 — **vanishing signal**.
    Gradients vanish similarly. Network fails to learn meaningful features.

??? example "Step 4: Xavier initialization"
    
    For sigmoid/tanh: $W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}} + n_{\text{out}}}\right)$
    
    Layer 1 (784 → 512): $\sigma = \sqrt{\frac{2}{784 + 512}} = 0.039$
    Layer 2 (512 → 256): $\sigma = \sqrt{\frac{2}{512 + 256}} = 0.051$
    Layer 3 (256 → 128): $\sigma = \sqrt{\frac{2}{256 + 128}} = 0.072$
    
    Forward pass variances: 1.02, 0.98, 1.01 — well-preserved.
    
    Sigmoid network with Xavier init: test accuracy **91.2%** after 20 epochs.
    Same network with $\sigma=0.01$ init: test accuracy **31.5%**.

??? example "Step 5: He initialization for ReLU"
    
    For ReLU: $W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}}}\right)$ (accounts for ReLU zeroing half the activations).
    
    Layer 1: $\sigma = \sqrt{\frac{2}{784}} = 0.051$
    Layer 2: $\sigma = \sqrt{\frac{2}{512}} = 0.062$
    Layer 3: $\sigma = \sqrt{\frac{2}{256}} = 0.088$
    
    Forward pass with He init (batch of 64):
    ```
    Layer 1 output: mean ≈ 0.0, std ≈ 1.03
    Layer 2 output: mean ≈ 0.0, std ≈ 0.99
    Layer 3 output: mean ≈ 0.0, std ≈ 1.01
    Output: mean ≈ 0.0, std ≈ 0.97
    ```
    
    Variance preserved through all layers! Test accuracy after 20 epochs: **96.8%**.
    He init provides a **5.6% absolute improvement** over Xavier for ReLU networks.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does initializing all weights to zero prevent a neural network from learning?", "options": ["The gradients become zero and no update occurs", "Every neuron receives the same gradient and updates identically, so the network is equivalent to having a single neuron", "Zero weights cause numerical instability in the forward pass", "The loss function becomes undefined at zero weights"], "correct": 1, "explanation": "With all-zero weights, every neuron in a given layer computes the same output and receives the same gradient during backpropagation. They update identically and can never differentiate — this is the symmetry problem. The network effectively collapses to a single neuron per layer."}, {"question": "He initialization uses Var(w) = 2/n_in rather than Xavier&#39;s Var(w) = 2/(n_in + n_out). What is the fundamental reason for this difference?", "options": ["He initialization is designed for deeper networks that need larger weights", "ReLU zeros out roughly half the activations, halving the effective variance, so He compensates by doubling the variance term", "Xavier assumes batch normalization is applied after each layer", "He initialization only applies to the first layer of the network"], "correct": 1, "explanation": "ReLU sets all negative activations to zero, which halves the variance of the output compared to a linear activation. He initialization accounts for this by using a larger variance (2/n_in instead of 2/(n_in+n_out)), ensuring the signal magnitude is preserved through ReLU layers."}, {"question": "A 50-layer network with sigmoid activations and N(0, 0.01^2) random initialization is trained. What is the most likely symptom?", "options": ["Exploding activations causing NaN losses", "Activations shrinking toward zero in deep layers and gradients vanishing during backpropagation", "The network converges but to a poor local minimum", "Symmetry breaking occurs too slowly for effective learning"], "correct": 1, "explanation": "Small random weights cause each layer to multiply activations by a small random matrix, progressively shrinking them toward zero. With sigmoid activations near zero having small derivatives, the gradients also vanish during backpropagation, making it impossible to train early layers."}, {"question": "Why does He initialization use only fan-in (n_in) and not fan-out (n_out)?", "options": ["Fan-out is always equal to fan-in in practice, so it is redundant", "The forward-pass variance derivation for ReLU depends on the number of inputs each neuron receives, not on how many neurons share those inputs", "Using fan-out would make the initialization asymmetric and cause training instability", "Fan-out is only relevant for the backward pass, which He initialization does not consider"], "correct": 1, "explanation": "In the forward pass, each neuron receives n_in inputs multiplied by weights. The variance of the neuron&#39;s output depends on n_in. Since ReLU zeros half the outputs regardless of fan-out, the variance preservation condition involves only n_in. Xavier uses both because its symmetric activation assumption requires balancing forward and backward variance."}, {"question": "When using batch normalization, which of the following statements about weight initialization is most accurate?", "options": ["Initialization is completely irrelevant because batch norm normalizes everything", "Initialization still matters for the first layer and for convergence speed, but batch norm reduces sensitivity to bad initialization in intermediate layers", "Batch normalization requires Xavier initialization specifically and is incompatible with He initialization", "Batch normalization eliminates the need for any specific initialization strategy in all layers"], "correct": 1, "explanation": "Batch norm normalizes activations at each layer, which mitigates the effect of poor weight initialization on intermediate layers. However, the first layer has no preceding batch norm, and the initial weights still affect the optimization landscape and convergence speed. Good initialization plus batch norm remains the best practice."}]'></div>

<div class="flashcard-deck" data-deck-id="weight-initialization" data-cards='[
  {"front": "What happens when all weights are initialized to zero?", "back": "Every neuron in a given layer computes identical outputs and receives identical gradients. The network cannot break symmetry and is equivalent to having a single neuron per layer."},
  {"front": "What is the core difference between Xavier and He initialization?", "back": "Xavier targets variance 2/(n_in + n_out) for symmetric activations like sigmoid and tanh. He uses variance 2/n_in to compensate for ReLU zeroing roughly half the activations."},
  {"front": "Why does He use only fan-in while Xavier uses both fan-in and fan-out?", "back": "He derives from the forward pass through ReLU, where output variance depends on fan-in. Xavier considers symmetric activations where both forward and backward variance matter."},
  {"front": "Does batch normalization eliminate the need for good weight initialization?", "back": "Not entirely. Batch norm normalizes activations and mitigates bad initialization, but initial weights still affect convergence speed and the optimization landscape."},
  {"front": "Why is orthogonal initialization particularly beneficial for RNNs?", "back": "Orthogonal matrices preserve gradient norm exactly through linear transformations. In RNNs where gradients pass through many time steps, this helps prevent vanishing and exploding gradients."},
  {"front": "Why should biases generally be initialized to zero?", "back": "Biases are additive terms that do not affect variance propagation. Symmetry breaking comes from random weight matrices, so zero-initialized biases are safe and standard."},
  {"front": "What symptom would you expect from a 50-layer sigmoid network initialized with N(0, 0.01^2) weights?", "back": "Activations in deep layers shrink toward zero because each small random matrix multiplication reduces variance, causing vanishing gradients that stall training."}
]'></div>

