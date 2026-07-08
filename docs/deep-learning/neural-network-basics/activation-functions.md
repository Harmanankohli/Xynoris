---
title: Activation Functions
tags:
  - neural-networks
  - "difficulty: beginner"
  - "company: google"
  - "company: openai"
last_reviewed: 2026-07
---

# Activation Functions

## TL;DR

Without activation functions, a 100-layer network is mathematically identical to a single layer — just repeated matrix multiplications. Activations introduce the nonlinearity that makes deep learning deep. The choice — ReLU, sigmoid, tanh, GELU, SwiGLU — directly controls gradient flow and whether gradients vanish or explode.

## Intuition

Think of an activation function as a gatekeeper at each neuron. The neuron computes a raw score (weighted sum of inputs), and the gatekeeper decides how much of that signal to pass forward and what shape the output should take.

!!! tip "Analogy"
    Imagine a dimmer switch vs. a light switch. A step function (original perceptron) is a binary light switch — on or off. A sigmoid is a smooth dimmer — it transitions gradually from off to on. ReLU is a smart dimmer that's off when the signal is negative and lets positive signals pass through unchanged. Each design has trade-offs for how information flows through the network.

The key properties we care about: Can gradients flow through it? (trainability) Is it computationally cheap? (speed) Does it center the outputs? (training stability)

## How It Works

### Why Nonlinearity Is Necessary

Without activation functions, a two-layer network computes:

$$\hat{y} = \mathbf{W}_2(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = \mathbf{W}'\mathbf{x} + \mathbf{b}'$$
<!-- eli5-skip: notation restatement -->

where $\mathbf{W}' = \mathbf{W}_2 \mathbf{W}_1$. This is just a linear model — stacking layers added nothing. Nonlinear activations break this collapse.

???+ eli5 "🧸 Explain Like I'm 5"
    Two paint-mixing stations in a row sound fancy, but mixing red into blue and then blue into
    yellow is the same as mixing red, blue, and yellow all at once — you end up with one flat
    recipe. Without a nonlinear **activation**, stacking layers is like chaining linear
    mixtures: the whole network collapses into one giant linear blend. A nonlinear function
    acts like a filter that reshapes the signal at each station, bending straight lines into
    curves so the network can learn zigzag boundaries instead of just straight ones.

### Sigmoid

The sigmoid function squashes any real input into the range (0, 1):

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$
<!-- eli5-skip: notation restatement -->

- **Output range:** $(0, 1)$
- **Derivative:** $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, max value is $0.25$
- **Use case:** Binary classification output layer, gates in LSTMs
- **Problem:** Vanishing gradients for large $|z|$ (derivative approaches 0). Outputs are not zero-centered, causing zig-zag gradient dynamics.

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a thermostat dial that never hits a hard stop. **σ(z)** squeezes any number onto
    a 0-to-1 scale: big positive inputs land near 1 ("definitely on"), big negative inputs
    land near 0 ("definitely off"), and inputs near zero land right in the middle. The
    derivative **σ′(z) = σ(z)(1 − σ(z))** peaks at 0.25 — so even at its best, the gradient
    is only a quarter of what went in. Push the input far from zero and the derivative
    shrinks to almost nothing, which is why training stalls: the signal barely moves through
    the network.

### Tanh

Tanh stretches the sigmoid to output between -1 and 1, giving zero-centered activations:

$$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} = 2\sigma(2z) - 1$$
<!-- eli5-skip: notation restatement -->

- **Output range:** $(-1, 1)$
- **Derivative:** $\tanh'(z) = 1 - \tanh^2(z)$, max value is $1$
- **Advantage over sigmoid:** Zero-centered outputs
- **Problem:** Still suffers from vanishing gradients at saturation

???+ eli5 "🧸 Explain Like I'm 5"
    **tanh** stretches the sigmoid so outputs run from −1 to +1 instead of 0 to 1. Think of a
    compass needle: positive signals point north (up to +1), negative signals point south
    (down to −1), and zero stays in the middle. Being zero-centered means the average output
    is around zero, which helps gradients flow more evenly in every direction — no zigzag
    bias toward always-positive. The downside is the same squeeze near the extremes: at
    −1 or +1 the derivative **tanh′(z) = 1 − tanh²(z)** drops to zero, so deep networks
    still struggle with vanishing gradients when inputs get pushed too far out.

### ReLU (Rectified Linear Unit)

ReLU passes positive values unchanged and zeros out negative ones, making it computationally trivial:

$$\text{ReLU}(z) = \max(0, z)$$
<!-- eli5-skip: notation restatement -->

- **Output range:** $[0, \infty)$
- **Derivative:** $\text{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z \leq 0 \end{cases}$
- **Advantages:** Computationally trivial, no vanishing gradient for positive values, induces sparsity (dead neurons output 0)
- **Problem:** Dead neurons — if a neuron's pre-activation is always negative, it permanently outputs 0 and receives 0 gradient. This is the "dying ReLU" problem.

### Leaky ReLU

Leaky ReLU fixes the dying neuron problem by allowing a small gradient for negative inputs:

$$\text{LeakyReLU}(z) = \begin{cases} z & z > 0 \\ \alpha z & z \leq 0 \end{cases}$$
<!-- eli5-skip: notation restatement -->

- Typically $\alpha = 0.01$
- Fixes the dying ReLU problem by allowing a small gradient for negative inputs

### GELU (Gaussian Error Linear Unit)

GELU gates inputs smoothly based on their magnitude, giving a differentiable approximation to ReLU:

$$\text{GELU}(z) = z \cdot \Phi(z) = z \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{z}{\sqrt{2}}\right)\right]$$
<!-- eli5-skip: notation restatement -->

- **Used in:** Transformer architectures (BERT, GPT)
- **Intuition:** Smoothly gates inputs based on their magnitude — large positive values pass through, large negative values are suppressed, with a smooth transition near zero
- **Advantage:** Empirically outperforms ReLU in transformers; differentiable everywhere

### Swish / SiLU

Swish uses self-gating — the input multiplies its own sigmoid — giving a smooth, non-monotonic activation:

$$\text{Swish}(z) = z \cdot \sigma(z)$$
<!-- eli5-skip: notation restatement -->

- Self-gated variant, similar to GELU
- Used in modern architectures (EfficientNet, Llama)

### Softmax (for output layers)

Softmax converts logits into a valid probability distribution that sums to 1:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$
<!-- eli5-skip: notation restatement -->

- Converts logits into a probability distribution over $K$ classes
- **Not a hidden-layer activation** — used only at the output for multi-class classification
- Paired with cross-entropy loss for numerical stability

## Key Equations

1. **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}}$
   - $z$: pre-activation (weighted sum + bias)

2. **ReLU:** $\text{ReLU}(z) = \max(0, z)$

3. **GELU:** $\text{GELU}(z) = z \cdot \Phi(z)$
   - $\Phi(z)$: CDF of standard normal distribution

4. **Softmax:** $\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j} e^{z_j}}$
   - $z_i$: logit for class $i$

5. **Swish:** $\text{Swish}(z) = z \cdot \sigma(z)$

## Code Implementation

### Using PyTorch

```python
import torch
import torch.nn as nn

# In a network — activations as layers
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),                  # most common default
    nn.Linear(256, 128),
    nn.GELU(),                  # transformer-style
    nn.Linear(128, 10),
    nn.Softmax(dim=1)           # output layer only
)

# As functional operations
z = torch.randn(32, 10)
relu_out = torch.relu(z)
sigmoid_out = torch.sigmoid(z)
gelu_out = torch.nn.functional.gelu(z)
softmax_out = torch.nn.functional.softmax(z, dim=1)
```

### From Scratch (NumPy)

```python
import numpy as np

class Activations:
    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def sigmoid_derivative(z):
        s = Activations.sigmoid(z)
        return s * (1 - s)

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def relu_derivative(z):
        return (z > 0).astype(float)

    @staticmethod
    def tanh(z):
        return np.tanh(z)

    @staticmethod
    def tanh_derivative(z):
        return 1 - np.tanh(z) ** 2

    @staticmethod
    def gelu(z):
        from scipy.special import erf
        return z * 0.5 * (1 + erf(z / np.sqrt(2)))

    @staticmethod
    def softmax(z):
        # Numerically stable softmax
        shifted = z - np.max(z, axis=0, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=0, keepdims=True)

# Usage in forward pass
z = np.array([[2.0, -1.0, 0.5], [0.1, 3.0, -2.0]])
print("ReLU:", Activations.relu(z))
print("Sigmoid:", Activations.sigmoid(z))
print("Softmax (per sample):", Activations.softmax(z))
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Why ReLU became the default (simple, fast, avoids vanishing gradients for positive values)
    - When sigmoid is still used (output gates, binary output layers)
    - What the dying ReLU problem is and how to fix it
    - Why GELU/Swish are preferred in transformers
    - The relationship between sigmoid and tanh ($\tanh(z) = 2\sigma(2z) - 1$)

**Common question phrasings:**

- "What activation function would you use and why?"
- "What happens if you use no activation functions?"
- "Explain the vanishing gradient problem through the lens of activation functions."
- "Why does softmax include the exponentials? Why not just normalize?"

## Common Follow-Up Questions

- **Q: Why not just use ReLU everywhere?**
  A: ReLU is not zero-centered (outputs are always $\geq 0$), which can cause zig-zag dynamics in gradient descent. It also suffers from dead neurons. For output layers, you need appropriate activations: sigmoid for binary, softmax for multi-class, identity for regression.

- **Q: What's the dying ReLU problem?**
  A: If a neuron's bias and weights are such that its pre-activation is always negative for all inputs, it permanently outputs 0 and receives 0 gradient — it "dies." Solutions: Leaky ReLU, proper initialization, or lower learning rates.

- **Q: Why use softmax instead of sigmoid for multi-class?**
  A: Softmax ensures outputs sum to 1 (a valid probability distribution) and penalizes confident wrong answers more. Sigmoid treats each output independently and doesn't enforce a distribution.

- **Q: Is ReLU differentiable at 0?**
  A: Technically no (subgradient). In practice, frameworks define the derivative as 0 at exactly $z = 0$, which almost never happens with floating point. This is a non-issue.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Applying softmax in hidden layers. Softmax is for output layers only; it collapses all hidden units into a competition, reducing expressiveness.
    - **Mistake:** Using sigmoid in hidden layers of deep networks. The vanishing gradient problem makes training extremely slow. ReLU or its variants are almost always better for hidden layers.
    - **Mistake:** Thinking activation functions are hyperparameters you must tune aggressively. ReLU is the safe default for hidden layers; focus tuning effort on architecture and learning rate instead.
    - **Mistake:** Confusing the activation function with the loss function. Softmax + cross-entropy is a paired design (the softmax cancels in the gradient), but they serve different roles.
    - **Mistake:** Assuming GELU is always better than ReLU. GELU helps in transformers but offers little benefit in small CNNs or MLPs where ReLU is simpler and just as effective.

## Connections

- **Prerequisite:** [Perceptrons & MLPs](./perceptrons-mlps.md)
- **Related:** [Backpropagation](./backpropagation.md) (activation derivatives drive gradient flow), [Weight Initialization](./weight-initialization.md) (initialization must match activation)
- **Next:** [Batch Normalization](../optimization/batch-normalization.md), [Transformers](../architectures/transformers.md)

## Where to go next

- Continue your journey with [Batch Normalization](../optimization/batch-normalization.md)
- Explore [Weight Initialization](weight-initialization.md)
- See [Loss Functions](loss-functions.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What happens to a neural network if no activation functions are used?", "options": ["It trains faster but with lower accuracy", "The network collapses into a single linear transformation regardless of depth, since W₂(W₁x + b₁) + b₂ = W&#39;x + b&#39;", "It can still learn nonlinear patterns through the bias terms", "The gradients become infinite during backpropagation"], "correct": 1, "explanation": "Without nonlinear activations, composing multiple linear layers produces another linear transformation. A network with any number of layers but no activations is equivalent to a single linear layer. Nonlinear activations are what give neural networks the ability to learn complex decision boundaries."}, {"question": "What is the dying ReLU problem and how can it be fixed?", "options": ["ReLU outputs are always negative, causing NaN gradients; fix by using sigmoid", "A neuron whose pre-activation is always negative permanently outputs 0 and receives 0 gradient; fix with Leaky ReLU, proper initialization, or lower learning rates", "ReLU can only be used once per layer; fix by using multiple ReLU layers", "ReLU causes exploding gradients; fix by adding batch normalization"], "correct": 1, "explanation": "If a neuron&#39;s weights and bias are such that the pre-activation is always negative for all inputs, ReLU outputs 0 and the gradient is also 0 — the neuron is permanently dead. Leaky ReLU allows a small gradient (αz) for negative inputs, proper He initialization keeps activations in a healthy range, and lower learning rates prevent aggressive weight updates that kill neurons."}, {"question": "Why is GELU preferred over ReLU in Transformer architectures?", "options": ["GELU is computationally cheaper than ReLU", "GELU smoothly gates inputs based on magnitude with a differentiable transition near zero, which empirically outperforms ReLU in transformers", "ReLU cannot be used with multi-head attention", "GELU produces outputs in the range [-1, 1] like tanh"], "correct": 1, "explanation": "GELU applies a smooth, differentiable gating function z·Φ(z) where Φ is the standard normal CDF. Unlike ReLU&#39;s hard threshold at zero, GELU has a smooth transition that allows small negative values to partially pass through. This smooth gating empirically works better in transformer architectures like BERT and GPT."}, {"question": "Why is softmax used only at output layers and not in hidden layers?", "options": ["Softmax is too computationally expensive for hidden layers", "Softmax collapses all hidden units into a probability distribution that sums to 1, reducing the network&#39;s representational capacity", "Softmax cannot be differentiated", "Softmax only works with cross-entropy loss"], "correct": 1, "explanation": "Softmax forces all hidden units to compete with each other (outputs sum to 1), which limits the ability of individual neurons to independently encode features. Hidden layers need activations like ReLU that allow each neuron to independently express useful features without being constrained by other neurons."}, {"question": "What is the relationship between sigmoid and tanh?", "options": ["They are completely different functions", "tanh(z) = 2σ(2z) - 1, making tanh a rescaled and shifted sigmoid with zero-centered outputs", "tanh is the derivative of sigmoid", "sigmoid is the integral of tanh"], "correct": 1, "explanation": "tanh(z) = 2σ(2z) - 1 is the exact mathematical relationship. Tanh is a rescaled sigmoid shifted to output range (-1, 1) instead of (0, 1). The zero-centering of tanh outputs is important because it prevents the zig-zag gradient dynamics that occur with sigmoid&#39;s always-positive outputs."}]'></div>
