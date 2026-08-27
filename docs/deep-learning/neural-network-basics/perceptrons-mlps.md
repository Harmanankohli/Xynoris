---
title: Perceptrons & MLPs
tags:
  - neural-networks
  - "difficulty: beginner"
  - "company: google"
  - "company: meta"
last_reviewed: 2026-07
---

# Perceptrons & MLPs

## TL;DR

A **perceptron** is the simplest possible "neuron": it takes some input numbers, multiplies each by a weight (how much to trust that input), sums them up, and outputs a 0 or 1 decision. The catch: one perceptron can only draw a straight dividing line between two groups. A **Multi-Layer Perceptron (MLP)** stacks hundreds of these neurons in layers — the output of one layer becomes the input to the next. By chaining enough layers, the network can learn to draw any curved boundary, enabling it to solve complex tasks like recognizing faces or translating languages.

## Intuition

A single perceptron is like a judge listening to witness testimonies. Each witness (input feature) has a credibility weight, the judge sums up the weighted testimonies, and if the total exceeds a threshold, the judge rules "guilty" (1); otherwise "not guilty" (0). The problem: this judge can only draw a straight line through the evidence. If the truth requires a curve, the judge is stuck.

!!! tip "Analogy"
    An MLP is like a courtroom with multiple judges in multiple rounds. The first round of judges each examines the evidence and makes a preliminary call. A second round of judges reads those preliminary calls (not the raw evidence) and makes higher-level decisions. By stacking enough rounds with enough judges, you can approximate any decision boundary — no matter how wiggly.

The key insight: one layer gives you lines. Two or more layers (with nonlinearities between them) give you universal approximation — the ability to represent any continuous function to arbitrary precision.

## How It Works

### Step 1: The Perceptron

A single perceptron computes:

$$z = \mathbf{w}^T \mathbf{x} + b = \sum_{i=1}^{n} w_i x_i + b$$


???+ eli5 "🧸 Explain Like I'm 5"
    **x_i** is the i-th input feature (e.g., pixel brightness, a word count). **w_i** is its weight — how much attention the perceptron pays to that feature (learned during training). The sum **∑ w_i x_i** totals all the weighted evidence, and **b** (bias) shifts the result so the perceptron doesn't have to pass through the origin. The result **z** is the raw score before any output transformation — a large positive **z** means "strong signal toward yes," a large negative means "strong signal toward no."

The activation function produces the final output of the perceptron.

$$\hat{y} = \sigma(z)$$


???+ eli5 "🧸 Explain Like I'm 5"
    **z** is the raw score from the weighted sum above. **σ** (sigma) is the activation function — it maps **z** to an output range. With a sigmoid, **ŷ** is between 0 and 1 (probability of the positive class). With a step function (the original perceptron), **ŷ** is exactly 0 or 1 (binary decision). The activation is what turns a "how much evidence?" score into a "what's the answer?" output.

where $\sigma$ is an activation function (originally a step function, now typically ReLU or sigmoid). The perceptron learns by adjusting $w_i$ and $b$ to minimize classification errors.

The decision boundary of a single perceptron is a hyperplane in the input space. This means it can only solve **linearly separable** problems — famously, it cannot learn XOR.

### Step 2: From Perceptron to MLP

An MLP solves the linearity limitation by chaining layers:

1. **Input layer**: raw features $\mathbf{x}$ — a vector of $d$ values, one per input feature
2. **Hidden layer(s)**: each neuron computes a weighted sum plus activation. For layer $l$ with $n_l$ neurons.

$$\mathbf{h}^{(l)} = \sigma\left(\mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    **h^(l)** is the output of layer **l** — a vector of activations, one per neuron. **W^(l)** is the weight matrix for that layer (learned connections to the previous layer). **h^(l−1)** is what the previous layer produced (or **x** for the first layer). **b^(l)** is the bias vector. The matrix multiply **W^(l) h^(l−1)** computes one weighted sum per neuron, **+ b^(l)** adds a bias to each, and **σ** applies the activation function element-wise. This formula repeats once per hidden layer, stacking transformations.

3. **Output layer**: produces the final prediction $\hat{y}$

Without activation functions between layers, the entire network collapses into a single linear transformation (since compositions of linear maps are linear). The nonlinear activations are what give MLPs their power.

### Step 3: Universal Approximation

The universal approximation theorem (Cybenko 1989, Hornik 1991) states that a single hidden layer with a finite number of neurons can approximate any continuous function on a compact subset of $\mathbb{R}^n$, given appropriate weights and a nonlinear activation. In practice, deeper networks (more layers) are exponentially more parameter-efficient than wide shallow ones.

### Step 4: Forward Pass

For an MLP with $L$ layers, the forward pass is a sequence of matrix multiplications and nonlinearities:

$$\mathbf{h}^{(0)} = \mathbf{x}$$


The input vector **x** is treated as "layer 0" — the raw features before any transformation.

Each hidden layer transforms the previous layer's activations.

$$\mathbf{h}^{(l)} = \sigma\left(\mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right), \quad l = 1, \ldots, L-1$$


???+ eli5 "🧸 Explain Like I'm 5"
    This is the same equation as in the MLP section, now shown as a chain. **l** is the layer index running from 1 to **L−1** (all hidden layers). Each step takes the previous layer's output **h^(l−1)**, multiplies by weight matrix **W^(l)**, adds bias **b^(l)**, and squeezes through activation **σ**. Running this loop is the "forward pass" — the input signal travels layer by layer, each one building a more abstract representation than the last.

The output layer produces the final prediction using the appropriate activation.

$$\hat{y} = g\left(\mathbf{W}^{(L)} \mathbf{h}^{(L-1)} + \mathbf{b}^{(L)}\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    **L** is the index of the last (output) layer. **h^(L−1)** is the final hidden layer's output. **g** is the output activation — different from the hidden-layer **σ**: softmax for multi-class classification (to get probabilities), sigmoid for binary classification, or identity (no function) for regression. The output **ŷ** is the network's final answer — a probability, a class, or a continuous value depending on the task.

where $g$ is the output activation (softmax for classification, identity for regression).

## Math & Code

=== "Math"

    1. **Perceptron output:** $\hat{y} = \sigma\left(\sum_{i=1}^{n} w_i x_i + b\right)$
       - $w_i$: weight for input $i$
       - $x_i$: input feature $i$
       - $b$: bias term
       - $\sigma$: activation function

    2. **Layer computation (vectorized):** $\mathbf{h}^{(l)} = \sigma\left(\mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right)$
       - $\mathbf{W}^{(l)} \in \mathbb{R}^{n_l \times n_{l-1}}$: weight matrix for layer $l$
       - $\mathbf{b}^{(l)} \in \mathbb{R}^{n_l}$: bias vector
       - $n_l$: number of neurons in layer $l$

    3. **Parameter count:** $\text{params} = \sum_{l=1}^{L} (n_{l-1} \cdot n_l + n_l)$
       - $n_0 = d$ (input dimension), $n_L$ = output dimension

    4. **Universal approximation (intuition):** For any continuous $f: [0,1]^d \to \mathbb{R}$ and $\epsilon > 0$, there exists a single-hidden-layer network with weights such that $|f(\mathbf{x}) - \hat{f}(\mathbf{x})| < \epsilon$ for all $\mathbf{x}$.

=== "Code"

    ### Using PyTorch

    ```python
    import torch
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self, input_dim, hidden_dims, output_dim, activation=nn.ReLU):
            super().__init__()
            layers = []
            prev_dim = input_dim
            for h_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, h_dim))
                layers.append(activation())
                prev_dim = h_dim
            layers.append(nn.Linear(prev_dim, output_dim))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)

    # Binary classification: 10 features, two hidden layers, 1 output
    model = MLP(input_dim=10, hidden_dims=[64, 32], output_dim=1)

    # Forward pass
    x = torch.randn(32, 10)  # batch of 32
    logits = model(x)         # shape: (32, 1)
    ```

    ### From Scratch (NumPy)

    ```python
    import numpy as np

    class MLPFromScratch:
        def __init__(self, layer_dims, activation='relu'):
            """layer_dims: [input_dim, hidden1, hidden2, ..., output_dim]"""
            self.weights = []
            self.biases = []
            for i in range(len(layer_dims) - 1):
                # He initialization
                w = np.random.randn(layer_dims[i+1], layer_dims[i]) * np.sqrt(2.0 / layer_dims[i])
                b = np.zeros((layer_dims[i+1], 1))
                self.weights.append(w)
                self.biases.append(b)
            self.activation = activation

        def _activate(self, z):
            if self.activation == 'relu':
                return np.maximum(0, z)
            elif self.activation == 'sigmoid':
                return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
            return z

        def _activate_derivative(self, z):
            if self.activation == 'relu':
                return (z > 0).astype(float)
            elif self.activation == 'sigmoid':
                s = self._activate(z)
                return s * (1 - s)

        def forward(self, X):
            """X shape: (n_features, n_samples)"""
            self.Z = []  # pre-activation values
            self.A = [X]  # post-activation values (A[0] = input)

            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                z = w @ self.A[-1] + b
                self.Z.append(z)
                if i < len(self.weights) - 1:
                    self.A.append(self._activate(z))
                else:
                    self.A.append(z)  # no activation on output
            return self.A[-1]

    # Usage
    mlp = MLPFromScratch([10, 64, 32, 1])
    X = np.random.randn(10, 32)  # 10 features, 32 samples
    output = mlp.forward(X)       # shape: (1, 32)
    ```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Can you explain why we need nonlinear activations (without them, layers collapse)?
    - Do you understand the universal approximation theorem and its practical limitations?
    - Can you explain why deeper is better than wider (parameter efficiency, feature hierarchy)?
    - Do you know the parameter count formula and can compute it on the fly?

**Common question phrasings:**

- "What's the difference between a perceptron and an MLP?"
- "Can an MLP with one hidden layer approximate any function? What's the catch?"
- "How many parameters does this network have?" (given a specific architecture)
- "Why can't a single perceptron solve XOR?"

## Common Follow-Up Questions

- **Q: Why not just make one hidden layer really wide?**
  A: You can, but it's exponentially less parameter-efficient. Deep networks build hierarchical features (edges → textures → objects in vision), while wide shallow networks memorize. Depth gives compositionality.

- **Q: What happens without activation functions?**
  A: The entire network collapses to a single linear transformation $\hat{y} = \mathbf{W}'\mathbf{x} + \mathbf{b}'$, regardless of depth. No matter how many layers you stack, you're still fitting a linear model.

- **Q: What's the minimum MLP to solve XOR?**
  A: Two inputs, one hidden layer with 2 neurons (using ReLU or sigmoid), and one output neuron. The hidden layer creates two half-planes whose combination carves out the XOR region.

- **Q: How does an MLP differ from a linear model?**
  A: A linear model is a single matrix multiply. An MLP chains multiple linear transforms with nonlinearities, letting it learn nonlinear decision boundaries. An MLP with one hidden layer of size 1 and linear activation is equivalent to a linear model.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Thinking more layers always means better performance. Without proper initialization, normalization, and regularization, deeper MLPs can be harder to train (vanishing gradients).
    - **Mistake:** Confusing the number of layers with the "depth" — in convention, an $L$-layer network has $L-1$ hidden layers plus 1 output layer, or sometimes the input layer is counted. Always clarify.
    - **Mistake:** Forgetting the bias term. A perceptron without bias can only pass decision boundaries through the origin.
    - **Mistake:** Assuming MLPs handle sequential or spatial data natively. MLPs treat all inputs as a flat vector — no notion of order or locality. That's what RNNs and CNNs add.
    - **Mistake:** Thinking the universal approximation theorem guarantees trainability. It says the function *exists*, not that gradient descent will *find* it.

## Connections

- **Prerequisite:** [Linear Regression](../../ml-fundamentals/supervised-learning/linear-regression.md), [Logistic Regression](../../ml-fundamentals/supervised-learning/logistic-regression.md)
- **Related:** [Activation Functions](./activation-functions.md), [Backpropagation](./backpropagation.md), [Weight Initialization](./weight-initialization.md)
- **Next:** [CNNs](../architectures/cnns.md), [Transformers](../architectures/transformers.md)

## Where to go next

- Continue your journey with [Activation Functions](activation-functions.md)
- Explore [Backpropagation](backpropagation.md)
- See [Weight Initialization](weight-initialization.md)

## Walkthrough

???+ example "Step 1: Single perceptron definition"
    
    Perceptron with **n = 3** binary inputs $x_1, x_2, x_3 \in \{0, 1\}$.
    
    Weights: $\mathbf{w} = [0.5, -0.3, 0.8]^T$, bias $b = -0.2$.
    
    Activation: step function $f(z) = 1$ if $z \geq 0$, else $0$.
    
    $$z = \sum_{j=1}^{3} w_j x_j + b = 0.5x_1 - 0.3x_2 + 0.8x_3 - 0.2$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


??? example "Step 2: AND gate with perceptron"
    
    AND gate: output 1 only if ALL inputs are 1.
    
    Set weights $\mathbf{w} = [0.5, 0.5]$, $b = -0.8$:
    
    | $x_1$ | $x_2$ | $z = 0.5x_1 + 0.5x_2 - 0.8$ | Output |
    |-------|-------|-----------------------------|--------|
    | 0 | 0 | $-0.8$ | 0 |
    | 0 | 1 | $-0.3$ | 0 |
    | 1 | 0 | $-0.3$ | 0 |
    | 1 | 1 | $0.2$ | **1** |
    
    Perceptron correctly implements AND (100% accuracy on all 4 patterns).

??? example "Step 3: XOR failure — perceptron limitation"
    
    XOR: output 1 if inputs differ.
    
    | $x_1$ | $x_2$ | Desired |
    |-------|-------|--------|
    | 0 | 0 | 0 |
    | 0 | 1 | 1 |
    | 1 | 0 | 1 |
    | 1 | 1 | 0 |
    
    XOR is not linearly separable — no single line can separate the 4 points.
    Prove: any $\mathbf{w}, b$ that gives $0.5$ for $(0,1)$ and $(1,0)$ also gives $>0$ for $(0,0)$ or $(1,1)$.
    
    Perceptron convergence theorem: if data is linearly separable, algorithm converges in finite steps.
    XOR violates this → perceptron oscillates forever.

??? example "Step 4: MLP solves XOR"
    
    2-layer MLP: input(2) → hidden(2, ReLU) → output(1, sigmoid).
    
    $$W^{(1)} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}, \quad \mathbf{b}^{(1)} = \begin{bmatrix} 0 \\ -1 \end{bmatrix}, \quad W^{(2)} = [1, -2], \quad b^{(2)} = 0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Forward pass for $(x_1, x_2) = (1, 0)$:

    $$\mathbf{z}^{(1)} = [1, 0], \quad \mathbf{a}^{(1)} = \text{ReLU}([1, 0]) = [1, 0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$z^{(2)} = 1 \cdot 1 + (-2) \cdot 0 = 1, \quad \hat{y} = \sigma(1) = 0.731$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    All 4 XOR patterns classified correctly.

??? example "Step 5: Parameter count in deeper MLPs"
    
    MLP: 100 inputs → 256 → 128 → 64 → 10 outputs.
    
    Parameter count:
    ```text
    Layer 1: 100 × 256 + 256 bias = 25,856
    Layer 2: 256 × 128 + 128 bias = 32,896
    Layer 3: 128 × 64  + 64  bias = 8,256
    Layer 4: 64 × 10   + 10  bias = 650
    Total: 67,658 parameters
    ```
    
    Universal Approximation Theorem: 1 hidden layer with enough neurons can approximate any continuous function.
    But depth is more parameter-efficient — a 4-layer network needs fewer total neurons than a 1-layer one.


## Walkthrough

???+ example "Step 1: Single perceptron definition"
    
    Perceptron with **n = 3** binary inputs $x_1, x_2, x_3 \in \{0, 1\}$.
    
    Weights: $\mathbf{w} = [0.5, -0.3, 0.8]^T$, bias $b = -0.2$.
    
    Activation: step function $f(z) = 1$ if $z \geq 0$, else $0$.
    
    $$z = \sum_{j=1}^{3} w_j x_j + b = 0.5x_1 - 0.3x_2 + 0.8x_3 - 0.2$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


??? example "Step 2: AND gate with perceptron"
    
    AND gate: output 1 only if ALL inputs are 1.
    
    Set weights $\mathbf{w} = [0.5, 0.5]$, $b = -0.8$:
    
    | $x_1$ | $x_2$ | $z = 0.5x_1 + 0.5x_2 - 0.8$ | Output |
    |-------|-------|-----------------------------|--------|
    | 0 | 0 | $-0.8$ | 0 |
    | 0 | 1 | $-0.3$ | 0 |
    | 1 | 0 | $-0.3$ | 0 |
    | 1 | 1 | $0.2$ | **1** |
    
    Perceptron correctly implements AND (100% accuracy on all 4 patterns).

??? example "Step 3: XOR failure — perceptron limitation"
    
    XOR: output 1 if inputs differ.
    
    | $x_1$ | $x_2$ | Desired |
    |-------|-------|--------|
    | 0 | 0 | 0 |
    | 0 | 1 | 1 |
    | 1 | 0 | 1 |
    | 1 | 1 | 0 |
    
    XOR is not linearly separable — no single line can separate the 4 points.
    Prove: any $\mathbf{w}, b$ that gives $0.5$ for $(0,1)$ and $(1,0)$ also gives $>0$ for $(0,0)$ or $(1,1)$.
    
    Perceptron convergence theorem: if data is linearly separable, algorithm converges in finite steps.
    XOR violates this → perceptron oscillates forever.

??? example "Step 4: MLP solves XOR"
    
    2-layer MLP: input(2) → hidden(2, ReLU) → output(1, sigmoid).
    
    $$W^{(1)} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}, \quad \mathbf{b}^{(1)} = \begin{bmatrix} 0 \\ -1 \end{bmatrix}, \quad W^{(2)} = [1, -2], \quad b^{(2)} = 0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Forward pass for $(x_1, x_2) = (1, 0)$:

    $$\mathbf{z}^{(1)} = [1, 0], \quad \mathbf{a}^{(1)} = \text{ReLU}([1, 0]) = [1, 0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$z^{(2)} = 1 \cdot 1 + (-2) \cdot 0 = 1, \quad \hat{y} = \sigma(1) = 0.731$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    All 4 XOR patterns classified correctly.

??? example "Step 5: Parameter count in deeper MLPs"
    
    MLP: 100 inputs → 256 → 128 → 64 → 10 outputs.
    
    Parameter count:
    ```text
    Layer 1: 100 × 256 + 256 bias = 25,856
    Layer 2: 256 × 128 + 128 bias = 32,896
    Layer 3: 128 × 64  + 64  bias = 8,256
    Layer 4: 64 × 10   + 10  bias = 650
    Total: 67,658 parameters
    ```
    
    Universal Approximation Theorem: 1 hidden layer with enough neurons can approximate any continuous function.
    But depth is more parameter-efficient — a 4-layer network needs fewer total neurons than a 1-layer one.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why can a single perceptron not solve the XOR problem?", "options": ["XOR requires more input features than a perceptron supports", "XOR is not linearly separable, and a single perceptron can only produce a linear decision boundary", "XOR outputs are not in the range [0, 1]", "The perceptron learning algorithm diverges on XOR"], "correct": 1, "explanation": "A single perceptron computes a weighted sum plus bias and applies an activation, producing a hyperplane decision boundary. XOR requires a nonlinear boundary — specifically, the union of two half-planes — which cannot be represented by a single hyperplane."}, {"question": "What happens to an MLP if all activation functions are replaced with the identity function?", "options": ["The network becomes more expressive because linear layers compose freely", "The network collapses into a single linear transformation regardless of depth", "The network can still approximate any continuous function via the universal approximation theorem", "Training converges faster but with lower final accuracy"], "correct": 1, "explanation": "Composing multiple linear transformations yields another linear transformation. Without nonlinear activations between layers, the entire network reduces to y = Wx + b for some combined W and b, regardless of how many layers are stacked."}, {"question": "An MLP has input dimension 100, two hidden layers of sizes 256 and 128, and output dimension 10. How many trainable parameters does it have (including biases)?", "options": ["59,786", "60,042", "60,298", "62,474"], "correct": 1, "explanation": "Using the formula sum of (n_{l-1} * n_l + n_l): Layer 1: 100*256 + 256 = 25,856. Layer 2: 256*128 + 128 = 32,896. Layer 3 (output): 128*10 + 10 = 1,290. Total = 25,856 + 32,896 + 1,290 = 60,042."}, {"question": "According to the universal approximation theorem, what is the key limitation that the theorem does NOT guarantee?", "options": ["The function to be approximated must be differentiable", "The required number of neurons may be exponentially large", "Gradient descent will find the correct weights to approximate the function", "The input space must be bounded"], "correct": 2, "explanation": "The universal approximation theorem is an existence result — it guarantees that a set of weights exists that can approximate any continuous function to arbitrary precision. It says nothing about whether gradient-based optimization will actually find those weights in practice."}, {"question": "Why are deeper MLPs generally more parameter-efficient than a single wide hidden layer for approximating the same function?", "options": ["Deeper networks use fewer activation functions overall", "Deeper networks build hierarchical feature representations, composing simple features into complex ones with fewer total parameters", "Wide layers suffer from the curse of dimensionality while deep layers do not", "The universal approximation theorem only applies to networks with 2+ hidden layers"], "correct": 1, "explanation": "Depth enables hierarchical composition — each layer transforms the representation from the previous layer, building complex functions from simpler building blocks. A single wide layer must memorize the function directly, requiring exponentially more neurons to achieve the same approximation quality."}]'></div>

<div class="flashcard-deck" data-deck-id="perceptrons-mlps" data-cards='[
  {"front": "What is the key difference between a single perceptron and an MLP?", "back": "A single perceptron can only solve linearly separable problems because it draws a single hyperplane decision boundary. An MLP stacks multiple perceptron layers with nonlinear activations between them, enabling it to approximate any continuous function."},
  {"front": "Why does stacking layers without activation functions fail?", "back": "Without nonlinear activations, composing multiple linear transformations yields another linear transformation. The entire MLP collapses into a single linear model regardless of depth."},
  {"front": "What does the universal approximation theorem guarantee and what does it not guarantee?", "back": "It guarantees a single-hidden-layer network with enough neurons can approximate any continuous function on a compact domain. It does not guarantee that gradient descent will find those weights or that the network will generalize."},
  {"front": "Why is a deeper network exponentially more parameter-efficient than a wide shallow one?", "back": "Depth enables hierarchical feature learning where each layer builds on simpler patterns from the previous layer. A deep network can represent complex functions with far fewer total parameters due to compositional reuse."},
  {"front": "What is the minimum MLP architecture needed to solve XOR?", "back": "Two inputs, one hidden layer with 2 neurons using a nonlinear activation, and one output neuron. The hidden layer carves two half-planes whose combination separates the XOR region."},
  {"front": "Why does initializing all weights to zero prevent an MLP from learning?", "back": "All neurons in each layer compute identical outputs and receive identical gradients, updating in lockstep. The network cannot break symmetry and is equivalent to having a single neuron per layer."},
  {"front": "What common convention causes confusion when counting MLP layers?", "back": "Different conventions count the input layer or only count hidden plus output layers. An L-layer network is often described as having L-1 hidden layers plus one output layer."}
]'></div>

