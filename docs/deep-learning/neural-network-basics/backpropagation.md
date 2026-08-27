---
title: Backpropagation
tags:
  - neural-networks
  - "difficulty: beginner"
  - "company: google"
  - "company: meta"
  - "company: openai"
last_reviewed: 2026-07
---

# Backpropagation

## Forward & Backward Flow

```mermaid
flowchart LR
    Input["Input x"] --> Forward["Forward Pass<br/>Compute output"]
    Forward --> Loss["Compute Loss"]
    Loss --> Backward["Backward Pass<br/>Chain Rule"]
    Backward --> Gradients["Compute Gradients"]
    Gradients --> Update["Update Weights"]
    Update --> Forward

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

When a neural network makes a wrong prediction, backpropagation figures out how much each connection weight contributed to the mistake, and in which direction to adjust it. It works **backwards** from the output (where the error is measured) through every layer, spreading the blame proportionally. Without this trick, training even a simple network would require impossibly more computation — it makes deep learning practical.

## Intuition

Imagine you're baking a cake and it tastes bad. You taste the final product (loss), then work backwards: was it the frosting? The batter? The oven temperature? Each step traces the error back to its contributing cause, and you adjust each ingredient proportionally to how much it contributed to the bad taste.

!!! tip "Analogy"
    Backpropagation is like assigning blame in reverse. The final loss tells you how wrong the cake is. You ask the last step (frosting) how much it contributed, then the step before that (baking), then the step before that (mixing), all the way back to the ingredients. Each step's "blame" is its contribution to the total error — that's the gradient.

The key insight: the chain rule lets us decompose a complex derivative into a product of local derivatives, each of which is easy to compute.

## How It Works

### Step 1: Forward Pass
Compute the output of each layer sequentially and cache intermediate values.

$$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$$


The activation applies a non-linear function to the pre-activation.

$$a^{(l)} = \sigma(z^{(l)})$$

where $a^{(0)} = x$ (the input). We store every $z^{(l)}$ and $a^{(l)}$ because we'll need them for the backward pass.

???+ eli5 "🧸 Explain Like I'm 5"
    A neural network is an assembly line. Station **l** takes the plate left by the previous
    station — **a^(l−1)**, the previous layer's output (or the raw input **x** at the first
    station) — blends it using recipe weights **W^(l)**, adds a fixed seasoning **b^(l)** (the
    bias), and the resulting mixture is **z^(l)**, the "pre-activation." A final squeeze through
    a flavour filter **σ** (the activation) turns that into **a^(l)**, the finished dish sent
    onward. Each station jots down both **z^(l)** and **a^(l)** on a notepad, because later, when
    a dish comes out wrong, you need every station's exact notes to figure out who contributed
    what to the mistake.

### Step 2: Compute Loss

The loss function measures the error between the network output and the target.

$$\mathcal{L} = \text{loss}(a^{(L)}, y)$$


For example, with MSE: $\mathcal{L} = \frac{1}{2}(a^{(L)} - y)^2$.

???+ eli5 "🧸 Explain Like I'm 5"
    **a^(L)** is the dish the last station served — the network's final prediction, with **L**
    marking the very last layer — and **y** is what the customer actually ordered. The loss
    **ℒ** is a single disappointment score: zero means a perfect match, bigger means worse. For
    MSE it is **ℒ = ½(a^(L) − y)²** — the gap between guess and truth, squared. Squaring is the
    key trick: a small miss of 0.1 becomes 0.005 disappointment, but a big miss of 3 becomes
    4.5, so gross errors are punished far harder than tiny ones. That one number is the *only*
    feedback the whole network gets; everything in backpropagation is the detective work of
    tracing it back to its causes.

### Step 3: Backward Pass (the core of backprop)

Starting from the output layer, compute the gradient of $\mathcal{L}$ with respect to each parameter using the chain rule.

**Output layer gradient** — the error signal $\delta^{(L)}$ at the final layer combines how much the loss changed with respect to the output, scaled by how sensitive the activation was at that point:

$$\delta^{(L)} = \frac{\partial \mathcal{L}}{\partial z^{(L)}} = \frac{\partial \mathcal{L}}{\partial a^{(L)}} \odot \sigma'(z^{(L)})$$


**Hidden layer gradients (propagating backwards)** — each layer's error signal $\delta^{(l)}$ is computed from the layer above it: take the next layer's error $\delta^{(l+1)}$, pass it back through the weight matrix (transposed), and scale by the local activation slope:

$$\delta^{(l)} = \left(W^{(l+1)}\right)^T \delta^{(l+1)} \odot \sigma'(z^{(l)})$$


**Parameter gradients** — the gradient for each weight matrix is the outer product of the error signal and the layer's input: how much blame this layer received ($\delta^{(l)}$) times how large an input each weight was acting on ($a^{(l-1)}$):

$$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)} \left(a^{(l-1)}\right)^T$$


???+ eli5 "🧸 Explain Like I'm 5"
    Backpropagation walks the assembly line **backwards**, handing blame from the final dish back
    to each station. The last station gets the full blame proportional to how wrong the output was.
    For every earlier station, the blame flows **in reverse** from the station ahead of it — passed
    back through the same connections that carried information forward, but now in the opposite
    direction. Each weight in a station gets blamed proportionally to two things: how much blame
    the station received overall, and how large an input that weight was reacting to. Think of it as
    each weight receiving a report card: "you contributed this much to the mistake, so adjust by
    this much."

The bias gradient equals the error signal at each layer.

$$\frac{\partial \mathcal{L}}{\partial b^{(l)}} = \delta^{(l)}$$

The $\odot$ is element-wise multiplication (Hadamard product). The term $\delta^{(l)}$ is the "error signal" at layer $l$.

???+ eli5 "🧸 Explain Like I'm 5"
    Every station has two dials: the weight matrix **W^(l)**, which decides how much each
    incoming ingredient counts, and the bias **b^(l)**, a fixed seasoning added no matter what
    arrived. Because the bias ignores the incoming ingredients entirely, no upstream path feeds
    into it — so its gradient is just the station's error signal **δ^(l)**, with no extra
    multiplication. Picture the bias as a background hum making every dish a little off by the
    same amount; to fix it you simply turn the hum down by exactly **δ^(l)**, the size of its
    contribution to the complaint. Nothing from the previous station is involved, which is why
    the formula has no other term.

### Step 4: Update Weights

Each parameter is updated in the direction that reduces the loss.

$$W^{(l)} \leftarrow W^{(l)} - \alpha \frac{\partial \mathcal{L}}{\partial W^{(l)}}$$


where $\alpha$ is the learning rate.

???+ eli5 "🧸 Explain Like I'm 5"
    Once each weight knows its blame, you take a small step that shrinks the loss. The learning
    rate **α** is how big that step is — typically a cautious number like 0.01. Too big a step
    overcorrects, like dumping salt in soup to fix blandness and making it undrinkable; too
    small a step is safe but crawl-slow. The minus sign is the whole point: you step *against*
    the gradient, downhill on the loss landscape, because you want errors to shrink. The rule
    **W^(l) ← W^(l) − α · ∂ℒ/∂W^(l)** means: take today's weights, subtract a small slice of
    their blame, and that's the improved recipe. Feed in another batch, re-measure the
    disappointment, nudge again — and after thousands of these cycles the network predicts
    accurately.

### Step-by-Step Numerical Example

Let's work through a tiny network: 1 input, 1 hidden neuron (sigmoid), 1 output neuron (sigmoid), trained on the point $(x=0.5, y=1)$.

**Network:**
- Input: $x = 0.5$
- Hidden: $z_1 = w_1 x + b_1$, $a_1 = \sigma(z_1)$
- Output: $z_2 = w_2 a_1 + b_2$, $\hat{y} = \sigma(z_2)$
- Loss: $\mathcal{L} = \frac{1}{2}(\hat{y} - y)^2$

**Initialize:** $w_1 = 0.8$, $b_1 = 0.1$, $w_2 = 0.5$, $b_2 = -0.2$

**Forward pass:**

$$z_1 = 0.8 \times 0.5 + 0.1 = 0.5$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The hidden neuron's activation applies the sigmoid to this pre-activation.

$$a_1 = \sigma(0.5) = \frac{1}{1 + e^{-0.5}} = 0.6225$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The output pre-activation combines the hidden activation with the output weights.

$$z_2 = 0.5 \times 0.6225 + (-0.2) = 0.1112$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The output activation gives the network's prediction.

$$\hat{y} = \sigma(0.1112) = 0.5278$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The MSE loss measures the squared difference from the target.

$$\mathcal{L} = \frac{1}{2}(0.5278 - 1)^2 = 0.1115$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


**Backward pass:**

The sigmoid derivative is $\sigma'(z) = \sigma(z)(1-\sigma(z))$.

$$\frac{\partial \mathcal{L}}{\partial \hat{y}} = \hat{y} - y = 0.5278 - 1 = -0.4722$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The sigmoid derivative at the output is needed to compute the error signal.

$$\sigma'(z_2) = 0.5278 \times (1 - 0.5278) = 0.2493$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The output error signal combines the loss gradient and sigmoid derivative.

$$\delta_2 = (-0.4722) \times 0.2493 = -0.1177$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The weight gradient is the error signal times the hidden activation.

$$\frac{\partial \mathcal{L}}{\partial w_2} = \delta_2 \cdot a_1 = -0.1177 \times 0.6225 = -0.0733$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The bias gradient equals the error signal directly.

$$\frac{\partial \mathcal{L}}{\partial b_2} = \delta_2 = -0.1177$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

Now propagate to hidden layer.

$$\delta_1 = w_2 \cdot \delta_2 \cdot \sigma'(z_1) = 0.5 \times (-0.1177) \times (0.6225 \times 0.3775)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


Simplifying the computation gives the hidden error signal.

$$= 0.5 \times (-0.1177) \times 0.2350 = -0.01384$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The hidden weight gradient uses this error signal and the original input.

$$\frac{\partial \mathcal{L}}{\partial w_1} = \delta_1 \cdot x = -0.01384 \times 0.5 = -0.00692$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The hidden bias gradient equals the hidden error signal.

$$\frac{\partial \mathcal{L}}{\partial b_1} = \delta_1 = -0.01384$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

**Update with $\alpha = 0.5$:**

$$w_1 \leftarrow 0.8 - 0.5 \times (-0.00692) = 0.8035$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Step-by-Step Numerical Example, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


The hidden bias is updated with the same learning rate.

$$b_1 \leftarrow 0.1 - 0.5 \times (-0.01384) = 0.1069$$


The output weight is adjusted based on its gradient.

$$w_2 \leftarrow 0.5 - 0.5 \times (-0.0733) = 0.5367$$


The output bias follows the same update rule.

$$b_2 \leftarrow -0.2 - 0.5 \times (-0.1177) = -0.1412$$


After one update, $w_2$ increased (it needs to push $\hat{y}$ closer to 1) and $w_1$ increased slightly. Running this for many iterations converges toward the target.

???+ eli5 "🧸 Explain Like I'm 5"
    The arithmetic above is one full cycle for a tiny two-layer network. It guessed **ŷ = 0.528**
    when the truth was **y = 1**, a disappointment of **ℒ = 0.111**. Walking the blame back, the
    output weight **w₂** got **∂ℒ/∂w₂ = −0.073** — negative meaning "you were holding back, so
    grow" — while the hidden weight **w₁** got only **∂ℒ/∂w₁ = −0.007**, because blame shrinks
    as it passes back through the sigmoid's sensitivity **σ′**. With learning rate **α = 0.5**,
    each weight moves half a step the helpful way: **w₂** rises 0.5 → 0.537, **w₁** 0.8 → 0.804.
    A single update barely dents the prediction, but run this same cycle thousands of times on
    thousands of examples and the network settles into near-perfect predictions.

## Math & Code

=== "Math"

    1. **Chain rule:** $\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial z} \cdot \frac{\partial z}{\partial w}$
       - Decomposes complex derivatives into local, computable pieces

    2. **Error signal:** $\delta^{(l)} = \frac{\partial \mathcal{L}}{\partial z^{(l)}}$
       - For output layer: $\delta^{(L)} = \nabla_{a^{(L)}} \mathcal{L} \odot \sigma'(z^{(L)})$
       - For hidden layers: $\delta^{(l)} = (W^{(l+1)})^T \delta^{(l+1)} \odot \sigma'(z^{(l)})$

    3. **Weight gradient:** $\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)} (a^{(l-1)})^T$
       - Outer product of error signal and previous activation

    4. **Bias gradient:** $\frac{\partial \mathcal{L}}{\partial b^{(l)}} = \delta^{(l)}$
       - Averaged over the batch in practice

    5. **Weight update:** $W^{(l)} \leftarrow W^{(l)} - \alpha \frac{\partial \mathcal{L}}{\partial W^{(l)}}$
       - $\alpha$: learning rate

=== "Code"

    ### Using PyTorch (Automatic Differentiation)

    ```python
    import torch
    import torch.nn as nn

    # PyTorch handles backprop automatically via autograd
    model = nn.Sequential(
        nn.Linear(10, 64),
        nn.ReLU(),
        nn.Linear(64, 1)
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    x = torch.randn(32, 10)
    y = torch.randn(32, 1)

    # Forward
    y_hat = model(x)
    loss = loss_fn(y_hat, y)

    # Backward — one line does all of backprop
    loss.backward()  # gradients stored in .grad attributes

    # Inspect gradients
    for name, param in model.named_parameters():
        print(f"{name}: grad norm = {param.grad.norm():.4f}")

    # Update
    optimizer.step()
    optimizer.zero_grad()
    ```

    ### From Scratch (NumPy)

    ```python
    import numpy as np

    class MLPBackprop:
        def __init__(self, layer_dims):
            self.weights = []
            self.biases = []
            for i in range(len(layer_dims) - 1):
                w = np.random.randn(layer_dims[i+1], layer_dims[i]) * np.sqrt(2.0 / layer_dims[i])
                b = np.zeros((layer_dims[i+1], 1))
                self.weights.append(w)
                self.biases.append(b)

        def _relu(self, z):
            return np.maximum(0, z)

        def _relu_deriv(self, z):
            return (z > 0).astype(float)

        def forward(self, X):
            self.Z = []
            self.A = [X]
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                z = w @ self.A[-1] + b
                self.Z.append(z)
                if i < len(self.weights) - 1:
                    self.A.append(self._relu(z))
                else:
                    self.A.append(z)  # linear output for regression
            return self.A[-1]

        def backward(self, y, lr=0.01):
            m = y.shape[1]  # batch size
            n_layers = len(self.weights)

            # Output layer gradient (MSE loss)
            delta = (self.A[-1] - y) / m  # (n_out, m)

            for i in reversed(range(n_layers)):
                # Weight and bias gradients
                dW = delta @ self.A[i].T
                db = np.sum(delta, axis=1, keepdims=True)

                # Propagate error to previous layer
                if i > 0:
                    delta = (self.weights[i].T @ delta) * self._relu_deriv(self.Z[i-1])

                # Update
                self.weights[i] -= lr * dW
                self.biases[i] -= lr * db

        def train_step(self, X, y, lr=0.01):
            y_hat = self.forward(X)
            loss = np.mean((y_hat - y) ** 2) / 2
            self.backward(y, lr)
            return loss

    # Usage
    mlp = MLPBackprop([10, 64, 32, 1])
    X = np.random.randn(10, 32)
    y = np.random.randn(1, 32)
    loss = mlp.train_step(X, y, lr=0.001)
    print(f"Loss: {loss:.4f}")
    ```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Can you walk through backprop on a 2-layer network by hand?
    - Do you understand it's just the chain rule applied systematically?
    - Can you explain why we cache activations during the forward pass?
    - Do you know what computational graphs are and how frameworks use them?
    - Can you explain vanishing/exploding gradients as a consequence of multiplying many small/large derivatives?

**Common question phrasings:**

- "Walk me through backpropagation step by step."
- "Why do we need the forward pass values during backprop?"
- "What's the computational complexity of backprop vs. forward pass?"
- "How does PyTorch's autograd work?"

## Common Follow-Up Questions

- **Q: What's the time complexity of backprop?**
  A: Same order as the forward pass — $O(\text{number of connections})$. Both are dominated by the matrix multiplications at each layer.

- **Q: How does automatic differentiation differ from symbolic or numerical differentiation?**
  A: Symbolic derives a closed-form expression (expensive to compute for large networks). Numerical uses finite differences ($\frac{f(x+\epsilon) - f(x)}{\epsilon}$) — requires one forward pass per parameter. Autodiff (backprop) computes exact gradients in one backward pass, same cost as one forward pass, by decomposing via the chain rule.

- **Q: What are vanishing and exploding gradients?**
  A: When gradients are multiplied through many layers, sigmoid/tanh derivatives (always $< 1$) cause gradients to shrink exponentially (vanish), while large weights can cause them to grow (explode). This is why ReLU, batch norm, skip connections, and proper initialization matter.

- **Q: Why does PyTorch need `zero_grad()`?**
  A: Gradients accumulate by default (useful for RNNs or gradient accumulation). Without zeroing, gradients from previous steps add to current ones, leading to incorrect updates.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Confusing backpropagation with gradient descent. Backprop *computes* the gradients; gradient descent *uses* them to update weights. They're separate steps.
    - **Mistake:** Forgetting that $\delta^{(l)}$ involves the activation derivative. If you use a linear activation, $\sigma'(z) = 1$ and the gradient passes through unchanged — but so does the linearity of the network.
    - **Mistake:** Thinking backprop only works for feedforward networks. The same chain-rule principle applies to RNNs (backprop through time), CNNs (weight sharing), and any differentiable computation graph.
    - **Mistake:** Assuming backprop guarantees good gradients. Saturating activations, poor initialization, or bad architecture choices can make gradients useless (too small, too large, or noisy).
    - **Mistake:** Not understanding why the transpose of $W^{(l+1)}$ appears in $\delta^{(l)}$. The transpose is exactly what the chain rule gives: $\frac{\partial z^{(l+1)}}{\partial z^{(l)}} = W^{(l+1)}$, and we need the adjoint for the backward pass.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"backpropagation","label":"Backpropagation","url":"./"},"prereqs":[{"id":"perceptrons","label":"Perceptrons &amp; MLPs","url":"./perceptrons-mlps.md"},{"id":"activation-functions","label":"Activation Functions","url":"./activation-functions.md"}],"next":[{"id":"batch-norm","label":"Batch Normalization","url":"../optimization/batch-normalization.md","desc":"Vanishing gradients"},{"id":"distributed-training","label":"Distributed Training","url":"../training-practices/distributed-training.md"}],"related":[{"id":"loss-functions","label":"Loss Functions","url":"./loss-functions.md","desc":"Determines gradient of loss"},{"id":"sgd-variants","label":"SGD Variants","url":"../optimization/sgd-variants.md","desc":"How to use gradients"},{"id":"comp-graphs","label":"Computational Graphs","url":"../../math-foundations/calculus/computational-graphs.md","desc":"Autodiff theory"},{"id":"derivatives","label":"Derivatives &amp; Gradients","url":"../../math-foundations/calculus/derivatives-gradients.md","desc":"Chain rule foundations"}]}'></div>

## Walkthrough

???+ example "Step 1: Tiny network setup"
    
    2-layer network: input (2) → hidden (2, ReLU) → output (1, linear).
    
    Input: $\mathbf{x} = [1.0, -0.5]^T$, target: $y = 0.8$.
    
    Initial weights and biases:

    $$W^{(1)} = \begin{bmatrix} 0.3 & -0.2 \\ 0.1 & 0.4 \end{bmatrix}, \quad \mathbf{b}^{(1)} = [0.1, -0.1]$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$W^{(2)} = [0.5, -0.3], \quad b^{(2)} = 0.2$$

    
    Loss: MSE $\mathcal{L} = \frac{1}{2}(\hat{y} - y)^2$.

??? example "Step 2: Forward pass"
    
    Layer 1 (hidden):

    $$\mathbf{z}^{(1)} = W^{(1)} \mathbf{x} + \mathbf{b}^{(1)} = \begin{bmatrix} 0.3 & -0.2 \\ 0.1 & 0.4 \end{bmatrix} \begin{bmatrix} 1.0 \\ -0.5 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 0.3 \\ -0.1 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


    $$\mathbf{a}^{(1)} = \text{ReLU}(\mathbf{z}^{(1)}) = [0.3, 0.0]$$

    
    Layer 2 (output):

    $$z^{(2)} = W^{(2)} \mathbf{a}^{(1)} + b^{(2)} = 0.5 \cdot 0.3 + (-0.3) \cdot 0.0 + 0.2 = 0.35$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$\hat{y} = a^{(2)} = z^{(2)} = 0.35$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Loss: $\mathcal{L} = \frac{1}{2}(0.35 - 0.8)^2 = 0.10125$

??? example "Step 3: Backward pass — output layer"
    
    Gradient of loss w.r.t. output: $\frac{\partial \mathcal{L}}{\partial \hat{y}} = \hat{y} - y = 0.35 - 0.8 = -0.45$
    
    At output layer (linear, $\sigma'(z) = 1$):

    $$\delta^{(2)} = \frac{\partial \mathcal{L}}{\partial z^{(2)}} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot 1 = -0.45$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Parameter gradients:

    $$\frac{\partial \mathcal{L}}{\partial W^{(2)}} = \delta^{(2)} \cdot \mathbf{a}^{(1)} = [-0.45 \cdot 0.3, -0.45 \cdot 0.0] = [-0.135, 0.0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\frac{\partial \mathcal{L}}{\partial b^{(2)}} = \delta^{(2)} = -0.45$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


??? example "Step 4: Backward pass — hidden layer"
    
    ReLU derivative: $\sigma'(z) = 1$ if $z > 0$, else $0$.

    $$\sigma'(\mathbf{z}^{(1)}) = [\text{ReLU}'(0.3), \text{ReLU}'(-0.1)] = [1, 0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Error signal:

    $$\boldsymbol{\delta}^{(1)} = (W^{(2)})^T \delta^{(2)} \odot \sigma'(\mathbf{z}^{(1)}) = \begin{bmatrix} 0.5 \\ -0.3 \end{bmatrix} \cdot (-0.45) \odot \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} -0.225 \\ 0 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Parameter gradients:

    $$\frac{\partial \mathcal{L}}{\partial W^{(1)}} = \boldsymbol{\delta}^{(1)} \mathbf{x}^T = \begin{bmatrix} -0.225 \\ 0 \end{bmatrix} [1.0, -0.5] = \begin{bmatrix} -0.225 & 0.1125 \\ 0 & 0 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


    $$\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(1)}} = \boldsymbol{\delta}^{(1)} = [-0.225, 0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


??? example "Step 5: Parameter update and result"
    
    With learning rate $\alpha = 0.1$:
    
    $$W^{(2)} := [0.5, -0.3] - 0.1 \cdot [-0.135, 0.0] = [0.5135, -0.3]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$b^{(2)} := 0.2 - 0.1 \cdot (-0.45) = 0.245$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$W^{(1)} := \begin{bmatrix} 0.3 & -0.2 \\ 0.1 & 0.4 \end{bmatrix} - 0.1 \cdot \begin{bmatrix} -0.225 & 0.1125 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 0.3225 & -0.21125 \\ 0.1 & 0.4 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    After update, new forward pass: $\hat{y} = 0.378$, Loss = $0.089$ — loss decreased by 12.1% in one step.
    
    After 1000 iterations: $\hat{y} \to 0.798$, Loss $\to 2.1 \times 10^{-5}$ (near-perfect fit).


## Walkthrough

???+ example "Step 1: Tiny network setup"
    
    2-layer network: input (2) → hidden (2, ReLU) → output (1, linear).
    
    Input: $\mathbf{x} = [1.0, -0.5]^T$, target: $y = 0.8$.
    
    Initial weights and biases:

    $$W^{(1)} = \begin{bmatrix} 0.3 & -0.2 \\ 0.1 & 0.4 \end{bmatrix}, \quad \mathbf{b}^{(1)} = [0.1, -0.1]$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$W^{(2)} = [0.5, -0.3], \quad b^{(2)} = 0.2$$

    
    Loss: MSE $\mathcal{L} = \frac{1}{2}(\hat{y} - y)^2$.

??? example "Step 2: Forward pass"
    
    Layer 1 (hidden):

    $$\mathbf{z}^{(1)} = W^{(1)} \mathbf{x} + \mathbf{b}^{(1)} = \begin{bmatrix} 0.3 & -0.2 \\ 0.1 & 0.4 \end{bmatrix} \begin{bmatrix} 1.0 \\ -0.5 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 0.3 \\ -0.1 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


    $$\mathbf{a}^{(1)} = \text{ReLU}(\mathbf{z}^{(1)}) = [0.3, 0.0]$$

    
    Layer 2 (output):

    $$z^{(2)} = W^{(2)} \mathbf{a}^{(1)} + b^{(2)} = 0.5 \cdot 0.3 + (-0.3) \cdot 0.0 + 0.2 = 0.35$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$\hat{y} = a^{(2)} = z^{(2)} = 0.35$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Loss: $\mathcal{L} = \frac{1}{2}(0.35 - 0.8)^2 = 0.10125$

??? example "Step 3: Backward pass — output layer"
    
    Gradient of loss w.r.t. output: $\frac{\partial \mathcal{L}}{\partial \hat{y}} = \hat{y} - y = 0.35 - 0.8 = -0.45$
    
    At output layer (linear, $\sigma'(z) = 1$):

    $$\delta^{(2)} = \frac{\partial \mathcal{L}}{\partial z^{(2)}} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot 1 = -0.45$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Parameter gradients:

    $$\frac{\partial \mathcal{L}}{\partial W^{(2)}} = \delta^{(2)} \cdot \mathbf{a}^{(1)} = [-0.45 \cdot 0.3, -0.45 \cdot 0.0] = [-0.135, 0.0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\frac{\partial \mathcal{L}}{\partial b^{(2)}} = \delta^{(2)} = -0.45$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


??? example "Step 4: Backward pass — hidden layer"
    
    ReLU derivative: $\sigma'(z) = 1$ if $z > 0$, else $0$.

    $$\sigma'(\mathbf{z}^{(1)}) = [\text{ReLU}'(0.3), \text{ReLU}'(-0.1)] = [1, 0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Error signal:

    $$\boldsymbol{\delta}^{(1)} = (W^{(2)})^T \delta^{(2)} \odot \sigma'(\mathbf{z}^{(1)}) = \begin{bmatrix} 0.5 \\ -0.3 \end{bmatrix} \cdot (-0.45) \odot \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} -0.225 \\ 0 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Parameter gradients:

    $$\frac{\partial \mathcal{L}}{\partial W^{(1)}} = \boldsymbol{\delta}^{(1)} \mathbf{x}^T = \begin{bmatrix} -0.225 \\ 0 \end{bmatrix} [1.0, -0.5] = \begin{bmatrix} -0.225 & 0.1125 \\ 0 & 0 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


    $$\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(1)}} = \boldsymbol{\delta}^{(1)} = [-0.225, 0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


??? example "Step 5: Parameter update and result"
    
    With learning rate $\alpha = 0.1$:
    
    $$W^{(2)} := [0.5, -0.3] - 0.1 \cdot [-0.135, 0.0] = [0.5135, -0.3]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$b^{(2)} := 0.2 - 0.1 \cdot (-0.45) = 0.245$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$W^{(1)} := \begin{bmatrix} 0.3 & -0.2 \\ 0.1 & 0.4 \end{bmatrix} - 0.1 \cdot \begin{bmatrix} -0.225 & 0.1125 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 0.3225 & -0.21125 \\ 0.1 & 0.4 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    After update, new forward pass: $\hat{y} = 0.378$, Loss = $0.089$ — loss decreased by 12.1% in one step.
    
    After 1000 iterations: $\hat{y} \to 0.798$, Loss $\to 2.1 \times 10^{-5}$ (near-perfect fit).


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are activations cached during the forward pass in backpropagation?", "options": ["To reduce memory usage during the backward pass", "Because the backward pass needs them to compute local derivatives via the chain rule", "To enable parallel computation across layers", "To serve as a checkpoint for resuming training"], "correct": 1, "explanation": "The backward pass computes gradients using the chain rule, which requires the local derivatives at each layer. These local derivatives depend on the pre-activation values z^(l) and activations a^(l) computed during the forward pass. Without caching them, we would need to recompute the entire forward pass for each layer."}, {"question": "What is the time complexity of backpropagation compared to the forward pass?", "options": ["It is O(n) while the forward pass is O(n²)", "It is the same order as the forward pass — O(number of connections)", "It is twice as expensive as the forward pass", "It is logarithmic in the number of parameters"], "correct": 1, "explanation": "Both the forward and backward passes are dominated by matrix multiplications at each layer, making them the same order of complexity — O(number of connections). The backward pass requires roughly the same amount of computation as the forward pass."}, {"question": "What happens to gradients when using sigmoid activations in very deep networks?", "options": ["They grow exponentially large (exploding gradients)", "They remain stable regardless of depth", "They shrink exponentially toward zero (vanishing gradients) because sigmoid derivatives are always ≤ 0.25", "They oscillate randomly between positive and negative values"], "correct": 2, "explanation": "The sigmoid derivative σ(z)(1-σ(z)) has a maximum value of 0.25. When gradients are multiplied through many layers via the chain rule, multiplying by values ≤ 0.25 repeatedly causes the gradient to shrink exponentially, eventually becoming too small for effective learning."}, {"question": "Why does PyTorch accumulate gradients by default instead of overwriting them?", "options": ["It is a bug that was never fixed", "Accumulation is useful for RNNs and gradient accumulation across micro-batches, saving memory", "Overwriting gradients would cause numerical overflow", "It is required for the chain rule to work correctly"], "correct": 1, "explanation": "Gradient accumulation allows gradients from multiple forward passes to be summed, which is useful for training with effective batch sizes larger than GPU memory allows, and for RNNs where gradients from multiple timesteps need to be combined. Without zero_grad(), old gradients would incorrectly add to new ones."}, {"question": "How does automatic differentiation differ from numerical differentiation?", "options": ["Autodiff is less accurate but faster", "Autodiff computes exact gradients in one backward pass at the same cost as one forward pass; numerical differentiation requires one forward pass per parameter", "Numerical differentiation is always preferred in practice", "They are identical in both cost and accuracy"], "correct": 1, "explanation": "Numerical differentiation uses finite differences (f(x+ε) - f(x))/ε, requiring a separate forward pass for each parameter — prohibitively expensive for millions of parameters. Autodiff decomposes derivatives via the chain rule, computing exact gradients for all parameters in a single backward pass at the cost of roughly one forward pass."}]'></div>

<div class="flashcard-deck" data-deck-id="backpropagation" data-cards='[
  {"front": "What is the fundamental mathematical principle behind backpropagation?", "back": "Backpropagation applies the chain rule from calculus systematically. It decomposes the gradient of the loss with respect to each weight into a product of local derivatives computed from values cached during the forward pass."},
  {"front": "Why does backpropagation cache activation values during the forward pass?", "back": "The backward pass uses the chain rule and requires local derivatives at each layer that depend on pre-activation and activation values from the forward pass. Caching avoids recomputing the entire forward pass."},
  {"front": "What is the time complexity of backpropagation compared to the forward pass?", "back": "Both have the same order of complexity dominated by matrix multiplications at each layer. Running backward requires roughly the same number of floating-point operations as running forward."},
  {"front": "How does backpropagation differ from gradient descent?", "back": "Backpropagation computes gradients of the loss with respect to every parameter using the chain rule. Gradient descent then uses those gradients to update weights. They are separate steps."},
  {"front": "Why does PyTorch require optimizer.zero_grad() before each training step?", "back": "Gradients accumulate by default for use cases like RNNs or gradient accumulation across batches. Without zeroing, gradients from previous steps add to current ones, producing incorrect updates."},
  {"front": "Why does the hidden layer error signal involve the transpose of the weight matrix from the layer above?", "back": "The transpose arises from the chain rule. The gradient with respect to the previous layer activations involves multiplying by the weight matrix transposed, propagating blame backward through the same connections."},
  {"front": "What causes vanishing and exploding gradients during backpropagation?", "back": "Gradients are multiplied by weight matrices and activation derivatives at each layer. When factors are consistently less than 1, gradients shrink exponentially. When greater than 1, they grow exponentially."}
]'></div>

