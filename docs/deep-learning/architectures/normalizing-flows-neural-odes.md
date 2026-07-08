---
title: "Normalizing Flows & Neural ODEs"
tags:
  - deep-learning
  - architectures
  - flow-matching
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Normalizing Flows & Neural ODEs

Prerequisite: the theoretical foundation of flow matching — invertible transformations, continuous-depth models, and continuous normalizing flows.

## TL;DR

Normalizing flows convert a simple distribution (Gaussian) into a complex one through a sequence of invertible transformations, giving exact likelihoods — but at the cost of architectural constraints (coupling layers, 1x1 convolutions). Neural ODEs define continuous-depth models where the forward pass is an ODE solve, trading discretization error for constant memory via the adjoint method. Continuous Normalizing Flows (CNFs) combine both: an ODE defines the flow, and the instantaneous change-of-variables formula gives exact log-likelihoods. This is the theoretical foundation of flow matching.

## Intuition

Think of shaping clay. A normalizing flow starts with a simple lump (a Gaussian) and applies a series of gentle, invertible pushes and pulls until the lump looks like your data distribution. Because each push is invertible, you can always trace back — and compute exactly how likely any given shape is.

A Neural ODE is like taking a video of the clay-shaping process instead of discrete snapshots. Instead of "apply layer 1, then layer 2, then layer 3," you define a continuous velocity field that tells the clay how to move at every moment. An ODE solver figures out the intermediate steps.

Continuous Normalizing Flows are what happens when you turn the shaping process into a video: the clay moves according to a neural-parameterized velocity field, and you can compute the exact probability at any point by tracking how the volume changes along the trajectory.

## Deep Dive

### Normalizing Flows

#### Core Idea

A normalizing flow transforms a simple base distribution $p_Z(z)$ (usually $\mathcal{N}(0, I)$) into a complex target distribution $p_X(x)$ through a sequence of invertible, differentiable transformations $f = f_1 \circ f_2 \circ \cdots \circ f_K$:

$$x = f(z), \quad z \sim p_Z(z)$$
<!-- eli5-skip: notation restatement -->

Since each $f_k$ is invertible, we can compute the density of $x$ using the change-of-variables formula:

$$p_X(x) = p_Z(f^{-1}(x)) \cdot \left|\det \frac{\partial f^{-1}(x)}{\partial x}\right|$$
<!-- eli5-skip: notation restatement -->

Or equivalently, working forwards:

$$p_X(x) = p_Z(z) \cdot \left|\det \frac{\partial f(z)}{\partial z}\right|^{-1}$$
<!-- eli5-skip: notation restatement -->

The "normalizing" part: we normalize a simple distribution into a complex one. The "flow" part: the transformations form a flow of probability mass.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you have a lump of dough shaped like a simple ball — that's your Gaussian **p_Z(z)**. Each fold and stretch you make is an invertible function **f** that reshapes the dough into something complex, like a pretzel — that's **p_X(x)**. Because every move is reversible, you can always trace back from the pretzel to the original ball. The tricky part is keeping track of how much each fold stretches or compresses the dough. The **|det ∂f⁻¹/∂x|** term measures exactly that — it's the volume change factor. If you stretch the dough thin in one direction, the density shrinks there to keep total probability the same. The formula **p_X(x) = p_Z(f⁻¹(x)) · |det ∂f⁻¹/∂x|** says: find the original ball position **f⁻¹(x)**, look up its density, and adjust by how much the fold warped the space.

#### Change-of-Variables Formula

For a single invertible transformation $f: \mathbb{R}^D \to \mathbb{R}^D$:

$$p_X(x) = p_Z(f^{-1}(x)) \cdot \left|\det J_{f^{-1}}(x)\right|$$
<!-- eli5-skip: notation restatement -->

where $J_{f^{-1}}$ is the Jacobian of the inverse transformation.

The determinant term accounts for how the transformation warps volume. If $f$ stretches space in some directions, the density must shrink to conserve probability mass.

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a rubber sheet with dots drawn on it. When you stretch the sheet, the dots spread apart — the area each dot covers grows. The Jacobian determinant **|det J|** measures exactly how much the stretching changes the area at each point. If the determinant is 2, the area doubled, so the density at that point halves (probability is conserved — it just spreads out). The challenge is that computing this determinant normally takes **O(D³)** time, which is way too slow for large inputs. That's why flow architectures cleverly design their transformations so the Jacobian is triangular or diagonal — making the determinant just a simple product of diagonal entries.

The challenge: computing $\det J$ is $O(D^3)$ for a general $D \times D$ Jacobian. Flow architectures are designed so that $J$ has a tractable determinant (triangular, diagonal, or low-rank structure).

#### Architectures

**RealNVP (Real-valued Non-Volume Preserving):**

Uses **affine coupling layers**. Split the input into two halves: $x = [x_a, x_b]$.

$$y_a = x_a$$
<!-- eli5-skip: notation restatement -->
$$y_b = x_b \odot \exp(s(x_a)) + t(x_a)$$
<!-- eli5-skip: notation restatement -->

where $s$ (scale) and $t$ (translate) are arbitrary neural networks. The Jacobian of this transformation is lower-triangular:

$$J = \begin{bmatrix} I & 0 \\ \frac{\partial y_b}{\partial x_a} & \text{diag}(\exp(s(x_a))) \end{bmatrix}$$
<!-- eli5-skip: notation restatement -->

The determinant is $\prod_i \exp(s(x_a))_i = \exp(\sum_i s(x_a)_i)$ — trivially computable.

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a recipe with two bowls of ingredients. Bowl A (**x_a**) stays untouched — you just look at it. Bowl B (**x_b**) gets modified based on what's in bowl A: you multiply each ingredient by a scaling factor **exp(s(x_a))** and add a shift **t(x_a)**. Both **s** and **t** are neural networks that learn the right transformation. The magic is that the Jacobian of this operation is lower-triangular — the determinant is just the product of the scale factors **exp(s(x_a))_i**, which is trivial to compute. You can also reverse it: given **y_b**, just subtract the shift and divide by the scale to recover **x_b**. By stacking several of these layers with alternating masks (sometimes bowl A and B swap roles), the flow becomes expressive enough to model complex distributions while keeping both forward and inverse passes cheap.

**Glow:**

Extends RealNVP with:
- **1x1 invertible convolutions** for channel mixing (instead of fixed channel permutations)
- **Act normalization** (learnable per-channel scale and bias, initialized to data statistics)
- **Multi-scale architecture** that splits off half the dimensions at each level

Glow was the first flow that produced visually convincing images (faces, bedrooms) at 256x256 resolution.

**MAF (Masked Autoregressive Flow):**

Uses autoregressive transformations where each dimension depends on previous ones:

$$y_i = (x_i - \mu_i(x_{1:i-1})) \cdot \exp(-\alpha_i(x_{1:i-1}))$$
<!-- eli5-skip: notation restatement -->

The Jacobian is triangular (each $y_i$ depends only on $x_1, \ldots, x_i$), so the determinant is the product of diagonal entries.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine writing a story word by word. Each new word **yᵢ** is chosen based on all the words you've written so far (**x₁** through **xᵢ₋₁**), plus your own current thought **xᵢ**. The function **μᵢ(x₁:ᵢ₋₁)** predicts what word you'd expect next, and **αᵢ(x₁:ᵢ₋₁)** measures how uncertain that prediction is. The formula **yᵢ = (xᵢ − μᵢ) · exp(−αᵢ)** subtracts the prediction and scales by uncertainty — like asking "how surprising is this word, really?" Because each output only depends on previous inputs, the Jacobian is triangular and its determinant is just the product of the diagonal **exp(−αᵢ)** terms. The catch: generating new samples requires going word by word sequentially, which is slow.

**IAF (Inverse Autoregressive Flow):**

The inverse of MAF. Instead of $x \to y$ being autoregressive, $y \to z$ (the inverse) is autoregressive. IAF is fast for generation (one pass) but slow for density evaluation (sequential). MAF is the opposite.

| Architecture | Forward Pass | Inverse Pass | Jacobian Cost | Use Case |
|---|---|---|---|---|
| RealNVP | Fast (parallel) | Fast (parallel) | Cheap | Image generation, density estimation |
| Glow | Fast (parallel) | Fast (parallel) | Cheap | High-res images |
| MAF | Sequential | Parallel (fast) | Cheap | Density estimation |
| IAF | Parallel (fast) | Sequential | Cheap | Variational inference |

#### Trade-off: Exact Likelihoods vs. Architectural Constraints

Normalizing flows give you something no other generative model can: **exact likelihoods**. You can compute $p(x)$ for any $x$, which means:
- You can use the likelihood as a training objective directly (no adversarial loss, no ELBO)
- You can detect out-of-distribution samples
- You get a latent space with meaningful interpolation

But the price is severe:
- Every layer must be invertible, which limits expressivity
- The Jacobian determinant must be tractable, constraining layer design
- The latent dimension must equal the data dimension (no compression)
- Scaling to high dimensions (e.g., 1024x1024 images) is still challenging
- Generating samples requires running through all $K$ layers sequentially (no parallel shortcuts)

In practice, flows have been largely replaced by diffusion models for image generation. But they remain theoretically important — especially as the foundation for flow matching.

### Neural ODEs

#### Core Idea

Neural ODEs define the hidden state $h(t)$ as the solution to an initial value problem:

$$\frac{dh(t)}{dt} = f_\theta(h(t), t), \quad h(t_0) = x$$
<!-- eli5-skip: notation restatement -->

where $f_\theta$ is a neural network parameterizing the derivative. Instead of stacking discrete layers, we integrate the ODE from $t_0$ to $t_1$:

$$h(t_1) = h(t_0) + \int_{t_0}^{t_1} f_\theta(h(t), t) \, dt$$
<!-- eli5-skip: notation restatement -->

The forward pass is an ODE solve using any black-box solver (Euler, Runge-Kutta, Dormand-Prince).

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of a neural network with discrete layers like "layer 1, layer 2, layer 3," imagine a ball rolling down a hill where the slope at every point is defined by a neural network **f_θ(h(t), t)**. The ball starts at **h(t₀) = x** and rolls according to the velocity field. After time **t₁ − t₀**, you read off where the ball ended up — that's **h(t₁)**. The integral **∫ f_θ(h(t), t) dt** sums up all those tiny pushes along the way. An ODE solver like Euler's method approximates this by taking small steps: **h(t + Δt) = h(t) + Δt · f_θ(h(t), t)** — just follow the slope for a tiny bit, then recheck. Adaptive solvers like Dormand-Prince automatically pick smaller steps where the slope changes fast, bigger steps where it's smooth.

#### Solving with ODE Solvers

An ODE solver approximates the integral by taking discrete steps. For example, Euler's method:

$$h(t + \Delta t) = h(t) + \Delta t \cdot f_\theta(h(t), t)$$
<!-- eli5-skip: notation restatement -->

Adaptive solvers (like DOPRI5) adjust step size to maintain accuracy, giving a controllable trade-off between speed and precision.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine hiking along a trail where the direction changes at every step. Euler's method is like taking a step in the current direction, then stopping to check which way to go next. If the trail curves sharply, you need smaller steps to stay on track — that's what adaptive solvers do automatically. The step size **Δt** controls how far you go before rechecking. Bigger steps are faster but less accurate; smaller steps are precise but costly. The key insight is you don't need to implement the ODE solver yourself — just call **odeint(f_theta, h0, t_span)** and a library handles the stepping. The neural network **f_θ** only needs to output "which direction to go" at each point; the solver figures out the path.

#### Adjoint Method: Memory-Efficient Backpropagation

The problem with naively differentiating through an ODE solver: you'd have to store all intermediate states (like a $T$-layer ResNet with adaptive $T$). For long integrations, this is prohibitive.

The adjoint method solves this. Define the **adjoint** $a(t) = \partial L / \partial h(t)$. Using the chain rule:

$$\frac{da(t)}{dt} = -a(t)^\top \frac{\partial f_\theta(h(t), t)}{\partial h(t)}$$
<!-- eli5-skip: notation restatement -->

The gradients for $\theta$ are:

$$\frac{dL}{d\theta} = -\int_{t_1}^{t_0} a(t)^\top \frac{\partial f_\theta(h(t), t)}{\partial \theta} dt$$
<!-- eli5-skip: notation restatement -->

The key insight: we integrate the adjoint ODE **backwards** in time, recomputing $h(t)$ as we go (the solver can invert its own trajectory). This requires:
- Only $O(1)$ memory (no stored intermediates)
- One additional call to the ODE solver (backward pass)

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're retracing your footprints in the snow — but backwards. Instead of storing every position you visited (which would eat tons of memory for a long hike), you walk the trail again in reverse. At each step, you recompute where you were and figure out how sensitive the final result was to changes at that point. That sensitivity is the **adjoint a(t) = ∂L/∂h(t)**. The formula **da(t)/dt = −a(t)ᵀ · ∂f_θ/∂h** tells you how that sensitivity changes as you walk backwards. When you reach the start, you know exactly how to adjust every parameter **θ** along the way: **dL/dθ = −∫ a(t)ᵀ · ∂f_θ/∂θ dt**. The cost: one extra walk through the trail (the backward ODE solve), but constant memory regardless of how long the trail was.

The trade-off: we pay compute for the reverse solve, but memory is constant regardless of integration depth.

#### Advantages

- **Memory efficiency**: $O(1)$ memory for training, regardless of the number of solver steps
- **Continuous-depth**: Instead of choosing a discrete number of layers, you choose an integration time. The "depth" adapts to the problem.
- **Irregular time series**: Naturally handle data sampled at arbitrary times
- **Tolerance-controlled accuracy**: Trade compute for precision at inference time

#### Limitations

- **Speed**: ODE solvers can require many function evaluations (sometimes 100+ NFEs)
- **Stiffness**: Some ODEs are numerically stiff, requiring specialized solvers
- **Expressivity**: Not all functions can be represented as continuous transformations
- **Non-uniqueness**: The same input-output mapping can be achieved by many different ODEs
- **Approximate gradients**: The adjoint method introduces numerical error

### Continuous Normalizing Flows

CNFs combine normalizing flows with neural ODEs. Instead of stacking discrete invertible layers, we parameterize the **velocity field** $v_\theta(z(t), t)$ that pushes probability mass from a simple distribution to a complex one.

#### Combining Flows with Neural ODEs

Let $z(t)$ be a point evolving according to:

$$\frac{dz(t)}{dt} = v_\theta(z(t), t)$$
<!-- eli5-skip: notation restatement -->

Starting from $z(0) \sim p_0$ (a simple base distribution), after integration to $t = 1$, we get $z(1) \sim p_1$ (the target distribution). The transformation $z(0) \to z(1)$ is the flow.

Unlike discrete flows, CNFs don't require the velocity field to be invertible — as long as $v_\theta$ is Lipschitz continuous, the ODE defines a bijection between initial and final states. This is a much weaker constraint than strict invertibility.

#### Instantaneous Change of Variables

The key equation in CNFs extends the discrete change-of-variables to continuous time. The log-density evolves according to:

$$\frac{\partial \log p(z(t))}{\partial t} = -\text{Tr}\left(\frac{\partial v_\theta(z(t), t)}{\partial z(t)}\right)$$
<!-- eli5-skip: notation restatement -->

This is the **instantaneous change-of-variables formula** (also known as the continuity equation or Liouville's equation). It says: the log-density at a point changes according to the divergence of the velocity field at that point.

Integrating from $t = 0$ to $t = 1$:

$$\log p_1(z(1)) = \log p_0(z(0)) - \int_0^1 \text{Tr}\left(\frac{\partial v_\theta(z(t), t)}{\partial z(t)}\right) dt$$
<!-- eli5-skip: notation restatement -->

This gives us exact log-likelihoods for CNFs. The trace term is $O(D^2)$ for a naive computation, but can be approximated with Hutchinson's trace estimator (Hutchinson's trick): $\text{Tr}(A) \approx \mathbb{E}_{\epsilon \sim \mathcal{N}(0,I)}[\epsilon^\top A \epsilon]$, reducing it to $O(D)$ per evaluation.

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a crowd of people flowing through a city. At each moment, the velocity field **v_θ(z(t), t)** tells everyone which direction to walk. The **divergence Tr(∂v_θ/∂z)** measures whether the crowd is bunching up (converging, density increases) or spreading out (diverging, density decreases) at each point. The instantaneous change-of-variables formula **∂ log p(z(t))/∂t = −Tr(∂v_θ/∂z)** says: if the crowd spreads out, probability density drops; if they converge, it rises. Integrating this from start to finish gives the exact log-likelihood **log p₁(z(1)) = log p₀(z(0)) − ∫ Tr(∂v_θ/∂z) dt**. The Hutchinson trick avoids computing the full **D × D** matrix trace by sampling random directions **ε** and computing **εᵀ A ε** instead — turning an **O(D²)** operation into **O(D)**.

CNFs are the theoretical foundation of flow matching. Flow matching bypasses the need to integrate the ODE during training by directly regressing the velocity field — but the underlying model is still a CNF.

## Key Equations

**Change-of-variables (discrete flow)**:

$$p_X(x) = p_Z(f^{-1}(x)) \cdot \left|\det \frac{\partial f^{-1}(x)}{\partial x}\right|$$
<!-- eli5-skip: notation restatement -->

**Affine coupling layer (RealNVP)**:

$$y_a = x_a, \quad y_b = x_b \odot \exp(s(x_a)) + t(x_a)$$
<!-- eli5-skip: notation restatement -->

Jacobian determinant: $\prod_i \exp(s(x_a))_i = \exp\left(\sum_i s(x_a)_i\right)$

**Neural ODE forward pass**:

$$\frac{dh(t)}{dt} = f_\theta(h(t), t), \quad h(t_1) = h(t_0) + \int_{t_0}^{t_1} f_\theta(h(t), t) dt$$
<!-- eli5-skip: notation restatement -->

**Adjoint equation**:

$$\frac{da(t)}{dt} = -a(t)^\top \frac{\partial f_\theta(h(t), t)}{\partial h(t)}, \quad a(t) = \frac{\partial L}{\partial h(t)}$$
<!-- eli5-skip: notation restatement -->

**Instantaneous change-of-variables (CNF)**:

$$\frac{\partial \log p(z(t))}{\partial t} = -\text{Tr}\left(\frac{\partial v_\theta(z(t), t)}{\partial z(t)}\right)$$
<!-- eli5-skip: notation restatement -->

**Integrated log-likelihood (CNF)**:

$$\log p_1(z(1)) = \log p_0(z(0)) - \int_0^1 \text{Tr}\left(\frac{\partial v_\theta(z(t), t)}{\partial z(t)}\right) dt$$
<!-- eli5-skip: notation restatement -->

**Hutchinson's trace estimator**:

$$\text{Tr}(A) \approx \frac{1}{M} \sum_{i=1}^M \epsilon_i^\top A \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, I)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Here's the cheat sheet for everything above. The change-of-variables formula **p_X(x) = p_Z(f⁻¹(x)) · |det ∂f⁻¹/∂x|** lets you compute exact densities. Affine coupling layers **y_b = x_b ⊙ exp(s(x_a)) + t(x_a)** make the Jacobian triangular so the determinant is cheap. Neural ODEs **dh/dt = f_θ(h(t), t)** replace discrete layers with a continuous velocity field. The adjoint method **da/dt = −aᵀ · ∂f_θ/∂h** enables constant-memory backpropagation. And the CNF log-density update **∂ log p/∂t = −Tr(∂v_θ/∂z)** tracks how probability mass flows through the velocity field. Together, these equations give you exact likelihoods, memory-efficient training, and flexible generative models.

## Code Implementation

### RealNVP on 2-D Toy Data

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

torch.manual_seed(42)


class AffineCouplingLayer(nn.Module):
    """Affine coupling layer for RealNVP."""

    def __init__(self, input_dim, hidden_dim=64, mask_swap=False):
        super().__init__()
        self.input_dim = input_dim
        self.mask_swap = mask_swap

        # Half the dimensions are transformed based on the other half
        d = input_dim // 2
        self.scale_net = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d),
            nn.Tanh(),  # bounded output for stability
        )
        self.translate_net = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d),
        )

    def forward(self, x):
        d = self.input_dim // 2
        if self.mask_swap:
            x_a, x_b = x[:, d:], x[:, :d]
        else:
            x_a, x_b = x[:, :d], x[:, d:]

        s = self.scale_net(x_a)
        t = self.translate_net(x_a)
        y_b = x_b * torch.exp(s) + t

        if self.mask_swap:
            y = torch.cat([y_b, x_a], dim=1)
        else:
            y = torch.cat([x_a, y_b], dim=1)
        return y, s

    def inverse(self, y):
        d = self.input_dim // 2
        if self.mask_swap:
            y_a, y_b = y[:, d:], y[:, :d]
        else:
            y_a, y_b = y[:, :d], y[:, d:]

        s = self.scale_net(y_a)
        t = self.translate_net(y_a)
        x_b = (y_b - t) * torch.exp(-s)

        if self.mask_swap:
            x = torch.cat([x_b, y_a], dim=1)
        else:
            x = torch.cat([y_a, x_b], dim=1)
        return x


class RealNVP(nn.Module):
    """Stack of affine coupling layers with alternating masks."""

    def __init__(self, input_dim=2, n_layers=4, hidden_dim=64):
        super().__init__()
        self.layers = nn.ModuleList([
            AffineCouplingLayer(input_dim, hidden_dim, mask_swap=(i % 2 == 1))
            for i in range(n_layers)
        ])

    def forward(self, x):
        log_det_sum = 0.0
        for layer in self.layers:
            x, s = layer(x)
            log_det_sum += s.sum(dim=1)
        return x, log_det_sum

    def inverse(self, z):
        for layer in reversed(self.layers):
            z = layer.inverse(z)
        return z

    def log_prob(self, x):
        z, log_det = self.forward(x)
        # Base distribution: standard Gaussian
        log_prob_z = -0.5 * (z**2).sum(dim=1) - 0.5 * x.shape[1] * np.log(2 * np.pi)
        return log_prob_z + log_det


# Generate 2-D toy data
X, _ = make_moons(n_samples=4096, noise=0.05)
X = (X - X.mean(axis=0)) / X.std(axis=0)  # normalize
X = X.astype(np.float32)
dataset = torch.utils.data.TensorDataset(torch.from_numpy(X))

# Train
model = RealNVP(input_dim=2, n_layers=6, hidden_dim=128)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)

n_epochs = 200
for epoch in range(n_epochs):
    epoch_loss = 0.0
    for batch in dataloader:
        x = batch[0]
        loss = -model.log_prob(x).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss / len(dataloader):.4f}")

# Generate samples
with torch.no_grad():
    z = torch.randn(2048, 2)
    samples = model.inverse(z).numpy()

# Plot
plt.figure(figsize=(8, 4))
plt.subplot(121)
plt.scatter(X[:, 0], X[:, 1], alpha=0.5, s=2)
plt.title("Real Data (Two Moons)")
plt.subplot(122)
plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5, s=2)
plt.title("Flow Samples")
plt.tight_layout()
plt.savefig("realnvp_results.png", dpi=100)
```

### Neural ODE with Adjoint Method

```python
import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint

class ODEFunc(nn.Module):
    """Neural network defining the ODE dynamics."""

    def __init__(self, input_dim=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),  # +1 for time
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, t, x):
        # Concatenate time as additional feature
        t_expanded = t.expand(x.shape[0], 1)
        return self.net(torch.cat([x, t_expanded], dim=1))


class NeuralODE(nn.Module):
    """Continuous-depth model using adjoint method."""

    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x, t_span):
        return odeint_adjoint(self.func, x, t_span, method="dopri5")

# Usage:
# func = ODEFunc(input_dim=2)
# model = NeuralODE(func)
# t_span = torch.linspace(0, 1, 10)
# z1 = model(x, t_span)  # shape: [10, batch, 2]
```

## Interview Angle

- **"Explain normalizing flows and the key constraint."** — Flows transform a simple distribution into a complex one through invertible mappings. The key constraint: every layer must be invertible with a tractable Jacobian determinant. This limits architectural choices to coupling layers, autoregressive transforms, and invertible convolutions.

- **"Why are normalizing flows less popular than diffusion models now?"** — Flows give exact likelihoods but are architecturally constrained (invertibility, same input/output dimension). Diffusion models offer more architectural freedom (U-Net, DiT, any denoiser works) and scale better to high dimensions. Flows remain theoretically important as the foundation for flow matching.

- **"How does the adjoint method work for Neural ODEs?"** — Instead of storing all intermediate states, we define an adjoint $a(t) = \partial L / \partial h(t)$ and integrate it backwards. This gives $O(1)$ memory regardless of integration depth, at the cost of recomputing the forward trajectory during the backward pass.

- **"What is the instantaneous change-of-variables formula?"** — The continuous-time version of the change-of-variables: $\partial \log p(z(t)) / \partial t = -\text{Tr}(\partial v_\theta / \partial z)$. It says the log-density changes according to the divergence of the velocity field. Integrate this along a trajectory to get exact likelihoods for CNFs.

- **"What's the relationship between CNFs and flow matching?"** — Flow matching trains a CNF by directly regressing a target velocity field, bypassing the need to simulate the ODE during training. The instantaneous change-of-variables formula is the theoretical connection — flow matching models are CNFs trained with a different objective.

## Common Mistakes

- **Confusing forward and inverse directions**: Flows are named for the direction from simple to complex ($z \to x$). The inverse ($x \to z$) is used for density estimation. Make sure you know which direction your model implements.

- **Ignoring the Jacobian determinant**: The change-of-variables formula requires the determinant. If you implement a coupling layer but forget to compute $\log \det J$, your likelihoods are wrong.

- **Thinking Neural ODEs are always better than discrete networks**: Neural ODEs trade constant memory for higher compute (more NFEs during backward pass). For shallow networks, discrete layers are faster and simpler.

- **Assuming ODE solvers are exact**: Numerical solvers introduce discretization error. The "exact" in "exact likelihoods" assumes perfect integration — in practice, there's always some error.

- **Ignoring the trace computation cost**: In CNFs, the trace of the Jacobian is $O(D^2)$ naively. For high-dimensional data, you must use the Hutchinson trace estimator, which adds variance.

## Connections

- **[Flow Matching](../../genai/multimodal/flow-matching.md)**: CNFs are the theoretical foundation. Flow matching trains CNFs without ODE simulation during training.
- **[Diffusion Models](../../genai/multimodal/diffusion-models.md)**: Another approach to generative modeling — diffusion adds noise stochastically; flows transform deterministically.
- **[Autoencoders & VAEs](autoencoders-vaes.md)**: VAEs use a probabilistic latent space; flows give exact likelihoods.
- **[FFJORD](https://arxiv.org/abs/1810.01367)**: A CNF implementation using Hutchinson's trace estimator, scalable to high dimensions.

## Sources

- Dinh, L., Sohl-Dickstein, J., & Bengio, S. (2016). "Density Estimation Using Real NVP." arXiv:1605.08803.
- Kingma, D. P., & Dhariwal, P. (2018). "Glow: Generative Flow with Invertible 1x1 Convolutions." NeurIPS 2018.
- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). "Neural Ordinary Differential Equations." NeurIPS 2018.
- Grathwohl, W., Chen, R. T. Q., Bettencourt, J., & Duvenaud, D. (2018). "FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models." arXiv:1810.01367.
- Papamakarios, G., Nalisnick, E., Rezende, D. J., Mohamed, S., & Lakshminarayanan, B. (2019). "Normalizing Flows for Probabilistic Modeling and Inference." arXiv:1912.02762.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do normalizing flow architectures use affine coupling layers instead of fully connected layers?", "options": ["Coupling layers are easier to implement in PyTorch", "Coupling layers produce a triangular Jacobian whose determinant is trivial to compute", "Coupling layers have fewer parameters and train faster", "Coupling layers can model nonlinear transformations while fully connected layers cannot"], "correct": 1, "explanation": "Affine coupling layers split the input and transform one half conditioned on the other. The Jacobian is lower-triangular with the scale factors on the diagonal, making the determinant a simple product (or sum in log-space) of the scale terms. A general fully connected layer would require an O(D\u00b3) determinant computation."}, {"question": "What is the key advantage of the adjoint method for training Neural ODEs?", "options": ["It reduces the number of function evaluations needed during the forward pass", "It makes the ODE solver 10x faster during inference", "It enables O(1) memory usage regardless of the number of solver steps by avoiding storage of intermediate states", "It eliminates numerical errors from the ODE solver"], "correct": 2, "explanation": "Standard backpropagation through an ODE solver would require storing all intermediate states (like a ResNet with thousands of layers), which is prohibitive. The adjoint method integrates an adjoint ODE backwards in time, recomputing states as needed. This uses O(1) memory at the cost of one extra ODE solve."}, {"question": "In a Continuous Normalizing Flow, how does the log-density of a point evolve over time?", "options": ["It stays constant because the flow is volume-preserving", "It increases monotonically as the flow pushes probability mass outward", "It changes according to the negative divergence of the velocity field: \u2202 log p / \u2202t = -Tr(\u2202v / \u2202z)", "It decreases monotonically because the flow adds entropy"], "correct": 2, "explanation": "The instantaneous change-of-variables formula states that the log-density evolves as \u2202 log p(z(t)) / \u2202t = -Tr(\u2202v(z(t), t) / \u2202z(t)). This means the log-density changes according to how much the velocity field compresses or expands space at that point. Positive divergence means local expansion, so density decreases."}, {"question": "What distinguishes a MAF (Masked Autoregressive Flow) from an IAF (Inverse Autoregressive Flow)?", "options": ["MAF uses coupling layers while IAF uses autoregressive layers", "MAF is fast for density evaluation but slow for generation; IAF is fast for generation but slow for density evaluation", "MAF is only for discrete data while IAF is for continuous data", "MAF and IAF are mathematically identical; only the implementation differs"], "correct": 1, "explanation": "MAF makes the forward transformation autoregressive (each dimension depends on previous ones), so density evaluation is sequential but generation is one pass. IAF does the opposite: the inverse transformation is autoregressive, making generation sequential but density evaluation parallel. The choice depends on whether you need fast training (MAF) or fast sampling (IAF)."}, {"question": "What does the Hutchinson trace estimator do in the context of CNFs?", "options": ["It estimates the determinant of the Jacobian matrix directly", "It approximates the trace of the Jacobian using random projections, reducing computation from O(D\u00b2) to O(D)", "It computes the inverse of the flow transformation", "It estimates the KL divergence between two distributions"], "correct": 1, "explanation": "The trace Tr(\u2202v / \u2202z) is O(D\u00b2) to compute naively. Hutchinson\u2019s trick uses random vectors \u03b5 ~ N(0, I) to estimate the trace as E[\u03b5\u02e4A\u03b5], requiring only vector-Jacobian products which are O(D). This is essential for scaling CNFs to high-dimensional data like images."}]'></div>
