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

**Normalizing flows** are generative models that work by transforming simple random noise (like a bell-curve distribution) into complex data (like a realistic image) through a series of carefully designed, reversible steps. Because each step is reversible, you can run the process both ways: forward to generate new samples, backward to measure exactly how likely a real data point is. **Neural ODEs** take a different angle — instead of discrete steps, the transformation happens continuously, like water flowing rather than jumping in discrete hops. Combining these ideas gives models that can generate data and also precisely measure the probability of any given output, which is useful for detecting anomalies or comparing models.

## Intuition

Think of shaping clay. A normalizing flow starts with a simple lump (a Gaussian) and applies a series of gentle, invertible pushes and pulls until the lump looks like your data distribution. Because each push is invertible, you can always trace back — and compute exactly how likely any given shape is.

A Neural ODE is like taking a video of the clay-shaping process instead of discrete snapshots. Instead of "apply layer 1, then layer 2, then layer 3," you define a continuous velocity field that tells the clay how to move at every moment. An ODE solver figures out the intermediate steps.

Continuous Normalizing Flows are what happens when you turn the shaping process into a video: the clay moves according to a neural-parameterized velocity field, and you can compute the exact probability at any point by tracking how the volume changes along the trajectory.

## Deep Dive

### Normalizing Flows

#### Core Idea

A normalizing flow transforms a simple base distribution $p_Z(z)$ (usually $\mathcal{N}(0, I)$) into a complex target distribution $p_X(x)$ through a sequence of invertible, differentiable transformations $f = f_1 \circ f_2 \circ \cdots \circ f_K$:

$$x = f(z), \quad z \sim p_Z(z)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **z** is a sample from the simple base distribution **p_Z(z)** (a Gaussian). **f** is the composed sequence of invertible transformations **f₁ ∘ f₂ ∘ … ∘ f_K**. Running **z** through **f** produces **x** in the complex target space. Because every **f_k** is invertible, you can always reverse the process: given **x**, recover **z = f⁻¹(x)** and look up its probability in the known Gaussian.

Since each $f_k$ is invertible, we can compute the density of $x$ using the change-of-variables formula:

$$p_X(x) = p_Z(f^{-1}(x)) \cdot \left|\det \frac{\partial f^{-1}(x)}{\partial x}\right|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **p_X(x)** is what we want — the density of the data point **x**. **f⁻¹(x)** maps back to the Gaussian space, and **p_Z(f⁻¹(x))** looks up how likely that point was in the base distribution. The Jacobian factor **|det ∂f⁻¹/∂x|** corrects for how much the transformation stretched or compressed space at **x**: if the map expanded volume by factor 3, density must shrink by 3 so probability sums to 1.

Or equivalently, working forwards:

$$p_X(x) = p_Z(z) \cdot \left|\det \frac{\partial f(z)}{\partial z}\right|^{-1}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The same density formula, written forward instead of backward. **p_Z(z)** is the base density at the starting point **z**. **|det ∂f/∂z|** is the forward Jacobian — how much **f** stretches space leaving **z**. Dividing by it (the exponent **−1**) gives the density at **x = f(z)**: a big forward stretch means fewer points land near **x**, so its density is lower.

The "normalizing" part: we normalize a simple distribution into a complex one. The "flow" part: the transformations form a flow of probability mass.

???+ eli5 "🧸 Explain Like I'm 5"
    A normalizing flow reshapes a simple blob into a complex one, trackable in reverse. Imagine a lump of dough shaped like a simple ball — that's your base Gaussian **p_Z(z)**. Each fold and stretch is an invertible function **f** that reshapes it into something complex, like a pretzel — **p_X(x)**. Because every move is reversible, you can always trace back from the pretzel to the ball. The catch is tracking how much each fold warps space: **|det ∂f⁻¹/∂x|** is exactly that volume-change factor, so probability stays conserved. The formula **p_X(x) = p_Z(f⁻¹(x)) · |det ∂f⁻¹/∂x|** says: find the original ball position **f⁻¹(x)**, look up its density, then adjust for how the fold warped space.
#### Change-of-Variables Formula

For a single invertible transformation $f$ that maps $D$-dimensional vectors to $D$-dimensional vectors:

$$p_X(x) = p_Z(f^{-1}(x)) \cdot \left|\det J_{f^{-1}}(x)\right|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Jacobian matrix and determinant. f⁻¹: ℝ⁵¹² → ℝ⁵¹² (inverse flow). J_{f⁻¹}(x) = 512×512 matrix. Entry J_ij = ∂(f⁻¹)_i/∂x_j (how output dimension i changes when input dimension j changes). Example: J_{23,45} = 0.03 means output dim 23 increases by 0.03 when input dim 45 increases by 1. Determinant: single number summarizing how volume changes. |det J| = 2.5 → volumes multiply by 2.5 after f⁻¹. Challenge: computing det for 512×512 matrix = O(512³) ≈ 134M ops (expensive!). Solution: design f so J is triangular → det = product of diagonal → O(512) ops.

where $J_{f^{-1}}$ is the Jacobian of the inverse transformation.

The determinant term accounts for how the transformation warps volume. If $f$ stretches space in some directions, the density must shrink to conserve probability mass.

???+ eli5 "🧸 Explain Like I'm 5"
    The Jacobian determinant is the local area-change of a transformation. Think of a rubber sheet with dots drawn on it. When you stretch the sheet, the dots spread apart — the area each covers grows. The Jacobian determinant **|det J|** measures exactly how much the stretching changes area at each point. If the determinant is 2, the area doubled, so density there halves (probability is conserved — it just spreads out). The annoying part is that computing this determinant normally takes **O(D³)** time, far too slow for big inputs, which is why flows design transformations so the Jacobian is triangular or diagonal, making the determinant a simple product of diagonal entries.
The challenge: computing $\det J$ is $O(D^3)$ for a general $D \times D$ Jacobian. Flow architectures are designed so that $J$ has a tractable determinant (triangular, diagonal, or low-rank structure).

#### Architectures

**RealNVP (Real-valued Non-Volume Preserving):**

Uses **affine coupling layers**. Split the input into two halves: $x = [x_a, x_b]$.

$$y_a = x_a$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Identity on first half. Input x ∈ ℝ⁵¹² split: x_a = x₁...x₂₅₆, x_b = x₂₅₇...x₅₁₂. Coupling layer: y_a = x_a (pass through unchanged). Why? x_a will parameterize how x_b transforms. If both halves changed, creating circular dependency (x_a depends on x_b depends on x_a...). Clean separation: x_a → untouched → used by networks s(x_a) and t(x_a) → transform x_b. Next layer: swap roles (mask flips, x_b passes through, x_a transforms).

$$y_b = x_b \odot \exp(s(x_a)) + t(x_a)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The second half **x_b** gets a per-element scale-and-shift. **s(x_a)** is the scale network (takes **x_a**, outputs a vector the same size as **x_b**); **exp(s(x_a))** turns those log-scales into positive multipliers. **t(x_a)** is the translate network. The element-wise product **⊙** applies the scale, then adds the shift. Inversion is trivial: **x_b = (y_b − t(x_a)) ⊙ exp(−s(x_a))** — just subtract and divide.

where $s$ (scale) and $t$ (translate) are arbitrary neural networks. The Jacobian of this transformation is lower-triangular:

$$J = \begin{bmatrix} I & 0 \\ \frac{\partial y_b}{\partial x_a} & \text{diag}(\exp(s(x_a))) \end{bmatrix}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The Jacobian **J** is a 2×2 block matrix of partial derivatives. The top-left block **I** reflects that **y_a = x_a** — every a-output depends only on its own a-input, contributing an identity. The top-right **0** means the a-outputs don't depend on **x_b** at all. The bottom-right **diag(exp(s(x_a)))** captures that each **y_{b,i}** scales linearly with **x_{b,i}** by factor **exp(s(x_a)_i)**. Because the top-right block is zero, the matrix is lower-triangular, and its determinant is just the product of diagonal entries — **∏ exp(s(x_a)_i)** — no expensive D³ computation needed.

The determinant is $\prod_i \exp(s(x_a))_i = \exp(\sum_i s(x_a)_i)$ — trivially computable.

???+ eli5 "🧸 Explain Like I'm 5"
    Affine coupling transforms one half of the data using the other half. Picture a recipe with two bowls of ingredients. Bowl A (**x_a**) stays untouched — you just look at it. Bowl B (**x_b**) gets modified based on what's in bowl A: you scale each ingredient by **exp(s(x_a))** and shift it by **t(x_a)**, where **s** and **t** are neural networks that learn the right transformation. The trick is that the Jacobian of this step is lower-triangular, so its determinant is just the product of the scale factors **exp(s(x_a))_i** — trivial to compute. You can also run it backwards: given **y_b**, subtract the shift and divide by the scale to recover **x_b**. Stack several such layers with alternating masks (swapping which bowl is transformed), and the flow grows expressive while keeping both forward and inverse passes cheap.
**Glow:**

Extends RealNVP with:
- **1x1 invertible convolutions** for channel mixing (instead of fixed channel permutations)
- **Act normalization** (learnable per-channel scale and bias, initialized to data statistics)
- **Multi-scale architecture** that splits off half the dimensions at each level

Glow was the first flow that produced visually convincing images (faces, bedrooms) at 256x256 resolution.

**MAF (Masked Autoregressive Flow):**

Uses autoregressive transformations where each dimension depends on previous ones:

$$y_i = (x_i - \mu_i(x_{1:i-1})) \cdot \exp(-\alpha_i(x_{1:i-1}))$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **yᵢ** is the normalized (standardized) version of dimension **xᵢ**. **μᵢ(x_{1:i-1})** is the conditional mean predicted by the network from all previous dimensions — the expected value of **xᵢ** given what came before. **αᵢ(x_{1:i-1})** is the conditional log-scale (log standard deviation). Subtracting the mean and multiplying by **exp(−αᵢ)** (inverse scale) converts **xᵢ** into its standardized residual — "how many standard deviations above expectation was this dimension?" The Jacobian diagonal entry for dimension **i** is **exp(−αᵢ)**, so the log-det is just **−Σ αᵢ**.

The Jacobian is triangular (each $y_i$ depends only on $x_1, \ldots, x_i$), so the determinant is the product of diagonal entries.

???+ eli5 "🧸 Explain Like I'm 5"
    Autoregressive flows generate one variable at a time, conditioned on the past. Writing a story word by word is a good model: each new word **yᵢ** is chosen from all the words written so far (**x₁ … xᵢ₋₁**) plus your own current thought **xᵢ**. The function **μᵢ(x₁:ᵢ₋₁)** predicts what word you'd expect, and **αᵢ(x₁:ᵢ₋₁)** gauges how uncertain that prediction is. The formula **yᵢ = (xᵢ − μᵢ) · exp(−αᵢ)** subtracts the prediction and scales by uncertainty — asking 'how surprising is this word, really?' Because each output depends only on earlier inputs, the Jacobian is triangular and its determinant is just the product of the diagonal **exp(−αᵢ)** terms. The catch: generating new samples means going word by word, which is slow.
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

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Continuous-depth network via ODE. Input x ∈ ℝ⁵¹², set h(0) = x. Network f_θ: ℝ⁵¹² × ℝ → ℝ⁵¹² (takes state + time, outputs velocity). At t=0: h(0)=[1.2, -0.5, ...], f_θ(h(0), 0)=[0.3, 0.1, ...] (velocity). At t=0.1: h(0.1) ≈ h(0) + 0.1 × f_θ(h(0),0) = [1.23, -0.49, ...]. Continue integrating to t=1. Output h(1) replaces traditional "final layer output". Depth is continuous (can evaluate at any t ∈ [0,1]), not discrete layers. Adaptive: ODE solver takes more steps in regions where f_θ changes rapidly.

where $f_\theta$ is a neural network parameterizing the derivative. Instead of stacking discrete layers, we integrate the ODE from $t_0$ to $t_1$:

$$h(t_1) = h(t_0) + \int_{t_0}^{t_1} f_\theta(h(t), t) \, dt$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The integral **∫_{t₀}^{t₁} f_θ(h(t), t) dt** accumulates all the tiny velocity nudges along the trajectory from time **t₀** to **t₁**, giving the final hidden state **h(t₁)**. This is the "output" of the neural ODE — whatever the state is after the ODE solver finishes. The hidden state at any intermediate time **t** is not stored explicitly; it must be recomputed by re-running the solver (or recovered via the adjoint method for backpropagation).

The forward pass is an ODE solve using any black-box solver (Euler, Runge-Kutta, Dormand-Prince).

???+ eli5 "🧸 Explain Like I'm 5"
    A neural ODE is a network that defines a continuous velocity field. Instead of discrete layers, picture a ball rolling down a hill whose slope at every point is set by a neural network **f_θ(h(t), t)**. The ball starts at **h(t₀) = x** and rolls along that field. After time **t₁ − t₀** you read off where it ended — that's **h(t₁)**. The integral **∫ f_θ(h(t), t) dt** sums all those tiny pushes along the way. An ODE solver like Euler's method approximates it with small steps: **h(t + Δt) = h(t) + Δt · f_θ(h(t), t)** — follow the slope briefly, then recheck, with adaptive solvers taking smaller steps where the slope changes fast.
#### Solving with ODE Solvers

An ODE solver approximates the integral by taking discrete steps. For example, Euler's method:

$$h(t + \Delta t) = h(t) + \Delta t \cdot f_\theta(h(t), t)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Euler's method discretizes the continuous ODE into tiny steps. **Δt** is the step size — how far you walk before rechecking direction. **f_θ(h(t), t)** is the velocity at the current state and time. The update **h(t + Δt) = h(t) + Δt · f_θ** moves the state one step in the current direction. Smaller **Δt** gives more accurate results but requires more steps (more network evaluations). Adaptive solvers choose **Δt** automatically, shrinking it where the velocity field curves sharply and growing it in smooth regions.

Adaptive solvers (like DOPRI5) adjust step size to maintain accuracy, giving a controllable trade-off between speed and precision.

???+ eli5 "🧸 Explain Like I'm 5"
    Adaptive solvers walk the slope, rechecking direction as it changes. Picture hiking a trail whose direction changes at every step. Euler's method takes one step in the current direction, then stops to check which way to go next; where the trail curves sharply you need smaller steps — that's what adaptive solvers do automatically. The step size **Δt** controls how far you go before rechecking: bigger steps are faster but less accurate, smaller steps precise but costly. The nice part is you don't implement the solver yourself — you just call **odeint(f_θ, h0, t_span)** and a library handles the stepping, while the network **f_θ** only needs to say which way to go at each point.
#### Adjoint Method: Memory-Efficient Backpropagation

The problem with naively differentiating through an ODE solver: you'd have to store all intermediate states (like a $T$-layer ResNet with adaptive $T$). For long integrations, this is prohibitive.

The adjoint method solves this. Define the **adjoint** $a(t) = \partial L / \partial h(t)$. Using the chain rule:

$$\frac{da(t)}{dt} = -a(t)^\top \frac{\partial f_\theta(h(t), t)}{\partial h(t)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **a(t) = ∂L/∂h(t)** is the adjoint — how sensitive the loss is to the hidden state at time **t**. Its rate of change **da(t)/dt** depends on **a(t)** itself and the Jacobian **∂f_θ/∂h(t)** (how sensitive the velocity is to the state). The negative sign means sensitivity flows backward: high sensitivity at time **t₁** (end) propagates to earlier times. This ODE is integrated backward in time — from **t₁** to **t₀** — while simultaneously recomputing **h(t)** by running the forward ODE in reverse.

The gradients for $\theta$ are:

$$\frac{dL}{d\theta} = -\int_{t_1}^{t_0} a(t)^\top \frac{\partial f_\theta(h(t), t)}{\partial \theta} dt$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The gradient **dL/dθ** accumulates the adjoint's influence on **θ** throughout the entire trajectory. At each time **t**, **∂f_θ/∂θ** tells you how sensitive the velocity is to the parameters — think of it as "if I tweak **θ** right now, how does the velocity change?" Multiplying by the adjoint **a(t)** weights that sensitivity by how much it would affect the final loss. Integrating backward from **t₁** to **t₀** sums all these contributions. The negative sign comes from integrating backward (swapping the limits). No intermediate states need to be stored — they're recomputed on the fly.

The key insight: we integrate the adjoint ODE **backwards** in time, recomputing $h(t)$ as we go (the solver can invert its own trajectory). This requires:
- Only $O(1)$ memory (no stored intermediates)
- One additional call to the ODE solver (backward pass)

???+ eli5 "🧸 Explain Like I'm 5"
    The adjoint method retraces the path backwards to get gradients at constant memory. It's like retracing your footprints — but backwards. Instead of storing every position (which would eat huge memory on a long hike), you walk the trail again in reverse, recomputing where you were and how sensitive the final result was there. That sensitivity is the **adjoint a(t) = ∂L/∂h(t)**. The formula **da(t)/dt = −a(t)ᵀ · ∂f_θ/∂h** tells you how that sensitivity shifts as you walk backwards. When you reach the start, you know how to nudge every parameter **θ**: **dL/dθ = −∫ a(t)ᵀ · ∂f_θ/∂θ dt**. The price is one extra backward solve, but memory stays constant no matter how long the trail was.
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

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **z(t)** is a particle of probability mass at time **t**. **dz(t)/dt** is its velocity — how fast and in which direction it moves. **v_θ(z(t), t)** is the velocity field: a neural network with parameters **θ** that looks at where the particle is right now (**z(t)**) and what time it is (**t**), and outputs a velocity vector. All particles start at **t = 0** sampled from the simple base distribution **p₀** (a Gaussian) and flow along this velocity field until **t = 1**, where they form the target distribution **p₁**.

Starting from $z(0) \sim p_0$ (a simple base distribution), after integration to $t = 1$, we get $z(1) \sim p_1$ (the target distribution). The transformation $z(0) \to z(1)$ is the flow.

Unlike discrete flows, CNFs don't require the velocity field to be invertible — as long as $v_\theta$ is Lipschitz continuous, the ODE defines a bijection between initial and final states. This is a much weaker constraint than strict invertibility.

#### Instantaneous Change of Variables

The key equation in CNFs extends the discrete change-of-variables to continuous time. The log-density evolves according to:

$$\frac{\partial \log p(z(t))}{\partial t} = -\text{Tr}\left(\frac{\partial v_\theta(z(t), t)}{\partial z(t)}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **log p(z(t))** is the log-density of the probability mass at position **z(t)** at time **t**. Its time derivative tells you how fast the density is changing at that particle's location. **∂v_θ/∂z(t)** is the Jacobian of the velocity field — a D×D matrix of how the velocity changes as you move through space. **Tr(·)** takes just the diagonal sum — the divergence of the velocity field. Positive divergence means the field is spreading particles out (density falls); negative means converging (density rises). The negative sign flips it: converging field → rising log-density.

This is the **instantaneous change-of-variables formula** (also known as the continuity equation or Liouville's equation). It says: the log-density at a point changes according to the divergence of the velocity field at that point.

Integrating from $t = 0$ to $t = 1$:

$$\log p_1(z(1)) = \log p_0(z(0)) - \int_0^1 \text{Tr}\left(\frac{\partial v_\theta(z(t), t)}{\partial z(t)}\right) dt$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    This is the integrated version of the instantaneous formula. **log p₀(z(0))** is the log-density at the starting position — easy to evaluate since **p₀** is a Gaussian. **log p₁(z(1))** is the log-density at the endpoint — what we want. The integral **∫₀¹ Tr(∂v_θ/∂z) dt** accumulates all the divergence along the particle's path. Subtract it from the starting log-density to get the final one. The key property: this is **exact** — no ELBO approximation — which is what makes flows valuable for density estimation. The cost is computing the trace integral, which is O(D²) naively but O(D) with Hutchinson's estimator.

This gives us exact log-likelihoods for CNFs. The trace term is $O(D^2)$ for a naive computation, but can be approximated with Hutchinson's trace estimator (Hutchinson's trick): $\text{Tr}(A) \approx \mathbb{E}_{\epsilon \sim \mathcal{N}(0,I)}[\epsilon^\top A \epsilon]$, reducing it to $O(D)$ per evaluation.

???+ eli5 "🧸 Explain Like I'm 5"
    City crowd analogy. 1000 people start in a plaza (Gaussian). Velocity field v_θ tells each person which way to walk. Some paths converge (3 narrow streets merge into 1) → crowding → density ⇑ → Tr<0. Some paths diverge (1 street splits into 4) → spreading → density ⇓ → Tr>0. After 1 hour: people distributed across city (complex target). Pick one person's final position z(1). Ask: how dense is the crowd here? Answer: start with plaza density log p₀(z(0)), subtract accumulated divergence ∫Tr dt. Hutchinson: computing full 512×512 Jacobian = 262K values. Sample random vector ε, compute εᵀ J ε = 1 number ≈ Tr(J). Repeat 3 times, average. Cost: 512×3 = 1,536 values, not 262K.
CNFs are the theoretical foundation of flow matching. Flow matching bypasses the need to integrate the ODE during training by directly regressing the velocity field — but the underlying model is still a CNF.

## Key Equations

**Change-of-variables (discrete flow)**:

$$p_X(x) = p_Z(f^{-1}(x)) \cdot \left|\det \frac{\partial f^{-1}(x)}{\partial x}\right|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **p_X(x)** is the density at data point **x**. Invert the flow to get **f⁻¹(x)** (back in Gaussian space), evaluate the simple Gaussian density **p_Z(f⁻¹(x))**, then multiply by the Jacobian factor **|det ∂f⁻¹/∂x|** to correct for how the flow warped volume. Triangular-Jacobian architectures make this determinant a cheap product rather than an O(D³) computation.

**Affine coupling layer (RealNVP)**:

$$y_a = x_a, \quad y_b = x_b \odot \exp(s(x_a)) + t(x_a)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **x_a** passes through untouched so the networks **s** and **t** can use it freely. **x_b** is scaled element-wise by **exp(s(x_a))** (always positive) and shifted by **t(x_a)**. Both **s** and **t** can be any neural network — they never need to be inverted themselves. Inversion: **x_b = (y_b − t(x_a)) ⊙ exp(−s(x_a))**. Log-det = **Σᵢ s(x_a)ᵢ**, a simple sum.

Jacobian determinant: $\prod_i \exp(s(x_a))_i = \exp\left(\sum_i s(x_a)_i\right)$

**Neural ODE forward pass**:

$$\frac{dh(t)}{dt} = f_\theta(h(t), t), \quad h(t_1) = h(t_0) + \int_{t_0}^{t_1} f_\theta(h(t), t) dt$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **h(t)** is the hidden state at continuous depth **t**. **f_θ(h(t), t)** is the velocity network — it takes the current state and time, and outputs how fast to move. Integrating from **t₀** to **t₁** accumulates all velocities into the final state **h(t₁)**. An ODE solver approximates this integral adaptively, taking smaller steps where the velocity field changes rapidly.

**Adjoint equation**:

$$\frac{da(t)}{dt} = -a(t)^\top \frac{\partial f_\theta(h(t), t)}{\partial h(t)}, \quad a(t) = \frac{\partial L}{\partial h(t)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **a(t) = ∂L/∂h(t)** is the adjoint — loss sensitivity to the hidden state at time **t**. Its ODE says: sensitivity flows backward through the Jacobian **∂f_θ/∂h(t)** of the velocity network. Integrating this backward from **t₁** to **t₀** gives sensitivities at all times, which are used to compute **dL/dθ** — all at O(1) memory because intermediate states are recomputed, not stored.

**Instantaneous change-of-variables (CNF)**:

$$\frac{\partial \log p(z(t))}{\partial t} = -\text{Tr}\left(\frac{\partial v_\theta(z(t), t)}{\partial z(t)}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Instantaneous density change. Particle at z(t)=[1,2], density p=0.08. Velocity v_θ([1,2],t)=[0.5,-0.3]. Jacobian J=∂v/∂z=[[0.2, 0.1], [-0.05, -0.15]]. Divergence: Tr(J)=0.2+(-0.15)=0.05 (spreading). Rate: ∂log p/∂t = -0.05 → density decreasing at 5%/time. After Δt=0.01: log p drops by 0.0005. Converging field (Tr<0) → ∂log p/∂t positive → density rising. This is Liouville/continuity equation — probability conservation.

**Integrated log-likelihood (CNF)**:

$$\log p_1(z(1)) = \log p_0(z(0)) - \int_0^1 \text{Tr}\left(\frac{\partial v_\theta(z(t), t)}{\partial z(t)}\right) dt$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Start with the known Gaussian log-density **log p₀(z(0))** at the source point. Subtract the accumulated divergence along the particle's trajectory (the integral from 0 to 1). The result is **log p₁(z(1))** — the exact log-density at the endpoint. This is exact (no approximation), which is the key advantage of flows over VAEs (ELBO) and GANs (no likelihood at all). The cost is evaluating the trace integral, handled with Hutchinson's trick below.

**Hutchinson's trace estimator**:

$$\text{Tr}(A) \approx \frac{1}{M} \sum_{i=1}^M \epsilon_i^\top A \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, I)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Here's the cheat sheet tying the whole family together. The change-of-variables formula **p_X(x) = p_Z(f⁻¹(x)) · |det ∂f⁻¹/∂x|** gives exact densities. Affine coupling layers **y_b = x_b ⊙ exp(s(x_a)) + t(x_a)** make the Jacobian triangular so the determinant is cheap. Neural ODEs **dh/dt = f_θ(h(t), t)** swap discrete layers for a continuous velocity field. The adjoint **da/dt = −aᵀ · ∂f_θ/∂h** enables constant-memory backprop. And the CNF density update **∂ log p/∂t = −Tr(∂v_θ/∂z)** tracks how probability mass flows through the field. Together they deliver exact likelihoods, memory-efficient training, and flexible generative models.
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

<div class="flashcard-deck" data-deck-id="normalizing-flows-neural-odes" data-cards='[
  {"front": "What is a normalizing flow?", "back": "A sequence of invertible transformations that maps a simple distribution (Gaussian) into a complex one, providing exact likelihoods via the change-of-variables formula. Each transformation must be invertible with a tractable Jacobian determinant."},
  {"front": "Why do flow architectures use affine coupling layers?", "back": "Affine coupling layers split the input and transform one half conditioned on the other. The Jacobian is triangular, making the determinant a simple product of scale factors (O(D)) instead of requiring O(D^3) computation."},
  {"front": "How does the adjoint method enable memory-efficient Neural ODE training?", "back": "Instead of storing all intermediate states, the adjoint method integrates an ODE backwards in time to compute gradients, requiring O(1) memory regardless of integration depth at the cost of one extra ODE solve."},
  {"front": "What is the instantaneous change-of-variables formula?", "back": "The continuous-time version: d log p(z(t))/dt = -Tr(d v_theta / d z). The log-density changes according to the divergence of the velocity field. Integrating along a trajectory gives exact log-likelihoods for CNFs."},
  {"front": "What is Hutchinson\u2019s trace estimator and why is it needed?", "back": "Tr(A) approx E[epsilon^T A epsilon] where epsilon ~ N(0,I). It reduces trace computation cost from O(D^2) to O(D) per evaluation, essential for scaling CNFs to high-dimensional data."},
  {"front": "What is the key tradeoff between normalizing flows and diffusion models?", "back": "Flows provide exact likelihoods with architecturally constrained invertible layers. Diffusion models offer more architectural freedom (any denoiser works) and scale better to high dimensions, but don\u2019t give exact likelihoods."}
]'></div>

