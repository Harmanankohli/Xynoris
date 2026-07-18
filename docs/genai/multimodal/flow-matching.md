---
title: "Flow Matching & Rectified Flow"
tags:
  - genai
  - multimodal
  - flow-matching
  - rectified-flow
  - diffusion
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Flow Matching & Rectified Flow

Research frontier: the generative paradigm that replaced DDPM-style diffusion — deterministic velocity fields, straight-path sampling, and optimal transport.

## TL;DR

Flow matching trains a model to follow a deterministic velocity field that transports noise to data along straight or nearly-straight paths. Unlike diffusion (which adds and removes noise stochastically), flow matching defines a continuous, invertible transformation from a simple distribution to the data distribution. Rectified flow makes the paths straight via an optimal transport regularizer, enabling high-quality generation in as few as 1-4 steps. This is the technology behind Stable Diffusion 3, Flux, and Sora. It's faster to train, faster to sample, and scales better than diffusion.

## Intuition

Diffusion is like slowly erasing a drawing and then learning to un-erase it step by step. The path from noise to data is curved and stochastic — you take 1000 small, noisy steps.

Flow matching is different. Imagine knowing exactly where every particle of noise should move to become data. You define a velocity field that says "if you're at position $x$ at time $t$, move in direction $v(x, t)$." The path from noise to data is a smooth, deterministic curve. With rectified flow, that curve is a straight line — making the journey from noise to data as short as possible.

The practical payoff: diffusion needs 50-1000 steps for good quality; flow matching with rectified paths needs 1-4 steps. That's the difference between waiting 10 seconds for an image and getting it instantly.

## Deep Dive

### From Diffusion to Flow Matching

The conceptual bridge: both diffusion and flow matching learn a **probability path** $p_t(x)$ that interpolates between a simple noise distribution $p_0$ and the data distribution $p_1$.

**Diffusion** defines $p_t(x)$ via a stochastic differential equation (SDE):

$$dx = f(x, t) dt + g(t) dw$$


The forward process adds noise; the reverse process removes it. The model learns the score function $\nabla_x \log p_t(x)$.

**Flow matching** defines $p_t(x)$ via an ordinary differential equation (ODE):

$$\frac{dx}{dt} = v_t(x)$$


The model learns the velocity field $v_t(x)$ that generates the probability path. There's no stochasticity — the transformation is deterministic.

???+ eli5 "🧸 Explain Like I'm 5"
    Flow matching trains a model to learn a wind map: at every point in "image space," the model knows which direction to push a noisy sample toward a clean image. At generation time, start from pure random noise and follow the arrows — each step moves the sample a little closer to a real image. Diffusion models also start from noise but take hundreds of small random steps, each adding and removing noise in a complex dance. Flow matching's arrows point in straighter, more predictable directions, so you can take fewer but larger steps and still arrive at a sharp image. That's the core efficiency gain.

The connection: both can be expressed as **probability flow ODEs**. The score function from diffusion can be converted to a velocity field: $v_t(x) = f(x, t) - \frac{1}{2} g(t)^2 \nabla_x \log p_t(x)$. But flow matching skips the SDE entirely and directly learns the velocity field.

#### Training Objective

In diffusion, the loss is:

$$\mathcal{L}_{\text{diff}} = \mathbb{E}_{t, x_0, \epsilon} \left[ \| \epsilon - \epsilon_\theta(x_t, t) \|^2 \right]$$


In flow matching, the loss is:

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, x_0, x_1} \left[ \| v_\theta(x_t, t) - (x_1 - x_0) \|^2 \right]$$


where $x_t = (1 - t) x_0 + t x_1$ is a linear interpolation between noise $x_0$ and data $x_1$, and the target velocity is simply $x_1 - x_0$ — the direction from noise to data.

The elegance: the target velocity is known in closed form for the linear interpolation path. No ODE simulation needed during training.

???+ eli5 "🧸 Explain Like I'm 5"
    During training, pick a random noise point and a real image, then interpolate between them at a random time fraction. The model's job: given this in-between point, predict which direction leads toward the real image. The true answer is always the straight-line direction from noise to image — a simple, exact target. No ODE simulation needed during training; just measure how far the model's direction guess is from the straight-line truth and minimize that gap. Contrast with diffusion, which has a complex, noise-dependent training target that requires careful tuning of a noise schedule.

### Rectified Flow

Rectified flow is the variant of flow matching that explicitly **straightens the paths**.

#### Straight-Line Paths

In standard flow matching, the velocity field learns to follow the linear interpolation paths: $x_t = (1 - t) x_0 + t x_1$. These paths are straight by construction — but the model's prediction $v_\theta(x_t, t)$ is not necessarily straight across different $x_0$ pairs.

The velocity field at a given point $x_t$ must average over all possible noise-data pairs that pass through $x_t$. Different pairs may pull in different directions, creating curved trajectories.

Rectified flow addresses this by **reflow**: sample a pair $(x_0, x_1)$, simulate the learned ODE to get $\hat{x}_1$, then train a new model on pairs $(x_0, \hat{x}_1)$. This "recycles" the learned transport to make it straighter.

#### Velocity Prediction

The model predicts the instantaneous velocity $v_\theta(x_t, t)$ at each point along the path. Given a linear interpolation:

$$x_t = (1 - t) x_0 + t x_1$$

???+ eli5 "🧸 Explain Like I'm 5"
    At time t=0 you start at the noise sample x₀; at t=1 you arrive at the real image x₁.
    The formula says: at any time in between, your position xₜ is a weighted average — (1-t)
    of the way you came from noise and t of the way you're pulled toward the image. At t=0.5
    you're exactly halfway between noise and data. Because this is a straight line in pixel
    space, the direction you need to move never changes — it's always (x₁ - x₀), a constant
    vector. That's why rectified flow is called "rectified" — the path is straight, not curved.

The ground-truth velocity is:

$$\frac{dx_t}{dt} = x_1 - x_0 \quad \text{(constant along the straight line)}$$


The model is trained with:

$$\mathcal{L} = \mathbb{E}_{t \sim \mathcal{U}[0,1], x_0 \sim p_0, x_1 \sim p_1} \left[ \| v_\theta(x_t, t) - (x_1 - x_0) \|^2 \right]$$


At inference, we start from $x_0 \sim \mathcal{N}(0, I)$ and integrate:

$$x_1 = x_0 + \int_0^1 v_\theta(x_t, t) dt$$


With rectified (straight) paths, this integral can be approximated with just 1-4 Euler steps.

???+ eli5 "🧸 Explain Like I'm 5"
    Rectified flow takes the flow-matching idea further by actively straightening the paths. After training, run real noise-to-image trajectories through the model, then retrain to make those empirical trajectories straighter (less curved). The loss measures how far the model's direction prediction deviates from the actual straight-line path. Repeat this "reflow" process once or twice. The result: paths so straight that a single large Euler step — "start from noise, take one big stride in the learned direction" — lands very close to a real image. That's why Stable Diffusion 3 and Flux can generate images in 1–4 steps instead of 50.

#### Why Straight Paths Enable Fewer Steps

Each Euler step has error proportional to the path curvature. For diffusion, the path is curved (especially near $t=0$ and $t=1$), so you need many small steps. For rectified flow, the path is nearly straight, so even a single Euler step ($x_1 \approx x_0 + v_\theta(x_0, 0)$) gives reasonable results.

Formally, the truncation error of Euler's method for an ODE is $O(\Delta t \cdot \max \| \ddot{x}_t \|)$. When paths are straight, $\ddot{x}_t \approx 0$ and the error vanishes.

### Optimal Transport Perspective

Rectified flow has a deep connection to **optimal transport** (OT). The optimal transport problem seeks the most efficient way to move probability mass from one distribution to another — minimizing the expected squared distance $\mathbb{E}[\| x_1 - x_0 \|^2]$.

The linear interpolation $x_t = (1 - t) x_0 + t x_1$ with velocity $x_1 - x_0$ is the **optimal transport map** between two Gaussians. For arbitrary data distributions, the OT map is nonlinear and impractical to compute.

Rectified flow approximates the OT map through the reflow procedure:
1. Train a flow matching model (which learns some coupling between noise and data)
2. Sample pairs $(x_0, \hat{x}_1)$ from this model
3. Train a new model on these pairs — this "rectifies" the paths, making them straighter
4. Repeat

Each reflow step **reduces the expected transport cost** $\mathbb{E}[\| x_1 - x_0 \|^2]$, converging toward the true OT map. In practice, 1-2 reflows suffice to get nearly straight paths.

### Architecture

#### DiT (Diffusion Transformer)

Diffusion Transformer (DiT) replaces the U-Net backbone with a Vision Transformer (ViT):

- Input: Noisy latent patches (from VAE)
- Positional encoding: Sinusoidal timestep embedding + patch position embeddings
- Blocks: Transformer blocks with **adaptive layer norm (adaLN-Zero)**
  - Scale and shift parameters are predicted from the timestep $t$ and class label $c$
  - One residual block: `adaLN(x) → Multi-Head Self-Attention → adaLN(x) → MLP`
- Output: Predicted noise/velocity

DiT scales more predictably with compute than U-Net — doubling parameters roughly doubles performance (as measured by FID).

#### SiT (Stochastic Interpolant Transformer)

SiT extends DiT by replacing the fixed diffusion SDE with a more flexible **interpolant** formulation:

$$x_t = (1 - t) x_0 + t x_1 + \sigma(t) \cdot \epsilon$$

???+ eli5 "🧸 Explain Like I'm 5"
    SiT adds a small amount of random noise ε on top of the straight-line path. The noise
    amount σ(t) is tunable — near t=0 and t=1 it can be close to zero, and in the middle
    it can be larger. This makes the path slightly wiggly instead of perfectly straight, which
    can help the model learn a smoother velocity field. Training then optimizes σ(t) to find
    the noise schedule that minimizes the final FID score, giving SiT an edge over vanilla
    DiT even with the same architecture and parameter count.

The noise schedule $\sigma(t)$ is a learned or tunable parameter. SiT achieves better FID than DiT with the same architecture by optimizing the noise schedule.

#### SD3 / Flux with MMDiT

Stable Diffusion 3 and Flux use the **MMDiT** (Multi-Modal DiT) architecture:

- Separate embedding spaces for text and image, fused via joint attention
- Text tokens attend to image tokens and vice versa in the same transformer blocks
- Rectified flow training objective (velocity prediction)
- VAE-compressed latent space (resolution-independent)
- Flow matching enables the model to converge faster than diffusion (fewer training steps)

MMDiT is arguably the first architecture that treats text and image as truly symmetric modalities during generation.

| Architecture | Backbone | Training Objective | Used In | Key Innovation |
|---|---|---|---|---|
| DiT | Transformer (ViT) | Noise prediction (diffusion) | DiT paper | adaLN-Zero, scales better than U-Net |
| SiT | Transformer (ViT) | Velocity / score (flexible) | SiT paper | Learned noise schedule |
| MMDiT | Transformer (joint text+image) | Velocity (flow matching) | SD3, Flux, Sora | Joint text-image attention |

### Practical Implications

#### Faster Sampling

The most visible benefit of flow matching: **1-4 step generation** at quality that matches 50-step DDIM or 1000-step DDPM.

| Method | Steps for Good Quality | Notes |
|---|---|---|
| DDPM | 1000 | Gold standard, slow |
| DDIM | 50 | Deterministic, much faster |
| DPM-Solver | 10-20 | Algebraic solver, very fast |
| Rectified Flow | 1-4 | Near-straight paths, fastest |
| Consistency Model | 1 | Distilled, slight quality loss |

A 4-step rectified flow sampler runs in ~150ms on an A100 — fast enough for interactive applications.

#### Better Training

Flow matching is easier to train than diffusion:
- The target velocity $x_1 - x_0$ has lower variance than the diffusion noise target, making training more stable
- No need for noise schedule tuning — linear interpolation works well
- The loss landscape is better conditioned, allowing larger learning rates
- Fewer training steps to reach the same FID (reported 2-3x faster convergence in SD3)

#### Scalability

Flow matching scales to larger models and datasets more gracefully than diffusion. The deterministic formulation avoids the gradient variance issues that plague score matching at high noise levels. Models up to 8B parameters (Flux.1) have been trained successfully.

#### Guidance

Classifier-free guidance (CFG) works the same way as in diffusion:

$$\hat{v}_\theta(x_t, t, c) = v_\theta(x_t, t, \emptyset) + w \cdot (v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset))$$

???+ eli5 "🧸 Explain Like I'm 5"
    Run the model twice: once with the text prompt c and once with an empty prompt ∅.
    The conditional velocity v_θ(…, c) points toward images that match the prompt;
    the unconditional velocity v_θ(…, ∅) points toward generic plausible images.
    The guided velocity v̂ starts from the unconditional direction and adds w times the gap
    between conditional and unconditional — pushing harder toward the prompt. A higher w
    means stronger prompt adherence but also more risk of over-saturation or artifacts.
    Flow matching needs lower w (2–4) than diffusion (7–12) because its velocity fields
    are already more stable and consistent.

The guidance scale $w$ controls prompt adherence. Flow matching models typically use lower guidance scales (2-4) than diffusion models (7-12) because the velocity fields are better conditioned.

### Beyond Images

Flow matching is not limited to images:

- **Video (Sora)**: Sora uses MMDiT with rectified flow for video generation. The deterministic paths keep temporal consistency across frames.
- **Speech (WaveFlow, Grad-TTS)**: Flow matching for raw audio and mel-spectrogram generation. Faster than autoregressive models.
- **Protein (Flow Matching for Protein Design)**: Generate protein backbones and sequences by flowing from random coordinates to valid protein structures.
- **Tabular Data**: Flow matching for synthetic data generation. Works well on mixed continuous-discrete data.
- **Molecular Conformation**: Generate 3-D molecular structures by flowing from random atomic positions to valid conformations.

The common thread: any domain where you can define a continuous transformation from noise to data. The deterministic nature of flow matching is especially valuable for domains where consistency matters (video, molecular dynamics).

## Key Equations

**Flow matching loss (linear interpolation path)**:

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t \sim \mathcal{U}[0,1], x_0 \sim p_0, x_1 \sim p_1} \left[ \| v_\theta(x_t, t) - (x_1 - x_0) \|^2 \right]$$


**Interpolated state**:

$$x_t = (1 - t) x_0 + t x_1$$


**Ground-truth velocity**:

$$\frac{dx_t}{dt} = x_1 - x_0$$

???+ eli5 "🧸 Explain Like I'm 5"
    The flow matching loss L_FM is a mean-squared error: at each random time t and for each
    random noise-image pair, the model predicts a velocity vector v_θ, and the loss penalizes
    how far that prediction is from the true straight-line velocity (x₁-x₀). xₜ = (1-t)x₀ + tx₁
    is just the point on the straight line between noise and image at time t. dxₜ/dt = x₁-x₀
    is the constant velocity along that line — unlike diffusion it never changes direction.
    Training on millions of pairs teaches the model to predict this constant velocity for any
    (xₜ, t) it encounters, so at inference it can follow the learned directions from noise to image.

**Inference via ODE integration**:

$$x_1 = x_0 + \int_0^1 v_\theta(x_t, t) dt$$

**Euler step (single-step approximation)**:

$$x_1 \approx x_0 + v_\theta(x_0, 0)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The ODE integral x₁ = x₀ + ∫₀¹ v_θ dt says: start at noise x₀, then continuously
    follow the model's predicted velocity from t=0 to t=1, and you'll arrive at a realistic
    image x₁. In practice you can't integrate continuously, so you discretize into steps.
    The single Euler step x₁ ≈ x₀ + v_θ(x₀, 0) is the extreme case: just take one big
    stride in the direction the model predicts at t=0. For diffusion this gives terrible
    results, but for rectified flow — where paths are nearly straight — one step lands
    surprisingly close to a good image.

**Classifier-free guidance for flow matching**:

$$\hat{v}_\theta(x_t, t, c) = v_\theta(x_t, t, \emptyset) + w \cdot (v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset))$$

**Rectified flow reflow objective** (after one training round):

$$\mathcal{L}_{\text{reflow}} = \mathbb{E}_{(x_0, \hat{x}_1) \sim \text{sampled pairs}} \left[ \| v_\theta(x_t, t) - (\hat{x}_1 - x_0) \|^2 \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    CFG for flow matching works identically to diffusion CFG: run the model twice — once with
    the text prompt c and once without (∅) — then extrapolate: unconditional + w×(conditional
    gap). Large w pushes the velocity harder toward the prompt. The reflow objective L_reflow
    is like the original L_FM but uses paired samples (x₀, x̂₁) that were generated by the
    previous model's trajectories rather than random noise-image pairs. Because the model
    already learned to go roughly from x₀ to x̂₁, the new paths are straighter, which
    makes future inference even fewer steps.

where $\hat{x}_1$ is generated by the previous model.

## Code Implementation

### Rectified Flow Training on 2-D Toy Data

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VelocityNet(nn.Module):
    """Small MLP predicting velocity field."""

    def __init__(self, input_dim=2, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),  # +1 for time
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x_t, t):
        # t: shape (batch,) or (batch, 1)
        if t.dim() == 1:
            t = t.unsqueeze(1)
        return self.net(torch.cat([x_t, t], dim=1))


def train_rectified_flow(model, dataloader, n_epochs=500, lr=1e-3):
    """Train a rectified flow model on 2-D toy data."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        for batch in dataloader:
            x1 = batch[0].to(device)  # data samples

            # Sample noise
            x0 = torch.randn_like(x1)

            # Sample time uniformly
            t = torch.rand(x1.shape[0], 1, device=device)

            # Linear interpolation
            x_t = (1 - t) * x0 + t * x1

            # Target velocity: direction from noise to data
            target_v = x1 - x0

            # Predict velocity
            v_pred = model(x_t, t.squeeze())

            # Loss
            loss = nn.functional.mse_loss(v_pred, target_v)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}, Loss: {epoch_loss / len(dataloader):.4f}")


def sample_rectified_flow(model, n_samples=2048, n_steps=5):
    """Sample from trained rectified flow using Euler integration."""
    model.eval()
    x = torch.randn(n_samples, 2, device=device)

    dt = 1.0 / n_steps
    with torch.no_grad():
        for i in range(n_steps):
            t = torch.full((n_samples,), i * dt, device=device)
            v = model(x, t)
            x = x + dt * v

    return x.cpu().numpy()


# Generate Swiss roll dataset
X, _ = make_swiss_roll(n_samples=8192, noise=0.5)
X = X[:, [0, 2]]  # take two dimensions
X = (X - X.mean(axis=0)) / X.std(axis=0)  # normalize
X = X.astype(np.float32)

dataset = torch.utils.data.TensorDataset(torch.from_numpy(X))
dataloader = torch.utils.data.DataLoader(
    dataset, batch_size=512, shuffle=True
)

# Train
model = VelocityNet(input_dim=2, hidden_dim=256).to(device)
train_rectified_flow(model, dataloader, n_epochs=500)

# Compare 5 steps vs 50 steps
samples_5 = sample_rectified_flow(model, n_samples=2048, n_steps=5)
samples_50 = sample_rectified_flow(model, n_samples=2048, n_steps=50)

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(X[:, 0], X[:, 1], alpha=0.5, s=2)
axes[0].set_title("Real Data (Swiss Roll)")
axes[1].scatter(samples_5[:, 0], samples_5[:, 1], alpha=0.5, s=2)
axes[1].set_title("Rectified Flow (5 steps)")
axes[2].scatter(samples_50[:, 0], samples_50[:, 1], alpha=0.5, s=2)
axes[2].set_title("Rectified Flow (50 steps)")
for ax in axes:
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
plt.tight_layout()
plt.savefig("rectified_flow_results.png", dpi=100)
print("5-step and 50-step samples should look nearly identical.")
```

### CFG for Flow Matching

```python
@torch.no_grad()
def sample_with_cfg(model, n_samples, n_steps=4, cfg_scale=3.0, cond=None):
    """Sample with classifier-free guidance for flow matching."""
    x = torch.randn(n_samples, 2, device=device)
    dt = 1.0 / n_steps

    for i in range(n_steps):
        t = torch.full((n_samples,), i * dt, device=device)

        # Conditional and unconditional predictions
        v_cond = model(x, t, cond) if cond is not None else model(x, t)
        v_uncond = model(x, t, None)

        # Apply CFG
        v = v_uncond + cfg_scale * (v_cond - v_uncond)
        x = x + dt * v

    return x
```

### Reflow (Path Straightening)

```python
def reflow_step(old_model, new_model, dataloader, n_epochs=100):
    """One reflow step: generate pairs from old model, train new one."""
    # Generate pairs
    old_model.eval()
    all_pairs = []
    with torch.no_grad():
        for batch in dataloader:
            x1 = batch[0].to(device)
            x0 = torch.randn_like(x1)
            # Simulate ODE with old model
            x = x0.clone()
            dt = 1.0 / 50
            for i in range(50):
                t = torch.full((x.shape[0],), i * dt, device=device)
                v = old_model(x, t)
                x = x + dt * v
            all_pairs.append((x0.cpu(), x.cpu()))

    # Train new model on these pairs (same as before, but using x0 -> x_hat_1)
    optimizer = torch.optim.Adam(new_model.parameters(), lr=1e-3)
    for epoch in range(n_epochs):
        for x0, x1_hat in all_pairs:
            x0, x1_hat = x0.to(device), x1_hat.to(device)
            t = torch.rand(x0.shape[0], 1, device=device)
            x_t = (1 - t) * x0 + t * x1_hat
            v_pred = new_model(x_t, t.squeeze())
            loss = nn.functional.mse_loss(v_pred, x1_hat - x0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return new_model
```

## Mermaid Diagram

```mermaid
flowchart LR
    subgraph Diffusion["Diffusion (Curved Paths)"]
        direction TB
        D_noise["Noise z_T"] -->|"curved trajectory"| D_step1["Step T-1"]
        D_step1 -->|"curved trajectory"| D_step2["Step T-2"]
        D_step2 -->|"...

"| D_data["Data x₀"]
    end

    subgraph FlowMatching["Flow Matching (Straight Paths)"]
        direction TB
        F_noise["Noise x₀"] -->|"straight trajectory"| F_step1["Step 1"]
        F_step1 -->|"straight trajectory"| F_step2["Step 2"]
        F_step2 -->|"...
"| F_data["Data x₁"]
    end

    Noise["Input: Random Noise"] --> Diffusion
    Noise --> FlowMatching

linkStyle default stroke:#888,stroke-width:1.5px;
```

Style comparison:

| Property | Diffusion | Flow Matching |
|---|---|---|
| Path shape | Curved (SDE trajectory) | Straight (deterministic) |
| Steps needed | 50-1000 | 1-4 |
| Training objective | Noise prediction $\| \epsilon - \epsilon_\theta \|^2$ | Velocity prediction $\| (x_1 - x_0) - v_\theta \|^2$ |
| Stochasticity | Fundamental (SDE) | None (ODE) |
| Likelihood | ELBO (bounds) | Exact (via CNF) |

## Interview Angle

- **"How does flow matching differ from diffusion?"** — Diffusion defines a stochastic forward/backward process and learns to denoise. Flow matching defines a deterministic velocity field that transports noise to data along straight paths. The key differences: flow matching uses velocity prediction instead of noise prediction, paths are straight instead of curved, and it can generate in 1-4 steps instead of 50-1000.

- **"Why are flow matching paths straighter than diffusion paths?"** — Two reasons. First, the training objective uses linear interpolation paths $(1-t)x_0 + t x_1$ with constant velocity $x_1 - x_0$, so the target itself is straight. Second, rectified flow's reflow procedure iteratively straightens paths by recycling generated samples, converging toward the optimal transport map.

- **"What is rectified flow and the reflow procedure?"** — Rectified flow is a variant that explicitly straightens generation paths. Reflow means: train a flow model, generate pairs (noise, output), then train a new model on these pairs. This reduces path curvature. Each reflow iteration reduces the expected transport cost.

- **"How does the architecture differ from diffusion models?"** — Flow matching uses the same backbone options (U-Net, DiT) but replaces the output head (velocity instead of noise). SD3/Flux use MMDiT with joint text-image attention. The training objective is simpler (MSE on velocity instead of noise).

- **"When would you choose flow matching over diffusion?"** — Flow matching is the default for new projects: faster sampling (1-4 steps), simpler training (no noise schedule tuning), and better scaling. Choose diffusion only for backward compatibility with existing codebases or when you need exact likelihood evaluation (flow matching gives approximate likelihoods via the instantaneous change-of-variables formula).

- **"What is the relationship between flow matching and optimal transport?"** — The linear interpolation path in flow matching corresponds to the optimal transport map between two Gaussians. For arbitrary data, rectified flow approximates the OT map through reflow. Each reflow step reduces the expected squared transport cost $\mathbb{E}[\|x_1 - x_0\|^2]$, converging toward the true OT map.

- **"How does guidance work in flow matching?"** — Identical to diffusion CFG. Train with 10% unconditional dropout, then extrapolate: $\hat{v} = v_\text{uncond} + w (v_\text{cond} - v_\text{uncond})$. Flow matching typically uses lower guidance scales (2-4 vs 7-12 for diffusion) because the velocity field is better conditioned.

- **"Can flow matching be applied beyond images?"** — Yes: video (Sora), speech (WaveFlow), protein design, molecular conformation, tabular data. Any domain where you can define a continuous transformation from a simple distribution to the target distribution. The deterministic paths are especially valuable for video (temporal consistency) and molecular dynamics (physical plausibility).

## Common Mistakes

- **Thinking flow matching is completely different from diffusion**: Flow matching and diffusion are closely related — both learn probability paths. Diffusion can be converted to a probability flow ODE. The core difference is stochastic vs. deterministic formulation.

- **Ignoring the velocity normalization**: The target velocity $x_1 - x_0$ can have large variance if data isn't normalized. Always standardize your data before training rectified flow.

- **Not reflowing for 1-step generation**: Without reflow, paths are only approximately straight. For true 1-step generation, you need at least one reflow iteration.

- **Using too many Euler steps**: A key advantage of flow matching is few-step generation. If you're using 50 steps, you might as well use diffusion. Push to 4-8 steps with an appropriate ODE solver (Euler is fine for near-straight paths).

- **Applying high CFG scales**: Flow matching models are more sensitive to guidance scale than diffusion. Start with $w=2$ and increase cautiously. Values above 6 typically produce artifacts.

## Connections

- **[Normalizing Flows & Neural ODEs](../../deep-learning/architectures/normalizing-flows-neural-odes.md)**: The theoretical foundation — CNFs and instantaneous change-of-variables. Flow matching is a training method for CNFs.
- **[Diffusion Models](diffusion-models.md)**: The predecessor. Flow matching replaces the SDE formulation with an ODE.
- **[Flow Matching vs. Diffusion](../comparisons/flow-matching-vs-diffusion.md)**: Detailed side-by-side comparison.
- **[Text-to-Image](text-to-image.md)**: SD3 and Flux are flow matching models; see how text conditioning works in practice.
- **[Video Generation & World Models](video-generation-world-models.md)**: Sora uses flow matching for video generation.

## Sources

- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). "Flow Matching for Generative Modeling." ICLR 2023.
- Liu, X., Gong, C., & Liu, Q. (2022). "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow." ICLR 2023.
- Albergo, M. S., Boffi, N. M., & Vanden-Eijnden, E. (2023). "Stochastic Interpolants: A Unifying Framework for Flows and Diffusions." arXiv:2303.08797.
- Peebles, W., & Xie, S. (2022). "Scalable Diffusion Models with Transformers." ICCV 2023.
- Ma, N., et al. (2024). "SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers." arXiv:2401.08740.
- Esser, P., et al. (2024). "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis." (SD3 paper) arXiv:2403.03206.
- Labs, Black Forest. (2024). "Flux.1: Rectified Flow Transformers." https://blackforestlabs.ai.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does a flow matching model learn to predict during training?", "options": ["The noise added during the forward process (like DDPM)", "The velocity field v(x_t, t) that transports noise to data", "The score function \u2207 log p_t(x)", "The reverse transition probability p(x_{t-1} | x_t)"], "correct": 1, "explanation": "Flow matching trains a model to predict the velocity field v(x_t, t) by regressing against the target velocity x_1 - x_0. This is the direction from noise to data along the linear interpolation path. The loss is MSE between predicted velocity and the ground-truth direction."}, {"question": "Why does rectified flow enable generation in 1-4 steps instead of 50-1000?", "options": ["Rectified flow uses a more powerful neural network architecture that converges faster", "The paths are nearly straight, so Euler&#39;s method has very small truncation error even with large step sizes", "Rectified flow skips the VAE encoding step, saving computation", "Rectified flow uses a completely different generative mechanism that doesn\u2019t require iterative refinement"], "correct": 1, "explanation": "Euler\u2019s method error is O(\u0394t \u00b7 max\u2016\u0308x_t\u2016). When paths are straight, the acceleration \u0308x_t \u2248 0, so the error vanishes. Diffusion paths have high curvature (especially at t\u22480 and t\u22481), requiring many small steps. Rectified flow explicitly straightens paths via the reflow procedure, minimizing curvature."}, {"question": "What is the reflow procedure in rectified flow?", "options": ["A learning rate scheduling technique that improves convergence", "Generating samples from a trained model and using them as targets to train a new model with straighter paths", "A memory optimization that reduces GPU usage during training", "A data augmentation technique that adds noise to training samples"], "correct": 1, "explanation": "Reflow generates pairs (x_0, \u0177_1) by simulating the current model\u2019s ODE, then trains a new model on these pairs. This \u201crectifies\u201d the transport, making paths straighter. Each reflow iteration reduces the expected transport cost toward the optimal transport map."}, {"question": "How does the MMDiT architecture differ from standard DiT?", "options": ["MMDiT replaces self-attention with convolutional layers", "MMDiT uses separate attention blocks for text and image tokens that are fused via joint attention, making text and image symmetric", "MMDiT is a diffusion model while DiT is a flow matching model", "MMDiT operates in pixel space while DiT operates in latent space"], "correct": 1, "explanation": "MMDiT (Multi-Modal DiT) processes text and image tokens through the same transformer blocks with joint attention. Unlike earlier approaches where text was injected via cross-attention into a U-Net, MMDiT treats both modalities symmetrically. This is the architecture behind SD3 and Flux."}, {"question": "What is the relationship between the flow matching loss and the diffusion loss?", "options": ["They are identical; only the architecture differs", "Diffusion predicts noise while flow matching predicts velocity, but both can be derived from the same probability flow ODE framework", "Flow matching loss is a special case of diffusion loss when T=1", "They are mathematically unrelated; only the implementation is similar"], "correct": 1, "explanation": "Both can be expressed in terms of the probability flow ODE. The diffusion score can be converted to a velocity: v_t(x) = f(x, t) - \u00bd g(t)\u00b2 \u2207 log p_t(x). The flow matching loss directly regresses the velocity, while diffusion regresses the scaled score (noise). They are different parameterizations of the same underlying probability path."}]'></div>
<div class="flashcard-deck" data-deck-id="flow-matching" data-cards='[{"front": "What is flow matching and how does it differ from diffusion?", "back": "Flow matching trains a model to follow a deterministic velocity field transporting noise to data along straight paths. Diffusion adds and removes noise stochastically along curved paths. Flow matching enables 1-4 step sampling vs 50-1000 for diffusion."}, {"front": "What is rectified flow?", "back": "Flow matching with an optimal transport regularizer that straightens the probability paths. The model learns to follow straight lines from noise to data, enabling high-quality generation in as few as 1-4 steps."}, {"front": "What are the practical advantages of flow matching over DDPM?", "back": "Faster sampling (1-4 steps vs 50-1000), simpler training objective, better scaling properties, deterministic generation (same noise = same output), and smoother interpolation between samples."}, {"front": "What is the flow matching training objective?", "back": "The model learns a velocity field v_theta(x, t) that predicts the instantaneous direction of change. The loss is L = E[||v_theta(x_t, t) - u_t(x_t|x_0)||^2] where u_t is the target velocity field."}, {"front": "What is classifier-free guidance in flow matching?", "back": "Similar to diffusion CFG: the model is trained with conditional and unconditional paths by randomly dropping conditioning. At inference, the velocity field is extrapolated: v = v_uncond + w * (v_cond - v_uncond)."}, {"front": "What is the relationship between flow matching and optimal transport?", "back": "Rectified flow aligns flow matching with optimal transport: it learns to straighten curved paths by iteratively reflowing, making the transport plan approximately optimal in the 2-Wasserstein distance sense."}, {"front": "What models use flow matching in production?", "back": "Stable Diffusion 3, Flux, and Sora all use variants of flow matching or rectified flow as their core generative mechanism, replacing the earlier DDPM approach used in SD 1.5 and SDXL."}]'></div>


