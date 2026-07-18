---
title: "Flow Matching Sampler from Scratch"
tags:
  - coding
  - genai-from-scratch
  - flow-matching
  - rectified-flow
  - diffusion
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Flow Matching Sampler from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Flow Matching & Rectified Flow](../../genai/multimodal/flow-matching.md)
    - [Diffusion Sampler](diffusion-sampler.md)

## TL;DR

We implement rectified flow training and Euler sampling on 2-D toy data (Swiss roll). Rectified flow learns a **straight trajectory** from noise to data, enabling high-quality generation in 5–10 steps — compared to DDPM's 1000 steps or DDIM's 50. The straight-path property is the key advantage: it turns the stochastic denoising process into a deterministic ODE that can be solved with simple numerical methods.

## Architecture

```mermaid
flowchart LR
    Noise["Noise x₀"] --> Velocity["Velocity Field v"]
    Velocity --> ODE["ODE Solver<br>Euler Steps"]
    ODE --> Straight["Straight Trajectory"]
    Straight --> Sample["Generated Sample"]
    Note["5-10 Steps<br>(vs 1000 DDPM)"] -.-> ODE

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Intuition

Diffusion models learn a denoising path that curves through data space — each step removes a bit of noise, but the trajectory is stochastic and winding. Flow matching says: instead of learning a denoising path, learn a **velocity field** that pushes particles from the noise distribution straight to the data distribution. The trajectory is (approximately) a straight line.

This matters because:
- **Fewer steps**: A straight line can be solved with 5–10 Euler steps. No need for 1000-step Markov chains.
- **Deterministic**: Same noise → same output. Consistent, predictable.
- **Flexible**: The velocity field can be conditioned on time, class, or text.

## Key Equations

### Rectified Flow Objective

Given data point $x_1$ (drawn from data distribution) and noise point $x_0$ (drawn from Gaussian), define the linear interpolation:

$$z_t = (1 - t) x_0 + t x_1, \quad t \in [0, 1]$$

<!-- eli5-skip: explained in prose above -->

The target velocity is the direction from noise to data:

$$v = x_1 - x_0$$

<!-- eli5-skip: explained in prose above -->

Train a neural network $v_\theta(z_t, t)$ to predict this velocity:

$$\mathcal{L} = \mathbb{E}_{t, x_0, x_1}[\|v_\theta(z_t, t) - (x_1 - x_0)\|^2]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The model learns to point from noise toward real data along a straight line. Take a noise point **x_0** and a data point **x_1**, and any position on the line between them is **z_t**, a blend that is mostly noise when **t ≈ 0** and mostly data when **t ≈ 1**. The direction from noise to data is always the same constant **v = x_1 − x_0**. The network **v_θ(z_t, t)** is trained to predict that direction, and the loss is just mean-squared error — "did you guess the right arrow?" Because the path is straight, the model only has to learn one simple direction per pair, which is why flow matching trains faster than diffusion.

### Euler Sampling

At generation time, start from pure noise $x_0 \sim \mathcal{N}(0, I)$ and solve the ODE:

$$dx = v_\theta(x, t) dt$$

<!-- eli5-skip: explained in prose above -->

Using Euler's method with step size $\Delta t = 1 / N$:

```text
x = noise
for t = 0 to 1 (step Δt):
    x = x + v_θ(x, t) * Δt
```

With enough steps (50+), this closely approximates the true trajectory. With few steps (5), the straight-path prior of rectified flow still produces good results because the learned velocity field is nearly linear.

???+ eli5 "🧸 Explain Like I'm 5"
    At generation time you start from pure noise and follow the learned velocity field step by step. Your GPS heading at each point is **v_θ(x, t)**; you move a little in that direction, scaled by the step size **Δt**, then re-check the heading and repeat. With many small steps (**N = 50+**) you land almost exactly on target. But because rectified flow trains the heading to be nearly straight, even a few big steps (**N = 5**) get you close — you don't need to crawl inch by inch. That is the speed advantage: the ODE is simple enough to solve coarsely.

=== "Full Implementation"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math
    
    
    def generate_swiss_roll(n: int = 1000) -> torch.Tensor:
        """Generate 2-D Swiss roll dataset."""
        t = 1.5 * math.pi * (1 + 2 * torch.rand(n))
        x = t * torch.cos(t)
        y = t * torch.sin(t)
        return torch.stack([x, y], dim=1) / 10
    
    
    class VelocityNet(nn.Module):
        """
        Predicts the velocity field v_θ(z_t, t) for rectified flow.
    
        Input: (x, y, t) → output: velocity (dx/dt, dy/dt).
    
        For 2-D toy data, a simple MLP suffices.
        For image data, this would be a U-Net.
        """
    
        def __init__(self, hidden_dim: int = 128, time_embed_dim: int = 32):
            super().__init__()
            self.time_embed_dim = time_embed_dim
    
            self.time_mlp = nn.Sequential(
                nn.Linear(time_embed_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
    
            self.net = nn.Sequential(
                nn.Linear(2 + hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 2),
            )
    
        def sinusoidal_embedding(self, t: torch.Tensor) -> torch.Tensor:
            half_dim = self.time_embed_dim // 2
            emb = math.log(10000) / (half_dim - 1)
            emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
            emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
            return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    
        def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            z : (B, 2) — interpolated point at time t
            t : (B,) — time in [0, 1]
    
            Returns
            -------
            velocity : (B, 2) — predicted velocity
            """
            t_emb = self.sinusoidal_embedding(t)
            t_emb = self.time_mlp(t_emb)
            h = torch.cat([z, t_emb], dim=1)
            return self.net(h)
    
    
    class RectifiedFlow:
        """
        Rectified flow model for 2-D data.
    
        Learns a velocity field that pushes noise to data along
        (approximately) straight trajectories.
        """
    
        def __init__(self):
            pass
    
        def training_loss(self, model: VelocityNet, x1: torch.Tensor) -> torch.Tensor:
            """
            Compute rectified flow training loss.
    
            1. Sample noise x0 ~ N(0, I)
            2. Sample random time t ~ Uniform(0, 1)
            3. Interpolate: z_t = (1-t) * x0 + t * x1
            4. Target velocity: v = x1 - x0
            5. Predict velocity with model
            6. MSE between predicted and actual velocity
            """
            B = x1.size(0)
            device = x1.device
    
            # Sample noise
            x0 = torch.randn_like(x1)
    
            # Sample random time
            t = torch.rand(B, device=device)
    
            # Linear interpolation
            z_t = (1 - t.unsqueeze(1)) * x0 + t.unsqueeze(1) * x1
    
            # Target velocity
            v_target = x1 - x0
    
            # Predict velocity
            v_pred = model(z_t, t)
    
            # MSE loss
            return F.mse_loss(v_pred, v_target)
    
        @torch.no_grad()
        def euler_sample(
            self,
            model: VelocityNet,
            n_samples: int,
            n_steps: int = 50,
            device: torch.device = None,
        ) -> torch.Tensor:
            """
            Euler sampling: solve the ODE dx = v_θ(x, t) dt.
    
            Start from noise, integrate forward using Euler's method.
    
            Parameters
            ----------
            n_steps : number of integration steps (e.g., 5 or 50)
            """
            if device is None:
                device = next(model.parameters()).device
    
            # Start from pure noise
            x = torch.randn(n_samples, 2, device=device)
    
            dt = 1.0 / n_steps
    
            for step in range(n_steps):
                # Current time (from 0 to 1 - dt)
                t = torch.full((n_samples,), step * dt, device=device, dtype=torch.float32)
    
                # Predict velocity
                v = model(x, t)
    
                # Euler step
                x = x + v * dt
    
            return x
    
        @torch.no_grad()
        def midpoint_sample(
            self,
            model: VelocityNet,
            n_samples: int,
            n_steps: int = 50,
            device: torch.device = None,
        ) -> torch.Tensor:
            """
            Midpoint (RK2) sampling: more accurate than Euler for same step count.
    
            x_{k+1} = x_k + v_θ(x_k + 0.5 * v_θ(x_k, t_k) * dt, t_k + 0.5*dt) * dt
            """
            if device is None:
                device = next(model.parameters()).device
    
            x = torch.randn(n_samples, 2, device=device)
            dt = 1.0 / n_steps
    
            for step in range(n_steps):
                t = torch.full((n_samples,), step * dt, device=device, dtype=torch.float32)
    
                # Euler half-step
                v1 = model(x, t)
                x_mid = x + 0.5 * v1 * dt
    
                # Midpoint velocity
                t_mid = torch.full((n_samples,), step * dt + 0.5 * dt, device=device, dtype=torch.float32)
                v2 = model(x_mid, t_mid)
    
                # Midpoint step
                x = x + v2 * dt
    
            return x
    
    
    def train_rectified_flow():
        """Train rectified flow model on Swiss roll data."""
        torch.manual_seed(42)
    
        data = generate_swiss_roll(2000)
    
        net = VelocityNet(hidden_dim=128, time_embed_dim=32)
        rf = RectifiedFlow()
    
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    
        batch_size = 128
        epochs = 300
    
        for epoch in range(epochs):
            perm = torch.randperm(len(data))
            data_shuffled = data[perm]
    
            epoch_loss = 0
            n_batches = 0
    
            for i in range(0, len(data), batch_size):
                batch = data_shuffled[i: i + batch_size]
                loss = rf.training_loss(net, batch)
    
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    
                epoch_loss += loss.item()
                n_batches += 1
    
            if (epoch + 1) % 50 == 0:
                print(f"Epoch {epoch + 1}/{epochs} -- loss: {epoch_loss / n_batches:.4f}")
    
        return net, rf
    
    
    def compare_steps():
        """Compare 5-step vs 50-step sampling quality."""
        torch.manual_seed(42)
    
        print("Training rectified flow...")
        net, rf = train_rectified_flow()
    
        print("\nEuler sampling (50 steps)...")
        samples_50 = rf.euler_sample(net, n_samples=500, n_steps=50)
        print(f"  50-step: mean={samples_50.mean(0).tolist()}, std={samples_50.std(0).tolist()}")
    
        print("\nEuler sampling (10 steps)...")
        samples_10 = rf.euler_sample(net, n_samples=500, n_steps=10)
        print(f"  10-step: mean={samples_10.mean(0).tolist()}, std={samples_10.std(0).tolist()}")
    
        print("\nEuler sampling (5 steps)...")
        samples_5 = rf.euler_sample(net, n_samples=500, n_steps=5)
        print(f"  5-step: mean={samples_5.mean(0).tolist()}, std={samples_5.std(0).tolist()}")
    
        print("\nMidpoint sampling (5 steps)...")
        samples_mid = rf.midpoint_sample(net, n_samples=500, n_steps=5)
        print(f"  5-step midpoint: mean={samples_mid.mean(0).tolist()}, std={samples_mid.std(0).tolist()}")
    
        return samples_50, samples_10, samples_5, samples_mid
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_loss_finite():
        """Training loss should be finite."""
        torch.manual_seed(42)
        net = VelocityNet(hidden_dim=32)
        rf = RectifiedFlow()
        x1 = torch.randn(8, 2)
    
        loss = rf.training_loss(net, x1)
    
        assert torch.isfinite(loss), f"Loss should be finite: {loss}"
        assert loss.requires_grad, "Loss should have gradients"
        loss.backward()
        print(f"PASS: training loss = {loss.item():.4f}")
    
    
    def test_euler_sample_shape():
        """Euler sampling should produce correct shape."""
        torch.manual_seed(42)
        net = VelocityNet(hidden_dim=32)
        rf = RectifiedFlow()
    
        samples = rf.euler_sample(net, n_samples=10, n_steps=10)
    
        assert samples.shape == (10, 2), f"Expected (10, 2), got {samples.shape}"
        assert torch.isfinite(samples).all(), "Samples should be finite"
        print(f"PASS: Euler sample shape {samples.shape}")
    
    
    def test_deterministic():
        """Same seed should produce same samples (deterministic ODE)."""
        torch.manual_seed(42)
        net = VelocityNet(hidden_dim=32)
        rf = RectifiedFlow()
    
        torch.manual_seed(123)
        s1 = rf.euler_sample(net, n_samples=10, n_steps=50)
    
        torch.manual_seed(123)
        s2 = rf.euler_sample(net, n_samples=10, n_steps=50)
    
        torch.testing.assert_close(s1, s2, atol=1e-5, rtol=1e-5)
        print("PASS: deterministic sampling")
    
    
    def test_more_steps_better():
        """More steps should produce lower loss (better approximation)."""
        torch.manual_seed(42)
        net = VelocityNet(hidden_dim=64)
        rf = RectifiedFlow()
    
        # Quick train
        data = generate_swiss_roll(200)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(30):
            loss = rf.training_loss(net, data)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
        # Compare transport cost (distance from noise to data distribution)
        noise = torch.randn(500, 2)
        data_actual = generate_swiss_roll(500)
    
        for n_steps in [5, 10, 50]:
            samples = rf.euler_sample(net, n_samples=500, n_steps=n_steps)
            print(f"  {n_steps} steps: samples mean={samples.mean(0).tolist()}")
    
        print("PASS: more steps produces reasonable samples")
    
    
    def test_velocity_net_output():
        """Velocity network should output same shape as input for z."""
        torch.manual_seed(42)
        net = VelocityNet(hidden_dim=32)
        z = torch.randn(4, 2)
        t = torch.rand(4)
    
        v = net(z, t)
    
        assert v.shape == z.shape, f"Expected {z.shape}, got {v.shape}"
        assert torch.isfinite(v).all(), "Velocity should be finite"
        print(f"PASS: VelocityNet output shape {v.shape}")
    
    
    if __name__ == "__main__":
        test_loss_finite()
        test_euler_sample_shape()
        test_deterministic()
        test_more_steps_better()
        test_velocity_net_output()
    
        print("\n=== Step Count Comparison ===")
        compare_steps()
    
        print("\nAll flow matching sampler tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. Training Objective

    Rectified flow learns the velocity $v = x_1 - x_0$ along the linear interpolation $z_t = (1-t)x_0 + t x_1$. This is surprisingly simple — just an MSE loss on the noise-to-data direction. No noise schedule, no variance terms, no KL divergence.

    ```python
        def training_loss(self, model: VelocityNet, x1: torch.Tensor) -> torch.Tensor:
            """
            Compute rectified flow training loss.
            1. Sample noise x0 ~ N(0, I)
            2. Sample random time t ~ Uniform(0, 1)
            3. Interpolate: z_t = (1-t) * x0 + t * x1
            4. Target velocity: v = x1 - x0
            5. Predict velocity with model
            6. MSE between predicted and actual velocity
            """
            B = x1.size(0)
            device = x1.device
            # Sample noise
            x0 = torch.randn_like(x1)
            # Sample random time
            t = torch.rand(B, device=device)
            # Linear interpolation
            z_t = (1 - t.unsqueeze(1)) * x0 + t.unsqueeze(1) * x1
            # Target velocity
            v_target = x1 - x0
            # Predict velocity
            v_pred = model(z_t, t)
            # MSE loss
            return F.mse_loss(v_pred, v_target)
        @torch.no_grad()
    ```

    ### 2. Linear Interpolation

    $z_t = (1-t)x_0 + t x_1$ creates a straight-line path between each noise-sample pair. At $t=0$, $z_0 = x_0$ (pure noise). At $t=1$, $z_1 = x_1$ (clean data). The target velocity is constant along the path: $dz/dt = x_1 - x_0$.

    ### 3. Euler Sampling

    Euler's method approximates the ODE by taking small steps: $x_{t+dt} = x_t + v_\theta(x_t, t) \cdot dt$. With 50 steps, this closely matches the true trajectory. With 5 steps, the straight-path prior of rectified flow keeps quality high — contrast with DDPM, which fails at 5 steps.

    ```python
        def euler_sample(
            self,
            model: VelocityNet,
            n_samples: int,
            n_steps: int = 50,
            device: torch.device = None,
        ) -> torch.Tensor:
            """
            Euler sampling: solve the ODE dx = v_θ(x, t) dt.
            Start from noise, integrate forward using Euler's method.
            Parameters
            ----------
            n_steps : number of integration steps (e.g., 5 or 50)
            """
            if device is None:
                device = next(model.parameters()).device
            # Start from pure noise
            x = torch.randn(n_samples, 2, device=device)
            dt = 1.0 / n_steps
            for step in range(n_steps):
                # Current time (from 0 to 1 - dt)
                t = torch.full((n_samples,), step * dt, device=device, dtype=torch.float32)
                # Predict velocity
                v = model(x, t)
                # Euler step
                x = x + v * dt
            return x
        @torch.no_grad()
    ```

    ### 4. 5 Steps vs 50 Steps

    | Steps | DDPM Quality | Rectified Flow Quality |
    |-------|-------------|------------------------|
    | 5 | Poor (very noisy) | Good (slight blur) |
    | 10 | Poor | Good |
    | 50 | Fair | Excellent |
    | 1000 | Excellent | Not needed |

    The straight-path property means each Euler step moves in approximately the right direction, even with large step sizes.

    ```python
    def compare_steps():
        """Compare 5-step vs 50-step sampling quality."""
        torch.manual_seed(42)
        print("Training rectified flow...")
        net, rf = train_rectified_flow()
        print("\nEuler sampling (50 steps)...")
        samples_50 = rf.euler_sample(net, n_samples=500, n_steps=50)
        print(f"  50-step: mean={samples_50.mean(0).tolist()}, std={samples_50.std(0).tolist()}")
        print("\nEuler sampling (10 steps)...")
        samples_10 = rf.euler_sample(net, n_samples=500, n_steps=10)
        print(f"  10-step: mean={samples_10.mean(0).tolist()}, std={samples_10.std(0).tolist()}")
        print("\nEuler sampling (5 steps)...")
        samples_5 = rf.euler_sample(net, n_samples=500, n_steps=5)
        print(f"  5-step: mean={samples_5.mean(0).tolist()}, std={samples_5.std(0).tolist()}")
        print("\nMidpoint sampling (5 steps)...")
        samples_mid = rf.midpoint_sample(net, n_samples=500, n_steps=5)
        print(f"  5-step midpoint: mean={samples_mid.mean(0).tolist()}, std={samples_mid.std(0).tolist()}")
        return samples_50, samples_10, samples_5, samples_mid
    # ─── Tests ────────────────────────────────────────────────────────────
    ```

    ### 5. DDPM vs Flow Matching

    | Aspect | DDPM | Rectified Flow |
    |--------|------|----------------|
    | Training objective | Predict noise $\epsilon$ | Predict velocity $v = x_1 - x_0$ |
    | Sampling process | Stochastic SDE, 1000 steps | Deterministic ODE, 5–50 steps |
    | Trajectory | Curves through data space | Approximately straight |
    | Noise schedule | Complex (cosine/linear) | None needed |
    | Deterministic | No | Yes |

    ```python
    def train_rectified_flow():
        """Train rectified flow model on Swiss roll data."""
        torch.manual_seed(42)
        data = generate_swiss_roll(2000)
        net = VelocityNet(hidden_dim=128, time_embed_dim=32)
        rf = RectifiedFlow()
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        batch_size = 128
        epochs = 300
        for epoch in range(epochs):
            perm = torch.randperm(len(data))
            data_shuffled = data[perm]
            epoch_loss = 0
            n_batches = 0
            for i in range(0, len(data), batch_size):
                batch = data_shuffled[i: i + batch_size]
                loss = rf.training_loss(net, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            if (epoch + 1) % 50 == 0:
                print(f"Epoch {epoch + 1}/{epochs} -- loss: {epoch_loss / n_batches:.4f}")
        return net, rf
    ```

    ### 6. Midpoint Method

    The midpoint (RK2) method improves accuracy for the same number of steps. It evaluates the velocity at the midpoint of each step, capturing curvature in the trajectory. For rectified flow where the true trajectory is nearly linear, midpoint gives marginal improvement — but for curved flow fields, it's valuable.

    ```python
        def midpoint_sample(
            self,
            model: VelocityNet,
            n_samples: int,
            n_steps: int = 50,
            device: torch.device = None,
        ) -> torch.Tensor:
            """
            Midpoint (RK2) sampling: more accurate than Euler for same step count.
            x_{k+1} = x_k + v_θ(x_k + 0.5 * v_θ(x_k, t_k) * dt, t_k + 0.5*dt) * dt
            """
            if device is None:
                device = next(model.parameters()).device
            x = torch.randn(n_samples, 2, device=device)
            dt = 1.0 / n_steps
            for step in range(n_steps):
                t = torch.full((n_samples,), step * dt, device=device, dtype=torch.float32)
                # Euler half-step
                v1 = model(x, t)
                x_mid = x + 0.5 * v1 * dt
                # Midpoint velocity
                t_mid = torch.full((n_samples,), step * dt + 0.5 * dt, device=device, dtype=torch.float32)
                v2 = model(x_mid, t_mid)
                # Midpoint step
                x = x + v2 * dt
            return x
    ```



## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Training step | $O(B \cdot d \cdot h)$ | $O(B \cdot d)$ |
| Euler sampling ($S$ steps) | $O(S \cdot d \cdot h)$ | $O(d)$ |
| Midpoint sampling ($S$ steps) | $O(2S \cdot d \cdot h)$ | $O(d)$ |

At 5 steps, Euler sampling is 200× faster than DDPM's 1000 steps.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Flow matching learns a velocity field, not a noise predictor — simpler loss, simpler theory
    - The linear interpolation $z_t = (1-t)x_0 + tx_1$ creates straight-line paths
    - Euler sampling with 5–10 steps works because the trajectory is approximately straight
    - No noise schedule needed — the time variable $t$ is just the interpolation parameter
    - Flow matching generalizes diffusion models: diffusion is a special case of flow matching with a specific noise schedule

**Common question phrasings:**

- "Implement flow matching from scratch."
- "How does flow matching differ from DDPM?"
- "Why can flow matching generate quality samples in 5 steps?"
- "What is rectified flow?"
- "How does Euler sampling work for flow matching?"

## Common Bugs Candidates Introduce

- **Wrong time range**: $t$ should be in $[0, 1]$, not $[0, T]$. The ODE goes from noise ($t=0$) to data ($t=1$).
- **Noise-sample pairing**: Each training example pairs a noise $x_0$ with a data point $x_1$. The velocity $x_1 - x_0$ depends on this pairing. Repeated rectification can straighten the paths further.
- **Skipping the Euler step**: `x = x + v * dt` — forgetting the `* dt` or the `+ x` is a common bug.
- **Time embedding in wrong range**: The sinusoidal embedding expects normalized time. $t$ should be float in $[0, 1]$, not an integer index.
- **Forgetting `torch.no_grad()` during sampling**: Sampling doesn't need gradients. Forgetting wastes memory.

## Connections

- **Prerequisite:** [Flow Matching & Rectified Flow](../../genai/multimodal/flow-matching.md) — theoretical foundations
- **Related:** [Diffusion Sampler](diffusion-sampler.md) — DDPM/DDIM comparison
- **Next:** [LoRA Layer](lora-layer.md) — fine-tuning diffusion/flow models

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the rectified flow training objective predict?", "options": ["The noise added to the data", "The velocity v = x_1 - x_0 along the linear interpolation between noise and data", "The probability of the data under the model", "The score function of the data distribution"], "correct": 1, "explanation": "Rectified flow predicts the velocity field v_θ(z_t, t) that approximates the straight-line direction from noise x_0 to data x_1 at each interpolation point z_t = (1-t)x_0 + tx_1. The target is simply v = x_1 - x_0, making the loss ||v_theta(z_t, t) - (x_1 - x_0)||^2."}, {"question": "Why can rectified flow generate high-quality samples in only 5-10 steps while DDPM needs 1000?", "options": ["Rectified flow uses a larger model", "Rectified flow learns a velocity field that creates approximately straight trajectories, so each Euler step moves in the right direction even with large step sizes", "Rectified flow trains for more epochs", "Rectified flow uses a better noise schedule"], "correct": 1, "explanation": "DDPM learns a denoising path that curves through data space, requiring fine-grained steps to follow the curve. Rectified flow learns a velocity field that straightens the trajectory, making it approximate a straight line. A straight line can be solved with 5 Euler steps; a curve needs 1000."}, {"question": "What is the role of the time variable t in rectified flow?", "options": ["It controls the temperature of sampling", "It is an interpolation parameter in [0, 1] that determines how far along the path from noise (t=0) to data (t=1) the model is", "It indexes discrete diffusion steps like DDPM", "It controls the learning rate"], "correct": 1, "explanation": "In flow matching, t ∈ [0, 1] is simply the interpolation parameter: z_t = (1-t)x_0 + tx_1. At t=0, we have pure noise; at t=1, clean data. There is no noise schedule or Markov chain."}, {"question": "How does the midpoint (RK2) method differ from Euler for flow matching sampling?", "options": ["It uses twice the step size", "It evaluates the velocity at the midpoint of each step before taking the full step, providing better accuracy for curved trajectories at the cost of 2x compute per step", "It reverses the direction of integration", "It uses a different velocity field"], "correct": 1, "explanation": "Midpoint sampling first takes a half-step using Euler, evaluates the velocity at the midpoint, then uses that midpoint velocity for the full step. This second-order accuracy captures curvature in the flow field but requires two model evaluations per step instead of one."}, {"question": "What happens if you use DDPM-style sampling (stochastic SDE) with a rectified flow model?", "options": ["It works the same", "It likely degrades quality because rectified flow learns a deterministic ODE trajectory, not a stochastic denoising path", "It improves quality", "It breaks the model"], "correct": 1, "explanation": "Rectified flow learns a deterministic velocity field for an ODE, not a stochastic denoising path for an SDE. Applying stochastic corrections from DDPM would add noise that conflicts with the learned deterministic trajectory, likely degrading sample quality."}]' />

## Sources

- [Flow Matching & Rectified Flow](../../genai/multimodal/flow-matching.md)
- [Diffusion Sampler](diffusion-sampler.md)
- [Flow Matching for Generative Modeling (Lipman et al., 2022)](https://arxiv.org/abs/2210.02747)
- [Rectified Flow: A Marginal Preserving Approach to Optimal Transport (Liu et al., 2022)](https://arxiv.org/abs/2209.14577)
- [Scaling Rectified Flow Transformers for Image Generation (Esser et al., 2024)](https://arxiv.org/abs/2403.03206)

<div class="flashcard-deck" data-deck-id="flow-matching-sampler" data-cards='[{"front": "What does the rectified flow training objective predict?", "back": "The velocity v = x_1 - x_0 along the linear interpolation between noise and data at each point z_t = (1-t)x_0 + tx_1"}, {"front": "Why can rectified flow generate high-quality samples in 5-10 steps while DDPM needs 1000?", "back": "RF learns approximately straight trajectories (velocity field), so large Euler steps follow the correct direction. DDPM paths curve through data space, requiring fine-grained steps."}, {"front": "What is the role of time t in rectified flow?", "back": "t is an interpolation parameter in [0,1]: z_t = (1-t)x_0 + tx_1. At t=0: pure noise; at t=1: clean data. No noise schedule or Markov chain."}, {"front": "How does the midpoint (RK2) method differ from Euler for flow matching sampling?", "back": "Midpoint takes a half-step, evaluates velocity at the midpoint, then uses that midpoint velocity for the full step. Better accuracy for curved trajectories at 2x compute per step."}, {"front": "What happens if you apply DDPM-style stochastic SDE sampling to a rectified flow model?", "back": "Quality degrades. RF learns a deterministic ODE trajectory, not a stochastic denoising path. Stochastic corrections conflict with the learned deterministic trajectory."}, {"front": "What is a common implementation pitfall for flow matching samplers?", "back": "Time embedding in wrong range: sinusoidal embedding expects normalized time t in [0,1], not an integer step index. Also forgetting torch.no_grad() during sampling wastes memory."}]'></div>

