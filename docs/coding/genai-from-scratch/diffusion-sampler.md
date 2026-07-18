---
title: "Diffusion Sampler from Scratch"
tags:
  - coding
  - genai-from-scratch
  - diffusion-models
  - ddpm
  - ddim
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Diffusion Sampler from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Diffusion Models](../../genai/multimodal/diffusion-models.md)

## TL;DR

We implement DDPM (Denoising Diffusion Probabilistic Models) training with a cosine noise schedule and both DDPM and DDIM sampling on 2-D toy data (Swiss roll). DDPM requires many steps; DDIM achieves comparable quality in fewer steps by making the process deterministic.

## Architecture

```mermaid
flowchart LR
    Data["Data x₀"] --> Forward["Forward:<br>Add Noise T Steps"]
    Forward --> Noise["Pure Noise x_T"]
    Noise --> Reverse["Reverse:<br>Denoise Network"]
    Reverse --> Denoised["Denoised x₀"]
    subgraph DDIM
        Reverse -->|Skip Steps| Fast["Fewer Steps"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Intuition

A diffusion model learns to reverse a gradual noising process. Forward: add Gaussian noise over $T$ steps until the data becomes pure noise. Reverse: learn a neural network to denoise one step at a time. At generation time, start from noise and iteratively denoise.

DDIM reinterprets the reverse process as a non-Markovian deterministic mapping, allowing you to skip steps — e.g., generate in 50 steps instead of 1000.

## Key Equations

### Forward Process (DDPM)

The forward process gradually adds noise to data. At any timestep $t$, sample the noisy data directly:

$$q(x_t | x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) I)$$


where $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$ and $\alpha_s = 1 - \beta_s$.

???+ eli5 "🧸 Explain Like I'm 5"
    The forward process can add any chosen amount of noise to an image in a single leap. Drop a clean photo **x_0** into murkier and murkier water: at step **t = 0** the water is clear and **x_0** is untouched. Each step stirs in more noise controlled by **ᾱ_t** — the running product of all noise-retention factors up to step **t** — so after **t** steps the noisy result **x_t** is a blend: the clean image **x_0** scaled by **√ᾱ_t** plus a fresh Gaussian noise sample **ε** scaled by **√(1 − ᾱ_t)**. When **ᾱ_t** reaches zero, only noise remains. Because the formula gives **x_t** at any **t** directly from **x_0** and **ε**, you can jump straight there without simulating every step in between. During training you pick a random **t**, mix **x_0** and **ε** that way, and ask the model to recover the noise **ε** you stirred in.

### Cosine Schedule

The cosine schedule controls how noise accumulates over time. Define $\bar{\alpha}_t$ as:

$$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \quad f(t) = \cos\left(\frac{t/T + s}{1 + s} \cdot \frac{\pi}{2}\right)^2$$


This schedule anneals $\bar{\alpha}_t$ smoothly to zero, avoiding abrupt jumps in noise level.

### Training Objective (Noise Prediction)

The model learns to predict the noise added at each timestep. Minimize the mean squared error between predicted and true noise:

$$\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$


This is a simple denoising objective — predict the noise, not the clean image.

???+ eli5 "🧸 Explain Like I'm 5"
    Training simply teaches the model to guess what noise was added. You feed it a noisy picture **x_t** and the timestep **t**, and it predicts the noise **ε_θ(x_t, t)**. You then compare that guess to the real noise **ε** you stirred in, square the gap, and average over many examples — that average is the loss **L**, a plain mean-squared error on the noise. Predicting the noise rather than the clean image is mathematically equivalent but more numerically stable, so the model learns to see through the murk at every level of noisiness.

### DDPM Sampling

DDPM reverses the noising process step by step. At each step, remove a small amount of predicted noise:

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}} \epsilon_\theta(x_t, t)\right) + \sigma_t z$$


Each step removes predicted noise, then re-adds a small amount of randomness for variety.

???+ eli5 "🧸 Explain Like I'm 5"
    Sampling reverses the noising: start from pure noise and clean it one step at a time. Each step computes **x_{t-1}** from the current noisy image **x_t**: subtract the predicted noise **ε_θ(x_t, t)** scaled by **(1 − α_t) / √(1 − ᾱ_t)**, then divide the whole thing by **√α_t** to undo the forward noise level. After this denoising step, add back a tiny pinch of fresh randomness **σ_t · z** so different runs don't all look identical. You repeat this from **t = T** down to **t = 1**, where **σ_1 = 0** so no randomness is added and the result is fixed. Bit by bit, a coherent image emerges from static.

### DDIM Sampling

DDIM reformulates the reverse step as a deterministic mapping, enabling timestep skipping:

$$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1}} \cdot \epsilon_\theta(x_t, t)$$


where $\hat{x}_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t} \cdot \epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}$.

???+ eli5 "🧸 Explain Like I'm 5"
    DDIM skips most of those cleaning steps and still yields a good image. Instead of peeling one layer at a time, it first estimates the fully clean image **x̂_0** by inverting the forward process: **x̂_0 = (x_t − √(1 − ᾱ_t) · ε_θ(x_t, t)) / √ᾱ_t** — strip the predicted noise **ε_θ(x_t, t)** out of the current noisy image **x_t**. Then the next step **x_{t-1}** blends a share **√ᾱ_{t-1}** of that clean estimate **x̂_0** with a share **√(1 − ᾱ_{t-1})** of **ε_θ(x_t, t)** — no fresh randomness added, so the same starting noise always gives the same image. You can also jump from **t = 1000** to **t = 950** to **t = 900**, skipping steps to make generation 10–20× faster while keeping quality.

=== "Full Implementation"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math
    
    
    def cosine_schedule(T: int, s: float = 0.008) -> torch.Tensor:
        """
        Cosine noise schedule for DDPM.
    
        Returns alpha_bar (cumulative product of (1-beta)) for timesteps 0..T.
    
        The cosine schedule avoids the rapid noise increase at the end
        that the linear schedule suffers from.
        """
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = f / f[0]
        # Ensure alpha_bar is monotonically decreasing and in (0, 1)
        alpha_bar = torch.clamp(alpha_bar, min=0.0, max=1.0 - 1e-8)
        return alpha_bar.float()
    
    
    def linear_schedule(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
        """Linear noise schedule (original DDPM)."""
        betas = torch.linspace(beta_start, beta_end, T)
        alphas = 1 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        return torch.cat([torch.tensor([1.0]), alpha_bar])  # alpha_bar[0] = 1
    
    
    class DenoiseNet(nn.Module):
        """
        Small MLP for denoising 2-D data.
    
        Input: (x, y, t) → output: predicted noise (ε).
    
        In practice this would be a U-Net for images, but for 2-D toy data
        a simple MLP suffices.
        """
    
        def __init__(self, hidden_dim: int = 128, time_embed_dim: int = 32):
            super().__init__()
            self.time_embed_dim = time_embed_dim
    
            # Time embedding: sinusoidal
            self.time_mlp = nn.Sequential(
                nn.Linear(time_embed_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
    
            # Main network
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
            """Sinusoidal positional embedding for timestep."""
            half_dim = self.time_embed_dim // 2
            emb = math.log(10000) / (half_dim - 1)
            emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
            emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
            return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    
        def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            x : (B, 2) — noisy data
            t : (B,) — timestep indices
    
            Returns
            -------
            noise_pred : (B, 2) — predicted noise
            """
            t_emb = self.sinusoidal_embedding(t)  # (B, time_embed_dim)
            t_emb = self.time_mlp(t_emb)          # (B, hidden_dim)
            h = torch.cat([x, t_emb], dim=1)      # (B, 2 + hidden_dim)
            return self.net(h)
    
    
    class DiffusionModel:
        """
        DDPM/DDIM diffusion model for 2-D data.
    
        Parameters
        ----------
        T : int — number of diffusion steps
        schedule : str — 'cosine' or 'linear'
        """
    
        def __init__(self, T: int = 1000, schedule: str = "cosine"):
            self.T = T
            if schedule == "cosine":
                self.alpha_bar = cosine_schedule(T)
            else:
                self.alpha_bar = linear_schedule(T)
    
            self.alpha = self.alpha_bar[1:] / self.alpha_bar[:-1]
            self.sigma = torch.sqrt(1 - self.alpha)
    
        def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
            """
            Sample from q(x_t | x_0) — the forward diffusion process.
    
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
            """
            if noise is None:
                noise = torch.randn_like(x0)
    
            alpha_bar_t = self.alpha_bar[t].unsqueeze(1)  # (B, 1)
            return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * noise
    
        def training_loss(self, model: DenoiseNet, x0: torch.Tensor) -> torch.Tensor:
            """
            Compute the DDPM training loss (noise prediction).
    
            1. Sample random timestep t for each sample
            2. Add noise to get x_t
            3. Predict noise with model
            4. MSE between predicted and actual noise
            """
            B = x0.size(0)
            device = x0.device
    
            # Random timesteps
            t = torch.randint(1, self.T + 1, (B,), device=device)
    
            # Sample noise
            noise = torch.randn_like(x0)
    
            # Forward diffusion
            x_t = self.q_sample(x0, t, noise)
    
            # Predict noise
            noise_pred = model(x_t, t)
    
            # MSE loss
            return F.mse_loss(noise_pred, noise)
    
        @torch.no_grad()
        def ddpm_sample(
            self, model: DenoiseNet, n_samples: int, device: torch.device = None
        ) -> torch.Tensor:
            """
            DDPM sampling: iterate from t=T to t=1.
    
            x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta) + sigma_t * z
            """
            if device is None:
                device = next(model.parameters()).device
    
            # Start from pure noise
            x = torch.randn(n_samples, 2, device=device)
    
            for t_val in reversed(range(1, self.T + 1)):
                t = torch.full((n_samples,), t_val, device=device, dtype=torch.long)
    
                eps_pred = model(x, t)
    
                alpha_t = self.alpha[t_val - 1]
                alpha_bar_t = self.alpha_bar[t_val]
                alpha_bar_prev = self.alpha_bar[t_val - 1]
                sigma_t = self.sigma[t_val - 1]
    
                # Mean of x_{t-1}
                mean = (1 / torch.sqrt(alpha_t)) * (
                    x - (1 - alpha_t) / torch.sqrt(1 - alpha_bar_t) * eps_pred
                )
    
                # Add noise (except at t=1, where sigma=0 for deterministic endpoint)
                if t_val > 1:
                    z = torch.randn_like(x)
                    x = mean + sigma_t * z
                else:
                    x = mean
    
            return x
    
        @torch.no_grad()
        def ddim_sample(
            self,
            model: DenoiseNet,
            n_samples: int,
            n_steps: int = 50,
            device: torch.device = None,
            eta: float = 0.0,
        ) -> torch.Tensor:
            """
            DDIM sampling: deterministic (eta=0) or stochastic (eta>0).
    
            Uses a subsequence of timesteps to reduce the number of steps.
    
            x_{t-1} = sqrt(alpha_bar_{t-1}) * x_0_pred + sqrt(1 - alpha_bar_{t-1}) * eps_pred
    
            Parameters
            ----------
            n_steps : number of sampling steps (can be << T)
            eta : controls stochasticity (0=deterministic, 1=DDPM)
            """
            if device is None:
                device = next(model.parameters()).device
    
            # Subsample timesteps
            step_size = self.T // n_steps
            timesteps = list(range(1, self.T + 1, step_size))[:n_steps]
            timesteps = list(reversed(timesteps))
    
            x = torch.randn(n_samples, 2, device=device)
    
            for i, t_val in enumerate(timesteps):
                t = torch.full((n_samples,), t_val, device=device, dtype=torch.long)
    
                eps_pred = model(x, t)
    
                alpha_bar_t = self.alpha_bar[t_val]
    
                # Predict x_0
                x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)
                # Clamp to prevent explosion
                x0_pred = torch.clamp(x0_pred, -3.0, 3.0)
    
                if i < len(timesteps) - 1:
                    t_prev = timesteps[i + 1]
                else:
                    t_prev = 0
    
                alpha_bar_prev = self.alpha_bar[t_prev]
    
                # DDIM update
                sigma = eta * torch.sqrt(
                    (1 - alpha_bar_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_prev)
                )
    
                mean = (
                    torch.sqrt(alpha_bar_prev) * x0_pred
                    + torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps_pred
                )
    
                if t_prev > 0 and eta > 0:
                    z = torch.randn_like(x)
                    x = mean + sigma * z
                else:
                    x = mean
    
            return x
    
    
    def generate_swiss_roll(n: int = 1000) -> torch.Tensor:
        """Generate 2-D Swiss roll dataset."""
        t = 1.5 * math.pi * (1 + 2 * torch.rand(n))
        x = t * torch.cos(t)
        y = t * torch.sin(t)
        return torch.stack([x, y], dim=1) / 10  # scale down
    
    
    def train_diffusion_model():
        """Train a diffusion model on Swiss roll data."""
        torch.manual_seed(42)
    
        # Generate data
        data = generate_swiss_roll(2000)
    
        # Create model
        net = DenoiseNet(hidden_dim=128, time_embed_dim=32)
        diffusion = DiffusionModel(T=200, schedule="cosine")
    
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    
        batch_size = 128
        epochs = 200
    
        for epoch in range(epochs):
            # Shuffle
            perm = torch.randperm(len(data))
            data_shuffled = data[perm]
    
            epoch_loss = 0
            n_batches = 0
    
            for i in range(0, len(data), batch_size):
                batch = data_shuffled[i : i + batch_size]
                loss = diffusion.training_loss(net, batch)
    
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    
                epoch_loss += loss.item()
                n_batches += 1
    
            if (epoch + 1) % 50 == 0:
                print(f"Epoch {epoch + 1}/{epochs} -- loss: {epoch_loss / n_batches:.4f}")
    
        return net, diffusion
    
    
    def compare_ddpm_ddim():
        """Compare DDPM (1000 steps) vs DDIM (50 steps) sampling."""
        torch.manual_seed(42)
    
        # Train
        print("Training diffusion model...")
        net, diffusion = train_diffusion_model()
    
        # DDPM sampling (full 200 steps)
        print("\nDDPM sampling (200 steps)...")
        ddpm_samples = diffusion.ddpm_sample(net, n_samples=500)
        print(f"  DDPM samples: mean={ddpm_samples.mean(0).tolist()}, std={ddpm_samples.std(0).tolist()}")
    
        # DDIM sampling (20 steps)
        print("\nDDIM sampling (20 steps)...")
        ddim_samples = diffusion.ddim_sample(net, n_samples=500, n_steps=20, eta=0.0)
        print(f"  DDIM samples: mean={ddim_samples.mean(0).tolist()}, std={ddim_samples.std(0).tolist()}")
    
        # DDIM sampling (10 steps)
        print("\nDDIM sampling (10 steps)...")
        ddim_samples_10 = diffusion.ddim_sample(net, n_samples=500, n_steps=10, eta=0.0)
        print(f"  DDIM-10 samples: mean={ddim_samples_10.mean(0).tolist()}, std={ddim_samples_10.std(0).tolist()}")
    
        return ddpm_samples, ddim_samples, ddim_samples_10
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_cosine_schedule():
        """Cosine schedule should start at 1 and decrease monotonically."""
        alpha_bar = cosine_schedule(1000)
    
        assert alpha_bar[0] > 0.99, f"alpha_bar[0] should be ~1: {alpha_bar[0]}"
        assert alpha_bar[-1] < 0.01, f"alpha_bar[-1] should be ~0: {alpha_bar[-1]}"
        # Monotonically decreasing
        diffs = alpha_bar[1:] - alpha_bar[:-1]
        assert (diffs <= 0).all(), "Schedule should be monotonically decreasing"
        print(f"PASS: cosine schedule (start={alpha_bar[0]:.4f}, end={alpha_bar[-1]:.4f})")
    
    
    def test_q_sample():
        """At t=0, q_sample should return x0. At t=T, should return ~noise."""
        torch.manual_seed(42)
        diffusion = DiffusionModel(T=1000, schedule="cosine")
        x0 = torch.randn(10, 2)
    
        # t=0 → no noise
        x_at_0 = diffusion.q_sample(x0, torch.zeros(10, dtype=torch.long))
        torch.testing.assert_close(x_at_0, x0, atol=1e-5, rtol=1e-5)
    
        # t=T → mostly noise
        x_at_T = diffusion.q_sample(x0, torch.full((10,), 1000, dtype=torch.long))
        noise_ratio = x_at_T.std() / x0.std()
        assert noise_ratio > 5, f"At t=T, should be mostly noise: ratio={noise_ratio:.2f}"
        print(f"PASS: q_sample (t=0 matches x0, t=T noise_ratio={noise_ratio:.2f})")
    
    
    def test_training_loss_finite():
        """Training loss should be finite and have gradients."""
        torch.manual_seed(42)
        net = DenoiseNet(hidden_dim=32)
        diffusion = DiffusionModel(T=100, schedule="cosine")
        x0 = torch.randn(8, 2)
    
        loss = diffusion.training_loss(net, x0)
    
        assert torch.isfinite(loss), f"Loss should be finite: {loss}"
        assert loss.requires_grad, "Loss should have gradients"
        loss.backward()
        print(f"PASS: training loss = {loss.item():.4f}")
    
    
    def test_ddpm_sample_shape():
        """DDPM sampling should produce correct shape."""
        torch.manual_seed(42)
        net = DenoiseNet(hidden_dim=32)
        diffusion = DiffusionModel(T=10, schedule="cosine")  # small T for speed
    
        samples = diffusion.ddpm_sample(net, n_samples=5, device=torch.device("cpu"))
    
        assert samples.shape == (5, 2), f"Expected (5, 2), got {samples.shape}"
        assert torch.isfinite(samples).all(), "Samples should be finite"
        print(f"PASS: DDPM sample shape {samples.shape}")
    
    
    def test_ddim_sample_shape():
        """DDIM sampling should produce correct shape."""
        torch.manual_seed(42)
        net = DenoiseNet(hidden_dim=32)
        diffusion = DiffusionModel(T=100, schedule="cosine")
    
        samples = diffusion.ddim_sample(net, n_samples=5, n_steps=5, device=torch.device("cpu"))
    
        assert samples.shape == (5, 2), f"Expected (5, 2), got {samples.shape}"
        assert torch.isfinite(samples).all(), "Samples should be finite"
        print(f"PASS: DDIM sample shape {samples.shape}")
    
    
    def test_ddim_fewer_steps():
        """DDIM with fewer steps should still produce valid samples."""
        torch.manual_seed(42)
        net = DenoiseNet(hidden_dim=64)
        diffusion = DiffusionModel(T=100, schedule="cosine")
    
        # Quick train
        data = torch.randn(100, 2)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(20):
            loss = diffusion.training_loss(net, data)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
        # Sample with different step counts
        for n_steps in [100, 50, 20, 10]:
            samples = diffusion.ddim_sample(net, n_samples=20, n_steps=n_steps)
            assert torch.isfinite(samples).all(), f"DDIM-{n_steps} produced non-finite samples"
            print(f"  DDIM-{n_steps}: mean={samples.mean(0).tolist()}, std={samples.std(0).tolist()}")
    
        print("PASS: DDIM with fewer steps")
    
    
    def test_deterministic_ddim():
        """DDIM with eta=0 should produce identical samples for same seed."""
        torch.manual_seed(42)
        net = DenoiseNet(hidden_dim=32)
        diffusion = DiffusionModel(T=50, schedule="cosine")
    
        # Sample twice with same seed
        torch.manual_seed(123)
        samples1 = diffusion.ddim_sample(net, n_samples=10, n_steps=10, eta=0.0)
    
        torch.manual_seed(123)
        samples2 = diffusion.ddim_sample(net, n_samples=10, n_steps=10, eta=0.0)
    
        torch.testing.assert_close(samples1, samples2, atol=1e-5, rtol=1e-5)
        print("PASS: DDIM deterministic (eta=0)")
    
    
    if __name__ == "__main__":
        test_cosine_schedule()
        test_q_sample()
        test_training_loss_finite()
        test_ddpm_sample_shape()
        test_ddim_sample_shape()
        test_ddim_fewer_steps()
        test_deterministic_ddim()
    
        print("\n=== DDPM vs DDIM Comparison ===")
        compare_ddpm_ddim()
    
        print("\nAll diffusion sampler tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. Noise Schedule

    The cosine schedule $\bar{\alpha}_t = \cos^2\left(\frac{t/T + s}{1+s} \cdot \frac{\pi}{2}\right)$ is smoother than the linear schedule. It avoids the rapid noise increase at the end of the linear schedule, which destroys signal too quickly. The parameter $s$ (default 0.008) prevents $\bar{\alpha}_T$ from being exactly zero.

    ```python
    def cosine_schedule(T: int, s: float = 0.008) -> torch.Tensor:
        """
        Cosine noise schedule for DDPM.
        Returns alpha_bar (cumulative product of (1-beta)) for timesteps 0..T.
        The cosine schedule avoids the rapid noise increase at the end
        that the linear schedule suffers from.
        """
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = f / f[0]
        # Ensure alpha_bar is monotonically decreasing and in (0, 1)
        alpha_bar = torch.clamp(alpha_bar, min=0.0, max=1.0 - 1e-8)
        return alpha_bar.float()
    ```

    ### 2. Forward Diffusion

    $q(x_t | x_0) = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$ is a closed-form way to sample at any timestep without iterating. During training, use this to randomly sample $t$ for each batch element.

    ```python
        def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            x : (B, 2) — noisy data
            t : (B,) — timestep indices
            Returns
            -------
            noise_pred : (B, 2) — predicted noise
            """
            t_emb = self.sinusoidal_embedding(t)  # (B, time_embed_dim)
            t_emb = self.time_mlp(t_emb)          # (B, hidden_dim)
            h = torch.cat([x, t_emb], dim=1)      # (B, 2 + hidden_dim)
            return self.net(h)
    ```

    ### 3. Training (Noise Prediction)

    The model predicts the noise $\epsilon$ that was added. The loss is simply $\|\epsilon - \epsilon_\theta(x_t, t)\|^2$. This is equivalent to predicting $x_0$ but is more numerically stable.

    ```python
        def training_loss(self, model: DenoiseNet, x0: torch.Tensor) -> torch.Tensor:
            """
            Compute the DDPM training loss (noise prediction).
            1. Sample random timestep t for each sample
            2. Add noise to get x_t
            3. Predict noise with model
            4. MSE between predicted and actual noise
            """
            B = x0.size(0)
            device = x0.device
            # Random timesteps
            t = torch.randint(1, self.T + 1, (B,), device=device)
            # Sample noise
            noise = torch.randn_like(x0)
            # Forward diffusion
            x_t = self.q_sample(x0, t, noise)
            # Predict noise
            noise_pred = model(x_t, t)
            # MSE loss
            return F.mse_loss(noise_pred, noise)
        @torch.no_grad()
    ```

    ### 4. DDPM Sampling

    Iterates from $t=T$ to $t=1$, removing a little noise at each step. Compute the mean from the predicted noise and add Gaussian noise (except at the final step). This is stochastic — running twice gives different samples.

    ```python
        def ddpm_sample(
            self, model: DenoiseNet, n_samples: int, device: torch.device = None
        ) -> torch.Tensor:
            """
            DDPM sampling: iterate from t=T to t=1.
            x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta) + sigma_t * z
            """
            if device is None:
                device = next(model.parameters()).device
            # Start from pure noise
            x = torch.randn(n_samples, 2, device=device)
            for t_val in reversed(range(1, self.T + 1)):
                t = torch.full((n_samples,), t_val, device=device, dtype=torch.long)
                eps_pred = model(x, t)
                alpha_t = self.alpha[t_val - 1]
                alpha_bar_t = self.alpha_bar[t_val]
                alpha_bar_prev = self.alpha_bar[t_val - 1]
                sigma_t = self.sigma[t_val - 1]
                # Mean of x_{t-1}
                mean = (1 / torch.sqrt(alpha_t)) * (
                    x - (1 - alpha_t) / torch.sqrt(1 - alpha_bar_t) * eps_pred
                )
                # Add noise (except at t=1, where sigma=0 for deterministic endpoint)
                if t_val > 1:
                    z = torch.randn_like(x)
                    x = mean + sigma_t * z
                else:
                    x = mean
            return x
        @torch.no_grad()
    ```

    ### 5. DDIM Sampling

    DDIM rewrites the reverse process as:

    $$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \hat{x}_0 + \sqrt{1-\bar{\alpha}_{t-1}} \cdot \hat{\epsilon}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        DDIM's reverse step makes the prediction explicit: given the current noisy image x_t, the model predicts the clean image x̂_0. Then x_{t-1} is a specific blend — sqrt(ᾱ_{t-1}) of the predicted clean image plus sqrt(1−ᾱ_{t-1}) of the predicted noise direction ε̂. The two terms are chosen so x_{t-1} has exactly the right noise level for timestep t-1. Crucially, with η=0 this is fully deterministic: the same x_t always gives the same x_{t-1}, so you can reproduce samples or do exact interpolation. Determinism also enables timestep skipping — jump from t=1000 to t=800 to t=600, skipping hundreds of steps while still landing on a clean image.

    This is deterministic when $\eta=0$, meaning you can use the same noise to get the same sample. More importantly, you can skip timesteps — use every 20th timestep instead of all 1000.

    ```python
        def ddim_sample(
            self,
            model: DenoiseNet,
            n_samples: int,
            n_steps: int = 50,
            device: torch.device = None,
            eta: float = 0.0,
        ) -> torch.Tensor:
            """
            DDIM sampling: deterministic (eta=0) or stochastic (eta>0).
            Uses a subsequence of timesteps to reduce the number of steps.
            x_{t-1} = sqrt(alpha_bar_{t-1}) * x_0_pred + sqrt(1 - alpha_bar_{t-1}) * eps_pred
            Parameters
            ----------
            n_steps : number of sampling steps (can be << T)
            eta : controls stochasticity (0=deterministic, 1=DDPM)
            """
            if device is None:
                device = next(model.parameters()).device
            # Subsample timesteps
            step_size = self.T // n_steps
            timesteps = list(range(1, self.T + 1, step_size))[:n_steps]
            timesteps = list(reversed(timesteps))
            x = torch.randn(n_samples, 2, device=device)
            for i, t_val in enumerate(timesteps):
                t = torch.full((n_samples,), t_val, device=device, dtype=torch.long)
                eps_pred = model(x, t)
                alpha_bar_t = self.alpha_bar[t_val]
                # Predict x_0
                x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)
                # Clamp to prevent explosion
                x0_pred = torch.clamp(x0_pred, -3.0, 3.0)
                if i < len(timesteps) - 1:
                    t_prev = timesteps[i + 1]
                else:
                    t_prev = 0
                alpha_bar_prev = self.alpha_bar[t_prev]
                # DDIM update
                sigma = eta * torch.sqrt(
                    (1 - alpha_bar_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_prev)
                )
                mean = (
                    torch.sqrt(alpha_bar_prev) * x0_pred
                    + torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps_pred
                )
                if t_prev > 0 and eta > 0:
                    z = torch.randn_like(x)
                    x = mean + sigma * z
                else:
                    x = mean
            return x
    ```

    ### 6. DDPM vs DDIM

    | Aspect | DDPM | DDIM |
    |--------|------|------|
    | Steps needed | $T$ (e.g., 1000) | $T/n$ (e.g., 50) |
    | Stochastic | Yes | Optional ($\eta$ parameter) |
    | Deterministic | No | Yes (when $\eta=0$) |
    | Quality | Best (full steps) | Comparable (with enough steps) |
    | Speed | Slow | 10-20x faster |

    ```python
        def ddpm_sample(
            self, model: DenoiseNet, n_samples: int, device: torch.device = None
        ) -> torch.Tensor:
            """
            DDPM sampling: iterate from t=T to t=1.
            x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta) + sigma_t * z
            """
            if device is None:
                device = next(model.parameters()).device
            # Start from pure noise
            x = torch.randn(n_samples, 2, device=device)
            for t_val in reversed(range(1, self.T + 1)):
                t = torch.full((n_samples,), t_val, device=device, dtype=torch.long)
                eps_pred = model(x, t)
                alpha_t = self.alpha[t_val - 1]
                alpha_bar_t = self.alpha_bar[t_val]
                alpha_bar_prev = self.alpha_bar[t_val - 1]
                sigma_t = self.sigma[t_val - 1]
                # Mean of x_{t-1}
                mean = (1 / torch.sqrt(alpha_t)) * (
                    x - (1 - alpha_t) / torch.sqrt(1 - alpha_bar_t) * eps_pred
                )
                # Add noise (except at t=1, where sigma=0 for deterministic endpoint)
                if t_val > 1:
                    z = torch.randn_like(x)
                    x = mean + sigma_t * z
                else:
                    x = mean
            return x
        @torch.no_grad()
    ```

    ### 7. Flow Matching (Pointer)

    Flow matching is a newer alternative that learns a velocity field $v_\theta(x_t, t)$ instead of noise. The ODE $dx = v_\theta(x_t, t) dt$ maps noise to data. Advantages: simpler theory, fewer hyperparameters, and often faster training convergence. The sampling process is an ODE solve rather than a stochastic differential equation.



## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Training step | $O(B \cdot d \cdot h)$ | $O(B \cdot d)$ |
| DDPM sampling | $O(T \cdot d \cdot h)$ | $O(d)$ |
| DDIM sampling | $O(S \cdot d \cdot h)$ where $S \ll T$ | $O(d)$ |

DDIM with $S=50$ steps is 20x faster than DDPM with $T=1000$.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - DDPM learns to predict noise added at each timestep; the loss is MSE on the noise
    - The cosine schedule is preferred over linear — it preserves signal longer
    - DDIM makes sampling deterministic and allows skipping steps
    - DDIM with $\eta=0$ gives the same sample every time (same initial noise)
    - Flow matching is the modern alternative — learns a velocity field instead of noise
    - The forward process has a closed-form: sample at any $t$ without iterating

**Common question phrasings:**

- "Implement a diffusion model from scratch."
- "What's the difference between DDPM and DDIM?"
- "How does the noise schedule affect training?"
- "How would you speed up diffusion sampling?"

## Common Bugs Candidates Introduce

- **Wrong alpha_bar indexing**: `alpha_bar[t]` includes the product up to $t$. Off-by-one errors are common — `alpha_bar[0]` should be 1 (no noise).
- **Adding noise at the final step**: In DDPM sampling, the final step ($t=1$) should not add noise ($\sigma_1 = 0$). Adding noise at the end corrupts the output.
- **Not clamping x_0 prediction in DDIM**: The predicted $\hat{x}_0$ can explode if $\bar{\alpha}_t$ is very small. Always clamp.
- **Using the wrong timestep embedding**: The timestep must be an integer index, not a float. The sinusoidal embedding expects integer positions.
- **Forgetting `torch.no_grad()` during sampling**: Sampling doesn't need gradients. Forgetting `no_grad()` wastes memory and compute.
- **DDIM with wrong step indices**: When subsampling timesteps, make sure you use the correct $\bar{\alpha}$ values for the selected timesteps, not interpolated values.

## Connections

- **Prerequisite:** [Neural Network](../../coding/implement-from-scratch/neural-network.md) — the denoiser is a neural network
- **Related:** [LoRA Layer](lora-layer.md) — LoRA fine-tunes diffusion models (Stable Diffusion)
- **Next:** [Vector Search](vector-search.md) — diffusion-generated embeddings for retrieval

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the cosine schedule preferred over the linear schedule for DDPM?", "options": ["It is faster to compute", "It avoids rapid noise increase at the end, preserving data signal longer and improving training stability", "It uses less memory", "It produces more diverse samples"], "correct": 1, "explanation": "The linear schedule increases noise rapidly at the end, destroying the data signal too quickly. The cosine schedule is smoother, giving the model more time to learn to denoise at intermediate noise levels. This leads to better sample quality."}, {"question": "How does DDIM achieve faster sampling than DDPM?", "options": ["By using a smaller model", "By making the reverse process deterministic (eta=0), allowing timestep skipping — e.g., 50 steps instead of 1000", "By using a different loss function", "By training for more epochs"], "correct": 1, "explanation": "DDIM reinterprets the reverse process as a non-Markovian deterministic mapping. With eta=0, the same noise always produces the same sample, and you can use a subsequence of timesteps (e.g., every 20th step). This gives 20x speedup with minimal quality loss."}, {"question": "What does the DDPM training loss compute?", "options": ["The difference between the generated and real data", "The MSE between the predicted noise and the actual noise added during forward diffusion", "The KL divergence between the model and data distributions", "The reconstruction error of the input"], "correct": 1, "explanation": "DDPM trains a noise predictor epsilon_theta(x_t, t) to predict the noise epsilon that was added to create x_t from x_0. The loss is simply ||epsilon - epsilon_theta(x_t, t)||^2. This is equivalent to learning to denoise at each timestep."}, {"question": "What is the role of eta in DDIM sampling?", "options": ["It controls the learning rate", "It controls stochasticity: eta=0 is deterministic, eta=1 recovers DDPM behavior", "It sets the number of sampling steps", "It controls the noise schedule"], "correct": 1, "explanation": "The eta parameter interpolates between deterministic DDIM (eta=0) and stochastic DDPM (eta=1). With eta=0, the same initial noise always produces the same sample. With eta>0, noise is added at each step, introducing randomness."}]'></div>

<div class="flashcard-deck" data-deck-id="diffusion-sampler" data-cards='[{"front": "Why is the cosine schedule preferred over the linear schedule for DDPM?", "back": "It avoids rapid noise increase at the end, preserving data signal longer and improving training stability by giving the model more time to learn intermediate noise levels."}, {"front": "How does DDIM achieve faster sampling than DDPM?", "back": "By making the reverse process deterministic (eta=0), allowing timestep skipping. For example, 50 steps instead of 1000 gives 20x speedup with minimal quality loss."}, {"front": "What does the DDPM training loss compute?", "back": "The MSE between the predicted noise and the actual noise added during forward diffusion: ||epsilon - epsilon_theta(x_t, t)||^2."}, {"front": "What is the role of eta in DDIM sampling?", "back": "Eta controls stochasticity. eta=0 is fully deterministic (same noise always gives same sample). eta=1 recovers DDPM behavior (stochastic)."}, {"front": "What does q_sample compute in the forward diffusion process?", "back": "x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon, a closed-form way to sample noisy data at any timestep without iterating."}, {"front": "What is a common bug in DDPM sampling at the final step?", "back": "Adding noise at t=1 (the final step). sigma_1 should be 0, so no noise is added. Adding noise at the end corrupts the output."}, {"front": "What is flow matching and how does it differ from DDPM?", "back": "Flow matching learns a velocity field v_theta(x_t, t) instead of noise. The ODE dx = v_theta(x_t, t) dt maps noise to data. Simpler theory, fewer hyperparameters, faster convergence."}]'></div>

