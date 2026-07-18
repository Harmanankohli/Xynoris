---
title: "Generative Adversarial Networks"
tags:
  - deep-learning
  - architectures
  - gans
  - generative-models
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Generative Adversarial Networks

Generative Adversarial Networks (GANs) pit two neural networks against each other — a generator that creates fake data and a discriminator that tries to distinguish fakes from real data. This adversarial game, when it converges, produces some of the sharpest generative outputs in deep learning.

## TL;DR

**GANs** work like a forger vs. a detective. The **generator** (forger) starts with random noise and tries to create fake images that look real. The **discriminator** (detective) tries to tell real images from fakes. Both get better over time through competition. When it works, the generator produces incredibly realistic images. When it doesn't work — which is often — training collapses, gets stuck, or the generator learns to produce only a few types of outputs (called **mode collapse**). Diffusion models have mostly replaced GANs for generating images, but GANs are still used for fast image editing tasks like super-resolution.

## Intuition

Imagine a counterfeiter (generator) trying to produce fake currency and a detective (discriminator) trying to detect counterfeits. At first, the counterfeiter produces obvious fakes, and the detective easily catches them. As training progresses, the counterfeiter improves, forcing the detective to become more discerning. In the ideal equilibrium, the counterfeiter produces perfect fakes and the detective can only guess randomly (50% accuracy). The generator has then learned the true data distribution.

The challenge: this game rarely converges cleanly. The counterfeiter might find one type of bill that fools the detective and produce only that (mode collapse), or the detective becomes so good that the counterfeiter gets no useful feedback (vanishing gradients).

## How It Works

### The Minimax Objective

The GAN objective is a minimax game: the discriminator wants to maximize classification accuracy, the generator wants to minimize it. The original formulation from Goodfellow et al. (2014):

$$\min_G \max_D \; V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D(G(z)))]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    An art forger competing against an art expert. **Generator G**: Takes random noise (z) and paints fake Picassos. **Discriminator D**: Examines paintings and scores "Is this real?" from 0 to 1. D's goal: Give real paintings high scores (maximize log D(x)) and catch fakes (maximize log(1−D(G(z)))). G's goal: Make fakes so good that D(G(z))→1 (fools the expert). They train in turns: D gets better at spotting fakes, forcing G to improve. Endgame: G creates perfect fakes. D can only guess randomly (50% accuracy). At equilibrium, fake distribution = real distribution.
Read this as: the discriminator maximizes its ability to tell real from fake; the generator minimizes the discriminator's accuracy (by making $D(G(z))$ close to 1). At the Nash equilibrium, the generator has matched the data distribution perfectly, and the discriminator can only guess at 50% accuracy.

At the Nash equilibrium, $D^*(x) = \frac{1}{2}$ for all $x$ and $p_g = p_{\text{data}}$.

### Training Instabilities

```mermaid
graph TD
    A[GAN Training] --> B{Mode Collapse}
    A --> C{Vanishing Gradients}
    A --> D{Training Divergence}
    B --> B1[Generator produces few modes]
    B --> B2[Missing diversity in outputs]
    C --> C1[D becomes too strong early]
    C --> C2[G receives near-zero gradient]
    D --> D1[Loss oscillates wildly]
    D --> D2[No convergence to equilibrium]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Mode collapse**: The generator finds a small set of outputs that fool the discriminator and maps most $z$ to those outputs. The full data distribution is not captured.

**Vanishing gradients**: If $D$ is much stronger than $G$, $D(G(z)) \approx 0$ everywhere, and $\log(1 - D(G(z)))$ saturates. The generator gets no learning signal.

**Non-convergence**: Unlike supervised learning, the minimax objective has no single loss to minimize. Both networks are simultaneously changing the loss landscape for each other.

### DCGAN: Architectural Stabilization

Radford et al. (2015) established architectural guidelines that made GAN training significantly more stable:

- Replace pooling with strided convolutions (discriminator) and transposed convolutions (generator)
- Use batch normalization in both networks (except discriminator input and generator output)
- Remove fully connected hidden layers
- ReLU in generator (except output: Tanh), LeakyReLU in discriminator

```python
import torch.nn as nn

class DCGANGenerator(nn.Module):
    def __init__(self, z_dim=100, channels=1):
        super().__init__()
        self.net = nn.Sequential(
            # z -> 256 x 4 x 4
            nn.ConvTranspose2d(z_dim, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            # 256 x 4 x 4 -> 128 x 8 x 8
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # 128 x 8 x 8 -> 64 x 16 x 16
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 64 x 16 x 16 -> channels x 32 x 32
            nn.ConvTranspose2d(64, channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))
```

### WGAN-GP: Loss Redesign

The Wasserstein GAN (WGAN) replaces the JS-divergence implicit in the original loss with the Earth Mover's (Wasserstein) distance, providing smoother gradients even when distributions don't overlap:

$$\min_G \max_{D \in \mathcal{D}} \; \mathbb{E}_{x \sim p_{\text{data}}}[D(x)] - \mathbb{E}_{z \sim p(z)}[D(G(z))]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    WGAN swaps the old yes/no scores for a simpler gap measurement. The critic **D** (no longer capped at 1) assigns a real-valued score to each sample — high for real images **x ~ p_data**, low for fakes **G(z)**. The generator **G** minimizes the gap (real score minus fake score), while the critic **D** maximizes it. The constraint **D ∈ 𝒟** forces the critic to be 1-Lipschitz, meaning it can't change its score too abruptly — this gives the generator a smooth, informative gradient even when real and fake distributions don't overlap at all, which was the root cause of vanishing gradients in the original GAN.

where $\mathcal{D}$ is the set of 1-Lipschitz functions. The gradient penalty (WGAN-GP) enforces this constraint:

$$\mathcal{L}_{\text{GP}} = \lambda \; \mathbb{E}_{\hat{x}}\left[\left(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1\right)^2\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The gradient penalty is a leash that keeps the critic from cheating. **x̂** is a random point on the straight line between a real image and a fake — think of it as "somewhere in between." The penalty squares the difference between the critic's gradient magnitude **‖∇D(x̂)‖₂** and 1, then averages over many such interpolations. A gradient of exactly 1 means the critic is as steep as it's allowed to be: locally Lipschitz. The weight **λ** (typically 10) controls how hard the leash pulls — too loose and the critic blows up, too tight and it can't learn.

where $\hat{x}$ is sampled uniformly along straight lines between real and fake data points.

### StyleGAN Lineage

| Model | Key Innovation |
|-------|---------------|
| **StyleGAN** (2019) | Mapping network + AdaIN for style control at each resolution |
| **StyleGAN2** (2020) | Weight demodulation replaces AdaIN, path length regularization |
| **StyleGAN3** (2021) | Alias-free generation, better translational/rotational equivariance |

StyleGAN introduced a mapping network $f: z \to w$ that transforms the input latent into an intermediate space, then injects $w$ into the generator via adaptive instance normalization (AdaIN) at each resolution. This disentangles the latent space, allowing fine-grained control over style attributes.

### GAN vs VAE vs Diffusion

| Aspect | GAN | VAE | Diffusion |
|--------|-----|-----|-----------|
| **Training** | Adversarial (minimax) | Maximum likelihood (ELBO) | Denoising score matching |
| **Output quality** | Sharp, high-frequency detail | Blurry (pixel-wise loss) | Sharp, high-fidelity |
| **Mode coverage** | Prone to mode collapse | Good coverage | Excellent coverage |
| **Training stability** | Unstable, needs tricks | Stable | Stable |
| **Sampling speed** | Single forward pass | Single forward pass | Many steps (slow) |
| **Latent space** | Unstructured | Structured (interpretable) | No explicit latent |
| **Density estimation** | No | Yes (ELBO bound) | Yes (variational bound) |

### Where GANs Survive Today

GANs remain relevant in specific niches even as diffusion models dominate high-fidelity generation:

- **Super-resolution**: Real-ESRGAN and similar models use GAN-based architectures for fast, high-quality upscaling
- **Distillation of diffusion models**: GAN-based distillation (e.g., SDXL Turbo, SD Turbo) converts multi-step diffusion into one-step generation by training a generator to match diffusion outputs
- **Real-time applications**: When latency matters and a single forward pass is required, GANs still win
- **Image-to-image translation**: Pix2Pix, CycleGAN, and their descendants remain widely used
- **Data augmentation**: Generating synthetic training data for downstream tasks

## Key Equations

### Original GAN Loss

The minimax objective pits the generator against the discriminator.

$$V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D(G(z)))]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **V(D, G)** is the score the discriminator **D** earns. **log D(x)** adds a big reward when **D** correctly gives a high probability to real images **x** from the data. **log(1 − D(G(z)))** adds reward when **D** catches a fake — **G(z)** is the generator turning noise **z** into an image, and **D(G(z))** close to 0 means the fake was spotted. The discriminator tries to maximize **V**; the generator tries to minimize it by making **D(G(z))** close to 1. At equilibrium both terms equal log(½), and the discriminator can do no better than guessing.

In practice, the generator uses a modified loss that avoids saturation.

### Non-Saturating Generator Loss (practical replacement)

The generator loss uses the discriminator's confidence on generated samples.

$$\mathcal{L}_G = -\mathbb{E}_{z \sim p(z)}[\log D(G(z))]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The generator's report card asks how often the detective was fooled. The loss **−E[log D(G(z))]** is large when the detective is taken in — **D(G(z))** near 1 — and small when the fakes are obvious. Flipping the sign rewards deception instead of punishing it. This version sidesteps the original's vanishing-gradient trap: early on, when the detective is strong, the original **log(1 − D(G(z)))** collapses toward zero, but this version keeps a strong, useful learning signal flowing to the generator.
The original $\log(1 - D(G(z)))$ saturates when $D$ is strong. Replacing it with $-\log D(G(z))$ provides stronger gradients early in training.

### Wasserstein Distance (WGAN)

The Wasserstein distance measures the cost of transforming one distribution into another:

$$W(p_{\text{data}}, p_g) = \sup_{\|f\|_L \leq 1} \left\{ \mathbb{E}_{x \sim p_{\text{data}}}[f(x)] - \mathbb{E}_{x \sim p_g}[f(x)] \right\}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The Wasserstein distance measures the effort to reshape one pile into another. Imagine two piles of sand — one is the real data **p_data**, the other the generated data **p_g**. The distance **W** is the minimum effort to morph one pile into the other. A function **f** whose slope never exceeds 1 (1-Lipschitz) acts like a ruler scoring each pile; the gap **E[f(x)] − E[f(x)]** between those scores is how far apart the piles look through that ruler. The best ruler — the one maximizing the gap — gives the true **W**, and unlike other divergences this stays smooth and informative even when the piles barely overlap.
To enforce the Lipschitz constraint, WGAN-GP adds a gradient penalty term. This constraint ensures the critic's gradients are well-behaved. The Wasserstein distance gives stable training but requires the critic to be 1-Lipschitz.

### Gradient Penalty (WGAN-GP)

The gradient penalty enforces the Lipschitz constraint by penalizing deviations from unit gradient norm. The penalty term acts as a regularizer on the critic's parameter space. The gradient of the critic at interpolated points should have norm close to 1.

$$\mathcal{L}_{\text{GP}} = \lambda \; \mathbb{E}_{\hat{x}}\left[\left(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1\right)^2\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The critic's slope should stay gentle everywhere — no steeper than a 45-degree hill. The gradient penalty **λ E[(‖∇D(x̂)‖₂ − 1)²]** measures how much the slope at interpolated points **x̂** (blends of real and fake) drifts from exactly 1. Too steep gets penalized; too flat gets penalized too. The knob **λ** sets how hard the push is. This smoothly enforces the 1-Lipschitz rule, replacing the crude weight-clipping of the original WGAN with a clean, differentiable regularizer.
FID is the standard metric for evaluating GAN output quality.

### Fréchet Inception Distance (FID)

FID compares the statistics of real and generated image distributions in feature space. It uses the mean and covariance of Inception-v3 features.

$$\text{FID} = \|\mu_r - \mu_g\|^2 + \text{Tr}\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    FID judges fakes by comparing both their average look and their variety. To judge a forger, compare the average look of real versus fake photos — that's **‖μ_r − μ_g‖²**, the gap between their mean Inception features. But averages alone mislead; you also want the spread, captured by the covariance matrices **Σ_r** and **Σ_g**. The trace term **Tr(Σ_r + Σ_g − 2(Σ_r Σ_g)^½)** measures how different those spreads are. A low FID means the fakes match the real data in average style *and* in diversity — both central tendency and spread line up.
Lower FID = closer to real distribution. Computed on Inception-v3 features.

## Code Implementation

### Minimal GAN on 2-D Toy Data

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class Generator(nn.Module):
    def __init__(self, z_dim=2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)

# Toy data: mixture of 8 Gaussians arranged in a circle
def sample_real(batch_size):
    angles = np.random.randint(0, 8, batch_size) * (2 * np.pi / 8)
    x = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return torch.tensor(x + 0.1 * np.random.randn(batch_size, 2), dtype=torch.float32)

# Training loop
G = Generator()
D = Discriminator()
opt_G = optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
criterion = nn.BCELoss()

for step in range(10000):
    # Train discriminator
    real = sample_real(256)
    z = torch.randn(256, 2)
    fake = G(z).detach()

    loss_D = criterion(D(real), torch.ones(256, 1)) + \
             criterion(D(fake), torch.zeros(256, 1))
    opt_D.zero_grad()
    loss_D.backward()
    opt_D.step()

    # Train generator (non-saturating loss)
    z = torch.randn(256, 2)
    fake = G(z)
    loss_G = criterion(D(fake), torch.ones(256, 1))
    opt_G.zero_grad()
    loss_G.backward()
    opt_G.step()

    if step % 2000 == 0:
        print(f"Step {step}: D_loss={loss_D.item():.3f}, G_loss={loss_G.item():.3f}")
```

## Interview Angle

**What interviewers ask:**

- "GAN vs VAE — when would you use each?" — GANs when you need sharp outputs and can tolerate training instability (image generation, super-resolution). VAEs when you need a structured latent space, stable training, or density estimation. VAEs are better for representation learning; GANs for pure generation quality.
- "How do you stabilize GAN training?" — Non-saturating loss, spectral normalization or gradient penalty (WGAN-GP), progressive growing, two time-scale update rule (TTUR), minibatch discrimination, label smoothing. Architectural: batch norm, careful initialization.
- "What is mode collapse and how do you detect it?" — Generator produces limited diversity. Detect by checking output diversity across different $z$ samples, monitoring FID/IS trends, or using birthday paradox tests. Mitigate with unrolled GANs, minibatch discrimination, or WGAN loss.
- "Explain the Wasserstein distance and why it helps." — It measures the minimum "work" to transform one distribution into another. Unlike JS-divergence, it provides meaningful gradients even when distributions have disjoint support. This solves the vanishing gradient problem.
- "What is FID and why is it preferred over IS?" — FID measures the distance between real and generated distributions in feature space (mean and covariance of Inception features). IS only measures quality and diversity of generated samples without reference to real data. FID correlates better with human judgment.
- "How would you use a GAN for data augmentation?" — Train a GAN on the minority class, generate synthetic samples to balance the dataset. Critical: validate that generated samples don't introduce artifacts that hurt downstream classifier performance.
- "What happened to GANs? Why did diffusion models take over?" — Diffusion models offer better mode coverage, more stable training, and scale more predictably. GANs still win on single-step inference latency, which is why GAN-based distillation of diffusion models is an active area.

**What they look for:**

- Understanding of the minimax game and why equilibrium is hard to reach
- Knowledge of at least 2-3 stabilization techniques with reasoning
- Ability to compare GANs with VAEs and diffusion models on concrete axes
- Practical awareness: when to actually use a GAN vs alternatives

## Common Mistakes & Misconceptions

- **Using the original minimax loss in practice**: The non-saturating loss $-\log D(G(z))$ is strictly preferred. The original $\log(1 - D(G(z)))$ provides near-zero gradients when $D$ is strong.
- **Evaluating GANs by loss curves**: GAN loss is not a meaningful metric. Use FID, KID, or visual inspection. A decreasing discriminator loss may mean $D$ is memorizing, not that $G$ is improving.
- **Assuming GANs learn the full distribution**: Mode collapse is the default failure mode, not an edge case. Always check output diversity.
- **Overlooking the discriminator's role**: The discriminator is not just an obstacle — it defines the loss landscape for $G$. A too-weak $D$ gives poor gradients; a too-strong $D$ starves $G$ of signal.
- **Confusing FID with quality**: FID measures distributional distance, not per-sample quality. A model can have good FID but produce occasional terrible samples.

## Connections

- **[Autoencoders & VAEs](autoencoders-vaes.md)**: VAE-GAN hybrids combine the structured latent space of VAEs with the sharp outputs of GANs. The comparison table above contrasts the two approaches.
- **[CNNs](cnns.md)**: DCGAN and its successors are built on convolutional architectures. Transposed convolutions in the generator, strided convolutions in the discriminator.
- **[Transformers](transformers.md)**: TransGAN and ViT-based GANs replace convolutions with attention. StyleGAN-T adapts the style-based architecture for transformer generators.
- **[Regularization](../../ml-fundamentals/regularization.md)**: Spectral normalization, gradient penalty, and dropout in GAN discriminators are all regularization techniques that stabilize adversarial training.
- **[Evaluation Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)**: FID, IS, and KID are standard GAN evaluation metrics covered in depth in the metrics section.

### GAN Training Stabilization Checklist

| Technique | Problem Solved | When to Use |
|-----------|---------------|-------------|
| **Non-saturating loss** | Vanishing gradients early in training | Always |
| **Spectral normalization** | Discriminator too powerful | Default in modern GANs |
| **Gradient penalty (WGAN-GP)** | Lipschitz constraint enforcement | When spectral norm isn't enough |
| **Two time-scale update (TTUR)** | Training imbalance | Standard practice |
| **Progressive growing** | High-resolution generation | Large image generation |
| **Minibatch discrimination** | Mode collapse | When diversity drops |
| **Label smoothing** | Discriminator overconfidence | Always (0.9 instead of 1.0) |
| **R1 regularization** | Discriminator gradient explosion | StyleGAN and variants |

## Where to go next

- Continue your journey with [Autoencoders & VAEs](autoencoders-vaes.md)
- Explore [Diffusion Models](../../genai/multimodal/diffusion-models.md)
- See [Generative AI Overview](../../genai/index.md)

## Knowledge Check

??? question "What is the Nash equilibrium of the GAN minimax game?"
    At equilibrium, the generator perfectly matches the data distribution ($p_g = p_{\text{data}}$) and the discriminator outputs $\frac{1}{2}$ everywhere — it can no longer distinguish real from fake. The optimal discriminator for a fixed generator is $D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$.

??? question "Why does the Wasserstein distance help with training stability?"
    The JS-divergence used implicitly in the original GAN loss provides no useful gradient when the real and generated distributions have disjoint support (which is common in high dimensions). The Wasserstein distance measures the "cost" of transporting mass between distributions and provides smooth, meaningful gradients even when distributions don't overlap.

??? question "What is the non-saturating loss and why is it preferred?"
    The original generator loss $\log(1 - D(G(z)))$ saturates when the discriminator is strong (gradient $\approx 0$). The non-saturating variant $-\log D(G(z))$ provides the same fixed point but with stronger gradients when $D$ is winning, making early training much more effective.

??? question "How does StyleGAN's mapping network improve generation?"
    The mapping network $f: z \to w$ transforms the input latent from the simple prior distribution into an intermediate space $W$ that better captures the factors of variation in the data. This disentangles the latent space so that individual directions in $W$ correspond to interpretable attributes (pose, lighting, style).

??? question "Why have diffusion models largely replaced GANs for image generation?"
    Diffusion models provide better mode coverage (no mode collapse), more stable training (single denoising objective), and scale more predictably with compute. They also support classifier-free guidance for controllable generation. The main tradeoff is slower sampling, which is being addressed by distillation (often using GANs as the distillation target).

<div class="flashcard-deck" data-deck-id="gans" data-cards='[
  {"front": "What is the minimax objective in GAN training?", "back": "The generator G tries to minimize log(1 - D(G(z))) while the discriminator D maximizes log(D(x)) + log(1 - D(G(z))). This creates an adversarial game where G learns to produce realistic samples."},
  {"front": "What is mode collapse and why does it happen?", "back": "Mode collapse occurs when the generator learns to produce only a few realistic-looking outputs that fool the discriminator, rather than covering the full data distribution. It happens because G has no direct incentive to produce diverse outputs."},
  {"front": "How does the Wasserstein GAN (WGAN) improve training stability?", "back": "WGAN replaces the binary classification discriminator with a critic that outputs a score, and uses the Wasserstein distance as the loss. The critic is Lipschitz-constrained (via weight clipping or gradient penalty), which provides smoother gradients."},
  {"front": "What is the role of the latent vector z in a GAN?", "back": "The latent vector z is sampled from a prior distribution (usually N(0, I)) and provides the input noise that the generator transforms into a realistic sample. Different z values should produce different outputs, controlling the diversity of generation."},
  {"front": "How does conditional GAN (cGAN) differ from unconditional GAN?", "back": "cGAN conditions both generator and discriminator on additional information like class labels or text, enabling controlled generation. The conditioning vector is concatenated with the input (z for G, image for D)."},
  {"front": "Why have diffusion models largely replaced GANs for image generation?", "back": "Diffusion models provide better mode coverage (no mode collapse), more stable training (single denoising objective), and scale predictably with compute. They also support classifier-free guidance for controllable generation."},
  {"front": "What evaluation metrics are commonly used for GANs?", "back": "FID (Frechet Inception Distance) measures the distance between real and generated feature distributions. IS (Inception Score) measures both quality and diversity. Both use a pre-trained Inception network to extract features."}
]'></div>

