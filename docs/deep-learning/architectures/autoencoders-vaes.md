---
title: Autoencoders & VAEs
tags:
  - deep-learning
  - architectures
  - autoencoders
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Autoencoders & VAEs

Autoencoders learn compressed representations by training a network to reconstruct its input through a bottleneck. Variational Autoencoders (VAEs) extend this by learning a structured probabilistic latent space, enabling meaningful generation and interpolation.

## TL;DR

An **autoencoder** is a network that learns to compress data and then rebuild it. You feed it an image, it squeezes it down to a tiny set of numbers (the "code"), then tries to reconstruct the original image back out. No labels needed — the network teaches itself by seeing how close it can get. The tiny code forces the network to learn what actually matters in the data. A **VAE (Variational Autoencoder)** adds one twist: instead of learning a single code per input, it learns a small "fuzzy zone" — a range of codes that all decode to something plausible. This means you can randomly pick a point in that space and generate a brand-new image that looks realistic, not just reconstruct existing ones.

## Intuition

Think of summarizing a book. An autoencoder is like writing a one-paragraph summary and then trying to reconstruct the full book from just that paragraph. If you can do this well, your summary must capture the essential information. The bottleneck forces the network to learn a compressed, meaningful representation.

A VAE adds a twist: instead of letting the summary be any arbitrary paragraph, it forces summaries for similar books to be close together in "summary space," and the space must follow a smooth, predictable structure (a Gaussian). This means you can sample any point in summary space and generate a plausible book — not just reconstruct ones you've seen before.

## How It Works

### Vanilla Autoencoder

An autoencoder has two components:

**Encoder** $f_\phi$: Maps input $x$ to a latent code $z$

$$z = f_\phi(x)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Think of describing a photo to someone over the phone. You can't send the full image (784 pixels), so you compress it into key details (32 numbers): "red car, sunny day, mountains in background." That's the encoder **f_ϕ** creating code **z**. By forcing yourself to use only 32 numbers, you must pick the most important features. The decoder's job is to recreate the photo from just these clues.

**Decoder** $g_\theta$: Reconstructs input from the latent code

$$\hat{x} = g_\theta(z)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    An autoencoder compresses then reconstructs, like a game of telephone. You whisper a complex story **x** into someone's ear — that's the encoder **f_ϕ** — and they scribble a short note **z** capturing the gist. A second person reads the note and tries to retell the full story — the decoder **g_θ** — producing **x̂**. If the retelling sounds close to the original, the note **z** must have captured the important details. The encoder and decoder train together, each pushing the other to make **z** as informative as possible while staying short.
**Training objective**: Minimize reconstruction loss

$$\mathcal{L}_{\text{recon}} = \|x - \hat{x}\|^2$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **x** is the original input, **x̂** is the reconstruction the decoder produced, and **‖x − x̂‖²** sums the squared error across every pixel. Each pixel that's off by 0.1 costs 0.01; one off by 1.0 costs 1.0 — the squaring penalizes big mistakes disproportionately. Minimizing this forces the encoder to put enough info into **z** so the decoder can get every pixel close to the original.

or for binary inputs, binary cross-entropy:

$$\mathcal{L}_{\text{recon}} = -\sum_i [x_i \log \hat{x}_i + (1 - x_i) \log(1 - \hat{x}_i)]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The loss is a report card on how well the reconstruction matches. For continuous data, mean squared error **‖x − x̂‖²** measures the average gap between the original and the reconstruction — small gaps mean a good note. For binary data like black-and-white images, binary cross-entropy does the same job, penalizing hard when the model says 'definitely yes' but the truth was 'definitely no,' and vice versa. Both objectives push the encoder to pack the most useful information into **z** so the decoder can rebuild **x**.
The bottleneck dimension $d_z \ll d_x$ forces the network to learn a compressed representation. If $d_z \geq d_x$, the network can just learn the identity function (trivial solution).

### Types of Autoencoders

**Undercomplete AE**: Standard autoencoder with $d_z < d_x$. Learns the most salient features.

**Sparse AE**: Adds a sparsity penalty on the latent activations:

$$\mathcal{L} = \|x - \hat{x}\|^2 + \lambda \sum_i |z_i|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A sparse autoencoder forces the code to use only a few active features. Most of the bulbs in the note stay dark, so it tacks a penalty **λ Σ|zᵢ|** onto the usual reconstruction loss, charging you for every active neuron in the latent code **z**. The network thus learns to describe each input with only a handful of lit-up features, leaving the rest blank. It's like writing with a limited vocabulary — you choose the most expressive words and skip the rest, forcing the model to find the truly salient patterns in **z**.
This encourages the network to use only a few active neurons for each input, even if $d_z$ is large.

**Denoising AE (DAE)**: Trained to reconstruct clean input from corrupted input. The encoder learns to undo noise, capturing robust features:

$$\mathcal{L} = \|x - g_\theta(f_\phi(\tilde{x}))\|^2$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Denoising autoencoders learn the clean signal underneath the noise. You smudge a photo with static — that is the corrupted input **x̃** — and hand it to the autoencoder. The encoder **f_ϕ** tries to see past the static, and the decoder **g_θ** attempts to recover the original clean image **x**. The loss **‖x − x̂‖²** measures how close the cleaned-up version is to the real thing. By training on millions of noisy examples, the network learns what the true image is supposed to look like, capturing features that are robust rather than superficial.
where $\tilde{x}$ is a corrupted version of $x$ (e.g., with added Gaussian noise or masking).

**Contractive AE**: Adds a penalty on the Jacobian of the encoder, encouraging the learned representation to be locally invariant:

$$\mathcal{L} = \|x - \hat{x}\|^2 + \lambda \left\|\frac{\partial f_\phi(x)}{\partial x}\right\|_F^2$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A contractive autoencoder keeps the encoder smooth so tiny input nudges don't explode. Imagine a rubber sheet stretched over the input. The Jacobian norm **‖∂f_ϕ(x)/∂x‖²_F** measures how much that sheet stretches when you poke it — a big stretch means a tiny input change causes a large jump in the latent code of the encoder **f_ϕ**. The contractive penalty squashes that stretch, forcing the encoder to be smooth: nearby inputs produce nearby codes. This makes the learned features robust and insensitive to small perturbations, exactly what you want for stable representations.
This regularizer encourages the encoder to be locally smooth, so small changes in input don't cause large changes in the latent code.

### Variational Autoencoder (VAE)

The VAE replaces the deterministic encoder with a probabilistic one. Instead of mapping $x$ to a single point $z$, it maps to a distribution:

**Encoder** outputs parameters of a Gaussian:

$$q_\phi(z|x) = \mathcal{N}(z; \mu_\phi(x), \text{diag}(\sigma_\phi^2(x)))$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A VAE doesn't write one fixed note; it writes a fuzzy region. Instead of a point, the encoder gives a fuzzy instruction: 'the note should be centered at **μ_ϕ(x)** with a spread of **σ_ϕ(x)**.' That fuzzy region is the Gaussian **q_ϕ(z|x)**. The decoder then picks a random point **z** from inside it and tries to reconstruct the image. Because the region is probabilistic, similar inputs produce overlapping fuzzy blobs in latent space — which is exactly what lets you generate new data by sampling from the space, not just reconstructing what you've seen.
**Decoder** reconstructs from a sample:

$$p_\theta(x|z) = \mathcal{N}(x; \mu_\theta(z), \sigma^2 I) \quad \text{(for continuous data)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The decoder doesn't output a fixed reconstruction — it outputs a distribution over plausible images. **p_θ(x|z)** is a Gaussian centered at **μ_θ(z)** (the decoder network's prediction, with learned parameters **θ**) with a fixed spread **σ²I** (identity noise on every pixel). Training maximizes the log-probability that the real **x** was generated from this Gaussian — which is equivalent to minimizing MSE when **σ** is constant. The Gaussian assumption is what makes MSE the natural reconstruction loss for continuous data.

or a Bernoulli distribution for binary data.

**Training objective**: Maximize the Evidence Lower Bound (ELBO):

$$\mathcal{L}(\phi, \theta; x) = \underbrace{\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]}_{\text{reconstruction}} - \underbrace{D_{KL}(q_\phi(z|x) \| p(z))}_{\text{regularization}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The ELBO is two teams tugging in opposite directions. The **reconstruction term** rewards the decoder for producing images that look like the originals — the 'did you get it right?' score. The **KL penalty** punishes the encoder if its fuzzy regions drift from being simple bell curves centered at zero — the 'stay organized' penalty. Together they force the latent space to be both useful for reconstruction and smooth enough to sample from anywhere.
where $p(z) = \mathcal{N}(0, I)$ is the prior.

**The two terms:**
- **Reconstruction term**: How well can we reconstruct $x$ from a sample $z \sim q_\phi(z|x)$?
- **KL divergence term**: How close is the posterior $q_\phi(z|x)$ to the prior $p(z)$? This regularizes the latent space to be smooth and centered.

For a Gaussian encoder and standard normal prior, the KL divergence has a closed form:

$$D_{KL} = -\frac{1}{2} \sum_{j=1}^{d_z} (1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The KL term has a tidy closed form you can differentiate directly. It measures how far the encoder's fuzzy blob **q_ϕ(z|x)** has drifted from the standard bell curve **N(0, I)**. The formula **−½ Σ(1 + log σⱼ² − μⱼ² − σⱼ²)** boils down to a simple rule: if a dimension's mean **μⱼ** sits far from zero or its variance **σⱼ²** strays from one, the penalty grows. Because it's closed form, you compute and differentiate the regularization cheaply during training — no sampling needed, just arithmetic on **μⱼ** and **σⱼ**.
This closed form makes the regularization term efficient to compute and differentiate through during training.

### The Reparameterization Trick

The problem: we need to backpropagate through a sampling step $z \sim \mathcal{N}(\mu, \sigma^2)$, but sampling is not differentiable.

The solution: reparameterize $z$ as a deterministic function of a noise variable:

$$z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    To inject randomness without breaking gradients, roll the die outside the network. You want to sample, but rolling is random and you can't push gradients through randomness. The trick is to draw **ε ~ N(0, I)** outside, then use **μ** and **σ** to shift and stretch the result into the right spot. The formula **z = μ + σ ⊙ ε** turns **z** into a deterministic, differentiable function of the encoder's parameters. Gradients flow cleanly through **μ** and **σ**, while the randomness lives in **ε**, resampled every time and never needing a gradient.
Now $z$ is differentiable with respect to $\mu$ and $\sigma$, and the randomness is pushed to $\epsilon$, which doesn't need gradients.

### Conditional VAE (CVAE)

Extends the VAE by conditioning on additional information $c$ (e.g., class label):

$$q_\phi(z|x, c), \quad p_\theta(x|z, c)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A CVAE just threads a label **c** (say, digit class "3") through both networks. The encoder **q_ϕ(z|x, c)** compresses the image **x** while knowing it's a "3," so **z** only needs to encode within-class variation (stroke thickness, tilt). The decoder **p_θ(x|z, c)** gets both **z** and the class **c**, so at generation time you pick **z ~ N(0, I)** and set **c = "3"** to produce a new "3." The label does the heavy lifting on class identity; **z** handles the style.

This allows controlled generation: sample $z$ from the prior and specify $c$ to generate data with desired attributes.

### $\beta$-VAE

Adds a weight $\beta > 1$ to the KL term:

$$\mathcal{L} = \mathbb{E}[\log p_\theta(x|z)] - \beta \cdot D_{KL}(q_\phi(z|x) \| p(z))$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **β** is a dial that controls the tug-of-war between reconstruction and organization. At **β = 1** you get a standard VAE. Crank **β > 1** and the KL penalty **D_KL(q_ϕ(z|x) ∥ p(z))** is amplified — the encoder must stay very close to the prior **p(z) = N(0,I)** with less room to be "informative." This pressure forces each latent dimension **zⱼ** to capture only one independent factor (smile vs. age vs. lighting), since entangled dimensions would waste precious budget. The cost: reconstruction quality drops because the encoder can't use **z** as flexibly.

Higher $\beta$ encourages more disentangled representations, where each latent dimension captures an independent factor of variation, at the cost of reconstruction quality.

## Key Equations

### ELBO (Evidence Lower Bound)

The variational bound we maximize states that the log-likelihood is at least:

$$\log p(x) \geq \mathcal{L}(\phi, \theta; x) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{KL}(q_\phi(z|x) \| p(z))$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The ELBO is a lower bound on the true log-likelihood **log p(x)** — it's guaranteed to be ≤ the real thing, so maximizing it pushes **log p(x)** up too. **ϕ** are the encoder's parameters, **θ** the decoder's. The first term **E[log p_θ(x|z)]** measures reconstruction quality: how well does the decoder recover **x** from a code **z** sampled from the encoder **q_ϕ(z|x)**? The second term **D_KL(q_ϕ(z|x) ∥ p(z))** penalizes how far the encoder's posterior drifts from the simple prior **p(z) = N(0, I)**. The ≥ sign is why this is called the *lower bound*.

**Variables:**
- $x$: Input data
- $z$: Latent variable
- $\phi$: Encoder parameters
- $\theta$: Decoder parameters
- $q_\phi(z|x)$: Approximate posterior (encoder)
- $p_\theta(x|z)$: Likelihood (decoder)
- $p(z)$: Prior over latent space

### KL Divergence for Gaussian $q_\phi(z|x)$ vs $\mathcal{N}(0, I)$

For two Gaussians, the KL divergence simplifies to a clean expression:

$$D_{KL} = -\frac{1}{2} \sum_{j=1}^{d_z} (1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    This sum runs over all **d_z** latent dimensions **j**. For each dimension: **μⱼ** is the encoder's predicted mean and **σⱼ²** is its predicted variance. If **μⱼ = 0** and **σⱼ² = 1** (exactly the prior), then **1 + log(1) − 0 − 1 = 0** — no penalty. Any deviation adds cost: **μⱼ²** penalizes means away from zero, **σⱼ²** and **log σⱼ²** together penalize variances straying from 1. Sum these cheap scalar arithmetic terms over all **j** and you have the full KL — no integrals needed.

Plugging this into the ELBO gives us a tractable objective.

### Reparameterization

We make the sampling step differentiable by expressing the latent variable as a deterministic function of noise:

$$z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **μ** and **σ** are the encoder's outputs — the center and spread of the latent Gaussian. **ε** is fresh noise drawn from a standard normal each forward pass, completely outside the network. The element-wise product **σ ⊙ ε** stretches the noise by the predicted spread, then **+ μ** shifts it to the predicted center. The key insight: **μ** and **σ** appear in a plain arithmetic formula, so `d(z)/d(μ) = 1` and `d(z)/d(σ) = ε` — both perfectly differentiable. The randomness is in **ε**, which needs no gradient.

Gradient flows through $z \to \mu, \sigma$; $\epsilon$ is sampled fresh each forward pass.

### Reconstruction Loss (Gaussian decoder)

When we assume Gaussian decoder noise, the log-likelihood becomes:

$$\log p_\theta(x|z) = -\frac{1}{2\sigma^2} \|x - \mu_\theta(z)\|^2 + \text{const}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Under the Gaussian decoder assumption, the log-probability of the real **x** given the decoder's output **μ_θ(z)** is just a scaled negative MSE. **μ_θ(z)** is the decoder network's predicted mean; **σ²** is the assumed noise level (often set to 1 for simplicity). The term **‖x − μ_θ(z)‖²** is the squared pixel-by-pixel distance, and **1/(2σ²)** is the scale factor. Maximizing this is identical to minimizing MSE — which is why MSE reconstruction loss and maximum likelihood are the same thing for Gaussian decoders.

For unit variance, this simplifies to MSE loss.

### VAE Total Loss

Combining both terms gives the complete training objective:

$$\mathcal{L} = \underbrace{\frac{1}{N}\sum_{i=1}^{N} \|x_i - \hat{x}_i\|^2}_{\text{MSE reconstruction}} + \underbrace{\frac{1}{N}\sum_{i=1}^{N} \left(-\frac{1}{2}\sum_{j=1}^{d_z}(1 + \log \sigma_{ij}^2 - \mu_{ij}^2 - \sigma_{ij}^2)\right)}_{\text{KL regularization}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The total loss is two bills added across the whole batch. The first — the MSE reconstruction — charges for every pixel the decoder got wrong across all **N** samples: **Σ‖xᵢ − x̂ᵢ‖²** (or binary cross-entropy for black-and-white data). The second — the KL regularization — charges for how far each sample's latent blob drifted from the standard bell curve, summed over every latent dimension **d_z** and every sample. The network learns to minimize both at once: reconstruct sharply while keeping the latent space tidy and centered.
This loss balances reconstruction fidelity against latent space regularization during training.

## Code Implementation

### PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Sigmoid(),  # for [0, 1] pixel values
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    """
    VAE loss = reconstruction + beta * KL divergence.
    """
    # Reconstruction: binary cross-entropy
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')

    # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + beta * kl_loss
```

### From Scratch (NumPy)

```python
import numpy as np

class VAECell:
    """Simplified VAE with 1-hidden-layer encoder and decoder."""

    def __init__(self, input_dim, hidden_dim, latent_dim):
        scale_e = np.sqrt(2.0 / (input_dim + hidden_dim))
        self.W_enc = np.random.randn(hidden_dim, input_dim) * scale_e
        self.b_enc = np.zeros(hidden_dim)
        self.W_mu = np.random.randn(latent_dim, hidden_dim) * np.sqrt(2.0 / (hidden_dim + latent_dim))
        self.b_mu = np.zeros(latent_dim)
        self.W_logvar = np.random.randn(latent_dim, hidden_dim) * np.sqrt(2.0 / (hidden_dim + latent_dim))
        self.b_logvar = np.zeros(latent_dim)

        scale_d = np.sqrt(2.0 / (latent_dim + hidden_dim))
        self.W_dec1 = np.random.randn(hidden_dim, latent_dim) * scale_d
        self.b_dec1 = np.zeros(hidden_dim)
        self.W_dec2 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / (hidden_dim + input_dim))
        self.b_dec2 = np.zeros(input_dim)

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def encode(self, x):
        h = np.maximum(0, self.W_enc @ x + self.b_enc)  # ReLU
        mu = self.W_mu @ h + self.b_mu
        logvar = self.W_logvar @ h + self.b_logvar
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = np.exp(0.5 * logvar)
        eps = np.random.randn(*mu.shape)
        return mu + std * eps

    def decode(self, z):
        h = np.maximum(0, self.W_dec1 @ z + self.b_dec1)
        return self.sigmoid(self.W_dec2 @ h + self.b_dec2)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z

    def compute_loss(self, x, x_recon, mu, logvar):
        # Binary cross-entropy reconstruction
        x_recon = np.clip(x_recon, 1e-7, 1 - 1e-7)
        recon = -np.sum(x * np.log(x_recon) + (1 - x) * np.log(1 - x_recon))

        # KL divergence
        kl = -0.5 * np.sum(1 + logvar - mu**2 - np.exp(logvar))

        return recon + kl, recon, kl
```

## Interview Angle

**What interviewers ask:**
- "What is the ELBO and why do we use it instead of maximizing $\log p(x)$ directly?" — $\log p(x) = \log \int p(x|z)p(z)dz$ is intractable. The ELBO is a tractable lower bound. Maximizing it pushes up the true log-likelihood.
- "Explain the reparameterization trick." — Instead of sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ (non-differentiable), use $z = \mu + \sigma \odot \epsilon$ where $\epsilon \sim \mathcal{N}(0, I)$. Now gradients flow through $\mu$ and $\sigma$.
- "Why is the KL term a regularizer?" — Without it, the encoder could learn to encode each input into a tiny, isolated region of latent space. The KL term forces the posterior to stay close to the prior, ensuring the latent space is smooth and continuous.
- "VAE vs GAN — when to use which?" — VAEs: stable training, good for representation learning, density estimation. GANs: sharper images, better for high-quality generation. VAEs optimize a tractable objective; GANs use adversarial training.

**What they look for:**
- Deep understanding of why the ELBO is a lower bound and what each term does
- Ability to derive the KL divergence for Gaussians
- Knowledge of the reparameterization trick and why it's necessary
- Understanding of the trade-off between reconstruction quality and latent space regularity

## Common Follow-Up Questions

1. **Why does the VAE produce blurry images?**

   The reconstruction loss (MSE/BCE) averages over possible outputs. For a given $z$, the optimal prediction is the mean of all plausible outputs, which is blurry. GANs avoid this by learning a discriminator instead of pixel-wise loss.
2. **What happens if you set $\beta \to 0$?**

   The KL term vanishes, and the VAE degenerates into a regular autoencoder. The latent space becomes unstructured — you can't sample from it meaningfully.
3. **What is posterior collapse?**

   The decoder becomes so powerful that it ignores $z$, and the encoder learns $q_\phi(z|x) \approx p(z)$ for all $x$. The KL term becomes zero, and the latent code carries no information. Solutions: KL annealing, free bits, weaker decoders.
4. **How do you use a VAE for generation?**

   Sample $z \sim \mathcal{N}(0, I)$ and pass it through the decoder. If the VAE is well-trained, any point in the latent space should decode to a realistic sample.
5. **What is the information bottleneck interpretation?**

   The KL term limits how much information about $x$ can be encoded in $z$. This forces the encoder to keep only the most important features, acting as an information bottleneck.

## Common Mistakes & Misconceptions

- **Confusing the ELBO with the true log-likelihood**: The ELBO is a lower bound. A higher ELBO implies higher $\log p(x)$, but they're not equal. The gap is the KL between the true posterior and the approximate posterior.
- **Not understanding the reparameterization trick**: Some people think it makes sampling differentiable. It doesn't — sampling is still stochastic. It makes the *parameters* of the distribution ($\mu$, $\sigma$) differentiable with respect to the loss.
- **Using MSE loss for non-Gaussian data**: MSE assumes Gaussian decoder noise. For binary data (e.g., MNIST), use binary cross-entropy. For categorical data, use categorical cross-entropy.
- **Thinking the latent space is always Gaussian**: The prior $p(z)$ is Gaussian by design, but the learned posterior $q_\phi(z|x)$ can be complex. You can also use other priors (mixture of Gaussians, normalizing flows).
- **Ignoring posterior collapse**: If the KL term goes to zero during training, the model has collapsed. Monitor the KL term separately and use KL annealing if needed.

## Connections

- **[Transformers](transformers.md)**: VAE-Transformer hybrids are used for text generation, dialogue systems, and music generation.
- **[RNNs/LSTMs/GRUs](rnns-lstms-grus.md)**: Sequence VAEs use RNN encoders and decoders for text and time series generation.
- **[Graph Neural Networks](graph-neural-networks.md)**: Graph VAEs and VGAEs learn node embeddings for link prediction and graph generation.
- **[Regularization](../../ml-fundamentals/regularization.md)**: The KL term in VAEs acts as a regularizer on the latent space, analogous to weight decay in supervised learning.
- **[Dimensionality Reduction](../../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md)**: Autoencoders are a nonlinear generalization of PCA. With a linear encoder and decoder and MSE loss, a vanilla autoencoder learns the same subspace as PCA.
- **[Information-Theoretic ML](../../math-foundations/information-theory/information-theoretic-ml.md)**: Full ELBO derivation, variational inference theory, and the information-theoretic interpretation of the VAE objective.
- **[GANs](gans.md)** — The other major generative architecture; GANs produce sharper images via adversarial training while VAEs offer stable training and a structured latent space.

## Where to go next

- Continue your journey with [GANs](gans.md)
- Explore [Diffusion Models](../../genai/multimodal/diffusion-models.md)
- See [Generative AI Overview](../../genai/index.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the VAE use the ELBO instead of directly maximizing the true log-likelihood log p(x)?", "options": ["The ELBO is always equal to the true log-likelihood, so there is no approximation", "The integral log p(x) = log ∫p(x|z)p(z)dz is intractable, and the ELBO provides a tractable lower bound", "The ELBO avoids the need for a decoder network", "The ELBO eliminates the need for the reparameterization trick"], "correct": 1, "explanation": "Computing the true log-likelihood requires integrating over all latent variables, which is intractable for continuous z. The ELBO is a variational lower bound that decomposes into a reconstruction term and a KL divergence term, both of which are tractable to compute."}, {"question": "In the reparameterization trick, what is the role of the noise variable epsilon?", "options": ["It is a learnable parameter that is optimized during training", "It absorbs the stochasticity so that z becomes a deterministic, differentiable function of mu and sigma", "It is used only during inference, not during training", "It replaces the need for a KL divergence term in the loss"], "correct": 1, "explanation": "By writing z = mu + sigma * epsilon where epsilon ~ N(0, I), the randomness is externalized into epsilon which does not require gradients. This makes z differentiable with respect to mu and sigma, enabling backpropagation through the sampling step."}, {"question": "What happens to a VAE when beta is set much greater than 1 in a beta-VAE?", "options": ["The model produces sharper images because it focuses on reconstruction", "The latent space becomes more disentangled but reconstruction quality degrades", "The KL divergence term vanishes and the model collapses to a standard autoencoder", "The model requires significantly more parameters to train effectively"], "correct": 1, "explanation": "Increasing beta upweights the KL regularization term, which pushes the approximate posterior closer to the standard normal prior. This encourages disentangled representations where each latent dimension captures an independent factor of variation, but at the cost of reconstruction fidelity."}, {"question": "What is posterior collapse in a VAE, and what causes it?", "options": ["The encoder always outputs zero means, preventing any learning", "The decoder becomes so powerful that it ignores z, causing the encoder to match the prior for all inputs", "The KL divergence term becomes negative, breaking the ELBO bound", "The latent space dimensionality exceeds the input dimensionality"], "correct": 1, "explanation": "When the decoder is very powerful, it can reconstruct well without relying on z. The encoder then learns q(z|x) ≈ p(z) for all x because the KL term pushes it toward the prior, and there is no reconstruction incentive to keep z informative. Solutions include KL annealing, free bits, or using weaker decoders."}, {"question": "Why does a standard VAE tend to produce blurry outputs compared to a GAN?", "options": ["VAEs use a smaller network architecture than GANs by default", "The reconstruction loss (MSE/BCE) averages over possible outputs, producing the mean of plausible reconstructions which is blurry", "VAEs cannot be trained on high-resolution images due to the KL term", "The reparameterization trick introduces noise that degrades output quality"], "correct": 1, "explanation": "For a given z, the optimal reconstruction under MSE or BCE loss is the expected value (mean) over all plausible outputs. This averaging effect produces blurry images. GANs avoid this because they learn a discriminator that penalizes unrealistic outputs rather than computing pixel-wise loss."}]'></div>

<div class="flashcard-deck" data-deck-id="autoencoders-vaes" data-cards='[
  {"front": "What is the ELBO and why do we use it?", "back": "The ELBO (Evidence Lower Bound) is a tractable lower bound on log p(x). We maximize it instead of the intractable marginal likelihood log p(x) = log integral p(x|z)p(z) dz."},
  {"front": "What does the reparameterization trick solve?", "back": "It makes sampling from a Gaussian differentiable. Instead of z ~ N(mu, sigma^2), we write z = mu + sigma * epsilon where epsilon ~ N(0,I). Gradients flow through mu and sigma while randomness stays in epsilon."},
  {"front": "What is the role of the KL term in the VAE loss?", "back": "The KL divergence regularizes the latent space by penalizing the encoder when its posterior q(z|x) drifts from the prior N(0,I). This ensures the latent space is smooth and continuous for meaningful generation."},
  {"front": "What is posterior collapse in VAEs?", "back": "When the decoder becomes so powerful it ignores the latent code z. The encoder learns q(z|x) approx p(z) for all x, KL goes to zero, and the latent carries no information. Mitigated with KL annealing, free bits, or weaker decoders."},
  {"front": "How does beta-VAE differ from standard VAE?", "back": "beta-VAE adds a weight beta > 1 to the KL term, encouraging more disentangled latent representations where each dimension captures an independent factor of variation. The tradeoff is lower reconstruction quality."},
  {"front": "What is the conditional VAE (CVAE)?", "back": "CVAE conditions both encoder and decoder on additional information c (e.g., class label). This enables controlled generation by specifying c at inference time while sampling z from the prior."}
]'></div>

