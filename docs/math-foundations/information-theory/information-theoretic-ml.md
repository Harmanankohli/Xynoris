---
title: "Information-Theoretic ML"
tags:
  - math-foundations
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Information-Theoretic ML

## TL;DR

Information theory gives us a principled way to talk about what a model "knows" vs. what it is "guessing." At its core, every ML model is doing compression: a good image classifier squeezes an image down to a single label, keeping what matters (the cat vs. dog distinction) and discarding what doesn't (the background, the lighting). The loss functions we use in practice — like cross-entropy — are not arbitrary; they have a precise meaning in terms of how badly the model's guesses diverge from reality. Understanding this connection helps you choose the right loss, interpret model outputs as probabilities, and design better training objectives.

## Intuition

!!! tip "The Compression Lens"
    Every ML model is a compressor. A good classifier compresses an image into a label, losing only the "irrelevant" information (background, lighting). A good generative model compresses data into a latent code, then decompresses. Information theory gives us the language to ask: *how many bits does this model need?* The best model is the one that achieves the best compression — it has learned the true structure of the data.

## How It Works

### Cross-Entropy Loss = KL Divergence + Constant

This is the single most important information-theoretic fact for ML practitioners.

Given true distribution $p$ and model distribution $q_\theta$, the cross-entropy measures how many bits on average you need to encode samples from $p$ using the code optimized for $q_\theta$:

$$H(p, q_\theta) = -\sum_x p(x) \log q_\theta(x)$$

A lower cross-entropy means the model distribution better approximates the true one. The key insight: cross-entropy breaks into the entropy of the true distribution (fixed) plus the KL divergence from model to truth:

$$H(p, q_\theta) = -\sum_x p(x) \log p(x) + \sum_x p(x) \log \frac{p(x)}{q_\theta(x)} = H(p) + D_{\text{KL}}(p \| q_\theta)$$

The entropy $H(p)$ is a constant w.r.t. the model parameters $\theta$ — it doesn't affect optimization. So minimizing cross-entropy is equivalent to minimizing the KL divergence between the true distribution and your model:

$$\arg\min_\theta H(p, q_\theta) = \arg\min_\theta D_{\text{KL}}(p \| q_\theta)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine your model is a postman deciding how long to write each address on an
    envelope. The true labels tell you which addresses appear most often (p). If your
    postman memorizes those real frequencies (q = p), the most common addresses get
    the shortest, most efficient labels — minimum total ink used. If the postman uses
    a wrong guess about frequencies (q ≠ p), they write some common addresses very
    long and some rare ones very short, wasting ink. Cross-entropy is the total ink
    used per delivery. Splitting it shows that some ink is unavoidable — the true
    label distribution has inherent complexity H(p) — and the rest is pure waste from
    the wrong model, which is KL divergence. Since H(p) never changes during training,
    tuning the model to minimize cross-entropy is identical to minimizing the wasted
    ink, which means making the model's guesses match reality as closely as possible.

Operationally, cross-entropy loss and KL minimization are the same thing up to an additive constant. In classification, $p$ is the empirical label distribution (often one-hot), $q_\theta$ is the softmax output. Minimizing cross-entropy pushes the model distribution toward the true label distribution. In language modeling, $p$ is the true next-token distribution, $q_\theta$ is the model's predicted distribution. Perplexity $= 2^{H(p, q_\theta)}$ measures how "surprised" the model is.

### ELBO and VAE: Full Derivation

The **Evidence Lower Bound (ELBO)** is the core objective of variational autoencoders. Here's the complete derivation.

**Goal:** Maximize the log-likelihood $\log p_\theta(x)$ of data $x$, but the marginal likelihood requires integrating over latent variables $z$:

$$\log p_\theta(x) = \log \int p_\theta(x, z) \, dz$$

???+ eli5 "🧸 Explain Like I'm 5"
    You want to know the probability that a photo (x) is a dog photo. The model has
    a hidden variable z representing things like breed, age, and lighting — none of
    which are labeled. To get the probability of the photo alone you would have to add
    up contributions from every possible hidden combination (every breed, every age,
    every lighting condition). That giant addition — the integral — is the log marginal
    likelihood. In practice there are infinitely many possible z values, so the
    integral has no clean formula and cannot be evaluated directly. This is why VAEs
    introduce a shortcut: instead of summing over everything, they approximate.

The integral over $z$ is intractable — there's no closed form and the space is too large to enumerate. We introduce a variational distribution $q_\phi(z|x)$ to approximate the true posterior $p_\theta(z|x)$.

**Step 1:** Multiply and divide by $q_\phi(z|x)$ to transform the integral into an expectation:

$$\log p_\theta(x) = \log \int p_\theta(x, z) \frac{q_\phi(z|x)}{q_\phi(z|x)} \, dz = \log \mathbb{E}_{z \sim q_\phi}\left[\frac{p_\theta(x, z)}{q_\phi(z|x)}\right]$$

The expectation is over $z$ sampled from $q_\phi$, but we still have $\log$ outside the expectation.

**Step 2:** Apply Jensen's inequality ($\log$ is concave) to swap $\log$ and $\mathbb{E}$:

$$\log p_\theta(x) \geq \mathbb{E}_{z \sim q_\phi}\left[\log \frac{p_\theta(x, z)}{q_\phi(z|x)}\right] = \text{ELBO}(\theta, \phi)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The multiplying-and-dividing trick (Step 1) is like choosing a shortcut through a
    maze: instead of searching the whole maze, you pick a guide (q_φ) who walks a
    familiar path, and you measure how well the path covers the true territory by
    looking at the ratio of real-to-guide probabilities at each step. Step 2 uses the
    fact that the logarithm is a curve that always bends downward: the log of an
    average is always greater than or equal to the average of the logs. This means
    swapping the log inside the expectation converts an equality into a lower bound —
    you now have a number (the ELBO) that is always ≤ the true log-likelihood. This
    bound is much easier to compute because it only requires sampling z from q_φ
    instead of integrating over everything.

The right side is the ELBO — a lower bound on the log-likelihood. Jensen's inequality makes this an inequality; the gap between the two sides is the KL divergence we'll see shortly.

**Step 3:** Decompose the ELBO into two meaningful terms by expanding the joint:

$$\text{ELBO} = \mathbb{E}_{z \sim q_\phi}\left[\log \frac{p_\theta(x|z) p_\theta(z)}{q_\phi(z|x)}\right]$$

Split the log of the product into a sum of logs:

$$= \mathbb{E}_{z \sim q_\phi}[\log p_\theta(x|z)] + \mathbb{E}_{z \sim q_\phi}\left[\log \frac{p_\theta(z)}{q_\phi(z|x)}\right]$$

The second term is the negative KL divergence from the prior to the approximate posterior:

$$= \underbrace{\mathbb{E}_{z \sim q_\phi}[\log p_\theta(x|z)]}_{\text{Reconstruction}} - \underbrace{D_{\text{KL}}(q_\phi(z|x) \| p_\theta(z))}_{\text{Regularization}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Breaking the ELBO apart is like splitting a hotel bill into line items. The full
    bill is "total stay," but you want to know what you're paying for. The first line
    is the reconstruction term — how well the decoder recreates the original photo
    from the compressed code. If the code was good, reconstruction is cheap (high
    log-probability); if the code lost important details, reconstruction is expensive
    (low log-probability). The second line is the regularization term — how far the
    encoder's guessed code distribution is from the expected simple distribution (a
    standard Gaussian). If the encoder cheats by using bizarre, unusual codes, this
    penalty grows. Training simultaneously minimizes the reconstruction cost and the
    regularization cost, so the model learns concise, well-organized codes that also
    reproduce the input faithfully.

The first term measures reconstruction quality — how well the decoder recovers the input from the latent code. The second term penalizes divergence between the approximate posterior and the prior — it keeps the latent representation structured.

**Step 4:** Relate ELBO to the log-likelihood:

$$\log p_\theta(x) = \text{ELBO} + D_{\text{KL}}(q_\phi(z|x) \| p_\theta(z|x))$$

???+ eli5 "🧸 Explain Like I'm 5"
    This equation says the true log-likelihood equals the ELBO plus a non-negative
    gap. Think of navigating with a tourist map (the ELBO) vs. a perfect satellite
    map (the true log-likelihood). The tourist map always under-reports distances —
    it simplifies — so the real distance is always the tourist distance plus some
    error gap. The gap is the KL divergence between your approximate encoder q_φ and
    the true hidden distribution p_θ(z|x). When the encoder perfectly captures the
    true posterior (impossible in practice) the gap closes to zero and the ELBO
    becomes an exact equality. In practice the VAE trains to simultaneously raise the
    ELBO as high as possible, which pushes the tourist map closer and closer to the
    satellite map.

Since KL $\geq 0$, the ELBO is indeed a *lower bound*. Tightening the bound (reducing the gap) means $q_\phi$ better approximates the true posterior.

**Interpretation of each term:**
- **Reconstruction:** How well can we recover $x$ from the latent code $z$? (Expected log-likelihood under the encoder's distribution)
- **Regularization:** How close is our approximate posterior $q_\phi(z|x)$ to the prior $p_\theta(z)$? (Usually $\mathcal{N}(0, I)$)

**Reparameterization trick:** To backpropagate through the sampling step, write $z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon$ where $\epsilon \sim \mathcal{N}(0, I)$. This moves the randomness outside the computation graph.

### InfoNCE Loss and Mutual Information

**InfoNCE** (Noise-Contrastive Estimation) is the objective behind contrastive learning methods like SimCLR, CLIP, and MoCo.

Given a positive pair $(x, x^+)$ and $N-1$ negative pairs $\{x^-_i\}$, the InfoNCE loss is a softmax over similarity scores — the model must pick the positive out of $N$ candidates:

$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(f(x), f(x^+)) / \tau)}{\sum_{k=1}^{N} \exp(\text{sim}(f(x), f(x_k)) / \tau)}$$

where $x_k$ ranges over the positive and all negatives, and $\tau$ is a temperature parameter.

**Information-theoretic interpretation:** Minimizing InfoNCE maximizes a lower bound on mutual information:

$$I(X; Y) \geq \log N - \mathcal{L}_{\text{InfoNCE}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a costume party where you must find your best friend (the positive pair)
    among N people in disguise (the negatives). Your model gives every guest a
    similarity score to you. A good model makes your friend's score much higher than
    everyone else's. The InfoNCE loss is minus the log probability of picking your
    friend correctly when every guest's score is turned into a vote. When the model
    always picks the right person confidently, the loss is near zero. The connection
    to mutual information is: a model that perfectly spots your friend among N
    strangers must have learned something about what makes you and your friend alike
    — the more strangers (larger N), the more tightly the InfoNCE loss bounds the
    true mutual information between an anchor and its positive pair. This is why CLIP
    uses huge batches.

The bound tightens as $N$ grows. With a batch of 32,000 pairs (typical for CLIP), the bound is very tight, making InfoNCE a practical MI maximizer.

**Proof sketch:** The InfoNCE loss is a cross-entropy for an $(N+1)$-way classification problem. The optimal classifier assigns probability proportional to $\frac{p(y|x)}{p(y)}$, and at optimality, the cross-entropy equals $\log N - I(X; Y)$. Therefore, minimizing the loss maximizes the MI lower bound.

**Why this matters:**
- The bound becomes tighter as $N$ increases (more negatives)
- CLIP uses $N = \text{batch size}$ (tens of thousands), making the bound very tight
- Temperature $\tau$ controls the sharpness of the similarity distribution

### Information Bottleneck Principle

The **information bottleneck** (Tishby et al., 2000) provides a framework for understanding what a neural network learns.

Given input $X$, target $Y$, and learned representation $T$, the bottleneck objective compresses the input while preserving predictive information:

$$\min_{p(t|x)} I(X; T) - \beta \, I(T; Y)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Calling a friend long-distance costs by the minute, so you compress your story:
    drop unimportant details (I(X; T) should be small), but keep enough that your
    friend understands the point (I(T; Y) should stay high). The information
    bottleneck formula balances those two goals. β is your phone budget — a high β
    means you cannot afford to drop much; a low β means you prioritize brevity. The
    representation T is the compressed message. The ideal T is the briefest version
    of the input X that still tells your friend (the prediction target Y) everything
    they need to know. A layer in a neural network can be seen as trying to find such
    a compressed representation for each subsequent layer.

- $I(X; T)$: compress the input (forget irrelevant details)
- $I(T; Y)$: retain information about the target
- $\beta$: trade-off between compression and prediction

**Interpretation:** The optimal representation $T^*$ is the most compressed version of $X$ that still predicts $Y$ well. This is formalized rate-distortion theory applied to supervised learning.

**Phase transition claim (controversial):** Tishby et al. hypothesized that deep networks undergo an "information bottleneck" phase transition — first fitting (increasing $I(T;Y)$), then compressing (decreasing $I(X;T)$). This was debated but remains influential.

### Minimum Description Length (MDL)

The **MDL principle** states that the best model is the one that gives the shortest total description of the model plus the data given the model:

$$\text{Total code length} = \underbrace{L(\theta)}_{\text{model description}} + \underbrace{L(D|\theta)}_{\text{data given model}}$$

A model that's too complex pays a high $L(\theta)$ cost. A model that's too simple pays a high $L(D|\theta)$ cost. The sweet spot balances both.

**Connection to Bayesian inference:**

$$-\log p(\theta|D) \propto -\log p(D|\theta) - \log p(\theta) = L(D|\theta) + L(\theta)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Packing for a trip involves two separate costs: the space your clothes (the model)
    take up in the suitcase, plus the effort to get dressed each day given what you
    packed. A wardrobe of 50 outfits takes huge suitcase space (high L(θ)), but once
    there you always have the perfect thing to wear (low L(D|θ)). Three outfits pack
    lightly (low L(θ)) but mean you sometimes wear something awkward (high L(D|θ)).
    MDL says to minimize their sum — pack just enough clothing to dress well for your
    trip. The Bayesian connection shows that minimizing total code length is the same
    as finding the most probable model given the data (MAP estimate): the log-prior
    penalizes complex models the same way the L(θ) term does, so both approaches
    select the simplest model that still explains the data.

where $L(\theta) = -\log p(\theta)$ is the code length for the parameters (prior) and $L(D|\theta) = -\log p(D|\theta)$ is the negative log-likelihood.

MDL is formally equivalent to MAP estimation. It provides an information-theoretic justification for Occam's razor: simpler models (shorter $L(\theta)$) are preferred unless the data strongly supports complexity.

### Rate-Distortion Theory

**Rate-distortion theory** (Shannon, 1959) addresses: what is the minimum number of bits needed to represent data with at most a given distortion?

$$R(D) = \min_{p(\hat{x}|x): \mathbb{E}[d(x,\hat{x})] \leq D} I(X; \hat{X})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a photo-sharing app with a quality slider. All the way to the right:
    full resolution, huge file. All the way to the left: tiny file, blurry photo.
    The rate-distortion function R(D) tells you the minimum file size (bits) needed
    to keep the blurriness (distortion) below a chosen threshold D. Slide the quality
    lower and you can use fewer bits — but only down to a floor below which the photo
    becomes unrecognizable no matter how clever your compression is. VAEs and
    autoencoders are essentially learning that slider empirically: the latent code
    size controls the rate, and the reconstruction loss controls the distortion.
    Rate-distortion theory proves there is always a hard mathematical limit to how
    small a file can get for a given quality level.

- $R(D)$: rate-distortion function (minimum bits for distortion $\leq D$)
- $d(x, \hat{x})$: distortion measure (e.g., squared error)
- $\hat{X}$: compressed representation

**ML connection:** This is the theoretical foundation for lossy compression, and by extension, for understanding what autoencoders and VAEs learn. A VAE with a small latent dimension is performing rate-distortion optimization — it must compress aggressively, losing only the information that doesn't affect reconstruction quality.

## Visual Explanation

```mermaid
graph TD
    subgraph "ELBO Decomposition"
        LP["log p(x) — Log-Likelihood"]
        ELBO["ELBO(θ, φ)"]
        KL_VAE["D_KL(q_φ(z|x) ‖ p(z))<br/>Regularization"]
        REC["E[log p_θ(x|z)]<br/>Reconstruction"]
        GAP["D_KL(q_φ(z|x) ‖ p(z|x))<br/>Gap ≥ 0"]
    end

    subgraph "InfoNCE Interpretation"
        INCE["InfoNCE Loss"]
        MI["I(X; Y) ≥ log N - L_InfoNCE"]
        CONTRAST["Contrastive Learning<br/>SimCLR, CLIP, MoCo"]
    end

    subgraph "Information Bottleneck"
        IB["min I(X;T) - β·I(T;Y)"]
        COMPRESS["Compress X → T"]
        PREDICT["Predict Y from T"]
    end

    subgraph "MDL Principle"
        MDL["L(θ) + L(D|θ)<br/>= shortest description"]
        MAP["Equivalent to MAP"]
    end

    LP -->|"= ELBO + gap"| ELBO
    ELBO -->|"= REC - KL"| REC
    ELBO --> KL_VAE
    LP --> GAP
    GAP -->|"lower bound"| ELBO

    INCE -->|"bounds"| MI
    MI -->|"objective of"| CONTRAST

    IB --> COMPRESS
    IB --> PREDICT

    MDL -->|"formally equivalent"| MAP

    style LP fill:#e1f5fe
    style ELBO fill:#fff3e0
    style KL_VAE fill:#fce4ec
    style REC fill:#e8f5e9
    style INCE fill:#f3e5f5
    style MI fill:#fff9c4
    style IB fill:#e0f7fa
    style MDL fill:#ffebee

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Cross-Entropy = Entropy + KL:** $H(p, q_\theta) = H(p) + D_{\text{KL}}(p \| q_\theta)$ — the fundamental decomposition connecting loss to divergence
2. **ELBO:** $\mathcal{L}(\theta, \phi) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{\text{KL}}(q_\phi(z|x) \| p(z))$ — VAE objective = reconstruction - regularization
3. **Log-Likelihood Decomposition:** $\log p_\theta(x) = \text{ELBO} + D_{\text{KL}}(q_\phi(z|x) \| p_\theta(z|x))$ — ELBO is a lower bound; gap is posterior KL
4. **Reparameterization:** $z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$ — enables gradient flow through sampling
5. **InfoNCE Bound:** $I(X; Y) \geq \log N - \mathcal{L}_{\text{InfoNCE}}$ — contrastive learning maximizes a MI lower bound
6. **InfoNCE Loss:** $\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(s_{+}/\tau)}{\sum_k \exp(s_k/\tau)}$ — softmax over positive/negative similarities
7. **Information Bottleneck:** $\min_{p(t|x)} I(X; T) - \beta \, I(T; Y)$ — optimal representation balances compression and prediction
8. **MDL Total Cost:** $L_{\text{total}} = L(\theta) + L(D|\theta) = -\log p(\theta) - \log p(D|\theta)$ — shortest description = MAP estimate
9. **Rate-Distortion:** $R(D) = \min_{p(\hat{x}|x): \mathbb{E}[d] \leq D} I(X; \hat{X})$ — minimum bits for maximum distortion $D$
10. **Variational Free Energy:** $\mathcal{F} = \text{ELBO} = -D_{\text{KL}}(q \| p) + \text{const}$ — alternative name for negative ELBO in variational Bayes

## Code Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def cross_entropy_from_kl(
    p: np.ndarray, 
    q: np.ndarray
) -> tuple[float, float, float]:
    """Verify: H(p, q) = H(p) + D_KL(p || q).
    
    Args:
        p: True distribution.
        q: Predicted distribution.
    Returns:
        Tuple of (cross_entropy, entropy, kl_divergence).
    """
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    mask = (p > 0) & (q > 0)
    
    entropy = -np.sum(p[mask] * np.log2(p[mask]))
    kl = np.sum(p[mask] * np.log2(p[mask] / q[mask]))
    cross_ent = -np.sum(p[mask] * np.log2(q[mask]))
    
    return cross_ent, entropy, kl


def elbo_loss(
    x_recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ELBO loss for a VAE.
    
    Args:
        x_recon: Reconstructed input (decoder output).
        x: Original input.
        mu: Mean of approximate posterior q(z|x).
        log_var: Log-variance of approximate posterior.
        beta: Weight on KL term (beta-VAE).
    Returns:
        Tuple of (total_loss, reconstruction_loss, kl_divergence).
    """
    # Reconstruction: negative log-likelihood (binary cross-entropy for Bernoulli)
    recon_loss = F.binary_cross_entropy(x_recon, x, reduction='sum')
    
    # KL divergence: D_KL(q(z|x) || p(z)) where p(z) = N(0, I)
    # Closed form for Gaussian: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    # ELBO = -recon - kl (we minimize negative ELBO)
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss


def info_nce_loss(
    z_i: torch.Tensor, 
    z_j: torch.Tensor, 
    temperature: float = 0.07
) -> torch.Tensor:
    """Compute InfoNCE loss (SimCLR-style).
    
    Args:
        z_i: Embeddings of view 1, shape (N, D).
        z_j: Embeddings of view 2, shape (N, D).
        temperature: Temperature parameter.
    Returns:
        Scalar InfoNCE loss.
    """
    batch_size = z_i.shape[0]
    
    # L2 normalize
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)
    
    # Concatenate: positive pairs are (z_i[k], z_j[k])
    z = torch.cat([z_i, z_j], dim=0)  # (2N, D)
    
    # Similarity matrix
    sim_matrix = torch.mm(z, z.t()) / temperature  # (2N, 2N)
    
    # Mask out self-similarity
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim_matrix.masked_fill_(mask, float('-inf'))
    
    # Positive pair indices: (k, k+N) and (k+N, k)
    pos_indices = torch.cat([
        torch.arange(batch_size, 2 * batch_size),
        torch.arange(0, batch_size)
    ])
    
    # InfoNCE: log softmax over all negatives
    loss = F.cross_entropy(sim_matrix, pos_indices)
    
    return loss


def mutual_information_lb(
    joint: np.ndarray, 
    num_samples: int = 1000
) -> float:
    """Compute InfoNCE-based MI lower bound from joint distribution.
    
    Args:
        joint: Joint distribution P(X, Y), shape (|X|, |Y|).
        num_samples: Number of negative samples.
    Returns:
        Lower bound on mutual information in nats.
    """
    # Sample from joint and marginals
    p_x = joint.sum(axis=1)
    p_y = joint.sum(axis=0)
    
    x_vals, y_vals = joint.shape
    x_range = np.arange(x_vals)
    y_range = np.arange(y_vals)
    
    # Positive samples from joint
    x_pos = np.random.choice(x_range, size=num_samples, p=p_x)
    y_pos = np.random.choice(y_range, size=num_samples, p=p_y[joint[x_pos].argmax(axis=1)])
    
    # For each positive, sample negatives from marginal p(y)
    mi_lb = 0.0
    for i in range(num_samples):
        # Positive log-prob
        log_p_pos = np.log(joint[x_pos[i], y_pos[i]] + 1e-15)
        
        # Negatives from p(y)
        neg_y = np.random.choice(y_range, size=num_samples - 1, p=p_y)
        log_p_neg = np.log(joint[x_pos[i], neg_y] + 1e-15)
        
        # InfoNCE bound
        numerator = np.exp(log_p_pos)
        denominator = numerator + np.sum(np.exp(log_p_neg))
        mi_lb += np.log(numerator / denominator + 1e-15)
    
    mi_lb = -mi_lb / num_samples + np.log(num_samples)
    return mi_lb


def information_bottleneck_tradeoff(
    mi_xt: float, 
    mi_ty: float, 
    beta: float
) -> float:
    """Compute information bottleneck objective.
    
    Args:
        mi_xt: I(X; T) — compression term.
        mi_ty: I(T; Y) — prediction term.
        beta: Trade-off parameter.
    Returns:
        IB objective value (to minimize).
    """
    return mi_xt - beta * mi_ty


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("1. Cross-Entropy Decomposition")
    print("=" * 60)
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.5, 0.3, 0.2])
    ce, ent, kl = cross_entropy_from_kl(p, q)
    print(f"  H(p)       = {ent:.4f} bits")
    print(f"  D_KL(p||q) = {kl:.4f} bits")
    print(f"  H(p,q)     = {ce:.4f} bits")
    print(f"  H(p) + KL  = {ent + kl:.4f} bits")
    print(f"  Match: {np.isclose(ce, ent + kl)}")
    
    print(f"\n{'=' * 60}")
    print("2. ELBO Components")
    print("=" * 60)
    # Simulated VAE outputs
    x = torch.bernoulli(torch.ones(32, 784) * 0.5)
    x_recon = torch.sigmoid(torch.randn(32, 784))
    mu = torch.randn(32, 20)
    log_var = torch.randn(32, 20)
    
    total, recon, kl_div = elbo_loss(x_recon, x, mu, log_var)
    print(f"  Reconstruction loss: {recon.item():.2f}")
    print(f"  KL divergence:       {kl_div.item():.2f}")
    print(f"  Total (neg ELBO):    {total.item():.2f}")
    
    # Beta-VAE: higher beta = more regularization
    for beta in [0.1, 1.0, 4.0]:
        total_b, _, kl_b = elbo_loss(x_recon, x, mu, log_var, beta=beta)
        print(f"  β={beta}: total={total_b.item():.2f}, KL={kl_b.item():.2f}")
    
    print(f"\n{'=' * 60}")
    print("3. InfoNCE Loss")
    print("=" * 60)
    z_i = torch.randn(16, 128)
    z_j = z_i + 0.1 * torch.randn(16, 128)  # noisy positive pairs
    loss = info_nce_loss(z_i, z_j, temperature=0.07)
    print(f"  InfoNCE loss: {loss.item():.4f}")
    print(f"  MI lower bound: ≥ {np.log(16) - loss.item():.4f} nats")
    
    print(f"\n{'=' * 60}")
    print("4. Information Bottleneck Trade-off")
    print("=" * 60)
    for beta in [0.01, 0.1, 1.0, 10.0]:
        obj = information_bottleneck_tradeoff(2.0, 1.5, beta)
        print(f"  β={beta:>5}: I(X;T)=2.0, I(T;Y)=1.5, IB={obj:.3f}")
    
    print(f"\n{'=' * 60}")
    print("5. MDL ↔ MAP Connection")
    print("=" * 60)
    # Prior: N(0, 1), Likelihood: N(theta, 1)
    theta_map = 3.0
    prior_bits = 0.5 * theta_map**2 / (2 * 1.0)  # -log p(theta) up to const
    data_bits = 0.5 * (theta_map - 2.5)**2 / (2 * 1.0)  # -log p(D|theta) up to const
    print(f"  Prior code length L(θ):     {prior_bits:.3f} nats")
    print(f"  Data code length L(D|θ):    {data_bits:.3f} nats")
    print(f"  Total MDL = MAP objective:  {prior_bits + data_bits:.3f} nats")
```

## Interview Angle

!!! info "What Interviewers Ask"
    - **"Derive the ELBO from scratch."** — Start with $\log p(x) = \log \int p(x,z) dz$, introduce $q(z|x)$, apply Jensen's inequality, decompose into reconstruction + KL. This is a *must-know* derivation — practice it until you can write it in under 3 minutes.
    
    - **"What is InfoNCE optimizing for?"** — It maximizes a lower bound on mutual information $I(X; Y) \geq \log N - \mathcal{L}_{\text{InfoNCE}}$. The bound tightens with more negatives. In CLIP, this means maximizing image-text mutual information across a batch of 32K+ pairs.
    
    - **"Why does the VAE posterior collapse? How do you fix it?"** — The KL term dominates early in training, pushing $q_\phi(z|x)$ toward the prior before the decoder learns to use $z$. Fixes: KL annealing (gradually increase $\beta$ from 0 to 1), free bits (KL per-dimension minimum), or using a more expressive posterior (normalizing flows, IAF).
    
    - **"What's the connection between cross-entropy loss and KL divergence?"** — $H(p, q) = H(p) + D_{\text{KL}}(p \| q)$. Since $H(p)$ is constant, minimizing cross-entropy = minimizing forward KL. This is why CE loss works for maximum likelihood.

## Common Follow-Up Questions

!!! question "Q1: Why does the ELBO use KL to the prior instead of KL to the true posterior?"
    Because the true posterior $p_\theta(z|x)$ is intractable — that's the whole reason we need variational inference. We use the tractable prior $p(z) = \mathcal{N}(0, I)$ as the anchor. The KL to the prior regularizes the approximate posterior; the KL to the true posterior is the *gap* we can't compute.

!!! question "Q2: How does temperature in InfoNCE affect what the model learns?"
    Lower temperature $\tau$ makes the softmax sharper, focusing on hard negatives and learning more discriminative features but risking training instability. Higher $\tau$ smooths the distribution, treating all negatives more equally. CLIP uses $\tau = 0.01$ (learned); SimCLR uses $\tau = 0.07$. There's a learned temperature parameter that effectively adjusts the scale of the embedding space.

!!! question "Q3: Is the information bottleneck principle still accepted?"
    The original "phase transition" claim (fitting then compressing) was challenged by Saxe et al. (2018), who showed it's an artifact of using saturating nonlinearities. However, the information bottleneck *framework* remains valuable as a way to think about representation learning, even if the specific dynamics claim is debated.

!!! question "Q4: What's the difference between beta-VAE and standard VAE?"
    Beta-VAE uses $\mathcal{L} = \mathbb{E}[\log p(x|z)] - \beta \, D_{\text{KL}}(q \| p)$ with $\beta > 1$. This increases the weight on the KL term, forcing more disentangled representations at the cost of reconstruction quality. $\beta < 1$ gives better reconstruction but less structured latent spaces. The original VAE uses $\beta = 1$.

## Common Mistakes & Misconceptions

!!! warning "Watch Out For These"
    1. **Confusing forward and reverse KL in VAEs:** The VAE uses *reverse* KL $D_{\text{KL}}(q_\phi \| p_\theta)$ — this is mode-seeking, which is why VAEs tend to produce blurry samples (they average over modes rather than capturing sharp details).
    
    2. **Forgetting the reparameterization trick:** Without it, you can't backpropagate through the sampling step $z \sim q_\phi(z|x)$. The trick $z = \mu + \sigma \odot \epsilon$ moves stochasticity out of the computation graph.
    
    3. **Thinking InfoNCE directly estimates MI:** InfoNCE provides a *lower bound* that's biased downward. The bound is loose when $N$ is small. Don't interpret InfoNCE values as true MI values.
    
    4. **Assuming posterior collapse means the model is broken:** Sometimes $D_{\text{KL}} \approx 0$ is fine if the decoder can reconstruct well without $z$ (e.g., autoregressive decoders). The model has simply found that $z$ isn't useful.
    
    5. **Confusing bits and nats in ELBO derivations:** Use natural log (nats) consistently in code. The $\log 2$ conversion factor only matters when comparing to information-theoretic results.

## Connections

- **[Entropy & KL Divergence](./entropy-kl-divergence.md):** Foundational definitions and intuitions for all information-theoretic quantities used here.
- **[Autoencoders & VAEs](../../deep-learning/architectures/autoencoders-vaes.md):** VAE architecture, training procedure, and practical tips beyond the mathematical formulation.
- **[Loss Functions](../../deep-learning/neural-network-basics/loss-functions.md):** Cross-entropy, focal loss, contrastive losses — the practical implementations of these theoretical objectives.
- **[Bayesian Inference](../probability-statistics/bayesian-inference.md):** Variational inference as approximate Bayesian computation; the connection between ELBO and marginal likelihood.
- **[RLHF & DPO](../../nlp/fine-tuning/rlhf-dpo.md):** KL penalty in RLHF is the same divergence; DPO's implicit reward model relates to the information bottleneck.

## References

1. Kingma, D. P., & Welling, M. (2014). Auto-Encoding Variational Bayes. *ICLR*. — The original VAE paper with the ELBO derivation.
2. Oord, A. V. D., Li, Y., & Vinyals, O. (2018). Representation Learning with Contrastive Predictive Coding. *arXiv:1807.03748*. — InfoNCE introduction.
3. Tishby, N., Pereira, F. C., & Bialek, W. (2000). The Information Bottleneck Method. *arXiv:physics/0004057*. — Foundational IB paper.
4. Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. *ICML*. — CLIP, which uses InfoNCE at scale.
5. Saxe, A. M., et al. (2018). On the information bottleneck theory of deep learning. *ICLR*. — Challenges to the IB phase transition claim.
6. Rissanen, J. (1978). Modeling by shortest data description. *Automatica*, 14(5), 465–471. — MDL principle.
7. Burgess, C. P., et al. (2018). Understanding disentangling in $\beta$-VAE. *arXiv:1804.03599*. — Beta-VAE analysis.

## Where to go next

- Continue your journey with [Entropy & KL Divergence](./entropy-kl-divergence.md)
- Explore [Probabilistic Generative Models](../../genai/llm-internals/index.md)
- See [Self-Supervised Learning](../../deep-learning/training-practices/self-supervised-learning.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Derive the ELBO: what are the two terms in its decomposition?", "options": ["Accuracy and regularization", "Reconstruction (expected log-likelihood) and KL divergence (regularization pushing q toward the prior)", "Encoder loss and decoder loss", "Latent variance and latent mean"], "correct": 1, "explanation": "The ELBO decomposes into E[log p(x|z)] (reconstruction: how well we recover x from latent code z) minus D_KL(q(z|x) || p(z)) (regularization: how close the approximate posterior is to the prior). Maximizing ELBO balances both objectives."}, {"question": "What does the InfoNCE loss maximize a lower bound on?", "options": ["Cross-entropy between positive and negative pairs", "Mutual information I(X; Y) >= log N - L_InfoNCE", "The ELBO of a variational autoencoder", "The signal-to-noise ratio of embeddings"], "correct": 1, "explanation": "InfoNCE is a cross-entropy for an (N+1)-way classification problem. At optimality, the cross-entropy equals log N - I(X; Y), so minimizing the loss maximizes the MI lower bound. The bound tightens as N (number of negatives) increases."}, {"question": "Why does VAE posterior collapse occur, and what are common fixes?", "options": ["The encoder has too many parameters; reduce model size", "The KL term dominates early training, pushing q(z|x) toward the decoder learns to use z; fixes include KL annealing and free bits", "The decoder is too powerful and ignores z; use a weaker decoder", "The prior is incorrectly specified; switch to a learned prior"], "correct": 1, "explanation": "Posterior collapse happens when the KL term forces q(z|x) close to the prior before the decoder learns to extract information from z. KL annealing (gradually increasing beta from 0 to 1) and free bits (per-dimension KL minimum) give the decoder time to learn to use the latent code."}, {"question": "What is the reparameterization trick and why is it necessary for VAEs?", "options": ["A method to initialize neural network weights", "It rewrites z = μ + σ ⊙ ε (ε ∼ N(0,I)) to move stochasticity out of the computation graph, enabling backpropagation through sampling", "A technique to reduce the dimensionality of the latent space", "A numerical integration method for the evidence"], "correct": 1, "explanation": "Without the reparameterization trick, gradients cannot flow through the random sampling step z ∼ q(z|x). By expressing z as a deterministic function z = μ + σ ⊙ ε where ε is independent noise, gradients can backpropagate through μ and σ to the encoder parameters φ."}]'></div>

<div class="flashcard-deck" data-deck-id="information-theoretic-ml" data-cards='[
  {"front": "What are the two terms in the ELBO decomposition?", "back": "E[log p(x|z)] (reconstruction: how well we recover x from latent code z) minus KL(q(z|x) || p(z)) (regularization: closeness of approximate posterior to prior)."},
  {"front": "What does the InfoNCE loss maximize a lower bound on?", "back": "Mutual information I(X; Y) >= log N - L_InfoNCE. Minimizing InfoNCE maximizes the MI lower bound, tightening as the number of negatives N increases."},
  {"front": "Why does VAE posterior collapse occur and how is it fixed?", "back": "The KL term dominates early training, pushing q(z|x) toward the prior before the decoder learns to use z. Fixes include KL annealing and free bits."},
  {"front": "What is the reparameterization trick and why is it necessary for VAEs?", "back": "z = mu + sigma * epsilon (epsilon ~ N(0,I)) moves stochasticity out of the computation graph, enabling backpropagation through sampling."},
  {"front": "What is the Information Bottleneck principle?", "back": "Find a representation Z that is maximally informative about target Y while being minimally informative about input X: max I(Z; Y) - beta I(Z; X)."},
  {"front": "What is the Minimum Description Length (MDL) principle?", "back": "The best model is the one that minimizes the total description length: L(model) + L(data | model). This connects Occam razor to information theory."}
]'></div>
