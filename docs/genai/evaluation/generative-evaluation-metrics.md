---
title: "Generative Evaluation Metrics"
tags:
  - evaluation
  - generative-ai
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Generative Evaluation Metrics

## TL;DR

Evaluating generative models requires measuring two things: output quality and distributional fidelity. **FID** (Fréchet Inception Distance) compares the mean and covariance of real and generated Inception-v3 features — it rewards outputs that match the real distribution in both average appearance and diversity. **Inception Score (IS)** measures how classifiable and diverse the generated images are but has no reference to real data. **CLIP Score** measures alignment between generated images and their text prompts by computing cosine similarity in CLIP embedding space. **LPIPS** (Learned Perceptual Image Patch Similarity) computes perceptual distance between pairs of images using a pretrained network's feature activations. No single metric captures all failure modes: FID can be gamed by distribution-matching without per-sample quality, IS misses in-domain diversity, CLIP score ignores visual fidelity, and LPIPS requires a reference image. Always report multiple metrics.

## Intuition

Imagine a teacher grading art students. FID is like comparing the class's average composition, color palette, and brushstroke variety to the masters — it catches when the class work differs statistically from the reference set. IS is like asking an art critic to categorize each painting into one of 100 styles (Impressionist, Cubist, etc.) — if the paintings span many styles and each is clearly recognizable, the class gets a high score. CLIP Score is like checking whether the student's painting matches the written assignment: "a blue vase with red flowers" — does the image actually depict that? LPIPS is like comparing two paintings side-by-side pixel-by-pixel but through the eyes of a trained artist who knows what visual differences matter.

The problem: no single judge sees everything. A student could produce only Impressionist works (high IS for those, bad FID for missing other styles). Or produce blurred copies of the masters (good FID, bad LPIPS against the assignment). Good evaluation uses all four.

```mermaid
flowchart TD
    M[Generated Images] --> FID[FID: Distributional Match]
    M --> IS[IS: Classifiability + Diversity]
    M --> CS[CLIP Score: Text-Image Alignment]
    M --> LP[LPIPS: Per-Pixel Perceptual Distance]

    FID -->|Low is better| C1[Compares to real images]
    IS -->|High is better| C2[No real reference needed]
    CS -->|High is better| C3[Measures prompt fidelity]
    LP -->|Low is better| C4[Requires reference image]

    C1 --> N[None is perfect alone]
    C2 --> N
    C3 --> N
    C4 --> N
    N --> BEST[Always report ≥2 metrics]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### FID (Fréchet Inception Distance)

FID computes the 2-Wasserstein distance between multivariate Gaussians fitted to real and generated image features from Inception-v3 (pool3 layer, 2048-dim):

$$ \text{FID} = \| \boldsymbol{\mu}_r - \boldsymbol{\mu}_g \|^2 + \text{Tr}\left( \boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\left( \boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g \right)^{1/2} \right) $$


| Symbol | Meaning |
|--------|---------|
| $\boldsymbol{\mu}_r$ | mean of real image features |
| $\boldsymbol{\mu}_g$ | mean of generated image features |
| $\boldsymbol{\Sigma}_r$ | covariance of real image features |
| $\boldsymbol{\Sigma}_g$ | covariance of generated image features |

FID captures both **fidelity** (the mean term: do generated images look right on average?) and **diversity** (the covariance term: does the generation have the right amount of variation?). Lower FID is better. A perfect score of 0 means the two feature distributions are identical.

Read this as: the first term penalizes average style differences; the second penalizes differences in how much the styles vary. A model that generates only one perfect face gets penalized by the covariance term even if the mean matches.

???+ eli5 "🧸 Explain Like I'm 5"
    Your class takes a test where each student gets a score profile (2048 numbers from Inception). Real students have a set of profiles. Fake students (from the AI) have another set. FID compares the average profile (mean) and how much profiles vary (covariance) between real and fake classes. If the AI class has the same average and same spread as the real class, FID = 0 — perfect mimic. If the AI class only creates one type of student profile, the spread is too narrow and FID goes up. Both the average and the variety must match.

**Mini-example:** Real features have $\mu_r = [0.5, 1.2, ...]$ and $\Sigma_r$ diagonal with $[0.1, 0.3, ...]$. Generated features have $\mu_g = [0.7, 1.0, ...]$, $\Sigma_g$ diagonal with $[0.05, 0.2, ...]$. The mean difference $(0.5-0.7)^2 + (1.2-1.0)^2 = 0.08$. The covariance difference: even with diagonal $\Sigma$, the trace of $(\Sigma_r + \Sigma_g - 2\sqrt{\Sigma_r\Sigma_g})$ adds $(0.1 + 0.05 - 2\sqrt{0.1 \times 0.05}) \approx 0.008$. Total FID ≈ 0.088.

**Limitations:**
- Sensitive to the feature extractor: change Inception-v3 to CLIP, and rankings change
- Doesn't detect per-sample quality — a model can average well but produce individual garbage
- Requires thousands of samples for stable estimates (typically 10K–50K)
- Biased: the sample FID underestimates the true FID for small sample sizes

### Inception Score (IS)

IS uses only generated images (no reference data):

$$ \text{IS} = \exp\left( \mathbb{E}_{x \sim p_g} \left[ \text{KL}\left( p(y \mid x) \;\|\; p(y) \right) \right] \right) $$


where $p(y \mid x)$ is the Inception-v3 class prediction for image $x$, and $p(y) = \mathbb{E}_{x \sim p_g}[p(y \mid x)]$ is the marginal class distribution over the generated set.

| Symbol | Meaning |
|--------|---------|
| $p(y \mid x)$ | class probability for image $x$ |
| $p(y)$ | marginal class distribution over all generated images |
| $p_g$ | generated image distribution |

Read this as: each image should be confidently classifiable (high $p(y \mid x)$ for one class), and the set should span classes evenly (high entropy of $p(y)$). The KL divergence captures both at once. Higher IS is better.

**Why IS is limited:**
- No reference to real data — a model that generates only classifiable, diverse images of *wrong* objects still gets a high IS
- Biased toward ImageNet classes (since Inception is trained on ImageNet)
- Sensitive to the number of samples and the Inception model used

### CLIP Score

CLIP Score measures the cosine similarity between image and text embeddings from the CLIP model:

$$ \text{CLIP Score} = \frac{1}{N} \sum_{i=1}^{N} \frac{\mathbf{e}_{\text{img}}^{(i)} \cdot \mathbf{e}_{\text{text}}^{(i)}}{\|\mathbf{e}_{\text{img}}^{(i)}\| \;\| \mathbf{e}_{\text{text}}^{(i)}\|} $$

???+ eli5 "🧸 Explain Like I'm 5"
    CLIP was trained to match images and their captions — images and texts of the same subject
    land near each other in embedding space. CLIP Score measures this alignment: encode each
    generated image and its prompt, compute cosine similarity (dot product normalized by magnitudes),
    and average across N pairs. A score near 1 means "the image is exactly what the prompt describes."
    A low score means the image and prompt ended up in different parts of embedding space — the
    model ignored part of the prompt, or hallucinated something unrelated. Typical scores cluster
    between 0.25 and 0.35 for standard text-to-image models.

Read this as: for each prompt-image pair, compute how aligned the CLIP representations are. Higher means the image better matches the prompt. Typical scores: 0.25–0.35 for well-aligned images in ViT-B/32.

**Limitations:**
- CLIP has blind spots: it struggles with spatial relationships (left/right, above/below), counting objects, and fine-grained attributes
- Doesn't measure visual quality — a blurry, artifact-ridden image that matches the prompt semantically can get a high score
- Prompts matter: a more specific prompt may have lower absolute scores than a vague one

### LPIPS (Learned Perceptual Image Patch Similarity)

LPIPS measures the perceptual distance between a reference image and a generated image using activations from a pretrained network (AlexNet, VGG, or SqueezeNet):

$$ d(x, x_0) = \sum_l \frac{1}{H_l W_l} \sum_{h,w} \| w_l \odot (\hat{y}_{hw}^l - \hat{y}_{0, hw}^l) \|_2^2 $$

???+ eli5 "🧸 Explain Like I'm 5"
    LPIPS measures how different two images look to the brain (not the pixel counter). It extracts
    feature maps from multiple layers l of a pretrained network (AlexNet/VGG) for both the generated
    image ŷ^l and the reference ŷ₀^l. At each spatial position (h,w), it computes the squared
    difference between the two normalized feature vectors, weighted by channel-wise importance
    weights w_l, then averages spatially. Summing across layers gives a perceptual distance: small
    d means the images look similar to the network (and thus to humans), even if the pixel values
    differ. Higher LPIPS = more perceptually different.

| Symbol | Meaning |
|--------|---------|
| $\hat{y}_{hw}^l$ | normalized activation at layer $l$, position $(h,w)$ for generated image |
| $\hat{y}_{0, hw}^l$ | corresponding activation for reference image |
| $w_l$ | learned channel-wise weights for layer $l$ |

Read this as: LPIPS extracts feature maps from multiple layers of a pretrained network, normalizes them, computes the squared L2 distance channel-wise, weights each channel, and averages spatially. Lower LPIPS means the images are more perceptually similar.

LPIPS correlates well with human judgment of image similarity because it operates in feature space, not pixel space. Two images can have high pixel MSE but low LPIPS if the perceptual content is preserved.

## Code Implementation

### Computing All Four Metrics

```python
import torch
import torch.nn as nn
import numpy as np
from scipy import linalg
from torchvision import models, transforms

class GenerativeMetrics:
    """Compute FID, IS, CLIP Score, and LPIPS for generated images."""

    def __init__(self, device="cuda"):
        self.device = device
        self.inception = models.inception_v3(weights="DEFAULT", transform_input=False)
        self.inception.fc = nn.Identity()  # remove classification head, get 2048-dim features
        self.inception.eval().to(device)

        # LPIPS: use precomputed weights for AlexNet feature layers
        self.lpips_net = models.alexnet(weights="DEFAULT").features.eval().to(device)
        self.lpips_weights = [
            torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0]),  # placeholder — use real LPIPS weights
        ]

        self.transform = transforms.Compose([
            transforms.Resize(299),
            transforms.CenterCrop(299),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def get_inception_features(self, images):
        """Extract 2048-dim Inception features for a batch of images.
        images: torch.Tensor [B, 3, H, W] normalized to [0, 1].
        """
        images = self.transform(images)
        with torch.no_grad():
            features = self.inception(images)
        return features.cpu().numpy()

    def compute_fid(self, real_features, gen_features):
        """Compute FID between real and generated feature sets."""
        mu_r, mu_g = real_features.mean(axis=0), gen_features.mean(axis=0)
        sigma_r = np.cov(real_features, rowvar=False)
        sigma_g = np.cov(gen_features, rowvar=False)

        diff = mu_r - mu_g
        covmean, _ = linalg.sqrtm(sigma_r @ sigma_g, disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fid = diff @ diff + np.trace(sigma_r + sigma_g - 2 * covmean)
        return float(fid)

    def compute_inception_score(self, images, splits=10):
        """Compute Inception Score using Inception-v3 classifier."""
        inception_clf = models.inception_v3(weights="DEFAULT").eval().to(self.device)
        images_299 = transforms.Resize(299)(images)
        images_299 = transforms.CenterCrop(299)(images_299)

        all_preds = []
        with torch.no_grad():
            logits = inception_clf(images_299)
            probs = torch.softmax(logits, dim=1)
            all_preds.append(probs.cpu().numpy())

        all_preds = np.concatenate(all_preds, axis=0)
        N = all_preds.shape[0]

        split_scores = []
        for i in range(splits):
            part = all_preds[i * N // splits: (i + 1) * N // splits]
            # KL(p(y|x) || p(y))
            py = np.mean(part, axis=0, keepdims=True)
            kl = np.sum(part * (np.log(part + 1e-12) - np.log(py + 1e-12)), axis=1)
            split_scores.append(np.exp(np.mean(kl)))

        return float(np.mean(split_scores)), float(np.std(split_scores))

    def compute_clip_score(self, images, texts, clip_model, clip_processor):
        """Compute CLIP score for image-text alignment."""
        inputs = clip_processor(text=texts, images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = clip_model(**inputs)
            img_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
            text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
            similarity = (img_embeds * text_embeds).sum(dim=-1)

        return similarity.mean().item()

    def compute_lpips(self, img1, img2):
        """Compute LPIPS distance between two image batches.
        img1, img2: [B, 3, H, W] normalized to [0, 1].
        """
        # Simple LPIPS approximation using conv1+relu features
        transform_224 = transforms.Compose([
            transforms.Resize(224),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        x1 = transform_224(img1)
        x2 = transform_224(img2)

        distance = 0.0
        with torch.no_grad():
            # Extract features from multiple layers
            for layer_idx, layer in enumerate(self.lpips_net[:12]):  # first few layers
                x1 = layer(x1)
                x2 = layer(x2)
                if isinstance(layer, nn.ReLU):
                    # Normalize channel-wise
                    norm1 = x1 / (x1.norm(dim=1, keepdim=True) + 1e-10)
                    norm2 = x2 / (x2.norm(dim=1, keepdim=True) + 1e-10)
                    diff = (norm1 - norm2).pow(2).mean(dim=[2, 3])
                    distance += diff.mean().item()

        return distance / (layer_idx + 1)

# Usage example:
# metrics = GenerativeMetrics()
# real_feats = metrics.get_inception_features(real_images)
# gen_feats = metrics.get_inception_features(gen_images)
# fid = metrics.compute_fid(real_feats, gen_feats)
# print(f"FID: {fid:.2f}")
```

## Interview Angle

- **"Why is FID preferred over Inception Score?"** — IS only measures generated images (no real reference), so a model generating diverse, classifiable but wrong images gets high IS. FID compares to real data, capturing both fidelity and diversity. IS also requires ImageNet classes, limiting it to object-centric datasets. FID works on any dataset.
- **"What are FID's failure modes?"** — (1) Sensitive to the feature extractor — switch Inception for CLIP and rankings change. (2) Sample-size dependent: under 10K samples, FID is unreliable. (3) Doesn't detect per-sample quality: a generator that averages well but produces individual trash can have good FID. (4) The biased estimator underestimates true FID with small N. (5) Doesn't measure text alignment.
- **"When would you use CLIP Score vs FID?"** — CLIP Score for text-alignment tasks (text-to-image, caption-guided editing). FID for unconditional or class-conditional generation quality. They measure different things — always report both for text-to-image models. A model can have good FID but bad CLIP Score (generates nice images that don't match prompt) or vice versa.
- **"How do you evaluate diversity in generative models?"** — FID's covariance term captures diversity but imperfectly. Use additional metrics: (1) Intra-class FID for conditional models; (2) Vendi Score (measures diversity via eigen-decomposition of similarity matrix); (3) Recall (fraction of real images matched by generated distribution); (4) Coverage (similar to recall but mode-proportional). Low recall = mode collapse.
- **"What's the problem with using pixel-wise metrics (MSE, PSNR) for generative models?"** — Pixel-wise metrics punish any shift even if perceptually identical. A shifted image by 1 pixel has high MSE but is visually identical. LPIPS fixes this by operating in feature space. For generation tasks, pixel metrics tell you almost nothing about quality.
- **"How many samples do you need for reliable FID?"** — At least 10K for stable estimates, 50K for reliable comparison between models. With 2K samples, the 95% confidence interval is roughly ±5 FID points. Always report confidence intervals or bootstrap estimates. Never claim "model A beats model B" on FID with fewer than 10K samples.
- **"What metric would you use for evaluating a super-resolution model?"** — LPIPS and DISTS (deep perceptual similarity) for perceptual quality. PSNR and SSIM for pixel-fidelity. FID for distributional match. No single metric works — super-resolution faces the perception-distortion tradeoff: algorithms that optimize PSNR produce blur, algorithms that optimize LPIPS produce sharp but potentially hallucinated details.

## Common Mistakes & Misconceptions

- **Reporting FID without sample size**: FID is biased and variance depends on N. Always report N. A paper claiming FID improvement with 5K samples is suspicious.
- **Using FID to compare across datasets**: FID values are not comparable across different datasets or even different feature extractors. An FID of 10 on FFHQ is not the same as FID of 10 on ImageNet.
- **Treating CLIP Score as a quality metric**: CLIP Score measures alignment, not quality. A blurry image that clearly shows the described content scores higher than a sharp image with poor prompt adherence.
- **Ignoring the Inception-v3 dependence**: All Inception-based metrics (FID, IS, KID) depend on the specific Inception-v3 checkpoint. Different checkpoints give different absolute scores. Compare only within the same paper or benchmark.
- **Believing lower FID always means better**: FID measures the distribution gap. A model can overfit the training distribution and get artificially low FID (memorization). Always check for memorization via nearest-neighbor retrieval.
- **Using IS for non-ImageNet data**: IS measures classifiability into ImageNet classes. For faces, landscapes, or medical images, IS is meaningless. The Inception network sees a face and assigns it an object class — there's no connection to actual quality.
- **Forgetting to normalize images consistently**: Metrics are sensitive to preprocessing. Different resize/crop strategies produce different scores. Standardize normalization to [0,1] or [-1,1] and always specify the pipeline.

## Connections

- **[GANs](../../deep-learning/architectures/gans.md)**: FID and IS were developed for GAN evaluation but apply to all generative models. The GAN page has an extended discussion of FID's role.
- **[Conditional GANs](../../deep-learning/architectures/conditional-gans.md)**: Conditional generation needs both FID (overall quality) and CLIP Score (condition adherence) for evaluation.
- **[Diffusion Models](../multimodal/diffusion-models.md)**: FID is the primary metric for comparing diffusion models. The diffusion page includes FID in its equations.
- **[LLM Evaluation Frameworks](llm-evaluation-frameworks.md)**: Text evaluation has analogous metrics (perplexity, BLEU, ROUGE, METEOR) that face similar limitations. Compare generative image evaluation with text evaluation to see the pattern.
- **[Human Evaluation](human-evaluation.md)**: All automatic metrics have blind spots. Human evaluation (A/B testing, Likert ratings, pairwise comparison) is the gold standard that metrics try to approximate.
- **[Benchmarks](benchmarks.md)**: Standard benchmarks (COCO, FID-30K, ImageNet) provide standardized evaluation protocols. Always follow the benchmark's preprocessing to get comparable numbers.
- **[Vision-Language Models](../multimodal/vision-language-models.md)**: CLIP is the backbone for CLIP Score. Understanding CLIP's training and limitations helps interpret CLIP Score results.

## Knowledge Check

<div class="quiz" data-questions='[
    {"question": "What two aspects of image generation does FID measure and how?", "options": ["Sharpness and color accuracy via pixel-wise comparison", "Fidelity (mean) and diversity (covariance) by comparing Inception-v3 feature distributions between real and generated images", "Classification accuracy and object count via Inception-v3 class probabilities", "Prompt alignment and visual quality via CLIP embeddings"], "correct": 1, "explanation": "FID compares mean and covariance of Inception-v3 features between real and generated sets. The mean term captures whether generated images look right on average (fidelity). The covariance term captures whether the generation has the right amount of variation (diversity). FID = ||μ_r - μ_g||² + Tr(Σ_r + Σ_g - 2(Σ_r Σ_g)^1/2)."},
    {"question": "Why does Inception Score (IS) not require real reference images, and why is this a limitation?", "options": ["IS uses a separate discriminator network trained on real images, making it slower", "IS only relies on class probabilities from generated images; a model generating diverse but wrong objects gets a high score because there is no comparison to real data", "IS measures pixel-level similarity which does not require reference images; it misses high-level semantic features", "IS is computed from the generator loss, which is independent of real data; it is biased toward larger generators"], "correct": 1, "explanation": "IS = exp(E_x[KL(p(y|x) || p(y))]) where p(y|x) is the Inception class prediction. It rewards confident classifications and diversity across classes. But if a model generates realistic images of objects that look like ImageNet classes but are semantically wrong, IS remains high — there is no reference to real data to catch the error."},
    {"question": "What does CLIP Score measure and what are its blind spots?", "options": ["It measures pixel-level reconstruction quality; blind to semantic content", "It measures cosine similarity between CLIP image and text embeddings; blind to spatial relationships, object counting, and visual quality", "It measures the diversity of generated images; blind to individual image quality", "It measures the FID between real and generated CLIP features; blind to dataset-specific attributes"], "correct": 1, "explanation": "CLIP Score computes cosine similarity between image and text embeddings from the CLIP model. Higher = better text alignment. Blind spots include: spatial relationships (CLIP struggles with left/right, above/below), counting objects, and crucially, visual quality — a blurry image that matches the prompt semantically scores higher than a sharp image with poor prompt adherence."},
    {"question": "How does LPIPS differ from pixel-wise metrics like MSE?", "options": ["LPIPS operates on pretrained network feature activations, correlating better with human perceptual judgment than pixel-space metrics", "LPIPS uses a smaller patch size than MSE for more localized comparisons", "LPIPS is computed on Inception-v3 features like FID but without the covariance term", "LPIPS measures the classification accuracy difference between two images rather than their visual similarity"], "correct": 0, "explanation": "LPIPS extracts feature maps from multiple layers of a pretrained network (AlexNet, VGG), normalizes them, computes L2 distance channel-wise, and averages across spatial locations. Thisoperates in perceptual feature space, not pixel space. Two images shifted by 1 pixel have high MSE but low LPIPS because the features capture content, not exact pixel positions."},
    {"question": "Why should you never report just one generative evaluation metric?", "options": ["It is against academic publishing guidelines to report a single metric", "Each metric has blind spots: FID misses per-sample quality and text alignment, IS misses real-world relevance, CLIP Score misses visual quality, LPIPS misses distributional properties. Multiple metrics reveal trade-offs", "A single metric cannot be computed reliably; you always need at least two for statistical validation", "The paper review process requires at least two metrics for acceptance"], "correct": 1, "explanation": "Every metric has failure modes. FID can be gamed by matching distribution statistics without per-sample quality. IS has no real reference. CLIP Score ignores visual fidelity. LPIPS requires a reference. Reporting only FID hides that your model might have poor prompt adherence (bad CLIP Score). Reporting only CLIP Score hides poor visual quality. Good evaluation triangulates with ≥2 metrics that measure complementary aspects."}
]'></div>

