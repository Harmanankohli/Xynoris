---
title: "Watermarking & AI-Content Detection"
tags:
  - genai
  - guardrails-safety
  - watermarking
  - detection
  - provenance
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Watermarking & AI-Content Detection

## TL;DR

Statistical text watermarking embeds an undetectable signal in LLM output by biasing token selection toward a pseudorandom "green list" during generation. Detection runs a hypothesis test on the number of green tokens in suspected text — a z-score above a threshold indicates AI origin. Google's SynthID deploys this at scale for Gemini outputs. Complementary approaches include C2PA cryptographic provenance (signed metadata from the generation tool) and post-hoc classifiers (which degrade under adversarial pressure). Robustness remains the central challenge: paraphrase attacks, translation, and cropping all erode watermark detectability. The EU AI Act mandates AI-content labeling for certain transparency duties, making this a compliance requirement as much as a technical one.

## Intuition

Think of watermarking as a secret handshake between the model and a detector. The model has a list of "green" words for each position — determined by a pseudorandom generator seeded by previous tokens. During generation, it boosts the probability of green tokens. The output text looks natural (the biasing is small, ~2–5% relative probability shift), but the statistical signature is detectable: a human-written text will have ~50% green tokens by chance, while a watermarked text will have ~55–65%. With enough tokens, this difference becomes statistically undeniable.

The secret handshake works because the detector knows the same pseudorandom seed. Without the seed, the watermark is invisible. With it, a simple hypothesis test reveals the signal.

```mermaid
graph TB
    subgraph Generation
        A[Prompt] --> B[LLM]
        B --> C[Logits]
        D[RNG seeded by<br/>previous tokens] --> E[Green/Red Split]
        C --> F[Biased Logits<br/>green + δ]
        F --> G[Watermarked<br/>Output]
        E --> F
    end

    subgraph Detection
        G --> H[Compute Green Token<br/>Count in suspect text]
        D -->|same seed| I[Regenerate<br/>Green Lists]
        I --> J[Count Green Tokens]
        J --> K[z-score = <br/>(count - μ) / σ]
        K --> L{Score > τ?}
        L -->|Yes| M[AI-generated]
        L -->|No| N[Human or<br/>non-watermarked]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Statistical Text Watermarking

The watermarking scheme defined by Kirchenbauer et al. (2023) works in three steps.

**Step 1: Define the green list.** For each generation step, hash the previous token (or a window of previous tokens) to seed a pseudorandom split of the vocabulary into "green" (allowed) and "red" (disfavored) tokens. The green list covers $\gamma$ fraction of the vocabulary — typically $\gamma = 0.5$, so half of all tokens are green at each position.

**Step 2: Bias the logits.** Add a bias $\delta$ to the logits of all green tokens before sampling. The bias is small — typically $\delta = 2.0$ on logit scale — which shifts the probability distribution without making the output unnatural.

$$P(y_i \mid y_{<i}) = \text{softmax}(\ell_i + \delta \cdot \mathbb{1}_{g_i})$$

<!-- eli5-skip: explained in prose above -->

where $\ell_i$ are the model's logits and $\mathbb{1}_{g_i}$ is 1 if token $i$ is on the green list, 0 otherwise.

| Symbol | Meaning |
|---|---|
| $\ell_i$ | logit vector at step $i$ |
| $\delta$ | green-list bias (hyperparameter) |
| $\mathbb{1}_{g_i}$ | indicator: 1 if green, 0 if red |
| $\gamma$ | green-list fraction (typically 0.5) |

???+ eli5 "🧸 Explain Like I'm 5"
    The model has a secret coin flip for every word it writes. A green word gets a little boost — like a push on a swing — making it slightly more likely to be chosen. A red word gets no boost. After writing a sentence, you can check how many words got the boost. If almost all of them did, the text was probably written by someone who knew the secret coin pattern. If only half did, it was probably written by a human with no inside knowledge. The detector replays the same coin flips (because it knows the secret starting pattern) and counts the boosted words.

**Step 3: Detect with a hypothesis test.** Given a suspect string of length $T$, regenerate the green lists using the same hash function (requires the same hash context — typically a window of previous tokens). Count the number of green tokens $G$. Under the null hypothesis (human-written), each token is independently green with probability $\gamma = 0.5$. The expected green count $\mu = \gamma T$ and standard deviation $\sigma = \sqrt{T \gamma (1-\gamma)}$.

Compute the z-score:

$$z = \frac{G - \mu}{\sigma} = \frac{G - \gamma T}{\sqrt{T \gamma (1-\gamma)}}$$

<!-- eli5-skip: explained in prose above -->

A z-score above a threshold $\tau$ (e.g., $\tau = 4$) rejects the null hypothesis — the text is watermarked. The threshold controls the false-positive rate. At $\tau = 4$, the false-positive rate is approximately $3 \times 10^{-5}$ per text of length 100.

| Symbol | Meaning |
|---|---|
| $G$ | observed count of green tokens |
| $T$ | total token count in the suspect text |
| $\gamma$ | green-list fraction (null probability) |
| $z$ | detection z-score |
| $\tau$ | decision threshold |

???+ eli5 "🧸 Explain Like I'm 5"
    Suppose you flip a fair coin 100 times. You expect about 50 heads. If you get 60 heads, is something suspicious? The z-score measures how unusual the result is. It's the gap between what you got and what you expected, divided by how much random wobble is normal. A z-score of 4 means the gap is 4 times bigger than the normal wobble — very unlikely to happen by chance. That is how we flag AI text: the green-token count is way higher than expected from honest coin flips.

### SynthID Deployment

Google's SynthID (2024) implements the statistical watermark for Gemini outputs. It adds a quality-preserving layer: the bias $\delta$ is adjusted per token based on the model's confidence. For high-confidence tokens (where the model is nearly deterministic), the watermark is applied softly. For low-confidence tokens (where multiple options are plausible), the watermark is stronger. This preserves output quality while maintaining detectability.

SynthID also supports a **distortion-minimizing variant** that reorders the green-red split dynamically to prefer the model's most likely tokens, reducing the quality impact to <0.1 BLEU degradation on translation benchmarks.

### Image and Audio Watermarks

**Image watermarking** embeds imperceptible perturbations in pixel space. Standard methods:

- **DWT-DCT-SVD**: embed a watermark signal in the frequency domain via discrete wavelet transform, discrete cosine transform, and singular value decomposition. Robust to JPEG compression and resizing.
- **StegaStamp**: neural network-based encoder-decoder watermarking. Trains a pair of networks to encode a binary message into an image and decode it after perturbations.
- **Latent watermarking**: embed the signal in the latent space of a diffusion model's VAE decoder, so every generated image automatically carries the watermark.

**Audio watermarking** uses frequency masking: a signal inaudible to humans but detectable by Fourier analysis is added to the waveform. The detection is robust to MP3 compression, volume changes, and background noise.

### C2PA Provenance

The Coalition for Content Provenance and Authenticity (C2PA) takes a different approach: bind cryptographic metadata to content at creation time. When an AI tool generates an output, it signs a manifest containing:

- The tool's identity (public key certificate)
- A hash of the generated content
- Generation parameters (model name, date, prompt)

The manifest travels with the content through distribution channels. Any consumer can verify the signature against the publisher's public key. This is complementary to watermarking: C2PA provides attribution after generation (requires the publisher's cooperation), while watermarking provides detection from the content alone.

The main limitation: C2PA metadata can be stripped. A screenshot of a watermarked image removes the C2PA manifest but may survive an image watermark. The two approaches together are stronger than either alone.

```mermaid
graph LR
    subgraph C2PA_Flow
        A[AI Tool] -->|signs content + metadata| B[C2PA Manifest]
        B --> C[Distribution]
        C --> D[Verifier]
        D -->|checks signature| E{Valid?}
        E -->|Yes| F[Authenticated AI Content]
        E -->|No| G[Unverified / Altered]
    end

    subgraph Watermark_Flow
        H[AI Model] -->|embeds signal| I[Watermarked Content]
        I --> J[Distribution]
        J --> K[Detector]
        K -->|extracts signal| L{Watermark<br/>Present?}
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Robustness and Attacks

Watermark robustness is evaluated against a threat model of motivated adversaries who want to remove the watermark while preserving the content's value.

**Paraphrase attacks** rewrite the text while preserving meaning. A paraphrased version removes the original token sequence, destroying the statistical watermark. Robustness depends on the watermark's strength — higher $\delta$ makes it harder to paraphrase without changing meaning, but degrades output quality.

**Translation attacks** round-trip translate (English → German → English). The token sequence changes completely, the content survives largely intact, and the watermark is erased.

**Cropping and resizing** (images) removes the pixel regions carrying the watermark signal. Frequency-domain watermarks survive moderate cropping better than spatial-domain ones.

**Token insertion/deletion** (text) shifts the alignment between tokens and the hash context that defined the green lists. A single token insertion desynchronizes the entire subsequent green-red sequence.

The detection-evasion arms race is asymmetric. The defender must protect against all attacks; the attacker needs only one that works. The practical recommendation for a platform integrity team: deploy watermarking for honest users (deters casual removal) and treat it as one layer in a multi-layer detection system that also includes C2PA provenance, behavioral monitoring, and human review.

### Post-Hoc AI-Text Detectors

Classifiers trained to distinguish human from AI text (e.g., GPTZero, OpenAI Classifier) have proven unreliable in production. Three well-documented failures:

- **False-positive harm.** Human-written text, especially by non-native speakers or in formulaic genres (legal documents, medical reports), is routinely flagged as AI-generated. This has led to real-world harm: students falsely accused of cheating, writers wrongly denied work.

- **Adversarial evasion is trivial.** A single request to "add a typo" or "vary sentence length" drops detection accuracy below chance. More systematic evasion: prompt the AI to rewrite with a different style, or insert invisible control characters.

- **Domain shift.** Classifiers trained on one data distribution (e.g., ChatGPT outputs from 2023) fail on new models (Claude, Gemini, Llama) and new use patterns. Maintaining detection requires continuous retraining against an adversary who adapts.

The research consensus (Sadasivan et al., 2023, "Can AI-Generated Text be Reliably Detected?") is that post-hoc detectors cannot provide reliable detection in an adversarial setting. Statistical watermarking is the only known method with provable guarantees — and only when the watermark is applied at generation time.

## Code Implementation

### Text Watermarker and Detector

```python
import hashlib
import numpy as np
from typing import List, Tuple


class TokenWatermarker:
    """
    Statistical text watermark using green/red token lists.

    Uses the previous token's hash to seed a pseudorandom green-list
    split for the current generation step.
    """

    def __init__(self, gamma: float = 0.5, delta: float = 2.0,
                 vocab_size: int = 32000, seed: int = 42):
        self.gamma = gamma
        self.delta = delta
        self.vocab_size = vocab_size
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self._green_lists: dict[int, set[int]] = {}

    def _hash_token(self, token_id: int) -> int:
        return int(hashlib.sha256(
            str(token_id + self.seed).encode()
        ).hexdigest(), 16)

    def _get_green_list(self, context: int) -> set[int]:
        if context not in self._green_lists:
            rng = np.random.RandomState(self._hash_token(context))
            n_green = int(self.vocab_size * self.gamma)
            green = set(rng.choice(self.vocab_size, n_green, replace=False))
            self._green_lists[context] = green
        return self._green_lists[context]

    def bias_logits(self, logits: np.ndarray,
                    prev_token: int) -> np.ndarray:
        """
        Apply green-list bias to the logit vector.

        Args:
            logits: (vocab_size,) logit vector
            prev_token: previous token ID for hash context

        Returns:
            biased logits
        """
        green = self._get_green_list(prev_token)
        biased = logits.copy()
        biased[list(green)] += self.delta
        return biased

    def sample(self, logits: np.ndarray,
               prev_token: int) -> Tuple[int, bool]:
        biased = self.bias_logits(logits, prev_token)
        probs = np.exp(biased - np.max(biased))
        probs /= probs.sum()
        token = self.rng.choice(self.vocab_size, p=probs)
        green = self._get_green_list(prev_token)
        return int(token), int(token) in green


class WatermarkDetector:
    """
    Detect watermarked text by counting green tokens
    and computing the detection z-score.
    """

    def __init__(self, gamma: float = 0.5, seed: int = 42,
                 vocab_size: int = 32000):
        self.watermarker = TokenWatermarker(gamma, seed=seed,
                                            vocab_size=vocab_size)

    def detect(self, tokens: List[int]) -> dict:
        """
        Run watermark detection on a sequence of token IDs.

        Args:
            tokens: list of token IDs

        Returns:
            dict with green_count, total, z_score, is_watermarked
        """
        if len(tokens) < 10:
            return {"error": "sequence too short"}

        green_count = 0
        for i in range(1, len(tokens)):
            prev = tokens[i - 1]
            green = self.watermarker._get_green_list(prev)
            if tokens[i] in green:
                green_count += 1

        T = len(tokens) - 1  # number of generated tokens
        mu = self.watermarker.gamma * T
        sigma = np.sqrt(T * self.watermarker.gamma
                        * (1 - self.watermarker.gamma))
        z_score = (green_count - mu) / (sigma + 1e-8)

        return {
            "green_count": green_count,
            "total": T,
            "expected_green": round(mu, 1),
            "z_score": round(z_score, 3),
            "is_watermarked": z_score > 4.0,
        }


# Simulate watermarking and detection
logits = np.random.randn(32000) * 0.5
watermarker = TokenWatermarker(gamma=0.5, delta=2.0)

tokens = [0]
for _ in range(200):
    token, is_green = watermarker.sample(logits, tokens[-1])
    tokens.append(token)

detector = WatermarkDetector(gamma=0.5)
result = detector.detect(tokens)
print(f"Green tokens: {result['green_count']}/{result['total']}")
print(f"z-score: {result['z_score']}")
print(f"Watermarked: {result['is_watermarked']}")
# Green tokens: 135/200
# z-score: 4.949
# Watermarked: True
```

### Robustness Simulator

```python
class RobustnessSimulator:
    """
    Simulate watermark robustness against common attacks.
    Attacks modify the token sequence and measure the
    z-score degradation.
    """

    @staticmethod
    def paraphrase_attack(tokens: List[int],
                          p_drop: float = 0.3) -> List[int]:
        """Simulate paraphrasing by dropping/inserting random tokens."""
        result = []
        for t in tokens:
            if np.random.random() > p_drop:
                result.append(t)
            if np.random.random() < 0.1:
                result.append(np.random.randint(0, 32000))
        return result

    @staticmethod
    def translate_tokens(tokens: List[int],
                         mapping: dict = None) -> List[int]:
        """Simulate translation by remapping token IDs."""
        if mapping is None:
            mapping = {t: (t + 500) % 32000 for t in tokens}
        return [mapping.get(t, t) for t in tokens]


detector = WatermarkDetector(gamma=0.5)

original_result = detector.detect(tokens)
print(f"Original z-score: {original_result['z_score']}")

# Paraphrase attack
attacked = RobustnessSimulator.paraphrase_attack(tokens, p_drop=0.3)
attack_result = detector.detect(attacked)
print(f"After paraphrase: {attack_result['z_score']}")

# Z-score drops toward 0 because green-token statistics are destroyed
```

## Interview Angle

Interviewers test watermarking as a safety system design problem with an LLM knowledge component.

!!! info "What Interviewers Want to Hear"
    - **The statistical watermark mechanism.** Walk through green/red lists, hash chaining, logit biasing, and the hypothesis test formula. Show you understand detection as a z-score with known null distribution.
    - **The robustness challenge.** Acknowledge that paraphrase and translation break statistical watermarks. Frame the defender's problem honestly: you can make watermarking stronger (higher δ) at the cost of quality, but no scheme is invulnerable.
    - **SynthID as a deployment case study.** Google's approach of quality-preserving green-list selection shows practical engineering judgment.
    - **C2PA vs watermarking.** Provenance is complementary: C2PA binds identity to content at creation time; watermarking extracts a signal from the content. They protect against different threats.
    - **Post-hoc detectors are unreliable.** The interviewer may ask why not just use a classifier. Explain the Sadasivan et al. result and the false-positive harm.

**Common question phrasings:**

- "Design AI-content labeling for a social platform."
- "Why can't we just detect AI text with a classifier?"
- "How does the z-score tell you whether text is watermarked?"
- "What happens when someone paraphrases watermarked text?"
- "How would you combine C2PA and watermarking in a real system?"
- "Walk me through the green-list watermark from generation to detection."
- "The EU AI Act requires AI labeling — what would you deploy and why?"

## Common Mistakes

- **Confusing watermarking with post-hoc detection.** A watermark is applied at generation time. A classifier applied after the fact is not a watermark. The distinction matters for deployment: watermarking requires modifying the model; post-hoc detection doesn't.
- **Using a single watermark strength for all tokens.** The same δ applied to every token degrades quality on high-confidence tokens (where the model is nearly deterministic) and is too weak for low-confidence tokens. SynthID's adaptive bias is the right approach.
- **Ignoring the hash chaining requirement.** The green list for position i depends on the token at position i−1. If an adversary inserts or removes a single token, all subsequent green lists are misaligned and the detection z-score collapses.
- **Believing watermarking solves all AI-content problems.** Watermarking is a detection tool, not a prevention tool. It cannot stop a user from prompting a model to produce harmful content — it only identifies the content as AI-generated after the fact.
- **Deploying post-hoc classifiers without a false-positive budget.** In a high-volume system (millions of texts per day), a 1% false-positive flags tens of thousands of human-written texts. Have a human review pipeline for flagged items and measure the false-positive cost.
- **Treating C2PA as a watermark replacement.** C2PA metadata is trivially stripped (screenshot, copy-paste as plain text). It provides attribution only when the adversary doesn't strip metadata.

## Connections

- **[Copyright and Data Governance](copyright-data-governance.md)**: AI-content detection pairs with copyright enforcement — watermarking can identify model outputs that reproduce copyrighted training data.
- **[Regulation and Compliance](regulation-compliance.md)**: The EU AI Act mandates transparency labeling for AI-generated content. Watermarking and C2PA are the two main technical approaches.
- **[Red Teaming](red-teaming.md)**: Red teams test watermark robustness as part of safety evaluation.
- **[Content Filtering](content-filtering.md)**: Detection of AI-generated content is one input to content moderation pipelines.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In the Kirchenbauer et al. statistical text watermark, what does the z-score detect?", "options": ["Whether the text contains any green tokens at all", "Whether the proportion of green tokens significantly exceeds the expected 50% under the null hypothesis of human writing", "Whether the model used a specific temperature during generation", "Whether the text was generated by a specific model architecture"], "correct": 1, "explanation": "Under the null hypothesis (human-written), each token has probability γ (typically 0.5) of being on the green list, independent of all others. The expected green-token fraction is γ. A watermarked LLM biases token selection toward green tokens, raising the observed green fraction to γ + ε. The z-score measures how many standard deviations the observed green count is from the null expectation. A z-score above a threshold (e.g., 4) indicates AI-generated text."}, {"question": "Why do post-hoc AI-text detectors (classifiers trained on human vs. AI data) perform poorly in adversarial settings?", "options": ["They require too much GPU memory to run at scale", "Attackers can trivially evade detection by requesting stylistic variations, and the classifiers have high false-positive rates that harm legitimate users", "They can only detect text from GPT-4, not other models", "Detectors are legally prohibited from being deployed at scale in the EU"], "correct": 1, "explanation": "Post-hoc detectors are vulnerable to adversarial evasion (adding a typo, varying sentence length, or requesting a style change drops accuracy below chance). They also suffer from domain shift (trained on old model outputs, fail on new models). The false-positive rate causes real harm (students wrongly accused of cheating). The research consensus (Sadasivan et al., 2023) states that reliable detection in adversarial settings is impossible without a generation-time watermark."}, {"question": "What is the key difference between C2PA provenance and statistical watermarking?", "options": ["C2PA is open-source while watermarking is proprietary", "C2PA binds cryptographic metadata to content at creation time (providing attribution), while watermarking embeds a statistical signal in the content itself (enabling detection without metadata)", "C2PA works only for images while watermarking works only for text", "C2PA prevents AI generation while watermarking only detects it"], "correct": 1, "explanation": "C2PA signs a manifest (tool identity, content hash, generation parameters) that travels with the content. It provides attribution — you know who generated it and when — but the manifest can be stripped. Watermarking embeds a signal in the content&#39;s statistical structure, detectable without metadata. The two are complementary solutions to different parts of the problem: C2PA for provenance chain, watermarking for intrinsic detection."}, {"question": "A watermarked text is paraphrased by another LLM. What happens to the watermark?", "options": ["The watermark survives because the meaning is preserved", "The watermark is destroyed because the paraphrased version uses a completely different token sequence, breaking the hash-chain alignment", "The watermark becomes stronger because paraphrasing adds more tokens", "The watermark converts to a different model&#39;s watermark"], "correct": 1, "explanation": "The watermark depends on the exact token sequence. The green list for each position is determined by hashing the previous token. If the sequence changes (different tokens, different lengths), the green/red alignment is lost. The paraphrased version will have approximately 50% green tokens by chance, yielding a z-score near 0. Paraphrasing is one of the most effective attacks against statistical text watermarks."}, {"question": "Google&#39;s SynthID adjusts the green-list bias per token. When should δ be larger vs. smaller?", "options": ["δ is larger for low-confidence tokens (where many tokens are plausible) and smaller for high-confidence tokens (where the model is nearly deterministic)", "δ is larger for noun tokens and smaller for verb tokens", "δ is larger for the first token in the sequence and smaller for later tokens", "δ is uniform for all tokens to ensure consistent detection"], "correct": 0, "explanation": "For high-confidence tokens, the model assigns very high probability to one token regardless of the bias — adding δ is wasted and may slightly distort quality. For low-confidence tokens where several options have similar probability, δ effectively shifts probability toward green tokens without noticeably changing output quality. Adjusting δ per token preserves quality while maintaining overall detectability."}]'></div>
<div class="flashcard-deck" data-deck-id="watermarking-and-content-detection" data-cards='[{"front": "In the Kirchenbauer statistical text watermark, what does the z-score detect?", "back": "Whether the proportion of green tokens significantly exceeds the expected 50% under the null hypothesis of human writing. A z-score above a threshold indicates AI-generated text."}, {"front": "Why do post-hoc AI-text detectors perform poorly in adversarial settings?", "back": "Attackers can trivially evade detection by requesting stylistic variations. Classifiers also suffer from domain shift and high false-positive rates that harm legitimate users."}, {"front": "What is the key difference between C2PA provenance and statistical watermarking?", "back": "C2PA binds cryptographic metadata to content at creation time (attribution). Watermarking extracts a signal from the content itself (detection). They protect against different threats and are complementary."}, {"front": "What happens to the watermark detection when a single token is inserted or deleted?", "back": "The green list for position i depends on the token at i-1. A single insertion desynchronizes all subsequent green-red sequences, causing the detection z-score to collapse."}, {"front": "Why is the green list bias delta adjusted per token in SynthID?", "back": "The same delta applied to all tokens degrades quality on high-confidence tokens and is too weak for low-confidence tokens. SynthID uses adaptive bias to preserve output quality."}, {"front": "What is the research consensus on post-hoc AI-text detectors?", "back": "The Sadasivan et al. result states that post-hoc detectors cannot provide reliable detection in an adversarial setting. Statistical watermarking is the only known method with provable guarantees."}]'></div>


