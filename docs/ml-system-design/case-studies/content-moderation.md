---
title: Design a Content Moderation System
tags:
  - ml-system-design
  - case-studies
  - content-moderation
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Content Moderation System

???+ eli5 "🧸 Explain Like I'm 5"
    Content moderation is the AI bouncer that reviews every post, image, and video uploaded to a platform to catch hate speech, violence, spam, and nudity — at 500,000 pieces per minute. No human team can review that volume, so ML models do the first pass, flagging likely violations for human review. The hard part: balancing speed (not slowing down legitimate posts), precision (not wrongly banning innocent content), and recall (catching the worst stuff quickly).

## Problem Statement

Design a content moderation system for a user-generated content platform (social media, marketplace, or forum) with 100M+ daily active users. The system must automatically detect and flag policy-violating content (hate speech, violence, spam, nudity, misinformation) across text, images, and video. Handle 500K pieces of new content per minute with a moderation decision latency target of <5 seconds for text and <30 seconds for images.

## Clarifying Questions to Ask

- **Content types**: Are we moderating text, images, video, audio, or all of the above? Each modality requires different models.
- **Policy categories**: What are the specific violation categories? Hate speech, harassment, spam, nudity, violence, misinformation, self-harm? Each has different severity and false-positive tolerance.
- **Action types**: Is the output a binary (allow/remove), or do we need a multi-level action (allow, limit distribution, add warning label, remove, escalate to law enforcement)?
- **Human-in-the-loop**: What fraction of content should be auto-decided vs. sent to human reviewers? What's the reviewer capacity?
- **Multilingual**: How many languages must be supported? Low-resource languages have far less training data.

## High-Level Architecture

```mermaid
graph LR
    A[New Content Upload] --> B[Content Ingestion]
    B --> C[Text Extractor]
    B --> D[Image Processor]
    B --> E[Video Frame Sampler]
    
    C --> F[Text Classifier<br/>Multi-label]
    D --> G[Image Classifier<br/>Multi-label]
    E --> G
    D --> H[OCR + Text Pipeline]
    H --> F
    
    F --> I[Ensemble Decision<br/>Layer]
    G --> I
    
    I --> J{Confidence?}
    J -->|High Confidence<br/>Violation| K[Auto-Remove]
    J -->|High Confidence<br/>Safe| L[Auto-Allow]
    J -->|Uncertain| M[Human Review Queue]
    
    M --> N[Reviewer Decision]
    N --> O[Feedback to<br/>Training Pipeline]
    
    K --> P[Appeal System]
    P --> Q[Appeal Review]
    Q --> O
    
    R[User Reports] --> M
    
    S[Content DB] --> T["Analytics &<br/>Policy Dashboard"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **multi-label, multi-class classification** problem. Each piece of content can violate zero, one, or multiple policy categories simultaneously. For each category, the model outputs a probability of violation.

Additionally, it's a **cascaded system** — lightweight models filter obvious cases, and heavyweight models handle ambiguous ones.

### Objective Function

- **Per-category binary cross-entropy**: Since it's multi-label, train one sigmoid output per policy category. Sum the losses across categories.
- **Asymmetric loss weighting**: False negatives (missed violations) on severe categories (child safety, terrorism) are weighted 10-100x higher than false positives. False positives on borderline categories (hate speech) are penalized more to reduce over-censorship.
- **Focal loss variant**: Down-weights easy examples (obvious spam, clear safe content) to focus on borderline cases.

### Evaluation Metrics

| Metric | Why |
|--------|-----|
| Per-category Precision & Recall | Different categories have different tolerance for errors |
| Severe violation recall | Must be >99% for CSAM, terrorism |
| Overall false positive rate | Must stay <1% to avoid mass over-censorship |
| Latency p95/p99 | User experience: <5s for text, <30s for images |
| Human review queue size | Must stay within reviewer capacity (~10% of content) |
| Time-to-action | From upload to moderation decision |

## Step 2: Data

### Data Sources

- **Historical moderation decisions**: 1B+ labeled content pieces with moderation outcomes (allowed, removed, appealed, appeal upheld/overturned).
- **User reports**: 10M+ user reports per month with reporter-provided category labels (noisy but valuable).
- **Appeal outcomes**: Gold-standard labels when users contest decisions and human reviewers re-evaluate.
- **Policy-specific datasets**: Curated hate speech datasets (e.g., HateSpeech18, Gab Hate Corpus), NSFW datasets, violence detection datasets.
- **Multilingual data**: Translated datasets and language-specific corpora for low-resource languages.

### Feature Engineering

- **Text features**: Token embeddings (from pretrained LLM), character n-grams, profanity keyword match scores, sentiment polarity, toxicity score (from a pretrained toxicity classifier), semantic similarity to known violations.
- **Image features**: CNN embeddings (from pretrained vision model), NSFW score, violence score, text-in-image (OCR) features fed into text pipeline.
- **User features**: Account age, historical violation rate, report-to-post ratio, follower count, verification status.
- **Contextual features**: Time of day, posting velocity (spam signal), thread/comment depth, community/group violation rate.

### Labeling

- **Automated labels**: Pretrained classifiers for bootstrapping (NSFW detection, spam detection).
- **Human labels**: Professional content moderators label a stratified sample (oversample uncertain and reported content). ~100K labels/day.
- **Weak supervision**: Use user reports as noisy positive labels, content that was live for 30+ days without reports as weak negatives. Apply Snorkel-style label functions.

## Step 3: Model

### Text Moderation

- **Model**: Fine-tuned multilingual transformer (XLM-RoBERTa-Large, 550M params) with a multi-label classification head (one sigmoid per policy category).
- **Why XLM-R**: Supports 100+ languages with strong cross-lingual transfer. A single model handles multilingual content without per-language models.
- **Training**: Fine-tune on 500M labeled text examples across all policy categories. Use mixed-precision training on 16x A100 GPUs. ~12 hours per training run.
- **Inference optimization**: Export to ONNX. Use quantization (INT8) for 2x speedup with <0.5% accuracy loss. Latency: ~10ms per text on CPU.

### Image Moderation

- **Model**: EfficientNet-V2-L backbone with multi-label classification heads for: NSFW, violence/gore, hate symbols, drugs, weapons.
- **Why EfficientNet-V2**: It hits the sweet spot on the accuracy/latency curve. 120M params, ~15ms inference per image on GPU. Smaller models miss violations, larger models can't keep up with 500K items per minute.
- **Additional pipeline**: OCR (Tesseract or PaddleOCR) to extract text from images/memes, then feed extracted text into the text moderation model.
- **Video handling**: Sample 1 frame per second. Run image classifier on each frame. Aggregate frame-level scores (max score across frames). For long videos, sample sparsely (1 frame/5s) first, then densely sample flagged segments.

### Ensemble & Decision Layer

- **Score fusion**: `final_score[c] = α * text_score[c] + β * image_score[c] + γ * context_score[c]` where weights are tuned per category.
- **Thresholds**: Per-category thresholds calibrated on a held-out set:
  - Auto-remove if score > 0.95 (high confidence violation).
  - Auto-allow if score < 0.10 (high confidence safe).
  - Queue for human review if 0.10 ≤ score ≤ 0.95.
  - Category-specific: CSAM threshold is 0.50 (very aggressive), hate speech threshold is 0.90 (more conservative to avoid over-censorship).

### Scale

- **Text model**: 550M params. ONNX INT8 quantized: ~10ms per text on CPU. ~50 pods at 2K QPS each.
- **Image model**: 120M params. ~15ms per image on GPU. ~100 GPU pods at 700 QPS each.
- **OCR**: ~50ms per image. Runs in parallel with image classifier.

## Step 4: Serving & Inference

### Serving Flow

```text
Content upload (500K items/min ≈ 8.3K items/sec)
  → Content ingestion (Kafka): ~10ms
  → Parallel processing:
      → Text extraction / OCR: ~50ms
      → Image classification (GPU): ~15ms
  → Text classification (CPU): ~10ms
  → Score fusion & thresholding: ~2ms
  → Decision:
      → Auto-remove (score > 0.95): immediate action
      → Auto-allow (score < 0.10): immediate pass
      → Human review queue (middle zone)
  → Total: <100ms for auto-decisions
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Content throughput | 500K items/min (8.3K/sec) |
| Text classification latency | ~10ms p99 |
| Image classification latency | ~15ms p99 (GPU) |
| End-to-end (auto-decision) | <100ms |
| Human review queue | ~5-10% of content |
| Reviewer SLA | 4 hours for flagged content |
| Model retraining frequency | Weekly |
| Languages supported | 50+ |
| Policy categories | 10-15 |

### Infrastructure

- **GPU cluster**: 100 GPU pods (T4 or A10G) for image/video classification. Auto-scaled based on queue depth.
- **CPU cluster**: 50 pods for text classification (ONNX INT8).
- **Kafka**: 50 partitions, 3 replicas. Handles 8.3K events/sec with headroom for spikes (3x).
- **Human review platform**: Custom workbench with reviewer queue management, inter-annotator agreement tracking, and escalation workflows.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Golden evaluation set**: 100K human-labeled examples, refreshed monthly. Stratified across categories and languages.
- **Metrics**: Per-category precision/recall, confusion matrix analysis, false positive analysis (what types of safe content are being incorrectly flagged).

### A/B Testing

- **Threshold tuning**: A/B test different auto-remove thresholds on 1% of traffic (shadow mode — score but don't act). Measure impact on user reports, appeal rates, and reviewer workload.
- **New model rollout**: Shadow deployment for 1 week → 5% canary → full rollout.

### Continuous Improvement

- **Reviewer feedback loop**: Every human review decision becomes a training label. Retrain weekly with fresh labels.
- **Appeal analysis**: Track appeal overturn rate by category. High overturn rate = model is miscalibrated for that category.
- **Policy drift**: When policies change (new categories, updated definitions), retrain with updated labels within 48 hours.
- **Adversarial content**: Monitor for evasion techniques (leetspeak, Unicode substitution, image perturbations). Augment training data with adversarial examples.

## Step 6: Edge Cases & Scale

### Multilingual Challenges

- Low-resource languages have limited training data. Use cross-lingual transfer from XLM-R and augment with machine-translated training data.
- Code-switching (mixing languages in one post) is common. Train on multilingual code-switched corpora.

### Contextual Moderation

- Some content is benign in one context but harmful in another (e.g., medical images, news reporting on violence). Use contextual features (community type, news source flag) to adjust thresholds.
- Satire and humor are frequently misclassified. A dedicated satire detector or a higher threshold for humor-heavy communities can reduce false positives.

### Scale Spikes

- Viral events (breaking news, trending challenges) can cause 10-50x spikes in content volume. Auto-scale GPU/CPU pods based on Kafka consumer lag.
- Pre-compute moderation scores for trending hashtags/topics to reduce redundant classification.

### Evasion & Adversarial Attacks

- Users evade text filters with misspellings, Unicode substitution, and coded language. Use character-level models and embedding-based similarity to catch these.
- Image perturbations (slight rotations, overlays, color shifts) can fool classifiers. Augment training with adversarial perturbations and use ensemble models with different architectures.

## Common Mistakes

1. **Over-relying on keyword lists**: Keyword matching catches obvious violations but is trivially evaded. ML models capture semantic meaning and context.
2. **Same threshold for all categories**: CSAM requires near-zero tolerance (threshold 0.50), while spam can tolerate more false negatives (threshold 0.80). Calibrate per category.
3. **Ignoring appeals data**: Appeal overturns are the highest-quality feedback signal. If 30% of hate speech removals are overturned on appeal, your model is over-censoring.
4. **No human-in-the-loop**: Fully automated systems make systematic errors at scale. Even 5% human review catches calibration drift and policy misalignment.
5. **Not handling content evolution**: Language evolves. New slang, memes, and coded references emerge constantly. A model trained 6 months ago will miss new forms of violations. Retrain frequently with fresh data.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Requirements | 100M DAU, 500K items/min, text + image + video, 10-15 policy categories |
| 3-7 min | System Architecture | Cascaded pipeline: fast filter → ML classification → human review |
| 7-12 min | Text Moderation | XLM-R multilingual, multi-label, ONNX INT8, 10ms inference |
| 12-16 min | Image/Video Moderation | EfficientNet-V2, OCR for memes, frame sampling for video |
| 16-20 min | Decision Layer | Per-category thresholds, auto-remove/allow/human-review zones |
| 20-24 min | Human-in-the-Loop | Review queue, appeal feedback loop, reviewer calibration |
| 24-27 min | Scale & Infrastructure | GPU cluster auto-scaling, Kafka throughput, multilingual support |
| 27-30 min | Edge Cases | Adversarial evasion, contextual moderation, policy drift |

## Walkthrough

???+ example "Step 1: Requirements"

    Platform with 100M+ DAU generates 500K pieces of new content/min (8.3K/sec) across text, images, and video. Decision latency: <5s for text, <30s for images. 10–15 policy categories (hate speech, violence, spam, nudity, misinformation). Auto-decisions must cover >90 % of content; human review queue must stay within reviewer capacity (~5–10 %). Severe violation recall (CSAM, terrorism) must exceed 99 %.

??? example "Step 2: Metrics"

    | Metric | Target | Why |
    |--------|--------|-----|
    | Per-category precision | > 0.95 for auto-remove | Avoid over-censorship |
    | Severe violation recall | > 99 % | CSAM, terrorism — zero tolerance |
    | Overall false positive rate | < 1 % | Mass over-censorship destroys trust |
    | Text latency p95 | < 5s | User experience |
    | Image latency p95 | < 30s | User experience |
    | Human review queue | 5–10 % of content | Within reviewer capacity |

??? example "Step 3: Data & Features"

    1B+ historical moderation decisions with outcomes (allow/remove/appeal). 10M+ user reports/month (noisy labels). Appeal outcomes provide gold-standard labels. Policy-specific datasets (HateSpeech18, NSFW corpora). **Features:** token embeddings + character n-grams + profanity scores for text; CNN embeddings + NSFW scores for images; user features (account age, violation rate, report-to-post ratio); contextual features (posting velocity, community violation rate). Weak supervision via Snorkel-style label functions.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[Text Input] --> B[XLM-RoBERTa-Large<br/>550M params]
        C[Image Input] --> D[EfficientNet-V2-L<br/>120M params]
        C --> E[OCR Pipeline]
        E --> B
        B --> F[Multi-label Head<br/>10-15 categories]
        D --> F
        F --> G{Score Fusion}
        G -->|Score > 0.95| H[Auto-Remove]
        G -->|Score < 0.10| I[Auto-Allow]
        G -->|0.10-0.95| J[Human Review]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    Text moderation uses XLM-RoBERTa-Large (550M params) with multi-label sigmoid heads — trained on 500M examples across 100+ languages. Image moderation uses EfficientNet-V2-L (120M params, ~15ms inference on GPU). OCR (Tesseract/PaddleOCR) extracts text from images for the text pipeline. Score fusion: `final_score[c] = α·text_score[c] + β·image_score[c] + γ·context_score[c]`. Thresholds are per-category (CSAM: 0.50, hate speech: 0.90).

??? example "Step 5: Serving & Monitoring"

    Text model: ONNX INT8 quantized, ~10ms per text on CPU, 50 pods at 2K QPS each. Image model: 100 GPU pods (T4/A10G) at 700 QPS each. Kafka (50 partitions, 3 replicas) ingests 8.3K events/sec with 3× spike headroom. **Monitoring:** golden evaluation set (100K labels, refreshed monthly), per-category precision/recall, appeal overturn rate (high overturn = miscalibration), adversarial evasion tracking (leetspeak, Unicode substitution, image perturbations). Weekly retraining with fresh reviewer labels. Policy drift triggers retraining within 48 hours.

<div class="quiz" data-questions='[{"question": "Why does the content moderation system use different confidence thresholds for different policy categories?", "options": ["All categories use the same threshold for consistency", "Different categories have different false-positive tolerance: CSAM requires near-zero tolerance (threshold 0.50) while spam can tolerate more false negatives (threshold 0.80)", "Thresholds are randomly assigned during training", "Lower thresholds are always better for all categories"], "correct": 1, "explanation": "Severe violations like CSAM demand aggressive detection with very low thresholds to minimize missed content, even at the cost of more false positives. Categories like spam or clickbait use higher thresholds to avoid over-censoring legitimate content."}, {"question": "How does the system handle video content moderation given the volume of video frames?", "options": ["It processes every frame of every video at full resolution", "It samples 1 frame per second, runs the image classifier on each frame, and aggregates scores. For long videos, it samples sparsely first then densely re-samples flagged segments.", "It only moderates the thumbnail image of videos", "It skips video moderation due to computational cost"], "correct": 1, "explanation": "Processing every frame is prohibitively expensive. The system samples at 1fps, classifies each frame, and takes the max score. For long videos, sparse sampling (1 frame/5s) is used first, and only flagged segments get dense sampling for precision."}, {"question": "What is the role of the human review queue in the cascaded moderation pipeline?", "options": ["Human reviewers process all content before ML models run", "Content with confidence scores between the auto-remove and auto-allow thresholds is sent to human reviewers, capturing edge cases that automated systems cannot reliably decide", "Human reviewers only handle appeals of automated decisions", "The human review queue is a fallback that activates only during system outages"], "correct": 1, "explanation": "The decision layer creates three zones: high-confidence violations are auto-removed, high-confidence safe content is auto-allowed, and the uncertain middle zone (scores between 0.10 and 0.95) is routed to human reviewers. This balances speed with accuracy."}, {"question": "How does the system handle adversarial evasion techniques like leetspeak and Unicode substitution?", "options": ["It relies solely on keyword matching which catches all variants", "It uses character-level models and embedding-based similarity to detect obfuscated violations, plus augments training data with adversarial examples", "It blocks all content containing any non-standard characters", "It cannot handle evasion and accepts it as a limitation"], "correct": 1, "explanation": "Simple keyword matching is trivially evaded. Character-level models and embedding similarity detect obfuscated violations by learning sub-word patterns. Adversarial training augmentation teaches the model to recognize common evasion techniques."}, {"question": "Why is appeal data considered the highest-quality feedback signal for content moderation models?", "options": ["Appeals are processed faster than other feedback channels", "Appeals represent cases where users contested decisions and human reviewers re-evaluated, providing gold-standard labels that directly reveal model calibration issues", "Appeals always indicate the model was wrong", "Appeal data is the largest source of training labels"], "correct": 1, "explanation": "When a user appeals and a human reviewer overturns the decision, it produces a high-quality label that directly reveals model errors. A high overturn rate for a category signals the model is over-censoring that category and needs recalibration."}]'></div>
