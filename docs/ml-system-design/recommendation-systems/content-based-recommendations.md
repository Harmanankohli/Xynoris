---
title: "Content-Based Recommendations"
tags:
  - ml-system-design
  - recommendation-systems
  - content-based
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Content-Based Recommendations

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Embedding Infrastructure](../infrastructure/embedding-infrastructure.md)

## Problem Statement

Design a video recommendation system for a short-form video platform (TikTok-style) and a long-form video platform (YouTube-style) with 1B+ monthly active users and 500M+ videos. The system must understand video content (visual, audio, text) and match it to user preferences with sub-second latency. New videos are uploaded at 50K+ per hour, creating a constant cold-start challenge.

## Clarifying Questions to Ask

- **Content type**: Short-form (15–60 seconds, TikTok) or long-form (10+ minutes, YouTube)? Short-form requires faster signal extraction; long-form has richer watch-time signals.
- **Content understanding depth**: Are we analyzing raw video frames, audio transcripts, and music, or relying on creator-provided metadata (title, tags, description)?
- **Cold start for new content**: How quickly must a new video appear in recommendations? TikTok expects within hours; YouTube can wait for initial engagement signals.
- **Multi-modal fusion**: How do we combine visual features, audio features, text metadata, and user behavior signals into a unified representation?
- **Creator ecosystem**: Should the system promote new creators or favor established ones with proven engagement history?

## High-Level Architecture

```mermaid
graph TB
    subgraph Content Understanding Pipeline
        A[Video Upload] --> B[Visual Encoder<br/>ResNet/ViT on Key Frames]
        A --> C[Audio Encoder<br/>Audio Spectrograms → CNN]
        A --> D[Text Encoder<br/>Title, Tags, Description → BERT]
        A --> E[Transcript<br/>ASR → Embedding]
        B --> F[Multi-Modal Fusion<br/>Cross-Attention / Concatenation]
        C --> F
        D --> F
        E --> F
        F --> G[Video Embedding<br/>256-d]
    end

    subgraph User Modeling
        H[Watch History] --> I[Aggregated Embeddings<br/>Weighted by Watch Time]
        H --> J[Short-Term Model<br/>Last 50 Videos → Transformer]
        H --> K[Long-Term Profile<br/>Exponential Decay over 90 Days]
        I --> L[User Embedding<br/>256-d]
        J --> L
        K --> L
    end

    subgraph Serving
        L --> M[ANN Search<br/>FAISS over 500M Videos]
        G --> M
        M --> N["Ranking Model<br/>P(watch_complete)"]
        N --> O[Re-Ranking<br/>Diversity, Freshness, Creator Fairness]
        O --> P[Response<br/>For You Page]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Content Understanding

### Visual Features

Video understanding starts with extracting visual features from key frames:

| Approach | Method | Use Case |
|----------|--------|----------|
| Frame-level CNN | ResNet-50/101 on sampled frames (1 fps) | General visual similarity |
| Video Transformer | ViViT or TimeSformer on frame sequences | Temporal dynamics, actions |
| Scene detection | PySceneDetect → per-scene embedding | Long-form, multi-topic videos |
| Object/action recognition | Detectron2 + action classifiers | Category classification |

**Production approach**: Sample 1 frame per second, pass through a pre-trained ViT (Vision Transformer), average-pool across frames to get a single video-level visual embedding. This runs offline during video ingestion.

### Audio Features

Audio carries critical signal — music genre, speech energy, background sounds:

- **Music features**: Extract beat, tempo, genre, and mood using models like OpenL3 or VGGish. Music is a primary driver of TikTok engagement.
- **Speech features**: ASR (Automatic Speech Recognition) to extract transcript, then embed with a text model. Also extract speaker emotion and energy.
- **Audio spectrograms**: Convert raw audio to mel-spectrograms, pass through a CNN for a general audio embedding.

### Text Metadata

Creator-provided metadata is often the richest signal for new uploads:

- **Title and description**: Encode with BERT or a multilingual sentence transformer. Handles 100+ languages.
- **Hashtags and tags**: Multi-hot encoding + learned embedding layer. Hashtags are high-signal but noisy (trending hashtags get spammed).
- **Category/channel**: One-hot or learned embedding. YouTube has 15+ categories; TikTok has fewer but more fluid categories.

### Multi-Modal Fusion

Combining visual, audio, and text features into a single embedding:

| Fusion Method | How It Works | Trade-off |
|---------------|-------------|-----------|
| Early fusion (concatenation) | Concatenate all modality embeddings → MLP | Simple, loses cross-modal interactions |
| Late fusion (score averaging) | Each modality produces a score, average | Independent models, no cross-modal learning |
| Cross-attention | Transformer attention across modalities | Best quality, expensive to train |
| CLIP-style contrastive | Align visual and text embeddings in shared space | Great for zero-shot, misses audio |

**Production choice**: Cross-attention fusion during training, then distill into a simpler concatenation + MLP for serving. This gives quality of cross-attention at inference cost of early fusion.

## Step 2: User Modeling

### Long-Term Profile

A user's long-term interest profile aggregates content embeddings over their watch history:

$$u_{long} = \frac{\sum_{i \in \text{history}} w_i \cdot e_i}{\sum_{i \in \text{history}} w_i}$$

<!-- eli5-skip: explained in prose above -->

where $w_i = \text{watch time}_i \cdot \text{decay}(t_{now} - t_i)$ and $\text{decay}(\Delta t) = e^{-\lambda \Delta t}$.

This gives higher weight to videos the user watched longer and more recently.

???+ eli5 "🧸 Explain Like I'm 5"
    Your taste profile blends every video you've watched, weighted by how much you actually engaged. Picture a recipe: each video contributes a "flavor," but not equally. A documentary you sat through last week counts far more than a 3-second clip you skipped a month ago. Two things affect each video's weight: how long you actually watched it (longer = more interested) and how recently you watched it (old views fade out over time). The formula averages all those weighted flavors into one profile vector that represents "your taste right now."

### Short-Term Session Model

Recent interactions carry more predictive power for the next recommendation. Model the last 50 interactions as a sequence:

```mermaid
graph LR
    A[v_1] --> B[Self-Attention Block]
    A2[v_2] --> B
    A3[v_3] --> B
    A4[...] --> B
    A5[v_50] --> B
    B --> C[Position-wise FFN]
    C --> D[Last Hidden State<br/>Short-Term Embedding]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Use a 2-layer Transformer encoder with positional encoding. The attention mechanism lets the model focus on which past videos are most relevant to the current context (e.g., if the user just watched 3 cooking videos, their short-term interest is cooking regardless of long-term profile).

### Combining Long-Term and Short-Term

The final user representation blends both long-term preferences and short-term context.

$$u_{final} = \alpha \cdot u_{long} + (1 - \alpha) \cdot u_{short}$$

<!-- eli5-skip: explained in prose above -->

where $\alpha$ is learned per-user or set based on session depth. Early in a session ($\alpha$ high, lean on long-term); deep in a session ($\alpha$ low, lean on short-term).

???+ eli5 "🧸 Explain Like I'm 5"
    Early in a session you haven't revealed much, so the system leans on your stable history; later it follows your live mood. When you first open an app, it knows little about what you want today, so it relies on your long-term taste profile — you generally like sci-fi, you follow cooking channels. But as you scroll and tap, your session paints a picture of your current mood: maybe comedy today despite usually watching dramas. The final recommendation blends both signals — with the long-term profile weighted more at the start of a session, and the current session's behavior weighted more as you keep browsing. The system adapts to what you're doing right now, not just what you usually do.

## Step 3: Short-Form vs. Long-Form

### TikTok-Style (Short-Form)

| Aspect | Design Choice |
|--------|--------------|
| Signal speed | Engagement signal in <10 seconds (like, skip, replay) |
| Content understanding | Music + visual style dominate; metadata is secondary |
| User model | Very short-term (last 20-50 videos in session) |
| Cold start | New videos get initial push within 1-2 hours |
| Feedback loop | Extremely fast — a viral video can reach millions in hours |
| Key metric | Completion rate (watched to end?) and replay rate |

**TikTok's approach**: The "For You Page" is dominated by content-based signals because:
1. Videos are so short that traditional watch-time features are less meaningful.
2. The algorithm can collect hundreds of signals per session (20 videos/minute).
3. Visual and audio similarity drive the "more like this" loop.

### YouTube-Style (Long-Form)

| Aspect | Design Choice |
|--------|--------------|
| Signal speed | Watch time over minutes; satisfaction after completion |
| Content understanding | Topic, thumbnail quality, title relevance matter more |
| User model | Longer history (90+ days), topic affinity clusters |
| Cold start | New videos get initial exposure via subscriber feeds first |
| Feedback loop | Slower — quality signal requires minutes of watch time |
| Key metric | Expected watch time and user satisfaction (survey-based) |

**YouTube's approach**: Two-stage ranking:
1. **Candidate generation**: Deep neural network using watch history, search history, and demographics. Two-tower architecture producing 100-500 candidates.
2. **Ranking**: A separate, larger model using rich features (content quality, creator history, user-content interaction features) to score candidates.

## Step 4: Cold Start for New Content

New videos have zero engagement signals — the system must rely entirely on content understanding.

### Content-Based Bootstrap

1. **Extract multi-modal features** at upload time (visual, audio, text).
2. **Find nearest neighbors** in the existing video embedding space. If a new cooking video is close to popular cooking videos, inherit initial engagement expectations.
3. **Predict expected engagement** from content features alone: thumbnail clickability score, title quality, topic popularity, creator track record.

### Exploration Strategy

New content needs exposure to collect initial signals:

- **Creator-tier boost**: Boost new videos from proven creators (high historical completion rate) by 20-30% in the ranking score.
- **Fresh content slots**: Reserve 5-10% of the feed for videos <24 hours old. Use a multi-armed bandit to allocate these slots efficiently.
- **Rapid feedback loop**: After 100-500 initial views, update the video's engagement features. If completion rate is high, increase distribution; if low, reduce.

### Editorial and Heuristic Signals

- **Trending topics**: Boost videos matching trending hashtags or breaking news.
- **Content quality classifier**: A separate model trained to detect low-quality, spam, or policy-violating content. Videos flagged by this model get reduced distribution regardless of engagement.

## Step 5: Production Considerations

### Scale Numbers

| Metric | Short-Form (TikTok) | Long-Form (YouTube) |
|--------|---------------------|---------------------|
| MAU | 1B+ | 2B+ |
| Video catalog | 500M+ | 800M+ |
| New uploads | 50K+/hour | 500+/hour |
| Videos watched/session | 50-200 | 5-15 |
| Embedding dimension | 256 | 256 |
| ANN index size | ~500GB | ~800GB |
| Inference latency | <100ms | <200ms |
| QPS | 500K+ | 1M+ |

### Feature Pipeline

```text
Video Upload
    → Transcode (multiple resolutions)
    → Content Understanding (parallel: visual, audio, text)
    → Generate Video Embedding (256-d)
    → Update ANN Index (every 15 min for new videos)
    → Store in Feature Store (Redis + S3)
```

### Monitoring Content Understanding

- **Embedding quality**: Track retrieval precision — if a cooking video's nearest neighbors are car videos, the visual encoder is failing.
- **Modality drift**: Monitor if one modality (e.g., text) is dominating the fusion. Balance across visual, audio, and text.
- **Cold-start engagement**: Track completion rate for new videos vs. established videos. If the gap is too large, the content model isn't generalizing.

## Common Mistakes

1. **Relying only on metadata**: Creator titles and tags are noisy, gamed, and inconsistent. Content understanding from raw video/audio is essential.
2. **Ignoring audio**: Music and speech are primary engagement drivers on short-form platforms. A video with trending audio will outperform regardless of visual quality.
3. **Same model for short-form and long-form**: Watch-time features work differently — a 5-second view means "skip" on long-form but "complete" on short-form.
4. **No rapid feedback loop for new content**: If the system takes 24 hours to evaluate a new video, creators will leave. Build a fast initial signal pipeline.
5. **Over-indexing on content similarity**: "More like this" leads to filter bubbles. Blend content-based with collaborative signals and exploration.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | 1B users, 500M videos, multi-modal, sub-second latency |
| 3–8 min | Content Understanding | Visual (ViT), audio (spectrograms), text (BERT), multi-modal fusion |
| 8–12 min | User Modeling | Long-term profile (decay-weighted), short-term Transformer, combination |
| 12–17 min | Short-Form vs. Long-Form | TikTok: fast signals, music-driven. YouTube: watch-time, topic-driven |
| 17–22 min | Cold Start | Content bootstrap, creator-tier boost, fresh content slots |
| 22–27 min | Serving & Scale | ANN index, feature pipeline, monitoring embedding quality |
| 27–30 min | Trade-offs & Edge Cases | Filter bubbles, modality balance, content quality filtering |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is cross-attention multi-modal fusion during training distilled into a simpler concatenation + MLP for serving?", "options": ["Cross-attention is too inaccurate for production", "To get the quality benefits of cross-attention during training while maintaining the lower inference cost of early fusion at serving time", "Concatenation + MLP always outperforms cross-attention", "Cross-attention cannot handle multiple modalities"], "correct": 1, "explanation": "Cross-attention captures rich cross-modal interactions between visual, audio, and text features during training, but it is expensive at inference time. Knowledge distillation transfers this quality into a simpler concatenation + MLP architecture that runs much faster during serving."}, {"question": "How does the short-term session model for content-based recommendations differ from the long-term user profile?", "options": ["They use the same architecture but different data", "The short-term model uses a Transformer over the last 50 interactions while the long-term profile uses exponential decay-weighted averaging over 90 days", "The short-term model is always more accurate", "The long-term model uses a Transformer while the short-term uses simple averaging"], "correct": 1, "explanation": "The short-term model captures immediate session intent using a 2-layer Transformer encoder that can attend to which past videos are most relevant to the current context. The long-term profile aggregates content embeddings with time-decay weighting, reflecting stable preferences over months."}, {"question": "What is the key difference between TikTok and YouTube recommendation system design?", "options": ["TikTok uses collaborative filtering while YouTube uses content-based", "TikTok optimizes for completion rate with fast signals on short videos while YouTube optimizes for expected watch time with slower feedback loops", "They use identical architectures", "TikTok does not use any ML for recommendations"], "correct": 1, "explanation": "Short-form platforms like TikTok collect engagement signals in under 10 seconds per video and optimize for completion and replay rates. Long-form platforms like YouTube require minutes of watch time per signal and optimize for expected watch time and user satisfaction surveys, leading to fundamentally different system designs."}, {"question": "Why is a rapid feedback loop critical for new content on short-form video platforms?", "options": ["New content always performs well initially", "If the system takes 24 hours to evaluate a new video, creators will leave the platform due to zero initial distribution", "Short-form videos expire after 24 hours", "The feedback loop is only needed for trending content"], "correct": 1, "explanation": "Creator retention depends on their content getting distributed. A fast initial signal pipeline that evaluates new videos within hours (using content features and early engagement) ensures creators see traction quickly. Without this, creators leave the platform, reducing content supply."}, {"question": "What is the most common mistake when building content-based recommendation systems?", "options": ["Using too many content features", "Relying only on creator-provided metadata instead of understanding content from raw video and audio signals", "Training models too frequently", "Using too small an embedding dimension"], "correct": 1, "explanation": "Creator titles and tags are noisy, gamed, and inconsistent. Content understanding from raw video frames, audio spectrograms, and transcripts provides much richer and more reliable signals for matching content to user preferences."}]'></div>

<div class="flashcard-deck" data-deck-id="content-based-recommendations" data-cards='[{"front": "Why is cross-attention multi-modal fusion distilled into concatenation + MLP for serving?", "back": "Cross-attention captures rich cross-modal interactions during training but is too expensive at inference time. Knowledge distillation transfers quality into a simpler architecture for lower serving cost."}, {"front": "How does the short-term session model differ from the long-term user profile?", "back": "Short-term uses a Transformer over the last 50 interactions to capture immediate session intent. Long-term aggregates content embeddings over 90 days with exponential time-decay weighting."}, {"front": "What is the key difference between TikTok and YouTube recommendation design?", "back": "TikTok optimizes for completion rate with fast signals on short videos using music-driven content. YouTube optimizes for expected watch time with slower feedback loops on longer content."}, {"front": "How is the user representation computed in content-based recommendations?", "back": "The final user embedding blends long-term preferences and short-term context: u_final = alpha * u_long + (1-alpha) * u_short, where alpha drops as session depth increases."}, {"front": "What fusion methods are used for multi-modal content understanding?", "back": "Options include early fusion (concatenation + MLP), late fusion (score averaging), cross-attention (Transformer across modalities), and CLIP-style contrastive alignment."}, {"front": "How does cold start work for new videos in content-based systems?", "back": "Extract multi-modal features at upload time, find nearest neighbors in existing embedding space to inherit engagement expectations, and use a content quality classifier to gate distribution."}, {"front": "What monitoring metrics track content understanding quality?", "back": "Embedding retrieval precision (e.g., cooking video neighbors should not be car videos), modality drift (one modality dominating fusion), and cold-start engagement gap between new and established videos."}]'></div>

