---
title: "Sequential Recommendations"
tags:
  - ml-system-design
  - recommendation-systems
  - sequential-models
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Sequential Recommendations

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Embedding Infrastructure](../infrastructure/embedding-infrastructure.md)

## Problem Statement

Design a session-based recommendation system that predicts the next item a user will interact with based on their current session history. The system must handle sessions ranging from 3 interactions (a quick browse) to 200+ interactions (a deep exploration). It must operate in real-time — updating predictions within 50ms of each new interaction — while also incorporating long-term user preferences from historical data. Applications include e-commerce "next item" suggestions, music queue generation, and video autoplay.

## Clarifying Questions to Ask

- **Session definition**: Is a session bounded by time (30 minutes of inactivity = new session) or by explicit action (opening/closing the app)?
- **Real-time requirements**: Should the recommendation update after every single interaction, or is batch update every N interactions acceptable?
- **Long-term vs. short-term**: How much should long-term preferences (favorite categories, brand loyalty) influence the session-level prediction vs. immediate session intent?
- **Sequence length**: What's the typical and maximum session length? This determines model architecture choices (RNNs vs. Transformers).
- **Return users**: When a user returns after days/weeks, should we resume their previous session or start fresh?

## Why Sequential Matters

Traditional collaborative filtering treats each interaction independently — it doesn't know if a user bought a phone *then* a case, or a case *then* a phone. Sequential models capture **temporal dynamics**:

| Pattern | Example | What It Captures |
|---------|---------|-----------------|
| Complementarity | Phone → Case → Screen Protector | Items used together |
| Substitution | Brand A shoes → Brand B shoes | Switching behavior |
| Progression | Beginner camera → Intermediate → Professional | Skill/interest evolution |
| Exploration | Cooking videos → Travel videos → Music | Shifting session intent |
| Repetition | Coffee → Coffee → Coffee | Habitual re-purchase |

## High-Level Architecture

```mermaid
graph TB
    subgraph Session History
        A["Item 1: Running Shoes"] --> B["Item 2: Running Shorts"]
        B --> C["Item 3: GPS Watch"]
        C --> D["Item 4: ???"]
    end

    subgraph Sequential Model
        A --> E[Item Embedding Layer<br/>128-d per item]
        B --> E
        C --> E
        E --> F[Transformer Encoder<br/>Self-Attention over Sequence]
        F --> G[Last Hidden State<br/>Session Representation]
    end

    subgraph Long-Term Profile
        H[User History<br/>90 days] --> I[Aggregated Embedding<br/>Attention-weighted]
    end

    G --> J[Combine<br/>Short + Long Term]
    I --> J
    J --> K[Score All Candidates<br/>Dot Product + Softmax]
    K --> L[Top-K Predictions<br/>Next Item]
```

## Step 1: Session-Based Models

### GRU4Rec (2016)

The foundational work on session-based recommendations using RNNs:

- **Input**: Sequence of item embeddings (one per interaction in the session).
- **Model**: Stacked GRU layers that update a hidden state at each step.
- **Output**: At each step, predict the next item via softmax over the full item catalog.
- **Training**: Mini-batch training with session-parallel mini-batches (multiple sessions in one batch, each at its own step).

**Key innovation**: GRU4Rec showed that even without user IDs, the session sequence alone carries enough signal for good recommendations. This is critical for anonymous users or platforms where users rarely log in.

**Limitation**: GRU processes the sequence left-to-right, so it can only look backward. It can't attend to an item from 10 steps ago that's suddenly relevant to the current context.

### SASRec (2018)

Self-Attentive Sequential Recommendation — applies Transformer self-attention to the session sequence:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right) V$$
<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Self-attention weighs every earlier item in your session when guessing what's next. Picture browsing a store and picking up items in order: running shoes, then shorts, then a GPS watch. SASRec looks back at your whole basket to decide which item matters most for the next pick. The formula **softmax(QK^T / √d) · V** works like this: each item asks a question **Q** ('what in my history is relevant?'), every other item offers a key **K** ('here's what I'm about') and a value **V** ('here's my info to pass along'). The dot product **QK^T** scores how well each question matches each key — shoes might strongly match the watch prediction. The **√d** scaling keeps those scores from exploding. Softmax turns the scores into weights, and multiplying by **V** pulls in the relevant information. Unlike an RNN that forgets early picks, attention can reach back to anything in the session.

**Architecture**:
- Input: Sequence of item embeddings with positional encoding.
- Stack of Transformer blocks (self-attention + feed-forward).
- Causal masking (each position can only attend to previous positions).
- Output: Predict next item from the last position's hidden state.

**Advantage over GRU4Rec**: Self-attention lets the model attend to *any* past item, not just the most recent. If a user browsed running shoes 10 items ago and just clicked on a treadmill, the model can attend back to the shoes.

**SASRec in production**: Typically 2 Transformer layers, 2 attention heads, 128-d embeddings. With 50-100 item sequences, inference is <5ms per session.

### BERT4Rec (2019)

Applies BERT's masked language model approach to sequences:

- **Training**: Randomly mask 15% of items in the session. Train the model to predict the masked items given the surrounding context.
- **Inference**: The model can predict any position in the sequence, not just the next item.

**Why BERT4Rec over SASRec**: BERT4Rec uses **bidirectional** attention (can look at both past and future within the session), which captures richer patterns. However, this requires masking during training and is slightly more complex.

**Trade-off**: BERT4Rec is better for understanding session patterns; SASRec is better for real-time next-item prediction. In practice, SASRec is more common in production due to simpler serving.

### Model Comparison

| Model | Attention | Direction | Training | Best For |
|-------|-----------|-----------|----------|----------|
| GRU4Rec | Implicit (hidden state) | Left-to-right | Next-item prediction | Simple baselines, short sessions |
| SASRec | Self-attention (causal) | Left-to-right | Next-item prediction | Production systems, medium sessions |
| BERT4Rec | Self-attention (full) | Bidirectional | Masked item prediction | Offline analysis, long sessions |

## Step 2: Long-Term vs. Short-Term

### The Two Timescale Problem

Users have both **long-term preferences** (favorite genres, brand loyalty) and **short-term intent** (today's browsing session). These often conflict:

- A user who loves electronics (long-term) might be browsing baby products today (short-term, for a friend's gift).
- A music listener who prefers rock (long-term) might be in a jazz mood right now (short-term).

### Combining Signals

```mermaid
graph LR
    subgraph Short-Term Path
        A[Session Sequence<br/>Last 50 items] --> B[SASRec / Transformer]
        B --> C[Session Embedding<br/>128-d]
    end

    subgraph Long-Term Path
        D[User History<br/>90 days, weighted by recency] --> E[Attention Pooling]
        E --> F[User Profile Embedding<br/>128-d]
    end

    C --> G[Gating Mechanism]
    F --> G
    G --> H[Final User Representation<br/>128-d]

    subgraph Gating
        I["gate = σ(W·[session;profile"] + b)]
        J["output = gate ⊙ session + (1-gate) ⊙ profile"]
    end
```

**Gating mechanism**: A learned gate $g = \sigma(W[s_{session}; s_{profile}] + b)$ controls how much each signal contributes. Early in a session (few interactions), the gate leans on long-term profile. As the session progresses, short-term signal dominates.

???+ eli5 "🧸 Explain Like I'm 5"
    The gate is a single number between 0 and 1 that decides the blend — computed as **g = σ(W · [session; profile] + b)**, where **W** are learned weights, **b** is a bias, and the sigmoid **σ** squashes the result into [0, 1]. Once **g** is computed, the final embedding is **g ⊙ session + (1−g) ⊙ profile**: the element-wise product **⊙** scales each dimension of **session** by **g** and each dimension of **profile** by **(1−g)**, then sums them. When **g** is near 1, **session** fully dominates; near 0, **profile** does. Early in a session, little browsing data means the inputs push **g** low, so long-term **profile** carries the recommendation. As the session deepens, more signals from your current actions push **g** toward 1 — your live mood takes over, overriding your usual tastes.

**Alternative**: Simply concatenate both embeddings and let the downstream scoring layers learn the combination. Simpler, often nearly as effective.

## Step 3: Real-Time Feature Updates

### The Latency Challenge

After each user interaction, the session model should update its prediction. For a Transformer-based model, this means re-running the forward pass with the updated sequence.

**Naive approach**: Re-encode the full sequence after each interaction. For a 50-item sequence, this is 50x the compute of a single-step prediction.

**Optimized approach**: Use a **key-value cache** for the Transformer's attention layers. Only compute the query for the new item; reuse cached keys and values for all previous items. This reduces per-step cost to $O(1)$ attention computations instead of $O(n)$.

```text
Step 1: Encode items [1] → cache K1, V1
Step 2: Encode item [2], attend to cached [K1,V1] → cache K2, V2
Step 3: Encode item [3], attend to cached [K1,K2,V1,V2] → cache K3, V3
...
```

### Streaming vs. Batch

| Approach | Latency | Complexity | Use Case |
|----------|---------|-----------|----------|
| Full re-encode per interaction | 10-20ms | Simple | Short sessions (<20 items) |
| KV-cache | 2-5ms | Moderate | Medium sessions (20-100) |
| Sliding window (last N only) | 1-3ms | Simple | Long sessions (100+) |
| Hybrid: cache + periodic full re-encode | 2-5ms | Complex | Production systems |

**Production approach**: Use KV-cache for the current window (last 50 items). Periodically (every 10 interactions), re-encode the full sequence to avoid cache drift.

## Step 4: Domain-Specific Design

### E-Commerce Sessions

| Aspect | Design Choice |
|--------|--------------|
| Session length | 5-30 items (browsing multiple products) |
| Key signals | Click → Add-to-cart → Purchase progression |
| Complementarity | Strong — phone → case → charger |
| Time pressure | Moderate — users browse for minutes to hours |
| Next-item prediction | Product page recommendation, "frequently bought together" |

**E-commerce specific features**:
- **Cart state**: Items in the current cart are strong signals for what's next.
- **Price sensitivity**: If a user browses from expensive to cheap items, they may be price-comparing.
- **Category transitions**: Browsing Electronics → Clothing suggests a gift-buying session.

### Music/Podcast Queuing (Spotify)

| Aspect | Design Choice |
|--------|--------------|
| Session length | 10-100+ tracks (listening for hours) |
| Key signals | Skip, replay, save, playlist add |
| Contextual | Time of day, activity (workout, commute, sleep) |
| Autoplay | Must queue 5-10 tracks ahead with low latency |
| Next-item prediction | Autoplay queue, "Up Next" recommendations |

**Music-specific challenges**:
- **Mood continuity**: A playlist should maintain mood/energy, not jump wildly between genres.
- **Repetition avoidance**: Unlike e-commerce (users rarely buy the same item twice), music has high replay value. The model must distinguish "wants to hear again" from "already heard enough."
- **Context sensitivity**: The same user wants different music at 7am (commute) vs. 10pm (relaxing). Context features (time, activity) are critical.

## Step 5: Training and Evaluation

### Training Data

- **Session extraction**: Split interaction logs into sessions based on inactivity threshold (30 minutes common).
- **Data augmentation**: For each session $[i_1, i_2, ..., i_n]$, create $n-1$ training examples: predict $i_2$ from $[i_1]$, predict $i_3$ from $[i_1, i_2]$, etc.
- **Negative sampling**: For each positive (next item), sample 100-500 negatives from the item catalog. Mix of random and popularity-biased negatives.

### Evaluation Metrics

| Metric | Formula | What It Captures |
|--------|---------|-----------------|
| Hit Rate@K | 1 if ground-truth next item in top-K | Binary: did we get it right? |
| MRR (Mean Reciprocal Rank) | $1/\text{rank of ground truth}$ | How high is the correct item ranked? |
| NDCG@K | Normalized discounted cumulative gain | Ranking quality with position discount |
| Coverage | Unique items recommended / catalog | Diversity of recommendations |
| Session diversity | Average pairwise distance in recommendations | Are we recommending varied items? |

### Online Evaluation

- **Click-through rate** on "next item" recommendations.
- **Skip rate** in music autoplay (lower is better).
- **Session length** — do better next-item predictions lead to longer sessions?
- **Return rate** — do users come back the next day?

## Common Mistakes

1. **Ignoring session boundaries**: Training across session boundaries teaches the model that unrelated actions are sequential. Always split sessions properly.
2. **Fixed-length windows**: Using a fixed window of the last 20 items loses long-range dependencies. Use attention mechanisms that can attend to any position.
3. **No cold-start for sessions**: A new session starts with zero interactions. Always have a fallback (long-term profile or popularity) for the first few items.
4. **Treating all interactions equally**: A "click and immediately back" signal is very different from a "5-minute dwell" signal. Weight interactions by engagement strength.
5. **Offline-only evaluation**: Sequential models can look great offline but perform poorly online because offline sessions are truncated (you only have partial sessions for evaluation). Always A/B test.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Motivation | Session-based recs, next-item prediction, real-time updates |
| 3–8 min | Sequential Models | GRU4Rec → SASRec → BERT4Rec progression. Self-attention advantage |
| 8–13 min | Long-Term vs. Short-Term | Gating mechanism, session progress signal, fallback to profile |
| 13–18 min | Real-Time Serving | KV-cache for Transformer, streaming updates, sliding window |
| 18–23 min | Domain-Specific | E-commerce (complementarity, cart), music (mood, context, autoplay) |
| 23–27 min | Training & Evaluation | Session extraction, data augmentation, Hit Rate@K, MRR |
| 27–30 min | Edge Cases | New sessions, long sessions, returning users, A/B testing |

## Connections

- **[Two-Tower Models](two-tower-models.md)**: Two-tower retrieval provides the candidate pool that sequential ranking models score and re-rank based on session context.
- **[Generative Recommenders](generative-recommenders.md)**: Generative models extend sequential recommendation by autoregressively generating item sequences conditioned on session history.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does SASRec use causal (left-to-right) self-attention instead of bidirectional attention like BERT4Rec?", "options": ["Causal attention is computationally cheaper", "SASRec is designed for real-time next-item prediction where future items are unknown, while BERT4Rec uses bidirectional attention for offline pattern understanding", "Causal attention always produces better results", "BERT4Rec cannot handle long sequences"], "correct": 1, "explanation": "For real-time next-item prediction, the model must only attend to past interactions since future items are not yet observed. SASRec uses causal masking for this reason. BERT4Rec uses bidirectional attention for richer pattern capture but requires masked training and is better suited for offline analysis."}, {"question": "How does the gating mechanism combine long-term and short-term user signals in sequential recommendations?", "options": ["It simply averages the two embeddings", "A learned gate g = sigma(W[session;profile] + b) controls contribution, leaning on long-term profile early in a session and short-term signal as the session progresses", "It always prioritizes short-term signals", "Long-term and short-term signals are used in separate models"], "correct": 1, "explanation": "The gating mechanism dynamically adjusts the blend based on session progress. With few interactions, the gate relies on the long-term user profile (stable preferences). As the session accumulates more interactions, short-term session signals become more predictive and dominate the final representation."}, {"question": "What optimization reduces the per-step cost of Transformer-based sequential models from O(n) to O(1) attention computations?", "options": ["Reducing the number of attention heads", "Using a key-value cache that reuses cached keys and values for previous items, only computing the query for the new item", "Applying dropout during inference", "Reducing the embedding dimension"], "correct": 1, "explanation": "With KV-cache, each new interaction only requires computing its query vector and attending to the cached key-value pairs from all previous items. This avoids re-encoding the full sequence at each step, reducing per-step cost from O(n) to O(1) attention computations."}, {"question": "Why is session boundary detection critical for training sequential recommendation models?", "options": ["Sessions are always exactly 30 minutes long", "Training across session boundaries teaches the model that unrelated actions from different browsing contexts are sequential, degrading prediction quality", "Session boundaries do not affect model performance", "Models should always train on the full user history without session splits"], "correct": 1, "explanation": "A user browsing electronics in the morning and baby products in the evening are in different sessions with different intents. If the model trains across the boundary, it learns that electronics leads to baby products, which is misleading. Proper session splitting using inactivity thresholds (typically 30 minutes) prevents this."}, {"question": "What is the key challenge in music/podcast sequential recommendations that differs from e-commerce?", "options": ["Music sessions are always shorter than e-commerce sessions", "Music has high replay value (users want to hear songs again) unlike e-commerce where re-purchasing the same item is rare, requiring the model to distinguish repeat-desire from heard-enough signals", "Music does not require sequential modeling", "E-commerce has more items in its catalog"], "correct": 1, "explanation": "Unlike e-commerce where buying the same product twice is unusual, music listening involves intentional repetition. The model must distinguish between a user who wants to hear a song again (save it, replay it) versus one who has heard it enough (skip it). This fundamentally changes how negative signals are interpreted."}]'></div>

<div class="flashcard-deck" data-deck-id="sequential-recommendations" data-cards='[{"front": "Why does SASRec use causal self-attention instead of bidirectional attention like BERT4Rec?", "back": "SASRec is designed for real-time next-item prediction where future items are unknown. Causal masking ensures it only attends to past interactions. BERT4Rec uses bidirectional attention for offline pattern analysis."}, {"front": "How does the gating mechanism combine long-term and short-term user signals?", "back": "A learned gate g = sigma(W[session; profile] + b) controls contribution. Early in a session the gate leans on long-term profile; as session depth increases, short-term signals dominate."}, {"front": "What optimization reduces Transformer per-step cost from O(n) to O(1)?", "back": "A key-value cache reuses cached keys and values for previous items, only computing the query for the new item. This avoids re-encoding the full sequence after each interaction."}, {"front": "What are the key differences between GRU4Rec, SASRec, and BERT4Rec?", "back": "GRU4Rec uses RNN hidden state (left-to-right). SASRec uses causal self-attention (left-to-right). BERT4Rec uses bidirectional self-attention with masked training for richer pattern capture."}, {"front": "How does session extraction work for sequential recommendation training?", "back": "Interaction logs are split into sessions based on inactivity threshold (30 minutes). For each session, n-1 training examples are created: predict each next item from all prefixes."}, {"front": "What is the latency challenge for real-time sequential recommendations?", "back": "Re-encoding the full sequence after each interaction is expensive. Production uses KV-cache for the current window with periodic full re-encode every 10 interactions to avoid cache drift."}, {"front": "What common mistake do sequential recommendation systems make with session boundaries?", "back": "Training across session boundaries teaches the model that unrelated actions are sequential. Sessions must be properly split, and cold-start fallbacks are needed for new sessions."}]'></div>

