---
title: "Two-Tower Models"
tags:
  - ml-system-design
  - recommendation-systems
  - two-tower-models
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Two-Tower Models

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Embedding Infrastructure](../infrastructure/embedding-infrastructure.md)

## Problem Statement

Design a retrieval system that can find the most relevant items for a user from a catalog of 100M+ items in under 10 milliseconds. The model must capture complex user-item interactions while being efficient enough for real-time serving at 100K+ QPS. This is the backbone of modern recommendation systems — the "candidate generation" stage that feeds every downstream ranker.

## Why Two-Tower Architecture

The fundamental tension in recommendation retrieval: **expressiveness vs. speed**.

- A full cross-network (user features × item features through deep layers) is highly expressive but requires $O(n)$ inference — scoring every item for every request.
- A simple dot-product between pre-computed vectors is fast ($O(1)$ per item with ANN) but can only capture linear interactions.

Two-tower models resolve this by **decoupling** the user and item representations:

```mermaid
graph TB
    subgraph User Tower
        A[User Features<br/>ID, History, Context] --> B[Embedding Layers]
        B --> C[Dense Layers<br/>MLP 512→256→128]
        C --> D[User Embedding<br/>128-d, L2-normalized]
    end

    subgraph Item Tower
        E[Item Features<br/>ID, Category, Text, Image] --> F[Embedding Layers]
        F --> G[Dense Layers<br/>MLP 512→256→128]
        G --> H[Item Embedding<br/>128-d, L2-normalized]
    end

    D --> I[Dot Product<br/>sim = u · v]
    H --> I
    I --> J[Relevance Score]

    subgraph Serving-Time Separation
        K[Item Tower runs OFFLINE<br/>Pre-compute all 100M embeddings]
        L[User Tower runs ONLINE<br/>Real-time per request]
        K --> M[FAISS/ScaNN Index]
        L --> M
        M --> N["Top-K Candidates<br/>in &lt;5ms"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key insight**: Because the two towers only interact via dot product, we can:
1. Pre-compute all item embeddings offline and index them with ANN.
2. Compute only the user embedding at request time.
3. Retrieve top-K items via ANN search in sub-millisecond time.

This is what makes two-tower models the standard for large-scale retrieval at Google, Meta, YouTube, and virtually every major recommendation system.

## Architecture Deep Dive

### User Tower

The user tower encodes everything known about the user at request time:

| Feature Category | Examples | Encoding |
|-----------------|----------|----------|
| User ID | Hashed user ID | Learned embedding (64-d) |
| Demographics | Age bucket, country, language | One-hot or embedding |
| Behavioral history | Last 100 interacted items | Sequence model (see below) |
| Real-time context | Time of day, device, session depth | Dense features |
| Cross features | User-category affinity | Pre-computed, stored in feature store |

**History encoding**: The most important signal. Options:
- **Average pooling**: Simple mean of last-N item embeddings. Loses order but fast.
- **Attention pooling**: Weighted sum with attention over item embeddings. Captures which past items matter most.
- **Transformer encoder**: Self-attention over the sequence. Best quality but higher latency.

### Item Tower

The item tower encodes static item properties:

| Feature Category | Examples | Encoding |
|-----------------|----------|----------|
| Item ID | Hashed item ID | Learned embedding (64-d) |
| Content features | Title, description, category | BERT/TF-IDF → dense vector |
| Visual features | Thumbnail, key frames | CNN/ViT → dense vector |
| Engagement signals | Historical CTR, watch time | Normalized continuous features |
| Freshness | Age of item, upload timestamp | Continuous or bucketed |

**Critical constraint**: The item tower must be **stateless** — it cannot use user-specific or time-dependent features. This is what allows pre-computation. If you add "user's past interaction with this item" as a feature, you break the decoupling.

### Output Normalization

Both tower outputs are L2-normalized before dot product:

$$\text{sim}(u, v) = \frac{u}{\|u\|_2} \cdot \frac{v}{\|v\|_2} = \cos(\theta_{u,v})$$

<!-- eli5-skip: explained in prose above -->

This constrains all embeddings to the unit hypersphere, making dot product equivalent to cosine similarity. Benefits:
- Bounded score range $[-1, 1]$ stabilizes training.
- Prevents embedding magnitude from dominating the similarity signal.
- ANN indexes (FAISS with inner product) work correctly on normalized vectors.

???+ eli5 "🧸 Explain Like I'm 5"
    Normalizing makes similarity mean "same direction," not "same size." Without normalization, a popular item with a very large vector could score high with everyone just because it's "big" — not because it's actually relevant to that user. Imagine one person's resume is a single page and another's is 50 pages of equal content; the 50-page one would look more similar to any query just due to sheer size. Normalizing shrinks every vector to the same length, so the model has to compare direction (which features match) rather than size (how much content is there). The practical bonus: you can precompute all 100M item embeddings once, store them in a fast index, and at request time just find the items whose direction is closest to the user's direction — in under a millisecond.

## Training

### Loss Function: Temperature-Scaled Softmax

The standard training objective treats retrieval as a multi-class classification problem: for each user $u$, the model should rank the true (positive) item $v^+$ above all $K$ negative items. The loss is the negative log-probability of the positive item winning the competition, where similarity scores are scaled by temperature $\tau$:

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(u, v^+) / \tau)}{\exp(\text{sim}(u, v^+) / \tau) + \sum_{j=1}^{K} \exp(\text{sim}(u, v_j^-) / \tau)}$$

<!-- eli5-skip: explained in prose above -->

where $v^+$ is the positive item, $v_j^-$ are negatives, and $\tau$ is a temperature parameter.

**Temperature $\tau$**: Controls the sharpness of the softmax distribution.
- **Low $\tau$** (0.01–0.05): Sharp distribution, model focuses on hard negatives. Better retrieval quality but harder to train (gradient instability).
- **High $\tau$** (0.1–0.5): Smooth distribution, easier optimization but less discriminative.
- **Production default**: Start with $\tau = 0.07$ (CLIP's value) and tune.

???+ eli5 "🧸 Explain Like I'm 5"
    Training is a matching contest: push the correct item above all the wrong ones. Think of teaching someone to pick the right book from a massive library given a reader's taste. The loss **L = −log exp(sim(u, v⁺)/τ) / Σ exp(sim(u, vⱼ)/τ)** rewards ranking the correct item **v⁺** above the negatives **v_j⁻**. The temperature **τ** sets how picky that contest must be. A low **τ** (say 0.01) makes the softmax very sharp — the model must confidently rank the right item first or it's heavily penalized, forcing it to focus on hard negatives that are tricky to tell apart. A high **τ** (say 0.5) smooths things out: more forgiving, but less precise. Starting at **τ = 0.07** balances the two — demanding enough to learn fine distinctions without causing gradient blowups.

### In-Batch Negatives

Computing the denominator over all 100M items is infeasible. Instead, use **other items in the same batch** as negatives:

```python
# Batch of B users with positive items
# user_embeddings: [B, 128]
# item_embeddings: [B, 128]

logits = user_embeddings @ item_embeddings.T / tau  # [B, B]
labels = torch.arange(B)  # diagonal is positive
loss = F.cross_entropy(logits, labels)
```

This gives $B-1$ negatives per positive for free. With batch size 4096, each positive gets 4095 negatives.

**Why this works**: In a large batch, random items from other users are likely irrelevant — they serve as easy negatives. The temperature scaling ensures the model still focuses on the hardest negatives within the batch.

### Hard Negative Mining

In-batch negatives are mostly easy (random items from unrelated users). To improve quality:

1. **Popularity-biased sampling**: Sample negatives proportional to item popularity. Popular items that the user *hasn't* interacted with are harder negatives than obscure items.
2. **Model-based mining**: Use the current model to find items with high similarity to the user embedding but no interaction. Run periodically (every N steps) to refresh the hard negative pool.
3. **Mixed strategy**: 50% in-batch negatives (easy), 30% popularity-biased (medium), 20% model-based (hard).

**Mining schedule**: Re-compute hard negatives every 1000 training steps. Stale hard negatives become easy negatives as the model improves.

## Serving

### Pre-Compute Item Embeddings

The entire item catalog (100M items) is encoded through the item tower offline:

```text
Item Catalog (100M items)
    → Item Tower Inference (batched on GPU, ~1 hour for 100M)
    → L2 Normalize
    → Build FAISS/ScaNN Index
    → Deploy Index Shards (128 shards × 4GB)
```

**Refresh cadence**: Every 4-6 hours for established items. Every 15 minutes for new/fresh items (using a separate "fast lane" index).

### ANN Index

| Index Type | Memory | Query Time (Top-500) | Recall@500 |
|-----------|--------|---------------------|------------|
| FAISS IVF-Flat | 50GB/100M vectors | 2ms | 99.5% |
| FAISS IVF-PQ | 6GB/100M vectors | 3ms | 95% |
| ScaNN | 6GB/100M vectors | 1.5ms | 97% |
| HNSW (hnswlib) | 50GB/100M vectors | 1ms | 99% |

**Production choice**: ScaNN or FAISS IVF-PQ for the memory/latency trade-off. HNSW for smaller catalogs where memory isn't a constraint.

### Real-Time User Embedding

At request time:
1. Fetch user features from Redis (<5ms).
2. Run user tower inference (ONNX Runtime on CPU, ~2ms per user).
3. Query ANN index with user embedding (top-500, ~2ms).
4. Total retrieval latency: **<10ms**.

### Multi-Index Serving

Different surfaces may need different retrieval strategies:

| Surface | Index | Notes |
|---------|-------|-------|
| Homepage | Full catalog ANN index | Broad retrieval |
| "More like this" | Item-to-item ANN index | Query = item embedding, not user |
| Trending | Time-filtered index | Only items from last 24-48 hours |
| Cold-start user | Popularity index | No user embedding needed |

## Multi-Task Two-Tower

A single two-tower model optimized for clicks may retrieve clickbait. Multi-task training balances objectives:

```mermaid
graph TB
    A[User Tower] --> B[User Embedding<br/>128-d]
    C[Item Tower] --> D[Item Embedding<br/>128-d]

    B --> E[Dot Product]
    D --> E
    E --> F[Shared Retrieval Score]

    B --> G[Task Head 1<br/>Click Prediction]
    D --> G
    B --> H[Task Head 2<br/>Purchase Prediction]
    D --> H
    B --> I["Task Head 3<br/>Watch Time &gt; 30s"]
    D --> I

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Training**: Multi-task loss with uncertainty weighting (Kendall et al.):

$$\mathcal{L} = \frac{1}{2\sigma_1^2} \mathcal{L}_{click} + \frac{1}{2\sigma_2^2} \mathcal{L}_{purchase} + \frac{1}{2\sigma_3^2} \mathcal{L}_{watch} + \log \sigma_1 + \log \sigma_2 + \log \sigma_3$$

<!-- eli5-skip: explained in prose above -->

The learnable $\sigma_i$ parameters automatically balance the task losses.

???+ eli5 "🧸 Explain Like I'm 5"
    One model must predict several outcomes that are noisy to different degrees. You're training it to forecast clicks, purchases, and watch time at once; clicks happen constantly and are easy to predict, while purchases are rare and noisy. The formula **L = Σ (1/2σ_i²) · L_i + Σ log σ_i** handles this automatically. Each task gets a learnable uncertainty **σ_i**. A noisy task (purchases) gets a large **σ**, which shrinks its weight **1/2σ²** so it doesn't drown out the cleaner signals. The **log σ_i** terms keep the model honest — without them it could just crank every **σ** to infinity and ignore all the losses. Together, the model discovers which tasks are noisy and shifts training attention accordingly.

## Real-World Systems

### Google Deep Retrieval (TDM)

Google's Tree-based Deep Model takes a different approach to ANN:

- Organizes items into a **hierarchical tree** (like a product quantization tree but learned).
- Each tree node has a learned embedding.
- Retrieval traverses the tree top-down, pruning branches at each level.
- Achieves higher recall than flat ANN for the same compute budget.

**When to use**: When the flat ANN index is too slow or recall is insufficient. TDM trades off training complexity (tree structure must be maintained) for serving efficiency.

### Meta's Retrieval System

Meta's two-tower approach for Instagram and Facebook feed:

- **User tower**: Processes the user's entire interaction graph (not just items — also pages, groups, events).
- **Item tower**: Encodes posts with multi-modal features (text, image, video, links).
- **Hard negative mining**: Meta uses a separate "pre-ranking" model to generate hard negatives for the two-tower training.
- **Index sharding**: Items are sharded by engagement level — popular items in a separate hot index, long-tail in cold storage.

### Comparison with Cross-Network

| Aspect | Two-Tower | Cross-Network (DCN-V2) |
|--------|-----------|----------------------|
| Interaction modeling | Dot product only (bilinear) | Arbitrary cross-features (polynomial) |
| Serving latency | <5ms (ANN) | 50-100ms (score all candidates) |
| Use case | Retrieval (100M → 500) | Ranking (500 → 20) |
| Pre-computation | Item tower offline | Cannot pre-compute |
| Expressiveness | Limited to dot-product space | Full feature interactions |

**Key insight**: Two-tower and cross-network are **complementary, not competing**. Two-tower handles retrieval (fast, broad); cross-network handles ranking (expressive, targeted). Every production system uses both.

## Interview Angle

### What Interviewers Look For

1. **Can you explain the serving advantage?** Pre-computing item embeddings and using ANN is the core insight. If you can't explain why decoupling enables sub-millisecond retrieval, you're missing the point.

2. **Do you understand the trade-off?** Dot-product interaction is a bottleneck — it can't capture complex user-item cross-features. That's fine for retrieval but insufficient for ranking.

3. **Can you discuss training details?** In-batch negatives, temperature scaling, hard negative mining — these are what make the model work in practice. A surface-level "we train with contrastive loss" is insufficient.

4. **Do you know when to use what?** Two-tower for retrieval, cross-network for ranking. If you propose a two-tower model for the final ranking stage, the interviewer will push back.

### Common Questions

- **Q**: "Why not just use a single model for both retrieval and ranking?"
  **A**: Latency. Scoring 100M items with a cross-network is $O(100M \times \text{model cost})$. With two-tower + ANN, it's $O(\text{user tower} + K)$ where $K$ is the ANN result count.

- **Q**: "How do you handle new items with no trained embeddings?"
  **A**: Bootstrap the item tower with content features only (text, image, category). The tower doesn't need interaction data — it can produce a reasonable embedding from features alone.

- **Q**: "What if the dot product is too simple?"
  **A**: Add more features to the tower inputs (cross-features computed before the dot product) or use a generalized two-tower with a small MLP on top of the dot product (at the cost of losing pre-computation).

## Common Mistakes

1. **Leaking user-item interaction into the item tower**: If the item tower uses "this user's past clicks on this item," you can't pre-compute item embeddings. The item tower must use only item-intrinsic features.
2. **Using dot product for ranking**: Two-tower retrieval is for coarse filtering, not final ranking. Always follow with a cross-network ranker.
3. **Ignoring hard negatives**: Random negatives make the model lazy. Hard negative mining is essential for production-quality retrieval.
4. **Stale item embeddings**: If the item index is rebuilt weekly but items change daily (new uploads, updated metadata), retrieval quality degrades. Fresh items need a fast-lane index.
5. **Wrong ANN index for the scale**: FAISS IVF-Flat is great for 1M items but impractical for 100M (50GB memory). Use IVF-PQ or ScaNN for large catalogs.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Motivation | 100M items, <10ms retrieval, why full scoring is infeasible |
| 3–8 min | Architecture | User tower + item tower → dot product. Pre-compute item embeddings, ANN serving |
| 8–13 min | Training | Temperature-scaled softmax, in-batch negatives, hard negative mining |
| 13–18 min | Serving | FAISS/ScaNN index, index sharding, real-time user embedding |
| 18–23 min | Real Systems | Google TDM, Meta retrieval, two-tower vs cross-network |
| 23–27 min | Extensions | Multi-task two-tower, multi-index serving, cold-start bootstrap |
| 27–30 min | Trade-offs | Expressiveness vs speed, when dot product is insufficient |

See also: [Vision-Language Models](../../genai/multimodal/vision-language-models.md) for multimodal embedding approaches

## Connections

- **[Generative Recommenders](generative-recommenders.md)**: Generative recommenders (TIGER, ActionToken) replace the two-tower architecture with sequence-to-sequence models that directly generate item IDs.
- **[Sequential Recommendations](sequential-recommendations.md)**: Two-tower models provide the retrieval backbone that sequential models build on for session-aware candidate generation.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must the item tower in a two-tower model be stateless and avoid user-specific features?", "options": ["User features are not useful for recommendations", "Stateless item towers allow pre-computing all item embeddings offline and indexing them with ANN for sub-millisecond retrieval", "Stateless models are easier to train", "User features would make the model overfit"], "correct": 1, "explanation": "The key serving advantage of two-tower models comes from pre-computing all item embeddings offline and building an ANN index. If the item tower used user-specific features (like past interactions with that item), embeddings would need to be recomputed per user, breaking the decoupling that enables efficient retrieval."}, {"question": "What role does temperature scaling play in training two-tower models?", "options": ["It normalizes the learning rate", "Low temperature creates a sharp distribution focusing the model on hard negatives, while high temperature creates a smooth distribution for easier optimization", "It controls the batch size during training", "It determines the embedding dimension"], "correct": 1, "explanation": "Temperature tau in the softmax loss controls the sharpness of the distribution over negatives. Low tau (0.01-0.05) focuses gradients on hard negatives, improving retrieval quality but making training less stable. High tau (0.1-0.5) is easier to optimize but less discriminative. The default starting point is tau=0.07."}, {"question": "How do in-batch negatives provide training signal for two-tower models?", "options": ["They are explicitly sampled from the item catalog", "Other items in the same training batch serve as negatives for each query, giving B-1 negatives per positive with batch size B", "They are generated by a separate retrieval model", "They require a dedicated negative sampling pipeline"], "correct": 1, "explanation": "In a batch of B query-positive pairs, each query can use the other B-1 positive items as negatives since random items from other users are likely irrelevant. With batch size 4096, each positive gets 4095 negatives for free, making this an efficient training strategy."}, {"question": "What is the key difference between two-tower retrieval and cross-network ranking?", "options": ["Two-tower is always more accurate", "Two-tower uses dot-product interaction for fast ANN retrieval (100M to 500 candidates), while cross-network captures arbitrary feature interactions for expressive ranking (500 to 20 candidates)", "Cross-network is faster at serving time", "They serve identical purposes in the recommendation pipeline"], "correct": 1, "explanation": "Two-tower and cross-network are complementary stages. Two-tower enables sub-millisecond retrieval via dot-product similarity and ANN search. Cross-network (DCN-V2) captures complex feature interactions for ranking but requires scoring all candidates, making it too slow for retrieval over millions of items."}, {"question": "Why is hard negative mining essential for production-quality two-tower retrieval?", "options": ["Random negatives are too expensive to sample", "Random negatives from unrelated users are trivially easy, while hard negatives (popular items the user has not interacted with) teach the model fine-grained distinctions", "Hard negatives reduce training time", "Without hard negatives the model cannot converge"], "correct": 1, "explanation": "In-batch negatives are mostly easy because random items from other users are obviously irrelevant. Hard negative mining finds items with high similarity to the user embedding but no interaction, forcing the model to learn subtle preference distinctions. A mixed strategy of 50% easy, 30% medium, 20% hard negatives is typical."}]'></div>

<div class="flashcard-deck" data-deck-id="two-tower-models" data-cards='[{"front": "Why must the item tower in a two-tower model be stateless?", "back": "Stateless item towers allow pre-computing all item embeddings offline and indexing them with ANN for sub-millisecond retrieval. User-specific features would break this decoupling."}, {"front": "What role does temperature scaling play in training two-tower models?", "back": "Temperature tau controls softmax sharpness. Low tau (0.01-0.05) focuses on hard negatives for better retrieval but unstable training. High tau (0.1-0.5) is easier to optimize but less discriminative."}, {"front": "How do in-batch negatives work in two-tower training?", "back": "In a batch of B query-positive pairs, each query uses the other B-1 items as negatives via cross-entropy on logits = user_embeddings @ item_embeddings.T / tau."}, {"front": "What is the key serving advantage of two-tower over cross-network models?", "back": "Two-tower enables pre-computing item embeddings offline and using ANN search, achieving under 5ms retrieval for 100M items. Cross-network requires scoring all candidates at inference time."}, {"front": "How are two-tower and cross-network models complementary?", "back": "Two-tower handles retrieval (fast, broad, 100M to 500 candidates). Cross-network handles ranking (expressive, targeted, 500 to 20). Production systems use both in sequence."}, {"front": "What hard negative mining strategies improve two-tower model quality?", "back": "Popularity-biased sampling, model-based mining (finding high-similarity unclicked items), and mixed strategies like 50% in-batch, 30% popularity-biased, 20% model-based."}, {"front": "How does multi-task two-tower training balance multiple objectives?", "back": "Uses uncertainty weighting: L = sum(1/2 * sigma_i^2 * L_i) + sum(log sigma_i), where learnable sigma_i parameters automatically balance task losses like click, purchase, and watch time."}]'></div>

