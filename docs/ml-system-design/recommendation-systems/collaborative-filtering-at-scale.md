---
title: "Collaborative Filtering at Scale"
tags:
  - ml-system-design
  - recommendation-systems
  - collaborative-filtering
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Collaborative Filtering at Scale

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Embedding Infrastructure](../infrastructure/embedding-infrastructure.md)

## Problem Statement

Design a movie and show recommendation system for a streaming platform with 250M+ subscribers and a catalog of 15,000+ titles. Users interact primarily through implicit feedback — views, watch time, thumbs up/down, and add-to-list actions. The system must deliver personalized recommendations across the homepage, "Because You Watched" rows, and post-play autoplay. Latency must stay under 150ms at p99 while serving 50K+ QPS.

## Clarifying Questions to Ask

- **Feedback type**: Are we working with explicit ratings (1–5 stars) or implicit feedback (views, completions, skips)? Most modern systems are implicit-heavy — this changes the loss formulation significantly.
- **Sparsity tolerance**: With 250M users and 15K titles, the interaction matrix has ~3.75B cells but only ~0.1% observed. How do we handle 99.9%+ unobserved entries?
- **Real-time updates**: Should a user's recommendation change within seconds of watching a new show, or is daily batch sufficient?
- **Exploration vs. exploitation**: How much of the recommendation surface should surface new/diverse content versus proven engagement drivers?
- **Business constraints**: Are there editorial slots, franchise promotions, or content-windowing rules that override the model?

## High-Level Architecture

```mermaid
graph TB
    subgraph Offline Pipeline
        A[Interaction Logs<br/>Views, Ratings, Watch Time] --> B[Spark/Flink<br/>Feature Engineering]
        B --> C[User-Item Matrix<br/>Sparse Representation]
        C --> D[Model Training<br/>ALS / SVD++ / NCF]
        D --> E[User Embeddings<br/>250M × 128-d]
        D --> F[Item Embeddings<br/>15K × 128-d]
        F --> G[FAISS ANN Index]
    end

    subgraph Serving
        H[User Request] --> I[Feature Store<br/>Redis]
        I --> J[User Embedding Lookup]
        J --> K[ANN Search<br/>Top-500 Candidates]
        K --> L[Ranking Model<br/>Score + Re-rank]
        L --> M[Diversity + Business Rules]
        M --> N[Response<br/>Top 20 Items]
    end

    G --> K
    E --> J

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

Collaborative filtering leverages the **collective behavior** of users to make recommendations. The core assumption: users who agreed in the past will agree in the future. This is fundamentally a matrix completion problem — given a sparse user-item interaction matrix $R \in \mathbb{R}^{m \times n}$ (250M users × 15K items), predict the missing entries.

Three generations of approaches:

| Generation | Method | Strengths | Weaknesses |
|-----------|--------|-----------|------------|
| Classical | User-user / Item-item KNN | Interpretable, simple | Doesn't scale, sparse neighborhoods |
| Matrix Factorization | ALS, SVD++, FM | Handles sparsity, latent factors | Cold start, no side features |
| Neural | NCF, GMF, DeepFM | Non-linear interactions, feature fusion | Compute-heavy, harder to debug |

### Objective Function

For implicit feedback, standard regression on ratings is inappropriate. Instead, use **weighted matrix factorization**:

$$\min_{U, V} \sum_{(i,j)} w_{ij} (r_{ij} - u_i^T v_j)^2 + \lambda (\|U\|^2 + \|V\|^2)$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $w_{ij} = 1 + \alpha \cdot \text{confidence}(r_{ij})$ — higher weight for stronger signals (completed a series vs. clicked and abandoned).

???+ eli5 "🧸 Explain Like I'm 5"
    Collaborative filtering fills in a giant, mostly-empty spreadsheet of user-movie reactions. Picture the sheet: users are rows, movies are columns, and most cells are blank because nobody watches everything. Each user gets a secret "taste" vector and each movie gets a secret "flavor" vector. Multiplying them gives a predicted match score — if the taste and flavor vectors point in the same direction, the user will probably like the movie. Stronger engagement signals — finishing a whole series vs. a quick click — get higher weight, so the model takes them more seriously. A small penalty is added to keep the vectors from becoming unrealistically large — this forces the model to learn general patterns instead of memorizing noise.

Alternative: **BPR (Bayesian Personalized Ranking)** for pairwise optimization — rank observed items above unobserved:

$$\mathcal{L}_{BPR} = -\sum_{(i,j,k)} \ln \sigma(\hat{r}_{ij} - \hat{r}_{ik}) + \lambda \|\Theta\|^2$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $j$ is a positive item and $k$ is a sampled negative.

???+ eli5 "🧸 Explain Like I'm 5"
    BPR skips guessing exact ratings and just learns to rank what the user picked above what they didn't. Instead of predicting a score, it asks: "did this user prefer the movie they actually watched over a random movie they didn't watch?" The training signal is pairs: one item the user chose (positive) and one they didn't (negative). The model learns to score the chosen item higher than the unchosen one. This pairwise approach fits real-world data well — you rarely know *how much* someone liked something, only that they chose it over the alternatives they had access to.

## Step 2: Matrix Factorization Methods

### ALS (Alternating Least Squares)

The workhorse for large-scale collaborative filtering. Netflix Prize winner BellKor used variants of this.

**How it works**: Alternating between fixing user factors and solving for item factors, and vice versa. Each sub-problem is a regularized least-squares problem with a closed-form solution.

```text
while not converged:
    Fix V, solve for each u_i: u_i = (V^T C_i V + λI)^{-1} V^T C_i p_i
    Fix U, solve for each v_j: v_j = (U^T C_j U + λI)^{-1} U^T C_j p_j
```

**Why ALS for implicit feedback**: Unlike SGD-based methods, ALS naturally handles confidence-weighted implicit data. Each unobserved entry gets low confidence rather than zero, avoiding the trap of treating all missing data as negative.

**Scaling ALS**: The user and item factor updates are independent — embarrassingly parallel. Spark's ALS implementation distributes factor blocks across a cluster. Netflix ran this on hundreds of nodes over their full interaction matrix.

### SVD++

SVD++ extends standard SVD by incorporating **implicit feedback signals** into the factorization:

$$\hat{r}_{ij} = \mu + b_i + b_j + q_j^T \left( p_i + |N(i)|^{-0.5} \sum_{k \in N(i)} y_k \right)$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $N(i)$ is the set of items user $i$ has interacted with, and $y_k$ are item-side implicit factors. The term $|N(i)|^{-0.5} \sum y_k$ captures the user's implicit taste profile without requiring explicit ratings.

???+ eli5 "🧸 Explain Like I'm 5"
    SVD++ recognizes that even the movies a user browsed without rating reveal their taste. Standard matrix factorization uses only explicit ratings, but SVD++ folds in implicit signals too. The prediction **r̂_ij** starts from a base rating **μ**, adds a user bias **b_i** and an item bias **b_j**, then multiplies the item vector **q_j** by a user vector blending two parts: the explicit preference **p_i** and an implicit profile built from every item **k** in the user's history **N(i)**. That implicit profile — **|N(i)|^{-0.5} Σ y_k** — averages the side-information vectors of all interacted items, scaled down so heavy browsers don't dominate. The result captures "this user watches lots of sci-fi" even if they never rated one.

**Interview angle**: SVD++ shows you understand that a user's behavior on items they *didn't* rate still carries signal. This is the bridge between pure matrix factorization and neural approaches.

### Factorization Machines (FM)

FMs generalize matrix factorization to arbitrary feature vectors:

$$\hat{y}(x) = w_0 + \sum_{i} w_i x_i + \sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle v_i, v_j \rangle x_i x_j$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

**Why FMs matter**: They can incorporate side information (user demographics, item metadata, context) that pure MF cannot. The pairwise interaction term $\langle v_i, v_j \rangle$ is equivalent to MF when the features are just user/item IDs, but extends naturally to rich feature vectors.

**Real-world usage**: FMs and their deep variants (DeepFM, Wide & Deep) are the backbone of many production recommendation systems at companies like Criteo and Alibaba.

## Step 3: Neural Collaborative Filtering

### GMF + MLP Fusion (Neural CF)

The seminal He et al. (2017) paper proposes fusing two parallel paths:

```mermaid
graph LR
    subgraph Input
        A[User ID Embedding<br/>p_u] --> B[GMF Path]
        A --> C[MLP Path]
        D[Item ID Embedding<br/>q_i] --> B
        D --> C
    end

    subgraph GMF
        B --> E[Element-wise Product<br/>p_u ⊙ q_i]
    end

    subgraph MLP
        A --> F[Concatenate]
        D --> F
        F --> G[Dense 128 → ReLU]
        G --> H[Dense 64 → ReLU]
        H --> I[Dense 32 → ReLU]
    end

    E --> J[Concatenate]
    I --> J
    J --> K["Output Layer<br/>σ → P(click)"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**GMF (Generalized Matrix Factorization)**: Element-wise product of user and item embeddings — captures linear interaction, equivalent to traditional MF.

**MLP (Multi-Layer Perceptron)**: Concatenated embeddings through deep layers — captures higher-order, non-linear interactions that MF misses.

**Fusion**: Concatenate the GMF output and MLP output, then pass through a final sigmoid layer. This lets the model learn when linear interactions suffice and when non-linear patterns add value.

### Training Implicit Feedback at Scale

The key challenge: with 250M users and 15K items, but only ~0.1% observed, you have ~3.75M positives and ~3.75B potential negatives.

**Negative sampling strategy**:
- **Uniform random**: Sample negatives uniformly from unobserved items. Simple but wasteful — most random negatives are obviously irrelevant (a user who watches horror is unlikely to watch kids' shows, but this is trivial to learn).
- **Popularity-weighted**: Sample negatives proportional to item popularity. Forces the model to distinguish between popular items the user likes vs. popular items they ignore.
- **Hard negative mining**: Use the current model to find items that score high but the user hasn't interacted with. Most informative but expensive — run in batches.

**Recommended ratio**: 4–8 negatives per positive. Beyond 10, returns diminish and training cost spikes.

## Step 4: Scaling Techniques

### Distributed Training

| Approach | When to Use | Trade-off |
|----------|------------|-----------|
| Data parallelism (DDP) | Model fits in single GPU memory | Simple, near-linear scaling |
| Model parallelism | Embedding tables too large for one GPU | Complex, communication bottleneck |
| Hybrid (embeddings sharded + data parallel) | 250M user embeddings | Production choice at scale |

For 250M users × 128 dimensions × 4 bytes = ~128GB for user embeddings alone. This exceeds single-GPU memory, requiring **embedding table sharding** across multiple GPUs with AllReduce for gradient synchronization.

### Approximate Nearest Neighbor (ANN) Search

After training, serving requires finding the top-K items closest to a user's embedding in the 128-d space. Exact search is O(n) — too slow for 15K items at 50K QPS.

**FAISS (Facebook AI Similarity Search)**: IVF (Inverted File Index) + PQ (Product Quantization). Cluster items into Voronoi cells, then quantize within cells. Achieves sub-millisecond search over millions of vectors.

**ScaNN (Google)**: Learned quantization that adapts to the data distribution. Often 2-3x faster than FAISS at the same recall.

### Handling Sparsity

With 99.9%+ unobserved entries, the model must generalize from very few signals:

- **Side features**: Incorporate user demographics, item metadata, and context via factorization machines or feature-aware neural models.
- **Graph-based propagation**: Treat the user-item interaction as a bipartite graph. GraphSAGE or LightGCN propagate signals through the graph, effectively "filling in" sparse regions.
- **Transfer learning**: Pre-train on abundant implicit signals (views, clicks) and fine-tune on sparse explicit signals (ratings, purchases).

## Step 5: Real-World Systems

### Netflix Two-Stage Approach

Netflix's recommendation system is a canonical example of collaborative filtering at scale:

1. **Candidate generation**: Multiple recall sources run in parallel — personalized ranker (collaborative filtering), row-based models (genre rows), trending, and editorial. Each returns hundreds of candidates.
2. **Ranking**: A single large model scores all candidates using hundreds of features including collaborative embeddings, content features, and context. Netflix uses a hybrid approach — collaborative filtering embeddings are features *into* the ranking model, not the ranking model itself.

**Key insight**: Netflix found that pure collaborative filtering has diminishing returns. The last 10% of performance comes from combining CF with content understanding, context, and business logic.

### Spotify Discover Weekly

Spotify's approach combines collaborative filtering with NLP:

1. **Item-item collaborative filtering**: If users who liked song A also liked song B, recommend B to users who liked A. Run on the full listening graph.
2. **Natural language processing**: Analyze blog posts, reviews, and social media to understand how people describe music. Create text-based embeddings that complement CF embeddings.
3. **Audio analysis**: Raw audio CNN features serve as a cold-start fallback and help with new releases.

**The fusion**: Spotify creates a unified embedding space where CF signals, NLP signals, and audio signals coexist. A user's taste profile is a weighted combination of all three.

## Trade-offs and Design Decisions

### Exploration vs. Exploitation

| Strategy | How It Works | Risk |
|----------|-------------|------|
| ε-greedy | With probability ε, show a random/exploratory item | Poor exploration quality |
| Thompson Sampling | Sample from posterior over item reward, pick argmax | Requires Bayesian formulation |
| UCB (Upper Confidence Bound) | Add exploration bonus proportional to uncertainty | Over-explores well-known items |
| Pessimistic elimination | Remove items with low confidence lower bounds | Conservative, slow exploration |

**Production approach**: Most companies use a blend — 80-90% exploitation (model-ranked items) + 10-20% exploration (new releases, under-served genres, diversity slots).

### Popularity Bias

Popular items dominate collaborative filtering because they have the most interactions. This creates a **rich-get-richer feedback loop**:

- Popular items appear in more training examples → higher predicted scores → shown more often → collect more interactions.
- Long-tail items starve for exposure.

**Mitigations**:
- **Inverse propensity weighting (IPW)**: Down-weight popular items during training by $1 / \sqrt{\text{popularity}}$.
- **Exposure fairness**: Guarantee minimum exposure slots for long-tail content.
- **Post-hoc re-ranking**: After model scoring, apply MMR (Maximal Marginal Relevance) to penalize redundancy.

## Evaluation

### Offline Metrics

| Metric | Formula | What It Captures |
|--------|---------|-----------------|
| Recall@K | $\frac{\text{relevant in top-K}}{\text{total relevant}}$ | How many relevant items appear in top-K |
| NDCG@K | $\frac{DCG@K}{IDCG@K}$ | Ranking quality — rewards relevant items appearing higher |
| Hit Rate@K | $1$ if any relevant item in top-K, else $0$ | Binary: did we surface anything useful? |
| MAP | Mean of AP across users | Average precision across the full ranking |
| Coverage | $\frac{\text{unique items recommended}}{\text{catalog size}}$ | Are we recommending the full catalog or just head items? |

### Online Metrics

- **Engagement**: Click-through rate, average watch time per session, sessions per week.
- **Retention**: 7-day and 30-day user return rate.
- **Diversity**: Intra-list diversity (average pairwise distance between recommended items).
- **Business**: Subscriber retention, content hours watched, revenue per user.

### A/B Testing Protocol

1. **Shadow mode** (1% traffic): Log model predictions without serving them. Compare offline metrics.
2. **Canary** (5% traffic): Serve to a small cohort. Monitor engagement and guardrail metrics (latency, error rate).
3. **Full rollout** (50/50 split): Minimum 7-day experiment to capture weekly patterns. Use CUPED for variance reduction.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | 250M users, 15K titles, implicit feedback, 150ms p99 |
| 3–8 min | ML Framing | Matrix completion on sparse implicit data. BPR or weighted MF loss |
| 8–14 min | Model Architecture | ALS baseline → SVD++ → NCF (GMF + MLP fusion). Explain the progression |
| 14–18 min | Scaling | Distributed training (embedding sharding), ANN search (FAISS/ScaNN), negative sampling |
| 18–22 min | Real Systems | Netflix two-stage, Spotify CF + NLP + audio fusion |
| 22–26 min | Trade-offs | Exploration/exploitation (Thompson sampling), popularity bias (IPW, MMR) |
| 26–30 min | Evaluation & Edge Cases | Recall@K, NDCG, A/B testing protocol, cold start fallbacks |

## Common Mistakes

1. **Treating implicit feedback as explicit**: A "view" is not a 5-star rating. Use weighted or pairwise losses, not MSE on a binary label.
2. **Ignoring negative sampling**: With 99.9%+ sparsity, uniform negatives are wasteful. Use popularity-weighted or hard negative mining.
3. **No exploration mechanism**: Pure exploitation leads to filter bubbles and stale recommendations. Allocate 10-20% of surface for exploration.
4. **Evaluating only offline**: Offline metrics (Recall@K) correlate weakly with online engagement. Always A/B test.
5. **Overcomplicating the baseline**: Start with ALS on Spark — it scales, it's interpretable, and it's often 80% of the value. Add neural methods only when the baseline saturates.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is ALS (Alternating Least Squares) preferred over SGD for implicit feedback collaborative filtering?", "options": ["ALS is always faster to converge", "ALS naturally handles confidence-weighted implicit data where unobserved entries get low confidence rather than zero", "SGD cannot be parallelized", "ALS requires less memory than SGD"], "correct": 1, "explanation": "Unlike SGD methods that treat all missing data as negative, ALS assigns low confidence to unobserved entries, avoiding the trap of treating implicit absence as explicit negative feedback. ALS also has embarrassingly parallel user and item factor updates, making it ideal for distributed training at scale."}, {"question": "What is the key insight behind SVD++ that distinguishes it from standard matrix factorization?", "options": ["It uses a larger embedding dimension", "It incorporates implicit feedback from items a user interacted with but did not explicitly rate", "It trains faster than standard SVD", "It eliminates the need for negative sampling"], "correct": 1, "explanation": "SVD++ adds implicit factors from a user interaction set N(i), capturing taste signals from items the user engaged with even without explicit ratings. The term |N(i)|^{-0.5} * sum(y_k) represents the user implicit taste profile, bridging pure MF and neural approaches."}, {"question": "What negative sampling ratio is recommended for training implicit feedback models, and why?", "options": ["1:1 because it balances the loss equally", "4-8 negatives per positive because returns diminish beyond 10 and training cost spikes", "100:1 to match the sparsity ratio", "Any ratio works as long as the loss converges"], "correct": 1, "explanation": "A 4-8 negatives per positive ratio provides sufficient training signal without excessive compute. Beyond 10 negatives per positive, the marginal improvement in model quality diminishes while training cost increases significantly. The ratio also depends on using popularity-weighted or hard negative mining strategies."}, {"question": "How does inverse propensity weighting (IPW) mitigate popularity bias in collaborative filtering?", "options": ["It removes popular items from training entirely", "It downweights popular items during training by 1/sqrt(popularity)", "It upsamples unpopular items to match popular item frequency", "It trains separate models for popular and unpopular items"], "correct": 1, "explanation": "IPW reduces the training signal from popular items that dominate the interaction matrix, preventing the rich-get-richer feedback loop where popular items appear in more examples, get higher predicted scores, are shown more often, and collect even more interactions."}, {"question": "Why does Netflix use collaborative filtering embeddings as features into a ranking model rather than using CF directly for ranking?", "options": ["CF models are too slow for real-time serving", "Pure collaborative filtering has diminishing returns and the last 10% of performance comes from combining CF with content understanding, context, and business logic", "Netflix does not have enough data for CF", "CF cannot handle implicit feedback"], "correct": 1, "explanation": "Netflix discovered that CF alone reaches a performance ceiling. By using CF embeddings as features in a larger ranking model that also incorporates content features, context, and business rules, they achieve better recommendation quality than any single approach."}]'></div>

<div class="flashcard-deck" data-deck-id="collaborative-filtering-at-scale" data-cards='[{"front": "Why is ALS preferred over SGD for implicit feedback collaborative filtering?", "back": "ALS naturally handles confidence-weighted implicit data where unobserved entries get low confidence rather than zero, avoiding treating all missing data as negative. ALS updates are also embarrassingly parallel."}, {"front": "What distinguishes SVD++ from standard matrix factorization?", "back": "SVD++ incorporates implicit feedback from items a user interacted with but did not explicitly rate by adding an implicit factors term to capture user taste profile without explicit ratings."}, {"front": "What negative sampling ratio is recommended for implicit feedback models?", "back": "4-8 negatives per positive. Beyond 10, returns diminish and training cost spikes significantly."}, {"front": "What is the key challenge when using ANN search for serving collaborative filtering?", "back": "Exact nearest neighbor search is O(n) and too slow for large catalogs. FAISS IVF + PQ or ScaNN achieve sub-millisecond search over millions of vectors."}, {"front": "How does popularity bias affect collaborative filtering recommendations?", "back": "Popular items dominate because they have more interactions, creating a rich-get-richer feedback loop. Mitigations include inverse propensity weighting, exposure fairness guarantees, and MMR re-ranking."}, {"front": "What is the core assumption behind collaborative filtering?", "back": "Users who agreed in the past will agree in the future. It is fundamentally a matrix completion problem predicting missing entries in a sparse user-item interaction matrix."}, {"front": "What A/B testing protocol is recommended for collaborative filtering systems?", "back": "Shadow mode on 1% traffic, then canary on 5%, then full 50/50 split for a minimum of 7 days to capture weekly patterns. CUPED is used for variance reduction."}]'></div>
