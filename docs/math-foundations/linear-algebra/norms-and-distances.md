---
title: "Norms and Distances"
tags:
  - linear-algebra
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Norms and Distances

## TL;DR

A **norm** measures the "size" of a vector (like measuring the length of a stick). A **distance** measures how far apart two points are (like measuring the gap between two sticks). The most common norms: **L2 (Euclidean)** — straight-line distance, like a ruler; this is used in MSE loss and Ridge regularization. **L1 (Manhattan)** — distance along grid lines like city blocks; used in Lasso regularization to zero out unimportant features. **Cosine similarity** — only cares about the angle between two vectors, not their length; two word embeddings pointing in the same direction are "similar" even if one is 10× longer than the other. Choosing the wrong distance metric is one of the most common ways to silently break a search or recommendation system.

## Intuition

A norm answers "how big is this vector?" A distance answers "how far apart are these two points?" They're two sides of the same coin: distance is the norm of a difference vector.

L2 (Euclidean) is what you'd measure with a ruler — straight-line distance through space. L1 (Manhattan) is city-block distance — you can only travel along grid lines. Cosine doesn't care about magnitude at all; it only measures the angle between vectors. Two embedding vectors pointing in the same direction but at different scales — one enthusiastic, one muted — have cosine similarity near 1 even though their Euclidean distance is large.

```mermaid
graph LR
    subgraph "Vector x"
        A["x = [x₁, x₂, ..., xₙ]"]
    end
    subgraph "Norms"
        B["L1: ||x||₁ = Σ|xᵢ|"]
        C["L2: ||x||₂ = √(Σxᵢ²)"]
        D["L∞: ||x||∞ = max|xᵢ|"]
    end
    subgraph "Distances"
        E["Euclidean: ||x - y||₂"]
        F["Manhattan: ||x - y||₁"]
        G["Cosine: 1 - (x·y)/(||x||₂||y||₂)"]
    end
    A --> B
    A --> C
    A --> D
    B --> F
    C --> E
    C --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Norms: Measuring Vector Magnitude

A norm is any function $\|\cdot\| : \mathbb{R}^n \to \mathbb{R}$ satisfying three properties: non-negativity ($\|x\| \geq 0$, zero only at $x=0$), absolute homogeneity ($\|cx\| = |c|\|x\|$), and the triangle inequality ($\|x + y\| \leq \|x\| + \|y\|$).

The **Lp norm** generalizes all common norms into a single formula:

$$\|x\|_p = \left(\sum_{i=1}^n |x_i|^p\right)^{1/p}$$

Read this as: raise each component to power $p$, sum them, take the $p$-th root. Varying $p$ changes how large components are penalized.

| Symbol | Meaning |
|---|---|
| $x_i$ | $i$-th component of vector $x$ |
| $p$ | norm order — controls sensitivity to outliers |
| $\|x\|_p$ | Lp norm of vector $x$ |

**Mini-example:** For $x = [3, -4]$:
- L1: $|3| + |-4| = 7$
- L2: $\sqrt{3^2 + (-4)^2} = 5$
- L∞: $\max(|3|, |-4|) = 4$

???+ eli5 "🧸 Explain Like I'm 5"
    A norm is a ruler for arrows. If your arrow goes 3 steps right and 4 steps down, the L1 ruler says you walked 7 blocks total (like a taxicab going around city blocks). The L2 ruler draws a straight line from start to end and measures 5 units (as the crow flies). Which ruler you pick changes what "big" means — L1 treats every step equally, L2 lets one huge step dominate the count.

### L1 Norm (Manhattan)


This equation gives the formal version of the idea in L1 Norm Manhattan.

$$\|x\|_1 = \sum_{i=1}^n |x_i|$$

Sum of absolute values. Robust to outliers (doesn't square them). Used in LASSO regression to drive feature weights to exactly zero — the L1 penalty has a "corner" at zero that encourages sparsity.

**Mini-example:** $x = [2, -3, 1]$. L1 = $2 + 3 + 1 = 6$.

### L2 Norm (Euclidean)


This equation gives the formal version of the idea in L2 Norm Euclidean.

$$\|x\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$$

The standard Euclidean length. Squaring emphasizes large components — a component of 5 contributes 25× more than a component of 1. This makes L2 sensitive to outliers. Used in MSE loss and ridge regression.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine judging how late you are for three back-to-back meetings. The L1 answer
    is simple: add up all the minutes you were late, treating every minute the same.
    The L2 answer squares each delay before adding, so one huge 10-minute miss counts
    100 times more than ten 1-minute misses. Then it takes the square root to get
    back to minutes. This makes L2 very sensitive to one big blunder, while L1 just
    accumulates all the small annoyances equally. In machine learning, L1 loss is
    less bothered by occasional extreme outliers, while L2 loss will try very hard
    to fix any single large error.

**Mini-example:** $x = [2, -3, 1]$. L2 = $\sqrt{4 + 9 + 1} = \sqrt{14} \approx 3.74$.

### Cosine Distance


This equation gives the formal version of the idea in Cosine Distance.

$$\text{cosine distance}(x, y) = 1 - \frac{x \cdot y}{\|x\|_2 \|y\|_2}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Two recipes for chocolate cake — one makes 12 servings, the other makes 2 — but
    they use the same ingredient ratios. Are they similar recipes? Cosine distance
    would say yes, they are nearly identical. It divides the dot product by the
    lengths of both vectors, which cancels out the overall scale and leaves only the
    directional pattern. If the recipes point in the same direction (same ratios),
    cosine similarity is close to 1 and cosine distance is close to 0. If they are
    completely different (all flour vs. all sugar), cosine similarity is close to 0
    and distance close to 1. This is why text embeddings use cosine — the same
    meaning expressed in different lengths of text still points in the same direction.

Measures the angle between vectors, ignoring magnitude entirely. Output ranges from 0 (same direction) to 2 (opposite direction). Dominates embedding-based retrieval because in high-dimensional spaces, magnitude often encodes confidence or frequency while direction encodes meaning.

**Mini-example:** $x = [2, 3]$, $y = [4, 6]$. Dot product = $8 + 18 = 26$. L2 norms: $\|x\|_2 = \sqrt{13} \approx 3.61$, $\|y\|_2 = \sqrt{52} \approx 7.21$. Cosine similarity = $26 / (3.61 \times 7.21) \approx 1.0$. Even though $y$ is twice as large, they point in the same direction.

???+ eli5 "🧸 Explain Like I'm 5"
    Cosine distance ignores how long your arrow is and only cares about which way it points. Two arrows pointing northeast have cosine distance near 0 even if one is a tiny nub and the other is a spear. This is why embedding search uses cosine: "king" and "queen" point in similar directions (both royal) even if one appears more often in text and gets a longer vector.

### Distance Metrics as Norms of Differences

Each norm induces a distance: $d(x, y) = \|x - y\|_p$. The choice depends on your data geometry:

| Metric | Formula | Best For |
|--------|---------|----------|
| Euclidean | $\sqrt{\sum (x_i - y_i)^2}$ | Continuous features, well-scaled data |
| Manhattan | $\sum \|x_i - y_i\|$ | High-dimensional sparse data |
| Cosine | $1 - \frac{x \cdot y}{\|x\|\|y\|}$ | Embeddings, text, direction-sensitive features |
| Hamming | Count of differing dimensions | Binary vectors, categorical codes |

### Role in Embedding Retrieval

Embedding-based search (RAG, semantic search, recommendation) converts items to vectors, then retrieves the nearest neighbors by distance. The choice of metric determines what "nearest" means:

- **Cosine distance** is standard for text embeddings (SBERT, OpenAI ada-002, etc.) because semantic direction matters more than magnitude.
- **Euclidean distance** works when scales are meaningful — collaborative filtering ratings, image embeddings where brightness matters.
- **Inner product** (dot product) is fastest and preferred for some approximate nearest neighbor (ANN) libraries, but it conflates magnitude and direction.

### Regularization: Norms as Penalties

In supervised learning, norms penalize model complexity:

- **L1 regularization (LASSO):** $L(\theta) + \lambda \|\theta\|_1$ — encourages sparse weights, drives irrelevant features to exactly zero.
- **L2 regularization (Ridge):** $L(\theta) + \lambda \|\theta\|_2^2$ — shrinks all weights toward zero but never to exactly zero; handles multicollinearity.
- **Elastic Net:** $L(\theta) + \lambda_1 \|\theta\|_1 + \lambda_2 \|\theta\|_2^2$ — combines sparsity with group stability.

The geometry difference: L1 contours are diamond-shaped (corners at axes → sparsity), L2 contours are circular (no corners → weights shrink together).

## Key Equations

1. **Lp Norm** — the unifying formula for all Lp norms:

$$\|\mathbf{x}\|_p = \left(\sum_{i=1}^n |x_i|^p\right)^{1/p}$$

   Raise each component to $p$, sum, take the $p$-th root. Larger $p$ puts more weight on the largest component.

2. **Cosine Similarity** — directional agreement between vectors:

$$\text{cosine sim}(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2}$$

   The normalized dot product. Range $[-1, 1]$: 1 = same direction, 0 = orthogonal, -1 = opposite.

   | Symbol | Meaning |
   |---|---|
   | $\mathbf{x} \cdot \mathbf{y}$ | dot product = $\sum x_i y_i$ |
   | $\|\mathbf{x}\|_2$ | L2 norm of $\mathbf{x}$ |

3. **Regularized Loss** — combining prediction loss with norm penalty:

$$\mathcal{L}(\theta) = \frac{1}{n}\sum_{i=1}^n L(y_i, \hat{y}_i) + \lambda \|\theta\|_p$$

???+ eli5 "🧸 Explain Like I'm 5"
    The Lp norm is a dial that controls how much one big number dominates the total.
    Turn the dial to p=1 and every number counts equally — a model error of 10 is
    ten times worse than an error of 1. Turn it to p=2 and big errors get squared —
    the error of 10 is now 100 times worse than 1, so the model works hard to avoid
    any single large mistake. Cosine similarity turns both vectors into unit length
    first (divides by their norms), then measures how well their directions match —
    ranging from 1 (parallel) to -1 (opposite). The regularized loss adds a norm
    penalty to the prediction error: the model cannot make weights too large without
    paying a price in the loss. L1 penalty zeroes out small, unhelpful weights
    entirely; L2 penalty shrinks all weights proportionally but rarely zeroes them.

   The regularization term $\lambda \|\theta\|_p$ penalizes complexity. L1 gives sparsity; L2 gives shrinkage.

4. **Unit Ball Geometry** — the set of vectors with norm $\leq 1$:

   L1 unit ball is a diamond (points on axes). L2 unit ball is a circle. L∞ unit ball is a square. This geometry directly explains why L1 induces sparsity — intersections with the constraint region tend to hit corners.

## Code Implementation

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances, manhattan_distances
from sklearn.preprocessing import normalize

# --- Vector Norms ---
x = np.array([3, -4, 2, -1])

l1 = np.linalg.norm(x, ord=1)
l2 = np.linalg.norm(x, ord=2)
linf = np.linalg.norm(x, ord=np.inf)

print(f"L1: {l1:.2f}, L2: {l2:.2f}, L∞: {linf:.2f}")
# L1: 10.00, L2: 5.48, L∞: 4.00

# --- Distance Matrices ---
X = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print("Euclidean distances:\n", euclidean_distances(X))
print("Cosine similarities:\n", cosine_similarity(X))

# --- Embedding Search with Cosine ---
queries = np.array([[1, 0, 1],
                    [0, 1, 0]])
documents = np.array([[1, 0, 0],
                      [0, 1, 1],
                      [1, 1, 0],
                      [0, 0, 1]])

# Normalize to unit length for cosine
queries_norm = normalize(queries)
documents_norm = normalize(documents)

# Cosine similarity = dot product after normalization
scores = queries_norm @ documents_norm.T
nearest = np.argmax(scores, axis=1)
print(f"Nearest doc for each query: {nearest}")  # e.g., [0, 2]

# --- L1 Regularization (LASSO) ---
from sklearn.linear_model import Lasso, Ridge
from sklearn.datasets import make_regression

X_reg, y_reg = make_regression(n_samples=100, n_features=20, noise=0.1, random_state=42)

lasso = Lasso(alpha=0.1)  # alpha = lambda
ridge = Ridge(alpha=0.1)

lasso.fit(X_reg, y_reg)
ridge.fit(X_reg, y_reg)

print(f"Lasso non-zero features: {np.sum(lasso.coef_ != 0)} / {X_reg.shape[1]}")
print(f"Ridge non-zero features: {np.sum(ridge.coef_ != 0)} / {X_reg.shape[1]}")

# --- From Scratch: Cosine Distance ---
def cosine_distance(x, y):
    dot = np.dot(x, y)
    norm_x = np.sqrt(np.dot(x, x))
    norm_y = np.sqrt(np.dot(y, y))
    return 1 - dot / (norm_x * norm_y)

def knn_search(query, database, k=3, metric='cosine'):
    if metric == 'cosine':
        distances = np.array([cosine_distance(query, db) for db in database])
    elif metric == 'euclidean':
        distances = np.linalg.norm(database - query, axis=1)
    elif metric == 'manhattan':
        distances = np.sum(np.abs(database - query), axis=1)
    nearest_idx = np.argsort(distances)[:k]
    return nearest_idx, distances[nearest_idx]

# Demo
database = np.random.randn(100, 10)
query = np.random.randn(10)
idx, dists = knn_search(query, database, k=5, metric='cosine')
print(f"Top-5 indices: {idx}, distances: {dists}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Metric selection trade-off:** "When do you pick cosine vs. Euclidean for embedding search?" The answer: text embeddings → cosine, as magnitude captures frequency not semantics. For well-scaled numeric features → Euclidean.
    - **Regularization geometry:** "Explain how L1 produces sparsity but L2 doesn't." Draw the unit ball — L1 has corners on axes, L2 is round. Intersections with the constraint region hit corners for L1, giving zero weights.
    - **Multi-armed bandit for retrieval:** "You're building a retrieval system. How do you normalize embeddings and why?"

**Common question phrasings:**

- "Walk me through the difference between L1 and L2 regularization and when you'd use each."
- "Your embedding search returns poor results. How would you debug — the metric, the normalization, or the embeddings?"
- "Cosine similarity ranges from -1 to 1. Is 0.8 always good? What if all pairs score 0.8+?"

## Common Follow-Up Questions

- **Q: What's the relationship between L2 regularization and weight decay in neural networks?**
  A: They're identical. Weight decay subtracts a fraction of each weight per update, which is exactly gradient descent on an L2-regularized loss.

- **Q: For high-dimensional embeddings, should I use L2 distance or cosine?**
  A: Cosine, almost always. In high dimensions, all L2 distances converge toward the same value (concentration of measure). Cosine preserves relative ordering better because it normalizes out magnitude noise.

- **Q: How do you handle cases where magnitude does matter?**
  A: Use normalized embeddings for retrieval but keep a separate magnitude/confidence score for re-ranking. Or use inner product directly and calibrate thresholds.

- **Q: What's the connection between L2 norm and Gaussian noise?**
  A: L2 regularization is equivalent to a Gaussian prior on weights (MAP estimation). The squared penalty $\|\theta\|_2^2$ corresponds to the negative log of a Gaussian.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using Euclidean distance on unnormalized embeddings. Text embedding magnitudes vary with token count and confidence. Always normalize to unit length when using cosine, or the result is meaningless.
    - **Mistake:** Confusing cosine similarity (range [-1, 1]) with cosine distance (range [0, 2]). Most libraries return similarity; convert with `distance = 1 - similarity`.
    - **Mistake:** Applying L1 regularization without scaling features. L1 treats every feature the same, so features on different scales get unfairly penalized. Standardize first.
    - **Mistake:** Assuming cosine distance satisfies the triangle inequality. It doesn't — it's a semimetric. This breaks some tree-based indexing methods.
    - **Mistake:** Using L2 loss for outlier-heavy data. Squaring errors means one bad outlier dominates the gradient. Switch to L1 or Huber loss.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"norms-distances","label":"Norms &amp; Distances","url":"./"},"next":[{"id":"eigendecomposition","label":"Eigendecomposition","url":"./eigendecomposition.md"}],"prereqs":[{"id":"vectors-matrices","label":"Vectors &amp; Matrices","url":"./vectors-matrices.md","desc":"Vector spaces and linear operations"}],"related":[{"id":"regularization","label":"Regularization","url":"../../ml-fundamentals/regularization.md","desc":"L1/L2 in loss functions"},{"id":"knn","label":"K-Nearest Neighbors","url":"../../ml-fundamentals/supervised-learning/knn.md","desc":"Distance-based classification"},{"id":"svd","label":"Singular Value Decomposition","url":"./svd.md","desc":"Norms of matrix factors"}]}'></div>

## References

- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Chapter 1 (vector norms).
- Friedman, J., Hastie, T., & Tibshirani, R. (2001). *The Elements of Statistical Learning*. Chapter 3 (regularization paths).
- Rehurek, R. & Sojka, P. (2010). *Software Framework for Topic Modelling with Large Corpora*. (Cosine distance in embedding retrieval.)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is cosine distance preferred over Euclidean distance for text embedding search?", "options": ["Cosine distance is faster to compute", "Cosine distance ignores embedding magnitude, which in text embeddings often encodes frequency rather than semantics", "Cosine distance always satisfies the triangle inequality", "Cosine distance works with integer vectors"], "correct": 1, "explanation": "Text embedding magnitude correlates with token count and frequency, not semantics. Cosine distance normalizes this out, measuring directional similarity. Two documents on the same topic but different lengths have similar cosine but large Euclidean distance."}, {"question": "How does L1 regularization produce sparse feature weights while L2 does not?", "options": ["L1 penalty is squared, forcing weights to zero faster", "The L1 unit ball has corners on the coordinate axes, so intersections with the constraint region naturally hit zero-weight solutions", "L1 uses a different optimization algorithm that explicitly removes features", "L2 regularization multiplies weights by a constant, keeping them non-zero"], "correct": 1, "explanation": "The L1 penalty has a diamond-shaped constraint region with corners at the axes. When the loss contours touch this region, they tend to hit corners, setting some weights to exactly zero. The L2 constraint region is a circle with no corners, so weights shrink together but stay non-zero."}, {"question": "What is the range of cosine similarity and what does each endpoint mean?", "options": ["[0, 1]; 0 = opposite, 1 = same direction", "[-1, 1]; -1 = opposite, 0 = orthogonal, 1 = same direction", "[0, ∞); 0 = identical, larger = more different", "[-1, 0]; -1 = same, 0 = different"], "correct": 1, "explanation": "Cosine similarity ranges from -1 (vectors point in exactly opposite directions) through 0 (orthogonal/perpendicular) to 1 (exactly same direction). Cosine distance = 1 - similarity, ranging [0, 2]."}, {"question": "Which distance metric is equivalent to L2 distance after L2 normalization of vectors?", "options": ["Manhattan distance", "Cosine distance", "Hamming distance", "Chebyshev distance"], "correct": 1, "explanation": "For unit-length vectors (L2 norm = 1), cosine distance = 1 - dot_product = 1 - 0.5 * ||x - y||^2. Lower-bounding cosine distance is equivalent to lower-bounding Euclidean distance on the hypersphere. This is why normalized embeddings allow cosine search via simple dot product."}, {"question": "What happens to L2 distances between random points as dimensionality increases?", "options": ["They approach 0", "They converge to a constant value, making relative comparisons meaningless — known as concentration of measure", "They increase linearly with dimensionality", "They become normally distributed"], "correct": 1, "explanation": "In high dimensions, the distance between any two random points converges to a constant. This is the concentration of measure phenomenon — the ratio of nearest to farthest neighbor distance approaches 1. Cosine distance is more robust because it normalizes by magnitude, preserving relative ordering."}]'></div>

<div class="flashcard-deck" data-deck-id="norms-distances" data-cards='[
  {"front": "What is the relationship between norms and distances?", "back": "Every norm induces a distance: d(x, y) = ||x - y||_p. Conversely, not all distances come from norms (e.g., cosine distance is a semimetric that violates the triangle inequality)."},
  {"front": "Why does L1 induce sparsity in regularization but L2 does not?", "back": "L1 unit ball has corners at the axes. Loss contours intersect these corners, producing zero weights. L2 unit ball is a circle with no corners, so weights shrink together but stay non-zero."},
  {"front": "What is cosine similarity and when do you use it?", "back": "Cosine similarity = (x·y) / (||x|| ||y||). Range [-1, 1]. Ignores magnitude, measures directional alignment. Default for text embedding search."},
  {"front": "What is the concentration of measure phenomenon?", "back": "In high dimensions, distances between random points converge to a constant. Nearest/farthest neighbor ratio approaches 1. This is why cosine (magnitude-normalized) beats Euclidean in high-D."},
  {"front": "How does normalization affect embedding search?", "back": "L2-normalizing embeddings to unit length makes cosine similarity equivalent to dot product, enabling efficient ANN search. Without normalization, magnitude dominates distance."},
  {"front": "What does the Lp norm formula generalize?", "back": "||x||_p = (sum |x_i|^p)^(1/p). p=1 is Manhattan, p=2 is Euclidean, p=infinity is max(|x_i|)."},
  {"front": "Why is L2 loss sensitive to outliers?", "back": "L2 squares errors, so an outlier contributes quadratically more to the gradient than inliers. L1 uses absolute values, so all errors contribute linearly."}
]'></div>

