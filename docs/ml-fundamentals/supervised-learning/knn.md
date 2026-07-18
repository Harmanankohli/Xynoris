---
title: "K-Nearest Neighbors"
tags:
  - supervised-learning
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# K-Nearest Neighbors

## TL;DR

KNN (K-Nearest Neighbors) is the simplest possible classifier: to predict the category of a new example, just look at the K training examples that are most similar (closest in distance) and take a majority vote. That is the entire algorithm — no training phase, no learned parameters. The entire dataset IS the model. The key choices: what value of K to use (small K = noisy, large K = smooth but may miss local patterns) and what "distance" means (straight-line distance, city-block distance, or cosine angle). KNN struggles when each example has many features (30+), because in high dimensions everything becomes roughly equidistant from everything else.

## Intuition

You're new in town and want to know which neighborhood has the best pizza. You ask your $k=3$ nearest neighbors. If 2 say "East Side" and 1 says "West Side", you head east. The choice of $k$ is how many neighbors to ask — too few ($k=1$) and you're swayed by one eccentric pizza snob; too many ($k=100$) and you're averaging opinions from across the whole city, losing local flavor.

KNN is lazy learning — there's no training phase. The model is literally the dataset. Prediction time is when the work happens: compute distances to every training point, sort, pick top $k$.

```mermaid
graph TD
    subgraph "Training (Nothing Happens)"
        A["Store all labeled examples<br/>(X_train, y_train)"]
    end
    subgraph "Prediction"
        B["New point x_new"]
        C["Compute distances to all<br/>training examples"]
        D["Find k nearest neighbors"]
        E["Classification: majority vote<br/>Regression: mean of targets"]
    end
    A --> B
    B --> C
    C --> D
    D --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### The Algorithm

KNN requires three things: $k$ (number of neighbors), a distance metric, and a decision rule.

**For classification:**

$$\hat{y}(\mathbf{x}) = \text{mode}\{y_i : \mathbf{x}_i \in \mathcal{N}_k(\mathbf{x})\}$$


where $\mathcal{N}_k(\mathbf{x})$ is the set of $k$ nearest neighbors of $\mathbf{x}$.

**For regression:**

$$\hat{y}(\mathbf{x}) = \frac{1}{k} \sum_{\mathbf{x}_i \in \mathcal{N}_k(\mathbf{x})} y_i$$


| Symbol | Meaning |
|---|---|
| $k$ | number of neighbors |
| $\mathcal{N}_k(\mathbf{x})$ | set of $k$ nearest points to $\mathbf{x}$ |
| $d(\mathbf{x}_i, \mathbf{x}_j)$ | distance function |
| $\hat{y}$ | predicted label/value |

**Mini-example:** Points at $(1, 1)$ (class A), $(1.1, 0.9)$ (class A), $(5, 5)$ (class B). New point $(1.2, 1.0)$. Distance to $(1,1)$ = 0.28, to $(1.1, 0.9)$ = 0.14, to $(5, 5)$ = 5.7. With $k=2$, neighbors are the 2 class A points → predict A.

???+ eli5 "🧸 Explain Like I'm 5"
    Think of KNN like finding your friends in a crowded playground. You stand in the middle and look around. The nearest kids to you — what games are they playing? If the closest 3 kids are playing tag, you join tag. If 2 are playing tag and 1 is playing hide-and-seek, you go with the majority. How many kids you check before deciding is **k**. Check just one kid (k=1) and maybe she's weird. Check too many (k=50) and you're picking up kids from across the whole playground who play different games. Use a happy medium like k=5.

### Choosing k

$k$ is the critical hyperparameter:

- **Small $k$ (e.g., 1):** Low bias, high variance. The decision boundary is complex and overfits noise. A single outlier can flip the prediction.
- **Large $k$ (e.g., 50):** High bias, low variance. The boundary is smooth and may underfit. Local patterns are averaged out.

Rule of thumb: start with $k = \sqrt{n}$ and tune via cross-validation. The optimal $k$ usually falls between 3 and 15 for most datasets.

### Distance Metrics

| Metric | Formula | Best For |
|---|---|---|
| Euclidean | $\sqrt{\sum (x_i - y_i)^2}$ | Continuous features |
| Manhattan | $\sum \|x_i - y_i\|$ | High-dimensional sparse |
| Minkowski | $(\sum \|x_i - y_i\|^p)^{1/p}$ | Generalization (Euclidean $p=2$, Manhattan $p=1$) |
| Hamming | $\sum [x_i \neq y_i]$ | Binary/categorical features |
| Cosine | $1 - \frac{x \cdot y}{\|x\|\|y\|}$ | Embeddings |

All features should be standardized to zero mean and unit variance — otherwise features with large scales dominate the distance computation.

### Weighted Voting

Instead of majority vote, give closer neighbors more influence:

$$\hat{y}(\mathbf{x}) = \text{mode}\{w_i \cdot y_i : \mathbf{x}_i \in \mathcal{N}_k(\mathbf{x})\}, \quad w_i = \frac{1}{d(\mathbf{x}, \mathbf{x}_i)^2}$$

???+ eli5 "🧸 Explain Like I'm 5"
    In regular KNN every neighbor gets one equal vote regardless of distance. Weighted KNN gives
    closer neighbors a louder voice: weight w_i = 1/d² means a neighbor twice as far away only
    gets ¼ the vote. So if two close friends say "class A" and three distant strangers say "class B,"
    the friends still win. Squaring the distance amplifies the importance of proximity — the very
    nearest neighbor dominates unless others are almost equally close.

or with inverse distance weighting. This smooths the decision boundary and often improves accuracy for small $k$.

### Curse of Dimensionality

As dimensionality $d$ increases, the volume of space grows exponentially. Points become sparse — the distance to the nearest neighbor approaches the distance to the farthest neighbor. KNN effectively has no "nearest" neighbors in high dimensions.

**Quantitatively:** For $d=10$, the ratio of farthest to nearest neighbor distances approaches ~1.3 even for 1000 points. For $d=100$, this ratio can be > 1.0 but with nearly meaningless nearest neighbors — the "nearest" points are almost as far as random points.

Solutions: dimensionality reduction (PCA, t-SNE), feature selection, or use metric learning to find a low-dimensional embedding.

### Computational Complexity

- **Training:** $O(1)$ — just store the data.
- **Prediction:** $O(nd + n \log n)$ for naively finding $k$ neighbors (compute $n$ distances, then sort). With KD-trees or ball trees: $O(\log n)$ for low $d$, but exponential in $d$.
- **Memory:** $O(nd)$ — must store all training data.

For large datasets, use approximate nearest neighbor (ANN) methods: HNSW, FAISS, or Annoy.

## Key Equations

1. **Euclidean Distance** — standard straight-line distance:

$$d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{i=1}^d (x_i - y_i)^2}$$

2. **Minkowski Distance** — general $L_p$ distance:

$$d(\mathbf{x}, \mathbf{y}) = \left(\sum_{i=1}^d |x_i - y_i|^p\right)^{1/p}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Euclidean distance is the straight ruler you'd use in the real world: square the gap in each
    dimension, add them up, take the square root. Minkowski distance is a whole family: set p=2
    and you get Euclidean; set p=1 and you get Manhattan distance (sum of absolute gaps, like
    blocks in a city grid). Larger p puts more weight on whichever single dimension differs most.
    All distances need features on the same scale first — otherwise a feature measured in thousands
    drowns out one measured in ones.

3. **Weighted KNN Prediction** — closer neighbors contribute more:

$$\hat{y}(\mathbf{x}) = \frac{\sum_{i \in \mathcal{N}_k(\mathbf{x})} w_i \cdot y_i}{\sum_{i \in \mathcal{N}_k(\mathbf{x})} w_i}, \quad w_i = \frac{1}{d(\mathbf{x}, \mathbf{x}_i)^2 + \epsilon}$$

???+ eli5 "🧸 Explain Like I'm 5"
    This is a weighted average of neighbor labels y_i: neighbors closer to the query point x get
    higher weight w_i (inverse of squared distance). The +ε in the denominator stops division by
    zero when the query point perfectly matches a training point. For regression you sum up
    (weight × value) and divide by total weight — like computing a mean where nearby points count
    more than distant ones.

4. **Bias-Variance Decomposition of KNN** — expected error for $k$-NN:

$$\text{Err}(\mathbf{x}) = \sigma^2 + \left(f(\mathbf{x}) - \frac{1}{k}\sum_{i \in \mathcal{N}_k} f(\mathbf{x}_i)\right)^2 + \frac{\sigma^2}{k}$$

???+ eli5 "🧸 Explain Like I'm 5"
    KNN's error has three pieces: irreducible noise σ² (the world is messy, can't avoid it);
    bias² (how far the average of k neighbors is from the true answer — big k means averaging
    over a wider area, smoothing out local detail); and variance σ²/k (noise in the labels of
    the k neighbors, which shrinks as you average more). Large k: low variance, high bias. Small
    k: low bias, high variance. The sweet spot balances them.

   Bias increases with $k$ (smoother estimate), variance decreases with $k$ (more averaging).

## Code Implementation

```python
import numpy as np
from collections import Counter
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

# --- Scikit-Learn KNN ---
X, y = make_classification(n_samples=500, n_features=10, n_informative=5,
                            n_classes=3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize — critical for KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Find optimal k via cross-validation
k_values = range(1, 31)
cv_scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring='accuracy')
    cv_scores.append(scores.mean())

best_k = k_values[np.argmax(cv_scores)]
print(f"Best k from CV: {best_k} (accuracy: {max(cv_scores):.4f})")

# Train with best k
knn = KNeighborsClassifier(n_neighbors=best_k, weights='distance')
knn.fit(X_train_scaled, y_train)
print(f"Test accuracy: {knn.score(X_test_scaled, y_test):.4f}")

# --- KNN Regression ---
np.random.seed(42)
X_reg = np.sort(5 * np.random.rand(200, 1), axis=0)
y_reg = np.sin(X_reg).ravel() + 0.1 * np.random.randn(200)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2)

knn_reg = KNeighborsRegressor(n_neighbors=5, weights='distance')
knn_reg.fit(X_train_r, y_train_r)
print(f"Regression R²: {knn_reg.score(X_test_r, y_test_r):.4f}")

# --- From Scratch ---
class KNNFromScratch:
    def __init__(self, k=5, metric='euclidean', weights='uniform'):
        self.k = k
        self.metric = metric
        self.weights = weights

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        return self

    def _distance(self, x1, x2):
        if self.metric == 'euclidean':
            return np.sqrt(np.sum((x1 - x2)**2))
        elif self.metric == 'manhattan':
            return np.sum(np.abs(x1 - x2))
        elif self.metric == 'cosine':
            dot = np.dot(x1, x2)
            norm = np.linalg.norm(x1) * np.linalg.norm(x2)
            return 1 - dot / norm if norm > 0 else 0

    def predict(self, X):
        X = np.array(X)
        predictions = []
        for x in X:
            # Compute distances to all training points
            distances = np.array([self._distance(x, x_train)
                                  for x_train in self.X_train])
            # Get k nearest indices
            nearest_indices = np.argsort(distances)[:self.k]
            nearest_labels = self.y_train[nearest_indices]
            nearest_distances = distances[nearest_indices]

            if self.weights == 'uniform':
                # Majority vote
                label_counts = Counter(nearest_labels)
                predictions.append(label_counts.most_common(1)[0][0])
            elif self.weights == 'distance':
                # Weighted vote by inverse distance
                with np.errstate(divide='ignore'):
                    weights = 1.0 / (nearest_distances + 1e-10)
                label_weights = {}
                for label, w in zip(nearest_labels, weights):
                    label_weights[label] = label_weights.get(label, 0) + w
                predictions.append(max(label_weights, key=label_weights.get))

        return np.array(predictions)

# Test from-scratch implementation
knn_scratch = KNNFromScratch(k=best_k, metric='euclidean', weights='uniform')
knn_scratch.fit(X_train_scaled, y_train)
preds_scratch = knn_scratch.predict(X_test_scaled)
print(f"From scratch accuracy: {np.mean(preds_scratch == y_test):.4f}")

# --- Decision Boundary Visualization ---
def knn_decision_boundary(knn_model, X, y, resolution=100):
    """Return mesh grid of predictions for boundary visualization."""
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                          np.linspace(y_min, y_max, resolution))
    Z = knn_model.predict(np.c_[xx.ravel(), yy.ravel()])
    return xx, yy, Z.reshape(xx.shape)

# --- Effect of k on Decision Boundary ---
X_2d, y_2d = make_classification(n_samples=200, n_features=2, n_informative=2,
                                   n_redundant=0, n_clusters_per_class=1, random_state=42)
X_2d = StandardScaler().fit_transform(X_2d)

for k in [1, 5, 50]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_2d, y_2d)
    acc = knn.score(X_2d, y_2d)
    print(f"k={k}: train accuracy = {acc:.3f}")
    # k=1 always gets 100% train accuracy (each point is its own nearest neighbor)

# --- Weighted KNN performance vs k ---
for k in [1, 3, 5, 10, 20, 50]:
    knn_uniform = KNeighborsClassifier(n_neighbors=k, weights='uniform')
    knn_distance = KNeighborsClassifier(n_neighbors=k, weights='distance')
    uniform_acc = np.mean(cross_val_score(knn_uniform, X_train_scaled, y_train, cv=5))
    distance_acc = np.mean(cross_val_score(knn_distance, X_train_scaled, y_train, cv=5))
    print(f"k={k}: uniform={uniform_acc:.3f}, distance-weighted={distance_acc:.3f}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Trade-off fluency:** "Compare KNN with logistic regression." KNN is non-parametric (no assumptions about data distribution). It excels with non-linear boundaries and enough data. Logistic regression is parametric, interpretable, and doesn't store the data. For production: KNN memory is $O(nd)$; logistic regression is just $O(d)$ weights.
    - **Curse of dimensionality:** "Your KNN model works great on 5 features but fails on 100 features. Why?" In high dimensions, all points are far apart — the nearest neighbor is almost as far as the farthest. The ratio of nearest to farthest distance approaches 1. KNN effectively has no discriminative power.
    - **Practical KNN:** "How would you deploy KNN for 10M points?" Use ANN (FAISS, HNSW) instead of exact search. Or use KD-trees for low-D. Or reduce dimensionality first with PCA.

**Common question phrasings:**

- "Why is KNN called a 'lazy' learner? What are the implications?"
- "How do you choose the value of k and the distance metric?"
- "Your KNN model takes 10 seconds per prediction. How do you make it faster?"

## Common Follow-Up Questions

- **Q: How does KNN handle categorical features?**
  A: Convert categorical features to one-hot encoding and use Hamming distance (proportion of features that differ). Or use Gower distance for mixed types. Avoid one-hot with too many categories (sparsity pushes neighbors further apart).

- **Q: What is the effect of feature scaling on KNN?**
  A: Without scaling, features with large ranges (e.g., salary in $100K) dominate features with small ranges (e.g., age in years). Always standardize to zero mean, unit variance. Alternatively, use Mahalanobis distance which accounts for feature correlations.

- **Q: How does KNN compare to decision trees?**
  A: KNN is memory-based; decision trees are model-based. KNN needs all data at prediction time; trees only need the split rules. KNN works well for low-D with enough data; trees handle high-D better. KNN boundaries are smooth; trees produce axis-aligned partitions.

- **Q: Can KNN handle missing values?**
  A: No, directly. Impute missing values first (mean, median, KNN imputation), then apply KNN. Distance metrics don't naturally handle missing entries.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using KNN without feature scaling. This is the most common KNN mistake — a feature with range [0, 1000] will completely overshadow a feature with range [0, 1].
    - **Mistake:** Setting $k$ to an even number for binary classification with balanced data. Ties can occur. Use odd $k$ for binary problems, or use distance weighting to break ties.
    - **Mistake:** Using KNN for high-dimensional data without dimensionality reduction. The curse of dimensionality renders distances meaningless. First reduce to ~10-20 dimensions via PCA or autoencoders.
    - **Mistake:** Using KNN when training data is large ($n > 100K$) without ANN methods. Exact KNN is $O(nd)$ per prediction — this becomes milliseconds on small data but minutes on massive data.
    - **Mistake:** Treating KNN as a "no hyperparameter" model. $k$, distance metric, and weighting scheme all need tuning. The choice of $k$ alone can swing accuracy by 10-20%.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"knn","label":"K-Nearest Neighbors","url":"./"},"next":[{"id":"decision-trees-random-forests","label":"Decision Trees &amp; Random Forests","url":"./decision-trees-random-forests.md"}],"prereqs":[{"id":"norms-distances","label":"Norms &amp; Distances","url":"../../math-foundations/linear-algebra/norms-and-distances.md","desc":"Distance metrics"},{"id":"bias-variance-tradeoff","label":"Bias-Variance Tradeoff","url":"../../ml-fundamentals/bias-variance-tradeoff.md","desc":"Bias-variance for k-NN"}],"related":[{"id":"dimensionality-reduction","label":"Dimensionality Reduction","url":"../../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md","desc":"PCA for KNN preprocessing"},{"id":"cross-validation","label":"Cross-Validation","url":"../../ml-fundamentals/cross-validation.md","desc":"Tuning k via CV"},{"id":"vector-search","label":"Vector Search","url":"../../coding/genai-from-scratch/vector-search.md","desc":"ANN methods for KNN at scale"}]}'></div>

## References

- Cover, T. & Hart, P. (1967). *Nearest Neighbor Pattern Classification.* (Original KNN paper.)
- Friedman, J., Hastie, T., & Tibshirani, R. (2001). *The Elements of Statistical Learning.* Chapter 13.
- Beyer, K. et al. (1999). *When Is "Nearest Neighbor" Meaningful?* (Curse of dimensionality analysis.)
- Muja, M. & Lowe, D. G. (2009). *Fast Approximate Nearest Neighbors with Automatic Algorithm Configuration.* (FLANN.)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is KNN called a lazy learner?", "options": ["It is slow at prediction time", "It does no training — the model is the entire training dataset, stored for use at prediction time", "It requires no hyperparameters", "It approximates the training data"], "correct": 1, "explanation": "KNN defers all computation to prediction time. Training is O(1) — just store the data. Prediction is O(nd) — compute distances to all training points, sort, pick k nearest. This is lazy in the sense that no model is built during training."}, {"question": "What happens to KNN performance as the number of features (d) increases?", "options": ["Performance improves because more features give more information", "Performance degrades due to the curse of dimensionality — distances converge and nearest neighbors become meaningless", "Performance stays the same if k is adjusted", "KNN only works for d < 3"], "correct": 1, "explanation": "In high dimensions, the volume of space grows exponentially, making points sparse. The ratio of farthest to nearest neighbor distance approaches 1 — all points appear equally far. KNN loses discriminative power. Standard practice: reduce dimension to ~10-20 before applying KNN."}, {"question": "What is the effect of a small k (e.g., k=1) vs. large k (e.g., k=100) on bias and variance?", "options": ["Small k: high bias, low variance. Large k: low bias, high variance", "Small k: low bias, high variance. Large k: high bias, low variance", "Both give low bias but high variance", "k does not affect bias or variance"], "correct": 1, "explanation": "Small k (e.g., 1): the decision boundary follows every training point. Low bias (fits training data well) but high variance (sensitive to noise and outliers). Large k (e.g., 50): smoother boundary averages over many points. High bias (may miss local patterns) but low variance."}, {"question": "Why is feature scaling essential for KNN?", "options": ["KNN uses gradient descent which requires scaling", "Distance computation sums across features; features with larger scales dominate the distance, making other features irrelevant", "Feature scaling reduces memory usage", "Feature scaling makes the algorithm faster"], "correct": 1, "explanation": "KNN computes distances as sums across features. If one feature has range [0, 100000] (e.g., salary) and another has range [0, 1] (e.g., age), the salary feature will dominate 100000:1. Standardizing to zero mean, unit variance gives all features equal influence."}, {"question": "What is the computational complexity of exact KNN prediction for n training points with d features?", "options": ["O(1)", "O(log n)", "O(nd + k log k) — compute n distances (each O(d)), then find k smallest", "O(n^2 d)"], "correct": 2, "explanation": "Prediction: compute distances to all n training points (each distance is O(d)), giving O(nd). Then find the k smallest via partial sort or selection, which is O(n + k log k) using a heap. Total: ~O(nd). For large n, use approximate nearest neighbor (ANN) methods like KD-trees or HNSW to reduce to O(log n)."}]'></div>

<div class="flashcard-deck" data-deck-id="knn" data-cards='[
  {"front": "Why is KNN called a lazy learner?", "back": "Training does nothing — just stores the data. All computation happens at prediction time: find k nearest neighbors, then vote."},
  {"front": "What is the curse of dimensionality in KNN?", "back": "In high dimensions, distances between any two points converge — nearest and farthest neighbors are nearly equidistant. KNN loses all discriminative power."},
  {"front": "How does k affect bias and variance?", "back": "Small k = low bias, high variance (complex boundary). Large k = high bias, low variance (smooth boundary). Tune via cross-validation."},
  {"front": "Why must you scale features for KNN?", "back": "Features with larger ranges dominate the distance computation. Standardize all features to zero mean, unit variance before applying KNN."},
  {"front": "What is the time complexity of KNN prediction?", "back": "O(nd) for n training points with d features. Use KD-trees (low dim) or ANN methods (FAISS, HNSW) for large datasets."},
  {"front": "How does weighted KNN differ from standard KNN?", "back": "Weighted KNN gives closer neighbors more influence, typically via 1/distance^2 weighting. Reduces sensitivity to k and smooths the boundary."},
  {"front": "When would you NOT use KNN?", "back": "High dimensions (d > 20 without reduction), large datasets (n > 100K without ANN), when model interpretability is needed, or when prediction latency is critical."}
]'></div>

