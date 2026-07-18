---
title: Anomaly Detection
tags:
  - ml-fundamentals
  - unsupervised-learning
  - anomaly-detection
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Anomaly Detection

## TL;DR

Anomaly detection identifies data points that deviate significantly from the majority. Common unsupervised approaches include **Isolation Forest** (anomalies are easy to isolate), **Local Outlier Factor** (anomalies have lower local density than their neighbors), and **statistical methods** (z-scores, Gaussian modeling). The key challenge is that anomalies are rare by definition, making evaluation difficult without labeled data.

## Intuition

Imagine a classroom where everyone is seated quietly. A student standing on a desk is clearly anomalous. But what about a student who's just slightly taller than average? The distinction between "unusual" and "truly anomalous" depends on context — and that's what anomaly detection algorithms formalize.

**Isolation Forest** works like a game of 20 Questions: to isolate a normal point in a dense region, you need many questions (splits). To isolate an anomaly that sits far from everyone else, just a few splits do the job. Anomalies have short path lengths in random trees.

**Local Outlier Factor (LOF)** is the "weird relative to your neighbors" detector. A house price of $500K is normal in San Francisco but anomalous in rural Kansas. LOF compares each point's local density to the densities of its $k$ nearest neighbors.

**Statistical methods** assume the "normal" data follows a known distribution (often Gaussian). Points in the low-probability tails are flagged. Simple but brittle when the assumption breaks.

## How It Works

### Isolation Forest

1. Build an ensemble of **isolation trees** (iTrees). For each tree:
   - Randomly select a feature.
   - Randomly select a split value uniformly between the feature's min and max.
   - Recursively partition until each point is isolated (or max depth is reached).
2. For each data point, compute the **average path length** across all trees.
3. Anomalies have shorter average path lengths (they're isolated quickly).
4. Normalize the path length into an anomaly score between 0 and 1.

The core insight: anomalies are "few and different," so random partitioning isolates them in fewer steps.

**Key hyperparameters:**
- `n_estimators`: number of trees (100–300 is typical).
- `max_samples`: subsample size per tree (often `min(256, n)` — small subsamples improve isolation).
- `contamination`: expected proportion of anomalies (used for thresholding).

### Local Outlier Factor (LOF)

For each point $p$:

1. Find the $k$ nearest neighbors of $p$.
2. Compute the **local reachability density** (LRD) of $p$ and its neighbors:

$$\text{lrd}_k(p) = \frac{1}{\frac{1}{|N_k(p)|} \sum_{o \in N_k(p)} \text{reach-dist}_k(p, o)}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **lrd_k(p)** is point **p**'s "local density" — the inverse of the average reach-distance to its **k** nearest neighbors **N_k(p)**. **reach-dist_k(p, o) = max(k-distance(o), d(p, o))** is the effective gap between **p** and neighbor **o**: it floors the distance at **o**'s own k-distance, which smooths out density fluctuations in very tight clusters. A high **lrd_k(p)** means **p** is packed in densely with close neighbors; a low **lrd_k(p)** means **p** is isolated with faraway neighbors — a red flag.

   where $\text{reach-dist}_k(p, o) = \max(\text{k-distance}(o), d(p, o))$.

3. Compute the LOF score:

$$\text{LOF}_k(p) = \frac{1}{|N_k(p)|} \sum_{o \in N_k(p)} \frac{\text{lrd}_k(o)}{\text{lrd}_k(p)}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **LOF_k(p)** divides each neighbor **o**'s density **lrd_k(o)** by **p**'s own density **lrd_k(p)**, then averages over all **k** neighbors. If the ratio is near 1, **p** lives in a region about as dense as its surroundings — it fits in. If the ratio is much greater than 1, **p** is in a sparse area while its neighbors are tightly packed — **p** is a loner that wandered away from the crowd, flagged as anomalous.

An LOF near 1 means the point's density matches its neighbors (normal). An LOF much greater than 1 means the point is in a sparser region than its neighbors (anomalous).

### Statistical Methods

- **Z-Score**: flag points where $|z_i| = \left| \frac{x_i - \mu}{\sigma} \right| > \tau$ (commonly $\tau = 3$).
- **Gaussian Mixture Model**: fit a GMM, compute the log-likelihood of each point, flag low-likelihood points.
- **Mahalanobis Distance**: accounts for correlations between features:

$$D_M(x) = \sqrt{(x - \mu)^T \Sigma^{-1} (x - \mu)}$$

<!-- eli5-skip: explained in prose above -->

  ???+ eli5 "🧸 Explain Like I'm 5"
      Euclidean distance treats all features equally, but **Σ⁻¹** (the inverse covariance matrix) rescales and rotates the space so correlated, high-variance features don't dominate. The result **D_M(x)** measures how far point **x** is from the mean **μ** in "standard-deviation units" corrected for correlations. A point 3σ away in one direction might be common if that direction has high variance; **Σ⁻¹** adjusts for that. Under Gaussian assumptions, **D_M²** follows a chi-squared distribution, giving a principled threshold for flagging anomalies.

```mermaid
graph TD
    A[Incoming Data] --> B{Labeled anomalies available?}
    B -->|Yes| C[Supervised Classification]
    B -->|No| D{Data distribution known?}
    D -->|Yes, Gaussian-like| E["Statistical: Z-Score / Mahalanobis"]
    D -->|No / Complex| F{High-dimensional?}
    F -->|No| G[Isolation Forest / LOF]
    F -->|Yes| H[Isolation Forest / Autoencoder]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Math & Code

=== "Math"

    ### Isolation Forest Anomaly Score

    The anomaly score normalizes the average path length so it falls between 0 and 1:

    $$s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **E[h(x)]** is the average number of random splits needed to isolate point **x** across all trees. **c(n)** is the expected path length for a random point in a dataset of size **n** — it's the normalization that makes the score comparable across datasets. The formula **2^{−E[h(x)]/c(n)}** maps this ratio to [0, 1]: when **E[h(x)]** is much smaller than **c(n)**, the exponent is a large negative number, so **s → 1** (anomaly). When **E[h(x)] ≈ c(n)**, **s ≈ 0.5** (normal). The key intuition: anomalies stick out, so random cuts isolate them immediately.

    - $h(x)$: path length of point $x$ in a single isolation tree (number of edges from root to leaf)
    - $E[h(x)]$: average path length across all trees
    - $c(n)$: average path length of unsuccessful search in a BST, used as normalization: $c(n) = 2H(n-1) - \frac{2(n-1)}{n}$, where $H(i) \approx \ln(i) + 0.5772$ (Euler's constant)
    - $s \to 1$: highly anomalous (very short path)
    - $s \approx 0.5$: normal (average path length)
    - $s \to 0$: not anomalous at all (very deep path)

    ### LOF (recap)

    The LOF score compares a point's density to its neighbors' densities:

    $$\text{LOF}_k(p) = \frac{\text{mean lrd of } k \text{ neighbors of } p}{\text{lrd of } p}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of **lrd(p)** as how crowded **p**'s neighborhood is. The numerator is the average crowdedness of **p**'s **k** neighbors. Dividing neighbors' average density by **p**'s own density gives **LOF_k(p)**: if **p** is in a sparse area while its neighbors are all packed tightly together, the ratio is large (anomaly). If **p** is as dense as its neighbors, the ratio is near 1 (normal). LOF effectively asks: "Is this point as dense as the company it keeps?"

    - $\text{LOF} \approx 1$: normal density
    - $\text{LOF} \gg 1$: lower density than neighbors → anomaly
    - $\text{LOF} < 1$: higher density than neighbors → very normal

    ### Mahalanobis Distance

    Mahalanobis distance accounts for feature correlations by using the inverse covariance matrix:

    $$D_M(x) = \sqrt{(x - \mu)^T \Sigma^{-1} (x - \mu)}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **D_M(x)** is Euclidean distance made smarter. Raw Euclidean distance counts every dimension equally, so a feature with high variance (e.g., salary in thousands) drowns out a low-variance feature (e.g., number of logins). **Σ⁻¹** undoes those scale and correlation differences, rotating and stretching the space so each direction contributes proportionally to how surprising it is. The result is a single distance number in "surprise units." Under Gaussian data, **D_M(x)² ~ χ²_d** (chi-squared with **d** degrees of freedom), giving a clean statistical threshold for flagging outliers.

    - $x$: data point (vector)
    - $\mu$: mean of the distribution
    - $\Sigma^{-1}$: inverse covariance matrix (accounts for feature correlations and scales)
    - Under multivariate normality, $D_M^2 \sim \chi^2_d$ — so you can set a threshold using the chi-squared distribution.

    ### Z-Score

    The z-score measures how many standard deviations a point lies from the mean.

    $$z_i = \frac{x_i - \mu}{\sigma}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **zᵢ** simply asks "how many standard deviations **σ** is this value **xᵢ** away from the average **μ**?" If **zᵢ = 0** the point is exactly average. If **zᵢ = 3**, the point sits three standard deviations above the mean — in a Gaussian, only 0.15% of points fall that high (flagged as anomalous). The threshold **|zᵢ| > 3** is the "three-sigma rule." The formula is a one-liner and works great for a single, roughly Gaussian feature — but fails for multi-feature data with correlated dimensions (use Mahalanobis instead).

    - $x_i$: individual value
    - $\mu$: mean of the feature
    - $\sigma$: standard deviation
    - Threshold: $|z_i| > 3$ flags the point as anomalous (covers 99.7% of a Gaussian).

=== "Code"

    ### Scikit-Learn

    ```python
    import numpy as np
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.datasets import make_blobs
    from sklearn.covariance import EllipticEnvelope
    from sklearn.metrics import classification_report

    # Generate data with injected anomalies
    np.random.seed(42)
    X_normal, _ = make_blobs(n_samples=300, centers=2, cluster_std=0.5, random_state=42)
    X_anomalies = np.random.uniform(low=-6, high=6, size=(20, 2))
    X = np.vstack([X_normal, X_anomalies])
    y_true = np.array([1] * 300 + [-1] * 20)  # 1=normal, -1=anomaly

    # --- Isolation Forest ---
    iso_forest = IsolationForest(n_estimators=200, contamination=0.06, random_state=42)
    y_pred_iso = iso_forest.fit_predict(X)
    print("Isolation Forest:")
    print(classification_report(y_true, y_pred_iso, target_names=["Anomaly", "Normal"]))

    # --- LOF ---
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.06)
    y_pred_lof = lof.fit_predict(X)
    scores_lof = lof.negative_outlier_factor_  # lower = more anomalous

    # --- Elliptic Envelope (Gaussian assumption) ---
    ee = EllipticEnvelope(contamination=0.06, random_state=42)
    y_pred_ee = ee.fit_predict(X)
    ```

    ### From Scratch (Isolation Forest)

    ```python
    import numpy as np

    class IsolationTree:
        def __init__(self, max_depth=10):
            self.max_depth = max_depth
            self.split_feature = None
            self.split_value = None
            self.left = None
            self.right = None
            self.size = 0

        def fit(self, X, depth=0):
            self.size = len(X)
            if depth >= self.max_depth or len(X) <= 1:
                return self
            n_features = X.shape[1]
            self.split_feature = np.random.randint(n_features)
            feat_min, feat_max = X[:, self.split_feature].min(), X[:, self.split_feature].max()
            if feat_min == feat_max:
                return self
            self.split_value = np.random.uniform(feat_min, feat_max)
            left_mask = X[:, self.split_feature] < self.split_value
            self.left = IsolationTree(self.max_depth).fit(X[left_mask], depth + 1)
            self.right = IsolationTree(self.max_depth).fit(X[~left_mask], depth + 1)
            return self

        def path_length(self, x, depth=0):
            if self.left is None and self.right is None:
                return depth + c_factor(self.size)
            if x[self.split_feature] < self.split_value:
                return self.left.path_length(x, depth + 1)
            else:
                return self.right.path_length(x, depth + 1)

    def c_factor(n):
        """Average path length of unsuccessful BST search."""
        if n <= 1:
            return 0
        return 2.0 * (np.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n

    class IsolationForestScratch:
        def __init__(self, n_estimators=100, max_samples=256, max_depth=10):
            self.n_estimators = n_estimators
            self.max_samples = max_samples
            self.max_depth = max_depth
            self.trees = []

        def fit(self, X):
            n = len(X)
            for _ in range(self.n_estimators):
                sample_idx = np.random.choice(n, size=min(self.max_samples, n), replace=False)
                tree = IsolationTree(self.max_depth).fit(X[sample_idx])
                self.trees.append(tree)
            return self

        def score_samples(self, X):
            avg_lengths = np.array([
                np.mean([tree.path_length(x) for tree in self.trees])
                for x in X
            ])
            return 2 ** (-avg_lengths / c_factor(self.max_samples))

        def predict(self, X, threshold=None):
            scores = self.score_samples(X)
            if threshold is None:
                threshold = np.percentile(scores, 94)  # ~6% contamination
            return np.where(scores >= threshold, -1, 1)

    iso = IsolationForestScratch(n_estimators=100, max_samples=256)
    iso.fit(X)
    y_pred = iso.predict(X)
    ```

    ### From Scratch (LOF)

    ```python
    import numpy as np

    def lof(X, k=20):
        """LOF from scratch."""
        from sklearn.neighbors import NearestNeighbors
        n = X.shape[0]

        # Step 1: k-distance and k-NN for each point
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
        distances, indices = nn.kneighbors(X)
        k_distances = distances[:, -1]  # k-th distance for each point
        neighbors = indices[:, 1:]       # exclude self

        # Step 2: reachability distance
        reach_dist = np.zeros((n, k))
        for i in range(n):
            for j_idx, j in enumerate(neighbors[i]):
                reach_dist[i, j_idx] = max(k_distances[j], distances[i, j_idx + 1])

        # Step 3: local reachability density
        lrd = np.zeros(n)
        for i in range(n):
            lrd[i] = k / reach_dist[i].sum()

        # Step 4: LOF score
        lof_scores = np.zeros(n)
        for i in range(n):
            lof_scores[i] = lrd[neighbors[i]].mean() / lrd[i]

        return lof_scores

    scores = lof(X, k=20)
    ```

## Interview Angle

**What interviewers ask:**
- "You're building a fraud detection system. The dataset has 0.1% fraud. How do you approach it?" → Anomaly detection (unsupervised) as a first pass, then active learning or semi-supervised refinement as labels accumulate. Emphasize that Isolation Forest scales well and handles high dimensions.
- "What's the difference between novelty detection and outlier detection?" → Outlier detection fits on data that *contains* anomalies (and flags them). Novelty detection fits on *clean* training data and flags anomalies at inference time. Scikit-learn makes this distinction explicit (`novelty=True` in LOF).
- "Your anomaly detector flags too many false positives. What do you do?" → Tune the threshold/contamination parameter, ensemble multiple methods, engineer better features, or use domain knowledge to define what "anomalous" means.

**What they look for:**
- You understand the evaluation challenge: without labels, you can't compute precision/recall. You rely on domain expert review, precision@k, or labeled holdout sets.
- You know that high-dimensional anomaly detection is hard — distances concentrate, and methods like Isolation Forest handle it better than distance-based methods.
- You can discuss the tradeoff between sensitivity (catching all anomalies) and specificity (not flagging normal points as anomalous).

## Common Follow-Up Questions

1. **"Why does Isolation Forest use `max_samples=256` by default?"**
   Subsampling serves two purposes: it introduces diversity across trees (like bagging), and it limits the depth needed to isolate points. Empirical results show that 256 samples are sufficient to get stable anomaly scores, even for large datasets. Larger subsamples don't improve performance significantly.

2. **"How do you evaluate anomaly detection without labels?"**
   - Manual inspection of top-ranked anomalies by domain experts.
   - Precision@k: if you flag the top $k$ most anomalous points, what fraction are truly anomalous?
   - Use synthetic anomalies: inject known outliers and check if the detector finds them.
   - Track downstream metrics (e.g., fraud loss prevented) as a proxy.

3. **"Can you use autoencoders for anomaly detection?"**
   Yes. Train an autoencoder on normal data. At inference, compute reconstruction error — anomalies will have higher error because the model hasn't learned to represent them. This is a deep learning approach that scales to high-dimensional data like images or sequences.

4. **"What's the difference between Isolation Forest and Random Forest?"**
   Both use random trees, but with fundamentally different goals. Random Forest builds trees that *classify* each point correctly (deep trees, information gain splits). Isolation Forest builds trees that *isolate* each point as quickly as possible (random splits, shallow trees). Anomalies have shorter paths in iTrees; normal points have shorter error in RFs.

5. **"How does LOF handle clusters of different densities?"**
   That's its strength. LOF compares each point's density to its *local* neighbors, not to a global baseline. A point in a sparse region that's normal relative to its sparse neighbors will have LOF near 1, even if a dense cluster exists elsewhere.

## Common Mistakes & Misconceptions

- **Treating anomaly detection as a classification problem with imbalanced classes.** Anomaly detection is fundamentally unsupervised — you don't have anomaly labels. Framing it as oversampling/undersampling a minority class assumes you have labels, which you usually don't.
- **Using accuracy as a metric.** If 99.9% of data is normal, a model that predicts "normal" for everything gets 99.9% accuracy. Use precision@k, recall@k, or AUPRC instead.
- **Not accounting for feature scale.** Distance-based methods (LOF, Mahalanobis) are sensitive to feature scaling. Always standardize.
- **Setting contamination too high.** If you set contamination=0.2 but only 1% of data is anomalous, you'll flood results with false positives. Start with a conservative estimate and adjust.
- **Assuming anomalies are always extreme values.** Some anomalies are subtle — a combination of individually normal values can be anomalous (e.g., a purchase that's normal in amount, time, and location, but unusual for *that specific* customer).
- **Ignoring temporal context.** A sudden spike in server CPU usage is anomalous at 3 AM but expected at 3 PM. Time-series anomaly detection requires accounting for seasonality and trends.

## Connections

- **[Clustering](./clustering.md)** — DBSCAN explicitly labels noise points; cluster-based anomaly detection flags points that don't belong to any cluster.
- **[Dimensionality Reduction](./dimensionality-reduction.md)** — Reducing dimensions before anomaly detection can help combat the curse of dimensionality, but may also remove subtle anomalous signals.
- **[Classification Metrics](../evaluation-metrics/classification-metrics.md)** — When you do have labels, evaluate anomaly detection using precision, recall, F1, and AUPRC (not accuracy).
- **[Feature Engineering](../feature-engineering/feature-transformation.md)** — Good features are often more important than the algorithm. Domain-specific ratios, rolling statistics, and interaction features can make anomalies more separable.

## Where to go next

- Continue your journey with [Clustering Techniques](./clustering.md)
- Explore [Dimensionality Reduction](./dimensionality-reduction.md)
- See [Fraud Detection & Risk Scoring](../../ml-system-design/trust-and-safety/fraud-detection-deep-dive.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In Isolation Forest, why do anomalies have shorter average path lengths than normal points?", "options": ["Anomalies are always outliers in every feature dimension", "Anomalies are few and different, so random partitioning isolates them in fewer splits", "Anomalies are placed in separate trees from normal points", "The algorithm explicitly shortens paths for anomalous-looking data"], "correct": 1, "explanation": "Isolation Forest exploits the fact that anomalies are rare and sit far from dense regions. Random splits separate them from the bulk of data quickly, resulting in shorter path lengths. Normal points in dense regions require many splits to isolate."}, {"question": "What does an LOF score much greater than 1 indicate about a data point?", "options": ["The point has higher density than its neighbors", "The point is in a sparser region than its k nearest neighbors, suggesting it is anomalous", "The point belongs to a well-formed cluster", "The point is a duplicate of its nearest neighbor"], "correct": 1, "explanation": "LOF compares a point local reachability density to that of its neighbors. A score much greater than 1 means the point resides in a significantly sparser region than its neighbors, which is the hallmark of an anomaly."}, {"question": "Why is accuracy a poor metric for evaluating anomaly detection?", "options": ["Accuracy requires labeled data which is never available", "If 99.9% of data is normal, a trivial model predicting all normal achieves 99.9% accuracy", "Accuracy only works for supervised problems", "Anomaly scores are continuous and cannot be thresholded"], "correct": 1, "explanation": "With extreme class imbalance, a model that always predicts normal achieves very high accuracy while detecting zero anomalies. Metrics like precision@k, recall@k, or AUPRC are far more informative."}, {"question": "What is the key difference between novelty detection and outlier detection in scikit-learn?", "options": ["Novelty detection uses supervised labels while outlier detection does not", "Outlier detection fits on data containing anomalies; novelty detection fits on clean training data and flags anomalies at inference", "Novelty detection only works with LOF while outlier detection uses Isolation Forest", "There is no practical difference between the two"], "correct": 1, "explanation": "Outlier detection assumes the training data itself may contain anomalies and flags them. Novelty detection assumes clean training data and detects new anomalous patterns at inference time. Scikit-learn makes this explicit via the novelty parameter in LOF."}, {"question": "Why does Isolation Forest default to max_samples=256?", "options": ["256 is the maximum sample size that fits in GPU memory", "Larger subsamples dramatically increase training time with no accuracy gain", "Small subsamples improve isolation of anomalies and introduce diversity across trees, and empirical results show 256 is sufficient for stable scores", "256 samples guarantee every anomaly will be isolated in a single split"], "correct": 2, "explanation": "Subsampling with 256 points introduces diversity across trees (like bagging) and limits the depth needed to isolate points. Empirical results show stable anomaly scores at this size, and increasing it provides negligible improvement."}]'></div>

<div class="flashcard-deck" data-deck-id="anomaly-detection" data-cards='[
  {"front": "Why do anomalies have shorter average path lengths in Isolation Forest?", "back": "Anomalies are few and different from normal points. Random partitioning isolates them in fewer splits because they sit far from dense regions of data."},
  {"front": "What does an LOF score much greater than 1 indicate about a data point?", "back": "The point is in a sparser region than its k nearest neighbors, suggesting it is anomalous compared to its local neighborhood."},
  {"front": "Why is accuracy a poor metric for evaluating anomaly detection?", "back": "If 99.9% of data is normal, a model that always predicts normal achieves 99.9% accuracy while detecting zero anomalies. Use precision@k, recall@k, or AUPRC instead."},
  {"front": "What is the difference between novelty detection and outlier detection?", "back": "Outlier detection fits on data that contains anomalies and flags them. Novelty detection fits on clean training data and flags anomalies at inference time."},
  {"front": "How does Mahalanobis distance improve over Euclidean distance for anomaly detection?", "back": "It accounts for feature correlations by using the inverse covariance matrix, so high-variance features do not dominate the distance calculation."},
  {"front": "How do you evaluate anomaly detection when you have no labels?", "back": "Manual inspection of top-ranked anomalies by domain experts, precision at k, injecting synthetic known outliers, or tracking downstream metrics as a proxy."},
  {"front": "What is the key hyperparameter in Isolation Forest and what does it control?", "back": "contamination sets the expected proportion of anomalies and is used for thresholding. n_estimators controls the number of trees, typically 100 to 300."}
]'></div>

