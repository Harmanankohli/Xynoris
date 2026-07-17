---
title: "KNN from Scratch"
tags:
  - coding
  - implement-from-scratch
  - knn
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# KNN from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Bias-Variance Tradeoff](../../ml-fundamentals/bias-variance-tradeoff.md)

## TL;DR

K-Nearest Neighbors classifies (or regresses) by majority vote (or average) of the k closest training points. The interview challenge is implementing vectorized distance computation without Python loops — and knowing why KNN doesn't scale.

???+ eli5 "🧸 Explain Like I'm 5"
    KNN is like asking your closest neighbors what they think before you decide. If you move to a new neighborhood and want to know what to cook for dinner, you knock on the 5 nearest doors. If 4 out of 5 say "pizza Friday," you make pizza. The model has no training step — it just memorizes every example and at prediction time measures how close the new point is to everything it saw before.

## What KNN Must Do

```text
1. Store the training data (lazy learner — no training phase)
2. For each test point:
   a. Compute distances to all training points
   b. Find the k nearest neighbors
   c. Return majority vote (classification) or mean (regression)
```

=== "Full Implementation"

    ```python
    import numpy as np
    from collections import Counter
    
    
    class KNNClassifier:
        """
        K-Nearest Neighbors classifier with vectorized distance computation.
    
        Supports Euclidean (L2), Manhattan (L1), and Cosine distances.
    
        Parameters
        ----------
        k : int
            Number of neighbors to consider.
        metric : str
            Distance metric: 'euclidean', 'manhattan', or 'cosine'.
        """
    
        def __init__(self, k: int = 5, metric: str = "euclidean"):
            self.k = k
            self.metric = metric
            self.X_train = None
            self.y_train = None
    
        def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
            """
            Store training data. KNN has no training phase — this is O(1).
    
            Parameters
            ----------
            X : np.ndarray of shape (n_samples, n_features)
            y : np.ndarray of shape (n_samples,) — integer labels
            """
            self.X_train = np.asarray(X, dtype=np.float64)
            self.y_train = np.asarray(y)
            return self
    
        def _compute_distances(self, X: np.ndarray) -> np.ndarray:
            """
            Compute pairwise distances between X and X_train.
    
            CRITICAL: This is vectorized — no Python loops. The interview point.
    
            Parameters
            ----------
            X : np.ndarray of shape (n_test, n_features)
    
            Returns
            -------
            distances : np.ndarray of shape (n_test, n_train)
            """
            if self.metric == "euclidean":
                # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 * a·b
                # Expand to (n_test, 1) + (1, n_train) - 2 * (n_test, n_train)
                X_sq = (X ** 2).sum(axis=1, keepdims=True)       # (n_test, 1)
                train_sq = (self.X_train ** 2).sum(axis=1)        # (n_train,)
                cross = X @ self.X_train.T                        # (n_test, n_train)
                dist_sq = X_sq + train_sq - 2 * cross
    
                # Clamp to avoid sqrt of negative from floating-point errors
                np.maximum(dist_sq, 0, out=dist_sq)
                return np.sqrt(dist_sq)
    
            elif self.metric == "manhattan":
                # |a - b| via broadcasting: (n_test, 1, d) - (1, n_train, d)
                # This creates an (n_test, n_train, d) tensor — fine for moderate sizes
                diff = X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]
                return np.abs(diff).sum(axis=2)
    
            elif self.metric == "cosine":
                # cosine_distance = 1 - cos(a, b) = 1 - (a·b) / (||a|| ||b||)
                X_norm = np.linalg.norm(X, axis=1, keepdims=True)
                train_norm = np.linalg.norm(self.X_train, axis=1)
                # Avoid division by zero
                X_norm = np.maximum(X_norm, 1e-10)
                train_norm = np.maximum(train_norm, 1e-10)
                cos_sim = (X @ self.X_train.T) / (X_norm * train_norm)
                return 1 - cos_sim
    
            else:
                raise ValueError(f"Unknown metric: {self.metric}")
    
        def predict(self, X: np.ndarray) -> np.ndarray:
            """
            Predict class labels for X.
    
            Parameters
            ----------
            X : np.ndarray of shape (n_test, n_features)
    
            Returns
            -------
            predictions : np.ndarray of shape (n_test,)
            """
            X = np.asarray(X, dtype=np.float64)
            distances = self._compute_distances(X)  # (n_test, n_train)
    
            # Find k nearest neighbors — argpartition is O(n) vs O(n log n) for argsort
            # We only need the indices of the k smallest, not a full sort
            k_indices = np.argpartition(distances, self.k, axis=1)[:, : self.k]
            # Now sort just the k neighbors for consistent tie-breaking
            k_dists = np.take_along_axis(distances, k_indices, axis=1)
            sorted_within_k = np.argsort(k_dists, axis=1)
            k_indices = np.take_along_axis(k_indices, sorted_within_k, axis=1)
    
            # Majority vote
            k_labels = self.y_train[k_indices]  # (n_test, k)
            predictions = np.array([
                Counter(row).most_common(1)[0][0] for row in k_labels
            ])
            return predictions
    
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            """
            Predict class probabilities (fraction of k neighbors in each class).
    
            Parameters
            ----------
            X : np.ndarray of shape (n_test, n_features)
    
            Returns
            -------
            proba : np.ndarray of shape (n_test, n_classes)
            """
            X = np.asarray(X, dtype=np.float64)
            distances = self._compute_distances(X)
            k_indices = np.argpartition(distances, self.k, axis=1)[:, : self.k]
            k_labels = self.y_train[k_indices]
    
            classes = np.unique(self.y_train)
            class_to_idx = {c: i for i, c in enumerate(classes)}
            proba = np.zeros((len(X), len(classes)))
    
            for i, row in enumerate(k_labels):
                for label in row:
                    proba[i, class_to_idx[label]] += 1
            proba /= self.k
    
            return proba
    
    
    class KNNRegressor:
        """
        K-Nearest Neighbors regressor — predicts the mean of k neighbors.
        """
    
        def __init__(self, k: int = 5, metric: str = "euclidean"):
            self.k = k
            self.metric = metric
            self.X_train = None
            self.y_train = None
    
        def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNRegressor":
            self.X_train = np.asarray(X, dtype=np.float64)
            self.y_train = np.asarray(y, dtype=np.float64)
            return self
    
        def predict(self, X: np.ndarray) -> np.ndarray:
            """
            Predict continuous values as the mean of k nearest neighbors.
            """
            X = np.asarray(X, dtype=np.float64)
    
            # Reuse the distance logic from KNNClassifier
            X_sq = (X ** 2).sum(axis=1, keepdims=True)
            train_sq = (self.X_train ** 2).sum(axis=1)
            cross = X @ self.X_train.T
            dist_sq = X_sq + train_sq - 2 * cross
            np.maximum(dist_sq, 0, out=dist_sq)
            distances = np.sqrt(dist_sq)
    
            k_indices = np.argpartition(distances, self.k, axis=1)[:, : self.k]
            k_targets = self.y_train[k_indices]  # (n_test, k)
    
            return k_targets.mean(axis=1)
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_knn_classifier_basic():
        """Simple 2D classification: points near (0,0) are class 0, near (5,5) are class 1."""
        np.random.seed(42)
        X_train = np.vstack([
            np.random.randn(20, 2) * 0.5,       # class 0 around origin
            np.random.randn(20, 2) * 0.5 + 5,   # class 1 around (5,5)
        ])
        y_train = np.array([0] * 20 + [1] * 20)
    
        knn = KNNClassifier(k=3).fit(X_train, y_train)
    
        # Test points clearly in each cluster
        X_test = np.array([[0, 0], [5, 5], [2.5, 2.5]])
        preds = knn.predict(X_test)
    
        assert preds[0] == 0, f"Expected 0, got {preds[0]}"
        assert preds[1] == 1, f"Expected 1, got {preds[1]}"
        print(f"PASS: basic classifier (predictions={preds})")
    
    
    def test_knn_regressor():
        """KNN regressor should predict the mean of neighbors."""
        np.random.seed(42)
        X_train = np.array([[0], [1], [2], [3], [4]], dtype=float)
        y_train = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    
        knn = KNNRegressor(k=2).fit(X_train, y_train)
    
        # Point at 0.5 should average neighbors at 0 and 1 → (10 + 20) / 2 = 15
        pred = knn.predict(np.array([[0.5]]))
        np.testing.assert_allclose(pred, [15.0], atol=1e-10)
        print(f"PASS: regressor (prediction={pred[0]})")
    
    
    def test_distance_metrics():
        """All three metrics should work and give different results."""
        np.random.seed(42)
        X = np.random.randn(10, 3)
        y = np.random.randint(0, 2, 10)
    
        for metric in ["euclidean", "manhattan", "cosine"]:
            knn = KNNClassifier(k=3, metric=metric).fit(X, y)
            preds = knn.predict(X[:3])
            assert len(preds) == 3
            print(f"PASS: {metric} metric (predictions={preds})")
    
    
    def test_k1_memorization():
        """With k=1, KNN should perfectly memorize the training set."""
        np.random.seed(42)
        X = np.random.randn(50, 5)
        y = np.random.randint(0, 3, 50)
    
        knn = KNNClassifier(k=1).fit(X, y)
        preds = knn.predict(X)
    
        np.testing.assert_array_equal(preds, y)
        print("PASS: k=1 memorization")
    
    
    def test_predict_proba():
        """Probabilities should be fractions of k neighbors per class."""
        X_train = np.array([[0], [1], [2], [3]], dtype=float)
        y_train = np.array([0, 0, 1, 1])
    
        knn = KNNClassifier(k=2).fit(X_train, y_train)
        proba = knn.predict_proba(np.array([[0.5]]))
    
        # Nearest to 0.5: 0 (d=0.5) and 1 (d=0.5) → 50/50
        np.testing.assert_allclose(proba[0], [0.5, 0.5], atol=1e-10)
        print(f"PASS: predict_proba (proba={proba[0]})")
    
    
    def test_standardization_pitfall():
        """
        Demonstrate that features with different scales bias KNN.
    
        Without standardization, the feature with larger range dominates distance.
        """
        np.random.seed(42)
        n = 100
        # Feature 1: range [0, 1], Feature 2: range [0, 1000]
        X = np.column_stack([
            np.random.uniform(0, 1, n),
            np.random.uniform(0, 1000, n),
        ])
        # Label depends on feature 1, not feature 2
        y = (X[:, 0] > 0.5).astype(int)
    
        # Without standardization
        knn_raw = KNNClassifier(k=5).fit(X, y)
        acc_raw = (knn_raw.predict(X) == y).mean()
    
        # With standardization
        mean, std = X.mean(axis=0), X.std(axis=0)
        std = np.maximum(std, 1e-10)
        X_scaled = (X - mean) / std
        knn_scaled = KNNClassifier(k=5).fit(X_scaled, y)
        acc_scaled = (knn_scaled.predict(X_scaled) == y).mean()
    
        print(f"  Without standardization: accuracy={acc_raw:.3f}")
        print(f"  With standardization:    accuracy={acc_scaled:.3f}")
        assert acc_scaled > acc_raw, "Standardization should improve accuracy"
        print("PASS: standardization pitfall")
    
    
    def test_vectorized_vs_loop():
        """Verify vectorized distance matches naive loop implementation."""
        np.random.seed(42)
        X_train = np.random.randn(50, 10)
        X_test = np.random.randn(5, 10)
    
        # Vectorized (our implementation)
        knn = KNNClassifier(k=3).fit(X_train, np.zeros(50))
        dist_vec = knn._compute_distances(X_test)
    
        # Naive loop
        dist_loop = np.zeros((5, 50))
        for i in range(5):
            for j in range(50):
                dist_loop[i, j] = np.sqrt(np.sum((X_test[i] - X_train[j]) ** 2))
    
        np.testing.assert_allclose(dist_vec, dist_loop, atol=1e-10)
        print("PASS: vectorized vs loop")
    
    
    if __name__ == "__main__":
        test_knn_classifier_basic()
        test_knn_regressor()
        test_distance_metrics()
        test_k1_memorization()
        test_predict_proba()
        test_standardization_pitfall()
        test_vectorized_vs_loop()
        print("\nAll KNN tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. Vectorized Distance Computation

    The core interview challenge. For Euclidean distance, expanding $||a - b||^2 = ||a||^2 + ||b||^2 - 2 a \cdot b$ lets us compute all pairwise distances as a single matrix multiplication. This is $O(n_{\text{test}} \cdot n_{\text{train}} \cdot d)$ but with optimized BLAS, not Python loops.

    For Manhattan distance, we broadcast to create an $(n_{\text{test}}, n_{\text{train}}, d)$ tensor and sum over the last axis. This uses more memory but is still vectorized.

    ```python
    def test_distance_metrics():
        """All three metrics should work and give different results."""
        np.random.seed(42)
        X = np.random.randn(10, 3)
        y = np.random.randint(0, 2, 10)
        for metric in ["euclidean", "manhattan", "cosine"]:
            knn = KNNClassifier(k=3, metric=metric).fit(X, y)
            preds = knn.predict(X[:3])
            assert len(preds) == 3
            print(f"PASS: {metric} metric (predictions={preds})")
    ```

    ### 2. argpartition vs argsort

    `np.argpartition(distances, k, axis=1)[:, :k]` finds the $k$ smallest elements in $O(n)$ per row, versus $O(n \log n)$ for a full sort. For large datasets, this is a meaningful speedup. We then do a small argsort within the $k$ neighbors for consistent tie-breaking.

    ```python
    def test_vectorized_vs_loop():
        """Verify vectorized distance matches naive loop implementation."""
        np.random.seed(42)
        X_train = np.random.randn(50, 10)
        X_test = np.random.randn(5, 10)
        # Vectorized (our implementation)
        knn = KNNClassifier(k=3).fit(X_train, np.zeros(50))
        dist_vec = knn._compute_distances(X_test)
        # Naive loop
        dist_loop = np.zeros((5, 50))
        for i in range(5):
            for j in range(50):
                dist_loop[i, j] = np.sqrt(np.sum((X_test[i] - X_train[j]) ** 2))
        np.testing.assert_allclose(dist_vec, dist_loop, atol=1e-10)
        print("PASS: vectorized vs loop")
    if __name__ == "__main__":
        test_knn_classifier_basic()
        test_knn_regressor()
        test_distance_metrics()
        test_k1_memorization()
        test_predict_proba()
        test_standardization_pitfall()
        test_vectorized_vs_loop()
        print("\nAll KNN tests passed!")
    ```

    ### 3. Majority Vote

    `Counter(row).most_common(1)[0][0]` gives the most frequent label among the $k$ neighbors. This is a Python loop, but over only $k$ elements (typically 3-20), so it's not the bottleneck.

    ### 4. Standardization Pitfall

    KNN is a distance-based method, so features with larger ranges dominate the distance calculation. If one feature ranges [0, 1000] and another [0, 1], the first feature determines the neighbors. Always standardize (z-score) features before KNN.

    ```python
    def test_standardization_pitfall():
        """
        Demonstrate that features with different scales bias KNN.
        Without standardization, the feature with larger range dominates distance.
        """
        np.random.seed(42)
        n = 100
        # Feature 1: range [0, 1], Feature 2: range [0, 1000]
        X = np.column_stack([
            np.random.uniform(0, 1, n),
            np.random.uniform(0, 1000, n),
        ])
        # Label depends on feature 1, not feature 2
        y = (X[:, 0] > 0.5).astype(int)
        # Without standardization
        knn_raw = KNNClassifier(k=5).fit(X, y)
        acc_raw = (knn_raw.predict(X) == y).mean()
        # With standardization
        mean, std = X.mean(axis=0), X.std(axis=0)
        std = np.maximum(std, 1e-10)
        X_scaled = (X - mean) / std
        knn_scaled = KNNClassifier(k=5).fit(X_scaled, y)
        acc_scaled = (knn_scaled.predict(X_scaled) == y).mean()
        print(f"  Without standardization: accuracy={acc_raw:.3f}")
        print(f"  With standardization:    accuracy={acc_scaled:.3f}")
        assert acc_scaled > acc_raw, "Standardization should improve accuracy"
        print("PASS: standardization pitfall")
    ```
## Complexity Analysis

| Phase | Time | Space |
|-------|------|-------|
| Fit (store data) | $O(1)$ | $O(nd)$ |
| Predict (one point) | $O(nd)$ for distances + $O(n \log k)$ for neighbors | $O(n)$ |
| Predict (m points) | $O(mnd)$ | $O(mn)$ for distance matrix |

KNN has no training cost but prediction is expensive. For $n = 10^6$ and $d = 100$, each prediction requires $10^8$ operations.

## Why KNN Doesn't Scale — The Bridge to ANN Indexes

Brute-force KNN computes distances to *every* training point. This is impractical for large datasets. Approximate Nearest Neighbor (ANN) indexes trade exactness for speed:

| Method | Query Time | Build Time | Exact? |
|--------|-----------|------------|--------|
| Brute-force KNN | $O(nd)$ | $O(1)$ | Yes |
| KD-Tree | $O(d \cdot \log n)$ avg | $O(n \log n)$ | Yes |
| Ball Tree | $O(d \cdot \log n)$ avg | $O(n \log n)$ | Yes |
| HNSW (graph-based) | $O(\log n)$ | $O(n \log n)$ | ~99% recall |
| IVF + PQ (FAISS) | $O(\sqrt{n})$ | $O(n)$ | ~95% recall |

KD-Trees and Ball Trees work well for low dimensions ($d < 20$) but degrade to brute-force in high dimensions (curse of dimensionality). HNSW and IVF+PQ are the go-to for production vector search.

## Variations

### Weighted KNN
Weight neighbors by $1/d_i$ so closer points have more influence:
```python
weights = 1.0 / (k_distances + 1e-10)
weighted_vote = np.bincount(k_labels, weights=weights, minlength=n_classes)
```

### Radius-Based NN
Instead of fixed $k$, use all points within a fixed radius $\epsilon$. Adapts to local density — useful when clusters have different densities.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - KNN is a lazy learner — no training, all work at prediction time
    - Vectorized distance computation using the $||a-b||^2 = ||a||^2 + ||b||^2 - 2ab$ trick
    - `argpartition` is $O(n)$ vs `argsort` at $O(n \log n)$
    - Standardization is critical because KNN is distance-based
    - KNN doesn't scale: $O(nd)$ per prediction → need ANN indexes for production
    - The curse of dimensionality makes distance metrics less meaningful in high dimensions

**Common question phrasings:**

- "Implement KNN from scratch."
- "How would you make KNN efficient for large datasets?"
- "Why doesn't KNN scale? What are the alternatives?"
- "What preprocessing is important for KNN?"

## Common Bugs Candidates Introduce

- **Using loops for distance computation**: The whole point of the interview question is the vectorized distance trick. Nested Python loops over training points is an instant fail.
- **Using `argsort` instead of `argpartition`**: Both work, but `argpartition` is $O(n)$ and shows you understand algorithmic efficiency.
- **Not handling ties**: When two classes have equal votes, `Counter.most_common` picks arbitrarily. Document this or add a tie-breaking rule.
- **Forgetting to standardize**: Features on different scales make distance meaningless. Mention this even if the interviewer doesn't ask.
- **Storing distances for all points when only k are needed**: Use `argpartition` to avoid storing/sorting the full distance array.
- **Distance computation overflow**: Squaring large values can overflow float32. Use float64 or compute distances incrementally for very large feature values.

## Connections

- **Prerequisite:** [Linear Regression](linear-regression.md) — understanding distance and projection
- **Related:** [K-Means](kmeans.md) — K-Means uses distance-based assignment like KNN
- **Next:** Vector search indexes (FAISS, HNSW) — production KNN at scale

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the trick ||a-b||² = ||a||² + ||b||² - 2a·b important for KNN?", "options": ["It reduces the number of features", "It converts pairwise distance computation into a matrix multiplication, enabling vectorized implementation without Python loops", "It makes the distance metric more accurate", "It reduces memory usage"], "correct": 1, "explanation": "Expanding the squared distance lets us express all pairwise distances as X_test_sq + X_train_sq - 2 * (X_test @ X_train.T). The matrix multiplication X_test @ X_train.T is the key — it leverages optimized BLAS routines and avoids nested Python loops."}, {"question": "Why should features be standardized before applying KNN?", "options": ["Standardization speeds up computation", "Features with larger ranges dominate the distance calculation, making smaller-range features irrelevant", "KNN requires normally distributed features", "Standardization reduces the number of neighbors needed"], "correct": 1, "explanation": "KNN uses distance metrics where features with larger magnitudes contribute more to the total distance. If one feature ranges [0, 1000] and another [0, 1], the first feature alone determines the neighbors. Z-score standardization puts all features on the same scale."}, {"question": "What is the time complexity of predicting a single point with brute-force KNN?", "options": ["O(k)", "O(n log n)", "O(nd) where n is training size and d is feature dimension", "O(d²)"], "correct": 2, "explanation": "Brute-force KNN must compute the distance from the test point to every training point. Each distance computation is O(d) for d-dimensional data. With n training points, this is O(nd). Finding the k smallest is O(n) with argpartition."}, {"question": "Why does KNN degrade in high dimensions (curse of dimensionality)?", "options": ["KNN runs out of memory", "In high dimensions, all pairwise distances converge to similar values, making nearest-neighbor distinctions meaningless", "KNN requires more neighbors in high dimensions", "The distance computation becomes slower in high dimensions"], "correct": 1, "explanation": "As dimensionality increases, the ratio of the distance to the nearest and farthest neighbors approaches 1. All points become approximately equidistant, so the notion of nearest neighbor loses meaning. This is a fundamental limitation of distance-based methods in high dimensions."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np
from collections import Counter

class KNNClassifier:
    def __init__(self, k=3):
        self.k = k
    
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
    
    def predict(self, X_test):
        # Vectorized distance computation
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a.b
        X_train_sq = np.sum(self.X_train ** 2, axis=1)
        X_test_sq = np.sum(X_test ** 2, axis=1)
        distances_sq = X_test_sq[:, np.newaxis] + X_train_sq - 2 * X_test.dot(self.X_train.T)
        
        # Find k nearest neighbors
        predictions = []
        for i in range(len(X_test)):
            # Use argpartition for O(n) selection
            k_idx = np.argpartition(distances_sq[i], self.k)[:self.k]
            k_labels = self.y_train[k_idx]
            # Majority vote
            most_common = Counter(k_labels).most_common(1)[0][0]
            predictions.append(most_common)
        
        return np.array(predictions)

# Generate spiral dataset
np.random.seed(42)
n_points = 50
X = np.vstack([
    np.random.randn(n_points, 2) + [0, 0],
    np.random.randn(n_points, 2) + [3, 3],
    np.random.randn(n_points, 2) + [6, 0]
])
y = np.array([0]*n_points + [1]*n_points + [2]*n_points)

# Train-test split
X_train, X_test = X[:100], X[100:]
y_train, y_test = y[:100], y[100:]

# Standardize
mean, std = X_train.mean(axis=0), X_train.std(axis=0)
X_train_std = (X_train - mean) / std
X_test_std = (X_test - mean) / std

# Predict
knn = KNNClassifier(k=5)
knn.fit(X_train_std, y_train)
predictions = knn.predict(X_test_std)

accuracy = np.mean(predictions == y_test)
print(f'KNN with k=5')
print(f'Training samples: {len(X_train)}')
print(f'Test samples: {len(X_test)}')
print(f'Accuracy: {accuracy:.2%}')
print(f'Predictions: {predictions}')
print(f'True labels: {y_test}')
"></div>

<div class="flashcard-deck" data-deck-id="knn" data-cards='[{"front": "Why is the trick ||a-b||^2 = ||a||^2 + ||b||^2 - 2a.b important for KNN?", "back": "It converts pairwise distance computation into matrix multiplication, enabling vectorized implementation without Python loops."}, {"front": "Why should features be standardized before applying KNN?", "back": "Features with larger ranges dominate the distance calculation. Z-score standardization puts all features on equal footing."}, {"front": "What is the time complexity of predicting one point with brute-force KNN?", "back": "O(nd): compute distance to each of n training points, with each distance computation being O(d)."}, {"front": "Why does KNN performance degrade in high dimensions?", "back": "All pairwise distances converge to similar values in high dimensions, making nearest-neighbor distinctions meaningless (curse of dimensionality)."}, {"front": "What is the difference between argpartition and argsort for finding k nearest neighbors?", "back": "argpartition is O(n) vs argsort O(n log n). argpartition finds the k smallest without fully sorting the entire array."}, {"front": "Why is KNN called a lazy learner?", "back": "It has no training phase. It simply stores the training data and does all computation at prediction time."}, {"front": "What is weighted KNN and when would you use it?", "back": "Weighted KNN weights each neighbor vote by 1/distance, so closer neighbors have more influence on the prediction than farther ones."}]'></div>
