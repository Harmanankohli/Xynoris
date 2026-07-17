---
title: Implement K-Means Clustering from Scratch
tags:
  - coding
  - implement-from-scratch
  - kmeans
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Implement K-Means Clustering from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Probabilistic Foundations](../../ml-fundamentals/probabilistic-foundations.md)

K-Means is the foundational unsupervised clustering algorithm. It partitions data into K clusters by iteratively assigning points to the nearest centroid and recomputing centroids. It is simple, fast, and a frequent interview implementation task.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine dropping K magnets randomly onto a map covered with pins. Each pin jumps to the nearest magnet. Then you move each magnet to the center of its pin group. Pins jump again to the newly moved magnets. Repeat until nothing moves. K-Means does the same with data points — "magnets" are cluster centers and "pins" are data points. It finds natural groups without you ever labeling them.

## The Math

Given data points **x₁, ..., xₘ** and K centroids **μ₁, ..., μₖ**:

**Assignment step**: For each point, assign it to the nearest centroid:
```text
cᵢ = argmin_k ||xᵢ - μₖ||²
```

**Update step**: Recompute each centroid as the mean of its assigned points:
```text
μₖ = (1/|Cₖ|) Σ_{xᵢ ∈ Cₖ} xᵢ
```

**Objective** (inertia, to minimize):
```text
J = Σᵢ ||xᵢ - μ_{cᵢ}||²
```

The algorithm converges because each step decreases (or maintains) J.

=== "Full Implementation"

    ```python
    import numpy as np
    
    class KMeans:
        """
        K-Means clustering.
    
        Uses k-means++ initialization for better starting centroids.
        """
    
        def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, n_init=10):
            self.n_clusters = n_clusters
            self.max_iter = max_iter
            self.tol = tol          # convergence threshold for centroid shift
            self.n_init = n_init    # run n_init times, keep best
            self.centroids = None
            self.labels = None
            self.inertia = None     # sum of squared distances to nearest centroid
    
        def _init_centroids_kmeanspp(self, X):
            """
            K-Means++ initialization: pick centroids that are spread apart.
    
            1. Pick first centroid randomly.
            2. For each subsequent centroid, pick with probability proportional
               to distance² from the nearest existing centroid.
            """
            m, n = X.shape
            centroids = np.empty((self.n_clusters, n))
    
            # First centroid: random data point
            idx = np.random.randint(m)
            centroids[0] = X[idx]
    
            for k in range(1, self.n_clusters):
                # Distance from each point to the nearest existing centroid
                dists = np.array([
                    min(np.sum((X[i] - centroids[j]) ** 2)
                        for j in range(k))
                    for i in range(m)
                ])
    
                # Convert distances to probabilities
                probs = dists / dists.sum()
    
                # Sample next centroid proportional to distance²
                idx = np.random.choice(m, p=probs)
                centroids[k] = X[idx]
    
            return centroids
    
        def _assign_clusters(self, X, centroids):
            """
            Assign each point to the nearest centroid.
    
            Returns labels (shape m) and total inertia.
            """
            # Compute squared distances: (m, K)
            # ||x - c||² = ||x||² - 2x·c + ||c||²
            # Broadcasting: X is (m,n), centroids is (K,n)
            dists = np.sum((X[:, np.newaxis] - centroids[np.newaxis, :]) ** 2,
                           axis=2)
            labels = np.argmin(dists, axis=1)
            inertia = np.sum(dists[np.arange(len(labels)), labels])
            return labels, inertia
    
        def _update_centroids(self, X, labels):
            """
            Recompute centroids as cluster means.
            Empty clusters keep their previous centroid.
            """
            centroids = np.empty((self.n_clusters, X.shape[1]))
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    centroids[k] = members.mean(axis=0)
                else:
                    # Empty cluster: reinitialize to a random data point
                    centroids[k] = X[np.random.randint(len(X))]
            return centroids
    
        def _fit_single(self, X):
            """One full run of K-Means from initialization to convergence."""
            centroids = self._init_centroids_kmeanspp(X)
    
            for iteration in range(self.max_iter):
                old_centroids = centroids.copy()
    
                # Assign points to nearest centroid
                labels, inertia = self._assign_clusters(X, centroids)
    
                # Recompute centroids
                centroids = self._update_centroids(X, labels)
    
                # Check convergence: centroid shift below tolerance
                shift = np.sum((centroids - old_centroids) ** 2)
                if shift < self.tol:
                    break
    
            return centroids, labels, inertia
    
        def fit(self, X):
            """
            Run K-Means n_init times and keep the best result.
    
            X: shape (m, n)
            """
            X = np.array(X)
            best_inertia = np.inf
    
            for _ in range(self.n_init):
                centroids, labels, inertia = self._fit_single(X)
                if inertia < best_inertia:
                    best_inertia = inertia
                    self.centroids = centroids
                    self.labels = labels
                    self.inertia = inertia
    
        def predict(self, X):
            """Assign new points to the nearest learned centroid."""
            labels, _ = self._assign_clusters(np.array(X), self.centroids)
            return labels
    
    ```

=== "Step-by-Step"

    ### 1. K-Means++ Initialization

    Random initialization can place all centroids in the same region, producing poor clusters. K-Means++ fixes this: the first centroid is random, and each subsequent centroid is chosen with probability proportional to its squared distance from the nearest existing centroid. This spreads centroids apart and provably gives an O(log K)-competitive approximation.

    ```python
        def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, n_init=10):
            self.n_clusters = n_clusters
            self.max_iter = max_iter
            self.tol = tol          # convergence threshold for centroid shift
            self.n_init = n_init    # run n_init times, keep best
            self.centroids = None
            self.labels = None
            self.inertia = None     # sum of squared distances to nearest centroid
    ```

    ### 2. Assignment Step

    For each point, compute the squared distance to all K centroids and pick the nearest. The vectorized computation `X[:, np.newaxis] - centroids[np.newaxis, :]` uses broadcasting to avoid Python loops. Shape: `(m, 1, n) - (1, K, n) = (m, K, n)`, then sum over the feature axis to get `(m, K)` distances.

    ```python
        def _assign_clusters(self, X, centroids):
            """
            Assign each point to the nearest centroid.
            Returns labels (shape m) and total inertia.
            """
            # Compute squared distances: (m, K)
            # ||x - c||² = ||x||² - 2x·c + ||c||²
            # Broadcasting: X is (m,n), centroids is (K,n)
            dists = np.sum((X[:, np.newaxis] - centroids[np.newaxis, :]) ** 2,
                           axis=2)
            labels = np.argmin(dists, axis=1)
            inertia = np.sum(dists[np.arange(len(labels)), labels])
            return labels, inertia
    ```

    ### 3. Update Step

    Each new centroid is the mean of all points assigned to its cluster. The `np.mean(axis=0)` computes the average across samples for each feature. Empty clusters (no points assigned) are reinitialized randomly -- this prevents NaN propagation.

    ```python
        def _update_centroids(self, X, labels):
            """
            Recompute centroids as cluster means.
            Empty clusters keep their previous centroid.
            """
            centroids = np.empty((self.n_clusters, X.shape[1]))
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    centroids[k] = members.mean(axis=0)
                else:
                    # Empty cluster: reinitialize to a random data point
                    centroids[k] = X[np.random.randint(len(X))]
            return centroids
    ```

    ### 4. Convergence Check

    We compute the total centroid shift `Σ(μ_new - μ_old)²`. When this drops below `tol`, the algorithm has converged. K-Means always converges (the objective is bounded below and non-increasing), but it may converge to a local minimum.

    ```python
        def _fit_single(self, X):
            """One full run of K-Means from initialization to convergence."""
            centroids = self._init_centroids_kmeanspp(X)
            for iteration in range(self.max_iter):
                old_centroids = centroids.copy()
                # Assign points to nearest centroid
                labels, inertia = self._assign_clusters(X, centroids)
                # Recompute centroids
                centroids = self._update_centroids(X, labels)
                # Check convergence: centroid shift below tolerance
                shift = np.sum((centroids - old_centroids) ** 2)
                if shift < self.tol:
                    break
            return centroids, labels, inertia
    ```

    ### 5. Multiple Restarts

    K-Means is sensitive to initialization. Running `n_init` times and keeping the lowest-inertia result reduces the chance of getting stuck in a bad local minimum.

    ```python
        def _fit_single(self, X):
            """One full run of K-Means from initialization to convergence."""
            centroids = self._init_centroids_kmeanspp(X)
            for iteration in range(self.max_iter):
                old_centroids = centroids.copy()
                # Assign points to nearest centroid
                labels, inertia = self._assign_clusters(X, centroids)
                # Recompute centroids
                centroids = self._update_centroids(X, labels)
                # Check convergence: centroid shift below tolerance
                shift = np.sum((centroids - old_centroids) ** 2)
                if shift < self.tol:
                    break
            return centroids, labels, inertia
    ```
## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Assignment step | O(m·K·n) | O(m·K) for distance matrix |
| Update step | O(m·n) | O(K·n) for centroids |
| One iteration | O(m·K·n) | O(m·K) |
| Single run (t iterations) | O(t·m·K·n) | O(m·K) |
| Full fit (n_init runs) | O(n_init·t·m·K·n) | O(m·K) |

Typically t << m, so K-Means scales linearly with dataset size.

## What the Interviewer Is Testing

1. **Can you implement assignment and update correctly?** These two steps alternate -- mixing them up breaks convergence.
2. **Do you understand K-Means++?** Vanilla random init is a red flag. K-Means++ is expected.
3. **Handling edge cases**: Empty clusters, convergence detection, single-point clusters.
4. **Vectorization**: The distance computation must be vectorized. A Python loop over m points is unacceptable.
5. **Understanding limitations**: K-Means assumes spherical clusters of similar size. Can you discuss when it fails?

## Common Bugs Candidates Introduce

- **Distance instead of squared distance**: Using `np.linalg.norm` (L2) instead of squared L2. K-Means minimizes squared distance, not distance. The argmin is the same, but inertia computation differs.
- **Not handling empty clusters**: If a centroid has no assigned points, `np.mean([])` returns NaN, which propagates to all future iterations.
- **Centroid dimension mismatch**: Forgetting `axis=0` in `np.mean` computes the wrong average.
- **Not running multiple restarts**: A single run can produce terrible results. The `n_init` loop is essential.
- **Updating centroids in-place during assignment**: If you modify centroids while computing distances, you corrupt the computation.
- **Off-by-one in broadcasting**: `X[:, np.newaxis]` creates shape `(m, 1, n)`. Forgetting the new axis gives a shape mismatch.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key idea behind K-Means++ initialization compared to random initialization?", "options": ["It runs faster than random initialization", "It picks initial centroids that are spread apart, proportional to squared distance from existing centroids", "It guarantees finding the global optimum", "It only selects centroids from the boundary of the data"], "correct": 1, "explanation": "K-Means++ selects each subsequent centroid with probability proportional to its squared distance from the nearest existing centroid. This spreads them apart and provably gives an O(log K)-competitive approximation, avoiding the pitfall of all centroids landing in the same region."}, {"question": "What happens if a cluster becomes empty during the update step of K-Means?", "options": ["The algorithm terminates with an error", "The empty cluster keeps its previous centroid or is reinitialized to a random data point", "The cluster is removed and K is decremented", "All points are reassigned to fill the cluster"], "correct": 1, "explanation": "If no points are assigned to a centroid, np.mean of an empty array would return NaN. The implementation handles this by reinitializing the empty centroid to a random data point, preventing NaN propagation."}, {"question": "Why does K-Means use squared Euclidean distance instead of Euclidean distance?", "options": ["Squared distance is faster to compute and preserves the argmin ordering", "Euclidean distance cannot be computed in high dimensions", "Squared distance is required for the update step", "They produce different cluster assignments"], "correct": 0, "explanation": "Both distances produce the same argmin for assignment, but squared distance avoids the expensive square root operation. The K-Means objective (inertia) is defined in terms of squared distances, and the mean-based update step is optimal for minimizing squared error."}, {"question": "How does the convergence check work in the K-Means implementation?", "options": ["It checks if labels stop changing between iterations", "It checks if the total centroid shift (sum of squared differences) falls below a tolerance", "It checks if inertia reaches zero", "It checks if the number of iterations exceeds max_iter"], "correct": 1, "explanation": "The convergence check computes Σ(μ_new - μ_old)² across all centroids. When this total shift drops below tol, centroids have stabilized. K-Means is guaranteed to converge because the objective is bounded below and non-increasing at each step."}, {"question": "Why is the outer n_init loop necessary when fitting K-Means?", "options": ["It improves the time complexity", "It reduces the chance of getting stuck in a bad local minimum by running multiple times with different initializations", "It is required for K-Means++ to work", "It handles the empty cluster problem"], "correct": 1, "explanation": "K-Means is sensitive to initialization and can converge to poor local minima. Running n_init independent runs and keeping the lowest-inertia result significantly reduces the probability of a bad outcome. A single run can produce terrible clusters."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

# Generate synthetic clustered data
np.random.seed(42)
n_points = 150
X = np.vstack([
    np.random.randn(50, 2) + [0, 0],
    np.random.randn(50, 2) + [5, 5],
    np.random.randn(50, 2) + [10, 0]
])

# K-Means from scratch
def kmeans(X, K, max_iters=100):
    m, n = X.shape
    
    # K-Means++ initialization
    centroids = [X[np.random.randint(m)]]
    for _ in range(1, K):
        dists = np.min([np.sum((X - c)**2, axis=1) for c in centroids], axis=0)
        probs = dists / dists.sum()
        idx = np.random.choice(m, p=probs)
        centroids.append(X[idx])
    centroids = np.array(centroids)
    
    for _ in range(max_iters):
        # Assignment step
        distances = np.sqrt(((X[:, np.newaxis] - centroids[np.newaxis, :]) ** 2).sum(axis=2))
        labels = np.argmin(distances, axis=1)
        
        # Update step
        new_centroids = np.array([X[labels == k].mean(axis=0) if np.sum(labels == k) > 0 
                                  else centroids[k] for k in range(K)])
        
        # Check convergence
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    
    # Compute inertia
    inertia = np.sum((X - centroids[labels]) ** 2)
    return labels, centroids, inertia

# Run K-Means with K=3
labels, centroids, inertia = kmeans(X, K=3)

print(f'Data shape: {X.shape}')
print(f'Number of clusters: {len(np.unique(labels))}')
print(f'Cluster sizes: {[np.sum(labels == k) for k in range(3)]}')
print(f'Inertia (sum of squared distances): {inertia:.2f}')
print(f'Centroids:')
print(np.round(centroids, 2))
"></div>

<div class="flashcard-deck" data-deck-id="kmeans" data-cards='[{"front": "What is the key idea behind K-Means++ initialization?", "back": "Centroids are spread apart by sampling each subsequent centroid with probability proportional to squared distance from existing centroids."}, {"front": "What happens if a cluster becomes empty during the update step?", "back": "The empty centroid is reinitialized to a random data point to prevent NaN propagation from np.mean of an empty array."}, {"front": "Why does K-Means use squared Euclidean distance instead of Euclidean distance?", "back": "Squared distance is faster (avoids sqrt) and preserves the argmin ordering. The K-Means objective is defined in terms of squared distances."}, {"front": "How does the convergence check work in K-Means?", "back": "It computes the total centroid shift sum of squared differences between old and new centroids. When shift falls below tol, it stops."}, {"front": "Why is the outer n_init loop necessary in K-Means?", "back": "K-Means is sensitive to initialization and can converge to poor local minima. Multiple runs reduce the chance of a bad outcome."}, {"front": "How is vectorized distance computation achieved in K-Means?", "back": "X[:, np.newaxis] - centroids[np.newaxis, :] broadcasts to (m, 1, n) - (1, K, n) = (m, K, n), then sums over features."}, {"front": "What assumption does K-Means make about cluster shapes?", "back": "It assumes spherical clusters of similar size and density. It fails on elongated, irregularly shaped, or variably sized clusters."}]'></div>
