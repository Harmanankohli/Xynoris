---
title: Clustering
tags:
  - ml-fundamentals
  - unsupervised-learning
  - clustering
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Clustering

## Algorithm Selection

```mermaid
flowchart LR
    Question["Know k?"] --> YesK["Yes"] --> KMeans["K-Means<br/>Fast, spherical"]
    Question --> NoK["No"] --> DBSCAN["DBSCAN<br/>Arbitrary shapes"]
    DBSCAN --> Hier["Hierarchical<br/>Tree structure"]
    KMeans --> Assess["Evaluate<br/>Silhouette, Inertia"]
    DBSCAN --> Assess
    Hier --> Assess

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Clustering groups unlabeled data points into distinct subsets (clusters) based on similarity. The three most tested algorithms are **K-Means** (centroid-based, fast, assumes spherical clusters), **DBSCAN** (density-based, handles arbitrary shapes and noise), and **Hierarchical Clustering** (builds a tree of merges or splits). Knowing when to pick each — and their failure modes — is a staple of ML interviews.

## Intuition

Imagine you dump a bag of mixed coins onto a table. Without reading any labels, you naturally sort them into piles by size, color, and weight. That mental process is clustering: grouping objects that "look alike" without anyone telling you the groups in advance.

K-Means is like deciding you want exactly 3 piles and repeatedly shuffling coins until each pile's "center coin" stabilizes. DBSCAN is like looking for clumps where coins are touching — any coin far from every clump is declared an outlier. Hierarchical clustering is like starting with each coin as its own pile, then repeatedly merging the two closest piles until you're satisfied.

## How It Works

### K-Means

K-Means partitions $n$ observations into $k$ clusters by minimizing the within-cluster sum of squared distances (inertia). It alternates between two steps:

1. **Assignment step**: assign each point to the nearest centroid.
2. **Update step**: recompute each centroid as the mean of all points assigned to it.

The algorithm converges when assignments stop changing (or after a max number of iterations). Because the objective is non-convex, K-Means is sensitive to initialization — **K-Means++** mitigates this by choosing initial centroids that are far apart.

**Choosing k**: the elbow method plots inertia vs. $k$ and looks for a bend; the silhouette score measures how similar each point is to its own cluster vs. the nearest neighboring cluster.

### DBSCAN

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) does not require specifying $k$. It uses two parameters:

- **eps ($\epsilon$)**: the radius of the neighborhood around a point.
- **minPts**: the minimum number of points within $\epsilon$ to form a dense region.

Points are classified as:
- **Core points**: at least `minPts` neighbors within $\epsilon$.
- **Border points**: within $\epsilon$ of a core point but not core themselves.
- **Noise points**: neither core nor border.

Clusters are formed by connecting core points whose neighborhoods overlap, then attaching border points.

### Hierarchical Clustering

Two flavors:

- **Agglomerative** (bottom-up): start with each point as a singleton cluster; iteratively merge the two closest clusters.
- **Divisive** (top-down): start with one cluster; iteratively split.

The linkage criterion determines how inter-cluster distance is measured:

| Linkage | Definition | Character |
|---------|-----------|-----------|
| Single | $\min_{a \in A, b \in B} d(a,b)$ | Can chain; handles elongated clusters |
| Complete | $\max_{a \in A, b \in B} d(a,b)$ | Compact clusters, sensitive to outliers |
| Average | $\frac{1}{\vert A \vert \vert B \vert} \sum_{a \in A} \sum_{b \in B} d(a,b)$ | Compromise |
| Ward | Increase in total within-cluster variance | Tends toward spherical clusters |

The result is a **dendrogram** — a tree you can cut at any height to obtain a desired number of clusters.

```mermaid
graph TD
    A[Raw Data] --> B{Choose Algorithm}
    B --> C[K-Means]
    B --> D[DBSCAN]
    B --> E[Hierarchical]
    C --> F[Centroid Assignment + Update]
    D --> G[Density Reachability]
    E --> H[Merge / Split Dendrogram]
    F --> I[K Clusters]
    G --> J[Clusters + Noise Labels]
    H --> K[Cut Dendrogram]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Math & Code

=== "Math"

    ### K-Means Objective (Inertia)

    K-Means minimizes the sum of squared distances from each point to its assigned centroid:

    $$J = \sum_{i=1}^{k} \sum_{x \in C_i} \| x - \mu_i \|^2$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **J** is the total squared distance from every point to its nearest centroid **μᵢ**. Each of the **k** clusters contributes its own subtotal over its assigned points **C_i**, and K-Means keeps swapping points between clusters and re-centering each **μᵢ** until no swap reduces **J** further. Squaring the distance means one outlier far from its centroid costs disproportionately more — a single stray point can drag a centroid off center.

    - $k$: number of clusters
    - $C_i$: set of points assigned to cluster $i$
    - $\mu_i$: centroid of cluster $i$, computed as $\mu_i = \frac{1}{|C_i|} \sum_{x \in C_i} x$
    - $\| \cdot \|$: Euclidean distance

    ### Silhouette Score (per point)

    The silhouette score measures how similar a point is to its own cluster versus the nearest other cluster:

    $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **s(i)** rates whether point **i** was placed in the right cluster. **a(i)** is its average distance to its own cluster-mates — small means it fits tightly. **b(i)** is its average distance to the nearest rival cluster — large means it's safely away from the neighbors. The score divides their difference by the larger of the two, keeping the result in **[−1, 1]**: near **+1** means well-assigned, near **0** means on the boundary, near **−1** means it belongs to the neighboring cluster instead.

    - $a(i)$: mean distance from point $i$ to all other points in the same cluster (intra-cluster)
    - $b(i)$: mean distance from point $i$ to all points in the nearest neighboring cluster (inter-cluster)
    - Range: $[-1, 1]$. Near $+1$ means well-clustered; near $0$ means on a boundary; near $-1$ means likely misassigned.

    ### DBSCAN Core-Point Condition

    A point $p$ is a **core point** if:

    $$|N_\epsilon(p)| \geq \text{minPts}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **|N_ε(p)|** is a headcount: how many data points **q** sit within radius **ε** of point **p**. If that count reaches **minPts**, then **p** is a core point — it lives in a dense region. Sparse fringes where fewer than **minPts** neighbors exist produce border or noise points instead. Clusters form by connecting core points whose ε-neighborhoods overlap, naturally carving out dense blobs of any shape.

    where $N_\epsilon(p) = \{ q \in D \mid d(p, q) \leq \epsilon \}$.

    ### Ward's Linkage (Agglomerative)

    The merge cost of combining clusters $A$ and $B$ is:

    $$\Delta(A, B) = \frac{|A| \cdot |B|}{|A| + |B|} \| \mu_A - \mu_B \|^2$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **Δ(A, B)** measures the 'cost' of merging clusters **A** and **B** — the increase in total within-cluster variance. The squared distance between centroids **‖μ_A − μ_B‖²** is how far apart the clusters are; the weight **|A|·|B|/(|A|+|B|)** scales it by how large they are. Agglomerative clustering always picks the pair with the smallest **Δ**, merging the two cheapest neighbors first and building up the dendrogram from there.

    This is the increase in total within-cluster variance after merging.

=== "Code"

    ### Scikit-Learn

    ```python
    import numpy as np
    from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
    from sklearn.datasets import make_blobs
    from sklearn.metrics import silhouette_score

    # Generate synthetic data
    X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=42)

    # --- K-Means ---
    kmeans = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42)
    labels_km = kmeans.fit_predict(X)
    print(f"K-Means silhouette: {silhouette_score(X, labels_km):.3f}")

    # --- DBSCAN ---
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    labels_db = dbscan.fit_predict(X)
    n_clusters = len(set(labels_db) - {-1})
    n_noise = list(labels_db).count(-1)
    print(f"DBSCAN clusters: {n_clusters}, noise points: {n_noise}")

    # --- Hierarchical (Agglomerative) ---
    agg = AgglomerativeClustering(n_clusters=4, linkage="ward")
    labels_agg = agg.fit_predict(X)
    print(f"Agglomerative silhouette: {silhouette_score(X, labels_agg):.3f}")
    ```

    ### From Scratch (K-Means)

    ```python
    import numpy as np

    def kmeans(X, k, max_iters=100, tol=1e-4):
        """K-Means from scratch using K-Means++ initialization."""
        n, d = X.shape

        # K-Means++ initialization
        centroids = [X[np.random.randint(n)]]
        for _ in range(1, k):
            dists = np.min([np.sum((X - c) ** 2, axis=1) for c in centroids], axis=0)
            probs = dists / dists.sum()
            centroids.append(X[np.random.choice(n, p=probs)])
        centroids = np.array(centroids)

        for iteration in range(max_iters):
            # Assignment step
            dists = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)  # (n, k)
            labels = np.argmin(dists, axis=1)

            # Update step
            new_centroids = np.array([
                X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i]
                for i in range(k)
            ])

            # Convergence check
            if np.linalg.norm(new_centroids - centroids) < tol:
                break
            centroids = new_centroids

        return labels, centroids

    labels, centroids = kmeans(X, k=4)
    ```

    ### From Scratch (DBSCAN)

    ```python
    import numpy as np

    def dbscan(X, eps, min_pts):
        """DBSCAN from scratch."""
        n = X.shape[0]
        labels = np.full(n, -1)  # -1 = unvisited/noise
        cluster_id = 0

        def region_query(point_idx):
            return np.where(np.linalg.norm(X - X[point_idx], axis=1) <= eps)[0]

        visited = np.zeros(n, dtype=bool)
        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            neighbors = region_query(i)
            if len(neighbors) < min_pts:
                continue  # noise (stays -1)
            # Start a new cluster
            labels[i] = cluster_id
            seeds = set(neighbors.tolist()) - {i}
            while seeds:
                q = seeds.pop()
                if not visited[q]:
                    visited[q] = True
                    q_neighbors = region_query(q)
                    if len(q_neighbors) >= min_pts:
                        seeds.update(q_neighbors.tolist())
                if labels[q] == -1:
                    labels[q] = cluster_id
            cluster_id += 1

        return labels

    labels_db = dbscan(X, eps=0.5, min_pts=5)
    ```

## Interview Angle

**What interviewers ask:**
- "You have customer transaction data with no labels. Walk me through how you'd segment these customers." → K-Means or hierarchical, then profile each cluster.
- "When would K-Means fail?" → Non-spherical clusters, varying densities, outliers pulling centroids.
- "How do you pick the number of clusters?" → Elbow method, silhouette score, gap statistic, or domain knowledge.

**What they look for:**
- You don't blindly apply K-Means. You check assumptions (cluster shape, scale of features, outliers).
- You know DBSCAN doesn't need $k$ but introduces $\epsilon$ and `minPts` — and that choosing $\epsilon$ via a k-distance plot is standard.
- You understand that silhouette score is a proxy, not ground truth — without labels, evaluation is inherently subjective.

## Common Follow-Up Questions

1. **"K-Means always converges — why?"**
   Each iteration monotonically decreases the inertia objective $J$. Since there are finitely many possible assignments ($k^n$), the algorithm must converge. However, it converges to a *local* minimum, not necessarily the global one.

2. **"What's the time complexity of each algorithm?"**
   - K-Means: $O(n \cdot k \cdot d \cdot t)$ where $t$ = iterations, $d$ = dimensions.
   - DBSCAN: $O(n \log n)$ with spatial indexing (e.g., KD-tree); $O(n^2)$ without.
   - Hierarchical: $O(n^3)$ naive; $O(n^2 \log n)$ with efficient implementations.

3. **"How does DBSCAN handle varying-density clusters?"**
   Poorly — a single $\epsilon$ cannot fit both dense and sparse regions. **HDBSCAN** addresses this by building a hierarchy over varying densities and extracting the most stable clusters.

4. **"Can you cluster high-dimensional data directly?"**
   Distance metrics degrade in high dimensions (curse of dimensionality). Typically reduce dimensions first (PCA, UMAP) or use subspace clustering methods.

## Common Mistakes & Misconceptions

- **Not scaling features.** K-Means and DBSCAN use Euclidean distance — features with larger ranges dominate. Always standardize or normalize first.
- **Assuming K-Means finds "true" clusters.** K-Means minimizes inertia, which biases toward spherical, equally-sized clusters. If the true structure is different, it will force a bad partition.
- **Treating DBSCAN noise as failure.** Noise points are a feature, not a bug — they represent outliers that don't belong to any cluster.
- **Using the elbow method when there's no elbow.** Some datasets have a smooth decline. That's a signal the data may not have a natural clustering, not a reason to pick $k=2$.
- **Confusing hierarchical with "better" K-Means.** Hierarchical clustering is $O(n^3)$ and doesn't scale. Use it when you need the dendrogram or when $n$ is small.
- **Ignoring the curse of dimensionality.** In 100+ dimensions, all pairwise distances converge and clustering becomes meaningless without dimensionality reduction.

## Connections

- **[Dimensionality Reduction](./dimensionality-reduction.md)** — Often a preprocessing step before clustering (PCA for denoising, UMAP for visualization).
- **[Feature Scaling](../feature-engineering/feature-transformation.md)** — Critical preprocessing for distance-based clustering algorithms.
- **[Anomaly Detection](./anomaly-detection.md)** — DBSCAN's noise points are a form of anomaly detection; Isolation Forest and LOF blur the line between clustering and outlier detection.
- **K-Nearest Neighbors** — DBSCAN's neighborhood concept directly uses distance metrics similar to KNN.

## Where to go next

- Continue your journey with [Dimensionality Reduction](./dimensionality-reduction.md)
- Explore [Anomaly Detection](./anomaly-detection.md)

## Walkthrough

???+ example "Step 1: 2D customer data with $K=3$"
    
    Customer segmentation with **m = 100** customers, 2 features: annual spending ($x_1$) and visit frequency ($x_2$).
    
    Data (first 5): [(2.1, 3.5), (8.3, 7.2), (4.5, 5.1), (9.1, 8.0), (1.8, 2.9)] normalized to [0,10].
    
    Choose $K = 3$ clusters. Initialize centroids randomly: $\mu_1 = (2.0, 3.0)$, $\mu_2 = (8.0, 7.0)$, $\mu_3 = (5.0, 5.0)$.

??? example "Step 2: Assignment step"
    
    Each point assigned to nearest centroid (Euclidean distance):
    
    Point (2.1, 3.5):

    $$d(\mu_1) = \sqrt{(2.1-2.0)^2 + (3.5-3.0)^2} = 0.51$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$d(\mu_2) = \sqrt{(2.1-8.0)^2 + (3.5-7.0)^2} = 7.11$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$d(\mu_3) = \sqrt{(2.1-5.0)^2 + (3.5-5.0)^2} = 3.29$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    → Assigned to cluster 1.
    
    After full assignment: cluster 1 has 35 points, cluster 2 has 38 points, cluster 3 has 27 points.
    Total inertia (within-cluster sum of squares): **287.3**

??? example "Step 3: Update centroids"
    
    New centroid = mean of assigned points:
    
    $$\mu_1^{(new)} = \frac{1}{35}\sum_{i \in C_1} \mathbf{x}^{(i)} = (2.3, 3.2)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\mu_2^{(new)} = \frac{1}{38}\sum_{i \in C_2} \mathbf{x}^{(i)} = (7.8, 7.5)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\mu_3^{(new)} = \frac{1}{27}\sum_{i \in C_3} \mathbf{x}^{(i)} = (4.8, 4.9)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Centroids shifted by: $\Delta\mu_1 = 0.36$, $\Delta\mu_2 = 0.54$, $\Delta\mu_3 = 0.22$.

??? example "Step 4: Iterate until convergence"
    
    | Iteration | Inertia | $\Delta\mu_1$ | $\Delta\mu_2$ | $\Delta\mu_3$ | Cluster Sizes |
    |-----------|---------|---------------|---------------|---------------|----------------|
    | 1 | 287.3 | 0.36 | 0.54 | 0.22 | 35, 38, 27 |
    | 2 | 194.8 | 0.21 | 0.18 | 0.09 | 38, 36, 26 |
    | 3 | 162.5 | 0.08 | 0.06 | 0.03 | 40, 34, 26 |
    | 4 | 148.2 | 0.02 | 0.01 | 0.01 | 40, 34, 26 |
    | 5 | 146.1 | 0.00 | 0.00 | 0.00 | 40, 34, 26 |
    
    Converged at iteration 5 (centroid shift < 0.001 threshold).
    Final inertia: **146.1** (49.1% reduction from initialization).

??? example "Step 5: Elbow method for $K$ selection"
    
    Run K-Means with different $K$ values:
    
    | $K$ | Inertia | Silhouette Score |
    |-----|---------|-----------------|
    | 1 | 612.0 | — |
    | 2 | 312.5 | 0.42 |
    | 3 | 146.1 | 0.58 |
    | 4 | 118.3 | 0.51 |
    | 5 | 104.2 | 0.47 |
    
    Elbow at $K=3$ (diminishing returns beyond). Silhouette score confirms $K=3$ is best (0.58).


## Walkthrough

???+ example "Step 1: 2D customer data with $K=3$"
    
    Customer segmentation with **m = 100** customers, 2 features: annual spending ($x_1$) and visit frequency ($x_2$).
    
    Data (first 5): [(2.1, 3.5), (8.3, 7.2), (4.5, 5.1), (9.1, 8.0), (1.8, 2.9)] normalized to [0,10].
    
    Choose $K = 3$ clusters. Initialize centroids randomly: $\mu_1 = (2.0, 3.0)$, $\mu_2 = (8.0, 7.0)$, $\mu_3 = (5.0, 5.0)$.

??? example "Step 2: Assignment step"
    
    Each point assigned to nearest centroid (Euclidean distance):
    
    Point (2.1, 3.5):

    $$d(\mu_1) = \sqrt{(2.1-2.0)^2 + (3.5-3.0)^2} = 0.51$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$d(\mu_2) = \sqrt{(2.1-8.0)^2 + (3.5-7.0)^2} = 7.11$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$d(\mu_3) = \sqrt{(2.1-5.0)^2 + (3.5-5.0)^2} = 3.29$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    → Assigned to cluster 1.
    
    After full assignment: cluster 1 has 35 points, cluster 2 has 38 points, cluster 3 has 27 points.
    Total inertia (within-cluster sum of squares): **287.3**

??? example "Step 3: Update centroids"
    
    New centroid = mean of assigned points:
    
    $$\mu_1^{(new)} = \frac{1}{35}\sum_{i \in C_1} \mathbf{x}^{(i)} = (2.3, 3.2)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\mu_2^{(new)} = \frac{1}{38}\sum_{i \in C_2} \mathbf{x}^{(i)} = (7.8, 7.5)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\mu_3^{(new)} = \frac{1}{27}\sum_{i \in C_3} \mathbf{x}^{(i)} = (4.8, 4.9)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Centroids shifted by: $\Delta\mu_1 = 0.36$, $\Delta\mu_2 = 0.54$, $\Delta\mu_3 = 0.22$.

??? example "Step 4: Iterate until convergence"
    
    | Iteration | Inertia | $\Delta\mu_1$ | $\Delta\mu_2$ | $\Delta\mu_3$ | Cluster Sizes |
    |-----------|---------|---------------|---------------|---------------|----------------|
    | 1 | 287.3 | 0.36 | 0.54 | 0.22 | 35, 38, 27 |
    | 2 | 194.8 | 0.21 | 0.18 | 0.09 | 38, 36, 26 |
    | 3 | 162.5 | 0.08 | 0.06 | 0.03 | 40, 34, 26 |
    | 4 | 148.2 | 0.02 | 0.01 | 0.01 | 40, 34, 26 |
    | 5 | 146.1 | 0.00 | 0.00 | 0.00 | 40, 34, 26 |
    
    Converged at iteration 5 (centroid shift < 0.001 threshold).
    Final inertia: **146.1** (49.1% reduction from initialization).

??? example "Step 5: Elbow method for $K$ selection"
    
    Run K-Means with different $K$ values:
    
    | $K$ | Inertia | Silhouette Score |
    |-----|---------|-----------------|
    | 1 | 612.0 | — |
    | 2 | 312.5 | 0.42 |
    | 3 | 146.1 | 0.58 |
    | 4 | 118.3 | 0.51 |
    | 5 | 104.2 | 0.47 |
    
    Elbow at $K=3$ (diminishing returns beyond). Silhouette score confirms $K=3$ is best (0.58).


## Knowledge Check

<div class="quiz" data-questions='[{"question": "When would K-Means clustering fail?", "options": ["When clusters are spherical and equally sized", "When clusters are non-spherical, have varying densities, or outliers pull centroids away from true cluster centers", "When the number of data points is larger than the number of features", "When the data has been standardized before clustering"], "correct": 1, "explanation": "K-Means minimizes within-cluster sum of squared distances, which implicitly assumes spherical, equally-sized clusters. It struggles with elongated shapes, varying densities, and outliers because a single outlier can pull a centroid far from the cluster&#39;s true center."}, {"question": "How does DBSCAN determine the optimal number of clusters?", "options": ["You must specify k as a hyperparameter", "DBSCAN automatically determines clusters based on density connectivity using eps and minPts — no k is needed", "It uses the elbow method on the distance matrix", "It runs K-Means internally with different values of k"], "correct": 1, "explanation": "DBSCAN does not require specifying k. It discovers clusters by finding core points (those with at least minPts neighbors within eps) and connecting density-reachable points. The number of clusters emerges naturally from the data&#39;s density structure."}, {"question": "What does a silhouette score of -0.2 for a data point indicate?", "options": ["The point is well-clustered and close to its cluster centroid", "The point is on the boundary between two clusters", "The point is likely assigned to the wrong cluster — it is closer to a neighboring cluster than its own", "The point is a noise outlier not belonging to any cluster"], "correct": 2, "explanation": "Silhouette score s(i) = (b(i) - a(i)) / max(a(i), b(i)), where a(i) is intra-cluster distance and b(i) is distance to the nearest other cluster. A negative value means a(i) > b(i) — the point is, on average, closer to another cluster than to its own, suggesting misassignment."}, {"question": "Why does K-Means always converge but may find a suboptimal solution?", "options": ["K-Means uses gradient descent which can get stuck in local minima", "Each iteration monotonically decreases the inertia objective, and there are finitely many possible assignments, so convergence is guaranteed — but the non-convex objective means it converges to a local minimum depending on initialization", "The algorithm terminates when the centroids stop moving, which always corresponds to the global optimum", "K-Means converges to the optimal solution only when clusters are spherical"], "correct": 1, "explanation": "K-Means decreases inertia (sum of squared distances) at every step, and since there are finitely many partition assignments (k^n), it must converge. However, the objective is non-convex, so the result depends on initialization. K-Means++ mitigates this by choosing well-separated initial centroids."}, {"question": "What is the main limitation of DBSCAN when clusters have significantly different densities?", "options": ["DBSCAN cannot detect clusters with fewer than minPts points", "A single eps value cannot simultaneously capture dense and sparse regions; HDBSCAN addresses this by building a hierarchy over varying densities", "DBSCAN always merges clusters of different densities into one", "DBSCAN requires the number of clusters to be specified in advance when densities vary"], "correct": 1, "explanation": "DBSCAN uses a global eps parameter, so a value that works for dense clusters will treat sparse clusters as noise, and a value for sparse clusters will merge dense clusters together. HDBSCAN builds a hierarchy over multiple density levels and extracts the most stable clusters."}]'></div>

<div class="flashcard-deck" data-deck-id="clustering" data-cards='[
  {"front": "What are the three most important clustering algorithms tested in ML interviews?", "back": "K-Means (centroid-based, fast, assumes spherical clusters), DBSCAN (density-based, handles arbitrary shapes and noise), and Hierarchical Clustering (builds a tree of merges or splits)."},
  {"front": "Why is K-Means sensitive to initialization?", "back": "The objective is non-convex with many local minima. K-Means++ initialization mitigates this by choosing initial centroids that are far apart."},
  {"front": "How does DBSCAN classify points into core, border, and noise?", "back": "Core points have at least minPts neighbors within eps radius. Border points are within eps of a core point but are not core themselves. Noise points are neither."},
  {"front": "What does a silhouette score near -1 indicate about a point?", "back": "The point is likely assigned to the wrong cluster -- it is closer on average to a neighboring cluster than to its own cluster."},
  {"front": "What is the key weakness of K-Means clustering?", "back": "It assumes spherical, equally-sized clusters and fails on elongated shapes, varying densities, and data with outliers that pull centroids off center."},
  {"front": "Why must you scale features before clustering?", "back": "K-Means and DBSCAN both use Euclidean distance. Features with larger ranges dominate the distance calculation, making standardization essential."},
  {"front": "What is the curse of dimensionality in clustering?", "back": "In high dimensions, all pairwise distances converge to similar values, making distance-based clustering methods unreliable without dimensionality reduction."}
]'></div>

