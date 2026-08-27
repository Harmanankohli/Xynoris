---
title: Dimensionality Reduction
tags:
  - ml-fundamentals
  - unsupervised-learning
  - dimensionality-reduction
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Dimensionality Reduction

## TL;DR

High-dimensional data (an image with 10,000 pixels, a word embedding with 768 numbers) is hard to visualize and often has lots of redundancy. **Dimensionality reduction** compresses this data into fewer numbers while keeping the important structure. **PCA** is the simplest: it finds the directions in which the data varies the most, then projects everything onto those directions. Think of it as finding the best 2D "shadow" of a 3D object. **t-SNE** and **UMAP** are better for visualization: they arrange data in 2D so that similar examples cluster together, though the exact distances between clusters are not meaningful. Use PCA for preprocessing; use t-SNE/UMAP for understanding and visualizing your data.

## Intuition

Think of a sculpture viewed from different angles. From the front it looks like a face; from the side, a silhouette; from above, just a blob. Dimensionality reduction is choosing the viewing angle that reveals the most information.

**PCA** is like finding the camera angle that captures the widest spread of the sculpture — it maximizes variance. It's a linear projection, so it's like flattening a 3D object onto a 2D wall.

**t-SNE** is like a local map-maker: it doesn't care about global distances, only about keeping nearby points nearby. It's excellent for seeing clusters but distorts global structure.

**UMAP** is like t-SNE's more disciplined cousin — it preserves both local and some global structure, runs faster, and has a stronger mathematical foundation (topology).

## How It Works

### PCA (Principal Component Analysis)

PCA is a linear, unsupervised technique that projects data onto the directions of maximum variance.

1. **Center** the data (subtract the mean).
2. Compute the **covariance matrix** $\Sigma = \frac{1}{n-1} X^T X$.
3. Compute the **eigenvectors** (principal components) and **eigenvalues** (variance explained).
4. Sort eigenvectors by decreasing eigenvalue.
5. Project onto the top $d$ eigenvectors: $Z = X W_d$.

PCA assumes that directions of maximum variance are the most informative. It's equivalent to finding the best rank-$d$ approximation to the data in the least-squares sense (Eckart–Young theorem).

**Choosing $d$**: plot the **cumulative explained variance** and pick $d$ where it crosses a threshold (e.g., 95%).

### t-SNE (t-distributed Stochastic Neighbor Embedding)

t-SNE is a nonlinear method designed for visualization (typically 2D or 3D).

1. In the **high-dimensional space**, compute pairwise similarities using a Gaussian kernel:

$$p_{j|i} = \frac{\exp(-\|x_i - x_j\|^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-\|x_i - x_k\|^2 / 2\sigma_i^2)}$$


   ???+ eli5 "🧸 Explain Like I'm 5"
       **p_{j|i}** is the 'affinity' between points **xᵢ** and **xⱼ** in the original high-D space — how likely you'd pick **j** as **i**'s neighbor. Nearby points get high affinity via the Gaussian **exp(−‖xᵢ−xⱼ‖²/2σᵢ²)**; far-away points get near-zero. The bandwidth **σᵢ** is tuned per point by the perplexity parameter: wider **σᵢ** for sparse regions (few neighbors), tighter for dense ones. Dividing by the sum normalizes so all affinities from point **i** add to 1.

   Symmetrize: $p_{ij} = (p_{j|i} + p_{i|j}) / 2n$.

2. In the **low-dimensional space**, compute similarities using a Student t-distribution (1 degree of freedom, i.e., Cauchy):

$$q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k \neq l} (1 + \|y_k - y_l\|^2)^{-1}}$$


   ???+ eli5 "🧸 Explain Like I'm 5"
       **qᵢⱼ** is the affinity between embedded points **yᵢ** and **yⱼ** in the 2D (or 3D) layout. The Student t-distribution **(1 + ‖yᵢ−yⱼ‖²)^{-1}** has heavier tails than a Gaussian: moderate distances in high-D can map to larger distances in low-D without penalty. This prevents the 'crowding problem' — without the heavy tail, the algorithm would crush many points into the same spot just to preserve all pairwise distances, making the visualization unreadable.

3. Minimize the **KL divergence** $KL(P \| Q)$ via gradient descent.

The heavy-tailed t-distribution in low-D prevents the "crowding problem" — without it, points would crush together.

### UMAP (Uniform Manifold Approximation and Projection)

UMAP builds a topological representation (fuzzy simplicial set) of the data:

1. Construct a **weighted k-nearest neighbor graph** in high dimensions, with edge weights based on local distance scaling.
2. Optimize a low-dimensional embedding that preserves this graph structure using a cross-entropy loss.

UMAP's theoretical foundation is rooted in Riemannian geometry and algebraic topology, but at a practical level it behaves like a faster, more globally-aware t-SNE.

```mermaid
graph TD
    A[High-Dimensional Data] --> B{Goal?}
    B -->|Interpretable features| C[PCA]
    B -->|Visualization / clusters| D{Speed matters?}
    D -->|Yes| E[UMAP]
    D -->|No| F[t-SNE]
    C --> G[Linear projection, preserves global variance]
    E --> H[Nonlinear, preserves local + some global structure]
    F --> I[Nonlinear, preserves local neighborhoods]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Math & Code

=== "Math"

    ### PCA: Covariance and Projection

    PCA finds eigenvectors of the covariance matrix — directions that maximize captured variance:

    $$\Sigma = \frac{1}{n-1} X^T X, \quad \Sigma w = \lambda w$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **Σ = X^T X / (n−1)** measures how much every pair of features varies together — a large off-diagonal entry means two features move in sync. The eigenvector equation **Σw = λw** finds directions **w** in feature space that the data 'stretches along' without rotating. The eigenvalue **λ** tells you how much variance lives along that direction — bigger **λ** means more information, so you keep the eigenvectors with the largest **λ** values.

    - $X$: centered data matrix ($n \times d$)
    - $\Sigma$: covariance matrix ($d \times d$)
    - $w$: eigenvector (principal component direction)
    - $\lambda$: eigenvalue (variance captured along $w$)

    Projection onto top $d$ components:

    $$Z = X W_d$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **Z = X W_d** projects all **n** data points onto the top **d'** principal components. Each column of **W_d** is an eigenvector — a new axis in the compressed space. Multiplying **X** by **W_d** rotates the data into this new coordinate system, keeping the directions of greatest variance and discarding the rest. The result **Z** has far fewer dimensions than **X** but retains as much information as possible.

    - $W_d$: matrix whose columns are the top $d$ eigenvectors ($d \times d'$, where $d' < d$)
    - $Z$: reduced data ($n \times d'$)

    The number of components to keep depends on how much variance you want to retain.

    ### Variance Explained

    Each component's eigenvalue as a fraction of the total tells you how much variance it captures:

    $$\text{Explained Variance Ratio}_i = \frac{\lambda_i}{\sum_{j=1}^{d} \lambda_j}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Each principal component's eigenvalue **λᵢ** tells you the raw variance it captures. Dividing by the total **Σ λⱼ** converts it into a fraction — the proportion of all variance explained by component **i**. Plotting the cumulative version and reading off where it first crosses 95% (or wherever you set the threshold) tells you exactly how many components **d'** to keep without discarding important information.

    The cumulative explained variance plot helps choose $d'$ — look for the elbow where adding more components yields diminishing returns.

    ### t-SNE: Perplexity

    Perplexity sets the effective number of neighbors for each point by tuning the Gaussian bandwidth:

    $$\text{Perp}(P_i) = 2^{H(P_i)}, \quad H(P_i) = -\sum_j p_{j|i} \log_2 p_{j|i}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Perplexity is the effective number of neighbors each point 'cares about.' The entropy **H(Pᵢ) = −Σ p_{j|i} log₂ p_{j|i}** measures how spread the neighborhood probability is: if all weight concentrates on one neighbor, entropy is 0; if spread equally across many, entropy is high. Setting **Perp(Pᵢ) = 2^{H(Pᵢ)}** converts that entropy into a neighbor count. A higher perplexity means each point considers more neighbors — good for large datasets with global structure; lower perplexity reveals tight local clusters.

    Typical range: 5–50. It indirectly sets $\sigma_i$ for each point.

    ### t-SNE: KL Divergence Objective

    t-SNE minimizes the KL divergence between high-dimensional and low-dimensional similarity distributions:

    $$KL(P \| Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **KL(P‖Q)** measures how poorly the low-D layout **Q** represents the high-D structure **P**. Each term **pᵢⱼ log(pᵢⱼ/qᵢⱼ)** is large when two points are close in high-D (**pᵢⱼ** large) but far in low-D (**qᵢⱼ** small). The asymmetry means t-SNE is severely penalized for splitting neighbors apart but only mildly penalized for placing distant points too close — which is why t-SNE faithfully preserves local neighborhoods at the expense of global distances.

    This is asymmetric: it penalizes placing far-apart high-D points close in low-D (via the $p_{ij} \log(p_{ij}/q_{ij})$ term) more heavily than the reverse.

    ### UMAP: Cross-Entropy Loss

    UMAP optimizes a cross-entropy loss between the high-dimensional graph weights and the low-dimensional similarities.

    $$\text{CE} = \sum_{(i,j)} \left[ w_{ij} \log \frac{w_{ij}}{q_{ij}} + (1 - w_{ij}) \log \frac{1 - w_{ij}}{1 - q_{ij}} \right]$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        UMAP treats each edge in the high-D neighbor graph as a binary signal: **wᵢⱼ** is the probability that points **i** and **j** are connected (1 = close neighbors, 0 = strangers). **qᵢⱼ** is the corresponding similarity in the 2D embedding. The cross-entropy penalizes two failures: placing strangers too close (**wᵢⱼ ≈ 0** but **qᵢⱼ** large) and placing neighbors too far (**wᵢⱼ ≈ 1** but **qᵢⱼ** small). Minimizing the cross-entropy pulls connected pairs together and pushes unconnected pairs apart.

    - $w_{ij}$: edge weight in the high-D graph
    - $q_{ij}$: similarity in the low-D embedding (uses a logistic curve, not a t-distribution)

=== "Code"

    ### Scikit-Learn (PCA)

    ```python
    from sklearn.decomposition import PCA
    from sklearn.datasets import load_digits
    from sklearn.preprocessing import StandardScaler

    digits = load_digits()
    X = StandardScaler().fit_transform(digits.data)  # 64 dimensions

    # PCA to 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    print(f"Explained variance ratio: {pca.explained_variance_ratio_}")  # e.g., [0.12, 0.09]

    # Cumulative variance to choose d
    import numpy as np
    pca_full = PCA().fit(X)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    d_95 = np.argmax(cumvar >= 0.95) + 1
    print(f"Components for 95% variance: {d_95}")
    ```

    ### t-SNE and UMAP

    ```python
    from sklearn.manifold import TSNE

    # t-SNE (sklearn)
    tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=42)
    X_tsne = tsne.fit_transform(X)

    # UMAP (requires: pip install umap-learn)
    import umap
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    X_umap = reducer.fit_transform(X)
    ```

    ### From Scratch (PCA)

    ```python
    import numpy as np

    def pca(X, n_components):
        """PCA via eigendecomposition of the covariance matrix."""
        # Center
        mean = X.mean(axis=0)
        X_centered = X - mean

        # Covariance matrix
        cov = np.cov(X_centered, rowvar=False)  # (d, d)

        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # Sort by decreasing eigenvalue
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Project
        W = eigenvectors[:, :n_components]
        Z = X_centered @ W

        explained_var_ratio = eigenvalues[:n_components] / eigenvalues.sum()
        return Z, explained_var_ratio

    Z, var_ratio = pca(X, n_components=2)
    ```

    ### From Scratch (PCA via SVD — numerically preferred)

    ```python
    import numpy as np

    def pca_svd(X, n_components):
        """PCA via SVD — more numerically stable than eigendecomposition."""
        X_centered = X - X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        Z = U[:, :n_components] * S[:n_components]  # = X_centered @ Vt[:n_components].T
        explained_var_ratio = (S[:n_components] ** 2) / (S ** 2).sum()
        return Z, explained_var_ratio
    ```

## Interview Angle

**What interviewers ask:**
- "You have a dataset with 500 features. What do you do?" → PCA for dimensionality reduction, check explained variance to choose components.
- "When would you use t-SNE over PCA?" → t-SNE for visualization and cluster discovery; PCA for preprocessing before modeling (interpretable, invertible, fast).
- "Why can't you use t-SNE for feature engineering?" → t-SNE doesn't produce a reusable transform; you can't apply the same mapping to new data. It's also non-deterministic and distorts global distances.

**What they look for:**
- You understand PCA is a linear method — it fails when the manifold is curved (e.g., Swiss roll).
- You know t-SNE's pitfalls: different runs give different results, cluster sizes and distances are meaningless, and you must tune perplexity.
- You can explain that PCA and t-SNE serve different purposes and are not interchangeable.

## Common Follow-Up Questions

1. **"What's the relationship between PCA and SVD?"**
   PCA on centered data is equivalent to computing the SVD of $X$. The right singular vectors are the principal components, and the singular values squared (divided by $n-1$) are the eigenvalues of the covariance matrix.

2. **"Why is t-SNE non-deterministic?"**
   The low-dimensional embedding is initialized randomly (unless you use `init="pca"`). The optimization landscape has many local minima, so different runs converge to different embeddings.

3. **"Why is UMAP faster than t-SNE?"**
   t-SNE computes all pairwise similarities (or uses approximate nearest neighbors with Barnes-Hut). UMAP constructs a sparse k-NN graph and uses stochastic gradient descent with negative sampling, making it $O(n)$ in practice for sparse graphs.

4. **"Can PCA be used for denoising?"**
   Yes. Project onto the top $k$ components, then reconstruct: $\hat{X} = Z W_k^T + \mu$. This discards low-variance directions that often correspond to noise.

5. **"What is the curse of dimensionality and how does it affect these methods?"**
   In high dimensions, all pairwise distances concentrate around the same value, making distance-based methods unreliable. PCA helps by projecting onto lower dimensions where distances are more informative.

## Common Mistakes & Misconceptions

- **Using t-SNE distances to claim cluster separation.** t-SNE distances are not meaningful in an absolute sense. Clusters that appear far apart in a t-SNE plot might be close in the original space. Always validate with domain knowledge or quantitative metrics.
- **Not scaling before PCA.** PCA is variance-driven. A feature measured in thousands will dominate over one measured in fractions. Standardize first unless the raw variance is meaningful.
- **Picking PCA components by number instead of variance explained.** Saying "use 10 components" without checking cumulative variance is arbitrary. Let the variance curve guide you.
- **Applying t-SNE to new data.** t-SNE learns an embedding for the training set only. There is no `transform()` method — you'd need to re-run it on the combined dataset.
- **Assuming PCA removes multicollinearity for free.** PCA produces orthogonal components, so yes, multicollinearity is eliminated — but the components lose direct feature interpretability, which may matter for your application.
- **Running t-SNE with default perplexity on every dataset.** Perplexity should be tuned. For small datasets (< 100 points), use lower perplexity (5–10). For large datasets, 30–50 is typical.

## Connections

- **[Clustering](./clustering.md)** — Dimensionality reduction is often a preprocessing step before clustering to combat the curse of dimensionality.
- **[Feature Selection](../feature-engineering/feature-selection.md)** — PCA creates new features; feature selection picks existing ones. Both reduce dimensionality but with different tradeoffs (interpretability vs. variance captured).
- **[Feature Transformation](../feature-engineering/feature-transformation.md)** — PCA is a linear transformation; understanding scaling, centering, and other transforms is prerequisite knowledge.
- **[Linear Regression](../supervised-learning/linear-regression.md)** — PCA regression (PCR) uses PCA components as regressors to handle multicollinearity.
- **[Eigendecomposition](../../math-foundations/linear-algebra/eigendecomposition.md)** — PCA is eigendecomposition of the covariance matrix; eigenvalues = variance explained.
- **[Singular Value Decomposition](../../math-foundations/linear-algebra/svd.md)** — PCA can be computed via SVD of the centered data matrix.

## Where to go next

- Continue your journey with [Feature Selection](../feature-engineering/feature-selection.md)
- Explore [Clustering with Reduced Dimensions](./clustering.md)

## Walkthrough

???+ example "Step 1: 4D dataset, reduce to 2D"
    
    Iris-like dataset: **m = 150** flowers, **n = 4** features (sepal length, sepal width, petal length, petal width).
    
    Data matrix $X$ has 150 rows (samples) and 4 columns (features). First center the data by subtracting the mean:
    
    $$\bar{\mathbf{x}} = [5.84, 3.05, 3.76, 1.20]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Compute covariance matrix $\Sigma = \frac{1}{149} \sum_{i=1}^{150} (\mathbf{x}^{(i)} - \bar{\mathbf{x}})(\mathbf{x}^{(i)} - \bar{\mathbf{x}})^T$
    
    $$\Sigma = \begin{bmatrix} 0.68 & -0.04 & 1.27 & 0.52 \\ -0.04 & 0.19 & -0.33 & -0.12 \\ 1.27 & -0.33 & 3.10 & 1.29 \\ 0.52 & -0.12 & 1.29 & 0.58 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


??? example "Step 2: Eigendecomposition of covariance"
    
    Solve $\det(\Sigma - \lambda I) = 0$ for eigenvalues $\lambda$.
    
    Eigenvalues:

    $$\lambda = [4.22, 0.24, 0.08, 0.01]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Explained variance ratio:

    $$\text{PC1}: \frac{4.22}{4.55} = 92.7\%, \quad \text{PC2}: \frac{0.24}{4.55} = 5.3\%$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    First 2 PCs capture **98.0%** of total variance.
    
    Corresponding eigenvectors (principal components):

    $$\mathbf{v}_1 = [0.36, -0.08, 0.86, 0.36]^T, \quad \mathbf{v}_2 = [-0.66, -0.73, 0.18, 0.08]^T$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


??? example "Step 3: Project data to 2D"
    
    Projection matrix $W_2 = [\mathbf{v}_1, \mathbf{v}_2]$ (4 rows × 2 columns — one column per principal component).
    
    $$Z = X_{\text{centered}} \cdot W_2 \in \mathbb{R}^{150 \times 2}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    First 5 projected points:
    ```text
    Sample 1: Z = [-2.68,  0.32]  (setosa)
    Sample 2: Z = [-2.72, -0.19]  (setosa)
    Sample 3: Z = [ 0.84, -0.23]  (versicolor)
    Sample 4: Z = [ 1.43, -0.41]  (versicolor)
    Sample 5: Z = [ 3.12,  0.15]  (virginica)
    ```
    
    Three species become well-separated in 2D space.

??? example "Step 4: Reconstruction error"
    
    Reconstruct: $\hat{X} = Z W_2^T + \bar{\mathbf{x}}$.
    
    Reconstruction error (mean squared):

    $$\text{MSE} = \frac{1}{150 \times 4} \sum_{i=1}^{150} \|\mathbf{x}^{(i)} - \hat{\mathbf{x}}^{(i)}\|^2 = 0.02$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Since we kept 98% of variance, the reconstruction is very close to the original.
    
    If we kept only PC1 (92.7%): MSE = 0.07 — still reasonable for many use cases.

??? example "Step 5: Comparison with t-SNE"
    
    t-SNE on same data (perplexity = 30, 1,000 iterations):
    
    | Method | Time (ms) | Preserves Global Structure | Has Transform |
    |--------|-----------|--------------------------|---------------|
    | PCA | 2.1 | Yes | Yes |
    | t-SNE | 1,240 | No | No |
    
    PCA is **590× faster** and provides a reusable projection matrix.
    t-SNE reveals non-linear structure but cannot embed new points.


## Walkthrough

???+ example "Step 1: 4D dataset, reduce to 2D"
    
    Iris-like dataset: **m = 150** flowers, **n = 4** features (sepal length, sepal width, petal length, petal width).
    
    Data matrix $X$ has 150 rows (samples) and 4 columns (features). First center the data by subtracting the mean:
    
    $$\bar{\mathbf{x}} = [5.84, 3.05, 3.76, 1.20]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Compute covariance matrix $\Sigma = \frac{1}{149} \sum_{i=1}^{150} (\mathbf{x}^{(i)} - \bar{\mathbf{x}})(\mathbf{x}^{(i)} - \bar{\mathbf{x}})^T$
    
    $$\Sigma = \begin{bmatrix} 0.68 & -0.04 & 1.27 & 0.52 \\ -0.04 & 0.19 & -0.33 & -0.12 \\ 1.27 & -0.33 & 3.10 & 1.29 \\ 0.52 & -0.12 & 1.29 & 0.58 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


??? example "Step 2: Eigendecomposition of covariance"
    
    Solve $\det(\Sigma - \lambda I) = 0$ for eigenvalues $\lambda$.
    
    Eigenvalues:

    $$\lambda = [4.22, 0.24, 0.08, 0.01]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Explained variance ratio:

    $$\text{PC1}: \frac{4.22}{4.55} = 92.7\%, \quad \text{PC2}: \frac{0.24}{4.55} = 5.3\%$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    First 2 PCs capture **98.0%** of total variance.
    
    Corresponding eigenvectors (principal components):

    $$\mathbf{v}_1 = [0.36, -0.08, 0.86, 0.36]^T, \quad \mathbf{v}_2 = [-0.66, -0.73, 0.18, 0.08]^T$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


??? example "Step 3: Project data to 2D"
    
    Projection matrix $W_2 = [\mathbf{v}_1, \mathbf{v}_2]$ (4 rows × 2 columns — one column per principal component).
    
    $$Z = X_{\text{centered}} \cdot W_2 \in \mathbb{R}^{150 \times 2}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    First 5 projected points:
    ```text
    Sample 1: Z = [-2.68,  0.32]  (setosa)
    Sample 2: Z = [-2.72, -0.19]  (setosa)
    Sample 3: Z = [ 0.84, -0.23]  (versicolor)
    Sample 4: Z = [ 1.43, -0.41]  (versicolor)
    Sample 5: Z = [ 3.12,  0.15]  (virginica)
    ```
    
    Three species become well-separated in 2D space.

??? example "Step 4: Reconstruction error"
    
    Reconstruct: $\hat{X} = Z W_2^T + \bar{\mathbf{x}}$.
    
    Reconstruction error (mean squared):

    $$\text{MSE} = \frac{1}{150 \times 4} \sum_{i=1}^{150} \|\mathbf{x}^{(i)} - \hat{\mathbf{x}}^{(i)}\|^2 = 0.02$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Since we kept 98% of variance, the reconstruction is very close to the original.
    
    If we kept only PC1 (92.7%): MSE = 0.07 — still reasonable for many use cases.

??? example "Step 5: Comparison with t-SNE"
    
    t-SNE on same data (perplexity = 30, 1,000 iterations):
    
    | Method | Time (ms) | Preserves Global Structure | Has Transform |
    |--------|-----------|--------------------------|---------------|
    | PCA | 2.1 | Yes | Yes |
    | t-SNE | 1,240 | No | No |
    
    PCA is **590× faster** and provides a reusable projection matrix.
    t-SNE reveals non-linear structure but cannot embed new points.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does PCA maximize, and what mathematical operation does it perform?", "options": ["It maximizes the separation between classes using eigendecomposition of the between-class scatter matrix", "It maximizes variance by finding eigenvectors of the covariance matrix, projecting data onto the directions of greatest spread", "It minimizes reconstruction error using gradient descent", "It maximizes mutual information between features using SVD"], "correct": 1, "explanation": "PCA centers the data, computes the covariance matrix Σ = (1/(n-1)) X^T X, then finds its eigenvectors (principal components) and eigenvalues (variance explained). Projecting onto the top-d eigenvectors maximizes the captured variance, equivalent to finding the best rank-d approximation (Eckart-Young theorem)."}, {"question": "Why can&#39;t t-SNE be used as a preprocessing step for feature engineering the way PCA can?", "options": ["t-SNE is too slow for production use", "t-SNE learns an embedding for the training set only — there is no transform() method to map new data points, and it is non-deterministic", "t-SNE can only reduce to 2 dimensions, not arbitrary dimensions", "t-SNE requires labeled data while PCA does not"], "correct": 1, "explanation": "t-SNE optimizes an embedding for a fixed set of points by minimizing KL divergence. It has no explicit mapping function, so new data cannot be projected without re-running the entire algorithm. PCA, by contrast, produces a projection matrix that can be applied to any new data."}, {"question": "What is the curse of dimensionality and how does it affect clustering?", "options": ["More dimensions always improve clustering accuracy", "In high dimensions, all pairwise distances converge to similar values, making distance-based methods unreliable — dimensionality reduction is often needed first", "The curse of dimensionality only affects linear models, not clustering", "Having more features than samples always causes the curse of dimensionality"], "correct": 1, "explanation": "As dimensionality increases, the ratio of the distance to the nearest and farthest neighbors converges to 1 for all points. This means distance metrics become uninformative, undermining algorithms like K-Means and DBSCAN. PCA or UMAP can project data to lower dimensions where distances are meaningful."}, {"question": "Why does t-SNE use a Student t-distribution (heavy-tailed) in the low-dimensional space instead of a Gaussian?", "options": ["The t-distribution is computationally cheaper to evaluate", "The heavy tails prevent the crowding problem — without them, moderate-distance points in high-D would crush together in low-D because there isn&#39;t enough room", "The t-distribution ensures the KL divergence is symmetric", "The Gaussian distribution cannot be used with gradient descent optimization"], "correct": 1, "explanation": "In low-dimensional space, there isn&#39;t enough room to faithfully represent all pairwise distances from high-D. The heavy-tailed t-distribution allows moderate-distance points in high-D to be placed farther apart in low-D, preventing them from all crowding into the same region."}, {"question": "What is the relationship between PCA and SVD?", "options": ["PCA and SVD are completely unrelated techniques", "PCA on centered data is equivalent to computing the SVD of X — the right singular vectors are the principal components, and singular values squared (divided by n-1) are the eigenvalues", "SVD is a special case of PCA that only works for square matrices", "PCA uses eigendecomposition while SVD uses gradient descent"], "correct": 1, "explanation": "For centered data X, SVD gives X = UΣV^T. The columns of V are the principal components (eigenvectors of X^TX), and the singular values relate to eigenvalues by λ_i = s_i²/(n-1). SVD is often preferred numerically since it avoids explicitly forming the covariance matrix."}]'></div>

<div class="flashcard-deck" data-deck-id="dimensionality-reduction" data-cards='[
  {"front": "What does PCA maximize and how does it achieve this?", "back": "It maximizes variance by finding eigenvectors of the covariance matrix and projecting data onto the directions of greatest spread (principal components)."},
  {"front": "Why can t-SNE not be used as a preprocessing step for new data?", "back": "t-SNE learns an embedding for the training set only with no transform method. It cannot map new data points and is non-deterministic across runs."},
  {"front": "What is the curse of dimensionality and how does PCA help?", "back": "In high dimensions, all pairwise distances converge to similar values. PCA projects onto lower dimensions where distances are more informative."},
  {"front": "How does UMAP differ from t-SNE?", "back": "UMAP preserves both local and some global structure, runs faster via a sparse k-NN graph and SGD, and has a stronger mathematical foundation in topology."},
  {"front": "How do you choose the number of components in PCA?", "back": "Plot cumulative explained variance from eigenvalues and pick d where it crosses a threshold such as 95%."},
  {"front": "Why must you scale features before PCA?", "back": "PCA is variance-driven. A feature measured in thousands dominates one measured in fractions. Standardize unless the raw variance is meaningful."},
  {"front": "What is the relationship between PCA and SVD?", "back": "PCA on centered data is equivalent to computing the SVD of X. The right singular vectors are the principal components, and singular values squared are the eigenvalues."}
]'></div>

