---
title: "PCA from Scratch"
tags:
  - coding
  - implement-from-scratch
  - pca
  - dimensionality-reduction
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# PCA from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Probabilistic Foundations](../../ml-fundamentals/probabilistic-foundations.md)

## TL;DR

Principal Component Analysis projects data onto the directions of maximum variance. We implement it two ways — eigendecomposition of the covariance matrix and SVD of the centered data — explain why SVD is numerically preferred, and verify against sklearn.

## What PCA Must Do

```text
1. Center the data (subtract mean)
2. Find the top-k directions of maximum variance
3. Project data onto those directions
4. (Optional) compute explained variance ratio
```

=== "Full Implementation"

    ```python
    import numpy as np
    
    
    class PCA:
        """
        Principal Component Analysis via eigendecomposition or SVD.
    
        Parameters
        ----------
        n_components : int
            Number of principal components to keep.
        method : str
            'eig' for eigendecomposition of covariance matrix,
            'svd' for SVD of centered data (preferred).
        """
    
        def __init__(self, n_components: int, method: str = "svd"):
            assert method in ("eig", "svd"), f"Unknown method: {method}"
            self.n_components = n_components
            self.method = method
            self.mean_ = None
            self.components_ = None       # (n_components, n_features)
            self.eigenvalues_ = None      # (n_components,)
            self.explained_variance_ratio_ = None
    
        def fit(self, X: np.ndarray) -> "PCA":
            """
            Fit PCA on training data.
    
            Parameters
            ----------
            X : np.ndarray of shape (n_samples, n_features)
    
            Returns
            -------
            self
            """
            n_samples, n_features = X.shape
            assert self.n_components <= min(n_samples, n_features), (
                f"n_components={self.n_components} exceeds "
                f"min(n_samples, n_features)={min(n_samples, n_features)}"
            )
    
            # Step 1: Center the data
            self.mean_ = X.mean(axis=0)
            X_centered = X - self.mean_
    
            if self.method == "eig":
                self._fit_eig(X_centered, n_samples)
            else:
                self._fit_svd(X_centered)
    
            # Compute explained variance ratio
            total_var = self.eigenvalues_.sum()
            self.explained_variance_ratio_ = self.eigenvalues_ / total_var
    
            return self
    
        def _fit_eig(self, X_centered: np.ndarray, n_samples: int):
            """
            Fit via eigendecomposition of the covariance matrix.
    
            Cov = X^T X / (n - 1)
            Eigenvectors of Cov are the principal directions.
            """
            # Compute covariance matrix: (n_features, n_features)
            cov = (X_centered.T @ X_centered) / (n_samples - 1)
    
            # Eigendecomposition
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
    
            # eigh returns eigenvalues in ascending order — reverse for top-k
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
    
            # Take top-k components (columns → rows for components_)
            self.eigenvalues_ = eigenvalues[: self.n_components]
            self.components_ = eigenvectors[:, : self.n_components].T
    
        def _fit_svd(self, X_centered: np.ndarray):
            """
            Fit via SVD of the centered data matrix.
    
            X_centered = U @ diag(S) @ V^T
            Singular values: S_i = sqrt((n-1) * eigenvalue_i)
            Principal directions: rows of V^T (= V in numpy's return)
            """
            # Full SVD — we only need the first k components
            U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    
            # Eigenvalues from singular values: λ_i = S_i^2 / (n - 1)
            n_samples = X_centered.shape[0]
            eigenvalues = (S ** 2) / (n_samples - 1)
    
            self.eigenvalues_ = eigenvalues[: self.n_components]
            self.components_ = Vt[: self.n_components]
    
        def transform(self, X: np.ndarray) -> np.ndarray:
            """
            Project X onto the principal components.
    
            Parameters
            ----------
            X : np.ndarray of shape (n_samples, n_features)
    
            Returns
            -------
            X_proj : np.ndarray of shape (n_samples, n_components)
            """
            X_centered = X - self.mean_
            return X_centered @ self.components_.T
    
        def fit_transform(self, X: np.ndarray) -> np.ndarray:
            """Fit and transform in one step."""
            self.fit(X)
            return self.transform(X)
    
        def inverse_transform(self, X_proj: np.ndarray) -> np.ndarray:
            """
            Reconstruct data from projected representation.
    
            Parameters
            ----------
            X_proj : np.ndarray of shape (n_samples, n_components)
    
            Returns
            -------
            X_reconstructed : np.ndarray of shape (n_samples, n_features)
            """
            return (X_proj @ self.components_) + self.mean_
    
    
    class PCAWhitening(PCA):
        """
        PCA with whitening: decorrelates and normalizes each component
        to unit variance.
    
        After whitening, each feature has mean 0 and variance 1,
        and all features are uncorrelated.
        """
    
        def transform(self, X: np.ndarray) -> np.ndarray:
            """
            Project and whiten: divide each component by sqrt(eigenvalue).
    
            X_white = X_proj @ diag(1 / sqrt(λ))
            """
            X_proj = super().transform(X)
            # Avoid division by zero for degenerate components
            scale = np.where(self.eigenvalues_ > 1e-10,
                             1.0 / np.sqrt(self.eigenvalues_), 0.0)
            return X_proj * scale
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_pca_eig_vs_svd():
        """Both methods should produce equivalent results."""
        np.random.seed(42)
        X = np.random.randn(200, 10)
    
        pca_eig = PCA(n_components=3, method="eig").fit(X)
        pca_svd = PCA(n_components=3, method="svd").fit(X)
    
        # Eigenvalues should match
        np.testing.assert_allclose(
            pca_eig.eigenvalues_, pca_svd.eigenvalues_, atol=1e-10
        )
    
        # Components may differ by sign (eigenvectors are unique up to sign)
        for i in range(3):
            diff = np.abs(np.abs(pca_eig.components_[i] @ pca_svd.components_[i]))
            assert diff > 0.999, f"Component {i} direction mismatch: dot={diff}"
    
        # Transformed data should match up to sign flip
        X_eig = pca_eig.transform(X)
        X_svd = pca_svd.transform(X)
        for i in range(3):
            corr = np.abs(np.corrcoef(X_eig[:, i], X_svd[:, i])[0, 1])
            assert corr > 0.999, f"Component {i} correlation: {corr}"
    
        print("PASS: eig vs svd")
    
    
    def test_against_sklearn():
        """Verify our implementation matches sklearn."""
        from sklearn.decomposition import PCA as SklearnPCA
    
        np.random.seed(42)
        X = np.random.randn(100, 5)
    
        our_pca = PCA(n_components=2, method="svd").fit(X)
        sk_pca = SklearnPCA(n_components=2).fit(X)
    
        # Explained variance should match
        np.testing.assert_allclose(
            our_pca.explained_variance_ratio_,
            sk_pca.explained_variance_ratio_,
            atol=1e-10,
        )
    
        # Transformed data should match up to sign
        our_proj = our_pca.transform(X)
        sk_proj = sk_pca.transform(X)
        for i in range(2):
            corr = np.abs(np.corrcoef(our_proj[:, i], sk_proj[:, i])[0, 1])
            assert corr > 0.999, f"Component {i} sklearn correlation: {corr}"
    
        print("PASS: sklearn comparison")
    
    
    def test_inverse_transform():
        """Reconstruction from all components should recover original data."""
        np.random.seed(42)
        X = np.random.randn(50, 5)
    
        pca = PCA(n_components=5, method="svd").fit(X)
        X_proj = pca.transform(X)
        X_recon = pca.inverse_transform(X_proj)
    
        np.testing.assert_allclose(X, X_recon, atol=1e-10)
        print("PASS: inverse_transform")
    
    
    def test_explained_variance_sums_to_one():
        """All components together should explain 100% of variance."""
        np.random.seed(42)
        X = np.random.randn(100, 8)
    
        pca = PCA(n_components=8, method="svd").fit(X)
        ratio_sum = pca.explained_variance_ratio_.sum()
        np.testing.assert_allclose(ratio_sum, 1.0, atol=1e-10)
        print("PASS: explained variance sums to 1")
    
    
    def test_whitening():
        """Whitened data should have unit variance per feature."""
        np.random.seed(42)
        X = np.random.randn(500, 5) @ np.random.randn(5, 3)  # rank-3 data
    
        pca_w = PCAWhitening(n_components=3, method="svd").fit(X)
        X_white = pca_w.transform(X)
    
        # Each whitened feature should have variance ≈ 1
        variances = X_white.var(axis=0)
        np.testing.assert_allclose(variances, 1.0, atol=0.1)
        print(f"PASS: whitening (variances={variances})")
    
    
    def test_centering_pitfall():
        """
        Demonstrate that PCA without centering gives wrong results.
        """
        np.random.seed(42)
        X = np.random.randn(100, 3) + 100  # shifted data
    
        # Correct: center first
        pca_correct = PCA(n_components=2, method="svd").fit(X)
        # Wrong: don't center (we'll do this manually)
        X_wrong = X.copy()
        cov_wrong = (X_wrong.T @ X_wrong) / (len(X_wrong) - 1)
        eigenvalues_wrong = np.linalg.eigvalsh(cov_wrong)[::-1]
    
        # The wrong eigenvalues will be inflated by the mean offset
        assert eigenvalues_wrong[0] > pca_correct.eigenvalues_[0] * 10, (
            "Centering pitfall: uncentered eigenvalues are much larger"
        )
        print("PASS: centering pitfall demonstration")
    
    
    if __name__ == "__main__":
        test_pca_eig_vs_svd()
        test_against_sklearn()
        test_inverse_transform()
        test_explained_variance_sums_to_one()
        test_whitening()
        test_centering_pitfall()
        print("\nAll PCA tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. Centering

    PCA finds directions of maximum variance. If the data isn't centered, the "variance" includes the squared mean, which shifts the principal directions toward the origin rather than capturing the true spread. Always subtract the mean computed from the training set; apply the same mean during transform.

    ???+ eli5 "🧸 Explain Like I'm 5"
        PCA hunts for the directions where your data spreads out the most, and it must first move the data so its average sits at the origin. If you skip that, the spread gets contaminated by how far the whole dataset happened to be from zero to begin with. Subtracting the mean **μ** recenters every point around the data's true middle. Now each measurement describes real variation — how far a point strays from the center — instead of where the data happened to be located. Skipping this step is the single most common PCA bug.

    ```python
    def test_centering_pitfall():
        """
        Demonstrate that PCA without centering gives wrong results.
        """
        np.random.seed(42)
        X = np.random.randn(100, 3) + 100  # shifted data
        # Correct: center first
        pca_correct = PCA(n_components=2, method="svd").fit(X)
        # Wrong: don't center (we'll do this manually)
        X_wrong = X.copy()
        cov_wrong = (X_wrong.T @ X_wrong) / (len(X_wrong) - 1)
        eigenvalues_wrong = np.linalg.eigvalsh(cov_wrong)[::-1]
        # The wrong eigenvalues will be inflated by the mean offset
        assert eigenvalues_wrong[0] > pca_correct.eigenvalues_[0] * 10, (
            "Centering pitfall: uncentered eigenvalues are much larger"
        )
        print("PASS: centering pitfall demonstration")
    if __name__ == "__main__":
        test_pca_eig_vs_svd()
        test_against_sklearn()
        test_inverse_transform()
        test_explained_variance_sums_to_one()
        test_whitening()
        test_centering_pitfall()
        print("\nAll PCA tests passed!")
    ```

    ### 2. Eigendecomposition Method

    The covariance matrix $\text{Cov} = \frac{1}{n-1} X^T X$ is symmetric positive semi-definite. Its eigenvectors are the principal directions, and its eigenvalues are the variances along those directions. `np.linalg.eigh` exploits symmetry for numerical stability and returns eigenvalues in ascending order — we reverse to get the largest first.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A covariance matrix **Cov** is a compact summary of how your data stretches along every pair of directions. Its **eigenvectors** are the special directions where that stretch is pure — the data only spreads, never shears diagonally. The matching **eigenvalues** tell you how much spread happens along each such direction. The largest eigenvalue therefore flags the axis of maximum variance, which becomes the first principal component. Sorting the eigenvalues from biggest to smallest and keeping the top **k** gives you the compressed representation.

    ```python
        def _fit_eig(self, X_centered: np.ndarray, n_samples: int):
            """
            Fit via eigendecomposition of the covariance matrix.
            Cov = X^T X / (n - 1)
            Eigenvectors of Cov are the principal directions.
            """
            # Compute covariance matrix: (n_features, n_features)
            cov = (X_centered.T @ X_centered) / (n_samples - 1)
            # Eigendecomposition
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            # eigh returns eigenvalues in ascending order — reverse for top-k
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
            # Take top-k components (columns → rows for components_)
            self.eigenvalues_ = eigenvalues[: self.n_components]
            self.components_ = eigenvectors[:, : self.n_components].T
    ```

    ### 3. SVD Method

    The SVD of the centered data $X = U \Sigma V^T$ gives us:
    - Columns of $V$ = principal directions (same as eigenvectors of $X^T X$)
    - Singular values $\sigma_i$ relate to eigenvalues: $\lambda_i = \sigma_i^2 / (n-1)$

    SVD avoids forming the $d \times d$ covariance matrix explicitly, which matters when $d$ is large.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **SVD** skips building the big covariance matrix and breaks the centered data **X** straight into three pieces: **U** (how samples relate to components), **Σ** (how important each component is), and **V^T** (the component directions). The singular values in **Σ** connect to eigenvalues through **λ_i = σ_i² / (n−1)**. Working on **X** directly avoids forming **X^T X**, which would square the matrix's numerical fragility and amplify rounding errors. For large or high-dimensional data that difference is why SVD is the safer, faster choice.

    ```python
        def _fit_svd(self, X_centered: np.ndarray):
            """
            Fit via SVD of the centered data matrix.
            X_centered = U @ diag(S) @ V^T
            Singular values: S_i = sqrt((n-1) * eigenvalue_i)
            Principal directions: rows of V^T (= V in numpy's return)
            """
            # Full SVD — we only need the first k components
            U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
            # Eigenvalues from singular values: λ_i = S_i^2 / (n - 1)
            n_samples = X_centered.shape[0]
            eigenvalues = (S ** 2) / (n_samples - 1)
            self.eigenvalues_ = eigenvalues[: self.n_components]
            self.components_ = Vt[: self.n_components]
    ```

    ### 4. Why SVD Over Eigendecomposition

    | Concern | Eigendecomposition | SVD |
    |---------|-------------------|-----|
    | Numerical stability | Computes $X^T X$, squaring condition number | Works on $X$ directly |
    | Memory | Forms $d \times d$ matrix | No explicit covariance matrix |
    | Speed for $n < d$ | Eigendecomposition is $O(d^3)$ | Thin SVD is $O(nd^2)$ |
    | Speed for $n > d$ | Same $O(d^3)$ | Thin SVD is $O(n d^2)$ |

    The key insight: forming $X^T X$ squares the condition number. If $X$ has singular values spanning $10^{-4}$ to $10^4$, the covariance matrix spans $10^{-8}$ to $10^8$ — pushing near the limits of float32 precision. SVD avoids this squaring.

    ```python
        def _fit_svd(self, X_centered: np.ndarray):
            """
            Fit via SVD of the centered data matrix.
            X_centered = U @ diag(S) @ V^T
            Singular values: S_i = sqrt((n-1) * eigenvalue_i)
            Principal directions: rows of V^T (= V in numpy's return)
            """
            # Full SVD — we only need the first k components
            U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
            # Eigenvalues from singular values: λ_i = S_i^2 / (n - 1)
            n_samples = X_centered.shape[0]
            eigenvalues = (S ** 2) / (n_samples - 1)
            self.eigenvalues_ = eigenvalues[: self.n_components]
            self.components_ = Vt[: self.n_components]
    ```

    ### 5. Explained Variance Ratio

    The explained variance ratio tells you how much of the total variance each component captures:

    $$\text{ratio}_i = \frac{\lambda_i}{\sum_j \lambda_j}$$

    <!-- eli5-skip: explained in prose above -->

    This guides the choice of $k$: pick enough components to capture 95% or 99% of variance.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The **explained variance ratio** **ratio_i** answers one question: what fraction of the total spread lives along component *i*? You get it by dividing that component's eigenvalue **λ_i** by the sum of all eigenvalues **Σ λ_j**. Adding the ratios from the top down until they reach 95% or 99% tells you how many components **k** to keep. It is your compression dial: keep fewer and the data shrinks, but some signal is lost.

    ```python
    def test_explained_variance_sums_to_one():
        """All components together should explain 100% of variance."""
        np.random.seed(42)
        X = np.random.randn(100, 8)
        pca = PCA(n_components=8, method="svd").fit(X)
        ratio_sum = pca.explained_variance_ratio_.sum()
        np.testing.assert_allclose(ratio_sum, 1.0, atol=1e-10)
        print("PASS: explained variance sums to 1")
    ```

    ### 6. Whitening

    Standard PCA decorrelates the data but doesn't normalize the variance of each component. Whitening divides each projected feature by $\sqrt{\lambda_i}$, producing features with unit variance. This is useful before feeding into models sensitive to feature scales (e.g., k-means, neural networks).

    ```python
    def test_whitening():
        """Whitened data should have unit variance per feature."""
        np.random.seed(42)
        X = np.random.randn(500, 5) @ np.random.randn(5, 3)  # rank-3 data
        pca_w = PCAWhitening(n_components=3, method="svd").fit(X)
        X_white = pca_w.transform(X)
        # Each whitened feature should have variance ≈ 1
        variances = X_white.var(axis=0)
        np.testing.assert_allclose(variances, 1.0, atol=0.1)
        print(f"PASS: whitening (variances={variances})")
    ```
## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Centering | $O(nd)$ | $O(nd)$ |
| Covariance (eig method) | $O(nd^2 + d^3)$ | $O(d^2)$ |
| SVD (svd method) | $O(\min(n^2 d, n d^2))$ | $O(nd)$ |
| Transform | $O(ndk)$ | $O(nk)$ |

For $n > d$, both methods are $O(nd^2)$. SVD wins when $d$ is large (no $d^2$ storage) and when $n < d$ (thin SVD is cheaper).

## Variations

### Incremental PCA
For datasets that don't fit in memory, process data in batches and update the components incrementally using rank-1 updates to the SVD.

### Kernel PCA
Apply PCA in a kernel-induced feature space for nonlinear dimensionality reduction. Replace the covariance matrix with a kernel matrix $K_{ij} = k(x_i, x_j)$.

### Randomized SVD
For very large matrices, use randomized SVD (Halko et al., 2011) to approximate the top-$k$ components in $O(ndk)$ instead of $O(nd^2)$.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - PCA finds the directions of maximum variance via eigendecomposition of the covariance matrix or SVD of the centered data
    - SVD is preferred because it avoids forming the covariance matrix (squaring the condition number)
    - Always center the data first — failing to do so is the most common bug
    - Explained variance ratio guides the choice of k
    - Whitening normalizes each component to unit variance
    - PCA is a linear method; for nonlinear structure, use kernel PCA or autoencoders

**Common question phrasings:**

- "Implement PCA from scratch."
- "Why would you use SVD instead of eigendecomposition for PCA?"
- "How do you choose the number of components?"
- "What's the difference between PCA and whitening?"

## Common Bugs Candidates Introduce

- **Forgetting to center**: The most common bug. Uncentered PCA finds directions toward the origin, not the true variance directions.
- **Using the wrong SVD shape**: `full_matrices=True` returns $U$ of shape $(n, n)$ — wasteful. Use `full_matrices=False` for the economy/thin SVD.
- **Confusing components shape**: `components_` should be $(k, d)$ so that `X @ components_.T` gives $(n, k)$. Mixing up the transpose gives a shape error or wrong projection.
- **Eigenvalue ordering**: `np.linalg.eigh` returns ascending order. Forgetting to reverse gives the *smallest* variance directions.
- **Using `np.linalg.eig` instead of `eigh`**: The covariance matrix is symmetric — use `eigh` for guaranteed real eigenvalues and better numerical stability.
- **Off-by-one in eigenvalue conversion**: The relationship is $\lambda_i = \sigma_i^2 / (n-1)$, not $\sigma_i^2 / n$. Using $n$ biases the variance estimate.

## Connections

- **Prerequisite:** [Linear Regression](linear-regression.md) — both involve projections and least-squares
- **Related:** [K-Means](kmeans.md) — PCA is often used before k-means to reduce dimensionality
- **Next:** [Neural Network](neural-network.md) — PCA acts as a linear autoencoder

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is SVD preferred over eigendecomposition of the covariance matrix for computing PCA?", "options": ["SVD is always faster", "SVD avoids forming X^T X, which squares the condition number and can cause numerical instability", "Eigendecomposition cannot handle more than 100 features", "SVD produces more components than eigendecomposition"], "correct": 1, "explanation": "Forming the covariance matrix X^T X squares the singular values of X, effectively doubling the dynamic range. For data with singular values spanning 10^-4 to 10^4, the covariance matrix spans 10^-8 to 10^8, pushing near float32 limits. SVD works on X directly and avoids this squaring."}, {"question": "What happens if you forget to center the data before PCA?", "options": ["PCA still works correctly", "The principal directions are biased toward the origin, capturing the mean offset instead of true variance directions", "The eigenvalues become negative", "PCA automatically centers the data"], "correct": 1, "explanation": "Without centering, the covariance matrix includes the squared mean, which inflates variance along the direction of the mean vector. The first principal component points toward the origin rather than along the direction of maximum data spread."}, {"question": "In PCA whitening, what operation is applied after the standard PCA projection?", "options": ["Multiply each component by its eigenvalue", "Divide each component by the square root of its eigenvalue", "Subtract the mean of each component", "Apply softmax to the projected values"], "correct": 1, "explanation": "Whitening divides each projected feature by sqrt(λ_i), transforming the variance from λ_i to 1. This produces features with unit variance and zero correlation, which is useful for models sensitive to feature scales."}, {"question": "How do you choose the number of principal components k?", "options": ["Always use k = 2 for visualization", "Use as many as possible", "Pick the smallest k such that the cumulative explained variance ratio exceeds a threshold (e.g., 0.95)", "Set k equal to the number of samples"], "correct": 2, "explanation": "The explained variance ratio tells you how much information each component captures. Cumulative ratio lets you choose k to retain a desired fraction (e.g., 95%) of the total variance. This balances dimensionality reduction with information preservation."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

# Generate correlated 2D data
np.random.seed(42)
n = 100
mean = [0, 0]
cov = [[1, 0.8], [0.8, 1]]  # Strong positive correlation
X = np.random.multivariate_normal(mean, cov, n)

# Center the data
X_centered = X - np.mean(X, axis=0)

# Method 1: Eigendecomposition of covariance matrix
cov_matrix = np.cov(X_centered.T)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort by descending eigenvalue
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Method 2: SVD of centered data
U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
svd_eigenvalues = (S ** 2) / (n - 1)

# Project onto first principal component
X_projected = X_centered @ eigenvectors[:, 0]

print('Original data shape:', X.shape)
print('Projected data shape:', X_projected.shape)
print()
print('Eigenvalues (eigendecomposition):', np.round(eigenvalues, 4))
print('Eigenvalues (SVD):', np.round(svd_eigenvalues, 4))
print()
print('First principal component:', np.round(eigenvectors[:, 0], 4))
print('Explained variance ratio:', np.round(eigenvalues[0] / eigenvalues.sum(), 4))
print()
print('Correlation between methods:')
print('  Eigenvalues match:', np.allclose(eigenvalues, svd_eigenvalues))
print('  First PC norm:', np.round(np.linalg.norm(eigenvectors[:, 0]), 4))
"></div>

<div class="flashcard-deck" data-deck-id="pca" data-cards='[{"front": "Why is SVD preferred over eigendecomposition for PCA?", "back": "SVD avoids forming X^T X, which squares the condition number and amplifies numerical instability. SVD operates on X directly."}, {"front": "What happens if you forget to center data before PCA?", "back": "Principal directions are biased toward the origin, capturing the mean offset instead of true variance directions. This is the most common PCA bug."}, {"front": "What does whitening add beyond standard PCA projection?", "back": "Whitening divides each projected component by sqrt(eigenvalue), transforming each to unit variance while keeping them uncorrelated."}, {"front": "How do you choose the number of principal components k?", "back": "Pick the smallest k where the cumulative explained variance ratio exceeds a threshold such as 0.95 or 0.99."}, {"front": "Why use np.linalg.eigh instead of np.linalg.eig for covariance matrices?", "back": "The covariance matrix is symmetric positive semi-definite. eigh exploits symmetry for guaranteed real eigenvalues and better stability."}, {"front": "What is the eigenvalue ordering returned by np.linalg.eigh?", "back": "eigh returns eigenvalues in ascending order (smallest first). You must reverse them to get the largest eigenvalues first for PCA."}]'></div>

