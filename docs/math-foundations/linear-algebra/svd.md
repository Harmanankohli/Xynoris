---
title: "Singular Value Decomposition"
tags:
  - linear-algebra
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Singular Value Decomposition

## TL;DR

SVD (Singular Value Decomposition) is a way to break any data table (matrix) into three simpler pieces. Imagine any transformation a matrix does as three sequential steps: first rotate the input, then stretch each dimension by a specific amount, then rotate the output. The stretching amounts (called **singular values**) reveal how much "information" each dimension carries. Small singular values mean their dimensions barely matter — you can discard them to compress data with minimal loss. This is the math behind image compression, collaborative filtering in recommender systems, and PCA for dimensionality reduction.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "The Rotation-Stretch-Rotation Analogy"
        Any linear transformation can be decomposed into three steps: (1) rotate/reflect the input space ($\mathbf{V}^\top$), (2) scale along coordinate axes ($\boldsymbol{\Sigma}$), (3) rotate/reflect into the output space ($\mathbf{U}$). The singular values in $\boldsymbol{\Sigma}$ tell you how much stretching happens in each direction. Small singular values mean "that direction doesn't matter much" — drop them for compression.

    SVD works for **any** matrix — rectangular, singular, non-symmetric — unlike eigendecomposition which requires a square matrix.

    ???+ eli5 "🧸 Explain Like I'm 5"
        SVD breaks *any* matrix into three simple building blocks. **U** holds the output
        directions — the natural axes of where the matrix sends things. **Vᵀ** holds the input
        directions — the natural axes of where things come in. **Σ** (Sigma) is a diagonal list
        of stretch factors, the singular values, saying how much each input direction gets
        amplified on the way through. Read it as a three-step recipe: rotate the input onto its
        natural axes (**Vᵀ**), stretch each axis by its factor (**Σ**), then rotate into the
        output space (**U**). Because it works for rectangular or singular matrices too, SVD is
        the most universally useful factorization in linear algebra.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Low-rank approximation says: if some stretch factors (singular values) are tiny, tossing
        those dimensions away loses almost nothing. You rebuild the matrix using only the top **k**
        most important directions — the ones with the largest stretch factors. The error you make
        is precisely measurable: the total loss is determined by how big the discarded stretch
        factors were. In practice this means: keep the top 50 dimensions of a 10,000-dimension
        image representation, and you often keep 99% of the "meaning" at 1% of the storage. The
        you threw away. The theorem guarantees no other rank-**k** approximation can beat SVD for
        compression, which is why image compression, recommender systems, and PCA all lean on it.

=== "Formal"

    ### The SVD Factorization

    For any matrix $\mathbf{A}$ with $m$ rows and $n$ columns (and rank $r$ — meaning $r$ truly independent dimensions), the SVD breaks it into exactly three factors:

    $$\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of a glass prism: you shine one beam of white light in, and three separate
        things happen. First, the prism tilts the incoming light onto its own natural axes
        (that is the V-transpose piece — rotating input). Then each color is stretched or
        squeezed by its own amount (the diagonal Sigma piece — the singular values are those
        stretching factors, one per color). Finally, the light exits rotated into the output
        space (the U piece). Multiply the three steps together and you get back the full
        transformation the matrix does. The beauty is that this three-step recipe works for
        any matrix — rectangular, near-flat, anything — unlike the simpler factorizations
        that only work for square well-behaved matrices.

    where:
    - $\mathbf{U}$ is an $m \times m$ orthogonal matrix — its columns are the **left singular vectors** (the natural output directions). Orthogonal means all columns are perpendicular to each other and each has length 1.
    - $\boldsymbol{\Sigma}$ is an $m \times n$ matrix with the **singular values** $\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_r > 0$ on the main diagonal and zeros everywhere else. Each $\sigma_i$ is the stretch factor in that direction.
    - $\mathbf{V}$ is an $n \times n$ orthogonal matrix — its columns are the **right singular vectors** (the natural input directions).

    ### Geometric Interpretation

    The matrix $\mathbf{A}$ maps the unit sphere in $\mathbb{R}^n$ to a hyperellipse in $\mathbb{R}^m$:
    - The right singular vectors $\mathbf{v}_i$ are the principal axes of the input (orthogonal directions in $\mathbb{R}^n$).
    - The left singular vectors $\mathbf{u}_i$ are the principal axes of the output (orthogonal directions in $\mathbb{R}^m$).
    - The singular values $\sigma_i$ are the semi-axis lengths of the hyperellipse.

    ### Low-Rank Approximation (Eckart-Young Theorem)

    The **best rank-$k$ approximation** to $\mathbf{A}$ (in both Frobenius and spectral norms) keeps only the top $k$ singular triplets:

    $$\mathbf{A}_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top = \mathbf{U}_k \boldsymbol{\Sigma}_k \mathbf{V}_k^\top$$

    The approximation error is:

    $$\|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sigma_{k+1}^2 + \sigma_{k+2}^2 + \cdots + \sigma_r^2}$$

    In the spectral norm, the error is just the first dropped singular value:

    $$\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Writing a book summary means keeping the most important ideas and cutting minor ones.
        The first formula says: rebuild the book using only the top-k most important "themes"
        (the k largest stretching factors), each theme weighted by how important it is. The
        second formula measures what you lost in the summary: square each omitted theme's
        weight, add them all up, take the square root — that is the total "detail" you threw
        away (the Frobenius error). The third formula gives an even simpler reading: the
        single biggest idea you cut is the worst-case distortion for any one direction (the
        spectral error). Both guarantee that keeping the top-k themes is the BEST possible
        summary at that length — no other set of k themes could be more faithful.

    This is the **Eckart-Young theorem**: truncating SVD gives the provably optimal low-rank approximation. For a $4 \times 3$ matrix with singular values $[25.46, 1.72, 0]$, a rank-1 approximation captures most of the information, and the approximation error in Frobenius norm is exactly $\sqrt{1.72^2 + 0^2} = 1.72$.

    ### Relationship to Eigendecomposition

    SVD and eigendecomposition are connected through two symmetric "Gram" matrices:

    - $\mathbf{A}^\top \mathbf{A} = \mathbf{V} \boldsymbol{\Sigma}^2 \mathbf{V}^\top$ — the right singular vectors $\mathbf{V}$ are the eigenvectors of $\mathbf{A}^\top \mathbf{A}$, and each singular value squared ($\sigma_i^2$) is the corresponding eigenvalue
    - $\mathbf{A}\mathbf{A}^\top = \mathbf{U} \boldsymbol{\Sigma}^2 \mathbf{U}^\top$ — the left singular vectors $\mathbf{U}$ are the eigenvectors of $\mathbf{A}\mathbf{A}^\top$

    When $\mathbf{A}$ is a symmetric positive semi-definite matrix (like a covariance matrix), SVD and eigendecomposition give the same result: $\mathbf{U} = \mathbf{V}$ and the singular values equal the eigenvalues.

    ### Thin vs. Full SVD

    When $\mathbf{A}$ has more rows than columns (say $m$ rows and $n$ columns, with $m > n$), the full $\mathbf{U}$ matrix has $m$ columns — but many of them are unused since $\mathbf{A}$ only has $n$ columns. The **thin (compact) SVD** saves memory by keeping only the $n$ relevant columns of $\mathbf{U}$:

    $$\mathbf{A} = \mathbf{U}_n \boldsymbol{\Sigma}_n \mathbf{V}^\top$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You booked a stadium with 50,000 seats for an event where only 300 people showed up.
        The thin SVD is like re-seating everyone in just the first 300 seats and ignoring the
        rest — the show is identical but you no longer haul around information about 49,700
        empty seats. The full U matrix carries a column for every output direction, including
        many that the matrix never actually uses. The thin version trims U to only the
        directions that do real work, making the formula cheaper to store and faster to
        multiply while producing exactly the same result for every input you care about.

    Here $\mathbf{U}_n$ has $m$ rows and $n$ columns, and $\boldsymbol{\Sigma}_n$ is a square $n \times n$ matrix. In ML you almost always want the thin SVD since datasets have many more samples than features.

    ### Randomized SVD

    For large matrices, computing the full SVD is expensive ($O(mn \cdot \min(m, n))$ operations). **Randomized SVD** uses a clever shortcut: multiply $\mathbf{A}$ by a random matrix to project it into a smaller space, then run SVD on the smaller matrix. This approximates the top-$k$ singular vectors in $O(mn \log k)$ time — much faster — with very small error in practice.

    This is the algorithm powering `sklearn.decomposition.TruncatedSVD` and is essential for PCA on large datasets with millions of features.

    ### Applications

    **Dimensionality reduction (PCA)**: Given a centered data matrix $\mathbf{X}$ (samples as rows, features as columns), compute $\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$. The principal components are the columns of $\mathbf{V}$ (feature-space directions), and the projected data is $\mathbf{U}_k \boldsymbol{\Sigma}_k$ — the data expressed in the top-$k$ directions. SVD is numerically more stable than computing eigenvalues of $\mathbf{X}^\top \mathbf{X}$ directly.

    **Recommender systems**: The user-item rating matrix $\mathbf{R}$ is sparse and approximately low-rank. SVD decomposes it into latent user preferences ($\mathbf{U}$), importance weights ($\boldsymbol{\Sigma}$), and latent item features ($\mathbf{V}$). You predict a missing rating for user $i$ and item $j$ from the rank-$k$ reconstruction $\hat{\mathbf{R}} = \mathbf{U}_k \boldsymbol{\Sigma}_k \mathbf{V}_k^\top$. This approach won the Netflix Prize.

    **Image compression**: An image is a matrix of pixel values. Keeping only the top-$k$ singular values and their vectors stores the most visually important structure. A $512 \times 512$ image at rank $k = 50$ requires only about $3.8\%$ of the original storage while looking nearly identical.

    **Pseudoinverse**: When a matrix isn't invertible (e.g., it's rectangular or has redundant columns), the Moore-Penrose pseudoinverse $\mathbf{A}^+ = \mathbf{V} \boldsymbol{\Sigma}^+ \mathbf{U}^\top$ gives the best approximate solution. $\boldsymbol{\Sigma}^+$ replaces each non-zero singular value with its reciprocal and leaves zeros as zeros.

## Visual Explanation

```mermaid
graph TD
    A["Matrix A (m×n)"] --> B["SVD Factorization"]
    B --> C["U (m×m orthogonal)<br/>Left Singular Vectors"]
    B --> D["Σ (m×n diagonal)<br/>Singular Values σ₁ ≥ σ₂ ≥ ... ≥ 0"]
    B --> E["V^T (n×n orthogonal)<br/>Right Singular Vectors"]
    D --> F["Low-Rank Approximation<br/>A_k = U_k Σ_k V_k^T"]
    F --> G["Image Compression"]
    F --> H["Recommender Systems"]
    F --> I["Dimensionality Reduction<br/>(PCA)"]
    D --> J["Singular Values² =<br/>Eigenvalues of A^T A"]
    J --> K["Connection to<br/>Eigendecomposition"]
    B --> L["Pseudoinverse<br/>A⁺ = V Σ⁺ U^T"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **SVD factorization**: $\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$
2. **Low-rank approximation**: $\mathbf{A}_k = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$
3. **Approximation error (Frobenius)**: $\|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}$
4. **Approximation error (spectral)**: $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$
5. **Pseudoinverse**: $\mathbf{A}^+ = \mathbf{V} \boldsymbol{\Sigma}^+ \mathbf{U}^\top$
6. **Frobenius norm via singular values**: $\|\mathbf{A}\|_F = \sqrt{\sum_{i=1}^r \sigma_i^2}$
7. **Rank**: $r = \text{rank}(\mathbf{A}) = |\{i : \sigma_i > 0\}|$

## Code Implementation

```python
import numpy as np

# --- Basic SVD ---
A = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9],
              [10, 11, 12]], dtype=float)  # 4×3, rank 2

U, sigma, Vt = np.linalg.svd(A, full_matrices=False)
print(f"U shape: {U.shape}")       # (4, 3)
print(f"Singular values: {sigma}") # [25.46, 1.72, ~0]
print(f"V^T shape: {Vt.shape}")    # (3, 3)

# Reconstruction
Sigma = np.diag(sigma)
A_reconstructed = U @ Sigma @ Vt
assert np.allclose(A, A_reconstructed, atol=1e-10)

# --- Low-Rank Approximation ---
def low_rank_approx(A, k):
    """Best rank-k approximation using SVD."""
    U, sigma, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] @ np.diag(sigma[:k]) @ Vt[:k, :]

# Rank-1 approximation
A1 = low_rank_approx(A, 1)
error_1 = np.linalg.norm(A - A1, 'fro')
print(f"Rank-1 approximation error: {error_1:.4f}")

# Rank-2 approximation
A2 = low_rank_approx(A, 2)
error_2 = np.linalg.norm(A - A2, 'fro')
print(f"Rank-2 approximation error: {error_2:.10f}")  # ~0

# --- Image Compression via SVD ---
def compress_image(image, k):
    """Compress a grayscale image using rank-k SVD."""
    U, sigma, Vt = np.linalg.svd(image, full_matrices=False)
    compressed = U[:, :k] @ np.diag(sigma[:k]) @ Vt[:k, :]
    # Storage: k*(m + n + 1) vs m*n
    original_size = image.shape[0] * image.shape[1]
    compressed_size = k * (image.shape[0] + image.shape[1] + 1)
    ratio = compressed_size / original_size
    return np.clip(compressed, 0, 255).astype(np.uint8), ratio

# Simulate a 100×100 image
np.random.seed(42)
image = np.random.randint(0, 256, (100, 100))
compressed, ratio = compress_image(image, k=10)
print(f"Compression ratio: {ratio:.2%}")  # ~20%

# --- Recommender System (Simplified) ---
# User-item ratings matrix (0 = unrated)
R = np.array([[5, 3, 0, 1],
              [4, 0, 0, 1],
              [1, 1, 0, 5],
              [0, 0, 5, 4],
              [0, 1, 5, 4]], dtype=float)

# Fill missing with mean, then SVD
mask = R > 0
R_filled = R.copy()
R_filled[~mask] = np.nan

# Column means for imputation
col_means = np.nanmean(R_filled, axis=0)
for j in range(R.shape[1]):
    R_filled[~mask[:, j], j] = col_means[j]

U_r, sigma_r, Vt_r = np.linalg.svd(R_filled, full_matrices=False)

# Low-rank approximation for predictions
k = 2
R_pred = U_r[:, :k] @ np.diag(sigma_r[:k]) @ Vt_r[:k, :]

# Show predictions for unrated items
print("Predicted ratings:")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        if R[i, j] == 0:
            print(f"  User {i}, Item {j}: {R_pred[i, j]:.2f}")

# --- Pseudoinverse via SVD ---
# Solve min ||Ax - b||^2 for overdetermined system
A_over = np.array([[1, 1], [1, 2], [1, 3]])
b = np.array([1, 2, 2])

# Using pseudoinverse
x_pinv = np.linalg.pinv(A_over) @ b
print(f"Pseudoinverse solution: {x_pinv}")

# Verify: same as (A^T A)^{-1} A^T b
x_normal = np.linalg.inv(A_over.T @ A_over) @ A_over.T @ b
assert np.allclose(x_pinv, x_normal)
```

## Interview Angle

!!! info "What Interviewers Ask"
    - **Recommender systems**: "How would you use SVD for a recommendation system? What are the latent factors?"
    - **PCA connection**: "How does SVD relate to PCA? Why might you prefer SVD over eigendecomposing the covariance matrix?"
    - **Low-rank approximation**: "You have a $1000 \times 1000$ matrix. How do you find the best rank-50 approximation? What's the error guarantee?"
    - **Numerical stability**: "Why is computing PCA via SVD of $X$ preferred over eigendecomposing $X^\top X$?"

## Common Follow-Up Questions

**Q: Why is SVD preferred over eigendecomposition for PCA in practice?**

A: Computing $\mathbf{X}^\top \mathbf{X}$ squares the condition number, amplifying numerical errors. SVD of $\mathbf{X}$ directly gives the singular vectors without forming $\mathbf{X}^\top \mathbf{X}$, making it more numerically stable. Additionally, SVD handles the $n < d$ case efficiently via the "thin SVD."

**Q: What are "latent factors" in a recommendation context?**

A: The right singular vectors (columns of $\mathbf{V}$) represent latent dimensions in item space — abstract features like "action-ness" or "romance-ness" for movies. The left singular vectors ($\mathbf{U}$) represent users' preferences along these dimensions. A user's predicted rating is the dot product of their latent vector with the item's latent vector, scaled by singular values.

**Q: How do you choose $k$ for low-rank approximation?**

A: Common approaches: (1) Keep enough singular values to capture 95-99% of the total variance: $\sum_{i=1}^k \sigma_i^2 / \sum_{i=1}^r \sigma_i^2 \geq 0.95$. (2) Look for an "elbow" in the singular value plot where values drop off sharply. (3) Use cross-validation in a downstream task.

**Q: What's the computational complexity of SVD?**

A: Full SVD of an $m \times n$ matrix is $O(mn \min(m, n))$. Truncated SVD (top-$k$) can be computed in $O(mnk)$ using iterative methods like Lanczos/randomized SVD, which is much faster for low-rank approximations.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Confusing SVD with eigendecomposition**: SVD works on any matrix ($m \times n$); eigendecomposition requires a square matrix. Singular values are always non-negative; eigenvalues can be negative.
    - **Forgetting that SVD ordering is canonical**: Singular values are always sorted $\sigma_1 \geq \sigma_2 \geq \cdots$. Eigenvalues have no guaranteed ordering.
    - **Assuming $\mathbf{U}$ and $\mathbf{V}$ are the same**: They are only equal for symmetric PSD matrices. In general, $\mathbf{U} \in \mathbb{R}^{m \times m}$ and $\mathbf{V} \in \mathbb{R}^{n \times n}$ live in different spaces.
    - **Not handling missing data in recommender systems**: Standard SVD requires a complete matrix. In practice, you need specialized algorithms (SVD++, alternating least squares) that handle sparse, partially observed matrices.

## Connections

- [Eigendecomposition](./eigendecomposition.md) — SVD's singular vectors are eigenvectors of $\mathbf{A}^\top \mathbf{A}$ and $\mathbf{A}\mathbf{A}^\top$.
- [Vectors & Matrices](./vectors-matrices.md) — Orthogonality, rank, and norms are prerequisites for understanding SVD.
- [Matrix Calculus](./matrix-calculus.md) — The pseudoinverse from SVD solves least-squares problems that arise in gradient-based optimization.
- [Dimensionality Reduction](../../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md) — PCA is computed via SVD of the data matrix.
- [Recommendation Systems](../../ml-system-design/case-studies/recommendation-system.md) — SVD-based collaborative filtering is a foundational recommendation technique.
- [Linear Regression](../../ml-fundamentals/supervised-learning/linear-regression.md) — The pseudoinverse $\mathbf{A}^+$ provides the least-squares solution directly.

## References

- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Chapter 7.
- Eckart, C., & Young, G. (1936). *The Approximation of One Matrix by Another of Lower Rank.* Psychometrika.
- Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender Systems.* IEEE Computer.
- Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). *Finding Structure with Randomness.* SIAM Review.

## Where to go next

- Continue your journey with [Eigendecomposition](./eigendecomposition.md)
- Explore [PCA & Dimensionality Reduction](../../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md)
- See [Matrix Factorization for Recommendations](../../ml-system-design/recommendation-systems/collaborative-filtering-at-scale.md)

## Walkthrough

???+ example "Step 1: Small matrix SVD"
    
    $$A = \begin{bmatrix} 3 & 1 & 1 \\ -1 & 3 & 1 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$$

    
    Full SVD: $A = U \Sigma V^T$
    - $U \in \mathbb{R}^{2 \times 2}$: left singular vectors (orthogonal)
    - $\Sigma \in \mathbb{R}^{2 \times 3}$: singular values on diagonal
    - $V^T \in \mathbb{R}^{3 \times 3}$: right singular vectors (orthogonal)

??? example "Step 2: Compute $A A^T$ and find $U$"
    
    $$A A^T = \begin{bmatrix} 3 & 1 & 1 \\ -1 & 3 & 1 \end{bmatrix} \begin{bmatrix} 3 & -1 \\ 1 & 3 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 11 & 1 \\ 1 & 11 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Eigendecomposition of $A A^T$:

    $$\lambda_1 = 12, \quad \mathbf{u}_1 = [\frac{1}{\sqrt{2}}, \frac{1}{\sqrt{2}}]^T$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\lambda_2 = 10, \quad \mathbf{u}_2 = [\frac{1}{\sqrt{2}}, -\frac{1}{\sqrt{2}}]^T$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    $$U = \begin{bmatrix} 0.707 & 0.707 \\ 0.707 & -0.707 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Singular values: $\sigma_1 = \sqrt{12} \approx 3.464$, $\sigma_2 = \sqrt{10} \approx 3.162$.

??? example "Step 3: Compute $V$ from $A^T A$"
    
    $$A^T A = \begin{bmatrix} 10 & 0 & 2 \\ 0 & 10 & 2 \\ 2 & 2 & 2 \end{bmatrix}$$

    
    Eigendecomposition. For $\lambda = 12$ (same as $\sigma_1^2$):

    $$\mathbf{v}_1 = [0.707, 0.707, 0]^T$$

    
    For $\lambda = 10$ ($\sigma_2^2$): $\mathbf{v}_2 = [-0.707, 0.707, 0]^T$
    For $\lambda = 0$: $\mathbf{v}_3 = [0, 0, 1]^T$
    
    $$\Sigma = \begin{bmatrix} 3.464 & 0 & 0 \\ 0 & 3.162 & 0 \end{bmatrix}, \quad V^T = \begin{bmatrix} 0.707 & 0.707 & 0 \\ -0.707 & 0.707 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


??? example "Step 4: Verify the decomposition"
    
    $$U \Sigma V^T = \begin{bmatrix} 0.707 & 0.707 \\ 0.707 & -0.707 \end{bmatrix} \begin{bmatrix} 3.464 & 0 & 0 \\ 0 & 3.162 & 0 \end{bmatrix} \begin{bmatrix} 0.707 & 0.707 & 0 \\ -0.707 & 0.707 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    $$= \begin{bmatrix} 2.449 & 2.449 & 0 \\ 2.449 & -2.449 & 0 \end{bmatrix} \begin{bmatrix} 0.707 & 0.707 & 0 \\ -0.707 & 0.707 & 0 \\ 0 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 3 & 1 & 1 \\ -1 & 3 & 1 \end{bmatrix} = A$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    ✓ Verified. Rank of $A$ is 2 (two non-zero singular values).

??? example "Step 5: Low-rank approximation (rank-1)"
    
    Best rank-1 approximation: $A_1 = \sigma_1 \mathbf{u}_1 \mathbf{v}_1^T$
    
    $$A_1 = 3.464 \times \begin{bmatrix} 0.707 \\ 0.707 \end{bmatrix} \times [0.707, 0.707, 0] = \begin{bmatrix} 1.73 & 1.73 & 0 \\ 1.73 & 1.73 & 0 \end{bmatrix}$$

    
    Frobenius norm error: $\|A - A_1\|_F = \sigma_2 = 3.162$
    
    Percentage variance explained: $\frac{\sigma_1^2}{\sigma_1^2 + \sigma_2^2} = \frac{12}{22} = 54.5\%$
    
    Rank-2 would capture 100% (exact reconstruction since $A$ is rank-2).


## Walkthrough

???+ example "Step 1: Small matrix SVD"
    
    $$A = \begin{bmatrix} 3 & 1 & 1 \\ -1 & 3 & 1 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$$

    
    Full SVD: $A = U \Sigma V^T$
    - $U \in \mathbb{R}^{2 \times 2}$: left singular vectors (orthogonal)
    - $\Sigma \in \mathbb{R}^{2 \times 3}$: singular values on diagonal
    - $V^T \in \mathbb{R}^{3 \times 3}$: right singular vectors (orthogonal)

??? example "Step 2: Compute $A A^T$ and find $U$"
    
    $$A A^T = \begin{bmatrix} 3 & 1 & 1 \\ -1 & 3 & 1 \end{bmatrix} \begin{bmatrix} 3 & -1 \\ 1 & 3 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 11 & 1 \\ 1 & 11 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Eigendecomposition of $A A^T$:

    $$\lambda_1 = 12, \quad \mathbf{u}_1 = [\frac{1}{\sqrt{2}}, \frac{1}{\sqrt{2}}]^T$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\lambda_2 = 10, \quad \mathbf{u}_2 = [\frac{1}{\sqrt{2}}, -\frac{1}{\sqrt{2}}]^T$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    $$U = \begin{bmatrix} 0.707 & 0.707 \\ 0.707 & -0.707 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Singular values: $\sigma_1 = \sqrt{12} \approx 3.464$, $\sigma_2 = \sqrt{10} \approx 3.162$.

??? example "Step 3: Compute $V$ from $A^T A$"
    
    $$A^T A = \begin{bmatrix} 10 & 0 & 2 \\ 0 & 10 & 2 \\ 2 & 2 & 2 \end{bmatrix}$$

    
    Eigendecomposition. For $\lambda = 12$ (same as $\sigma_1^2$):

    $$\mathbf{v}_1 = [0.707, 0.707, 0]^T$$

    
    For $\lambda = 10$ ($\sigma_2^2$): $\mathbf{v}_2 = [-0.707, 0.707, 0]^T$
    For $\lambda = 0$: $\mathbf{v}_3 = [0, 0, 1]^T$
    
    $$\Sigma = \begin{bmatrix} 3.464 & 0 & 0 \\ 0 & 3.162 & 0 \end{bmatrix}, \quad V^T = \begin{bmatrix} 0.707 & 0.707 & 0 \\ -0.707 & 0.707 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


??? example "Step 4: Verify the decomposition"
    
    $$U \Sigma V^T = \begin{bmatrix} 0.707 & 0.707 \\ 0.707 & -0.707 \end{bmatrix} \begin{bmatrix} 3.464 & 0 & 0 \\ 0 & 3.162 & 0 \end{bmatrix} \begin{bmatrix} 0.707 & 0.707 & 0 \\ -0.707 & 0.707 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    $$= \begin{bmatrix} 2.449 & 2.449 & 0 \\ 2.449 & -2.449 & 0 \end{bmatrix} \begin{bmatrix} 0.707 & 0.707 & 0 \\ -0.707 & 0.707 & 0 \\ 0 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 3 & 1 & 1 \\ -1 & 3 & 1 \end{bmatrix} = A$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    ✓ Verified. Rank of $A$ is 2 (two non-zero singular values).

??? example "Step 5: Low-rank approximation (rank-1)"
    
    Best rank-1 approximation: $A_1 = \sigma_1 \mathbf{u}_1 \mathbf{v}_1^T$
    
    $$A_1 = 3.464 \times \begin{bmatrix} 0.707 \\ 0.707 \end{bmatrix} \times [0.707, 0.707, 0] = \begin{bmatrix} 1.73 & 1.73 & 0 \\ 1.73 & 1.73 & 0 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Frobenius norm error: $\|A - A_1\|_F = \sigma_2 = 3.162$
    
    Percentage variance explained: $\frac{\sigma_1^2}{\sigma_1^2 + \sigma_2^2} = \frac{12}{22} = 54.5\%$
    
    Rank-2 would capture 100% (exact reconstruction since $A$ is rank-2).


## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the dimensions of the matrices in a full SVD of a matrix A ∈ R^(m×n) where m > n?", "options": ["U ∈ R^(m×m), Σ ∈ R^(m×n), V ∈ R^(n×n)", "U ∈ R^(m×n), Σ ∈ R^(n×n), V ∈ R^(n×n)", "U ∈ R^(n×n), Σ ∈ R^(m×n), V ∈ R^(m×m)", "U ∈ R^(m×m), Σ ∈ R^(n×n), V ∈ R^(m×m)"], "correct": 0, "explanation": "In a full SVD, U is m×m orthogonal, Σ is m×n diagonal, and V is n×n orthogonal. The thin SVD computes only the n relevant columns of U, making it more efficient when m >> n."}, {"question": "According to the Eckart-Young theorem, what is the spectral norm approximation error of the best rank-k approximation A_k to a matrix A?", "options": ["σ_k", "σ_(k+1)", "√(σ_(k+1)² + ... + σ_r²)", "Σ_(i=k+1)^r σ_i"], "correct": 1, "explanation": "The spectral norm error ||A - A_k||_2 = σ_(k+1), the (k+1)-th singular value. The Frobenius norm error is √(σ_(k+1)² + ... + σ_r²). This guarantees that truncated SVD gives the provably optimal low-rank approximation."}, {"question": "Why is computing PCA via SVD preferred over eigendecomposing X^T X?", "options": ["SVD is always faster than eigendecomposition", "SVD avoids squaring the condition number, which amplifies numerical errors", "SVD produces more principal components than eigendecomposition", "Eigendecomposition cannot handle rectangular matrices"], "correct": 1, "explanation": "Computing X^T X squares the condition number, amplifying numerical errors from floating-point arithmetic. SVD of X directly provides singular vectors without forming X^T X, making it more numerically stable. This is the standard recommendation in practice."}, {"question": "In a recommender system using SVD, what do the columns of V represent?", "options": ["User preference vectors for each movie", "Latent dimensions in item space (e.g., genre-like features)", "Singular values measuring prediction confidence", "The sparse rating matrix entries"], "correct": 1, "explanation": "The right singular vectors (columns of V) represent latent dimensions in item space — abstract features inferred from the rating patterns. The columns of U represent users&#39; preferences along these latent dimensions. The singular values Σ scale each dimension by its importance."}]'>
</div>

<div class="flashcard-deck" data-deck-id="svd" data-cards='[
  {"front": "What are the dimensions of the matrices in a full SVD of A in R^(m x n) where m > n?", "back": "U is m x m orthogonal, Sigma is m x n diagonal (singular values on diagonal), V is n x n orthogonal. The thin SVD computes only n columns of U."},
  {"front": "What does the Eckart-Young theorem guarantee about low-rank approximation?", "back": "The optimal rank-k approximation to A under both spectral and Frobenius norms is given by truncating the SVD to the top k singular values."},
  {"front": "Why is computing PCA via SVD preferred over eigendecomposition of X^T X?", "back": "SVD avoids squaring the condition number, which would amplify numerical errors. Computing SVD of X directly is more numerically stable."},
  {"front": "What do the singular values in SVD represent?", "back": "Singular values measure the importance of each mode. The ratio sigma_k / sigma_1 indicates how much variance is captured by the k-th singular vector."},
  {"front": "How is SVD used in collaborative filtering for recommendations?", "back": "Truncated SVD gives a low-rank factorization R ≈ U_k Sigma_k V_k^T. U_k and V_k represent latent user and item factors respectively."},
  {"front": "What is the relationship between SVD and the four fundamental subspaces?", "back": "Columns of U span the column space. Columns of V span the row space. Remaining columns of U span the left null space. Remaining columns of V span the null space."}
]'></div>

