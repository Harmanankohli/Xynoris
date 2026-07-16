---
title: "Eigendecomposition"
tags:
  - linear-algebra
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Eigendecomposition

## TL;DR

Eigendecomposition factors a square matrix into its eigenvalues and eigenvectors, revealing the directions along which a linear transformation acts as pure scaling. It underpins PCA (finding directions of maximum variance), PageRank (the dominant eigenvector of the web graph), and optimization analysis (the Hessian's eigenvalues determine curvature).

## Intuition

!!! tip "The Stretching Analogy"
    Imagine pressing on a rubber sheet with a matrix transformation. Most directions get rotated and stretched simultaneously — messy. But eigenvectors are special: they only get stretched (or flipped), not rotated. The eigenvalue tells you the stretching factor. Decomposing a matrix into its eigenvectors and eigenvalues is like finding the "natural axes" of the transformation.

If $\mathbf{A}$ transforms $\mathbf{v}$ by only scaling it:

$$\mathbf{A}\mathbf{v} = \lambda \mathbf{v}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

then $\mathbf{v}$ is an **eigenvector** and $\lambda$ is the corresponding **eigenvalue**.

## How It Works

### The Eigenvalue Equation

For a square matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$, we seek scalars $\lambda$ and nonzero vectors $\mathbf{v}$ that satisfy the fundamental relationship — the matrix times the vector equals a scaled version of the same vector:

$$\mathbf{A}\mathbf{v} = \lambda \mathbf{v}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

Read this as: when $\mathbf{A}$ acts on $\mathbf{v}$, the direction stays the same; only the length changes by factor $\lambda$.

???+ eli5 "🧸 Explain Like I'm 5"
    Most arrows get rotated when a matrix acts on them, but an **eigenvector** is a rare arrow
    that only gets stretched or squished — never turned. Here **A** is the transformation
    machine, **v** is that special arrow, and **λ** (lambda) is the eigenvalue, its stretch
    factor. The equation **Av = λv** says: push **v** through the machine and what pops out is
    the same direction, just **λ** times the size. **λ = 2** doubles it, **λ = 0.5** halves it,
    **λ = −1** flips it completely around. Finding eigenvectors is like uncovering a
    transformation's "natural axes" — the directions that stay untangled.

Rearranging: $(\mathbf{A} - \lambda \mathbf{I})\mathbf{v} = \mathbf{0}$. For a nontrivial solution, we need:

$$\det(\mathbf{A} - \lambda \mathbf{I}) = 0$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

This is the **characteristic polynomial**, an $n$-th degree polynomial in $\lambda$ whose roots are the eigenvalues.

???+ eli5 "🧸 Explain Like I'm 5"
    To find eigenvectors you first need the eigenvalues — the stretch factors. The move is to
    rearrange **Av = λv** into **(A − λI)v = 0** by subtracting **λ** times the identity
    matrix from **A**. For this to have a non-zero solution **v**, the rearranged matrix must
    be "flat" along some direction, which is exactly what a zero determinant means. The
    determinant **det(A − λI)** expands into a polynomial whose roots — the values that make
    it vanish — are the eigenvalues. For a 2×2 that's a quadratic you can solve by hand; for a
    1000×1000, a computer hunts the roots iteratively.

### Eigendecomposition

If $\mathbf{A}$ has $n$ linearly independent eigenvectors, we can pack them into a matrix and express $\mathbf{A}$ as a product of three factors:

$$\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^{-1}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

where:
- $\mathbf{Q} = [\mathbf{v}_1 \mid \mathbf{v}_2 \mid \cdots \mid \mathbf{v}_n]$ is the matrix of eigenvectors (columns)
- $\boldsymbol{\Lambda} = \text{diag}(\lambda_1, \lambda_2, \dots, \lambda_n)$ is the diagonal matrix of eigenvalues

This decomposition exists when $\mathbf{A}$ is diagonalizable (which is almost always the case for real matrices with distinct eigenvalues).

???+ eli5 "🧸 Explain Like I'm 5"
    Once you have every eigenvector and eigenvalue, you can pack them into one tidy description
    of the whole matrix. **Q** is the matrix whose columns are the eigenvectors, lined up side
    by side; **Λ** (capital lambda) is a diagonal matrix holding the eigenvalues on its
    diagonal and zeros elsewhere — a neat table of stretch factors. The decomposition
    **A = QΛQ⁻¹** reads: rebuild **A** by taking its eigenvectors, stretching each by its
    eigenvalue, then undoing the eigenvector arrangement. It's like summarizing a rubber
    sheet by listing its natural stretch directions and how far each one pulls. For symmetric
    matrices (such as covariance matrices) the spectral theorem adds a gift: the eigenvectors
    are guaranteed perpendicular, so **Q⁻¹** simplifies to **Qᵀ** — cleaner and more stable,
    which is exactly why PCA always lands on axes at right angles.

### The Spectral Theorem

For **symmetric** matrices ($\mathbf{A} = \mathbf{A}^\top$), the spectral theorem guarantees:

1. All eigenvalues are real.
2. Eigenvectors corresponding to distinct eigenvalues are orthogonal.
3. $\mathbf{A}$ can be decomposed as $\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top$ where $\mathbf{Q}$ is orthogonal ($\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}$).

This is the foundation of PCA: the covariance matrix is symmetric PSD, so its eigenvectors form an orthogonal basis aligned with the directions of maximum variance.

### Diagonalization and Matrix Powers

Once decomposed, matrix powers become trivial:

$$\mathbf{A}^k = \mathbf{Q} \boldsymbol{\Lambda}^k \mathbf{Q}^{-1}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

Since $\boldsymbol{\Lambda}^k = \text{diag}(\lambda_1^k, \dots, \lambda_n^k)$, computing $\mathbf{A}^{100}$ reduces to raising scalars to the 100th power. This is the key insight behind PageRank.

### Connection to PCA

Given data matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$ (centered), the sample covariance matrix is:

$$\mathbf{C} = \frac{1}{n-1} \mathbf{X}^\top \mathbf{X}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

The eigenvectors of $\mathbf{C}$ are the **principal components** — orthogonal directions of maximum variance. The eigenvalues $\lambda_i$ equal the variance along each principal component. To reduce dimensionality to $k$ dimensions, project onto the top-$k$ eigenvectors.

### Connection to PageRank

The web graph's transition matrix $\mathbf{P}$ has a dominant eigenvalue $\lambda_1 = 1$ (for a stochastic matrix). The corresponding eigenvector $\mathbf{r}$ is the PageRank vector — the stationary distribution of a random walk on the web. Power iteration ($\mathbf{r}^{(t+1)} = \mathbf{P}\mathbf{r}^{(t)}$) converges to this eigenvector.

### What Eigenvalues of the Hessian Tell You

The Hessian matrix $\mathbf{H}$ of a loss function contains second-order information:

- All eigenvalues positive → local minimum (convex in all directions)
- All eigenvalues negative → local maximum
- Mixed signs → saddle point
- Large eigenvalues → high curvature (steep) in that direction
- Small eigenvalues → flat directions

This explains why SGD struggles in saddle points — the gradient is near zero, but the landscape curves away in some directions.

## Visual Explanation

```mermaid
graph TD
    A["Square Matrix A"] --> B["Characteristic Polynomial<br/>det(A - λI) = 0"]
    B --> C["Eigenvalues λ₁, λ₂, ..., λₙ"]
    B --> D["Eigenvectors v₁, v₂, ..., vₙ"]
    C --> E["Diagonal Matrix Λ"]
    D --> F["Eigenvector Matrix Q"]
    E --> G["A = QΛQ⁻¹"]
    F --> G
    G --> H["Symmetric Case:<br/>A = QΛQ^T"]
    H --> I["PCA: Eigenvectors of<br/>Covariance Matrix"]
    G --> J["PageRank: Dominant<br/>Eigenvector of P"]
    G --> K["Hessian Analysis:<br/>Curvature at Optima"]
    G --> L["Matrix Powers:<br/>A^k = QΛ^k Q⁻¹"]
```

## Key Equations

1. **Eigenvalue equation**: $\mathbf{A}\mathbf{v} = \lambda \mathbf{v}$, where $\mathbf{v} \neq \mathbf{0}$ — the matrix scales the eigenvector.
2. **Characteristic polynomial**: $\det(\mathbf{A} - \lambda \mathbf{I}) = 0$ — eigenvalues are the roots.
3. **Eigendecomposition**: $\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^{-1}$ — factor into eigenvectors and eigenvalues.
4. **Spectral decomposition (symmetric)**: $\mathbf{A} = \sum_{i=1}^n \lambda_i \mathbf{v}_i \mathbf{v}_i^\top$ — sum of rank-1 outer products.
5. **Matrix power**: $\mathbf{A}^k = \mathbf{Q} \boldsymbol{\Lambda}^k \mathbf{Q}^{-1}$ — powers via scalar exponentiation.
6. **Trace equals sum of eigenvalues**: $\text{tr}(\mathbf{A}) = \sum_{i=1}^n \lambda_i$
7. **Determinant equals product of eigenvalues**: $\det(\mathbf{A}) = \prod_{i=1}^n \lambda_i$

## Code Implementation

```python
import numpy as np

# --- Basic Eigendecomposition ---
A = np.array([[4, 2],
              [1, 3]])

eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"Eigenvalues: {eigenvalues}")    # [5. 2.]
print(f"Eigenvectors:\n{eigenvectors}")

# Verify: A @ v = lambda * v
for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    lam = eigenvalues[i]
    assert np.allclose(A @ v, lam * v), f"Eigenvector {i} failed"

# Reconstruct A = Q @ Lambda @ Q_inv
Q = eigenvectors
Lambda = np.diag(eigenvalues)
Q_inv = np.linalg.inv(Q)
A_reconstructed = Q @ Lambda @ Q_inv
assert np.allclose(A, A_reconstructed)

# --- Symmetric Matrix (Spectral Theorem) ---
S = np.array([[4, 1],
              [1, 3]])

eigenvalues_s, Q_s = np.linalg.eigh(S)  # eigh for symmetric
print(f"Eigenvalues: {eigenvalues_s}")
print(f"Q is orthogonal: {np.allclose(Q_s @ Q_s.T, np.eye(2))}")

# Reconstruction with orthogonal Q
S_reconstructed = Q_s @ np.diag(eigenvalues_s) @ Q_s.T
assert np.allclose(S, S_reconstructed)

# --- PCA via Eigendecomposition ---
np.random.seed(42)
X = np.random.randn(200, 3) @ np.array([[2, 0, 0],
                                          [0, 1, 0],
                                          [0, 0, 0.5]])
# Center the data
X_centered = X - X.mean(axis=0)

# Covariance matrix
cov = np.cov(X_centered, rowvar=False)

# Eigendecomposition of covariance
eigenvalues_pca, eigenvectors_pca = np.linalg.eigh(cov)

# Sort by decreasing eigenvalue
idx = np.argsort(eigenvalues_pca)[::-1]
eigenvalues_pca = eigenvalues_pca[idx]
eigenvectors_pca = eigenvectors_pca[:, idx]

print(f"Variance explained: {eigenvalues_pca / eigenvalues_pca.sum()}")

# Project onto top-2 components
X_pca = X_centered @ eigenvectors_pca[:, :2]
print(f"Reduced shape: {X_pca.shape}")  # (200, 2)

# --- PageRank via Power Iteration ---
def pagerank(transition_matrix, n_iterations=100, tol=1e-8):
    """Compute PageRank via power iteration."""
    n = transition_matrix.shape[0]
    r = np.ones(n) / n  # uniform initial distribution

    for _ in range(n_iterations):
        r_new = transition_matrix @ r
        if np.linalg.norm(r_new - r) < tol:
            break
        r = r_new

    return r / r.sum()  # normalize

# Example: 4-page web graph
P = np.array([[0,   0.5, 0.5, 0],
              [0,   0,   1.0, 0],
              [0.5, 0,   0,   0.5],
              [0,   0,   1.0, 0]])

ranks = pagerank(P)
print(f"PageRank: {ranks}")
```

## Interview Angle

!!! info "What Interviewers Ask"
    - **PCA derivation**: "Walk me through how PCA uses eigendecomposition. Why eigenvectors of the covariance matrix?"
    - **Hessian interpretation**: "You're training a neural network and the Hessian has eigenvalues [100, 0.01, -5]. What does this tell you about the loss landscape?"
    - **PageRank**: "How does the PageRank algorithm use eigendecomposition? What's the dominant eigenvalue?"
    - **Computational**: "Why is computing eigendecomposition $O(n^3)$? When would you prefer SVD instead?"

## Common Follow-Up Questions

**Q: Why do we use the covariance matrix's eigenvectors for PCA instead of the data matrix directly?**
A: The covariance matrix $\mathbf{C} = \frac{1}{n-1}\mathbf{X}^\top\mathbf{X}$ is $d \times d$ and symmetric. Its eigenvectors are orthogonal directions of maximum variance. The data matrix $\mathbf{X}$ is $n \times d$ — its SVD gives the same result, but framing it through the covariance makes the "maximum variance" interpretation clear. In practice, when $n < d$, using SVD of $\mathbf{X}$ is more efficient.

**Q: What if a matrix is not diagonalizable?**
A: A matrix with a repeated eigenvalue and insufficient eigenvectors (defective) cannot be diagonalized. Instead, we use the **Jordan normal form**. In ML, this almost never arises because we work with symmetric matrices (covariance, Hessian) which are always diagonalizable by the spectral theorem.

**Q: How do eigenvalues relate to matrix conditioning?**
A: The condition number $\kappa(\mathbf{A}) = |\lambda_{\max}| / |\lambda_{\min}|$ measures sensitivity to perturbation. A large condition number means the matrix is ill-conditioned — small input changes cause large output changes. This is why normal equations can be numerically unstable when features are correlated.

**Q: Why does power iteration converge to the dominant eigenvector?**
A: Starting with $\mathbf{r}^{(0)} = \sum c_i \mathbf{v}_i$, after $k$ iterations: $\mathbf{A}^k \mathbf{r}^{(0)} = \sum c_i \lambda_i^k \mathbf{v}_i$. If $|\lambda_1| > |\lambda_2| \geq \cdots$, the $\lambda_1^k$ term dominates, and the direction converges to $\mathbf{v}_1$.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Assuming eigenvectors are unique**: Eigenvectors are determined only up to a scalar multiple. If $\mathbf{v}$ is an eigenvector, so is $2\mathbf{v}$ or $-\mathbf{v}$. Different libraries may return different signs or normalizations.
    - **Confusing eigenvalues with singular values**: For a symmetric PSD matrix they coincide, but in general singular values are $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})})$, which are always non-negative.
    - **Thinking eigenvalues tell you about non-symmetric matrices' geometry**: The spectral theorem only guarantees orthogonal eigenvectors for symmetric matrices. For non-symmetric matrices, eigenvectors may not be orthogonal.
    - **Forgetting to center data before PCA**: PCA on uncentered data finds the wrong principal components. The covariance matrix must be computed on zero-mean data.

## Connections

- [Vectors & Matrices](./vectors-matrices.md) — Eigenanalysis builds on vector spaces, linear independence, and matrix multiplication.
- [Singular Value Decomposition](./svd.md) — SVD generalizes eigendecomposition; for symmetric PSD matrices, SVD and eigendecomposition coincide.
- [Matrix Calculus](./matrix-calculus.md) — The Hessian's eigenvalues reveal curvature, critical for optimization analysis.
- [Dimensionality Reduction](../../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md) — PCA is eigendecomposition of the covariance matrix.
- [SGD Variants](../../deep-learning/optimization/sgd-variants.md) — Second-order methods use Hessian eigenvalue information to adapt step sizes.
- [Linear Regression](../../ml-fundamentals/supervised-learning/linear-regression.md) — Ridge regression modifies the eigenvalues of $X^\top X$ to improve conditioning.

## References

- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Chapters 6-7.
- Page, L., Brin, S., Motwani, R., & Winograd, T. (1999). *The PageRank Citation Ranking: Bringing Order to the Web.*
- Shewchuk, J. R. (1994). *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain.* (Excellent intuition on eigenvalues and conditioning.)
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4: Numerical Computation.

## Where to go next

- Continue your journey with [Singular Value Decomposition](./svd.md)
- Explore [Vectors & Matrices](./vectors-matrices.md)
- See [PCA & Dimensionality Reduction](../../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md)

## Walkthrough

???+ example "Step 1: $2 \times 2$ matrix eigendecomposition"
    
    $$A = \begin{bmatrix} 4 & 2 \\ 1 & 3 \end{bmatrix}$$
    
    Find eigenvalues $\lambda$ such that $\det(A - \lambda I) = 0$:
    $$\det\left(\begin{bmatrix} 4-\lambda & 2 \\ 1 & 3-\lambda \end{bmatrix}\right) = (4-\lambda)(3-\lambda) - 2 = \lambda^2 - 7\lambda + 10 = 0$$
    
    $$\lambda_1 = 5, \quad \lambda_2 = 2$$

??? example "Step 2: Find eigenvectors"
    
    For $\lambda_1 = 5$: solve $(A - 5I)\mathbf{v}_1 = 0$
    $$\begin{bmatrix} -1 & 2 \\ 1 & -2 \end{bmatrix} \mathbf{v}_1 = 0 \quad\Rightarrow\quad \mathbf{v}_1 = \begin{bmatrix} 2 \\ 1 \end{bmatrix}$$
    
    For $\lambda_2 = 2$: solve $(A - 2I)\mathbf{v}_2 = 0$
    $$\begin{bmatrix} 2 & 2 \\ 1 & 1 \end{bmatrix} \mathbf{v}_2 = 0 \quad\Rightarrow\quad \mathbf{v}_2 = \begin{bmatrix} 1 \\ -1 \end{bmatrix}$$
    
    Verify: $A\mathbf{v}_1 = [4\times2+2\times1, 1\times2+3\times1]^T = [10, 5]^T = 5\mathbf{v}_1$ ✓

??? example "Step 3: Reconstruct $A$ and analyze"
    
    $$A = Q\Lambda Q^{-1} = \begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} 5 & 0 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix}^{-1}$$
    
    $Q^{-1} = \frac{1}{-3} \begin{bmatrix} -1 & -1 \\ -1 & 2 \end{bmatrix} = \begin{bmatrix} 0.333 & 0.333 \\ 0.333 & -0.667 \end{bmatrix}$
    
    $$A = \begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} 5 & 0 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 0.333 & 0.333 \\ 0.333 & -0.667 \end{bmatrix} = \begin{bmatrix} 4 & 2 \\ 1 & 3 \end{bmatrix}$$
    
    ✓ $A$ is diagonalizable (2 distinct eigenvalues → 2 independent eigenvectors).
    Condition number: $\kappa = |\lambda_1|/|\lambda_2| = 5/2 = 2.5$.

??? example "Step 4: Symmetric matrix — spectral theorem"
    
    $$S = \begin{bmatrix} 4 & 1 \\ 1 & 3 \end{bmatrix}$$
    
    Eigenvalues: $\det(S - \lambda I) = (4-\lambda)(3-\lambda) - 1 = \lambda^2 - 7\lambda + 11 = 0$
    $$\lambda_1 = \frac{7 + \sqrt{5}}{2} \approx 4.618, \quad \lambda_2 = \frac{7 - \sqrt{5}}{2} \approx 2.382$$
    
    Eigenvectors (orthogonal!): $\mathbf{v}_1 \approx [0.851, 0.526]^T$, $\mathbf{v}_2 \approx [-0.526, 0.851]^T$
    
    Verify orthogonality: $\mathbf{v}_1 \cdot \mathbf{v}_2 = 0.851 \times (-0.526) + 0.526 \times 0.851 \approx 0$ ✓
    
    $S = Q\Lambda Q^T$ with $Q^T = Q^{-1}$ — spectral theorem holds.

??? example "Step 5: Power iteration for dominant eigenvector"
    
    Find $\lambda_1$ of $S$ without computing $\det$ — power iteration:
    
    Start $\mathbf{r}^{(0)} = [1, 0]^T$.
    
    | Iteration | $\mathbf{r}^{(k)}$ (unnormalized) | $\mathbf{r}^{(k)}$ (normalized) | Rayleigh Quotient |
    |-----------|----------------------------------|--------------------------------|-------------------|
    | 0 | [1.000, 0.000] | [1.000, 0.000] | — |
    | 1 | [4.000, 1.000] | [0.970, 0.243] | 4.000 |
    | 2 | [4.121, 1.699] | [0.925, 0.381] | 4.524 |
    | 3 | [4.106, 1.948] | [0.903, 0.428] | 4.600 |
    | 5 | [4.089, 1.988] | [0.899, 0.437] | 4.616 |
    | 10 | [4.088, 1.989] | [0.899, 0.437] | 4.618 |
    
    Converges to $\lambda_1 \approx 4.618$ and $\mathbf{v}_1 \approx [0.899, 0.437]^T$ in **10 iterations**.


## Walkthrough

???+ example "Step 1: $2 \times 2$ matrix eigendecomposition"
    
    $$A = \begin{bmatrix} 4 & 2 \\ 1 & 3 \end{bmatrix}$$
    
    Find eigenvalues $\lambda$ such that $\det(A - \lambda I) = 0$:
    $$\det\left(\begin{bmatrix} 4-\lambda & 2 \\ 1 & 3-\lambda \end{bmatrix}\right) = (4-\lambda)(3-\lambda) - 2 = \lambda^2 - 7\lambda + 10 = 0$$
    
    $$\lambda_1 = 5, \quad \lambda_2 = 2$$

??? example "Step 2: Find eigenvectors"
    
    For $\lambda_1 = 5$: solve $(A - 5I)\mathbf{v}_1 = 0$
    $$\begin{bmatrix} -1 & 2 \\ 1 & -2 \end{bmatrix} \mathbf{v}_1 = 0 \quad\Rightarrow\quad \mathbf{v}_1 = \begin{bmatrix} 2 \\ 1 \end{bmatrix}$$
    
    For $\lambda_2 = 2$: solve $(A - 2I)\mathbf{v}_2 = 0$
    $$\begin{bmatrix} 2 & 2 \\ 1 & 1 \end{bmatrix} \mathbf{v}_2 = 0 \quad\Rightarrow\quad \mathbf{v}_2 = \begin{bmatrix} 1 \\ -1 \end{bmatrix}$$
    
    Verify: $A\mathbf{v}_1 = [4\times2+2\times1, 1\times2+3\times1]^T = [10, 5]^T = 5\mathbf{v}_1$ ✓

??? example "Step 3: Reconstruct $A$ and analyze"
    
    $$A = Q\Lambda Q^{-1} = \begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} 5 & 0 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix}^{-1}$$
    
    $Q^{-1} = \frac{1}{-3} \begin{bmatrix} -1 & -1 \\ -1 & 2 \end{bmatrix} = \begin{bmatrix} 0.333 & 0.333 \\ 0.333 & -0.667 \end{bmatrix}$
    
    $$A = \begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} 5 & 0 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 0.333 & 0.333 \\ 0.333 & -0.667 \end{bmatrix} = \begin{bmatrix} 4 & 2 \\ 1 & 3 \end{bmatrix}$$
    
    ✓ $A$ is diagonalizable (2 distinct eigenvalues → 2 independent eigenvectors).
    Condition number: $\kappa = |\lambda_1|/|\lambda_2| = 5/2 = 2.5$.

??? example "Step 4: Symmetric matrix — spectral theorem"
    
    $$S = \begin{bmatrix} 4 & 1 \\ 1 & 3 \end{bmatrix}$$
    
    Eigenvalues: $\det(S - \lambda I) = (4-\lambda)(3-\lambda) - 1 = \lambda^2 - 7\lambda + 11 = 0$
    $$\lambda_1 = \frac{7 + \sqrt{5}}{2} \approx 4.618, \quad \lambda_2 = \frac{7 - \sqrt{5}}{2} \approx 2.382$$
    
    Eigenvectors (orthogonal!): $\mathbf{v}_1 \approx [0.851, 0.526]^T$, $\mathbf{v}_2 \approx [-0.526, 0.851]^T$
    
    Verify orthogonality: $\mathbf{v}_1 \cdot \mathbf{v}_2 = 0.851 \times (-0.526) + 0.526 \times 0.851 \approx 0$ ✓
    
    $S = Q\Lambda Q^T$ with $Q^T = Q^{-1}$ — spectral theorem holds.

??? example "Step 5: Power iteration for dominant eigenvector"
    
    Find $\lambda_1$ of $S$ without computing $\det$ — power iteration:
    
    Start $\mathbf{r}^{(0)} = [1, 0]^T$.
    
    | Iteration | $\mathbf{r}^{(k)}$ (unnormalized) | $\mathbf{r}^{(k)}$ (normalized) | Rayleigh Quotient |
    |-----------|----------------------------------|--------------------------------|-------------------|
    | 0 | [1.000, 0.000] | [1.000, 0.000] | — |
    | 1 | [4.000, 1.000] | [0.970, 0.243] | 4.000 |
    | 2 | [4.121, 1.699] | [0.925, 0.381] | 4.524 |
    | 3 | [4.106, 1.948] | [0.903, 0.428] | 4.600 |
    | 5 | [4.089, 1.988] | [0.899, 0.437] | 4.616 |
    | 10 | [4.088, 1.989] | [0.899, 0.437] | 4.618 |
    
    Converges to $\lambda_1 \approx 4.618$ and $\mathbf{v}_1 \approx [0.899, 0.437]^T$ in **10 iterations**.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does PCA use eigendecomposition to find principal components?", "options": ["PCA computes the SVD of the raw data matrix", "PCA computes eigenvectors of the covariance matrix; these are orthogonal directions of maximum variance, and eigenvalues equal the variance along each direction", "PCA finds the eigenvectors of the inverse covariance matrix", "PCA uses power iteration on the data matrix directly"], "correct": 1, "explanation": "The sample covariance matrix C = X^T X / (n-1) is symmetric PSD. Its eigenvectors form an orthogonal basis of directions of maximum variance, and each eigenvalue equals the variance explained along that direction. Projecting onto the top-k eigenvectors reduces dimensionality."}, {"question": "What does the spectral theorem guarantee for symmetric matrices?", "options": ["All eigenvalues are complex numbers", "Eigenvectors may not exist for repeated eigenvalues", "All eigenvalues are real, eigenvectors for distinct eigenvalues are orthogonal, and A = Q Lambda Q^T with Q orthogonal", "The matrix is always invertible"], "correct": 2, "explanation": "The spectral theorem guarantees that symmetric matrices have real eigenvalues, orthogonal eigenvectors, and can be decomposed as A = Q Lambda Q^T where Q is orthogonal. This is why PCA always yields orthogonal principal components."}, {"question": "How does PageRank use eigendecomposition?", "options": ["PageRank computes all eigenvectors of the web graph adjacency matrix", "PageRank finds the dominant eigenvector (eigenvalue 1) of the stochastic transition matrix, which represents the stationary distribution of a random walk", "PageRank uses the smallest eigenvalue to rank pages", "PageRank decomposes the Laplacian matrix of the web graph"], "correct": 1, "explanation": "The web graph transition matrix P is stochastic with dominant eigenvalue lambda_1 = 1. The corresponding eigenvector r is the PageRank vector — the stationary distribution of a random walk on the web. Power iteration r^{(t+1)} = P r^{(t)} converges to this eigenvector."}, {"question": "What&#39;s the connection between eigenvalues and matrix conditioning?", "options": ["The condition number kappa(A) = |lambda_max| / |lambda_min|, measuring sensitivity to perturbation", "Eigenvalues are unrelated to conditioning", "Condition number is always 1 for all matrices", "A large condition number means the matrix is well-conditioned"], "correct": 0, "explanation": "The condition number kappa(A) = |lambda_max| / |lambda_min| is the ratio of largest to smallest eigenvalue magnitude. A large condition number means the matrix is ill-conditioned — small perturbations in the input cause large changes in the output. This is why collinear features (causing near-zero eigenvalues) make normal equations numerically unstable."}]'>
</div>
