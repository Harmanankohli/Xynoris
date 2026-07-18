---
title: "Eigendecomposition"
tags:
  - linear-algebra
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Eigendecomposition

## TL;DR

Every matrix (transformation) has a few special directions where the transformation does something simple: it just stretches or shrinks things in that direction without rotating them. These special directions are called **eigenvectors**, and the stretch factor is called the **eigenvalue**. Think of kneading dough: most directions get twisted and folded, but some directions just get pulled longer or squished shorter. Finding these directions reveals the "skeleton" of a transformation. This is used in PCA (find the directions data varies most), Google's PageRank (the "most important page" direction), and understanding how fast neural network training converges.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "The Stretching Analogy"
        Imagine pressing on a rubber sheet with a matrix transformation. Most directions get rotated and stretched simultaneously — messy. But eigenvectors are special: they only get stretched (or flipped), not rotated. The eigenvalue tells you the stretching factor. Decomposing a matrix into its eigenvectors and eigenvalues is like finding the "natural axes" of the transformation.

    If $\mathbf{A}$ transforms $\mathbf{v}$ by only scaling it:

    $$\mathbf{A}\mathbf{v} = \lambda \mathbf{v}$$

    then $\mathbf{v}$ is an **eigenvector** and $\lambda$ is the corresponding **eigenvalue**.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Most arrows get rotated when a matrix acts on them, but an **eigenvector** is a rare arrow
        that only gets stretched or squished — never turned. Here **A** is the transformation
        machine, **v** is that special arrow, and **λ** (lambda) is the eigenvalue, its stretch
        factor. The equation **Av = λv** says: push **v** through the machine and what pops out is
        the same direction, just **λ** times the size. **λ = 2** doubles it, **λ = 0.5** halves it,
        **λ = −1** flips it completely around. Finding eigenvectors is like uncovering a
        transformation's "natural axes" — the directions that stay untangled.

    ???+ eli5 "🧸 Explain Like I'm 5"
        To find eigenvectors you first need the eigenvalues — the stretch factors. The move is to
        rearrange **Av = λv** into **(A − λI)v = 0** by subtracting **λ** times the identity
        matrix from **A**. For this to have a non-zero solution **v**, the rearranged matrix must
        be "flat" along some direction, which is exactly what a zero determinant means. The
        determinant **det(A − λI)** expands into a polynomial whose roots — the values that make
        it vanish — are the eigenvalues. For a 2×2 that's a quadratic you can solve by hand; for a
        1000×1000, a computer hunts the roots iteratively.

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

=== "Formal"

    ### The Eigenvalue Equation

    For a square $n \times n$ matrix $\mathbf{A}$, an **eigenvector** $\mathbf{v}$ is a special direction that the matrix only stretches or flips — never rotates. The stretch factor is the **eigenvalue** $\lambda$:

    $$\mathbf{A}\mathbf{v} = \lambda \mathbf{v}$$

    In plain English: applying $\mathbf{A}$ to $\mathbf{v}$ gives back the same direction, just scaled by $\lambda$. If $\lambda = 2$, the vector doubles in length. If $\lambda = -1$, it flips direction. If $\lambda = 0$, it collapses to zero.

    To find the eigenvalues, rearrange to $(\mathbf{A} - \lambda \mathbf{I})\mathbf{v} = \mathbf{0}$. This system has a non-trivial solution only when the determinant is zero:

    $$\det(\mathbf{A} - \lambda \mathbf{I}) = 0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        A lock-and-key problem: the first formula asks "which keys (directions) does this lock
        (matrix) leave perfectly in place — only changing their length, not their shape?" A
        key that the lock just makes longer or shorter by a fixed amount is an eigenvector;
        that length-change factor is the eigenvalue. To find out what length-changes are even
        possible, rearrange the lock equation so one side is zero — you are asking "when is
        there a key that the altered lock crushes to nothing?" The second formula, the
        characteristic polynomial, is the fingerprint equation for all legal length-change
        factors: set it to zero and solve for the factors, just like solving for the
        unknowns in a puzzle. Each solution is one of the lock's natural stretch factors.

    This equation is called the **characteristic polynomial** — it's a degree-$n$ polynomial in $\lambda$. Its roots (the values that make it equal zero) are the eigenvalues.

    ### Eigendecomposition

    If $\mathbf{A}$ has $n$ independent eigenvectors, the entire matrix can be expressed as three simple factors:

    $$\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^{-1}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        An orchestra with many instruments sounds complex, but you can describe it as a list
        of individual notes and how loud each one plays. The decomposition formula does the
        same thing for a matrix: the first piece (Q) lines up each instrument (eigenvector)
        side by side, the middle piece holds how loud each one plays (eigenvalue on the
        diagonal), and the last piece undoes the lineup when you are done. Written as a
        product, you get back the original sound exactly. The reason this is useful: once
        you know each instrument's individual volume, operations like "play everything twice
        as loud" (matrix power) just mean "double each individual volume" — no messy
        entanglement between instruments.

    where:
    - $\mathbf{Q}$ is a matrix whose columns are the $n$ eigenvectors: $\mathbf{Q} = [\mathbf{v}_1 \mid \mathbf{v}_2 \mid \cdots \mid \mathbf{v}_n]$
    - $\boldsymbol{\Lambda}$ is a diagonal matrix (zeros everywhere except the main diagonal) with eigenvalues $\lambda_1, \lambda_2, \dots, \lambda_n$ on the diagonal

    To multiply by $\mathbf{A}^{-1}$, undo the eigenvector arrangement and divide each eigenvalue by its reciprocal. This decomposition exists whenever $\mathbf{A}$ has $n$ independent eigenvectors — which holds for most matrices encountered in practice (the exception is matrices with repeated eigenvalues in certain degenerate cases).

    ### The Spectral Theorem

    For **symmetric** matrices (where $\mathbf{A} = \mathbf{A}^\top$ — every entry above the diagonal mirrors the entry below it), something stronger is guaranteed:

    1. All eigenvalues are real numbers (not complex).
    2. Eigenvectors for different eigenvalues are perpendicular to each other.
    3. $\mathbf{Q}$ can be chosen to be orthogonal: $\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}$, so the decomposition simplifies to $\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top$.

    Why this matters for PCA: a covariance matrix is always symmetric, so its eigenvectors are guaranteed to be perpendicular. That's why PCA always finds axes at right angles to each other.

    ### Diagonalization and Matrix Powers

    Once decomposed, matrix powers become trivial:

    $$\mathbf{A}^k = \mathbf{Q} \boldsymbol{\Lambda}^k \mathbf{Q}^{-1}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Compound interest: if your savings grow by a fixed percentage each month, after a
        hundred months you don't multiply by the rate a hundred times one-by-one — you just
        raise the rate to the hundredth power. Matrix powers work the same way once you know
        the eigenvalues. Each eigenvalue is its own "interest rate" for its natural direction.
        Raise all eigenvalues to the power you want, pack them back in the diagonal, and
        multiply by the eigenvector wrapper — done. PageRank uses this: repeatedly applying
        the web-link matrix is like accruing interest until the "richest page" direction (the
        leading eigenvector) dominates all the others, showing which page every random
        surfer eventually ends up on.

    Since $\boldsymbol{\Lambda}^k = \text{diag}(\lambda_1^k, \dots, \lambda_n^k)$, computing $\mathbf{A}^{100}$ reduces to raising scalars to the 100th power. This is the key insight behind PageRank.

    ### Connection to PCA

    Given a data matrix $\mathbf{X}$ with $n$ samples and $d$ features (centered so each feature has mean zero), the sample covariance matrix is:

    $$\mathbf{C} = \frac{1}{n-1} \mathbf{X}^\top \mathbf{X}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Hand out a survey to a thousand people with two questions: "how much coffee did you
        drink today?" and "how many hours were you focused?" For each person, multiply their
        two answers together and average across everyone — that one number tells you whether
        coffee and focus tend to rise and fall together. Do this for every pair of questions
        and arrange the results in a table: that is the covariance. The formula divides by
        one fewer than the number of people (a small bias-correction trick) and does all the
        pairings in one shot by multiplying the data table by its own flipped version. Every
        cell in the result captures one relationship between two survey questions.

    In plain English: $\mathbf{X}^\top \mathbf{X}$ computes the dot products between every pair of feature columns, capturing how features co-vary. Dividing by $n-1$ gives an unbiased estimate of the population covariance. The eigenvectors of $\mathbf{C}$ are the **principal components** — perpendicular directions sorted by how much the data varies along them. The eigenvalue $\lambda_i$ equals the variance explained by the $i$-th component. To reduce the data to $k$ dimensions, keep only the $k$ eigenvectors with the largest eigenvalues.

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

    ### PCA via Eigendecomposition (Detailed)

    Principal Component Analysis (PCA) is the most direct ML application of eigendecomposition. Given data matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$ (centered, meaning each feature has zero mean):

    $$\mathbf{C} = \frac{1}{n-1} \mathbf{X}^\top \mathbf{X}$$

    The covariance matrix $\mathbf{C}$ is symmetric positive semi-definite (PSD). By the spectral theorem:

    $$\mathbf{C} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You have a spreadsheet of student test scores across many subjects. The covariance
        formula (first equation) builds a square summary table where each cell asks: "do
        scores in subject A tend to be high whenever scores in subject B are high?" Multiply
        the spreadsheet by its own flipped copy and average — done, that is the covariance
        table. The second formula then cracks the table apart into its skeleton: a list of
        special study-topic directions (the eigenvectors, stored as columns of Q) and how
        much scores vary along each one (the eigenvalues on the diagonal of the middle piece).
        The transpose at the end is a free convenience because the covariance table is
        perfectly symmetric — inverting it costs nothing extra.

    where $\mathbf{Q}$'s columns are eigenvectors (principal directions) and $\boldsymbol{\Lambda}$ contains eigenvalues $\lambda_1 \geq \lambda_2 \geq \dots \geq \lambda_d \geq 0$.

    **Why this works:** The eigendecomposition of $\mathbf{C}$ finds orthogonal directions sorted by variance. $\mathbf{C}\mathbf{v} = \lambda \mathbf{v}$ means that projecting data onto $\mathbf{v}$ gives a random variable with variance $\lambda$. The first eigenvector (largest $\lambda$) is the direction of maximum variance. The second is the direction of maximum variance orthogonal to the first, and so on.

    **Dimensionality reduction:** Keep the top $k$ eigenvectors. Project $\mathbf{X}$ onto $\mathbf{Q}_k$ (the first $k$ columns):

    $$\mathbf{X}_{\text{PCA}} = \mathbf{X} \mathbf{Q}_k \in \mathbb{R}^{n \times k}$$

    The fraction of variance preserved is:

    $$\frac{\sum_{i=1}^k \lambda_i}{\sum_{i=1}^d \lambda_i}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Compressing a photo keeps only the most important color channels and throws away
        the rest. The first formula does the same with data: multiply all the data points by
        just the top few eigenvector columns (the "most important directions") and you get a
        slimmer version of the dataset with fewer columns. The second formula tells you how
        much you lost — add up the importance scores (eigenvalues) of the columns you kept,
        divide by all the importance scores together. If the top two directions capture 95 of
        the total, you kept 95% of the "signal" and threw away only 5% — almost no loss, but
        your data just got much smaller and faster to work with.

    **Mini-example:** 2D data with variance 9 along $[1, 0]$ and variance 1 along $[0, 1]$. Covariance $\mathbf{C} = \text{diag}(9, 1)$. Eigenvectors are the standard basis with eigenvalues 9 and 1. Keeping $k=1$ preserves $9/10 = 90\%$ of variance.

    **Connection to SVD:** PCA can also be computed via the SVD of $\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$. The right singular vectors $\mathbf{V}$ are the principal directions (same as $\mathbf{Q}$), and singular values $\sigma_i = \sqrt{\lambda_i (n-1)}$. SVD is numerically preferred for computing PCA, especially when $d > n$.

    ### Spectral Clustering

    Spectral clustering uses eigendecomposition of the graph Laplacian $\mathbf{L} = \mathbf{D} - \mathbf{A}$ (or its normalized form) to partition graph nodes into clusters:

    1. Compute the first $k$ eigenvectors of $\mathbf{L}$ (those with smallest eigenvalues).
    2. Form matrix $\mathbf{U} \in \mathbb{R}^{n \times k}$ with these eigenvectors as columns.
    3. Treat each row of $\mathbf{U}$ as a point in $\mathbb{R}^k$ and run k-means.

    **Why this works:** The Rayleigh quotient $\frac{\mathbf{x}^\top \mathbf{L} \mathbf{x}}{\mathbf{x}^\top \mathbf{x}} = \frac{\sum_{i,j} A_{ij}(x_i - x_j)^2}{\sum_i x_i^2}$ measures the "smoothness" of $\mathbf{x}$ over the graph. The eigenvectors with smallest eigenvalues minimize this — they assign similar values to nodes that should be in the same cluster. This is a relaxed solution to the normalized cut (Ncut) problem.

    **Mini-example:** A graph with two densely connected components and sparse cross-edges. $\mathbf{L}$ has eigenvalues $[0, \epsilon, \dots]$ where $\epsilon$ is small (the "gap" between clusters). The eigenvector for $\lambda_2$ has nearly constant values within each cluster and a sharp change between clusters — thresholding it recovers the partition.

    ### Laplacian Eigenmaps (Spectral Embedding)

    Laplacian Eigenmaps is a nonlinear dimensionality reduction technique that preserves local neighborhood structure:

    1. Build a neighborhood graph (k-NN or $\epsilon$-ball) from the data.
    2. Assign edge weights via heat kernel: $w_{ij} = \exp(-\|x_i - x_j\|^2 / \sigma^2)$.
    3. Compute the graph Laplacian $\mathbf{L}$.
    4. Find the $k$ eigenvectors with smallest non-zero eigenvalues.
    5. Use these eigenvectors as the low-dimensional embedding.

    The mapping preserves locality: points that are close in the original space remain close in the embedding. This is the foundation of spectral methods in manifold learning.

    ### Spectral Graph Theory and GNNs

    Modern graph neural networks (GCNs) are derived from spectral graph theory:

    - The normalized graph Laplacian $\mathbf{L}_{\text{sym}} = \mathbf{I} - \mathbf{D}^{-1/2} \mathbf{A} \mathbf{D}^{-1/2}$ has eigenvalues in $[0, 2]$.
    - Graph convolution is defined in the spectral domain: filter the graph signal by multiplying its graph Fourier transform (projection onto Laplacian eigenvectors) by a spectral filter.
    - The GCN propagation rule $\mathbf{H}^{(k+1)} = \sigma(\tilde{\mathbf{D}}^{-1/2} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-1/2} \mathbf{H}^{(k)} \mathbf{W}^{(k)})$ is a first-order approximation of a spectral filter using Chebyshev polynomials.

    The eigendecomposition of the Laplacian reveals the graph's "frequency" components — the eigenvectors corresponding to small eigenvalues are smooth over the graph (low-frequency), and those with large eigenvalues capture rapid changes (high-frequency). GCNs act as low-pass filters, smoothing node features over the graph structure.

    ### Spectral Theorem and Its Implications

    The spectral theorem for real symmetric matrices is the bedrock of spectral methods:

    > Every real symmetric matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$ can be decomposed as $\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top$ where $\mathbf{Q}$ is orthogonal ($\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}$) and $\boldsymbol{\Lambda}$ contains real eigenvalues.

    **This guarantees:**
    - Orthogonal eigenvectors — clean separation of directions
    - Real eigenvalues — interpretable magnitudes
    - Diagonalizable — the decomposition is always possible (no defective matrices)

    This is why eigendecomposition appears everywhere in ML: covariance matrices (PCA), kernel matrices (kernel PCA, spectral clustering), Laplacian matrices (graph methods), and Hessian matrices (optimization) are all symmetric PSD.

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

<div class="topic-nav" data-graph='{"current":{"id":"eigendecomposition","label":"Eigendecomposition","url":"./"},"next":[{"id":"svd","label":"Singular Value Decomposition","url":"./svd.md"}],"prereqs":[{"id":"vectors-matrices","label":"Vectors &amp; Matrices","url":"./vectors-matrices.md","desc":"Vector spaces and linear independence"}],"related":[{"id":"matrix-calculus","label":"Matrix Calculus","url":"./matrix-calculus.md","desc":"Hessian eigenvalues for optimization"},{"id":"dimensionality-reduction","label":"Dimensionality Reduction","url":"../../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md","desc":"PCA as eigendecomposition"},{"id":"sgd-variants","label":"SGD Variants","url":"../../deep-learning/optimization/sgd-variants.md","desc":"Second-order methods"},{"id":"linear-regression","label":"Linear Regression","url":"../../ml-fundamentals/supervised-learning/linear-regression.md","desc":"Ridge regression and eigenvalues"}]}'></div>

## References

- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Chapters 6-7.
- Page, L., Brin, S., Motwani, R., & Winograd, T. (1999). *The PageRank Citation Ranking: Bringing Order to the Web.*
- Shewchuk, J. R. (1994). *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain.* (Excellent intuition on eigenvalues and conditioning.)
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 4: Numerical Computation.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does PCA use eigendecomposition to find principal components?", "options": ["PCA computes the SVD of the raw data matrix", "PCA computes eigenvectors of the covariance matrix; these are orthogonal directions of maximum variance, and eigenvalues equal the variance along each direction", "PCA finds the eigenvectors of the inverse covariance matrix", "PCA uses power iteration on the data matrix directly"], "correct": 1, "explanation": "The sample covariance matrix C = X^T X / (n-1) is symmetric PSD. Its eigenvectors form an orthogonal basis of directions of maximum variance, and each eigenvalue equals the variance explained along that direction. Projecting onto the top-k eigenvectors reduces dimensionality."}, {"question": "What does the spectral theorem guarantee for symmetric matrices?", "options": ["All eigenvalues are complex numbers", "Eigenvectors may not exist for repeated eigenvalues", "All eigenvalues are real, eigenvectors for distinct eigenvalues are orthogonal, and A = Q Lambda Q^T with Q orthogonal", "The matrix is always invertible"], "correct": 2, "explanation": "The spectral theorem guarantees that symmetric matrices have real eigenvalues, orthogonal eigenvectors, and can be decomposed as A = Q Lambda Q^T where Q is orthogonal. This is why PCA always yields orthogonal principal components."}, {"question": "How does PageRank use eigendecomposition?", "options": ["PageRank computes all eigenvectors of the web graph adjacency matrix", "PageRank finds the dominant eigenvector (eigenvalue 1) of the stochastic transition matrix, which represents the stationary distribution of a random walk", "PageRank uses the smallest eigenvalue to rank pages", "PageRank decomposes the Laplacian matrix of the web graph"], "correct": 1, "explanation": "The web graph transition matrix P is stochastic with dominant eigenvalue lambda_1 = 1. The corresponding eigenvector r is the PageRank vector — the stationary distribution of a random walk on the web. Power iteration r^{(t+1)} = P r^{(t)} converges to this eigenvector."}, {"question": "What&#39;s the connection between eigenvalues and matrix conditioning?", "options": ["The condition number kappa(A) = |lambda_max| / |lambda_min|, measuring sensitivity to perturbation", "Eigenvalues are unrelated to conditioning", "Condition number is always 1 for all matrices", "A large condition number means the matrix is well-conditioned"], "correct": 0, "explanation": "The condition number kappa(A) = |lambda_max| / |lambda_min| is the ratio of largest to smallest eigenvalue magnitude. A large condition number means the matrix is ill-conditioned — small perturbations in the input cause large changes in the output. This is why collinear features (causing near-zero eigenvalues) make normal equations numerically unstable."}]'>
</div>

<div class="flashcard-deck" data-deck-id="eigendecomposition" data-cards='[
  {"front": "What does the spectral theorem guarantee for symmetric matrices?", "back": "All eigenvalues are real, eigenvectors for distinct eigenvalues are orthogonal, and A = Q Lambda Q^T with Q orthogonal."},
  {"front": "How does PCA use eigendecomposition?", "back": "PCA computes eigenvectors of the covariance matrix, which are orthogonal directions of maximum variance. Eigenvalues equal variance along each direction."},
  {"front": "What is the condition number of a matrix and why does it matter?", "back": "Condition number = max eigenvalue / min eigenvalue. A high condition number indicates an ill-conditioned matrix where small input changes cause large output changes."},
  {"front": "What does a zero eigenvalue tell you about a matrix?", "back": "A zero eigenvalue means the matrix is singular (non-invertible). The corresponding eigenvector lies in the null space, and the matrix has a nontrivial kernel."},
  {"front": "How do power iteration and its variants find eigenvalues?", "back": "Power iteration repeatedly multiplies a random vector by the matrix, converging to the dominant eigenvector. Inverse iteration finds the smallest eigenvalue by using the inverse."},
  {"front": "What is the relationship between the trace of a matrix and its eigenvalues?", "back": "The trace equals the sum of eigenvalues (tr(A) = sum lambda_i). The determinant equals the product of eigenvalues (det(A) = prod lambda_i)."}
]'></div>

