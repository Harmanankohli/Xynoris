---
title: "Vectors & Matrices"
tags:
  - linear-algebra
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Vectors & Matrices

## TL;DR

A **vector** is just an ordered list of numbers — for example, a row of values describing one data sample (height: 5.9, weight: 170, age: 30). A **matrix** is a table of numbers — for example, a whole dataset where every row is one sample and every column is one feature. Matrix multiplication is the core arithmetic operation of machine learning: every time a neural network processes an input, it is doing matrix multiplication. Understanding how these tables combine and transform is the foundation for understanding every ML algorithm.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "The Spreadsheet Analogy"
        Think of a matrix as a spreadsheet where each row is a data sample and each column is a feature. A vector is a single row (or column) of that spreadsheet. Matrix multiplication chains transformations: rotate, scale, shear — all in one operation. When you train a neural network, you're finding the right matrix (weight) that transforms inputs into useful outputs.

    A vector $\mathbf{v} \in \mathbb{R}^n$ is an ordered list of $n$ real numbers. Geometrically, it's an arrow from the origin to a point in $n$-dimensional space. A matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ is a rectangular array of numbers that defines a linear map $\mathbb{R}^n \to \mathbb{R}^m$.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **Linear independence** checks whether any of your arrows is secretly a copy of the others.
        The test **c₁v₁ + … + cₖvₖ = 0** asks: can a mixture of them cancel back to the origin? If
        the *only* way is to use all-zero mixing weights, they're independent; if some non-zero mix
        lands at the origin, one arrow is just riding on the shoulders of the rest, so they're
        dependent. The **span** is every point you can reach by stretching and adding your arrows —
        "what territory can I cover with just these directions?" A **basis** is the smallest
        independent set that can reach every corner of the space.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Matrix multiplication combines two rectangular tables into a third by threading paths
        through a shared middle dimension. Think of **A** as routes from **k** hubs to **m**
        cities and **B** as routes from **n** towns to those same **k** hubs; then entry
        **(AB)ᵢⱼ** tallies every way to travel from town **j** to city **i** via one hub
        **ℓ**. The recipe **(AB)ᵢⱼ = Σ Aᵢℓ B_ℓⱼ** says: for each hub, multiply the two legs and
        add them up. That "sum over paths" pattern is exactly why matrix multiplication is the
        workhorse of ML — each neural-network layer is one big weighted sum over many
        intermediate connections.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A norm is just a ruler for measuring how "big" a vector or matrix is, and different norms
        use different rulers. **L1** (Manhattan) adds absolute values — total blocks walked in a
        grid city, ignoring direction. **L2** (Euclidean) is the ordinary straight-line length —
        square each part, sum, square-root. For matrices, the **Frobenius norm** unrolls the table
        into one long vector and takes its L2 length, i.e. the total "energy" of all entries. The
        **Lp norm** generalizes this by raising to power **p** then taking the **p**-th root, and
        the **spectral norm** (largest singular value) measures the most any single direction can
        be stretched. In ML, L1 regularization drives unimportant weights all the way to zero
        (feature selection) while L2 shrinks them evenly (weight decay) — the norm you pick
        defines what "small" means for your model.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Projection answers a simple question: for a point **y** floating in space, what's the
        closest point that actually lies on a given flat surface (the column space of **A**)?
        The formula **ŷ = A(AᵀA)⁻¹Aᵀy** drops a perpendicular from **y** onto that surface — the
        spot on the floor directly under a hanging light. The projection matrix **P** is
        idempotent: project twice and nothing changes, because once you're on the floor, another
        perpendicular keeps you put. The leftover **y − ŷ** dangles at a right angle to the
        surface, just like the string from the light to its shadow. That's the geometry behind
        least squares: the best prediction is exactly the foot of the perpendicular from the
        observed point onto the column space.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A matrix is positive semi-definite (PSD) when *every* weighted blend of its entries comes
        out non-negative. The covariance matrix **Σ** is always PSD because it measures how data
        spreads. Its definition **Σ = E[(X − μ)(X − μ)ᵀ]** takes each point **X**, subtracts the
        average **μ**, multiplies the deviation by itself (outer product), and averages. The
        quadratic form **aᵀΣa = Var(aᵀX)** asks: "project the data onto direction **a** — what's
        the variance?" Variance can't be negative — data can't be "negatively spread out" — so the
        answer is always ≥ 0, which proves **Σ** is PSD. That's useful because PSD matrices behave
        nicely: all eigenvalues are non-negative, PCA works cleanly, and optimization over them
        stays well-behaved.

=== "Formal"

    ### Vector Spaces and Subspaces

    A **vector space** is a collection of vectors where you can freely add any two together, or multiply any one by a number, and always stay within the collection. Think of all 2D arrows starting at the origin: adding two arrows or stretching one always gives another 2D arrow. A **subspace** is a smaller collection inside a vector space that has the same property — for example, all arrows along a single line through the origin.

    **Linear independence**: A set of vectors is independent if none of them can be built by combining the others. Formally, vectors $\{\mathbf{v}_1, \dots, \mathbf{v}_k\}$ are linearly independent when the only set of weights $c_1, \dots, c_k$ (real numbers) that makes the weighted sum equal zero is all-zeros:

    $$c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2 + \cdots + c_k \mathbf{v}_k = \mathbf{0}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture a tub of paints — red, blue, and yellow. Mix them in some amounts and you get
        a new color. Now ask: is there any combination of amounts (not all zero) that gives you
        back "nothing" — completely clear, no color at all? For real paint that's impossible,
        because each color adds something. The formula says the same thing for arrows: mix them
        with weights and check if the result is the zero arrow (a dot, no direction, no length).
        If the only mix that gives you "nothing" uses zero of every arrow, then none of the
        arrows is secretly hiding inside the others — they are independent. Find even one
        non-zero mix that collapses to nothing, and you know one arrow is just a disguised
        copy of the rest.

    Here $c_1, \dots, c_k$ are scalars (real numbers). If any non-trivial combination yields zero, the vectors are **linearly dependent** — one can be written as a combination of the others. For example, $\mathbf{v}_1 = [1, 0]$, $\mathbf{v}_2 = [2, 0]$ are dependent because $2\mathbf{v}_1 - \mathbf{v}_2 = \mathbf{0}$.

    **Span**: The span of $\{\mathbf{v}_1, \dots, \mathbf{v}_k\}$ is the set of all points reachable by linear combinations:

    $$\text{span}(\mathbf{v}_1, \dots, \mathbf{v}_k) = \left\{ \sum_{i=1}^k c_i \mathbf{v}_i \;\middle|\; c_i \in \mathbb{R} \right\}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of a music box with just a few buttons — say a low note and a high note. You can
        press each button for any length of time, play them together, or hold one louder than
        the other. The span is the complete catalogue of every sound you could ever make with
        that box: all the blends, all the volumes, all the overlaps. The curly-brace formula
        just says "collect every possible blend of these starting notes." If your two notes
        together can produce any sound a full orchestra can, they span the whole concert hall.
        If they can only do a narrow range of tones, the span is small. More starting notes
        (more buttons) usually means a bigger catalogue — more territory you can reach.

    Read this as: slide the scalars $c_i$ over all real numbers, and collect every point you can land on. If the vectors span the whole space, you can reach anywhere.

    **Basis**: A basis is a linearly independent set that spans the entire space. Every basis of $\mathbb{R}^n$ has exactly $n$ vectors.

    ### Matrix Operations

    **Matrix multiplication**: Say $\mathbf{A}$ has $m$ rows and $k$ columns, and $\mathbf{B}$ has $k$ rows and $n$ columns. (The notation $\mathbf{A} \in \mathbb{R}^{m \times k}$ is shorthand for exactly that.) Each entry of the product $\mathbf{AB}$ is a dot product between one row of $\mathbf{A}$ and one column of $\mathbf{B}$:

    $$(\mathbf{AB})_{ij} = \sum_{\ell=1}^{k} A_{i\ell} B_{\ell j}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture a toy factory with two assembly stations. Station B turns raw plastic into
        half-built toys. Station A then takes those half-built toys and finishes them. To find
        out the total cost of producing final toy number j for customer i, you add up every
        possible path through the factory: cost to make each half-built piece (from station B)
        times the cost to finish it (at station A). The subscript in the middle counts which
        half-built piece you're passing through — you do this for every possible middle piece
        and sum them all up. That total is entry (i, j) of the combined table. The two tables
        are really just the two stations written as grids; chaining them together merges the
        whole factory into one single step.

    In words: the entry at position $(i, j)$ takes row $i$ of $\mathbf{A}$, multiplies it element-by-element against column $j$ of $\mathbf{B}$, then sums up all those products. The inner dimension $k$ must match. The result $\mathbf{AB}$ has $m$ rows and $n$ columns.

    **Transpose**: $(\mathbf{A}^\top)_{ij} = A_{ji}$ — flipping rows and columns. If $A$ had entry 5 in row 2, column 3, then $A^\top$ has entry 5 in row 3, column 2. Key properties:

    - $(\mathbf{AB})^\top = \mathbf{B}^\top \mathbf{A}^\top$ — the order reverses when you transpose a product
    - $(\mathbf{A}^\top)^\top = \mathbf{A}$ — transposing twice gives you back the original

    **Inverse**: A square $n \times n$ matrix $\mathbf{A}$ is invertible if there is another matrix $\mathbf{A}^{-1}$ such that multiplying them gives the identity matrix: $\mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$. Think of it like a number's reciprocal: $3 \times (1/3) = 1$. A matrix is invertible if and only if its determinant $\det(\mathbf{A}) \neq 0$ (a zero determinant means the matrix squishes space flat, losing information).

    **Rank**: The rank of a matrix is the number of truly independent directions in its columns — how many columns cannot be built from the others. For a matrix with $m$ rows and $n$ columns, the rank is at most $\min(m, n)$.

    ### Norms

    Norms measure the "size" of vectors and matrices. The choice of norm encodes what "small" means — and different choices produce different regularization behavior.

    **L1 norm** (Manhattan distance) — sum of absolute values:

    $$\|\mathbf{x}\|_1 = \sum_{i=1}^{n} |x_i|$$

    What this means in practice: the L1 norm adds up the absolute values of each component, ignoring sign. For $\mathbf{x} = [3, -4]$, $\|\mathbf{x}\|_1 = 7$.

    **L2 norm** (Euclidean distance) — square root of sum of squares:

    $$\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^{n} x_i^2}$$

    This is the familiar Pythagorean distance. For $\mathbf{x} = [3, -4]$, $\|\mathbf{x}\|_2 = 5$.

    **Frobenius norm** (for matrices) — treat every entry of the matrix as one number in a long list, then apply the L2 norm to that list:

    $$\|\mathbf{A}\|_F = \sqrt{\sum_{i=1}^{m} \sum_{j=1}^{n} A_{ij}^2}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        These three formulas are just three different scorecards for "how big is this list of
        numbers?" The first scorecard (L1) adds up every number's size, treating negatives as
        positive — like counting all the steps you took in a city, regardless of direction.
        The second scorecard (L2) squares each number first, sums them, then takes the square
        root — that gives the straight-line distance from start to finish, ignoring all the
        zigzags. The third scorecard (Frobenius) does the same L2 trick but for an entire
        grid of numbers: unroll the grid into one long strip, then measure its straight-line
        length. All three answer "how much stuff is in here?" — they just disagree on what
        counts as "a lot." The choice of scorecard tells a learning algorithm what it means
        for a set of weights to be "small."

    In plain English: square every entry in the matrix, sum them all up, then take the square root. This measures the overall "energy" or magnitude of the entire matrix.

    **$\ell_p$ norm** (general form) — a family of norms parameterized by $p$:

    $$\|\mathbf{x}\|_p = \left(\sum_{i=1}^{n} |x_i|^p\right)^{1/p}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        This is the "dial" that controls how picky your scorecard is about large numbers.
        When the dial is set to 1, every number counts equally — three 4s and one 12 look
        the same (both add to 12). Crank the dial up and the scorecard starts paying much
        more attention to whichever number is biggest: one 12 starts to dominate over three
        4s. Crank it all the way to infinity and the scorecard ignores everything except the
        single largest number. Raising to a power and then taking the matching root is the
        math trick that keeps the final score on the same scale no matter what the dial
        says. Choosing the right dial setting is how you tell a model whether to worry about
        many small mistakes or one big one.

    Setting $p=1$ gives the L1 norm (sum of absolute values); $p=2$ gives the familiar Euclidean length. As $p$ increases, the norm is increasingly dominated by the largest component.

    **Spectral norm** (for matrices) — measures the maximum stretching the matrix can do:

    $$\|\mathbf{A}\|_2 = \sigma_{\max}(\mathbf{A})$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of a matrix as a stretching machine: you feed in a rubber band pointing any
        direction, and the machine stretches it. Some directions get stretched a lot, others
        barely at all. The spectral norm is simply the longest the machine can ever make a
        rubber band — no matter which way you feed it in, this is the worst-case stretch
        factor. A small spectral norm means the machine is gentle and won't blow anything up;
        a large one means some directions can be massively amplified. In deep learning, keeping
        this stretch factor under control (via spectral normalization) stops signals from
        exploding as they pass through layer after layer.

    $\sigma_{\max}$ is the largest singular value of $\mathbf{A}$ — the most any input direction can be amplified by the matrix.

    In ML, L1 norms encourage sparsity (used in Lasso), while L2 norms discourage large weights (used in Ridge regularization). The choice of norm encodes your prior about what "small" means for model parameters.

    ### Dot Product and Outer Product

    The **dot product** $\mathbf{u}^\top \mathbf{v} = \sum_i u_i v_i = \|\mathbf{u}\|\|\mathbf{v}\|\cos\theta$ measures alignment between vectors. It is the foundation of similarity metrics, attention mechanisms, and kernel methods.

    The **outer product** $\mathbf{u} \mathbf{v}^\top \in \mathbb{R}^{m \times n}$ produces a rank-1 matrix. It appears in:
    - The covariance matrix: $\boldsymbol{\Sigma} = \frac{1}{n}\sum_{i=1}^n (\mathbf{x}_i - \boldsymbol{\mu})(\mathbf{x}_i - \boldsymbol{\mu})^\top$
    - Rank-1 updates: $\mathbf{A} + \mathbf{u}\mathbf{v}^\top$
    - The attention mechanism: $\text{softmax}(\mathbf{q}\mathbf{k}^\top / \sqrt{d})\mathbf{v}$

    ### Orthogonality and Projections

    Two vectors are **orthogonal** (perpendicular) if their dot product is zero: $\mathbf{u}^\top \mathbf{v} = 0$. An **orthogonal matrix** $\mathbf{Q}$ has the special property $\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}$ — its columns are all perpendicular to each other and each has length 1. Orthogonal matrices preserve distances and angles — they represent rotations and reflections without any stretching.

    The **projection** of $\mathbf{y}$ onto the column space of $\mathbf{A}$ is the closest point in that column space to $\mathbf{y}$. That closest point comes from solving a linear system:

    $$\hat{\mathbf{y}} = \mathbf{A}(\mathbf{A}^\top \mathbf{A})^{-1} \mathbf{A}^\top \mathbf{y}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You're at a bus stop (that's your target point) and you want the nearest point on
        a nearby straight road (that's the column space — a flat surface). The formula finds
        exactly where on that road is closest to your bus stop. First it figures out the
        road's orientation, then it drops you straight down onto it — the shortest possible
        detour. The result is the closest bus stop on the road, not just any stop. The clever
        part is that "straight down" always lands perpendicular to the road: there is no
        tilting or sliding. That perpendicular drop is why the leftover gap between you and
        the road is always at a right angle — and it's the foundation of every least-squares
        fit you'll ever use.

    The matrix $\mathbf{P} = \mathbf{A}(\mathbf{A}^\top \mathbf{A})^{-1} \mathbf{A}^\top$ is the **projection matrix**. It has two key properties: it is symmetric ($\mathbf{P} = \mathbf{P}^\top$), and applying it twice gives the same result as applying it once ($\mathbf{P}^2 = \mathbf{P}$) — because projecting a point that's already on the surface leaves it unchanged. Projection is the core of least squares: the error vector $\mathbf{y} - \hat{\mathbf{y}}$ is always perpendicular to the column space of $\mathbf{A}$.

    ### Matrix Decompositions Overview

    Matrix decompositions factor a matrix into products of simpler matrices, each revealing different structure:

    | Decomposition | Form | Requirements | Reveals |
    |---|---|---|---|
    | LU | $\mathbf{A} = \mathbf{L}\mathbf{U}$ | Square, invertible | Solving linear systems efficiently |
    | QR | $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | Any matrix with independent columns | Numerically stable least squares |
    | Eigendecomposition | $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^{-1}$ | Square matrix with $n$ independent eigenvectors | Natural stretch directions and amounts |
    | SVD | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ | Any matrix (rectangular, singular, non-symmetric) | Rank, low-rank approximation, data compression |

    ### Positive Definite and Semi-Definite Matrices

    A symmetric $n \times n$ matrix $\mathbf{A}$ has a special property called the **quadratic form**: for any vector $\mathbf{x}$, you can compute $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ — a single number. This measures how the matrix "responds" to that direction.

    - **Positive definite (PD)**: $\mathbf{x}^\top \mathbf{A} \mathbf{x} > 0$ for every non-zero $\mathbf{x}$ — always gives a positive number, no matter which direction you test
    - **Positive semi-definite (PSD)**: $\mathbf{x}^\top \mathbf{A} \mathbf{x} \geq 0$ for all $\mathbf{x}$ — never negative, but can be zero in some directions

    **Why the covariance matrix is PSD**: The covariance matrix $\boldsymbol{\Sigma}$ measures how data spreads across features. It is computed as the average outer product of the data points after centering (subtracting the mean $\boldsymbol{\mu}$):

    $$\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You're tracking two friends — one who likes hot chocolate and one who likes cookies.
        Every day you write down how far each friend's mood is from their usual mood (subtract
        the average). Then you pair those two mood-gaps together: if both are in a good mood
        on the same days and both grumpy on the same days, the pairing is big and positive.
        If one is happy when the other is grumpy, the pairing is negative. The formula does
        exactly this for every day and averages the pairings into one table. That table (the
        covariance) records which mood swings travel together and which ones go in opposite
        directions — the same idea works for any features in your dataset, not just friends'
        moods.

    For any direction $\mathbf{a}$, the quantity $\mathbf{a}^\top \boldsymbol{\Sigma} \mathbf{a}$ equals the variance of the data when projected onto that direction. Variance is always $\geq 0$ (data can't be "negatively spread"), so $\boldsymbol{\Sigma}$ is always PSD:

    $$\mathbf{a}^\top \boldsymbol{\Sigma} \mathbf{a} = \text{Var}(\mathbf{a}^\top \mathbf{X}) \geq 0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Pick any direction you like — say "half hot-chocolate mood, half cookie mood." Now
        squish all your data onto that one direction, as if you're reading a single dial that
        blends both moods together. The dial reading will wiggle up and down across days —
        some days high, some days low. That wiggle is the spread of the squished data, and
        spread can never be negative (data either wiggles or it doesn't; it can't wiggle
        backward). The formula confirms this: no matter which direction you pick, you always
        get a non-negative answer. A covariance table with this guarantee is called positive
        semi-definite, and it's what makes the whole structure well-behaved for things like
        finding the directions that wiggle the most (PCA).

    **Concrete example**: If data has two features with variances 4 and 9 and covariance 2, then $\boldsymbol{\Sigma} = \begin{bmatrix}4 & 2 \\ 2 & 9\end{bmatrix}$. For any direction $\mathbf{a}$, $\mathbf{a}^\top \boldsymbol{\Sigma} \mathbf{a} \geq 0$ — try $\mathbf{a} = [1, -1]^\top$: $4 - 2 - 2 + 9 = 9 \geq 0$.

## Visual Explanation

```mermaid
graph TD
    A["Vector Space R^n"] --> B["Subspace"]
    A --> C["Basis"]
    C --> D["Linearly Independent Set<br/>Spanning the Space"]
    B --> E["Column Space of A"]
    B --> F["Null Space of A"]
    G["Matrix A in R^m×n"] --> H["Linear Map: R^n → R^m"]
    H --> E
    H --> F
    G --> I["Properties"]
    I --> J["Rank"]
    I --> K["Determinant"]
    I --> L["Inverse (if det ≠ 0)"]
    M["Norms"] --> N["L1: Sparsity"]
    M --> O["L2: Euclidean"]
    M --> P["Frobenius: Matrix Size"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Linear combination**: $\mathbf{y} = c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \cdots + c_k\mathbf{v}_k$ where $c_i$ are scalars
2. **Matrix-vector product**: $\mathbf{y} = \mathbf{A}\mathbf{x}$, where $y_i = \sum_j A_{ij} x_j$
3. **L2 norm**: $\|\mathbf{x}\|_2 = \sqrt{\mathbf{x}^\top \mathbf{x}}$ — Euclidean distance from origin.
4. **Matrix Frobenius norm**: $\|\mathbf{A}\|_F = \sqrt{\text{tr}(\mathbf{A}^\top \mathbf{A})}$ — treats matrix as a stacked vector.
5. **Positive semi-definite condition**: $\mathbf{x}^\top \mathbf{A} \mathbf{x} \geq 0 \;\; \forall \mathbf{x}$ — all quadratic forms non-negative.
6. **Rank-nullity theorem**: $\text{rank}(\mathbf{A}) + \text{nullity}(\mathbf{A}) = n$ for $\mathbf{A} \in \mathbb{R}^{m \times n}$

## Code Implementation

```python
import numpy as np

# --- Vector Operations ---
v = np.array([1.0, 2.0, 3.0])
w = np.array([4.0, 5.0, 6.0])

# Linear combination
y = 2 * v + 3 * w  # [14, 19, 24]

# Norms
l1_norm = np.linalg.norm(v, ord=1)       # 6.0
l2_norm = np.linalg.norm(v, ord=2)       # 3.742
linf_norm = np.linalg.norm(v, ord=np.inf) # 3.0

# --- Matrix Operations ---
A = np.array([[1, 2], [3, 4], [5, 6]])  # 3x2
B = np.array([[7, 8, 9], [10, 11, 12]]) # 2x3

# Matrix multiplication
C = A @ B  # 3x3 matrix

# Transpose
AT = A.T  # 2x3

# Rank
rank = np.linalg.matrix_rank(A)  # 2

# Inverse (for square matrices)
D = np.array([[1, 2], [3, 4]])
D_inv = np.linalg.inv(D)
assert np.allclose(D @ D_inv, np.eye(2))

# Frobenius norm
frob = np.linalg.norm(A, 'fro')

# --- Positive Semi-Definiteness Check ---
def is_psd(M, tol=1e-8):
    """Check if a symmetric matrix is PSD via eigenvalues."""
    if not np.allclose(M, M.T):
        return False
    eigenvalues = np.linalg.eigvalsh(M)
    return np.all(eigenvalues >= -tol)

# Covariance matrix is always PSD
X = np.random.randn(100, 3)
cov = np.cov(X, rowvar=False)
print(f"Covariance is PSD: {is_psd(cov)}")  # True

# Gram matrix X^T X is always PSD
gram = X.T @ X
print(f"Gram matrix is PSD: {is_psd(gram)}")  # True

# --- Projections ---
# Project y onto column space of A
A = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
y = np.array([3.0, 2.0, 4.0])

# Projection matrix P = A (A^T A)^{-1} A^T
ATA_inv = np.linalg.inv(A.T @ A)
P = A @ ATA_inv @ A.T

# Project
y_hat = P @ y
residual = y - y_hat

print(f"Projection: {y_hat}")
print(f"Residual: {residual}")
print(f"P is idempotent: {np.allclose(P @ P, P)}")
print(f"Residual orthogonal to col space: {np.allclose(A.T @ residual, 0, atol=1e-10)}")

# --- Dot Product and Cosine Similarity ---
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

u = np.array([1, 2, 3])
v = np.array([4, 5, 6])
print(f"Cosine similarity: {cosine_similarity(u, v):.4f}")

# Outer product (rank-1 matrix)
outer = np.outer(u, v)
print(f"Outer product rank: {np.linalg.matrix_rank(outer)}")  # 1
```

## Interview Angle

!!! info "What Interviewers Probe"
    - **Conceptual**: "What does it mean for vectors to be linearly independent? Why does it matter in ML?"
    - **Practical**: "You have a design matrix $X$ with more features than samples. What happens to $X^\top X$ and why is that a problem?"
    - **Theoretical**: "Why must the covariance matrix be positive semi-definite? Can you prove it?"
    - **Applied**: "You're building a recommendation system with a user-item matrix. What does the rank tell you about the latent factors?"

## Common Follow-Up Questions

**Q: What happens if the columns of a matrix are not linearly independent?**

A: The matrix is rank-deficient. $X^\top X$ becomes singular (non-invertible), which means you cannot compute the closed-form OLS solution $(X^\top X)^{-1} X^\top y$. In practice, you add regularization ($X^\top X + \lambda I$) to make it invertible.

**Q: Why is L1 regularization used for feature selection but not L2?**

A: The L1 ball has "corners" (vertices on the axes), so the optimization is likely to hit a corner where some weights are exactly zero. The L2 ball is smooth, so weights shrink toward zero but rarely reach it. Geometrically, L1's unit ball intersects the contours of the loss function at axes.

**Q: What is the relationship between rank and the number of "useful" dimensions?**

A: The rank of a data matrix $X \in \mathbb{R}^{n \times d}$ tells you the effective dimensionality of the data. If $\text{rank}(X) = r < d$, the data lies in an $r$-dimensional subspace of $\mathbb{R}^d$, meaning $d - r$ features are redundant combinations of others.

**Q: Can a non-square matrix have an inverse?**

A: No, but it can have a **pseudoinverse** (Moore-Penrose inverse) $\mathbf{A}^+ = (\mathbf{A}^\top \mathbf{A})^{-1} \mathbf{A}^\top$ for full-column-rank $\mathbf{A}$. This is exactly what appears in the normal equations for least squares.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Confusing $\mathbf{A}\mathbf{B}$ with $\mathbf{B}\mathbf{A}$**: Matrix multiplication is not commutative. $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ in general. This trips up people when simplifying matrix expressions.
    - **Assuming all matrices have inverses**: Only square, full-rank matrices are invertible. In ML, $X^\top X$ is often ill-conditioned or singular — that's why we add $\lambda I$ in Ridge regression.
    - **Forgetting that $\text{rank}(AB) \leq \min(\text{rank}(A), \text{rank}(B))$**: Multiplying by a rank-deficient matrix can destroy information. This matters in low-rank approximations.
    - **Confusing PSD with PD**: A covariance matrix can be singular (PSD but not PD) when features are perfectly correlated. All eigenvalues are $\geq 0$, but some may equal zero.

## Connections

- [Eigendecomposition](./eigendecomposition.md) — Diagonalizing a matrix reveals its eigenstructure, built on the foundations of vector spaces and rank.
- [Singular Value Decomposition](./svd.md) — SVD generalizes eigendecomposition to non-square matrices and connects directly to matrix rank.
- [Matrix Calculus](./matrix-calculus.md) — Gradients, Jacobians, and Hessians extend vector/matrix operations into calculus.
- [Linear Regression](../../ml-fundamentals/supervised-learning/linear-regression.md) — The normal equation $X^\top X \hat{\beta} = X^\top y$ relies on matrix inversion and rank.
- [Regularization](../../ml-fundamentals/regularization.md) — L1/L2 norms on weight vectors directly use the norm definitions here.
- [Dimensionality Reduction](../../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md) — PCA finds a low-rank subspace, relying on covariance matrices and their PSD property.

## References

- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Wellesley-Cambridge Press.
- Boyd, S., & Vandenberghe, L. (2018). *Introduction to Applied Linear Algebra*. Cambridge University Press.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 2: Linear Algebra. MIT Press.

## Where to go next

- Continue your journey with [Eigendecomposition](./eigendecomposition.md)
- Explore [Singular Value Decomposition](./svd.md)
- See [Matrix Calculus](./matrix-calculus.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does it mean for vectors {v_1, ..., v_k} to be linearly independent?", "options": ["Their sum equals zero", "The only solution to c_1 v_1 + ... + c_k v_k = 0 is c_1 = ... = c_k = 0", "They span the entire vector space R^n", "They are all orthogonal to each other"], "correct": 1, "explanation": "Linear independence means no vector can be written as a linear combination of the others. The trivial solution c_1 = ... = c_k = 0 to the zero-sum equation is the defining condition. If any non-trivial combination yields zero, the vectors are linearly dependent."}, {"question": "Why must the covariance matrix Σ always be positive semi-definite (PSD)?", "options": ["Because all eigenvalues are positive by construction", "Because for any vector a, a^T Σ a = Var(a^T X) ≥ 0, and variance is always non-negative", "Because covariance matrices are always invertible", "Because the trace of Σ is always positive"], "correct": 1, "explanation": "For any vector a, a^T Σ a = E[(a^T(X - μ))²] = Var(a^T X). Since variance is always non-negative, Σ is PSD by construction. Note it can be singular (PSD but not PD) when features are perfectly correlated."}, {"question": "What is the key geometric reason L1 regularization encourages sparsity while L2 does not?", "options": ["L1 is computed faster than L2", "The L1 ball has corners on the axes, so the optimization is likely to hit a corner where weights are exactly zero", "L2 regularization has a closed-form solution while L1 does not", "L1 penalizes large weights more than L2"], "correct": 1, "explanation": "The L1 ball (diamond) has vertices on the coordinate axes, so the contours of the loss function are likely to intersect at a corner where some weights are exactly zero. The L2 ball is smooth, so weights shrink toward zero but rarely reach it exactly."}, {"question": "For a matrix A ∈ R^(m×n), what does the rank-nullity theorem state?", "options": ["rank(A) = nullity(A)", "rank(A) + nullity(A) = n for A in R^(m×n)", "rank(A) + nullity(A) = m", "rank(A) = nullity(A^T)"], "correct": 1, "explanation": "The rank-nullity theorem states that for a matrix A ∈ R^(m×n), rank(A) + nullity(A) = n. The nullity is the dimension of the null space (the set of vectors x such that Ax = 0). This means the total dimension of the domain R^n is partitioned between the part that maps to zero (null space) and the part that maps to the column space (rank)."}]'>
</div>

<div class="flashcard-deck" data-deck-id="vectors-matrices" data-cards='[
  {"front": "What does it mean for a set of vectors to be linearly independent?", "back": "The only weighted sum that gives the zero vector is the all-zeros weighting: c_1 v_1 + ... + c_k v_k = 0 implies c_1 = ... = c_k = 0."},
  {"front": "What does the rank of a matrix measure?", "back": "The rank equals the number of linearly independent columns (or rows). It measures the effective dimensionality of the column space."},
  {"front": "Why does L1 regularization drive weights to zero while L2 does not?", "back": "The L1 penalty creates a diamond-shaped constraint region with corners on the axes, so the optimal solution often lands exactly on an axis, setting some weights to zero."},
  {"front": "What is the difference between PSD and PD matrices?", "back": "PSD means x^T A x >= 0 for all x (all eigenvalues non-negative). PD means strictly > 0 (all eigenvalues positive). Covariance matrices are always PSD."},
  {"front": "What are the two key properties of a projection matrix P = A(A^T A)^{-1} A^T?", "back": "P is symmetric (P = P^T) and idempotent (P^2 = P). Projecting twice gives the same result as projecting once."},
  {"front": "What does the Frobenius norm of a matrix measure?", "back": "The Frobenius norm treats the matrix as a stacked vector and computes ||A||_F = sqrt(tr(A^T A)), measuring the total energy of all entries."},
  {"front": "Can a non-square matrix have an inverse?", "back": "No, but it can have a pseudoinverse (Moore-Penrose) A^+ = (A^T A)^{-1} A^T for full-column-rank matrices, which appears in the normal equations for least squares."}
]'></div>

