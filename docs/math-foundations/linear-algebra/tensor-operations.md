---
title: "Tensor Operations"
tags:
  - linear-algebra
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Tensor Operations

## TL;DR

Tensors are just grids of numbers with different numbers of dimensions. A single number is 0D. A list of numbers is 1D (a vector). A table of numbers is 2D (a matrix). A stack of tables is 3D. Deep learning frameworks work with all of these, and three operations come up constantly: **einsum** (a compact way to write any "multiply and sum" operation between arrays), **broadcasting** (automatically stretching a smaller array to fit the shape of a bigger one before adding or multiplying), and **contraction** (collapsing a dimension by adding up numbers along it). Understanding these means you can read PyTorch code without being confused by shape errors.

## Intuition

Think of a tensor as a grid of numbers with $N$ axes. A vector has one axis (index $i$). A matrix has two (row $i$, column $j$). A batch of RGB images is a 4-tensor: batch $b$, height $h$, width $w$, channel $c$.

Einstein notation is shorthand: any index that appears twice in a term is summed over. $C_{ij} = A_{ik} B_{kj}$ means "sum over $k$" — matrix multiplication without writing the $\sum$.

Broadcasting is auto-expansion: when operating on tensors with different shapes, PyTorch/JAX automatically "stretch" the smaller tensor along missing dimensions. A $[3, 1]$ matrix plus a $[5]$ vector? Broadcasting expands the $[5]$ to $[1, 5]$, then replicates to $[3, 5]$.

```mermaid
graph TD
    subgraph "Tensor Dimensions"
        A["Scalar: []"]
        B["Vector: [n]"]
        C["Matrix: [m, n]"]
        D["3-Tensor: [b, h, w]"]
        E["4-Tensor: [b, h, w, c]"]
    end
    subgraph "Operations"
        F["Einstein Sum: einsum<br/>ik,kj->ij"]
        G["Broadcast: auto-expand<br/>[3,1] + [5] → [3,5]"]
        H["Contract: sum over axis<br/>A_ijj -> A_i"]
    end
    A --> F
    B --> F
    C --> F
    D --> G
    D --> H
    E --> G
    E --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Einstein Notation

Einstein summation notation drops the $\sum$ symbol — any repeated index is implicitly summed over:

- $C_{ij} = A_{ik} B_{kj}$ means $C_{ij} = \sum_{k=1}^n A_{ik} B_{kj}$ — matrix multiply.
- $y_i = w_{ij} x_j$ means $y_i = \sum_j w_{ij} x_j$ — matrix-vector product.
- $z = v_i w_i$ means $z = \sum_i v_i w_i$ — dot product.

Indices that appear only once on the RHS are **free indices** (they appear in the output). Indices that appear twice on one side are **contracted** (summed over).

**Mini-example:** $A = [[1, 2], [3, 4]]$, $B = [[5, 6], [7, 8]]$. $C_{ij} = A_{ik} B_{kj}$: $C_{00} = 1\cdot5 + 2\cdot7 = 19$, $C_{01} = 1\cdot6 + 2\cdot8 = 22$, $C_{10} = 3\cdot5 + 4\cdot7 = 43$, $C_{11} = 3\cdot6 + 4\cdot8 = 50$.

| Symbol | Meaning |
|---|---|
| $i, j, k$ | index variables over tensor axes |
| repeated index | sum over that index (contraction) |
| free index | appears in output |
| $A_{ij}$ | element of tensor $A$ at position $(i, j)$ |

The `einsum` function uses string notation: `torch.einsum('ik,kj->ij', A, B)`.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a wall of cubbyholes with labels on two walls: rows and columns. When you multiply two cubby walls together, you match up the shared label and add up all the pairs. Einstein notation just remembers that rule — if a label appears twice, you must add up all the boxes with that label. It's shorthand so you don't have to write "add them all up" every time.

### Common Einsum Patterns

| Operation | einsum | Shape |
|---|---|---|
| Matrix multiply | `ik,kj->ij` | `(M,K),(K,N)->(M,N)` |
| Batched matmul | `bik,bkj->bij` | `(B,M,K),(B,K,N)->(B,M,N)` |
| Dot product | `i,i->` | `(N,),(N,)->()` |
| Outer product | `i,j->ij` | `(M,),(N,)->(M,N)` |
| Trace | `ii->` | `(N,N)->()` |
| Transpose | `ij->ji` | `(M,N)->(N,M)` |
| Sum over axis | `ij->i` | `(M,N)->(M,)` |
| Element-wise multiply | `ij,ij->ij` | `(M,N),(M,N)->(M,N)` |
| Attention scores | `bik,bjk->bij` | `(B,T,D),(B,S,D)->(B,T,S)` |
| Batch matrix-vector | `bij,j->bi` | `(B,M,N),(N,)->(B,M)` |
| Double contraction | `ij,ij->` | `(M,N),(M,N)->()` (Frobenius dot) |

### Broadcasting

Broadcasting lets you perform element-wise operations between tensors with different shapes. Rules:

1. Align shapes from the rightmost dimension.
2. Dimensions with size 1 are "stretched" to match the other tensor's dimension.
3. Dimensions that don't exist are treated as size 1.

**Example:** `A: [4, 3] + B: [3]` — B is treated as `[1, 3]`, then stretched to `[4, 3]`.

```python
A = torch.randn(4, 3)
B = torch.randn(3)
C = A + B  # B broadcast to [4, 3]
```

**Step by step:**
- B shape `[3]`: align right → `[3]`
- A shape `[4, 3]`: rightmost dims match (3 = 3)
- Missing leading dim in B: add 1 → `[1, 3]`
- Stretch to match: repeate 4 times → effective `[4, 3]`

**Mini-example:** `A = [[1, 2, 3], [4, 5, 6]]` (shape `[2, 3]`), `B = [10, 20, 30]` (shape `[3]`). `A + B = [[11, 22, 33], [14, 25, 36]]`.

Incompatible shapes raise an error: `[4, 3]` and `[4, 2]` cannot broadcast — dimension 1 doesn't match (3 ≠ 2) and neither is 1.

???+ eli5 "🧸 Explain Like I'm 5"
    Broadcasting is like having a small stamp and a big piece of paper. If the stamp has 3 colors on it, you can stamp it onto paper of any width — the stamp gets stretched. But if the paper has 4 colors in a row and the stamp has 3, they don't line up and you get an error. The rule: dimensions must match, or one must be 1 (a single-color row you can safely repeat).

### Tensor Contraction

Contraction generalizes dot product to tensors — sum the product of elements over shared axes:

$$(A \cdot_k B)_{i_1, \dots, i_m, j_1, \dots, j_n} = \sum_{k_1, \dots, k_p} A_{i_1, \dots, i_m, k_1, \dots, k_p} B_{k_1, \dots, k_p, j_1, \dots, j_n}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of two factories where parts from Factory A are matched to parts from
    Factory B using a shared part number. For each shared part number, you multiply
    how many Factory A has by how many Factory B has, then add up all those products.
    The result is a new product catalog that no longer lists the shared part number
    — it has been "used up" in the addition. That is contraction: shared axes get
    multiplied element-by-element and summed, leaving only the remaining axes in
    the output. Matrix multiplication is just the simplest version of this — one
    shared axis (the column/row index) gets contracted away.

Special cases:
- **Vector dot:** $a_i b_i = \sum_i a_i b_i$ — contract over 1 axis
- **Matrix multiply:** $(AB)_{ik} = A_{ij} B_{jk}$ — contract over 1 shared axis
- **Frobenius inner product:** $A : B = \sum_i \sum_j A_{ij} B_{ij}$ — contract over 2 axes
- **Tensor train / tensor network:** contract over multiple shared axes in sequence

In `torch.tensordot(a, b, dims=([1], [0]))`, dims specify which axes to contract.

**Mini-example:** $A$ shape `[3, 4, 5]`, $B$ shape `[5, 6]`. Contract over axis 2 of A and axis 0 of B: result shape `[3, 4, 6]`. This is batched matmul where the batch dimension is `[3, 4]`.

### Practical: Batch Matrix Multiplication

Deep learning runs on batches. Instead of looping:

```python
# Bad: loop
output = torch.stack([A[i] @ B[i] for i in range(batch_size)])
# Good: batched matmul
output = torch.bmm(A, B)  # (B, M, K) @ (B, K, N)
# Or via einsum
output = torch.einsum('bik,bkj->bij', A, B)
```

### Practical: Attention Mechanism

Scaled dot-product attention is pure tensor operations:

$$Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a library where every question (Query) gets matched against all the book
    summaries on the shelf (Keys). You compute a similarity score between your
    question and each summary, divide by a scaling factor (√dₖ) to keep scores from
    getting too large, then turn all scores into percentages that add up to 100%
    (softmax). Finally, you copy information from each book (Value) in proportion to
    its percentage — popular books contribute more, irrelevant ones almost nothing.
    The output is a weighted mix of all the books, focused on the ones most relevant
    to your question. In a sentence, each word (query) decides how much to "look at"
    every other word (keys/values) when building its own representation.

In einsum:
```python
scores = torch.einsum('bqhd,bkhd->bqhk', Q, K)  # (B, Q, H, D) × (B, K, H, D) -> (B, Q, H, K)
weights = F.softmax(scores / math.sqrt(d_k), dim=-1)
output = torch.einsum('bqhk,bkhd->bqhd', weights, V)
```

## Key Equations

1. **Matrix Multiply (Einsum Form)** — the standard tensor contraction:

$$C_{ij} = A_{ik} B_{kj} \equiv \sum_k A_{ik} B_{kj}$$

   Sum over the shared index $k$. The output $C$ has the free indices $i$ and $j$.

2. **Broadcasting Compatibility** — two shapes are compatible if for every dimension:

   - The sizes are equal, OR
   - One size is 1 (it will be stretched), OR
   - One tensor doesn't have that dimension (treated as 1)

3. **Tensor Contraction** — general form of summing over shared axes:

$$(A \odot B)_{i \setminus c, j \setminus c} = \sum_{c} A_{i} B_{j}$$

   where $c$ are the contracted axes and $i, j$ are the remaining axes.

4. **Frobenius Norm** — the L2 norm of a tensor viewed as a vector:

$$\|A\|_F = \sqrt{\sum_i \sum_j A_{ij}^2} = \sqrt{A : A}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Matrix multiplication is like a scorecard: each row of A rates movies, each
    column of B rates how much each critic agrees with each style. The dot product
    for every (row, column) pair gives one cell of C. The shared index k is the
    "connector" — it gets used up in the sum and disappears from the result.
    General tensor contraction works the same way for any number of shared axes at
    once. The Frobenius norm then measures the total size of a matrix by squaring
    every entry, adding them all up, and taking the square root — exactly like the
    length of a vector, just treating the whole matrix as one long list of numbers.
    The double-contraction shorthand A:A sums over all axes simultaneously, giving
    the same answer in one compact symbol.

   The colon operator $:$ denotes double contraction (sum over all axes).

## Code Implementation

```python
import torch
import numpy as np

# --- Einstein Summation ---
A = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
B = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32)

# Matrix multiply
C_einsum = torch.einsum('ik,kj->ij', A, B)
C_matmul = A @ B
print(f"Matmul via einsum:\n{C_einsum}")
assert torch.allclose(C_einsum, C_matmul)

# Dot product
v = torch.tensor([1.0, 2.0, 3.0])
w = torch.tensor([4.0, 5.0, 6.0])
dot = torch.einsum('i,i->', v, w)
print(f"Dot product: {dot}")

# Outer product
outer = torch.einsum('i,j->ij', v, w)
print(f"Outer product:\n{outer}")

# Trace
trace = torch.einsum('ii->', A)
print(f"Trace: {trace}")  # 5.0

# Batched matmul
batch = 10
M, K, N = 4, 3, 5
X = torch.randn(batch, M, K)
Y = torch.randn(batch, K, N)
Z = torch.einsum('bik,bkj->bij', X, Y)
Z_bmm = torch.bmm(X, Y)
assert torch.allclose(Z, Z_bmm)
print(f"Batched matmul: {Z.shape}")  # (10, 4, 5)

# Attention scores (Q, K, V pattern)
B, T, S, D = 2, 6, 8, 16
Q = torch.randn(B, T, D)
K = torch.randn(B, S, D)
V = torch.randn(B, S, D)
scores = torch.einsum('bid,bjd->bij', Q, K) / (D ** 0.5)
weights = torch.softmax(scores, dim=-1)
output = torch.einsum('bij,bjd->bid', weights, V)
print(f"Attention output: {output.shape}")  # (2, 6, 16)

# --- Broadcasting ---
A = torch.randn(4, 3)
B = torch.randn(3)
C = A + B  # B broadcast to (4, 3)
print(f"Broadcast (4,3) + (3,) -> {C.shape}")  # (4, 3)

# More broadcasting
X = torch.randn(2, 1, 5)
Y = torch.randn(1, 3, 1)
Z = X + Y  # X: (2,1,5) -> (2,3,5), Y: (1,3,1) -> (2,3,5)
print(f"Broadcast (2,1,5) + (1,3,1) -> {Z.shape}")  # (2, 3, 5)

# Broadcasting with scalar
scalar = torch.tensor(2.0)
result = A * scalar  # scalar treated as (1, 1) -> broadcast
print(f"Broadcast scalar: {result.shape}")  # (4, 3)

# Error case
try:
    A = torch.randn(4, 3)
    B = torch.randn(4, 2)
    C = A + B
except RuntimeError as e:
    print(f"Broadcast error (expected): {e}")

# --- Tensor Contraction with tensordot ---
A = torch.randn(3, 4, 5)
B = torch.randn(5, 6)

# Contract A's axis 2 with B's axis 0
C = torch.tensordot(A, B, dims=([2], [0]))
print(f"tensordot (3,4,5) x (5,6) -> {C.shape}")  # (3, 4, 6)

# Double contraction (Frobenius inner product)
A = torch.randn(3, 4)
B = torch.randn(3, 4)
inner = torch.tensordot(A, B, dims=([0, 1], [0, 1]))
print(f"Frobenius inner product: {inner.item():.4f}")

# Equivalent via einsum
inner_einsum = torch.einsum('ij,ij->', A, B)
print(f"via einsum: {inner_einsum.item():.4f}")

# --- From Scratch: Broadcasting ---
def broadcast_manual(a, b):
    """Simulate broadcasting with NumPy-style logic."""
    a_shape = np.array(a.shape)
    b_shape = np.array(b.shape)
    # Pad the shorter shape
    n = max(len(a_shape), len(b_shape))
    a_padded = np.pad(a_shape, (n - len(a_shape), 0), constant_values=1)
    b_padded = np.pad(b_shape, (n - len(b_shape), 0), constant_values=1)
    # Check compatibility
    result_shape = np.where(a_padded == b_padded, a_padded,
                           np.where((a_padded == 1), b_padded,
                                   np.where(b_padded == 1, a_padded, -1)))
    if np.any(result_shape == -1):
        raise ValueError("Incompatible shapes for broadcasting")
    # Manual expansion
    a_expanded = a.reshape(a_padded.tolist())
    b_expanded = b.reshape(b_padded.tolist())
    a_expanded = np.broadcast_to(a_expanded, result_shape.tolist())
    b_expanded = np.broadcast_to(b_expanded, result_shape.tolist())
    return a_expanded + b_expanded

a = np.array([[1, 2, 3], [4, 5, 6]])  # (2, 3)
b = np.array([10, 20, 30])  # (3,)
result = broadcast_manual(a, b)
print(f"Manual broadcast:\n{result}")

# --- From Scratch: Matrix Multiply via Einsum Logic ---
def matmul_scratch(A, B):
    """Naive O(n^3) matrix multiply following einsum semantics."""
    I, K = A.shape
    K2, J = B.shape
    assert K == K2, f"Inner dims {K} != {K2}"
    C = np.zeros((I, J))
    for i in range(I):
        for j in range(J):
            for k in range(K):
                C[i, j] += A[i, k] * B[k, j]
    return C

A_np = np.array([[1, 2], [3, 4]])
B_np = np.array([[5, 6], [7, 8]])
C_np = matmul_scratch(A_np, B_np)
print(f"Manual matmul:\n{C_np}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Einsum fluency:** "Write matrix multiply, batched matmul, and attention with einsum." Test your ability to express tensor operations without loops.
    - **Broadcasting rules:** "Shapes `[4, 3, 2]` and `[3, 1]` — can they broadcast?" Yes: `[4, 3, 2]` and `[1, 3, 1]` → all dims compatible (3=3, 1 vs 2 → incompatible if 2 ≠ 1). Wait — align right: `[3, 1]` becomes `[1, 3, 1]` prepended with 1. Dim 0: 4 vs 1 (ok), dim 1: 3 vs 3 (ok), dim 2: 2 vs 1 (ok). Result: `[4, 3, 2]`.
    - **Memory layouts:** "Why does `torch.einsum` sometimes be slower than `torch.bmm`?" Einsum may materialize intermediate tensors and doesn't always fuse operations.

**Common question phrasings:**

- "Implement attention using einsum."
- "Write the outer product and dot product using tensordot and einsum."
- "Your tensors have shapes (64, 128, 512) and (512, 256). What's the result of a contraction over axis 2?"

## Common Follow-Up Questions

- **Q: Why does `torch.einsum('ii->', A)` compute the trace?**
  A: The repeated index `i` on the LHS means A[i, i] — all diagonal elements. The RHS `->` means sum over everything. Diagonal elements are selected by matching row and column indices, then summed.

- **Q: What's the difference between `torch.tensordot` and `torch.einsum`?**
  A: `tensordot` contracts specified axes before doing the outer product over remaining axes — it always produces a dense contraction. `einsum` is more flexible (can do element-wise, transpose, etc.) and may use optimized kernels.

- **Q: Can broadcasting cause silent memory usage?**
  A: Yes — broadcasting conceptually replicates data. `A + 1` with A of shape (10000, 10000) doesn't literally create a (10000, 10000) tensor of 1s in most frameworks, but some operations materialize the broadcast. Check memory with `torch.cuda.memory_allocated()`.

- **Q: How does PyTorch decide which backend to use for einsum?**
  A: PyTorch's `torch.einsum` uses opt_einsum's path finder for small contractions and CuBLAS for large matmul-like patterns. For critical paths, explicit `torch.bmm` or `torch.matmul` is often faster.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Confusing contracted vs. free indices in einsum. If `i` appears on both sides, it's summed (if repeated on LHS) or preserved (if on RHS). `ik,kj->ij` sums over k; `ik,ik->i` sums over k element-wise per i.
    - **Mistake:** Forgetting that broadcasting aligns from the right. `[3]` and `[4, 3]` works (3 matches 3); `[3]` and `[3, 4]` fails (3 ≠ 4).
    - **Mistake:** Using einsum for trivial element-wise ops. `torch.einsum('ij,ij->ij', A, B)` is just `A * B` — use the simpler form.
    - **Mistake:** Not understanding that tensor contraction generalizes all linear algebra. Matrix multiply, dot product, convolution, and attention are all specific contraction patterns.
    - **Mistake:** Assuming all tensor operations in NumPy/Torch are memory-efficient. `np.einsum` with `optimize=True` can find efficient contraction paths; `optimize=False` can use O(n^4) memory for a 4-tensor contraction.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"tensor-operations","label":"Tensor Operations","url":"./"},"next":[{"id":"eigendecomposition","label":"Eigendecomposition","url":"./eigendecomposition.md"}],"prereqs":[{"id":"vectors-matrices","label":"Vectors &amp; Matrices","url":"./vectors-matrices.md","desc":"Vector spaces and linear operations"}],"related":[{"id":"computational-graphs","label":"Computational Graphs","url":"../calculus/computational-graphs.md","desc":"Tensor computation graphs"},{"id":"attention-variants","label":"Attention Variants","url":"../../genai/llm-internals/attention-variants.md","desc":"Einsum in attention"},{"id":"convolution","label":"Convolution","url":"../../deep-learning/neural-network-basics/convolution.md","desc":"Convolution as tensor contraction"}]}'></div>

## References

- Penrose, R. (1968). *The Rôle of Aesthetics in Pure and Applied Mathematical Research.* (Original tensor notation.)
- PyTorch Documentation: `torch.einsum`, `torch.broadcast_tensors`, `torch.tensordot`.
- JAX Documentation: `jax.lax.dot_general`, `jax.numpy.einsum`.
- Paszke, A. et al. (2019). *PyTorch: An Imperative Style High-Performance Deep Learning Library.*

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the einsum string ik,kj->ij represent?", "options": ["Element-wise addition", "Matrix multiplication (sum over k)", "Outer product (no summation)", "Trace computation"], "correct": 1, "explanation": "The repeated index k on the left side means sum over k. The free indices i and j appear on both sides and are preserved. This is matrix multiplication: C_ij = sum_k A_ik * B_kj."}, {"question": "Can tensors of shape (4, 3, 2) and (3, 1) be broadcast together? If so, what is the result shape?", "options": ["No — they are incompatible", "Yes — result shape (4, 3, 2)", "Yes — result shape (3, 3, 2)", "Yes — result shape (4, 3, 1)"], "correct": 1, "explanation": "Align from right: (3,1) becomes (1,3,1) with padding. Dims: 4 vs 1 (ok, stretch 1→4), 3 vs 3 (ok, equal), 2 vs 1 (ok, stretch 1→2). Result: (4, 3, 2)."}, {"question": "What does the einsum operation ij-> do?", "options": ["Transpose the matrix", "Sum all elements of the matrix", "Compute the trace", "Compute the row sums"], "correct": 1, "explanation": "The LHS ij has free indices i and j. The RHS is empty (-> with nothing after), meaning sum over all indices. This gives the sum of all elements in the matrix."}, {"question": "What is the difference between torch.tensordot(A, B, dims=1) and torch.einsum(&#39;ik,kj->ij&#39;, A, B)?", "options": ["They are mathematically identical for 2D tensors when contracting over the last axis of A and first axis of B", "tensordot always sums over all axes", "einsum cannot handle batched operations", "tensordot only works with 2D tensors"], "correct": 0, "explanation": "tensordot(A, B, dims=1) contracts the last axis of A with the first axis of B, and then takes an outer product of the remaining axes. For 2D matrices, this is matrix multiplication — identical to einsum(&#39;ik,kj->ij&#39;, A, B)."}, {"question": "When does broadcasting fail?", "options": ["Never — broadcasting always works", "When any dimension differs and neither is 1, after aligning from right", "Only when the tensors are on different devices", "When tensors have different dtypes"], "correct": 1, "explanation": "Broadcasting fails if for any dimension pair, the sizes are different and neither is 1. For example, shapes (3, 4) and (2, 4) fail because dimension 0: 3 ≠ 2 and neither is 1."}]'></div>

<div class="flashcard-deck" data-deck-id="tensor-operations" data-cards='[
  {"front": "What does the Einstein summation convention say about repeated indices?", "back": "Any index that appears twice in a term is summed over. Free indices appear in the output. This eliminates explicit sum notation."},
  {"front": "What is the broadcasting rule for tensor operations?", "back": "Align shapes from the right. Dims must be equal or one of them must be 1. Missing dims are treated as 1."},
  {"front": "What does einsum('bik,bkj->bij', ...) compute?", "back": "Batched matrix multiplication. Each batch element performs a (M, K) x (K, N) -> (M, N) multiply."},
  {"front": "What is tensor contraction?", "back": "Summing the product of tensor elements over shared axes. Generalizes dot product (1D), matrix multiply (2D), and Frobenius inner product (2D double contaction)."},
  {"front": "What does einsum('ij->ji', A) compute?", "back": "Transpose of A. The output has swapped indices j and i compared to the input."},
  {"front": "What is the result of adding a (3,) tensor to a (4, 3) tensor?", "back": "A (4, 3) tensor. The (3,) tensor is broadcast by aligning the rightmost dimension and replicating 4 times."},
  {"front": "How does einsum express scaled dot-product attention?", "back": "scores = einsum('bqhd,bkhd->bqhk', Q, K); weights = softmax(scores / sqrt(d)); out = einsum('bqhk,bkhd->bqhd', weights, V)."}
]'></div>

