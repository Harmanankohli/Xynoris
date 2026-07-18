---
title: NumPy Essentials
tags:
  - coding
  - python
  - numpy
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# NumPy Essentials

Cheat-sheet for ML interviews: array creation, indexing, broadcasting, linear algebra, and common gotchas.

???+ eli5 "🧸 Explain Like I'm 5"
    NumPy is a spreadsheet on steroids for Python. Instead of looping over numbers one by one like regular Python, NumPy stores whole rows and columns as a single "array" object and does math on all of them at once — like flipping every card in a deck simultaneously instead of one by one. That makes it thousands of times faster for the kinds of number-crunching ML needs.

## Data Transformation Pipeline

```mermaid
graph LR
    Raw["Raw Data"] --> Create["Array Creation"]
    Create --> Reshape["Shape & Reshape"]
    Reshape --> Index["Indexing & Slicing"]
    Index --> Compute["Vectorized Ops"]
    Compute --> Result["ML-Ready Arrays"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Array Creation

```python
import numpy as np

# From data
a = np.array([1, 2, 3])                # 1-D
b = np.array([[1, 2], [3, 4]])         # 2-D, shape (2, 2)

# Common initializers
np.zeros((3, 4))                        # float64 by default
np.ones((2, 3), dtype=np.float32)
np.empty((2, 2))                        # uninitialized, fastest
np.full((2, 2), 7.0)
np.arange(0, 10, 2)                     # [0, 2, 4, 6, 8]
np.linspace(0, 1, 5)                    # [0.0, 0.25, 0.5, 0.75, 1.0]
np.eye(3)                               # 3x3 identity

# Random (legacy RNG — know both APIs)
rng = np.random.default_rng(42)         # preferred modern API
rng.standard_normal((3, 4))             # N(0,1) shape (3,4)
rng.integers(0, 10, size=5)             # uniform ints [0, 10)
rng.choice(a, size=3, replace=False)    # sample without replacement
```

**Interview gotcha:** `np.array([1, 2, 3])` creates int64. `np.array([1.0, 2.0, 3.0])` creates float64. Mixed types upcast — `np.array([1, 2.5])` yields float64.

## Shape, Reshape, dtype

```python
a = np.zeros((2, 3, 4))
a.shape          # (2, 3, 4)
a.ndim           # 3
a.size           # 24 (total elements)
a.dtype          # float64

# Reshape — total element count must match
a.reshape(6, 4)         # (6, 4)
a.reshape(-1, 4)        # infer first dim → (6, 4)
a.reshape(2, -1)        # infer second dim → (2, 12)
a.ravel()               # flatten to 1-D (returns view when possible)
a.flatten()             # flatten to 1-D (always copies)

# Transpose
a.T                     # swaps last two axes
np.transpose(a, (0, 2, 1))  # reorder axes explicitly
```

**Interview gotcha:** `reshape(-1, n)` means "figure out the first dimension." Only one dimension can be `-1`.

## Indexing and Slicing

```python
a = np.arange(12).reshape(3, 4)
# [[ 0,  1,  2,  3],
#  [ 4,  5,  6,  7],
#  [ 8,  9, 10, 11]]

a[1, 2]          # 6 (scalar)
a[1]             # array([4, 5, 6, 7]) — row 1
a[:, 2]          # array([2, 6, 10]) — column 2
a[0:2, 1:3]      # 2x2 subarray
a[::2]           # every other row → rows 0, 2

# Boolean masking
mask = a > 5
a[mask]           # array([ 6,  7,  8,  9, 10, 11]) — 1-D result
a[a > 5]          # same thing, inline

# Fancy indexing (integer arrays) — returns COPY, not view
rows = np.array([0, 2])
cols = np.array([1, 3])
a[rows, cols]     # array([1, 11]) — element (0,1) and (2,3)
a[rows][:, cols]  # 2x2 submatrix — (0,1),(0,3),(2,1),(2,3)
```

**Interview gotcha:** Slices return *views* (mutating affects original). Fancy indexing and boolean masking return *copies*.

## Broadcasting

Shapes are compared right-to-left. Compatible if dimensions are equal OR one of them is 1.

```python
a = np.ones((3, 4))        # (3, 4)
b = np.ones((4,))          # (4,)   → broadcasts to (3, 4)
a + b                      # works, shape (3, 4)

c = np.ones((3, 1))        # (3, 1) → broadcasts to (3, 4)
a + c                      # works, shape (3, 4)

d = np.ones((3,))          # (3,)
# a + d                    # FAIL — (3,4) vs (3,) right-to-left: 4≠3
# Fix: reshape
a + d.reshape(3, 1)        # works
```

**Pattern:** column vector `(n, 1)` + row vector `(1, m)` → `(n, m)` outer-operation broadcasting. Useful for pairwise distance computations.

## Vectorized Math

```python
a = np.array([1.0, 4.0, 9.0])
np.sqrt(a)            # [1., 2., 3.]
np.log(a)             # natural log
np.exp(a)
np.maximum(a, 5.0)    # element-wise max with scalar
np.clip(a, 2, 7)      # clamp to [2, 7]

# Reductions
a.sum()               # total
a.sum(axis=0)         # reduce along rows (collapse row dim)
a.mean(axis=1)        # mean across columns for each row
a.min(), a.max()
a.argmax()            # index of max (flat)
a.argmax(axis=1)      # index of max per row
np.nanmean(a)         # ignores NaN
```

**Interview gotcha:** `axis=0` means "along rows" (collapse row dimension, result has one fewer row). Think "which axis disappears."

## Linear Algebra

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

A @ B                     # matrix multiply (preferred over np.dot for 2D)
np.dot(A, B)              # same for 2D, but dot is scalar/vector/matrix
A * B                     # element-wise, NOT matrix multiply

np.linalg.inv(A)          # inverse
np.linalg.det(A)          # determinant
np.linalg.eig(A)          # eigenvalues, eigenvectors
np.linalg.svd(A)          # singular value decomposition
np.linalg.solve(A, b)     # solve Ax = b (numerically stable)
np.linalg.norm(A)         # Frobenius norm by default
np.linalg.norm(A, ord=2)  # spectral norm (largest singular value)
np.linalg.norm(A, ord=1)  # max column-sum
```

**Interview gotcha:** `*` is element-wise. `@` or `np.matmul` is matrix multiply. For dot products of 1-D arrays, `@` and `dot` both give scalar.

## Performance Patterns

```python
# Prefer vectorized over loops — 10-100x speedup
# BAD
result = []
for i in range(len(a)):
    result.append(a[i] ** 2)
# GOOD
result = a ** 2

# Preallocate, don't grow arrays
out = np.empty((n, m))
for i in range(n):
    out[i] = compute(i)

# Use np.where for conditional logic
result = np.where(a > 0, a, 0)  # ReLU-like

# Combine boolean masks with & (and) | (or) ~ (not)
mask = (a > 2) & (a < 8)        # parentheses required!
```

## Common Interview Questions

| Pattern | One-liner |
|---|---|
| Normalize to zero mean, unit variance | `(a - a.mean()) / a.std()` |
| One-hot encode labels (n classes) | `np.eye(n)[labels]` |
| Pairwise Euclidean distance | `np.sqrt(((A[:,None]-B[None,:])**2).sum(axis=2))` |
| Moving average (window w) | `np.convolve(a, np.ones(w)/w, mode='valid')` |
| Find top-k indices | `np.argsort(a)[-k:]` or `np.argpartition(a, -k)[-k:]` |

## Key Differences from Python Lists

- NumPy arrays are fixed-type, fixed-size. Appending creates a new array.
- Slicing creates views (not copies) — mutating a slice mutates the original.
- Operations are element-wise by default (no need for list comprehensions).
- Use `np.concatenate`, `np.stack`, `np.vstack`, `np.hstack` for joining arrays — not `+` or `.append()`.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does reshape(-1, 4) do for an array of 24 elements?", "options": ["Creates a 4x6 array", "Creates a 6x4 array", "Raises an error", "Creates a 1D array of 24 elements"], "correct": 1, "explanation": "The -1 tells NumPy to infer the first dimension. With 24 elements and 4 columns, the first dimension is inferred as 24/4 = 6, resulting in shape (6, 4)."}, {"question": "Which of the following returns a COPY instead of a view?", "options": ["a[0:2, 1:3]", "a[:, 2]", "a[a > 5]", "a[::2]"], "correct": 2, "explanation": "Boolean masking (a[a > 5]) and fancy indexing return copies. Slicing operations like a[0:2, 1:3], a[:, 2], and a[::2] return views that share memory with the original array."}, {"question": "What happens when you add a (3,4) array to a (3,) array?", "options": ["Broadcasting succeeds, result shape (3,4)", "Broadcasting succeeds, result shape (3,3)", "Broadcasting fails — dimensions are incompatible", "The (3,) array is reshaped to (1,3) first"], "correct": 2, "explanation": "Broadcasting compares shapes right-to-left: (3,4) vs (3,) checks 4 != 3, which fails. You must reshape the (3,) array to (3,1) for broadcasting to work."}, {"question": "What does axis=0 mean in a.sum(axis=0)?", "options": ["Sum across columns for each row", "Sum along rows, collapsing the row dimension", "Sum all elements into a scalar", "Sum along the last axis"], "correct": 1, "explanation": "axis=0 means &#39;along rows&#39; — the row dimension disappears. For a 2D array of shape (m,n), a.sum(axis=0) produces shape (n,), collapsing all rows into a single result."}, {"question": "What is the difference between np.ravel() and np.flatten()?", "options": ["ravel always copies, flatten returns a view", "ravel returns a view when possible, flatten always copies", "They are identical in behavior", "flatten works on 1D arrays only"], "correct": 1, "explanation": "np.ravel() returns a view of the original array when possible (more memory efficient), while np.flatten() always returns a copy. Mutating a ravel result may affect the original array."}]'></div>

<div class="flashcard-deck" data-deck-id="numpy-essentials" data-cards='[{"front": "What is the difference between np.array([1,2,3]) and np.array([1.0,2.0,3.0])?", "back": "First creates int64, second creates float64. Mixed types upcast to float64."}, {"front": "How does NumPy broadcasting compare shapes?", "back": "Shapes are compared right-to-left. Dimensions are compatible if they are equal or one of them is 1."}, {"front": "What is the key difference between np.ravel() and np.flatten()?", "back": "ravel returns a view when possible (more memory efficient). flatten always returns a copy."}, {"front": "What does axis=0 mean in a.sum(axis=0)?", "back": "It means sum along rows, collapsing the row dimension. The specified axis disappears."}, {"front": "What is the difference between @ and * for NumPy arrays?", "back": "@ is matrix multiply. * is element-wise multiply. For 1-D arrays, @ gives a scalar dot product."}, {"front": "Do slices return views or copies in NumPy?", "back": "Slices return views (mutating affects original). Fancy indexing and boolean masking return copies."}, {"front": "What is the one-liner for one-hot encoding labels with NumPy?", "back": "np.eye(n_classes)[labels] creates a one-hot encoded matrix from integer labels."}]'></div>
