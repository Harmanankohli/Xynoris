---
title: "SVM from Scratch"
tags:
  - coding
  - implement-from-scratch
  - supervised-learning
  - svm
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# SVM from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Linear Regression](linear-regression.md)
    - [Logistic Regression](logistic-regression.md)

## TL;DR


We implement a Support Vector Machine (SVM) using the Sequential Minimal Optimization (SMO) solver. SVM finds the hyperplane that maximizes the margin between two classes, with support vectors being the training points closest to the decision boundary. The SMO algorithm solves the SVM dual optimization problem by iteratively selecting and updating pairs of Lagrange multipliers, making training efficient even for large datasets. ???+ eli5 "🧸 Explain Like I'm 5"
    Imagine drawing a line between two piles of colored marbles — blue on one side, red on the other. SVM doesn't just draw any line — it draws the line that's as far as possible from both piles. The marbles closest to the line are the "support vectors" — they're the only ones that really matter.

## What SVM Must Do

```text
1. Find the hyperplane w·x + b = 0 that maximizes the margin between classes
2. Formulate as a dual optimization problem using Lagrange multipliers
3. Solve the dual using SMO: pick two alphas, update them, repeat
4. Extract w, b from the solution
5. Predict by computing sign(w·x + b)
```

### The SVM Optimization Problem

**Primal (hard-margin):**

$$\min_{w, b} \frac{1}{2} ||w||^2 \quad \text{s.t.} \quad y_i (w \cdot x_i + b) \geq 1, \forall i$$

???+ eli5 "🧸 Explain Like I'm 5"
    For The SVM Optimization Problem, the formula updates a probability from the quantities around it. It shows which cases count, how much each case contributes, and what probability remains after the evidence is included.


**Primal (soft-margin with slack):**

$$\min_{w, b, \xi} \frac{1}{2} ||w||^2 + C \sum_i \xi_i \quad \text{s.t.} \quad y_i (w \cdot x_i + b) \geq 1 - \xi_i, \xi_i \geq 0$$


**Dual (soft-margin):**

$$\max_{\alpha} \sum_i \alpha_i - \frac{1}{2} \sum_i \sum_j \alpha_i \alpha_j y_i y_j x_i \cdot x_j$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$\text{s.t.} \quad 0 \leq \alpha_i \leq C, \sum_i \alpha_i y_i = 0$$

???+ eli5 "🧸 Explain Like I'm 5"
    The soft-margin primal, dual objective, and dual constraints all tell the same story from different angles. The soft-margin primal says: find the widest gap (small ‖w‖²) while penalizing margin violations (C Σ ξ_i) — C controls how strict you are. The dual flips this into an equivalent problem over Lagrange multipliers α_i: maximize the sum of α_i minus a term counting how much they conflict. The constraint Σ α_i y_i = 0 keeps the boundary balanced between classes. Why bother with the dual? Because data only appears as dot products — the kernel trick replaces any x_i · x_j with K(x_i, x_j), letting you work in high-dimensional or even infinite feature spaces without ever computing those coordinates explicitly.

=== "Full Implementation"

    ```python
    import numpy as np
    from typing import Tuple, Optional, Callable


    # ─── Kernel Functions ──────────────────────────────────────────────


    def linear_kernel(x1: np.ndarray, x2: np.ndarray) -> float:
        """Linear kernel: K(x, y) = x · y."""
        return np.dot(x1, x2)


    def polynomial_kernel(x1: np.ndarray, x2: np.ndarray, degree: int = 3, gamma: float = 1.0, coef0: float = 0.0) -> float:
        """Polynomial kernel: K(x, y) = (gamma * x · y + coef0)^degree."""
        return (gamma * np.dot(x1, x2) + coef0) ** degree


    def rbf_kernel(x1: np.ndarray, x2: np.ndarray, gamma: float = 1.0) -> float:
        """RBF kernel: K(x, y) = exp(-gamma * ||x - y||^2)."""
        diff = x1 - x2
        return np.exp(-gamma * np.dot(diff, diff))


    class Kernel:
        """
        Kernel function wrapper.
        
        Parameters
        ----------
        name : str — 'linear', 'polynomial', or 'rbf'
        **kwargs : kernel parameters (degree, gamma, coef0)
        """
        
        def __init__(self, name: str = "linear", **kwargs):
            self.name = name
            self.kwargs = kwargs
            
            if name == "linear":
                self.fn = linear_kernel
            elif name == "polynomial":
                self.fn = lambda x1, x2: polynomial_kernel(x1, x2, **kwargs)
            elif name == "rbf":
                self.fn = lambda x1, x2: rbf_kernel(x1, x2, **kwargs)
            else:
                raise ValueError(f"Unknown kernel: {name}")
        
        def __call__(self, x1: np.ndarray, x2: np.ndarray) -> float:
            return self.fn(x1, x2)
        
        def compute_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
            """Compute kernel matrix K[i,j] = K(X1[i], X2[j])."""
            n1, n2 = len(X1), len(X2)
            K = np.zeros((n1, n2))
            for i in range(n1):
                for j in range(n2):
                    K[i, j] = self.fn(X1[i], X2[j])
            return K


    # ─── SMO Solver ────────────────────────────────────────────────────


    class SVM_SMO:
        """
        Support Vector Machine trained with Sequential Minimal Optimization.
        
        Parameters
        ----------
        C : float — regularization parameter (soft-margin)
        kernel : str or Kernel — 'linear', 'polynomial', 'rbf'
        tol : float — tolerance for KKT conditions
        max_passes : int — max passes without alpha change
        **kernel_params : parameters for kernel
        """
        
        def __init__(
            self,
            C: float = 1.0,
            kernel: str = "linear",
            tol: float = 1e-3,
            max_passes: int = 100,
            **kernel_params,
        ):
            self.C = C
            self.tol = tol
            self.max_passes = max_passes
            
            if isinstance(kernel, str):
                self.kernel = Kernel(kernel, **kernel_params)
            else:
                self.kernel = kernel
            
            self.alpha: Optional[np.ndarray] = None
            self.b: float = 0.0
            self.X: Optional[np.ndarray] = None
            self.y: Optional[np.ndarray] = None
            self.support_vectors: Optional[np.ndarray] = None
            self.support_alphas: Optional[np.ndarray] = None
            self.support_labels: Optional[np.ndarray] = None
            self.K: Optional[np.ndarray] = None  # Precomputed kernel matrix
        
        def _compute_E(self, i: int) -> float:
            """
            Compute error E_i = f(x_i) - y_i.
            E_i = (sum_j alpha_j y_j K(x_j, x_i) + b) - y_i
            """
            f_xi = self.b
            nonzero = np.where(np.abs(self.alpha) > 1e-12)[0]
            for j in nonzero:
                f_xi += self.alpha[j] * self.y[j] * self.K[j, i]
            return f_xi - self.y[i]
        
        def _compute_L_H(self, i: int, j: int) -> Tuple[float, float]:
            """
            Compute bounds L and H for alpha_j given alpha_i.
            """
            if self.y[i] != self.y[j]:
                L = max(0.0, self.alpha[j] - self.alpha[i])
                H = min(self.C, self.C + self.alpha[j] - self.alpha[i])
            else:
                L = max(0.0, self.alpha[i] + self.alpha[j] - self.C)
                H = min(self.C, self.alpha[i] + self.alpha[j])
            return L, H
        
        def _take_step(self, i: int, j: int) -> bool:
            """
            Update alpha_i and alpha_j (SMO step).
            
            Returns True if alphas changed.
            """
            if i == j:
                return False
            
            E_i = self._compute_E(i)
            E_j = self._compute_E(j)
            
            # Save old alphas
            alpha_i_old = self.alpha[i].copy()
            alpha_j_old = self.alpha[j].copy()
            
            # Compute L and H
            L, H = self._compute_L_H(i, j)
            if abs(L - H) < 1e-12:
                return False
            
            # Kernel values
            K_ii = self.K[i, i]
            K_jj = self.K[j, j]
            K_ij = self.K[i, j]
            
            # Compute eta = 2*K_ij - K_ii - K_jj
            eta = 2.0 * K_ij - K_ii - K_jj
            
            if eta < 0:
                # Compute unconstrained alpha_j
                alpha_j_new = alpha_j_old - self.y[j] * (E_i - E_j) / eta
                
                # Clip
                if alpha_j_new > H:
                    alpha_j_new = H
                elif alpha_j_new < L:
                    alpha_j_new = L
            else:
                # On same side of saddle point: evaluate both ends
                # Compute objective at L and H
                C_val = self.C
                
                # Compute f(x) at both endpoints
                s = self.y[i] * self.y[j]
                
                # We'll compute the objective for both L and H
                # ψ(α_j) = α_j * y_j * (E_i - E_j) + 0.5 * η * α_j^2 + constant
                # But η >= 0 means the objective is convex, so check endpoints
                
                # Simplified: use the unclipped formula with eta slightly positive
                if abs(eta) < 1e-12:
                    # Linear case: check both ends
                    # Compute objective at L and H
                    # We use a simplified check
                    alpha_j_new = L
                    obj_L = self._objective_value()
                    self.alpha[j] = H
                    obj_H = self._objective_value()
                    self.alpha[j] = alpha_j_old
                    
                    alpha_j_new = L if obj_L < obj_H else H
                else:
                    alpha_j_new = alpha_j_old - self.y[j] * (E_i - E_j) / eta
                    if alpha_j_new > H:
                        alpha_j_new = H
                    elif alpha_j_new < L:
                        alpha_j_new = L
            
            # Check for significant change
            if abs(alpha_j_new - alpha_j_old) < 1e-12 * (alpha_j_new + alpha_j_old + 1e-12):
                return False
            
            # Update alpha_i
            alpha_i_new = alpha_i_old + self.y[i] * self.y[j] * (alpha_j_old - alpha_j_new)
            
            # Clip alpha_i
            if alpha_i_new < 0:
                alpha_i_new = 0.0
            elif alpha_i_new > self.C:
                alpha_i_new = self.C
            
            # Update threshold b
            # Compute b1, b2, then average
            b1 = self.b - E_i - self.y[i] * (alpha_i_new - alpha_i_old) * K_ii \
                 - self.y[j] * (alpha_j_new - alpha_j_old) * K_ij
            b2 = self.b - E_j - self.y[i] * (alpha_i_new - alpha_i_old) * K_ij \
                 - self.y[j] * (alpha_j_new - alpha_j_old) * K_jj
            
            if 0 < alpha_i_new < self.C:
                self.b = b1
            elif 0 < alpha_j_new < self.C:
                self.b = b2
            else:
                self.b = (b1 + b2) / 2.0
            
            # Update alphas
            self.alpha[i] = alpha_i_new
            self.alpha[j] = alpha_j_new
            
            return True
        
        def _objective_value(self) -> float:
            """
            Compute the dual objective value.
            Ld = sum(alpha_i) - 0.5 * sum_i sum_j alpha_i alpha_j y_i y_j K(x_i, x_j)
            """
            nonzero = np.where(np.abs(self.alpha) > 1e-12)[0]
            if len(nonzero) == 0:
                return 0.0
            
            # First term
            obj = np.sum(self.alpha[nonzero])
            
            # Second term
            quad = 0.0
            for i in nonzero:
                for j in nonzero:
                    quad += self.alpha[i] * self.alpha[j] * self.y[i] * self.y[j] * self.K[i, j]
            
            return obj - 0.5 * quad
        
        def fit(self, X: np.ndarray, y: np.ndarray) -> "SVM_SMO":
            """
            Train SVM using SMO algorithm.
            
            Parameters
            ----------
            X : np.ndarray of shape (n_samples, n_features)
            y : np.ndarray of shape (n_samples,) — labels must be -1 or +1
            
            Returns
            -------
            self
            """
            n = len(X)
            self.X = X.astype(np.float64)
            self.y = y.astype(np.float64)
            
            # Ensure labels are -1/1
            self.y[self.y == 0] = -1
            
            # Initialize alphas and bias
            self.alpha = np.zeros(n)
            self.b = 0.0
            
            # Precompute kernel matrix
            self.K = self.kernel.compute_matrix(self.X, self.X)
            
            # SMO main loop
            passes = 0
            while passes < self.max_passes:
                num_changed = 0
                
                # Scan all alpha pairs
                for i in range(n):
                    E_i = self._compute_E(i)
                    
                    # Check KKT conditions
                    # alpha_i = 0  →  y_i * f(x_i) >= 1
                    # 0 < alpha_i < C  →  y_i * f(x_i) = 1
                    # alpha_i = C  →  y_i * f(x_i) <= 1
                    r_i = self.y[i] * (self._compute_f_xi(i))
                    
                    if (r_i < 1 - self.tol and self.alpha[i] < self.C) or \
                       (r_i > 1 + self.tol and self.alpha[i] > 0):
                        # Find j != i with maximum |E_i - E_j|
                        j = self._find_second_alpha(i, E_i)
                        if self._take_step(i, j):
                            num_changed += 1
                
                if num_changed == 0:
                    passes += 1
                else:
                    passes = 0
            
            # Extract support vectors
            sv_mask = np.abs(self.alpha) > 1e-12
            self.support_vectors = self.X[sv_mask]
            self.support_alphas = self.alpha[sv_mask]
            self.support_labels = self.y[sv_mask]
            
            return self
        
        def _compute_f_xi(self, i: int) -> float:
            """Compute f(x_i) = sum_j alpha_j y_j K(x_j, x_i) + b."""
            f = self.b
            nonzero = np.where(np.abs(self.alpha) > 1e-12)[0]
            for j in nonzero:
                f += self.alpha[j] * self.y[j] * self.K[j, i]
            return f
        
        def _find_second_alpha(self, i: int, E_i: float) -> int:
            """Find the second alpha with maximum |E_i - E_j|."""
            max_diff = -1.0
            j = i
            
            nonzero = np.where(np.abs(self.alpha) > 1e-12)[0]
            if len(nonzero) > 1:
                for idx in nonzero:
                    if idx != i:
                        E_j = self._compute_E(idx)
                        diff = abs(E_i - E_j)
                        if diff > max_diff:
                            max_diff = diff
                            j = idx
            
            if j == i:
                # Fallback: random selection
                j = np.random.randint(0, len(self.alpha))
                while j == i:
                    j = np.random.randint(0, len(self.alpha))
            
            return j
        
        def decision_function(self, X: np.ndarray) -> np.ndarray:
            """
            Compute signed distance from decision boundary.
            
            Parameters
            ----------
            X : np.ndarray of shape (n_test, n_features)
            
            Returns
            -------
            scores : np.ndarray of shape (n_test,) — signed distance
            """
            if self.support_vectors is None:
                raise RuntimeError("Model not fitted")
            
            n = len(X)
            scores = np.full(n, self.b)
            
            for i in range(n):
                for sv, alpha, label in zip(self.support_vectors, self.support_alphas, self.support_labels):
                    scores[i] += alpha * label * self.kernel(X[i], sv)
            
            return scores
        
        def predict(self, X: np.ndarray) -> np.ndarray:
            """
            Predict class labels.
            
            Parameters
            ----------
            X : np.ndarray of shape (n_test, n_features)
            
            Returns
            -------
            predictions : np.ndarray of shape (n_test,) — +1 or -1
            """
            return np.sign(self.decision_function(X)).astype(int)
        
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            """
            Platt scaling: sigmoid of decision function for probability.
            
            This is a rough probability estimate. For well-calibrated
            probabilities, train a separate logistic regression on scores.
            """
            scores = self.decision_function(X)
            # Simple sigmoid calibration (not Platt — for demonstration)
            return 1.0 / (1.0 + np.exp(-scores))


    # ─── Tests ────────────────────────────────────────────────────────────


    def test_linear_separable():
        """SVM should perfectly separate linearly separable data."""
        np.random.seed(42)
        
        # Generate linearly separable data
        X = np.vstack([
            np.random.randn(20, 2) + np.array([2, 2]),
            np.random.randn(20, 2) - np.array([2, 2]),
        ])
        y = np.array([1] * 20 + [-1] * 20)
        
        svm = SVM_SMO(C=10.0, kernel="linear", tol=1e-3)
        svm.fit(X, y)
        
        preds = svm.predict(X)
        acc = np.mean(preds == y)
        
        assert acc == 1.0, f"Linearly separable should get 100%, got {acc:.2%}"
        print(f"PASS: linear separable (accuracy={acc:.2%})")


    def test_soft_margin():
        """SVM should handle non-separable data with soft margin."""
        np.random.seed(42)
        
        # Generate overlapping data
        X = np.vstack([
            np.random.randn(30, 2) + np.array([1, 1]),
            np.random.randn(30, 2) - np.array([1, 1]),
        ])
        y = np.array([1] * 30 + [-1] * 30)
        
        svm = SVM_SMO(C=0.1, kernel="linear", tol=1e-3)
        svm.fit(X, y)
        
        preds = svm.predict(X)
        acc = np.mean(preds == y)
        
        assert acc > 0.7, f"Accuracy should be > 0.7, got {acc:.2%}"
        print(f"PASS: soft margin (accuracy={acc:.2%})")


    def test_rbf_kernel():
        """RBF kernel should handle non-linear patterns."""
        np.random.seed(42)
        
        # Concentric circles (not linearly separable)
        n = 30
        theta1 = np.random.uniform(0, 2 * np.pi, n)
        theta2 = np.random.uniform(0, 2 * np.pi, n)
        
        X = np.vstack([
            np.column_stack([np.cos(theta1) * 0.5, np.sin(theta1) * 0.5]),
            np.column_stack([np.cos(theta2) * 2.0, np.sin(theta2) * 2.0]),
        ])
        y = np.array([1] * n + [-1] * n)
        
        svm = SVM_SMO(C=1.0, kernel="rbf", gamma=0.5, tol=1e-3)
        svm.fit(X, y)
        
        preds = svm.predict(X)
        acc = np.mean(preds == y)
        
        assert acc > 0.8, f"RBF should separate circles, got {acc:.2%}"
        print(f"PASS: RBF kernel (accuracy={acc:.2%})")


    def test_support_vectors():
        """Only support vectors should have non-zero alphas."""
        np.random.seed(42)
        
        # Simple separable case
        X = np.array([[1, 1], [2, 2], [3, 3], [10, 10], [11, 11], [12, 12]], dtype=float)
        y = np.array([1, 1, 1, -1, -1, -1])
        
        svm = SVM_SMO(C=100.0, kernel="linear", tol=1e-4)
        svm.fit(X, y)
        
        n_sv = len(svm.support_vectors)
        
        assert n_sv > 0, "Should have at least one support vector"
        assert n_sv < len(X), "Not all points should be support vectors"
        print(f"PASS: support vectors ({n_sv}/{len(X)} are SVs)")


    def test_decision_function_sign():
        """Decision function should be positive for class +1, negative for class -1."""
        np.random.seed(42)
        X = np.random.randn(40, 3)
        y = np.array([1] * 20 + [-1] * 20)
        
        svm = SVM_SMO(C=1.0, kernel="linear", tol=1e-3, max_passes=50)
        svm.fit(X, y)
        
        scores = svm.decision_function(X)
        
        pos_scores = scores[y == 1]
        neg_scores = scores[y == -1]
        
        assert np.mean(pos_scores > 0) > 0.7, "Most positive class should have positive scores"
        assert np.mean(neg_scores < 0) > 0.7, "Most negative class should have negative scores"
        print(f"PASS: decision function sign")


    def test_polynomial_kernel():
        """Polynomial kernel should work and give reasonable results."""
        np.random.seed(42)
        X = np.random.randn(30, 2)
        y = np.array([1] * 15 + [-1] * 15)
        
        svm = SVM_SMO(C=1.0, kernel="polynomial", degree=2, gamma=0.5, coef0=1, tol=1e-3, max_passes=50)
        svm.fit(X, y)
        
        preds = svm.predict(X)
        acc = np.mean(preds == y)
        
        assert acc > 0.5, f"Should be better than random, got {acc:.2%}"
        print(f"PASS: polynomial kernel (accuracy={acc:.2%})")


    if __name__ == "__main__":
        test_linear_separable()
        test_soft_margin()
        test_rbf_kernel()
        test_support_vectors()
        test_decision_function_sign()
        test_polynomial_kernel()
        print("\nAll SVM tests passed!")
    ```

=== "Step-by-Step"

    ### 1. The Dual Formulation

    The primal SVM problem is convex but constrained. We solve the **dual** instead because:
    - Constraints become simple box constraints ($0 \leq \alpha_i \leq C$)
    - The kernel trick is natural: data only appears via dot products $x_i \cdot x_j$
    - Most $\alpha_i$ go to zero — only support vectors matter

    The dual objective:

    $$L_d = \sum_i \alpha_i - \frac{1}{2} \sum_i \sum_j \alpha_i \alpha_j y_i y_j K(x_i, x_j)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The dual objective Ld = Σ α_i − ½ Σ_i Σ_j α_i α_j y_i y_j K(x_i, x_j) rewards assigning high importance to relevant training points while penalizing pairs that pull in the same direction. Points far from the boundary end up with α_i = 0 — they don't influence the solution at all. Only the nearest points (support vectors) get α_i > 0. Maximizing Ld is equivalent to finding the widest margin in the primal, but now you only need pairwise dot products K(x_i, x_j), which the kernel trick can replace with any similarity function to project into arbitrarily complex feature spaces.

    Under the constraints $0 \leq \alpha_i \leq C$ and $\sum \alpha_i y_i = 0$.

    ### 2. KKT Conditions

    An optimal solution satisfies the Karush-Kuhn-Tucker conditions:

    $$\alpha_i = 0 \implies y_i f(x_i) \geq 1 \quad \text{(correctly classified, not support vector)}$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$0 < \alpha_i < C \implies y_i f(x_i) = 1 \quad \text{(on margin boundary)}$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$\alpha_i = C \implies y_i f(x_i) \leq 1 \quad \text{(margin violation or error)}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The three KKT cases are the three types of training points. If a point is comfortably beyond the margin (y_i f(x_i) ≥ 1), its α_i = 0 — it's not a support vector and has no say in the boundary. If a point sits right on the margin, 0 < α_i < C — it's a genuine support vector casting a weighted vote. If a point has crossed into or past the margin (a violation), α_i = C — it's capped because it's already been penalized maximally by the soft-margin slack. SMO checks these conditions at each step and only updates pairs that violate them; once all points satisfy their correct case, training is done.

    The SMO algorithm selects pairs that violate KKT and updates them.

    ### 3. SMO Step: Updating Two Alphas

    At each iteration, SMO picks two alphas $(\alpha_i, \alpha_j)$ and updates them analytically:

    1. **Compute bounds** $L$ and $H$ from the linear constraint $\sum \alpha_i y_i = 0$
    2. **Compute** $\eta = 2K_{ij} - K_{ii} - K_{jj}$
    3. **Update** $\alpha_j$: $\alpha_j^{\text{new}} = \alpha_j - \frac{y_j (E_i - E_j)}{\eta}$, clipped to $[L, H]$
    4. **Update** $\alpha_i$: $\alpha_i^{\text{new}} = \alpha_i + y_i y_j (\alpha_j - \alpha_j^{\text{new}})$
    5. **Update bias** $b$ based on which alphas are at bounds

    ### 4. Selecting the Second Alpha

    The second alpha $j$ is chosen to maximize $|E_i - E_j|$, which gives the largest step. If all non-bound alphas are exhausted, random selection is used as fallback. This heuristic significantly accelerates convergence.

    ### 5. Prediction

    The decision function for a new point $x$:

    $$f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Prediction is a weighted vote from support vectors. Each support vector x_i casts a vote α_i · y_i · K(x_i, x) for new point x — positive if the support vector is class +1, negative for class −1. Points with α_i = 0 (not support vectors) contribute nothing. Summing all votes plus the bias b gives f(x); the sign gives the predicted class. This is why SVM inference is fast when there are few support vectors and why extremely large C (which forces every margin violator to become a support vector) makes prediction slow.

    Only support vectors ($\alpha_i > 0$) contribute. The prediction is $\text{sign}(f(x))$.

## Complexity Analysis

| Phase | Time | Space | Notes |
|-------|------|-------|-------|
| Kernel matrix precomputation | $O(n^2 \cdot d)$ | $O(n^2)$ | $n$ = training size, $d$ = features |
| SMO per iteration | $O(n)$ | $O(1)$ | Two alphas updated per step |
| SMO total (typical) | $O(n^2)$ to $O(n^3)$ | $O(n^2)$ | Depends on problem difficulty |
| Prediction per point | $O(n_{SV} \cdot d)$ | $O(n_{SV})$ | $n_{SV}$ = number of support vectors |

The kernel matrix is $O(n^2)$, which is the main memory bottleneck for large datasets. SMO can handle datasets with $n$ up to ~10^5 on modern hardware.

## Kernel Trick — Why It Matters

The kernel trick lets SVM operate in a high-dimensional (even infinite) feature space without explicitly computing coordinates in that space. Instead of computing $\phi(x_i) \cdot \phi(x_j)$, we compute $K(x_i, x_j)$ which is much cheaper.

| Kernel | Formula | Feature Space | Use Case |
|--------|---------|---------------|----------|
| Linear | $x \cdot y$ | Same as input | Text classification |
| Polynomial | $(\gamma x \cdot y + r)^d$ | Polynomials up to degree $d$ | Image classification |
| RBF | $\exp(-\gamma \|x - y\|^2)$ | Infinite-dimensional | General-purpose |

Mercer's theorem guarantees that if $K$ is positive semi-definite, it corresponds to a dot product in some feature space.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - SVM maximizes the **margin** between classes, not just a decision boundary
    - The **dual formulation** enables the kernel trick
    - **Support vectors** are the only points that matter — most alphas are zero
    - **SMO** solves the dual by updating two alphas at a time analytically
    - **$C$** controls the trade-off between margin size and training errors
    - **Kernels** project to higher-dimensional space without explicit computation

**Common question phrasings:**

- "Implement SVM from scratch."
- "Explain the SMO algorithm."
- "What is the kernel trick and why is it important?"
- "How do support vectors relate to the decision boundary?"
- "What does the C parameter control?"

## Common Bugs Candidates Introduce

- **Labels not ±1**: SVM requires labels to be -1 and +1 (not 0/1). Forgetting to convert causes sign-based errors.
- **No bias update**: After updating alphas, the bias $b$ must be recomputed. Using the old $b$ gives incorrect decisions.
- **Eta equals zero**: When $K_{ii} + K_{jj} \approx 2K_{ij}$, eta is near zero. Must handle this case by evaluating objective at both endpoints.
- **Alpha clipping order**: Update alpha_j first (with bounds), then compute alpha_i from the linear constraint. Reversing breaks the constraint.
- **Not using kernel matrix**: Recomputing $K(x_i, x_j)$ every time is $O(d)$ per evaluation. Precomputing the full kernel matrix is $O(n^2)$ but makes each SMO step $O(1)$.
- **C too large**: Extremely large C can cause numerical instability. Start with C=1 and tune.

## Connections

- **Prerequisite:** [Linear Regression](linear-regression.md) — optimization concepts
- **Related:** [Logistic Regression](logistic-regression.md) — another linear classifier
- **Next:** [Kernel Methods](../../ml-fundamentals/supervised-learning/svms.md) — deeper dive into kernels
- **External:** [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) — the reference SVM implementation

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the C parameter in SVM control?", "options": ["The kernel bandwidth", "The trade-off between maximizing the margin and minimizing training errors (larger C = fewer errors, narrower margin)", "The learning rate of the SMO solver", "The number of support vectors"], "correct": 1, "explanation": "C is the regularization parameter. A larger C penalizes margin violations more heavily, resulting in a narrower margin with fewer training errors (higher variance, lower bias). A smaller C allows more margin violations (wider margin, higher bias, lower variance). At C → ∞, the hard-margin SVM (perfect separation) is recovered."}, {"question": "Why does SVM use the dual formulation rather than the primal?", "options": ["The dual is always convex while the primal is not", "The dual naturally incorporates the kernel trick because data only appears as dot products K(x_i, x_j), and constraints become simple box constraints (0 ≤ α_i ≤ C)", "The dual has fewer parameters", "The dual is faster to optimize"], "correct": 1, "explanation": "The dual formulation has two key advantages: (1) Data points only appear via dot products x_i · x_j (or K(x_i, x_j)), enabling the kernel trick — we can use high-dimensional feature spaces without computing coordinates explicitly. (2) The constraints become much simpler: box constraints 0 ≤ α_i ≤ C plus one linear equality constraint, vs. many inequality constraints in the primal."}, {"question": "What is the role of the SMO algorithm in SVM training?", "options": ["It selects the best kernel function automatically", "It efficiently solves the SVM dual optimization by iteratively updating just two Lagrange multipliers at a time analytically", "It finds the optimal C parameter", "It reduces the number of support vectors"], "correct": 1, "explanation": "SMO (Sequential Minimal Optimization) breaks the large QP problem into the smallest possible sub-problems: optimizing two Lagrange multipliers at a time. Each two-variable sub-problem has an analytic solution (no inner optimization loop). This makes SVM training efficient and numerically stable even for large datasets."}, {"question": "Why are most alphas zero after SVM training?", "options": ["Numerical instability forces alphas to zero", "Only support vectors (points on or inside the margin) have non-zero alphas. Points that are correctly classified and far from the margin have α = 0.", "The SMO algorithm prunes small alphas", "Regularization forces sparsity"], "correct": 1, "explanation": "The KKT conditions dictate that only points that are on or inside the margin have non-zero Lagrange multipliers. Points correctly classified with a margin of at least 1 (i.e., y_i f(x_i) ≥ 1) have α_i = 0 — they don&#39;t affect the decision boundary. This sparsity is a key property of SVM: the decision boundary depends only on a small subset of training points (the support vectors)."}, {"question": "What happens if you apply a linear SVM to non-linearly separable data without tuning?", "options": ["It always finds a perfect separation", "It will have low training accuracy because the linear boundary cannot capture non-linear patterns — the soft margin just allows some errors", "It automatically applies a kernel", "It converts the problem to regression"], "correct": 1, "explanation": "A linear SVM can only find linear decision boundaries. For non-linearly separable data (e.g., concentric circles), a linear SVM will perform poorly regardless of C. The soft margin only allows violations of the margin, not fundamentally non-linear separations. The solution is to use a non-linear kernel (RBF, polynomial) that maps data to a higher-dimensional space."}]'></div>

## Sources

- [Sequential Minimal Optimization: A Fast Algorithm for Training Support Vector Machines (Platt, 1998)](https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/)
- [LIBSVM: A Library for Support Vector Machines](https://www.csie.ntu.edu.tw/~cjlin/libsvm/)
- [The Elements of Statistical Learning (Hastie et al.)](https://hastie.su.domains/ElemStatLearn/)

<div class="flashcard-deck" data-deck-id="svm" data-cards='[{"front": "What does the C parameter control in SVM?", "back": "Trade-off between margin width and training errors. Larger C = fewer errors, narrower margin. Smaller C = wider margin, more violations."}, {"front": "Why does SVM use the dual formulation?", "back": "Enables the kernel trick (data appears as dot products K(x_i, x_j)) and simplifies constraints to box constraints 0 ≤ α_i ≤ C."}, {"front": "What is SMO?", "back": "Sequential Minimal Optimization — solves the SVM dual by iteratively updating two Lagrange multipliers analytically per step."}, {"front": "Why are most alphas zero in SVM?", "back": "Only support vectors (points on or inside the margin) have non-zero α. Correctly classified points far from the margin have α = 0."}, {"front": "What does the kernel trick do?", "back": "Computes dot products in a high-dimensional feature space using K(x_i, x_j) without explicitly computing coordinates in that space."}, {"front": "What is the difference between hard-margin and soft-margin SVM?", "back": "Hard-margin requires perfect separation (C = ∞). Soft-margin allows violations via slack variables ξ_i, controlled by C."}]'></div>

