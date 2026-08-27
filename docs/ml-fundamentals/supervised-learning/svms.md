---
title: Support Vector Machines
tags:
  - ml-fundamentals
  - supervised-learning
  - svms
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Support Vector Machines

## TL;DR

SVMs find the widest possible "no man's land" between two groups of points. Imagine drawing a road between red dots and blue dots: SVMs find the road position and angle that maximizes the road's width (the **margin**). Only the dots closest to the road edges matter — these are the **support vectors**. For data that cannot be separated by a straight line (like a ring of blue dots around a cluster of red dots), the **kernel trick** implicitly lifts the data into a higher-dimensional space where a straight separator does exist — without ever computing the new coordinates directly. SVMs work well on small-to-medium datasets where the groups have a clear gap between them.

## Intuition

Imagine two groups of points on a table separated by a gap. You slide a ruler between them and rotate it to find the position where the ruler is as far as possible from the nearest point on either side. Those nearest points are the "support vectors" — they're the only ones that matter. Move any other point, and the ruler doesn't change.

For data that isn't linearly separable (like a circle of red points inside a ring of blue), imagine tossing the table into the air — when viewed from above, the points might become linearly separable in this new 3D view. The kernel trick does this transformation without actually computing the 3D coordinates.

## How It Works

### Hard Margin SVM

For linearly separable data, the SVM finds the hyperplane $\mathbf{w}^T\mathbf{x} + b = 0$ that maximizes the margin. The primal form maximizes the margin subject to all points being correctly classified:

$$\max_{\mathbf{w}, b} \frac{2}{\|\mathbf{w}\|} \quad \text{subject to} \quad y^{(i)}(\mathbf{w}^T\mathbf{x}^{(i)} + b) \geq 1 \;\forall\, i$$


???+ eli5 "🧸 Explain Like I'm 5"
    The road (separator) is defined by a direction and an offset. The road's width is controlled by how
    "stretched" its direction vector is — keeping the direction vector as compact as possible makes the
    road as wide as possible. The constraint ensures every data point sits clearly on the correct side:
    every "positive" example is at least 1 unit above the road centerline, and every "negative" example
    is at least 1 unit below it. No point is allowed to sit in the road itself — it must be widest
    possible gap with no violations.

Equivalently, minimize the inverse margin:

$$\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 \quad \text{s.t.} \quad y^{(i)}(\mathbf{w}^T\mathbf{x}^{(i)} + b) \geq 1$$


This is the hard margin formulation — it only works when the data is perfectly separable.

### Soft Margin SVM

Real data is rarely perfectly separable. The soft margin formulation introduces slack variables $\xi_i$ for each misclassified point:

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^{m}\xi_i$$


???+ eli5 "🧸 Explain Like I'm 5"
    The objective **½‖w‖² + C Σ ξᵢ** balances two goals: keep the margin wide (small ‖w‖) and keep violations small (small **ξᵢ**). Each slack variable **ξᵢ ≥ 0** is the amount by which point **i** violates the margin — zero if it's safely on the right side, positive if it's inside or past the boundary. **C** is the price of violations: large **C** means violations are expensive (narrow, precise street); small **C** tolerates more violations for a wider, more generalizable margin.

subject to the relaxed constraints, where $C$ controls the tradeoff between margin width and violations:

$$\text{s.t.} \quad y^{(i)}(\mathbf{w}^T\mathbf{x}^{(i)} + b) \geq 1 - \xi_i, \quad \xi_i \geq 0$$


where $\xi_i$ are slack variables (margin violations) and $C$ controls the tradeoff:
- **Large $C$:** narrow margin, fewer violations (risk of overfitting)
- **Small $C$:** wide margin, more violations (better generalization)

### The Kernel Trick

When data isn't linearly separable, SVMs map $\mathbf{x} \to \phi(\mathbf{x})$ into a higher-dimensional space. Computing $\phi(\mathbf{x})$ explicitly can be expensive, but the kernel function computes dot products in the transformed space directly:

$$K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The kernel **K(xᵢ, xⱼ)** computes the dot product between points **xᵢ** and **xⱼ** after they've been mapped into a high-dimensional space **ϕ(·)** — without ever computing **ϕ** explicitly. The SVM only ever needs dot products, not the actual coordinates. So a single function call gives you the expressive power of a very complex (even infinite-dimensional) feature map at the cost of evaluating **K** once per pair.

Common kernels:

| Kernel | Formula | When to Use |
|--------|---------|-------------|
| Linear | $K(\mathbf{x}_i, \mathbf{x}_j) = \mathbf{x}_i^T\mathbf{x}_j$ | Linearly separable, high-dimensional text data |
| Polynomial | $K = (\gamma \mathbf{x}_i^T\mathbf{x}_j + r)^d$ | Polynomial decision boundaries |
| RBF (Gaussian) | $K = \exp(-\gamma\|\mathbf{x}_i - \mathbf{x}_j\|^2)$ | General-purpose non-linear, most common |
| Sigmoid | $K = \tanh(\gamma \mathbf{x}_i^T\mathbf{x}_j + r)$ | Neural network-like behavior |

### Dual Formulation

The SVM optimization is typically solved in its dual form:

$$\max_{\boldsymbol{\alpha}} \sum_{i=1}^{m}\alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The dual flips the problem: instead of finding the weight vector **w**, you find dual variables **αᵢ** — one per training point. Most **αᵢ** will be exactly zero; only the points on the margin (support vectors) end up with **αᵢ > 0**. The constraint **Σ αᵢ yᵢ = 0** keeps the classes balanced, and **0 ≤ αᵢ ≤ C** limits each support vector's influence. This is where the kernel **K(xᵢ, xⱼ)** plugs in naturally — every term uses kernel evaluations, not raw coordinates.

subject to box constraints and a linear equality constraint on the dual variables:

$$\text{s.t.} \quad 0 \leq \alpha_i \leq C, \quad \sum_i \alpha_i y_i = 0$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Dual Formulation, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


Only support vectors have $\alpha_i > 0$, making predictions sparse.

```mermaid
graph TD
    A[Input Space<br/>Not linearly separable] -->|Kernel Function K| B[High-Dimensional Feature Space]
    B --> C[Linear Hyperplane<br/>Maximum Margin]
    C --> D[Decision Boundary<br/>in Original Space]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Math & Code

=== "Math"

    | Equation | Name | Variables |
    |----------|------|-----------|
    | $y^{(i)}(\mathbf{w}^T\mathbf{x}^{(i)} + b) \geq 1$ | Margin Constraint | $y$: label ($\pm 1$) |
    | $\text{margin} = \frac{2}{\|\mathbf{w}\|}$ | Geometric Margin | $\|\mathbf{w}\|$: weight norm |
    | $f(\mathbf{x}) = \text{sign}\left(\sum \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b\right)$ | Dual Prediction | $\alpha_i$: Lagrange multipliers |
    | $K_{\text{RBF}}(\mathbf{x}_i, \mathbf{x}_j) = e^{-\gamma\|\mathbf{x}_i - \mathbf{x}_j\|^2}$ | RBF Kernel | $\gamma$: kernel width |
    | $H = \frac{2}{\|\mathbf{w}\|}$ | Margin Width | Maximized by SVM |

=== "Code"

    ### Scikit-Learn

    ```python
    from sklearn.svm import SVC, SVR
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import GridSearchCV, train_test_split
    from sklearn.datasets import make_classification
    import numpy as np

    # Generate data
    X, y = make_classification(n_samples=500, n_features=10, n_informative=5,
                               n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # SVM with RBF kernel (always scale features for SVM!)
    svm_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', probability=True))
    ])
    svm_pipeline.fit(X_train, y_train)
    print(f"SVM Accuracy: {svm_pipeline.score(X_test, y_test):.4f}")

    # Support vectors
    svm_model = svm_pipeline.named_steps['svm']
    print(f"Number of support vectors: {svm_model.n_support_}")
    print(f"Support vector indices: {svm_model.support_}")

    # Hyperparameter tuning
    param_grid = {
        'svm__C': [0.1, 1, 10, 100],
        'svm__gamma': ['scale', 'auto', 0.01, 0.1],
        'svm__kernel': ['rbf', 'linear']
    }
    grid = GridSearchCV(svm_pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"Best params: {grid.best_params_}")
    print(f"Best CV score: {grid.best_score_:.4f}")

    # Linear SVM
    linear_svm = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='linear', C=1.0))
    ])
    linear_svm.fit(X_train, y_train)
    print(f"Linear SVM Accuracy: {linear_svm.score(X_test, y_test):.4f}")
    ```

    ### From Scratch (Simplified SMO)

    ```python
    import numpy as np

    class SVMScratch:
        def __init__(self, C=1.0, kernel='linear', gamma=0.1, n_iters=1000, tol=1e-3):
            self.C = C
            self.kernel = kernel
            self.gamma = gamma
            self.n_iters = n_iters
            self.tol = tol

        def _kernel_func(self, x1, x2):
            if self.kernel == 'linear':
                return x1 @ x2
            elif self.kernel == 'rbf':
                return np.exp(-self.gamma * np.linalg.norm(x1 - x2) ** 2)
            return x1 @ x2

        def _compute_kernel_matrix(self, X):
            m = len(X)
            K = np.zeros((m, m))
            for i in range(m):
                for j in range(m):
                    K[i, j] = self._kernel_func(X[i], X[j])
            return K

        def fit(self, X, y):
            m, n = X.shape
            y = y.astype(float)
            y[y == 0] = -1  # ensure labels are -1/+1

            K = self._compute_kernel_matrix(X)
            self.alpha = np.zeros(m)
            self.b = 0

            # Simplified SMO (Sequential Minimal Optimization)
            for _ in range(self.n_iters):
                for i in range(m):
                    # Prediction for sample i
                    f_i = np.sum(self.alpha * y * K[i]) + self.b
                    E_i = f_i - y[i]

                    # Check KKT conditions
                    if (y[i] * E_i < -self.tol and self.alpha[i] < self.C) or \
                       (y[i] * E_i > self.tol and self.alpha[i] > 0):
                        # Select j != i
                        j = i
                        while j == i:
                            j = np.random.randint(0, m)

                        f_j = np.sum(self.alpha * y * K[j]) + self.b
                        E_j = f_j - y[j]

                        alpha_i_old = self.alpha[i]
                        alpha_j_old = self.alpha[j]

                        # Compute bounds L, H
                        if y[i] != y[j]:
                            L = max(0, self.alpha[j] - self.alpha[i])
                            H = min(self.C, self.C + self.alpha[j] - self.alpha[i])
                        else:
                            L = max(0, self.alpha[i] + self.alpha[j] - self.C)
                            H = min(self.C, self.alpha[i] + self.alpha[j])

                        if L == H:
                            continue

                        # Compute eta
                        eta = 2 * K[i, j] - K[i, i] - K[j, j]
                        if eta >= 0:
                            continue

                        # Update alpha_j
                        self.alpha[j] -= y[j] * (E_i - E_j) / eta
                        self.alpha[j] = np.clip(self.alpha[j], L, H)

                        if abs(self.alpha[j] - alpha_j_old) < 1e-5:
                            continue

                        # Update alpha_i
                        self.alpha[i] += y[i] * y[j] * (alpha_j_old - self.alpha[j])

                        # Update bias
                        b1 = self.b - E_i - y[i] * (self.alpha[i] - alpha_i_old) * K[i, i] \
                             - y[j] * (self.alpha[j] - alpha_j_old) * K[i, j]
                        b2 = self.b - E_j - y[i] * (self.alpha[i] - alpha_i_old) * K[i, j] \
                             - y[j] * (self.alpha[j] - alpha_j_old) * K[j, j]

                        if 0 < self.alpha[i] < self.C:
                            self.b = b1
                        elif 0 < self.alpha[j] < self.C:
                            self.b = b2
                        else:
                            self.b = (b1 + b2) / 2

            self.X_sv = X[self.alpha > 1e-6]
            self.y_sv = y[self.alpha > 1e-6]
            self.alpha_sv = self.alpha[self.alpha > 1e-6]

        def predict(self, X):
            predictions = []
            for x in X:
                s = 0
                for a, y_sv, x_sv in zip(self.alpha_sv, self.y_sv, self.X_sv):
                    s += a * y_sv * self._kernel_func(x_sv, x)
                predictions.append(np.sign(s + self.b))
            return np.array(predictions).astype(int)
    ```

<div class="equation-explorer" data-fn="Math.exp(-g*x*x)" data-label="RBF Kernel: K(x, 0) = exp(-γx²)" data-xmin="-5" data-xmax="5" data-ymin="-0.05" data-ymax="1.05" data-params='[{"name":"g","min":0.01,"max":5,"default":1,"step":0.01,"label":"γ (gamma)"}]'></div>

## Interview Angle

**What interviewers ask:**
1. "What is the kernel trick and why is it useful?"
2. "How do C and gamma affect the SVM decision boundary?"
3. "What are support vectors and why do they matter?"
4. "When would you choose SVM over logistic regression?"

**What they look for:**
- Clear explanation that the kernel trick computes dot products in high-dimensional space without explicitly transforming the data.
- Understanding that $C$ controls the bias-variance tradeoff and $\gamma$ controls the RBF kernel's reach.
- Recognition that only support vectors determine the decision boundary — other points are irrelevant.
- Awareness that SVMs work well in high dimensions but scale poorly to large datasets ($O(m^2)$ to $O(m^3)$).

## Common Follow-Up Questions

1. **"Why must you scale features before using SVMs?"**
   SVMs are based on distances (especially RBF kernel). Features with larger scales dominate the distance computation, biasing the model. StandardScaler (zero mean, unit variance) is essential.

2. **"How do you choose between linear and RBF kernel?"**
   Use linear for high-dimensional data (e.g., text with TF-IDF) or when you suspect linear separability. Use RBF for lower-dimensional data with complex boundaries. Always cross-validate.

3. **"What's the computational complexity of SVM training?"**
   Standard SMO: $O(m^2)$ to $O(m^3)$. Not suitable for datasets with >100K samples. Use LinearSVC ($O(mn)$) or SGDClassifier with hinge loss for large datasets.

4. **"Can SVMs do multi-class classification?"**
   Natively binary. Extended via OvR (one-vs-rest) or OvO (one-vs-one). OvO trains $K(K-1)/2$ classifiers but each is on a smaller dataset.

## Common Mistakes & Misconceptions

- **"SVMs always outperform logistic regression."** — Not necessarily. For linearly separable high-dimensional data, they perform similarly. SVMs shine with clear margins in moderate dimensions.
- **"The kernel trick makes SVMs infinite-dimensional."** — The RBF kernel corresponds to infinite-dimensional feature space, but you never compute in that space — only kernel evaluations.
- **"SVMs handle missing values."** — They do not. Imputation is required before training.
- **"More support vectors = better model."** — Fewer support vectors typically indicate a simpler, better-generalizing model. Many support vectors suggest overfitting or noisy data.

## Connections

- **[Logistic Regression](./logistic-regression.md)** — Both are linear classifiers. SVM uses hinge loss (margin-based); logistic regression uses log-loss (probability-based).
- **[Linear Regression](./linear-regression.md)** — SVM regression (SVR) uses epsilon-insensitive loss instead of squared error.
- **[Naive Bayes](./naive-bayes.md)** — Naive Bayes is faster and handles high dimensions differently (probabilistic vs. geometric approach).
- **[Decision Trees](./decision-trees-random-forests.md)** — Trees produce axis-aligned boundaries; SVMs produce smooth boundaries. Trees don't need feature scaling.

## Where to go next

- Continue your journey with [Decision Trees & Random Forests](./decision-trees-random-forests.md)
- Explore [Kernel Methods & Feature Transformation](../feature-engineering/feature-transformation.md)

## Walkthrough

???+ example "Step 1: 2D linearly separable data"
    
    15 points in 2D: class +1 (blue, 8 points) and class −1 (red, 7 points).
    
    Blue points: [2,3], [3,3], [2.5,4], [3.5,3.5], [2.8,4.2], [3.2,4.5], [4,4], [3.8,3.2]
    Red points: [1,1], [2,1.5], [1.5,2], [0.5,1.5], [1.8,0.8], [2.2,1.2], [1.2,0.5]
    
    Data is linearly separable — SVG can find a hard margin.

??? example "Step 2: Primal — margin width computation"
    
    Decision hyperplane: $\mathbf{w}^T \mathbf{x} + b = 0$. Margin: $\frac{2}{\|\mathbf{w}\|}$.
    
    For a candidate $\mathbf{w} = [1, -1]$, $b = -1$:
    - $\|\mathbf{w}\| = \sqrt{1^2 + (-1)^2} = 1.414$
    - Margin width = $2 / 1.414 = 1.414$
    - Support vectors: points closest to boundary
    
    Check constraint $y^{(i)}(\mathbf{w}^T\mathbf{x}^{(i)} + b) \geq 1$ for blue point [3,3]:
    $(1) \cdot ([1,-1] \cdot [3,3] - 1) = (3-3-1) = -1$, violates constraint!

??? example "Step 3: Find optimal hyperplane"
    
    Solve $\min \frac{1}{2}\|\mathbf{w}\|^2$ s.t. $y^{(i)}(\mathbf{w}^T\mathbf{x}^{(i)} + b) \geq 1$.
    
    Optimal solution: $\mathbf{w} = [1.2, -1.8]$, $b = -0.6$
    - $\|\mathbf{w}\| = 2.16$, Margin = $2 / 2.16 = 0.926$
    - 3 support vectors: [2.5, 4.0] (blue), [3.5, 3.5] (blue), [2.0, 1.5] (red)
    
    Decision function: $f(\mathbf{x}) = \text{sign}(1.2x_1 - 1.8x_2 - 0.6)$

??? example "Step 4: Soft margin with slack variables"
    
    Add 2 noisy points: blue at [0.8, 1.2] (would be on red side) and red at [4.5, 3.8] (would be on blue side).
    Data is no longer perfectly separable. Use soft margin with $C = 10$:
    
    $$\min \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^{17} \xi_i$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Result: $\mathbf{w} = [1.0, -1.5]$, $b = -0.4$, $\xi_{\text{noise}} = 0.3$ and $0.5$
    - Margin shrinks to $2 / 1.80 = 1.11$
    - 5 support vectors (3 original + 2 noisy)

??? example "Step 5: RBF kernel for non-linear data"
    
    Concentric circles: blue (inner ring, $r < 1$), red (outer ring, $1 < r < 2$), 200 points.
    
    RBF kernel: $K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2)$
    
    With $\gamma = 1.0$, $C = 1.0$:
    - 56 support vectors (28% of data)
    - Training accuracy: 96.5%
    - Test accuracy: 94.0%
    
    Decision boundary maps to a circle in the original space — not possible with linear kernel.


## Walkthrough

???+ example "Step 1: 2D linearly separable data"
    
    15 points in 2D: class +1 (blue, 8 points) and class −1 (red, 7 points).
    
    Blue points: [2,3], [3,3], [2.5,4], [3.5,3.5], [2.8,4.2], [3.2,4.5], [4,4], [3.8,3.2]
    Red points: [1,1], [2,1.5], [1.5,2], [0.5,1.5], [1.8,0.8], [2.2,1.2], [1.2,0.5]
    
    Data is linearly separable — SVG can find a hard margin.

??? example "Step 2: Primal — margin width computation"
    
    Decision hyperplane: $\mathbf{w}^T \mathbf{x} + b = 0$. Margin: $\frac{2}{\|\mathbf{w}\|}$.
    
    For a candidate $\mathbf{w} = [1, -1]$, $b = -1$:
    - $\|\mathbf{w}\| = \sqrt{1^2 + (-1)^2} = 1.414$
    - Margin width = $2 / 1.414 = 1.414$
    - Support vectors: points closest to boundary
    
    Check constraint $y^{(i)}(\mathbf{w}^T\mathbf{x}^{(i)} + b) \geq 1$ for blue point [3,3]:
    $(1) \cdot ([1,-1] \cdot [3,3] - 1) = (3-3-1) = -1$, violates constraint!

??? example "Step 3: Find optimal hyperplane"
    
    Solve $\min \frac{1}{2}\|\mathbf{w}\|^2$ s.t. $y^{(i)}(\mathbf{w}^T\mathbf{x}^{(i)} + b) \geq 1$.
    
    Optimal solution: $\mathbf{w} = [1.2, -1.8]$, $b = -0.6$
    - $\|\mathbf{w}\| = 2.16$, Margin = $2 / 2.16 = 0.926$
    - 3 support vectors: [2.5, 4.0] (blue), [3.5, 3.5] (blue), [2.0, 1.5] (red)
    
    Decision function: $f(\mathbf{x}) = \text{sign}(1.2x_1 - 1.8x_2 - 0.6)$

??? example "Step 4: Soft margin with slack variables"
    
    Add 2 noisy points: blue at [0.8, 1.2] (would be on red side) and red at [4.5, 3.8] (would be on blue side).
    Data is no longer perfectly separable. Use soft margin with $C = 10$:
    
    $$\min \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^{17} \xi_i$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Result: $\mathbf{w} = [1.0, -1.5]$, $b = -0.4$, $\xi_{\text{noise}} = 0.3$ and $0.5$
    - Margin shrinks to $2 / 1.80 = 1.11$
    - 5 support vectors (3 original + 2 noisy)

??? example "Step 5: RBF kernel for non-linear data"
    
    Concentric circles: blue (inner ring, $r < 1$), red (outer ring, $1 < r < 2$), 200 points.
    
    RBF kernel: $K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2)$
    
    With $\gamma = 1.0$, $C = 1.0$:
    - 56 support vectors (28% of data)
    - Training accuracy: 96.5%
    - Test accuracy: 94.0%
    
    Decision boundary maps to a circle in the original space — not possible with linear kernel.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the kernel trick and why is it useful in SVMs?", "options": ["It transforms the labels into a higher-dimensional space for better separation", "It computes dot products in a high-dimensional feature space without explicitly mapping the data into that space, enabling non-linear decision boundaries efficiently", "It selects the best kernel function automatically during training", "It reduces the number of support vectors needed for classification"], "correct": 1, "explanation": "The kernel trick exploits the fact that many algorithms only need dot products between data points. A kernel function K(x_i, x_j) = φ(x_i)^T φ(x_j) computes the dot product in the transformed space without ever computing φ explicitly. This makes high-dimensional (even infinite-dimensional) mappings tractable."}, {"question": "What are support vectors in an SVM?", "options": ["The features with the highest variance in the dataset", "The data points closest to the decision boundary that define its position and orientation; removing all other points would not change the boundary", "All training points that are correctly classified", "The hyperparameters that control the margin width"], "correct": 1, "explanation": "Support vectors are the training points that lie on or within the margin boundaries. They are the only points that influence the decision boundary — their Lagrange multipliers α_i > 0. This sparsity makes SVMs memory-efficient at prediction time."}, {"question": "How does the C parameter in a soft-margin SVM affect the model?", "options": ["C controls the number of support vectors directly", "Large C creates a narrow margin with fewer violations (risk of overfitting), while small C creates a wide margin allowing more violations (better generalization)", "C is the number of classes in multiclass classification", "C determines the kernel bandwidth for the RBF kernel"], "correct": 1, "explanation": "C penalizes margin violations (slack variables ξ_i). Large C means high penalty, forcing the model to classify more training points correctly at the cost of a narrower margin. Small C tolerates more violations for a wider, more generalizable margin."}, {"question": "Why must features be scaled before training an SVM, especially with an RBF kernel?", "options": ["SVMs require features to have zero mean for the optimization to converge", "SVMs use distance-based computations; unscaled features with larger ranges dominate the distance calculation, biasing the model", "Feature scaling is only needed for the linear kernel, not RBF", "Scaling converts the SVM from a convex to a non-convex optimization problem"], "correct": 1, "explanation": "The RBF kernel computes K(x_i, x_j) = exp(-γ||x_i - x_j||²). If one feature has a much larger scale, it dominates the Euclidean distance, effectively ignoring other features. Standardizing ensures all features contribute equally to the distance computation."}, {"question": "What is the computational complexity of standard SVM training, and what alternatives exist for large datasets?", "options": ["O(n log n); no alternatives needed", "O(n) for all kernel types; GPU acceleration is the only bottleneck", "O(n²) to O(n³); use LinearSVC (O(mn)) or SGDClassifier with hinge loss for large datasets", "O(n d) where d is the number of features; kernel approximation methods are never needed"], "correct": 2, "explanation": "Standard SVM training via SMO has O(n²) to O(n³) complexity due to the kernel matrix computation, making it impractical for datasets with >100K samples. LinearSVC uses liblinear which scales as O(mn). SGDClassifier with hinge loss provides a stochastic alternative for very large datasets."}]'></div>

<div class="flashcard-deck" data-deck-id="svms" data-cards='[
  {"front": "What is the core idea behind support vector machines?", "back": "SVMs find the hyperplane that maximizes the margin between two classes. The data points that define this margin are called support vectors."},
  {"front": "What is the kernel trick and why is it useful?", "back": "It computes dot products in a high-dimensional feature space without explicitly mapping the data, enabling non-linear decision boundaries at the cost of O(1) kernel evaluations."},
  {"front": "How does the C parameter affect a soft-margin SVM?", "back": "Large C creates a narrow margin with fewer violations, risking overfitting. Small C creates a wide margin allowing more violations, leading to better generalization."},
  {"front": "What are support vectors and why do they matter?", "back": "Support vectors are the training points closest to the decision boundary. They are the only points that influence the boundary -- removing all others would not change it."},
  {"front": "Why must you scale features before using SVMs?", "back": "SVMs are distance-based, especially with the RBF kernel. Features with larger scales dominate the distance computation and bias the model."},
  {"front": "When would you choose a linear kernel over RBF for an SVM?", "back": "Use linear for high-dimensional data such as text with TF-IDF when linear separability is suspected. Use RBF for lower-dimensional data with complex boundaries."},
  {"front": "What is the computational complexity of SVM training?", "back": "Standard SMO is O(m^2) to O(m^3), making SVMs unsuitable for datasets with more than about 100,000 samples. Use LinearSVC for large-scale problems."}
]'></div>

