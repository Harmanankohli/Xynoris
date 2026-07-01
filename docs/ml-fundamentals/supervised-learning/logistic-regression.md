# Logistic Regression

## TL;DR

Despite its name, Logistic Regression is a classification algorithm that models the probability of a binary outcome using the sigmoid function applied to a linear combination of features. It outputs calibrated probabilities between 0 and 1, trained by maximizing the log-likelihood (equivalently minimizing binary cross-entropy). It is the go-to baseline for binary classification and extends naturally to multi-class settings.

## Intuition

Imagine you're deciding whether to approve a loan based on income and credit score. You could use linear regression, but it might predict a "probability" of 1.3 or -0.2 — meaningless. Logistic regression wraps the linear output in a sigmoid curve that squashes any real number into the 0-to-1 range.

Think of it as fitting an S-shaped curve through your data instead of a straight line. Points far above the threshold get probabilities near 1; points far below get near 0.

## How It Works

### The Model

For input $\mathbf{x}$, logistic regression computes:

$$z = \mathbf{w}^T \mathbf{x} + b$$

$$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

The predicted class is $\hat{y} = 1$ if $\hat{p} \geq 0.5$, else $\hat{y} = 0$.

### The Sigmoid Function

The sigmoid $\sigma(z)$ maps $(-\infty, +\infty)$ to $(0, 1)$:

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)(1 - \sigma(z))$$

This derivative property makes gradient computation efficient.

### Loss Function: Binary Cross-Entropy

Unlike MSE (which is non-convex for logistic regression), the log-loss is convex and guarantees a global minimum:

$$J(\mathbf{w}) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(\hat{p}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{p}^{(i)}) \right]$$

### Gradient Descent Update

$$w_j := w_j - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( \hat{p}^{(i)} - y^{(i)} \right) x_j^{(i)}$$

Note the gradient has the same form as linear regression — the difference is in how $\hat{p}$ is computed.

### Decision Boundary

The decision boundary is the set of points where $\mathbf{w}^T \mathbf{x} + b = 0$, which is a hyperplane in feature space. Logistic regression is inherently a linear classifier.

### Multi-Class Extensions

- **One-vs-Rest (OvR):** Train $K$ binary classifiers, each distinguishing one class from all others.
- **Softmax (Multinomial Logistic Regression):** Generalizes the sigmoid to $K$ classes:

$$P(y = k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^T \mathbf{x}}}{\sum_{j=1}^{K} e^{\mathbf{w}_j^T \mathbf{x}}}$$

```mermaid
graph LR
    A[Input Features x] --> B[Linear: z = w·x + b]
    B --> C[Sigmoid: σz]
    C --> D{p ≥ 0.5?}
    D -->|Yes| E[Class 1]
    D -->|No| F[Class 0]
```

## Key Equations

| Equation | Name | Variables |
|----------|------|-----------|
| $\sigma(z) = \frac{1}{1 + e^{-z}}$ | Sigmoid | $z$: linear score |
| $\hat{p} = \sigma(\mathbf{w}^T\mathbf{x} + b)$ | Probability Output | $\mathbf{w}$: weights, $b$: bias |
| $J = -\frac{1}{m}\sum[y\log\hat{p} + (1-y)\log(1-\hat{p})]$ | Binary Cross-Entropy | $m$: samples |
| $\text{odds} = \frac{p}{1-p}$ | Odds | $p$: probability |
| $\log\left(\frac{p}{1-p}\right) = \mathbf{w}^T\mathbf{x} + b$ | Log-Odds (Logit) | Logit is the link function |

## Code Implementation

### Scikit-Learn

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.datasets import make_classification
import numpy as np

# Generate binary classification data
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                           n_classes=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Binary Logistic Regression
model = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"Coefficients: {model.coef_}")
print(f"Intercept: {model.intercept_}")

# Multi-class (Softmax)
X_multi, y_multi = make_classification(n_samples=1000, n_features=10,
                                        n_informative=5, n_classes=3, n_clusters_per_class=1)
multi_model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
multi_model.fit(X_multi, y_multi)
print(f"Multi-class accuracy: {multi_model.score(X_multi, y_multi):.4f}")
```

### From Scratch

```python
import numpy as np

class LogisticRegressionScratch:
    def __init__(self, lr=0.01, n_iters=1000, reg=None, alpha=0.01):
        self.lr = lr
        self.n_iters = n_iters
        self.reg = reg
        self.alpha = alpha

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0

        for _ in range(self.n_iters):
            z = X @ self.w + self.b
            p = self._sigmoid(z)
            error = p - y

            dw = (1 / m) * (X.T @ error)
            db = (1 / m) * np.sum(error)

            if self.reg == 'l2':
                dw += (self.alpha / m) * self.w
            elif self.reg == 'l1':
                dw += (self.alpha / m) * np.sign(self.w)

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict_proba(self, X):
        return self._sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y):
        return np.mean(self.predict(X) == y)

# Usage
model = LogisticRegressionScratch(lr=0.1, n_iters=2000)
model.fit(X_train, y_train)
print(f"Accuracy: {model.score(X_test, y_test):.4f}")
```

## Interview Angle

**What interviewers ask:**
1. "Why use cross-entropy instead of MSE for logistic regression?"
2. "What does the output of logistic regression represent?"
3. "How do you interpret the coefficients?"
4. "What's the difference between logistic regression and a neural network with no hidden layer?"

**What they look for:**
- Understanding that MSE creates a non-convex loss surface for logistic regression.
- Ability to explain log-odds: a one-unit increase in $x_j$ changes the log-odds by $w_j$.
- Recognition that logistic regression IS a single-layer neural network with sigmoid activation.
- Knowledge of calibration — logistic regression produces well-calibrated probabilities by design.

## Common Follow-Up Questions

1. **"How do you handle imbalanced classes?"**
   Use class weights (`class_weight='balanced'`), oversampling (SMOTE), undersampling, or adjust the decision threshold. Evaluate with precision, recall, F1, or PR-AUC instead of accuracy.

2. **"When should you NOT use logistic regression?"**
   When the decision boundary is highly non-linear, features have complex interactions, or the data has unstructured inputs (images, text without feature engineering).

3. **"What's the role of the regularization parameter C?"**
   $C = 1/\lambda$. Small $C$ = strong regularization (simpler model). Large $C$ = weak regularization (fits training data more closely).

4. **"How do you get feature importance?"**
   The magnitude of $|w_j|$ indicates importance (after feature scaling). Use `model.coef_` and examine the sign for direction of effect.

## Common Mistakes & Misconceptions

- **"Logistic regression is for regression tasks."** — No, it's a classifier. The name comes from the logistic (sigmoid) function used.
- **"The output is a probability."** — It's a calibrated estimate, but not always well-calibrated in practice. Use calibration curves (Platt scaling, isotonic regression) to verify.
- **"Logistic regression assumes normality of features."** — It does not. It assumes a linear relationship between features and the log-odds.
- **"You need to set a threshold of 0.5."** — The optimal threshold depends on the cost of false positives vs. false negatives. Use ROC or PR curves to choose.

## Connections

- **[Linear Regression](./linear-regression.md)** — Logistic regression is the classification counterpart; the sigmoid wraps the linear model.
- **[Naive Bayes](./naive-bayes.md)** — Both are linear classifiers. Naive Bayes makes stronger assumptions (feature independence) but can be better with small data.
- **[Support Vector Machines](./svms.md)** — SVMs find a decision boundary with maximum margin; logistic regression finds one that maximizes likelihood.
- **[Decision Trees](./decision-trees-random-forests.md)** — Trees capture non-linear boundaries that logistic regression cannot without feature engineering.
