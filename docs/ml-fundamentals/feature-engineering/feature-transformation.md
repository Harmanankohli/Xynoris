---
title: Feature Transformation
tags:
  - feature-engineering
  - "difficulty: intermediate"
  - "company: google"
  - "company: amazon"
last_reviewed: 2026-07
---

# Feature Transformation

## TL;DR

Standardization (zero mean, unit variance) and min-max scaling are the most common transformations, but neither is universally right — the best choice depends on your model and data. Feature transformation converts raw values into a form models can learn from: scaling features, reducing skew, or creating new combinations. Use them when features have different scales, skewed distributions, or when the model expects a specific input distribution (linear models, k-NN, neural networks).

## Intuition

Imagine you're comparing apartment prices (in hundreds of thousands) with number of bedrooms (1-5). If you feed both directly into a distance-based algorithm, price dominates because its numbers are thousands of times larger. Feature transformation puts every feature on a "level playing field."

!!! tip "Analogy"
    Think of currency conversion. You can't directly compare \$50,000 with ¥50,000. Feature transformation is the exchange rate that converts all currencies to the same scale so the comparison makes sense.

## How It Works

### Standardization (Z-score Scaling)

Transforms each feature to have zero mean and unit variance:

$$z = \frac{x - \mu}{\sigma}$$

- Assumes roughly Gaussian distribution, but works reasonably well otherwise.
- Preserves outliers (they stay extreme, just rescaled).
- Default choice for linear models, logistic regression, SVMs, and neural networks.

### Min-Max Scaling

Scales features to a fixed range, typically $[0, 1]$:

$$x_{\text{scaled}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

- Sensitive to outliers (a single extreme value compresses the rest).
- Useful when you need bounded inputs (e.g., neural networks with sigmoid activations, image pixel values).

### Robust Scaling

Uses median and interquartile range instead of mean and standard deviation:

$$x_{\text{scaled}} = \frac{x - \text{median}}{Q_3 - Q_1}$$

- Resistant to outliers. When your data has extreme values, this prevents them from distorting the scale.

???+ eli5 "🧸 Explain Like I'm 5"
    A class of kids lists their heights in centimeters while another lists family income in
    dollars — the numbers are on wildly different scales. **Standardization** rescales every
    feature so it has a mean **μ** of 0 and a spread **σ** of 1, like converting everyone's
    height into "how many standard deviations above or below the class average." That makes a
    170 cm student and a 60k salary directly comparable. **Min-Max** squishes everything
    into the range 0 to 1 using the smallest **x_min** and largest **x_max** values, but one
    extreme billionaire can compress everyone else into a sliver near zero. **Robust scaling**
    sidesteps that by using the median and interquartile range **Q₃ − Q₁**, which ignore
    those outliers entirely.

### Log Transform

Applies $x \to \log(x + 1)$ (the $+1$ handles zeros). Reduces right skew in distributions like income, population counts, or page views. Works when the data spans several orders of magnitude.

### Box-Cox Transform

A parametric power transform that finds the best $\lambda$ to make the data as Gaussian as possible:

$$x^{(\lambda)} = \begin{cases} \frac{x^\lambda - 1}{\lambda} & \lambda \neq 0 \\ \ln(x) & \lambda = 0 \end{cases}$$

- Only works for strictly positive data. Use Yeo-Johnson for data that includes negatives or zeros.

???+ eli5 "🧸 Explain Like I'm 5"
    Some data is bunched up on one side with a long tail stretching out — like incomes where
    most people earn modest amounts but a few earn millions. A **log transform** compresses
    that tail by feeding each value through **log(x + 1)**, pulling extreme values closer to
    the center. **Box-Cox** goes further: it tries a range of power exponents **λ** and picks
    the one that makes the distribution look most like a bell curve. When λ = 0 the formula
    becomes a natural log; otherwise it applies (x^λ − 1) / λ. The catch is that Box-Cox
    needs every value to be strictly positive, so it cannot handle zeros or negatives — use
    Yeo-Johnson in that case.

### Feature Interactions and Polynomial Features

Creates new features by combining existing ones:
- **Polynomial:** $x_1, x_2 \to x_1, x_2, x_1^2, x_1 x_2, x_2^2$
- **Ratios:** $\frac{x_1}{x_2}$ (e.g., debt-to-income ratio)
- **Binning:** Continuous $\to$ categorical (e.g., age $\to$ age group)

### When to Use Which

| Model | Needs Scaling? | Why |
|---|---|---|
| Linear/Logistic Regression | Yes | Gradient descent converges faster with standardized inputs |
| SVM | Yes | Kernel computations depend on feature magnitudes |
| k-NN | Yes | Distance metric is dominated by large-scale features |
| Neural Networks | Yes | Activation functions work best in a consistent input range |
| Decision Trees / Random Forests | No | Splits are based on thresholds, not magnitudes |
| Naive Bayes | No | Likelihoods are computed per feature independently |

## Key Equations

1. **Standardization (Z-score):**
$$z = \frac{x - \mu}{\sigma}$$
   <!-- eli5-skip: notation restatement; concept explained in prose above -->
   - $x$: original feature value
   - $\mu$: mean of the feature across the training set
   - $\sigma$: standard deviation of the feature across the training set

2. **Min-Max Scaling:**
$$x_{\text{scaled}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$
   <!-- eli5-skip: notation restatement; concept explained in prose above -->
   - $x_{\min}, x_{\max}$: minimum and maximum values in the training set

3. **Robust Scaling:**
$$x_{\text{scaled}} = \frac{x - Q_2}{Q_3 - Q_1}$$
   <!-- eli5-skip: notation restatement; concept explained in prose above -->
   - $Q_1, Q_2, Q_3$: 25th, 50th, and 75th percentiles

4. **Box-Cox Transform:**
$$x^{(\lambda)} = \frac{x^\lambda - 1}{\lambda}, \quad x > 0, \; \lambda \in \mathbb{R}$$
   <!-- eli5-skip: notation restatement; concept explained in prose above -->
   - $\lambda$: parameter optimized via maximum likelihood to maximize normality

5. **Log Transform:**
$$x' = \log(x + 1)$$
   <!-- eli5-skip: notation restatement; concept explained in prose above -->
   - The $+1$ prevents $\log(0)$; the constant 1 is added before the log

## Code Implementation

### Using Scikit-Learn

```python
import numpy as np
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    PowerTransformer, PolynomialFeatures
)

# --- Sample data ---
X = np.array([
    [100, 0.5, 3],
    [200, 1.2, 7],
    [150, 0.8, 5],
    [1000, 2.0, 12],  # row with an outlier in col 0
    [120, 0.6, 4],
])

# --- Standardization ---
scaler = StandardScaler()
X_standardized = scaler.fit_transform(X)
print("Standardized:\n", X_standardized)

# --- Min-Max Scaling ---
minmax = MinMaxScaler(feature_range=(0, 1))
X_minmax = minmax.fit_transform(X)
print("Min-Max:\n", X_minmax)

# --- Robust Scaling (outlier-resistant) ---
robust = RobustScaler()
X_robust = robust.fit_transform(X)
print("Robust:\n", X_robust)

# --- Box-Cox (strictly positive data only) ---
pt = PowerTransformer(method='box-cox')
X_positive = np.abs(X) + 1  # ensure positive for demo
X_boxcox = pt.fit_transform(X_positive)
print("Box-Cox:\n", X_boxcox)

# --- Yeo-Johnson (handles zeros and negatives) ---
pt_yj = PowerTransformer(method='yeo-johnson')
X_yeojohnson = pt_yj.fit_transform(X)
print("Yeo-Johnson:\n", X_yeojohnson)

# --- Log Transform ---
X_log = np.log1p(X)  # log(x + 1)
print("Log:\n", X_log)

# --- Polynomial Features ---
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X[:, :2])  # 2 features -> 5 features
print("Poly feature names:", poly.get_feature_names_out())
```

### From Scratch

```python
import numpy as np


class StandardScalerScratch:
    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        return X * self.std_ + self.mean_


class MinMaxScalerScratch:
    def __init__(self, feature_range=(0, 1)):
        self.min_range, self.max_range = feature_range

    def fit(self, X):
        self.data_min_ = np.min(X, axis=0)
        self.data_max_ = np.max(X, axis=0)
        self.data_range_ = self.data_max_ - self.data_min_
        return self

    def transform(self, X):
        X_std = (X - self.data_min_) / self.data_range_
        return X_std * (self.max_range - self.min_range) + self.min_range

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class RobustScalerScratch:
    def fit(self, X):
        self.median_ = np.median(X, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        self.iqr_ = q75 - q25
        return self

    def transform(self, X):
        return (X - self.median_) / self.iqr_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def box_cox_transform(x, lam):
    """Apply Box-Cox with a given lambda. x must be > 0."""
    if lam == 0:
        return np.log(x)
    return (x ** lam - 1) / lam


def find_best_box_cox_lambda(x):
    """Grid search for lambda that maximizes log-likelihood."""
    best_lam, best_ll = 0, -np.inf
    n = len(x)
    for lam in np.linspace(-2, 2, 200):
        transformed = box_cox_transform(x, lam)
        # Log-likelihood of normal distribution
        mu = np.mean(transformed)
        sigma2 = np.var(transformed)
        ll = (lam - 1) * np.sum(np.log(x)) - n / 2 * np.log(sigma2)
        if ll > best_ll:
            best_ll = ll
            best_lam = lam
    return best_lam
```

## Interview Angle

Feature transformation questions test your understanding of how preprocessing choices interact with model assumptions.

!!! info "What Interviewers Want to Hear"
    - Which models *require* scaling and which don't (and why)
    - The difference between standardization and normalization (many candidates confuse them)
    - Why you must fit the scaler on training data only, then transform both train and test
    - When log transforms are appropriate (right-skewed, multiplicative processes)
    - How outlier handling connects to the choice of scaler

**Common question phrasings:**

- "Your feature has a long right tail. What transformation would you apply?"
- "Why do we standardize features before feeding them into a neural network?"
- "Does a decision tree care about feature scaling? Why or why not?"
- "Walk me through how you'd preprocess a dataset with features on wildly different scales."

## Common Follow-Up Questions

- **Q: Why fit the scaler only on training data?**
  A: The scaler learns parameters ($\mu$, $\sigma$, min, max) from the data. If you fit on the full dataset, test data statistics leak into training — this is data leakage. Fit on train, then `transform` both train and test.

- **Q: When would you choose RobustScaler over StandardScaler?**
  A: When your data has significant outliers. StandardScaler uses mean and std, which are sensitive to outliers. RobustScaler uses median and IQR, which aren't pulled by extreme values.

- **Q: What's the difference between normalization and standardization?**
  A: Standardization ($z$-score) maps to mean=0, std=1 with no fixed range. Normalization (min-max) maps to a fixed range like $[0, 1]$. "Normalization" is also sometimes used loosely to mean any scaling — context matters.

- **Q: Can transformation fix a fundamentally non-linear relationship?**
  A: It can linearize it. For example, if $y = a \log(x)$, then using $\log(x)$ as a feature makes the relationship linear in the transformed space. But it won't help if there's no functional form that linearizes the relationship.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Scaling the target variable when it's not needed. Tree-based models don't need it; linear models sometimes benefit from it for interpretability, but it's optional.
    - **Mistake:** Using MinMaxScaler when there are outliers. A single outlier at 10,000 compresses all other values into a tiny range near 0.
    - **Mistake:** Applying Box-Cox to data with zeros or negatives. Box-Cox requires strictly positive values. Use Yeo-Johnson instead.
    - **Mistake:** Fitting the scaler on the entire dataset before splitting. This leaks test set statistics into training. Always fit on train, transform both.
    - **Mistake:** Assuming tree-based models need scaling. Decision trees use threshold-based splits — scaling has zero effect on them.
    - **Mistake:** Confusing normalization (scaling to [0,1]) with statistical normalization (making a distribution Gaussian). The same word means different things in different contexts.

## Connections

- **Prerequisite:** [Linear Regression](../supervised-learning/linear-regression.md) — scaling directly affects gradient descent convergence
- **Prerequisite:** [SVMs](../supervised-learning/svms.md) — kernel distances depend on feature scale
- **Related:** [Feature Selection](feature-selection.md) — transformation and selection are often applied together
- **Related:** [Handling Missing Data](handling-missing-data.md) — imputation should happen before transformation
- **Related:** [Encoding Categorical](encoding-categorical.md) — categorical features need encoding before transformation
- **Next:** [Clustering](../unsupervised-learning/clustering.md) — distance-based clustering is sensitive to feature scale

## Where to go next

- Continue your journey with [Feature Selection](feature-selection.md)
- Explore [Encoding Categorical Variables](encoding-categorical.md)
- See [Data Pipelines & Processing](../../ml-system-design/data-engineering/data-pipelines.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why don&#39;t decision trees require feature scaling?", "options": ["They automatically scale features during training", "They use threshold-based splits, so the magnitude of feature values doesn&#39;t affect the splits", "They only work with categorical features that don&#39;t need scaling", "They use L2 regularization which is scale-invariant"], "correct": 1, "explanation": "Decision trees split on conditions like feature <= threshold. The relative scale of features doesn&#39;t matter because the threshold adapts to the feature&#39;s natural range. Scaling has zero effect on tree-based models, unlike distance-based or gradient-based models."}, {"question": "When should you use RobustScaler instead of StandardScaler?", "options": ["When the data is normally distributed", "When the data has significant outliers that would distort mean and standard deviation", "When you need features bounded to [0, 1]", "When the features are categorical rather than continuous"], "correct": 1, "explanation": "StandardScaler uses mean and standard deviation, which are both sensitive to outliers — a single extreme value can shift the mean and inflate the std. RobustScaler uses median and interquartile range (IQR), which are resistant to outliers, making it the better choice when extreme values are present."}, {"question": "What is the critical requirement when applying Box-Cox transformation to data?", "options": ["The data must be normally distributed before transformation", "The data must contain at least 100 samples", "The data must be strictly positive (no zeros or negatives)", "The data must be standardized first"], "correct": 2, "explanation": "Box-Cox is defined as (x^lambda - 1) / lambda for lambda != 0 and ln(x) for lambda = 0, both requiring x > 0. For data with zeros or negative values, use Yeo-Johnson transformation instead, which handles the full real line."}, {"question": "Why must you fit the scaler on training data only and then transform both train and test sets?", "options": ["To make the code run faster on smaller training sets", "To prevent data leakage where test set statistics influence the scaled training features", "To ensure the test set gets different scaling than the training set", "To comply with scikit-learn&#39;s API design"], "correct": 1, "explanation": "The scaler learns parameters (mean, std, min, max) from the data. If you fit on the full dataset, test set statistics leak into the scaling applied to training data. This inflates performance estimates. Always fit on train only, then use transform() on both sets."}, {"question": "How does a log transform help with right-skewed data, and why is log(x + 1) used instead of log(x)?", "options": ["Log compresses large values and expands small values, reducing skew; the +1 handles zero values", "Log increases the variance of the data; the +1 adds a constant offset for stability", "Log makes the data normally distributed by definition; the +1 prevents negative outputs", "Log removes outliers from the data; the +1 is a smoothing parameter"], "correct": 0, "explanation": "Log compresses large values more than small values, pulling in a long right tail and making the distribution more symmetric. The +1 (log1p) is necessary because log(0) is undefined — adding 1 ensures all values, including zero, produce finite outputs."}]'></div>
