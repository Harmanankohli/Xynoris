---
title: Handling Missing Data
tags:
  - feature-engineering
  - "difficulty: intermediate"
  - "company: amazon"
  - "company: meta"
last_reviewed: 2026-07
---

# Handling Missing Data

## TL;DR

Missing data is the reality of every production ML system — sensors fail, users skip form fields, database pipelines break. The right fix depends on **why** the data is missing, not just how much is missing. If data is missing randomly (some fields just occasionally blank out, regardless of the actual value), you can usually drop those rows or fill with averages without causing problems. But if data is missing for a reason related to the value itself — e.g., high-income people skip the income question, or patients with a certain disease refuse a specific test — then dropping those rows or filling with averages silently distorts your model's understanding of reality. Always investigate the pattern of missingness before choosing how to handle it.

## Intuition

Imagine a survey where people skip the "income" question. If they skip it randomly (some high earners, some low), that's different from high earners systematically refusing to answer. In the first case, dropping those rows is fine. In the second, you'd bias your dataset toward lower incomes. The *pattern* of missingness matters more than the *amount*.

!!! tip "Analogy"
    Think of a puzzle with missing pieces. If the missing pieces are random spots, you can still see the full picture. If the entire bottom-right corner is missing, you're losing a specific part of the image. How you "fill in" the gaps depends on why they're missing.

## How It Works

### Missingness Mechanisms

Before choosing a strategy, classify *why* the data is missing:

- **MCAR (Missing Completely At Random):** The probability of missingness is the same for all observations. Example: a lab sample was dropped on the floor. Missingness is unrelated to any feature or the target.
- **MAR (Missing At Random):** The probability of missingness depends on *observed* data but not on the missing value itself. Example: younger people are less likely to report income, but among people of the same age, missingness doesn't depend on income.
- **MNAR (Missing Not At Random):** The probability of missingness depends on the missing value itself. Example: people with very high incomes refuse to report it. This is the hardest case — the missingness carries information.

### Deletion Strategies

**Listwise deletion (drop rows):** Remove any row with at least one missing value.
- Safe under MCAR. Under MAR or MNAR, it introduces bias and reduces sample size.
- Rule of thumb: if more than 5-10% of rows have missing values, dropping them loses too much data.

**Pairwise deletion (drop per-pair):** For each computation (e.g., correlation between two columns), use only rows where *both* columns are non-missing.
- Preserves more data than listwise deletion. Can produce correlation matrices that are non-positive-definite.

### Imputation Strategies

**Mean/Median/Mode imputation:** Replace missing values with the column mean (continuous) or mode (categorical).
- Simple, fast. Downside: it reduces variance, weakens correlations between features, and ignores the uncertainty of the imputed value.

**K-Nearest Neighbors (KNN) imputation:** Find the $k$ most similar complete rows and average their values for the missing feature.
- Captures local structure. Expensive on large datasets ($O(n^2)$ without indexing).

**Multivariate Imputation by Chained Equations (MICE):** Iteratively models each feature with missing values as a function of all other features. Each feature gets its own imputation model (e.g., linear regression for continuous, logistic for binary).
- Gold standard for tabular data. Handles complex relationships between features.

**Indicator/flag imputation:** Add a binary column `feature_was_missing` alongside the imputed value. Preserves the information that data was missing — useful when missingness itself is predictive (MNAR).

### Model-Based Approaches

Some models handle missing data natively:
- **XGBoost / LightGBM:** Learn optimal default directions for missing values at each split.
- **Decision trees:** Can route missing values down either branch during training.

For models that don't, you must impute first — but imputation should happen *inside* cross-validation to avoid leakage.

### Time-Series Specific

For sequential data, forward-fill (carry the last known value forward) and backward-fill are common. Interpolation (linear, spline) is another option. Never use future data to fill past values — that's temporal leakage.

## Key Equations

1. **Mean Imputation:**

$$x_i = \bar{x} = \frac{1}{n_{\text{obs}}} \sum_{j: x_j \text{ observed}} x_j$$

<!-- eli5-skip: explained in prose above -->
   - $\bar{x}$: mean of observed values
   - $n_{\text{obs}}$: number of non-missing observations

2. **KNN Imputation (distance-weighted):**

$$\hat{x}_i = \frac{\sum_{j \in \mathcal{N}(i)} w_j \, x_j}{\sum_{j \in \mathcal{N}(i)} w_j}$$

<!-- eli5-skip: explained in prose above -->
   - $\mathcal{N}(i)$: set of $k$ nearest neighbors of sample $i$
   - $w_j = \frac{1}{d(i, j)}$: inverse distance weight
   - Distance computed on observed features only

3. **MICE Regression Step (for feature $j$ with missing values):**

$$\hat{x}_{i}^{(j)} = \beta_0 + \sum_{k \neq j} \beta_k \, x_i^{(k)} + \epsilon_i$$

<!-- eli5-skip: explained in prose above -->
   - $x_i^{(k)}$: values of other features for sample $i$
   - $\beta$: regression coefficients estimated from observed rows
   - This is repeated iteratively for each feature with missing data

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to fill blank cells without fooling the model into thinking you measured something you didn't. The simplest trick — **mean imputation** — replaces every blank with the column average; it's fast but flattens the data's natural spread and pretends a guess is a real measurement. **KNN imputation** is smarter: for each blank it finds the **k** most similar rows that do have a value and blends their numbers, weighted by how close each neighbor is. **MICE** goes further, fitting a mini regression for every column with blanks using the other columns as inputs, then looping until the fills stabilize. The golden rule is to fit all of these on the training fold only — peeking at the test fold's values leaks information and inflates scores.

## Code Implementation

### Using Scikit-Learn

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# --- Sample data with missing values ---
X = np.array([
    [1.0, 2.0, np.nan],
    [3.0, np.nan, 6.0],
    [np.nan, 8.0, 9.0],
    [4.0, 5.0, 6.0],
    [7.0, np.nan, 3.0],
])

# --- Mean/Median Imputation ---
imputer_mean = SimpleImputer(strategy='mean')
X_mean = imputer_mean.fit_transform(X)
print("Mean imputed:\n", X_mean)

imputer_median = SimpleImputer(strategy='median')
X_median = imputer_median.fit_transform(X)
print("Median imputed:\n", X_median)

# --- Constant fill (e.g., zero or a sentinel value) ---
imputer_const = SimpleImputer(strategy='constant', fill_value=-1)
X_const = imputer_const.fit_transform(X)

# --- KNN Imputation ---
knn_imp = KNNImputer(n_neighbors=2, weights='distance')
X_knn = knn_imp.fit_transform(X)
print("KNN imputed:\n", X_knn)

# --- MICE (Iterative Imputation) ---
mice = IterativeImputer(max_iter=10, random_state=42)
X_mice = mice.fit_transform(X)
print("MICE imputed:\n", X_mice)

# --- Missing indicator columns ---
from sklearn.impute import MissingIndicator
indicator = MissingIndicator()
mask = indicator.fit_transform(X)
print("Missing mask:\n", mask)

# Combine imputed + indicator
X_augmented = np.hstack([X_mean, mask.astype(float)])
print("Augmented shape:", X_augmented.shape)
```

### From Scratch

```python
import numpy as np


def mean_impute(X):
    """Column-wise mean imputation."""
    X_filled = X.copy()
    for col in range(X.shape[1]):
        mask = np.isnan(X_filled[:, col])
        if mask.any():
            col_mean = np.nanmean(X_filled[:, col])
            X_filled[mask, col] = col_mean
    return X_filled


def median_impute(X):
    """Column-wise median imputation."""
    X_filled = X.copy()
    for col in range(X.shape[1]):
        mask = np.isnan(X_filled[:, col])
        if mask.any():
            col_median = np.nanmedian(X_filled[:, col])
            X_filled[mask, col] = col_median
    return X_filled


def knn_impute(X, k=3):
    """KNN imputation using Euclidean distance on observed features."""
    X_filled = X.copy()
    n_samples, n_features = X.shape

    for i in range(n_samples):
        for j in range(n_features):
            if np.isnan(X[i, j]):
                # Find rows where this feature is observed
                observed_mask = ~np.isnan(X[:, j])
                if not observed_mask.any():
                    X_filled[i, j] = 0  # fallback
                    continue

                # Compute distance using only features both rows observe
                distances = []
                for idx in np.where(observed_mask)[0]:
                    both_observed = ~np.isnan(X[i, :]) & ~np.isnan(X[idx, :])
                    if both_observed.any():
                        d = np.sqrt(
                            np.sum((X[i, both_observed] -
                                    X[idx, both_observed]) ** 2)
                        )
                    else:
                        d = np.inf
                    distances.append((idx, d))

                # Pick k nearest
                distances.sort(key=lambda x: x[1])
                neighbors = distances[:k]

                # Weighted average (inverse distance)
                weights = np.array([1.0 / (d + 1e-8) for _, d in neighbors])
                values = np.array([X[idx, j] for idx, _ in neighbors])
                X_filled[i, j] = np.average(values, weights=weights)

    return X_filled


def mice_scratch(X, n_iter=5):
    """Simplified MICE: iterative regression imputation."""
    X_filled = mean_impute(X.copy())  # initial fill
    n_samples, n_features = X.shape
    missing_mask = np.isnan(X)

    for _ in range(n_iter):
        for j in range(n_features):
            if not missing_mask[:, j].any():
                continue
            # Use other features to predict feature j
            observed = ~missing_mask[:, j]
            other_cols = [c for c in range(n_features) if c != j]
            X_train = X_filled[observed][:, other_cols]
            y_train = X[observed, j]

            # Simple linear regression (no intercept for brevity)
            # Add bias column
            X_train_b = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
            beta = np.linalg.lstsq(X_train_b, y_train, rcond=None)[0]

            # Predict missing
            missing = missing_mask[:, j]
            X_pred = X_filled[missing][:, other_cols]
            X_pred_b = np.hstack([np.ones((X_pred.shape[0], 1)), X_pred])
            X_filled[missing, j] = X_pred_b @ beta

    return X_filled
```

## Interview Angle

Missing data questions probe your understanding of real-world data pipelines and your ability to reason about bias.

!!! info "What Interviewers Want to Hear"
    - The MCAR / MAR / MNAR distinction — and why it matters more than the percentage missing
    - Why mean imputation is a poor default (reduces variance, weakens correlations)
    - The importance of adding missingness indicators when missingness might be informative
    - That imputation must happen *inside* cross-validation to prevent data leakage
    - How tree-based models handle missing data natively

**Common question phrasings:**

- "You receive a dataset where 30% of values in a column are missing. What do you do?"
- "What's the difference between MCAR, MAR, and MNAR? How does it affect your strategy?"
- "Why is filling missing values with the mean problematic?"
- "How does XGBoost handle missing values internally?"

## Common Follow-Up Questions

- **Q: How do you test whether data is MCAR?**
  A: Little's MCAR test is a formal statistical test. Practically, you can check whether the pattern of missingness correlates with observed features — if it does, it's not MCAR. Visualize missingness patterns with a heatmap or use the `missingno` library.

- **Q: When is dropping rows acceptable?**
  A: When data is MCAR, the fraction of missing rows is small (<5%), and you have enough data that losing rows doesn't hurt. If the missingness is systematic (MAR/MNAR), dropping rows introduces bias.

- **Q: Why does mean imputation reduce correlations?**
  A: Filling all missing values with the mean shrinks the variance of that feature toward zero. Since correlation = covariance / (std_x * std_y), lower variance means lower measured correlation, even if the true relationship is strong.

- **Q: Should you impute before or after feature engineering?**
  A: After basic cleaning but before transformations that depend on complete data (scaling, polynomial features). The exact order depends on the pipeline, but imputation should always be inside the cross-validation loop.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Filling missing values with 0. Zero is a valid value for most features — using it as a placeholder conflates "missing" with "actually zero."
    - **Mistake:** Imputing on the full dataset before train/test split. This leaks information from the test set into training. Always fit the imputer on the training fold only.
    - **Mistake:** Assuming MCAR without testing. Most real-world missing data is MAR or MNAR. Treating MNAR data as MCAR introduces systematic bias.
    - **Mistake:** Ignoring missingness as a feature. In MNAR scenarios, the *fact* that a value is missing is itself informative (e.g., high-income earners hiding income). Add a binary indicator column.
    - **Mistake:** Using the same imputation strategy for all columns. A sensor reading missing (MCAR) should be handled differently than a survey question skipped (possibly MNAR).

## Connections

- **Prerequisite:** [Linear Regression](../supervised-learning/linear-regression.md) — regression-based imputation relies on linear models
- **Related:** [Feature Transformation](feature-transformation.md) — transformations should come after imputation
- **Related:** [Feature Selection](feature-selection.md) — features with excessive missingness may be dropped
- **Related:** [Encoding Categorical](encoding-categorical.md) — categorical missing values may be treated as a separate category
- **Next:** [Data Quality](../../ml-system-design/data-engineering/data-quality.md) — broader context on data quality in production ML

## Where to go next

- Continue your journey with [Feature Transformation](feature-transformation.md)
- Explore [Feature Selection](feature-selection.md)
- See [Data Quality Systems](../../ml-system-design/data-engineering/data-quality.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key distinction between MAR (Missing At Random) and MNAR (Missing Not At Random)?", "options": ["MAR means data is missing uniformly at random; MNAR means it follows a pattern", "MAR means missingness depends on observed data but not the missing value itself; MNAR means missingness depends on the missing value", "MAR means less than 5% is missing; MNAR means more than 30% is missing", "MAR can be handled by dropping rows; MNAR always requires imputation"], "correct": 1, "explanation": "In MAR, the probability of missingness can be predicted from other observed features (e.g., younger people skip income questions) but not from the missing value itself. In MNAR, the missing value itself influences whether it&#39;s observed (e.g., high earners hide their income). This distinction drives the choice of strategy."}, {"question": "Why is mean imputation considered a poor default strategy for handling missing data?", "options": ["It is computationally expensive for large datasets", "It reduces variance, weakens correlations between features, and ignores imputation uncertainty", "It can only be applied to normally distributed features", "It introduces negative values into the dataset"], "correct": 1, "explanation": "Filling all missing values with the mean shrinks that feature&#39;s variance toward zero (many values are now identical). Since correlation depends on variance, measured correlations weaken. Additionally, mean imputation treats imputed values as certain, ignoring the uncertainty that they were missing in the first place."}, {"question": "How do XGBoost and LightGBM handle missing values natively?", "options": ["They drop rows with any missing values before training", "They fill missing values with the column mean automatically", "They learn optimal default directions for missing values at each split during training", "They cannot handle missing values — you must impute first"], "correct": 2, "explanation": "XGBoost and LightGBM learn at each tree split which direction (left or right child) sends missing values to minimize the loss. This is model-native handling — no imputation needed. The algorithm treats missingness as informative information that can be learned."}, {"question": "When is dropping rows with missing values acceptable?", "options": ["Always, as long as you have enough data", "When data is MCAR, the fraction of missing rows is small, and you have sufficient data", "When more than 30% of values are missing in any column", "When the missing values are in features not used by the model"], "correct": 1, "explanation": "Listwise deletion (dropping rows) is safe only under MCAR (Missing Completely At Random), where missingness is unrelated to any feature or the target. Under MAR or MNAR, dropping rows introduces systematic bias. Additionally, the fraction should be small enough that losing rows doesn&#39;t hurt statistical power."}, {"question": "What is the purpose of adding a binary missingness indicator column alongside imputed values?", "options": ["To make the imputed values more accurate", "To preserve the information that data was missing, which may itself be predictive (useful in MNAR)", "To speed up model training by providing an additional feature", "To satisfy scikit-learn&#39;s pipeline requirements"], "correct": 1, "explanation": "In MNAR scenarios, the fact that a value is missing is itself informative — for example, high-income earners refusing to report income. Adding a binary flag (1 if was missing, 0 otherwise) preserves this signal that would otherwise be lost after imputation."}]'></div>

<div class="flashcard-deck" data-deck-id="handling-missing-data" data-cards='[{"front": "What is the key distinction between MAR and MNAR?", "back": "In MAR, missingness depends on observed data but not the missing value itself. In MNAR, missingness depends on the missing value itself, making it the hardest case where the pattern of missingness carries information."}, {"front": "Why is mean imputation considered a poor default strategy?", "back": "Mean imputation reduces variance, weakens correlations between features, and ignores imputation uncertainty. It treats imputed values as though they were real measurements."}, {"front": "How do XGBoost and LightGBM handle missing values natively?", "back": "They learn optimal default directions for missing values at each split during training. The algorithm decides whether missing values should go left or right based on which direction minimizes loss."}, {"front": "When is dropping rows with missing values acceptable?", "back": "When data is MCAR, the fraction of missing rows is small under 5 percent, and sufficient data remains. If missingness is systematic, dropping rows introduces bias."}, {"front": "Why should you add missingness indicator columns?", "back": "In MNAR scenarios, the fact that a value is missing is itself informative. A binary indicator column preserves this information for the model to learn from."}, {"front": "What is the golden rule of imputation in cross-validation?", "back": "Imputation parameters must be learned on the training fold only and then applied to the test fold. Peeking at test fold values during imputation leaks information and inflates performance scores."}]'></div>


