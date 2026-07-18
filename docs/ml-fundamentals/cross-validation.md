---
title: Cross-Validation
tags:
  - ml-fundamentals
  - cross-validation
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Cross-Validation

## CV Methods

```mermaid
flowchart LR
    Data["Training Data"] --> KFold["K-Fold CV"]
    Data --> Strat["Stratified CV"]
    Data --> Time["Time-Series CV"]
    Data --> Nested["Nested CV"]
    KFold --> Estimate["Generalization Estimate"]
    Strat --> Estimate
    Time --> Estimate
    Nested --> Estimate

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Cross-validation is the standard technique for estimating how well a model generalizes to unseen data by systematically partitioning your dataset into training and validation folds. K-fold CV is the most common variant, but stratified, leave-one-out, and time-series CV each serve specific data scenarios.

## Intuition

Imagine you're a teacher creating an exam. You could test students on the exact same questions they studied — but that only measures memorization, not understanding. Instead, you hold out some questions they haven't seen. Cross-validation does the same for ML models: train on most of the data, evaluate on the held-out portion, and repeat until every data point has been in the test set exactly once. This gives an unbiased estimate of generalization performance.

## How It Works

### K-Fold Cross-Validation

The most widely used variant:

1. Split the dataset into $k$ equal-sized folds.
2. For each fold $i$ (from 1 to $k$):
   - Train the model on all folds except fold $i$.
   - Evaluate on fold $i$.
3. Report the mean and standard deviation of the $k$ scores.

Common choices: $k = 5$ or $k = 10$. Smaller $k$ is faster but has higher variance in the estimate. Larger $k$ is more computationally expensive but reduces variance.

### Variants

**Stratified K-Fold**: Ensures each fold has approximately the same class distribution as the full dataset. Essential for imbalanced classification — without stratification, some folds might have very few minority-class samples, giving unreliable estimates.

**Leave-One-Out (LOO)**: $k = n$ (one sample per fold). Gives the least biased estimate but has the highest variance (each training set differs by only one sample) and is computationally expensive. Useful for very small datasets.

**Repeated K-Fold**: Run k-fold CV multiple times with different random splits. Reduces variance of the estimate at the cost of more computation. Common: 5x or 10x repeated 5-fold CV.

**Group K-Fold**: Ensures all samples from the same group (e.g., same patient, same user) stay in the same fold. Critical when samples are not independent — without this, information leaks between train and test sets.

**Time Series Split**: For temporal data, always train on past and validate on future. Standard k-fold would leak future information into training. Uses expanding or sliding window.

### Nested Cross-Validation

When you need to both tune hyperparameters AND estimate generalization performance:

- **Outer loop**: Estimates generalization error.
- **Inner loop**: Selects the best hyperparameters.

This prevents the optimistic bias that occurs when you use the same data for hyperparameter tuning and performance estimation.

### Bias-Variance of CV Estimates

| Method | Bias | Variance | Computation |
|---|---|---|---|
| LOO | Low | High | High |
| 10-fold | Low-Medium | Medium | Medium |
| 5-fold | Medium | Medium-High | Low |
| 3-fold | Higher | Higher | Lowest |
| Hold-out | Highest | Highest | Lowest |

### When to Use What

- **Small dataset (< 500 samples)**: 10-fold or LOO
- **Medium dataset (500–10K)**: 5-fold or 10-fold
- **Large dataset (> 10K)**: 5-fold is usually sufficient; hold-out may be acceptable
- **Imbalanced classes**: Stratified k-fold
- **Temporal data**: Time series split
- **Grouped data**: Group k-fold

## Key Equations

**K-fold CV estimate of generalization error**:

$$\text{CV}_{(k)} = \frac{1}{k} \sum_{i=1}^{k} L(\hat{f}_{-i}, D_i)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **CV(k)** is the average loss across **k** rounds. In round **i**, the model **f̂_{−i}** is trained on every fold except fold **i**, then evaluated on held-out fold **D_i** using loss **L**. Summing over all **k** rounds and dividing gives an estimate that uses every data point for both training and testing — just never at the same time. The result is a much more reliable estimate than a single train/test split, especially for small datasets.

Where:
- $k$ = number of folds
- $\hat{f}_{-i}$ = model trained on all data except fold $i$
- $D_i$ = the $i$-th fold (held-out data)
- $L$ = loss function

**Variance of the CV estimator**:

$$\text{Var}(\text{CV}_{(k)}) \approx \frac{1}{k} \sigma^2 + \frac{k-1}{k} \rho \sigma^2$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The variance of the CV estimate has two components. **σ²/k** is the lucky part — averaging **k** independent scores would reduce variance by a factor of **k**. But the training sets for each fold overlap heavily, so their losses are correlated. **ρ** is that correlation: when **k** is large, almost all training data is shared across folds, so **ρ → 1** and averaging barely helps. When **k** is small, training sets differ more (**ρ** lower) but each fold trains on less data — raising bias. The **k = 5 or 10** sweet spot balances both terms.

Where:
- $\sigma^2$ = variance of the loss for a single sample
- $\rho$ = correlation between losses on overlapping training sets

As $k$ decreases, $\rho$ increases (more overlap between training sets), reducing the variance benefit. As $k$ increases toward $n$, the first term shrinks but $\rho$ approaches 1.

## Code Implementation

### Scikit-learn

```python
import numpy as np
from sklearn.model_selection import (
    KFold, StratifiedKFold, LeaveOneOut, GroupKFold,
    TimeSeriesSplit, cross_val_score, cross_validate
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500, n_features=20, n_informative=10,
                           weights=[0.7, 0.3], random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Standard 5-fold CV
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"5-fold CV: {scores.mean():.4f} ± {scores.std():.4f}")

# Stratified 5-fold (recommended for classification)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')
print(f"Stratified 5-fold CV: {scores.mean():.4f} ± {scores.std():.4f}")

# Multiple metrics at once
results = cross_validate(model, X, y, cv=5,
                          scoring=['accuracy', 'f1', 'roc_auc'],
                          return_train_score=True)
print(f"Test Accuracy: {results['test_accuracy'].mean():.4f}")
print(f"Test F1: {results['test_f1'].mean():.4f}")
print(f"Test AUC: {results['test_roc_auc'].mean():.4f}")

# Time Series CV
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    print(f"Train: {train_idx[0]}-{train_idx[-1]}, Test: {test_idx[0]}-{test_idx[-1]}")

# Group K-Fold (e.g., samples from the same patient)
groups = np.random.randint(0, 50, size=len(X))  # 50 patients
gkf = GroupKFold(n_splits=5)
scores = cross_val_score(model, X, y, cv=gkf, groups=groups)
print(f"Group 5-fold CV: {scores.mean():.4f} ± {scores.std():.4f}")
```

### From Scratch

```python
import numpy as np

def k_fold_cv(X, y, model_class, model_params, k=5, scoring='mse', shuffle=True):
    """K-fold cross-validation from scratch."""
    n = len(X)
    indices = np.arange(n)
    if shuffle:
        np.random.shuffle(indices)
    folds = np.array_split(indices, k)

    scores = []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        model = model_class(**model_params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        if scoring == 'mse':
            score = np.mean((y_test - y_pred) ** 2)
        elif scoring == 'accuracy':
            score = np.mean(y_test == y_pred)
        scores.append(score)

    return np.array(scores)

def stratified_k_fold_cv(X, y, model_class, model_params, k=5):
    """Stratified K-fold: preserves class distribution in each fold."""
    classes = np.unique(y)
    class_indices = {c: np.where(y == c)[0] for c in classes}

    # Interleave class indices to distribute evenly
    folds = [[] for _ in range(k)]
    for c in classes:
        idx = class_indices[c]
        np.random.shuffle(idx)
        for i, sample_idx in enumerate(idx):
            folds[i % k].append(sample_idx)

    scores = []
    for i in range(k):
        test_idx = np.array(folds[i])
        train_idx = np.concatenate([np.array(folds[j]) for j in range(k) if j != i])

        model = model_class(**model_params)
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[test_idx])
        scores.append(np.mean(y_pred == y[test_idx]))

    return np.array(scores)

def nested_cv(X, y, model_class, param_grid, outer_k=5, inner_k=5, scoring='accuracy'):
    """Nested CV: outer loop for performance estimation, inner for model selection."""
    outer_folds = np.array_split(np.arange(len(X)), outer_k)
    outer_scores = []

    for i in range(outer_k):
        test_idx = outer_folds[i]
        train_idx = np.concatenate([outer_folds[j] for j in range(outer_k) if j != i])
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Inner CV for hyperparameter selection
        best_score = -np.inf
        best_params = None
        for params in param_grid:
            inner_scores = k_fold_cv(X_train, y_train, model_class, params, k=inner_k)
            if inner_scores.mean() > best_score:
                best_score = inner_scores.mean()
                best_params = params

        # Evaluate best params on outer test fold
        model = model_class(**best_params)
        model.fit(X_train, y_train)
        outer_scores.append(np.mean(model.predict(X_test) == y_test))

    return np.array(outer_scores)
```

## Interview Angle

**What interviewers ask:**
- "Why not just use a single train/test split?"
- "What's the difference between k-fold and stratified k-fold?"
- "When would you use nested cross-validation?"
- "Your CV score is 0.85 but your test score is 0.70. What went wrong?"

**What they look for:**
- Understanding that CV gives a more reliable estimate than a single split, especially for small datasets.
- Knowledge of data leakage: standard CV on time-series data leaks future information.
- Awareness that nested CV is needed when both tuning and evaluating.
- Ability to diagnose mismatches between CV and test scores (data leakage, distribution shift, overfitting the CV procedure itself).

## Common Follow-Up Questions

1. **Why 5 or 10 folds?**

   Empirically, 5-fold gives a good bias-variance tradeoff for the CV estimate. 10-fold is slightly less biased but more expensive. Beyond 10, the gains diminish.
2. **Should you shuffle before k-fold?**

   Yes, unless the data has temporal structure. Shuffling ensures folds are representative.
3. **Can CV score be worse than hold-out?**

   Yes, if the dataset is very small (CV training sets are smaller than the full training set) or if there's high variance in the data.
4. **How do you report final results?**

   Report mean ± std across folds. For publication, also report the single hold-out test score from a model trained on all CV training data.

## Common Mistakes & Misconceptions

- **"CV score = test performance."** — CV estimates generalization, but the final model is typically retrained on all data. The CV score is an estimate, not the exact test performance.
- **"Data leakage via preprocessing."** — Fitting a scaler or feature selector on the entire dataset before splitting causes leakage. Each fold's preprocessing must be fit only on the training portion.
- **"Using CV for both tuning and final evaluation."** — This is double-dipping. Use nested CV or a separate test set.
- **"LOO is always best."** — LOO has high variance because training sets overlap heavily. For most practical purposes, 10-fold is better.

## Connections

- **[Bias-Variance Tradeoff](bias-variance-tradeoff.md)**: CV detects whether you have high bias (high error everywhere) or high variance (large train-val gap).
- **[Regularization](regularization.md)**: CV is the standard method for selecting the regularization hyperparameter $\lambda$.
- **[Hyperparameter Tuning](hyperparameter-tuning.md)**: Every hyperparameter search uses CV internally to evaluate candidate configurations.

## Where to go next

- Continue your journey with [Hyperparameter Tuning](hyperparameter-tuning.md)
- Explore [Evaluation Metrics Deep Dive](evaluation-metrics/classification-metrics.md)
- Learn about [A/B Testing at Scale](../ml-system-design/model-serving/ab-testing.md)
- For a complete glossary of terms, see the [Glossary](../resources/glossary.md)

## Walkthrough

???+ example "Step 1: Dataset and setup"
    
    **m = 200** samples, binary classification. Class distribution: 140 class 0 (70%), 60 class 1 (30%).
    
    Goal: estimate generalization performance of a logistic regression classifier.
    
    Use **$k = 5$** fold cross-validation. Shuffle data to randomize order.

??? example "Step 2: Split data into 5 folds"
    
    Divide 200 samples into 5 equal folds of **40 samples each**:
    
    | Fold | Sample Indices | Class 0 Count | Class 1 Count |
    |------|---------------|---------------|---------------|
    | 1 | 0–39 | 28 (70%) | 12 (30%) |
    | 2 | 40–79 | 28 (70%) | 12 (30%) |
    | 3 | 80–119 | 28 (70%) | 12 (30%) |
    | 4 | 120–159 | 28 (70%) | 12 (30%) |
    | 5 | 160–199 | 28 (70%) | 12 (30%) |
    
    Standard k-fold preserves class proportions by chance here.
    For imbalanced data, use **stratified k-fold** to guarantee proportions.

??? example "Step 3: Iteration 1 — train on folds 2–5, validate on fold 1"
    
    Train set: samples 40–199 (160 samples). Validation set: samples 0–39 (40 samples).
    
    Train logistic regression on 160 samples. Evaluate on fold 1:
    - Accuracy: **87.5%** (35/40 correct)
    - Precision: **81.8%** (9/11 predicted class 1 correct)
    - Recall: **75.0%** (9/12 actual class 1 found)
    - F1: **0.783**

??? example "Step 4: Complete all 5 folds"
    
    | Iteration | Validation Fold | Accuracy | Precision | Recall | F1 |
    |-----------|----------------|----------|-----------|--------|-----|
    | 1 | Fold 1 | 87.5% | 81.8% | 75.0% | 0.783 |
    | 2 | Fold 2 | 85.0% | 77.8% | 58.3% | 0.667 |
    | 3 | Fold 3 | 90.0% | 84.6% | 91.7% | 0.880 |
    | 4 | Fold 4 | 82.5% | 72.7% | 66.7% | 0.696 |
    | 5 | Fold 5 | 87.5% | 80.0% | 66.7% | 0.727 |
    
    Mean accuracy: **86.5%** $\pm$ 2.7%
    Mean F1: **0.751** $\pm$ 0.072
    
    Note: fold 3 has unusually high performance, fold 4 lower — this variance is expected.

??? example "Step 5: Compare with single train/test split"
    
    Single 80/20 split (160 train, 40 test), 5 different random seeds:
    
    | Seed | Test Accuracy | vs CV Mean |
    |------|--------------|------------|
    | 42 | 90.0% | +3.5% |
    | 123 | 82.5% | -4.0% |
    | 256 | 87.5% | +1.0% |
    | 789 | 80.0% | -6.5% |
    | 1024 | 85.0% | -1.5% |
    
    Single split range: [80.0%, 90.0%] — much wider than CV estimate.
    CV gives **more stable and reliable** performance estimate.


## Walkthrough

???+ example "Step 1: Dataset and setup"
    
    **m = 200** samples, binary classification. Class distribution: 140 class 0 (70%), 60 class 1 (30%).
    
    Goal: estimate generalization performance of a logistic regression classifier.
    
    Use **$k = 5$** fold cross-validation. Shuffle data to randomize order.

??? example "Step 2: Split data into 5 folds"
    
    Divide 200 samples into 5 equal folds of **40 samples each**:
    
    | Fold | Sample Indices | Class 0 Count | Class 1 Count |
    |------|---------------|---------------|---------------|
    | 1 | 0–39 | 28 (70%) | 12 (30%) |
    | 2 | 40–79 | 28 (70%) | 12 (30%) |
    | 3 | 80–119 | 28 (70%) | 12 (30%) |
    | 4 | 120–159 | 28 (70%) | 12 (30%) |
    | 5 | 160–199 | 28 (70%) | 12 (30%) |
    
    Standard k-fold preserves class proportions by chance here.
    For imbalanced data, use **stratified k-fold** to guarantee proportions.

??? example "Step 3: Iteration 1 — train on folds 2–5, validate on fold 1"
    
    Train set: samples 40–199 (160 samples). Validation set: samples 0–39 (40 samples).
    
    Train logistic regression on 160 samples. Evaluate on fold 1:
    - Accuracy: **87.5%** (35/40 correct)
    - Precision: **81.8%** (9/11 predicted class 1 correct)
    - Recall: **75.0%** (9/12 actual class 1 found)
    - F1: **0.783**

??? example "Step 4: Complete all 5 folds"
    
    | Iteration | Validation Fold | Accuracy | Precision | Recall | F1 |
    |-----------|----------------|----------|-----------|--------|-----|
    | 1 | Fold 1 | 87.5% | 81.8% | 75.0% | 0.783 |
    | 2 | Fold 2 | 85.0% | 77.8% | 58.3% | 0.667 |
    | 3 | Fold 3 | 90.0% | 84.6% | 91.7% | 0.880 |
    | 4 | Fold 4 | 82.5% | 72.7% | 66.7% | 0.696 |
    | 5 | Fold 5 | 87.5% | 80.0% | 66.7% | 0.727 |
    
    Mean accuracy: **86.5%** $\pm$ 2.7%
    Mean F1: **0.751** $\pm$ 0.072
    
    Note: fold 3 has unusually high performance, fold 4 lower — this variance is expected.

??? example "Step 5: Compare with single train/test split"
    
    Single 80/20 split (160 train, 40 test), 5 different random seeds:
    
    | Seed | Test Accuracy | vs CV Mean |
    |------|--------------|------------|
    | 42 | 90.0% | +3.5% |
    | 123 | 82.5% | -4.0% |
    | 256 | 87.5% | +1.0% |
    | 789 | 80.0% | -6.5% |
    | 1024 | 85.0% | -1.5% |
    
    Single split range: [80.0%, 90.0%] — much wider than CV estimate.
    CV gives **more stable and reliable** performance estimate.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is k-fold cross-validation preferred over a single train/test split?", "options": ["K-fold is always faster than a single split", "K-fold uses every data point for both training and validation across different folds, giving a more reliable and lower-variance estimate of generalization performance", "K-fold eliminates the need for a test set entirely", "A single split always overestimates performance while k-fold always underestimates it"], "correct": 1, "explanation": "In k-fold CV, each observation serves as validation exactly once. The final estimate averages k evaluations, reducing the variance that comes from a single arbitrary split. This is especially valuable for small datasets where a single split would leave very few validation samples."}, {"question": "When should you use stratified k-fold instead of standard k-fold?", "options": ["Always — stratified k-fold is strictly better than standard k-fold", "For imbalanced classification problems, to ensure each fold has approximately the same class distribution as the full dataset", "For regression problems with continuous targets", "Only when the dataset has fewer than 100 samples"], "correct": 1, "explanation": "Standard k-fold can produce folds with very different class proportions by chance, especially with imbalanced data. Stratified k-fold preserves the class ratio in each fold, giving more reliable performance estimates. For regression or balanced classification, standard k-fold is fine."}, {"question": "What is nested cross-validation and when is it needed?", "options": ["Running k-fold CV twice on the same data to double-check results", "Using an outer loop to estimate generalization error and an inner loop to select hyperparameters — needed when you must both tune and evaluate to avoid optimistic bias", "Splitting data into k² folds instead of k folds", "Cross-validation applied to time-series data"], "correct": 1, "explanation": "If you use the same CV procedure for both hyperparameter tuning and performance estimation, you get an optimistically biased estimate (you&#39;re effectively fitting to the CV folds). Nested CV separates these: the inner loop selects the best hyperparameters, and the outer loop evaluates them on truly held-out data."}, {"question": "Why can&#39;t you use standard k-fold cross-validation for time-series data?", "options": ["Time-series data is always too small for k-fold", "Standard k-fold randomly shuffles data, which leaks future information into the training set — use TimeSeriesSplit which always trains on past and validates on future", "K-fold is too slow for time-series models", "Time-series data requires leave-one-out cross-validation instead"], "correct": 1, "explanation": "Standard k-fold randomly assigns samples to folds, so a model could be trained on future data to predict past data — an unrealistic scenario that inflates performance estimates. TimeSeriesSplit uses expanding or sliding windows, always training on past observations and validating on future ones."}, {"question": "What is a common source of data leakage in cross-validation?", "options": ["Using too many folds in k-fold CV", "Fitting a scaler or feature selector on the entire dataset before splitting into folds — each fold&#39;s preprocessing must be fit only on the training portion", "Using stratified k-fold for classification problems", "Reporting the mean CV score instead of the median"], "correct": 1, "explanation": "If you standardize or select features using the full dataset before CV, the test fold&#39;s statistics leak into the training process. The scaler must be fit only on each fold&#39;s training set and applied to the test set. In scikit-learn, use Pipeline to encapsulate preprocessing within CV correctly."}]'></div>

<div class="flashcard-deck" data-deck-id="cross-validation" data-cards='[
  {"front": "Why is k-fold cross-validation preferred over a single train/test split?", "back": "K-fold uses every data point for both training and validation across different folds, giving a more reliable and lower-variance estimate of generalization performance."},
  {"front": "When should you use stratified k-fold instead of standard k-fold?", "back": "For imbalanced classification problems, to ensure each fold has approximately the same class distribution as the full dataset."},
  {"front": "What is nested cross-validation and when is it needed?", "back": "An outer loop estimates generalization error while an inner loop selects hyperparameters. It is needed when both tuning and evaluating to avoid optimistic bias."},
  {"front": "Why is standard k-fold inappropriate for time-series data?", "back": "Standard k-fold would leak future information into the training set. Use TimeSeriesSplit which always trains on past data and validates on future data."},
  {"front": "Why is Leave-One-Out (LOO) not always the best choice?", "back": "LOO has high variance because training sets overlap heavily, each differing by only one sample. For practical purposes, 5-fold or 10-fold is usually better."},
  {"front": "What is data leakage in cross-validation and how do you prevent it?", "back": "Leakage occurs when preprocessing like scaling or feature selection is fit on the entire dataset before splitting. Each folds preprocessing must be fit only on the training portion."},
  {"front": "How many folds should you use for different dataset sizes?", "back": "Small datasets under 500 samples: 10-fold or LOO. Medium 500 to 10K: 5-fold or 10-fold. Large over 10K: 5-fold or even a single hold-out set."}
]'></div>

