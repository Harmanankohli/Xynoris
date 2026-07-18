---
title: Feature Selection
tags:
  - feature-engineering
  - "difficulty: intermediate"
  - "company: meta"
  - "company: google"
last_reviewed: 2026-07
---

# Feature Selection

## TL;DR

More features don't mean better performance — irrelevant ones add noise, increase overfitting, and slow training. Feature selection keeps only the most relevant inputs, reducing overfitting, speeding up training, and improving interpretability. Use it when you have high-dimensional data, multicollinear features, or need a deployable model with a small feature footprint.

## Intuition

Think of packing a suitcase for a trip. You could bring your entire closet, but that's expensive to ship, hard to organize, and most of it you won't wear. Feature selection is the act of picking the 10 items that actually matter for your destination and weather. You're trading completeness for practicality — and the model often performs *better* because it's not distracted by noise.

!!! tip "Analogy"
    A chef doesn't need 200 spices to make a great dish. Feature selection is finding the 5 spices that actually define the flavor. The rest are noise.

## How It Works

Feature selection methods fall into three families, each with a different strategy for deciding which features to keep.

### Filter Methods

Filter methods rank features by a statistical metric computed *before* any model is trained. They're fast and model-agnostic, but they ignore feature interactions.

- **Correlation coefficient:** Remove features highly correlated with each other (multicollinearity) or keep features highly correlated with the target.
- **Chi-squared test:** Measures dependence between categorical features and a categorical target.
- **Mutual information:** Captures non-linear dependencies between feature and target. A chi-squared test only detects linear relationships; mutual information detects any statistical dependency.
- **Variance threshold:** Drop features with near-zero variance (quasi-constant columns).

### Wrapper Methods

Wrapper methods use a model to evaluate subsets of features. They're more accurate than filters but computationally expensive.

- **Recursive Feature Elimination (RFE):** Train a model, rank features by importance (e.g., coefficient magnitude), remove the least important feature, and repeat.
- **Forward selection:** Start with zero features; at each step, add the feature that most improves a scoring metric.
- **Backward elimination:** Start with all features; remove the least useful one at each step.

### Embedded Methods

Embedded methods perform feature selection *during* model training. They combine the accuracy of wrappers with the speed of filters.

- **L1 regularization (Lasso):** Drives irrelevant feature coefficients to exactly zero, effectively selecting features.
- **Tree-based importance:** Random forests and gradient-boosted trees compute feature importance from how much each feature reduces impurity across all splits.

## Key Equations

1. **Pearson Correlation:**

$$r = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2 \sum_{i=1}^{n}(y_i - \bar{y})^2}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **r** measures whether feature **xᵢ** and target **yᵢ** move together in a straight line. The numerator multiplies each point's deviation from its mean — **(xᵢ − x̄)(yᵢ − ȳ)** — summing to a large positive number when high **x** pairs with high **y**, and large negative when they move opposite. The denominator normalizes by the total spread, pinning **r** between −1 and 1. **r = 1** means a perfect upward line, **r = 0** means no linear relationship (though a nonlinear one could still exist).

   - $x_i$: value of feature $x$ for sample $i$
   - $y_i$: value of target for sample $i$
   - $\bar{x}, \bar{y}$: means of $x$ and $y$
   - Range: $[-1, 1]$. Values near $\pm 1$ indicate strong linear relationships.

2. **Mutual Information (for discrete variables):**

$$I(X; Y) = \sum_{x \in X} \sum_{y \in Y} p(x, y) \log \frac{p(x, y)}{p(x) \, p(y)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **I(X; Y)** measures how much knowing **X** reduces uncertainty about **Y** (and vice versa). The ratio **p(x, y) / (p(x) · p(y))** compares the actual joint probability of seeing values **(x, y)** together against what we'd expect if **X** and **Y** were fully independent. A ratio above 1 means the pair co-occurs more than chance; the log converts this to "bits of information gained." Summing over all **(x, y)** pairs gives total information shared. **I(X;Y) = 0** means knowing **X** tells you absolutely nothing about **Y**; higher means stronger (possibly nonlinear) dependency.

   - $p(x, y)$: joint probability of $X=x$ and $Y=y$
   - $p(x), p(y)$: marginal probabilities
   - $I(X;Y) = 0$ iff $X$ and $Y$ are independent. Higher values mean stronger dependency.

3. **Lasso Penalty (L1):**

$$L_{\text{lasso}} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{p} |\beta_j|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Lasso adds **λ Σ|βⱼ|** — the sum of absolute coefficient magnitudes — to the usual squared error loss. Training minimizes both terms simultaneously, so each coefficient **βⱼ** competes: it can only survive if it reduces the prediction error enough to justify its own size penalty. The L1 geometry creates corners at zero, which means some **βⱼ** are pushed to exactly 0 (feature dropped), unlike L2 which only shrinks them toward zero. **λ** controls how harsh the cutoff is — larger **λ** eliminates more features.

   - $\lambda$: regularization strength
   - $\beta_j$: coefficient for feature $j$
   - The L1 penalty shrinks some $\beta_j$ to exactly zero, performing feature selection.

4. **Gini Importance (for a single split):**

$$\Delta G = G_{\text{parent}} - \frac{n_{\text{left}}}{n} G_{\text{left}} - \frac{n_{\text{right}}}{n} G_{\text{right}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **ΔG** is how much a single tree split "purifies" the data. **G_parent** is the impurity before the split — how mixed the classes are. After splitting, the left child has impurity **G_left** and the right has **G_right**, weighted by their fractions **n_left/n** and **n_right/n**. Subtracting the weighted children from the parent gives the reduction in impurity from this split. Across all trees in a forest, feature importances are the total **ΔG** each feature contributes — features that make consistently pure splits rank highest.

   - $G$: Gini impurity at a node
   - $n_{\text{left}}, n_{\text{right}}, n$: sample counts in child nodes and parent

## Code Implementation

### Using Scikit-Learn

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import (
    SelectKBest, mutual_info_classif, RFE, VarianceThreshold
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV

# --- Generate sample data ---
X, y = make_classification(
    n_samples=1000, n_features=20, n_informative=5,
    n_redundant=5, random_state=42
)

# --- Filter: Mutual Information ---
selector = SelectKBest(mutual_info_classif, k=10)
X_filtered = selector.fit_transform(X, y)
selected_mask = selector.get_support()
print("Filter selected features:", np.where(selected_mask)[0])

# --- Filter: Variance Threshold ---
vt = VarianceThreshold(threshold=0.1)
X_vt = vt.fit_transform(X)

# --- Wrapper: Recursive Feature Elimination ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rfe = RFE(estimator=rf, n_features_to_select=5, step=1)
rfe.fit(X, y)
print("RFE selected features:", np.where(rfe.support_)[0])

# --- Embedded: Lasso (L1) ---
from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X)
lasso = LassoCV(cv=5, random_state=42)
lasso.fit(X_scaled, y)
print("Lasso nonzero features:", np.where(np.abs(lasso.coef_) > 1e-5)[0])

# --- Embedded: Tree-based Importance ---
rf.fit(X, y)
importances = rf.feature_importances_
top_k = np.argsort(importances)[-5:]
print("Top 5 tree-importance features:", top_k)
```

### From Scratch

```python
import numpy as np
from collections import Counter


def mutual_information_discrete(x, y):
    """Compute mutual information between two discrete arrays."""
    n = len(x)
    px = Counter(x)
    py = Counter(y)
    pxy = Counter(zip(x, y))

    mi = 0.0
    for (xi, yi), count in pxy.items():
        joint = count / n
        marginal_x = px[xi] / n
        marginal_y = py[yi] / n
        mi += joint * np.log2(joint / (marginal_x * marginal_y))
    return mi


def variance_threshold(X, threshold=0.0):
    """Remove features with variance below the threshold."""
    variances = np.var(X, axis=0)
    mask = variances > threshold
    return X[:, mask], mask


def correlation_filter(X, y, threshold=0.9):
    """Remove one of each pair of features with correlation > threshold."""
    corr_matrix = np.corrcoef(X.T)
    n_features = X.shape[1]
    to_drop = set()
    for i in range(n_features):
        for j in range(i + 1, n_features):
            if abs(corr_matrix[i, j]) > threshold:
                # Drop the feature less correlated with the target
                if abs(np.corrcoef(X[:, i], y)[0, 1]) < abs(
                    np.corrcoef(X[:, j], y)[0, 1]
                ):
                    to_drop.add(i)
                else:
                    to_drop.add(j)
    mask = [i not in to_drop for i in range(n_features)]
    return X[:, mask], mask


def rfe_scratch(X, y, model, n_features):
    """Recursive Feature Elimination using a scikit-learn-compatible model."""
    features = list(range(X.shape[1]))
    while len(features) > n_features:
        model.fit(X[:, features], y)
        importances = np.abs(getattr(model, 'feature_importances_',
                                      model.coef_))
        worst = np.argmin(importances)
        features.pop(worst)
    return features
```

## Interview Angle

Feature selection questions test whether you can build practical, production-ready models — not just accuracy-maximizing ones.

!!! info "What Interviewers Want to Hear"
    - When to use filter vs. wrapper vs. embedded methods (speed vs. accuracy tradeoff)
    - Why removing correlated features matters for linear models (multicollinearity)
    - How L1 regularization performs implicit feature selection
    - The difference between feature selection and dimensionality reduction (selection keeps original features, reduction creates new ones)
    - Why you must do feature selection *inside* cross-validation, not before it (data leakage)

**Common question phrasings:**

- "You have 500 features and 1000 samples. How do you decide which features to keep?"
- "Your model has 95% training accuracy but 60% test accuracy. What feature engineering would you do?"
- "Compare filter and wrapper methods for feature selection."
- "Why can't you just run feature selection on the full dataset before splitting into train/test?"

## Common Follow-Up Questions

- **Q: Why must feature selection happen inside cross-validation?**
  A: If you select features on the full dataset (including test folds), you leak information about which features are predictive. The test fold metrics become optimistically biased. Always fit the selector on the training fold only, then transform the test fold.

- **Q: How does feature selection differ from dimensionality reduction (e.g., PCA)?**
  A: Feature selection keeps a *subset* of original features — the result is interpretable. PCA creates *new* linear combinations of all features — it reduces dimensionality but destroys interpretability.

- **Q: What if two features are individually weak but together are strong?**
  A: Filter methods (which evaluate features one at a time) will miss this. Wrapper or embedded methods can capture feature interactions because they evaluate subsets holistically.

- **Q: How do you handle feature selection for high-cardinality categorical variables?**
  A: Group rare categories, use target encoding before applying selection, or rely on tree-based importance which handles categories natively after encoding.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Running feature selection on the full dataset before train/test split. This causes data leakage — the selector "sees" the test data.
    - **Mistake:** Using only correlation for non-linear relationships. Pearson correlation is zero for $y = x^2$ even though the relationship is perfect. Use mutual information instead.
    - **Mistake:** Assuming more features always means better performance. Irrelevant features add noise, increase overfitting, and slow training.
    - **Mistake:** Treating feature importance from a single tree run as ground truth. Tree importances are unstable — use permutation importance or average across multiple runs.
    - **Mistake:** Confusing feature selection with feature extraction. Selection picks existing features; extraction (PCA, autoencoders) creates new ones.

## Connections

- **Prerequisite:** [Bias-Variance Tradeoff](../bias-variance-tradeoff.md) — feature selection directly reduces model variance
- **Prerequisite:** [Regularization](../regularization.md) — L1 regularization is an embedded feature selection method
- **Related:** [Feature Transformation](feature-transformation.md) — often applied together with selection
- **Related:** [Handling Missing Data](handling-missing-data.md) — missing data patterns can inform feature selection
- **Related:** [Encoding Categorical](encoding-categorical.md) — categorical encoding must happen before most selection methods
- **Next:** [Dimensionality Reduction](../unsupervised-learning/dimensionality-reduction.md) — the alternative approach to high-dimensional data

## Where to go next

- Continue your journey with [Feature Transformation](feature-transformation.md)
- Explore [Dimensionality Reduction](../unsupervised-learning/dimensionality-reduction.md)
- See [Regularization & Feature Selection](../regularization.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between feature selection and dimensionality reduction (e.g., PCA)?", "options": ["Feature selection creates new features; dimensionality reduction keeps originals", "Feature selection keeps a subset of original features; dimensionality reduction creates new linear combinations", "Feature selection is only for linear models; dimensionality reduction works with all models", "There is no meaningful difference — both reduce the number of input features"], "correct": 1, "explanation": "Feature selection picks a subset of the original features, preserving interpretability. PCA and similar techniques create new features that are linear combinations of all originals, reducing dimensionality but destroying the direct interpretation of which original features matter."}, {"question": "Why must feature selection be performed inside cross-validation rather than before splitting?", "options": ["To reduce computation time by working with fewer features", "To prevent data leakage where the selector sees test fold information when choosing features", "To ensure the same features are selected in every fold", "To comply with scikit-learn&#39;s pipeline API requirements"], "correct": 1, "explanation": "If you select features on the full dataset including test folds, the selector leaks information about which features are predictive of the target in the test set. This makes test fold metrics optimistically biased. Always fit the selector on the training fold only, then transform the test fold."}, {"question": "Which feature selection method can capture features that are individually weak but powerful when combined?", "options": ["Correlation filter, because it measures pairwise relationships", "Variance threshold, because it checks each feature independently", "Recursive Feature Elimination (RFE), because it evaluates feature subsets holistically using a model", "Mutual information, because it detects any statistical dependency"], "correct": 2, "explanation": "Filter methods like correlation and mutual information evaluate features one at a time, missing interactions. RFE is a wrapper method that trains a model on feature subsets, so it can discover combinations where individually weak features become strong predictors when used together."}, {"question": "How does L1 regularization (Lasso) perform feature selection?", "options": ["It removes features that have low variance before training", "It drives irrelevant feature coefficients to exactly zero, effectively excluding them", "It ranks features by correlation with the target and keeps the top-k", "It uses decision tree splits to determine which features are important"], "correct": 1, "explanation": "The L1 penalty in Lasso adds the sum of absolute coefficient values to the loss. This penalty geometry forces some coefficients to become exactly zero during optimization, which is equivalent to removing those features from the model — an elegant form of embedded feature selection."}, {"question": "Why is Pearson correlation insufficient as a sole feature selection criterion?", "options": ["It is too slow to compute for high-dimensional data", "It only detects linear relationships — it returns zero for perfect non-linear dependencies like y = x-squared", "It requires the target to be categorical, not continuous", "It can only be used with tree-based models"], "correct": 1, "explanation": "Pearson correlation measures linear association and returns 0 for relationships that are perfectly non-linear (e.g., y = x^2). Mutual information captures any statistical dependency, linear or not, making it a better general-purpose filter for feature selection."}]'></div>

<div class="flashcard-deck" data-deck-id="feature-selection" data-cards='[{"front": "What is the key difference between feature selection and dimensionality reduction?", "back": "Feature selection keeps a subset of original features, preserving interpretability. Dimensionality reduction like PCA creates new linear combinations, reducing dimensionality but destroying interpretability."}, {"front": "Why must feature selection be performed inside cross-validation?", "back": "Performing feature selection on the full dataset before splitting causes data leakage where the selector sees test fold information. This makes test metrics optimistically biased."}, {"front": "How do filter, wrapper, and embedded methods differ?", "back": "Filter methods rank features by statistics before training, fast but ignore interactions. Wrapper methods use a model to evaluate subsets, accurate but expensive. Embedded methods perform selection during training."}, {"front": "How does Lasso perform feature selection?", "back": "Lasso adds an L1 penalty to the loss, which drives some feature coefficients to exactly zero. This effectively removes irrelevant features during training."}, {"front": "What is the correlated features problem in filter methods?", "back": "When two features are individually weak but together strong, filter methods evaluating one feature at a time will miss this interaction. Wrapper or embedded methods can capture combined effects."}, {"front": "What mistake do people make with tree-based feature importance?", "back": "Treating feature importance from a single tree run as ground truth. Tree importances are unstable and should be validated with permutation importance or averaged across multiple runs."}]'></div>


