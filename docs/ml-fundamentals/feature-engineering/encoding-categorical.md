---
title: Encoding Categorical Variables
tags:
  - feature-engineering
  - "difficulty: intermediate"
  - "company: meta"
  - "company: google"
last_reviewed: 2026-07
---

# Encoding Categorical Variables

## TL;DR

Machine learning models work with numbers, not strings. Encoding converts categorical variables (colors, cities, product types) into numerical representations. The encoding choice — one-hot, label, target, or embedding — depends on the cardinality of the category, whether it's ordinal, and the model type. A wrong choice can introduce false ordinal relationships or explode your feature space.

## Intuition

Think of how *you* would represent "red, blue, green" for a spreadsheet formula. You can't multiply "red" by 3. You need to assign numbers. But how? Label encoding assigns 0, 1, 2 — which implies red < blue < green. One-hot encoding creates three separate columns, each 0 or 1 — no ordering, but more columns. Neither is universally better; the right choice depends on what the model expects.

!!! tip "Analogy"
    One-hot encoding is like giving each category its own checkbox (checked or not). Label encoding is like assigning each category a ranking number. Target encoding is like replacing each category with its average outcome — like giving a school its average test score instead of its name.

## How It Works

### Label Encoding

Assigns an integer to each category: $\{\text{red}, \text{blue}, \text{green}\} \to \{0, 1, 2\}$.

- **When to use:** Ordinal variables (low/medium/high, education level), tree-based models (trees only care about threshold splits, not magnitude).
- **When to avoid:** Linear models, neural networks — the integer ordering creates a false relationship ($\text{green} > \text{blue}$ is meaningless).

### One-Hot Encoding (OHE)

Creates a binary column per category. A sample with color "blue" becomes $[0, 1, 0]$.

- **When to use:** Low-cardinality features (fewer than ~10-20 categories), linear models, neural networks.
- **When to avoid:** High-cardinality features (thousands of zip codes) — creates a massive sparse matrix, increases dimensionality, and leads to overfitting.
- **Drop one column** to avoid the dummy variable trap (perfect multicollinearity in linear models). If $k-1$ columns are 0, the $k$-th must be 1, so the $k$-th column is redundant.

### Target Encoding (Mean Encoding)

Replaces each category with the mean of the target variable for that category:

$$\hat{x}_i = \frac{\sum_{j \in \mathcal{C}} y_j + \alpha \cdot \bar{y}}{|\mathcal{C}| + \alpha}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The numerator sums all the target values **yⱼ** for rows **j** that share category **C**, then adds **α · ȳ** — **α** copies of the global mean. The denominator is the total count **|C| + α**. When **|C|** is large, the extra **α** copies barely move the average — the result stays close to the category's true mean. When **|C|** is tiny (one or two rows), those **α** copies dominate and pull **x̂ᵢ** toward the global mean **ȳ**, preventing an extreme estimate from a handful of lucky samples.

- **When to use:** High-cardinality categorical features (zip codes, user IDs, product SKUs). Produces a single numeric column regardless of cardinality.
- **Risk:** Overfitting. A category with only 2 samples gets a very noisy mean. Smoothing (the $\alpha$ parameter) mitigates this.
- **Critical:** Compute target encoding *inside* cross-validation using only the training fold's target statistics. Computing on the full dataset is severe data leakage.

### Frequency Encoding

Replaces each category with its count or frequency:

$$\hat{x}_i = \frac{\text{count}(c_i)}{n}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **count(cᵢ)** is how many rows share the same category value as row **i**, and **n** is the total number of rows. **x̂ᵢ = count(cᵢ)/n** is that category's relative frequency — a zip code appearing in 20% of rows becomes 0.20, one in 0.1% of rows becomes 0.001. The model now has a single continuous feature that captures how common or rare each category is, with no target leakage risk.

- Simple, no target leakage. Useful when frequency correlates with the target (e.g., popular items behave differently than rare items).

### Binary Encoding

Converts categories to integers, then encodes the integer in binary digits. Each binary digit becomes a separate column.

- A feature with 100 categories needs only 7 binary columns ($\lceil \log_2(100) \rceil$) instead of 99 one-hot columns. A compromise between OHE and label encoding.

### Embedding Encoding

Learns a dense vector representation for each category via a neural network. The embedding dimension $d$ is a hyperparameter (typically 10-50 for large vocabularies).

- **When to use:** Very high cardinality (millions of categories), deep learning models, when categories have latent structure (words, users, products).
- The model learns during training that similar categories should have similar embeddings.

### Ordinal Encoding

Like label encoding but with explicit ordering specified by the user:

$$\{\text{low}, \text{medium}, \text{high}\} \to \{0, 1, 2\}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Ordinal encoding maps categories to integers in the order you specify: {low → 0, medium → 1, high → 2}. Unlike label encoding (which assigns numbers arbitrarily), the numeric values here reflect a real ranking. The model can now learn that medium > low and high > medium. The spacing between integers (0, 1, 2) is uniform, which implicitly assumes the difference between low and medium equals the difference between medium and high — adjust to custom values if that's not true.

- Use when there's a natural order. The spacing can be uniform or custom.

### Decision Guide

| Cardinality | Ordinal? | Model | Recommended Encoding |
|---|---|---|---|
| Low (<10) | No | Any | One-Hot |
| Low (<10) | Yes | Any | Ordinal |
| Medium (10-100) | No | Tree-based | Label or Frequency |
| Medium (10-100) | No | Linear/NN | Target or Binary |
| High (>100) | No | Any | Target or Embedding |
| Very High (>1000) | No | Deep learning | Embedding |

## Key Equations

1. **One-Hot Encoding:**

$$\mathbf{e}(c_i) = [0, 0, \ldots, 1, \ldots, 0] \in \{0,1\}^k$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **e(cᵢ)** is a length-**k** binary vector (one slot per unique category), with a 1 at the position that corresponds to category **cᵢ** and 0 everywhere else. If there are 5 colors and this row is "blue" (index 2), the vector is [0, 0, 1, 0, 0]. Each category gets its own separate dimension, so the model never assumes "blue = 2 × red."

   - $c_i$: category value for sample $i$
   - $k$: number of unique categories
   - The 1 is at position corresponding to $c_i$

2. **Target Encoding with Smoothing:**

$$\hat{x}_c = \frac{n_c \cdot \bar{y}_c + \alpha \cdot \bar{y}_{\text{global}}}{n_c + \alpha}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **x̂_c** is a weighted blend between the category-specific mean **ȳ_c** (computed from **n_c** samples in category **c**) and the global mean **ȳ_global**. When **n_c** is large (reliable estimate), the result leans toward **ȳ_c**. When **n_c** is tiny (noisy estimate), **α** pulls it back toward **ȳ_global**. This prevents rare categories from getting wild target estimates based on one or two lucky examples.

   - $n_c$: number of samples in category $c$
   - $\bar{y}_c$: mean target for category $c$
   - $\bar{y}_{\text{global}}$: global mean of the target
   - $\alpha$: smoothing parameter (higher = more shrinkage toward global mean)

3. **Frequency Encoding:**

$$\hat{x}_c = \frac{n_c}{N}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **x̂_c** is simply how often category **c** appears in the dataset: its count **n_c** divided by total rows **N**. A zip code that appears in 20% of rows becomes 0.20; one that appears in 0.1% of rows becomes 0.001. The model sees popularity as a continuous feature — useful when frequent categories behave differently from rare ones, and with no risk of target leakage.

   - $n_c$: count of category $c$
   - $N$: total number of samples

4. **Embedding Lookup:**

$$\mathbf{e}_c = \mathbf{W}[c, :]$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **W** is a learnable matrix of shape **k × d** — one row per category, each row a dense vector of **d** numbers. **e_c = W[c, :]** just looks up row **c**, returning a **d**-dimensional vector for that category. During training, the model adjusts **W** so that similar categories end up with similar row vectors — "comedy" and "humor" become close neighbors in **d**-dimensional space, automatically capturing semantic relationships.

   - $\mathbf{W} \in \mathbb{R}^{k \times d}$: learned embedding matrix
   - $c$: integer index of the category
   - $d$: embedding dimension (hyperparameter)

## Code Implementation

### Using Scikit-Learn

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    OrdinalEncoder, OneHotEncoder, LabelEncoder
)

# --- Sample data ---
df = pd.DataFrame({
    'color': ['red', 'blue', 'green', 'blue', 'red', 'green', 'red'],
    'size': ['S', 'M', 'L', 'M', 'S', 'XL', 'M'],
    'price': [10.0, 20.0, 15.0, 22.0, 11.0, 30.0, 12.0],
    'sold': [0, 1, 1, 1, 0, 1, 0],
})

# --- One-Hot Encoding ---
ohe = OneHotEncoder(sparse_output=False, drop='first')  # drop first to avoid dummy trap
color_ohe = ohe.fit_transform(df[['color']])
print("One-Hot features:", ohe.get_feature_names_out())
print(color_ohe)

# --- Ordinal Encoding ---
ordinal = OrdinalEncoder(categories=[['S', 'M', 'L', 'XL']])
df['size_encoded'] = ordinal.fit_transform(df[['size']])
print("Ordinal encoded:", df['size_encoded'].values)

# --- Target Encoding (manual with smoothing) ---
alpha = 10  # smoothing parameter
global_mean = df['sold'].mean()
target_map = df.groupby('color')['sold'].agg(['sum', 'count'])
target_map['encoded'] = (
    (target_map['sum'] + alpha * global_mean) /
    (target_map['count'] + alpha)
)
df['color_target'] = df['color'].map(target_map['encoded'])
print("Target encoded:", df['color_target'].values)

# --- Frequency Encoding ---
freq = df['color'].value_counts(normalize=True)
df['color_freq'] = df['color'].map(freq)
print("Frequency encoded:", df['color_freq'].values)
```

### From Scratch

```python
import numpy as np
from collections import Counter


class OneHotEncoderScratch:
    def fit(self, X):
        """X is a 1D array of categorical values."""
        self.categories_ = sorted(set(X))
        self.cat_to_idx_ = {c: i for i, c in enumerate(self.categories_)}
        return self

    def transform(self, X):
        n = len(X)
        k = len(self.categories_)
        result = np.zeros((n, k), dtype=int)
        for i, val in enumerate(X):
            if val in self.cat_to_idx_:
                result[i, self.cat_to_idx_[val]] = 1
        return result

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LabelEncoderScratch:
    def fit(self, X):
        self.categories_ = sorted(set(X))
        self.cat_to_idx_ = {c: i for i, c in enumerate(self.categories_)}
        return self

    def transform(self, X):
        return np.array([self.cat_to_idx_[v] for v in X])

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class TargetEncoderScratch:
    def __init__(self, alpha=10.0):
        self.alpha = alpha  # smoothing parameter

    def fit(self, X, y):
        self.global_mean_ = np.mean(y)
        self.encoding_map_ = {}
        for cat in set(X):
            mask = X == cat
            n_c = mask.sum()
            y_c = y[mask].mean()
            # Smoothed target mean
            self.encoding_map_[cat] = (
                (n_c * y_c + self.alpha * self.global_mean_) /
                (n_c + self.alpha)
            )
        return self

    def transform(self, X):
        return np.array([
            self.encoding_map_.get(v, self.global_mean_) for v in X
        ])

    def fit_transform(self, X, y):
        # Use out-of-fold encoding to avoid leakage
        # For simplicity, this demo uses in-fold; production code should use OOF
        return self.fit(X, y).transform(X)


def frequency_encode(X):
    """Replace each category with its relative frequency."""
    counts = Counter(X)
    total = len(X)
    return np.array([counts[v] / total for v in X])


def ordinal_encode(X, ordering):
    """Encode with explicit ordering. ordering is a list from low to high."""
    rank = {v: i for i, v in enumerate(ordering)}
    return np.array([rank[v] for v in X])


def binary_encode(X):
    """Encode categories as binary digits."""
    cats = sorted(set(X))
    cat_to_int = {c: i for i, c in enumerate(cats)}
    n_bits = int(np.ceil(np.log2(max(len(cats), 2))))
    result = np.zeros((len(X), n_bits), dtype=int)
    for i, val in enumerate(X):
        num = cat_to_int[val]
        for bit in range(n_bits):
            result[i, bit] = (num >> bit) & 1
    return result
```

## Interview Angle

Encoding questions test whether you understand the tradeoffs of representing categorical data, and whether you can avoid the traps that corrupt model training.

!!! info "What Interviewers Want to Hear"
    - Why one-hot encoding a feature with 10,000 categories is a bad idea (curse of dimensionality)
    - The dummy variable trap in linear models (perfect multicollinearity)
    - Why target encoding must be done inside cross-validation (data leakage)
    - How tree-based models handle categoricals differently from linear models
    - The smoothing concept in target encoding and why it matters for rare categories

**Common question phrasings:**

- "You have a feature with 5,000 unique categories. How do you encode it?"
- "What's the dummy variable trap and how do you avoid it?"
- "When would you use target encoding over one-hot encoding?"
- "How does LightGBM handle categorical features natively?"

## Common Follow-Up Questions

- **Q: Why drop one column in one-hot encoding?**
  A: If you have $k$ one-hot columns, they sum to 1 for every row. This is perfect multicollinearity, which makes the design matrix non-invertible for linear regression. Dropping one column removes the redundancy. Tree-based models don't care — they don't invert matrices.

- **Q: How do you prevent target encoding from leaking?**
  A: Compute target statistics using *out-of-fold* (OOF) predictions: for each training fold, compute category means from the other folds only. Alternatively, use Bayesian target encoding with heavy smoothing. Never compute target encoding on the full dataset before splitting.

- **Q: What about unseen categories at test time?**
  A: For one-hot encoding, the new category creates an all-zeros row (or you map to an "unknown" column). For target encoding, fall back to the global mean. For embeddings, use a default zero vector or an "unknown" embedding. Always handle this case explicitly.

- **Q: Can you use label encoding with linear models?**
  A: Only if the categories have a meaningful ordinal relationship. Assigning arbitrary integers to nominal categories (like colors) tells the model that green > blue > red, which is meaningless and will hurt performance.

- **Q: How does LightGBM handle categorical features?**
  A: LightGBM uses a method called Gradient-based One-Side Sampling (GOSS) to find optimal splits on categorical features by grouping categories based on gradient statistics. It treats categories as a set rather than imposing an ordering — you pass categorical columns as a parameter rather than encoding them yourself.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Applying one-hot encoding to high-cardinality features. A feature with 10,000 categories creates 9,999 new columns — a sparse, overfit-prone matrix. Use target encoding or embeddings instead.
    - **Mistake:** Encoding before train/test split (especially target encoding). This leaks target information into training. Always fit encoders on the training set only.
    - **Mistake:** Using label encoding for nominal categories in linear models. Label encoding imposes an artificial ordering that linear models will exploit.
    - **Mistake:** Forgetting to handle unseen categories. At inference time, a new category not seen during training will cause errors if not handled.
    - **Mistake:** Not dropping one dummy column in linear regression. This causes the dummy variable trap — perfect multicollinearity that makes coefficients unstable.
    - **Mistake:** Applying the same encoding to all categorical features. A binary feature (yes/no) needs different treatment than a 5,000-category zip code.

## Connections

- **Prerequisite:** [Linear Regression](../supervised-learning/linear-regression.md) — linear models require numeric inputs and are sensitive to encoding choices
- **Prerequisite:** [Decision Trees](../supervised-learning/decision-trees-random-forests.md) — trees handle encoded categoricals differently
- **Related:** [Handling Missing Data](handling-missing-data.md) — missing categorical values may be a separate category
- **Related:** [Feature Transformation](feature-transformation.md) — numerical encodings may need scaling after encoding
- **Related:** [Feature Selection](feature-selection.md) — encoded features affect feature importance rankings
- **Next:** [Embedding Models](../../genai/rag/embedding-models.md) — embeddings generalize beyond tabular data to text and images

## Where to go next

- Continue your journey with [Feature Transformation](feature-transformation.md)
- Explore [Handling Missing Data](handling-missing-data.md)
- See [Feature Selection](feature-selection.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is target encoding computed inside cross-validation rather than on the full dataset?", "options": ["To speed up computation by using smaller folds", "To prevent data leakage where test fold target values leak into training features", "To ensure the encoding works with unseen categories at test time", "To make the encoded values more normally distributed"], "correct": 1, "explanation": "Computing target encoding on the full dataset allows the target values from the test fold to influence the encoded features used for training, which is severe data leakage. Using out-of-fold encoding ensures each training sample&#39;s encoded value is computed without seeing its own target."}, {"question": "What is the dummy variable trap in one-hot encoding, and how do you avoid it?", "options": ["It occurs when you forget to handle unseen categories — add an unknown column", "It causes perfect multicollinearity in linear models — drop one dummy column", "It creates too many sparse features — use binary encoding instead", "It assigns incorrect integer ordering to categories — use ordinal encoding"], "correct": 1, "explanation": "With k one-hot columns, they sum to 1 for every row (exactly one is active), creating perfect multicollinearity. This makes the design matrix non-invertible for linear regression. Dropping one column removes the redundancy since its value is implied by the others."}, {"question": "A categorical feature has 5,000 unique values. Which encoding is most appropriate for a linear model?", "options": ["One-hot encoding with all 5,000 columns", "Label encoding with integers 0 to 4,999", "Target encoding with smoothing inside cross-validation", "Frequency encoding by replacing each category with its count"], "correct": 2, "explanation": "One-hot encoding 5,000 categories creates a massive sparse matrix prone to overfitting. Label encoding imposes a false ordering that linear models exploit. Target encoding with smoothing produces a single numeric column, handles rare categories via shrinkage toward the global mean, and avoids dimensionality explosion."}, {"question": "Why does label encoding work with tree-based models but not with linear models for nominal categories?", "options": ["Tree-based models ignore categorical features entirely", "Trees only use threshold splits on the encoded values, so arbitrary integer ordering doesn&#39;t matter", "Linear models automatically convert label-encoded features back to one-hot", "Label encoding produces values in [0,1] which trees require"], "correct": 1, "explanation": "Tree-based models split on threshold conditions (e.g., feature <= 1.5), so the relative magnitude between encoded values doesn&#39;t matter — only the partitioning matters. Linear models treat the encoded integers as continuous values and assume green(2) > blue(1) > red(0), which is meaningless for nominal categories."}, {"question": "What does the smoothing parameter alpha control in target encoding?", "options": ["The number of categories to encode before switching to embeddings", "How much rare category means are shrunk toward the global mean", "The learning rate of the embedding neural network", "The threshold for dropping low-frequency categories"], "correct": 1, "explanation": "The smoothing parameter alpha controls the balance between a category&#39;s observed mean and the global mean. Higher alpha means more shrinkage toward the global mean, which is especially important for rare categories with few samples — their observed mean is noisy and unreliable."}]'></div>

<div class="flashcard-deck" data-deck-id="encoding-categorical" data-cards='[{"front": "Why is target encoding computed inside cross-validation?", "back": "Computing target encoding on the full dataset allows test fold target values to influence training features, which is severe data leakage. Out-of-fold encoding prevents this."}, {"front": "What is the dummy variable trap and how do you avoid it?", "back": "With k one-hot columns, they sum to one for every row, creating perfect multicollinearity. Dropping one column removes the redundancy since its value is implied by the others."}, {"front": "A categorical feature has 5000 unique values. Which encoding is most appropriate for a linear model?", "back": "Target encoding with smoothing inside cross-validation is most appropriate. One-hot encoding creates a massive sparse matrix and label encoding imposes false ordering on linear models."}, {"front": "When is label encoding appropriate to use?", "back": "Label encoding is appropriate for ordinal variables with a natural order such as low, medium, high. It should be avoided for nominal categories in linear models."}, {"front": "How does frequency encoding work and what is its advantage?", "back": "Frequency encoding replaces each category with its relative frequency in the dataset. It produces a single continuous feature with no target leakage risk."}, {"front": "How can you handle unseen categories at test time?", "back": "For one-hot encoding, map to an all-zeros row or an unknown column. For target encoding, fall back to the global mean. For embeddings, use a default zero vector."}]'></div>


