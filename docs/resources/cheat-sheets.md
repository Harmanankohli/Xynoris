# Cheat Sheets

One-page summaries you can review in 10-15 minutes each. Print them, bookmark them, or copy them into your notes — these are meant for rapid recall, not deep study.

---

## ML Algorithms: When to Use What

### Supervised Learning

| Algorithm | Use When | Avoid When | Key Hyperparameters |
|-----------|----------|------------|-------------------|
| **Linear Regression** | Continuous target, linear relationships, interpretability matters | Non-linear patterns, outliers present | Regularization (L1/L2), learning rate |
| **Logistic Regression** | Binary/multi-class classification, baseline model, probability outputs needed | Complex non-linear decision boundaries | Regularization strength C, solver |
| **Decision Trees** | Interpretability critical, mixed feature types, non-linear relationships | High-dimensional data, overfitting risk | max_depth, min_samples_split, min_samples_leaf |
| **Random Forest** | General-purpose, reduces overfitting vs single tree, feature importance needed | Real-time inference (slow), very high dimensions | n_estimators, max_depth, max_features |
| **Gradient Boosting (XGBoost/LightGBM)** | Tabular data competitions, highest accuracy needed, structured data | Very large datasets (training time), interpretability critical | learning_rate, n_estimators, max_depth, subsample |
| **SVM** | High-dimensional data, clear margin of separation, text classification | Very large datasets (O(n^2) to O(n^3)), probability calibration needed | C, kernel, gamma |
| **KNN** | Small datasets, simple baselines, recommendation systems | High dimensions (curse of dimensionality), large datasets (slow inference) | k, distance metric, weights |
| **Naive Bayes** | Text classification, fast training, small datasets | Feature independence assumption violated badly | Smoothing parameter alpha |

### Unsupervised Learning

| Algorithm | Use When | Key Notes |
|-----------|----------|-----------|
| **K-Means** | Known number of clusters, spherical clusters, scalability needed | Sensitive to initialization; use K-Means++ |
| **DBSCAN** | Unknown cluster count, arbitrary shapes, noise present | Sensitive to eps and min_samples; doesn't work well with varying densities |
| **PCA** | Dimensionality reduction, visualization, decorrelation | Linear only; use t-SNE/UMAP for visualization |
| **t-SNE / UMAP** | Visualization of high-dimensional data | Non-deterministic; don't use for downstream tasks |
| **Autoencoders** | Non-linear dimensionality reduction, anomaly detection, generative models | Reconstruction loss may not capture semantic similarity |

### Deep Learning Architectures

| Architecture | Primary Use | Key Variant |
|-------------|------------|-------------|
| **MLP** | Tabular data, simple function approximation | — |
| **CNN** | Image data, spatial features | ResNet, EfficientNet, ConvNeXt |
| **RNN/LSTM/GRU** | Sequential data, time series | Largely replaced by Transformers |
| **Transformer** | NLP, vision, multi-modal, everything | BERT (encoder), GPT (decoder), T5 (encoder-decoder) |
| **GAN** | Image generation, data augmentation | StyleGAN, conditional GAN |
| **Diffusion Models** | High-quality generation | DDPM, Stable Diffusion, DALL-E |

---

## Evaluation Metrics Cheat Sheet

### Classification

- **Accuracy** — Use only when classes are balanced. Misleading with imbalanced data (99% negative → 99% accuracy by predicting all negative).
- **Precision** — Of all predicted positives, how many are actually positive? High precision = few false alarms. Use when false positives are costly (spam filter).
- **Recall (Sensitivity)** — Of all actual positives, how many did we catch? High recall = few misses. Use when false negatives are costly (cancer detection).
- **F1 Score** — Harmonic mean of precision and recall. Use when you need a balance and classes are imbalanced.
- **AUC-ROC** — Area under ROC curve. Good for comparing models across all thresholds. Misleading with severe class imbalance.
- **AUC-PR** — Area under Precision-Recall curve. Better than AUC-ROC for imbalanced datasets.
- **Log Loss** — Penalizes confident wrong predictions. Use when probability calibration matters.

**Quick decision:** Balanced classes → Accuracy or AUC-ROC. Imbalanced → F1 or AUC-PR. Probabilities matter → Log Loss.

### Regression

- **MSE / RMSE** — Penalizes large errors heavily. RMSE in same units as target. Use when large errors are disproportionately bad.
- **MAE** — Robust to outliers. Use when all errors are equally important.
- **R²** — Proportion of variance explained. Useful for interpretability but can be misleading with non-linear models.
- **MAPE** — Percentage error. Good for comparing across scales. Undefined when actual = 0.

### Ranking / Recommendation

- **NDCG** — Normalized discounted cumulative gain. Standard for ranking quality.
- **MAP** — Mean average precision. Good for information retrieval.
- **MRR** — Mean reciprocal rank. When you care about the first relevant result.

---

## System Design Framework for ML

Use this 6-step framework for any ML system design question:

### Step 1: Clarify Requirements (2-3 min)
- What is the business objective? (Not the ML objective — the business one.)
- What are the inputs and outputs? (Raw data → predictions)
- What are the constraints? (Latency, throughput, storage, cost)
- How will success be measured? (Offline metrics vs online metrics)

### Step 2: Data (3-5 min)
- What data is available? (Features, labels, volume, freshness)
- How to handle missing data, outliers, and feature engineering?
- Data labeling strategy (if supervised): human annotation, weak supervision, user feedback?
- Train/validation/test split strategy. Time-based for temporal data.

### Step 3: Feature Engineering (3-5 min)
- Raw features → derived features (embeddings, aggregations, crosses)
- Feature store considerations: online vs offline features
- Feature freshness: batch-computed vs real-time
- Dimensionality: too many features → selection or embedding

### Step 4: Model Selection (3-5 min)
- Start simple (logistic regression, gradient boosting baseline)
- Complexity justified by data volume and problem structure
- Deep learning when: unstructured data (text, image, audio), large dataset, complex patterns
- Consider: training cost, inference latency, interpretability requirements

### Step 5: Training & Evaluation (3-5 min)
- Loss function aligned with business objective
- Offline metrics: precision/recall/F1/AUC depending on task
- Cross-validation strategy
- Hyperparameter tuning approach
- Addressing overfitting: regularization, data augmentation, early stopping

### Step 6: Serving & Monitoring (3-5 min)
- Online vs batch prediction
- Model serving infrastructure (TF Serving, Triton, custom)
- A/B testing framework
- Monitoring: data drift, model drift, feature drift
- Feedback loop: how predictions become training data
- Fallback strategy when model fails

**Common pitfalls to avoid:**
- Jumping to deep learning before establishing a baseline
- Ignoring data quality and labeling
- Not discussing monitoring and iteration
- Forgetting to align ML metrics with business metrics

---

## Python / NumPy / Pandas Patterns

### NumPy Essentials

```python
# Broadcasting — understand shapes
a = np.array([[1], [2], [3]])   # (3, 1)
b = np.array([10, 20, 30])     # (3,)
result = a + b                   # (3, 3) — b is broadcast across columns

# Vectorized operations — avoid loops
# Bad:  result = [f(x) for x in arr]
# Good: result = np.vectorize(f)(arr) or use np operations directly

# Common operations
arr.mean(axis=0)        # Column means
arr.std(axis=1)         # Row standard deviations
np.where(arr > 0, 1, 0)  # Conditional selection
np.argsort(arr)          # Indices that would sort the array
np.unique(arr, return_counts=True)  # Unique values and counts
```

### Pandas Essentials

```python
# Filtering
df[df['col'] > threshold]
df.query('col > @threshold')  # Cleaner for complex conditions

# GroupBy patterns
df.groupby('category').agg({'value': ['mean', 'std', 'count']})
df.groupby('category')['value'].transform('mean')  # Broadcast back to original shape

# Merge / Join
pd.merge(df1, df2, on='key', how='left')  # SQL-style join
pd.concat([df1, df2], axis=0)              # Stack rows

# Feature engineering
df['new_col'] = df['col'].rolling(window=7).mean()  # Rolling average
df['encoded'] = df['category'].map({'A': 0, 'B': 1, 'C': 2})
pd.get_dummies(df['category'], prefix='cat')  # One-hot encoding

# Handling missing values
df.isnull().sum()                    # Count nulls per column
df.fillna(df.median())              # Fill with median
df.dropna(subset=['critical_col'])  # Drop rows missing critical values
```

### ML-Specific Patterns (scikit-learn)

```python
# Pipeline — always use this
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])
pipe.fit(X_train, y_train)
pipe.predict(X_test)

# Cross-validation
from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipe, X, y, cv=5, scoring='f1')

# Hyperparameter search
from sklearn.model_selection import GridSearchCV
param_grid = {'model__C': [0.01, 0.1, 1, 10]}
search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1')
search.fit(X_train, y_train)

# Train/test split with stratification
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

---

## Feature Engineering Quick Reference

| Data Type | Common Features |
|-----------|----------------|
| **Numeric** | Scaling (Standard, MinMax), log transform, binning, polynomial features |
| **Categorical** | One-hot, label encoding, target encoding, frequency encoding |
| **Text** | TF-IDF, word embeddings (Word2Vec, GloVe), sentence embeddings (BERT) |
| **Datetime** | Day of week, hour, month, is_weekend, time since event, cyclical encoding (sin/cos) |
| **Geospatial** | Haversine distance, geohash, cluster membership |
| **Interaction** | Feature crosses, ratio features, aggregation features by group |
