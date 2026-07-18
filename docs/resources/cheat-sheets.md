---
title: "Cheat Sheets"
tags:
  - resources
  - cheat-sheets
  - "difficulty: beginner"
last_reviewed: 2026-07
---
## Topics Overview

```mermaid
flowchart LR
    ROOT["Cheat Sheets"]

    subgraph SG0["ML Algorithms"]
        N0_0["Supervised"]
        N0_1["Unsupervised"]
        N0_2["Ensemble"]
    end

    subgraph SG1["Evaluation Metrics"]
        N1_0["Classification"]
        N1_1["Regression"]
        N1_2["Ranking"]
    end

    subgraph SG2["Deep Learning"]
        N2_0["Architectures"]
        N2_1["Activation Functions"]
        N2_2["Optimizers"]
    end

    subgraph SG3["System Design"]
        N3_0["Serving"]
        N3_1["Feature Stores"]
        N3_2["Monitoring"]
    end

    subgraph SG4["Python Patterns"]
        N4_0["NumPy"]
        N4_1["Pandas"]
        N4_2["PyTorch"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
```

# Cheat Sheets

One-page summaries you can review in 10-15 minutes each. Print them, bookmark them, or copy them into your notes — these are meant for rapid recall, not deep study.

???+ eli5 "🧸 Explain Like I'm 5"
    Cheat sheets are the night-before-the-exam condensed notes — one page that captures the most important decision rules, formulas, and patterns for each topic area. Use them to test your recall ("can I reproduce this from memory?"), not as a substitute for understanding. If something on a cheat sheet feels fuzzy, that's your cue to revisit the full page.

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
| **Modern Vision Backbones** | Vision tasks, replacing pure CNNs | ViT, DINOv2, SAM, Swin, ConvNeXt |
| **RNN/LSTM/GRU** | Sequential data, time series | Largely replaced by Transformers |
| **Transformer** | NLP, vision, multi-modal, everything | BERT (encoder), GPT (decoder), T5 (encoder-decoder) |
| **GAN** | Image generation, data augmentation | StyleGAN, conditional GAN |
| **Diffusion Models** | High-quality generation | DDPM, Stable Diffusion, DALL-E |
| **Diffusion Language Models (dLLMs)** | Non-autoregressive text generation | LLaDA, Mercury, DiffusionGemma |
| **State Space Models** | Sequence modeling with linear-time inference | Mamba, Mamba-2, selective SSMs |
| **Hybrid SSM-Attention** | Long-context with attention quality | Jamba (attention-every-N + SSM) |

### Meta-Learning & Multi-Task Learning

| Approach | Key Idea | When to Use |
|----------|----------|-------------|
| **Meta-Learning (MAML)** | Learn initial weights that adapt quickly to new tasks via inner/outer loop | Few-shot learning, robotics adaptation, cold-start personalization |
| **Prototypical Networks** | Learn a metric space where classification = nearest prototype distance | Few-shot classification |
| **Multi-Task Learning (MMoE)** | Shared bottom with task-specific expert gates + attention | Multi-objective ranking (CTR + CVR), shared representation across tasks |
| **PCGrad** | Project conflicting task gradients onto each other's normals | Mitigates negative transfer in multi-task optimization |

### 3D & Spatial AI

| Method | Key Idea | Trade-off |
|--------|----------|-----------|
| **NeRF** | Implicit neural density+color field, volume rendering | High quality but slow rendering (ray marching per pixel) |
| **3D Gaussian Splatting** | Explicit 3D Gaussians, differentiable rasterization | Real-time rendering, lower memory, higher FPS |
| **Score Distillation (SDS)** | Distill 2D diffusion prior into 3D representation | Text/image-to-3D generation, no 3D data needed |

### Safety & Privacy

| Technique | What It Does | Caveat |
|-----------|-------------|--------|
| **Text Watermarking** | Bias logits toward green/red token lists, detect via z-test | Fragile under paraphrase/translation attacks |
| **C2PA Provenance** | Cryptographic content credentials attached at generation | Requires ecosystem-wide adoption |
| **Machine Unlearning (SISA)** | Shard training data, retrain from checkpoint of affected shard | Exact but expensive; requires pre-planned sharding |
| **Machine Unlearning (GA)** | Gradient ascent on forget-set data to erase influence | Approximate; no guarantee of complete forgetting |

### Legacy / Classic ML Topics (cheat-sheet only — no dedicated page)

| Topic | Key Idea | When Asked |
|-------|----------|------------|
| **AutoML / NAS** | Automated search over architectures and hyperparameters (DARTS, ENAS, Bayesian Optimization) | Decreasing in 2026; mention as historical context for learned optimization |
| **HMM / EM Algorithm** | Hidden Markov Models with Baum-Welch (EM) for sequential latent-state inference | Rare; may appear in speech/bioinformatics legacy roles |

### Uncertainty Quantification

| Method | Type | Guarantee |
|--------|------|-----------|
| **Softmax confidence** | Heuristic | Not calibrated — models are often overconfident |
| **Temperature scaling** | Calibration | Improves probability alignment |
| **MC Dropout** | Approximate Bayesian | Epistemic uncertainty estimate |
| **Conformal Prediction** | Distribution-free | Finite-sample coverage guarantee (1-α) — no distributional assumptions |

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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When should you use AUC-PR instead of AUC-ROC for model evaluation?", "options": ["AUC-PR is always preferred over AUC-ROC", "AUC-PR is better for severely imbalanced datasets because AUC-ROC can be misleadingly high when the negative class dominates, while AUC-PR focuses on the precision-recall tradeoff for the minority positive class", "AUC-PR and AUC-ROC always give identical results", "AUC-PR is only used for regression tasks"], "correct": 1, "explanation": "With severe class imbalance (e.g., 99% negative), a model can achieve high AUC-ROC by simply being good at identifying the majority class. AUC-PR focuses on the positive class performance, revealing whether the model actually catches the rare events that matter (fraud, disease, spam)."}, {"question": "What is the recommended 6-step framework for ML system design interviews?", "options": ["Model selection, training, evaluation, deployment, monitoring, iteration", "Clarify requirements, data strategy, feature engineering, model selection, training and evaluation, serving and monitoring", "Problem definition, literature review, implementation, testing, deployment, documentation", "Data collection, EDA, modeling, validation, presentation, feedback"], "correct": 1, "explanation": "The 6-step framework provides structure: clarify business objectives and constraints (2-3 min), discuss data availability and quality (3-5 min), design feature engineering pipeline (3-5 min), select and justify model choice (3-5 min), plan training and evaluation strategy (3-5 min), design serving infrastructure and monitoring (3-5 min)."}, {"question": "Which gradient boosting library is generally preferred for tabular data competitions and why?", "options": ["Scikit-learn GradientBoosting because it is the simplest", "XGBoost or LightGBM because they handle missing values natively, support regularization, have efficient implementations with histogram-based splitting, and consistently win Kaggle competitions", "TensorFlow Decision Forests because of deep learning integration", "No gradient boosting is needed; random forests always suffice"], "correct": 1, "explanation": "XGBoost and LightGBM are optimized for tabular data with native missing value handling, L1/L2 regularization, efficient histogram-based splitting, and early stopping. They consistently outperform other algorithms on structured data and are the default choice for tabular competitions and production systems."}, {"question": "What is the key difference between precision and recall in the context of a spam filter?", "options": ["They measure the same thing", "Precision measures how many of the emails flagged as spam are actually spam (few false alarms), while recall measures how many of the actual spam emails were caught (few misses)", "Precision is always higher than recall", "Recall measures speed while precision measures accuracy"], "correct": 1, "explanation": "High precision means when the filter says spam, it is almost always correct (important for not missing legitimate emails). High recall means the filter catches most spam (important for not letting spam through). In spam filtering, false positives (legitimate email in spam) are very costly, so precision is prioritized."}, {"question": "When should you use log transform on numeric features?", "options": ["Always apply log transform to all numeric features", "When the feature has a heavy right-skewed distribution (like income, transaction amounts, or population) to reduce the impact of outliers and make the distribution more normal", "Log transform is only useful for target variables", "Log transform should never be used with tree-based models"], "correct": 1, "explanation": "Log transform compresses the range of heavily skewed features, reducing the influence of extreme outliers. This is particularly important for features like income, transaction amounts, or counts where a few extreme values can dominate the feature space. Tree-based models are less sensitive to this, but linear models and neural networks benefit significantly."}]'></div>

<div class="flashcard-deck" data-deck-id="cheat-sheets" data-cards='[{"front": "When should you use AUC-PR instead of AUC-ROC?", "back": "AUC-PR is better for severely imbalanced datasets because AUC-ROC can be misleadingly high when the negative class dominates."}, {"front": "What is the recommended 6-step ML system design interview framework?", "back": "Clarify requirements, data strategy, feature engineering, model selection, training and evaluation, serving and monitoring."}, {"front": "Which gradient boosting library is preferred for tabular data and why?", "back": "XGBoost or LightGBM - they handle missing values natively, support regularization, and have efficient histogram-based splitting."}, {"front": "What is the difference between precision and recall in a spam filter?", "back": "Precision: how many flagged as spam are actually spam. Recall: how many actual spam emails were caught. False positives are costly so precision is prioritized."}, {"front": "When should you use log transform on numeric features?", "back": "When a feature has heavy right-skewed distribution (income, amounts) to reduce outlier impact and make the distribution more normal."}, {"front": "What is the key difference between precision and recall?", "back": "Precision = TP/(TP+FP) - accuracy of positive predictions. Recall = TP/(TP+FN) - coverage of actual positives. Tradeoff controlled by threshold."}]'></div>
