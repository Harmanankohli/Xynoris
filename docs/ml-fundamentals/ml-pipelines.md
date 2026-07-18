---
title: "ML Pipelines"
tags:
  - ml-fundamentals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# ML Pipelines

## TL;DR

An ML pipeline chains all steps from raw data to deployed predictions: ingestion, validation, preprocessing, feature engineering, training, evaluation, deployment, and monitoring. The pipeline is the production ML system — the model is just one component. A well-designed pipeline is automated, reproducible, versioned, and monitored. The biggest failures in production ML aren't model accuracy — they're data distribution shifts, training-serving skew, silent feature failures, and pipeline dependency breaks.

## Intuition

A restaurant's success isn't about the head chef alone — it's the entire kitchen pipeline: ingredient sourcing, storage, prep, cooking, plating, and service. If the ingredient supplier fails, no amount of chef skill saves the meal.

An ML pipeline is the same: raw data is ingredients, feature engineering is prep, the model is the cooking, evaluation is the tasting, deployment is the plating, and monitoring is the customer feedback. Each stage can fail independently, and the pipeline is only as strong as its weakest link.

```mermaid
graph LR
    A["Data Ingestion<br/>Sources, schemas, validation"] --> B["Data Validation<br/>Missing values, outliers,<br/>distribution checks"]
    B --> C["Preprocessing<br/>Scaling, encoding,<br/>imputation"]
    C --> D["Feature Engineering<br/>Creation, selection,<br/>transformation"]
    D --> E["Training<br/>Model selection,<br/>hyperparameter tuning"]
    E --> F["Evaluation<br/>Metrics, fairness,<br/>bias checks"]
    F --> G["Deployment<br/>Scoring API, batch,<br/>edge"]
    G --> H["Monitoring<br/>Drift, data quality,<br/>performance decay"]
    H --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Pipeline Architecture

A production ML pipeline consists of distinct stages, each producing artifacts consumed by the next:

```text
Raw Data → Feature Store → Training Pipeline → Model Registry → Serving Pipeline → Predictions
                ↑                                                      |
                └───────────────── Monitoring ─────────────────────────┘
```

### Stage 1: Data Ingestion and Validation

**Ingestion** pulls data from sources (databases, APIs, data lakes, streaming). Key concerns:
- **Schema enforcement:** Every feature should have a defined type, range, and allowed values.
- **Freshness checks:** Is the data arriving on schedule? Detect stale data before it poisons the pipeline.
- **Data quality metrics:** Fraction of nulls, out-of-range values, duplicated rows, distribution statistics.

```python
# Example: data validation with Great Expectations or custom
data_quality = {
    'null_rate': df.isnull().mean().to_dict(),
    'row_count': len(df),
    'timestamp_freshness': df['timestamp'].max(),
    'feature_ranges': {col: (df[col].min(), df[col].max()) for col in numeric_cols}
}
assert data_quality['null_rate']['critical_feature'] < 0.05
assert (pd.Timestamp.now() - data_quality['timestamp_freshness']).days < 1
```

### Stage 2: Preprocessing

Transform raw data into model-ready features:

- **Handle missing values:** Impute (mean, median, mode, KNN), flag with indicator column, or drop.
- **Scale features:** StandardScaler (z-score), MinMaxScaler, RobustScaler (IQR-based).
- **Encode categoricals:** One-hot (low cardinality), target encoding (high cardinality), learned embeddings.
- **Handle outliers:** Clip (winsorize), log-transform, treat as missing.
- **Split:** Stratified train/validation/test, time-series split for temporal data.

**Critical: fit transforms only on training data, apply to validation/test identically.** Save fitted transformers for inference.

### Stage 3: Feature Engineering

Create features that capture signal:

- **Temporal features:** Day of week, hour, holiday flags, rolling statistics (7-day average, rate of change).
- **Text features:** TF-IDF, count vectors, pre-trained embeddings.
- **Interaction features:** Product of two features, ratio, polynomial expansions.
- **Aggregation features:** Per-user averages, counts, standard deviations (common for recommender systems).
- **Domain-specific:** Custom transformations informed by business knowledge.

**Feature store** — centralized, versioned repository of pre-computed features. Enables feature reuse across models and consistent computation in training and serving.

### Stage 4: Model Training and Selection

```python
# Example: training pipeline pattern
def train_pipeline(config):
    # 1. Load and validate data
    data = load_data(config['data_path'])
    validate_schema(data, config['schema'])

    # 2. Preprocess
    preprocessor = build_preprocessor(config['preprocessing'])
    X_train, X_val = train_test_split(data, test_size=0.2)
    preprocessor.fit(X_train)
    X_train_processed = preprocessor.transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    # 3. Train with hyperparameter tuning
    best_model, best_params = tune_model(
        X_train_processed, y_train,
        X_val_processed, y_val,
        config['search_space'],
        config['cv_folds']
    )

    # 4. Evaluate
    metrics = evaluate_model(best_model, X_val_processed, y_val)

    # 5. Register if it beats the current champion
    if metrics['f1'] > get_champion_metric():
        register_model(best_model, metrics, best_params, preprocessor)

    return best_model, metrics
```

### Stage 5: Evaluation Beyond Accuracy

- **Slice-based evaluation:** Does the model work for all demographic groups, all regions, all price tiers?
- **Business metrics:** Revenue impact, cost savings, user engagement — not just ML metrics.
- **A/B testing:** Compare new model vs. current champion on live traffic before full rollout.
- **Shadow deployment:** Run the new model in parallel with the existing system without serving its predictions — compare outputs for a period.

### Stage 6: Deployment

| Approach | Latency | Throughput | Best For |
|---|---|---|---|
| **REST API** (Flask, FastAPI, TorchServe) | 10-100ms | 100-1000 QPS | Real-time predictions |
| **Batch inference** (Spark, Airflow, scheduled jobs) | Minutes-hours | Unlimited | Daily scoring, reports |
| **Edge/on-device** (CoreML, TFLite, ONNX) | <10ms | Device-dependent | Mobile, IoT |
| **Streaming** (Kafka + Flink, Bytewax) | <100ms | High | Real-time event processing |

**Training-serving skew** is the #1 deployment failure mode — when the preprocessing in training differs from serving. Fix: package the full preprocessing pipeline as a single artifact, never re-implement it.

### Stage 7: Monitoring

Production ML systems degrade silently. Monitor:

- **Data drift:** Input feature distributions change over time. Detect via PSI (Population Stability Index), KS test, or domain classifier.
- **Prediction drift:** Output distribution shifts — the model is predicting more "positive" than before.
- **Performance decay:** Ground truth may arrive with delay (e.g., loan default after 12 months). Monitor proxy metrics.
- **Feature health:** Null rates, missing features, out-of-range values. A single feature pipeline failure can silently degrade the model.
- **Serving infrastructure:** Latency percentiles (p50, p99), error rates, throughput.

```python
# Monitoring drift with PSI
def psi(expected, actual, buckets=10):
    """Population Stability Index — measures distribution shift."""
    expected_hist, _ = np.histogram(expected, bins=buckets)
    actual_hist, _ = np.histogram(actual, bins=buckets)
    expected_pct = expected_hist / expected_hist.sum()
    actual_pct = actual_hist / actual_hist.sum()
    # Handle zeros
    expected_pct = np.clip(expected_pct, 1e-10, 1)
    actual_pct = np.clip(actual_pct, 1e-10, 1)
    return np.sum((expected_pct - actual_pct) * np.log(expected_pct / actual_pct))

# PSI < 0.1: no significant change; 0.1-0.25: moderate; > 0.25: significant drift
```

### MLOps Infrastructure

| Component | Tooling | Purpose |
|---|---|---|
| **Pipeline orchestration** | Airflow, Kubeflow, Prefect, Dagster | Schedule and chain pipeline steps |
| **Feature store** | Feast, Tecton, Hopsworks | Centralized, versioned features |
| **Model registry** | MLflow, W&B, Sagemaker | Version models with metadata |
| **Experiment tracking** | MLflow, W&B, Neptune | Log hyperparameters, metrics, artifacts |
| **Containerization** | Docker, Kubernetes | Reproducible deployment |
| **Monitoring** | Evidently, WhyLabs, Arize | Detect drift, data quality |
| **CI/CD for ML** | GitHub Actions, GitLab CI, Jenkins | Test and deploy pipeline code |

## Key Equations

1. **Population Stability Index** — measures feature distribution drift:

$$\text{PSI} = \sum_{i=1}^B (p_i - q_i) \cdot \log\left(\frac{p_i}{q_i}\right)$$

   where $p_i$ is the proportion in bucket $i$ for the expected distribution and $q_i$ for the actual. Higher PSI = more drift.

2. **Training-Serving Skew Detection** — compare feature statistics between train and serve:

$$| \mu_{\text{train}} - \mu_{\text{serve}} | > 3 \cdot \sqrt{\frac{\sigma^2_{\text{train}}}{n_{\text{train}}} + \frac{\sigma^2_{\text{serve}}}{n_{\text{serve}}}}$$

   Flag features where the serving distribution mean is more than 3 standard errors from the training mean.

3. **Feature Importance in Production** — track how much each feature contributes to predictions:

$$\text{Feature Impact}(f) = \frac{1}{N} \sum_{i=1}^N |\hat{y}(x_i) - \hat{y}(x_{-f,i})|$$

???+ eli5 "🧸 Explain Like I'm 5"
    PSI compares two histograms bucket by bucket: for each bin, (p_i - q_i) × log(p_i/q_i) is large
    when the proportions differ a lot, and PSI sums these up. Think of it as measuring how surprised
    you'd be if you thought the distribution was p but saw q instead. Training-serving skew asks a
    simpler question: is the average feature value in production more than 3 standard errors away from
    what training saw? If yes, the feature has drifted and predictions may be unreliable. Feature
    Impact measures how much each feature matters by comparing predictions with vs. without the
    feature (replaced by a baseline) — averaged over N live examples. High-impact features that drift
    are the riskiest combination and the first place to investigate.

   where $x_{-f,i}$ replaces feature $f$ with a baseline value. Features with high impact that experience drift are your biggest risks.

## Code Implementation

```python
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report
from sklearn.base import BaseEstimator, TransformerMixin
import joblib

# --- Synthetic Data ---
np.random.seed(42)
n = 10000
data = pd.DataFrame({
    'age': np.random.randint(18, 80, n).astype(float),
    'income': np.random.lognormal(mean=10, sigma=1, size=n),
    'education': np.random.choice(['HS', 'BS', 'MS', 'PhD'], n, p=[0.3, 0.4, 0.2, 0.1]),
    'city': np.random.choice(['NYC', 'SF', 'CHI', 'LA'], n, p=[0.4, 0.3, 0.2, 0.1]),
    'num_transactions': np.random.poisson(20, n),
    'target': np.random.binomial(1, 0.3, n)  # 30% positive
})

# Introduce missing values
data.loc[np.random.choice(n, 500), 'age'] = np.nan
data.loc[np.random.choice(n, 200), 'income'] = np.nan

# --- Build Pipeline ---
numeric_features = ['age', 'income', 'num_transactions']
categorical_features = ['education', 'city']

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100, max_depth=10, class_weight='balanced',
        random_state=42, n_jobs=-1
    ))
])

# --- Train ---
X = data.drop('target', axis=1)
y = data['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline.fit(X_train, y_train)
print(f"Train score: {pipeline.score(X_train, y_train):.4f}")
print(f"Test score: {pipeline.score(X_test, y_test):.4f}")

# --- Evaluate ---
y_pred = pipeline.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --- Feature Importance after Preprocessing ---
# Get feature names after one-hot encoding
cat_encoder = pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']
cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
all_feature_names = numeric_features + cat_feature_names

feature_importances = pipeline.named_steps['classifier'].feature_importances_
top_features = sorted(zip(all_feature_names, feature_importances),
                      key=lambda x: x[1], reverse=True)[:5]
print("\nTop 5 Features:")
for name, imp in top_features:
    print(f"  {name}: {imp:.4f}")

# --- Custom Transformer (Feature Engineering in Pipeline) ---
class InteractionTransformer(BaseEstimator, TransformerMixin):
    """Add interaction features: age * income ratio."""
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X['income_per_age'] = X['income'] / (X['age'] + 1)
        X['age_squared'] = X['age'] ** 2
        return X

# Pipeline with custom feature engineering
full_pipeline = Pipeline([
    ('features', InteractionTransformer()),
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])

# --- Cross-Validation in Pipeline ---
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='f1')
print(f"\nCV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# --- Save Pipeline ---
joblib.dump(pipeline, 'model_pipeline.pkl')
print("\nPipeline saved to model_pipeline.pkl")

# --- Load and Predict ---
loaded_pipeline = joblib.load('model_pipeline.pkl')
new_data = pd.DataFrame({
    'age': [35, 28],
    'income': [75000, 52000],
    'education': ['MS', 'BS'],
    'city': ['NYC', 'SF'],
    'num_transactions': [15, 30]
})
predictions = loaded_pipeline.predict(new_data)
probabilities = loaded_pipeline.predict_proba(new_data)[:, 1]
print(f"Predictions: {predictions}")
print(f"Probabilities: {probabilities}")

# --- Data Drift Monitoring ---
def compute_psi(expected, actual, bins=10):
    expected_hist = np.histogram(expected, bins=bins, range=(0, 1))[0]
    actual_hist = np.histogram(actual, bins=bins, range=(0, 1))[0]
    expected_pct = expected_hist / expected_hist.sum()
    actual_pct = actual_hist / actual_hist.sum()
    expected_pct = np.clip(expected_pct, 1e-10, 1)
    actual_pct = np.clip(actual_pct, 1e-10, 1)
    return np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

# Simulate drift: actual distribution shifts
expected_probs = pipeline.predict_proba(X_test)[:, 1]

# Corrupted test data (simulating drift)
X_drift = X_test.copy()
X_drift['age'] = X_drift['age'] * 1.3  # age distribution shifts up
X_drift['income'] = X_drift['income'] * 0.7  # income drops

drift_probs = pipeline.predict_proba(X_drift)[:, 1]
psi_value = compute_psi(expected_probs, drift_probs)
print(f"\nPSI between expected and drifted predictions: {psi_value:.4f}")
if psi_value > 0.25:
    print("  ⚠ Significant drift detected — retrain recommended!")
elif psi_value > 0.1:
    print("  ⚠ Moderate drift — monitor closely.")
else:
    print("  ✓ No significant drift detected.")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **End-to-end thinking:** "Walk me through a production ML system from data to deployment." They want to hear about ingestion, validation, feature engineering, model selection, deployment strategy, and monitoring — not just the model.
    - **Failure mode diagnosis:** "Your production model's accuracy dropped by 10% overnight. How do you debug?" Check data freshness → feature distributions → feature pipeline health → prediction drift → ground truth delay → model retraining trigger. Isolate the stage.
    - **Training-serving skew:** "The model works in offline CV but fails in production. What happened?" Most common: preprocessing mismatch, feature computation difference, data distribution shift, or time leakage in training.

**Common question phrasings:**

- "Design an ML pipeline for a fraud detection system."
- "How do you ensure reproducibility in ML pipelines?"
- "Your model was deployed 6 months ago and performance is degrading. How do you diagnose and fix it?"

## Common Follow-Up Questions

- **Q: How do you handle data versioning in ML pipelines?**
  A: Use DVC or LakeFS for data versioning alongside Git for code. Every pipeline run is pinned to a specific data version + code commit + hyperparameter config. This ensures reproducibility — any past run can be exactly recreated.

- **Q: When should you use batch vs. real-time inference?**
  A: Batch when predictions don't change frequently and latency isn't critical (daily recommendations, credit scoring). Real-time when predictions must be fresh (fraud detection, search ranking). Trade-offs: batch is simpler and cheaper; real-time requires streaming infrastructure and model serving.

- **Q: How do you handle model updates without downtime?**
  A: Blue-green deployment: run both old and new models, route traffic gradually to the new one. Or shadow deploy: run the new model in parallel, log decisions, compare before switching. Canary deployment: route 1% traffic to new model, monitor, increase gradually.

- **Q: What metrics should you monitor for a production ML system?**
  A: Tier 1 (critical): prediction latency (p50/p99), error rate, data freshness, null rate of critical features. Tier 2 (important): prediction distribution (PSI), feature distribution drift, model performance when ground truth arrives. Tier 3 (informational): resource utilization, cost per prediction, throughput.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Not versioning the preprocessing pipeline. Saving only the model weights means inference must re-implement preprocessing — a huge source of training-serving skew. Save the full `sklearn.Pipeline` or `torch.jit.script` artifact.
    - **Mistake:** Applying preprocessing to the entire dataset before splitting. This leaks information from test to train. Always split first, fit on train only, transform val/test with the fitted transformer.
    - **Mistake:** Monitoring model accuracy without monitoring data quality. Accuracy can stay high while data silently degrades — then fails catastrophically when ground truth eventually arrives.
    - **Mistake:** Using different technology stacks for training and serving. Training in Python + scikit-learn, serving in Java + custom code → certain skew. Keep the stack identical, or use ONNX/PMML as a bridge.
    - **Mistake:** No rollback plan for model deployment. Every deployment should have the old model ready to serve within seconds. Always keep the previous version cached.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"ml-pipelines","label":"ML Pipelines","url":"./"},"next":[{"id":"hyperparameter-tuning","label":"Hyperparameter Tuning","url":"./hyperparameter-tuning.md"}],"prereqs":[{"id":"cross-validation","label":"Cross-Validation","url":"./cross-validation.md","desc":"Validation strategies"},{"id":"feature-engineering","label":"Feature Engineering","url":"./feature-engineering/index.md","desc":"Feature creation techniques"}],"related":[{"id":"ml-system-design","label":"ML System Design","url":"../ml-system-design/framework/model-selection-and-training.md","desc":"Production ML architecture"},{"id":"monitoring-and-drift","label":"Monitoring &amp; Drift Detection","url":"./monitoring/index.md","desc":"Production monitoring patterns"},{"id":"data-engineering","label":"Data Engineering","url":"../ml-system-design/data-engineering/index.md","desc":"Data pipelines for ML"}]}'></div>

## References

- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* (The canonical paper on ML pipelines.)
- Paleyes, A., Urma, R. G., & Lawrence, N. D. (2022). *Challenges in Deploying Machine Learning: A Survey of Case Studies.*
- Huyen, C. (2022). *Designing Machine Learning Systems.* (Comprehensive MLOps book.)
- Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture.*

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most common cause of training-serving skew in ML pipelines?", "options": ["The model architecture differs between training and serving", "Preprocessing logic is implemented differently or inconsistently between training and inference pipelines", "The training data is too large", "The model converges to a different local minimum"], "correct": 1, "explanation": "Training-serving skew occurs when feature preprocessing (imputation, scaling, encoding, feature engineering) is implemented differently in training vs. serving. The fix: package the full preprocessing pipeline as a single versioned artifact and reuse it exactly in both environments."}, {"question": "What is the correct order of operations for preprocessing in a pipeline?", "options": ["Fit and transform on the full dataset, then split into train/test", "Split into train/test first, fit preprocessing on training data only, transform both train and test using the fitted preprocessing", "Fit preprocessing on test data, transform train data", "There is no standard order"], "correct": 1, "explanation": "Always split first, then fit preprocessing on training data only. Transform both train and test using the fitted transformers. Fitting on the full dataset or on test data leaks information from test into train, giving an overly optimistic evaluation."}, {"question": "What does the Population Stability Index (PSI) measure in ML monitoring?", "options": ["The accuracy of the model", "The shift in distribution between a baseline (expected) and current (actual) dataset — higher PSI means more drift", "The variance of model predictions", "The training time of the model"], "correct": 1, "explanation": "PSI = sum((actual_pct - expected_pct) * log(actual_pct / expected_pct)). It measures how much a distribution has shifted over time. PSI < 0.1: no significant change. 0.1-0.25: moderate drift. > 0.25: significant drift requiring investigation or retraining."}, {"question": "What is the advantage of blue-green deployment for ML models?", "options": ["It eliminates the need for A/B testing", "It allows zero-downtime deployment by running both old and new models simultaneously, switching traffic gradually", "It only works with batch inference", "It does not require monitoring"], "correct": 1, "explanation": "Blue-green deployment maintains two identical environments: blue (current) and green (new). Traffic is gradually shifted from blue to green, with the ability to instantly roll back to blue if issues arise. This enables zero-downtime deployments and safe rollbacks."}, {"question": "In a production ML pipeline, what should you monitor as Tier 1 (most critical) metrics?", "options": ["Model parameter count and FLOPs", "Prediction latency (p50/p99), error rate, data freshness, and null rate of critical features", "Training time, GPU utilization", "Git commit count"], "correct": 1, "explanation": "Tier 1 metrics are those that, if degraded, immediately impact end users or system reliability: how long predictions take, how often errors occur, whether data is current, and whether critical features are populated. Model accuracy is important but often arrives with delay (e.g., loan defaults take months to observe)."}]'></div>

<div class="flashcard-deck" data-deck-id="ml-pipelines" data-cards='[
  {"front": "What is training-serving skew and how do you prevent it?", "back": "Preprocessing differs between training and inference. Fix: package the full pipeline as a single artifact (e.g., sklearn.Pipeline), never re-implement."},
  {"front": "What is the correct preprocessing order?", "back": "Split first, fit preprocessing on train only, transform both train and test. Never fit on full data or test data."},
  {"front": "What does PSI measure in monitoring?", "back": "Population Stability Index measures distribution shift between expected and actual data. < 0.1: stable; 0.1-0.25: moderate; > 0.25: significant drift."},
  {"front": "What is blue-green deployment?", "back": "Run old (blue) and new (green) models simultaneously. Gradually shift traffic from blue to green. Instant rollback if issues arise."},
  {"front": "What are the three categories of production ML metrics?", "back": "Tier 1: latency, error rate, data freshness. Tier 2: prediction drift, feature drift. Tier 3: resource utilization, cost."},
  {"front": "What is the difference between batch and real-time inference?", "back": "Batch: scheduled, high throughput, higher latency (hours). Real-time: API-based, low latency (ms), requires serving infrastructure."},
  {"front": "How do you ensure ML pipeline reproducibility?", "back": "Version data (DVC/LakeFS), code (Git), and config (MLflow). Pin all dependencies (Docker, requirements.txt). Log every run with full provenance."}
]'></div>

