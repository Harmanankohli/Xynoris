---
title: "Data Engineering Fundamentals for ML"
tags:
  - ml-system-design
  - infrastructure
  - data-engineering
  - "difficulty: intermediate"
  - "company: meta"
  - "company: google"
  - "company: amazon"
last_reviewed: 2026-07
---

# Data Engineering Fundamentals for ML

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Feature Platforms](feature-platforms.md)
    - [Training Pipelines](training-pipelines.md)

## TL;DR

80% of ML effort is data engineering. MLEs need to understand batch processing (Spark), orchestration (Airflow), data quality (Great Expectations), data versioning (DVC), feature pipelines, data formats (Parquet vs. Avro), and real-time streaming (Kafka). The key insight: **training-serving skew** — the gap between how features are computed in training vs. serving — is the silent killer of ML models. This page covers the vocabulary and architecture patterns every MLE needs.

???+ eli5 "🧸 Explain Like I'm 5"
    Before a model can learn anything, someone has to collect and clean the raw data, transform it into useful numbers, and pipe it reliably into training. That's data engineering — the plumbing of ML. The reason it takes 80% of the effort is that real data is messy: missing values, wrong formats, late-arriving events, and subtle differences between how features are computed at training time versus prediction time. Getting that wrong silently degrades your model.

```mermaid
sequenceDiagram
    participant S as Source Systems
    participant P as Pipeline (Spark)
    participant O as Orchestrator
    participant F as Feature Store
    participant M as Model Training

    S->>P: Raw events
    P->>P: Transform & clean
    P->>F: Write features
    O->>P: Schedule trigger
    O->>F: Freshness check
    F->>M: Serve training features
    M-->>S: Schema feedback
```

## Intuition

Building an ML model is like cooking a meal. The model is the recipe, but the data is the ingredients. If your ingredients are spoiled (bad data quality), inconsistently prepared (training-serving skew), or missing (pipeline failures), even the best recipe produces garbage. Data engineering is the kitchen infrastructure — the prep stations, storage, and delivery systems that ensure ingredients arrive fresh and consistent.

The most common failure mode in production ML isn't a bad model — it's a data pipeline that silently drifts, a feature that's computed differently in training vs. serving, or a schema change that breaks downstream consumers.

## How It Works

### Why MLEs Need Data Engineering

- **Garbage in, garbage out:** No amount of model tuning compensates for bad data
- **Training-serving skew:** Features must be computed identically in batch training and real-time serving
- **Reproducibility:** You need to be able to retrain a model on the exact same data
- **Debugging:** When a model degrades, the first question is "did the data change?"

### Batch Processing with Spark

**Why Spark:** When data exceeds what fits in memory (or on a single machine), Spark distributes computation across a cluster. ML training data is typically too large for Pandas.

**Key concepts:**

- **RDDs (Resilient Distributed Datasets):** The low-level abstraction — immutable, distributed collections. Rarely used directly in modern Spark.
- **DataFrames:** The high-level API — SQL-like operations on distributed tables. This is what you'll use.
- **Spark ML:** Distributed ML library. Limited compared to scikit-learn, but handles datasets that don't fit on one machine.

**When to use Spark vs. Pandas:**

| | Pandas | Spark |
|---|---|---|
| Data size | < 10 GB | > 10 GB |
| Single machine | Yes | No (cluster) |
| Latency | Low | Higher (scheduling overhead) |
| Ecosystem | Rich (scikit-learn, etc.) | Distributed ML libraries |
| Debugging | Easy | Harder (distributed) |

**Partitioning strategies:**

- **By date:** Partition by event date — enables efficient time-based queries and data retention
- **By user/entity:** Partition by user ID — enables user-level operations without shuffles
- **Avoid:** Partitioning by high-cardinality columns (creates too many small files)

### Orchestration: Airflow for ML Pipelines

Airflow DAGs define the workflow as a directed acyclic graph of tasks:

```mermaid
graph LR
    A[Data Ingestion] --> B[Data Validation]
    B --> C[Feature Computation]
    C --> D[Training]
    D --> E[Evaluation]
    E --> F[Deployment]
    F --> G[Monitoring]
    G -->|drift detected| A

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key Airflow concepts:**

- **DAG:** Directed Acyclic Graph — the workflow definition
- **Operator:** A single task (BashOperator, PythonOperator, SparkSubmitOperator)
- **Sensor:** Waits for an external condition (file exists, table updated)
- **XCom:** Communication between tasks (pass small data between steps)

**ML-specific pipeline patterns:**

- **Feature backfill:** Recompute features for historical data when feature logic changes
- **Training schedule:** Retrain daily/weekly on rolling window of data
- **Champion/challenger:** Train new model, evaluate against current model, promote if better

### Data Quality

**Great Expectations** is the standard library for data validation:

```python
import great_expectations as gx

context = gx.get_context()

# Define expectations
validator = context.sources.pandas_default.read_csv("features.csv")
validator.expect_column_values_to_not_be_null("user_id")
validator.expect_column_values_to_be_between("age", 0, 150)
validator.expect_column_values_to_be_in_set("country", ["US", "UK", "CA", "DE"])
validator.expect_column_mean_to_be_between("purchase_amount", 10, 1000)
```

**Data contracts:** Formal agreements between data producers and consumers. Define schema, freshness, quality expectations. When a producer changes their schema, the contract catches it before it breaks downstream models.

**Data drift detection:**

- **Schema drift:** Column added/removed/renamed
- **Distribution drift:** Feature distributions shift (PSI, KS test)
- **Concept drift:** The relationship between features and target changes

### Data Versioning

**Why version data:** Model reproducibility requires exact data. If you can't reproduce the training data, you can't reproduce the model.

**Tools:**

- **DVC (Data Version Control):** Git-like versioning for large files. Stores data in S3/GCS, tracks versions in Git.
- **Delta Lake:** ACID transactions on data lakes. Time travel (query historical versions), schema enforcement.
- **LakeFS:** Git-like branching and merging for data lakes. Branch, commit, merge data changes.

### Feature Engineering at Scale

**SQL-based vs. Python-based:**

| | SQL-based | Python-based |
|---|---|---|
| Tools | BigQuery, Spark SQL, dbt | Pandas, Spark DataFrame |
| Best for | Aggregations, joins, window functions | Complex transformations, ML-based features |
| Performance | Optimized by query engine | Depends on implementation |
| Maintainability | Declarative, version-controlled | More flexible, harder to review |

**Point-in-time correctness (preventing label leakage):**

When computing features for training, you must only use data available *before* the prediction time. If you're predicting whether a user will churn next month, you can't use features computed from next month's data.

```python
# WRONG: uses future data
features = df.groupby('user_id').agg({'purchase_amount': 'mean'})

# CORRECT: point-in-time join
# Only aggregate purchases before the prediction timestamp
features = pd.merge_asof(
    predictions.sort_values('prediction_time'),
    purchases.sort_values('purchase_time'),
    left_on='prediction_time',
    right_on='purchase_time',
    by='user_id',
    direction='backward'
)
```

### Data Formats

| Format | Type | Best For | Compression | Schema |
|--------|------|----------|-------------|--------|
| Parquet | Columnar | Analytics, ML training | Excellent (Snappy, ZSTD) | Embedded |
| ORC | Columnar | Hive ecosystem | Good | Embedded |
| Avro | Row | Streaming, data exchange | Good | External (JSON) |
| CSV | Row | Simple interchange | None | None |
| JSON | Row | APIs, semi-structured | None | Self-describing |

**For ML workloads, use Parquet.** Columnar storage means you can read only the columns you need (e.g., just the feature columns, not all 500 columns). Compression reduces I/O by 5–10x.

### Real-Time Data

**The streaming stack:** Kafka (ingestion) → Flink or Spark Streaming (processing) → Feature Store (serving)

**When real-time features are worth the complexity:**

- Fraud detection: transaction patterns in the last 5 minutes
- Recommendations: user's current session behavior
- Dynamic pricing: real-time supply/demand signals

**When batch is enough:**

- User demographics (change slowly)
- Historical aggregates (7-day, 30-day)
- Model retraining (daily/weekly)

### Data Catalog & Discovery

**Problem:** At scale, teams create hundreds of datasets. Finding the right one, trusting its quality, and understanding its schema is hard.

**Tools:** Amundsen (Lyft), DataHub (LinkedIn), OpenMetadata — provide search, lineage, and documentation for datasets.

## Code Implementation

### Simple Airflow DAG for ML Training

```python
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

default_args = {
    'owner': 'mle',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

def validate_data(**context):
    """Check data freshness and schema."""
    # Great Expectations validation
    print("Validating data quality...")
    return True

def compute_features(**context):
    """Compute training features from raw data."""
    print("Computing features...")
    return True

def train_model(**context):
    """Train model on latest features."""
    print("Training model...")
    return True

def evaluate_model(**context):
    """Evaluate model against baseline."""
    print("Evaluating model...")
    return True

def deploy_model(**context):
    """Deploy if model beats baseline."""
    print("Deploying model...")

with DAG(
    'ml_training_pipeline',
    default_args=default_args,
    schedule_interval='@daily',
    catchup=False,
) as dag:
    validate = PythonOperator(task_id='validate_data', python_callable=validate_data)
    features = PythonOperator(task_id='compute_features', python_callable=compute_features)
    train = PythonOperator(task_id='train_model', python_callable=train_model)
    evaluate = PythonOperator(task_id='evaluate_model', python_callable=evaluate_model)
    deploy = PythonOperator(task_id='deploy_model', python_callable=deploy_model)

    validate >> features >> train >> evaluate >> deploy
```

### Data Quality Check

```python
import pandas as pd
import numpy as np
from scipy import stats

def check_data_drift(reference: pd.DataFrame, current: pd.DataFrame,
                     threshold: float = 0.05):
    """Detect distribution drift between reference and current data."""
    drift_report = {}

    for col in reference.columns:
        if reference[col].dtype in ['float64', 'int64']:
            # KS test for numerical features
            stat, p_value = stats.ks_2samp(reference[col].dropna(),
                                            current[col].dropna())
            drift_report[col] = {
                'test': 'KS',
                'statistic': stat,
                'p_value': p_value,
                'drift_detected': p_value < threshold
            }
        else:
            # Chi-square test for categorical features
            ref_counts = reference[col].value_counts(normalize=True)
            cur_counts = current[col].value_counts(normalize=True)
            # Align categories
            all_cats = set(ref_counts.index) | set(cur_counts.index)
            ref_aligned = [ref_counts.get(c, 0) for c in all_cats]
            cur_aligned = [cur_counts.get(c, 0) for c in all_cats]
            stat, p_value = stats.chisquare(cur_aligned, ref_aligned)
            drift_report[col] = {
                'test': 'chi-square',
                'statistic': stat,
                'p_value': p_value,
                'drift_detected': p_value < threshold
            }

    return drift_report

# Example
np.random.seed(42)
reference = pd.DataFrame({
    'age': np.random.normal(35, 10, 1000),
    'income': np.random.normal(50000, 15000, 1000),
    'country': np.random.choice(['US', 'UK', 'CA'], 1000)
})

# Current data with drift
current = pd.DataFrame({
    'age': np.random.normal(38, 12, 1000),  # shifted
    'income': np.random.normal(50000, 15000, 1000),  # same
    'country': np.random.choice(['US', 'UK', 'CA', 'DE'], 1000)  # new category
})

report = check_data_drift(reference, current)
for col, result in report.items():
    status = "DRIFT" if result['drift_detected'] else "OK"
    print(f"{col}: {status} (p={result['p_value']:.4f})")
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - You understand that most ML failures are data pipeline failures, not model failures
    - You can explain training-serving skew and how to prevent it
    - You know when to use batch vs. streaming, Spark vs. Pandas
    - You've thought about data quality, versioning, and reproducibility
    - You can design a feature pipeline that serves both training and serving

**Common question phrasings:**

- "How would you build a feature pipeline that serves both training and serving?"
- "Your model's accuracy dropped — how do you debug whether it's a data issue?"
- "Explain training-serving skew and how you'd prevent it."
- "How would you version your training data for reproducibility?"
- "When would you choose streaming over batch feature computation?"

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Computing features differently in training and serving. Use the same feature store or code.
    - **Mistake:** Not partitioning data. Unpartitioned tables lead to full scans on every query.
    - **Mistake:** Using CSV for large datasets. Parquet is5–10x smaller and columnar.
    - **Mistake:** Ignoring data freshness. A model trained on stale data makes stale predictions.
    - **Mistake:** Over-engineering with real-time when batch suffices. Real-time adds significant operational complexity.

## Connections

- **Related:** [Feature Platforms](feature-platforms.md) — feature store design
- **Related:** [Data Quality Systems](data-quality-systems.md) — building data quality infrastructure
- **Related:** [Training Pipelines](training-pipelines.md) — end-to-end training infrastructure
- **Related:** [Online-Offline Consistency](online-offline-consistency.md) — preventing training-serving skew
- **Next:** [Feature Store Comparison](../comparisons/feature-store-comparison.md) — choosing a feature store

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is training-serving skew?",
    "options": [
      "When the training data is larger than the serving data",
      "When features are computed differently in training vs. real-time serving",
      "When the model is more accurate in training than in serving",
      "When training uses GPUs but serving uses CPUs"
    ],
    "correct": 1,
    "explanation": "Training-serving skew occurs when the feature computation logic differs between the batch training pipeline and the real-time serving pipeline, causing the model to see different inputs in production than it was trained on."
  },
  {
    "question": "Why is Parquet preferred over CSV for ML training data?",
    "options": [
      "Parquet files are human-readable",
      "Parquet is columnar, enabling column pruning and5-10x better compression",
      "CSV doesn&#39;t support null values",
      "Parquet is faster to write"
    ],
    "correct": 1,
    "explanation": "Parquet&#39;s columnar format allows reading only needed columns and achieves5-10x compression over CSV. For ML workloads that read a subset of features, this is a massive I/O improvement."
  },
  {
    "question": "What is point-in-time correctness in feature engineering?",
    "options": [
      "Computing features at the exact time the model is deployed",
      "Ensuring features only use data available before the prediction timestamp",
      "Running feature computation at regular time intervals",
      "Storing features with their creation timestamp"
    ],
    "correct": 1,
    "explanation": "Point-in-time correctness prevents label leakage by ensuring that for each training example, features are computed using only data that was available at the time the prediction would have been made."
  },
  {
    "question": "When should you use streaming feature computation instead of batch?",
    "options": [
      "Always — streaming is always better",
      "When the feature requires data from the last few minutes (e.g., fraud detection)",
      "When you have more than 1 GB of data",
      "When you want to reduce infrastructure costs"
    ],
    "correct": 1,
    "explanation": "Streaming is worth the complexity when features need real-time recency (last 5 minutes of transactions for fraud). For slowly-changing features (demographics, historical aggregates), batch is simpler and sufficient."
  },
  {
    "question": "What is a data contract?",
    "options": [
      "A legal agreement about data privacy",
      "A formal agreement between data producers and consumers defining schema, freshness, and quality expectations",
      "A database schema definition",
      "A service level agreement for data pipeline uptime"
    ],
    "correct": 1,
    "explanation": "Data contracts formalize the interface between data producers and consumers. They define expected schema, freshness, and quality metrics, catching breaking changes before they affect downstream models."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="data-engineering-for-ml" data-cards='[{"front": "What is training-serving skew and why is it the silent killer of ML models?", "back": "Training-serving skew occurs when feature computation differs between batch training and real-time serving. It silently degrades model performance because the model sees different inputs in production than it was trained on, making it the most common pipeline failure mode."}, {"front": "When should you use Spark over Pandas for data processing?", "back": "Use Spark when data exceeds ~10 GB or doesn’t fit on a single machine. Spark distributes computation across a cluster. Use Pandas for data under 10 GB where lower latency and easier debugging are preferred."}, {"front": "What is point-in-time correctness and how does it prevent label leakage?", "back": "Point-in-time correctness ensures features only use data available before the prediction timestamp. When computing features for training, you must not use future information (e.g., next month’s purchases). Use merge_asof with direction=’backward’ to join only past events."}, {"front": "Why is Parquet the preferred format for ML training data over CSV?", "back": "Parquet is columnar, enabling column pruning (read only needed features) and 5-10x better compression. For ML workloads that read a subset of features from wide tables, this provides massive I/O savings."}, {"front": "What are the three types of data drift that must be monitored?", "back": "Schema drift (columns added/removed/renamed), distribution drift (feature distributions shift, detected via PSI or KS test), and concept drift (the relationship between features and target changes)."}, {"front": "What is a data contract and what problem does it solve?", "back": "A data contract is a formal agreement between data producers and consumers defining schema, freshness, and quality expectations. It catches breaking schema changes before they affect downstream models."}]'></div>

