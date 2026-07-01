# Feature Stores

## TL;DR

A feature store is a centralized system for storing, managing, and serving ML features. It bridges the gap between data engineering (computing features) and model serving (retrieving features at inference time), ensuring consistency between training and serving while enabling feature reuse across teams.

---

## Intuition

**Analogy: A shared kitchen in a restaurant.** Instead of each chef (data scientist) sourcing, chopping, and storing their own ingredients (features), the kitchen has a central pantry (feature store) where ingredients are prepped once, stored properly, and available to all chefs. A chef building a new dish (model) picks from the pantry instead of starting from scratch. The pantry also ensures that the ingredients used during recipe development (training) are the same ones used during dinner service (serving) — no surprise substitutions.

---

## How It Works

### Core Architecture

A feature store has three layers:

1. **Offline store** — Stores historical feature values for training. Typically backed by a data warehouse or lakehouse (BigQuery, Snowflake, Delta Lake). Optimized for large scans and point-in-time correctness.

2. **Online store** — Stores the latest feature values for low-latency serving. Typically backed by a key-value store (Redis, DynamoDB). Optimized for single-record lookups in milliseconds.

3. **Transformation layer** — Computes features from raw data. Can be batch (Spark jobs), streaming (Flink/Kafka Streams), or on-demand (computed at request time from raw inputs).

### Feature Definitions

A feature is defined once and materialized to both stores:

```python
@feature(entity="user", online=True)
def purchase_count_7d(events: DataFrame) -> Feature:
    return events.filter(events.timestamp > now() - 7 days).groupby("user_id").count()
```

The definition is the single source of truth. The feature store handles:
- **Backfill** — Computing historical values for the offline store.
- **Streaming updates** — Keeping the online store fresh.
- **Point-in-time joins** — Preventing data leakage during training.

### Point-in-Time Correctness

This is the hardest problem a feature store solves. When generating training data, you must use feature values as they existed at the time of the prediction, not the current values. For example, if training a churn model for January predictions, you cannot use a user's February purchase count — that is data leakage.

The feature store handles this by joining features to events using timestamps:

```
training_row = event_at_time_t LEFT JOIN feature_values WHERE feature_timestamp <= t
```

### Feature Reuse

Teams register features in a shared registry. A `user_lifetime_value` feature computed by the ads team can be consumed by the recommendations team without recomputation. This reduces compute costs and ensures consistency.

### The Feast Architecture (Open Source Reference)

Feast is the most popular open-source feature store:

- **Feature Registry** — Metadata about features (name, type, owner, description).
- **Materialization Engine** — Moves data from offline to online store.
- **SDK** — `store.get_historical_features()` for training, `store.get_online_features()` for serving.

---

## Key Equations

**Feature freshness lag**: freshness = current_time - feature_update_time. Online store freshness is typically seconds to minutes; offline store is hours.

**Point-in-time join**: For each training example at time `t`, retrieve the most recent feature value where `feature_timestamp <= t`. This is a temporal join, not a simple equality join.

**Storage cost**: cost = num_features × num_entities × value_size × retention_period. A feature store with 100 features, 10M users, 1KB per value, stored for 90 days ≈ 9 TB.

---

## Code Implementation

```python
"""Minimal feature store with offline/online stores and point-in-time joins."""
from datetime import datetime
import pandas as pd


class FeatureStore:
    def __init__(self):
        self.definitions: dict[str, dict] = {}
        self.offline_store: dict[str, pd.DataFrame] = {}  # feature_name -> DataFrame
        self.online_store: dict[str, dict] = {}            # "entity_id:feature_name" -> value

    def register_feature(self, name: str, entity: str, description: str = ""):
        self.definitions[name] = {"entity": entity, "description": description}
        print(f"Registered feature: {name} (entity={entity})")

    def ingest(self, feature_name: str, df: pd.DataFrame, entity_col: str, ts_col: str):
        """Ingest historical feature values into offline store."""
        self.offline_store[feature_name] = df.sort_values(ts_col)
        # Update online store with latest values
        latest = df.sort_values(ts_col).groupby(entity_col).last().reset_index()
        for _, row in latest.iterrows():
            key = f"{row[entity_col]}:{feature_name}"
            self.online_store[key] = row.to_dict()
        print(f"Ingested {len(df)} rows for {feature_name}")

    def get_historical_features(
        self,
        entity_df: pd.DataFrame,
        feature_names: list[str],
        entity_col: str = "user_id",
        timestamp_col: str = "event_timestamp",
    ) -> pd.DataFrame:
        """Point-in-time join for training data."""
        result = entity_df.copy()
        for fname in feature_names:
            feature_df = self.offline_store[fname]
            # For each row in entity_df, find the latest feature row
            # where feature_timestamp <= event_timestamp
            merged = pd.merge_asof(
                result.sort_values(timestamp_col),
                feature_df.sort_values("feature_timestamp"),
                left_on=timestamp_col,
                right_on="feature_timestamp",
                by=entity_col,
                direction="backward",
            )
            # Keep only the feature value column (not the join columns)
            feature_cols = [c for c in feature_df.columns if c not in [entity_col, "feature_timestamp"]]
            for col in feature_cols:
                result[f"{fname}__{col}"] = merged[col].values
        return result

    def get_online_features(self, entity_id: str, feature_names: list[str]) -> dict:
        """Low-latency lookup for serving."""
        result = {"entity_id": entity_id}
        for fname in feature_names:
            key = f"{entity_id}:{fname}"
            if key in self.online_store:
                result[fname] = self.online_store[key]
            else:
                result[fname] = None
        return result


# Usage
store = FeatureStore()
store.register_feature("purchase_count_7d", entity="user")
store.register_feature("avg_session_duration", entity="user")

# Ingest historical data
features_df = pd.DataFrame({
    "user_id": ["u1", "u1", "u2", "u2"],
    "feature_timestamp": pd.to_datetime(["2024-01-01", "2024-01-15", "2024-01-01", "2024-01-15"]),
    "value": [3, 7, 1, 5],
})
store.ingest("purchase_count_7d", features_df, entity_col="user_id", ts_col="feature_timestamp")

# Training: point-in-time correct features
events = pd.DataFrame({
    "user_id": ["u1", "u2"],
    "event_timestamp": pd.to_datetime(["2024-01-10", "2024-01-20"]),
})
training_data = store.get_historical_features(events, ["purchase_count_7d"])
print(training_data)

# Serving: low-latency lookup
online = store.get_online_features("u1", ["purchase_count_7d", "avg_session_duration"])
print(online)
```

---

## Interview Angle

Feature stores come up when discussing **training-serving skew**, **feature reuse**, or **ML platform design**. Key talking points:

- **Problem**: Features computed differently in training vs. serving lead to silent model degradation.
- **Solution**: A feature store provides a single definition that materializes to both offline (training) and online (serving) stores.
- **Trade-off**: Adds infrastructure complexity. Worth it when you have >5 models, >10 features, or multiple teams sharing features.

---

## Common Follow-Up Questions

1. **When do you NOT need a feature store?** — Small teams with one model, features that are trivially recomputed (e.g., simple aggregates), or when your serving system can run the same transformation code as training.
2. **How do you handle features that are expensive to compute?** — Pre-compute in batch to the offline store, materialize a subset to the online store, and use on-demand computation only for cheap, request-specific features.
3. **How do you handle feature versioning?** — Version feature definitions (not just data). When a definition changes, create a new feature name (e.g., `purchase_count_7d_v2`) rather than overwriting, so existing models are not affected.
4. **What is the difference between a feature store and a data warehouse?** — A data warehouse stores raw and transformed data for analytics. A feature store adds ML-specific capabilities: point-in-time joins, online serving, feature registry, and materialization orchestration.

---

## Common Mistakes

- **Training-serving skew**: Computing features with different code paths for training and serving. The entire point of a feature store is to eliminate this.
- **Ignoring point-in-time joins**: Simply joining on entity ID without timestamp constraints causes data leakage. This is the most common and most dangerous mistake.
- **Over-engineering**: Adding a feature store before you have the scale to justify it. If you have one model and ten features, a well-organized CSV might suffice.
- **Stale online features**: Not materializing to the online store frequently enough. If your model needs features updated hourly but your materialization runs daily, your model is making decisions on stale data.
- **No feature governance**: Allowing anyone to create features with no naming conventions or ownership. Leads to duplicates, inconsistencies, and confusion.

---

## Connections

- **Data Pipelines** feed raw data into the feature store's transformation layer.
- **Data Quality** checks ensure feature values are valid before materialization.
- **Experiment Tracking** records which feature set (version) was used for each experiment.
- **Model Registry** stores metadata linking a model to its required features.
- **Observability** monitors feature freshness, drift, and distribution changes in production.
