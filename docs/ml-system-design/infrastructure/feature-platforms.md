---
title: Feature Platforms
tags:
  - ml-system-design
  - infrastructure
  - feature-platforms
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Feature Platforms

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Online-Offline Consistency](online-offline-consistency.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A feature platform is a shared library of computed signals that every model team can reuse: "user's purchase count in the last 30 days," "item's average rating," "time since last login." Without it, each team recomputes the same features differently, wasting engineering time and introducing subtle inconsistencies that cause training-serving skew. The platform computes each feature once, stores it reliably, and serves the identical value to both training pipelines and live prediction requests.

```mermaid
sequenceDiagram
    participant D as Data Engineer
    participant R as Feature Registry
    participant F as Feature Store
    participant T as Training Pipeline
    participant S as Serving System

    D->>R: Define feature spec
    R->>F: Materialize offline
    R->>F: Materialize online
    T->>F: Batch read features
    S->>F: Real-time lookup
    F-->>T: Training dataset
    F-->>S: Live feature values
```

## Why Feature Platforms Exist

Feature platforms (also called feature stores) solve three fundamental problems in production ML:

1. **Training-serving skew** — Features computed differently during training vs. serving cause silent model degradation. A feature platform ensures a single definition materializes to both environments.
2. **Feature reuse** — Without a central registry, teams duplicate feature logic. The ads team and recommendations team both compute `user_purchase_count_7d` with slightly different SQL, leading to inconsistencies.
3. **Standardized computation** — Raw data transforms into features once, with governance, lineage, and quality checks built in.

> A feature platform is the single source of truth for "what does this feature mean, how is it computed, and where does it live?"

---

## Architecture

```mermaid
graph TB
    subgraph "Data Sources"
        DW[Data Warehouse]
        STREAM[Event Stream]
        API[External APIs]
    end

    subgraph "Computation Layer"
        BATCH["Batch: Spark / SQL"]
        STREAMCOMP["Streaming: Flink / Kafka Streams"]
        ONDEMAND["On-Demand: Request-time"]
    end

    subgraph "Feature Platform"
        REGISTRY[Feature Registry<br/>metadata, lineage, ownership]
        OFFLINE[Offline Store<br/>historical values<br/>S3 / BigQuery / Delta]
        ONLINE[Online Store<br/>latest values<br/>Redis / DynamoDB]
        TRANSFORM[Transformation Engine]
    end

    subgraph "Consumers"
        TRAIN[Training Pipeline]
        SERVE[Model Serving]
        EXPLORE[Feature Explorer]
    end

    DW --> BATCH
    STREAM --> STREAMCOMP
    API --> ONDEMAND

    BATCH --> TRANSFORM
    STREAMCOMP --> TRANSFORM
    ONDEMAND --> TRANSFORM

    TRANSFORM --> OFFLINE
    TRANSFORM --> ONLINE
    REGISTRY --> TRANSFORM

    OFFLINE --> TRAIN
    ONLINE --> SERVE
    REGISTRY --> EXPLORE

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Feature Computation Modes

| Mode | Latency | Freshness | Use Case | Engine |
|------|---------|-----------|----------|--------|
| **Batch** | Hours | T+1 | Historical aggregates, user profiles | Spark, SQL on warehouse |
| **Streaming** | Seconds | Near real-time | Running counts, session features | Flink, Kafka Streams, Spark Structured Streaming |
| **On-Demand** | Milliseconds | Instant | Request-specific, cross-entity | Python/Java at request time |

### Batch Computation

Most features start as batch jobs. A daily Spark job computes `user_lifetime_orders` across all users and writes results to both the offline store (full history) and online store (latest snapshot).

### Streaming Computation

For features that need freshness (e.g., `items_in_cart_last_30min`), streaming jobs consume from Kafka topics and maintain windowed aggregations. The streaming job writes directly to the online store.

### On-Demand Computation

Some features are too expensive to pre-compute for every entity. On-demand features are computed at request time from raw inputs. Example: `similarity_between(user_embedding, item_embedding)` requires both vectors at query time.

---

## Feature Registry

The registry is the metadata layer — it does not store feature values, but stores everything *about* features:

| Field | Description | Example |
|-------|-------------|---------|
| **Name** | Unique identifier | `user_purchase_count_7d` |
| **Entity** | What entity this feature describes | `user` |
| **Type** | Data type | `int64`, `float32`, `array[float32]` |
| **Owner** | Team responsible | `growth-team` |
| **Description** | Human-readable meaning | "Count of purchases in last 7 days" |
| **Lineage** | Source tables and transforms | `events → filter → groupby → count` |
| **Freshness SLA** | How often updated | `hourly` |
| **Tags** | Searchable labels | `behavioral`, `high-cardinality` |

### Lineage Tracking

Feature lineage answers: "Where did this feature come from, and what breaks if I change the source?" A lineage graph tracks:

```text
raw_events → filtered_purchases → user_purchase_count_7d → churn_model_v3
```

This is critical for impact analysis when modifying upstream data.

---

## Open-Source Solutions

| Platform | Language | Offline Store | Online Store | Streaming | Key Strength |
|----------|----------|---------------|--------------|-----------|--------------|
| **Feast** | Python | Any (pluggable) | Redis, DynamoDB | Limited | Lightweight, extensible |
| **Hopsworks** | Python/Java | Hudi, Delta | RonDB | Flink | Full-featured, ML-native |
| **Feathr** | Python | Spark-native | Redis | Flink | LinkedIn-origin, Spark-native |

### Feast Architecture

Feast is the most adopted open-source option. Its architecture is intentionally minimal:

- **Provider** — Configures where stores live (local, GCP, AWS).
- **Feature Store** — The central API object. `store.apply()` registers definitions, `store.get_historical_features()` for training, `store.get_online_features()` for serving.
- **Materialization** — A scheduled job that copies data from offline to online store.

Feast's strength is its plugin model — you bring your own offline store, online store, and compute engine.

---

## Managed Solutions

| Platform | Provider | Key Differentiator |
|----------|----------|--------------------|
| **Tecton** | Tecton (ex-Feast founders) | Production-grade, real-time features, enterprise support |
| **SageMaker Feature Store** | AWS | Tight SageMaker integration, auto cataloging |
| **Vertex AI Feature Store** | GCP | BigQuery integration, serverless |
| **Databricks Feature Store** | Databricks | Unity Catalog integration, Spark-native |

### Tecton

Tecton is the most production-focused managed platform. Key capabilities:
- **Declarative feature definitions** in Python that compile to Spark/Flink jobs.
- **Real-time feature serving** with sub-10ms latency.
- **Built-in monitoring** for feature freshness and drift.
- **Point-in-time joins** handled automatically.

### AWS SageMaker Feature Store

Integrated with the broader SageMaker ecosystem:
- **Online store** backed by DynamoDB.
- **Offline store** backed by S3 (Parquet).
- **Feature groups** with automatic Glue catalog registration.
- **Ingestion** from SageMaker Data Wrangler or direct API.

---

## Company Examples

### Uber — Palette

Uber's feature platform Palette manages 100,000+ features across pricing, ETA, matching, and fraud:
- **Architecture**: Centralized registry with per-team computation pipelines.
- **Scale**: Billions of feature values, sub-10ms serving.
- **Key innovation**: Unified feature definitions that work across Spark (batch) and Flink (streaming).

### Airbnb — Zipline

Airbnb's Zipline handles feature computation and serving for search ranking, pricing, and fraud:
- **Declarative SQL** definitions that compile to Spark jobs.
- **Point-in-time correctness** enforced at the framework level.
- **Feature discovery** UI for teams to browse and reuse features.

### Spotify — Jukebox

Spotify's internal feature platform supports recommendation models:
- **Batch and streaming** features for user listening patterns.
- **Feature sharing** across podcast recommendations, music recommendations, and ad targeting.
- **Integration** with their experiment platform for rapid iteration.

---

## Scaling Considerations

### Storage at Scale

| Metric | Small | Medium | Large |
|--------|-------|--------|-------|
| Entities | 1M | 100M | 10B |
| Features per entity | 50 | 200 | 500 |
| Value size | 100B | 100B | 100B |
| **Total storage** | **5 GB** | **2 TB** | **500 TB** |

### Serving Latency Targets

| Percentile | Target | Achieved By |
|------------|--------|-------------|
| p50 | < 2ms | In-memory store, local cache |
| p99 | < 10ms | Replicated store, connection pooling |
| p99.9 | < 25ms | Circuit breakers, fallback to defaults |

### Online Store Choices

| Store | Latency | Throughput | Best For |
|-------|---------|------------|----------|
| **Redis** | Sub-ms | 100K+ ops/s | General purpose, small-medium scale |
| **DynamoDB** | Single-digit ms | Virtually unlimited | AWS-native, auto-scaling |
| **Bigtable** | Single-digit ms | Millions ops/s | GCP-native, massive scale |
| **ScyllaDB** | Sub-ms | 1M+ ops/s | C++ rewrite of Cassandra, ultra-low latency |

---

## Interview Angle

Feature platforms come up when discussing **training-serving skew**, **ML platform design**, or **scaling ML systems**. Key talking points:

- **Problem**: Teams compute features differently for training and serving, causing model degradation in production.
- **Solution**: A feature platform provides a single definition that materializes to both offline (training) and online (serving) stores.
- **Trade-off**: Adds infrastructure complexity. Worth it when you have >5 models, >10 features, or multiple teams sharing features.
- **Scale**: At Uber/Spotify scale, feature platforms manage 100K+ features serving billions of lookups per day at sub-10ms.

---

## Common Follow-Up Questions

1. **When do you NOT need a feature platform?**

   Small teams with one model, features trivially recomputed, or when your serving system runs the same transform code as training.
2. **How do you handle feature versioning?**

   Version feature definitions, not data. When a definition changes, create a new feature name (`purchase_count_7d_v2`) so existing models are unaffected.
3. **Batch vs. streaming — how do you decide?**

   If the feature's business value requires freshness under 1 hour, use streaming. Otherwise, batch is simpler and cheaper.
4. **How do you prevent feature store from becoming a bottleneck?**

   Cache at the serving layer, use read replicas, and design for graceful degradation (serve defaults if store is slow).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary problem that feature platforms (feature stores) solve?", "options": ["Reducing model training time", "Ensuring a single feature definition materializes to both offline (training) and online (serving) stores, preventing training-serving skew", "Automating model deployment", "Reducing data storage costs"], "correct": 1, "explanation": "Feature platforms solve training-serving skew by providing a single feature definition that materializes to both offline store (for training with historical values) and online store (for serving with latest values). Without this, teams compute features differently for training and serving."}, {"question": "What are the three feature computation modes in a feature platform?", "options": ["Small, medium, and large batch", "Batch (hours), streaming (seconds), and on-demand (milliseconds)", "Training, validation, and test modes", "Primary, secondary, and tertiary"], "correct": 1, "explanation": "Batch mode (Spark/SQL) provides T+1 features like user profiles. Streaming mode (Flink/Kafka Streams) provides near real-time features like running counts. On-demand mode computes features at request time for expensive cross-entity features like similarity scores."}, {"question": "When should you NOT invest in a feature platform?", "options": ["When you have more than 5 models", "Small teams with one model, features trivially recomputed, or when serving runs the same transform code as training", "When you need real-time features", "When you have multiple data sources"], "correct": 1, "explanation": "Feature platforms add infrastructure complexity. They&#39;re worth it when you have >5 models, >10 features, or multiple teams sharing features. For small teams with one model where the same code runs for both training and serving, the overhead isn&#39;t justified."}, {"question": "What is feature lineage and why is it critical?", "options": ["The order in which features are computed", "Tracking source tables and transforms to answer \\\"what breaks if I change the source?\\\" for impact analysis", "The history of feature values over time", "The relationship between features and model accuracy"], "correct": 1, "explanation": "Feature lineage tracks the full chain from raw data sources through transforms to the features consumed by models. When modifying upstream data, lineage shows which models and deployments are affected — critical for impact analysis and preventing unintended breakage."}, {"question": "What serving latency target should a feature platform achieve at p99?", "options": ["< 100ms", "< 50ms", "< 10ms", "< 1ms"], "correct": 2, "explanation": "The p99 target is under 10ms, achieved through replicated stores and connection pooling. p50 should be under 2ms using in-memory stores and local cache. p99.9 should be under 25ms with circuit breakers and fallback to defaults."}]'></div>

<div class="flashcard-deck" data-deck-id="feature-platforms" data-cards='[{"front": "What is the primary problem that feature platforms solve?", "back": "Training-serving skew - ensuring a single feature definition materializes to both the offline store (for training with historical values) and online store (for serving with latest values), preventing silent model degradation."}, {"front": "What are the three feature computation modes in a feature platform?", "back": "Batch mode (Spark/SQL, T+1 freshness, for user profiles), streaming mode (Flink/Kafka Streams, seconds latency, for running counts), and on-demand mode (milliseconds, request-time computation for cross-entity features like similarity scores)."}, {"front": "When should you NOT invest in a feature platform?", "back": "Small teams with one model, features trivially recomputed, or when your serving system runs the same transform code as training. Feature platforms add infrastructure complexity that isn’t justified at small scale."}, {"front": "What is feature lineage and why is it critical?", "back": "Feature lineage tracks the source-to-feature chain (e.g., raw_events -> filtered_purchases -> user_purchase_count_7d -> churn_model_v3). It enables impact analysis when modifying upstream data."}, {"front": "What serving latency targets should a feature platform meet?", "back": "p50 < 2ms (achieved by in-memory store, local cache), p99 < 10ms (replicated store, connection pooling), p99.9 < 25ms (circuit breakers, fallback to defaults)."}, {"front": "How do you handle feature versioning?", "back": "Version feature definitions, not data. When a definition changes, create a new feature name (purchase_count_7d_v2) so existing models using the old definition are unaffected."}]'></div>

