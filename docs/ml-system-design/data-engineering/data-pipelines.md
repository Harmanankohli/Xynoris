# Data Pipelines

## TL;DR

Data pipelines are automated workflows that ingest, transform, and deliver data from source systems to downstream consumers (training jobs, feature stores, serving systems). They are the circulatory system of any ML platform — without reliable pipelines, models starve or train on stale, corrupted data.

---

## Intuition

**Analogy: A water treatment plant.** Raw water (data) comes from rivers and reservoirs (source systems). It passes through filtration, chemical treatment, and quality checks (transformation stages) before being pumped to homes (ML consumers). If any stage breaks, people get dirty water — or no water at all. A data pipeline applies the same principle: raw data enters, gets cleaned and shaped, and is delivered reliably to where it is needed.

---

## How It Works

### Pipeline Architecture Patterns

**Batch pipelines** run on a schedule (hourly, daily). They process accumulated data in chunks. Use when latency requirements are relaxed (> minutes) and data volumes are large. Examples: nightly feature recomputation, weekly model retraining.

**Stream pipelines** process data event-by-event as it arrives. Use when latency requirements are tight (< seconds) and data is naturally event-driven. Examples: real-time feature updates, live anomaly detection triggers.

**Lambda architecture** combines both: a batch layer provides accurate historical views while a speed layer provides low-latency recent data. Complex to maintain — most teams now prefer a single paradigm.

**Kappa architecture** uses a single stream for everything. Reprocessing means replaying the log (e.g., Kafka). Simpler than Lambda but requires a durable, replayable event log.

### Core Components

1. **Ingestion** — Pulls data from sources (databases, APIs, event streams, file systems). CDC (Change Data Capture) captures row-level changes from databases without full table scans.

2. **Transformation** — Applies business logic: cleaning, joining, aggregating, encoding. Frameworks like Apache Beam, Spark, and dbt provide declarative transformation layers.

3. **Orchestration** — Schedules and sequences tasks, handles retries, manages dependencies. Airflow, Dagster, Prefect, and Mage are common choices.

4. **Validation** — Checks data against expectations (schema, ranges, freshness, row counts). Great Expectations, Pandera, or custom checks integrated into the orchestration layer.

5. **Storage** — Writes to the destination: data lake (S3, GCS), data warehouse (BigQuery, Snowflake), feature store, or serving layer.

### Idempotency

A pipeline step is idempotent if running it twice produces the same result as running it once. This is critical for reliability — if a step fails mid-execution, you re-run it without duplicating data. Achieve idempotency by: writing to partitioned paths (overwrite the partition), using merge/upsert instead of append, and tracking processed offsets in stream pipelines.

### Backfill

When a pipeline definition changes (new feature, fixed bug), you need to reprocess historical data. Design pipelines to support backfills: partition inputs by date, parameterize the pipeline with a date range, and write outputs to versioned or date-partitioned locations.

### Data Lineage

Track where data came from and how it was transformed. Lineage enables debugging (which upstream change broke this feature?), compliance (can we trace this prediction back to raw data?), and impact analysis (what breaks if we change this table?).

---

## Key Equations

**Throughput**: records/second = total records / processing time

**Latency** (stream): end-to-end latency = ingestion latency + processing latency + delivery latency

**SLA calculation**: SLA = (successful runs / total runs) × 100%. A 99.9% SLA allows ~8.7 hours of downtime per year.

---

## Code Implementation

```python
"""Minimal batch pipeline with orchestration, validation, and idempotent writes."""
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd


class PipelineStep:
    def __init__(self, name: str):
        self.name = name

    def run(self, context: dict) -> dict:
        raise NotImplementedError


class IngestStep(PipelineStep):
    def __init__(self, source_path: str):
        super().__init__("ingest")
        self.source_path = source_path

    def run(self, context: dict) -> dict:
        df = pd.read_csv(self.source_path)
        context["raw_df"] = df
        print(f"[{self.name}] Ingested {len(df)} rows")
        return context


class ValidateStep(PipelineStep):
    def __init__(self, required_cols: list, max_null_pct: float = 0.05):
        super().__init__("validate")
        self.required_cols = required_cols
        self.max_null_pct = max_null_pct

    def run(self, context: dict) -> dict:
        df = context["raw_df"]
        missing = [c for c in self.required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        for col in self.required_cols:
            null_pct = df[col].isna().mean()
            if null_pct > self.max_null_pct:
                raise ValueError(f"{col} has {null_pct:.1%} nulls (max {self.max_null_pct:.1%})")
        print(f"[{self.name}] Validation passed")
        return context


class TransformStep(PipelineStep):
    def __init__(self):
        super().__init__("transform")

    def run(self, context: dict) -> dict:
        df = context["raw_df"].copy()
        df = df.dropna(subset=["user_id", "event_type"])
        df["event_date"] = pd.to_datetime(df["timestamp"]).dt.date
        df["processed_at"] = datetime.utcnow().isoformat()
        context["transformed_df"] = df
        print(f"[{self.name}] Transformed {len(df)} rows")
        return context


class LoadStep(PipelineStep):
    """Idempotent load — overwrites date partition."""

    def __init__(self, output_dir: str):
        super().__init__("load")
        self.output_dir = Path(output_dir)

    def run(self, context: dict) -> dict:
        df = context["transformed_df"]
        for date, group in df.groupby("event_date"):
            partition_dir = self.output_dir / f"dt={date}"
            partition_dir.mkdir(parents=True, exist_ok=True)
            out_path = partition_dir / "data.parquet"
            group.to_parquet(out_path, index=False)
            print(f"[{self.name}] Wrote {len(group)} rows to {out_path}")
        return context


class Pipeline:
    def __init__(self, steps: list[PipelineStep]):
        self.steps = steps

    def execute(self, context: dict | None = None) -> dict:
        ctx = context or {}
        for step in self.steps:
            print(f"--- Running step: {step.name} ---")
            ctx = step.run(ctx)
        print("=== Pipeline complete ===")
        return ctx


# Usage
pipeline = Pipeline([
    IngestStep("events.csv"),
    ValidateStep(required_cols=["user_id", "event_type", "timestamp"]),
    TransformStep(),
    LoadStep("output/feature_events/"),
])

pipeline.execute()
```

---

## Interview Angle

Interviewers test your understanding of **reliability**, **scalability**, and **trade-offs**. Expect questions like:

- "How would you design a pipeline that processes 10 TB of clickstream data daily?"
- "A pipeline step is failing intermittently. How do you debug and fix it?"
- "How do you handle schema evolution in upstream data?"

Frame your answer around: source → ingest → transform → validate → store → consume. Identify latency requirements (batch vs. stream), reliability requirements (idempotency, retries, monitoring), and scale requirements (partitioning, distributed processing).

---

## Common Follow-Up Questions

1. **How do you handle late-arriving data?** — Use watermarks in streaming (drop data older than threshold) or reprocess windows in batch (set a lookback period).
2. **How do you test data pipelines?** — Unit test transforms on small fixtures, integration test with sample data in a staging environment, and add data validation checks in production.
3. **How do you choose between Airflow and Dagster?** — Airflow is mature and widely adopted; Dagster offers software-defined assets and better local development. Dagster treats data assets as first-class citizens, while Airflow focuses on task orchestration.
4. **What happens if a pipeline step takes 10x longer than expected?** — Profile the step (data skew? bad join?), add timeouts and alerts, and consider breaking it into smaller parallel tasks.

---

## Common Mistakes

- **No idempotency**: Running a pipeline twice creates duplicate data. Always design for re-runnability.
- **Monolithic pipelines**: One giant DAG that is hard to debug. Break into small, composable steps with clear contracts.
- **No validation**: Garbage flows downstream silently. Add schema and statistical checks at every stage boundary.
- **Ignoring backfills**: If you can't reprocess historical data, you can't fix bugs or add features retroactively.
- **Tight coupling**: Pipeline logic embedded in a specific orchestrator. Keep transformation logic in portable functions; the orchestrator should only define execution order.

---

## Connections

- **Feature Stores** consume pipeline outputs — pipelines often write to the offline store of a feature store.
- **Data Quality** checks are embedded within pipelines as validation steps.
- **Experiment Tracking** depends on pipelines to produce consistent training datasets.
- **CI/CD for ML** triggers pipeline runs as part of the ML release process.
- **Observability** monitors pipeline health (latency, error rates, data freshness).
