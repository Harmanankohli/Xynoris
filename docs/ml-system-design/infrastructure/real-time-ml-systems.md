---
title: Real-Time ML Systems
tags:
  - ml-system-design
  - infrastructure
  - real-time
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Real-Time ML Systems

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Feature Platforms](feature-platforms.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A real-time ML system makes predictions within milliseconds of an event happening — like detecting fraud the instant a credit card is swiped, not an hour later in a batch job. The engineering challenge is that you need features computed in real time (what has this card done in the last 5 minutes?) and a model that can serve predictions fast enough to fit inside a payment transaction's timeout budget. Batch processing is easy; real-time is hard because every component in the pipeline must be low-latency.

```mermaid
sequenceDiagram
    participant E as Event Source
    participant S as Stream Processor
    participant F as Feature Store
    participant M as Model Server
    participant A as Application

    E->>S: User event
    S->>S: Window aggregate
    S->>F: Update feature
    A->>M: Prediction request
    M->>F: Fetch features
    F-->>M: Real-time values
    M->>M: Run inference
    M-->>A: Prediction
```

## Why Real-Time ML

Some ML use cases require predictions within milliseconds, using features derived from events that happened seconds ago:

| Use Case | Latency Requirement | Feature Freshness |
|----------|-------------------|-------------------|
| **Dynamic pricing** | < 100ms | Seconds |
| **Fraud detection** | < 200ms | Seconds |
| **Ad bidding** | < 100ms | Seconds |
| **Content moderation** | < 500ms | Seconds |
| **Real-time recommendations** | < 50ms | Minutes |
| **ETA prediction** | < 200ms | Seconds |

Batch pipelines (running daily) cannot serve these use cases — by the time features are computed, the information is stale.

---

## Stream Processing Engines

### Comparison

| Engine | Latency | Throughput | State Management | Best For |
|--------|---------|------------|-----------------|----------|
| **Kafka Streams** | Sub-ms | High | RocksDB | Simple transforms, Kafka-native |
| **Apache Flink** | Sub-ms | Very high | RocksDB + checkpoints | Complex event processing, exactly-once |
| **Spark Structured Streaming** | ~100ms | Very high | Checkpoints | Batch-streaming unification |
| **Apache Beam** | Varies | Varies | Portable | Portability across engines |

### Kafka Streams

Lightweight, embeddable stream processing:

```java
StreamsBuilder builder = new StreamsBuilder();
KStream<String, Event> events = builder.stream("user-events");

KTable<String, Long> purchaseCounts = events
    .filter((key, event) -> event.getType().equals("purchase"))
    .groupByKey()
    .windowedBy(TimeWindows.ofSizeWithNoGrace(Duration.ofDays(7)))
    .count();

purchaseCounts.toStream().to("user-purchase-counts");
```

**Pros**: No separate cluster needed (runs in your app), exactly-once with Kafka.
**Cons**: Kafka-only, limited for complex event processing.

### Apache Flink

The gold standard for complex stream processing:

```java
DataStream<Event> events = env.addSource(new FlinkKafkaConsumer<>("events", ...));

DataStream<FeatureValue> features = events
    .keyBy(Event::getUserId)
    .window(TumblingEventTimeWindows.of(Time.days(7)))
    .aggregate(new PurchaseCountAggregator());

features.addSink(new FlinkKafkaProducer<>("features", ...));
```

**Pros**: True event-time processing, exactly-once, complex event patterns, SQL support.
**Cons**: Operational complexity, requires dedicated cluster.

### Spark Structured Streaming

Unifies batch and streaming:

```python
events = spark.readStream.format("kafka").option("subscribe", "events").load()

features = events \
    .withWatermark("event_time", "1 hour") \
    .groupBy(window("event_time", "7 days"), "user_id") \
    .agg(count("purchase_id").alias("purchase_count_7d"))

features.writeStream.format("kafka").option("topic", "features").start()
```

**Pros**: Same API as batch Spark, micro-batch for simplicity.
**Cons**: Higher latency than Flink/Kafka Streams (~100ms), not true event-time.

---

## Real-Time Feature Computation

### Windowed Aggregations

The most common real-time feature pattern:

| Window Type | Description | Example |
|-------------|-------------|---------|
| **Tumbling** | Non-overlapping fixed windows | Count purchases per hour |
| **Sliding** | Overlapping fixed windows | Count purchases in last 7 days (updated hourly) |
| **Session** | Variable-length windows | Count actions in current session |
| **Global** | All-time with decay | Exponentially weighted moving average |

### Running Statistics

Maintain statistics incrementally without storing all data:

```python
class RunningStats:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2

    @property
    def variance(self):
        return self.M2 / self.n if self.n > 1 else 0

    @property
    def std(self):
        return self.variance ** 0.5
```

This uses Welford's online algorithm — O(1) memory and time per update.

### Session Features

Track user behavior within a session:

| Feature | Computation |
|---------|-------------|
| **Session duration** | current_time - session_start |
| **Pages viewed** | Count of page events in session |
| **Cart additions** | Count of add-to-cart events |
| **Time since last action** | current_time - last_event_time |
| **Session depth** | Number of unique categories viewed |

---

## Online Learning

Updating model weights as data arrives, without retraining from scratch.

### When to Use Online Learning

| Scenario | Online Learning? | Why |
|----------|-----------------|-----|
| **Distribution shifts rapidly** | Yes | Model must adapt quickly |
| **New items appear constantly** | Yes | Cold-start for new items |
| **Data is too large for batch** | Yes | Cannot retrain on all data |
| **Model is simple (linear, FM)** | Yes | Fast updates |
| **Model is deep neural network** | Usually no | Expensive to update, risk of catastrophic forgetting |

### Online Learning Algorithms

| Algorithm | Type | Complexity |
|-----------|------|------------|
| **Stochastic Gradient Descent** | General | O(d) per update |
| **FTRL-Proximal** | Linear models | O(d), sparse-friendly |
| **Online Bayesian** | Probabilistic | O(d), uncertainty estimates |
| **Bandit algorithms** | Exploration-exploitation | O(K) per decision |

### FTRL-Proximal (Google's Ad Click Prediction)

The algorithm behind Google's real-time ad CTR model:

```text
For each new example (x, y):
    1. Predict: p = sigmoid(w · x)
    2. Compute gradient: g = (p - y) * x
    3. Update weights: w -= learning_rate * g + regularization
```

FTRL maintains per-feature learning rates and produces sparse models.

---

## Event-Driven ML

Predictions triggered by events, not by polling:

```mermaid
graph LR
    EVENT[User Event<br/>add to cart] --> KAFKA[Kafka Topic]
    KAFKA --> ENRICH[Feature Enrichment<br/>windowed agg]
    ENRICH --> PREDICT[Model Prediction<br/>next purchase prob]
    PREDICT --> ACTION[Action<br/>show discount]
    PREDICT --> LOG[Log Prediction<br/>for evaluation]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Event-Driven Architecture

| Component | Purpose | Technology |
|-----------|---------|------------|
| **Event source** | Generate events | Application code, IoT sensors |
| **Event bus** | Distribute events | Kafka, Kinesis, Pub/Sub |
| **Feature enricher** | Add context | Flink, Kafka Streams |
| **Model server** | Make predictions | Triton, TF Serving, custom |
| **Action executor** | Take action | Application code |

---

## Exactly-Once vs. At-Least-Once

| Guarantee | Behavior | Impact on ML |
|-----------|----------|--------------|
| **At-least-once** | May process event multiple time | Duplicate feature updates, inflated counts |
| **Exactly-once** | Process each event exactly once | Correct features, but higher latency |
| **At-most-once** | May lose events | Missing feature updates, undercounts |

### Implications for ML

| Component | Safe with At-Least-Once? | Mitigation |
|-----------|--------------------------|------------|
| **Counting features** | No — double-counts | Idempotent updates, deduplication |
| **Running averages** | No — inflated by duplicates | Idempotent updates with event IDs |
| **Model predictions** | Usually yes — duplicate predictions acceptable | Cache predictions by request ID |
| **Model updates (online)** | No — corrupted gradients | Exactly-once or idempotent updates |

---

## Latency-Throughput Trade-Off

```mermaid
graph LR
    LOW_LAT["Low Latency<br/>&lt; 10ms"] --> SMALL["Small batch size<br/>1 event at a time"]
    HIGH_TP[High Throughput<br/>1M events/sec] --> LARGE[Large batch size<br/>1000 events at a time]

    SMALL -.->|"Trade-off"| LARGE

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Approach | Latency | Throughput | Use Case |
|----------|---------|------------|----------|
| **Event-at-a-time** | Sub-ms | Lower | Fraud detection, real-time pricing |
| **Micro-batch (100ms)** | ~100ms | Higher | Feature computation |
| **Mini-batch (1s)** | ~1s | Highest | Feature materialization |

---

## Company Examples

### Uber — Real-Time Pricing

Uber's pricing engine processes millions of events per minute:
- **Features**: Current supply/demand, traffic, weather, events, historical patterns.
- **Latency**: < 100ms from event to price quote.
- **Engine**: Flink for feature computation, custom model serving for prediction.
- **Scale**: 100M+ events per day, sub-second feature freshness.

### DoorDash — ETA Prediction

DoorDash's ETA system combines real-time and batch features:
- **Real-time**: Current traffic, restaurant queue depth, driver location.
- **Batch**: Historical delivery times, restaurant prep patterns.
- **Architecture**: Kafka → Flink (real-time features) + Spark (batch features) → model serving.
- **Latency**: < 200ms for ETA prediction.

### Twitter — Trending Topics

Twitter's trending system processes the global tweet stream:
- **Features**: Tweet volume per topic, velocity of mentions, geographic spread.
- **Engine**: Custom streaming system processing 500M+ tweets per day.
- **Challenge**: Distinguishing organic trends from coordinated campaigns.

---

## Interview Angle

Real-time ML comes up when discussing **low-latency systems**, **feature freshness**, or **streaming architectures**. Key talking points:

- **Why**: Some use cases need predictions using features from seconds-old events.
- **Stream processing**: Flink for complex processing, Kafka Streams for simple transforms.
- **Feature computation**: Windowed aggregations, running stats, session features.
- **Trade-offs**: Latency vs. throughput, exactly-once vs. at-least-once.
- **Online learning**: For rapidly changing distributions, but limited to simple models.

---

## Common Follow-Up Questions

1. **How do you test real-time ML systems?**

   Replay historical events through the pipeline and compare predictions. Use a shadow mode to run real-time alongside batch.
2. **How do you handle late-arriving events?**

   Watermarks in Flink/Spark handle late events. Define a tolerance (e.g., 1 hour) and update features when late events arrive.
3. **When should you use real-time vs. batch features?**

   If the feature's value degrades within hours (pricing, fraud), use real-time. If it is stable for days (user demographics), use batch.
4. **How do you debug real-time feature issues?**

   Log all feature values with predictions. Compare real-time features against batch recomputation for the same requests.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is Welford&#39;s online algorithm used for in real-time ML?", "options": ["Updating model weights incrementally", "Computing running mean and variance in O(1) memory and time per update, without storing all data", "Detecting data drift in streaming data", "Compressing feature vectors for storage"], "correct": 1, "explanation": "Welford&#39;s online algorithm maintains running statistics (mean, variance) incrementally. Each new data point updates the statistics in O(1) time and O(1) memory, without needing to store the entire history. This is essential for real-time feature computation."}, {"question": "Why is exactly-once processing important for ML feature computation but not for model predictions?", "options": ["Features require exactly-once because duplicate feature updates cause inflated counts and corrupted running averages; duplicate predictions are usually acceptable", "Predictions require exactly-once more than features", "Both require exactly-once equally", "Neither requires exactly-once"], "correct": 0, "explanation": "Counting features and running averages are corrupted by duplicate processing (e.g., double-counted purchases inflate counts). Model predictions can usually tolerate duplicates (a cached prediction returned twice is harmless). This is why exactly-once semantics matter more for features than predictions."}, {"question": "What is the latency-throughput trade-off in stream processing?", "options": ["There is no trade-off — you can always have both", "Smaller batch sizes give lower latency but lower throughput; larger batch sizes give higher throughput but higher per-request latency", "Larger batches always give both lower latency and higher throughput", "Latency and throughput are independent metrics"], "correct": 1, "explanation": "Event-at-a-time processing gives sub-millisecond latency but lower throughput (each event has overhead). Micro-batching (100ms windows) increases throughput by amortizing overhead but adds wait time. The choice depends on whether the use case prioritizes latency (fraud detection) or throughput (feature materialization)."}, {"question": "Which stream processing engine is considered the gold standard for complex event processing?", "options": ["Kafka Streams", "Apache Flink", "Spark Structured Streaming", "Apache Beam"], "correct": 1, "explanation": "Apache Flink is the gold standard for complex stream processing, offering true event-time processing, exactly-once semantics, complex event patterns, and SQL support. Kafka Streams is simpler (embeddable, Kafka-only). Spark Structured Streaming has higher latency (~100ms)."}, {"question": "When should you use online learning vs. batch retraining?", "options": ["Always use online learning for all models", "Use online learning when distributions shift rapidly, new items appear constantly, or data is too large for batch; use batch for deep neural networks", "Always use batch retraining for reliability", "Online learning and batch retraining are interchangeable"], "correct": 1, "explanation": "Online learning is ideal for rapidly changing distributions, cold-start for new items, and simple models (linear, FM). It&#39;s not suitable for deep neural networks due to catastrophic forgetting risk. Batch retraining is better for complex models where stability matters more than adaptation speed."}]'></div>

<div class="flashcard-deck" data-deck-id="real-time-ml-systems" data-cards='[{"front": "What is Welford’s online algorithm used for in real-time ML?", "back": "Computing running mean and variance in O(1) memory and time per update, without storing all data. Essential for real-time feature computation where storing the full history is infeasible."}, {"front": "Why is exactly-once processing important for ML feature computation but not for model predictions?", "back": "Counting features and running averages are corrupted by duplicate processing (double-counted purchases inflate counts). Model predictions can usually tolerate duplicates (a cached prediction returned twice is harmless)."}, {"front": "What is the latency-throughput trade-off in stream processing?", "back": "Smaller batch sizes give lower latency but lower throughput. Larger batch sizes give higher throughput but higher per-event latency. Event-at-a-time is sub-ms for fraud detection; micro-batching (~100ms) is for feature computation."}, {"front": "What are the main stream processing engines and when should you use each?", "back": "Kafka Streams for simple Kafka-native transforms (sub-ms, no separate cluster). Apache Flink for complex event processing (sub-ms, exactly-once, event-time). Spark Structured Streaming for batch-streaming unification (~100ms latency)."}, {"front": "What is the difference between tumbling, sliding, and session windows?", "back": "Tumbling windows are non-overlapping fixed intervals. Sliding windows are overlapping fixed intervals updated periodically. Session windows are variable-length defined by activity gaps - they end after a period of inactivity."}, {"front": "When should you use online learning vs batch retraining?", "back": "Use online learning when distributions shift rapidly, new items appear constantly, or data is too large for batch. Limited to simple models (linear, FM). For deep neural networks, batch retraining is usually preferred to avoid catastrophic forgetting."}]'></div>

