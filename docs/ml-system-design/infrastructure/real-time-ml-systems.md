# Real-Time ML Systems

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

```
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
    LOW_LAT[Low Latency<br/>< 10ms] --> SMALL[Small batch size<br/>1 event at a time]
    HIGH_TP[High Throughput<br/>1M events/sec] --> LARGE[Large batch size<br/>1000 events at a time]

    SMALL -.->|"Trade-off"| LARGE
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

1. **How do you test real-time ML systems?** — Replay historical events through the pipeline and compare predictions. Use a shadow mode to run real-time alongside batch.
2. **How do you handle late-arriving events?** — Watermarks in Flink/Spark handle late events. Define a tolerance (e.g., 1 hour) and update features when late events arrive.
3. **When should you use real-time vs. batch features?** — If the feature's value degrades within hours (pricing, fraud), use real-time. If it is stable for days (user demographics), use batch.
4. **How do you debug real-time feature issues?** — Log all feature values with predictions. Compare real-time features against batch recomputation for the same requests.
