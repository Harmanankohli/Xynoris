# Sentiment Analysis Systems

> **Problem**: Design a system to analyze customer sentiment from reviews, support tickets, social media posts, and surveys — providing real-time brand monitoring, aspect-level sentiment breakdowns, and trend analysis.

## Requirements

### Functional
- Classify sentiment as positive / negative / neutral (and optionally fine-grained: 1-5 scale)
- Aspect-based sentiment: extract sentiment per product feature (e.g., "battery life: negative", "screen: positive")
- Aggregate sentiment across channels (reviews, Twitter/X, support tickets, surveys)
- Real-time streaming sentiment for brand monitoring dashboards
- Trend detection: flag sudden sentiment shifts (potential PR crisis)

### Non-Functional
- **Scale**: 10M+ posts/day across all channels
- **Latency**: < 500ms for real-time classification; batch aggregation every 15 min
- **Accuracy**: Macro-F1 > 0.88 for 3-class sentiment; aspect F1 > 0.82
- **Multilingual**: Support top 10 languages covering 90% of global traffic
- **Availability**: 99.9% uptime for real-time pipeline

## Architecture Overview

```mermaid
flowchart TB
    subgraph Data Sources
        A1[Product Reviews<br/>Amazon, App Store]
        A2[Social Media<br/>Twitter/X, Reddit, TikTok]
        A3[Support Tickets<br/>Zendesk, Freshdesk]
        A4[Surveys<br/>NPS, CSAT, Custom]
    end

    subgraph Ingestion
        B[Stream Ingestion<br/>Kafka / Kinesis]
    end

    A1 & A2 & A3 & A4 --> B

    subgraph Processing
        B --> C[Language Detection<br/>& Routing]
        C --> D[Sentiment Classifier<br/>fine-tuned model / LLM]
        C --> E[Aspect Extractor<br/>ABSA model]
        D --> F[Sentiment Aggregator]
        E --> F
    end

    subgraph Storage & Serving
        F --> G[Time-Series DB<br/>InfluxDB / TimescaleDB]
        F --> H[Elasticsearch<br/>full-text search]
        G --> I[Dashboard<br/>Grafana / Looker]
        H --> J[Alert Engine<br/>anomaly detection]
    end

    subgraph Feedback
        I --> K[Analyst Review]
        K --> L[Label Corrections]
        L --> M[Model Retraining]
    end
```

## Aspect-Based Sentiment Analysis (ABSA)

### What Is ABSA?

Standard sentiment gives one score per document. ABSA decomposes it:

```
Input: "The camera quality is amazing but the battery dies too fast."

Output:
  camera quality  →  POSITIVE (0.95)
  battery life    →  NEGATIVE (0.91)
  overall         →  MIXED (0.55)
```

### ABSA Approaches

| Approach | How It Works | Pros | Cons |
|----------|-------------|------|------|
| Pipeline (extract → classify) | Extract aspects first, then classify sentiment per aspect | Modular, debuggable | Error propagation between stages |
| End-to-end model | Single model predicts (aspect, sentiment) pairs | Better joint learning | Harder to debug, needs more data |
| LLM prompting | "List aspects and their sentiment: {text}" | Zero-shot, flexible | Expensive, slow, harder to control |
| Span-based | Enumerate spans, classify aspect + sentiment jointly | Handles implicit aspects | O(n²) complexity |

### Aspect Taxonomy Design

```
E-commerce Product:
├── Quality
│   ├── Build quality
│   ├── Material quality
│   └── Durability
├── Performance
│   ├── Speed
│   ├── Battery life
│   └── Reliability
├── Design
│   ├── Aesthetics
│   ├── Size/Weight
│   └── Color options
├── Value
│   ├── Price
│   └── Value for money
└── Service
    ├── Shipping
    ├── Customer support
    └── Return process
```

**Interview tip**: The taxonomy design is a product decision, not an ML decision. Show that you'd collaborate with product/analytics teams to define the right granularity — too fine and you have sparse data, too coarse and you lose actionable insights.

## Multi-Channel Processing

### Channel-Specific Challenges

| Channel | Characteristics | Challenges | Preprocessing |
|---------|----------------|------------|---------------|
| Product reviews | Long-form, structured (star rating) | Sarcasm, comparative reviews | Paragraph segmentation, rating alignment |
| Social media | Short, informal, hashtags, emojis | Slang, irony, context-dependent | Emoji handling, mention/hashtag normalization |
| Support tickets | Problem-focused, mixed sentiment | Urgency vs sentiment confusion | Template removal, signature stripping |
| Surveys | Structured, scale-based | Response bias, acquiescence bias | Scale normalization across respondents |

### Cross-Channel Normalization

Different channels have different sentiment baselines:
- App Store reviews skew heavily negative (people review when unhappy)
- Social media skews positive (brands get more engagement on positive content)
- Support tickets are almost always negative by nature

```
Normalization: z-score per channel
normalized_score = (raw_score - channel_mean) / channel_std
```

This makes cross-channel aggregation meaningful.

## Real-Time Brand Monitoring

### Anomaly Detection

```mermaid
flowchart LR
    A[Sentiment Time Series<br/>15-min windows] --> B[Statistical Baseline<br/>7-day rolling mean ± 3σ]
    B --> C{Anomaly?}
    C -->|Yes| D[Alert Engine]
    D --> E[Root Cause Analysis<br/>top negative aspects, trending keywords]
    E --> F[Notification<br/>Slack, PagerDuty, email]
    C -->|No| G[Dashboard Update]
```

### Crisis Detection Pipeline

| Signal | Threshold | Action |
|--------|-----------|--------|
| Negative sentiment spike | > 2σ above baseline | Flag for review |
| Negative + volume spike | > 3σ both metrics | Auto-alert PR team |
| Specific aspect crash | Single aspect drops > 40% | Escalate to product team |
| Viral negative post | Engagement > 10x normal | Immediate human triage |

## LLM vs Fine-Tuned Classifiers

| Dimension | Fine-Tuned Classifier | LLM (GPT-4 / Claude) |
|-----------|----------------------|----------------------|
| Latency | 5-20ms per document | 500-2000ms per document |
| Cost | $0.0001/doc (GPU amortized) | $0.01-0.05/doc (API) |
| Accuracy (in-domain) | F1 ~0.90-0.93 | F1 ~0.88-0.92 |
| Accuracy (new domain) | Needs retraining | Zero-shot transfer |
| Aspect extraction | Requires separate model | Single prompt handles both |
| Explainability | Attention visualization | Natural language reasoning |

**Recommended strategy**:
- **High-volume, stable domains** (product reviews): Fine-tuned classifier
- **Low-volume, exploratory** (new market research): LLM few-shot
- **Hybrid**: Fine-tuned for classification, LLM for aspect extraction and explanation generation

## Multilingual Sentiment

### Architecture Options

| Approach | Description | Trade-off |
|----------|-------------|-----------|
| Per-language models | Separate model per language | Best accuracy per language, maintenance burden |
| Multilingual model | XLM-R / mBERT fine-tuned on multilingual data | Good cross-lingual transfer, slight accuracy drop |
| Translation + English model | Translate to English first, then classify | Simpler pipeline, translation errors compound |
| LLM multilingual | Single LLM handles all languages | Best flexibility, highest cost |

### Language-Specific Challenges

| Language | Challenge | Example |
|----------|-----------|---------|
| Japanese | Politeness levels mask true sentiment | "It's acceptable" (polite negative) |
| Arabic | Dialectal variation, right-to-left | MSA vs dialect sentiment differs |
| German | Compound words, negation scope | "nicht schlecht" (not bad = positive) |
| Chinese | Sarcasm markers, character-level nuance | 666 (positive internet slang) |

## Evaluation

### Metrics

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| Macro-F1 (3-class) | Overall classification quality | > 0.88 |
| Aspect F1 | Aspect extraction + sentiment correctness | > 0.82 |
| Mean Absolute Error | Fine-grained scale prediction | < 0.8 (on 1-5 scale) |
| Latency P99 | Real-time pipeline speed | < 500ms |
| Agreement with humans | Human evaluation on 500-sample set | Cohen's κ > 0.75 |

### Common Error Patterns

| Error | Example | Mitigation |
|-------|---------|------------|
| Sarcasm | "Great, another update that breaks things" | Sarcasm detection pre-classifier, context features |
| Negation scope | "I don't think the battery is great" | Negation-aware models, dependency parsing |
| Comparative | "Better than last year but worse than X" | Comparative sentiment separate task |
| Mixed sentiment | "Love the design, hate the price" | ABSA handles this; flat classification fails |

## Interview Tips

1. **Don't start with the model — start with the taxonomy**: 3-class? 5-class? Aspect-based? This depends on the business use case (PR monitoring vs product feedback vs customer support routing).

2. **Address cross-channel aggregation early**: It's the hardest part. Different channels have different baselines — explain how you'd normalize.

3. **Mention real-time vs batch**: Most candidates only design batch. Show awareness that brand monitoring needs streaming, while historical analysis needs batch.

4. **ABSA is the differentiator**: Standard sentiment is table stakes. Aspect-based is where interviewers push — it shows you understand production nuance.

5. **Don't ignore the alerting layer**: The business value is in detecting sentiment shifts, not just classifying individual posts. Design the anomaly detection and escalation pipeline.

6. **Quantify the trade-offs**: Fine-tuned model at $0.0001/doc vs LLM at $0.01/doc — at 10M docs/day, that's $1K vs $100K/day. Cost matters at scale.

7. **Human-in-the-loop**: Propose a sampling strategy for human review (e.g., review 5% of low-confidence predictions, 100% of flagged crisis signals).
