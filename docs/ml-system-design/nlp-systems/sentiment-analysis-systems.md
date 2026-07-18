---
title: "Sentiment Analysis Systems"
tags:
  - ml-system-design
  - nlp-systems
  - sentiment-analysis
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Sentiment Analysis Systems

> **Problem**: Design a system to analyze customer sentiment from reviews, support tickets, social media posts, and surveys — providing real-time brand monitoring, aspect-level sentiment breakdowns, and trend analysis.

???+ eli5 "🧸 Explain Like I'm 5"
    Sentiment analysis reads customer reviews and automatically classifies them as positive, negative, or neutral — and ideally drills down to which specific aspect they're unhappy about ("the battery life is terrible but the screen is beautiful"). At scale, this gives a product team a real-time pulse on customer satisfaction without reading millions of reviews manually. The engineering challenge is handling sarcasm, ambiguity, and the fact that sentiment is often expressed in subtle ways that confuse simple models.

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
        B --> C["Language Detection<br/>& Routing"]
        C --> D[Sentiment Classifier<br/>fine-tuned model / LLM]
        C --> E[Aspect Extractor<br/>ABSA model]
        D --> F[Sentiment Aggregator]
        E --> F
    end

    subgraph "Storage & Serving"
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

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Aspect-Based Sentiment Analysis (ABSA)

### What Is ABSA?

Standard sentiment gives one score per document. ABSA decomposes it:

```text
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

```text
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

```text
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

linkStyle default stroke:#888,stroke-width:1.5px;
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is Aspect-Based Sentiment Analysis (ABSA) and why is it more valuable than flat sentiment?", "options": ["ABSA is faster than flat sentiment", "ABSA decomposes sentiment per product feature (e.g., \\\"camera quality: positive, battery life: negative\\\") — flat sentiment gives one score that hides mixed opinions", "ABSA is simpler to implement", "ABSA and flat sentiment produce the same output"], "correct": 1, "explanation": "ABSA extracts sentiment per aspect: \\\"The camera is amazing but the battery dies too fast\\\" gives camera→POSITIVE, battery→NEGATIVE. Flat sentiment would give MIXED, losing actionable insights. ABSA enables targeted product improvements."}, {"question": "Why must cross-channel sentiment be normalized before aggregation?", "options": ["Normalization is not necessary", "Different channels have different baselines — App Store reviews skew negative, social media skews positive, support tickets are inherently negative — raw aggregation is meaningless", "Normalization improves model accuracy", "Normalization reduces data volume"], "correct": 1, "explanation": "Without normalization, a \\\"neutral\\\" App Store review (rare) is treated the same as a \\\"neutral\\\" social media post (common). Z-score normalization per channel (normalized = (raw - channel_mean) / channel_std) makes cross-channel aggregation meaningful by accounting for different sentiment baselines."}, {"question": "What is the cost difference between fine-tuned classifiers and LLMs for sentiment analysis at scale?", "options": ["They cost the same", "Fine-tuned: ~$0.0001/doc; LLM: ~$0.01-0.05/doc — at 10M docs/day, that&#39;s $1K vs $100K/day", "LLMs are always cheaper", "Fine-tuned models are always more expensive"], "correct": 1, "explanation": "At 10M docs/day: fine-tuned classifier costs ~$1K/day (GPU amortized), LLM costs ~$100K/day (API). This 100x cost difference makes fine-tuned models essential for high-volume production. Use LLMs for low-volume exploratory tasks or new domains where labeled data is scarce."}, {"question": "What signals should trigger a PR crisis alert?", "options": ["Any negative sentiment", "Negative sentiment spike > 2σ above baseline, combined negative + volume spike > 3σ, single aspect crash > 40%, or viral negative post with engagement > 10x normal", "Only when sentiment drops below 0", "A single negative review"], "correct": 1, "explanation": "Crisis detection uses multiple signals: sentiment spike alone might be noise, but combined with volume spike (> 3σ both) indicates real crisis. Aspect crashes (> 40% drop in one feature) suggest product failure. Viral posts (> 10x engagement) need immediate human triage."}, {"question": "Why should taxonomy design for ABSA be a product decision, not just an ML decision?", "options": ["ML teams can&#39;t design taxonomies", "Too fine granularity creates sparse data per aspect; too coarse loses actionable insights — the right balance depends on the business use case (PR monitoring vs product feedback vs support routing)", "Taxonomy design doesn&#39;t affect model performance", "Product teams don&#39;t need to be involved"], "correct": 1, "explanation": "Taxonomy granularity directly impacts model performance: too fine (100 aspects) means sparse training data per aspect; too coarse (3 aspects) loses actionable insights. Product teams understand what breakdowns are actionable — \\\"battery life\\\" matters for product feedback but not PR monitoring."}]'></div>

<div class="flashcard-deck" data-deck-id="sentiment-analysis-systems" data-cards='[{"front": "What is aspect-based sentiment analysis?", "back": "Beyond overall positive/negative classification, aspect-based sentiment identifies sentiment toward specific aspects: 'The battery life is terrible but the screen is beautiful' = battery:negative, screen:positive."}, {"front": "What is the pipeline architecture for sentiment analysis at scale?", "back": "Text preprocessing -> Aspect extraction (NER for product features) -> Aspect-level sentiment classification (per-aspect positive/negative/neutral) -> Aggregation (overall sentiment by aspect across all reviews)."}, {"front": "How does sentiment analysis handle sarcasm and irony?", "back": "Transformers with large context windows capture sarcasm cues (contrast between stated and implied meaning). Multi-modal signals (emojis, punctuation, capitalization) provide additional context. Accuracy remains below human level."}, {"front": "What is the challenge of domain adaptation in sentiment analysis?", "back": "A sentiment model trained on movie reviews fails on financial news because sentiment expressions differ. Domain-specific fine-tuning with labeled data from the target domain is typically required."}, {"front": "How does real-time brand monitoring work at scale?", "back": "Social media posts are ingested via streaming APIs, classified for brand relevance, analyzed for sentiment, and aggregated into dashboards. Alerting triggers on sudden sentiment shifts or volume spikes."}, {"front": "What evaluation challenges exist for sentiment analysis?", "back": "Gold standard labels are subjective (one person's positive is another's neutral). Inter-annotator agreement is often low. Evaluation uses macro-F1 across classes, with confusion analysis for systematic misclassifications."}, {"front": "How does the system handle multilingual sentiment analysis?", "back": "Multilingual models (XLM-R, mBERT) provide cross-lingual transfer. For low-resource languages, machine translation plus monolingual analysis provides a practical baseline. Language-specific models outperform multilingual for high-resource languages."}]'></div>
