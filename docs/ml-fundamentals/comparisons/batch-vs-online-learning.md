---
title: "Batch vs. Online Learning"
tags:
  - ml-fundamentals
  - comparisons
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Batch vs. Online Learning

## TL;DR

**Batch learning** retrains on the full dataset periodically — simple, well-understood, but stale. **Online learning** updates the model incrementally with each new data point — fresh, but complex and prone to drift. Most production ML uses **mini-batch** approaches: retrain daily/weekly on recent data, with online updates for urgent signals.

???+ eli5 "🧸 Explain Like I'm 5"
    Batch learning is like studying all your flashcards every Sunday night — you're always up to date as of Sunday, but anything that happened Monday through Saturday isn't in your head yet. Online learning is like reading one new card the moment it arrives — always current, but each individual card can shake your memory of everything else if it's weird. Most real systems do something in between: study a fresh stack of recent cards every day.

=== "Batch Learning"

<div class="comparison-table" data-rows='[
  {"Dimension":"Data usage","Batch Learning":"Full dataset each time","Online Learning":"Incremental updates"},
  {"Dimension":"Freshness","Batch Learning":"Hours\u2013days stale","Online Learning":"Real-time"},
  {"Dimension":"Complexity","Batch Learning":"Simple","Online Learning":"Complex (drift, catastrophic forgetting)"},
  {"Dimension":"Infrastructure","Batch Learning":"Scheduled pipelines","Online Learning":"Streaming pipelines"},
  {"Dimension":"Cost","Batch Learning":"Predictable","Online Learning":"Variable (depends on data rate)"},
  {"Dimension":"Best for","Batch Learning":"Stable distributions, periodic retraining","Online Learning":"Rapidly changing signals, real-time adaptation"}
]'></div>

    - **Stable data distributions:** User demographics, product catalogs
    - **Periodic retraining is sufficient:** Daily/weekly model updates
    - **Complex models:** Deep learning, large ensembles — too expensive for online updates
    - **Audit requirements:** Need to reproduce exact training data

=== "Online Learning"

    **Data usage:** Incremental updates per data point
    **Freshness:** Real-time
    **Complexity:** Complex — drift detection, catastrophic forgetting
    **Infrastructure:** Streaming pipelines
    **Cost:** Variable — depends on data rate
    **Best for:** Rapidly changing signals, real-time adaptation

    - **Rapidly changing signals:** Fraud patterns, trending content, market prices
    - **Real-time personalization:** User behavior changes within a session
    - **High data velocity:** Millions of events per second
    - **Cold start:** New users/items need immediate model adaptation

=== "When to Choose"

    Most production systems use **mini-batch**: retrain on recent data (last N days) on a schedule, with online updates for urgent signals.

    ```python
    def retrain_model():
        recent_data = load_data(days=30)
        model = train(recent_data)
        if evaluate(model) > evaluate(current_model):
            deploy(model)
    ```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Most production ML is mini-batch, not pure online
    - Online learning adds significant complexity (drift detection, catastrophic forgetting)
    - Start with batch, move to online only when you have a clear need
    - Infrastructure requirements differ dramatically

**Common question phrasings:**

- "When would you use online learning instead of batch retraining?"
- "How would you handle concept drift in a production model?"
- "Design a system that adapts to changing user behavior in real-time."

## Connections

- **Prerequisite:** [Cross-Validation](../cross-validation.md) — batch evaluation techniques
- **Related:** [Data Engineering for ML](../../ml-system-design/infrastructure/data-engineering-for-ml.md) — pipeline design
- **Related:** [Model Monitoring](../../ml-system-design/model-serving/model-monitoring.md) — detecting drift
- **Next:** [Feature Store Comparison](../../ml-system-design/comparisons/feature-store-comparison.md) — serving features

## Where to go next

- Continue your journey with [Real-Time ML Systems](../../ml-system-design/infrastructure/real-time-ml-systems.md)
- Explore [Data Pipelines & Streaming](../../ml-system-design/data-engineering/data-pipelines.md)
- See [Model Monitoring & Observability](../../ml-system-design/model-serving/model-monitoring.md)

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "When is batch learning preferred over online learning?",
    "options": [
      "Always",
      "When data distributions are stable and periodic retraining is sufficient",
      "Never — online is always better",
      "Only when you have unlimited compute"
    ],
    "correct": 1,
    "explanation": "Batch learning is simpler, more predictable, and sufficient when data distributions are stable and daily/weekly retraining meets freshness requirements."
  },
  {
    "question": "What is the main risk of online learning?",
    "options": [
      "Higher cost",
      "Concept drift and catastrophic forgetting — the model may overfit to recent data",
      "Slower inference",
      "Larger model size"
    ],
    "correct": 1,
    "explanation": "Online models can overfit to recent data (drift) and forget older patterns (catastrophic forgetting), requiring careful monitoring and regularization."
  },
  {
    "question": "What do most production ML systems actually use?",
    "options": [
      "Pure batch learning",
      "Pure online learning",
      "Mini-batch: periodic retraining on recent data with online updates for urgent signals",
      "No retraining — deploy once"
    ],
    "correct": 2,
    "explanation": "Most production systems use mini-batch: retrain on recent data (last N days) on a schedule, with optional online updates for rapidly changing signals."
  },
  {
    "question": "Which scenario requires online learning?",
    "options": [
      "Monthly churn prediction",
      "Real-time fraud detection where fraud patterns change daily",
      "Annual employee attrition model",
      "Static image classification"
    ],
    "correct": 1,
    "explanation": "Fraud detection requires online learning because fraud patterns evolve rapidly — a model trained on last month&#39;s data may miss this week&#39;s new fraud patterns."
  },
  {
    "question": "What infrastructure is required for online learning?",
    "options": [
      "Just a cron job",
      "Streaming pipeline (Kafka), real-time feature store, and model update mechanism",
      "A larger GPU",
      "More training data"
    ],
    "correct": 1,
    "explanation": "Online learning requires streaming data ingestion (Kafka), real-time feature computation, and a mechanism to update model weights without downtime."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="batch-vs-online-learning" data-cards='[
  {"front": "What is the difference between batch learning and online learning?", "back": "Batch learning retrains on the full dataset periodically, keeping the model simple but hours to days stale. Online learning updates incrementally with each new data point, keeping the model fresh but adding complexity and drift risk."},
  {"front": "What do most production ML systems actually use?", "back": "Mini-batch approaches: retrain on recent data on a daily or weekly schedule, with online updates for urgent signals. This balances freshness with stability."},
  {"front": "When would you use online learning instead of batch?", "back": "When signals change rapidly like fraud patterns, trending content, or market prices. Also for high data velocity scenarios and real-time personalization where user behavior changes within a session."},
  {"front": "What is the main risk of online learning?", "back": "Concept drift and catastrophic forgetting. The model may overfit to recent data patterns and forget older but still relevant patterns, requiring careful monitoring and regularization."},
  {"front": "What infrastructure is required for online learning?", "back": "A streaming pipeline with Kafka, a real-time feature store, and a mechanism to update model weights without downtime. This is significantly more complex than batch learning infrastructure."},
  {"front": "When is batch learning preferred over online learning?", "back": "When data distributions are stable and periodic retraining meets freshness requirements. Batch is also preferred for complex models like deep learning that are too expensive for incremental updates."},
  {"front": "What is concept drift and how does it relate to batch versus online learning?", "back": "Concept drift is when the statistical properties of the target variable change over time. Batch learning struggles with drift because the model is stale between retraining cycles. Online learning can adapt but risks overfitting to the latest drift pattern."}
]'></div>

