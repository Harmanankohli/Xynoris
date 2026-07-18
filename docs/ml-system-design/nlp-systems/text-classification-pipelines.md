---
title: "Text Classification Pipelines"
tags:
  - ml-system-design
  - nlp-systems
  - text-classification
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Text Classification Pipelines

> **Problem**: Design a system to automatically categorize support tickets, emails, and documents into a hierarchical taxonomy — handling intent detection, multi-label classification, active learning, and evolving categories in production.

???+ eli5 "🧸 Explain Like I'm 5"
    Text classification reads an incoming support ticket and automatically routes it to the right team: "my order hasn't arrived" → Order Tracking, "I was charged twice" → Billing. At scale, this replaces a team of humans reading every ticket and assigning it manually. The production challenge is that categories evolve — a new product launches and suddenly there's a new ticket type the model has never seen. You need active learning to continuously update the model with labeled examples of new categories.

## Requirements

### Functional
- Classify incoming text into a hierarchical taxonomy (L1 → L2 → L3 categories)
- Support multi-label classification (a ticket can belong to multiple categories)
- Intent detection for routing (billing question, technical issue, feature request)
- Confidence scores for downstream routing decisions
- Handle taxonomy evolution (new categories, merged categories)

### Non-Functional
- **Scale**: 5M+ documents/day
- **Latency**: < 100ms for real-time classification (support ticket routing)
- **Accuracy**: Weighted-F1 > 0.90 at L1; > 0.85 at L2
- **Taxonomy size**: 50 L1 categories, 300 L2 categories, 1000+ L3 categories
- **New category time-to-support**: < 1 week from taxonomy change to production model

## Architecture Overview

```mermaid
flowchart TB
    subgraph Input
        A[Support Tickets] --> B[API Gateway]
        C[Emails] --> B
        D[Documents] --> B
    end

    subgraph Classification Pipeline
        B --> E[Preprocessor<br/>language detect, clean, segment]
        E --> F[Hierarchical Classifier]
        F --> G[L1 Classifier<br/>coarse categories]
        G --> H[L2 Classifier<br/>routed by L1 prediction]
        H --> I[L3 Classifier<br/>routed by L2 prediction]
        I --> J[Multi-Label Aggregator]
    end

    subgraph "Confidence & Routing"
        J --> K{Confidence<br/>≥ threshold?}
        K -->|Yes| L[Auto-Route<br/>to team/queue]
        K -->|No| M[Human Review Queue]
        M --> N[Agent Labeling]
        N --> O[Active Learning Pool]
    end

    subgraph Taxonomy Management
        P[Taxonomy Editor<br/>Admin UI] --> Q[Taxonomy Registry<br/>versioned JSON]
        Q --> F
    end

    subgraph Monitoring
        F --> R[Drift Detector<br/>PSI, distribution shift]
        R --> S[Alert on Drift]
        O --> T[Retraining Pipeline]
        T --> F
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Hierarchical Classification

### Why Hierarchical?

Flat classification with 1000+ classes has problems:
- Class imbalance: some categories have 100K examples, others have 50
- Confusion between similar fine-grained categories
- Hard to maintain and retrain

Hierarchical approach:
1. **L1 classifier**: 50 coarse categories (high accuracy, fast)
2. **L2 classifier per L1**: Each handles 5-10 subcategories (specialized)
3. **L3 classifier per L2**: Fine-grained, often rule-augmented

### Architecture Options

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| Local classifiers | Separate model per level | Easy to maintain, independent updates | Error propagation, no global optimization |
| Global classifier | Single model predicts full path | Joint optimization | Complex, hard to debug |
| Local + correction | Local classifiers + error correction model | Balances accuracy and modularity | More infrastructure |
| LLM-based | Prompt with taxonomy, parse structured output | Zero-shot taxonomy changes | Expensive, slower, harder to control |

**Interview tip**: Local classifiers are the production default. Global classifiers look better on paper but are a maintenance nightmare. Mention error propagation as the key risk of local classifiers and propose confidence calibration as mitigation.

### Label Taxonomy Design

| Principle | Description | Example |
|-----------|-------------|---------|
| Mutually exclusive (per level) | Each text maps to exactly one category at each level | A ticket is either "billing" or "technical", not both |
| Exhaustive | Every text has a valid category | Add "other" catch-all with human review |
| Balanced granularity | Similar volume per leaf category | Don't have "password reset" and "infrastructure" at same level |
| Stable over time | Minimize churn | Deprecate categories gradually, don't delete |

## Multi-Label Classification

Some documents genuinely belong to multiple categories:

```text
Input: "I was charged twice for my subscription and the app keeps crashing"

Labels:
  - Billing > Duplicate Charge (confidence: 0.94)
  - Technical > App Crash (confidence: 0.91)
```

### Multi-Label Approaches

| Approach | How It Works | When to Use |
|----------|-------------|-------------|
| Binary relevance | Independent binary classifier per label | Simple, fast, good baseline |
| Classifier chains | Predict labels sequentially, each sees previous predictions | Captures label correlations |
| Label powerset | Treat each label combination as a class | Small label space, strong correlations |
| Threshold tuning | Single model, tune per-label thresholds | Most practical in production |

### Threshold Optimization

```python
# Per-label threshold tuning (production pattern)
for label in all_labels:
    precisions, recalls, thresholds = precision_recall_curve(y_true[label], y_pred[label])
    # Optimize for F1 (or custom business metric)
    best_threshold = thresholds[argmax(2 * precisions * recalls / (precisions + recalls))]
    thresholds[label] = best_threshold
```

## Intent Detection

### Intent vs Category

| Dimension | Category | Intent |
|-----------|----------|--------|
| What | What the document is about | What the user wants to happen |
| Example | "Billing" | "Request refund" |
| Use case | Analytics, reporting | Routing, automation |
| Granularity | Hierarchical taxonomy | Flat list of actions |

### Common Intents for Support

| Intent | Example | Automated Action |
|--------|---------|-----------------|
| QUESTION | "How do I reset my password?" | Search KB, auto-reply |
| COMPLAINT | "This is unacceptable service" | Escalate to senior agent |
| REQUEST | "Please cancel my subscription" | Trigger cancellation flow |
| FEEDBACK | "Love the new feature!" | Log for product team |
| BUG_REPORT | "App crashes on startup" | Create engineering ticket |

## Active Learning

### Why Active Learning?

Labeling is expensive. Active learning selects the most informative samples for human annotation, maximizing model improvement per label.

### Active Learning Strategies

| Strategy | Selection Criteria | Efficiency |
|----------|-------------------|------------|
| Uncertainty sampling | Lowest prediction confidence | Good baseline, simple |
| Margin sampling | Smallest margin between top-2 predictions | Better than pure uncertainty |
| Query-by-committee | Disagreement among ensemble members | Expensive but effective |
| Diversity sampling | Ensure coverage of input space | Combines with uncertainty |

### Production Active Learning Loop

```mermaid
flowchart LR
    A[Unlabeled Pool<br/>low-confidence predictions] --> B[Scoring Function<br/>uncertainty × diversity]
    B --> C[Top-K Selection<br/>e.g., 500 samples/day]
    C --> D[Human Annotation<br/>labelers via Labelbox/Scale]
    D --> E[Training Set Update]
    E --> F[Model Retraining<br/>weekly cycle]
    F --> G[Model Evaluation<br/>holdout + A/B test]
    G -->|Improved| H[Deploy New Model]
    G -->|No improvement| I[Investigate<br/>taxonomy issue? data quality?]
    H --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Budget Allocation

| Confidence Bucket | % of Traffic | Action |
|-------------------|-------------|--------|
| High (> 0.95) | ~70% | Auto-classify, no review |
| Medium (0.80-0.95) | ~20% | Auto-classify, sample 5% for review |
| Low (< 0.80) | ~10% | Route to human, all go to active learning pool |

## Production Considerations

### Taxonomy Versioning

```text
v1.0: Original taxonomy (50 L1 categories)
v1.1: Added "AI Features" under "Technical" (backward compatible)
v2.0: Merged "Billing" and "Payments" into "Financial" (breaking change)
```

| Version Type | Backward Compatible | Migration Strategy |
|-------------|-------------------|-------------------|
| Add category | Yes | Retrain affected subtree |
| Merge categories | No | Map old → new, retrain, update downstream |
| Split category | No | Requires relabeling, phased rollout |
| Deprecate category | Yes | Stop routing, redirect to parent |

### Model Drift Detection

| Metric | What It Detects | Frequency |
|--------|----------------|-----------|
| Prediction distribution shift (PSI) | New topics entering, old topics disappearing | Daily |
| Confidence distribution shift | Model becoming less certain | Daily |
| Label drift (from human review) | True distribution changing | Weekly |
| Feature drift (input text patterns) | Language/topic evolution | Weekly |

### Retraining Pipeline

```mermaid
flowchart LR
    A[New Labeled Data<br/>active learning + corrections] --> B[Data Validation<br/>label quality checks]
    B --> C[Training<br/>incremental fine-tuning]
    C --> D[Evaluation<br/>holdout + per-class metrics]
    D --> E{Passes<br/>quality bar?}
    E -->|Yes| F[Shadow Mode<br/>run alongside production]
    F --> G[A/B Test<br/>5% traffic]
    G -->|Winner| H[Full Deployment]
    E -->|No| I[Investigate<br/>data issue? taxonomy issue?]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## LLM-Powered Classification

### When to Use LLMs

| Scenario | Use LLM? | Reasoning |
|----------|----------|-----------|
| High-volume, stable taxonomy | No | Fine-tuned model is 100x cheaper, faster |
| New category, no training data | Yes | Zero-shot capability |
| Taxonomy changes frequently | Maybe | Depends on change frequency vs cost |
| Need explanations | Yes | LLMs can reason about classification |
| Regulatory requirement for explainability | Maybe | Attention maps from fine-tuned models can work too |

### LLM Classification Prompt Design

```text
System: You are a support ticket classifier. Given the ticket text,
classify it into the taxonomy below. Return JSON with:
- l1_category, l2_category, l3_category
- confidence (0-1)
- reasoning (1 sentence)

Taxonomy:
{taxonomy_json}

Ticket: {ticket_text}
```

**Interview tip**: Show awareness that LLM classification is expensive at scale. Propose a cascaded approach: fast classifier handles easy cases (high confidence), LLM handles hard cases (low confidence, new categories).

## Evaluation

### Metrics

| Metric | Target | Notes |
|--------|--------|-------|
| Weighted-F1 (L1) | > 0.90 | Must beat majority baseline |
| Weighted-F1 (L2) | > 0.85 | Per-L1 subtree evaluation |
| Macro-F1 | > 0.80 | Ensures rare categories aren't ignored |
| Routing accuracy | > 0.95 | Correct team assignment |
| Time-to-label | < 30 sec | Agent efficiency for review queue |
| Coverage | > 99% | % of documents getting a valid category |

### Per-Class Analysis

| Category | Precision | Recall | F1 | Support | Action |
|----------|-----------|--------|-----|---------|--------|
| Billing > Refund | 0.95 | 0.92 | 0.93 | 12,000 | OK |
| Technical > API | 0.78 | 0.65 | 0.71 | 800 | More training data needed |
| Other | 0.60 | 0.85 | 0.70 | 3,000 | Split into subcategories |

## Interview Tips

1. **Taxonomy design is the hardest part**: ML is the easy part. Show that you'd invest time in designing a clean, balanced, stable taxonomy with product teams.

2. **Hierarchical over flat**: Always propose hierarchical classification for 100+ categories. Flat doesn't scale.

3. **Active learning is a differentiator**: Most candidates design a static system. Active learning shows you understand the data flywheel.

4. **Don't forget "Other"**: Every taxonomy needs a catch-all. Design the human review flow for uncategorized documents — they reveal emerging topics.

5. **Drift is inevitable**: New product features, policy changes, and market shifts constantly change the distribution. Design monitoring and retraining from day one.

6. **Multi-label is a product decision**: Not every system needs it. Ask the interviewer whether documents can genuinely belong to multiple categories before designing for it.

7. **Cascaded LLM approach**: Fast classifier for 90% of traffic, LLM for the hard 10%. This shows cost awareness and practical engineering.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is hierarchical classification preferred over flat classification when the taxonomy has 1000+ categories?", "options": ["Flat classification is always slower", "Hierarchical avoids class imbalance and confusion between similar fine-grained categories", "Hierarchical requires less training data", "Flat classification cannot produce confidence scores"], "correct": 1, "explanation": "Flat classification with 1000+ classes suffers from severe class imbalance (some categories have 100K examples, others 50) and confusion between similar categories. Hierarchical classification decomposes the problem into manageable sub-problems at each level."}, {"question": "What is the primary risk of using local classifiers (separate model per level) in hierarchical classification?", "options": ["Higher latency at inference time", "Error propagation where mistakes at L1 cascade to L2 and L3", "Requires more training data than a global classifier", "Cannot handle multi-label classification"], "correct": 1, "explanation": "Local classifiers optimize each level independently, so an incorrect L1 prediction routes the document to the wrong L2 classifier, compounding errors. Confidence calibration and error correction models are common mitigations."}, {"question": "In a multi-label text classification system, which approach is most practical for production deployment?", "options": ["Label powerset transformation", "Classifier chains with sequential predictions", "Binary relevance with per-label threshold tuning", "Training a single softmax classifier over all label combinations"], "correct": 2, "explanation": "Per-label threshold tuning is the most practical production approach because it allows independent optimization of each label decision boundary, is simple to maintain, and handles evolving label sets without retraining the entire model."}, {"question": "What is the recommended approach for handling new categories added to the taxonomy?", "options": ["Retrain the entire model from scratch on all data", "Use an LLM for zero-shot classification of the new category while collecting training data, then retrain", "Ignore the new category until enough data is collected", "Add the category as a rule-based keyword match permanently"], "correct": 1, "explanation": "LLMs provide zero-shot capability for immediate support of new categories. As labeled data accumulates from active learning and human review, a fine-tuned model can be retrained to handle the category more efficiently and accurately."}, {"question": "Why should integrity signals like P(hide) and P(report) be included in the ranking objective rather than applied as post-hoc filters?", "options": ["Post-hoc filters are too slow for real-time systems", "The model will learn to maximize engagement including harmful content if integrity is not in the objective", "Post-hoc filters cannot be A/B tested", "Including integrity in the objective eliminates the need for human review"], "correct": 1, "explanation": "When integrity is applied only after ranking, the model optimizes purely for engagement and may learn that harmful content generates clicks. By including P(hide) and P(report) as negative terms in the multi-objective score, the model learns to avoid content that triggers negative user reactions."}]'></div>

<div class="flashcard-deck" data-deck-id="text-classification-pipelines" data-cards='[{"front": "What is the pipeline for text classification at scale?", "back": "Preprocessing (cleaning, tokenization) -> Feature extraction (TF-IDF, embeddings) -> Model inference (hierarchical classification) -> Post-processing (threshold calibration, confidence filtering) -> Routing (assign to team/category)."}, {"front": "How does hierarchical classification work?", "back": "A two-level approach: Level 1 classifier predicts broad category (billing, technical support), Level 2 classifier predicts specific subcategory within the predicted Level 1. This reduces the number of classes at each level."}, {"front": "What is the challenge of evolving categories in production?", "back": "New products and issues create categories the model has never seen. Active learning identifies unlabeled examples from new categories for human annotation, enabling continuous model updating."}, {"front": "How does active learning reduce labeling cost?", "back": "The model selects the most uncertain or informative examples for human labeling instead of random sampling. Uncertainty sampling, diversity sampling, and expected model change are common acquisition strategies."}, {"front": "What is multi-label classification and how is it handled?", "back": "A single ticket may belong to multiple categories (billing + account access). Each label is predicted independently using binary relevance, or label correlations are modeled using classifier chains or graph neural networks."}, {"front": "How is text classification evaluated in production?", "back": "Precision, recall, F1 (micro and macro), confusion matrix analysis, latency tracking, and human-in-the-loop correctness sampling. For hierarchical classification, accuracy at each level is tracked separately."}, {"front": "How does the system handle class imbalance in ticket routing?", "back": "Some categories receive far more tickets than others. Techniques include resampling (over/under), class weights, focal loss, and threshold adjustment per category. Monitoring ensures rare categories don't degrade."}]'></div>
