---
title: Data Strategy
tags:
  - ml-system-design
  - framework
  - data-strategy
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Data Strategy

Data is the foundation of every ML system. A mediocre model with excellent data will outperform an excellent model with mediocre data — every time. Yet data strategy is the step most candidates rush through, treating it as a checkbox before getting to the "interesting" model architecture.

In production, data issues cause more outages, more quality regressions, and more project failures than model issues. Biased labels, stale features, privacy violations, and data pipeline bugs are the silent killers of ML systems. This step is where you demonstrate that you've shipped real systems, not just run notebooks.

???+ eli5 "🧸 Explain Like I'm 5"
    A great ML model trained on bad data gives wrong answers confidently. Data strategy means figuring out where your data comes from, whether it's trustworthy, how fresh it needs to be, and whether there's enough of it before you write a single line of model code. It's like checking your ingredients before cooking — you can't bake a cake if you only have salt.

---

## Data Sources

Every ML system draws from one or more data sources. Understanding what's available — and what's not — determines what's feasible.

### Source Taxonomy

```mermaid
flowchart LR
    subgraph "Implicit Signals"
        A1["Clicks / Views"]
        A2["Dwell Time"]
        A3["Scroll Depth"]
        A4["Purchase History"]
        A5["Search Queries"]
    end

    subgraph "Explicit Feedback"
        B1["Ratings (1-5)"]
        B2["Reviews / Comments"]
        B3["Likes / Dislikes"]
        B4["Survey Responses"]
    end

    subgraph "Content Metadata"
        C1["Item Attributes"]
        C2["Text / Images / Video"]
        C3["Categories / Tags"]
        C4["Creator Info"]
    end

    subgraph "External Data"
        D1["Demographics"]
        D2["Location / Weather"]
        D3["Market Trends"]
        D4["Knowledge Graphs"]
    end

    subgraph "Synthetic Data"
        E1["LLM-Generated Labels"]
        E2["Augmented Samples"]
        E3["Simulated Interactions"]
    end

    A1 & A2 & A3 & A4 & A5 --> F["Feature Store"]
    B1 & B2 & B3 & B4 --> F
    C1 & C2 & C3 & C4 --> F
    D1 & D2 & D3 & D4 --> F
    E1 & E2 & E3 --> F
    F --> M["Model Training"]

    style F fill:#4A90D9,color:#fff
    style M fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Implicit vs. Explicit Signals

| Signal Type | Examples | Volume | Quality | Bias |
|---|---|---|---|---|
| **Implicit** | Clicks, views, dwell time, purchases | Very high | Noisy — doesn't indicate satisfaction | Position bias, popularity bias |
| **Explicit** | Ratings, reviews, likes, surveys | Low | Higher quality but sparse | Self-selection bias — only certain users provide feedback |

**Key insight:** Most production systems rely primarily on implicit signals because of volume, then use explicit signals for calibration and evaluation. A user who clicked on an article and spent 3 minutes reading it has provided a stronger signal than a 5-star rating from a different user — there are just far more of the former.

### Combining Signals

The strongest systems fuse multiple signal types:

```text
Engagement score = w1 × click + w2 × (dwell_time > 30s) + w3 × share + w4 × rating

Where weights are learned from a small labeled dataset or calibrated against
long-term retention.
```

---

## Data Collection

### Event Logging Architecture

Production ML systems need structured event logging. A typical schema includes: `event_id`, `user_id` (hashed), `session_id`, `timestamp` (ISO-8601 with timezone), `event_type` (impression, click, purchase, search), `item_id`, and context fields (page, position, device, platform). Critically, also log `model_version`, `experiment_id`, and `feature_timestamp` — these enable per-version analysis and debugging.

### Critical Logging Requirements

| Requirement | Why It Matters |
|---|---|
| **Log predictions, not just outcomes** | You need to know what the model predicted, not just what happened |
| **Log the feature snapshot** | Enables debugging training-serving skew |
| **Log the model version** | Enables per-version performance analysis |
| **Log negative signals** | Non-clicks matter as much as clicks for training |
| **Timestamp with timezone** | Temporal features depend on correct time handling |
| **Hash PII at log time** | Don't log raw user identifiers — hash them |

### Label Latency

How quickly can you get ground truth labels? This fundamentally shapes your system design.

| Domain | Label Delay | Implication |
|---|---|---|
| Click prediction | Seconds | Near-real-time feedback loop |
| Purchase prediction | Minutes to hours | Short delay, but can batch |
| Fraud detection | 30–90 days (chargebacks) | Need proxy labels, delayed feedback handling |
| Churn prediction | 30–90 days | Long feedback loops — must use proxy signals |
| Medical diagnosis | Months to years (outcome) | Extremely delayed — rely on expert annotation |

---

## Data Labeling

Labeling is often the bottleneck. The strategy you choose depends on budget, quality requirements, and data volume.

### Labeling Strategy Comparison

| Strategy | Cost | Quality | Volume | When to Use |
|---|---|---|---|---|
| **Human annotation** | High ($0.10–$5/item) | High (with guidelines) | Low–Medium | Gold-standard labels, quality-critical |
| **Weak supervision (Snorkel)** | Low | Medium | High | When labeling functions can capture domain knowledge |
| **Semi-supervised** | Low | Medium | High | When you have a small labeled set + large unlabeled set |
| **LLM-as-labeler** | Medium ($0.01–$0.10/item) | Medium–High | High | When LLM can reliably classify |
| **Implicit labels** | Very low | Noisy | Very high | Clicks, purchases, engagement signals |
| **Active learning** | Medium | High | Medium | When annotation budget is limited — label the most informative samples |

### Human Annotation Pipeline

```mermaid
flowchart LR
    A["Raw Data"] --> B["Annotation\nGuidelines"]
    B --> C["Annotator\nPool"]
    C --> D["Multi-Annotator\n(N=3 per item)"]
    D --> E["Agreement\nCheck (κ)"]
    E -->|"κ > 0.7"| F["Accept Labels"]
    E -->|"κ ≤ 0.7"| G["Adjudication"]
    G --> H["Updated\nGuidelines"]
    H --> C
    F --> I["Training Dataset"]

    style E fill:#E8A838,color:#fff
    style F fill:#50B86C,color:#fff
    style G fill:#D9534F,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Weak Supervision with Snorkel

Weak supervision lets you programmatically generate labels using heuristic labeling functions. For example, a sentiment classifier might use rules like "contains positive keywords → POSITIVE" or "exclamation mark + high rating → POSITIVE." A label model combines these noisy signals, learning each function's accuracy without ground truth.

**When to use:** You have domain expertise that can be encoded as rules, but not enough budget for full human annotation. Common in medical NLP, legal document classification, and content moderation.

### LLM-as-Labeler

Using LLMs to generate labels scales to millions of items with consistent quality, but carries risks: systematic LLM biases become label biases, confidence calibration is poor, and there's a circular risk of training a model on model-generated labels. Best practices: validate on a human-labeled sample, use structured JSON output, ensemble multiple prompts for diversity, and reserve human annotation for edge cases.

---

## Label Quality

Labels are the ground truth your model learns from. Noisy labels directly degrade model quality.

### Inter-Annotator Agreement

Measure agreement between annotators using Cohen's Kappa (κ):

```text
κ = (observed_agreement - expected_agreement) / (1 - expected_agreement)

Interpretation:
  κ < 0.20   Poor      → Fix guidelines, simplify task
  κ = 0.21–0.40  Fair  → Proceed with caution, use multiple annotators
  κ = 0.41–0.60  Moderate → Acceptable for most ML tasks
  κ = 0.61–0.80  Substantial → Good quality
  κ > 0.80   Excellent → High-confidence labels
```

### Handling Label Noise

| Strategy | How It Works | When to Use |
|---|---|---|
| **Majority vote** | N annotators, take the majority label | Simple, works when κ > 0.6 |
| **Soft labels** | Use annotator agreement distribution (e.g., [0.7, 0.3]) instead of hard labels | When ambiguity is informative |
| **Noise-robust loss** | Symmetric CE, MAE, or GCE — resistant to label noise | When noise rate is high (>10%) |
| **Confident learning** | Identify and remove mislabeled examples (Cleanlab) | Post-hoc data cleaning |
| **Annotator modeling** | Model each annotator's reliability and bias | When annotator quality varies widely |

---

## Data Biases

Biases in training data propagate to model predictions. Identifying and mitigating them is a critical part of data strategy.

### The Bias Catalog

| Bias | Definition | Example | Mitigation |
|---|---|---|---|
| **Selection bias** | Training data doesn't represent the target population | Training on US users, deploying globally | Stratified sampling, domain adaptation |
| **Position bias** | Users click on items due to position, not relevance | Top results get more clicks regardless of quality | Position features in model, randomized logging |
| **Popularity bias** | Popular items dominate training data | Head items get 90% of impressions | Exploration strategies, debiasing losses |
| **Survivorship bias** | Only observing outcomes for items that were shown | Unseen items have no engagement data | Counterfactual learning, inverse propensity scoring |
| **Reporting bias** | Rare events are over-reported in data | Negative reviews are more common than positive ones | Calibrate labels, balance dataset |
| **Confirmation bias** | Model reinforces its own predictions | Recommending similar items creates more similar data | Diversity injection, exploration |
| **Temporal bias** | Patterns from one time period don't generalize | Holiday shopping patterns in non-holiday periods | Time-aware features, seasonal models |

### Position Bias Deep Dive

Position bias is the most pervasive bias in recommendation and search. Users click on the first result far more often — not because it's the best, but because it's first.

```text
Position bias correction:
  P(click | relevant, position) = P(click | relevant) × P(examine | position)

  Where P(examine | position) can be estimated from:
    - Randomized result logging (swap positions randomly for a small % of traffic)
    - Propensity score estimation from historical data
    - Regression on position vs. CTR

  Training with inverse propensity weighting:
    loss = Σ (1 / P(examine | position_i)) × L(y_i, ŷ_i)
```

---

## Data Freshness

How fresh does your training data need to be? This drives retraining cadence and pipeline architecture.

### Freshness vs. Cost Trade-Off

| Freshness | Pipeline | Cost | When to Use |
|---|---|---|---|
| **Real-time** (< 1 min) | Streaming (Kafka + Flink) | High | Fraud detection, real-time bidding |
| **Near-real-time** (< 1 hour) | Mini-batch streaming | Medium | Trending content, dynamic pricing |
| **Hourly** | Scheduled batch (hourly) | Medium | News feed ranking, ad targeting |
| **Daily** | Scheduled batch (daily) | Low | Most recommendation systems, search |
| **Weekly** | Weekly retrain | Very low | Stable domains, low-data regimes |

### Freshness Decision Framework

Ask these questions:

1. **How fast do patterns change?** Fashion trends change weekly; fraud patterns change daily
2. **How fast does the catalog change?** News: thousands of new items/hour; furniture: dozens/day
3. **How much does model quality degrade per day?** Measure AUC decay — if it's < 0.1%/day, daily retraining is fine
4. **What's the cost of staleness?** Showing yesterday's trending news is bad; showing yesterday's popular shoes is fine

---

## Data Volume and Learning Curves

More data isn't always better. Understanding diminishing returns helps you make cost-effective decisions.

### The Learning Curve

The first 10K–100K samples yield rapid improvement; 100K–1M gives steady gains; 1M–10M shows diminishing returns; 10M+ provides minimal improvement for most tasks (deep learning is an exception, but cost-per-improvement increases). When more data doesn't help, the bottleneck is usually label noise (fix quality), wrong features (engineer new ones), distribution shift (collect from the target domain), or model capacity (use a larger model).

---

## Privacy

Privacy isn't optional — it's a legal requirement and an ethical obligation. Discuss it during data strategy, not as an afterthought.

### PII Handling

| Data Type | Risk Level | Handling |
|---|---|---|
| Name, email, phone | High | Hash or tokenize at collection; never in training data |
| IP address, device ID | Medium | Aggregate or truncate; k-anonymity |
| Location (GPS) | High | Coarsen to city/region level |
| Browsing history | Medium | Aggregate over time windows |
| Purchase history | Medium | Aggregate; don't expose individual transactions |
| Search queries | High | May contain sensitive information; filter or redact |

### Anonymization Techniques

**K-anonymity** makes each record indistinguishable from k-1 others (can break with auxiliary data). **L-diversity** adds sensitive-value diversity within equivalence classes. **Differential privacy** adds calibrated noise — provably private but reduces utility. **Federated learning** trains on-device, sharing only gradients. **Secure aggregation** combines encrypted gradients from multiple parties.

### Differential Privacy in ML Training

DP-SGD clips per-sample gradients, adds calibrated Gaussian noise, and averages across the batch. The privacy budget ε controls the trade-off: ε < 1 is strong privacy, ε = 1–10 is reasonable, ε > 10 is weak. Typical accuracy loss is 2–5% for well-tuned DP-SGD.

---

## GenAI Data Strategy

LLM-based systems have distinct data requirements: prompt-response pairs, preference data for RLHF, and knowledge bases for RAG.

### GenAI Data Types

| Data Type | Source | Use |
|---|---|---|
| **Prompt-response pairs** | Human-written, LLM-generated | Supervised fine-tuning (SFT) |
| **Preference data** | Human rankings of responses | RLHF / DPO training |
| **Knowledge base** | Documents, FAQs, APIs | RAG grounding |
| **Red team data** | Adversarial prompts | Safety fine-tuning |
| **System prompts** | Hand-crafted instructions | Behavior specification |

### RLHF Data Pipeline

```mermaid
flowchart TD
    A["Prompts\n(user queries)"] --> B["Base LLM"]
    B --> C["Multiple Responses\n(N=4 per prompt)"]
    C --> D["Human Evaluators\n(rank responses)"]
    D --> E["Preference Pairs\n(chosen vs. rejected)"]
    E --> F["Reward Model\nTraining"]
    F --> G["RLHF / DPO\nFine-tuning"]
    G --> H["Fine-tuned LLM"]

    style D fill:#E8A838,color:#fff
    style F fill:#4A90D9,color:#fff
    style G fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Preference Data Quality

| Dimension | What to Control | Why |
|---|---|---|
| **Diversity of prompts** | Cover distribution of real user queries | Model shouldn't only handle easy cases |
| **Annotator agreement** | κ > 0.6 for preference rankings | Ambiguous preferences add noise |
| **Response diversity** | Include varied quality levels | Model needs to learn what's bad, not just what's mediocre |
| **Safety examples** | Include harmful prompts and correct refusal | Safety can't be an afterthought |
| **Calibration** | Balance across topics, lengths, styles | Avoid systematic biases |

---

## Interview Angle

### What Interviewers Evaluate

| Signal | What They're Looking For |
|---|---|
| **Data source awareness** | Do you know what signals are available and their trade-offs? |
| **Labeling strategy** | Can you design a practical labeling pipeline? |
| **Bias identification** | Do you recognize and mitigate data biases? |
| **Privacy awareness** | Do you consider PII and compliance requirements? |
| **Freshness reasoning** | Do you understand the cost-quality trade-off of data freshness? |

### Sample Answer

> **Interviewer:** "How would you get training data for a content moderation system?"
>
> **You:** "Content moderation is tricky — false negatives expose users to harmful content, false positives suppress legitimate speech. *(Context: +1)*
>
> For **data sources**, I'd combine three streams: user reports (noisy but high volume), professional moderator annotations (expensive but high quality), and platform signals like post-removals (delayed but reliable). *(Source diversity: +2)*
>
> For **labeling**, I'd start with 10K items annotated by 3 moderators each, measuring inter-annotator agreement (expect κ ≈ 0.6–0.7). Disagreements go to senior adjudicators. To scale, I'd use weak supervision — labeling functions like 'contains profanity' or 'reported by > 3 users' — validated against the human-annotated set. *(Labeling pipeline + scaling: +4)*
>
> For **biases**, user reports are biased toward visible content, and popular creators get more reports due to reach, not quality. I'd stratify evaluation by content type, creator size, and language. For **privacy**, I'd redact PII from training data. For **freshness**, harmful patterns evolve — I'd retrain weekly with a pipeline that ingests new moderator decisions continuously. *(Bias + privacy + freshness: +3)*"
>
> **Score: 10/12** — Comprehensive answer covering sources, labeling, scaling, biases, privacy, and freshness.

### Common Mistakes

| Mistake | Why It Hurts | Fix |
|---|---|---|
| "We'll use labeled data" without specifying how | Shows no production experience | Always describe the labeling pipeline |
| Ignoring label noise | Noisy labels → noisy model | Discuss inter-annotator agreement and noise handling |
| Not mentioning biases | Biases in data become biases in the model | Name at least 2 relevant biases and mitigations |
| Skipping privacy | Legal and ethical red flag | At minimum mention PII handling and compliance |
| Assuming unlimited clean data | Unicorns don't exist | Discuss data volume constraints and learning curves |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do most production ML systems rely primarily on implicit signals rather than explicit feedback?", "options": ["Implicit signals are always more accurate than explicit ratings", "Implicit signals have much higher volume despite being noisier", "Explicit signals are too expensive to collect in any system", "Implicit signals never suffer from position or popularity bias"], "correct": 1, "explanation": "Implicit signals like clicks, dwell time, and purchases are generated at far greater volume than explicit ratings or reviews. While they are noisier, the sheer volume compensates. The key insight is that a user reading an article for 3 minutes provides a stronger signal than a 5-star rating from another user."}, {"question": "What does a Cohen Kappa (κ) value of 0.35 indicate about inter-annotator agreement?", "options": ["Poor agreement — the annotation task must be redesigned", "Fair agreement — proceed with caution and use multiple annotators", "Substantial agreement — good quality for most ML tasks", "Excellent agreement — labels are high confidence"], "correct": 1, "explanation": "A κ of 0.35 falls in the Fair range (0.21–0.40), meaning annotators agree only moderately beyond chance. This warrants caution and the use of multiple annotators per item to improve label quality through aggregation."}, {"question": "Which privacy technique adds calibrated noise to per-sample gradients during training to provide provable privacy guarantees?", "options": ["K-anonymity", "L-diversity", "Federated learning", "Differential privacy (DP-SGD)"], "correct": 3, "explanation": "DP-SGD (Differentially Private Stochastic Gradient Descent) clips per-sample gradients and adds calibrated Gaussian noise before averaging. The privacy budget ε controls the trade-off between privacy strength and model utility, with typical accuracy loss of 2–5%."}, {"question": "What is the primary risk of using LLMs as labelers without human validation?", "options": ["Systematic LLM biases become label biases, creating circular training risks", "LLMs are too slow to label data at scale", "LLMs cannot produce structured JSON output", "LLMs cost more than human annotators for every task type"], "correct": 0, "explanation": "Using LLMs as labelers introduces systematic biases into the training data — model biases become baked into the labels. There is also a circular risk of training a model on model-generated labels. Best practices include validating on a human-labeled sample and ensembling multiple prompts for diversity."}, {"question": "How is position bias typically corrected during model training?", "options": ["By removing all positional features from the model", "By only training on items that appeared in the first position", "By using inverse propensity weighting based on P(examine | position)", "By switching from implicit to explicit signals entirely"], "correct": 2, "explanation": "Position bias is corrected by weighting each training example by the inverse of the examination probability at its position. P(examine | position) can be estimated from randomized result logging, propensity score estimation, or regression on position vs. CTR."}]'></div>

<div class="flashcard-deck" data-deck-id="data-strategy" data-cards='[
  {"front": "Why do most production ML systems rely on implicit signals over explicit feedback?", "back": "Implicit signals (clicks, dwell time, purchases) have much higher volume despite being noisier -- volume compensates for quality."},
  {"front": "What does a Cohen Kappa of 0.35 indicate about inter-annotator agreement?", "back": "Fair agreement (0.21-0.40) -- proceed with caution and use multiple annotators per item."},
  {"front": "Which privacy technique adds calibrated noise to per-sample gradients?", "back": "Differential privacy (DP-SGD) clips gradients and adds Gaussian noise, with epsilon controlling the privacy-utility trade-off."},
  {"front": "What is the primary risk of using LLMs as labelers without human validation?", "back": "Systematic LLM biases become label biases, creating circular training risks. Always validate against human-labeled samples."},
  {"front": "How is position bias corrected during model training?", "back": "Using inverse propensity weighting based on P(examine | position), estimated from randomized logging or regression."},
  {"front": "What determines data freshness requirements for a production ML system?", "back": "How fast patterns change, how fast the catalog changes, how much AUC decays per day, and the cost of staleness."}
]'></div>
