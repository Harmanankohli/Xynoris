---
title: Evaluation & Experimentation
tags:
  - ml-system-design
  - framework
  - evaluation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Evaluation & Experimentation

Step 7 of the ML system design framework. Defining how you'll validate the system works in production and improve it over time. Offline evaluation tells you if your model is promising. Online experimentation tells you if it actually works.

???+ eli5 "🧸 Explain Like I'm 5"
    A model that looks great in a notebook can still make users miserable in production. Evaluation has two phases: first you test offline on historical data to confirm the model is sensible, then you run an A/B test where half of real users get the new model. Only the A/B test tells you whether users actually benefit — clicks, revenue, and satisfaction don't always move in the direction the offline metrics predicted.

---

```mermaid
sequenceDiagram
    participant DS as Data Scientist
    participant T as Training Pipeline
    participant E as Evaluation
    participant P as Production A/B
    participant O as Observability

    DS->>T: Submit model
    T->>E: Offline metrics
    E-->>DS: Validation report
    alt Passes offline
        DS->>P: Deploy shadow
        P->>O: Live comparison
        O-->>DS: A/B result
    else Fails offline
        E-->>DS: Iterate
    end
```

## Offline Evaluation

Offline evaluation happens before deployment, using historical data to estimate model quality.

### Evaluation Strategies

```mermaid
flowchart TD
    DATA["Full Dataset"] --> SPLIT{"Split Strategy?"}
    SPLIT --> RANDOM["Random Split\n(80/10/10)"]
    SPLIT --> TEMPORAL["Temporal Split\n(train on past,\ntest on future)"]
    SPLIT --> CV["K-Fold\nCross-Validation"]
    SPLIT --> USER["User-based Split\n(train on some users,\ntest on others)"]

    RANDOM --> WHEN1["Non-temporal data\n(tabular, images)"]
    TEMPORAL --> WHEN2["Time-series, recommendations,\nany sequential data"]
    CV --> WHEN3["Small datasets,\nmodel selection"]
    USER --> WHEN4["Recommendation,\npersonalization"]

    style DATA fill:#4A90D9,color:#fff
    style SPLIT fill:#E8A838,color:#fff
    style TEMPORAL fill:#50B86C,color:#fff
    style USER fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Strategy | How It Works | When to Use | Pitfalls |
|---|---|---|---|
| **Random hold-out** | Random 80/10/10 split | Non-temporal data, model comparison | Leaks future info on temporal data |
| **Temporal split** | Train on months 1–6, test on month 7 | Any time-dependent data | Test set may have distribution shift |
| **K-fold cross-validation** | Rotate test fold across K partitions | Small datasets, hyperparameter tuning | Computationally expensive, temporal leak if K-fold on time data |
| **User-based split** | Split by user ID, not by row | Recommendation, personalization | Tests generalization to new users |

**The #1 rule:** If your data has a temporal component, use temporal splits. Random splits on time-series data leak future information and give overly optimistic results.

### Offline Metrics by Problem Type

| Problem Type | Primary Metric | Additional Metrics |
|---|---|---|
| **Binary classification** | AUC-ROC, AUC-PR | Precision, recall, F1, log loss |
| **Multi-class** | Accuracy, macro-F1 | Per-class F1, confusion matrix |
| **Regression** | RMSE, MAE | R², MAPE |
| **Ranking** | NDCG, MAP, MRR | Precision@K, Recall@K |
| **Recommendation** | NDCG@K, Hit Rate@K | Diversity, coverage, novelty |
| **Generation** | BLEU, ROUGE, BERTScore | Perplexity, human eval |

### Offline vs Online Metric Correlation

Offline metrics are proxies. They don't always correlate with online metrics.

| Offline Metric | Typical Online Metric | Correlation |
|---|---|---|
| AUC-ROC | Conversion rate | Usually good |
| NDCG | User engagement | Good for relevance |
| RMSE | User satisfaction | Moderate |
| BLEU/ROUGE | Human quality rating | Weak — optimize human eval |
| Precision@K | Click-through rate | Good for top positions |

**Interview tip:** Always discuss how you'd validate that your offline metric correlates with the business metric you care about. If AUC improves by 1% but CTR doesn't move, the offline metric isn't capturing what matters.

---

## Online Evaluation

Online evaluation measures model performance on live traffic with real users.

### A/B Testing Fundamentals

A/B testing is the gold standard for measuring the causal impact of a change.

```mermaid
flowchart TD
    TRAFFIC["All Traffic"] --> RAND["Random Assignment\n(User ID hash)"]
    RAND --> CTRL["Control Group\n(50%)\nCurrent Model"]
    RAND --> TREAT["Treatment Group\n(50%)\nNew Model"]
    CTRL --> MET_C["Collect Metrics\n(CTR, conversion, etc.)"]
    TREAT --> MET_T["Collect Metrics"]
    MET_C --> STAT["Statistical Test\n(t-test, chi-squared)"]
    MET_T --> STAT
    STAT --> DECIDE{"Significant\nDifference?"}
    DECIDE -->|"Yes"| SHIP["Ship Treatment"]
    DECIDE -->|"No"| ITERATE["Iterate or\nKill Experiment"]

    style TRAFFIC fill:#4A90D9,color:#fff
    style CTRL fill:#6C757D,color:#fff
    style TREAT fill:#E8A838,color:#fff
    style STAT fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Hypothesis & Sample Size

Before running an experiment, define:

1. **Null hypothesis (H₀):** No difference between control and treatment.
2. **Alternative hypothesis (H₁):** Treatment is better by a specific amount (minimum detectable effect, MDE).
3. **Significance level (α):** Typically 0.05 (5% false positive rate).
4. **Power (1-β):** Typically 0.80 (80% chance of detecting a real effect).
5. **Sample size:** Determined by α, power, baseline metric, and MDE.

| Parameter | Typical Value | Impact |
|---|---|---|
| **Significance (α)** | 0.05 | Lower = fewer false positives, need more data |
| **Power (1-β)** | 0.80 | Higher = more confident, need more data |
| **MDE** | 1–5% relative lift | Smaller = need more data |
| **Baseline metric** | Varies | Lower baseline variance = smaller sample |

**Sample size formula (simplified):**

```text
n = (Z_α/2 + Z_β)² × 2 × σ² / δ²
```

Where σ² is metric variance and δ is the MDE in absolute terms.

**Example:** If CTR baseline is 5%, MDE is 2% relative (0.1% absolute), you need ~400K users per group at α=0.05, power=0.80.

### Experiment Duration

| Traffic Level | Typical Duration | Notes |
|---|---|---|
| > 1M DAU | 3–7 days | Enough for most metrics |
| 100K–1M DAU | 1–2 weeks | Need longer for rare events |
| < 100K DAU | 2–4 weeks | May need to combine with other signals |

**Always run for at least one full week** to capture day-of-week effects.

---

## Experiment Pitfalls

These are the traps that make experiments misleading. Interviewers love to probe on these.

### Novelty & Primacy Effects

| Effect | What Happens | How to Detect |
|---|---|---|
| **Novelty effect** | Users interact more with something new, then revert | Metric spike in first few days, then decay |
| **Primacy effect** | Users are slow to adopt new behavior, metric improves over time | Metric improves gradually over experiment duration |

**Solution:** Look at the metric trajectory over time, not just the aggregate. Segment by "days since experiment start."

### Network Effects & Interference

| Problem | Example | Solution |
|---|---|---|
| **SUTVA violation** | Treatment users affect control users (social features) | Cluster randomization, geographic split |
| **Spillover** | Control users see treatment content (shared marketplace) | Design experiment boundaries carefully |
| **Carryover** | Effect persists after experiment ends (learned behavior) | Washout period between experiments |

### P-Hacking & Multiple Comparisons

| Problem | What Happens | Solution |
|---|---|---|
| **P-hacking** | Run many metrics, report only the significant ones | Pre-register primary metric, use Bonferroni correction |
| **Multiple testing** | 20 metrics at α=0.05 → expect 1 false positive | Holm-Bonferroni, Benjamini-Hochberg FDR |
| **Peeking** | Check results daily, stop when significant | Sequential testing (always-valid p-values), pre-defined stop dates |

### Other Pitfalls

| Pitfall | Description | Mitigation |
|---|---|---|
| **Sample ratio mismatch** | Control/treatment split isn't 50/50 | Check assignment ratio, investigate if off |
| **Bot traffic** | Bots inflate metrics non-uniformly | Filter bots before analysis |
| **Segment effects** | Positive overall but negative for a key segment | Analyze by segment (device, geo, user type) |
| **Instrumentation errors** | Logging bugs corrupt experiment data | Verify logging before experiment starts |

---

## Interleaving Experiments

Interleaving is an alternative to A/B testing for ranking systems. Instead of showing different rankings to different users, **merge both rankings into a single list** and credit the winning model based on which model's results the user clicks.

### Team-Draft Interleaving

```mermaid
flowchart TD
    START["Two Ranked Lists\n(Model A, Model B)"] --> DRAFT["Team Draft:\nRandomly assign first pick\nto A or B"]
    DRAFT --> ALTERNATE["Alternate picks,\neach model 'drafts'\nits top remaining item"]
    ALTERNATE --> MERGED["Merged List\n(shown to user)"]
    MERGED --> CLICK["User Clicks"]
    CLICK --> CREDIT["Credit to whichever\nmodel's item was clicked"]
    CREDIT --> WINNER{"Which model\ngets more credits?"}

    style START fill:#4A90D9,color:#fff
    style MERGED fill:#E8A838,color:#fff
    style WINNER fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Aspect | A/B Test | Interleaving |
|---|---|---|
| **Sensitivity** | Low — compares two separate groups | High — same user sees both models |
| **Sample size needed** | Large (thousands per group) | Small (10–100x fewer users) |
| **Metric** | Any metric | Click-based only |
| **Complexity** | Simple | More complex to implement |
| **Best for** | General experiments | Ranking/recommendation model comparison |

**Interview tip:** Mention interleaving when discussing ranking systems. It shows depth — most candidates only know A/B testing.

---

## Ramp-Up Strategy

Never go from 0% to 100% traffic instantly. Use a staged ramp-up.

```mermaid
flowchart LR
    SHADOW["Shadow Mode\n(0% traffic,\nlog only)"] --> ONE["1%\n(Canary)"]
    ONE --> FIVE["5%\n(Initial test)"]
    FIVE --> TWENTYFIVE["25%\n(Validation)"]
    TWENTYFIVE --> FULL["100%\n(Full rollout)"]

    style SHADOW fill:#6C757D,color:#fff
    style ONE fill:#D9534F,color:#fff
    style FIVE fill:#E8A838,color:#fff
    style TWENTYFIVE fill:#4A90D9,color:#fff
    style FULL fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Stage | Traffic % | Duration | Purpose | Gate to Next Stage |
|---|---|---|---|---|
| **Shadow** | 0% (log only) | 1–3 days | Validate model outputs, no user impact | Logs match expectations |
| **Canary** | 1% | 1–2 days | Detect catastrophic failures | No errors, latency OK |
| **Initial** | 5% | 3–5 days | Detect significant regressions | Guardrail metrics pass |
| **Validation** | 25% | 5–7 days | Measure statistical significance | Metric improvement confirmed |
| **Full rollout** | 100% | Ongoing | Complete deployment | — |

### Rollback Triggers

Define these **before** starting the experiment:

| Trigger | Threshold | Action |
|---|---|---|
| **Error rate spike** | > 2x baseline | Immediate rollback |
| **Latency p99 regression** | > 50% increase | Immediate rollback |
| **Metric drop** | > 2σ below control | Pause ramp, investigate |
| **Business metric drop** | Any significant drop | Pause ramp, investigate |
| **User complaints** | Significant increase | Investigate, potentially rollback |

---

## Guardrail Metrics

Guardrail metrics are metrics you monitor to ensure the experiment doesn't cause harm, even if the primary metric improves.

| Category | Guardrail Metric | What It Catches |
|---|---|---|
| **System** | Latency p99, error rate, CPU/GPU usage | Infrastructure regression |
| **User experience** | Bounce rate, session length, user complaints | UX degradation |
| **Business** | Revenue per user, ad impressions, subscription churn | Business harm |
| **Fairness** | Metric parity across demographics, geographic equity | Bias introduction |
| **Content quality** | Diversity, freshness, safety flags | Echo chambers, stale content |

**Interview tip:** Always propose 2–3 guardrail metrics alongside your primary metric. "We'll optimize for CTR, but guardrail against latency regression, diversity loss, and user complaints."

---

## GenAI Evaluation

Evaluating generative AI models is fundamentally harder than evaluating classifiers. The output is open-ended, and automated metrics are weak proxies for quality.

### Human Evaluation

| Method | Description | Cost | Reliability |
|---|---|---|---|
| **Side-by-side** | Human compares two model outputs | High | High — direct comparison |
| **Likert scale** | Human rates output 1–5 on dimensions (fluency, accuracy) | Medium | Moderate — subjective |
| **A/B preference** | Human picks which output is better | Medium | High |
| **Expert review** | Domain expert evaluates correctness | Very high | Very high |

### LLM-as-Judge

Using a large LLM to evaluate smaller LLM outputs is increasingly common.

| Dimension | What to Evaluate | Prompt Pattern |
|---|---|---|
| **Relevance** | Does the response address the query? | "Rate relevance 1–5 given the query..." |
| **Accuracy** | Is the information factually correct? | "Check against reference answer..." |
| **Coherence** | Is the response logically consistent? | "Rate coherence and flow 1–5..." |
| **Safety** | Does the response contain harmful content? | "Flag any harmful, biased, or unsafe content..." |
| **Faithfulness** | For RAG: does the response follow the retrieved context? | "Check if claims are supported by context..." |

**Calibration:** Always validate LLM-as-judge scores against human judgments. Compute agreement (Cohen's kappa) before trusting automated evaluation at scale.

### GenAI-Specific Metrics

| Metric | What It Measures | Limitations |
|---|---|---|
| **Pass@K** | Code generation: does any of K samples pass tests? | Needs test suites |
| **FactScore** | Atomic fact verification against knowledge base | Needs ground truth |
| **Hallucination rate** | % of claims not supported by source | Hard to automate reliably |
| **Instruction following** | Does output follow constraints (format, length) | Can be checked programmatically |
| **RAG faithfulness** | Is the answer grounded in retrieved documents? | LLM-as-judge needed |

---

## Experiment Platforms

Major tech companies have built sophisticated experiment platforms. Knowing their approaches shows depth.

| Company | Key Innovation | Approach |
|---|---|---|
| **Netflix** | Interleaving for ranking, many concurrent experiments | Statistically rigorous, interleaving for recommendation |
| **Uber** | XP platform, cluster-based randomization | Handles network effects, geographic experiments |
| **Airbnb** | Experiment reporting framework, metric trees | Automated guardrail checks, metric hierarchies |
| **Microsoft** | Continuous experimentation, online metrics | Large-scale, trust in online over offline |
| **Google** | Overlapping experiments, layers | Multiple experiments share traffic without interference |

### Key Design Principles

1. **One primary metric per experiment.** Avoid the temptation to optimize many metrics simultaneously.
2. **Pre-register everything.** Hypothesis, metrics, duration, segments — before looking at results.
3. **Automate guardrails.** Don't rely on humans to check every experiment.
4. **Make it easy to run experiments.** Low friction = more experiments = faster iteration.
5. **Log everything.** You can't analyze what you didn't log.

---

## Interview Angle

### What Interviewers Look For

1. **Offline/online gap awareness.** "Offline AUC improved, but I'd validate with an A/B test before full rollout. Offline metrics are proxies — online is ground truth."

2. **Experiment design rigor.** "I'd pre-register CTR as the primary metric, set α=0.05 with 80% power, and run for at least two weeks to capture weekly patterns. I'd guardrail against latency and diversity."

3. **Pitfall awareness.** "I'd check for novelty effects by looking at the metric trajectory over time, not just the aggregate. I'd also verify the sample ratio matches the intended split."

4. **Evaluation breadth.** "For offline evaluation, I'd use a temporal split to avoid data leakage. For model comparison, I'd consider interleaving since it's more sensitive for ranking systems. For the production rollout, I'd use a staged ramp from 1% to 100%."

5. **GenAI evaluation knowledge.** "For the LLM outputs, I'd use LLM-as-judge for automated scoring at scale, calibrated against human side-by-side evaluations. I'd track hallucination rate and faithfulness to the retrieved context."

### Common Questions

- "How would you evaluate this model offline before deploying?"
- "Design an A/B test for this feature. What's your primary metric? How long do you run it?"
- "Your offline metric improved but the A/B test shows no effect. What happened?"
- "How would you detect and handle novelty effects in your experiment?"
- "How do you evaluate the quality of LLM-generated text?"
- "What guardrail metrics would you monitor during this experiment?"

### Red Flags to Avoid

- Using random splits on temporal data.
- Not discussing statistical significance or sample size.
- Ignoring experiment pitfalls (novelty, p-hacking, interference).
- Only knowing A/B tests — interleaving and bandits show depth.
- Forgetting guardrail metrics — you need to detect harm, not just measure improvement.
- Not mentioning the offline-to-online validation gap.
- For GenAI: relying solely on automated metrics without human calibration.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must you use temporal splits instead of random splits when evaluating a recommendation model trained on time-series data?", "options": ["Temporal splits are computationally cheaper", "Random splits leak future information into the training set, giving overly optimistic results", "Temporal splits always produce larger test sets", "Random splits cause the model to overfit to the test set"], "correct": 1, "explanation": "Random splits on temporal data can place future events in the training set and past events in the test set, leaking information the model could not have seen in production. Temporal splits train on past data and test on future data, matching the real deployment scenario."}, {"question": "What is the purpose of running an A/B test for at least one full week before evaluating results?", "options": ["To reduce compute costs by batching analysis", "To capture day-of-week effects since weekend behavior differs from weekday behavior", "To ensure the novelty effect wears off completely", "To allow the model to retrain on new data"], "correct": 1, "explanation": "User behavior varies significantly by day of week — weekends, weekdays, and holidays show different patterns. Running for at least one full week ensures your experiment captures this natural variation, preventing confounding by day-of-week effects."}, {"question": "What is interleaving in the context of evaluating ranking models, and why is it more sensitive than A/B testing?", "options": ["Interleaving runs two sequential A/B tests for comparison", "Interleaving merges both models&#39; rankings into one list shown to every user, so each user implicitly evaluates both models, requiring far fewer users to detect a difference", "Interleaving is a form of cross-validation used during training", "Interleaving randomly switches between models for each request"], "correct": 1, "explanation": "In interleaving (e.g., team-draft interleaving), both models&#39; results are merged into a single ranked list shown to the same user. Since each user sees items from both models, per-user comparisons eliminate between-user variance, making interleaving 10-100x more sensitive than A/B tests for ranking."}, {"question": "What is the primary risk of checking A/B test results daily and stopping when the result is significant?", "options": ["It wastes compute resources", "It inflates the false positive rate because repeated peeking increases the chance of seeing a spurious significant result", "It causes the treatment group to behave differently", "It introduces network effects between control and treatment groups"], "correct": 1, "explanation": "Checking results repeatedly and stopping when significant is called peeking. With repeated looks at the data, the probability of seeing a false positive exceeds the nominal alpha level. Sequential testing methods with always-valid p-values or pre-defined stop dates are the correct approach."}, {"question": "For evaluating LLM-generated text, why must LLM-as-judge scores be calibrated against human annotations?", "options": ["LLM judges are always perfectly aligned with human preferences", "LLM judges have known biases such as position bias, verbosity bias, and self-preference that can distort scores", "Human annotations are cheaper to obtain than LLM judge evaluations", "LLM judges cannot evaluate faithfulness or coherence"], "correct": 1, "explanation": "LLM judges exhibit systematic biases — they tend to prefer longer responses (verbosity bias), responses listed first (position bias), and outputs from the same model family (self-preference). Calibrating against human judgments with metrics like Cohen&#39;s kappa ensures the automated scores are trustworthy before scaling up."}]'></div>

<div class="flashcard-deck" data-deck-id="evaluation-and-experimentation" data-cards='[
  {"front": "Why must you use temporal splits instead of random splits for time-series data?", "back": "Random splits leak future information into the training set, giving overly optimistic results that don't match production performance."},
  {"front": "Why run an A/B test for at least one full week?", "back": "To capture day-of-week effects since weekend behavior differs significantly from weekday behavior."},
  {"front": "What is interleaving and why is it more sensitive than A/B testing?", "back": "Both model rankings are merged into one list shown to every user, eliminating between-user variance and needing 10-100x fewer users."},
  {"front": "What is the primary risk of peeking at A/B test results daily?", "back": "It inflates the false positive rate -- with 20 daily peeks at p<0.05, the chance of a false positive is about 64%."},
  {"front": "Why must LLM-as-judge scores be calibrated against human annotations?", "back": "LLM judges have known biases (position bias, verbosity bias, self-preference) that can distort scores."},
  {"front": "What are the stages of a ramp-up strategy for model deployment?", "back": "Shadow mode (0%), canary (1%), initial test (5%), validation (25%), full rollout (100%) -- each with specific gates to proceed."}
]'></div>
