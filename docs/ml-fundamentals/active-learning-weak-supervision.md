---
title: "Active Learning & Weak Supervision"
tags:
  - ml-fundamentals
  - active-learning
  - weak-supervision
  - data-centric-ai
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Active Learning & Weak Supervision

Labeling data is expensive. Active learning selects the most informative samples to label, maximizing model improvement per annotation dollar. Weak supervision generates noisy labels programmatically, bypassing manual annotation entirely. Together, they form the core of data-centric strategies for reducing labeling costs.

## TL;DR

Getting labeled training data is expensive — humans have to look at each example and assign a label. Two strategies make this much cheaper. **Active learning**: instead of labeling data randomly, ask the model which examples it is most confused about, then only label those. You spend your annotation budget on the data that teaches the model the most. **Weak supervision**: write simple rules or use an LLM to automatically assign noisy labels to large amounts of data — instead of having a human label each example, you write "if this email contains the word 'invoice', label it as billing-related." The labels won't be perfect, but if you have enough of them, the model learns despite the noise. LLMs like GPT-4 or Claude have dramatically changed the economics here — they can label data at near-human quality for a tiny fraction of the human cost.

## Intuition

Imagine you're a teacher with a stack of 10,000 homework problems to grade, but you can only grade 500. Active learning is like choosing the 500 problems where students are most confused — grading those teaches you the most about what students don't understand. Random sampling wastes effort grading easy problems the model already handles.

Weak supervision is like asking three teaching assistants to grade all 10,000 problems using different rubrics. Each TA makes mistakes, but by combining their grades intelligently (learning which TA is reliable for which type of problem), you get a reasonable grade for every problem without grading any yourself.

## How It Works

### Active Learning Loop

```mermaid
graph TD
    A["Start: Small labeled set L, large unlabeled pool U"] --> B[Train model on L]
    B --> C[Score all samples in U]
    C --> D["Select most informative samples (query strategy)"]
    D --> E[Send to human annotator]
    E --> F[Add labeled samples to L]
    F --> G{Budget exhausted?}
    G -->|No| B
    G -->|Yes| H[Final model]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Query Strategies

**Uncertainty Sampling**: Select samples where the model is least confident.

For classification:

$$x^* = \argmax_{x \in U} H(p(y|x))$$

<!-- eli5-skip: explained in prose above -->

where $H$ is the entropy of the predicted distribution. High entropy = high uncertainty.

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to label the questions that teach the model the most. A student evenly torn between all four options has no idea — that's high entropy, meaning the model is truly lost. The formula **H(p(y|x))** measures exactly that confusion. Active learning therefore picks the samples with the highest entropy **H**, because grading the model's blind spots improves it fastest, so the most confused example becomes the next to label.

For regression: Select samples with highest predictive variance.

**Margin Sampling**: Select samples where the difference between the top-two predicted probabilities is smallest:

$$x^* = \argmin_{x \in U} (p(y_1|x) - p(y_2|x))$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Margin sampling hunts for the calls the model can't make up its mind on. It looks at the gap between the model's top choice **p(y₁|x)** and its runner-up **p(y₂|x)**. When those two are nearly tied, the sample is genuinely hard and a human label is especially valuable. So this method targets the tightest races, where a label clears up the most confusion.

These are the samples the model finds hardest to distinguish between its top choices.

**Query-by-Committee (QBC)**: Train an ensemble of models. Select samples where they disagree most:

$$x^* = \argmax_{x \in U} \text{KL}(p_i(y|x) \| p_{\text{avg}}(y|x))$$

<!-- eli5-skip: explained in prose above -->

or simply vote entropy:

$$x^* = \argmax_{x \in U} -\sum_c \frac{V(c)}{C} \log \frac{V(c)}{C}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to find samples where your models genuinely disagree. Query-by-Committee trains several models and watches them vote; if five judges split three-to-two on a routine, that argument signals real uncertainty. The vote-entropy formula counts how evenly the votes **V(c)** spread across classes **C**. A 50/50 split means maximum disagreement, so that sample is the most worth labeling next.

where $V(c)$ is the number of committee members voting for class $c$.

**Diversity Sampling**: Pure uncertainty sampling can select redundant samples (all from the same region of the input space). Adding a diversity constraint ensures selected samples cover different parts of the data distribution:

$$x^* = \argmax_{x \in U} \alpha \cdot \text{uncertainty}(x) + (1 - \alpha) \cdot \text{diversity}(x)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The trap with pure uncertainty sampling is grabbing ten hard puzzles from the same chapter and learning nothing new. Diversity sampling fixes this by blending two goals: how confusing each puzzle is, **uncertainty(x)**, with how different it is from what you already picked, **diversity(x)**. The knob **α** sets the mix — high **α** favors the hardest puzzles, low **α** favors spreading across chapters. The result teaches the model broadly instead of hammering one narrow region.

Diversity can be measured by farthest-first traversal in embedding space or clustering-based selection.

### When Active Learning Fails

Active learning has important practical limitations:

- **Calibrated uncertainty needed**: If the model's confidence doesn't reflect actual accuracy (poor calibration), uncertainty sampling selects noise, not informative samples. Fix: calibrate the model (temperature scaling, Platt scaling) before querying.
- **Cold start**: With very few labeled samples, the model is too unreliable to identify informative samples. Start with random sampling, then switch to active learning.
- **Batch mode redundancy**: Selecting $k$ samples at once (batch active learning) can be redundant. Use techniques like BADGE (batch active learning by diverse gradient embeddings) to select diverse batches.
- **Annotation cost variation**: Some samples cost 10× more to label than others (ambiguous images vs clear ones). Cost-aware active learning weights selection by annotation cost.
- **Domain shift**: If the unlabeled pool has a different distribution than the test set, active learning may select samples that don't improve test performance.

### Weak Supervision: Labeling Functions

Weak supervision (Ratner et al., 2016) generates noisy labels programmatically using **labeling functions** (LFs):

```python
# Example labeling functions for sentiment analysis
def lf_positive_words(text):
    """Label positive if contains positive words."""
    pos_words = {"great", "excellent", "amazing", "love"}
    if any(w in text.lower() for w in pos_words):
        return 1  # positive
    return -1  # abstain

def lf_negative_words(text):
    """Label negative if contains negative words."""
    neg_words = {"terrible", "awful", "hate", "worst"}
    if any(w in text.lower() for w in neg_words):
        return 0  # negative
    return -1  # abstain

def lf_exclamation(text):
    """Label positive if has exclamation marks and positive words."""
    if "!" in text and any(w in text.lower() for w in {"great", "love"}):
        return 1
    return -1
```

Each LF can abstain (return -1) when it has no opinion. LFs are noisy — each makes mistakes on some fraction of samples.

### The Label Model

The label model learns the accuracies and correlations of the labeling functions without access to ground truth:

$$P(\Lambda, y) = P(y) \prod_i P(\lambda_i | y, \text{deps}_i)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to fuse several noisy guesses into one trustworthy label. Think of three friends each guessing whether a movie is good; some agree more often, and one only speaks up for comedies. The label model learns how accurate each labeling function **λᵢ** tends to be and how they correlate through **depsᵢ**, then blends all their guesses into a smarter estimate. You never need the true answer — the model figures out who is trustworthy from the patterns alone.

where $\Lambda = (\lambda_1, \ldots, \lambda_m)$ are the LF outputs and $\text{deps}_i$ captures correlations between LFs.

The label model estimates each LF's accuracy (probability of correct label when it doesn't abstain) and outputs probabilistic labels:

$$\hat{P}(y = c | \Lambda) \propto P(y = c) \prod_i P(\lambda_i | y = c)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The aim is to combine many slightly-off guesses into a cleaner one. Each labeling function **λᵢ** contributes a tinted drop of evidence, and the formula above blends every drop, weighting each by how often it has been right before. The mixed result is a richer, more accurate color **P(y=c|Λ)** than any single drop could give. Those blended colors become the probabilistic labels you train your final model on.

### Snorkel-Style Pipeline

```mermaid
graph TD
    A[Unlabeled Data] --> B[Labeling Functions]
    B --> C["LF Outputs (noisy, sparse)"]
    C --> D[Label Model]
    D --> E["Probabilistic Labels (dense, weighted)"]
    E --> F[Train Downstream Model]
    F --> G[End Model]

    H[Domain Knowledge] --> B
    I[Pattern Matching] --> B
    J[External Resources] --> B
    K[Databases/Heuristics] --> B

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Three-stage pipeline**:
1. **Write LFs**: Domain experts write heuristic labeling functions
2. **Label model**: Combines LF outputs into probabilistic labels, learning LF accuracies without ground truth
3. **End model**: Train a discriminative model on the probabilistic labels

The end model typically outperforms any individual LF because it learns to handle the noise and can generalize beyond the heuristics.

### LLMs as Labelers

LLMs have fundamentally changed the economics of weak supervision:

| Approach | Cost per label | Quality | Scale |
|----------|---------------|---------|-------|
| Human annotator | $0.50–$5.00 | High | Limited |
| Traditional LFs | ~$0 | Variable | Unlimited |
| LLM labeling (GPT-4) | $0.01–$0.10 | Near-human | Unlimited |
| LLM + human review | $0.10–$1.00 | High | High |

**LLM-as-labeler workflow**:
1. Write a prompt that describes the labeling task with examples
2. Run the LLM on the unlabeled pool
3. Optionally filter by confidence or have humans review a sample
4. Train a smaller, cheaper model on the LLM labels

This has become the default approach for many practical ML projects. The cost of labeling 100K examples with GPT-4 is often less than the engineering time to write traditional labeling functions.

**Caveats**: LLM labels can have systematic biases (the LLM's own biases transfer to the labels), may not match your specific annotation guidelines, and require careful validation on a human-labeled sample.

### Data-Centric AI

Data-centric AI shifts focus from model architecture to data quality:

**Key principles**:
- Fix the data, not the model: most model failures trace back to data issues
- Consistent labels matter more than label quantity
- Systematic error analysis drives improvement
- Measure data quality, not just model accuracy

**Practical workflow**:
1. Train a baseline model
2. Error analysis: categorize failures (label errors, ambiguous cases, missing features, distribution shift)
3. Fix data issues (correct labels, add missing features, collect diverse examples)
4. Re-train and measure improvement
5. Repeat

Active learning and weak supervision are tools in the data-centric toolkit — they help you get more and better labels with less effort.

## Key Equations

### Uncertainty Sampling (Entropy)

Select samples where the model's predicted class distribution has the highest entropy:

$$x^* = \argmax_{x \in U} -\sum_c p(y=c|x) \log p(y=c|x)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to find the prediction the model is most uncertain about. A weather app unsure whether it'll rain, snow, or shine — each at 33 % — has a flat, maximally confusing distribution. The formula **−Σ p(y=c|x) log p(y=c|x)** rewards exactly that spread: the more evenly the probabilities **p(y=c|x)** are shared across classes **c**, the higher the score. Pick the highest-scoring sample, label it, and that one annotation teaches the model the most.

High entropy means the model is unsure — labeling these samples is most informative.

### Margin Sampling

Margin sampling looks at the gap between the top-two class probabilities:

$$x^* = \argmin_{x \in U} (p(y_1|x) - p(y_2|x))$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Margin sampling targets the choices the model can barely make. When two pizza toppings are nearly tied in popularity, you can't decide — and neither can the model. The gap **p(y₁|x) − p(y₂|x)** between its top two guesses is razor-thin in exactly those cases. A small margin signals genuine uncertainty between its best picks, so that sample is the most valuable one to send for human review.

A small margin means the model can't distinguish between the top choices.

### Label Model (Naive Bayes assumption)

The label model combines sparse, noisy LF outputs into a single probabilistic label for each example. Under a Naive Bayes assumption, the LFs are treated as conditionally independent given the true label:

$$P(y | \Lambda) \propto P(y) \prod_{i: \lambda_i \neq -1} P(\lambda_i | y)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to combine many partial opinions into one reliable verdict. A jury votes guilty, not-guilty, or abstains, and the Naive Bayes label model multiplies together only the jurors who actually voted, weighting each by how accurate that juror tends to be **P(λᵢ|y)**. It also starts from a prior belief **P(y)** about how common guilt is. The product **P(y) ∏ P(λᵢ|y)** yields a combined verdict far more reliable than any single juror's.

Aggregating multiple noisy LFs yields a training label that's more reliable than any single one.

### Expected Model Change

Expected model change selects samples whose gradient magnitude is largest.

$$x^* = \argmax_{x \in U} \left\|\nabla_\theta \mathcal{L}(\theta; x, \hat{y})\right\|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The aim is to pick the sample that would change the model the most. The gradient **∇_θ ℒ** points in the direction the model's weights **θ** would shift if it trained on a particular example. The formula selects the sample whose gradient has the largest magnitude — the one that would yank the weights hardest. Labeling it causes the biggest improvement per annotation, so you learn the most from a single label.

Select the sample that would change the model parameters the most.

### BADGE (Batch Active Learning)

Selects $k$ samples by clustering the gradient embeddings of the last layer, ensuring diversity in the gradient space.

## Code Implementation

### Active Learning Loop

```python
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score

class ActiveLearner:
    """Simple active learning with uncertainty sampling."""

    def __init__(self, model, n_initial=20, n_query=10):
        self.model = model
        self.n_initial = n_initial
        self.n_query = n_query

    def uncertainty_scores(self, X):
        """Compute entropy-based uncertainty for each sample."""
        probs = self.model.predict_proba(X)
        entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
        return entropy

    def query(self, X_pool, n_query=None):
        """Select the most uncertain samples from the pool."""
        n = n_query or self.n_query
        uncertainties = self.uncertainty_scores(X_pool)
        return np.argsort(uncertainties)[-n:]  # top-n most uncertain

    def train_loop(self, X_labeled, y_labeled, X_pool, y_pool, X_test, y_test,
                   n_rounds=10):
        """Run active learning for multiple rounds."""
        scores = []

        for round_i in range(n_rounds):
            # Train on labeled data
            self.model.fit(X_labeled, y_labeled)
            acc = accuracy_score(y_test, self.model.predict(X_test))
            scores.append(acc)
            print(f"Round {round_i}: labeled={len(X_labeled)}, accuracy={acc:.3f}")

            if len(X_pool) == 0:
                break

            # Query most uncertain samples
            query_idx = self.query(X_pool)

            # Add to labeled set
            X_labeled = np.vstack([X_labeled, X_pool[query_idx]])
            y_labeled = np.concatenate([y_labeled, y_pool[query_idx]])
            X_pool = np.delete(X_pool, query_idx, axis=0)
            y_pool = np.delete(y_pool, query_idx, axis=0)

        return scores


# Run experiment
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                           n_redundant=2, random_state=42)
X_test, y_test = X[800:], y[800:]
X_pool_full, y_pool_full = X[:800], y[:800]

# Random initial labels
np.random.seed(42)
init_idx = np.random.choice(800, 20, replace=False)
X_labeled = X_pool_full[init_idx]
y_labeled = y_pool_full[init_idx]
X_pool = np.delete(X_pool_full, init_idx, axis=0)
y_pool = np.delete(y_pool_full, init_idx, axis=0)

model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
learner = ActiveLearner(model, n_query=10)
scores = learner.train_loop(X_labeled, y_labeled, X_pool, y_pool, X_test, y_test)
```

## Interview Angle

**What interviewers ask:**

- "How would you reduce labeling costs?" — Three complementary strategies: (1) Active learning to select the most informative samples for annotation, starting with uncertainty-based selection; (2) Weak supervision using labeling functions or LLMs to generate noisy labels for the full dataset; (3) Data-centric error analysis to identify and fix the highest-impact data issues. In practice, LLM labeling has become the default first approach for many tasks.
- "What is weak supervision and how does it work?" — Weak supervision generates noisy labels programmatically using labeling functions (LFs) — heuristic rules, pattern matches, external resources, and now LLMs. A label model learns each LF's accuracy without ground truth and produces probabilistic labels. A downstream model is then trained on these probabilistic labels, typically outperforming any individual LF.
- "How does uncertainty sampling work and when does it fail?" — Uncertainty sampling selects samples where the model's predicted probability distribution has highest entropy. It works when the model is well-calibrated and the uncertainty is meaningful. It fails when: the model is poorly calibrated (use calibration first), the pool is too large (computational cost), samples are redundant (use diversity sampling), or annotation cost varies across samples.
- "What is the difference between active learning and weak supervision?" — Active learning reduces the number of samples that need labeling by selecting the most informative ones. Weak supervision generates labels for all samples using cheap heuristics. They're complementary: you can use weak supervision to label the bulk of the data, then active learning to select the most valuable samples for human verification.
- "How have LLMs changed the labeling landscape?" — LLMs can label data at near-human quality for a fraction of the cost ($0.01–$0.10 per label vs $0.50–$5.00 for human annotators). This has made LLM-as-labeler the default first approach for many practical ML projects. Caveats: LLM labels can have systematic biases, may not match specific annotation guidelines, and require validation on a human-labeled sample.
- "What is data-centric AI?" — Shifting focus from model architecture to data quality. Key insight: most model failures trace back to data issues (label errors, missing features, distribution shift). Fix the data, not the model. Systematic error analysis, consistent labeling, and measuring data quality are the core practices.

**What they look for:**

- Understanding of the active learning loop and query strategies
- Knowledge of weak supervision (labeling functions, label model)
- Awareness of practical limitations and when each approach fails
- Modern perspective: LLMs as labelers, data-centric AI

## Common Mistakes & Misconceptions

- **Using active learning with an uncalibrated model**: If the model's confidence doesn't reflect accuracy, uncertainty sampling selects noise. Always calibrate the model (temperature scaling) before using it for active learning queries.
- **Ignoring diversity in batch active learning**: Selecting the top-$k$ most uncertain samples often results in $k$ nearly identical samples from the same region. Use BADGE or clustering-based selection to ensure diversity.
- **Writing too few labeling functions**: Weak supervision works best with many complementary LFs. Each LF covers a different aspect of the problem. Aim for coverage: every sample should be labeled by at least 2-3 LFs.
- **Validating weak supervision on biased data**: If you validate the label model's quality using the same biased data, you'll overestimate performance. Always hold out a clean, human-labeled evaluation set.
- **Assuming LLM labels are ground truth**: LLM labels are noisy and can have systematic biases. Always validate on a human-labeled sample and measure agreement. Use LLM labels as a starting point, not a replacement for quality control.
- **Confusing active learning with curriculum learning**: Curriculum learning orders training samples by difficulty. Active learning selects which samples to label. They're orthogonal — you can combine them.

## Connections

- **[Cross-Validation](cross-validation.md)**: Active learning and weak supervision require careful evaluation. Use a held-out human-labeled test set, not LLM-generated labels, for final evaluation.
- **[Self-Supervised Learning](../deep-learning/training-practices/self-supervised-learning.md)**: SSL reduces the need for labels entirely by learning from data structure. It complements active learning — use SSL for pretraining, then active learning for efficient fine-tuning.
- **[Knowledge Distillation](../deep-learning/training-practices/knowledge-distillation.md)**: LLM-as-labeler is a form of distillation — the LLM teacher generates labels for the student model. The quality-cost tradeoff is similar.
- **[Regularization](regularization.md)**: Probabilistic labels from weak supervision act as a form of soft regularization, preventing the model from being overconfident on noisy labels.
- **[Evaluation Metrics](evaluation-metrics/classification-metrics.md)**: Measuring the quality of weak labels requires agreement metrics (Cohen's kappa, Krippendorff's alpha) and comparison against human labels.
- **[Causal Inference](causal-inference/causal-inference-fundamentals.md)**: When labeling functions use heuristics that may encode biases, causal reasoning can help identify and correct for spurious correlations in the labels.

## Where to go next

- Continue your journey with [Self-Supervised Learning](../deep-learning/training-practices/self-supervised-learning.md)
- Explore [Privacy-Preserving ML](privacy-preserving-ml.md) for data protection
- See [Synthetic Data Generation](../genai/synthetic-data/index.md) for another labeling approach
- For a complete glossary of terms, see the [Glossary](../resources/glossary.md)

## Knowledge Check

??? question "How does uncertainty sampling select samples for labeling?"
    Uncertainty sampling selects samples where the model's predicted class distribution has highest entropy — meaning the model is least confident about the correct label. For classification, this is $x^* = \argmax_{x \in U} H(p(y|x))$ where $H$ is entropy. The intuition: labeling these samples provides the most information because the model currently can't distinguish between competing predictions.

??? question "What are labeling functions in weak supervision and how does the label model work?"
    Labeling functions are heuristic rules that programmatically assign noisy labels to unlabeled data (keyword matching, pattern rules, external databases, LLM predictions). Each LF can abstain when it has no opinion. The label model learns each LF's accuracy and correlations without access to ground truth, then combines their outputs into probabilistic labels using a graphical model that accounts for LF dependencies.

??? question "When does active learning fail and what can you do about it?"
    Active learning fails when: (1) the model is poorly calibrated — fix with temperature scaling; (2) the initial labeled set is too small — start with random sampling; (3) selected samples are redundant — use diversity sampling or BADGE; (4) annotation cost varies — use cost-aware selection; (5) domain shift between pool and test set — filter pool for relevance. In all cases, validate active learning against random sampling to confirm it's actually helping.

??? question "How have LLMs changed the weak supervision landscape?"
    LLMs can label data at near-human quality for $0.01–$0.10 per label, compared to $0.50–$5.00 for human annotators. This has made LLM-as-labeler the default first approach for many tasks, often replacing traditional labeling functions. The workflow: prompt the LLM with task description and examples, run on unlabeled data, validate on a human-labeled sample, then train a smaller model on the LLM labels. Caveats: LLM labels can have systematic biases and may not match specific annotation guidelines.

??? question "What is the data-centric AI perspective on model improvement?"
    Data-centric AI argues that most model failures trace back to data issues — label errors, ambiguous examples, missing features, or distribution shift — not model architecture. The workflow: train a baseline, perform systematic error analysis to categorize failures, fix the highest-impact data issues (correct labels, add features, collect diverse examples), retrain, and repeat. The model is secondary; data quality is primary.

<div class="flashcard-deck" data-deck-id="active-learning-weak-supervision" data-cards='[{"front": "How does uncertainty sampling select samples for labeling?", "back": "Uncertainty sampling selects samples where the model predicted class distribution has highest entropy, meaning the model is least confident. Labeling these provides the most information per annotation."}, {"front": "What are labeling functions in weak supervision and how does the label model work?", "back": "Labeling functions are heuristic rules that programmatically assign noisy labels. The label model learns each function accuracy without ground truth and combines outputs into probabilistic labels."}, {"front": "When does active learning fail?", "back": "Active learning fails when the model is poorly calibrated, the initial labeled set is too small, selected samples are redundant, annotation costs vary, or domain shift exists between pool and test sets."}, {"front": "How have LLMs changed the weak supervision landscape?", "back": "LLMs can label data at near-human quality for a fraction of human cost, making LLM-as-labeler the default first approach for many tasks. They often replace traditional labeling functions."}, {"front": "What is the data-centric AI perspective on model improvement?", "back": "Most model failures trace back to data issues like label errors and distribution shift, not model architecture. Fix the data first, perform systematic error analysis, and improve data quality iteratively."}, {"front": "What is the difference between active learning and curriculum learning?", "back": "Curriculum learning orders training samples by difficulty during training. Active learning selects which samples to label before training. They are orthogonal and can be combined."}]'></div>

