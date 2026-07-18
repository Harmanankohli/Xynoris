---
title: "ML Fairness and Bias for Classical ML"
tags:
  - ml-fundamentals
  - fairness
  - bias
  - "difficulty: intermediate"
  - "company: meta"
  - "company: google"
  - "company: linkedin"
last_reviewed: 2026-07
---

# ML Fairness and Bias for Classical ML

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Classification Metrics](evaluation-metrics/classification-metrics.md)
    - [Evaluation and Experimentation](../ml-system-design/framework/evaluation-and-experimentation.md)

## TL;DR

ML fairness is about ensuring models don't systematically disadvantage protected groups (people of certain races, genders, ages, etc.). The tricky part: there are multiple reasonable definitions of "fair," and it's mathematically impossible to satisfy all of them at once. For example: "the model should approve loans at equal rates for different groups" and "the model should be equally accurate for all groups" can conflict when the underlying default rates differ. Bias can enter through training data (historical data reflects past discrimination), labeling (humans labeling data bring their own biases), or feature selection (using a zip code can be a proxy for race). Fixes can happen before training (fix the data), during training (constrain the model), or after training (adjust the outputs). In interviews, this tests your judgment — you're expected to reason through trade-offs, not recite definitions.

## Intuition

Imagine a hiring model trained on 10 years of hiring decisions. If the company historically hired fewer women for engineering roles, the model learns "male" correlates with "hired" — not because men are better engineers, but because the training data reflects historical bias. The model perpetuates and amplifies this bias at scale.

Fairness in ML is like fairness in law: you need to define what "fair" means before you can measure it. And just like legal fairness, different definitions conflict. A loan model that approves the same *rate* across groups (demographic parity) might not be equally *accurate* across groups (equalized odds). Choosing which definition matters is a product and policy decision, not just a technical one.

## How It Works

### Fairness Mitigation Pipeline

```mermaid
graph LR
    A[Biased Data] --> B[Pre-Processing]
    B --> C[Resampling, Reweighting]
    C --> D[In-Processing]
    D --> E[Constrained Optimization, Adversarial]
    E --> F[Post-Processing]
    F --> G[Threshold Adjustment]
    G --> H[Fair Model]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Why Fairness Matters in ML Systems

Real-world ML systems make high-stakes decisions:

- **Lending:** Credit scoring models that deny loans disproportionately to minority applicants
- **Hiring:** Resume screening that penalizes female candidates (Amazon's scrapped tool)
- **Criminal justice:** Recidivism prediction (COMPAS) with higher false positive rates for Black defendants
- **Ads targeting:** Job ads shown preferentially to certain demographics
- **Healthcare:** Risk prediction models that undercount symptoms in underrepresented groups

Legal frameworks exist: ECOA (Equal Credit Opportunity Act), Title VII (employment), EU AI Act (high-risk classification), NYC Local Law 144 (automated hiring tools must be audited annually).

### Fairness Definitions (with Math)

Let $A$ be the protected attribute (e.g., gender, race), $\hat{Y}$ the model prediction, and $Y$ the true outcome.

**Demographic parity (statistical parity):**

$$P(\hat{Y}=1|A=0) = P(\hat{Y}=1|A=1)$$

<!-- eli5-skip: explained in prose above -->

The model approves the same fraction of each group. Simple but ignores actual qualifications — a model that randomly approves 50% of each group satisfies this.

**Equalized odds:**

$$P(\hat{Y}=1|A=0, Y=y) = P(\hat{Y}=1|A=1, Y=y) \quad \forall y \in \{0,1\}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain goal is that a model's decisions don't unfairly favor one group. **Demographic parity** insists the pass rate be the same for every group **A**, even ignoring who was actually ready. **Equalized odds** is stricter: among students who truly know the material **Y=1**, pass rates must match, and among those who don't **Y=0**, false-pass rates must match too. Parity is easy to measure; equalized odds is far harder to satisfy when groups start from different places, because it demands the model be equally accurate for everyone.

Both true positive rate and false positive rate are equal across groups. The model is equally accurate for each group.

**Equal opportunity (relaxed equalized odds):**

$$P(\hat{Y}=1|A=0, Y=1) = P(\hat{Y}=1|A=1, Y=1)$$

<!-- eli5-skip: explained in prose above -->

Only requires equal true positive rates — the model correctly identifies qualified candidates at the same rate across groups.

**Calibration across groups:**

$$P(Y=1|\hat{Y}=p, A=0) = P(Y=1|\hat{Y}=p, A=1) \quad \forall p$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The aim is that a stated probability means the same thing for every patient. When a doctor says '80 % chance of disease,' calibration demands that predicted probability **p** line up with the same actual rate across groups **A**. Equal opportunity focuses narrowly on catching true positives fairly, while calibration makes the entire probability scale honest for everyone. You can only satisfy both at once when the underlying base rates happen to be equal.

Among examples the model scores as $p$ probability of positive, the actual positive rate is the same across groups.

**Individual fairness:**

$$d(\hat{Y}_i, \hat{Y}_j) \leq L \cdot d(x_i, x_j)$$

<!-- eli5-skip: explained in prose above -->

Similar individuals should receive similar predictions. The challenge: defining the distance metric $d$.

### The Impossibility Theorem

Chouldechova (2017) and Kleinberg et al. (2016) proved that **except in trivial cases, you cannot simultaneously satisfy calibration, equal FPR, and equal FNR across groups** when base rates differ.

Concretely: if Group A has a 10% default rate and Group B has a 20% default rate, a calibrated model (same predicted probability means same actual probability) *must* have different error rates across groups.

This means fairness is a **choice**, not a property you can optimize for free. You must decide which definition matters most for your use case.

### Bias Sources

**Training data bias:** Historical decisions reflect past discrimination. A hiring model trained on past hires learns past biases.

**Label bias:** The labels themselves are biased. "Loan default" labels only exist for people who *received* loans — rejected applicants are missing, creating selection bias.

**Representation bias:** Some groups are underrepresented in training data. Facial recognition trained primarily on light-skinned faces performs worse on dark-skinned faces.

**Measurement bias:** Features proxy for protected attributes. Zip code correlates with race. Name correlates with gender.

**Aggregation bias:** A single model for all groups may not fit any group well. Medical symptoms present differently across demographics — one model misses these differences.

### Mitigation Approaches

**Pre-processing (fix the data):**

- **Resampling:** Oversample underrepresented groups, undersample overrepresented
- **Reweighting:** Assign higher weights to underrepresented examples
- **Disparate impact remover:** Edit features to remove correlation with protected attributes while preserving rank-ordering within groups

**In-processing (constrain the model):**

- **Constrained optimization:** Add fairness constraints to the loss function:

$$\min_\theta \mathcal{L}(\theta) \quad \text{s.t.} \quad |\text{DP}_0 - \text{DP}_1| \leq \epsilon$$

<!-- eli5-skip: explained in prose above -->
- **Adversarial debiasing:** Train the model to predict the target while a discriminator tries to predict the protected attribute from the model's internal representations. The model learns representations that are useful for prediction but not for identifying the protected group.
- **Fairness regularization:** Add a fairness penalty to the loss:

$$\mathcal{L}_{\text{fair}} = \mathcal{L}_{\text{task}} + \lambda \cdot \text{FairnessPenalty}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **Constrained optimization** is like a chef told "make the dish taste great, but keep the salt within epsilon of two spoons." The optimizer minimizes error **L(θ)** while promising the gap in approval rates **|DP₀ − DP₁|** never exceeds **ε**. **Fairness regularization** takes a softer route — it adds a penalty **λ · FairnessPenalty** to the normal loss, so the model pays a price whenever it treats groups differently. A higher **λ** pushes harder toward parity, even if accuracy dips.

**Post-processing (adjust outputs):**

- **Threshold adjustment:** Use different classification thresholds per group to equalize a chosen metric (e.g., equal TPR)
- **Calibrated equalized odds:** Adjust outputs to satisfy both calibration and equalized odds as closely as possible
- **Reject option classification:** For examples near the decision boundary, prefer the outcome that favors the disadvantaged group

### Measuring Fairness

- **Disparity metrics:** Ratio or difference in approval rates, TPR, FPR across groups
- **Slice-based evaluation:** Evaluate all metrics per group, not just overall. Look at the worst-performing group.
- **Intersectional analysis:** Don't just check gender and race separately — check gender × race (e.g., Black women may face compounding bias)
- **Fairness dashboards:** Tools like Google's What-If Tool, IBM AI Fairness360, Microsoft Fairlearn

### Fairness in Ranking Systems

Ranking systems (search, recommendations, ads) have unique fairness concerns:

- **Exposure fairness:** Do items from different groups receive proportional visibility?
- **Position bias:** Users click on top results regardless of relevance — if biased rankings are shown, clicks reinforce the bias
- **Two-sided fairness:** In marketplaces, fairness applies to both buyers and sellers (e.g., Airbnb host discrimination)

## Code Implementation

### Measuring Disparate Impact

```python
import numpy as np
import pandas as pd

def fairness_metrics(y_true, y_pred, protected):
    """Compute key fairness metrics across groups."""
    groups = np.unique(protected)
    metrics = {}

    for group in groups:
        mask = protected == group
        metrics[group] = {
            'approval_rate': y_pred[mask].mean(),
            'true_positive_rate': y_pred[mask & (y_true == 1)].mean(),
            'false_positive_rate': y_pred[mask & (y_true == 0)].mean(),
            'accuracy': (y_pred[mask] == y_true[mask]).mean(),
        }

    # Disparate impact ratio (80% rule)
    rates = [m['approval_rate'] for m in metrics.values()]
    metrics['disparate_impact'] = min(rates) / max(rates)
    metrics['demographic_parity_diff'] = max(rates) - min(rates)

    return metrics

# Example usage
np.random.seed(42)
n = 10000
protected = np.random.choice(['A', 'B'], size=n, p=[0.6, 0.4])
y_true = np.random.binomial(1, 0.3, size=n)

# Simulate biased model: higher approval for group A
bias = np.where(protected == 'A', 0.1, -0.15)
scores = np.random.normal(0.5 + bias, 0.2, size=n)
y_pred = (scores > 0.5).astype(int)

results = fairness_metrics(y_true, y_pred, protected)
for group, m in results.items():
    if isinstance(m, dict):
        print(f"Group {group}: approval={m['approval_rate']:.3f}, "
              f"TPR={m['true_positive_rate']:.3f}, "
              f"FPR={m['false_positive_rate']:.3f}")
    else:
        print(f"{group}: {m:.3f}")
```

### Adversarial Debiasing (Conceptual)

```python
import torch
import torch.nn as nn

class Predictor(nn.Module):
    """Main model that predicts the target."""
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

class Adversary(nn.Module):
    """Tries to predict protected attribute from predictor's output."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, pred):
        return self.net(pred)

def train_fair_model(X, y, a, epochs=100, lambda_fair=1.0):
    predictor = Predictor(X.shape[1])
    adversary = Adversary()
    opt_p = torch.optim.Adam(predictor.parameters(), lr=0.001)
    opt_a = torch.optim.Adam(adversary.parameters(), lr=0.001)

    for epoch in range(epochs):
        # Train adversary to predict protected attribute
        pred = predictor(X)
        a_hat = adversary(pred.detach())
        loss_a = nn.BCELoss()(a_hat, a)
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()

        # Train predictor to predict target AND fool adversary
        pred = predictor(X)
        loss_task = nn.BCELoss()(pred, y)
        a_hat = adversary(pred)
        loss_adv = nn.BCELoss()(a_hat, a)
        loss_p = loss_task - lambda_fair * loss_adv  # Minimize task, maximize adversary loss
        opt_p.zero_grad()
        loss_p.backward()
        opt_p.step()

    return predictor
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - You understand that fairness is a *choice* with trade-offs, not a checkbox
    - You can name multiple fairness definitions and explain when each applies
    - You know the impossibility theorem — you can't have everything
    - You can reason about *which* fairness metric matters for a specific product
    - You've thought about real-world harms, not just abstract metrics

**Common question phrasings:**

- "Your fraud model has a 2x higher false positive rate for one demographic group. What do you do?"
- "How would you audit a hiring model for bias?"
- "A product manager says the model is 'fair' because it has equal accuracy across groups. What's your response?"
- "You're building a credit scoring model. The base rate for default differs across groups. Which fairness definition do you use?"
- "How do you handle fairness when the protected attribute is correlated with legitimate predictive features?"

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Treating fairness as a single metric. There are many definitions, and they conflict.
    - **Mistake:** Ignoring the impossibility theorem. You cannot satisfy calibration, equal FPR, and equal FNR simultaneously.
    - **Mistake:** Only checking group-level fairness without intersectional analysis (gender × race × age).
    - **Mistake:** Removing the protected attribute from features. Correlated features (zip code, name) still encode the information.
    - **Mistake:** Optimizing fairness metrics without understanding the product context. A lending model's fairness requirements differ from a recommendation model's.

## Connections

- **Related:** [GenAI Bias and Fairness](../genai/guardrails-safety/bias-fairness.md) — LLM-specific bias concerns
- **Related:** [A/B Testing](../ml-system-design/model-serving/ab-testing.md) — measuring fairness in experiments
- **Related:** [Evaluation and Experimentation](../ml-system-design/framework/evaluation-and-experimentation.md) — slice-based evaluation
- **Related:** [Causal Inference](causal-inference/causal-inference-fundamentals.md) — causal approaches to fairness
- **Next:** [Model Explainability](model-explainability.md) — understanding why a model makes biased predictions

## Where to go next

- Continue your journey with [Model Explainability](model-explainability.md)
- Explore [Privacy-Preserving ML](privacy-preserving-ml.md)
- See [AI Safety & Guardrails](../genai/guardrails-safety/bias-fairness.md)
- For a complete glossary of terms, see the [Glossary](../resources/glossary.md)

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What does the impossibility theorem (Chouldechova 2017, Kleinberg et al. 2016) prove?",
    "options": [
      "Fairness is impossible in any ML system",
      "You cannot simultaneously satisfy calibration, equal FPR, and equal FNR when base rates differ",
      "Protected attributes must always be removed from training data",
      "Equalized odds is always the best fairness metric"
    ],
    "correct": 1,
    "explanation": "The impossibility theorem shows that when base rates differ across groups, satisfying calibration forces unequal error rates, and equalizing error rates breaks calibration."
  },
  {
    "question": "A lending model has a 90% approval rate for Group A and 70% for Group B. Which metric is being violated?",
    "options": [
      "Equalized odds",
      "Calibration",
      "Demographic parity",
      "Individual fairness"
    ],
    "correct": 2,
    "explanation": "Demographic parity requires equal approval rates across groups. The 20% gap directly violates this definition."
  },
  {
    "question": "Why does simply removing the protected attribute (e.g., race) from the training data usually fail to achieve fairness?",
    "options": [
      "The model cannot learn without the protected attribute",
      "Correlated features (zip code, name) still encode the protected information",
      "Removing features always decreases accuracy",
      "The protected attribute is needed for evaluation"
    ],
    "correct": 1,
    "explanation": "Proxy variables like zip code, name, and education institution correlate strongly with protected attributes, so the model recovers the signal indirectly."
  },
  {
    "question": "Which mitigation approach modifies the training data before model fitting?",
    "options": [
      "Threshold adjustment",
      "Adversarial debiasing",
      "Resampling and reweighting",
      "Calibrated equalized odds"
    ],
    "correct": 2,
    "explanation": "Resampling and reweighting are pre-processing techniques that adjust the training data distribution. Threshold adjustment and calibrated equalized odds are post-processing, and adversarial debiasing is in-processing."
  },
  {
    "question": "What is the key difference between equalized odds and equal opportunity?",
    "options": [
      "Equalized odds applies to regression; equal opportunity to classification",
      "Equal opportunity only requires equal true positive rates; equalized odds also requires equal false positive rates",
      "They are identical definitions",
      "Equal opportunity applies only to binary protected attributes"
    ],
    "correct": 1,
    "explanation": "Equal opportunity is a relaxation of equalized odds — it only requires TPR equality across groups, not FPR equality. This is often more practical because it focuses on not missing qualified candidates."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="fairness-and-bias" data-cards='[
  {"front": "What is the impossibility theorem in ML fairness?", "back": "The impossibility theorem (Chouldechova 2017, Kleinberg et al. 2016) proves that you cannot simultaneously satisfy calibration, equal FPR, and equal FNR across groups when base rates differ. This means fairness is a choice with trade-offs, not a property you can optimize for free."},
  {"front": "What are the three stages of fairness mitigation?", "back": "Pre-processing (fix the data through resampling and reweighting), in-processing (constrain the model through adversarial debiasing or constrained optimization), and post-processing (adjust outputs through threshold adjustment or calibrated equalized odds)."},
  {"front": "Why does simply removing a protected attribute from training data fail to achieve fairness?", "back": "Correlated features like zip code, name, and education institution still encode the protected information. The model recovers the signal indirectly through these proxy variables, a problem known as measurement bias."},
  {"front": "What is the difference between demographic parity and equalized odds?", "back": "Demographic parity requires equal approval rates across groups regardless of qualifications. Equalized odds requires both true positive rates and false positive rates to be equal across groups, making the model equally accurate for each group."},
  {"front": "What is intersectional analysis in fairness evaluation?", "back": "Intersectional analysis checks fairness across combinations of protected attributes, such as gender multiplied by race. This catches compounding bias that group-level analysis alone would miss, such as Black women facing unique discrimination."},
  {"front": "How does adversarial debiasing work?", "back": "A predictor model learns to predict the target while an adversary tries to predict the protected attribute from the predictor internal representations. The predictor is trained to maximize the adversary loss, learning representations that are useful for prediction but not for identifying the protected group."},
  {"front": "What are the main sources of bias in ML systems?", "back": "Training data bias (historical discrimination reflected in data), label bias (missing outcomes for unobserved cases), representation bias (underrepresented groups), measurement bias (proxies for protected attributes), and aggregation bias (one model does not fit all groups)."}
]'></div>


