---
title: "Fairness Criteria"
tags:
  - guardrails-safety
  - fairness
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Fairness Criteria

Group fairness, individual fairness, counterfactual fairness, and mathematical definitions of algorithmic fairness in ML systems.

## TL;DR

Fairness criteria are mathematical definitions of what it means for an ML system to treat people fairly. Three major families exist: group fairness (equal outcomes across demographic groups, e.g., equalized odds, demographic parity), individual fairness (similar individuals should receive similar predictions), and counterfactual fairness (a prediction should be the same in a world where the individual belonged to a different group). The central challenge: these criteria are provably incompatible — you cannot simultaneously satisfy all of them except in trivial cases. This means fairness is always a choice between competing definitions, and the right choice depends on the deployment context.

## Intuition

```mermaid
graph TD
    subgraph "Fairness Criteria"
        A[Group Fairness]
        B[Individual Fairness]
        C[Counterfactual Fairness]
    end
    
    subgraph "Questions They Answer"
        D["Are outcomes equal across groups?"]
        E["Are similar people treated similarly?"]
        F["Would outcome change if you changed groups?"]
    end
    
    A --> D
    B --> E
    C --> F
    
    D --> G[Statistical]
    E --> H[Similarity-Based]
    F --> Causal

linkStyle default stroke:#888,stroke-width:1.5px;
```

Think of fairness like grading in a class. Group fairness says: the average grade should be the same across all student groups. Individual fairness says: two students with the same performance should get the same grade. Counterfactual fairness says: a student's grade shouldn't depend on their identity — if you could change their group membership while keeping everything else the same, the grade should stay the same.

The problem: these can conflict. To achieve equal average grades across groups (group fairness), you might need to give different grades to similar individuals (violating individual fairness). And to achieve individual fairness, you might need to use features correlated with group membership (violating counterfactual fairness).

## How It Works

### Group Fairness

Group fairness requires that some metric is equalized across demographic groups $A = a$ and $A = b$.

**Demographic Parity (Statistical Parity):**

The prediction $\hat{Y}$ should be independent of the protected attribute $A$:

$$P(\hat{Y} = 1 | A = a) = P(\hat{Y} = 1 | A = b)$$


Both groups receive positive predictions at the same rate. This is the strongest group fairness criterion and the hardest to satisfy.

**Equalized Odds:**

The prediction $\hat{Y}$ should be conditionally independent of $A$ given the true outcome $Y$:

$$P(\hat{Y} = 1 | A = a, Y = y) = P(\hat{Y} = 1 | A = b, Y = y) \quad \text{for } y \in \{0, 1\}$$


Both groups have the same false positive rate and the same true positive rate.

| Symbol | Meaning |
|---|---|
| $A$ | protected attribute (e.g., race, gender) |
| $Y$ | true outcome |
| $\hat{Y}$ | model prediction |
| $P(\hat{Y}=1 \mid A=a)$ | positive prediction rate for group a |

**Mini-example:** A hiring model has a true positive rate of 0.85 for all demographic groups (equalized odds satisfied). But the base rate of qualified candidates differs: group A has 20% qualified, group B has 10%. Demographic parity would require equal hiring rates, which would mean rejecting qualified candidates from group A or accepting unqualified ones from group B.

**Equal Opportunity:**

A relaxation of equalized odds — only the true positive rate must be equal:

$$P(\hat{Y} = 1 | A = a, Y = 1) = P(\hat{Y} = 1 | A = b, Y = 1)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Demographic parity P(Ŷ=1|A=a) = P(Ŷ=1|A=b) says: accept people from both groups at the
    same rate, ignoring whether they actually qualify. Equalized odds is stricter: among people
    who actually deserve a "yes" (Y=1) both groups must get approved at the same rate AND among
    people who actually deserve a "no" (Y=0) both groups must get rejected at the same rate —
    matching both the true positive rate and false positive rate across groups. Equal opportunity
    only requires the true positive rate to match: qualified people from both groups get approved
    equally often, but false alarm rates can differ. Equal opportunity is easier to satisfy than
    equalized odds, but ignores unfair false positives.

### Individual Fairness

Individual fairness (Dwork et al., 2012) requires that similar individuals receive similar predictions.

Given a similarity metric $d(\cdot, \cdot)$ over individuals, a model $f$ is individually fair if:

$$d(x_i, x_j) \leq \epsilon \implies |f(x_i) - f(x_j)| \leq \delta(\epsilon)$$


For some Lipschitz constant $\delta$ that bounds how much predictions can vary for similar individuals.

| Symbol | Meaning |
|---|---|
| $d(x_i, x_j)$ | similarity distance between individuals |
| $f(x_i)$ | model prediction for individual $i$ |
| $\epsilon$ | similarity threshold |
| $\delta(\epsilon)$ | prediction difference bound |

**Mini-example:** Two job applicants have nearly identical resumes (Education: Master's, Experience: 5 years, Skills: Python, SQL). The similarity distance $d$ between them is 0.05. If $\epsilon = 0.1$, then their hiring scores should differ by at most $\delta(0.05)$.

### Counterfactual Fairness

Counterfactual fairness (Kusner et al., 2017) requires that the prediction would be the same in a counterfactual world where the protected attribute was different.

A model $f$ is counterfactually fair if for any individual $x$ with protected attribute $A = a$:

$$P(f(x_{A \leftarrow a'}) = y | X = x, A = a) = P(f(x) = y | X = x, A = a)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Individual fairness d(xᵢ, xⱼ) ≤ ε ⟹ |f(xᵢ) − f(xⱼ)| ≤ δ(ε) says: similar people
    should get similar predictions. The tricky part is defining the similarity metric d — it
    must capture what "similar" really means for the task (same qualifications, same risk level),
    not just same demographic. Counterfactual fairness asks: if we changed only the person's
    protected attribute A (race, gender) in a causal model of the world, would their prediction
    change? x_{A←a'} is the counterfactual version of the same person with a different protected
    attribute. If the answer is "no," the model is counterfactually fair — it's not using that
    attribute as a causal driver of its decisions.

Where $x_{A \leftarrow a'}$ is the individual's features in a counterfactual world where their protected attribute was $a'$.

| Symbol | Meaning |
|---|---|
| $x_{A \leftarrow a'}$ | features in counterfactual world with different group |
| $a'$ | alternative group membership |
| $X = x, A = a$ | observed features and group |

**Mini-example:** A loan approval model considers zip code, which correlates with race. Even without explicitly using race, the model might not be counterfactually fair — if you could change the applicant's race (and thus their zip code distribution), the prediction might change.

### The Impossibility Theorem

The fundamental result in algorithmic fairness: except in trivial cases (perfect predictions or equal base rates), you cannot simultaneously satisfy all fairness criteria.

Formally: If base rates differ ($P(Y=1|A=a) \neq P(Y=1|A=b)$) and the model is not perfect, then demographic parity, equalized odds, and individual fairness cannot all hold simultaneously.

**The practical implication:** There's no such thing as a "fair" model in the abstract. Fairness is always a choice of which criteria to prioritize based on the deployment context.

## Code Implementation

### Fairness Metrics Computation

```python
import numpy as np
from sklearn.metrics import confusion_matrix
from typing import Dict, List, Tuple

class FairnessEvaluator:
    """Compute multiple fairness criteria for a binary classifier."""
    
    def __init__(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 sensitive_attr: np.ndarray):
        self.y_true = y_true
        self.y_pred = y_pred
        self.sensitive = sensitive_attr
        self.groups = np.unique(sensitive_attr)
    
    def demographic_parity(self) -> Dict[str, float]:
        """Compute demographic parity difference."""
        rates = {}
        for group in self.groups:
            mask = self.sensitive == group
            rates[str(group)] = self.y_pred[mask].mean()
        
        return {
            "rates": rates,
            "max_difference": max(rates.values()) - min(rates.values()),
            "satisfied": max(rates.values()) - min(rates.values()) < 0.1
        }
    
    def equalized_odds(self) -> Dict[str, Dict[str, float]]:
        """Compute equalized odds (same FPR and TPR across groups)."""
        results = {}
        
        for group in self.groups:
            mask = self.sensitive == group
            y_true_g = self.y_true[mask]
            y_pred_g = self.y_pred[mask]
            
            tn, fp, fn, tp = confusion_matrix(
                y_true_g, y_pred_g, labels=[0, 1]
            ).ravel()
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            
            results[str(group)] = {
                "tpr": tpr,
                "fpr": fpr,
                "samples": int(mask.sum())
            }
        
        return results
    
    def equal_opportunity(self) -> Dict[str, float]:
        """Compute equal opportunity (same TPR across groups)."""
        tprs = self.equalized_odds()
        tpr_difference = max(
            v["tpr"] for v in tprs.values()
        ) - min(v["tpr"] for v in tprs.values())
        
        return {
            "tpr_by_group": {k: v["tpr"] for k, v in tprs.items()},
            "max_difference": tpr_difference,
            "satisfied": tpr_difference < 0.1
        }
    
    def overall_accuracy_equality(self) -> Dict[str, float]:
        """Check if accuracy is equal across groups."""
        accuracies = {}
        for group in self.groups:
            mask = self.sensitive == group
            acc = (self.y_true[mask] == self.y_pred[mask]).mean()
            accuracies[str(group)] = acc
        
        return accuracies
    
    def full_report(self) -> Dict:
        """Generate a comprehensive fairness report."""
        return {
            "demographic_parity": self.demographic_parity(),
            "equalized_odds": self.equalized_odds(),
            "equal_opportunity": self.equal_opportunity(),
            "accuracy_by_group": self.overall_accuracy_equality(),
            "group_sizes": {
                str(g): int((self.sensitive == g).sum())
                for g in self.groups
            },
            "base_rates": {
                str(g): self.y_true[self.sensitive == g].mean()
                for g in self.groups
            }
        }

# Example usage
np.random.seed(42)
n_samples = 1000
y_true = np.random.binomial(1, 0.3, n_samples)
sensitive = np.random.choice([0, 1], n_samples, p=[0.5, 0.5])
y_pred = np.random.binomial(1, 0.3 + 0.1 * sensitive, n_samples)

evaluator = FairnessEvaluator(y_true, y_pred, sensitive)
report = evaluator.full_report()
print(f"Demographic parity max difference: {report['demographic_parity']['max_difference']:.3f}")
print(f"Equal opportunity max difference: {report['equal_opportunity']['max_difference']:.3f}")
```

### Counterfactual Fairness Check

```python
class CounterfactualFairnessCheck:
    """Check counterfactual fairness using causal graph assumptions."""
    
    def __init__(self, model, causal_graph):
        self.model = model
        self.causal_graph = causal_graph  # Assumes DAG structure
    
    def check_counterfactual(self, x: np.ndarray, 
                            protected_idx: int,
                            num_samples: int = 1000) -> Dict:
        """Check if prediction would change under counterfactual."""
        original_pred = self.model.predict(x.reshape(1, -1))[0]
        
        # Generate counterfactual features
        alternatives = self._generate_counterfactual(
            x, protected_idx, num_samples
        )
        
        counterfactual_preds = self.model.predict(alternatives)
        changed = (counterfactual_preds != original_pred).mean()
        
        return {
            "original_prediction": original_pred,
            "change_rate": changed,
            "counterfactually_fair": changed < 0.05
        }
    
    def _generate_counterfactual(self, x: np.ndarray, 
                                 protected_idx: int,
                                 n: int) -> np.ndarray:
        """Generate counterfactual examples by intervening on protected attr."""
        counterfactuals = np.tile(x, (n, 1))
        # Flip the protected attribute
        counterfactuals[:, protected_idx] = 1 - counterfactuals[:, protected_idx]
        
        # Update descendants of the protected attribute in the causal graph
        # (Simplified — in practice, use the causal model to sample descendants)
        for i in range(n):
            if self.causal_graph is not None:
                descendants = self.causal_graph.get_descendants(protected_idx)
                for desc_idx in descendants:
                    counterfactuals[i, desc_idx] = self._sample_descendant(
                        counterfactuals[i], desc_idx
                    )
        
        return counterfactuals
```

## Interview Angle

**What interviewers want to hear:**

- **The impossibility theorem:** Fairness criteria are mutually incompatible. You must choose which criteria to prioritize based on the use case.
- **Context-dependence:** The right fairness definition depends on the deployment context. Healthcare fairness may prioritize equalized odds; hiring fairness may prioritize demographic parity.
- **The similarity metric problem:** Individual fairness requires a similarity metric, but choosing that metric is itself a value-laden decision.

**Common question phrasings:**

- "Explain the difference between group and individual fairness."
- "What is the impossibility theorem in algorithmic fairness?"
- "When would you prioritize demographic parity over equal opportunity?"
- "How do you define a similarity metric for individual fairness?"
- "What makes counterfactual fairness different from statistical fairness criteria?"
- "How do you handle conflicting fairness criteria in practice?"
- "What is equalized odds and why might it be preferred over demographic parity?"
- "Design a fairness evaluation pipeline for an LLM-based hiring tool."

## Common Mistakes & Misconceptions

- **Assuming fairness can be "solved":** Fairness isn't a technical problem with a single correct answer. It's a social choice about which trade-offs are acceptable.
- **Choosing fairness criteria post-hoc without justification:** The choice of fairness criteria should be justified by the deployment context and stakeholder input, not just what's easy to compute.
- **Confusing lack of protected attribute with fairness:** Not collecting demographic data doesn't make a model fair. Correlated features can still cause disparate impact.
- **Neglecting intersectionality:** Group fairness evaluated on single attributes (e.g., race or gender) can miss intersectional disparities (e.g., race AND gender).
- **Treating demographic parity as the gold standard:** Demographic parity is the most intuitive but also the most restrictive criterion. It often conflicts with accuracy and can require discriminatory adjustments.

## Connections

- **[Bias and Fairness](bias-fairness.md)**: Fairness criteria provide the mathematical foundation for measuring and mitigating bias in ML systems.
- **[Model Cards](model-cards.md)**: Fairness evaluation results are a required section of model cards. The criteria defined here are used to populate that section.
- **[Data Provenance](data-provenance.md)**: Fairness issues often trace back to training data biases. Provenance tracking helps identify root causes.
- **[Differential Privacy for LLMs](differential-privacy-llms.md)**: Privacy and fairness are related — differentially private training can affect group fairness metrics.
- **[Regulation & Compliance](regulation-compliance.md)**: Many regulations (e.g., EU AI Act) require fairness evaluation. Understanding these criteria is essential for compliance.

## References

- Barocas, S., Hardt, M., & Narayanan, A. (2023). "Fairness and Machine Learning: Limitations and Opportunities." MIT Press.
- Dwork, C. et al. (2012). "Fairness Through Awareness." ACM ITCS.
- Kusner, M. et al. (2017). "Counterfactual Fairness." NeurIPS.
- Hardt, M., Price, E., & Srebro, N. (2016). "Equality of Opportunity in Supervised Learning." NeurIPS.
- Kleinberg, J., Mullainathan, S., & Raghavan, M. (2016). "Inherent Trade-Offs in the Fair Determination of Risk Scores." ITCS.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does demographic parity require?", "options": ["The prediction should be independent of the protected attribute — both groups receive positive predictions at the same rate", "Both groups have the same true positive rate", "Similar individuals should receive similar predictions", "The prediction would be the same in a counterfactual world with different group membership"], "correct": 0, "explanation": "Demographic parity requires that P(Ŷ=1 | A=a) = P(Ŷ=1 | A=b). Both groups receive positive predictions at the same rate, regardless of base rates."}, {"question": "What is the impossibility theorem in algorithmic fairness?", "options": ["Except in trivial cases, you cannot simultaneously satisfy group fairness, individual fairness, and counterfactual fairness", "Fairness is impossible to achieve in any ML system", "All fairness criteria are mathematically equivalent", "Fairness criteria can only be satisfied with perfect predictions"], "correct": 0, "explanation": "The impossibility theorem states that when base rates differ and the model is not perfect, demographic parity, equalized odds, and individual fairness cannot all hold simultaneously. You must choose which criteria to prioritize."}, {"question": "What distinguishes equalized odds from equal opportunity?", "options": ["Equalized odds requires equal FPR and TPR across groups; equal opportunity only requires equal TPR", "Equalized odds only requires equal FPR; equal opportunity requires equal TPR", "They are the same criterion with different names", "Equalized odds applies to regression; equal opportunity applies to classification"], "correct": 0, "explanation": "Equalized odds requires both the false positive rate (FPR) and true positive rate (TPR) to be equal across groups. Equal opportunity is a relaxation that only requires equal TPR."}, {"question": "What is the key challenge with individual fairness?", "options": ["It requires a similarity metric that defines when two individuals are &#39;similar,&#39; and choosing that metric is itself a value-laden decision", "It is computationally impossible to compute", "It only applies to binary classification", "It requires demographic data that is often unavailable"], "correct": 0, "explanation": "Individual fairness requires a similarity metric d(x_i, x_j) to define when individuals are similar. Choosing this metric encodes assumptions about which features are relevant, which is a value-laden decision."}, {"question": "Why might not collecting demographic data fail to ensure fairness?", "options": ["Correlated features can still cause disparate impact even without directly using protected attributes", "It ensures the model is fair because it cannot discriminate based on unobserved attributes", "Not collecting demographic data always makes a model fairer", "Fairness is automatically achieved when protected attributes are not used"], "correct": 0, "explanation": "Even without directly using protected attributes, models can discriminate through correlated features (e.g., zip code correlating with race). This is known as disparate impact through proxy variables."}]'></div>

