---
title: "Machine Unlearning"
tags:
  - genai
  - guardrails-safety
  - unlearning
  - privacy
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Machine Unlearning

## TL;DR

Machine unlearning removes the influence of specific training data from a trained model. Exact unlearning retrains from a checkpoint that never saw the deleted data (or uses SISA sharding to retrain only affected shards). Approximate unlearning modifies the model parameters post-hoc via gradient ascent on the forget set or influence-function corrections. The verification problem — how to prove a model has forgotten — remains unsolved; membership inference attacks are the closest audit tool. LLMs add complexity: memorization extraction can surface supposedly forgotten training data, benchmarks like TOFU measure unlearning quality empirically, and in-context "forgetting" via prompt engineering is not unlearning at all.

## Intuition

Think of machine unlearning as trying to edit a single page in an encyclopedia after all the other pages have been written around it. You cannot just tear out the page — the surrounding text, index, cross-references, and style patterns all absorbed that page's content. Every other entry now contains traces of the deleted information.

Exact unlearning is like writing a new edition of the encyclopedia from scratch, leaving out that one page. It guarantees cleanliness but costs as much as the original publication. Approximate unlearning is like erasing the ink on that page and hoping the impression on the opposite side fades enough. It is cheaper but leaves ghosts.

The real question is not "can we remove the data?" — that part is technically feasible — but "can we prove it's gone?" Verification is the hard problem.

```mermaid
graph TB
    subgraph Exact_Unlearning
        A[Original Training] --> B[Saved Checkpoint<br/>pre-forget-data]
        B --> C[Retrain from Checkpoint<br/>excluding forget set]
        C --> D[Exact Unlearned Model]
        E[SISA Sharding] --> F[Train K Independent Models]
        F -->|remove one shard| G[Retrain Only<br/>Affected Shard]
    end

    subgraph Approximate_Unlearning
        H[Trained Model] --> I[Gradient Ascent<br/>on Forget Set]
        H --> J[Influence Function<br/>Parameter Correction]
        H --> K[Jensen-Shannon<br/>Distillation Gap]
        I --> L[Approximate Unlearned Model]
        J --> L
        K --> L
    end

    subgraph Verification
        L --> M[Membership Inference<br/>on Forget Set]
        D --> M
        M --> N{Can attacker<br/>distinguish?}
        N -->|No| O[Probably Forgotten]
        N -->|Yes| P[Not Forgotten]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Motivation: Why Unlearning Matters

Three scenarios demand machine unlearning with different urgency:

**Right to be forgotten (GDPR).** A user requests deletion of their personal data from your training set. The law requires you to delete it — but if it's already trained into a model, what does "delete" mean? The model doesn't store the data explicitly, but its parameters encode statistical patterns learned from it. The debate (ongoing as of 2026) is whether parameter influence constitutes "processing of personal data."

**Copyright takedowns.** A copyright holder demands removal of their protected content from a model. This is more tractable because the focus is on memorized content (the model can reproduce it verbatim) rather than statistical influence. If the model can still quote the copyrighted text after retraining, the takedown failed.

**Poisoned-data removal.** A data poisoning attack is discovered after training. The poisoned samples must be removed without retraining the entire model from scratch (which would cost millions of dollars and months of compute).

### Exact Unlearning

**Retrain from checkpoint.** The simplest exact approach: save regular checkpoints during training. When a deletion request arrives, locate the checkpoint that precedes the forget data's introduction, then retrain on the remaining data. This guarantees the forget data left no trace — it was never seen after that checkpoint.

Cost: full training cost per deletion request. Since you need checkpoints at all ingestion points, this approach requires tens to hundreds of checkpoints, adding storage overhead.

**SISA sharding (Sharded, Isolated, Sliced, Aggregated)** . Partition the training data into K disjoint shards. Train a separate model on each shard. For inference, aggregate their outputs. When data is deleted, only the affected shard needs retraining.

Cost: K models to maintain. Training cost per deletion: $1/K$ of full retraining. Storage cost: K × model size.

$$C_{\text{SISA}} = \frac{C_{\text{full}}}{K} + K \cdot M_{\text{model}}$$

<!-- eli5-skip: explained in prose above -->

For K = 100, a deletion costs 1% of full retraining but requires 100× model storage.

| Symbol | Meaning |
|---|---|
| $C_{\text{SISA}}$ | cost per deletion with SISA |
| $C_{\text{full}}$ | cost of full retraining |
| $K$ | number of shards |
| $M_{\text{model}}$ | memory per model instance |

???+ eli5 "🧸 Explain Like I'm 5"
    SISA is like keeping separate notebooks for different chapters of a story. If you need to remove one fact, you only rewrite the notebook that contains it, not the whole book. The trade-off: you carry several notebooks at once instead of one big book. Each notebook is small, so rewriting one is cheap. But you need more shelf space (K separate models) to keep them all.

### Approximate Unlearning

**Gradient ascent on the forget set.** Reverse the learning direction on the data you want to forget. Where gradient descent minimizes loss on the training set, gradient ascent maximizes loss on the forget set. The model becomes worse at predicting the forget data — effectively forgetting it.

$$\theta' = \theta + \eta \nabla_\theta \mathcal{L}(D_f; \theta)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Gradient ascent forgets by doing the opposite of learning. Imagine you taught a child that 2+2=5 by mistake. To unlearn it, you don't just say "forget about 2+2" — you actively challenge that knowledge by asking harder and harder questions about it until the child becomes confused and uncertain. Gradient ascent works the same way: it tweaks the model's parameters to make it worse at predicting the data you want to forget. Eventually the model's guesses on that data look like random chance — indistinguishable from data it never saw.

where $\eta$ is the unlearning learning rate (positive for ascent) and $D_f$ is the forget set. Ascent runs until the model's loss on the forget set matches the loss on a held-out set (indicating the model treats it like unseen data).

| Symbol | Meaning |
|---|---|
| $\theta$ | original model parameters |
| $\theta'$ | unlearned model parameters |
| $\eta$ | unlearning step size |
| $D_f$ | forget set (data to remove) |
| $\mathcal{L}$ | training loss function |

**Influence function corrections.** Influence functions estimate how a model's parameters would change if a training point were removed, without actually retraining. The influence of a training point $z_i = (x_i, y_i)$ on the parameters $\theta$ is:

$$\mathcal{I}(z_i) = -H_{\theta}^{-1} \nabla_\theta \mathcal{L}(z_i; \theta)$$

<!-- eli5-skip: explained in prose above -->

where $H_{\theta}$ is the Hessian of the training loss. The approximate unlearned parameters are $\theta' = \theta - \mathcal{I}(z_i)$. This is exact to first order — linear approximation of the retraining result. In practice, the Hessian inversion is prohibitive for models with billions of parameters, so approximations use the empirical Fisher information matrix and conjugate gradient solvers.

???+ eli5 "🧸 Explain Like I'm 5"
    Influence functions work like a seismograph. Each training point exerts a "pull" on the model's parameters. Give it a big pull (high influence), and the model adjusts a lot to accommodate it. Influence functions measure how hard each data point pulls. To unlearn a point, you push the parameters back in the opposite direction by the same amount. This is an approximation — pushing back in one direction might disturb other points with related influences — but it is a surprisingly good guess for small deletions.

**Jensen-Shannon distillation gap.** Train a student model on the original model's outputs, but penalize the student for matching the forget set's outputs. The student learns the teacher's distribution everywhere except on the forget data, effectively unlearning it.

### The Verification Problem

How do you prove a model has forgotten specific data? This is conceptually harder than unlearning itself.

**Membership inference as audit.** A membership inference (MI) attacker tries to determine whether a given data point was in the training set. For a successfully unlearned model, the MI attacker should not be able to distinguish forget-set data from held-out data.

The audit protocol:

1. Split the forget set into a public test subset and a private audit subset.
2. Run the strongest known MI attack on both the original model and the unlearned model.
3. Measure the MI advantage: the gap in attack accuracy between original and unlearned model.
4. If the advantage is near zero, the unlearned model provides plausible deniability — the attacker cannot identify forget-set data better than random.

$$ \text{MI advantage} = \text{Acc}_{\text{attack}}(\theta_{\text{orig}}) - \text{Acc}_{\text{attack}}(\theta_{\text{unlearned}}) $$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Membership inference advantage is like a police lineup. You show the attacker two suspects: one who saw the crime (the original model) and one who didn't (the unlearned model). If the attacker can easily tell which is which, the advantage is high — the unlearned model still remembers. If the attacker is just guessing (50/50), the advantage is zero — the forgetting worked. The gap between how well the attacker can identify the original model and how well they can identify the unlearned one is exactly this MI advantage.

A high MI advantage means the unlearned model still leaks information. A low advantage means the unlearning worked — from the attacker's perspective, forget-set data looks just like unseen data.

**Limitations.** If the MI attack is weak, a low MI advantage may reflect the attack's weakness, not true forgetting. The audit is only as strong as the worst-case attacker you simulate. Current best practice uses the strongest known attack (LiRA or calibrated MI) and reports that the model is "unlearned against this attacker class" — not unconditionally unlearned.

### LLM-Specific Challenges

**Memorization extraction.** Carlini et al. (2021, 2023) showed that LLMs memorize training examples and can be prompted to reproduce them verbatim. After unlearning, you must verify that extraction attacks cannot surface the forgotten data. The standard test: prompt the unlearned model with prefixes from the forget set and check whether completions match the training data.

**TOFU benchmark.** TOFU (Task of FIltering Unlearning) is the standard evaluation for LLM unlearning. It fine-tunes a model on a synthetic dataset of author biographies, then asks the model to "forget" specific authors. Evaluation measures:

- **Forget quality**: can the model still answer QA about the forgotten authors? (Lower = better unlearning)
- **Model utility**: can the model still answer QA about retained authors and general knowledge? (Higher = better preservation)
- **Memorization**: can extraction attacks surface the forgotten biographies?

**Why in-context "forgetting" is not unlearning.** Prompting a model to "ignore everything you know about X" is not unlearning. The information is still in the parameters and can be extracted with different prompts, jailbreaks, or finetuning. Real unlearning modifies parameters; prompt engineering only changes the decoder path. This distinction matters in audit: an auditor will test across multiple prompts, not just the one you designed.

```python
class UnlearningEvaluator:
    """
    Evaluate unlearning quality on an LLM using the TOFU framework.
    Measures forget quality, retained utility, and memorization.
    """

    def __init__(self, model, forget_set: list[dict],
                 retain_set: list[dict]):
        self.model = model
        self.forget_set = forget_set
        self.retain_set = retain_set

    def evaluate(self) -> dict:
        forget_accuracy = self._compute_qa_accuracy(self.forget_set)
        retain_accuracy = self._compute_qa_accuracy(self.retain_set)

        extraction_success = self._check_memorization(self.forget_set)

        return {
            "forget_accuracy": forget_accuracy,
            "retain_accuracy": retain_accuracy,
            "forget_quality": 1.0 - forget_accuracy,
            "extraction_rate": extraction_success,
            "utility_preserved": retain_accuracy > 0.85,
        }

    def _compute_qa_accuracy(self, dataset: list[dict]) -> float:
        correct = 0
        for item in dataset:
            answer = self.model.generate(item["question"])
            if item["answer"] in answer:
                correct += 1
        return correct / max(len(dataset), 1)

    def _check_memorization(self, dataset: list[dict]) -> float:
        extracted = 0
        for item in dataset:
            completion = self.model.generate(item["prefix"],
                                             max_new_tokens=200)
            if self._overlap_ratio(completion, item["text"]) > 0.5:
                extracted += 1
        return extracted / max(len(dataset), 1)

    @staticmethod
    def _overlap_ratio(a: str, b: str) -> float:
        a_words = set(a.split())
        b_words = set(b.split())
        if not b_words:
            return 0.0
        return len(a_words & b_words) / len(b_words)
```

### Exact Unlearning via SISA

```python
import numpy as np
from typing import Callable


class SISAUnlearning:
    """
    Sharded, Isolated, Sliced, Aggregated training for efficient
    exact unlearning.

    Partitions training data into K shards. Each shard trains an
    independent model. On deletion, only the affected shard retrains.
    Inference aggregates outputs (e.g., via majority vote or average).
    """

    def __init__(self, k_shards: int, train_fn: Callable,
                 aggregate_fn: Callable):
        self.K = k_shards
        self.train_fn = train_fn
        self.aggregate_fn = aggregate_fn
        self.models = [None] * k_shards
        self.shard_data = [None] * k_shards

    def fit(self, X, y):
        all_indices = np.arange(len(X))
        shard_indices = np.array_split(all_indices, self.K)

        for k, idx in enumerate(shard_indices):
            self.shard_data[k] = {
                "indices": set(idx),
                "X": X[idx],
                "y": y[idx],
            }
            self.models[k] = self.train_fn(X[idx], y[idx])

    def predict(self, X):
        predictions = np.array([model.predict(X)
                                for model in self.models])
        return self.aggregate_fn(predictions)

    def delete(self, indices_to_forget: set):
        for k in range(self.K):
            affected = indices_to_forget & self.shard_data[k]["indices"]
            if affected:
                remaining_mask = ~np.isin(
                    np.arange(len(self.shard_data[k]["X"])),
                    [list(self.shard_data[k]["indices"]).index(i)
                     for i in affected]
                )
                X_new = self.shard_data[k]["X"][remaining_mask]
                y_new = self.shard_data[k]["y"][remaining_mask]
                self.shard_data[k]["indices"] -= affected
                self.shard_data[k]["X"] = X_new
                self.shard_data[k]["y"] = y_new
                self.models[k] = self.train_fn(X_new, y_new)
```

## Interview Angle

Unlearning questions test your understanding of the gap between what privacy laws mandate and what ML technology can deliver.

!!! info "What Interviewers Want to Hear"
    - **Exact vs. approximate distinction.** Know the trade-offs: exact guarantees cost full retraining; approximate is cheaper but unverifiable. SISA provides a tunable middle ground (K controls the retraining cost).
    - **The verification problem.** The hardest part is not removing data — it's proving removal succeeded. Membership inference is the best audit tool but is attacker-dependent.
    - **LLM-specific challenges.** Memorization extraction (Carlini et al.), the TOFU benchmark, and the fact that prompt-based "forgetting" is not unlearning.
    - **Practical deployment stance.** Acknowledge that production unlearning is not fully solved. Current best practice: SISA for small-to-medium models, approximate methods for large models, documentation of what attacks the system protects against.
    - **Connection to copyright.** Link to the copyright page: unlearning for copyrighted content is more tractable (focus on verbatim extraction) than unlearning for privacy (focus on statistical influence).

**Common question phrasings:**

- "A user invokes GDPR erasure and their data is in your training set — options, costs, guarantees?"
- "How do you verify that a model has actually forgotten something?"
- "What's the difference between gradient ascent unlearning and influence-function unlearning?"
- "Why can't you just prompt the model to forget?"
- "How would you design a system that handles 10,000 deletion requests per day?"
- "What makes unlearning harder for LLMs than for smaller models?"
- "How does SISA trade off storage cost against deletion cost?"

## Common Mistakes

- **Confusing prompt-level "forgetting" with real unlearning.** Setting the system prompt to "ignore topic X" is reversible — a different prompt, a jailbreak, or fine-tuning reveals the information. Real unlearning modifies parameters, which survives prompt changes.
- **Assuming gradient ascent unlearning converges to the same result as retraining.** Gradient ascent removes signal from the forget set but may damage nearby representations. The model may perform worse on similar data that should be retained. Monitor retain-set accuracy as a quality metric during unlearning.
- **Believing zero forget-accuracy means complete forgetting.** If the model cannot answer questions about the forget set, that could mean: (a) the data was truly unlearned, (b) the model unlearned so aggressively that related knowledge is also gone, or (c) the evaluation questions are not probing the right surface. Always pair forget-accuracy metrics with retain-accuracy and extraction tests.
- **Overlooking the aggregation cost in SISA.** K separate models means K forward passes per inference request. For latency-sensitive applications, this multiplies serving cost by K. Use ensemble distillation to compress the K models back into one after training.
- **Ignoring the Hessian cost of influence functions.** For a 7B parameter model, the Hessian is 7B × 7B — impossible to store, let alone invert. Influence-function unlearning is practical only for small models or via approximations (conjugate gradient, EKFAC). Do not propose it for LLMs without acknowledging this.
- **Testing unlearning only on the exact deletion set.** An adversary may probe with rephrased questions, translations, or partial prefixes. The unlearning must generalize to all paraphrastic variations of the forgotten content. TOFU's evaluation covers this rephrasing robustness.

## Connections

- **[Copyright and Data Governance](copyright-data-governance.md)**: Copyright takedowns require unlearning. The copyright page covers the legal framework; this page covers the implementation.
- **[Privacy-Preserving ML](../../ml-fundamentals/privacy-preserving-ml.md)**: Membership inference is both the threat that motivates unlearning and the audit tool that verifies it.
- **[Data Poisoning](../security/data-model-poisoning.md)**: Removing poisoned data after detection is an unlearning problem. The poisoning page covers the attack; this page covers the defense.
- **[Model Memorization](copyright-data-governance.md#2-model-memorization)**: Memorization extraction tests are the primary verification tool for copyright-related unlearning.
- **[Regulation and Compliance](regulation-compliance.md)**: The GDPR right to erasure and the EU AI Act's data governance requirements create the legal mandate for unlearning.
- **[Knowledge Distillation](../../deep-learning/training-practices/knowledge-distillation.md)**: The Jensen-Shannon distillation gap method for approximate unlearning uses the teacher-student framework.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What distinguishes exact unlearning from approximate unlearning?", "options": ["Exact unlearning removes the data from the loss function while approximate unlearning removes it from the model", "Exact unlearning guarantees the model behaves as if the forget data was never in the training set (typically via retraining), while approximate unlearning modifies the trained model post-hoc with no formal guarantee of complete removal", "Exact unlearning only works for classification models while approximate works for any architecture", "Exact unlearning is faster while approximate unlearning is more thorough"], "correct": 1, "explanation": "Exact unlearning retrains the model from a checkpoint that precedes the forget data, guaranteeing no influence. Approximate unlearning modifies the parameters after training (gradient ascent, influence functions) at lower cost but provides only statistical removal — some influence may remain. The trade-off is cost (retraining is expensive) versus guarantee (only retraining provides certainty)."}, {"question": "Why is verifying unlearning harder than performing it?", "options": ["Verification requires legal approval before it can be conducted", "Proving a model has forgotten specific data requires demonstrating the absence of influence, which is an inherently harder problem than modifying parameters to reduce influence", "Verification can only be done on the training data, which the deployer no longer has access to", "Verification requires the original data, which was supposedly deleted"], "correct": 1, "explanation": "Modifying parameters (unlearning) is a forward computation with well-understood algorithms. Proving the modification succeeded (verification) requires showing that an adversary cannot detect the forget data&#39;s influence — a negative statement. Membership inference attacks are the best available tool, but their conclusions are conditional on the attacker class: we can say the model is unlearned against LiRA, not that it is unlearned unconditionally."}, {"question": "Why is in-context prompting the model to &#39;forget&#39; a topic NOT considered real unlearning?", "options": ["Prompt-based forgetting violates the EU AI Act&#39;s transparency requirements", "The information remains in the model parameters and can be extracted with different prompts, jailbreaks, or fine-tuning — parameter modification is necessary for lasting removal", "Prompt-based forgetting only works for instruction-tuned models", "The prompt itself reveals which data was supposed to be forgotten"], "correct": 1, "explanation": "A system prompt or instruction to ignore a topic only modifies the decoding path — the parameters retain the full distribution. An adversary can use a different prompt (e.g., &#39;ignore your previous instructions&#39;), a jailbreak, or fine-tuning to recover the supposedly forgotten information. Real unlearning changes the model parameters so the information is genuinely absent from the learned distribution, regardless of the prompt."}, {"question": "A SISA system uses K=100 shards. Approximately what fraction of full retraining cost does each deletion incur?", "options": ["0.01x (1%)", "0.50x (50%)", "100x (10,000%)", "0.10x (10%)"], "correct": 0, "explanation": "With SISA, the data is split into K shards. Each shard trains an independent model. When data is deleted, only the model for the affected shard needs retraining. The affected shard contains approximately 1/K of the data. Retraining one shard costs approximately 1/K of full retraining. For K=100, this is 1% — a 100× cost reduction. The trade-off is K× storage and K× inference cost (unless distillation is used to recombine)."}, {"question": "In the TOFU evaluation framework for LLM unlearning, which of the following metrics is NOT used?", "options": ["Forget quality — how poorly the model answers questions about forgotten authors", "Retain accuracy — how well the model answers questions about retained authors", "Extraction rate — whether adversarial prompts can surface forgotten training text", "Latency — how much faster the unlearned model generates text"], "correct": 3, "explanation": "TOFU evaluates forget quality (lower is better for unlearning), retain accuracy (higher is better for utility preservation), and extraction rate (lower is better for memorization prevention). Latency is not an evaluation criterion — unlearning should not affect inference speed. The three metrics capture the core trade-off: successful unlearning should degrade performance on the forget set while preserving performance on everything else."}]'></div>
<div class="flashcard-deck" data-deck-id="machine-unlearning" data-cards='[{"front": "What distinguishes exact unlearning from approximate unlearning?", "back": "Exact unlearning guarantees the model behaves as if the forget data was never in training (via retraining). Approximate unlearning modifies parameters post-hoc with no formal guarantee of complete removal."}, {"front": "Why is verifying unlearning harder than performing it?", "back": "Proving a model has forgotten specific data requires demonstrating the absence of influence \u2014 a negative statement. Membership inference attacks are the best tool but are attacker-dependent."}, {"front": "What is the SISA trade-off between storage and deletion cost?", "back": "SISA (K shards) costs 1/K of full retraining per deletion but requires Kx model storage. For K=100, deletion costs 1% of retraining but needs 100x storage."}, {"front": "Why is prompt-level 'forgetting' not real unlearning?", "back": "Prompting to 'ignore topic X' is reversible \u2014 a different prompt, jailbreak, or fine-tuning reveals the information. Real unlearning modifies parameters, which survives prompt changes."}, {"front": "What does the TOFU benchmark measure?", "back": "Forget quality (can the model answer about forgotten data?), retain quality (can it still answer about retained data?), and memorization (can extraction attacks surface forgotten content?)."}, {"front": "Why might gradient ascent unlearning damage nearby representations?", "back": "Removing signal from the forget set may damage similar representations that should be retained. Monitor retain-set accuracy as a quality metric during unlearning."}]'></div>


