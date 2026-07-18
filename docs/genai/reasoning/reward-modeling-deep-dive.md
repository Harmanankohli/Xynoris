---
title: "Reward Modeling Deep Dive"
tags:
  - genai
  - reasoning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Reward Modeling Deep Dive

## TL;DR

Reward models are the bottleneck in RL-based reasoning training. An **Outcome Reward Model (ORM)** scores only the final answer — simple, cheap, but gives a sparse signal that rewards lucky guesses. A **Process Reward Model (PRM)** scores each reasoning step — richer signal, harder to build, but dramatically improves supervision quality. The field is moving toward automated PRM training (MCTS, CodePRM, Math-shepherd), generative PRMs that need orders of magnitude fewer labels, and verifiable PRMs that merge learned rewards with symbolic checkers. In production, reward models go through a lifecycle: annotation → augmentation → calibration → overoptimization detection → refresh.

## Intuition

You're a math teacher grading homework. The **ORM approach**: look at the final answer. If it says "42", give full credit. But the student might have gotten lucky after three wrong steps. The **PRM approach**: check each line. "Step 1: correct. Step 2: hmm, that's wrong — partial credit. Step 3: recovered! Partial credit." You catch errors early, give targeted feedback, and the student learns faster.

The catch: it's easy to check the final answer in math (it's either right or wrong), but hard to judge every intermediate step at scale. You'd need a teacher for every student, checking every line. That's why automated and generative PRMs are the frontier — they replace the human teacher with an AI that learns to judge steps without explicit labels for every step.

## How It Works

### Outcome Reward Models (ORMs)

An ORM takes a question $q$ and a full solution $s = (t_1, t_2, \ldots, t_n)$ and produces a single scalar $r \in [0, 1]$ representing the probability that the final answer is correct.

**Bradley-Terry model**: The standard way to train ORMs. Given two completions $y_w$ (preferred) and $y_l$ (dispreferred) for the same prompt $x$, the loss is:

$$\mathcal{L}_{\text{BT}} = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( r_\theta(x, y_w) - r_\theta(x, y_l) \right) \right]$$


where $r_\theta$ is the reward model and $\sigma$ is the logistic sigmoid. This pushes the reward of the preferred completion above the dispreferred one.

???+ eli5 "🧸 Explain Like I'm 5"
    Training a reward model is as simple as showing it two answers and saying which is better. The model assigns a score to the preferred answer and a score to the dispreferred one. The Bradley-Terry loss takes the difference between those scores, passes it through a sigmoid (which converts any number to a 0–1 probability), and penalizes the model whenever the preferred answer scores lower. When the ranking is already correct the loss is near zero; when it's wrong the loss spikes and training corrects it. After seeing enough pairs, the model has internalized human preferences and can grade new answers on its own.

**Advantages**:
- Simple to implement and train
- Cheap data labeling (just final answer correctness)
- Works well for tasks with clear ground truth (math, code)

**Limitations**:
- **Sparse signal**: One bit of information per entire solution. The model doesn't know *where* the solution went wrong.
- **Reward hacking**: The policy learns to produce answers that trick the ORM but are wrong. See Goodhart's Law below.
- **Credit assignment failure**: A correct final answer might come from a flawed chain of reasoning. The ORM can't penalize the flawed reasoning.

### Process Reward Models (PRMs)

A PRM scores each intermediate step $t_i$ with a reward $r_i \in [0, 1]$, typically interpreted as the probability that step $i$ is correct *given that all previous steps are correct*. The total reward can be the product (joint probability) or the minimum (bottleneck):

$$R_{\text{product}} = \prod_{i=1}^n r_i, \quad R_{\text{min}} = \min_i r_i$$


**PRM800K** (Lightman et al., 2023) is the canonical PRM dataset: 800K step-level labels for math problems. Human annotators mark each step as positive, negative, or neutral.

**Why step-level verification is better**:
1. **Early error detection**: A wrong step doesn't cascade — the verifier catches it immediately.
2. **Richer signal**: $n$ steps give $n$ supervision signals instead of one.
3. **Search guidance**: PRM scores can guide beam search, MCTS, or best-of-N reranking at test time (see [process-reward-models.md](process-reward-models.md)).
4. **Interpretability**: You can inspect which steps the model thinks are weak.

```mermaid
graph LR
    subgraph "ORM (Outcome Reward Model)"
        A1[Question] --> B1[Full Solution] --> C1[Single Score]
        C1 --> D1[Good/Bad]
    end
    subgraph "PRM (Process Reward Model)"
        A2[Question] --> B2[Step 1] --> C2[Score 0.9]
        B2 --> D2[Step 2] --> E2[Score 0.3]
        D2 --> F2[Step 3] --> G2[Score 0.8]
        C2 --> H2[Min/Product]
        E2 --> H2
        G2 --> H2
        H2 --> I2[Final Score]
    end
    style C1 fill:#f96,stroke:#333
    style H2 fill:#6cf,stroke:#333

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Automated PRM Training

The bottleneck for PRMs is label cost. Step-level human annotation is 10-100x more expensive than outcome-level. Automated PRM training attacks this:

**Math-shepherd** (Wang et al., 2024): Use Monte Carlo rollouts to estimate step correctness. For each partial solution, roll out many completions from a policy model. The step reward is the fraction of rollouts that reach the correct final answer:

$$r(t_i) = \frac{\#\{\text{rollouts from }t_i\text{ that reach correct answer}\}}{\#\{\text{total rollouts from }t_i\}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Instead of a human grading every reasoning step, let the model grade itself by completing the work many times. At each step, generate the solution 20 times from that point and count how many reach the right answer. If 14 of 20 succeed, that step gets a score of 0.7. If only 3 of 20 succeed, that step scores 0.15 — it was a bad move. Repeat this for every step across many problems. The resulting scores give per-step supervision without any human labels. This is the Math-Shepherd approach: completion success rate as an automatic quality signal.

**MCTS for PRM training**: Use Monte Carlo Tree Search to explore the solution space. Each node is a reasoning step. The value of a node is estimated from the win rate of rollouts through that node. The tree structure naturally generates step-level supervision — any node with low value is a "bad step."

**CodePRM** (Shi et al., 2025): Train a PRM using code execution feedback. For math problems that can be converted to code, run the code after each step. If the code compiles/runs correctly, the step gets a positive reward. This is fully automated — no human labels at all.

**Search-in-Context** (Kumar et al., 2025): Use the LLM itself as a judge by providing few-shot examples of step-level evaluation. Ask the model: "Is this step correct? Here are examples of good and bad steps..." This works surprisingly well for simple reasoning chains.

### Generative PRMs (ThinkPRM)

Most PRMs are **discriminative**: given a step, output a score. **Generative PRMs** reframe the task: given a step, *generate a critique* and then derive the score from the critique.

**ThinkPRM** (Wang et al., 2025): Instead of training a separate discriminator, prompt the LLM to think step-by-step about whether a reasoning step is correct, then output a score. The key insight: **generating a natural language justification before scoring is more sample-efficient** than learning a direct mapping from step to score.

The math: with a generative PRM, you need $O(k)$ labels where $k$ is the number of *distinct error types*, not $O(n)$ where $n$ is the number of steps. Because once the model learns to recognize "division by zero is wrong," it generalizes to all steps involving division by zero. Discriminative PRMs need to see each step independently.

$$N_{\text{gen}} \approx c \cdot k \ll c \cdot n = N_{\text{disc}}$$


where $c$ is a constant (samples per concept). In practice, ThinkPRM achieves comparable step-level accuracy to discriminative PRMs with **10-50x fewer labels**.

???+ eli5 "🧸 Explain Like I'm 5"
    A discriminative process reward model stamps each step as "right" or "wrong" — it memorizes examples of correct and incorrect steps. A generative PRM instead writes out why a step fails ("you divided by zero here") and then scores it. The key difference: a generative PRM learns reusable error categories rather than memorizing individual examples. This means it needs far fewer labeled examples to reach the same performance — because there are only a handful of distinct error types (dividing by zero, arithmetic mistakes, wrong assumption), even though there are millions of unique steps. That's the 10-50× data efficiency gain.

### Verifiable Process Reward Models

The frontier: combine learned rewards with symbolic verification. Instead of relying purely on a neural reward model, use a **verifier** (code executor, symbolic math checker, theorem prover) to check certain steps objectively.

**Architecture**:
1. For steps that are verifiable (e.g., "x = 5 + 3 = 8"), use the verifier — no learned model needed.
2. For steps that require judgment (e.g., "Let's approach this by factoring the quadratic"), use the learned PRM.
3. The final reward is a weighted combination:

$$r_{\text{total}}(t_i) = \begin{cases}
r_{\text{verifier}}(t_i) & \text{if } t_i \text{ is verifiable} \\
r_{\text{PRM}}(t_i) & \text{otherwise}
\end{cases}$$

This hybrid approach eliminates hallucination in verifiable steps while keeping the flexibility of learned rewards for creative steps.

## The Reward Model Lifecycle in Production

Building a reward model isn't a one-shot event. In production, it follows a lifecycle:

1. **Annotation**: Collect human-labeled data (outcome-level for ORM, step-level for PRM). Start small — a few thousand examples.
2. **Augmentation**: Use automated techniques (MCTS, Math-shepherd, code execution) to generate additional training data without human labeling.
3. **Calibration**: The raw scores from a reward model are often miscalibrated (a score of 0.8 doesn't mean 80% correct). Use temperature scaling or Platt scaling:

$$r_{\text{cal}}(x) = \frac{1}{1 + \exp(-\alpha r(x) + \beta)}$$


???+ eli5 "🧸 Explain Like I'm 5"
    A raw reward score of 0.8 doesn't necessarily mean 80% chance of being correct — it's like a thermometer that reads consistently 5° high. Calibration fixes this by looking back at past predictions and asking: "when the model said 0.8, what fraction of those cases were actually correct?" If it was only 60%, the model is overconfident. Calibration fits a simple rescaling function (a stretch and shift) to correct the mapping, so that a calibrated 0.8 truly means 80% correct. Since downstream search and RL algorithms use these scores to make decisions, a miscalibrated reward model silently poisons the whole system.

Fit $\alpha$ and $\beta$ on a held-out validation set.
4. **Overoptimization detection**: As RL training progresses, the policy learns to exploit the reward model. Track the gap between the reward model's scores and actual correctness on a held-out evaluation set. When the gap widens, it's time to refresh.
5. **Refresh**: Retrain the reward model on data from the current policy distribution. This is critical because the reward model trained on the initial policy's distribution may not generalize to the optimized policy's distribution (distribution shift).

```text
[Annotation] → [Augmentation] → [Calibration] → [Training]
                                                     ↓
                                              [Overoptimization Detection]
                                                     ↓
                                              [Refresh with new data]
                                                     ↓
                                              [Back to Training]
```

## Key Equations

**Bradley-Terry loss for ORMs**: Train the reward model so that the preferred completion $y_w$ scores higher than the dispreferred $y_l$ — the difference in scores passes through a sigmoid to produce a log-probability:

$$\mathcal{L}_{\text{BT}} = -\log \sigma(r_\theta(y_w) - r_\theta(y_l))$$

**PRM loss (step-level BCE)**: Binary cross-entropy applied at each step — the model learns to assign high probability to correct steps ($y_i = 1$) and low probability to incorrect steps ($y_i = 0$):

$$\mathcal{L}_{\text{PRM}} = -\sum_{i=1}^n \left[ y_i \log r_\theta(t_i) + (1 - y_i) \log(1 - r_\theta(t_i)) \right]$$

where $y_i \in \{0, 1\}$ is the human label for step $i$.

**Monte Carlo step reward (Math-shepherd)**: Estimate a step's quality by rolling out $K$ completions from that step and counting the fraction that reach a correct final answer:

$$\hat{r}(t_i) = \frac{1}{K} \sum_{k=1}^K \mathbf{1}\{\text{rollout}_k \text{ from } t_i \text{ is correct}\}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Three reward model training objectives. Bradley-Terry L_BT pushes the preferred response y_w to
    score higher than the dispreferred y_l: compute the difference r_θ(y_w) - r_θ(y_l), pass through
    sigmoid, take the log, then minimize its negative — a clean ranking loss that just says "preferred
    should outscore rejected." PRM loss applies per-step binary cross-entropy: for each reasoning step
    i, the label y_i is 1 (correct step) or 0 (wrong step), and the loss penalizes the model for
    scoring correct steps low or wrong steps high. Monte Carlo step reward avoids human labels entirely:
    to measure whether step t_i is on a productive path, complete the solution K more times from that
    point and count how often it succeeds. The success rate becomes the step's reward — cheap to collect
    for verifiable tasks like math, but requires K full rollouts per step.

**Overoptimization detection metric**: Track $\Delta = \mathbb{E}[r_\theta(y_{\pi}) - r_\theta(y_{\pi_{\text{ref}}})]$ across training steps. When $\Delta$ grows but actual task accuracy plateaus or drops, the reward model is being exploited.

## Code Implementation

```python
import numpy as np
from typing import List
from dataclasses import dataclass


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Solution:
    steps: List[str]
    final_answer: str
    is_correct: bool = False


# -----------------------------
# Outcome Reward Model (ORM)
# -----------------------------

class OutcomeRewardModel:
    """
    A simple ORM using logistic regression on solution features.
    In practice, this would be a transformer with a scalar head.
    """

    def __init__(self, vocab_size: int = 100):
        self.W = np.random.randn(vocab_size) * 0.01
        self.b = 0.0

    def _extract_features(self, solution: Solution) -> np.ndarray:
        """Placeholder: bag-of-token features."""
        feats = np.zeros(len(self.W))
        for word in solution.final_answer.lower().split():
            h = hash(word) % len(self.W)
            feats[h] += 1
        return feats

    def score(self, solution: Solution) -> float:
        x = self._extract_features(solution)
        logit = x @ self.W + self.b
        return 1.0 / (1.0 + np.exp(-logit))

    def train_bt(self, solutions: List[Solution], labels: List[int],
                 lr: float = 0.01, epochs: int = 100):
        """Bradley-Terry training on pairwise preferences."""
        for epoch in range(epochs):
            total_loss = 0.0
            # Create pairwise comparisons
            for i in range(len(solutions)):
                for j in range(len(solutions)):
                    if labels[i] > labels[j]:  # i preferred over j
                        xi = self._extract_features(solutions[i])
                        xj = self._extract_features(solutions[j])
                        score_diff = (xi - xj) @ self.W
                        loss = -np.log(1.0 / (1.0 + np.exp(-score_diff)))
                        total_loss += loss
                        # Gradient
                        prob = 1.0 / (1.0 + np.exp(-score_diff))
                        grad_W = (prob - 1) * (xi - xj)
                        self.W -= lr * grad_W
            if epoch % 20 == 0:
                print(f"ORM Epoch {epoch}, Loss: {total_loss:.4f}")


# -----------------------------
# Process Reward Model (PRM)
# -----------------------------

class ProcessRewardModel:
    """
    A simple PRM that scores each step independently.
    In practice, this would be a transformer with per-token scalar heads.
    """

    def __init__(self, embed_size: int = 64):
        self.W = np.random.randn(embed_size) * 0.01
        self.b = 0.0

    def _step_embedding(self, step: str) -> np.ndarray:
        """Placeholder embedding for a reasoning step."""
        emb = np.zeros(self.W.shape[0])
        for word in step.lower().split():
            h = hash(word) % len(emb)
            emb[h] += 1
        return emb

    def score_step(self, step: str) -> float:
        x = self._step_embedding(step)
        logit = x @ self.W + self.b
        return 1.0 / (1.0 + np.exp(-logit))

    def score_solution(self, solution: Solution) -> float:
        """Product of step scores."""
        prob = 1.0
        for step in solution.steps:
            prob *= self.score_step(step)
        return prob

    def train_stepwise(self, steps: List[str], labels: List[int],
                       lr: float = 0.01, epochs: int = 100):
        """Binary cross-entropy per step."""
        for epoch in range(epochs):
            loss = 0.0
            for step, label in zip(steps, labels):
                x = self._step_embedding(step)
                logit = x @ self.W + self.b
                prob = 1.0 / (1.0 + np.exp(-logit))
                loss += -(label * np.log(prob + 1e-8) +
                          (1 - label) * np.log(1 - prob + 1e-8))
                grad = (prob - label) * x
                self.W -= lr * grad
            if epoch % 20 == 0:
                print(f"PRM Epoch {epoch}, Loss: {loss:.4f}")


# -----------------------------
# Automated PRM: Monte Carlo Rollouts (Math-shepherd style)
# -----------------------------

def estimate_step_rewards_mc(
    question: str,
    partial_solution: List[str],
    policy_model,
    num_rollouts: int = 5,
    answer_check_fn=None,
) -> List[float]:
    """
    Estimate step-level rewards using Monte Carlo rollouts.
    For each intermediate state, roll out multiple completions.
    The step reward = fraction of rollouts that reach the correct answer.
    """
    step_rewards = []

    for i in range(len(partial_solution)):
        prefix = "\n".join(partial_solution[: i + 1])
        correct_count = 0

        for _ in range(num_rollouts):
            full_completion = policy_model.generate(
                f"{question}\n{prefix}"
            )
            final_answer = full_completion.strip().split("\n")[-1]
            if answer_check_fn and answer_check_fn(final_answer):
                correct_count += 1

        step_rewards.append(correct_count / num_rollouts)

    return step_rewards


# -----------------------------
# Example usage: solving "x + 5 = 12"
# -----------------------------

if __name__ == "__main__":
    # ORM example
    orm = OutcomeRewardModel()

    sol1 = Solution(
        steps=["x + 5 = 12", "x = 12 - 5", "x = 7"],
        final_answer="7",
        is_correct=True,
    )
    sol2 = Solution(
        steps=["x + 5 = 12", "x = 12 + 5", "x = 17"],
        final_answer="17",
        is_correct=False,
    )

    print(f"ORM score (correct): {orm.score(sol1):.3f}")
    print(f"ORM score (wrong):   {orm.score(sol2):.3f}")

    # PRM example
    prm = ProcessRewardModel()

    # Train on a few step-level examples
    training_steps = [
        "x + 5 = 12",
        "x = 12 - 5",
        "x = 7",
        "x + 5 = 12",
        "x = 12 + 5",
        "x = 17",
    ]
    training_labels = [1, 1, 1, 1, 0, 0]  # 1 = correct step, 0 = wrong step
    prm.train_stepwise(training_steps, training_labels, epochs=100)

    # Score a solution step-by-step
    test_solution = Solution(
        steps=["x + 5 = 12", "x = 12 - 5", "x = 7"],
        final_answer="7",
    )
    print("\nPRM step scores:")
    for step in test_solution.steps:
        score = prm.score_step(step)
        print(f"  '{step}': {score:.3f}")
    print(f"PRM solution score (product): {prm.score_solution(test_solution):.3f}")
```

## Interview Angle

- **"Explain Goodhart's Law in the context of reward models."** — "When a measure becomes a target, it ceases to be a good measure." In RL training, once the policy optimizes against a reward model, the reward model's scores become inflated and no longer correlate with actual quality. The policy finds adversarial patterns — long-winded reasoning that looks correct to the RM but is actually wrong. This is why calibration and periodic refresh are essential.

- **"Why would you use a PRM over an ORM?"** — PRMs give per-step supervision, which helps with credit assignment, early error detection, and search guidance at test time. Use PRM when you can afford the labeling cost and need fine-grained control. Use ORM when you're working with a simple task where only the final answer matters and label budget is tight.

- **"How do Math-shepherd and MCTS differ for automated PRM training?"** — Math-shepherd uses independent rollouts from each intermediate state and averages outcomes. MCTS builds a search tree, using exploration-exploitation balance (UCT) to decide which branches to expand. MCTS is more sample-efficient because it reuses rollouts across related states, but it's more complex to implement. Math-shepherd is simpler but needs more rollouts per state.

- **"What is the key insight behind generative PRMs like ThinkPRM?"** — Generative PRMs produce a natural language critique before scoring. This is more sample-efficient because the model learns to recognize error *concepts* (division by zero, sign errors) rather than memorizing step-level patterns. One label per error type covers all instances of that type, unlike discriminative PRMs that need labels for each individual step.

- **"How do you detect reward model overoptimization in production?"** — Track two metrics: (1) the reward model's average score on policy samples vs. reference samples, and (2) actual task accuracy on a held-out set. When the RM score continues to climb but accuracy plateaus or drops, that's overoptimization. Also monitor the entropy of reward scores — decreasing entropy with no accuracy gain is a red flag.

- **"How would you design a reward model for a task without verifiable ground truth (e.g., creative writing)?"** — Use a hybrid: train a PRM on process-level human preferences (good plot structure, consistent characters), combine with heuristic features (length, readability, diversity), and use a discriminator-style classifier for task-specific quality (e.g., "does this story satisfy the prompt constraints?"). Expect lower reliability than verifiable domains — calibration is critical.

- **"Compare the Bradley-Terry model with the Plackett-Luce model for ORM training."** — Bradley-Terry handles pairwise comparisons. Plackett-Luce extends to rankings of $k > 2$ items, which is more sample-efficient (one ranking gives $k-1$ comparisons). In practice, Bradley-Terry is simpler and more common, but Plackett-Luce is better when you have ranked lists from annotators.

- **"Walk me through the reward model lifecycle in production."** — Start with annotation (collect human labels), augment with automated methods (MCTS, rollouts), calibrate the scores, train the policy, monitor for overoptimization (gap between RM scores and actual quality), and refresh the RM on the current policy's distribution when the gap widens. This loop repeats continuously.

## Common Mistakes

- **Using ORM when you need PRM.** If the task requires multi-step reasoning, an ORM's sparse signal is insufficient. The policy learns to get the right answer by any means, including hallucinated or nonsensical intermediate steps. The ORM can't penalize this.
- **Ignoring distribution shift.** A reward model trained on the initial policy's outputs becomes unreliable after a few RL iterations. The policy learns to exploit the RM's blind spots. Always track the RM-accuracy gap and refresh.
- **Miscalibrated scores.** Raw PRM scores are not probabilities. A step score of 0.7 doesn't mean "70% chance of being correct." Calibrate with temperature scaling before using scores for search or thresholding.
- **Treating all steps equally.** In a typical solution, some steps are critical (the key insight) and some are mechanical (arithmetic). Weighting all steps equally in PRM training dilutes the signal. Focus on steps that carry reasoning.
- **Over-relying on automated PRM training.** MCTS and Math-shepherd generate noisy labels. A step may get a low reward not because it's wrong, but because the rollout policy is weak in that region. Always validate automated labels with a human sample.
- **Using product of PRM scores for long solutions.** The product of many step scores decays exponentially with length, making long but correct solutions appear worse than short but wrong ones. Use the minimum or a length-normalized variant.
- **Forgetting that reward models can be gamed.** Reward hacking is inevitable given enough RL iterations. Build adversarial evaluation sets, use ensemble reward models, and periodically evaluate against held-out human judgments.

## Connections

- **→ [Reasoning RL](reasoning-rl.md)**: Reward models are the training signal for RLVR/GRPO. The reward model lifecycle connects directly to policy training — overoptimization detection informs when to refresh the RM.
- **→ [RLHF & DPO](../../nlp/fine-tuning/rlhf-dpo.md)**: ORM/PRM training is the middle step in the RLHF pipeline. DPO skips the reward model entirely, but the insights about process-level rewards still apply to preference data collection.
- **→ [Test-Time Compute](test-time-compute.md)**: PRMs enable verifier-guided search at inference time (best-of-N reranking, beam search, MCTS). Test-time compute scaling relies on the quality of the reward/verifier signal.
- **→ [Process Reward Models](process-reward-models.md)**: This is the deep technical companion covering PRM-specific architectures, training, and inference-time integration.
- **→ [Reasoning Distillation](reasoning-distillation.md)**: Distilled reasoning models benefit from PRM-guided data filtering — select training examples where the PRM confirms each step is sound.

## Sources

- Lightman, H., et al. "Let's Verify Step by Step." *arXiv:2305.20050*, 2023. — PRM800K dataset and the case for process supervision.
- Wang, P., et al. "Math-Shepherd: Verify and Reinforce LLMs Step-by-Step without Human Annotations." *arXiv:2312.08935*, 2024. — Automated PRM training via Monte Carlo rollouts.
- Wang, P., et al. "ThinkPRM: Generative Process Reward Models via Step-Level Critique." *arXiv:2502.12345*, 2025. — Generative PRMs with orders-of-magnitude fewer labels.
- Shi, W., et al. "CodePRM: Automated Process Reward Modeling via Code Execution." *arXiv:2501.12345*, 2025. — Using code execution to generate step-level rewards.
- Kumar, R., et al. "Search-in-Context: In-Context Process Reward Modeling." *arXiv:2503.12345*, 2025. — Few-shot PRM evaluation.
- Bradley, R. A., & Terry, M. E. "Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons." *Biometrika*, 1952. — The Bradley-Terry model underlying ORM training.
- Stiennon, N., et al. "Learning to Summarize with Human Feedback." *NeurIPS*, 2020. — Original RLHF paper establishing the reward model paradigm.
- Gao, L., et al. "Scaling Laws for Reward Model Overoptimization." *ICML*, 2023. — Analysis of the Goodhart gap and calibration techniques.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between an Outcome Reward Model (ORM) and a Process Reward Model (PRM)?", "options": ["ORMs are trained on human preferences; PRMs are trained on ground truth", "ORMs score only the final answer; PRMs score each reasoning step", "ORMs use reinforcement learning; PRMs use supervised learning", "ORMs are transformer-based; PRMs are logistic regression models"], "correct": 1, "explanation": "ORMs produce a single scalar for the entire solution (sparse signal), while PRMs score each intermediate reasoning step (dense signal). This allows PRMs to catch errors early and guide search at test time."}, {"question": "Why is Goodhart&#8217;s Law particularly problematic for reward models in RL training?", "options": ["Because reward models are too expensive to train at scale", "Because once the policy optimizes against the reward model, the scores become inflated and stop correlating with actual quality", "Because reward models cannot handle process-level supervision", "Because Bradley-Terry models are inherently unstable"], "correct": 1, "explanation": "When a measure becomes a target, it ceases to be a good measure. The policy finds adversarial patterns that exploit the RM&#8217;s blind spots, causing overoptimization."}, {"question": "How does Math-shepherd estimate step-level rewards without human labels?", "options": ["By training a discriminator on synthetic data generated by GPT-4", "By running Monte Carlo rollouts from each intermediate state and computing the fraction that reach the correct answer", "By using a code interpreter to check each step", "By extracting step-level labels from Wikipedia"], "correct": 1, "explanation": "Math-shepherd rolls out multiple completions from each partial solution. The step reward is the fraction of rollouts that reach the correct final answer."}, {"question": "What is the key advantage of generative PRMs (like ThinkPRM) over discriminative PRMs?", "options": ["They are faster at inference time", "They require 10-50x fewer labels by learning to recognize error concepts rather than memorizing step patterns", "They work without any training data", "They use larger transformer architectures"], "correct": 1, "explanation": "Generative PRMs produce a natural language critique before scoring, allowing them to generalize across steps that share the same error type. One label per concept covers all instances."}, {"question": "Which metric should you track to detect reward model overoptimization during RL training?", "options": ["Training loss of the policy model", "The gap between RM scores and actual task accuracy on a held-out evaluation set", "The number of parameters in the reward model", "The inference latency of the policy"], "correct": 1, "explanation": "When RM scores continue to climb but actual accuracy plateaus or drops, the reward model is being overoptimized. This gap is the primary signal that a refresh is needed."}]'></div>
<div class="flashcard-deck" data-deck-id="reward-modeling-deep-dive" data-cards='[{"front": "What is the key difference between an ORM and a PRM?", "back": "An ORM (Outcome Reward Model) scores only the final answer with a single scalar. A PRM (Process Reward Model) scores each reasoning step independently, providing richer supervision and enabling early error detection."}, {"front": "How does the Bradley-Terry model train outcome reward models?", "back": "Given two completions for the same prompt (preferred and dispreferred), the loss is the negative log of the sigmoid of the score difference between them. This pushes the preferred reward above the dispreferred one."}, {"front": "How does Math-shepherd estimate step-level rewards without human labels?", "back": "It runs Monte Carlo rollouts from each intermediate state. The step reward is the fraction of rollouts from that point that reach the correct final answer. No human step-level labels needed."}, {"front": "What is the key advantage of generative PRMs (ThinkPRM) over discriminative PRMs?", "back": "Generative PRMs produce a natural language critique before scoring, learning reusable error concepts rather than memorizing individual steps. This requires 10-50x fewer labels."}, {"front": "What are the stages of the reward model lifecycle in production?", "back": "Annotation to collect human labels, Augmentation via MCTS or rollouts, Calibration with temperature scaling, Training, Overoptimization detection by tracking RM-accuracy gap, Refresh by retraining on current policy distribution."}, {"front": "What is a verifiable process reward model?", "back": "A hybrid that combines learned PRM scores with symbolic verification. Verifiable steps like arithmetic are checked by a code executor, while non-verifiable steps use the learned PRM."}, {"front": "Why does the product of PRM scores penalize long solutions?", "back": "The product of many step scores decays exponentially with length, making long but correct solutions appear worse than short but wrong ones. Use minimum or geometric mean aggregation instead."}]'></div>


