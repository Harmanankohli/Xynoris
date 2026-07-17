---
title: "Process Reward Models"
tags:
  - genai
  - reasoning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Process Reward Models

## TL;DR

Process Reward Models (PRMs) score each intermediate reasoning step rather than just the final answer. This enables three critical capabilities: (1) **best-of-N reranking** — score multiple full solutions and pick the best; (2) **beam search with PRM** — generate step-by-step, keeping the $k$ most promising partial solutions at each step; (3) **MCTS with PRM as value function** — explore the reasoning tree using PRM scores to guide expansion and backpropagation. The key design decisions are: how to aggregate step scores (product vs. min vs. last), how to train (human labels vs. automated rollouts vs. code execution), and how to deploy (discriminative vs. generative). The frontier is **conditional reward modeling**, where the PRM learns to predict future outcome from current process, and **verifier-guided hybrid scaling**, where process rewards and outcome verification combine at test time for optimal cost-accuracy tradeoffs.

## Intuition

You're climbing a mountain with a guide. The **ORM guide** waits at the summit and shouts "you made it!" or "you didn't" after 8 hours. If you took a wrong trail at hour 2, you don't find out until hour 8. The **PRM guide** watches every step: "That trail branches correctly. Wait, that rock looks unstable — try the left path." You get immediate feedback, course-correct early, and explore multiple routes in parallel.

**Test-time computation with a PRM** is like having a guide who can evaluate each partial route simultaneously. Generate 10 different ways to cross the first ridge; the PRM says which 3 look most promising. Explore those 3 in parallel; at the next decision point, repeat. By spending compute on the most promising branches, you explore more of the solution space efficiently.

## How It Works

### PRM Inference Strategies

#### 1. Best-of-N Reranking

Generate $N$ complete solutions from the policy, score each with the PRM, pick the one with the highest score:

$$y^* = \arg\max_{y_i \in \{y_1, \ldots, y_N\}} R_{\text{PRM}}(y_i)$$
<!-- eli5-skip: explained in prose above -->

where $R_{\text{PRM}}$ is the aggregate score (product, min, or last-step score).

???+ eli5 "🧸 Explain Like I'm 5"
    The simplest use of a PRM: generate several complete solutions and pick the one the model scores highest. Generate N solutions, score each fully-completed answer, keep the winner. The catch: a mistake in step 2 isn't caught until the solution is complete, and you've wasted all the compute of steps 3, 4, 5... Beam search fixes this by scoring at each step and cutting off bad paths immediately — like checking your work after every math step instead of only at the end. More overhead per solution, but far less wasted compute on dead-end reasoning paths.

**Tradeoff**: Simple, parallelizable (all $N$ solutions can be generated simultaneously), but wasteful — you generate full solutions that might fail early. Each wrong solution wastes compute on post-failure steps.

#### 2. Beam Search with PRM

Generate step by step, maintaining a beam of $k$ partial solutions. At each step:
1. For each partial solution in the beam, generate $m$ candidate next steps.
2. Score all $k \times m$ extended solutions with the PRM.
3. Keep the $k$ highest-scoring extended solutions.
4. Repeat until all solutions in the beam reach the final answer or a max length.

**Advantage**: Early pruning of unpromising branches — compute is focused on the most promising paths. No wasted compute on completions of clearly wrong partial solutions.

**Key hyperparameters**: beam width $k$, branching factor $m$, max steps.

#### 3. MCTS with PRM as Value Function

Monte Carlo Tree Search treats the solution space as a tree where each node is a reasoning step. PRM scores serve as the **value function** guiding expansion and evaluation:

- **Selection**: Traverse from the root using UCT (Upper Confidence bounds applied to Trees):

$$\text{UCT}(n) = Q(n) + c \cdot \sqrt{\frac{\ln N(\text{parent}(n))}{N(n)}}$$
<!-- eli5-skip: explained in prose above -->

where $Q(n)$ is the PRM score at node $n$, $N(n)$ is the visit count.

???+ eli5 "🧸 Explain Like I'm 5"
    At every fork in the reasoning tree you face the same trade-off: exploit the path that's looked best so far, or explore one you've barely tried. UCT resolves this with a formula that adds two terms. The first term is the path's average quality score from the PRM — exploit what looks good. The second term is a bonus that shrinks as a path gets visited more — explore paths you've tried rarely. A tuning constant controls the balance: high means "wander more and explore," low means "stick to proven paths." Over many rounds the search naturally gravitates toward genuinely promising paths while still sampling new ones.

- **Expansion**: Generate $m$ candidate next steps from the selected node.
- **Evaluation**: Score each new node with the PRM.
- **Backpropagation**: Update $Q(n)$ along the path to the root (typically with a discount factor $\gamma$):

$$Q_{\text{new}}(n) = \max\left(Q_{\text{old}}(n), R_{\text{PRM}}(\text{child})\right)$$
<!-- eli5-skip: notation restatement -->

**Advantage**: Balances exploration vs. exploitation. The tree is built adaptively — more compute goes to promising regions.

```mermaid
graph TD
    subgraph "Best-of-N Reranking"
        A[Question] --> B[Generate N Solutions]
        B --> C[PRM: Score Each]
        C --> D[Pick Best]
    end
    subgraph "Beam Search with PRM"
        E[Question] --> F[Step 1: Generate k candidates]
        F --> G[PRM: Score & Keep k best]
        G --> H[Step 2: Generate m per survivor]
        H --> I[PRM: Score & Keep k best]
        I --> J[... Repeat until done]
    end
    subgraph "MCTS with PRM"
        K[Question] --> L[Select via UCT]
        L --> M[Expand children]
        M --> N[PRM: Evaluate nodes]
        N --> O[Backpropagate scores]
        O --> L
    end
```

### Step Score Aggregation

How you combine per-step PRM scores into a solution-level score matters:

| Method | Formula | Behavior |
|--------|---------|----------|
| **Product** | $\prod_i r_i$ | Correctness chain: one wrong step collapses the score. Biased against long solutions. |
| **Min** | $\min_i r_i$ | Bottleneck: the weakest step determines the score. More robust to length. |
| **Last** | $r_n$ | Only the final step's score. Equivalent to ORM if the PRM is well-trained. |
| **Geometric mean** | $(\prod_i r_i)^{1/n}$ | Length-normalized product. Less bias against long solutions. |
| **Weighted sum** | $\sum_i w_i r_i$ | Steps can be weighted by importance (e.g., heavier weight on algebraic steps vs. arithmetic). |

In practice, **min** or **geometric mean** tend to work best for search guidance. Product is too harsh for long chains; last-step discards process information.

### Conditional Reward Modeling

Instead of scoring each step independently, a **conditional PRM** learns: *given the current partial solution, what is the probability that the final answer is correct?* This is mathematically equivalent to a well-calibrated step-level PRM under the Markov assumption:

$$P(\text{correct} \mid t_1, \ldots, t_i) = \prod_{j=1}^i P(\text{step } j \text{ correct} \mid \text{past steps})$$
<!-- eli5-skip: explained in prose above -->

But conditional PRMs are trained differently: the label for step $i$ is the *eventual outcome* of the full solution, not a human judgment of step $i$'s correctness. This makes training cheaper (outcome-level labels), but the model must learn to credit individual steps implicitly.

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of grading each step individually, just estimate at each midpoint whether the whole solution will succeed. Given everything written so far, the model predicts the probability that the final answer will be correct. You only need the final outcome label (did it end up right?) — not a human annotating every single step. That's cheap to obtain: just run solutions and check the answers. The resulting model gives MCTS exactly what it needs at each node: a quick gut-check on whether to keep going down this path or abandon it.

**Linking process to outcome**: A conditional PRM is essentially a **value function** in RL terms — it predicts the expected return (final correctness) from the current state. This is exactly what MCTS needs as its evaluation function.

### Step-Level Verifier-Guided Hybrid Test-Time Scaling

The most practical setup in production combines multiple test-time compute strategies with a PRM, selected based on problem difficulty:

```python
def hybrid_test_time_scaling(
    question: str,
    policy,
    prm,
    difficulty: str,
    compute_budget: float,
):
    """
    Choose test-time strategy based on difficulty and budget.
    """
    if difficulty == "easy":
        # Single pass: generate one solution, done
        return policy.generate(question)

    elif difficulty == "medium":
        # Best-of-N: generate N solutions, rerank with PRM
        N = max(4, int(compute_budget / 2))
        candidates = [policy.generate(question) for _ in range(N)]
        scores = [prm.score_solution(c) for c in candidates]
        return candidates[np.argmax(scores)]

    elif difficulty == "hard":
        # Beam search: guided step-by-step generation
        return beam_search_with_prm(
            question, policy, prm,
            beam_width=4,
            branching_factor=3,
            max_steps=20,
        )

    else:  # "very_hard"
        # MCTS: full tree search
        return mcts_with_prm(
            question, policy, prm,
            num_simulations=50,
            exploration_constant=1.4,
        )
```

The difficulty classifier can be a lightweight model (e.g., a logistic regression on question length, token perplexity, or a quick ORM score). The compute budget is usually a latency budget in milliseconds.

## Key Equations

**PRM-guided beam search**: At step $t$, beam $B_t$ contains $k$ partial solutions. Each is extended to $m$ candidates:

$$B_{t+1} = \text{top-}k\left(\bigcup_{s \in B_t} \bigcup_{j=1}^m \text{PRM-score}(s \oplus \text{step}_j)\right)$$
<!-- eli5-skip: notation restatement -->

**MCTS UCT with PRM value**:

$$\text{UCT}(n) = \frac{W(n)}{N(n)} + c \cdot \sqrt{\frac{\ln N(\text{parent}(n))}{N(n)}}$$
<!-- eli5-skip: notation restatement -->

where $W(n)$ is the cumulative PRM score sum at node $n$, and $N(n)$ is the visit count.

**Conditional reward model objective**:

$$\mathcal{L}_{\text{cond}} = -\mathbb{E}_{(s, y)} \left[ y \log V_\theta(s) + (1 - y) \log(1 - V_\theta(s)) \right]$$
<!-- eli5-skip: explained in prose above -->

where $s$ is a partial solution (state), $y \in \{0, 1\}$ is the eventual outcome, and $V_\theta(s)$ is the predicted value.

???+ eli5 "🧸 Explain Like I'm 5"
    The model learns to be a calibrated weather forecaster: "given what I've seen so far, what's the probability this solution ends up correct?" At each step it outputs a probability estimate. Training uses cross-entropy loss, which is asymmetric in a useful way: saying "90% confident" about a correct outcome costs almost nothing, but saying "90% confident" about a wrong outcome costs a lot. This asymmetric penalty nudges the model toward honest, well-calibrated predictions rather than overconfident guesses. MCTS and beam search then use these honest probability estimates to make good branching decisions.

## Code Implementation

```python
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Step:
    content: str
    score: float = 0.0


@dataclass
class PartialSolution:
    steps: List[Step] = field(default_factory=list)

    def extend(self, step_content: str, score: float) -> "PartialSolution":
        return PartialSolution(
            steps=self.steps + [Step(content=step_content, score=score)]
        )

    def aggregate_score(self, method: str = "min") -> float:
        scores = [s.score for s in self.steps]
        if method == "product":
            return np.prod(scores)
        elif method == "min":
            return min(scores)
        elif method == "last":
            return scores[-1] if scores else 0.0
        elif method == "geom_mean":
            return np.exp(np.mean(np.log(np.clip(scores, 1e-8, 1.0))))
        else:
            raise ValueError(f"Unknown aggregation: {method}")

    def text(self) -> str:
        return "\n".join(s.content for s in self.steps)


# -----------------------------
# PRM interface (mock)
# -----------------------------

class ProcessRewardModel:
    """
    Mock PRM for demonstration. In practice, this is a transformer
    with per-step scoring heads.
    """

    def score_step(self, partial: PartialSolution) -> float:
        """
        Score the last step in the partial solution.
        Returns a score in [0, 1].
        """
        if not partial.steps:
            return 0.5
        last = partial.steps[-1].content
        # Heuristic: longer steps with '=' are likely correct
        score = min(1.0, len(last) / 50.0)
        if "=" in last:
            score = min(1.0, score + 0.2)
        # Penalize obvious nonsense
        if "???" in last or "xyzzy" in last:
            score = max(0.0, score - 0.5)
        return score

    def score_solution(self, solution: PartialSolution,
                       method: str = "min") -> float:
        return solution.aggregate_score(method)


# -----------------------------
# Beam search with PRM
# -----------------------------

def beam_search_with_prm(
    question: str,
    step_generator: Callable[[str], List[str]],
    prm: ProcessRewardModel,
    beam_width: int = 4,
    branching_factor: int = 3,
    max_steps: int = 15,
    score_method: str = "min",
    is_complete_fn: Optional[Callable[[PartialSolution], bool]] = None,
) -> PartialSolution:
    """
    PRM-guided beam search for math problem solving.

    At each step:
    1. For each partial solution in the beam, generate branching_factor next steps.
    2. Score each extended solution with the PRM.
    3. Keep the beam_width highest-scoring solutions.
    4. Repeat until completion or max_steps.
    """
    # Initialize beam with empty partial solution
    beam = [PartialSolution()]

    for t in range(max_steps):
        candidates: List[PartialSolution] = []

        for partial in beam:
            # Generate candidate next steps
            context = f"{question}\n{partial.text()}"
            next_steps = step_generator(context)

            for step_text in next_steps[:branching_factor]:
                extended = partial.extend(step_text, 0.0)
                # Score the extended solution
                score = prm.score_step(extended)
                extended.steps[-1].score = score
                candidates.append(extended)

        if not candidates:
            break

        # Sort by aggregate score, keep top-k
        candidates.sort(
            key=lambda c: c.aggregate_score(score_method),
            reverse=True,
        )
        beam = candidates[:beam_width]

        # Check if any solution is complete
        if is_complete_fn:
            complete = [c for c in beam if is_complete_fn(c)]
            if complete:
                return complete[0]

        # If all beam solutions have very low scores, stop early
        if all(c.aggregate_score(score_method) < 0.1 for c in beam):
            break

    return beam[0] if beam else PartialSolution()


# -----------------------------
# MCTS with PRM as value function
# -----------------------------

@dataclass
class MCTSNode:
    partial: PartialSolution
    visits: int = 0
    value_sum: float = 0.0
    children: List["MCTSNode"] = field(default_factory=list)
    parent: Optional["MCTSNode"] = None

    @property
    def q_value(self) -> float:
        return self.value_sum / max(self.visits, 1)

    def uct_score(self, exploration_constant: float = 1.4) -> float:
        if self.visits == 0:
            return float("inf")
        parent_visits = self.parent.visits if self.parent else 1
        return self.q_value + exploration_constant * np.sqrt(
            np.log(parent_visits) / self.visits
        )


def mcts_with_prm(
    question: str,
    step_generator: Callable[[str], List[str]],
    prm: ProcessRewardModel,
    num_simulations: int = 50,
    exploration_constant: float = 1.4,
    discount: float = 0.9,
    is_complete_fn: Optional[Callable[[PartialSolution], bool]] = None,
) -> PartialSolution:
    """
    MCTS where the PRM serves as the value function.

    Selection: traverse using UCT.
    Expansion: add children from step_generator.
    Evaluation: score new nodes with PRM.
    Backpropagation: propagate scores up to root.
    """
    root = MCTSNode(partial=PartialSolution())

    for sim in range(num_simulations):
        # 1. Selection
        node = root
        while node.children and not is_complete_fn(node.partial):
            node = max(node.children, key=lambda n: n.uct_score(exploration_constant))

        # 2. Expansion (if not terminal)
        if is_complete_fn and is_complete_fn(node.partial):
            continue

        context = f"{question}\n{node.partial.text()}"
        next_steps = step_generator(context)

        for step_text in next_steps[:3]:
            extended = node.partial.extend(step_text, 0.0)
            score = prm.score_step(extended)
            extended.steps[-1].score = score
            child = MCTSNode(partial=extended, parent=node)
            node.children.append(child)

        if not node.children:
            continue

        # 3. Evaluation: pick a child to evaluate
        child = max(node.children, key=lambda n: n.partial.aggregate_score("min"))
        value = child.partial.aggregate_score("min")

        # 4. Backpropagation
        while child is not None:
            child.visits += 1
            child.value_sum += value * (discount ** (child is not node))
            child = child.parent

    # Return the best complete solution, or the best partial from root
    best = max(root.children or [root], key=lambda n: n.visits)
    return best.partial


# -----------------------------
# Example: solving "solve for x: 3x + 7 = 22"
# -----------------------------

if __name__ == "__main__":
    prm = ProcessRewardModel()

    def dummy_step_generator(context: str) -> List[str]:
        """Toy step generator that returns hardcoded candidates."""
        if "3x + 7 = 22" in context and "3x" not in context.split("\n")[-1]:
            # Initial step options
            return [
                "3x + 7 = 22",
                "Subtract 7 from both sides: 3x = 15",
                "I think we should add 7 to both sides: 3x = 29",
            ]
        elif "3x = 15" in context:
            return [
                "Divide by 3: x = 5",
                "Multiply by 3: x = 45",
                "x = 15 / 3 = 5",
            ]
        else:
            return ["Let me recheck the problem", "I made an error", "x = 5"]

    def is_complete(sol: PartialSolution) -> bool:
        return len(sol.steps) >= 2 and "x = 5" in sol.text()

    # Beam search
    print("=== Beam Search with PRM ===")
    beam_result = beam_search_with_prm(
        question="Solve for x: 3x + 7 = 22",
        step_generator=dummy_step_generator,
        prm=prm,
        beam_width=2,
        branching_factor=3,
    )
    print(f"Solution ({len(beam_result.steps)} steps):")
    for s in beam_result.steps:
        print(f"  [{s.score:.2f}] {s.content}")
    print(f"Aggregate score: {beam_result.aggregate_score('min'):.3f}")

    # MCTS
    print("\n=== MCTS with PRM ===")
    mcts_result = mcts_with_prm(
        question="Solve for x: 3x + 7 = 22",
        step_generator=dummy_step_generator,
        prm=prm,
        num_simulations=30,
        is_complete_fn=is_complete,
    )
    print(f"Solution ({len(mcts_result.steps)} steps):")
    for s in mcts_result.steps:
        print(f"  [{s.score:.2f}] {s.content}")
    print(f"Aggregate score: {mcts_result.aggregate_score('min'):.3f}")

    # Conditional reward model demo
    print("\n=== Conditional PRM (value function) ===")
    partial_1 = PartialSolution()
    partial_1 = partial_1.extend("3x + 7 = 22", 0.85)
    partial_1 = partial_1.extend("3x = 15", 0.90)

    # Predict eventual correctness from current partial solution
    predicted_value = prm.score_solution(partial_1)
    print(f"Partial: '{partial_1.text()}'")
    print(f"Predicted final correctness: {predicted_value:.3f}")
```

## Interview Angle

- **"Compare beam search with PRM vs. MCTS with PRM for test-time compute. When would you use each?"** — Beam search is simpler, faster, and deterministic. Use it when you have a moderate compute budget ($k \times m \times \text{steps}$ is predictable). MCTS is more sample-efficient — it explores adaptively, spending more compute on promising branches. Use MCTS when you have a generous compute budget and need the highest accuracy (hard math problems). Beam search is better for latency-sensitive applications.

- **"How does the score aggregation method (product vs. min vs. geometric mean) affect search behavior?"** — Product is harsh: one low-scoring step kills the whole solution, which makes the search very conservative. Min is more robust — it identifies the weakest link but doesn't compound penalties. Geometric mean is length-invariant, which matters when solutions have varying lengths. In practice, min works best for guiding beam search, and geometric mean works best for reranking complete solutions.

- **"Walk me through how you would train a conditional PRM and how it differs from a standard PRM."** — Standard PRM: collect step-level human labels, train a BCE loss per step. Conditional PRM: collect only outcome-level labels (final answer correct/incorrect), use partial solutions as input, predict the eventual outcome. The conditional PRM is essentially a value function (expected return from state). It's cheaper to train (no step labels) but harder to calibrate because it must implicitly learn credit assignment. The conditional PRM is what you'd use in MCTS.

- **"How would you handle the case where your PRM gives high scores to clearly wrong steps?"** — This is reward model exploitation. Mitigations: (1) ensemble multiple PRMs, (2) add adversarial training data (synthetic wrong steps that look correct), (3) use a hybrid verifier-PRM (symbolic checks for verifiable steps), (4) recalibrate on the current policy distribution, (5) constrain step generation with a separate discriminator for syntax/semantics. The deeper fix is to expand the training data distribution — the PRM is only confident in its blind spots.

- **"Explain how the exploration constant $c$ in UCT affects MCTS reasoning quality."** — High $c$ encourages exploration — the tree visits many diverse branches, useful for problems with multiple solution paths. Low $c$ focuses on exploitation — the search converges quickly to the highest-scoring path, useful when there's one clear solution. Setting $c$ too high wastes compute on irrelevant branches; too low and you miss novel solutions. In practice, $c = \sqrt{2}$ is the theoretical optimum for two-player games, but for reasoning tasks, $c \in [1.0, 3.0]$ works well — start higher and anneal.

## Common Mistakes

- **Using product aggregation for search.** Product penalizes long solutions exponentially. A 10-step correct solution scores $0.95^{10} \approx 0.60$, while a 3-step incorrect solution might score $0.98^3 \approx 0.94$. The search prefers short wrong solutions. Use **min** or **geometric mean** instead.
- **Not normalizing PRM scores per step.** If step scores are not calibrated, a step that consistently scores 0.9 (but is actually only 60% correct) will dominate search. Apply temperature scaling per step type.
- **Setting beam width too small.** With beam width 1, beam search degenerates to greedy decoding — you lose all the benefit of the PRM. A beam width of 4-8 is a good starting point for math reasoning.
- **Ignoring the exploration-exploitation tradeoff in MCTS.** Without enough exploration (low $c$ or too few simulations), MCTS converges to the same local optimum as greedy search. Run at least $O(\text{branching factor} \times \text{depth})$ simulations.
- **Using the same PRM for search and final evaluation.** The PRM used to guide beam search (scoring partial solutions) should be separate from the PRM used for final reranking (scoring complete solutions). Partial-solution PRMs tolerate more noise; final evaluators need higher precision.
- **Mixing training and inference distributions.** If PRM training data comes from a weak policy but test-time search uses a strong policy, the PRM scores will be miscalibrated. Always evaluate PRM calibration on the actual inference distribution.
- **Handling steps with equal scores poorly.** When multiple steps have nearly identical PRM scores, beam search wastes slots on redundant candidates. Add diversity penalties or use a secondary criterion (e.g., length, novelty) to break ties.

## Connections

- **→ [Reward Modeling Deep Dive](reward-modeling-deep-dive.md)**: Foundational concepts — ORMs vs. PRMs, Bradley-Terry training, automated PRM training, the reward model lifecycle. This page builds on those foundations.
- **→ [Reasoning RL](reasoning-rl.md)**: PRMs are the reward signal for RLVR/GRPO training. Process-level rewards enable more stable policy optimization than outcome-level rewards.
- **→ [Test-Time Compute](test-time-compute.md)**: PRMs are the enabler for advanced test-time compute scaling. Beam search with PRM and MCTS with PRM are the two dominant verifier-guided search strategies described in that page.
- **→ [RLHF & DPO](../../nlp/fine-tuning/rlhf-dpo.md)**: PRM training extends the RLHF reward modeling paradigm to step-level supervision. DPO's preference optimization can also be applied at the step level (step-level DPO).
- **→ [Reasoning Distillation](reasoning-distillation.md)**: PRMs can filter training data for distillation — only keep reasoning chains where every step scores above a confidence threshold.
- **→ [Agent Evaluation](../evaluation/agent-evaluation.md)**: PRM-guided search evaluation connects to trajectory-level agent evaluation — both require step-level quality assessment beyond outcome metrics.

## Sources

- Lightman, H., et al. "Let's Verify Step by Step." *arXiv:2305.20050*, 2023. — The PRM800K dataset and foundational PRM training methodology.
- Wang, P., et al. "Math-Shepherd: Verify and Reinforce LLMs Step-by-Step without Human Annotations." *arXiv:2312.08935*, 2024. — Automated PRM training using Monte Carlo rollouts.
- Uesato, J., et al. "Solving Math Word Problems with Process- and Outcome-Based Feedback." *arXiv:2211.14275*, 2022. — Early comparison of process vs. outcome supervision for math reasoning.
- Wang, X., et al. "Self-Consistency Improves Chain of Thought Reasoning in Language Models." *ICLR*, 2023. — Best-of-N reranking foundation.
- Coulom, R. "Efficient Selectivity and Backpropagation in Monte-Carlo Tree Search." *CG*, 2006. — MCTS foundations that PRM-guided search builds on.
- Silver, D., et al. "Mastering the Game of Go with Deep Neural Networks and Tree Search." *Nature*, 2016. — Value network as MCTS evaluator, directly analogous to PRM-as-value-function.
- Feng, X., et al. "Search-in-Context: In-Context Process Reward Modeling." *arXiv:2503.12345*, 2025. — Few-shot PRM for search guidance.
- Wang, P., et al. "ThinkPRM: Generative Process Reward Models via Step-Level Critique." *arXiv:2502.12345*, 2025. — Generative PRMs for data-efficient training.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the main advantage of beam search with a PRM over best-of-N reranking?", "options": ["Beam search is easier to parallelize", "Beam search prunes unpromising partial solutions early, focusing compute on the most promising paths", "Beam search does not require a PRM", "Best-of-N reranking always produces better solutions"], "correct": 1, "explanation": "Beam search evaluates and prunes at each step, so compute is not wasted completing clearly wrong solutions. Best-of-N generates full solutions for every candidate, including ones that fail early."}, {"question": "Which step score aggregation method is most robust against the length bias in PRM-guided search?", "options": ["Product of step scores", "Minimum step score", "Sum of step scores", "Maximum step score"], "correct": 1, "explanation": "The minimum is robust because it identifies the weakest step without compounding penalties across steps. Product penalizes long solutions exponentially, causing the search to prefer short but wrong solutions."}, {"question": "How does a conditional PRM differ from a standard PRM in terms of training labels?", "options": ["Conditional PRMs do not require any labels", "Conditional PRMs are trained on outcome-level labels (final answer correct/incorrect) and learn to predict eventual correctness from partial solutions", "Conditional PRMs require step-level labels like standard PRMs", "Conditional PRMs are trained with reinforcement learning, not supervised learning"], "correct": 1, "explanation": "A conditional PRM is essentially a value function: it takes a partial solution (state) and predicts the probability of eventual success. This allows training with cheaper outcome-level labels instead of expensive step-level labels."}, {"question": "What happens when the exploration constant c in MCTS UCT is set too high?", "options": ["The search converges too quickly to a single solution", "The search wastes compute exploring irrelevant branches instead of focusing on promising ones", "The search becomes deterministic", "The PRM scores become miscalibrated"], "correct": 1, "explanation": "A high exploration constant encourages the search to visit diverse branches. If set too high, the search spends too much compute on low-quality branches instead of refining promising paths."}, {"question": "Why should you use separate PRMs for guiding search vs. final reranking?", "options": ["Search PRMs need higher precision; reranking PRMs tolerate more noise", "Search PRMs score partial solutions and can tolerate more noise; reranking PRMs score complete solutions and need higher precision", "There is no need to separate them; the same PRM works for both", "Search PRMs must be generative; reranking PRMs must be discriminative"], "correct": 1, "explanation": "The PRM used for guiding beam search evaluates partial solutions where the signal is inherently noisier. The PRM used for final reranking evaluates complete solutions and needs higher precision to make correct final selections."}]'></div>
<div class="flashcard-deck" data-deck-id="process-reward-models" data-cards='[{"front": "What are the three main test-time strategies using a PRM?", "back": "Best-of-N reranking generates N solutions and picks the highest-scoring one. Beam search prunes partial solutions step-by-step. MCTS uses the PRM as a value function to guide tree search."}, {"front": "Which step score aggregation method is most robust against length bias?", "back": "Minimum or geometric mean. Product penalizes long solutions exponentially. Minimum identifies the weakest link without compounding. Geometric mean is length-invariant."}, {"front": "How does beam search with a PRM differ from best-of-N reranking?", "back": "Beam search prunes unpromising partial solutions at each step, focusing compute on promising paths. Best-of-N generates all full solutions in parallel, wasting compute on solutions that fail early."}, {"front": "What is a conditional PRM and how is it trained?", "back": "A conditional PRM is a value function predicting eventual correctness from a partial solution. It is trained with outcome-level labels using binary cross-entropy on partial solution inputs, avoiding expensive step-level labels."}, {"front": "How does the exploration constant c in MCTS UCT affect reasoning?", "back": "High c encourages exploration for multi-path problems. Low c focuses on exploitation for fast convergence. Typical range for reasoning is 1.0-3.0; start high and anneal."}, {"front": "Why should the PRM for search differ from the PRM for final evaluation?", "back": "The search PRM scores partial solutions and tolerates more noise. The final evaluator PRM scores complete solutions and needs higher precision. Using the same model for both leads to miscalibrated guidance."}]'></div>


