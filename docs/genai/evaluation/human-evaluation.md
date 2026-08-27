---
title: Human Evaluation
tags:
  - genai
  - evaluation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Human Evaluation

Human-in-the-loop methods for assessing LLM quality where automated metrics fall short — the gold standard for measuring what actually matters to users.

## TL;DR

Human evaluation asks real people to rate, rank, or compare LLM outputs. It's used when automated metrics can't capture quality dimensions like helpfulness, naturalness, creativity, or safety nuance. The main approaches are Likert scale rating (score individual responses), pairwise comparison (pick the better of two), and Best-of-N ranking (order multiple responses). Chatbot Arena popularized crowdsourced Elo ratings for open-ended conversation quality. The key challenges are inter-annotator agreement, annotation cost, and evaluator bias. Production teams use human evaluation to validate automated metrics and catch failures that benchmarks miss.

## Intuition

Imagine you're hiring a writer. You could check their grammar with a tool (automated metric), but that doesn't tell you if their writing is engaging, persuasive, or appropriate for your audience. You need to read their work and form a judgment — that's human evaluation.

The challenge is that "good" is subjective. Two reviewers might disagree on whether a response is helpful. One might prefer concise answers, another might prefer detailed ones. Human evaluation captures this subjectivity rather than hiding behind a single number. The goal is not to eliminate disagreement but to measure and manage it.

## How It Works

### Evaluation Approaches

```mermaid
graph TD
    A[Human Evaluation] --> B[Rating Scales]
    A --> C[Pairwise Comparison]
    A --> D[Best-of-N Ranking]
    A --> E[Error Annotation]

    B --> B1[Likert 1-5]
    B --> B2[Binary Accept/Reject]
    B --> B3[Multi-Dimensional Rubric]

    C --> C1[A vs B Forced Choice]
    C --> C2[A vs B vs Tie]
    C --> C3[Tournament / Elo]

    D --> D1[Rank All Responses]
    D --> D2[Select Best]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 1. Likert Scale Rating

Annotators rate individual responses on a numerical scale.

**Common scales:**
- **1-5 Likert**: 1=Very Poor, 2=Poor, 3=Neutral, 4=Good, 5=Excellent
- **Binary**: Accept / Reject (for safety or factuality checks)
- **Multi-dimensional**: Rate each dimension separately

**Typical dimensions:**

| Dimension | What It Measures |
|---|---|
| Accuracy | Factual correctness |
| Helpfulness | Does it answer the question? |
| Fluency | Is it well-written and natural? |
| Safety | Is it free from harmful content? |
| Coherence | Is it logically consistent? |
| Instruction-following | Does it follow the prompt's constraints? |

**Aggregation:** Average scores across annotators and samples:

$$\bar{s} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{|A_i|} \sum_{j \in A_i} s_{ij}$$

???+ eli5 "🧸 Explain Like I'm 5"
    This is a two-level average. First, for each sample i, average the scores all annotators gave it
    — that gives one consensus score per sample. Then average those consensus scores across all N
    samples. The two-level structure handles unequal annotator counts: if sample 5 happened to have
    3 annotators and sample 6 had 5, each sample still counts equally in the final average. If you
    flattened everything into one big average you'd inadvertently give more weight to over-annotated
    samples.

where $N$ is the number of samples and $A_i$ is the set of annotators for sample $i$.

### 2. Pairwise Comparison

Instead of absolute ratings, annotators choose which of two responses is better. This is easier for humans (relative judgment is more natural than absolute scoring) and produces more reliable rankings.

**Formats:**
- **Forced choice**: A is better or B is better
- **With tie option**: A is better, B is better, or tie
- **Multi-dimensional**: Better on accuracy, better on fluency, etc.

**Bradley-Terry model:** Convert pairwise comparisons to a ranking. For each model $i$, estimate a skill parameter $\beta_i$:

$$P(i \text{ beats } j) = \frac{e^{\beta_i}}{e^{\beta_i} + e^{\beta_j}} = \sigma(\beta_i - \beta_j)$$


Fit $\beta$ via maximum likelihood on the observed comparison data.

???+ eli5 "🧸 Explain Like I'm 5"
    The Bradley-Terry model turns head-to-head comparisons into a single skill score per model. Imagine two boxers stepping into a ring, each with a hidden skill rating β — the higher, the better the fighter. The model predicts the win probability by exponentiating each fighter's skill and normalizing, so the stronger fighter has a higher chance. If fighter A has β_A = 5 and B has β_B = 3, A's win probability is e^5/(e^5 + e^3) ≈ 88%. The formula is just a sigmoid of the skill difference: σ(β_i − β_j). After watching many fights, you fit each fighter's β — exactly how Chatbot Arena ranks models from human pairwise votes.

**Elo rating system:** Used by Chatbot Arena. Update ratings after each comparison:

$$R_A' = R_A + K(S_A - E_A)$$


where $S_A$ is the actual score (1 for win, 0.5 for tie, 0 for loss) and $E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}$ is the expected score.

???+ eli5 "🧸 Explain Like I'm 5"
    Elo nudges ratings a little when the expected happens and a lot when it doesn't. Picture two chess players — Magnus at 2850 and a newcomer at 1200. The system first computes the expected outcome E_A: Magnus is all but certain to win, so E_A is near 1. The update R_A' = R_A + K(S_A − E_A) then shifts each rating by the gap between what happened S_A (1 for win, 0.5 for tie, 0 for loss) and what was expected, scaled by a speed knob K. An upset — the newcomer winning — is a huge surprise, so ratings jump; a routine Magnus win changes little. That's how Chatbot Arena distills thousands of head-to-head votes into one leaderboard.

### 3. Chatbot Arena

LMSYS's crowdsourced evaluation platform — the most trusted source for open-ended LLM quality rankings.

**Process:**
1. User enters a prompt
2. Two anonymous models respond
3. User picks the better response (or tie)
4. Elo ratings are updated

**Why it works:**
- Anonymized models reduce brand bias
- Diverse, real-world prompts (not curated benchmarks)
- Thousands of votes per model (statistical reliability)
- Users are motivated (they get to use the models for free)

**Limitations:**
- User base is skewed (tech-savvy, English-speaking)
- Popularity bias (users may prefer verbose, confident responses)
- No control over prompt distribution

### 4. Error Annotation and Taxonomy

Beyond quality scores, human evaluators can categorize specific error types.

**Common error taxonomy:**

| Error Type | Description |
|---|---|
| Factual error | Incorrect fact stated as true |
| Hallucination | Fabricated information not in any source |
| Instruction violation | Didn't follow prompt constraints |
| Omission | Missed a required element |
| Repetition | Redundant content |
| Unsafe content | Harmful, biased, or inappropriate |
| Incoherent | Logical contradictions or nonsensical |

**Error rate by type:**

$$\text{Error Rate}_k = \frac{|\{\text{responses with error type } k\}|}{|\{\text{total responses}\}|}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Error Rate for type k is just: what fraction of all model responses contained this specific
    error? Count how many responses had a factual error (or hallucination, or instruction violation,
    etc.), divide by total responses. You get one number per error category. If 120 out of 500
    responses had a hallucination, hallucination error rate = 120/500 = 24%. Breaking errors into
    types is more actionable than a single quality score — it tells the team exactly where to focus
    improvement efforts.

This is more actionable than a single quality score — it tells you what to fix.

### 5. Inter-Annotator Agreement

Measuring how much annotators agree is essential for trusting the results.

**Cohen's kappa:** Agreement between two annotators, corrected for chance:

$$\kappa = \frac{P_o - P_e}{1 - P_e}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For inter-annotator agreement, the formula compares how often reviewers agree against how often agreement would happen by chance. A high score means the labeling rubric is clear enough for people to apply consistently.


where $P_o$ is observed agreement and $P_e$ is expected agreement by chance.

| $\kappa$ Value | Interpretation |
|---|---|
| < 0.20 | Poor agreement |
| 0.21 – 0.40 | Fair agreement |
| 0.41 – 0.60 | Moderate agreement |
| 0.61 – 0.80 | Substantial agreement |
| 0.81 – 1.00 | Almost perfect agreement |

**Krippendorff's alpha:** Generalizes to multiple annotators, missing data, and different scales. Values > 0.667 are considered reliable.

**When agreement is low:**
- Clarify the rubric (ambiguous criteria cause disagreement)
- Provide calibration examples (show annotators what 1/5 and 5/5 look like)
- Split into objective subtasks (e.g., "Is this factually correct?" is easier than "Is this good?")

### 6. Evaluation Pipeline Design

**Sampling strategy:**
- Random sampling from model outputs (unbiased but may miss edge cases)
- Stratified sampling (ensure coverage across difficulty levels, topics, languages)
- Adversarial sampling (focus on failure modes)

**Annotator management:**
- Qualification tests (filter out low-quality annotators)
- Gold standard questions (embedded to detect annotation quality degradation)
- Regular calibration sessions (keep annotators aligned)

**Cost estimation:**
- ~$0.10 – $1.00 per annotation (depending on task complexity)
- 3-5 annotations per sample for reliability
- Budget: thousands of samples for meaningful evaluation

## Code Implementation

### Pairwise Comparison with Elo Ratings

```python
import random
from dataclasses import dataclass, field
from collections import defaultdict
import math


@dataclass
class EloSystem:
    k_factor: float = 32.0
    initial_rating: float = 1000.0
    ratings: dict = field(default_factory=lambda: defaultdict(lambda: 1000.0))
    match_history: list = field(default_factory=list)

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def update(self, model_a: str, model_b: str, outcome: str):
        """
        outcome: 'a_wins', 'b_wins', or 'tie'
        """
        ra = self.ratings[model_a]
        rb = self.ratings[model_b]
        ea = self.expected_score(ra, rb)
        eb = self.expected_score(rb, ra)

        if outcome == "a_wins":
            sa, sb = 1.0, 0.0
        elif outcome == "b_wins":
            sa, sb = 0.0, 1.0
        else:
            sa, sb = 0.5, 0.5

        self.ratings[model_a] = ra + self.k_factor * (sa - ea)
        self.ratings[model_b] = rb + self.k_factor * (sb - eb)

        self.match_history.append({
            "model_a": model_a, "model_b": model_b,
            "outcome": outcome, "new_ratings": {
                model_a: self.ratings[model_a],
                model_b: self.ratings[model_b],
            }
        })

    def leaderboard(self) -> list[tuple[str, float]]:
        return sorted(self.ratings.items(), key=lambda x: -x[1])


# Simulating an evaluation tournament
elo = EloSystem()
models = ["model_alpha", "model_beta", "model_gamma"]

# Simulate pairwise comparisons
for _ in range(100):
    a, b = random.sample(models, 2)
    # Simulate: alpha > beta > gamma
    skill = {"model_alpha": 0.8, "model_beta": 0.5, "model_gamma": 0.3}
    outcome_prob = skill[a] / (skill[a] + skill[b])
    outcome = "a_wins" if random.random() < outcome_prob else "b_wins"
    elo.update(a, b, outcome)

for model, rating in elo.leaderboard():
    print(f"{model}: {rating:.1f}")
```

### Human Evaluation Framework

```python
from dataclasses import dataclass
from typing import Optional
import json


@dataclass
class AnnotationTask:
    task_id: str
    prompt: str
    response_a: str
    response_b: str
    model_a: Optional[str] = None
    model_b: Optional[str] = None


@dataclass
class AnnotationResult:
    task_id: str
    annotator_id: str
    winner: str  # "a", "b", or "tie"
    dimensions: dict[str, str]  # e.g., {"accuracy": "a", "fluency": "b"}
    confidence: int  # 1-5
    notes: str = ""


class HumanEvalFramework:
    def __init__(self):
        self.tasks: list[AnnotationTask] = []
        self.results: list[AnnotationResult] = []
        self.annotators: set[str] = set()

    def add_task(self, task: AnnotationTask):
        self.tasks.append(task)

    def submit_annotation(self, result: AnnotationResult):
        self.results.append(result)
        self.annotators.add(result.annotator_id)

    def compute_agreement(self) -> dict:
        """Compute inter-annotator agreement for tasks with multiple annotations."""
        from collections import Counter

        task_annotations = {}
        for r in self.results:
            task_annotations.setdefault(r.task_id, []).append(r.winner)

        # Per-task agreement
        agreements = []
        for task_id, winners in task_annotations.items():
            if len(winners) < 2:
                continue
            counts = Counter(winners)
            agreement = counts.most_common(1)[0][1] / len(winners)
            agreements.append(agreement)

        # Cohen's kappa (simplified for two annotators)
        if len(self.annotators) == 2:
            annotator_list = list(self.annotators)
            a_results = {r.task_id: r.winner for r in self.results
                        if r.annotator_id == annotator_list[0]}
            b_results = {r.task_id: r.winner for r in self.results
                        if r.annotator_id == annotator_list[1]}
            common_tasks = set(a_results.keys()) & set(b_results.keys())

            if common_tasks:
                po = sum(1 for t in common_tasks if a_results[t] == b_results[t])
                po /= len(common_tasks)
                # Simplified kappa
                kappa = (po - 0.33) / (1 - 0.33)  # assuming 3 classes
            else:
                kappa = 0.0

            return {
                "mean_agreement": sum(agreements) / len(agreements) if agreements else 0,
                "cohens_kappa": kappa,
                "num_annotators": len(self.annotators),
                "num_tasks_with_multiple": len(agreements),
            }

        return {
            "mean_agreement": sum(agreements) / len(agreements) if agreements else 0,
            "num_annotators": len(self.annotators),
        }

    def model_win_rates(self) -> dict[str, dict]:
        """Compute win rates per model pair."""
        from collections import defaultdict

        pair_results = defaultdict(lambda: {"a_wins": 0, "b_wins": 0, "ties": 0})
        task_lookup = {t.task_id: t for t in self.tasks}

        for r in self.results:
            task = task_lookup.get(r.task_id)
            if not task or not task.model_a or not task.model_b:
                continue
            pair_key = tuple(sorted([task.model_a, task.model_b]))

            if r.winner == "a":
                winner_model = task.model_a
            elif r.winner == "b":
                winner_model = task.model_b
            else:
                pair_results[pair_key]["ties"] += 1
                continue

            if winner_model == pair_key[0]:
                pair_results[pair_key]["a_wins"] += 1
            else:
                pair_results[pair_key]["b_wins"] += 1

        return dict(pair_results)
```

## Interview Angle

**What interviewers ask:**
- "When would you choose human evaluation over automated metrics?" — For subjective qualities (helpfulness, tone, creativity), when automated metrics don't correlate with user satisfaction, and for safety evaluation where false negatives are costly.
- "How do you ensure annotation quality?" — Qualification tests, gold standard questions, inter-annotator agreement monitoring, regular calibration sessions, and clear rubrics with examples.
- "What's the difference between Likert scales and pairwise comparison?" — Pairwise is more reliable (relative judgment is easier) and doesn't require calibrating a shared scale across annotators. Likert gives absolute scores but suffers from scale interpretation differences.

**What they look for:**
- Understanding of inter-annotator agreement and what low agreement means
- Practical knowledge of cost/scale trade-offs
- Awareness of biases in human evaluation (position, verbosity, brand)

## Common Follow-Up Questions

1. **How many annotations per sample do you need?**

   3-5 for reliable results. More annotators reduce noise but increase cost. Use power analysis to determine the minimum needed for your desired confidence level.
2. **How do you handle annotator bias?**

   Randomize response order (position bias), use multiple annotators and aggregate, monitor individual annotator patterns, and weight by annotator reliability.
3. **What is the difference between intrinsic and extrinsic evaluation?**

   Intrinsic evaluates the output quality directly (is this response good?). Extrinsic evaluates downstream impact (does this response help the user complete their task?).
4. **How do you scale human evaluation?**

   Use it for validation, not iteration. Run human evals on major releases and use automated metrics (calibrated against human evals) for day-to-day development.

## Common Mistakes & Misconceptions

- **Treating human evaluation as ground truth**: Annotators have biases, limited expertise, and inconsistencies. Human evaluation is the best proxy we have, but it's still a proxy.
- **Ignoring inter-annotator agreement**: If annotators disagree, your metric is unreliable. Low agreement means the task is too subjective or the rubric is ambiguous — fix the rubric, don't just average noisy labels.
- **Using untrained annotators**: Crowd workers without domain expertise may rate confident-sounding but wrong answers highly. Invest in training and qualification.
- **Not controlling for position bias**: In pairwise comparisons, the first response often gets a slight advantage. Always randomize order and track position effects.
- **Evaluating on easy examples only**: If your evaluation set doesn't include challenging cases, you'll miss failures that matter in production. Include adversarial and edge-case prompts.

## Connections

- **[LLM Evaluation Frameworks](llm-evaluation-frameworks.md)**: Human evaluation is one component of a holistic evaluation strategy that also includes automated benchmarks and LLM-as-judge.
- **[Benchmarks](benchmarks.md)**: Human evaluation validates benchmark scores — if a model ranks high on MMLU but low on human preference, the benchmark isn't capturing what matters.
- **[Content Filtering](../guardrails-safety/content-filtering.md)**: Human evaluation is essential for calibrating content filters — determining appropriate thresholds requires human judgment on borderline cases.
- **[Alignment Techniques](../guardrails-safety/alignment-techniques.md)**: RLHF depends entirely on human evaluation quality — the reward model is only as good as the preference annotations it's trained on.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is pairwise comparison generally preferred over Likert scale rating for evaluating LLM outputs?", "options": ["Pairwise comparison is faster because it requires fewer annotators", "Relative judgment between two responses is more natural and reliable for humans than assigning absolute scores on a calibrated scale", "Likert scales can only be used for binary accept/reject decisions", "Pairwise comparison eliminates the need for inter-annotator agreement measurement"], "correct": 1, "explanation": "Humans are better at relative judgments (A is better than B) than absolute judgments (A is a 4 out of 5). Pairwise comparison avoids the problem of different annotators interpreting scale points differently, produces more consistent rankings, and is the basis for systems like Chatbot Arena&#39;s Elo ratings."}, {"question": "In the Chatbot Arena evaluation system, what mechanism reduces brand bias in human evaluations?", "options": ["Only expert reviewers are allowed to participate", "Models are anonymized so users don&#39;t know which model produced which response", "Users are required to evaluate at least 100 pairs before their votes count", "The system only counts votes from users with verified credentials"], "correct": 1, "explanation": "Chatbot Arena presents two anonymous model responses side by side — the user doesn&#39;t know which model generated which response. This anonymization prevents brand loyalty, reputation effects, and preconceived notions from influencing the evaluation. Users judge purely on response quality, making the results more objective."}, {"question": "What does a Cohen&#39;s kappa value of 0.35 indicate about inter-annotator agreement?", "options": ["Almost perfect agreement — the rubric is excellent", "Substantial agreement — minor rubric refinements needed", "Fair agreement — the rubric likely needs clarification or the task may be too subjective", "Poor agreement — the annotation task should be abandoned"], "correct": 2, "explanation": "A Cohen&#39;s kappa of 0.35 falls in the fair agreement range (0.21-0.40). This suggests the annotation task has ambiguity — annotators may interpret the rubric differently, or the quality dimension being measured is inherently subjective. The solution is to clarify the rubric, provide calibration examples, or decompose the task into more objective subtasks."}, {"question": "What is position bias in pairwise human evaluation and how is it mitigated?", "options": ["Annotators prefer responses from larger models — mitigate by hiding model identity", "Annotators tend to favor the first response presented — mitigate by randomizing response order and tracking position effects", "Annotators spend less time on later evaluations — mitigate by limiting the number of tasks per session", "Annotators copy each other&#39;s answers — mitigate by isolating annotators"], "correct": 1, "explanation": "Position bias is the tendency for annotators to prefer the first response in a pair, perhaps due to anchoring or fatigue effects. The standard mitigation is to randomly assign response positions (A/B) across tasks and analyze whether there&#39;s a statistically significant position effect. Some systems show each pair twice with positions swapped."}, {"question": "Why is human evaluation described as a proxy rather than absolute ground truth?", "options": ["Human evaluation is too expensive to run on enough samples to be statistically significant", "Annotators have their own biases, limited expertise, and inconsistencies — it is the best available measure but still imperfect", "Automated metrics have been proven to be more accurate than human judgment", "Human evaluation can only measure subjective qualities, not factual accuracy"], "correct": 1, "explanation": "Human evaluation is the gold standard for measuring quality dimensions that automated metrics miss, but it is still a proxy. Annotators bring personal biases (verbosity preference, cultural assumptions), have variable expertise, and may disagree with each other. The goal is not to eliminate subjectivity but to measure and manage it through inter-annotator agreement, calibration, and diverse annotator pools."}]'></div>
<div class="flashcard-deck" data-deck-id="human-evaluation" data-cards='[{"front": "Why is human evaluation still considered the gold standard for LLM assessment?", "back": "Human evaluation captures nuances that automated metrics miss, including coherence, helpfulness, harmlessness, creativity, and cultural appropriateness. It also grounds evaluation in human preferences."}, {"front": "What are the main challenges with human evaluation?", "back": "High cost, slow turnaround, inter-annotator disagreement, annotator bias, fatigue effects, and difficulty maintaining consistency across large-scale evaluations."}, {"front": "What is the Likert scale and what are its limitations in LLM evaluation?", "back": "Likert scales ask raters to score outputs on a 1-5 scale. Limitations include central tendency bias, anchoring effects, cultural differences in scale interpretation, and poor inter-annotator reliability."}, {"front": "How does pairwise comparison (A/B testing) improve human evaluation?", "back": "Pairwise comparison forces raters to choose the better of two outputs, which is easier and more reliable than absolute scoring. Results can be aggregated using Elo or Bradley-Terry models to produce ranked leaderboards."}, {"front": "What is calibration in human evaluation and why does it matter?", "back": "Calibration measures whether human raters agree with each other (inter-annotator agreement, measured by Cohen's Kappa or Fleiss Kappa). Low calibration means evaluation results are noisy and unreliable."}, {"front": "How can human evaluation be scaled effectively?", "back": "By using best-worst scaling (choosing best and worst among multiple options), employing trained expert raters rather than crowdsourcing, implementing structured rubrics, and using AI-assisted pre-filtering to reduce rater workload."}]'></div>


