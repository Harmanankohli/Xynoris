---
title: "Dynamic Evaluation"
tags:
  - genai
  - evaluation
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Dynamic Evaluation

## TL;DR

Static benchmarks saturate, get contaminated, and go stale within months of release. Dynamic evaluation addresses this by generating fresh test data on a schedule or on the fly — monthly-refreshed benchmarks (LiveBench), adversarial generation (AdEval), self-evolving question banks, LLM-as-Interviewer protocols, and repository-scale coding evaluations (SWE-bench → Pro → Terminal-Bench). The core insight: if the evaluation data changes faster than models can memorize it, scores reflect genuine capability rather than contamination. Dynamic evaluation also demands tighter methodological rigor — confidence intervals, held-out data, multi-benchmark triangulation, and meta-evaluation of the evaluators themselves.

## Intuition

Static benchmarks are like a final exam that never changes. Students memorize past exams, and eventually everyone scores 95%+ and you can't tell who actually knows the material. Dynamic evaluation is like giving a new exam every semester — same syllabus, different questions.

The deeper insight is that **evaluation is a cat-and-mouse game**. Contamination is the mouse finding the cheese. Dynamic evaluation moves the cheese. LiveBench refreshes monthly. SWE-bench Pro uses new GitHub issues every cycle. AdEval uses one LLM to generate evaluation questions that another LLM answers. The evaluation never stabilizes long enough to be memorized.

But dynamic evaluation introduces its own challenges: How do you know the new questions are valid? How do you compare scores across different versions? How do you prevent the question generator from being gamed? These are the open problems of dynamic evaluation.

## Why Static Benchmarks Die

### Saturation

When frontier models reach 95%+ accuracy on a benchmark, it loses discriminative power. GSM8K is essentially saturated for top models (96%+). MMLU is approaching saturation (88-90% for frontier models). A benchmark that can't distinguish between models is useless.

### Contamination

As covered in [Benchmark Contamination](benchmark-contamination.md), once a benchmark is public, it enters training data. The Llama 3 team found that benchmarks released more than 6 months before data collection had significantly higher contamination rates. This creates a perverse incentive: teams stop trusting older benchmarks and chase newer ones, which then get contaminated in turn.

### Staleness

Even without contamination and saturation, benchmarks measure capabilities that may not reflect current use cases. HumanEval tests Python-only, well-specified coding problems — but real-world coding involves navigating large codebases, reading documentation, and debugging. SWE-bench was a response to this staleness, but SWE-bench itself is now contaminated.

### The Lifecycle of a Benchmark

```text
Release → Adoption → Optimization → Contamination → Saturation → Abandonment
   │          │            │              │               │             │
  0 mo       3 mo         6 mo           9 mo           12 mo        18 mo
```

The useful lifetime of a static benchmark is approximately 6-12 months before contamination and saturation erode its validity.

## Dynamic Evaluation Approaches

### LiveBench (Monthly Refresh)

LiveBench, released in 2024, is the most prominent dynamic benchmark. It generates fresh questions each month using:

1. **Static data sources**: Recent news articles, Wikipedia recent changes, new ArXiv papers.
2. **Sourced questions**: Questions from new academic datasets, filtered and formatted consistently.
3. **Consistent format**: Same question types (MCQ, math, coding) with the same evaluation protocol, just different content each month.

This means that July 2026 LiveBench and June 2026 LiveBench test the same skills with different questions. A model can't memorize both.

**Key design choice**: LiveBench doesn't use LLM-generated questions — it sources from real-world data. This avoids the "evaluator contamination" problem where the evaluation generator and the model being evaluated come from similar distributions.

### AdEval (Adversarial Evaluation)

AdEval uses an adversarial framework where:

1. **Generator**: An LLM (or human) creates evaluation questions targeting specific capabilities.
2. **Solver**: The model being evaluated attempts to answer.
3. **Discriminator**: Another LLM judges whether the answer is correct.
4. **Feedback**: The generator sees the model's weaknesses and creates harder questions.

This creates an adversarial arms race: the generator tries to find questions the model can't answer, and the model improves to answer them. Evaluation becomes a game, not a one-time measurement.

**The generator reward function**:

$$R_{\text{gen}}(q) = \mathbb{1}[\text{model}(q) \neq \text{answer}(q)] - \lambda \cdot \text{similarity}(q, \mathcal{D}_{\text{seen}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    The generator reward R_gen(q) incentivizes writing questions that fool the model AND haven't
    been asked before. The first term 𝟙[model(q)≠answer(q)] is 1 if the model answers wrong —
    so the generator gets a bonus for creating hard questions. The second term -λ×similarity(q, D_seen)
    subtracts a penalty proportional to how similar the new question is to previously seen ones.
    The result: the generator is pushed toward novel, hard questions — exactly what's needed to
    keep a benchmark fresh and resistant to memorization.

Where $\lambda$ penalizes questions similar to previously seen ones, forcing the generator to explore new failure modes.

**Limitations**: AdEval is expensive (multiple LLM calls per question), and the generator may learn to produce unanswerable or overly obscure questions rather than measure meaningful capabilities.

### Self-Evolving Benchmarks

A benchmark that updates itself based on model performance:

1. **Initial seed**: 100-200 hand-written questions covering key capabilities.
2. **Question bank**: A pool of candidate questions (human-written + LLM-generated).
3. **Difficulty calibration**: Questions are ranked by difficulty distribution. New questions that all models answer correctly (too easy) or no models answer correctly (too hard) are pruned.
4. **Refresh cycle**: Every evaluation round, 20-30% of questions are replaced with new calibrated questions.

The goal is to maintain a stable difficulty distribution while continuously refreshing content.

### LLM-as-Interviewer

Instead of a fixed question set, an LLM interviews the model being evaluated:

1. The interviewer LLM receives a set of **capability requirements** ("test knowledge of biology, coding, and reasoning").
2. It generates questions dynamically, adapting based on previous answers.
3. Follow-up questions probe deeper on weak areas.
4. The evaluation produces a capability profile rather than a single score.

This is closer to how humans evaluate other humans — a skilled interviewer finds the limits of your knowledge by probing where you struggle.

**Advantage**: Harder to game because the interview adapts. **Disadvantage**: Hard to reproduce across evaluation runs (different interview → different questions → different scores).

### AdEval in Practice

Let's say you're evaluating a medical LLM. A static benchmark asks: "What is the treatment for atrial fibrillation?" A dynamic AdEval benchmark does:

1. **Generator**: "What is the first-line treatment for a 65-year-old patient with new-onset atrial fibrillation and no structural heart disease?"
2. **Model answers**: "Rate control with beta-blockers or calcium channel blockers."
3. **Discriminator**: Correct. Let's make it harder.
4. **Generator**: "Same patient, now with heart failure with reduced ejection fraction (HFrEF). What changes?"
5. **Model answers**: "Switch to amiodarone or digoxin; avoid calcium channel blockers."
6. **Discriminator**: Correct. Probe further.
7. **Generator**: "The patient develops renal impairment (CrCl 30 mL/min). How does this affect your anticoagulation choice?"

Each iteration probes a deeper dimension of the model's clinical knowledge.

## Repository-Scale Evaluation

### SWE-bench → Verified → Pro

SWE-bench was the first benchmark to evaluate LLMs on real-world software engineering — resolving actual GitHub issues. The contamination of SWE-bench (see [case study](benchmark-contamination.md)) led to the development of successive generations:

| Version | Description | Status |
|---------|-------------|--------|
| SWE-bench | 2,294 tasks from popular Python repos | Contaminated; scores no longer trusted |
| SWE-bench Verified | 500 curated tasks with manual verification | Partially trusted; some leakage found |
| SWE-bench Pro | Rotating set of recent GitHub issues | Active; refreshed quarterly |

SWE-bench Pro addresses contamination by using **fresh GitHub issues** collected after the training data cutoff date. If a model is trained on data up to December 2025, SWE-bench Pro uses issues from January-March 2026. This ensures the model hasn't seen the exact issues — though it may have seen similar coding patterns.

### Terminal-Bench

Terminal-Bench extends the idea to command-line tasks: given a terminal environment and a task description, can the model execute a sequence of shell commands to accomplish the goal?

Tasks include:
- "Find all files larger than 100MB and compress them"
- "Debug this failing CI pipeline"
- "Extract data from this log file and plot it"

Terminal-Bench is dynamic by design because the terminal environment can be reset and tasks can be parameterized.

## Evaluation Methodology Best Practices

Dynamic evaluation is harder to do rigourously than static evaluation. The moving parts create more opportunities for methodological errors.

### Separate Contamination Checks

Run contamination detection (n-gram overlap, membership inference) on every batch of evaluation data before using it. For dynamic benchmarks, this is a **per-round requirement**, not a one-time check.

### Confidence Intervals

Dynamic benchmarks produce noisier scores because the question set changes. Report confidence intervals on every score:

$$\text{CI}_{95\%} = \bar{x} \pm 1.96 \cdot \frac{s}{\sqrt{n}}$$

Where $s$ is the standard deviation across questions and $n$ is the number of questions.

For small $n$ (some dynamic benchmarks have 50-100 questions per round), use the $t$-distribution instead:

$$\text{CI}_{95\%} = \bar{x} \pm t_{n-1, 0.975} \cdot \frac{s}{\sqrt{n}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Both formulas say: "the true score is probably within ± a margin of our observed mean." The
    margin is the standard error (s/√n) scaled by a critical value. For large n, 1.96 is the
    z-score for 95% of a normal distribution — about 2. Dividing s by √n shrinks the margin as
    you collect more questions: four times as many questions halves the margin. For small n
    (50–100 questions is common in dynamic benchmarks), the normal approximation is too optimistic,
    so you use the t-distribution with n-1 degrees of freedom instead — t_{n-1, 0.975} is slightly
    larger than 1.96, giving a wider, more honest interval.

### Held-Out Data

Even in dynamic evaluation, maintain a permanent held-out set:
- **Dynamic set** (80%): Questions that change each round.
- **Static anchor** (20%): Questions that never change, used to calibrate scores across rounds.

The static anchor allows you to detect if the dynamic set is getting easier or harder over time. If the anchor score stays constant but the dynamic score jumps, the dynamic set has shifted.

### Multi-Benchmark Triangulation

Don't rely on a single dynamic benchmark. Use a suite:

```text
Model Score = w₁ · LiveBench + w₂ · AdEval + w₃ · SWE-bench Pro + w₄ · Internal Custom
```

Where weights $w_i$ reflect the importance of each capability.

### Private Held-Out Sets

Maintain a set of questions that has never been released publicly — written internally, locked in a vault, and used only for final model evaluation. These are the closest thing to a ground-truth "uncontaminated" evaluation. The cost: they require significant human effort to create and validate.

## The Meta-Question: Evaluating Evaluations

Dynamic evaluation introduces a meta-problem: **how do you know your dynamic evaluation is working?**

### Human Agreement Rates

The gold standard for any evaluation is correlation with human judgment. For a dynamic benchmark, you need to regularly validate that new questions measure the same construct as the original ones. This means:

1. Have humans answer a random subset of new questions each round.
2. Compute human-model agreement rates.
3. If agreement drops significantly, the question generator is drifting.

### LLM-as-Judge Reliability

If you're using an LLM to evaluate answers (common in dynamic evaluation), you need to monitor the judge's reliability:

- **Self-consistency**: Does the judge give the same answer to the same question on different occasions?
- **Position bias**: Does the judge prefer answers in certain positions?
- **Verbosity bias**: Does the judge favor longer, more detailed answers regardless of correctness?

These biases can be measured by swapping answer positions and adding control questions.

### Metric Stability

Track the variance of scores across rounds:

$$\text{stability} = 1 - \frac{\sigma_{\text{round}}}{\mu_{\text{round}}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Stability = 1 - (round-to-round standard deviation / round-to-round mean). σ_round measures
    how much the score bounces between evaluation rounds; μ_round is the average score. Their
    ratio is the coefficient of variation — a noisy benchmark with σ/μ = 0.3 gives stability 0.7,
    while a rock-steady one with σ/μ = 0.02 gives stability 0.98. When stability is close to 1,
    score differences between models are real. When it's close to 0, noise swamps the signal.

A stability close to 1 means the benchmark is measuring a stable capability. A stability close to 0 means noise dominates.

## Key Equations

**Dynamic evaluation score with calibration**:

$$s_t = \frac{1}{N_t} \sum_{i=1}^{N_t} \mathbb{1}[\text{model}(q_{t,i}) = a_{t,i}]$$


Where $t$ indexes the evaluation round and $N_t$ is the number of questions in round $t$.

**Cross-round comparability** (adjusting for difficulty shift):

$$s_t^{\text{adj}} = s_t \cdot \frac{s_{\text{anchor}, 0}}{s_{\text{anchor}, t}}$$


Where $s_{\text{anchor}, 0}$ is the score on the static anchor in the first round and $s_{\text{anchor}, t}$ is the score on the static anchor in round $t$. If the anchor score drops, the dynamic set is harder, and the adjustment boosts the score proportionally.

**Adversarial generator optimization**:

$$q_{t+1} = \arg\max_{q \in \mathcal{Q}} \left[ P(\text{model}(q) \neq a(q)) - \alpha \cdot \text{sim}(q, q_{\text{prev}}) \right]$$


The generator selects questions that maximize the probability of the model being wrong while being dissimilar to previous questions.

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to keep inventing questions that genuinely trip the model up without repeating itself. Picture a game-show host picking from a question bank Q each round. Two forces pull in opposite directions: you want a question the model is likely to get wrong — that's P(model(q) ≠ a(q)) — but you also don't want to ask the same kind every time. The formula balances them by maximizing the stumping chance minus a penalty α · sim(q, q_prev) for resembling the previous question. The knob α sets how much you prize novelty: high α chases brand-new categories, low α keeps hammering the same weak spot.

## Code: Dynamic Evaluation Pipeline

```python
import random
import hashlib
from dataclasses import dataclass, field
from typing import Callable
import numpy as np


# --- Data structures ---

@dataclass
class EvalQuestion:
    id: str
    text: str
    answer: str
    difficulty: float = 0.5  # 0.0 = easy, 1.0 = hard
    source_round: int = 0
    template_id: str | None = None


@dataclass
class EvalRound:
    round_id: int
    questions: list[EvalQuestion]
    anchor_questions: list[EvalQuestion] = field(default_factory=list)

    @property
    def dynamic_questions(self) -> list[EvalQuestion]:
        return [q for q in self.questions if q not in self.anchor_questions]


@dataclass
class EvalResult:
    question_id: str
    model_answer: str
    correct: bool
    confidence: float


# --- Parameterized Templates ---

TEMPLATES: dict[str, str] = {
    "math_word_problem": (
        "If {person} has {count_a} {item_a} and gives away {count_b} to "
        "{recipient}, how many {item_a} does {person} have left?"
    ),
    "code_debug": (
        "The following Python function has a bug. "
        "It should {expected_behavior} but instead {buggy_behavior}. "
        "Identify the bug:\n\n```python\n{code}\n```"
    ),
    "reasoning_puzzle": (
        "{name_a} is {relation_a} to {name_b}. "
        "{name_c} is {relation_b} to {name_a}. "
        "What is {name_c}'s relationship to {name_b}?"
    ),
    "knowledge_factual": (
        "What is the {property} of {entity} as of {year}?"
    ),
}


class ParameterizedQuestionGenerator:
    """Generate evaluation questions from parameterized templates."""

    def __init__(self, templates: dict[str, str] | None = None):
        self.templates = templates or TEMPLATES
        self._used_questions: set[str] = set()

    def _make_question_id(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()[:12]

    def generate(
        self,
        template_key: str,
        params: dict,
        answer: str,
        difficulty: float = 0.5,
        round_id: int = 0,
    ) -> EvalQuestion:
        """Generate a single evaluation question from a template."""
        template = self.templates.get(template_key)
        if not template:
            raise ValueError(f"Unknown template: {template_key}")

        text = template.format(**params)
        qid = self._make_question_id(text)
        self._used_questions.add(qid)

        return EvalQuestion(
            id=qid,
            text=text,
            answer=answer,
            difficulty=difficulty,
            source_round=round_id,
            template_id=template_key,
        )

    def generate_round(
        self,
        round_id: int,
        num_questions: int = 20,
        seed: int | None = None,
    ) -> list[EvalQuestion]:
        """Generate a full round of diverse questions."""
        if seed is not None:
            random.seed(seed)

        # Parameter pools for template filling
        param_pools = {
            "math_word_problem": {
                "person": ["Alice", "Bob", "Carol", "Dave", "Eve"],
                "item_a": ["apples", "oranges", "books", "stamps", "coins"],
                "count_a": list(range(5, 101)),
                "count_b": list(range(1, 25)),
                "recipient": ["a friend", "their sibling", "a charity", "a neighbor"],
            },
            "reasoning_puzzle": {
                "name_a": ["Alice", "Bob", "Carol"],
                "name_b": ["Dave", "Eve", "Frank"],
                "name_c": ["Grace", "Hank", "Ivy"],
                "relation_a": ["the parent of", "the sibling of", "the spouse of"],
                "relation_b": ["the child of", "the cousin of", "the grandparent of"],
            },
            "knowledge_factual": {
                "property": [
                    "capital city", "population", "largest industry",
                    "official language", "head of government",
                ],
                "entity": [
                    "France", "Japan", "Brazil", "Australia", "Egypt",
                ],
                "year": ["2024", "2025", "2026"],
            },
        }

        questions = []
        for _ in range(num_questions):
            # Pick a random template
            template_key = random.choice(list(self.templates.keys()))

            if template_key in param_pools:
                pool = param_pools[template_key]
                params = {
                    k: random.choice(v) if isinstance(v, list) else random.randint(v[0], v[1])
                    for k, v in pool.items()
                }
            else:
                params = {}

            # For templates without param pools or answer logic,
            # use a placeholder answer
            answer = f"Answer for {template_key}"

            difficulty = round(random.uniform(0.1, 0.9), 2)
            questions.append(
                self.generate(template_key, params, answer, difficulty, round_id)
            )

        return questions


# --- Dynamic Evaluator ---

@dataclass
class DynamicEvaluator:
    model_fn: Callable[[str], str]
    anchor_questions: list[EvalQuestion] = field(default_factory=list)
    round_history: list[EvalRound] = field(default_factory=list)
    result_history: list[list[EvalResult]] = field(default_factory=list)

    def add_anchor(self, question: EvalQuestion) -> None:
        self.anchor_questions.append(question)

    def evaluate_round(
        self, questions: list[EvalQuestion]
    ) -> tuple[EvalRound, list[EvalResult]]:
        """Evaluate a round of questions."""
        round_id = len(self.round_history)
        round_data = EvalRound(
            round_id=round_id,
            questions=questions + self.anchor_questions,
            anchor_questions=self.anchor_questions,
        )

        results: list[EvalResult] = []
        for q in round_data.questions:
            model_answer = self.model_fn(q.text)
            correct = model_answer.strip().lower() == q.answer.strip().lower()
            results.append(EvalResult(
                question_id=q.id,
                model_answer=model_answer,
                correct=correct,
                confidence=1.0 if correct else 0.0,
            ))

        self.round_history.append(round_data)
        self.result_history.append(results)
        return round_data, results

    def compute_round_score(
        self, round_results: list[EvalResult]
    ) -> float:
        """Compute score for a round."""
        correct = sum(1 for r in round_results if r.correct)
        return correct / len(round_results) if round_results else 0.0

    def compute_adjusted_score(
        self, round_id: int, baseline_anchor_score: float
    ) -> dict:
        """Compute cross-round comparable score using anchor calibration."""
        if round_id >= len(self.round_history):
            raise ValueError(f"Round {round_id} not found")

        round_data = self.round_history[round_id]
        results = self.result_history[round_id]

        # Dynamic questions
        dyn_results = [
            r for r in results
            if r.question_id not in {a.id for a in self.anchor_questions}
        ]
        dyn_score = self.compute_round_score(dyn_results)

        # Anchor questions
        anc_results = [
            r for r in results
            if r.question_id in {a.id for a in self.anchor_questions}
        ]
        anc_score = self.compute_round_score(anc_results)

        # Adjust for difficulty shift
        if anc_score > 0:
            adjustment = baseline_anchor_score / anc_score
            adjusted_score = dyn_score * adjustment
        else:
            adjusted_score = dyn_score

        return {
            "round_id": round_id,
            "raw_dynamic_score": round(dyn_score, 3),
            "anchor_score": round(anc_score, 3),
            "adjustment_factor": round(adjustment, 3) if anc_score > 0 else 1.0,
            "adjusted_score": round(adjusted_score, 3),
        }

    def compute_confidence_interval(
        self, round_results: list[EvalResult], confidence: float = 0.95
    ) -> dict:
        """Compute confidence interval for a round score."""
        from scipy import stats  # type: ignore

        scores = [1.0 if r.correct else 0.0 for r in round_results]
        n = len(scores)
        mean = np.mean(scores)
        se = np.std(scores, ddof=1) / np.sqrt(n)

        # Use t-distribution for small n
        t_val = stats.t.ppf((1 + confidence) / 2, df=n - 1)
        margin = t_val * se

        return {
            "mean": round(float(mean), 3),
            "ci_lower": round(float(mean - margin), 3),
            "ci_upper": round(float(mean + margin), 3),
            "n": n,
            "confidence_level": confidence,
        }


# --- Example usage ---
if __name__ == "__main__":
    import json

    # Dummy model for demonstration
    def dummy_model(prompt: str) -> str:
        # In reality, this would call an API
        return "Answer for math_word_problem"

    # Set up generator
    generator = ParameterizedQuestionGenerator()

    # Create anchor questions (static set, never changes)
    anchors = [
        generator.generate(
            "knowledge_factual",
            {"property": "capital city", "entity": "France", "year": "2024"},
            "Paris",
            difficulty=0.3,
        ),
        generator.generate(
            "math_word_problem",
            {"person": "Alice", "count_a": 10, "item_a": "apples",
             "count_b": 3, "recipient": "Bob"},
            "7",
            difficulty=0.2,
        ),
    ]

    # Initialize evaluator
    evaluator = DynamicEvaluator(model_fn=dummy_model)
    for a in anchors:
        evaluator.add_anchor(a)

    # Run multiple rounds
    baseline_anchor = None
    for round_id in range(3):
        questions = generator.generate_round(
            round_id=round_id, num_questions=10, seed=42 + round_id
        )
        round_data, results = evaluator.evaluate_round(questions)

        raw_score = evaluator.compute_round_score(results)
        print(f"Round {round_id}: raw score = {raw_score:.2%}")

        # First round score on anchors becomes baseline
        if round_id == 0:
            anchor_results = [
                r for r in results
                if r.question_id in {a.id for a in anchors}
            ]
            baseline_anchor = evaluator.compute_round_score(anchor_results)
            print(f"  Baseline anchor score: {baseline_anchor:.2%}")
        else:
            adj = evaluator.compute_adjusted_score(round_id, baseline_anchor)
            print(f"  Adjusted score: {adj['adjusted_score']:.2%}")
            print(f"  Anchor score: {adj['anchor_score']:.2%}")
            print(f"  Adjustment factor: {adj['adjustment_factor']:.3f}")

        ci = evaluator.compute_confidence_interval(results)
        print(f"  95% CI: [{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]")
        print()

    # Generate report
    final_report = {
        "total_rounds": len(evaluator.round_history),
        "total_questions": sum(
            len(r.questions) for r in evaluator.round_history
        ),
        "anchor_questions": len(anchors),
        "final_raw_score": evaluator.compute_round_score(
            evaluator.result_history[-1]
        ),
    }
    print("Final report:")
    print(json.dumps(final_report, indent=2))
```

## Interview Angle

- **"How would you design an evaluation system that can't be contaminated?"** — You can't make it impossible to contaminate, but you can make it impractical. A three-pronged approach: (1) dynamic evaluation with monthly question refresh (LiveBench-style), (2) a private held-out set written internally and never released, and (3) adversarial evaluation where a generator probes the model's weaknesses. Each prong has different contamination resistance, and together they give overlapping coverage.

- **"What are the failure modes of LLM-as-Judge in dynamic evaluation?"** — Position bias (prefers first or last answer), verbosity bias (prefers longer answers), self-enhancement bias (prefers answers that match its own style), and circularity (GPT-4 rates GPT-4 answers higher because they match its own reasoning patterns). Mitigation: swap answer positions, use multiple judges, and calibrate against human ratings.

- **"How do you compare model performance across different rounds of a dynamic benchmark?"** — Use a static anchor set: 20% of questions that never change. The anchor score calibrates for difficulty shifts in the dynamic set. If the anchor score stays constant but the dynamic score changes, you know the model's capability changed, not the difficulty.

- **"Your dynamic benchmark shows Model A beating Model B by 5 points. How confident are you?"** — Depends on the confidence interval. With 50 dynamic questions, the CI is roughly ±7 points, so a 5-point gap is not significant. With 500 questions, the CI narrows to ±2 points. Dynamic benchmarks with question counts under 100 need larger gaps or more conservative significance thresholds.

- **"What's the business case for dynamic evaluation versus static benchmarks?"** — Static benchmarks are cheaper and simpler but lose validity over time. Dynamic evaluation costs 2-5x more per evaluation round but maintains validity indefinitely. For a company shipping model updates quarterly, the cost of switching to dynamic evaluation is justified by avoiding contaminated score inflation that misleads product decisions.

- **"How would you evaluate an agent that performs multi-step tasks in a dynamic environment?"** — Parameterized environments (reset the state, change the parameters), procedural task generation (generate new tasks from a grammar of operations), and trajectory-level evaluation (evaluate the full sequence, not individual steps). Terminal-Bench is a good template.

- **"Can you have a truly dynamic evaluation without a human in the loop?"** — Not completely. You need humans to validate that dynamically generated questions are answerable, unambiguous, and measure what they claim to. AdEval and LLM-as-Interviewer reduce the human burden but still require periodic human calibration runs.

- **"How do you handle regression testing in a dynamic evaluation system?"** — Maintain a private regression suite of 50-100 high-quality questions covering known failure modes. This suite never changes. Before every model release, you run both the dynamic benchmark (for capability breadth) and the regression suite (for safety net). A model can't pass the regression suite by memorization because the suite is never public.

## Common Mistakes

- **Using dynamic evaluation without a static anchor.** Without anchor questions, you can't tell whether a score change reflects a model improvement or a difficulty shift in the dynamic set. Every dynamic benchmark needs a permanent calibration set.

- **Assuming LLM-generated questions are automatically valid.** LLMs generate questions that are sometimes unanswerable, ambiguous, or trivially easy. Every generated question needs validation — either automated (answerability checks, round-trip consistency) or human (spot-checking a random subset).

- **Over-aggregating scores across rounds.** A model that improves by 3 points per round for 10 rounds has genuinely improved. A model that fluctuates ±5 points round-to-round is measuring noise, not capability. Report per-round scores before averaging.

- **Ignoring the cost of dynamic evaluation.** Dynamic evaluation costs 2-5x more per round than static evaluation (question generation + validation + multi-aspect scoring). Teams often underestimate this and either skip rounds (defeating the purpose) or skip validation (introducing noise).

- **Using the same dynamic benchmark for training and evaluation.** If you generate evaluation questions with GPT-4 and then fine-tune on GPT-4 outputs (including its evaluation questions), you're training on your test data. Keep the evaluation generator isolated from the training pipeline.

## Connections

- **[Benchmark Contamination](benchmark-contamination.md)**: Dynamic evaluation is the most direct response to contamination. The contamination crisis in static benchmarks (MMLU ~29% contaminated, SWE-bench leakage) is what drove the development of LiveBench, AdEval, and SWE-bench Pro.

- **[Benchmarks](benchmarks.md)**: Every static benchmark covered there (MMLU, HumanEval, GPQA, GSM8K) is either saturated or contaminated. Dynamic evaluation provides the migration path — LiveBench for general knowledge, SWE-bench Pro for coding, AdEval for reasoning.

- **[LLM Evaluation Frameworks](llm-evaluation-frameworks.md)**: Dynamic evaluation slots into the framework as the "contamination-resistant" dimension. A robust evaluation framework uses static benchmarks for calibration and dynamic benchmarks for final decisions.

- **[Human Evaluation](human-evaluation.md)**: Human evaluation validates dynamic benchmarks (do humans agree with the dynamic scores?) and provides ground truth when LLM-as-Judge reliability is in question. Dynamic evaluation reduces human cost but can't eliminate it.

- **[Agent Evaluation](agent-evaluation.md)**: The principles of dynamic evaluation extend naturally to agents — parameterized environments, procedural task generation, and trajectory-level scoring. Terminal-Bench bridges both topics.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary purpose of a static anchor set in dynamic evaluation?", "options": ["To increase the total number of questions in each round", "To provide a stable calibration baseline so score changes across rounds can be separated from difficulty shifts", "To prevent the LLM from memorizing evaluation questions", "To reduce the cost of generating new questions each round"], "correct": 1, "explanation": "A static anchor set (typically 20% of questions that never change) stays constant across rounds. If the anchor score stays constant but the dynamic score changes, you know the models capability changed. If the anchor score also changes, the dynamic sets difficulty shifted, and you can adjust accordingly."}, {"question": "How does LiveBench generate fresh evaluation questions each month?", "options": ["It uses GPT-4 to generate entirely new questions from scratch", "It sources questions from recent real-world data like news articles, Wikipedia changes, and new academic datasets", "It paraphrases existing benchmark questions using a different LLM", "It relies on community submissions of new questions"], "correct": 1, "explanation": "LiveBench generates questions from static real-world data sources (recent news, Wikipedia recent changes, new ArXiv papers). This avoids the evaluator contamination problem where LLM-generated questions might share training distribution with models being evaluated."}, {"question": "What is the key design difference between SWE-bench, SWE-bench Verified, and SWE-bench Pro?", "options": ["Each version uses a different programming language", "SWE-bench was static and became contaminated; Verified added manual curation; Pro uses fresh GitHub issues collected after training data cutoff dates", "SWE-bench tests Python, Verified tests JavaScript, Pro tests Go", "Each version increases the number of tasks by 2x"], "correct": 1, "explanation": "The progression reflects an arms race against contamination. SWE-bench (static, contaminated) led to SWE-bench Verified (curated subset, partially leaked) which led to SWE-bench Pro (rotating fresh GitHub issues after training cutoff). Each generation adds a layer of contamination resistance."}, {"question": "In AdEval, what does the generator reward function penalize?", "options": ["Questions that the model answers correctly", "Questions that are too similar to previously seen questions", "Questions that take too long to evaluate", "Both A and B"], "correct": 3, "explanation": "The AdEval generator is rewarded for finding questions the model gets wrong (A) and penalized for generating questions too similar to previous ones (B). This forces the generator to explore new failure modes rather than exploiting the same pattern repeatedly."}, {"question": "If a dynamic benchmark has 60 questions and Model A scores 72% while Model B scores 63%, is the 9-point gap statistically significant?", "options": ["Yes, 9 points is a large gap", "No, with 60 questions the 95% confidence interval is roughly ±12 percentage points, so the gap is not significant", "It depends on whether the questions are multiple-choice or open-ended", "Only if the anchor questions agree"], "correct": 1, "explanation": "For a benchmark with 60 questions, the standard error is roughly sqrt(p(1-p)/n) which at p=0.68 gives SE ≈ 0.06, and the 95% CI is roughly ±12 percentage points. A 9-point gap falls within this range, so we cannot confidently conclude Model A is better than Model B based on this single round."}]'></div>
<div class="flashcard-deck" data-deck-id="dynamic-evaluation" data-cards='[{"front": "What is dynamic evaluation in the context of LLMs?", "back": "Dynamic evaluation generates new test questions on-the-fly using templates, grammars, or LLMs themselves, creating an effectively infinite test set that resists contamination and memorization."}, {"front": "How does LLM-generated evaluation data risk circular evaluation?", "back": "If an LLM generates evaluation questions and the same or similar LLM is evaluated on them, the scores may reflect the model's ability to parrot its own outputs rather than genuine capability. Careful prompt design and multiple LLM judges help mitigate this."}, {"front": "What is the advantage of procedural evaluation generation?", "back": "Procedural generation creates questions algorithmically (e.g., generating math problems with known answers), guaranteeing that every evaluation instance is novel while the ground-truth answer remains verifiable."}, {"front": "How does dynamic evaluation improve over static benchmarks?", "back": "Dynamic evaluation prevents contamination, allows continuous testing, adapts to model capabilities (harder questions for stronger models), and provides more fine-grained ability estimation."}, {"front": "What challenges arise in scoring dynamically generated evaluations?", "back": "Ensuring ground-truth correctness, maintaining difficulty calibration across generated instances, avoiding spurious patterns in generation templates, and ensuring coverage of all skill dimensions."}, {"front": "How can self-consistency be used as a dynamic evaluation metric?", "back": "The model generates multiple responses to the same question. High consistency across generations suggests reliable knowledge, while low consistency indicates uncertainty or hallucination. This provides a calibration signal alongside accuracy."}]'></div>


## Sources

- White et al. (2024). "LiveBench: A Dynamic Benchmark for LLMs." — The monthly-refresh benchmark paper, introducing the methodology for sourcing questions from real-world data.
- Perez et al. (2022). "Discovering Language Model Behaviors with Model-Written Evaluations." — Early work on LLM-generated evaluation questions, foundational for AdEval.
- McAleese et al. (2024). "SWE-bench Pro: Dynamic Software Engineering Benchmarks." — The progression from SWE-bench to Pro with fresh-issue methodology.
- Zheng et al. (2024). "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." — Meta-evaluation of LLM judges, including position bias, verbosity bias, and reliability analysis.
- Bowman & Dahl (2021). "What Will It Take to Fix Benchmarking in Natural Language Understanding?" — Classic critique of static benchmarking that inspired the dynamic evaluation movement.
- Srivastava et al. (2023). "Beyond the Imitation Game: Quantifying and Extrapolating the Capabilities of Language Models." — BIG-bench and canary strings, early contamination resistance methods.
- Kiela et al. (2021). "Dynabench: Rethinking Benchmarking in NLP." — Early dynamic benchmarking framework, precursor to LiveBench and AdEval.

