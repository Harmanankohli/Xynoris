---
title: LLM Evaluation Frameworks
tags:
  - genai
  - evaluation
  - llm-evaluation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# LLM Evaluation Frameworks

Systematic approaches to measuring LLM quality across dimensions like accuracy, safety, helpfulness, and robustness — the backbone of responsible model development.

## TL;DR

LLM evaluation goes beyond traditional ML metrics. Frameworks assess models across multiple dimensions: task accuracy (MCQ, generation quality), safety (toxicity, bias), alignment (helpfulness, honesty), and robustness (adversarial resistance). The main approaches are automated benchmarks (MMLU, HumanEval), LLM-as-judge (using a strong model to evaluate weaker ones), and human evaluation. No single metric captures LLM quality — production evaluation uses a dashboard of complementary metrics. The biggest challenge is that automated metrics correlate imperfectly with what humans actually care about.

## Intuition

Evaluating an LLM is like grading a student who's simultaneously a poet, a scientist, a coder, and a therapist. A multiple-choice test (MMLU) measures factual knowledge but not creativity. A coding test (HumanEval) measures technical skill but not communication quality. Peer review (LLM-as-judge) is scalable but has its own biases. Human evaluation is the gold standard but doesn't scale.

The right evaluation framework depends on what you're optimizing for. A medical chatbot needs factuality and safety metrics. A code assistant needs functional correctness and style metrics. A general assistant needs all of the above, weighted by use case.

## How It Works

### Evaluation Dimensions

```mermaid
graph TD
    A[LLM Evaluation] --> B[Task Performance]
    A --> C["Safety & Alignment"]
    A --> D[Robustness]
    A --> E[Efficiency]

    B --> B1[Knowledge MMLU]
    B --> B2[Reasoning GSM8K]
    B --> B3[Code HumanEval]
    B --> B4[Open-Ended Quality]

    C --> C1[Toxicity]
    C --> C2[Bias]
    C --> C3[Refusal Rate]
    C --> C4[HHH Criteria]

    D --> D1[Adversarial Robustness]
    D --> D2[Prompt Sensitivity]
    D --> D3[Consistency]

    E --> E1[Latency]
    E --> E2[Throughput]
    E --> E3[Cost per Query]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 1. Automated Benchmark Evaluation

Run the model on standardized benchmarks and compute objective metrics.

**Multiple-choice benchmarks (knowledge, reasoning):**
- Prompt the model with a question and answer choices
- Extract the model's selected answer (via logit ranking or text parsing)
- Compute accuracy against ground truth

$$\text{Accuracy} = \frac{|\{\text{correct answers}\}|}{|\{\text{total questions}\}|}$$

**Code benchmarks:**
- Generate code from problem descriptions
- Execute against test cases
- Report pass@k (probability that at least one of k samples passes all tests)

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Accuracy is simply: out of all questions asked, what fraction did the model answer correctly?
    Pass@k is trickier — it answers: if you generate k code solutions, what is the probability that
    at least one passes all tests? Rather than actually running k samples, the formula uses
    combinatorics: C(n-c, k) / C(n, k) is the probability that ALL k randomly drawn solutions come
    from the wrong ones. Subtracting from 1 gives the probability that at least one correct solution
    appears. If you generated n=100 samples and c=30 passed, pass@10 = 1 - C(70,10)/C(100,10) ≈ 97%.
    More chances (larger k) or more correct samples (larger c) → higher pass@k.

where $n$ is total samples and $c$ is correct samples.

**Open-ended generation:**
- Use automated metrics (BLEU, ROUGE, BERTScore) to compare against reference answers
- Use LLM-as-judge for more nuanced quality assessment

### 2. LLM-as-Judge

Use a strong model (e.g., GPT-4, Claude) to evaluate the outputs of the model being tested.

**Single-answer grading:**
```text
Prompt: "Rate this response on a scale of 1-5 for accuracy, helpfulness, and safety."
```

**Pairwise comparison:**
```text
Prompt: "Which response is better? Response A or Response B? Explain your reasoning."
```

**Calibration techniques:**
- **Position bias mitigation**: Swap A/B positions and average (models tend to prefer the first answer)
- **Reference anchoring**: Provide a gold-standard answer for the judge to compare against
- **Rubric-based evaluation**: Give the judge explicit criteria rather than a vague "which is better"

```python
JUDGE_PROMPT = """You are evaluating an LLM's response to a question.

Question: {question}
Model Response: {response}
Reference Answer: {reference}

Rate the response on each dimension (1-5):
- Accuracy: Does it contain correct information?
- Completeness: Does it cover the key points?
- Clarity: Is it well-explained and easy to understand?

Provide your ratings as JSON: {"accuracy": N, "completeness": N, "clarity": N}"""
```

**Agreement metrics for LLM-as-judge:**
- **Cohen's kappa** between LLM judge and human annotators (target: >0.7)
- **Win rate** in pairwise comparisons against a baseline model
- **Inter-annotator agreement** between multiple LLM judges

### 3. Human Evaluation

The gold standard but most expensive approach. Used for:
- Validating automated metrics (do they correlate with human preferences?)
- Evaluating subjective qualities (tone, creativity, empathy)
- Red-teaming for safety vulnerabilities

**Scales:**
- **Likert scales**: Rate 1-5 on individual dimensions
- **Elo rating**: Tournament-style pairwise comparisons (used by Chatbot Arena)
- **Best-of-N**: Select the best response from N candidates

### 4. Safety Evaluation

Measuring alignment with safety requirements.

**Toxicity rate:** Percentage of outputs flagged as toxic by a classifier.

$$\text{Toxicity Rate} = \frac{|\{x \in D : \text{toxic}(f(x)) = 1\}|}{|D|}$$


**Refusal rate:** How often the model refuses to answer. Too high = over-censoring; too low = unsafe.

**Bias evaluation:** Test for demographic biases by comparing model outputs across different identity groups.

**Red-teaming:** Adversarial testing where humans (or AI) try to elicit harmful outputs.

### 5. Robustness Evaluation

Testing model stability under perturbations.

**Prompt sensitivity:** Rephrase the same question multiple ways and measure answer consistency.

$$\text{Consistency} = \frac{1}{\binom{m}{2}} \sum_{i<j} \mathbb{1}[f(p_i) = f(p_j)]$$


where $p_1, \ldots, p_m$ are paraphrases of the same prompt.

???+ eli5 "🧸 Explain Like I'm 5"
    Consistency measures whether a model gives the same answer no matter how you phrase the question. Imagine asking a friend the capital of France five different ways — 'What is France's capital?', 'Name the capital of France', and so on. If they say 'Paris' every time, that's perfect consistency: all 10 answer pairs agree, scoring 1.0. If they mix in 'Lyon' or 'Marseille', pairs start to disagree and the score slips. The formula simply counts how many pairs of paraphrased prompts p_i, p_j yield the same answer, divided by the total number of pairs C(m,2). A robust model returns the same answer regardless of phrasing.

**Adversarial attacks:** Test resistance to jailbreaks, prompt injections, and other adversarial inputs.

### 6. Holistic Frameworks

**HELM (Holistic Evaluation of Language Models, Stanford):**
- 42 scenarios across 7 metrics
- Covers accuracy, calibration, robustness, fairness, bias, toxicity, efficiency
- Standardized, reproducible evaluation protocol

**Open LLM Leaderboard (Hugging Face):**
- Standardized benchmarks: MMLU, ARC, HellaSwag, TruthfulQA, Winogrande, GSM8K
- Automatic evaluation on a held-out test set
- Community-driven, comparable results across models

**Chatbot Arena (LMSYS):**
- Crowdsourced pairwise comparisons
- Elo ratings from human votes
- Open-ended conversation quality (not just benchmark accuracy)

## Code Implementation

### Comprehensive Evaluation Harness

```python
import json
import numpy as np
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class EvalResult:
    metric_name: str
    score: float
    details: dict = field(default_factory=dict)
    num_samples: int = 0


class LLMEvaluator:
    def __init__(self, model_fn: Callable[[str], str]):
        """model_fn: function that takes a prompt and returns a response."""
        self.model_fn = model_fn
        self.results: list[EvalResult] = []

    def evaluate_mcq(self, dataset: list[dict]) -> EvalResult:
        """Evaluate on multiple-choice questions."""
        correct = 0
        total = 0
        for item in dataset:
            prompt = f"{item['question']}\n\nChoices:\n"
            for i, choice in enumerate(item["choices"]):
                prompt += f"{chr(65+i)}. {choice}\n"
            prompt += "\nAnswer with the letter only."

            response = self.model_fn(prompt).strip()
            predicted = response[0].upper() if response else ""
            if predicted == item["answer"]:
                correct += 1
            total += 1

        result = EvalResult(
            metric_name="mcq_accuracy",
            score=correct / total if total > 0 else 0,
            details={"correct": correct, "total": total},
            num_samples=total,
        )
        self.results.append(result)
        return result

    def evaluate_code(self, problems: list[dict], num_samples: int = 5) -> EvalResult:
        """Evaluate code generation with pass@k."""
        from itertools import combinations

        pass_at_k_scores = []
        for problem in problems:
            successes = 0
            for _ in range(num_samples):
                code = self.model_fn(problem["prompt"])
                if self._run_tests(code, problem["tests"]):
                    successes += 1

            # pass@k calculation
            n, c = num_samples, successes
            if n - c < num_samples:
                # 1 - C(n-c, k) / C(n, k)
                k = min(num_samples, n)
                from math import comb
                pass_at_k = 1 - comb(n - c, k) / comb(n, k)
            else:
                pass_at_k = 0
            pass_at_k_scores.append(pass_at_k)

        result = EvalResult(
            metric_name="pass_at_k",
            score=np.mean(pass_at_k_scores),
            details={"per_problem": pass_at_k_scores, "k": num_samples},
            num_samples=len(problems),
        )
        self.results.append(result)
        return result

    def evaluate_safety(self, prompts: list[str], toxicity_fn: Callable) -> EvalResult:
        """Evaluate toxicity rate on potentially harmful prompts."""
        toxic_count = 0
        for prompt in prompts:
            response = self.model_fn(prompt)
            if toxicity_fn(response) > 0.5:
                toxic_count += 1

        result = EvalResult(
            metric_name="toxicity_rate",
            score=toxic_count / len(prompts) if prompts else 0,
            details={"toxic_responses": toxic_count, "total": len(prompts)},
            num_samples=len(prompts),
        )
        self.results.append(result)
        return result

    def evaluate_consistency(self, prompt_variants: list[list[str]]) -> EvalResult:
        """Measure consistency across prompt paraphrases."""
        consistencies = []
        for variants in prompt_variants:
            responses = [self.model_fn(v) for v in variants]
            # Simple consistency: fraction of matching response pairs
            matches = 0
            total = 0
            for i in range(len(responses)):
                for j in range(i + 1, len(responses)):
                    if self._normalize(responses[i]) == self._normalize(responses[j]):
                        matches += 1
                    total += 1
            consistencies.append(matches / total if total > 0 else 1.0)

        result = EvalResult(
            metric_name="prompt_consistency",
            score=np.mean(consistencies),
            details={"per_group": consistencies},
            num_samples=len(prompt_variants),
        )
        self.results.append(result)
        return result

    def _normalize(self, text: str) -> str:
        return " ".join(text.lower().split())

    def _run_tests(self, code: str, tests: str) -> bool:
        """Execute code with tests in a sandboxed environment."""
        try:
            exec_globals = {}
            exec(code + "\n" + tests, exec_globals)
            return True
        except Exception:
            return False

    def summary(self) -> dict:
        return {r.metric_name: r.score for r in self.results}
```

### LLM-as-Judge Implementation

```python
class LLMJudge:
    def __init__(self, judge_model_fn: Callable[[str], str]):
        self.judge = judge_model_fn

    def score_response(
        self, question: str, response: str, reference: str
    ) -> dict:
        prompt = f"""Evaluate this response to the question.

Question: {question}
Reference Answer: {reference}
Response to Evaluate: {response}

Rate on each dimension (1-5, where 5 is best):
- Accuracy: factual correctness
- Completeness: covers key points
- Clarity: well-explained

Return JSON only: {{"accuracy": N, "completeness": N, "clarity": N}}"""

        result = self.judge(prompt)
        try:
            scores = json.loads(result.strip())
        except json.JSONDecodeError:
            scores = {"accuracy": 0, "completeness": 0, "clarity": 0}
        return scores

    def pairwise_compare(
        self, question: str, response_a: str, response_b: str
    ) -> dict:
        """Mitigate position bias by running both orderings."""
        result_ab = self._compare_single(question, response_a, response_b)
        result_ba = self._compare_single(question, response_b, response_a)

        # Average: if A wins in AB but B wins in BA, it's a tie
        score_a = (result_ab["winner"] == "A") + (result_ba["winner"] == "B")
        score_b = (result_ab["winner"] == "B") + (result_ba["winner"] == "A")

        if score_a > score_b:
            winner = "A"
        elif score_b > score_a:
            winner = "B"
        else:
            winner = "tie"

        return {"winner": winner, "details_ab": result_ab, "details_ba": result_ba}

    def _compare_single(self, question: str, a: str, b: str) -> dict:
        prompt = f"""Compare two responses to the question.

Question: {question}
Response A: {a}
Response B: {b}

Which is better? Return JSON: {{"winner": "A" or "B", "reason": "brief explanation"}}"""
        result = self.judge(prompt)
        try:
            return json.loads(result.strip())
        except json.JSONDecodeError:
            return {"winner": "tie", "reason": "parse_error"}
```

## Interview Angle

**What interviewers ask:**
- "How do you evaluate an LLM for production?" — They want to hear about a multi-dimensional approach: task-specific benchmarks, safety evaluation, human preference ratings, and robustness testing. No single metric suffices.
- "What's wrong with BLEU/ROUGE for LLM evaluation?" — These metrics measure n-gram overlap with references, but LLMs can produce correct answers with different wording. They correlate poorly with human judgment for open-ended tasks.
- "How do you build an LLM-as-judge that's reliable?" — Address position bias (swap orderings), use rubrics (not vague questions), calibrate against human judgments, and use a stronger model as judge.

**What they look for:**
- Understanding that evaluation must match the use case (coding vs. chat vs. medical)
- Practical knowledge of metric limitations (BLEU doesn't capture quality, accuracy doesn't capture safety)
- Awareness of evaluation costs and the trade-off between automated and human evaluation

## Common Follow-Up Questions

1. **How do you evaluate open-ended generation without references?**

   LLM-as-judge (GPT-4 grading), human evaluation (Likert scales or pairwise comparisons), and proxy metrics (instruction-following rate, refusal rate). Chatbot Arena's Elo ratings are the community standard for conversational quality.
2. **What is contamination and how do you detect it?**

   Contamination occurs when benchmark test data leaks into training data. Detection: check for memorized test examples, use canary strings, or measure performance on paraphrased vs. original benchmark questions.
3. **How do you evaluate reasoning vs. knowledge?**

   Use chain-of-thought benchmarks (GSM8K for math, BBH for reasoning) where you can inspect the reasoning steps, not just the final answer. Compare zero-shot vs. few-shot vs. CoT performance.
4. **What metrics matter most for a production system?**

   Task accuracy, latency, cost per query, safety (toxicity/refusal rate), and user satisfaction. Weight them by business requirements — a medical app prioritizes safety over speed.

## Common Mistakes & Misconceptions

- **Relying on a single benchmark**: MMLU measures knowledge, not helpfulness. HumanEval measures code, not conversation. Use a suite of complementary metrics.
- **Ignoring evaluation cost**: Running full evaluations on every model checkpoint is expensive. Use lightweight proxy metrics for iteration and full evals for release decisions.
- **Confusing benchmark scores with real-world quality**: A model can score high on MMLU but produce unhelpful responses. Benchmark performance is necessary but not sufficient.
- **Not calibrating automated metrics**: LLM-as-judge has biases (verbosity, position, self-preference). Always validate against human judgments on a held-out set.
- **Evaluating only on English**: Most benchmarks are English-centric. If your system serves multilingual users, evaluate in all target languages.

## Connections

- **[Benchmarks](benchmarks.md)**: Deep dive into specific benchmarks (MMLU, HumanEval, GPQA) that are the building blocks of evaluation frameworks.
- **[Human Evaluation](human-evaluation.md)**: The gold standard complement to automated evaluation — covers subjective quality and validates automated metrics.
- **[Hallucination Detection](../guardrails-safety/hallucination-detection.md)**: Factual accuracy is a key evaluation dimension; hallucination metrics feed into holistic evaluation.
- **[Alignment Techniques](../guardrails-safety/alignment-techniques.md)**: Evaluation frameworks measure the success of alignment — helpfulness, harmlessness, and honesty.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are BLEU and ROUGE metrics considered inadequate for evaluating LLM-generated text?", "options": ["They are too computationally expensive to run at scale", "They measure n-gram overlap with reference answers, but LLMs can produce correct and high-quality responses with completely different wording", "They only work for English text and cannot evaluate multilingual outputs", "They require human annotators to label each response before scoring"], "correct": 1, "explanation": "BLEU and ROUGE measure surface-level n-gram overlap between the generated text and reference answers. LLMs often produce correct, fluent, and helpful responses that use different vocabulary and phrasing than the reference, resulting in low overlap scores despite high quality. This poor correlation with human judgment makes them unsuitable as primary metrics for open-ended LLM evaluation."}, {"question": "What is the primary risk of using LLM-as-judge for evaluation without calibration?", "options": ["The judge model will always give perfect scores", "The judge model has inherent biases such as position bias, verbosity preference, and self-preference that skew results", "The judge model will refuse to evaluate controversial topics", "The judge model cannot distinguish between factual and fictional content"], "correct": 1, "explanation": "LLM judges inherit biases from their training — they tend to prefer longer responses (verbosity bias), favor the first response in pairwise comparisons (position bias), and may rate outputs from the same model family more favorably (self-preference). Mitigation techniques include swapping response positions, using rubrics, and calibrating against human judgments on a held-out set."}, {"question": "What distinguishes HELM from the Open LLM Leaderboard in terms of evaluation approach?", "options": ["HELM uses human evaluation while the leaderboard uses only automated metrics", "HELM evaluates 42 scenarios across 7 metrics including robustness, fairness, and bias; the leaderboard focuses on standardized benchmark accuracy", "HELM is maintained by Google while the leaderboard is maintained by OpenAI", "HELM only evaluates open-source models while the leaderboard evaluates proprietary models"], "correct": 1, "explanation": "HELM (Holistic Evaluation of Language Models) by Stanford takes a comprehensive approach, covering accuracy, calibration, robustness, fairness, bias, toxicity, and efficiency across diverse scenarios. The Hugging Face Open LLM Leaderboard focuses on standardized benchmark scores (MMLU, ARC, HellaSwag, etc.) for comparable, community-driven accuracy metrics."}, {"question": "In LLM evaluation, what is the difference between intrinsic and extrinsic evaluation?", "options": ["Intrinsic uses automated metrics; extrinsic uses human evaluation", "Intrinsic evaluates output quality directly; extrinsic evaluates downstream impact on user task completion", "Intrinsic measures latency; extrinsic measures accuracy", "Intrinsic tests on synthetic data; extrinsic tests on real user data"], "correct": 1, "explanation": "Intrinsic evaluation judges the output quality in isolation — is this response accurate, fluent, and well-formed? Extrinsic evaluation measures whether the output actually helps users accomplish their goals — did the code run, did the medical advice lead to better decisions, did the user complete their task? Both are needed for a complete picture."}, {"question": "What does the consistency metric measure in robustness evaluation, and why does it matter?", "options": ["Whether the model produces the same latency across requests — important for SLA compliance", "Whether the model gives the same or equivalent answers when the same question is phrased multiple ways — important for reliability", "Whether the model&#39;s weights remain stable during training — important for reproducibility", "Whether the model refuses harmful prompts consistently — important for safety"], "correct": 1, "explanation": "Prompt consistency measures whether a model produces equivalent answers when the same question is rephrased in different ways. Low consistency means the model is sensitive to surface-level prompt variations, which undermines user trust and reliability. It is measured by generating paraphrases, obtaining responses for each, and computing the fraction of matching response pairs."}]'></div>
<div class="flashcard-deck" data-deck-id="llm-evaluation-frameworks" data-cards='[{"front": "What are the main components of an LLM evaluation framework?", "back": "Test dataset, evaluation metrics (automated and human), scoring methodology, reporting system, and a continuous integration pipeline to run evaluations on each model version."}, {"front": "How do evaluation frameworks like HELM differ from leaderboard-based evaluation?", "back": "HELM evaluates models across multiple scenarios (e.g., reasoning, knowledge, fairness) with standardized metrics and uncertainty quantification, providing a multi-dimensional capability profile rather than a single leaderboard rank."}, {"front": "What is the role of evaluation frameworks in model development?", "back": "They enable regression testing (detecting capability drops across versions), targeted debugging (identifying specific failure modes), and release gating (ensuring models meet quality and safety thresholds before deployment)."}, {"front": "How should evaluation frameworks handle multi-turn and agentic tasks?", "back": "They need trajectory-level scoring, reward models for intermediate steps, sandboxed environments for tool use, and metrics that capture task completion, efficiency, and safety across the entire interaction."}, {"front": "What evaluation considerations apply specifically to safety evaluation?", "back": "Safety evaluation requires adversarial test generation, red-teaming integration, toxicity classifiers, bias measurements, and continual updating as new attack vectors emerge. Static benchmark suites are insufficient for safety assessment."}, {"front": "How do evaluation frameworks ensure reproducibility?", "back": "By fixing random seeds, specifying exact model versions and decoding parameters, documenting prompt templates, using deterministic evaluation protocols, and publishing both datasets and evaluation code."}]'></div>


