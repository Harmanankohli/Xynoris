---
title: Evaluation-Driven Development
tags:
  - genai
  - ai-engineering
  - evaluation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Evaluation-Driven Development

## TL;DR

EDD is test-driven development for LLMs: define success criteria before you write a single prompt. Build eval datasets covering golden paths, edge cases, and adversarial inputs, then run automated evaluations on every change. LLM-as-Judge achieves 80–90% agreement with human raters at 500–5000× lower cost — but watch for position bias, verbosity bias, and self-preference bias. Start with 100 examples; that's enough to catch regressions.

???+ eli5 "🧸 Explain Like I'm 5"
    Building an LLM app without evals is like baking a cake and never tasting it. Evaluation-driven development means: before you write the first line, write down what "good" looks like (test cases). Then, every time you change the prompt or model, run those tests automatically. "Did the response improve?" gets answered by data, not guesswork. One AI model can even judge another model's output — that's "LLM as Judge."

---

## Intuition

TDD says: write the test first, then write the code. EDD says: define what "good" means first, then build the feature. In both cases, the test suite is the safety net that catches regressions. For LLMs, the "tests" are eval datasets with rubric-based scoring.

---

## How It Works

### The EDD Workflow

```mermaid
graph TD
    A[Define Success Criteria] --> B[Build Eval Datasets]
    B --> C[Implement Scoring]
    C --> D[Run Evals on Every Change]
    D --> E{Pass?}
    E -->|Yes| F[Deploy]
    E -->|No| G[Debug & Fix]
    G --> D

    B --> B1[Golden sets]
    B --> B2[Edge cases]
    B --> B3[Adversarial inputs]
    B --> B4[Regression tests]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Step 1: Define Success Criteria

Before writing any code, define:
- **Quality targets**: What percentage of outputs should be "good"?
- **Latency budgets**: P50, P95, P99 response times
- **Cost limits**: Maximum cost per query
- **Safety requirements**: What outputs are unacceptable?

### Step 2: Build Eval Datasets

```python
class EvalDataset:
    """Evaluation dataset with multiple categories."""

    def __init__(self):
        self.golden: list[dict] = []      # Known-good input/output pairs
        self.adversarial: list[dict] = []  # Attack vectors
        self.edge_cases: list[dict] = []   # Unusual inputs
        self.regression: list[dict] = []   # Past failures

    def add_golden(self, input: str, expected: str, rubric: str):
        self.golden.append({
            "input": input,
            "expected": expected,
            "rubric": rubric,
            "category": "golden",
        })

    def add_from_production(self, input: str, output: str,
                           was_good: bool):
        """Add production examples as regression tests."""
        if not was_good:
            self.regression.append({
                "input": input,
                "bad_output": output,
                "category": "regression",
            })

    def size(self) -> dict:
        return {
            "golden": len(self.golden),
            "adversarial": len(self.adversarial),
            "edge_cases": len(self.edge_cases),
            "regression": len(self.regression),
            "total": (len(self.golden) + len(self.adversarial) +
                     len(self.edge_cases) + len(self.regression)),
        }
```

### Step 3: Scoring Approaches

| Method | When to Use | Cost | Quality |
|---|---|---|---|
| Exact match | Deterministic outputs (JSON, code) | Free | High for structured |
| Fuzzy match | Text with acceptable variations | Free | Medium |
| Rubric-based | Subjective quality assessment | Human cost | High |
| LLM-as-judge | Scalable subjective evaluation | API cost | 80-90% human agreement |
| Human eval | Gold standard, final validation | High | Highest |

### LLM-as-Judge Setup

```python
class LLMJudge:
    """Use an LLM to evaluate another LLM's output."""

    def __init__(self, judge_model):
        self.judge = judge_model

    def evaluate(self, input: str, output: str,
                 rubric: str) -> dict:
        prompt = f"""You are an expert evaluator.

Task: Evaluate the following output against the rubric.

Input: {input}
Output: {output}
Rubric: {rubric}

Score 1-5 and explain your reasoning.
Return JSON: {{"score": <int>, "explanation": "<string>"}}
"""
        result = self.judge.generate(prompt)
        return json.loads(result)

    def batch_evaluate(self, eval_set: list[dict]) -> dict:
        """Run evaluation on full dataset."""
        results = []
        for example in eval_set:
            result = self.evaluate(
                example["input"],
                example.get("expected", ""),
                example.get("rubric", "Rate quality 1-5")
            )
            results.append(result)

        scores = [r["score"] for r in results]
        return {
            "mean_score": np.mean(scores),
            "pass_rate": np.mean([s >= 4 for s in scores]),
            "results": results,
        }
```

**LLM-as-Judge biases to mitigate:**
- **Position bias**: Judge prefers first/last position → randomize order
- **Verbosity bias**: Judge prefers longer answers → control for length
- **Self-preference bias**: Judge prefers outputs from same model family → use different judge model

### Step 4: Regression Detection

```python
def detect_regression(current: dict, baseline: dict,
                      threshold: float = 0.05) -> bool:
    """Detect if current performance has regressed."""
    # Compare pass rates
    rate_diff = baseline["pass_rate"] - current["pass_rate"]
    if rate_diff > threshold:
        return True  # Regression detected

    # Compare mean scores with confidence interval
    score_diff = baseline["mean_score"] - current["mean_score"]
    if score_diff > threshold * 2:
        return True

    return False
```

---

## Interview Angle

**Common question phrasings:**

- "How do you evaluate a RAG system?"
- "Your LLM feature has no ground truth — how do you measure quality?"
- "Design an eval suite for a customer support chatbot"
- "How do you detect quality regressions in production?"

---

## Common Mistakes

- **No evals before shipping**: You can't improve what you don't measure.
- **Eval set too small**: 100 examples is a good start; 10 is not enough for statistical significance.
- **Only testing golden paths**: Include edge cases and adversarial inputs.
- **Not adding production failures**: Turn every production failure into a regression test.
- **Trusting LLM-as-judge blindly**: Calibrate against human judgment, watch for biases.

---

## Connections

- **[AI Engineering Overview](index.md)**: Parent section
- **[LLM App Lifecycle](llm-app-lifecycle.md)**: Phase 2 methodology
- **[LLM Evaluation Frameworks](../evaluation/llm-evaluation-frameworks.md)**: Evaluation tools
- **[LLM-as-Judge](../../nlp/evaluation/llm-as-judge.md)**: Judge methodology details
- **[Benchmarks](../evaluation/benchmarks.md)**: Standard evaluation benchmarks

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is 100 examples usually enough to start an eval set?", "options": ["It is the maximum size", "It provides enough statistical power to detect quality regressions while being small enough to curate and maintain manually", "It matches the training set size", "It is required by evaluation frameworks"], "correct": 1, "explanation": "100 examples provides sufficient statistical power to detect meaningful quality changes (5%+ pass rate changes) while being small enough for manual curation and review. You can always grow the set later with production failures and edge cases."}, {"question": "What is position bias in LLM-as-Judge and how do you mitigate it?", "options": ["The judge prefers longer outputs", "The judge prefers outputs in certain positions (first or last) — mitigate by randomizing the order of outputs being compared", "The judge is biased toward certain models", "The judge prefers outputs with more formatting"], "correct": 1, "explanation": "Position bias is when the LLM judge systematically prefers the output in position A vs position B (or vice versa). Mitigation: run each evaluation twice with positions swapped and average the results, or randomize positions across the eval set."}]'</div>

<div class="flashcard-deck" data-deck-id="evaluation-driven-development" data-cards='[
  {"front": "What is evaluation-driven development (EDD)?", "back": "Test-driven development for LLMs: define success criteria before writing a single prompt. Build eval datasets covering golden paths, edge cases, and adversarial inputs."},
  {"front": "What accuracy does LLM-as-Judge achieve compared to human raters?", "back": "80 to 90 percent agreement with human raters at 500 to 5000 times lower cost. But you must watch for position bias, verbosity bias, and self-preference bias."},
  {"front": "How many examples are recommended for an initial eval set?", "back": "100 examples. This provides sufficient statistical power to detect meaningful quality changes while being small enough to curate and maintain manually."},
  {"front": "What are the main scoring approaches for LLM evaluation?", "back": "Exact match for deterministic outputs, fuzzy match for text with variations, rubric-based for subjective quality, LLM-as-Judge for scalable evaluation, and human eval for gold standard."},
  {"front": "What is position bias in LLM-as-Judge?", "back": "The judge prefers outputs in certain positions, typically first or last. Mitigate by randomizing the order of outputs being compared across the eval set."},
  {"front": "How do you detect quality regression in production?", "back": "Compare current pass rate and mean score against a baseline. If pass rate drops more than 5 percent, a regression is detected and the change should be investigated."},
  {"front": "What is the biggest EDD mistake teams make?", "back": "Shipping without any evals. You cannot improve what you do not measure. Build the eval dataset before optimizing the prompt, and add production failures as regression tests."}
]'></div>
