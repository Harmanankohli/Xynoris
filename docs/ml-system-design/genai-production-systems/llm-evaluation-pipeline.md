---
title: LLM Evaluation Pipeline
tags:
  - ml-system-design
  - genai
  - llm-evaluation
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# LLM Evaluation Pipeline

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [LLM Evaluation Frameworks](../../genai/evaluation/llm-evaluation-frameworks.md)

???+ eli5 "🧸 Explain Like I'm 5"
    An LLM evaluation pipeline is the quality control line for your AI product: before you ship a new prompt or model, it automatically tests hundreds of sample questions and checks whether the answers are correct, helpful, and on-brand. Because LLM outputs are text (not a score), the pipeline itself uses another LLM as a judge. It's baked into CI/CD so that any engineer who changes a prompt gets a report card before merging — the same way unit tests catch code bugs before deployment.

## Problem Statement

Design an evaluation pipeline for an LLM-powered product that enables rapid iteration on prompts and models while maintaining quality standards. The pipeline must support automated and human evaluation, integrate into CI/CD workflows, and provide clear regression signals before deploying changes.

---

## Why This Matters

LLM outputs are non-deterministic. A prompt change that improves average quality can introduce catastrophic failures on specific inputs. Without rigorous evaluation, teams ship based on vibes, regressions slip through, and debugging becomes guesswork.

Interviewers ask this to test whether you can bring engineering rigor to a fundamentally probabilistic system.

---

## Eval-Driven Development

The core principle: **write evaluations before changing prompts or models**.

| Phase | Activity | Output |
|-------|----------|--------|
| Before change | Define success criteria, build eval dataset | Baseline scores |
| During change | Iterate on prompt/model, run evals locally | Candidate scores |
| After change | Compare against baseline, run full regression | Delta report |
| Post-deploy | Monitor production metrics, feed back into evals | Updated datasets |

This mirrors test-driven development. You cannot improve what you cannot measure.

---

## Evaluation Types

### Unit Evals (Single-Turn)

Test a single input-output pair against a rubric. Fast, cheap, high signal per dollar.

```python
# Example unit eval
{
    "input": "Summarize this contract clause: ...",
    "expected_behavior": "Identifies termination rights",
    "rubric": [
        "Mentions 30-day notice period",
        "Identifies both parties' termination rights",
        "Does not fabricate clauses not in the text"
    ]
}
```

Run these on every prompt change. Target: 50-200 evals, complete in under 5 minutes.

### Integration Evals (Multi-Turn)

Test multi-step workflows where context accumulates across turns.

```python
# Example integration eval
{
    "turns": [
        {"user": "I want to return my order", "expect": "Asks for order number"},
        {"user": "Order #12345", "expect": "Confirms order details"},
        {"user": "Yes, that's the one", "expect": "Initiates return process"}
    ],
    "rubric": [
        "Maintains context across all turns",
        "Does not re-ask for information already provided",
        "Completes the return workflow"
    ]
}
```

These catch context loss, hallucination in follow-ups, and workflow completion failures.

### Regression Evals (Before/After)

Capture production incidents and edge cases as permanent regression tests. Every bug fix adds a regression eval. These never get deleted.

---

## Automated Evaluation

### LLM-as-Judge

Use a capable model to evaluate outputs against a rubric.

```python
JUDGE_PROMPT = """
You are evaluating an AI assistant's response.

User question: {question}
AI response: {response}

Rate on each criterion (1-5):
- Accuracy: Does the response contain only factual information?
- Completeness: Does it address all parts of the question?
- Helpfulness: Would a user find this response useful?

Provide scores and brief justification for each.
"""
```

**Calibration requirements:**
- Run the judge on 100+ human-labeled examples first
- Measure judge-human agreement (target: Cohen's kappa > 0.7)
- Use the same judge model version throughout an experiment
- Rotate judge models periodically to detect judge-specific biases

### Rubric-Based Scoring

Define criteria per task type. Each criterion is binary or Likert-scale.

| Criterion | Type | Weight | Description |
|-----------|------|--------|-------------|
| Factual accuracy | Binary | 3x | No hallucinated facts |
| Instruction following | Binary | 2x | Followed all explicit instructions |
| Tone appropriateness | Likert 1-5 | 1x | Matches expected brand voice |
| Completeness | Likert 1-5 | 2x | Addresses all aspects of the query |

Aggregate weighted scores. Track distributions, not just averages.

### Reference-Based Metrics

For tasks with ground-truth answers: BLEU, ROUGE, exact match, semantic similarity via embeddings. These are necessary but insufficient — high BLEU can coexist with hallucination.

---

## Human Evaluation

### Side-by-Side Comparison

Show evaluators two outputs (current vs candidate) for the same input. Blind the order. Collect preference + reasoning.

```text
Question: "Explain quantum computing to a 10-year-old"

[ ] Response A is clearly better
[ ] Response A is slightly better
[ ] Roughly equal
[ ] Response B is slightly better
[ ] Response B is clearly better

Why? [free text]
```

### Likert Scales

Rate a single output on multiple dimensions. Better for absolute quality measurement.

Scale: 1 (unacceptable) to 5 (excellent) on:
- Accuracy
- Helpfulness
- Safety
- Tone

**Inter-annotator agreement:** Track Fleiss' kappa. If < 0.5, the rubric is ambiguous — fix the rubric, not the model.

---

## CI/CD Integration

```mermaid
graph LR
    A[Developer pushes PR] --> B[Trigger eval pipeline]
    B --> C[Run unit evals]
    B --> D[Run regression evals]
    C --> E{All pass?}
    D --> E
    E -->|No| F[Block merge, post report]
    E -->|Yes| G[Run integration evals]
    G --> H{Regression > 2%?}
    H -->|Yes| F
    H -->|No| I[Allow merge]
    I --> J[Run full eval suite async]
    J --> K[Update baseline dashboard]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Gating rules:**
- Unit evals: must pass 100% (hard gate)
- Regression evals: no more than 2% score drop (hard gate)
- Integration evals: no more than 5% score drop (soft gate, requires approval)
- Human evals: run weekly, not blocking per-PR

---

## Eval Dataset Management

### Golden Datasets

Hand-curated, human-verified examples. Expensive to create, high signal. Size: 100-500 per task type.

Structure:
```text
evals/
├── golden/
│   ├── summarization_v3.jsonl
│   ├── qa_v2.jsonl
│   └── code_generation_v1.jsonl
├── regression/
│   ├── incidents_2024q1.jsonl
│   └── edge_cases.jsonl
└── synthetic/
    ├── adversarial_v2.jsonl
    └── diverse_sampling_v1.jsonl
```

### Synthetic Adversarial Datasets

Use an LLM to generate challenging inputs: ambiguous queries, edge cases, prompt injection attempts, out-of-scope questions. Cheap to produce, catches blind spots.

### Production Samples

Sample real production inputs (with user consent). Stratify by: user segment, task type, difficulty estimate. Essential for detecting distribution drift.

**Dataset versioning:** Every eval dataset has a version hash. Eval results reference dataset versions. You can always reproduce a historical score.

---

## Cost vs Quality Tradeoffs

| Approach | Cost per eval | Latency | Signal quality |
|----------|--------------|---------|----------------|
| Exact match | ~$0 | <1ms | Low (only for deterministic tasks) |
| Embedding similarity | ~$0.001 | 50ms | Medium |
| LLM-as-judge (GPT-4o) | ~$0.01-0.05 | 2-5s | High |
| LLM-as-judge (Claude) | ~$0.01-0.08 | 2-5s | High |
| Human evaluator | ~$0.50-2.00 | Minutes-hours | Highest |

**Strategy:** Use cheap metrics for fast iteration, expensive metrics for gating decisions. A good pipeline uses all tiers.

Budget allocation:
- 70% of eval spend on automated LLM-as-judge
- 20% on human evaluation for calibration and edge cases
- 10% on reference-based metrics for regression detection

---

## Tools

| Tool | Strength | Use case |
|------|----------|----------|
| Braintrust | End-to-end eval platform, logging, datasets | Full eval pipeline management |
| Evalica | Lightweight, code-first evals | Fast local iteration |
| promptfoo | Open-source, CLI-driven | CI/CD integration |
| LangSmith | Tracing + evals for LangChain apps | If already using LangChain |
| Custom | Full control | When off-the-shelf doesn't fit |

---

## Architecture Diagram

```mermaid
graph TB
    subgraph "Eval Pipeline"
        A[Eval Trigger] --> B[Dataset Loader]
        B --> C[Model Under Test]
        C --> D[Output Collector]

        D --> E[Automated Evaluators]
        D --> F[Human Eval Queue]

        E --> E1[LLM-as-Judge]
        E --> E2[Reference Metrics]
        E --> E3[Rule-Based Checks]

        F --> F1[Side-by-Side UI]
        F --> F2[Likert Rating UI]

        E1 --> G[Score Aggregator]
        E2 --> G
        E3 --> G
        F1 --> G
        F2 --> G

        G --> H[Report Generator]
        H --> I[Dashboard]
        H --> J[PR Comment]
        H --> K[Alert if Regression]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Interview Tips

**Start with:** "I'd design the eval system before touching the model or prompt. What gets measured gets improved."

**Key decisions to discuss:**
1. What makes a good eval dataset? (Coverage, balance, recency, versioning)
2. How do you validate the judge? (Human calibration, inter-rater reliability)
3. How do you handle non-determinism? (Multiple runs, statistical significance, temperature=0 for reproducibility)

**Common follow-ups:**
- "How do you evaluate open-ended generation?" → Rubric-based LLM-as-judge with human calibration
- "What if the eval dataset is too small?" → Synthetic augmentation + production sampling
- "How do you detect prompt overfitting?" → Hold-out set never used during iteration, track eval-to-production gap

**Anti-patterns to mention:**
- Cherry-picking examples that look good instead of systematic evaluation
- Using a single metric (accuracy alone misses safety, tone, completeness)
- Evaluating only on easy cases (your production will be harder than your test set)
- Changing the eval and model simultaneously (confounded results)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core principle of eval-driven development for LLMs?", "options": ["Write evaluations after deploying to production", "Write evaluations before changing prompts or models", "Use only automated metrics, never human evaluation", "Evaluate only on easy cases to ensure high scores"], "correct": 1, "explanation": "Eval-driven development mirrors test-driven development: define success criteria and build eval datasets before making changes. This establishes baseline scores that candidate changes can be compared against, preventing regressions from slipping through."}, {"question": "What is the recommended Cohen&#39;s kappa threshold for validating an LLM-as-judge against human labels?", "options": ["Greater than 0.3", "Greater than 0.5", "Greater than 0.7", "Greater than 0.95"], "correct": 2, "explanation": "A Cohen&#39;s kappa greater than 0.7 indicates substantial agreement between the LLM judge and human evaluators. This calibration step is essential before trusting automated evaluation — if the judge doesn&#39;t agree with humans, its scores are unreliable."}, {"question": "Why are regression evals described as permanent and never deleted?", "options": ["They are required by regulatory compliance", "Every bug fix adds a regression eval to prevent the same issue from recurring", "They are cheaper to maintain than unit evals", "They provide the highest signal per dollar"], "correct": 1, "explanation": "Regression evals capture production incidents and edge cases as permanent test cases. They ensure that previously fixed bugs never resurface, similar to regression tests in software engineering. Deleting them risks reintroducing known failures."}, {"question": "What is the recommended budget allocation for evaluation spend?", "options": ["70% human evaluation, 20% LLM-as-judge, 10% reference metrics", "70% LLM-as-judge, 20% human evaluation, 10% reference metrics", "Equal thirds across all methods", "100% LLM-as-judge for cost efficiency"], "correct": 1, "explanation": "The recommended allocation is 70% automated LLM-as-judge (for scale and fast iteration), 20% human evaluation (for calibration and edge cases), and 10% reference-based metrics (for regression detection). This balances cost with coverage."}, {"question": "What CI/CD gating rule applies to regression evals?", "options": ["Must pass 100% of regression evals", "No more than 2% score drop compared to baseline", "No more than 5% score drop with approval", "Regression evals are not gating, only informational"], "correct": 1, "explanation": "Regression evals have a hard gate of no more than 2% score drop. This catches subtle regressions that might not trigger unit test failures but would degrade user experience. Unit evals must pass 100%, while integration evals allow up to 5% drop as a soft gate."}]'></div>
