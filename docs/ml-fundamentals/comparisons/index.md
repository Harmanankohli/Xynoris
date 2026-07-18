---
title: "ML Fundamentals Comparisons"
tags:
  - ml-fundamentals
  - comparisons
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

## Comparisons Map

```mermaid
flowchart LR
    ROOT["ML Comparisons"]

    subgraph SG0["Boosting vs Deep Learning"]
        N0_0["Tabular vs Unstructured"]
        N0_1["Training cost"]
        N0_2["Interpretability"]
    end

    subgraph SG1["Batch vs Online Learning"]
        N1_0["Full data vs Stream"]
        N1_1["Update frequency"]
        N1_2["Stability vs Adaptability"]
    end

    subgraph SG2["SQL vs NoSQL"]
        N2_0["Structured vs Flexible"]
        N2_1["Joins vs Denormalized"]
        N2_2["Consistency vs Scale"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2

linkStyle default stroke:#888,stroke-width:1.5px;
```

# ML Fundamentals Comparisons

Decision-oriented pages comparing key ML trade-offs. These pages help you choose between approaches when both are viable — the kind of judgment interviewers test.

## Available Comparisons

- [Boosting vs. Deep Learning](boosting-vs-deep-learning.md) — When gradient boosting beats neural nets on tabular data, and when deep learning wins. The most common ML model selection question.
- [SQL vs. NoSQL for ML](sql-vs-nosql-for-ml.md) — Choosing the right database for ML workloads: training data, feature serving, embedding search. Polyglot persistence patterns.
- [Batch vs. Online Learning](batch-vs-online-learning.md) — When to retrain on full datasets vs. update models incrementally. Freshness vs. complexity trade-offs.

## How to Use These Pages

Each comparison page follows the same structure:

1. **One-sentence answer** — the quick decision
2. **Decision flowchart** — visual guide for choosing
3. **Comparison table** — side-by-side on key dimensions
4. **When to use each** — concrete scenarios
5. **Code examples** — practical implementations
6. **Interview angle** — how to answer in interviews

These questions come up in every ML interview because they test whether you can make practical decisions, not just explain algorithms.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do comparison questions come up in every ML interview?", "options": ["Because they are the easiest questions", "Because they test whether you can make practical decisions, not just explain algorithms", "Because they require memorizing tables", "Because they cover all ML topics"], "correct": 1, "explanation": "These comparison questions come up in every ML interview because they test whether you can make practical decisions, not just explain algorithms. Being able to choose between boosting vs. deep learning, SQL vs. NoSQL, or batch vs. online learning demonstrates judgment and real-world experience — you understand not just how things work, but when to use each approach."}, {"question": "What is the most common ML model selection question according to this guide?", "options": ["Linear vs. logistic regression", "Boosting vs. deep learning for tabular data", "CNN vs. RNN", "Supervised vs. unsupervised learning"], "correct": 1, "explanation": "The most common ML model selection question is: When does gradient boosting beat neural nets on tabular data, and when does deep learning win? This question is ubiquitous because tabular data dominates real-world ML applications, and knowing when to use XGBoost vs. a neural network is a fundamental practical decision every ML engineer faces."}, {"question": "What structure does each comparison page follow?", "options": ["Abstract, methods, results, conclusion", "One-sentence answer, decision flowchart, comparison table, when to use each, code examples, interview angle", "Theory, practice, examples", "Definition, advantages, disadvantages"], "correct": 1, "explanation": "Each comparison page follows a structured format: (1) one-sentence answer for the quick decision, (2) decision flowchart as a visual guide, (3) comparison table showing side-by-side key dimensions, (4) when to use each with concrete scenarios, (5) code examples for practical implementation, and (6) interview angle explaining how to answer in interviews. This structure provides both quick reference and deep understanding."}]'></div>
