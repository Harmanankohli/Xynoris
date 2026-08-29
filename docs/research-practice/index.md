---
title: Research Practice
tags:
  - research
  - experiments
  - reproducibility
  - "difficulty: intermediate"
last_reviewed: 2026-08
---

# Research Practice

## TL;DR

Research is not “try ideas until a metric rises.” It is a disciplined loop for turning uncertainty into a bounded claim: state a question, predict what evidence would change your mind, establish a baseline, run a controlled comparison, inspect failures, and communicate the limits. This section gives you the operating system that connects Xynoris theory and code to credible research output.

## The Research Loop

```mermaid
flowchart TD
    O["Observation or gap"] --> Q["Falsifiable question"]
    Q --> P["Prediction and mechanism"]
    P --> B["Trusted baseline"]
    B --> X["Controlled experiment"]
    X --> A["Analysis and failure slices"]
    A --> C["Calibrated claim"]
    C --> N["Next question"]
    A -->|"bug or confound"| B

linkStyle default stroke:#888,stroke-width:1.5px;
```

Each box protects you from a different failure:

| Step | Question | Failure it prevents |
|---|---|---|
| Observation | What do we not understand yet? | Novelty without relevance |
| Falsifiable question | What result could prove the idea wrong? | Unfalsifiable storytelling |
| Prediction | What should happen, and why? | Post-hoc explanations |
| Baseline | What already works under the same budget? | Easy or unfair comparisons |
| Experiment | Which variable changes? | Confounded results |
| Analysis | Where and how does the effect appear? | Average-metric blindness |
| Claim | What does the evidence actually support? | Overclaiming |

## Three Levels of Research Work

### 1. Reproduction

Test whether a reported result appears under the stated or a carefully documented approximate setup. Reproduction teaches environment reconstruction, evaluation details, and how much of a result lives outside the headline method.

### 2. Replication or extension

Test the same claim with a different codebase, dataset, scale, or population. This asks whether the idea generalizes beyond one implementation or setting.

### 3. Original scoped study

Ask a new boundary, mechanism, efficiency, or failure question. Strong first projects often discover **where** an existing method works, not a wholly new paradigm.

Do these in order. Original work becomes much easier after you have learned to make someone else's result survive contact with reality.

## The Core Pages

<div class="grid cards" markdown>

-   :material-file-search:{ .lg .middle } **Read Papers as Arguments**

    ---

    Triage quickly, extract the claim-evidence chain, reconstruct missing details, and choose the smallest experiment that can test the central claim.

    [:octicons-arrow-right-24: How to Read a Paper](reading-papers.md)

-   :material-flask:{ .lg .middle } **Run Trustworthy Experiments**

    ---

    Control comparisons, version inputs, manage seeds, quantify uncertainty, track compute, and diagnose failures before accepting a result.

    [:octicons-arrow-right-24: Reproducible Experiments](running-experiments.md)

-   :material-notebook-edit:{ .lg .middle } **Finish a Research Project**

    ---

    Scope a reproduction or original study, plan the repository, define milestones, run ablations, and package the evidence for review.

    [:octicons-arrow-right-24: Research Project Blueprint](research-project.md)

</div>

## Evidence Ladder

Not all positive results deserve equal confidence.

| Evidence | What it establishes | What it does not establish |
|---|---|---|
| Training loss fell | The optimizer changed parameters usefully on training data | Generalization or task value |
| One evaluation improved | A result occurred in one setup | Robustness, significance, or causality |
| Multiple seeds improved | The average effect may be stable to initialization | Generalization to new datasets or budgets |
| Fair baselines and ablations | The named component likely contributes under this setup | The mechanism in every setting |
| Independent reproduction | The result does not depend entirely on one codebase or team | Universal validity |
| Multiple tasks, scales, and failure analysis | The claim has a mapped operating range | Safety or effectiveness outside that range |

Match the language of your conclusion to the rung you reached. “Improved three of four seeds on this task” is often more useful than “consistently outperforms.”

## A Research Notebook Entry

Use one entry per decision-making experiment:

```yaml
date: 2026-08-29
question: Does longer warmup prevent the early loss spike?
prediction: 500 warmup steps will lower peak gradient norm and prevent skipped updates.
baseline_run: run-018
change: warmup_steps 100 -> 500
constants: data, model, seed set, token budget, precision
primary_metric: validation loss at 20M tokens
diagnostics: peak gradient norm, skipped optimizer steps, throughput
stop_rule: 20M tokens or non-finite loss
result: null
decision: null
code_commit: null
```

Fill the prediction and stop rule before launching. Fill the result and decision even when the run fails. The notebook is an audit trail for your reasoning, not a highlight reel.

## Research Taste: Choosing a Worthwhile Question

A promising question scores well on five dimensions:

- **Importance:** An answer changes a scientific or engineering decision.
- **Tractability:** A credible test fits the available time, data, and compute.
- **Information gain:** Plausible outcomes would meaningfully update your belief.
- **Measurability:** The outcome has a defensible metric or evaluation protocol.
- **Leverage:** The tools, data, or finding can support follow-up work.

Avoid questions whose only success condition is “beat the benchmark.” Prefer mechanism and boundary questions: why did it help, which examples improved, what resource caused the gain, and where does it stop helping?

## Minimum Research Integrity

- Separate exploratory analysis from confirmatory evaluation.
- Do not tune on the test set, including through repeated leaderboard submissions.
- Report the selection rule, failed runs, excluded samples, and stopping decisions.
- Preserve raw results; derived plots should be regenerable.
- Label observations, interpretations, and speculation separately.
- Disclose data provenance, licenses, privacy constraints, and meaningful risks.
- Never imply that a reproduced result is original or that an approximate setup is exact.

## Start Here

If you have never completed a research project:

1. Follow the [Zero-to-Frontier Builder Track](../study-plans/zero-to-frontier.md) through Phase 4.
2. Read one paper using the [three-pass workflow](reading-papers.md).
3. Reproduce one table cell or figure under a small compute budget.
4. Package the result with the [Research Project Blueprint](research-project.md).
5. Ask a knowledgeable reviewer to identify the strongest unsupported claim.

The goal of the first project is not prestige. It is to complete the entire loop with enough rigor that another person can inspect and extend it.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What makes a research question falsifiable?","options":["It sounds ambitious","There is a possible observation that would count against it","It uses a large model","No prior work asks it"],"correct":1,"explanation":"A falsifiable question commits to observations that could weaken or reject the hypothesis. Without that possibility, any result can be explained as success."},{"question":"What does an ablation primarily help establish?","options":["That the paper is novel","Which component contributes to an observed effect under the tested setup","That a method works universally","That all hyperparameters are optimal"],"correct":1,"explanation":"An ablation removes or changes one component while preserving a fair comparison, helping attribute the observed effect."},{"question":"Why record failed runs?","options":["To make reports longer","They reveal selection effects, failure boundaries, bugs, and the actual search process","Failed runs always count as negative results","Repositories require them"],"correct":1,"explanation":"Hiding failures creates a distorted picture of robustness and tuning effort. Recorded failures also provide diagnostic evidence and prevent repeated mistakes."}]'></div>
