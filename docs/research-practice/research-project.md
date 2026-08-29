---
title: Research Project Blueprint
tags:
  - research
  - projects
  - portfolio
  - reproducibility
  - "difficulty: advanced"
last_reviewed: 2026-08
---

# Research Project Blueprint

## TL;DR

The best first research project is narrow enough to finish and important enough that either outcome teaches something. Define one falsifiable claim, reproduce a trusted baseline, reserve most of the schedule for evidence and debugging, and publish a reproducibility bundle with an honest report. Scope is a research skill: one well-supported claim beats a repository of unfinished ideas.

## Pick a Question with an Answerable Shape

Weak starting point:

> I want to improve language-model reasoning.

Stronger progression:

1. Which measurable behavior is failing?
2. Under what task, model, data, and compute regime?
3. What mechanism might cause the failure?
4. What minimal intervention would change that mechanism?
5. Which observation would distinguish the mechanism from alternatives?

Example scoped question:

> At equal sampled-token budget on a small arithmetic benchmark, does verifier-guided selection improve accuracy because it chooses better completed solutions, or only because it consumes more candidate compute?

That question names the task, resource control, intervention, outcome, and competing explanation. It can produce a useful negative result.

## Score Candidate Projects

Rate each idea from 1 to 5:

| Criterion | 1 | 5 |
|---|---|---|
| Importance | Interesting only to you | Changes a real scientific or engineering decision |
| Tractability | Needs unavailable data or compute | Decisive test fits current resources |
| Baseline | No trusted comparison | Strong baseline reproduces quickly |
| Measurement | Outcome is subjective or unstable | Primary metric and unit are defensible |
| Information gain | Most outcomes change little | Plausible outcomes lead to different next decisions |
| Artifact value | One-off notebook | Reusable code, data, evaluation, or analysis |

Prefer the highest-information project you can finish, not the most fashionable title. Penalize ideas with unclear data rights, unsafe deployment requirements, or evaluation that you cannot audit.

## Choose a Project Type

### Reproduction

**Question:** Can I recover one reported claim under the stated setup?

Best when learning a new field or experimental stack. Target one figure, table row, or behavior.

### Boundary study

**Question:** Where does an existing method stop helping?

Vary one meaningful axis such as data size, sequence length, noise, compute, model scale, or domain. Boundary studies often provide more value than another average benchmark win.

### Mechanism study

**Question:** Why does the observed improvement occur?

Design ablations or probes that separate competing explanations. Avoid treating a visualization as causal proof.

### Efficiency study

**Question:** Does the method improve quality per unit of time, memory, energy, cost, or data?

Define the budget and quality constraint explicitly. Include end-to-end measurements.

### Evaluation or data study

**Question:** Does the current benchmark, metric, or dataset measure the intended capability?

Audit contamination, annotation quality, subgroup behavior, judge reliability, or metric alignment. These projects can be high leverage and relatively compute-light.

## Write a One-Page Project Charter

```markdown
# Working title

## Decision this work should inform
Who would act differently after seeing the result?

## Primary question
One falsifiable sentence.

## Hypothesis and mechanism
What do I predict, and why should it happen?

## Competing explanations
1.
2.

## Experimental contract
- Baseline:
- Treatment:
- Held constant:
- Primary metric:
- Unit of analysis:
- Uncertainty plan:
- Success / equivalence rule:
- Stop rule:

## Data and evaluation
Provenance, split, leakage risks, license, sensitive attributes.

## Budget
Calendar, compute, storage, API spend, and hard cap.

## Smallest publishable result
The minimal complete artifact if the ambitious extension is cut.

## Risks and kill criteria
What would make the result invalid, unsafe, or impossible on time?
```

If the charter needs more than one page, the project probably contains multiple research questions. Split them.

## Scope in Concentric Rings

Define scope before the project expands:

- **Ring 0 — Smoke test:** data, metric, and model path work on a tiny fixture.
- **Ring 1 — Minimum publishable result:** one baseline, one treatment, one primary evaluation, uncertainty, and a failure analysis.
- **Ring 2 — Strong study:** multiple seeds, informative ablations, one additional dataset or boundary.
- **Ring 3 — Stretch:** scale-up, broader comparisons, new method variants, or deployment.

Finish and package each ring before entering the next. When time runs out, release the completed inner ring rather than a half-built outer one.

## Milestones and Exit Criteria

### Milestone 0 — Feasibility spike

Time-box environment setup, data access, one forward pass, metric computation, and a rough resource measurement.

**Exit:** the cheapest credible experiment fits the budget, or the project is killed or rescoped.

### Milestone 1 — Evaluation lock

Create hand-checked metric fixtures, freeze splits, audit duplicates and leakage, define exclusions, and save the evaluation version.

**Exit:** the metric behaves correctly on known cases and development no longer reads the test result.

### Milestone 2 — Baseline reproduction

Run the strongest feasible baseline and compare it with an expected range or published result. Explain discrepancies before adding the new idea.

**Exit:** repeated baseline runs are stable enough to detect the effect size you care about.

### Milestone 3 — Minimal treatment

Implement the smallest change that tests the mechanism. Add parity tests for every unchanged path.

**Exit:** baseline and treatment differ only in the declared factor, or remaining differences are measured and disclosed.

### Milestone 4 — Confirmatory runs

Execute the predeclared seed set, budget, selection, stopping, and analysis. Do not tune after looking at test outcomes.

**Exit:** all valid runs are complete and raw records are immutable.

### Milestone 5 — Mechanism and failure analysis

Run the highest-information ablations and inspect predeclared slices plus sampled failures. Separate new exploratory findings from the confirmatory result.

**Exit:** the conclusion can explain where the effect appears, where it does not, and at least one plausible limitation.

### Milestone 6 — Independent reproduction and release

Rebuild the environment from the README, regenerate the primary table or figure, and ask another person to run the smoke path.

**Exit:** code, commands, configuration, raw results, report, and limitations agree.

## An Eight-Week Example

| Week | Focus | Deliverable |
|---|---|---|
| 1 | Literature and charter | Claim graph, one-page charter, compute estimate |
| 2 | Data and evaluation | Frozen manifest, split audit, metric tests |
| 3 | Baseline | Reproduced baseline and discrepancy log |
| 4 | Minimal treatment | Tested implementation and smoke comparison |
| 5 | Pilot and power | Variance estimate, finalized run plan |
| 6 | Confirmatory runs | Complete raw run table |
| 7 | Ablation and failures | Claim-evidence matrix and error slices |
| 8 | Release | Reproduction check, report, talk, repository |

Move the schedule, but preserve the order. Starting the treatment before trusting evaluation and baseline usually creates expensive ambiguity.

## Budget Before Ambition

Estimate the cost of one run, the number of pilot runs, final seeds, ablations, failures, and reruns. Then add contingency. If the full plan exceeds the cap, reduce model size, dataset, sweep dimensions, or number of questions before launching.

```text
total budget = setup + pilots + baseline + treatment + ablations + contingency
```

Use early small-scale experiments to validate code and estimate variance, not to repeatedly peek at the final result. Paid APIs and rented accelerators need hard monetary and time limits.

## Repository Contract

A reader should find the path from claim to evidence quickly:

```text
project/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── uv.lock
├── configs/
├── data/MANIFEST.md
├── src/
├── tests/
├── scripts/
│   ├── smoke.sh
│   ├── train.py
│   ├── evaluate.py
│   └── make_report.py
├── results/
│   ├── raw/
│   └── README.md
└── report/
    ├── report.md
    └── figures/
```

If shell scripts do not fit the project, provide equivalent one-command entry points. Keep secrets, restricted data, large generated checkpoints, and machine-local paths out of version control. The manifest should say how data was obtained, transformed, licensed, split, and fingerprinted.

## Write the Report Around Claims

### 1. Abstract

State the question, setup, main quantitative result with uncertainty, and the most important limitation. Do not begin with field-wide hype.

### 2. Introduction

Explain the decision this work informs, the gap in current evidence, the exact contribution, and what you do not claim.

### 3. Related work

Organize by competing approaches or claims, not as a chronological list. State how your comparison differs.

### 4. Method

Describe the baseline first, then the smallest delta. Make inputs, outputs, objective, budget, and implementation-relevant details explicit.

### 5. Experimental setup

Document data, split, preprocessing, model, search budget, checkpoint selection, hardware, metrics, uncertainty, exclusions, and deviations from the charter.

### 6. Results

Lead with the primary result. Show individual runs or distributions where possible. Follow with ablations, efficiency, boundary conditions, and failure slices.

### 7. Discussion and limitations

Separate observation from interpretation. Address competing explanations, generalization limits, data and evaluation risks, safety or social impacts, and the experiment that should come next.

### 8. Reproduction

Give exact smoke and full commands, expected runtime, expected metric range, hardware assumptions, artifact locations, and known sources of nondeterminism.

## Explain the Work at Three Resolutions

### Thirty seconds

Problem, one change, one result, one limitation.

> We tested whether X improves Y under equal Z. Across the declared runs it changed the primary metric from A to B. The gain concentrates in C and disappears in D, so the result supports a narrower mechanism than we expected.

### Five minutes

Add the baseline, mechanism, experimental control, main figure, representative failure, and next decision.

### Technical deep dive

Defend data, implementation, compute, evaluation, uncertainty, ablations, and reproducibility. Be ready to open the raw result behind a plotted point.

Clear explanation is not decoration after research. If you cannot state the tested claim and boundary simply, the experiment may still be underspecified.

## Review Rubric

Score each dimension from 0 to 2:

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Question | Vague | Measurable but broad | Falsifiable and decision-relevant |
| Baseline | Missing | Present but weak or mismatched | Strong, reproduced, fairly controlled |
| Evaluation | Leaky or incorrect | Plausible but incomplete | Tested, frozen, and appropriate |
| Evidence | Best run only | Repeated result, limited attribution | Uncertainty, ablations, and failures |
| Reproducibility | Notebook or prose only | Partial commands and artifacts | Clean-run reproduction succeeds |
| Claim | Overstated | Mostly calibrated | Precisely bounded by evidence |
| Communication | Hard to audit | Understandable | Claim-to-raw-evidence path is clear |

Do not publish a strong claim with a zero in baseline, evaluation, evidence, or reproducibility. Fix the project or weaken the claim.

## Common Ways Projects Die

- **The question grows every week:** freeze Ring 1 and move new ideas to a follow-up list.
- **Setup consumes the schedule:** time-box the feasibility spike and choose a better-maintained baseline or smaller question.
- **The baseline will not reproduce:** report the discrepancy if it is well investigated; do not hide it under a new method.
- **The metric is too noisy:** estimate variance early, improve measurement, pair comparisons, or target a larger effect.
- **The method loses:** verify correctness, then treat it as a boundary result and ask where the hypothesis failed.
- **Compute runs out:** preserve a complete smaller study rather than one underpowered large run.
- **Writing starts at the end:** maintain the charter, method, and result tables as the project evolves.

## Release Checklist

- [ ] The README states one primary claim and one-command smoke path.
- [ ] Data provenance, license, transformations, split, and fingerprint are documented.
- [ ] Environment and configurations are locked.
- [ ] Baseline and treatment share a fair declared protocol.
- [ ] All valid final runs appear in machine-readable raw results.
- [ ] Invalid runs have reasons; valid negative runs remain visible.
- [ ] Tables and figures regenerate from raw results.
- [ ] Reported uncertainty uses the correct unit.
- [ ] Test information did not guide development, or the leakage is disclosed.
- [ ] Limitations, risks, and scope boundaries are specific.
- [ ] A fresh checkout completed the smoke reproduction.
- [ ] A peer identified and challenged the strongest claim.

## Connections

- **Before:** [How to Read a Paper](reading-papers.md)
- **Experiment details:** [Reproducible ML Experiments](running-experiments.md)
- **Study path:** [Zero-to-Frontier Builder Track](../study-plans/zero-to-frontier.md)
- **Portfolio:** [Resume and Portfolio](../career/resume-and-portfolio.md)
- **Evaluation:** [Dynamic Evaluation](../genai/evaluation/dynamic-evaluation.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What is the minimum publishable result?","options":["Every extension in the original idea","The smallest complete artifact that supports or rejects the primary scoped claim","A model checkpoint without analysis","The highest benchmark score"],"correct":1,"explanation":"The minimum publishable result completes the evidence loop for one claim. Extensions should not endanger that complete inner scope."},{"question":"Why lock evaluation before implementing the treatment?","options":["Metrics cannot change later","It reduces the chance that knowledge of treatment results shapes splits, metrics, or selection","It guarantees the baseline wins","It removes the need for pilots"],"correct":1,"explanation":"Freezing a tested evaluation boundary before seeing treatment outcomes protects against subtle test tuning and moving targets."},{"question":"What should happen if a correct method does not improve the primary result?","options":["Hide the run","Add unrelated changes until the metric rises","Report the negative result, inspect the failed mechanism, and narrow or reject the hypothesis","Replace the primary metric after testing"],"correct":2,"explanation":"A correct null or negative result answers the scoped question. Failure analysis can reveal a boundary or better next hypothesis without distorting the evidence."}]'></div>
