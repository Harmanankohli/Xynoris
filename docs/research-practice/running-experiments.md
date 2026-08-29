---
title: Reproducible ML Experiments
tags:
  - research
  - experiments
  - reproducibility
  - evaluation
  - "difficulty: advanced"
last_reviewed: 2026-08
---

# Reproducible ML Experiments

## TL;DR

A trustworthy experiment changes one declared factor against a verified baseline, preserves every input needed to reconstruct the run, and measures uncertainty at the correct unit. Write the comparison and stopping rule before launching. Validate the pipeline with cheap sanity checks, keep failed runs, and generate tables from raw results rather than copying numbers by hand.

## Begin with an Experimental Contract

Write this before implementation or tuning:

```yaml
question: Does method A improve long-context retrieval at equal training compute?
hypothesis: A reduces interference between distant relevant spans.
baseline: model B using configuration configs/baseline.yaml
independent_variable: attention mechanism
held_constant:
  - training tokens
  - parameter count within 2 percent
  - optimizer and schedule
  - data order per seed
  - evaluation protocol
primary_metric: retrieval accuracy at context length 32768
secondary_metrics: [validation_loss, peak_memory_gb, tokens_per_second]
unit_of_analysis: training run
seeds: [17, 29, 43, 71, 97]
success_rule: mean primary metric improves and most paired seeds agree
stop_rule: fixed token budget; stop early only for non-finite loss or hardware failure
compute_cap: 10 GPU-hours total
```

The contract prevents the target from moving after results appear. Exploration can change the plan, but label the changed experiment as a new one rather than silently rewriting the old hypothesis.

## Build a Baseline Staircase

Use the simplest system that can detect the proposed effect:

1. **Invariant or dummy baseline:** random, majority, copy, or identity behavior.
2. **Simple learned baseline:** linear model, n-gram, small multilayer perceptron, or unoptimized reference.
3. **Strong established baseline:** a credible tuned method under the same protocol.
4. **Proposed change:** one declared delta from the strong baseline.

Each rung catches a different class of error. If a sophisticated model loses to the dummy baseline, debug the task or metric. If your change beats an untuned straw baseline but not a strong one, the evidence does not support superiority.

Before comparing methods, make the baseline pass:

- Unit and integration tests.
- One-example and one-batch overfitting.
- Expected random or majority performance.
- Known-good metric on a tiny fixture.
- Checkpoint save/resume parity.
- Evaluation that gives the same result when examples are batched differently.

## Control What Changed

An experiment supports attribution only when competing explanations are controlled or measured.

| Comparison | Common hidden confound | Fairer control |
|---|---|---|
| New architecture vs. baseline | More parameters or training tokens | Match capacity and compute; report both |
| New data filter | Different total token count | Compare equal tokens and equal raw-data budget |
| New optimizer | Different tuning effort | Use a declared search budget for each |
| Faster inference | Lower precision or output quality | Match quality, hardware, batch, and precision |
| Better agent | More tool calls or tokens | Report outcome, cost, latency, and failure rate |
| Better retrieval | Test questions leaked into index | Freeze corpus and audit overlap before evaluation |

Sometimes perfect control is impossible. State the mismatch, measure it, and narrow the conclusion. “The package improves quality per training step” is different from “the algorithm is more sample-efficient” or “the system is cheaper end to end.”

## Make Every Run Identifiable

A run should resolve to immutable or content-addressed inputs:

```text
run_id
├── code commit and dirty-diff patch
├── resolved configuration
├── data manifest and content fingerprint
├── tokenizer / feature version
├── environment and dependency lock
├── seed and determinism settings
├── hardware and driver/runtime versions
├── start/end time and resource usage
├── checkpoints
├── raw metrics and logs
└── status and failure reason
```

Do not rely on a run name such as `final_v2_best`. Use a unique ID and store human-readable tags separately. Save the fully resolved configuration after defaults and command-line overrides have been applied.

### Reproducibility has levels

| Level | Requirement |
|---|---|
| Repeatable | You can rerun it in the same environment |
| Reproducible | Another person can obtain the expected result from released artifacts |
| Replicable | An independent implementation supports the claim |

Aim for reproducibility in every public project. Use replication as stronger evidence for important claims.

## Seeds and Nondeterminism

A fixed seed is useful for debugging and paired comparisons. It is not proof of robustness.

Separate sources of randomness:

- Parameter initialization.
- Data shuffling and sampling.
- Augmentation.
- Environment or simulator behavior.
- Evaluation sampling and model decoding.
- Nondeterministic accelerator kernels.

During debugging, freeze as much as practical so differences become legible. During final evaluation, use a declared set of seeds that reflects important variation. Pair seeds across methods when doing so makes the comparison more sensitive: baseline seed 17 and treatment seed 17 should share initialization or data order when the design permits.

Never run seeds until one succeeds and report only that one. Declare the seed set or selection process in advance and keep all valid runs.

## Measure the Correct Statistical Unit

Ten thousand examples from one trained checkpoint do not equal ten thousand independent training runs. The unit of analysis follows the source of variation relevant to the claim.

Examples:

- If the claim concerns optimization stability, independent training runs may be the unit.
- If the claim concerns a product intervention, randomized users or clusters may be the unit.
- If the claim concerns model judgments, tasks, prompts, raters, and repeated samples may form a hierarchy.
- If the claim concerns system latency, repeated requests help characterize timing variation, but hardware setups determine generality.

Report individual run values when the sample is small. Add a mean or median and an uncertainty interval appropriate to the design. A tiny p-value cannot rescue biased data, test leakage, an unfair baseline, or the wrong unit.

## Protect the Evaluation Boundary

Treat test information as write-only until the decision process is frozen.

- Split before fitting preprocessing, tokenizers, normalization, or feature selection when those steps learn from data.
- Deduplicate across splits using exact and near-duplicate checks.
- Do not choose prompts, checkpoints, thresholds, or hyperparameters from test results.
- Record every evaluation submission; repeated leaderboard feedback becomes a tuning channel.
- Audit benchmark data against pretraining, retrieval indexes, synthetic-data prompts, and human annotations.
- For time-dependent tasks, preserve temporal order and prevent future features from entering the past.

If contamination is plausible but unverifiable, say so. Use a fresh private set or a dynamically generated evaluation when possible.

## Sanity Checks Before a Full Run

Run these from cheapest to most expensive:

1. **Static checks:** schema, shapes, ranges, labels, split sizes, duplicate IDs.
2. **Metric fixtures:** hand-computed examples for every primary metric.
3. **Forward check:** one batch produces finite outputs with expected shapes.
4. **Backward check:** finite loss and gradients; selected gradients match a numerical or framework reference.
5. **Tiny overfit:** the model memorizes a deliberately tiny sample.
6. **Shuffled-label control:** performance falls toward the expected null level.
7. **Short baseline:** a small run approaches a previously recorded metric range.
8. **Checkpoint rehearsal:** interrupt, resume, and confirm the expected state and schedule.

Only then launch the budgeted comparison. Cheap checks save more compute than most performance optimizations.

## Log Signals That Explain, Not Only Score

The primary metric tells you whether the goal improved. Diagnostics tell you why a run behaved differently.

| Layer | Useful signals |
|---|---|
| Data | Counts, missingness, length distribution, duplicates, class and slice balance |
| Optimization | Loss, learning rate, gradient norm, update norm, skipped steps, non-finite values |
| Model | Activation statistics, confidence, entropy, attention or routing balance when relevant |
| Evaluation | Per-example outputs, slice metrics, calibration, error categories, judge disagreement |
| Systems | Throughput, end-to-end latency percentiles, memory, utilization, energy or cost proxy |

Log enough raw identifiers to trace an aggregate failure back to examples without exposing sensitive data. Define a privacy and retention policy for prompts, labels, user data, and model outputs.

## Diagnose Failed Runs Systematically

Classify the failure before reacting:

```text
Failure
├── Infrastructure: crash, preemption, storage, networking
├── Data: corruption, leakage, skew, empty batch, bad labels
├── Numerics: overflow, underflow, non-finite loss, precision
├── Optimization: divergence, collapse, stalled learning
├── Evaluation: wrong metric, inconsistent preprocessing, contamination
└── Hypothesis: code is correct; proposed effect is absent
```

Preserve infrastructure and implementation failures with a status so they are not mistaken for scientific negative results. Preserve valid negative results because they define the method's boundary.

Change one factor in response to a specific diagnosis. “Loss spikes immediately after warmup and gradient norms jump” motivates a schedule or clipping test. “The run is bad” does not.

## Ablations That Answer Questions

An ablation should distinguish competing explanations.

Weak ablation: remove a component and observe that the score changes.

Stronger ablation:

- Predict the direction and mechanism before running.
- Preserve parameter count, compute, and training opportunity when relevant.
- Replace a component with a matched simple alternative instead of only deleting it.
- Test interaction effects when two components depend on each other.
- Include a boundary where the proposed mechanism predicts no gain.

Prioritize ablations by information gain. Test the explanation that, if true, would most change your next decision.

## Benchmark Systems Fairly

For latency, throughput, kernel, or serving claims, record:

- Exact hardware, topology, drivers, runtime, framework, and library versions.
- Input shapes and distributions, sequence lengths, batch policy, cache state, and concurrency.
- Precision, quantization, compilation, warm-up, synchronization, and timing boundary.
- Correctness or quality tolerance relative to the reference.
- Median and tail latency, throughput, peak memory, and failure or timeout rate.
- End-to-end results as well as isolated microbenchmarks.

A kernel can win in isolation and lose end to end because preprocessing, transfers, scheduling, or compilation dominate. Report the workload where the optimization helps and the workloads where it does not.

## Analyze Without Cherry-Picking

Freeze the primary analysis first. Then explore:

1. Plot every run, not only the mean.
2. Check data quality and protocol deviations.
3. Compare the primary metric using the declared rule.
4. Inspect learning curves and resource use.
5. Break results into predeclared and exploratory slices.
6. Review qualitative successes and failures sampled by a fixed rule.
7. Test whether conclusions survive reasonable metric or exclusion choices.
8. Label new hypotheses as exploratory and confirm them on fresh evidence.

Generate report tables and plots directly from immutable raw results. Hand-copied values drift and hide provenance.

## Reproducibility Bundle

```text
research-project/
├── README.md                 # claim, setup, exact reproduction command
├── pyproject.toml
├── uv.lock
├── configs/
│   ├── baseline.yaml
│   └── treatment.yaml
├── src/
├── tests/
│   ├── test_data.py
│   ├── test_metrics.py
│   └── test_model_parity.py
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── make_report.py
├── data/
│   └── MANIFEST.md           # provenance, license, hashes; not secret data
├── results/
│   └── raw/                  # machine-readable run records
└── report/
    ├── report.md
    └── figures/              # generated, never hand-edited
```

The README should include a cheap smoke command and the full reproduction command, expected runtime and hardware, expected metric range, artifact checksums, and known nondeterministic differences.

## Final Audit

Before publishing, ask:

- Can the claim be false?
- Did the treatment differ from the baseline in more than the declared variable?
- Did test information influence development?
- Is the statistical unit correct?
- Are uncertainty and selection rules visible?
- Can every table cell be traced to raw output, configuration, data, and code?
- Are invalid runs distinguished from valid negative runs?
- Does the conclusion stay within the tested tasks, scales, and populations?
- Can a fresh environment run a cheap end-to-end reproduction?
- Did you document data rights, privacy, and safety limitations?

If one answer is no, fix it or weaken the claim.

## Connections

- **Before:** [How to Read a Paper](reading-papers.md)
- **Apply:** [Research Project Blueprint](research-project.md)
- **Debugging:** [Error Taxonomy and Debugging](../ml-fundamentals/data-centric-ai/error-taxonomy-debugging.md)
- **Evaluation:** [LLM Evaluation Frameworks](../genai/evaluation/llm-evaluation-frameworks.md)
- **Contamination:** [Benchmark Contamination](../genai/evaluation/benchmark-contamination.md)
- **Track:** [Zero-to-Frontier Builder Track](../study-plans/zero-to-frontier.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question":"Why write the success and stopping rules before launching?","options":["To make the run deterministic","To prevent the target and selection process from changing after results are visible","To avoid logging metrics","To guarantee a positive result"],"correct":1,"explanation":"Predeclared rules reduce post-hoc selection and make valid stopping, failure, and success decisions auditable."},{"question":"When testing optimization stability across initializations, what is often the correct unit of analysis?","options":["Every token","Every training example","Independent training runs","Every log line"],"correct":2,"explanation":"The variation of interest occurs across training runs. Treating examples within one run as independent would severely overstate evidence."},{"question":"What does it mean when a correct proposed method fails to beat the baseline?","options":["The run should be deleted","It can be a valid negative result that narrows the hypothesis","The metric must be changed until it wins","The baseline should receive less tuning"],"correct":1,"explanation":"Once correctness and protocol are established, a missing effect is scientific evidence. Preserve it and update the claim rather than hiding it."}]'></div>
