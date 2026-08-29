---
title: Zero-to-Frontier Builder Track
tags:
  - study-plans
  - research-engineering
  - projects
  - "difficulty: beginner-to-advanced"
last_reviewed: 2026-08
---

# Zero-to-Frontier Builder Track

## TL;DR

This is the build-first path through Xynoris. It begins with Python and a scalar derivative, climbs through classical ML and a small language model, then adds training systems, evaluation, paper reproduction, and original research. Advance by passing artifact-based gates rather than by finishing pages or waiting for a calendar date.

!!! note "What this track promises"
    No curriculum can make you another person or guarantee a frontier career. This track targets the transferable parts of exceptional AI work: first-principles understanding, strong implementation, careful experiments, clear explanations, and a sustained record of finished projects.

## Choose Your Starting Lane

| Your current evidence | Start | Typical runway at 10-15 focused hours/week |
|---|---|---|
| You have not shipped a tested Python project | Phase 0 | 12-18 months to the first research-quality capstone |
| You are a software engineer but new to ML | Phase 1 | 9-12 months |
| You can train and debug ordinary PyTorch models | Phase 3 | 6-9 months |
| You have reproduced a paper with controlled ablations | Phase 5 or 6 | 3-6 months to an original scoped project |

These durations are planning ranges, not promises. Skip a phase only by passing its gate from a blank workspace. Familiarity is not evidence of mastery.

## The North-Star Loop

```mermaid
flowchart LR
    Q["Ask a precise question"] --> D["Derive a prediction"]
    D --> B["Build the smallest baseline"]
    B --> M["Measure and inspect failures"]
    M --> C["Change one thing"]
    C --> E["Explain the evidence"]
    E --> Q

linkStyle default stroke:#888,stroke-width:1.5px;
```

Use the same loop at every level. A beginner asks why a scalar gradient has a certain sign. An advanced researcher asks why an optimization change improves a benchmark. Both should predict, implement, measure, and update their beliefs.

## Non-Negotiable Rules

1. **Produce, then consume.** Spend at least half your study time coding, deriving, testing, measuring, or explaining without notes.
2. **Build the baseline first.** A complicated system without a trusted simple baseline teaches very little.
3. **Change one independent variable.** If data, model, optimizer, and evaluation all change, you cannot attribute the result.
4. **Keep a lab notebook.** Record the question, commit, data version, configuration, seed, hardware, result, and next decision for every meaningful run.
5. **Test tiny cases.** Overfit one batch, compare with a slow reference, inspect shapes, and use numerical checks before spending compute.
6. **Explain at three levels.** Give a one-sentence intuition, a mechanism-level explanation, and an implementation-level explanation.
7. **Publish evidence, including failures.** A clear negative result is more valuable than an unsupported success claim.

## Diagnostic: Can You Test Out?

Attempt these tasks without tutorials or copied code. A task counts only when tests pass and you can explain the trade-offs.

| Task | Pass evidence | If it fails |
|---|---|---|
| Create a reproducible Python CLI | Fresh clone installs, runs, and tests from the README | Phase 0 |
| Derive and implement logistic regression | Gradient check plus comparison with a library baseline | Phase 1 |
| Build reverse-mode scalar autodiff | Shared-node, finite-difference, and framework-parity tests | Phase 2 |
| Train a small decoder-only transformer | Train/validation curves, samples, checkpoint resume, no data leakage | Phase 3 |
| Diagnose an unstable training run | A hypothesis tree and one-variable experiments isolate the cause | Phase 4 |
| Reproduce a paper claim | Baseline, uncertainty, ablation, limitations, and reproducible bundle | Phase 5 |
| Implement one systems optimization | Correctness parity plus latency, throughput, and memory benchmark | Phase 6 |
| Complete an original scoped study | Falsifiable claim, credible evidence, write-up, and released artifact | Phase 7 |

## Curriculum at a Glance

| Phase | Focus | Required artifact | Gate question |
|---|---|---|---|
| 0 | Tools and Python | Tested dataset profiler | Can another person reproduce it unaided? |
| 1 | Math through code | Classical ML mini-library | Do gradients and predictions match independent references? |
| 2 | Neural foundations | Scalar autograd engine + MLP | Can you rebuild and debug backpropagation? |
| 3 | Language models | N-gram -> MLP -> transformer | Can you explain every path from text to loss to sample? |
| 4 | Training rigor | Reproducible training harness | Can you detect leakage, instability, and bad evaluation? |
| 5 | Paper reproduction | Reproduction report | Did you test a claim rather than merely run code? |
| 6 | Scale and systems | Measured optimization | Is it faster under a fair benchmark and still correct? |
| 7 | Original research | Public capstone | What new, bounded claim does the evidence support? |

## Phase 0 — Become Dangerous with the Tools

### Learn

- Shell navigation, search, processes, paths, and exit codes.
- Python modules, functions, data classes, exceptions, type hints, and command-line interfaces.
- Environments, lockfiles, Git diffs, focused commits, tests, and debugging.
- NumPy arrays, shapes, broadcasting, dtypes, indexing, and vectorization.

### Build

Complete the [Engineering Foundations for ML](../coding/python-for-ml/engineering-foundations.md) dataset profiler. Then reproduce five NumPy operations using plain Python loops before using the vectorized versions: dot product, matrix multiplication, mean, variance, and softmax.

### Gate

A new user can clone the project, install it, run it on valid and invalid inputs, and execute the tests without asking you a question. You can explain every file and inspect a failure with a debugger.

### Core reading

- [NumPy Essentials](../coding/python-for-ml/numpy-essentials.md)
- [Pandas Essentials](../coding/python-for-ml/pandas-essentials.md)
- [PyTorch Essentials](../coding/python-for-ml/pytorch-essentials.md)

## Phase 1 — Turn Math into Executable Intuition

### Learn

Study concepts when the next build requires them. Start with vectors and matrices, derivatives and the chain rule, probability, estimation, and information theory. For every important equation, answer four questions: what are the inputs, what shape does each quantity have, what changes when one input increases, and how would you test the implementation?

### Build

Create a small NumPy-only library containing:

1. Linear regression with a closed-form solution and gradient descent.
2. Logistic regression with stable binary cross-entropy.
3. Principal component analysis with centered data and explained variance.
4. K-means with multiple initializations and empty-cluster handling.

For each model, include a slow reference, a gradient or invariant check, comparison with scikit-learn, and one synthetic failure case.

### Gate

From a blank page, derive the logistic-regression gradient and implement it. Explain why a finite-difference check can pass with a bug when the tolerance or test point is poorly chosen. Show one dataset where a model assumption fails.

### Core reading

- [Vectors and Matrices](../math-foundations/linear-algebra/vectors-matrices.md)
- [Derivatives and Gradients](../math-foundations/calculus/derivatives-gradients.md)
- [Probability Fundamentals](../math-foundations/probability-statistics/probability-fundamentals.md)
- [Entropy and KL Divergence](../math-foundations/information-theory/entropy-kl-divergence.md)
- [Implement from Scratch](../coding/index.md#implement-from-scratch)

## Phase 2 — Build Backpropagation, Then Use the Framework

### Learn

Understand computational graphs, reverse-mode differentiation, gradient accumulation, nonlinearities, initialization, normalization, optimization, and the train/evaluation distinction.

### Build

1. Complete the [Autograd Engine from Scratch](../coding/implement-from-scratch/autograd-engine.md).
2. Build an MLP on top of it and overfit tiny classification and regression datasets.
3. Rebuild the same MLP in PyTorch.
4. Compare forward values, parameter gradients, and updates between both versions.

### Required experiments

- Train with a learning rate that is too small, useful, and divergent.
- Compare zero, poor, and appropriate weight initialization.
- Plot activation and gradient distributions across layers.
- Intentionally forget to clear gradients, diagnose the symptom, and document it.

### Gate

Rebuild the scalar engine without a reference. Explain why reverse mode fits a scalar loss with many parameters, why shared graph paths require accumulation, and why a model that cannot overfit one batch should not start a full training run.

### Core reading

- [Computational Graphs](../math-foundations/calculus/computational-graphs.md)
- [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md)
- [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md)
- [Debugging Deep Learning Models](../deep-learning/debugging-dl-models.md)

## Phase 3 — Climb the Language-Model Ladder

Do not jump directly to a large model. Preserve one dataset and evaluation harness while increasing model capacity one step at a time.

### Build in this order

1. **Character counts:** unigram and bigram tables with train/validation negative log-likelihood.
2. **MLP language model:** embeddings, a context window, hidden layers, and sampling.
3. **Tokenizer:** train byte pair encoding (BPE), verify round trips, and inspect compression across text domains.
4. **Attention:** implement masked scaled dot-product and multi-head attention with shape tests.
5. **Decoder block:** residual paths, normalization, feed-forward network, and causal masking.
6. **Mini-GPT:** batching, training, validation, checkpointing, sampling, and resume.

### Required experiments

- Compare character, byte, and BPE tokenization on vocabulary size, sequence length, and failure cases.
- Overfit one batch before training the corpus.
- Compare an n-gram, MLP, and transformer at roughly controlled parameter or compute budgets.
- Remove positional information, one residual path, or causal masking and predict the failure before running.
- Inspect generated samples alongside validation loss; neither alone tells the whole story.

### Gate

Given a batch of token IDs, trace every major tensor shape through embeddings, attention, logits, loss, backward, and sampling. Resume an interrupted checkpoint exactly. Explain why a lower training loss can accompany worse generation or validation behavior.

### Core reading

- [BPE Tokenizer](../coding/genai-from-scratch/bpe-tokenizer.md)
- [Attention Mechanism](../coding/implement-from-scratch/attention-mechanism.md)
- [Transformer Block](../coding/implement-from-scratch/transformer-block.md)
- [Mini-GPT](../coding/genai-from-scratch/mini-gpt.md)
- [Training Loop](../coding/implement-from-scratch/training-loop.md)

## Phase 4 — Make Training Trustworthy

### Learn

Data quality, leakage, batching, initialization, optimizer dynamics, scheduling, mixed precision, checkpointing, evaluation design, error analysis, and reproducibility now matter more than adding another architecture.

### Build

Turn Mini-GPT into a training harness that records:

- Source revision, resolved configuration, data fingerprint, tokenizer version, and environment.
- Random seeds, hardware, parameter count, token count, and estimated compute.
- Training and validation curves, gradient norm, throughput, memory, and checkpoints.
- Qualitative samples from fixed prompts at fixed intervals.
- A final model card with intended use, limitations, and failure slices.

Create a deliberate failure suite: shuffled labels, duplicated validation data, a broken attention mask, excessive learning rate, missing evaluation mode, and checkpoint corruption. Each failure needs an automated signal or a documented diagnostic path.

### Gate

Someone else can reproduce a short run from one command and obtain the expected metric range. Given one broken run, you diagnose it using logged evidence rather than random hyperparameter changes.

### Core reading

- [Training Dynamics](../genai/pretraining/training-dynamics.md)
- [Data Curation](../genai/pretraining/data-curation.md)
- [Mixed Precision](../deep-learning/training-practices/mixed-precision.md)
- [Evaluation-Driven Development](../genai/ai-engineering/evaluation-driven-development.md)
- [Reproducible Experiments](../research-practice/running-experiments.md)

## Phase 5 — Reproduce Before You Invent

### Learn

Read papers as claim-and-evidence structures. Distinguish exact reproduction, approximate reproduction, and extension. Identify the strongest baseline, evaluation protocol, uncertainty, hidden degrees of freedom, and the experiment that would most efficiently falsify the main claim.

### Build

Choose a paper whose central claim fits your compute budget. Reproduce one figure, table row, or qualitative result—not the entire paper. Start with the authors' code if available, then isolate the minimum implementation needed to test the claim.

Your report must contain:

- The claim in one falsifiable sentence.
- What changed from the paper and why.
- Baseline, primary metric, uncertainty, compute, and stopping rule.
- At least one ablation and one failure analysis.
- Original result, your result, and a calibrated conclusion.
- Code, locked environment, configuration, commands, and raw results.

### Gate

A reviewer can distinguish what you observed from what you inferred. They can rerun the key result, audit exclusions, and see negative runs. Your conclusion becomes weaker when the evidence is weak.

### Core reading

- [How to Read a Paper](../research-practice/reading-papers.md)
- [Paper Reproduction and Research Project](../research-practice/research-project.md)
- [Papers to Read](../resources/papers-to-read.md)
- [Benchmark Contamination](../genai/evaluation/benchmark-contamination.md)

## Phase 6 — Learn the Machine Under the Model

### Learn

Profile before optimizing. Understand arithmetic intensity, memory movement, precision, kernels, compilation, batching, model parallelism, and distributed training failure modes. Separate latency, throughput, memory, cost, and quality; “faster” is not one metric.

### Build

Choose one optimization with a CPU or single-GPU path:

- Fused or online softmax.
- Key-value cache for autoregressive decoding.
- Mixed-precision training with loss scaling.
- Quantized linear inference.
- A simple Triton kernel after a correct framework baseline.
- Data-loader and batching optimization for an observed bottleneck.

Benchmark a matrix of representative shapes. Include warm-up, synchronization where needed, repeated trials, hardware and software versions, correctness tolerances, and peak memory. Report cases where the optimization loses.

### Gate

The optimized implementation matches the reference within a justified tolerance and wins on a declared workload under a fair benchmark. You can explain whether the improvement comes from fewer operations, less memory traffic, better parallelism, fusion, or measurement error.

### Core reading

- [GPU Memory Management](../genai/inference-optimization/gpu-memory-management.md)
- [Continuous Batching](../genai/inference-optimization/continuous-batching.md)
- [KV-Cache Optimization](../genai/inference-optimization/kv-cache-optimization.md)
- [Distributed Training](../deep-learning/training-practices/distributed-training.md)
- [Triton Softmax Kernel](../coding/genai-from-scratch/triton-softmax-kernel.md)

## Phase 7 — Run an Original, Scoped Research Project

“Original” does not need to mean a new foundation-model architecture. It can mean a careful answer to an unanswered boundary question: when a method works, when it stops working, which component causes the gain, or how a small method changes under a new constraint.

### Good first questions

- Does a claimed improvement survive equal compute rather than equal steps?
- Which data slice accounts for most of the average gain?
- Does the method still help at smaller model or data scales?
- Can a simpler baseline recover the result?
- Which component matters after controlling for parameter count?
- Does the speedup survive end-to-end measurement rather than a microbenchmark?

### Deliver

Use the [Research Project Blueprint](../research-practice/research-project.md). Release a compact repository, a reproducibility command, raw result tables, a technical report, and a short explanation for a broad audience. Invite critique and record what changed after review.

### Gate

Your artifact supports one bounded claim with an appropriate baseline and honest uncertainty. It is complete enough to criticize, reproduce, and extend. Scope discipline beats a grand unfinished idea.

## Weekly Operating System

### Ten-hour week

| Block | Time | Output |
|---|---:|---|
| Build | 4 h | Working code and tests |
| Foundations | 2 h | Derivation or concept notes tied to the build |
| Experiments | 2 h | Logged runs that answer one question |
| Read | 1 h | One paper claim-evidence map |
| Explain | 1 h | Short write-up, diagram, or recorded walkthrough |

### Twenty-hour week

Double build and experiment time first. More reading is rarely the bottleneck. Protect one half-day for an uninterrupted problem that is difficult enough to expose gaps.

### Session template

```text
Question:
Prediction before running:
Smallest useful test:
Result and uncertainty:
What surprised me:
Next decision:
Commit / run ID:
```

## Compute Lanes

| Lane | Budget | Suitable work |
|---|---|---|
| CPU only | Laptop | Autograd, classical ML, tokenizers, tiny language models, evaluation tools |
| Single modest GPU | Hours, not weeks | Mini-GPT, small fine-tunes, profiling, focused reproductions |
| Rented accelerator | Fixed capped spend | Short scaling sweeps or a paper result after the local pipeline is proven |
| Cluster access | Institution or employer | Distributed systems questions that cannot be answered faithfully at small scale |

Do not rent compute to debug basic correctness. Prove the data path, loss, checkpoint, evaluation, and logging on the smallest configuration first. Set a time and cost cap before every paid run.

## Portfolio: Four Strong Artifacts Beat Forty Notebooks

Aim for one polished artifact from each layer:

1. **Mechanism:** autograd engine or transformer implementation with parity tests.
2. **Training:** end-to-end small language model with reproducible curves and failure analysis.
3. **Systems:** measured optimization with correctness and honest benchmark boundaries.
4. **Research:** reproduction or original scoped study with ablations and a technical report.

Every artifact should answer: What question did you ask? What did you build? What evidence changed your mind? What failed? What can another person reproduce in ten minutes?

## Stop Doing These

- Counting pages, videos, papers, or repository stars as progress.
- Reimplementing the final code while looking at it line by line.
- Training larger models before a small model can overfit a tiny batch.
- Reporting the best seed without the distribution or selection rule.
- Comparing methods with different data, tuning effort, or compute and calling the result causal.
- Building wrappers around APIs as a substitute for understanding model behavior.
- Keeping work private until it feels perfect. Finished, reviewable work improves through criticism.

## Graduation Standard

You are ready to leave the track when you can move independently through the full loop:

- Read an unfamiliar paper and isolate its testable claim.
- Implement or adapt the smallest credible baseline.
- Design a controlled experiment with a budget and stopping rule.
- Debug failures from evidence across data, numerics, model, and systems layers.
- Interpret uncertainty and avoid claims the experiment cannot support.
- Ship reproducible code and explain the work clearly to both engineers and non-specialists.

At that point, another curriculum is unlikely to be the constraint. Pick an important question, join strong collaborators, and keep producing evidence.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What determines when you advance to the next phase?","options":["The number of weeks spent","Finishing every linked page","Passing the artifact-based mastery gate with reproducible evidence","Watching an expert implementation"],"correct":2,"explanation":"The phases use evidence-based gates. A working, tested, explainable artifact demonstrates more than elapsed time or passive completion."},{"question":"Why should a project begin with the smallest credible baseline?","options":["Simple code always gets the best metric","A trusted baseline makes failures diagnosable and improvements attributable","Baselines remove the need for evaluation","Large models cannot train"],"correct":1,"explanation":"A simple trusted baseline anchors the experiment. Without it, you cannot tell whether complexity helped or where a failure entered."},{"question":"What is a strong first original research question?","options":["How can I solve intelligence?","Can a claimed gain survive an equal-compute comparison on a defined task?","Which architecture sounds most futuristic?","How large a model can I rent?"],"correct":1,"explanation":"A bounded question with controlled variables can produce credible evidence within a realistic budget and can expose the boundary of an existing claim."}]'></div>
