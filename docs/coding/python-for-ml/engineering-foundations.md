---
title: Engineering Foundations for ML
tags:
  - coding
  - python
  - tooling
  - reproducibility
  - "difficulty: beginner"
last_reviewed: 2026-08
---

# Engineering Foundations for ML

## TL;DR

Before you train models, learn to create a clean environment, inspect data, test code, use Git, and reproduce a result. These skills feel less glamorous than architecture work, but they determine whether you can trust your experiments. Finish this page by shipping one small command-line project that another person can clone, run, test, and understand.

## The Minimum Working Toolkit

You do not need an elaborate stack. You need a short loop that behaves predictably:

```text
question -> small code change -> automated check -> measured result -> Git commit
```

| Tool | You are ready when you can... |
|---|---|
| Shell | Navigate, search, redirect output, inspect processes, and read exit codes |
| Python | Split code into functions and modules with explicit inputs and outputs |
| Environment | Recreate dependencies from a lockfile in a fresh directory |
| Git | Make focused commits, inspect a diff, create a branch, and resolve a small conflict |
| Tests | Check normal cases, edge cases, failure cases, and numerical tolerances |
| Debugger | Stop at a failing line and inspect shapes, dtypes, values, and stack frames |
| Profiler | Measure before optimizing and identify the actual bottleneck |

## Shell Fluency

The shell is the control surface for experiments. Learn the concepts behind these commands, not just their spelling:

```bash
pwd                         # where am I?
ls -la                      # what is here, including hidden files?
mkdir -p runs/baseline      # create nested directories
cp config.yaml runs/baseline/
mv old_name.py train.py
rg "learning_rate" .        # search text recursively
rg --files -g '*.py'        # list matching files
head -n 5 data/train.csv
tail -f runs/train.log      # follow a running log
wc -l data/train.csv
python -m package.train --help
```

Every command returns an exit code: zero means success and a nonzero value means failure. Automation depends on this contract. A script that prints an error but exits successfully can silently corrupt a pipeline.

!!! warning "Treat paths and data as inputs"
    Do not hide machine-specific absolute paths inside training code. Accept paths through command-line arguments or configuration, validate them at startup, and record the resolved configuration with each run.

## One Environment per Project

An environment isolates dependencies. A lockfile records the exact dependency graph so a future run does not silently use a different library version.

```bash
uv sync
uv run python -c "import sys; print(sys.executable)"
uv run python -m pytest
```

Keep project dependencies separate from globally installed packages. Never make “works on my machine” the acceptance test: create a fresh environment and run the documented setup once before publishing.

## Python as an Engineering Language

ML code becomes easier to debug when data crosses explicit boundaries. Prefer a small pure function over a notebook cell that reads hidden global state.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class BatchStats:
    rows: int
    mean: float
    minimum: float
    maximum: float


def summarize(values: list[float]) -> BatchStats:
    if not values:
        raise ValueError("values must not be empty")
    return BatchStats(
        rows=len(values),
        mean=sum(values) / len(values),
        minimum=min(values),
        maximum=max(values),
    )
```

This function makes its contract visible: it accepts numbers, rejects an empty input, returns a named result, and does not mutate external state. Type hints do not replace tests, but they make assumptions reviewable.

Use notebooks for exploration and visualization. Move reusable loading, transformation, model, and evaluation logic into importable modules. A useful rule is: if a notebook cell must run in a particular hidden order, it is not yet reproducible.

## Test the Invariants

Example-based tests check known cases. Invariant tests check facts that should remain true across many inputs.

```python
import pytest

from project.stats import summarize


def test_summarize_known_values() -> None:
    stats = summarize([1.0, 2.0, 6.0])
    assert stats.rows == 3
    assert stats.mean == pytest.approx(3.0)
    assert stats.minimum <= stats.mean <= stats.maximum


def test_summarize_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        summarize([])
```

For numerical code, test shapes, dtypes, finiteness, determinism under a fixed seed, and agreement with a slow reference implementation. Use tolerances rather than exact equality for floating-point results.

## Debug by Reducing the Problem

When a training run fails, resist changing five hyperparameters at once. Reduce the failure until one violated assumption remains.

1. Reproduce it with one command.
2. Shrink the data to one batch, then one example.
3. Print or assert shapes, dtypes, ranges, missing values, and device placement.
4. Overfit a tiny dataset. If the model cannot memorize ten examples, the pipeline has a bug or lacks capacity.
5. Replace complex components with known baselines.
6. Change one variable and record the result.

Useful assertions fail near the cause:

```python
assert features.ndim == 2
assert len(features) == len(targets)
assert features.isfinite().all()
assert targets.min() >= 0
assert targets.max() < num_classes
```

## Measure Before You Optimize

Wall-clock time is evidence; intuition about speed is only a hypothesis. Benchmark after a warm-up, repeat measurements, and report the environment. For GPU work, remember that operations may run asynchronously, so naive timers can lie.

Start with algorithmic improvements and unnecessary work. Then inspect data loading, vectorization, memory transfers, precision, and kernel behavior. A faster function that changes the answer is a bug, not an optimization.

## Your First Deliverable

Build a small dataset profiler. Given a CSV file, it should report row count, inferred column types, missing-value rates, numeric summaries, and duplicate rows.

```text
dataset-profiler/
├── README.md
├── pyproject.toml
├── uv.lock
├── src/dataset_profiler/
│   ├── __init__.py
│   └── cli.py
└── tests/
    └── test_cli.py
```

### Definition of done

- `--help` explains every argument and gives an example.
- A fresh checkout installs and runs using only the README.
- Tests cover an empty file, missing values, quoted commas, and mixed types.
- The program returns a nonzero exit code for an unreadable or invalid input.
- Output stays deterministic so it can be compared in continuous integration.
- The README records one limitation and the next improvement you would make.

Do not add a web interface or distributed execution. The learning objective is a trustworthy local tool, not feature count.

## Common Failure Modes

- **Committing data, credentials, environments, or model weights:** ignore generated artifacts and document how to obtain them.
- **Running a file instead of a module:** `python -m package.module` makes imports behave consistently from the project root.
- **No seed or only a seed:** a seed helps reproducibility, but hardware, nondeterministic kernels, library versions, and data order also matter.
- **Catching every exception:** broad exception handlers erase useful stack traces. Catch only errors you can handle meaningfully.
- **Optimizing from anecdotes:** profile representative workloads and preserve a correctness test beside every optimization.

## Mastery Gate

Ask another person to clone the project into a clean directory and follow the README without help. You pass when they can install it, run it, trigger a useful error, execute the tests, and explain the module boundaries. Their confusion is a documentation or interface bug.

## Connections

- **Next:** [NumPy Essentials](numpy-essentials.md) — vectorized numerical work
- **Next:** [PyTorch Essentials](pytorch-essentials.md) — tensors, modules, and automatic differentiation
- **Practice:** [Autograd Engine from Scratch](../implement-from-scratch/autograd-engine.md) — test a small differentiation system end to end
- **Track:** [Zero-to-Frontier Builder Track](../../study-plans/zero-to-frontier.md) — turn the toolkit into a staged curriculum
- **Research:** [Reproducible Experiments](../../research-practice/running-experiments.md) — carry these contracts into model research

## Knowledge Check

<div class="quiz" data-questions='[{"question":"Why should reusable notebook logic move into modules?","options":["Modules always run faster","Modules make inputs, imports, tests, and execution order explicit instead of relying on hidden notebook state","Notebooks cannot import libraries","Git cannot track notebooks"],"correct":1,"explanation":"Importable modules expose dependencies and contracts, can be tested independently, and do not rely on cells having run in a hidden order."},{"question":"What is the best first response when a training pipeline fails?","options":["Increase the model size","Change several hyperparameters","Reduce the failure to a tiny reproducible case and inspect violated invariants","Rewrite the project"],"correct":2,"explanation":"A small reproducible failure lets you inspect shapes, values, and assumptions near the cause. Multiple simultaneous changes destroy diagnostic information."},{"question":"What does a lockfile contribute to reproducibility?","options":["It stores the dataset","It records the resolved dependency versions used by the project","It guarantees identical GPU kernels","It replaces tests"],"correct":1,"explanation":"A lockfile pins the resolved software dependency graph. Full reproducibility also requires data, configuration, code, and environment provenance."}]'></div>
