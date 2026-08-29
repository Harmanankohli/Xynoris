---
title: Coding for ML and AI
tags:
  - coding
  - "difficulty: intermediate"
last_reviewed: 2026-08
---

# Coding for ML and AI

## TL;DR

This section turns ML knowledge into trustworthy runnable code. It begins with environments, Git, testing, and debugging; continues through from-scratch algorithms and GenAI components; and includes DSA patterns and SQL for interview work.

The goal is not to memorize solutions. The goal is to write correct, readable code while explaining tradeoffs, shapes, complexity, and edge cases.

## Why This Section Matters

ML work asks you to move between data, mathematical mechanisms, tensor programs, experiments, and production code. Interviews compress those same skills into algorithm implementations, tensor and DataFrame manipulation, DSA problems, SQL analysis, and LLM internals such as tokenization, sampling, and KV-cache.

The bar is clean, correct, testable code. In a project, paper reproduction, or interview, strong reasoning looks the same: check shapes, handle edge cases, compare with a reference, vectorize where it matters, and explain complexity without overengineering.

!!! tip "The Most Common Mistake"
    Many learners can explain an algorithm but cannot implement it cleanly from a blank file. Practice until the core loops, shape checks, and tests are automatic.

## What Good Looks Like

| Skill | Interview-Ready Behavior |
|-------|--------------------------|
| Problem setup | Restate inputs, outputs, constraints, and edge cases before coding |
| Implementation | Write small functions with clear names and predictable control flow |
| Numerical code | Track array/tensor shapes and avoid unnecessary Python loops |
| Testing | Run through empty, tiny, normal, and adversarial examples |
| Complexity | State time and space cost, including hidden costs from sorting, matrix ops, or joins |
| Debugging | Inspect intermediate values instead of guessing |

## Self-Assessment

1. **Implement linear regression from scratch using only NumPy — gradient descent, not closed-form.**
   → [Linear Regression from Scratch](implement-from-scratch/linear-regression.md)

2. **Write a BPE tokenizer that can encode and decode text.**
   → [BPE Tokenizer](genai-from-scratch/bpe-tokenizer.md)

3. **Implement top-p (nucleus) sampling given a logits vector.**
   → [Sampling Strategies](genai-from-scratch/sampling-strategies.md)

4. **Write a SQL query using window functions to compute a rolling average.**
   → [Window Functions](sql-for-ml/window-functions.md)

5. **Implement KV-cache for transformer inference.**
   → [KV-Cache](genai-from-scratch/kv-cache.md)

6. **Build reverse-mode autodiff and validate it against finite differences.**
   → [Autograd Engine from Scratch](implement-from-scratch/autograd-engine.md)

7. **Package a Python project so another person can reproduce it from a fresh clone.**
   → [Engineering Foundations for ML](python-for-ml/engineering-foundations.md)

```mermaid
flowchart LR
    ROOT["Coding for ML"]

    subgraph SG0["Python for ML"]
        N0_0["NumPy"]
        N0_1["Pandas"]
        N0_2["PyTorch"]
    end

    subgraph SG1["Implement from Scratch"]
        N1_0["Linear Regression"]
        N1_1["Neural Network"]
        N1_2["Transformer"]
    end

    subgraph SG2["GenAI from Scratch"]
        N2_0["BPE Tokenizer"]
        N2_1["KV-Cache"]
        N2_2["LoRA"]
    end

    subgraph SG3["DSA Patterns"]
        N3_0["Arrays"]
        N3_1["Trees"]
        N3_2["Graphs"]
        N3_3["DP"]
    end

    subgraph SG4["SQL for ML"]
        N4_0["Window Functions"]
        N4_1["Aggregation"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Subsections

### [:material-language-python: Python for ML](python-for-ml/engineering-foundations.md)

Start with the engineering contracts that make experiments reliable, then learn the core libraries: NumPy for numerical computing, Pandas for data manipulation, PyTorch for deep learning, and scikit-learn for classical ML. These pages are practical references for syntax, common patterns, and failure modes.

**Key takeaway:** Know broadcasting, vectorization, groupby/merge, tensor shapes, autograd, and fit/predict/transform conventions. Most ML coding bugs are shape, dtype, indexing, or leakage bugs.

**Pages:**

- [Engineering Foundations](python-for-ml/engineering-foundations.md) — Shell, environments, Git, tests, debugging, profiling, and a first reproducible project
- [NumPy Essentials](python-for-ml/numpy-essentials.md) — Broadcasting, vectorization, common operations
- [Pandas Essentials](python-for-ml/pandas-essentials.md) — DataFrames, groupby, merge, pivot, performance tips
- [PyTorch Essentials](python-for-ml/pytorch-essentials.md) — Tensors, autograd, nn.Module, training loops
- [Scikit-Learn Patterns](python-for-ml/scikit-learn-patterns.md) — Pipelines, transformers, custom estimators

---

### [:material-hammer-wrench: Implement from Scratch](implement-from-scratch/linear-regression.md)

Classic ML algorithms implemented from scratch using only NumPy. Each page connects the objective function to the code path so you can explain why each line exists.

**Key takeaway:** Interviewers test mechanics, not API memory. Implementing backpropagation demonstrates gradient flow; implementing a tree demonstrates splitting criteria; implementing PCA demonstrates the linear algebra behind dimensionality reduction.

**Pages:**

- [Linear Regression](implement-from-scratch/linear-regression.md) — Gradient descent, closed-form, convergence
- [Logistic Regression](implement-from-scratch/logistic-regression.md) — Sigmoid, cross-entropy, binary classification
- [Decision Tree](implement-from-scratch/decision-tree.md) — Information gain, Gini impurity, pruning
- [K-Means](implement-from-scratch/kmeans.md) — Centroid initialization, convergence, K-Means++
- [KNN](implement-from-scratch/knn.md) — Distance metrics, weighted voting, dimensionality effects
- [PCA](implement-from-scratch/pca.md) — Eigenvalue decomposition, explained variance, dimensionality reduction
- [Autograd Engine](implement-from-scratch/autograd-engine.md) — Reverse-mode autodiff, computation graphs, finite differences, and framework parity
- [Neural Network](implement-from-scratch/neural-network.md) — Forward pass, backpropagation, training loop
- [Attention Mechanism](implement-from-scratch/attention-mechanism.md) — Scaled dot-product attention, multi-head
- [Transformer Block](implement-from-scratch/transformer-block.md) — Self-attention + FFN + residual + LayerNorm
- [Training Loop](implement-from-scratch/training-loop.md) — Gradient accumulation, mixed precision, checkpointing

---

### [:material-code-braces: GenAI from Scratch](genai-from-scratch/bpe-tokenizer.md)

LLM-specific implementations that come up in GenAI coding rounds. These exercises test whether you understand the machinery behind model behavior, latency, memory, and output quality.

**Key takeaway:** BPE tokenization, KV-cache, and sampling strategies are high-leverage. They force you to reason about sequences, probability distributions, memory reuse, and generation behavior.

**Pages:**

- [BPE Tokenizer](genai-from-scratch/bpe-tokenizer.md) — Byte-Pair Encoding from scratch, vocabulary building
- [KV-Cache](genai-from-scratch/kv-cache.md) — Key-value cache for autoregressive inference
- [Sampling Strategies](genai-from-scratch/sampling-strategies.md) — Greedy, top-k, top-p, temperature scaling
- [Beam Search](genai-from-scratch/beam-search.md) — Beam search with length normalization
- [RoPE Encoding](genai-from-scratch/rope-encoding.md) — Rotary Position Embedding implementation
- [LoRA Layer](genai-from-scratch/lora-layer.md) — Low-rank adaptation as nn.Module wrapper
- [Vector Search](genai-from-scratch/vector-search.md) — LSH, HNSW, approximate nearest neighbor

---

### [:material-graph: DSA Patterns](dsa-patterns/index.md)

DSA practice organized by pattern, with reusable templates and ML connections. Master the pattern recognition, not individual problem memorization.

**Key takeaway:** Pattern recognition lets you map unfamiliar problems to known solution shapes. The interview skill is choosing the right invariant and explaining why it stays true.

**Pages:**

- [Pattern Overview & Progress Tracker](dsa-patterns/index.md) — Roadmap, quick-start guide, NeetCode 150 tracker
- [Arrays & Hashing](dsa-patterns/arrays-and-hashing/index.md) — Hash maps, frequency counting, grouping (9 problems)
- [Two Pointers](dsa-patterns/two-pointers/index.md) — Converging pointers, sorted arrays (5 problems)
- [Sliding Window](dsa-patterns/sliding-window/index.md) — Fixed and variable window (6 problems)
- [Stack](dsa-patterns/stack/index.md) — Matching, monotonic stack (7 problems)
- [Binary Search](dsa-patterns/binary-search/index.md) — Search space reduction (7 problems)
- [Linked List](dsa-patterns/linked-list/index.md) — Reversal, fast/slow, merge (11 problems)
- [Trees](dsa-patterns/trees/index.md) — DFS, BFS, BST patterns (15 problems)
- [Heap / Priority Queue](dsa-patterns/heap-priority-queue/index.md) — Top-K, streaming (7 problems)
- [Backtracking](dsa-patterns/backtracking/index.md) — Subsets, permutations, combinations (9 problems)
- [Tries](dsa-patterns/tries/trie-patterns.md) — Prefix tree patterns (3 problems)
- [Graphs](dsa-patterns/graphs/index.md) — BFS/DFS, topological sort, union find (13 problems)
- [Advanced Graphs](dsa-patterns/advanced-graphs/index.md) — Dijkstra, MST (6 problems)
- [1-D Dynamic Programming](dsa-patterns/dynamic-programming-1d/index.md) — Linear, string, sequence DP (12 problems)
- [2-D Dynamic Programming](dsa-patterns/dynamic-programming-2d/index.md) — Grid, two-sequence, interval DP (11 problems)
- [Greedy](dsa-patterns/greedy/index.md) — Array, interval, string greedy (8 problems)
- [Intervals](dsa-patterns/intervals/index.md) — Sort + sweep (6 problems)
- [Math & Geometry](dsa-patterns/math-and-geometry/index.md) — Matrix, number theory (8 problems)
- [Bit Manipulation](dsa-patterns/bit-manipulation/index.md) — XOR, shifts, counting bits (7 problems)
- [Pattern Cheat Sheet](dsa-patterns/cheat-sheet/pattern-cheat-sheet.md) — All 18 templates on one page

---

### [:material-database: SQL for ML](sql-for-ml/window-functions.md)

SQL problems typical of ML and data science rounds: window functions for time-series features, aggregation for dataset construction, joins for labels and features, and CASE logic for analysis.

**Key takeaway:** Window functions are the most important SQL concept for ML interviews. They are used to compute time-aware features, deduplicate events, build labels, and analyze model performance.

**Pages:**

- [Window Functions](sql-for-ml/window-functions.md) — ROW_NUMBER, RANK, LAG, LEAD, running aggregates
- [Aggregation Patterns](sql-for-ml/aggregation-patterns.md) — GROUP BY, HAVING, conditional aggregation, pivoting
- [Data Manipulation](sql-for-ml/data-manipulation.md) — JOINs, CTEs, subqueries, CASE WHEN

## Recommended Reading Order

1. **Engineering Foundations** — learn environments, tests, debugging, and reproducible project structure
2. **Python for ML** — build NumPy, Pandas, PyTorch, and scikit-learn fluency
3. **Implement from Scratch** — linear/logistic regression → autograd → neural network → attention → transformer
4. **GenAI from Scratch** — BPE tokenizer → sampling → Mini-GPT → inference optimizations
5. **DSA for ML** — practice problems by pattern when interviews require them
6. **SQL for ML** — window functions first, then aggregation patterns

## Practice Standards

Before an interview loop, you should be able to:

- Solve common medium DSA problems in 25-30 minutes with tests.
- Implement linear regression, logistic regression, K-means, PCA, and a small neural network from scratch.
- Implement scalar autodiff, check it numerically, and explain gradient accumulation and traversal order.
- Write vectorized NumPy/PyTorch code while tracking shapes aloud.
- Implement top-k/top-p sampling and explain how temperature changes outputs.
- Write SQL with joins, CTEs, aggregations, and window functions without searching syntax.

For long-term builder or research growth, use the [Zero-to-Frontier Builder Track](../study-plans/zero-to-frontier.md). It turns these pages into a project ladder with stronger correctness, experiment, and communication gates than interview practice alone.

## Connections to Other Sections

<div class="topic-nav" data-graph='{"current":{"id":"coding","label":"Coding","url":"./"},"related":[{"id":"linreg-scratch","label":"Linear Regression from Scratch","url":"../ml-fundamentals/supervised-learning/linear-regression.md","desc":"Linear Regression"},{"id":"nn-scratch","label":"Neural Network from Scratch","url":"../deep-learning/neural-network-basics/backpropagation.md","desc":"Backpropagation"},{"id":"attention-scratch","label":"Attention Mechanism from Scratch","url":"../deep-learning/architectures/attention-mechanisms.md","desc":"Attention Mechanisms"},{"id":"transformer-scratch","label":"Transformer Block from Scratch","url":"../deep-learning/architectures/transformers.md","desc":"Transformers"},{"id":"bpe-tokenizer","label":"BPE Tokenizer","url":"../genai/llm-internals/tokenization-deep-dive.md","desc":"Tokenization Deep Dive"},{"id":"kv-cache","label":"KV-Cache","url":"../genai/llm-internals/kv-cache.md","desc":"KV-Cache Theory"},{"id":"sampling","label":"Sampling Strategies","url":"../genai/llm-internals/decoding-strategies.md","desc":"Decoding Strategies"},{"id":"lora-layer","label":"LoRA Layer","url":"../nlp/fine-tuning/lora-peft.md","desc":"LoRA &amp; PEFT"},{"id":"vector-search","label":"Vector Search","url":"../genai/rag/vector-databases.md","desc":"Vector Databases"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are coding interviews still heavily weighted in ML role interviews despite their criticism?", "options": ["Coding interviews are cheaper than take-home assignments", "Coding interviews efficiently test problem-solving ability, algorithmic thinking, and code quality in a standardized format - skills that correlate with on-the-job performance even for ML-focused roles", "They are the only way to evaluate candidates", "ML engineers do not need coding skills"], "correct": 1, "explanation": "Despite criticism, coding interviews persist because they: (1) efficiently test problem-solving in 45 minutes in a standardized way across candidates, (2) reveal algorithmic thinking and code quality without domain-specific knowledge, (3) correlate with on-the-job performance - engineers who can solve medium/hard LeetCode problems tend to write better production code and debug faster, and (4) are hard to game compared to ML theory (you cannot fake solving a hard DP problem). Even ML-heavy roles (70% ML, 30% engineering) typically include 1-2 coding rounds because production ML requires strong software engineering."}, {"question": "What is the recommended strategy for ML candidates preparing for coding interviews?", "options": ["Skip coding prep and focus only on ML", "Allocate 30-40% of prep time to coding, focus on high-frequency patterns (sliding window, two pointers, BFS/DFS, DP), and practice until you can solve mediums in 25 minutes consistently", "Only practice easy problems", "Memorize solutions to all LeetCode problems"], "correct": 1, "explanation": "Effective coding prep for ML roles: (1) allocate 30-40% of total prep time (if you have 8 weeks, that is 3 weeks on coding, 5 on ML) - coding rounds can eliminate you before ML depth matters, (2) focus on high-frequency patterns that appear in 80% of interviews (sliding window, two pointers, BFS/DFS, basic DP, hash maps) rather than obscure topics, (3) practice until you can solve mediums in 25 minutes consistently (the bar for most ML roles), and (4) do timed mocks to build speed and confidence. You do not need to solve hards unless targeting Google L5+ or Research Scientist roles."}]'></div>
