---
title: Coding for ML Interviews
tags:
  - coding
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Coding for ML Interviews

## TL;DR

Python libraries, implement-from-scratch challenges, data structures & algorithms for ML, and SQL — everything you need to ace the coding rounds of ML interviews. This section bridges the gap between "I understand the theory" and "I can write the code."

## Why This Section Matters

ML coding interviews are different from generic software engineering interviews. You'll be asked to implement algorithms from scratch (no sklearn), optimize data pipelines (pandas/numpy), solve ML-flavored DSA problems, and write SQL for data analysis. The bar is clean, correct, efficient code — not just pseudocode.

!!! tip "The Most Common Mistake"
    Candidates who ace theory questions but fumble the coding round. Interviewers want to see you write real, runnable Python — not whiteboard pseudocode. Practice implementing algorithms from scratch until the code flows naturally.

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

### [:material-language-python: Python for ML](python-for-ml/numpy-essentials.md)

The four libraries that power 90% of ML work: NumPy for numerical computing, Pandas for data manipulation, PyTorch for deep learning, and scikit-learn for classical ML. Cheat-sheet style — function signatures, common patterns, and gotchas.

**Key takeaway:** Know NumPy broadcasting rules, Pandas groupby/merge patterns, PyTorch tensor operations and autograd, and scikit-learn's fit/predict/transform API. These come up in every coding round.

**Pages:**

- [NumPy Essentials](python-for-ml/numpy-essentials.md) — Broadcasting, vectorization, common operations
- [Pandas Essentials](python-for-ml/pandas-essentials.md) — DataFrames, groupby, merge, pivot, performance tips
- [PyTorch Essentials](python-for-ml/pytorch-essentials.md) — Tensors, autograd, nn.Module, training loops
- [Scikit-Learn Patterns](python-for-ml/scikit-learn-patterns.md) — Pipelines, transformers, custom estimators

---

### [:material-hammer-wrench: Implement from Scratch](implement-from-scratch/linear-regression.md)

Classic ML algorithms implemented from scratch using only NumPy. Each page includes clean code, step-by-step explanation, complexity analysis, and "what the interviewer is testing."

**Key takeaway:** Interviewers test whether you understand the *mechanics* — not just the API call. Implementing backpropagation by hand proves you understand how gradients flow. Implementing a decision tree proves you understand information gain.

**Pages:**

- [Linear Regression](implement-from-scratch/linear-regression.md) — Gradient descent, closed-form, convergence
- [Logistic Regression](implement-from-scratch/logistic-regression.md) — Sigmoid, cross-entropy, binary classification
- [Decision Tree](implement-from-scratch/decision-tree.md) — Information gain, Gini impurity, pruning
- [K-Means](implement-from-scratch/kmeans.md) — Centroid initialization, convergence, K-Means++
- [KNN](implement-from-scratch/knn.md) — Distance metrics, weighted voting, dimensionality effects
- [PCA](implement-from-scratch/pca.md) — Eigenvalue decomposition, explained variance, dimensionality reduction
- [Neural Network](implement-from-scratch/neural-network.md) — Forward pass, backpropagation, training loop
- [Attention Mechanism](implement-from-scratch/attention-mechanism.md) — Scaled dot-product attention, multi-head
- [Transformer Block](implement-from-scratch/transformer-block.md) — Self-attention + FFN + residual + LayerNorm
- [Training Loop](implement-from-scratch/training-loop.md) — Gradient accumulation, mixed precision, checkpointing

---

### [:material-code-braces: GenAI from Scratch](genai-from-scratch/bpe-tokenizer.md)

LLM-specific implementations that come up in GenAI coding rounds. These are distinct from classic ML implementations — they test your understanding of how LLMs actually work under the hood.

**Key takeaway:** BPE tokenization, KV-cache, and sampling strategies are the most frequently asked GenAI coding problems. If you can implement these three, you'll handle most GenAI coding interviews.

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

Comprehensive DSA resource organized by pattern — 18 pattern categories, 150 curated NeetCode problems, reusable code templates, and ML connections. Master the patterns, not individual problems.

**Key takeaway:** Recognizing patterns lets you map unfamiliar problems to known solutions. Each pattern has a reusable template that handles 80%+ of problems in that category.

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

SQL problems typical of ML data science rounds — window functions for time-series features, aggregation patterns for dataset construction, and data manipulation for feature engineering.

**Key takeaway:** Window functions (ROW_NUMBER, RANK, LAG, LEAD, running aggregates) are the most important SQL concept for ML interviews. They're used to compute features over time, build training datasets, and analyze model performance.

**Pages:**

- [Window Functions](sql-for-ml/window-functions.md) — ROW_NUMBER, RANK, LAG, LEAD, running aggregates
- [Aggregation Patterns](sql-for-ml/aggregation-patterns.md) — GROUP BY, HAVING, conditional aggregation, pivoting
- [Data Manipulation](sql-for-ml/data-manipulation.md) — JOINs, CTEs, subqueries, CASE WHEN

## Recommended Reading Order

1. **Python for ML** — refresh library knowledge (reference as needed)
2. **Implement from Scratch** — start with linear/logistic regression, then trees, then neural nets
3. **GenAI from Scratch** — BPE tokenizer → KV-cache → sampling strategies
4. **DSA for ML** — practice problems by pattern
5. **SQL for ML** — window functions first, then aggregation patterns

## Connections to Other Sections

<div class="topic-nav" data-graph='{"current":{"id":"coding","label":"Coding","url":"./"},"related":[{"id":"linreg-scratch","label":"Linear Regression from Scratch","url":"../ml-fundamentals/supervised-learning/linear-regression.md","desc":"Linear Regression"},{"id":"nn-scratch","label":"Neural Network from Scratch","url":"../deep-learning/neural-network-basics/backpropagation.md","desc":"Backpropagation"},{"id":"attention-scratch","label":"Attention Mechanism from Scratch","url":"../deep-learning/architectures/attention-mechanisms.md","desc":"Attention Mechanisms"},{"id":"transformer-scratch","label":"Transformer Block from Scratch","url":"../deep-learning/architectures/transformers.md","desc":"Transformers"},{"id":"bpe-tokenizer","label":"BPE Tokenizer","url":"../genai/llm-internals/tokenization-deep-dive.md","desc":"Tokenization Deep Dive"},{"id":"kv-cache","label":"KV-Cache","url":"../genai/llm-internals/kv-cache.md","desc":"KV-Cache Theory"},{"id":"sampling","label":"Sampling Strategies","url":"../genai/llm-internals/decoding-strategies.md","desc":"Decoding Strategies"},{"id":"lora-layer","label":"LoRA Layer","url":"../nlp/fine-tuning/lora-peft.md","desc":"LoRA &amp; PEFT"},{"id":"vector-search","label":"Vector Search","url":"../genai/rag/vector-databases.md","desc":"Vector Databases"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are coding interviews still heavily weighted in ML role interviews despite their criticism?", "options": ["Companies enjoy making candidates suffer", "Coding interviews efficiently test problem-solving ability, algorithmic thinking, and code quality in a standardized format - skills that correlate with on-the-job performance even for ML-focused roles", "They are the only way to evaluate candidates", "ML engineers do not need coding skills"], "correct": 1, "explanation": "Despite criticism, coding interviews persist because they: (1) efficiently test problem-solving in 45 minutes in a standardized way across candidates, (2) reveal algorithmic thinking and code quality without domain-specific knowledge, (3) correlate with on-the-job performance - engineers who can solve medium/hard LeetCode problems tend to write better production code and debug faster, and (4) are hard to game compared to ML theory (you cannot fake solving a hard DP problem). Even ML-heavy roles (70% ML, 30% engineering) typically include 1-2 coding rounds because production ML requires strong software engineering."}, {"question": "What is the recommended strategy for ML candidates preparing for coding interviews?", "options": ["Skip coding prep and focus only on ML", "Allocate 30-40% of prep time to coding, focus on high-frequency patterns (sliding window, two pointers, BFS/DFS, DP), and practice until you can solve mediums in 25 minutes consistently", "Only practice easy problems", "Memorize solutions to all LeetCode problems"], "correct": 1, "explanation": "Effective coding prep for ML roles: (1) allocate 30-40% of total prep time (if you have 8 weeks, that is 3 weeks on coding, 5 on ML) - coding rounds can eliminate you before ML depth matters, (2) focus on high-frequency patterns that appear in 80% of interviews (sliding window, two pointers, BFS/DFS, basic DP, hash maps) rather than obscure topics, (3) practice until you can solve mediums in 25 minutes consistently (the bar for most ML roles), and (4) do timed mocks to build speed and confidence. You do not need to solve hards unless targeting Google L5+ or Research Scientist roles."}]'></div>
