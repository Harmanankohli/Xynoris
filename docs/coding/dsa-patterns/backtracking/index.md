---
title: Backtracking
tags:
  - coding
  - dsa
  - backtracking
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Backtracking

## TL;DR

Systematically explore all possibilities by making choices, recursing, and undoing choices that don't lead to a solution. The key optimization is **pruning** — stop exploring branches early when they can't lead to valid solutions.

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Generate All<br>Combinations?"} -->|Yes| Sub["Use Subsets Pattern<br>Include/Exclude"]
    Q -->|No| Perm{"Generate All<br>Orderings?"}
    Perm -->|Yes| PermPat["Use Permutations<br>Swap / Visited Set"]
    Perm -->|No| Con{"Constraint<br>Satisfaction?"}
    Con -->|Yes| Bt["Backtrack with Pruning"]
    Con -->|No| DP{"Optimal Substructure?"}
    DP -->|Yes| DPUse["Use DP Instead"]
    DP -->|No| Brute["Brute Force<br>or Other Pattern"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| "Generate all combinations/permutations/subsets" | Backtracking |
| "Find all paths" | Backtracking with path tracking |
| Constraint satisfaction (N-Queens, Sudoku) | Backtracking with pruning |

## Template

```python
def backtrack(candidates, path, result):
    if is_solution(path):
        result.append(path[:])  # copy path
        return
    for candidate in candidates:
        if is_valid(candidate, path):
            path.append(candidate)
            backtrack(next_candidates, path, result)
            path.pop()  # undo choice
```

## Three Types

| Type | Description | Example |
|---|---|---|
| **Subsets** | Include/exclude each element | Power set |
| **Combinations** | Choose k from n | Combination Sum |
| **Permutations** | All orderings | Permutations |

## Complexity

- **Subsets:** O(n · 2^n) — 2^n subsets, each up to n elements
- **Permutations:** O(n · n!) — n! permutations, each n elements
- **Combinations:** O(n · C(n,k)) — depends on k

## Pruning

Stop exploring a branch when:
- The partial sum exceeds the target
- A constraint is violated
- Remaining elements can't complete the solution

Pruning converts exponential brute force into practical algorithms for moderate input sizes.

## Common Mistakes

- **Not copying path:** `result.append(path)` stores a reference — use `path[:]` or `list(path)`
- **Forgetting to undo:** Every `path.append` must have a matching `path.pop`
- **Duplicate handling:** Sort input and skip duplicates at the same recursion level

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When is backtracking the right approach versus DP or greedy?", "options": ["Backtracking is always slower", "Use backtracking when you need to explore all possible solutions (permutations, subsets, combinations) or when constraints make greedy/DP infeasible - backtracking systematically tries options and backtracks on failure", "DP always works better", "Backtracking is never needed"], "correct": 1, "explanation": "Backtracking is ideal for: (1) enumeration problems - generate all permutations, all subsets, all combinations (no single optimal solution, need all solutions), (2) constraint satisfaction - N-queens, Sudoku solver (check if any valid solution exists), (3) when greedy fails - problems where locally optimal choices do not lead to global optimum and DP state space is too large. Backtracking is exhaustive search with pruning - try an option, recursively explore, if it fails backtrack and try another. Time is often exponential but unavoidable when you truly need to explore all possibilities."}]'></div>

<div class="flashcard-deck" data-deck-id="backtracking" data-cards='[
  {"front": "What is the core backtracking pattern?", "back": "Make a choice, recurse, undo the choice (backtrack). For each candidate: if valid, add to path, recurse, remove from path. Record solution when base case is reached. The undo step distinguishes backtracking from plain recursion."},
  {"front": "What are the three main types of backtracking enumeration problems?", "back": "Subsets (include/exclude each element, 2^n), Permutations (all orderings, n!), Combinations (choose k from n, C(n,k)). Each has a distinct recursive pattern for selecting elements."},
  {"front": "What is pruning in backtracking and why is it important?", "back": "Stopping exploration of a branch early when it cannot lead to a valid solution. Examples: stop when partial sum exceeds target, when a constraint is violated, or when remaining elements cannot complete the solution. Pruning makes exponential algorithms practical."},
  {"front": "How do you handle duplicate elements in backtracking?", "back": "Sort input first, then skip duplicates at the same recursion level: if i > start and nums[i] == nums[i-1]: continue. This prevents duplicate subsets while still allowing the same value at deeper levels."},
  {"front": "What is the most common backtracking bug?", "back": "Not copying the path when adding to results. Use path[:] or list(path) instead of path to avoid storing a reference that will be mutated by later backtracking calls."}
]'></div>
