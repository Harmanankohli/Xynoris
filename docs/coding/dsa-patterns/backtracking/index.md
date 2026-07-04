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
