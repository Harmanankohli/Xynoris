---
title: Subsets & Combinations
tags:
  - coding
  - dsa
  - backtracking
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Subsets & Combinations

???+ eli5 "🧸 Explain Like I'm 5"
    Subsets and combinations are like deciding which toppings to put on a pizza. For subsets, you either include each topping or you don't — you explore every possible yes/no choice. For combinations, you pick exactly k toppings without repeating any. The code builds a tree of decisions: at each step it either includes the next item and recurses, or skips it and recurses. No loops through all possibilities — just a smart recursive branching.

## Algorithm Flow

```mermaid
flowchart TD
    Start["idx=0, path=[]"] --> Decision{"Include nums[idx]?"}
    Decision -->|Yes| Add["path + nums[idx]"]
    Decision -->|No| Skip["Skip"]
    Add --> Recurse["Recurse idx+1"]
    Skip --> Recurse
    Recurse --> Done{"idx == len(nums)?"}
    Done -->|Yes| Save["Save path copy"]
    Done -->|No| Decision

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Subsets (Medium)

**Problem:** Return all possible subsets (the power set) of a set of distinct integers.

```python
def subsets(nums: list[int]) -> list[list[int]]:
    result = []

    def backtrack(start: int, path: list[int]) -> None:
        result.append(path[:])
        for i in range(start, len(nums)):
            path.append(nums[i])
            backtrack(i + 1, path)
            path.pop()

    backtrack(0, [])
    return result
```

**Time:** O(n · 2^n) | **Space:** O(n) recursion depth

**Key insight:** At each position, we either include or exclude the element. `start` ensures we only consider elements after the current position (avoids duplicates).

---

## 2. Subsets II (Medium)

**Problem:** Return all unique subsets of an array that may contain duplicates.

```python
def subsets_with_dup(nums: list[int]) -> list[list[int]]:
    nums.sort()
    result = []

    def backtrack(start: int, path: list[int]) -> None:
        result.append(path[:])
        for i in range(start, len(nums)):
            # Skip duplicates at the same level
            if i > start and nums[i] == nums[i - 1]:
                continue
            path.append(nums[i])
            backtrack(i + 1, path)
            path.pop()

    backtrack(0, [])
    return result
```

**Time:** O(n · 2^n) | **Space:** O(n)

**Key technique:** Sort first, then skip duplicates with `if i > start and nums[i] == nums[i-1]`. The `i > start` condition ensures we still use duplicates at deeper levels (just not at the same level).

---

## 3. Combination Sum (Medium)

**Problem:** Find all unique combinations that sum to target. Each element can be used unlimited times.

```python
def combination_sum(candidates: list[int], target: int) -> list[list[int]]:
    result = []

    def backtrack(start: int, path: list[int], remaining: int) -> None:
        if remaining == 0:
            result.append(path[:])
            return
        for i in range(start, len(candidates)):
            if candidates[i] > remaining:
                break  # pruning: sorted, so all later candidates are too large
            path.append(candidates[i])
            backtrack(i, path, remaining - candidates[i])  # i, not i+1 (reuse allowed)
            path.pop()

    candidates.sort()
    backtrack(0, [], target)
    return result
```

**Time:** O(n^(target/min)) | **Space:** O(target/min) recursion depth

**Key difference from Subsets:** `start = i` (not `i+1`) allows reusing the same element.

---

## 4. Combination Sum II (Medium)

**Problem:** Find unique combinations summing to target. Each element used at most once. Input may contain duplicates.

```python
def combination_sum2(candidates: list[int], target: int) -> list[list[int]]:
    candidates.sort()
    result = []

    def backtrack(start: int, path: list[int], remaining: int) -> None:
        if remaining == 0:
            result.append(path[:])
            return
        for i in range(start, len(candidates)):
            if candidates[i] > remaining:
                break
            if i > start and candidates[i] == candidates[i - 1]:
                continue  # skip duplicates
            path.append(candidates[i])
            backtrack(i + 1, path, remaining - candidates[i])  # i+1 (no reuse)
            path.pop()

    backtrack(0, [], target)
    return result
```

**Time:** O(2^n) | **Space:** O(n)

**Key differences from Combination Sum:** `i+1` (no reuse) and duplicate skipping.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core backtracking pattern for generating subsets and combinations?", "options": ["Use DP", "At each element, make a binary choice: include it in the current subset or skip it - recurse with this choice, then backtrack by undoing it and trying the other option", "Iteration is always better", "Greedy generates subsets"], "correct": 1, "explanation": "Subsets/combinations backtracking: (1) for each element, make a choice - include or exclude, (2) recurse with the choice added to current path, (3) when reaching the end (base case), add current path to results, (4) backtrack by removing the choice and trying the next option. Template: `def backtrack(start, path): result.append(path[:]); for i in range(start, n): path.append(nums[i]); backtrack(i+1, path); path.pop()`. This generates all 2ⁿ subsets or C(n,k) combinations. The pattern: choose → explore → unchoose (backtrack)."}]'></div>

<div class="flashcard-deck" data-deck-id="subsets-and-combinations" data-cards='[
  {"front": "How do you generate all subsets using backtracking?", "back": "Use a start index and a path. At each step, add current path to results. For i from start to n-1: add nums[i] to path, recurse with i+1, then pop. The start parameter ensures elements are considered in forward order only."},
  {"front": "How does subset backtracking differ from permutation backtracking?", "back": "Subsets use a start index that only moves forward, ensuring each element is considered at most once per path. Permutations track used elements and can reuse any remaining element, producing all orderings."},
  {"front": "How do you handle duplicates in subset generation?", "back": "Sort input first. In the loop at each level, skip duplicates: if i > start and nums[i] == nums[i-1]: continue. This allows duplicates at different depths but not at the same recursion level."},
  {"front": "How does Combination Sum differ from the basic Subsets pattern?", "back": "Combination Sum allows reusing the same element multiple times, so recursion passes i (not i+1). It also prunes when the candidate exceeds the remaining target. Subsets use i+1 to prevent reuse."},
  {"front": "What is the key difference between Combination Sum and Combination Sum II?", "back": "Combination Sum reuses elements (pass i, not i+1). Combination Sum II uses each element at most once (pass i+1) and skips duplicates at the same level to prevent duplicate combinations."}
]'></div>
