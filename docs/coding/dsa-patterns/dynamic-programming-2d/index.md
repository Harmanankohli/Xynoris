---
title: 2-D Dynamic Programming
tags:
  - coding
  - dsa
  - dynamic-programming
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# 2-D Dynamic Programming

## TL;DR

State depends on two dimensions — two strings, a grid, or an interval. Three common types: **grid DP**, **two-sequence DP**, and **interval DP**.

## Three Types

### Grid DP

`dp[i][j]` = answer for grid position (i, j). Fill row by row or column by column.

```python
dp = [[0] * cols for _ in range(rows)]
for i in range(rows):
    for j in range(cols):
        dp[i][j] = combine(dp[i-1][j], dp[i][j-1])
```

### Two-Sequence DP

`dp[i][j]` = answer for `s1[0..i]` and `s2[0..j]`.

```python
dp = [[0] * (len(s2) + 1) for _ in range(len(s1) + 1)]
for i in range(1, len(s1) + 1):
    for j in range(1, len(s2) + 1):
        if s1[i-1] == s2[j-1]:
            dp[i][j] = dp[i-1][j-1] + 1
        else:
            dp[i][j] = max(dp[i-1][j], dp[i][j-1])
```

### Interval DP

`dp[i][j]` = answer for subarray/substring `s[i..j]`. Fill by increasing interval length.

## Space Optimization

If `dp[i][j]` depends only on `dp[i-1][...]`, use a 1D rolling array:

```python
prev = [0] * (cols + 1)
for i in range(rows + 1):
    curr = [0] * (cols + 1)
    for j in range(cols + 1):
        curr[j] = ...
    prev = curr
```

## Tips

- **Draw the table** for small examples — it reveals the fill direction and dependencies
- **Start with recursion + memoization**, convert to bottom-up if needed
- **Base cases fill the first row and column** — verify with examples

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When do DP problems require 2D state space versus 1D?", "options": ["2D is always better", "Use 2D DP when the state depends on two indices (two strings, grid position, two sequences) or two parameters (knapsack: item index + remaining capacity)", "1D is always sufficient", "2D DP is rare"], "correct": 1, "explanation": "2D DP is needed when: (1) comparing two sequences - longest common subsequence needs dp[i][j] for s1[0...i] and s2[0...j], (2) grid problems - unique paths needs dp[i][j] for position (i,j), (3) two parameters - knapsack needs dp[i][capacity] for considering first i items with capacity limit, (4) interval problems - sometimes dp[i][j] represents solution for substring s[i...j]. 1D DP has one state variable (index, step); 2D has two (two indices, or index + constraint). If the problem mentions two strings, grids, or resource constraints, think 2D DP."}]'></div>

<div class="flashcard-deck" data-deck-id="dynamic-programming-2d-index" data-cards='[{"front": "What are the three main types of 2D DP?", "back": "Grid DP (dp[i][j] for position), two-sequence DP (dp[i][j] for strings A[0..i] and B[0..j]), and interval DP (dp[i][j] for substring s[i..j]). Each has distinct fill patterns."}, {"front": "How do you space-optimize 2D DP with a 1D rolling array?", "back": "When dp[i][j] only depends on dp[i-1][...] (previous row), replace the full 2D table with a single 1D array updated row by row. Maintain prev for the previous row and curr for the current row."}, {"front": "What is the general strategy for solving any 2D DP problem?", "back": "Draw the table for small examples to reveal fill direction and dependencies. Start with recursion + memoization, then convert to bottom-up tabulation. Verify base cases (first row and column) carefully."}, {"front": "What signals indicate a problem needs 2D DP vs 1D DP?", "back": "Two strings being compared, grid traversal, or two parameters (item index + remaining capacity). If state depends on two independent variables, it likely needs 2D DP."}, {"front": "What is the interval DP fill pattern?", "back": "Fill by increasing interval length (gap), not by increasing i or j. The shortest substrings are computed first because longer substrings depend on shorter ones. Outer loop = length, inner loop = start."}]'></div>
