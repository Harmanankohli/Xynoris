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

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Two Independent<br>State Dimensions?"} -->|No| OneD["Use 1D DP"]
    Q -->|Yes| Type{"Problem Structure?"}
    Type -->|Grid| Grid["Grid DP: dp[i][j]
Row/Col Fill"]
    Type -->|Two Strings| Seq["Two-Sequence DP: dp[i][j]
Compare Prefixes"]
    Type -->|Subarray| Int["Interval DP: dp[i][j]
Fill by Length"]
    Type -->|Item+Capacity| KS["Knapsack: dp[i][cap]
Include/Exclude"]
    Grid --> Opt{"Space<br>Optimize?"}
    Seq --> Opt
    Int --> Opt
    KS --> Opt
    Opt -->|Yes| Roll["Use 1D Rolling Array"]
    Opt -->|No| Table["Keep 2D Table"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

<div class="quiz" data-questions='[{"question": "When do DP problems require 2D state space versus 1D?", "options": ["2D is always better", "Use 2D DP when the state depends on two indices (two strings, grid position, two sequences) or two parameters (knapsack: item index + remaining capacity)", "1D is always sufficient", "2D DP is rare"],     "correct": 1, "explanation": "2D DP is needed when: (1) comparing two sequences - longest common subsequence needs dp[i][j] for s1[0...i] and s2[0...j], (2) grid problems - unique paths needs dp[i][j] for position (i,j), (3) two parameters - knapsack needs dp[i][capacity] for considering first i items with capacity limit, (4) interval problems - sometimes dp[i][j] represents solution for substring s[i...j]. 1D DP has one state variable (index, step); 2D has two (two indices, or index + constraint). If the problem mentions two strings, grids, or resource constraints, think 2D DP."}]'></div>

<div class="flashcard-deck" data-deck-id="dynamic-programming-2d" data-cards='[
  {"front": "What three categories define 2D DP problems?", "back": "Grid DP (position on a grid), two-sequence DP (comparing two strings/arrays), and interval DP (subarray/substring s[i..j])."},
  {"front": "When can you reduce 2D DP space to 1D rolling array?", "back": "When dp[i][j] depends only on dp[i-1][...] (previous row), store just the previous row and compute current row sequentially."},
  {"front": "What is the standard grid DP recurrence pattern?", "back": "dp[i][j] = f(dp[i-1][j], dp[i][j-1]) — reach cell (i,j) from above or left. Fill row-by-row or column-by-column."},
  {"front": "What is the interval DP fill order?", "back": "Fill by increasing interval length — solve all substrings of length 1, then 2, then 3, etc. dp[i][j] depends on dp[i+1][j-1] or other subranges."},
  {"front": "What signals 2D DP vs 1D DP from problem phrasing?", "back": "Two indices in the question (two strings, grid coordinates, item index + capacity) or a resource constraint (capacity, weight limit) alongside an index."}
]'></div>
