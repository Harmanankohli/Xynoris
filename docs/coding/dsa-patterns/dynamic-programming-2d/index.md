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
