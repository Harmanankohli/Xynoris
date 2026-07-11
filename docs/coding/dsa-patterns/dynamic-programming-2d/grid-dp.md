---
title: Grid DP
tags:
  - coding
  - dsa
  - dynamic-programming
  - grid
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Grid DP

???+ eli5 "🧸 Explain Like I'm 5"
    Grid DP fills a table where each cell holds the answer for a subproblem at that position. "Unique Paths" asks how many ways a robot can walk from the top-left to the bottom-right of a grid. The robot can only move right or down, so the number of ways to reach any cell is just the sum of ways to reach the cell above it and the cell to its left. Fill the table from top-left to bottom-right, and the answer lands in the bottom-right cell.

## 1. Unique Paths (Medium)

**Problem:** Count paths from top-left to bottom-right in a grid, moving only right or down.

**Recurrence:** `dp[i][j] = dp[i-1][j] + dp[i][j-1]`

```python
def unique_paths(m: int, n: int) -> int:
    dp = [1] * n
    for _ in range(1, m):
        for j in range(1, n):
            dp[j] += dp[j - 1]
    return dp[n - 1]
```

**Time:** O(m·n) | **Space:** O(n) with 1D rolling

**Alternative:** Combinatorics — `C(m+n-2, m-1)` (choose which steps go down).

---

## 2. Longest Increasing Path in a Matrix (Hard)

**Problem:** Find the length of the longest strictly increasing path in a matrix.

**Approach:** DFS with memoization — `dp[i][j]` = longest path starting at (i, j).

```python
def longest_increasing_path(matrix: list[list[int]]) -> int:
    rows, cols = len(matrix), len(matrix[0])
    memo = {}

    def dfs(r: int, c: int) -> int:
        if (r, c) in memo:
            return memo[(r, c)]
        best = 1
        for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and matrix[nr][nc] > matrix[r][c]:
                best = max(best, 1 + dfs(nr, nc))
        memo[(r, c)] = best
        return best

    return max(dfs(r, c) for r in range(rows) for c in range(cols))
```

**Time:** O(m·n) — each cell computed once | **Space:** O(m·n)

**Key insight:** No need for cycle detection — the strictly increasing condition guarantees a DAG (no cycles).
