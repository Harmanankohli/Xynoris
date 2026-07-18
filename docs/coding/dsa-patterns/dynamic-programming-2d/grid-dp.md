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

## Algorithm Flow

```mermaid
flowchart TD
    Init["dp[0][j]=1, dp[i][0]=1"] --> Loop["i from 1..m, j from 1..n"]
    Loop --> Recur["dp[i][j] = dp[i-1][j] + dp[i][j-1]"]
    Recur --> Loop
    Loop --> Result["Return dp[m-1][n-1]"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core pattern for grid DP problems (unique paths, minimum path sum)?", "options": ["Grids require BFS", "Grid DP uses dp[i][j] = function(dp[i-1][j], dp[i][j-1]) - the value at cell (i,j) depends on values from the cell above and/or left, building solutions row-by-row or column-by-column", "DFS is always better", "Greedy works for all grid problems"],     "correct": 1, "explanation": "Grid DP pattern: (1) dp[i][j] represents the best solution (count, min sum, max product) to reach cell (i,j), (2) you can only reach (i,j) from (i-1,j) (from above) or (i,j-1) (from left) in typical problems, (3) unique paths - dp[i][j] = dp[i-1][j] + dp[i][j-1] (sum of ways to reach neighbors), (4) minimum path sum - dp[i][j] = grid[i][j] + min(dp[i-1][j], dp[i][j-1]) (current cell + min path to neighbors). Space can often be optimized to O(n) by only storing one row. The pattern: build solutions by combining results from reachable neighbors."}]'></div>

<div class="flashcard-deck" data-deck-id="grid-dp" data-cards='[
  {"front": "What is the unique paths recurrence and how can it be done combinatorially?", "back": "dp[i][j] = dp[i-1][j] + dp[i][j-1]. Combinatorial shortcut: C(m+n-2, m-1) — choose which of the (m+n-2) total steps are down moves."},
  {"front": "How does longest increasing path in a matrix differ from standard grid DP?", "back": "The path can go in all 4 directions (up/down/left/right), not just right/down. Use DFS with memoization — the strictly increasing condition guarantees a DAG."},
  {"front": "When is DFS+memoization preferred over tabular grid DP?", "back": "When the recurrence direction is unclear (path can go any direction), not all cells need be computed, or the dependency graph is irregular rather than row-by-row."},
  {"front": "What space optimization applies to grid DP?", "back": "Use a 1D rolling array of length n, updating left-to-right so dp[j] (was dp[i-1][j]) and dp[j-1] (now dp[i][j-1]) are available."},
  {"front": "What is the combinatorial insight for unique paths?", "back": "On an m x n grid, you need exactly m-1 down moves and n-1 right moves in any order. The number of ways is the binomial coefficient C(m+n-2, m-1)."}
]'></div>
