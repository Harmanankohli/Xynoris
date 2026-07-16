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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core pattern for grid DP problems (unique paths, minimum path sum)?", "options": ["Grids require BFS", "Grid DP uses dp[i][j] = function(dp[i-1][j], dp[i][j-1]) - the value at cell (i,j) depends on values from the cell above and/or left, building solutions row-by-row or column-by-column", "DFS is always better", "Greedy works for all grid problems"], "correct": 1, "explanation": "Grid DP pattern: (1) dp[i][j] represents the best solution (count, min sum, max product) to reach cell (i,j), (2) you can only reach (i,j) from (i-1,j) (from above) or (i,j-1) (from left) in typical problems, (3) unique paths - dp[i][j] = dp[i-1][j] + dp[i][j-1] (sum of ways to reach neighbors), (4) minimum path sum - dp[i][j] = grid[i][j] + min(dp[i-1][j], dp[i][j-1]) (current cell + min path to neighbors). Space can often be optimized to O(n) by only storing one row. The pattern: build solutions by combining results from reachable neighbors."}]'></div>

<div class="flashcard-deck" data-deck-id="dynamic-programming-2d-grid-dp" data-cards='[{"front": "What is the grid DP recurrence pattern?", "back": "dp[i][j] = function(dp[i-1][j], dp[i][j-1]) — the value at cell (i,j) depends on the cell above and/or left. Fill row-by-row or column-by-column from top-left to bottom-right."}, {"front": "How does combinatorics solve unique paths without DP?", "back": "Total steps = (m-1) down + (n-1) right = m+n-2. Choose which m-1 steps go down: C(m+n-2, m-1). This closed form is O(min(m,n)) and avoids building the DP table."}, {"front": "What is the DFS + memoization pattern for grid DP?", "back": "For problems where fill direction isn't obvious (longest increasing path), use DFS with memoization. dp[i][j] stores the answer starting at (i,j). The increasing condition guarantees a DAG, so no cycle detection needed."}, {"front": "How do you adapt grid DP for paths with obstacles?", "back": "Set dp[i][j] = 0 for obstacle cells. The recurrence skips obstacles: if cell is blocked, no paths go through it. Base case dp[0][0] = 1 if not blocked."}, {"front": "What is the 1D rolling optimization for grid DP?", "back": "When dp[i][j] = dp[i-1][j] + dp[i][j-1], you only need one row. dp[j] = dp[j] (previous row) + dp[j-1] (current row, left neighbor). This reduces O(mn) space to O(n)."}]'></div>
