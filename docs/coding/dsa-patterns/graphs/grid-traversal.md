---
title: Grid Traversal
tags:
  - coding
  - dsa
  - graphs
  - bfs
  - dfs
  - grid
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Grid Traversal

???+ eli5 "🧸 Explain Like I'm 5"
    Grid traversal treats a 2D matrix like a graph where each cell is a node connected to its four neighbors (up, down, left, right). "Number of Islands" asks how many connected groups of '1' cells exist. You scan the grid until you find an unvisited '1,' then BFS or DFS out from it to mark the whole island visited. Count how many times you started a new BFS — that's the number of islands.

## Algorithm Flow

```mermaid
flowchart TD
    Grid["Grid Scan"] --> Find["Find Unvisited '1'"]
    Find --> Visit["BFS/DFS Mark Island"]
    Visit --> Count["Increment Count"]
    Count --> Next["Continue Scan"]
    Next --> End{"All Cells?"}
    End -->|No| Find
    End -->|Yes| Result["Return Count"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Number of Islands (Medium)

**Problem:** Given a grid of '1's (land) and '0's (water), count the number of islands.

```python
def num_islands(grid: list[list[str]]) -> int:
    rows, cols = len(grid), len(grid[0])
    count = 0

    def dfs(r: int, c: int) -> None:
        if r < 0 or r >= rows or c < 0 or c >= cols or grid[r][c] != '1':
            return
        grid[r][c] = '0'  # mark visited
        dfs(r+1, c); dfs(r-1, c); dfs(r, c+1); dfs(r, c-1)

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == '1':
                count += 1
                dfs(r, c)
    return count
```

**Time:** O(m·n) | **Space:** O(m·n) worst case recursion

---

## 2. Max Area of Island (Medium)

**Problem:** Find the maximum area of an island (number of connected '1's).

```python
def max_area_of_island(grid: list[list[int]]) -> int:
    rows, cols = len(grid), len(grid[0])
    max_area = 0

    def dfs(r: int, c: int) -> int:
        if r < 0 or r >= rows or c < 0 or c >= cols or grid[r][c] != 1:
            return 0
        grid[r][c] = 0
        return 1 + dfs(r+1, c) + dfs(r-1, c) + dfs(r, c+1) + dfs(r, c-1)

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1:
                max_area = max(max_area, dfs(r, c))
    return max_area
```

**Time:** O(m·n) | **Space:** O(m·n)

---

## 3. Rotting Oranges (Medium)

**Problem:** Each minute, rotten oranges rot their neighbors. Return minutes until no more rotting, or -1 if impossible.

**Approach:** Multi-source BFS — start from all rotten oranges simultaneously. BFS level = time step.

```python
from collections import deque

def oranges_rotting(grid: list[list[int]]) -> int:
    rows, cols = len(grid), len(grid[0])
    queue = deque()
    fresh = 0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 2:
                queue.append((r, c))
            elif grid[r][c] == 1:
                fresh += 1

    if fresh == 0:
        return 0

    minutes = 0
    while queue:
        for _ in range(len(queue)):
            r, c = queue.popleft()
            for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                    grid[nr][nc] = 2
                    fresh -= 1
                    queue.append((nr, nc))
        minutes += 1

    return minutes - 1 if fresh == 0 else -1
```

**Time:** O(m·n) | **Space:** O(m·n)

**Key insight:** Multi-source BFS — enqueue all sources at the start. Each BFS level represents one time unit.

---

## 4. Pacific Atlantic Water Flow (Medium)

**Problem:** Find cells that can flow to both the Pacific (top/left edges) and Atlantic (bottom/right edges).

**Approach:** Reverse BFS/DFS from each ocean's border. Cells reachable from both oceans are in the answer.

```python
def pacific_atlantic(heights: list[list[int]]) -> list[list[int]]:
    rows, cols = len(heights), len(heights[0])

    def bfs(starts):
        visited = set(starts)
        queue = deque(starts)
        while queue:
            r, c = queue.popleft()
            for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
                nr, nc = r+dr, c+dc
                if (0 <= nr < rows and 0 <= nc < cols
                        and (nr, nc) not in visited
                        and heights[nr][nc] >= heights[r][c]):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return visited

    pacific = bfs([(r, 0) for r in range(rows)] + [(0, c) for c in range(cols)])
    atlantic = bfs([(r, cols-1) for r in range(rows)] + [(rows-1, c) for c in range(cols)])

    return list(pacific & atlantic)
```

**Time:** O(m·n) | **Space:** O(m·n)

**Key insight:** Search from ocean inward. Water flows "uphill" in the reverse search — `heights[nr][nc] >= heights[r][c]`.

---

## 5. Surrounded Regions (Medium)

**Problem:** Capture all 'O's that are not connected to the border (flip them to 'X').

**Approach:** DFS from border 'O's to mark them as safe. Flip remaining 'O's to 'X'.

```python
def solve(board: list[list[str]]) -> None:
    rows, cols = len(board), len(board[0])

    def dfs(r: int, c: int) -> None:
        if r < 0 or r >= rows or c < 0 or c >= cols or board[r][c] != 'O':
            return
        board[r][c] = 'S'  # mark as safe
        dfs(r+1, c); dfs(r-1, c); dfs(r, c+1); dfs(r, c-1)

    # Mark border-connected O's as safe
    for r in range(rows):
        for c in range(cols):
            if (r == 0 or r == rows-1 or c == 0 or c == cols-1) and board[r][c] == 'O':
                dfs(r, c)

    # Flip: O -> X (captured), S -> O (safe)
    for r in range(rows):
        for c in range(cols):
            if board[r][c] == 'O': board[r][c] = 'X'
            elif board[r][c] == 'S': board[r][c] = 'O'
```

**Time:** O(m·n) | **Space:** O(m·n)

**Key insight:** "Not surrounded" = connected to the border. Work backwards — find what's safe, then capture everything else.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How are 2D grid traversal problems related to graph problems?", "options": ["They are unrelated", "A 2D grid is an implicit graph where each cell is a node and edges connect to adjacent cells (up/down/left/right) - grid DFS/BFS is graph traversal with implicit adjacency", "Grids are easier than graphs", "Grids cannot have cycles"], "correct": 1, "explanation": "Grids are implicit graphs: (1) each cell (r, c) is a node, (2) edges connect adjacent cells - typically 4-directional (up/down/left/right) or 8-directional (including diagonals), (3) traversal uses DFS/BFS with visited tracking (or mark grid cells as visited in-place), (4) same algorithms apply - number of islands is connected components, word search is backtracking with visited tracking, shortest path in grid is BFS. The pattern: `directions = [(0,1), (1,0), (0,-1), (-1,0)]; for dr, dc in directions: nr, nc = r+dr, c+dc; if valid: traverse(nr, nc)`. Grids make graph problems visual."}]'></div>

<div class="flashcard-deck" data-deck-id="grid-traversal" data-cards='[
  {"front": "How do you count connected components in a grid?", "back": "Scan every cell. When you find an unvisited land cell, increment count and run DFS/BFS to mark the entire connected component as visited. The number of times you start a traversal is the number of components (islands)."},
  {"front": "What is the multi-source BFS pattern for grid problems?", "back": "Start BFS from all relevant source cells simultaneously. Track BFS level as time or distance. Each level processes all nodes at the current distance. Used for Rotting Oranges (all rotten oranges) and Walls and Gates (all gates)."},
  {"front": "How do you solve flow-to-ocean problems using reverse search?", "back": "Instead of searching from each cell to the ocean, search from the ocean inward using BFS/DFS from border cells. Follow the reverse flow condition. Cells reachable from both oceans are in the answer. This is O(m*n) instead of enumerating all cells."},
  {"front": "What is the work-backwards pattern for surrounded regions?", "back": "Instead of finding surrounded regions directly, find what is NOT surrounded (cells connected to the border). Mark border-connected cells as safe, then flip all unmarked cells. This simplifies the condition from surrounded to not-border-connected."},
  {"front": "How do you track visited cells in grid traversal without a separate visited set?", "back": "Modify the grid in-place. For Number of Islands, set visited land cells to '0'. For Surrounded Regions, mark safe cells with a temporary marker like 'S'. This avoids extra memory for a visited set."}
]'></div>
