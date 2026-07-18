---
title: Graphs
tags:
  - coding
  - dsa
  - graphs
  - bfs
  - dfs
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Graphs

## TL;DR

Graphs model relationships between entities. Four key techniques cover most interview problems: **BFS** (shortest path in unweighted), **DFS** (connected components, cycles), **Topological Sort** (dependency ordering), and **Union Find** (dynamic connectivity).

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Graph Problem?"} --> Short{"Shortest Path?"}
    Short -->|Yes| Weight{"Weighted?"}
    Weight -->|No| BFS["BFS: Queue + Visited"]
    Weight -->|Yes| Pos{"Positive Weights?"}
    Pos -->|Yes| Dijk["Dijkstra"]
    Pos -->|No| Bell["Bellman-Ford"]
    Short -->|No| Conn{"Connectivity?"}
    Conn -->|Dynamic| UF["Union Find"]
    Conn -->|Static| DFS["DFS: Connected Components"]
    Short -->|No| Dep{"Dependencies?"}
    Dep -->|Yes| Topo["Topological Sort"]
    Dep -->|No| Cycle{"Cycle Detection?"}
    Cycle -->|Yes| DFS

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Representations

```python
# Adjacency list (preferred for sparse graphs)
graph = defaultdict(list)
for u, v in edges:
    graph[u].append(v)
    graph[v].append(u)  # undirected

# Adjacency matrix (dense graphs)
matrix = [[0] * n for _ in range(n)]
matrix[u][v] = 1
```

## Templates

### BFS (Shortest Path in Unweighted Graph)

```python
from collections import deque

def bfs(graph, start):
    visited = {start}
    queue = deque([(start, 0)])
    while queue:
        node, dist = queue.popleft()
        for neighbor in graph[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
```

### DFS (Connected Components)

```python
def dfs(graph, node, visited):
    visited.add(node)
    for neighbor in graph[node]:
        if neighbor not in visited:
            dfs(graph, neighbor, visited)
```

### Grid BFS/DFS (Islands)

```python
def explore_grid(grid, r, c, visited):
    if (r < 0 or r >= len(grid) or c < 0 or c >= len(grid[0])
            or (r, c) in visited or grid[r][c] == 0):
        return
    visited.add((r, c))
    for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
        explore_grid(grid, r+dr, c+dc, visited)
```

## Decision Guide

| Scenario | Best Choice |
|---|---|
| Shortest path (unweighted) | BFS |
| Connected components, cycle detection | DFS |
| Dependency ordering | Topological Sort |
| Dynamic connectivity, union of sets | Union Find |
| Grid problems | BFS or DFS |

## ML Connections

- **Knowledge graphs:** Entity relationships, reasoning chains
- **Dependency graphs:** Pipeline orchestration, feature dependency resolution
- **Graph Neural Networks:** Message passing on graph-structured data
- **Recommendation graphs:** User-item interactions

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How are graph problems different from tree problems?", "options": ["Graphs are just harder trees", "Graphs can have cycles, multiple paths between nodes, and disconnected components - requiring explicit visited tracking and different connectivity checks compared to trees", "They are identical", "Graphs are easier because they are more general"], "correct": 1, "explanation": "Key differences: (1) cycles - graphs can have cycles, so you MUST track visited nodes to avoid infinite loops (trees never have cycles, so no visited tracking needed), (2) multiple paths - there can be many paths between two nodes (trees have exactly one path), requiring shortest-path algorithms, (3) disconnected components - graphs can have multiple separate components (trees are always connected), requiring iteration over all nodes as starting points, (4) representation - graphs use adjacency lists/matrices (trees use left/right pointers). Graph algorithms are generalizations of tree algorithms with added complexity."}]'></div>

<div class="flashcard-deck" data-deck-id="graphs" data-cards='[
  {"front": "What are the main graph representations and when should you use each?", "back": "Adjacency list (dict of lists) is best for sparse graphs with O(V+E) space. Adjacency matrix (2D array) is better for dense graphs or when O(1) edge lookup is needed, at O(V^2) space cost."},
  {"front": "When should you use BFS vs DFS on a graph?", "back": "BFS for shortest path in unweighted graphs (finds shortest path first). DFS for connected components, cycle detection, topological sort, and exploring all nodes (uses less memory for deep graphs)."},
  {"front": "What is the critical difference between graph traversal and tree traversal?", "back": "Graphs can have cycles and disconnected components. You need a visited set to avoid infinite loops and must iterate over all nodes to handle disconnected components. Trees never have cycles and are always connected."},
  {"front": "What four essential graph techniques cover most interview problems?", "back": "BFS (shortest path), DFS (connected components, cycles), Topological Sort (dependency ordering), and Union Find (dynamic connectivity). These four handle the vast majority of graph problems."},
  {"front": "What is topological sort and what type of graph does it require?", "back": "Topological sort requires a Directed Acyclic Graph (DAG). It produces an ordering where all dependencies come before the dependent node. Implemented via Kahn's algorithm (BFS with in-degree) or DFS with post-order."}
]'></div>
