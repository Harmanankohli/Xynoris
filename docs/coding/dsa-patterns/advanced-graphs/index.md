---
title: Advanced Graphs
tags:
  - coding
  - dsa
  - graphs
  - dijkstra
  - mst
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Advanced Graphs

## TL;DR

Weighted graphs require specialized algorithms: **Dijkstra** for shortest paths, **Bellman-Ford** for negative weights, and **Kruskal/Prim** for minimum spanning trees.

## Key Algorithms

### Dijkstra (Shortest Path, Non-Negative Weights)

```python
import heapq
from collections import defaultdict

def dijkstra(graph, source):
    dist = {source: 0}
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float('inf')):
            continue
        for v, w in graph[u]:
            if d + w < dist.get(v, float('inf')):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist
```

**Time:** O((V+E) log V) with min-heap

### Kruskal's MST

```python
def kruskal(n, edges):
    edges.sort(key=lambda e: e[2])  # sort by weight
    uf = UnionFind(n)
    mst = []
    for u, v, w in edges:
        if uf.union(u, v):
            mst.append((u, v, w))
    return mst
```

**Time:** O(E log E)

## Decision Guide

| Scenario | Algorithm |
|---|---|
| Shortest path, non-negative weights | Dijkstra |
| Shortest path, negative weights | Bellman-Ford |
| Minimum spanning tree | Kruskal (simpler) or Prim |
| Shortest path with k-edge constraint | Modified Bellman-Ford or BFS with levels |

## Common Mistakes

- **Dijkstra with negative weights:** Dijkstra fails with negative edge weights — use Bellman-Ford instead
- **Priority queue with stale entries:** Skip entries where `d > dist[u]` (already found shorter path)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What distinguishes advanced graph algorithms from basic BFS/DFS traversals?", "options": ["Advanced graphs are just larger", "Advanced algorithms solve optimization problems (shortest path with weights, minimum spanning tree, maximum flow) requiring priority queues, greedy strategies, or dynamic programming beyond simple traversal", "They are identical to basic traversals", "Advanced graphs are rarely tested"], "correct": 1, "explanation": "Advanced graph algorithms add optimization: (1) weighted shortest path - Dijkstra and Bellman-Ford find minimum-cost paths (not just any path like BFS), (2) minimum spanning tree - Prim and Kruskal find minimum-cost trees connecting all nodes, (3) maximum flow/matching - network flow problems optimize throughput, (4) these require priority queues (Dijkstra), greedy choices (Kruskal), or DP (Bellman-Ford). Basic BFS/DFS answer existence/connectivity; advanced algorithms optimize cost/weight/flow. They test deeper algorithmic thinking."}]'></div>
