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
