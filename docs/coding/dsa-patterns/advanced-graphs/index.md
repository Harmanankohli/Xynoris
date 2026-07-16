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

<div class="flashcard-deck" data-deck-id="advanced-graphs-index" data-cards='[{"front": "What distinguishes advanced graph algorithms from basic BFS/DFS?", "back": "Advanced algorithms solve optimization problems: shortest path with weights (Dijkstra, Bellman-Ford), minimum spanning tree (Kruskal, Prim), and maximum flow. These require priority queues, greedy strategies, or DP."}, {"front": "When should you use Dijkstra vs Bellman-Ford?", "back": "Dijkstra for non-negative weights, O((V+E) log V). Bellman-Ford for negative weights or cycle detection, O(VE). Dijkstra fails with negative edges because greedy choice becomes incorrect."}, {"front": "What is the minimum spanning tree problem and its solutions?", "back": "Connect all nodes with minimum total edge weight. Kruskal: sort edges, union-find, O(E log E). Prim: grow tree from one node using min-heap, O(E log V). Both find the same optimal MST."}, {"front": "What are common Dijkstra implementation mistakes?", "back": "Using Dijkstra with negative weights (use Bellman-Ford), not skipping stale priority queue entries (skip when d > dist[u]), and not initializing source distance to 0."}, {"front": "How does Dijkstra ensure correctness?", "back": "When a node is popped from the min-heap, its distance is final because all other paths to it are longer (due to non-negative weights). This is the greedy choice property — the shortest path to the closest unvisited node is known."}]'></div>
