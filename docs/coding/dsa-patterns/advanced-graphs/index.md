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

## Decision Flowchart

```mermaid
flowchart TD
    Start["Need Path or Tree?"] --> Short{"Shortest Path?"}
    Short -->|Yes| Neg{"Negative Weights?"}
    Neg -->|Yes| BF["Use Bellman-Ford"]
    Neg -->|No| Dijk["Use Dijkstra"]
    Short -->|No| MST{"Connect All Nodes<br>Min Total Weight?"}
    MST -->|Yes| Krus["Use Kruskal / Prim"]
    MST -->|No| Flow{"Network Flow?"}
    Flow -->|Yes| FF["Use Ford-Fulkerson"]
    Flow -->|No| Other["Consider Other Pattern"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

<div class="quiz" data-questions='[{"question": "What distinguishes advanced graph algorithms from basic BFS/DFS traversals?", "options": ["Advanced graphs are just larger", "Advanced algorithms solve optimization problems (shortest path with weights, minimum spanning tree, maximum flow) requiring priority queues, greedy strategies, or dynamic programming beyond simple traversal", "They are identical to basic traversals", "Advanced graphs are rarely tested"],     "correct": 1, "explanation": "Advanced graph algorithms add optimization: (1) weighted shortest path - Dijkstra and Bellman-Ford find minimum-cost paths (not just any path like BFS), (2) minimum spanning tree - Prim and Kruskal find minimum-cost trees connecting all nodes, (3) maximum flow/matching - network flow problems optimize throughput, (4) these require priority queues (Dijkstra), greedy choices (Kruskal), or DP (Bellman-Ford). Basic BFS/DFS answer existence/connectivity; advanced algorithms optimize cost/weight/flow. They test deeper algorithmic thinking."}]'></div>

<div class="flashcard-deck" data-deck-id="advanced-graphs" data-cards='[
  {"front": "What three advanced graph algorithm families go beyond basic traversal?", "back": "Shortest path on weighted graphs (Dijkstra/Bellman-Ford), minimum spanning tree (Kruskal/Prim), and network flow/matching (Ford-Fulkerson)."},
  {"front": "How do you choose between Dijkstra and Bellman-Ford?", "back": "Dijkstra for non-negative weights only — O((V+E) log V). Bellman-Ford handles negative weights and detects negative cycles — O(VE) but slower."},
  {"front": "When does Dijkstra fail and what is the alternative?", "back": "Dijkstra fails with negative edge weights because its greedy choice (minimum tentative distance) is no longer guaranteed optimal. Use Bellman-Ford instead."},
  {"front": "What is the Kruskal MST algorithm pattern?", "back": "Sort all edges by weight. Use Union-Find to add edges if they connect different components. Stop when V-1 edges are added (a spanning tree)."},
  {"front": "What is the priority queue optimization trick in Dijkstra?", "back": "Skip stale entries in the heap — when popping (d, u), if d > dist[u], we already found a shorter path to u and can ignore this entry."}
]'></div>
