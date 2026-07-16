---
title: Shortest Path Problems
tags:
  - coding
  - dsa
  - graphs
  - dijkstra
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Shortest Path Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Shortest path is like a GPS for graphs. Dijkstra's algorithm works like ripples in a pond — from your starting city, the ripple spreads to the nearest city first, then the next nearest, always expanding in order of total travel cost. Bellman-Ford is slower but handles roads with negative tolls (weird but it comes up). The goal: find the cheapest or fastest way to get from point A to point B through a network.

## 1. Network Delay Time (Medium)

**Problem:** Find the time for a signal to reach all nodes from a source node. Return -1 if impossible.

**Approach:** Classic Dijkstra — shortest path from source to all nodes. Answer is the max of all shortest distances.

```python
import heapq
from collections import defaultdict

def network_delay_time(times: list[list[int]], n: int, k: int) -> int:
    graph = defaultdict(list)
    for u, v, w in times:
        graph[u].append((v, w))

    dist = {}
    heap = [(0, k)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in dist:
            continue
        dist[u] = d
        for v, w in graph[u]:
            if v not in dist:
                heapq.heappush(heap, (d + w, v))

    return max(dist.values()) if len(dist) == n else -1
```

**Time:** O((V+E) log V) | **Space:** O(V+E)

---

## 2. Cheapest Flights Within K Stops (Medium)

**Problem:** Find the cheapest price from src to dst with at most k stops.

**Approach:** Modified Bellman-Ford with at most k+1 edges, or BFS with level limit.

```python
from collections import defaultdict, deque

def find_cheapest_price(n: int, flights: list[list[int]], src: int, dst: int, k: int) -> int:
    graph = defaultdict(list)
    for u, v, w in flights:
        graph[u].append((v, w))

    # BFS with levels (each level = one more stop)
    dist = {src: 0}
    queue = deque([(src, 0, 0)])  # (node, cost, stops)

    while queue:
        node, cost, stops = queue.popleft()
        if stops > k:
            continue
        for neighbor, price in graph[node]:
            new_cost = cost + price
            if new_cost < dist.get(neighbor, float('inf')):
                dist[neighbor] = new_cost
                queue.append((neighbor, new_cost, stops + 1))

    return dist.get(dst, -1)
```

**Time:** O(E·K) | **Space:** O(V+E)

**Why standard Dijkstra doesn't work:** The k-stops constraint means a shorter path might use more stops, and a longer path might use fewer. Dijkstra's greedy choice doesn't account for this.

---

## 3. Swim in Rising Water (Hard)

**Problem:** Find the minimum time t such that you can reach (n-1, n-1) from (0, 0) where all cells on the path have value ≤ t.

**Approach:** Dijkstra treating the grid as a graph — the "distance" is the maximum value on the path.

```python
import heapq

def swim_in_water(grid: list[list[int]]) -> int:
    n = len(grid)
    heap = [(grid[0][0], 0, 0)]  # (max_val_so_far, row, col)
    visited = {(0, 0)}

    while heap:
        max_val, r, c = heapq.heappop(heap)
        if r == n-1 and c == n-1:
            return max_val
        for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in visited:
                visited.add((nr, nc))
                heapq.heappush(heap, (max(max_val, grid[nr][nc]), nr, nc))

    return -1
```

**Time:** O(n² log n) | **Space:** O(n²)

**Key insight:** Instead of minimizing sum of edge weights, we minimize the maximum value on the path. Dijkstra still works because the "cost" is monotonic.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When should you use Dijkstra versus Bellman-Ford for shortest path problems?", "options": ["They are interchangeable", "Use Dijkstra for graphs with non-negative weights (O((V+E) log V) with priority queue); use Bellman-Ford when negative weights exist or cycle detection is needed (O(VE) but handles negatives)", "Always use Dijkstra", "BFS is always sufficient"], "correct": 1, "explanation": "Algorithm choice depends on edge weights: (1) Dijkstra - requires non-negative weights, faster O((V+E) log V) with min-heap, fails with negative weights because greedy choice becomes wrong, (2) Bellman-Ford - handles negative weights, detects negative cycles, slower O(VE) because it relaxes all edges V-1 times, (3) BFS - only for unweighted graphs (or all weights = 1), O(V+E) but does not handle weights. Most interview problems have non-negative weights → use Dijkstra. If problem mentions negative weights or cycle detection, use Bellman-Ford. The weight constraint determines the algorithm."}]'></div>

<div class="flashcard-deck" data-deck-id="advanced-graphs-shortest-path" data-cards='[{"front": "Why does Dijkstra fail for k-stops constrained shortest path?", "back": "Dijkstra's greedy choice assumes shorter distance = better path. With a k-stop constraint, a path with more stops but lower cost might be invalid, while a path with fewer stops and higher cost might be valid. Bellman-Ford or BFS with levels handles this."}, {"front": "What is the min-of-max path pattern?", "back": "Find the path minimizing the maximum edge weight (or node value). Dijkstra still works if the cost is monotonic: if a path with max value X exists, paths with max value >= X also exist. Use max() instead of sum in the relaxation."}, {"front": "How does Bellman-Ford detect negative cycles?", "back": "After V-1 relaxations, run one more pass. If any distance still decreases, a negative cycle exists. Standard Bellman-Ford runs V-1 passes because the longest simple path has at most V-1 edges."}, {"front": "What is the BFS-with-levels approach for constrained shortest paths?", "back": "Use a queue tracking (node, cost, stops). Process level by level. Update dist[node] if new_cost < dist[node]. Stop exploring when stops > k. This is Bellman-Ford-like but BFS-based, O(E * K)."}, {"front": "What does Swim in Rising Water teach about path cost functions?", "back": "The cost is not additive (sum of edges) but minimax (max value on path). Dijkstra still applies because the cost function is monotonic: extending a path never decreases its max value. This generalizes shortest-path thinking."}]'></div>
