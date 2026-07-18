---
title: MST & Advanced Graph Problems
tags:
  - coding
  - dsa
  - graphs
  - mst
  - topological-sort
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# MST & Advanced Graph Problems

???+ eli5 "🧸 Explain Like I'm 5"
    A Minimum Spanning Tree is like wiring every house in a town with electricity using the fewest and shortest cables possible — every house must be connected, but you avoid laying redundant wire. Shortest path algorithms are like a GPS that finds the fastest route between two cities, potentially using dozens of intermediate stops. Both are "find the cheapest way to connect things" problems — MST connects everything once; shortest path finds the best route between two specific points.

## Algorithm Flowchart: Kruskal's MST

```mermaid
flowchart TD
    Points["n Points"] --> Edges["Generate All Edges\nwith Manhattan Distance"]
    Edges --> Sort["Sort Edges by Weight"]
    Sort --> UF["Init Union Find"]
    UF --> Loop{"Edges\nRemaining?"}
    Loop -->|Yes| Take["Take Smallest Edge"]
    Take --> Same{"U & V in\nSame Set?"}
    Same -->|Yes| Loop
    Same -->|No| Union["Union Sets\nAdd Weight to Total"]
    Union --> DoneCheck{"V-1 Edges\nAdded?"}
    DoneCheck -->|No| Loop
    DoneCheck -->|Yes| Return["Return Total Cost"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 4. Min Cost to Connect All Points (Medium)

**Problem:** Find the minimum cost to connect all points where cost = Manhattan distance.

**Approach:** Kruskal's MST — generate all edges, sort by weight, use Union Find.

```python
def min_cost_connect_points(points: list[list[int]]) -> int:
    n = len(points)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = abs(points[i][0] - points[j][0]) + abs(points[i][1] - points[j][1])
            edges.append((dist, i, j))

    edges.sort()
    uf = UnionFind(n)
    total = 0
    for dist, u, v in edges:
        if uf.union(u, v):
            total += dist
    return total
```

**Time:** O(n² log n) | **Space:** O(n²)

---

## 5. Reconstruct Itinerary (Hard)

**Problem:** Given airline tickets, reconstruct the itinerary starting from "JFK" that uses all tickets (Eulerian path).

**Approach:** Hierholzer's algorithm — DFS with post-order collection. Sort destinations lexicographically.

```python
from collections import defaultdict

def find_itinerary(tickets: list[list[str]]) -> list[str]:
    graph = defaultdict(list)
    for src, dst in sorted(tickets, reverse=True):
        graph[src].append(dst)

    itinerary = []

    def dfs(airport: str) -> None:
        while graph[airport]:
            dfs(graph[airport].pop())
        itinerary.append(airport)

    dfs('JFK')
    return itinerary[::-1]
```

**Time:** O(E log E) for sorting | **Space:** O(E)

**Key insight:** Sort in reverse and pop from the back for O(1) removal. Post-order collection gives the correct itinerary when reversed.

---

## 6. Alien Dictionary (Hard)

**Problem:** Given a sorted list of words in an alien language, derive the character ordering.

**Approach:** Build a directed graph of character ordering from adjacent word comparisons, then topological sort.

```python
from collections import defaultdict, deque

def alien_order(words: list[str]) -> str:
    graph = defaultdict(set)
    in_degree = {c: 0 for word in words for c in word}

    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        # Edge case: "abc" before "ab" is invalid
        if len(w1) > len(w2) and w1.startswith(w2):
            return ''
        for c1, c2 in zip(w1, w2):
            if c1 != c2:
                if c2 not in graph[c1]:
                    graph[c1].add(c2)
                    in_degree[c2] += 1
                break

    queue = deque(c for c in in_degree if in_degree[c] == 0)
    order = []
    while queue:
        c = queue.popleft()
        order.append(c)
        for neighbor in graph[c]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    return ''.join(order) if len(order) == len(in_degree) else ''
```

**Time:** O(C) where C = total characters | **Space:** O(1) — at most 26 characters

**Edge cases:**
- Cycle in ordering → return empty string
- Prefix case: "abc" before "ab" is invalid (longer word can't come before its prefix)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is a Minimum Spanning Tree (MST) and when is it useful?", "options": ["MST is the shortest path tree", "An MST is a subset of edges that connects all nodes with minimum total weight, without cycles - useful for network design, clustering, and optimization problems requiring minimum-cost connectivity", "MST includes all edges", "MST is the same as shortest path"],     "correct": 1, "explanation": "MST properties and uses: (1) an MST is a tree (V-1 edges, no cycles) that spans all V nodes with minimum total edge weight, (2) algorithms - Kruskal (sort edges, union-find to avoid cycles) and Prim (grow tree from one node using min-heap), both O(E log E) or O(E log V), (3) use cases - network cable routing (minimize cable cost while connecting all buildings), clustering (MST edges connect similar items), image segmentation, (4) interview problems - min cost to connect all points, optimize water distribution. MST ensures connectivity with minimum cost, whereas shortest path finds minimum cost between two specific nodes."}]'></div>

<div class="flashcard-deck" data-deck-id="mst-and-advanced" data-cards='[
  {"front": "What is the difference between MST and shortest path?", "back": "MST connects all nodes with minimum total edge weight (tree, V-1 edges). Shortest path finds minimum cost between two specific nodes (may include all edges)."},
  {"front": "How does Hierholzers algorithm find the Eulerian path (reconstruct itinerary)?", "back": "DFS from start node, removing edges as traversed. Use post-order collection — append node to result after all its outgoing edges are exhausted. Reverse the result for the correct order."},
  {"front": "How does alien dictionary derive the character order from word list?", "back": "Compare adjacent words pairwise. The first differing character pair gives an edge a → b (a precedes b). Build a DAG and topological sort to get the full ordering. Check for cycles."},
  {"front": "What is the min cost to connect all points problem pattern?", "back": "Generate all point-to-point edges with Manhattan distance. Run Kruskal (sort edges, union-find) to find MST. Total edges = n(n-1)/2, O(n^2 log n)."},
  {"front": "What edge case makes alien dictionary return empty string?", "back": "When a cycle exists in the derived character ordering, or when a longer word (abc) appears before its prefix (ab), which is invalid."}
]'></div>
