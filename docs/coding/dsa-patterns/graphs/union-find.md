---
title: Union Find
tags:
  - coding
  - dsa
  - graphs
  - union-find
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Union Find

**Union Find** (Disjoint Set Union) tracks connected components with near-constant-time operations. Two optimizations: **path compression** (flatten tree during find) and **union by rank** (attach smaller tree under larger).

???+ eli5 "🧸 Explain Like I'm 5"
    Union-Find tracks groups of connected things. Think of kids at a school: each kid starts in their own group. When two kids become friends, you merge their groups. To find if two kids are in the same group, you trace up to the group's leader. Path compression makes that trace faster next time by pointing everyone directly to the leader. It answers "are these two connected?" in nearly O(1) time regardless of how many merges happened.

## Algorithm Flow

```mermaid
flowchart TD
    Init["Init: Each Node Own Parent"] --> Union{"Union(u, v)?"}
    Union -->|Yes| FindU["Find(u)"]
    Union -->|Yes| FindV["Find(v)"]
    FindU --> PathU["Path Compression"]
    FindV --> PathV["Path Compression"]
    PathU --> Rank{"Same Rank?"}
    PathV --> Rank
    Rank -->|Equal| Attach["Attach Under One<br>Rank++"]
    Rank -->|Not Equal| AttachSmall["Attach Smaller<br>Under Larger"]
    Attach --> Done["Connected"]
    AttachSmall --> Done

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Template

```python
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # path compression
        return self.parent[x]

    def union(self, x: int, y: int) -> bool:
        px, py = self.find(x), self.find(y)
        if px == py:
            return False  # already connected
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1
        return True
```

**Time:** O(α(n)) per operation — inverse Ackermann, effectively O(1)

---

## 11. Graph Valid Tree (Medium)

**Problem:** Determine if a given graph is a valid tree (connected + no cycles).

```python
def valid_tree(n: int, edges: list[list[int]]) -> bool:
    if len(edges) != n - 1:
        return False  # tree has exactly n-1 edges
    uf = UnionFind(n)
    for u, v in edges:
        if not uf.union(u, v):
            return False  # cycle detected
    return True
```

**Time:** O(n·α(n)) ≈ O(n) | **Space:** O(n)

**Key insight:** A tree has exactly n-1 edges AND is connected. If `union` returns False (same component), a cycle exists.

---

## 12. Number of Connected Components (Medium)

**Problem:** Count connected components in an undirected graph.

```python
def count_components(n: int, edges: list[list[int]]) -> int:
    uf = UnionFind(n)
    for u, v in edges:
        uf.union(u, v)
    return len(set(uf.find(i) for i in range(n)))
```

**Time:** O(n·α(n)) | **Space:** O(n)

---

## 13. Redundant Connection (Medium)

**Problem:** Find the edge that creates a cycle in a graph that started as a tree.

```python
def find_redundant_connection(edges: list[list[int]]) -> list[int]:
    n = len(edges)
    uf = UnionFind(n + 1)
    for u, v in edges:
        if not uf.union(u, v):
            return [u, v]
    return []
```

**Time:** O(n·α(n)) | **Space:** O(n)

**Key insight:** The first edge where `union` returns False (nodes already connected) is the redundant edge.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What problem does Union-Find (Disjoint Set Union) solve efficiently that DFS/BFS cannot?", "options": ["DFS/BFS solve all graph problems", "Union-Find handles dynamic connectivity queries in nearly O(1) time - checking if two nodes are connected and merging components, useful when edges are added incrementally", "Union-Find is slower than DFS", "They solve different problem types entirely"], "correct": 1, "explanation": "Union-Find excels at: (1) dynamic connectivity - edges are added one-by-one, and you need to check connectivity after each addition (DFS/BFS would need to re-traverse the entire graph each time, O(n) per query), (2) Union-Find with path compression + union by rank achieves nearly O(1) per operation (amortized α(n), inverse Ackermann), (3) use cases - Kruskal&#39;s MST (union edges by weight, check if cycle), number of islands II (add land incrementally), redundant connection (detect the edge that creates a cycle). Pattern: `find(x)` returns root of x&#39;s set, `union(x,y)` merges sets. When you need many connectivity checks with edge additions, Union-Find beats DFS/BFS."}]'></div>

<div class="flashcard-deck" data-deck-id="union-find" data-cards='[
  {"front": "What two optimizations make Union Find nearly O(1) per operation?", "back": "Path compression: during find, point each node directly to the root, flattening the tree. Union by rank: attach the smaller tree under the larger tree's root. Together they achieve inverse Ackermann time complexity."},
  {"front": "When should you use Union Find instead of DFS or BFS?", "back": "When edges are added incrementally (dynamic connectivity) and you need to check connectivity after each addition. DFS/BFS would re-traverse the entire graph each time. Union Find handles each query in nearly O(1) amortized time."},
  {"front": "How do you detect a cycle in an undirected graph using Union Find?", "back": "If find(u) == find(v) when trying to union(u, v), the nodes are already connected, so adding this edge creates a cycle. The first such edge that fails to merge components is the redundant connection."},
  {"front": "How do you check if a graph is a valid tree using Union Find?", "back": "A valid tree must have exactly n-1 edges and be connected. Union all edges. If any union returns False (cycle detected), it is invalid. After all unions, verify all nodes are in one component by counting distinct roots."},
  {"front": "How do you count connected components using Union Find?", "back": "Initialize n components. For each successful union (merging two different components), decrement count by 1. The final count is the number of connected components. Alternatively, count unique find() roots after all unions."}
]'></div>
