---
title: Topological Sort
tags:
  - coding
  - dsa
  - graphs
  - topological-sort
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Topological Sort

**Topological sort** orders vertices in a DAG such that for every edge `u → v`, `u` comes before `v`. Used for dependency resolution, scheduling, and cycle detection in directed graphs.

???+ eli5 "🧸 Explain Like I'm 5"
    Topological sort is like figuring out the order to put on clothes: socks before shoes, underwear before pants. Each item is a node; each "must come before" rule is a directed edge. You repeatedly pick whichever item has no remaining "prerequisites" and put it on. Course scheduling — "complete Math before taking Physics" — is the classic application. If you can't finish the sort, there's a cycle (impossible dependency).

## Algorithm Flow

```mermaid
flowchart TD
    Graph["Directed Graph"] --> InDegree["Compute In-Degrees"]
    InDegree --> Queue["Queue Nodes with 0 In-Degree"]
    Queue --> Process["Pop Node"]
    Process --> Reduce["Decrement Neighbors' In-Degree"]
    Reduce --> Check{"Neighbor<br>In-Degree == 0?"}
    Check -->|Yes| Enqueue["Add to Queue"]
    Check -->|No| Process
    Enqueue --> Process
    Process --> Done{"All Processed?"}
    Done -->|No| Process
    Done -->|Yes| Order["Return Topological Order"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Kahn's Algorithm (BFS)

```python
from collections import deque, defaultdict

def topo_sort(num_nodes, edges):
    graph = defaultdict(list)
    in_degree = [0] * num_nodes
    for u, v in edges:
        graph[u].append(v)
        in_degree[v] += 1

    queue = deque(i for i in range(num_nodes) if in_degree[i] == 0)
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    return order if len(order) == num_nodes else []  # empty if cycle
```

## DFS with Post-Order

```python
def topo_sort_dfs(num_nodes, edges):
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)

    WHITE, GRAY, BLACK = 0, 1, 2
    color = [WHITE] * num_nodes
    order = []
    has_cycle = False

    def dfs(node):
        nonlocal has_cycle
        if has_cycle:
            return
        color[node] = GRAY
        for neighbor in graph[node]:
            if color[neighbor] == GRAY:  # back edge = cycle
                has_cycle = True
                return
            if color[neighbor] == WHITE:
                dfs(neighbor)
        color[node] = BLACK
        order.append(node)

    for i in range(num_nodes):
        if color[i] == WHITE:
            dfs(i)

    return order[::-1] if not has_cycle else []
```

---

## 9. Course Schedule (Medium)

**Problem:** Determine if you can finish all courses given prerequisites (detect cycle in directed graph).

```python
from collections import deque, defaultdict

def can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool:
    graph = defaultdict(list)
    in_degree = [0] * num_courses
    for course, prereq in prerequisites:
        graph[prereq].append(course)
        in_degree[course] += 1

    queue = deque(i for i in range(num_courses) if in_degree[i] == 0)
    count = 0
    while queue:
        node = queue.popleft()
        count += 1
        for neighbor in graph[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    return count == num_courses
```

**Time:** O(V+E) | **Space:** O(V+E)

**Key insight:** If all nodes are processed (count == num_courses), there's no cycle. If some nodes remain, they form a cycle.

---

## 10. Course Schedule II (Medium)

**Problem:** Return a valid course ordering, or empty if impossible.

```python
def find_order(num_courses: int, prerequisites: list[list[int]]) -> list[int]:
    graph = defaultdict(list)
    in_degree = [0] * num_courses
    for course, prereq in prerequisites:
        graph[prereq].append(course)
        in_degree[course] += 1

    queue = deque(i for i in range(num_courses) if in_degree[i] == 0)
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    return order if len(order) == num_courses else []
```

**ML connection:** DAG scheduling for ML training pipelines, feature dependency resolution, build system ordering.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When is topological sort applicable, and what does it compute?", "options": ["For any graph", "Topological sort applies to Directed Acyclic Graphs (DAGs) and produces a linear ordering where for every edge u→v, u appears before v - useful for task scheduling with dependencies", "Topological sort works on cyclic graphs", "It is the same as regular sorting"], "correct": 1, "explanation": "Topological sort is for DAGs (Directed Acyclic Graphs): (1) produces an ordering where all dependencies come before the node (e.g., if task B depends on A, A appears before B in the ordering), (2) only exists if the graph has no cycles (cannot schedule if A→B→C→A circular dependency), (3) implemented with DFS (post-order) or BFS (Kahn&#39;s algorithm with in-degree tracking), (4) used in course scheduling, build systems, task dependencies. Classic problems: course schedule (can you finish all courses?), course schedule II (return valid ordering). If the graph has a cycle, topological sort is impossible."}]'></div>

<div class="flashcard-deck" data-deck-id="topological-sort" data-cards='[
  {"front": "What is Kahn's algorithm for topological sort?", "back": "Compute in-degrees of all nodes. Enqueue nodes with in-degree 0. While queue: pop node, add to order, decrement in-degree of its neighbors. If a neighbor's in-degree reaches 0, enqueue it. If order size equals node count, no cycle exists."},
  {"front": "What does it mean when Kahn's algorithm does not process all nodes?", "back": "Remaining unprocessed nodes form a cycle. In a cyclic graph, no node in the cycle ever reaches in-degree 0, so they can never be enqueued. Cycle detection is a natural byproduct of Kahn's algorithm."},
  {"front": "How does DFS with three colors detect cycles in a directed graph?", "back": "Use WHITE (unvisited), GRAY (in current DFS path), BLACK (fully processed). If you encounter a GRAY neighbor, a back edge exists (cycle). Append node to order after processing all neighbors, then reverse at the end."},
  {"front": "What types of problems can topological sort solve?", "back": "Task scheduling with dependencies (Course Schedule), build system ordering, package dependency resolution. Any problem asking 'can I order items so all prerequisites come first?' Only applicable to DAGs."},
  {"front": "What is the time and space complexity of topological sort?", "back": "O(V+E) time and O(V+E) space for both Kahn's algorithm and DFS approach. You must build the adjacency list and process each node and each edge exactly once."}
]'></div>
