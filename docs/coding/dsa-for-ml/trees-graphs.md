---
title: Trees & Graphs for ML Interviews
tags:
  - coding
  - dsa
  - trees
  - "difficulty: intermediate"
---

# Trees & Graphs for ML Interviews

Trees and graphs appear constantly in ML: decision trees, computational graphs, knowledge graphs, and neural network architectures. ML interviews test these structures through problems that mirror real model-building scenarios.

## Core Concepts

### Tree Fundamentals

A tree is a connected acyclic graph. In ML, decision trees, random forests, and gradient-boosted trees are foundational. Understanding tree traversals, recursion, and divide-and-conquer is essential.

**Key properties:**
- A tree with n nodes has exactly n-1 edges
- Any two nodes have exactly one path between them
- Binary tree traversals: inorder (left, root, right), preorder (root, left, right), postorder (left, right, root)

### Graph Fundamentals

Graphs model relationships: social networks for GNNs, computational graphs for autodiff, and state spaces for RL. Representations include adjacency lists (sparse) and adjacency matrices (dense).

**Key representations:**
- Adjacency list: O(V + E) space, efficient for sparse graphs
- Adjacency matrix: O(V²) space, efficient for dense graphs and edge lookups

## Problem 1: Binary Tree Level Order Traversal (Layer-wise Neural Network Processing)

Traverse a binary tree level by level. This mirrors forward propagation through a neural network, where each layer processes all nodes before the next.

```python
from collections import deque

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def level_order_traversal(root: TreeNode) -> list[list[int]]:
    if not root:
        return []
    result = []
    queue = deque([root])
    while queue:
        level_size = len(queue)
        level = []
        for _ in range(level_size):
            node = queue.popleft()
            level.append(node.val)
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        result.append(level)
    return result
```

**Time:** O(n) | **Space:** O(n)

**ML Application:** Processing neural network layers sequentially. Computing activations layer-by-layer in tree-structured models.

## Problem 2: Lowest Common Ancestor (Shared Computation in Computation Graphs)

Find the lowest common ancestor of two nodes in a binary tree. In computational graphs, LCA identifies the earliest point where two computation branches diverge.

```python
def lowest_common_ancestor(root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
    if not root or root == p or root == q:
        return root
    left = lowest_common_ancestor(root.left, p, q)
    right = lowest_common_ancestor(root.right, p, q)
    if left and right:
        return root
    return left if left else right
```

**Time:** O(n) | **Space:** O(h) where h is tree height

**ML Application:** Finding shared subexpressions in computation graphs for common subexpression elimination. Identifying merge points in branching neural architectures.

## Problem 3: Graph BFS (Shortest Path in State Spaces)

BFS on an unweighted graph finds shortest paths. In ML, this applies to state-space search in RL and finding shortest transformation sequences.

```python
from collections import deque

def bfs_shortest_path(graph: dict[int, list[int]], start: int, end: int) -> int:
    if start == end:
        return 0
    visited = {start}
    queue = deque([(start, 0)])
    while queue:
        node, dist = queue.popleft()
        for neighbor in graph[node]:
            if neighbor == end:
                return dist + 1
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
    return -1
```

**Time:** O(V + E) | **Space:** O(V)

**ML Application:** Finding shortest edit distances between token sequences. BFS in RL for unweighted state transitions. Exploring hyperparameter grids.

## Problem 4: Detect Cycle in Directed Graph (Computation Graph Validation)

Detect cycles in a directed graph. Computational graphs in frameworks like PyTorch must be DAGs (or properly unrolled for RNNs). Cycles indicate invalid architectures.

```python
def has_cycle(num_nodes: int, edges: list[tuple[int, int]]) -> bool:
    WHITE, GRAY, BLACK = 0, 1, 2
    color = [WHITE] * num_nodes
    adj = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)

    def dfs(node):
        color[node] = GRAY
        for neighbor in adj[node]:
            if color[neighbor] == GRAY:
                return True
            if color[neighbor] == WHITE and dfs(neighbor):
                return True
        color[node] = BLACK
        return False

    return any(dfs(i) for i in range(num_nodes) if color[i] == WHITE)
```

**Time:** O(V + E) | **Space:** O(V)

**ML Application:** Validating computation graphs before execution. Detecting circular dependencies in feature pipelines. Topological sorting for correct execution order.

## Problem 5: Topological Sort (Execution Order for Computation Graphs)

Order nodes in a DAG such that every edge goes from earlier to later. This determines execution order in computation graphs.

```python
def topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:
    adj = [[] for _ in range(num_nodes)]
    in_degree = [0] * num_nodes
    for u, v in edges:
        adj[u].append(v)
        in_degree[v] += 1

    queue = [i for i in range(num_nodes) if in_degree[i] == 0]
    order = []
    while queue:
        node = queue.pop()
        order.append(node)
        for neighbor in adj[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    return order if len(order) == num_nodes else []
```

**Time:** O(V + E) | **Space:** O(V)

**ML Application:** Scheduling operations in computation graphs. Determining execution order for feature engineering pipelines. Dependency resolution in model serving.

## Problem 6: Serialize/Deserialize Binary Tree (Model Checkpointing)

Convert a tree to a string and back. This directly models checkpointing tree-based models like decision trees.

```python
class Codec:
    def serialize(self, root: TreeNode) -> str:
        if not root:
            return "null"
        return f"{root.val},{self.serialize(root.left)},{self.serialize(root.right)}"

    def deserialize(self, data: str) -> TreeNode:
        tokens = iter(data.split(","))

        def build():
            val = next(tokens)
            if val == "null":
                return None
            node = TreeNode(int(val))
            node.left = build()
            node.right = build()
            return node

        return build()
```

**Time:** O(n) | **Space:** O(n)

**ML Application:** Saving and loading decision tree models. Serializing tree-structured neural architectures for distributed training.

## Problem 7: Number of Connected Components (Cluster Detection)

Count connected components in an undirected graph. This is fundamental to clustering and community detection.

```python
def count_components(n: int, edges: list[tuple[int, int]]) -> int:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for u, v in edges:
        union(u, v)

    return len(set(find(i) for i in range(n)))
```

**Time:** O(V + E * α(n)) with union by rank | **Space:** O(V)

**ML Application:** Detecting clusters in similarity graphs. Finding connected components in knowledge graphs. Union-Find for efficient set operations in graph neural networks.

## Interview Tips

1. **Choose the right traversal:** BFS for shortest path, DFS for cycle detection and topological sort. Know when each applies.
2. **Recursive vs iterative:** Tree problems often have elegant recursive solutions. Be ready to convert to iterative if stack overflow is a concern for deep trees.
3. **Draw the graph:** Always sketch the graph or tree structure. Visual thinking prevents off-by-one errors in pointer manipulation.
4. **ML context:** For computational graphs, always discuss execution order (topological sort) and memory optimization (recomputing vs storing activations).
5. **Union-Find is underrated:** Many graph problems in ML (clustering, connected components) reduce to Union-Find. Practice path compression and union by rank.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What traversal order does level order traversal of a binary tree use?","options":["Depth-first with a stack","Breadth-first with a queue","Inorder with recursion","Preorder with a stack"],"correct":1,"explanation":"Level order traversal uses BFS with a queue. It processes all nodes at each depth level before moving to the next, mirroring layer-by-layer processing in neural networks."},{"question":"In the Lowest Common Ancestor solution, when is the current node returned as the LCA?","options":["When both left and right subtrees return non-null values","When the node is a leaf","When the node equals p or q","When the node has no children"],"correct":0,"explanation":"The current node is the LCA when both recursive calls (left and right) return non-null values, meaning p and q are in different subtrees. If only one side returns non-null, that result propagates up."},{"question":"How does the cycle detection algorithm in directed graphs use three colors?","options":["WHITE = unvisited, GRAY = in current path, BLACK = fully processed","WHITE = processed, GRAY = unvisited, BLACK = in current path","WHITE = leaf, GRAY = internal, BLACK = root","WHITE = even depth, GRAY = odd depth, BLACK = visited twice"],"correct":0,"explanation":"WHITE nodes are unvisited, GRAY nodes are on the current DFS path (ancestors), and BLACK nodes are fully processed. A back edge to a GRAY node indicates a cycle."},{"question":"What condition must be met for topological sort to return a valid ordering?","options":["The graph must be connected","All nodes must have in-degree > 0","The number of sorted nodes must equal the total number of nodes","The graph must be a tree"],"correct":2,"explanation":"If the topological sort processes fewer nodes than exist, a cycle is present and no valid ordering exists. The check len(order) == num_nodes ensures all nodes were placed."},{"question":"What is the time complexity of the connected components solution using Union-Find with path compression?","options":["O(V²)","O(V + E)","O(V + E * α(n))","O(V * E)"],"correct":2,"explanation":"With path compression and union by rank, each find/union operation is amortized O(α(n)), where α is the inverse Ackermann function (effectively constant). Processing all edges gives O(V + E * α(n))."}]'></div>
<script src="../../../assets/javascripts/quiz.js"></script>
