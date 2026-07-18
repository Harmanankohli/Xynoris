---
title: BFS Patterns
tags:
  - coding
  - dsa
  - trees
  - bfs
  - "difficulty: medium"
last_reviewed: 2026-07
---

# BFS Patterns

???+ eli5 "🧸 Explain Like I'm 5"
    Tree BFS visits nodes level by level — like reading a family tree generation by generation. You use a queue: start with the root, then process each node, adding its children to the back of the queue before moving on. By the time you pop a node, all its siblings from the same generation have already been processed. This naturally answers "print all nodes by depth" and "find the shortest path in an unweighted tree."

## Algorithm Flow

```mermaid
flowchart TD
    Root["Root"] --> Queue["Init Queue"]
    Queue --> Loop{"Queue Empty?"}
    Loop -->|No| Level["Process Level"]
    Level --> Nodes["Pop All Nodes at Level"]
    Nodes --> Children["Add Children to Queue"]
    Children --> Record["Record Level Values"]
    Record --> Loop
    Loop -->|Yes| Result["Return Levels"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 7. Binary Tree Level Order Traversal (Medium)

**Problem:** Return the level order traversal of a binary tree's node values.

```python
from collections import deque

def level_order(root: TreeNode | None) -> list[list[int]]:
    if not root:
        return []
    result = []
    queue = deque([root])
    while queue:
        level = []
        for _ in range(len(queue)):
            node = queue.popleft()
            level.append(node.val)
            if node.left: queue.append(node.left)
            if node.right: queue.append(node.right)
        result.append(level)
    return result
```

**Time:** O(n) | **Space:** O(n)

**Key technique:** Process the queue in batches of `len(queue)` to separate levels.

**Variations:**
- **Zigzag level order:** Alternate left-to-right and right-to-left per level
- **Bottom-up level order:** Reverse the result at the end

---

## 8. Binary Tree Right Side View (Medium)

**Problem:** Return the values visible from the right side of the tree (last node at each level).

**Approach 1:** BFS — take the last element of each level.

```python
from collections import deque

def right_side_view(root: TreeNode | None) -> list[int]:
    if not root:
        return []
    result = []
    queue = deque([root])
    while queue:
        for i in range(len(queue)):
            node = queue.popleft()
            if node.left: queue.append(node.left)
            if node.right: queue.append(node.right)
        result.append(node.val)  # last node in level
    return result
```

**Approach 2:** DFS — visit right before left, record the first node at each depth.

```python
def right_side_view_dfs(root: TreeNode | None) -> list[int]:
    result = []
    def dfs(node, depth):
        if not node:
            return
        if depth == len(result):
            result.append(node.val)
        dfs(node.right, depth + 1)
        dfs(node.left, depth + 1)
    dfs(root, 0)
    return result
```

**Time:** O(n) | **Space:** O(h)

---

## 9. Count Good Nodes in Binary Tree (Medium)

**Problem:** A node is "good" if no ancestor has a greater value. Count good nodes.

```python
def good_nodes(root: TreeNode | None) -> int:
    def dfs(node: TreeNode | None, max_so_far: int) -> int:
        if not node:
            return 0
        count = 1 if node.val >= max_so_far else 0
        new_max = max(max_so_far, node.val)
        return count + dfs(node.left, new_max) + dfs(node.right, new_max)

    return dfs(root, float('-inf'))
```

**Time:** O(n) | **Space:** O(h)

**Key insight:** Track the maximum value on the path from root. A node is "good" if its value >= this maximum.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When should you choose BFS over DFS for tree problems?", "options": ["BFS is always better", "Use BFS when you need level-order traversal, shortest path in unweighted trees, or processing nodes level-by-level - BFS uses a queue while DFS uses recursion/stack", "DFS is always better", "BFS and DFS are identical"], "correct": 1, "explanation": "Choose BFS when: (1) problem explicitly mentions levels (level-order traversal, level averages, zigzag traversal), (2) shortest path is needed (BFS finds shortest path in unweighted graphs/trees), (3) you need to process nodes level-by-level before going deeper, (4) right-side view or leftmost value at each level. BFS uses a queue and processes all nodes at depth d before depth d+1. DFS uses recursion/stack and goes deep first. BFS code pattern: `queue = [root]; while queue: for _ in range(len(queue)): node = queue.pop(0); process; add children to queue`."}]'></div>

<div class="flashcard-deck" data-deck-id="bfs-patterns" data-cards='[
  {"front": "What is the BFS level-order traversal pattern?", "back": "Use a queue. Process in batches of len(queue) to separate levels. For each level, iterate over current queue elements, pop each, process it, and add its children to the queue."},
  {"front": "How do you get the right-side view of a tree?", "back": "BFS approach: take the last node of each level (node.val after processing all nodes in that level). DFS approach: visit right before left and record the first node at each depth."},
  {"front": "How do you count good nodes in a binary tree?", "back": "DFS tracking the maximum value seen on the path from root. A node is good if its value >= current path max. Update max_so_far and recurse to children."},
  {"front": "What are variations of level-order traversal?", "back": "Zigzag level order: alternate left-to-right and right-to-left per level. Bottom-up level order: reverse the result. Level averages: compute average of each level's node values."},
  {"front": "How does DFS solve right-side view differently from BFS?", "back": "DFS visits right child first. The first node visited at each new depth is the rightmost node at that depth. Uses O(h) space instead of O(w) where h=height, w=max width."}
]'></div>
