---
title: Trees
tags:
  - coding
  - dsa
  - trees
  - binary-tree
  - bst
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Trees

## TL;DR

Hierarchical data structure with two traversal paradigms: **DFS** (depth-first: preorder, inorder, postorder) and **BFS** (breadth-first: level-order). Most tree problems reduce to a traversal with some processing at each node.

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| Path properties (height, diameter, sum) | DFS |
| Level-order processing | BFS |
| BST property (sorted order) | Inorder traversal or range checking |
| Construct tree from traversals | Recursive with hash map |

## Templates

### DFS (Recursive)

```python
def dfs(node):
    if not node:
        return base_case
    left = dfs(node.left)
    right = dfs(node.right)
    return combine(left, right, node.val)
```

### BFS (Level-Order)

```python
from collections import deque

def bfs(root):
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

### Iterative Inorder

```python
def inorder(root):
    result = []
    stack = []
    curr = root
    while curr or stack:
        while curr:
            stack.append(curr)
            curr = curr.left
        curr = stack.pop()
        result.append(curr.val)
        curr = curr.right
    return result
```

## Decision Guide

| Scenario | Best Choice |
|---|---|
| Path problems (height, diameter, sum) | DFS |
| Level-order, shortest path from root | BFS |
| BST validation, sorted order | Inorder traversal |
| Construct from traversals | Recursive with index map |

## TreeNode Definition

```python
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right
```

## Common Mistakes

- **Null check:** Always handle `node is None` as base case
- **BST vs binary tree:** BST has `left < node < right` property; generic binary tree does not
- **Inorder for BST:** Gives sorted order — use this for validation and kth element problems
