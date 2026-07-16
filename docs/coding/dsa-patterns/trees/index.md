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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are tree problems so common in coding interviews?", "options": ["Trees are heavily used in production", "Trees test recursion, pointer manipulation, multiple traversal techniques (DFS, BFS), and serve as building blocks for graphs - combining multiple fundamental skills in one problem type", "Tree problems are easiest", "Interviewers like drawing trees"], "correct": 1, "explanation": "Tree problems are popular because they test: (1) recursion - tree traversals are naturally recursive, testing recursive thinking and base cases, (2) pointer manipulation - nodes have left/right pointers, similar to linked lists but with branching, (3) multiple techniques - same problem can often be solved with DFS, BFS, or iterative approaches, testing algorithmic flexibility, and (4) they are building blocks - mastering tree traversals is prerequisite for graphs, which are generalized trees. A candidate who can solve tree problems demonstrates recursion, pointers, traversals, and algorithmic thinking - high signal per problem."}]'></div>


<div class="flashcard-deck" data-deck-id="index" data-cards='[{"front": "What are the three DFS traversal orders and their uses?", "back": "Preorder (root \u2192 left \u2192 right): serialize, copy tree. Inorder (left \u2192 root \u2192 right): BST sorted order. Postorder (left \u2192 right \u2192 root): compute subtree properties (height, sum)."}, {"front": "What is the tree DFS recursive template?", "back": "def dfs(node): if not node: return base. left = dfs(node.left); right = dfs(node.right); return combine(left, right, node.val)."}, {"front": "When should you use BFS over DFS for trees?", "back": "BFS when the problem mentions levels, shortest path from root, or you need to process all nodes at a given depth before deeper nodes."}, {"front": "What is the iterative inorder traversal pattern?", "back": "Push all left children onto a stack. Pop, process, then set current to right child. Repeat until stack empty and current is None."}, {"front": "What is the recursive tree diameter pattern?", "back": "At each node, compute height (1 + max(left, right)). Track global max of left + right (diameter through this node). Return height to parent."}]'></div>