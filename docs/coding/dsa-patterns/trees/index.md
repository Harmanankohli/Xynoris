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

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Tree Problem?"} --> Search{"Search /<br>Query?"}
    Search -->|Yes| BST{"BST?"}
    BST -->|Yes| BSTSrch["O(log n) Compare+Recurse"]
    BST -->|No| BFSDFS{"BFS or DFS?"}
    Search -->|No| BFSDFS
    BFSDFS -->|BFS| Level["BFS Queue<br>Level-Order / Shortest Path"]
    BFSDFS -->|DFS| Path{"Path Property?"}
    Path -->|Height/Diameter| Post["Post-order DFS<br>Combine Left+Right"]
    Path -->|Root-to-Leaf| Pre["Pre-order DFS<br>Pass State Down"]
    BFSDFS -->|Inorder| Sort["Inorder DFS<br>Sorted Order (BST)"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

<div class="flashcard-deck" data-deck-id="trees" data-cards='[{"front": "What are the two main tree traversal paradigms?", "back": "DFS (preorder, inorder, postorder) for path properties. BFS (level-order) for shortest path and level processing."},{"front": "When should you use DFS vs BFS?", "back": "DFS for path problems (height, diameter, sum). BFS for level-order processing, shortest path from root."},{"front": "What is the recursive DFS template?", "back": "def dfs(node): if not node: return base; left = dfs(node.left); right = dfs(node.right); return combine(left, right, node.val)."},{"front": "What is unique about BST vs generic binary trees?", "back": "BST property: left < node < right enables O(log n) search and inorder gives sorted output."},{"front": "What is the iterative inorder pattern?", "back": "Use a stack. Go leftmost pushing each node. Pop, process, go right. Can stop early for kth smallest."}]'></div>
