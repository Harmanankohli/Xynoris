---
title: Tree Basics
tags:
  - coding
  - dsa
  - trees
  - binary-tree
  - "difficulty: easy"
last_reviewed: 2026-07
---

# Tree Basics

???+ eli5 "🧸 Explain Like I'm 5"
    A binary tree is like a family tree where each person has at most two children. Most tree problems are solved by recursion: you trust that your function works correctly for smaller trees, then describe what to do at the current node using those results. "Invert a tree" — swap the left and right children, then recursively invert each subtree. That single recursive insight handles trees of any size.

## Algorithm Flow

```mermaid
flowchart TD
    Root["Root Node"] --> Check{"Empty?"}
    Check -->|Yes| Return["Return None"]
    Check -->|No| Swap["Swap Left ↔ Right"]
    Swap --> RecurseL["Recurse Left"]
    Swap --> RecurseR["Recurse Right"]
    RecurseL --> Done["Return Root"]
    RecurseR --> Done

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Invert Binary Tree (Easy)

**Problem:** Mirror a binary tree — swap left and right children at every node.

```python
def invert_tree(root: TreeNode | None) -> TreeNode | None:
    if not root:
        return None
    root.left, root.right = invert_tree(root.right), invert_tree(root.left)
    return root
```

**Time:** O(n) | **Space:** O(h) where h = height

---

## 2. Maximum Depth of Binary Tree (Easy)

**Problem:** Find the maximum depth (longest root-to-leaf path).

```python
def max_depth(root: TreeNode | None) -> int:
    if not root:
        return 0
    return 1 + max(max_depth(root.left), max_depth(root.right))
```

**Time:** O(n) | **Space:** O(h)

---

## 3. Diameter of Binary Tree (Easy)

**Problem:** Find the length of the longest path between any two nodes (number of edges).

**Approach:** At each node, the diameter passes through it is `left_height + right_height`. Track the global maximum.

```python
def diameter_of_binary_tree(root: TreeNode | None) -> int:
    diameter = 0

    def height(node: TreeNode | None) -> int:
        nonlocal diameter
        if not node:
            return 0
        left = height(node.left)
        right = height(node.right)
        diameter = max(diameter, left + right)
        return 1 + max(left, right)

    height(root)
    return diameter
```

**Time:** O(n) | **Space:** O(h)

**Key insight:** The longest path doesn't have to pass through the root — it can be entirely in a subtree.

---

## 4. Balanced Binary Tree (Easy)

**Problem:** Check if a binary tree is height-balanced (heights of subtrees differ by at most 1 at every node).

```python
def is_balanced(root: TreeNode | None) -> bool:
    def check(node: TreeNode | None) -> int:
        if not node:
            return 0
        left = check(node.left)
        right = check(node.right)
        if left == -1 or right == -1 or abs(left - right) > 1:
            return -1
        return 1 + max(left, right)

    return check(root) != -1
```

**Time:** O(n) | **Space:** O(h)

**Key insight:** Return -1 as a sentinel for "unbalanced" — avoids repeated height calculations.

---

## 5. Same Tree (Easy)

**Problem:** Check if two binary trees are structurally identical with the same values.

```python
def is_same_tree(p: TreeNode | None, q: TreeNode | None) -> bool:
    if not p and not q:
        return True
    if not p or not q or p.val != q.val:
        return False
    return is_same_tree(p.left, q.left) and is_same_tree(p.right, q.right)
```

**Time:** O(n) | **Space:** O(h)

---

## 6. Subtree of Another Tree (Easy)

**Problem:** Check if `subRoot` is a subtree of `root`.

```python
def is_subtree(root: TreeNode | None, sub_root: TreeNode | None) -> bool:
    if not root:
        return False
    if is_same_tree(root, sub_root):
        return True
    return is_subtree(root.left, sub_root) or is_subtree(root.right, sub_root)
```

**Time:** O(m·n) worst case | **Space:** O(h)

**Key insight:** Check `is_same_tree` at every node of the main tree. This is a composition of two simpler problems.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key insight that makes most tree problems solvable with recursion?", "options": ["Recursion is always easier", "A tree problem for the whole tree can usually be decomposed into solving the same problem for left and right subtrees, then combining results - this is the recursive subproblem structure", "Iteration is impossible for trees", "Trees are always small"], "correct": 1, "explanation": "Trees have natural recursive structure: (1) a tree is a node plus two subtrees (left and right), (2) most tree properties can be computed recursively - tree height = 1 + max(leftHeight, rightHeight), tree is valid BST = leftSubtree is BST AND rightSubtree is BST AND root value is between them, (3) base case is typically null node or leaf, (4) this divide-and-conquer approach reduces complex tree problems to simple recursion. The pattern: trust that recursion solves the subproblem (left subtree), then figure out how to combine it with right subtree and root. This is why tree problems are excellent for teaching recursion."}]'></div>

<div class="flashcard-deck" data-deck-id="tree-basics" data-cards='[
  {"front": "What is the recursive pattern for computing tree height?", "back": "Base case: null node returns 0. Recursive case: 1 + max(height(left), height(right)). This is the foundation for balanced tree, diameter, and max depth problems."},
  {"front": "How do you handle global state in recursive tree problems?", "back": "Use a nonlocal variable in a nested function. Track things like max diameter, max path sum, or is_balanced flag across recursive calls while returning per-subtree information."},
  {"front": "What is the sentinel pattern for balanced tree checking?", "back": "Return -1 from recursion when the subtree is unbalanced. If left or right returns -1, or their height difference exceeds 1, bubble up -1. Otherwise return the actual height."},
  {"front": "How does subtree checking compose with same-tree checking?", "back": "Check is_same_tree at every node of the main tree. If any node matches the subroot, return true. This is a DFS that calls the same-tree helper at each visited node."},
  {"front": "What is the diameter of a binary tree pattern?", "back": "The longest path between any two nodes. At each node, the path through it is left_height + right_height. Track the global max while computing heights recursively."}
]'></div>
