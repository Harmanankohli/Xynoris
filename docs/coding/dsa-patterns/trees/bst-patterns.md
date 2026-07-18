---
title: BST Patterns
tags:
  - coding
  - dsa
  - trees
  - bst
  - "difficulty: medium"
last_reviewed: 2026-07
---

# BST Patterns

???+ eli5 "🧸 Explain Like I'm 5"
    A Binary Search Tree keeps a sorted order baked into the tree shape: everything in the left subtree is smaller, everything in the right subtree is larger. That guarantee lets you search, insert, or find an ancestor in O(log n) without sorting. "Lowest Common Ancestor" — start at the root and ask: if both target nodes are smaller, go left; if both are larger, go right; if they split, the current node is their ancestor.

## Algorithm Flow

```mermaid
flowchart TD
    Root["Root"] --> Loop{"Node Exists?"}
    Loop -->|Yes| Cmp{"p, q vs root.val"}
    Cmp -->|Both Smaller| Left["Go Left"]
    Cmp -->|Both Larger| Right["Go Right"]
    Cmp -->|Split| Found["Return Root (LCA)"]
    Left --> Loop
    Right --> Loop
    Loop -->|No| NotFound["Return None"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 10. Lowest Common Ancestor of a BST (Medium)

**Problem:** Find the lowest common ancestor of two nodes in a BST.

```python
def lowest_common_ancestor(root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
    while root:
        if p.val < root.val and q.val < root.val:
            root = root.left
        elif p.val > root.val and q.val > root.val:
            root = root.right
        else:
            return root
```

**Time:** O(log n) average, O(n) worst | **Space:** O(1)

**Key insight:** The LCA is the split point where `p` and `q` diverge — one goes left, the other goes right (or one is the current node).

---

## 11. Validate Binary Search Tree (Medium)

**Problem:** Check if a binary tree is a valid BST.

**Approach:** DFS with valid range `[min, max]` passed down.

```python
def is_valid_bst(root: TreeNode | None) -> bool:
    def validate(node, lo, hi):
        if not node:
            return True
        if node.val <= lo or node.val >= hi:
            return False
        return validate(node.left, lo, node.val) and validate(node.right, node.val, hi)

    return validate(root, float('-inf'), float('inf'))
```

**Time:** O(n) | **Space:** O(h)

**Common mistake:** Only checking immediate children. A left child's entire subtree must be less than the root, not just the left child itself.

**Alternative:** Inorder traversal must be strictly increasing.

---

## 12. Kth Smallest Element in a BST (Medium)

**Problem:** Find the kth smallest value in a BST.

**Approach:** Inorder traversal gives sorted order. Return the kth element.

```python
def kth_smallest(root: TreeNode | None, k: int) -> int:
    stack = []
    curr = root
    while curr or stack:
        while curr:
            stack.append(curr)
            curr = curr.left
        curr = stack.pop()
        k -= 1
        if k == 0:
            return curr.val
        curr = curr.right
```

**Time:** O(h + k) | **Space:** O(h)

**Why iterative?** Can stop early at the kth element. Recursive traversal visits all nodes.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What property of Binary Search Trees makes many problems solvable more efficiently than general binary trees?", "options": ["BSTs are balanced", "The BST property (left < root < right) provides ordering - enabling O(log n) search, validation by checking ranges, and in-order traversal produces sorted output", "BSTs are smaller", "BST problems are easier"], "correct": 1, "explanation": "The BST property enables: (1) O(log n) search - compare with root and recurse left or right, no need to search both subtrees (vs O(n) in general trees), (2) range-based validation - when validating, pass valid ranges down recursively (left subtree must be < root, right must be > root), (3) in-order traversal gives sorted order - useful for kth smallest element, validate BST, (4) insert/delete operations maintain order. Many problems that are hard in general trees become efficient in BSTs by exploiting the ordering property. The pattern: use comparisons to eliminate half the search space."}]'></div>

<div class="flashcard-deck" data-deck-id="bst-patterns" data-cards='[
  {"front": "How do you find the lowest common ancestor in a BST?", "back": "Start at root. If both p and q are smaller, go left. If both larger, go right. If they split (one left, one right, or one equals root), the current node is the LCA. O(log n) average."},
  {"front": "How do you validate a BST?", "back": "DFS with valid range [lo, hi] passed down. Left subtree must be < root.val, right subtree must be > root.val. Initialize with (-inf, +inf). Also valid: inorder traversal is strictly increasing."},
  {"front": "What is the most common BST validation mistake?", "back": "Only checking immediate children instead of the entire subtree range. A left child's entire subtree must be less than the root, not just the left child itself."},
  {"front": "How do you find the kth smallest element in a BST?", "back": "Iterative inorder traversal. Use a stack, traverse to leftmost node. Process nodes in order, decrementing k. Return when k == 0. Can stop early unlike recursive traversal."},
  {"front": "How does BST search compare to binary search on an array?", "back": "Both are O(log n) and use the same concept of eliminating half the space. BST search uses comparisons with node values; array binary search uses mid-point indexing."}
]'></div>
