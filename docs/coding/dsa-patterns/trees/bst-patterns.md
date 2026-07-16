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

<div class="flashcard-deck" data-deck-id="trees-bst-patterns" data-cards='[{"front": "What is the LCA pattern in a BST?", "back": "Compare both node values with root. If both smaller, LCA is in left subtree. If both larger, LCA is in right subtree. If they diverge (one on each side), current root is the LCA. O(log n) with O(1) space."}, {"front": "How do you validate a BST correctly?", "back": "DFS with valid range [min, max] passed down. Left subtree values must be < node.val, right subtree > node.val. Just checking immediate children is insufficient — entire subtrees must satisfy the range."}, {"front": "What is the inorder approach for kth smallest in BST?", "back": "Inorder traversal visits nodes in sorted order. Stop early at the kth element. Iterative stack approach allows early termination; recursive visits all nodes. O(h + k) time, O(h) space."}, {"front": "Why is inorder traversal of a BST useful?", "back": "It produces elements in sorted order. This enables BST validation (check if traversal is strictly increasing), kth smallest/largest, reconstruct from sorted array, and range sum queries."}, {"front": "What BST property enables O(log n) operations?", "back": "The ordering invariant: all left descendants < node < all right descendants. This eliminates one subtree per comparison, halving the search space at each level like binary search on a sorted array."}]'></div>
