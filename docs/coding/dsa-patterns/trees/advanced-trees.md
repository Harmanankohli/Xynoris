---
title: Advanced Tree Problems
tags:
  - coding
  - dsa
  - trees
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Advanced Tree Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Advanced tree problems require reconstructing, serializing, or doing non-obvious traversals. "Build a tree from preorder and inorder" is like a puzzle: the first item in preorder is always the root; find that root in the inorder list — everything to its left is the left subtree, everything to the right is the right subtree. Recurse and the whole tree assembles itself. The insight is always: use one traversal to find the root, the other to split left vs. right.

## Algorithm Flow

```mermaid
flowchart TD
    Pre["Preorder Array"] --> Root["Root = preorder[0]"]
    Root --> Idx["Find Root in Inorder"]
    Idx --> Split["Split Inorder: Left/Right"]
    Split --> BuildL["Build Left Subtree"]
    Split --> BuildR["Build Right Subtree"]
    BuildL --> Done["Return Root"]
    BuildR --> Done

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 13. Construct Binary Tree from Preorder and Inorder (Medium)

**Problem:** Build a binary tree from its preorder and inorder traversals.

**Approach:** First element of preorder is the root. Find root in inorder to split left/right subtrees.

```python
def build_tree(preorder: list[int], inorder: list[int]) -> TreeNode | None:
    inorder_idx = {val: i for i, val in enumerate(inorder)}

    def build(pre_start, pre_end, in_start, in_end):
        if pre_start > pre_end:
            return None
        root_val = preorder[pre_start]
        root = TreeNode(root_val)
        mid = inorder_idx[root_val]
        left_size = mid - in_start
        root.left = build(pre_start + 1, pre_start + left_size, in_start, mid - 1)
        root.right = build(pre_start + left_size + 1, pre_end, mid + 1, in_end)
        return root

    return build(0, len(preorder) - 1, 0, len(inorder) - 1)
```

**Time:** O(n) with hash map | **Space:** O(n)

**Key insight:** Preorder's first element is always the root. Its position in inorder splits the array into left and right subtrees.

---

## 14. Binary Tree Maximum Path Sum (Hard)

**Problem:** Find the maximum path sum (any node to any node, not necessarily through root).

**Approach:** DFS returning max single-path sum (one direction), while updating global max with both paths through current node.

```python
def max_path_sum(root: TreeNode | None) -> int:
    max_sum = float('-inf')

    def dfs(node: TreeNode | None) -> int:
        nonlocal max_sum
        if not node:
            return 0
        left = max(0, dfs(node.left))   # clamp negative to 0
        right = max(0, dfs(node.right))
        max_sum = max(max_sum, node.val + left + right)
        return node.val + max(left, right)  # return single-path max

    dfs(root)
    return max_sum
```

**Time:** O(n) | **Space:** O(h)

**Key insight:** At each node, `node.val + left + right` is the best path *through* this node (for the global answer). `node.val + max(left, right)` is the best single-direction path (for the parent's computation).

**Common mistake:** Including negative path sums. Clamp to 0: `max(0, dfs(node.left))`.

---

## 15. Serialize and Deserialize Binary Tree (Hard)

**Problem:** Design an algorithm to serialize a tree to a string and deserialize it back.

**Approach:** Preorder traversal with null markers.

```python
class Codec:
    def serialize(self, root: TreeNode | None) -> str:
        result = []
        def preorder(node):
            if not node:
                result.append('null')
                return
            result.append(str(node.val))
            preorder(node.left)
            preorder(node.right)
        preorder(root)
        return ','.join(result)

    def deserialize(self, data: str) -> TreeNode | None:
        vals = iter(data.split(','))
        def build():
            val = next(vals)
            if val == 'null':
                return None
            node = TreeNode(int(val))
            node.left = build()
            node.right = build()
            return node
        return build()
```

**Time:** O(n) | **Space:** O(n)

**Key insight:** Using an iterator over the tokens makes the recursive deserialization clean — each recursive call consumes exactly the tokens it needs.

**ML connection:** Serializing model architectures (tree-structured neural networks), checkpoint formats.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes advanced tree problems harder than basic traversals?", "options": ["They use more nodes", "Advanced problems combine multiple techniques (DFS + backtracking, post-order + state passing), require tracking global state across recursion, or need complex condition checks at each node", "Advanced trees are unsolvable", "They just have deeper trees"], "correct": 1, "explanation": "Advanced tree problems add complexity through: (1) combining techniques - path sum III needs DFS + prefix sum tracking, serialize/deserialize needs traversal + string parsing, (2) global state - lowest common ancestor needs tracking both target nodes across recursion, (3) complex conditions - validate BST needs range passing down, diameter needs tracking both height and max path at each node, (4) post-order + state - many problems need left subtree result AND right subtree result before processing root (subtree sums, balanced tree). Basic problems test traversal; advanced problems test combining multiple concepts simultaneously."}]'></div>

<div class="flashcard-deck" data-deck-id="advanced-trees" data-cards='[
  {"front": "How do you construct a tree from preorder and inorder traversals?", "back": "Preorder first element is the root. Find root index in inorder using a hash map. Elements left of root index form left subtree, right form right subtree. Recurse with updated ranges."},
  {"front": "How does the maximum path sum algorithm work?", "back": "DFS returns the max single-direction path sum (node.val + max(0, left, right)). A nonlocal max_sum tracks the best path through each node (node.val + left + right). Clamp negative paths to 0."},
  {"front": "Why clamp negative child contributions to 0 in path sum?", "back": "A negative path sum can never improve the total path. max(0, dfs(node)) effectively says we will not include a negative subpath since including nothing (empty path) is better."},
  {"front": "What is the serialize/deserialize pattern for binary trees?", "back": "Preorder with null markers. Serialize: preorder DFS, append null for None. Deserialize: use an iterator over tokens, recursively build nodes. The null markers maintain structure."},
  {"front": "Why does the deserialization use an iterator?", "back": "Each recursive call consumes exactly the tokens it needs for its subtree. The iterator eliminates the need to track index or slice lists, making the code clean and correct."}
]'></div>
