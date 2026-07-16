---
title: Linked List
tags:
  - coding
  - dsa
  - linked-list
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Linked List

## TL;DR

Node-based sequential data structure. Three key techniques — **reversal**, **fast/slow pointers**, and **dummy head** — solve the vast majority of linked list problems.

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| Reverse a list or portion | Reversal (iterative or recursive) |
| Detect cycle / find middle | Fast/slow pointers |
| Insert/delete at head | Dummy head |
| Merge sorted lists | Merge with dummy head |

## Templates

### ListNode Definition

```python
class ListNode:
    def __init__(self, val: int = 0, next: 'ListNode | None' = None):
        self.val = val
        self.next = next
```

### Reversal (Iterative)

```python
def reverse_list(head: ListNode | None) -> ListNode | None:
    prev, curr = None, head
    while curr:
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt
    return prev
```

### Dummy Head

```python
def merge_two(l1: ListNode | None, l2: ListNode | None) -> ListNode | None:
    dummy = ListNode(0)
    curr = dummy
    while l1 and l2:
        if l1.val <= l2.val:
            curr.next = l1
            l1 = l1.next
        else:
            curr.next = l2
            l2 = l2.next
        curr = curr.next
    curr.next = l1 or l2
    return dummy.next
```

## Common Mistakes

- **Losing reference:** Always save `curr.next` before modifying it
- **Null pointer:** Check `node` and `node.next` before accessing
- **Off-by-one:** Count carefully when finding the nth node
- **Forgetting dummy.next:** Return `dummy.next`, not `dummy`

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do interviewers still test linked list problems when production systems rarely use custom linked list implementations?", "options": ["To make interviews harder", "Linked lists test pointer manipulation, edge case handling (null checks, single-node lists), and algorithmic thinking without array indexing - skills that transfer to trees, graphs, and complex data structure implementations", "Linked lists are heavily used in production", "Interviewers do not test linked lists anymore"], "correct": 1, "explanation": "Linked list problems test transferable skills: (1) pointer manipulation - understanding references, null checks, and pointer reassignment is critical for trees, graphs, and any complex data structure, (2) edge cases - handling null inputs, single-node lists, cycles teaches defensive programming, (3) in-place algorithms - reversing or rearranging without extra space teaches memory-efficient thinking, and (4) algorithmic patterns - fast/slow pointers for cycle detection transfers to other domains. While production rarely uses custom linked lists, the skills tested are fundamental for systems programming and complex data structure work."}]'></div>

<div class="flashcard-deck" data-deck-id="linked-list-index" data-cards='[{"front": "What are the three fundamental linked list techniques?", "back": "Reversal (iterative with three pointers), fast/slow pointers (cycle detection, middle finding), and dummy head (simplify edge cases for insertion/deletion at head)."}, {"front": "When should you use a dummy head node?", "back": "Whenever head can be modified or removed. Dummy head eliminates special-case handling for empty lists and first-node operations, making code cleaner and less error-prone."}, {"front": "What is the most common pointer mistake in linked lists?", "back": "Losing reference to the next node before reassigning current.next. Always save curr.next before modifying curr.next, otherwise the rest of the list becomes unreachable."}, {"front": "How does iterative reversal work?", "back": "Maintain three pointers: prev, curr, and nxt. Point curr.next backward to prev, then shift all pointers forward by one. The prev pointer becomes the new head when curr reaches null."}, {"front": "What is the merge pattern for sorted linked lists?", "back": "Use a dummy head and a curr pointer. Compare l1.val and l2.val, attach the smaller to curr.next, advance that list. Attach remaining nodes at the end. Return dummy.next."}]'></div>
