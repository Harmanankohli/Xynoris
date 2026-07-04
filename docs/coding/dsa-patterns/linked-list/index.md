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
