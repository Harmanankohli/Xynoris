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


<div class="flashcard-deck" data-deck-id="index" data-cards='[{"front": "What three techniques solve most linked list problems?", "back": "Reversal (iterative with prev/curr/nxt), fast/slow pointers (cycle detection, middle), and dummy head (simplifies edge cases for insert/delete at head)."}, {"front": "Why use a dummy head node?", "back": "Eliminates special-case handling for inserting at or deleting the head node. The real head is always dummy.next. Return dummy.next at the end."}, {"front": "What is the iterative reversal pattern?", "back": "prev = None, curr = head. While curr: save nxt = curr.next, set curr.next = prev, advance prev = curr, curr = nxt. Return prev as new head."}, {"front": "What common mistake breaks linked list operations?", "back": "Losing the reference to curr.next before reassigning curr.next. Always save the next pointer before modifying the current nodes next."}, {"front": "How do you find the middle node in one pass?", "back": "Fast/slow pointers: slow moves 1 step, fast moves 2 steps. When fast reaches the end, slow is at the middle. For even length, slow is at the first middle."}]'></div>