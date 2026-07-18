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

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Linked List<br>Problem?"} --> Rev{"Reverse or<br>Reorder?"}
    Rev -->|Yes| RevP["Iterative Reversal<br>prev -> curr -> next"]
    Rev -->|No| Cycle{"Cycle or<br>Middle?"}
    Cycle -->|Yes| FSP["Fast/Slow Pointers<br>Floyd's Algorithm"]
    Cycle -->|No| Merge{"Merge or<br>Combine?"}
    Merge -->|Yes| Dummy["Dummy Head Pattern"]
    Merge -->|No| Remove{"Remove<br>Nth Node?"}
    Remove -->|Yes| TwoP["Fast/Slow with Dummy<br>Offset by n"]
    Remove -->|No| Op["Basic Operations<br>Pointer Manipulation"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

<div class="flashcard-deck" data-deck-id="linked-list" data-cards='[{"front": "What are the three fundamental linked list techniques?", "back": "Reversal (prev, curr, next), fast/slow pointers (cycle detection, find middle), dummy head (simplifies edge cases)."},{"front": "What signals indicate a linked list problem?", "back": "Reverse a list, detect cycle, find middle, insert/delete at head, merge sorted lists."},{"front": "What is the most common linked list mistake?", "back": "Losing reference to next node before modifying curr.next. Always save curr.next first."},{"front": "Why use a dummy head node?", "back": "Eliminates special-case handling for operations at the head. Return dummy.next."},{"front": "What is the iterative reversal template?", "back": "prev = None, curr = head. While curr: nxt = curr.next; curr.next = prev; prev = curr; curr = nxt. Return prev."}]'></div>
