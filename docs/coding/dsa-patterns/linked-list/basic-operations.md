---
title: Basic Linked List Operations
tags:
  - coding
  - dsa
  - linked-list
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Basic Linked List Operations

???+ eli5 "🧸 Explain Like I'm 5"
    A linked list is like a treasure hunt: each clue (node) tells you the location of the next clue. To reverse it, you walk through the chain and flip each arrow — instead of pointing forward, make it point backward. The trick is keeping track of three nodes at once: the one before, the current one, and the one after, so you don't lose the chain when you flip an arrow.

## Algorithm Flowchart: Linked List Reversal

```mermaid
flowchart TD
    Input["head"] --> Init["prev = None\ncurr = head"]
    Init --> Loop{"curr exists?"}
    Loop -->|Yes| Save["Save: nxt = curr.next"]
    Save --> Flip["curr.next = prev"]
    Flip --> Advance["prev = curr\ncurr = nxt"]
    Advance --> Loop
    Loop -->|No| Return["Return prev\nNew Head"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Reverse Linked List (Easy)

**Problem:** Reverse a singly linked list.

**Iterative:**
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

**Recursive:**
```python
def reverse_list_recursive(head: ListNode | None) -> ListNode | None:
    if not head or not head.next:
        return head
    new_head = reverse_list_recursive(head.next)
    head.next.next = head
    head.next = None
    return new_head
```

**Time:** O(n) | **Space:** O(1) iterative, O(n) recursive

---

## 2. Merge Two Sorted Lists (Easy)

**Problem:** Merge two sorted linked lists into one sorted list.

```python
def merge_two_lists(l1: ListNode | None, l2: ListNode | None) -> ListNode | None:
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

**Time:** O(n+m) | **Space:** O(1)

---

## 3. Reorder List (Medium)

**Problem:** Reorder `L0→L1→...→Ln` to `L0→Ln→L1→Ln-1→...`

**Approach:** Three steps — find middle, reverse second half, interleave.

```python
def reorder_list(head: ListNode | None) -> None:
    if not head or not head.next:
        return

    # Step 1: Find middle
    slow, fast = head, head
    while fast.next and fast.next.next:
        slow = slow.next
        fast = fast.next.next

    # Step 2: Reverse second half
    prev, curr = None, slow.next
    slow.next = None  # split the list
    while curr:
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt

    # Step 3: Interleave
    first, second = head, prev
    while second:
        tmp1, tmp2 = first.next, second.next
        first.next = second
        second.next = tmp1
        first = tmp1
        second = tmp2
```

**Time:** O(n) | **Space:** O(1)

**Key insight:** This problem combines three fundamental techniques: fast/slow pointer (find middle), reversal, and merge.

---

## 4. Remove Nth Node From End of List (Medium)

**Problem:** Remove the nth node from the end of the list.

**Approach:** Two pointers — advance the fast pointer `n` steps, then move both until fast reaches the end.

```python
def remove_nth_from_end(head: ListNode | None, n: int) -> ListNode | None:
    dummy = ListNode(0, head)
    fast = slow = dummy

    for _ in range(n + 1):
        fast = fast.next

    while fast:
        fast = fast.next
        slow = slow.next

    slow.next = slow.next.next
    return dummy.next
```

**Time:** O(n) single pass | **Space:** O(1)

**Why dummy head?** Handles the edge case where we remove the first node (n == length of list).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most common mistake in linked list manipulation?", "options": ["Using the wrong variable name", "Losing references to nodes before relinking them - breaking the chain and causing nodes to become unreachable or creating null pointer errors", "Linked lists are too simple for mistakes", "Using recursion"], "correct": 1, "explanation": "The most common mistake is losing references: (1) when reversing, if you do `current.next = prev` before saving `next = current.next`, you lose the rest of the list, (2) when deleting, if you do `prev.next = current.next` without checking if current is null, you get null pointer errors, (3) when merging, failing to save a pointer before relinking breaks one of the lists. The pattern: always save next pointers BEFORE modifying them. Linked list manipulation requires careful sequencing - one wrong line breaks everything."}]'></div>

<div class="flashcard-deck" data-deck-id="basic-operations" data-cards='[{"front": "What is the recursive reversal pattern?", "back": "new_head = reverse(head.next); head.next.next = head; head.next = None; return new_head. New head is the original tail."},{"front": "How do you merge two sorted linked lists?", "back": "Use a dummy head. Compare values, point current.next to the smaller, advance that list. Connect remainder after one list empties."},{"front": "What three techniques combine in reorder list?", "back": "Find middle (fast/slow), reverse second half, interleave first and second halves."},{"front": "How does two-pointer remove nth from end work?", "back": "Advance fast n+1 steps ahead (with dummy). Move both until fast is null. slow is before the node to remove."},{"front": "Why split the list in reorder list?", "back": "Setting slow.next = None creates two independent lists for clean interleaving of first and reversed second halves."}]'></div>
