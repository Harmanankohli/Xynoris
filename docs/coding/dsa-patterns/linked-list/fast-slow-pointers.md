---
title: Fast/Slow Pointers
tags:
  - coding
  - dsa
  - linked-list
  - cycle-detection
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Fast/Slow Pointers

???+ eli5 "🧸 Explain Like I'm 5"
    The fast/slow pointer trick uses two runners on the same track: a tortoise and a hare. The hare moves two steps for every one step the tortoise takes. If there's a loop in the track, the hare will lap the tortoise and they'll meet inside the loop. If there's no loop, the hare reaches the end first. This simple race detects cycles in O(n) time with no extra memory.

## 5. Linked List Cycle (Easy)

**Problem:** Determine if a linked list has a cycle.

**Approach:** Floyd's cycle detection — slow moves 1 step, fast moves 2 steps. If they meet, there's a cycle.

```python
def has_cycle(head: ListNode | None) -> bool:
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False
```

**Time:** O(n) | **Space:** O(1)

**Follow-up: Find cycle start.** Reset one pointer to head, move both at speed 1. They meet at the cycle start.

```python
def detect_cycle(head: ListNode | None) -> ListNode | None:
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            # Find cycle start
            slow = head
            while slow is not fast:
                slow = slow.next
                fast = fast.next
            return slow
    return None
```

**Why it works:** Let `F` = distance to cycle start, `C` = cycle length. When slow enters the cycle, fast is at position `(F + k) mod C` in the cycle. They meet after `C - k` more steps. From the meeting point, the distance to the cycle start equals `F` — same as from head.

---

## 6. Find the Duplicate Number (Medium)

**Problem:** Given an array of `n+1` integers in range `[1, n]`, find the duplicate. Cannot modify the array.

**Approach:** Treat array values as next pointers — `nums[i]` points to index `nums[i]`. This creates a linked list with a cycle. The duplicate is the cycle start.

```python
def find_duplicate(nums: list[int]) -> int:
    # Phase 1: Find intersection point
    slow = fast = nums[0]
    while True:
        slow = nums[slow]
        fast = nums[nums[fast]]
        if slow == fast:
            break

    # Phase 2: Find cycle start
    slow = nums[0]
    while slow != fast:
        slow = nums[slow]
        fast = nums[fast]

    return slow
```

**Time:** O(n) | **Space:** O(1)

**Key insight:** Converting an array problem to a linked list cycle problem. Since values are in `[1, n]` and there are `n+1` elements, by pigeonhole there must be a duplicate. The duplicate creates a cycle because two indices point to the same value.

**Common mistake:** Starting `slow = nums[0]` in phase 2, not `slow = 0` — the value at index 0 is not necessarily the cycle start.
