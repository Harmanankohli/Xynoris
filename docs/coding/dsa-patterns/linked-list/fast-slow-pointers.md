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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the fast-slow pointer technique (tortoise and hare) detect cycles in linked lists?", "options": ["It uses more memory", "If a cycle exists, the fast pointer (moving 2x speed) will eventually lap the slow pointer (moving 1x speed) inside the cycle, like runners on a circular track", "Cycles cannot be detected", "It requires extra space"], "correct": 1, "explanation": "Fast-slow pointer cycle detection works like runners on a track: (1) if there is no cycle, the fast pointer reaches the end (null) first, (2) if there IS a cycle, both pointers eventually enter the cycle and never leave, (3) once in the cycle, the fast pointer (moving 2 nodes/step) closes the gap with the slow pointer (moving 1 node/step) at a rate of 1 node/step, so they must eventually meet, (4) this works in O(n) time and O(1) space versus O(n) space with hash sets. The same technique finds the middle node (when fast reaches end, slow is at middle) and detects the cycle start with clever pointer resets."}]'></div>

<div class="flashcard-deck" data-deck-id="linked-list-fast-slow-pointers" data-cards='[{"front": "What problems does the fast/slow pointer technique solve?", "back": "Cycle detection, finding middle node, finding cycle start, and detecting duplicates in constrained arrays. All use O(n) time and O(1) space by having two pointers at different speeds."}, {"front": "How do you find the start of a cycle in a linked list?", "back": "Phase 1: find meeting point with fast/slow. Phase 2: reset one pointer to head, move both at speed 1. They meet at the cycle start. Distance from head to cycle start equals distance from meeting point to cycle start."}, {"front": "Why can Floyd's cycle detection be applied to array problems?", "back": "When array values are in range [1, n] and act as pointers to indices, a duplicate creates a cycle because two indices point to the same value. The duplicate IS the cycle start."}, {"front": "What does fast/slow finding middle enable?", "back": "Binary search on sorted linked lists, splitting lists for merge sort, reordering problems, and balanced BST construction. The middle becomes the root, left half is left subtree, right half is right subtree."}, {"front": "How does the math behind cycle detection work?", "back": "Let F = distance to cycle start, C = cycle length. When slow enters the cycle, fast is F steps ahead modulo C. They close at rate 1 step per iteration, meeting within C steps total."}]'></div>
