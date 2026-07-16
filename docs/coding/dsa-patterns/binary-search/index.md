---
title: Binary Search
tags:
  - coding
  - dsa
  - binary-search
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Binary Search

## TL;DR

Halve the search space each iteration for O(log n) time. Works on sorted arrays and, more generally, whenever there's a **monotonic predicate** — a condition that's false then true (or vice versa) as you move through the search space.

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| Sorted array, find element | Classic binary search |
| "Minimize the maximum" | Binary search on answer |
| "Find the minimum that satisfies" | Binary search on answer |
| Monotonic predicate (false→true) | Binary search on search space |

## Templates

### Template 1: Exact Match

```python
def binary_search(nums: list[int], target: int) -> int:
    left, right = 0, len(nums) - 1
    while left <= right:
        mid = left + (right - left) // 2
        if nums[mid] == target:
            return mid
        elif nums[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
```

### Template 2: Left Bound (bisect_left)

Find the first element >= target.

```python
def bisect_left(nums: list[int], target: int) -> int:
    left, right = 0, len(nums)
    while left < right:
        mid = left + (right - left) // 2
        if nums[mid] < target:
            left = mid + 1
        else:
            right = mid
    return left
```

### Template 3: Right Bound (bisect_right)

Find the last element <= target.

```python
def bisect_right(nums: list[int], target: int) -> int:
    left, right = 0, len(nums)
    while left < right:
        mid = left + (right - left) // 2
        if nums[mid] <= target:
            left = mid + 1
        else:
            right = mid
    return left - 1
```

### Template 4: Search Space Reduction

Binary search on the answer — when you can verify a candidate in O(n).

```python
def binary_search_answer(min_val, max_val, is_valid):
    left, right = min_val, max_val
    while left < right:
        mid = left + (right - left) // 2
        if is_valid(mid):
            right = mid      # try smaller
        else:
            left = mid + 1   # need larger
    return left
```

## Key Insight

Binary search works whenever there's a **monotonic condition** — not just sorted arrays. If you can define a predicate that's false for small values and true for large values (or vice versa), binary search finds the boundary.

## Common Mistakes

- **Integer overflow:** Use `left + (right - left) // 2` instead of `(left + right) // 2`
- **Infinite loop:** When `left < right` with `left = mid`, always use `left + (right - left) // 2` (floor)
- **Off-by-one:** `left <= right` (exact match) vs `left < right` (bound search) — the template differs

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When can you apply binary search beyond the classic search in a sorted array?", "options": ["Never, binary search only works on sorted arrays", "Anytime you can define a monotonic property - a condition that changes from false to true (or vice versa) as you move through the search space, even if the array is not explicitly sorted", "Binary search requires special data structures", "Only on numeric arrays"], "correct": 1, "explanation": "Binary search applies to any monotonic search space: (1) classic - sorted array where `arr[mid] < target` is monotonic, (2) search space reduction - find minimum in rotated sorted array has a monotonic property (which half is sorted?), (3) answer space - minimum eating speed where `canFinishWithSpeed(k)` is monotonic (if speed k works, all speeds > k work), (4) matrix - search 2D matrix where rows and columns are sorted. The pattern: if you can define a boolean condition that is monotonic over the search space, you can binary search. This is why binary search solves 50+ diverse problems beyond sorted array search."}]'></div>

<div class="flashcard-deck" data-deck-id="binary-search-index" data-cards='[{"front": "What signal words indicate a binary search problem beyond sorted arrays?", "back": "Minimize maximum, maximize minimum, find the boundary where a monotonic condition flips. These all suggest binary search on the answer space, not just sorted array search."}, {"front": "What is a monotonic predicate and why does it matter for binary search?", "back": "A condition that changes from false to true (or vice versa) exactly once. Any problem with a monotonic predicate can be solved with binary search, even without sorted data."}, {"front": "How do you choose between exact match and bound search templates?", "back": "Exact match (left <= right) returns -1 if not found. Left bound (bisect_left) finds first >= target. Right bound (bisect_right) finds last <= target. The loop condition and return value differ."}, {"front": "What is the most common binary search bug?", "back": "Off-by-one errors in boundary updates. Using mid vs mid+1 vs mid-1 incorrectly causes infinite loops or missed targets. Always verify with single-element and two-element arrays."}, {"front": "How does binary search on answer work?", "back": "Define a feasible range [min, max], test mid, and binary search toward the optimal answer. The check function must be monotonic: if mid works, all larger (or smaller) values also work."}]'></div>
