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
