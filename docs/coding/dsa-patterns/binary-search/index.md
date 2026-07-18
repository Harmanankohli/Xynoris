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

## Decision Flowchart

```mermaid
flowchart TD
    Start{"Sorted Data<br>or Monotonic Condition?"} -->|No| Other["Use Different Pattern"]
    Start -->|Yes| Exact{"Exact Value<br>or Boundary?"}
    Exact -->|Exact| ExactTmpl["Template: Exact Match<br>while left <= right"]
    Exact -->|Boundary| Bound{"First or<br>Last Occurrence?"}
    Bound -->|First| BisectL["Template: bisect_left<br>First >= target"]
    Bound -->|Last| BisectR["Template: bisect_right<br>Last <= target"]
    ExactTmpl --> Answer{"Answer Space<br>Search?"}
    BisectL --> Answer
    BisectR --> Answer
    Answer -->|Yes| BSA["Binary Search on Answer<br>Feasibility Check"]
    Answer -->|No| Done["Use Classic BS"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

<div class="flashcard-deck" data-deck-id="binary-search" data-cards='[{"front": "What is the key insight for when binary search applies?", "back": "Anytime there is a monotonic predicate that switches from false to true at some point in the search space."},{"front": "What are the four binary search templates?", "back": "Exact match (while left <= right), left bound/bisect_left, right bound/bisect_right, search space reduction."},{"front": "What problems can be solved with search space reduction?", "back": "Minimize maximum, find minimum satisfying condition. Binary search the answer space using a monotonic feasibility check."},{"front": "What is the most common binary search bug?", "back": "Using wrong boundary updates: right = mid vs right = mid - 1, or left < right vs left <= right."},{"front": "How do you choose between two-pointer and binary search for sorted pair finding?", "back": "Two pointers give O(n) time O(1) space. Binary search each element gives O(n log n). Two pointers is better for sorted arrays."}]'></div>
