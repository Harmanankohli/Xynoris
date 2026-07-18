---
title: Classic Binary Search
tags:
  - coding
  - dsa
  - binary-search
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Classic Binary Search

???+ eli5 "🧸 Explain Like I'm 5"
    Binary search is like finding a word in a dictionary. Instead of reading every page, you open to the middle. If your word comes before the middle page, you throw away the right half. If it comes after, you throw away the left half. Repeat with the remaining half. You find any word in a dictionary in about 18 guesses even if it has a million pages — that's O(log n) in action.

## Algorithm Flowchart: Classic Binary Search

```mermaid
flowchart TD
    Input["Sorted nums[], target"] --> Loop{"left <= right?"}
    Loop -->|Yes| Mid["mid = left + (right-left)//2"]
    Mid --> Cmp{"nums[mid] vs target"}
    Cmp -->|Equal| Found["Return mid"]
    Cmp -->|Less| Left["left = mid + 1"]
    Cmp -->|Greater| Right["right = mid - 1"]
    Left --> Loop
    Right --> Loop
    Loop -->|No| NotFound["Return -1"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Binary Search (Easy)

**Problem:** Find the index of a target value in a sorted array.

All three template variations:

```python
# Exact match (standard)
def search(nums: list[int], target: int) -> int:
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

**Common mistake:** `mid = (left + right) // 2` can overflow in languages with fixed-width integers. Python doesn't have this issue, but it's good habit to use `left + (right - left) // 2`.

---

## 2. Search a 2D Matrix (Medium)

**Problem:** Search for a target in a matrix where each row is sorted and the first element of each row is greater than the last element of the previous row.

**Approach:** Treat the matrix as a flattened 1D sorted array. Map 1D index to 2D: `row = mid // cols, col = mid % cols`.

```python
def search_matrix(matrix: list[list[int]], target: int) -> bool:
    rows, cols = len(matrix), len(matrix[0])
    left, right = 0, rows * cols - 1

    while left <= right:
        mid = left + (right - left) // 2
        val = matrix[mid // cols][mid % cols]
        if val == target:
            return True
        elif val < target:
            left = mid + 1
        else:
            right = mid - 1

    return False
```

**Time:** O(log(m·n)) | **Space:** O(1)

**Alternative:** Staircase search from top-right corner — O(m+n) time. Move left if current > target, move down if current < target.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most common off-by-one error in binary search implementation?", "options": ["Using wrong variable names", "Incorrect boundary updates (mid vs. mid±1) or loop conditions (while left < right vs. left ≤ right) causing infinite loops or missing the target", "Binary search has no edge cases", "Overflow is the only issue"], "correct": 1, "explanation": "Classic binary search bugs: (1) boundary updates - using `right = mid` vs `right = mid - 1` changes loop termination and whether mid is included in the next range, (2) loop condition - `while left < right` vs `while left <= right` determines whether you check the last element, (3) what to return - return `left`, `right`, or check `arr[left]`? depends on variant (exact match vs. insertion point), (4) integer overflow - `mid = (left + right) / 2` overflows if large indices; use `mid = left + (right - left) / 2`. These cause subtle bugs - code looks right but fails on edge cases like single-element arrays or target at boundaries."}]'></div>

<div class="flashcard-deck" data-deck-id="classic-binary-search" data-cards='[{"front": "What is the exact-match binary search template?", "back": "while left <= right: compute mid = left + (right - left) // 2. If nums[mid] == target return mid. If nums[mid] < target: left = mid + 1. Else: right = mid - 1."},{"front": "How do you binary search a 2D matrix?", "back": "Treat the matrix as a flat 1D array. Convert 1D index to 2D with row = mid // cols, col = mid % cols."},{"front": "What is the staircase search alternative for sorted matrices?", "back": "Start from top-right corner. If current > target, move left. If current < target, move down. O(m+n) time."},{"front": "What is the difference between bisect_left and bisect_right?", "back": "bisect_left finds first index >= target. bisect_right finds last index where target can be inserted after the last occurrence."},{"front": "Why use left + (right - left) // 2 for mid calculation?", "back": "Prevents integer overflow in languages with fixed-width integers. Good cross-language habit."}]'></div>
