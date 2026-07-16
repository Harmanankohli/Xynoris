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


<div class="flashcard-deck" data-deck-id="classic-binary-search" data-cards='[{"front": "What is the most common binary search off-by-one bug?", "back": "Using right = mid instead of right = mid - 1 (or vice versa) changes whether mid is included in the next range. The template must match the search variant (exact vs bound)."}, {"front": "How do you search a row-sorted 2D matrix with binary search?", "back": "Treat the matrix as a flat sorted array of size m*n. Map 1D index to 2D: row = mid // cols, col = mid % cols. Alternatively, staircase search from top-right corner."}, {"front": "When should you use while left <= right vs while left < right?", "back": "left <= right is for exact match (search returns -1 if not found). left < right is for bound search (always finds something \u2014 the boundary point)."}, {"front": "What does each template return when the target is not found?", "back": "Exact match returns -1. Left-bound (bisect_left) returns insertion position. Right-bound (bisect_right) returns insertion position + 1."}, {"front": "What is the staircase search pattern for 2D matrices?", "back": "Start at top-right corner. If current > target, move left (smaller column). If current < target, move down (larger row). O(m+n) time."}]'></div>