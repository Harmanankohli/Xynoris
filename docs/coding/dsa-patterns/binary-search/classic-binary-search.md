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
