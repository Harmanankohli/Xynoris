---
title: Sorting & Searching for ML Interviews
tags:
  - coding
  - dsa
  - sorting
  - "difficulty: intermediate"
---

# Sorting & Searching for ML Interviews

Sorting and searching underpin data preprocessing, nearest-neighbor lookup, and model evaluation in ML. Interview problems test efficient selection, comparison-based sorting, and binary search variants that map directly to ML pipelines.

## Core Concepts

### Sorting Fundamentals

Comparison-based sorting has an Ω(n log n) lower bound. Non-comparison sorts (counting, radix) can achieve O(n) for bounded-range integers.

**Key algorithms:**
- **Quicksort:** O(n log n) average, O(n²) worst. In-place, cache-friendly. Used in many standard libraries.
- **Mergesort:** O(n log n) guaranteed. Stable, but O(n) extra space. Preferred for linked lists and external sorting.
- **Heapsort:** O(n log n) guaranteed. In-place, but poor cache locality.
- **Timsort:** O(n log n). Hybrid mergesort/insertion sort. Python and Java default. Exploits existing order.

### Binary Search

Binary search works on any monotonic predicate, not just sorted arrays. The key insight: if you can define a condition that is false for the first k elements and true for the rest, binary search finds k.

## Problem 1: K-th Largest Element (Top-K Selection)

Find the k-th largest element without fully sorting. This is fundamental to top-K retrieval in recommendation systems and beam search.

```python
import random

def kth_largest(nums: list[int], k: int) -> int:
    def quickselect(left, right, k_smallest):
        if left == right:
            return nums[left]
        pivot_idx = random.randint(left, right)
        nums[pivot_idx], nums[right] = nums[right], nums[pivot_idx]
        pivot = nums[right]
        store_idx = left
        for i in range(left, right):
            if nums[i] <= pivot:
                nums[store_idx], nums[i] = nums[i], nums[store_idx]
                store_idx += 1
        nums[store_idx], nums[right] = nums[right], nums[store_idx]
        if store_idx == k_smallest:
            return nums[store_idx]
        elif store_idx < k_smallest:
            return quickselect(store_idx + 1, right, k_smallest)
        else:
            return quickselect(left, store_idx - 1, k_smallest)

    return quickselect(0, len(nums) - 1, len(nums) - k)
```

**Time:** O(n) average, O(n²) worst | **Space:** O(1)

**ML Application:** Selecting top-K candidates in retrieval systems. Finding median for robust statistics. Pruning lowest-magnitude weights in model compression.

## Problem 2: Binary Search on Answer Space (Hyperparameter Tuning)

Binary search on a monotonic predicate. This pattern applies to finding optimal thresholds, learning rates, and capacities.

```python
def binary_search_answer(low: int, high: int, check: callable) -> int:
    while low < high:
        mid = (low + high) // 2
        if check(mid):
            high = mid
        else:
            low = mid + 1
    return low

# Example: Find minimum capacity to ship packages within d days
def min_ship_capacity(weights: list[int], days: int) -> int:
    def can_ship(capacity):
        current_load = 0
        days_needed = 1
        for w in weights:
            if current_load + w > capacity:
                days_needed += 1
                current_load = 0
            current_load += w
        return days_needed <= days

    return binary_search_answer(max(weights), sum(weights), can_ship)
```

**Time:** O(n log(sum - max)) | **Space:** O(1)

**ML Application:** Finding minimum batch size for target throughput. Tuning regularization strength for target sparsity. Selecting number of clusters for target silhouette score.

## Problem 3: Merge Sort (Stable Sorting for Multi-Key Ordering)

Implement merge sort. Stability matters when sorting by multiple keys (e.g., sort by loss, then by sample index).

```python
def merge_sort(arr: list[int]) -> list[int]:
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return merge(left, right)

def merge(left: list[int], right: list[int]) -> list[int]:
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result
```

**Time:** O(n log n) | **Space:** O(n)

**ML Application:** Stable sorting for reproducible data preprocessing. External sorting for datasets that don't fit in memory. Merge-based operations in distributed training.

## Problem 4: Search in Rotated Sorted Array (Discontinuous Monotonic Search)

Search in an array that was sorted then rotated. This tests handling non-standard monotonic conditions.

```python
def search_rotated(nums: list[int], target: int) -> int:
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        # Left half is sorted
        if nums[lo] <= nums[mid]:
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        # Right half is sorted
        else:
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1
```

**Time:** O(log n) | **Space:** O(1)

**ML Application:** Searching in cyclic learning rate schedules. Finding values in piecewise-linear activation functions. Querying time-series data with periodic resets.

## Problem 5: Find Peak Element (Local Optima Detection)

Find any peak element (greater than its neighbors). This models finding local optima in loss landscapes.

```python
def find_peak(nums: list[int]) -> int:
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < nums[mid + 1]:
            lo = mid + 1
        else:
            hi = mid
    return lo
```

**Time:** O(log n) | **Space:** O(1)

**ML Application:** Detecting peaks in activation landscapes. Finding optimal thresholds in precision-recall curves. Mode finding in distributions.

## Problem 6: Interval Scheduling (Resource Allocation for Training Jobs)

Given intervals, find the maximum number of non-overlapping intervals. This directly models scheduling training jobs on shared GPUs.

```python
def max_non_overlap(intervals: list[tuple[int, int]]) -> int:
    intervals.sort(key=lambda x: x[1])
    count = 0
    last_end = float("-inf")
    for start, end in intervals:
        if start >= last_end:
            count += 1
            last_end = end
    return count
```

**Time:** O(n log n) | **Space:** O(1)

**ML Application:** GPU job scheduling. Selecting non-overlapping time windows for data collection. Merging overlapping predictions in object detection (NMS-like).

## Problem 7: Count Inversions (Ranking Agreement)

Count pairs (i, j) where i < j but arr[i] > arr[j]. This measures how "unsorted" an array is, directly related to ranking correlation.

```python
def count_inversions(arr: list[int]) -> int:
    def merge_count(arr):
        if len(arr) <= 1:
            return arr, 0
        mid = len(arr) // 2
        left, left_inv = merge_count(arr[:mid])
        right, right_inv = merge_count(arr[mid:])
        merged = []
        inversions = left_inv + right_inv
        i = j = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                inversions += len(left) - i
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, inversions

    _, total = merge_count(arr)
    return total
```

**Time:** O(n log n) | **Space:** O(n)

**ML Application:** Computing Kendall's tau rank correlation. Measuring agreement between model rankings. Evaluating sorting quality in recommendation systems.

## Problem 8: Median of Two Sorted Arrays (Efficient Aggregation)

Find the median of two sorted arrays in O(log(min(m,n))). This tests advanced binary search on merged data.

```python
def find_median_sorted_arrays(nums1: list[int], nums2: list[int]) -> float:
    if len(nums1) > len(nums2):
        nums1, nums2 = nums2, nums1
    m, n = len(nums1), len(nums2)
    lo, hi = 0, m
    while lo <= hi:
        cut1 = (lo + hi) // 2
        cut2 = (m + n + 1) // 2 - cut1
        left1 = float("-inf") if cut1 == 0 else nums1[cut1 - 1]
        left2 = float("-inf") if cut2 == 0 else nums2[cut2 - 1]
        right1 = float("inf") if cut1 == m else nums1[cut1]
        right2 = float("inf") if cut2 == n else nums2[cut2]
        if left1 <= right2 and left2 <= right1:
            if (m + n) % 2 == 0:
                return (max(left1, left2) + min(right1, right2)) / 2
            else:
                return max(left1, left2)
        elif left1 > right2:
            hi = cut1 - 1
        else:
            lo = cut1 + 1
    raise ValueError("Input arrays are not sorted")
```

**Time:** O(log(min(m,n))) | **Space:** O(1)

**ML Application:** Merging sorted score lists from multiple models. Computing statistics across distributed datasets. Combining ranked results from ensemble models.

## Interview Tips

1. **Binary search is more than arrays:** Any monotonic predicate can be binary searched. Think "can I achieve X with budget Y?" and binary search on Y.
2. **Know your sort's properties:** Stability (mergesort yes, heapsort no), worst-case (quicksort O(n²)), space (quicksort O(log n), mergesort O(n)).
3. **Selection over sorting:** If you only need the top-K, don't sort the whole array. Use quickselect or a heap.
4. **ML applications matter:** When you solve a sorting problem, mention how it applies to data preprocessing, model evaluation, or retrieval systems.
5. **Practice invariants:** Binary search correctness depends on loop invariants. Always define what lo and hi mean and when the search terminates.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What is the average time complexity of quickselect for finding the k-th largest element?","options":["O(n log n)","O(n)","O(n²)","O(k)"],"correct":1,"explanation":"Quickselect has O(n) average time because it only recurses into one side of the partition. The expected work follows the geometric series n + n/2 + n/4 + ... = 2n, giving O(n). Worst case is O(n²)."},{"question":"What is the key insight behind binary search on answer space?","options":["The array must be sorted","Any monotonic predicate can be binary searched","It only works on integers","It requires O(n) extra space"],"correct":1,"explanation":"Binary search works on any monotonic predicate, not just sorted arrays. If a condition is false for the first k values and true for the rest, binary search efficiently finds the boundary k."},{"question":"Why is merge sort preferred over quicksort for linked lists?","options":["Merge sort is faster for linked lists","Merge sort is stable and does not require random access","Quicksort cannot be implemented on linked lists","Merge sort uses less memory for linked lists"],"correct":1,"explanation":"Merge sort is stable and accesses elements sequentially, which suits linked lists. Quicksort relies on random access for efficient partitioning, which linked lists do not support."},{"question":"In the rotated sorted array search, how do you determine which half is sorted?","options":["Compare mid with the target","Compare nums[lo] with nums[mid]","Check if the array length is even or odd","Compare nums[mid] with nums[hi]"],"correct":1,"explanation":"If nums[lo] <= nums[mid], the left half is sorted. Otherwise, the right half is sorted. This comparison lets you determine which half to search based on where the target falls."},{"question":"What does the count inversions algorithm measure?","options":["The number of duplicate elements","The number of pairs (i,j) where i < j but arr[i] > arr[j]","The number of sorted elements","The number of swaps needed for bubble sort"],"correct":1,"explanation":"Inversions count pairs that are out of order. This measure is equivalent to Kendall\\'s tau rank correlation and indicates how far an array is from being sorted. The merge-sort based algorithm computes it in O(n log n)."}]'></div>
<script src="../../../assets/javascripts/quiz.js"></script>
