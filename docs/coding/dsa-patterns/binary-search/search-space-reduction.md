---
title: Search Space Reduction
tags:
  - coding
  - dsa
  - binary-search
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Search Space Reduction

The most powerful binary search pattern: **binary search on the answer**. Instead of searching an array, you search the solution space.

???+ eli5 "🧸 Explain Like I'm 5"
    Search space reduction asks "what is the smallest/largest answer that still satisfies the condition?" Instead of testing every possible value, you binary search on the answer itself. Think of guessing a mystery speed: "Can Koko finish at speed 5? No. Speed 10? Yes. Speed 7? Yes. Speed 6? No — so the answer is 7." Ten guesses find the minimum in a million-option space. Any problem where "if X works, X+1 also works" can be solved this way.

## Algorithm Flowchart: Binary Search on Answer

```mermaid
flowchart TD
    Range["Define Answer Range\n[min, max]"] --> Check["Define Feasibility Check\nis_valid(mid) -> bool"]
    Check --> Loop{"left < right?"}
    Loop -->|Yes| Mid["mid = left + (right-left)//2"]
    Mid --> Valid{"is_valid(mid)?"}
    Valid -->|True| Right["right = mid\nTry Smaller"]
    Valid -->|False| Left["left = mid + 1\nNeed Larger"]
    Right --> Loop
    Left --> Loop
    Loop -->|No| Return["Return left\nMinimum Valid Answer"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 3. Koko Eating Bananas (Medium)

**Problem:** Koko has `h` hours to eat all bananas from `piles`. She eats at speed `k` bananas/hour (one pile per hour, rounding up). Find the minimum `k`.

**Approach:** Binary search on speed `k` from 1 to `max(piles)`. For each candidate `k`, check if all bananas can be eaten in `h` hours.

```python
import math

def min_eating_speed(piles: list[int], h: int) -> int:
    def can_finish(k: int) -> bool:
        return sum(math.ceil(p / k) for p in piles) <= h

    left, right = 1, max(piles)
    while left < right:
        mid = left + (right - left) // 2
        if can_finish(mid):
            right = mid
        else:
            left = mid + 1
    return left
```

**Time:** O(n · log(max(piles))) | **Space:** O(1)

**Key pattern:** "Binary search on answer" — the search space is the possible speeds, and `can_finish` is the monotonic predicate (false for small k, true for large k).

---

## 4. Find Minimum in Rotated Sorted Array (Medium)

**Problem:** Find the minimum element in a sorted array that was rotated at some pivot.

**Approach:** Compare `nums[mid]` with `nums[right]` to determine which half contains the minimum.

```python
def find_min(nums: list[int]) -> int:
    left, right = 0, len(nums) - 1
    while left < right:
        mid = left + (right - left) // 2
        if nums[mid] > nums[right]:
            left = mid + 1  # min is in right half
        else:
            right = mid     # min is in left half (including mid)
    return nums[left]
```

**Time:** O(log n) | **Space:** O(1)

**Key insight:** If `nums[mid] > nums[right]`, the rotation point (minimum) is to the right of mid. Otherwise, it's at mid or to the left.

---

## 5. Search in Rotated Sorted Array (Medium)

**Problem:** Find a target in a rotated sorted array.

**Approach:** Binary search — determine which half is sorted, then check if target falls in that half.

```python
def search(nums: list[int], target: int) -> int:
    left, right = 0, len(nums) - 1
    while left <= right:
        mid = left + (right - left) // 2
        if nums[mid] == target:
            return mid
        # Left half is sorted
        if nums[left] <= nums[mid]:
            if nums[left] <= target < nums[mid]:
                right = mid - 1
            else:
                left = mid + 1
        # Right half is sorted
        else:
            if nums[mid] < target <= nums[right]:
                left = mid + 1
            else:
                right = mid - 1
    return -1
```

**Time:** O(log n) | **Space:** O(1)

**Common mistake:** The condition `nums[left] <= nums[mid]` must use `<=` to handle the case where `left == mid`.

---

## 6. Time Based Key-Value Store (Medium)

**Problem:** Store key-value pairs with timestamps. Get the value at or before a given timestamp.

**Approach:** Dict of lists + binary search (`bisect_right - 1`) on timestamps.

```python
from collections import defaultdict
import bisect

class TimeMap:
    def __init__(self):
        self.store = defaultdict(list)  # key -> [(timestamp, value)]

    def set(self, key: str, value: str, timestamp: int) -> None:
        self.store[key].append((timestamp, value))

    def get(self, key: str, timestamp: int) -> str:
        entries = self.store.get(key, [])
        idx = bisect.bisect_right(entries, (timestamp, chr(127))) - 1
        return entries[idx][1] if idx >= 0 else ''
```

**Time:** O(log n) per `get`, O(1) per `set` | **Space:** O(n)

---

## 7. Median of Two Sorted Arrays (Hard)

**Problem:** Find the median of two sorted arrays in O(log(min(m,n))).

**Approach:** Binary search on the partition position in the smaller array. Partition both arrays so the left half contains exactly half the total elements.

```python
def find_median_sorted_arrays(nums1: list[int], nums2: list[int]) -> float:
    # Ensure nums1 is the shorter array
    if len(nums1) > len(nums2):
        nums1, nums2 = nums2, nums1

    m, n = len(nums1), len(nums2)
    total = m + n
    half = total // 2

    left, right = 0, m
    while left <= right:
        i = left + (right - left) // 2  # partition in nums1
        j = half - i                      # partition in nums2

        nums1_left = nums1[i - 1] if i > 0 else float('-inf')
        nums1_right = nums1[i] if i < m else float('inf')
        nums2_left = nums2[j - 1] if j > 0 else float('-inf')
        nums2_right = nums2[j] if j < n else float('inf')

        if nums1_left <= nums2_right and nums2_left <= nums1_right:
            # Found the correct partition
            if total % 2:
                return min(nums1_right, nums2_right)
            return (max(nums1_left, nums2_left) + min(nums1_right, nums2_right)) / 2
        elif nums1_left > nums2_right:
            right = i - 1
        else:
            left = i + 1

    raise ValueError("Input arrays are not sorted")
```

**Time:** O(log(min(m,n))) | **Space:** O(1)

**Key insight:** We partition both arrays so that the left half has exactly `half` elements. The median is determined by the boundary elements of the partition. Binary search on the partition position in the smaller array ensures O(log(min(m,n))).

**This is one of the hardest binary search problems.** Understand the partition concept thoroughly before attempting.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How do you apply binary search to answer space problems (e.g., minimum eating speed, smallest divisor)?", "options": ["You cannot use binary search on answer space", "Define the answer range [min, max], binary search on possible answers, and for each mid-value check if it satisfies the problem constraint - converging to the optimal answer", "Answer space problems require dynamic programming", "Brute force is faster"], "correct": 1, "explanation": "Answer space binary search pattern: (1) identify the range of possible answers - e.g., eating speed is [1, max(piles)], (2) define a monotonic check function - can I finish eating with speed k? If yes, try slower (search left); if no, must go faster (search right), (3) binary search the answer space - each iteration checks if mid-value works, (4) return the leftmost (minimum) or rightmost (maximum) valid answer. This reduces O(max_value × n) brute force to O(log(max_value) × n). The trick: you are not searching through data, you are searching through possible solutions, using binary search to efficiently find the optimal one."}]'></div>

<div class="flashcard-deck" data-deck-id="search-space-reduction" data-cards='[{"front": "What is the answer space binary search pattern?", "back": "Define answer range [min, max], create monotonic check function, binary search the answer space. Return leftmost valid for minimum or rightmost for maximum."},{"front": "How do you find minimum in rotated sorted array?", "back": "Compare nums[mid] with nums[right]. If nums[mid] > nums[right], min is in right half (left = mid + 1). Otherwise min is in left half (right = mid)."},{"front": "How do you search in a rotated sorted array?", "back": "Determine which half is sorted by comparing nums[left] with nums[mid]. If target falls in the sorted half, search there. Otherwise search the other half."},{"front": "What is the median of two sorted arrays pattern?", "back": "Binary search partition position in the smaller array so left half has exactly half of all elements. Median is determined by partition boundary values."},{"front": "How does the Koko eating bananas pattern generalize?", "back": "Any problem with a monotonic feasibility check where if X works, X+1 also works can be solved with answer space binary search."}]'></div>
