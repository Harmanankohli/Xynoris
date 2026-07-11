---
title: Interval Problems
tags:
  - coding
  - dsa
  - intervals
  - "difficulty: easy"
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Interval Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Interval problems work with time ranges like meetings on a calendar. "Do any meetings overlap?" — sort them by start time, then walk through the list comparing each meeting's start to the previous one's end. "Merge all overlapping meetings" — sort, then extend the current interval's end whenever the next one starts before it ends. The key is always: sort by start time first, then one linear scan handles everything.

## 1. Insert Interval (Medium)

**Problem:** Insert a new interval into a sorted list of non-overlapping intervals, merging if necessary.

```python
def insert(intervals: list[list[int]], new_interval: list[int]) -> list[list[int]]:
    result = []
    i = 0
    n = len(intervals)

    # Add intervals before overlap
    while i < n and intervals[i][1] < new_interval[0]:
        result.append(intervals[i])
        i += 1

    # Merge overlapping intervals
    while i < n and intervals[i][0] <= new_interval[1]:
        new_interval[0] = min(new_interval[0], intervals[i][0])
        new_interval[1] = max(new_interval[1], intervals[i][1])
        i += 1
    result.append(new_interval)

    # Add remaining intervals
    while i < n:
        result.append(intervals[i])
        i += 1

    return result
```

**Time:** O(n) | **Space:** O(n)

---

## 2. Merge Intervals (Medium)

**Problem:** Merge all overlapping intervals.

```python
def merge(intervals: list[list[int]]) -> list[list[int]]:
    intervals.sort()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

**Time:** O(n log n) | **Space:** O(n)

**ML connection:** Merging overlapping time windows for feature aggregation.

---

## 3. Non-Overlapping Intervals (Medium)

**Problem:** Find the minimum number of intervals to remove to make the rest non-overlapping.

**Approach:** Sort by end time. Count overlaps to remove (inverse of activity selection).

```python
def erase_overlap_intervals(intervals: list[list[int]]) -> int:
    intervals.sort(key=lambda x: x[1])
    count = 0
    prev_end = float('-inf')
    for start, end in intervals:
        if start >= prev_end:
            prev_end = end
        else:
            count += 1
    return count
```

**Time:** O(n log n) | **Space:** O(1)

**Key insight:** Greedily keep the interval that ends earliest — this leaves the most room for future intervals.

---

## 4. Meeting Rooms (Easy)

**Problem:** Determine if a person can attend all meetings (no overlaps).

```python
def can_attend_meetings(intervals: list[list[int]]) -> bool:
    intervals.sort()
    for i in range(1, len(intervals)):
        if intervals[i][0] < intervals[i-1][1]:
            return False
    return True
```

**Time:** O(n log n) | **Space:** O(1)

---

## 5. Meeting Rooms II (Medium)

**Problem:** Find the minimum number of conference rooms required.

**Approach:** Min-heap tracking end times, or sweep line with start/end events.

```python
import heapq

def min_meeting_rooms(intervals: list[list[int]]) -> int:
    intervals.sort()
    heap = []  # end times of ongoing meetings
    for start, end in intervals:
        if heap and heap[0] <= start:
            heapq.heapreplace(heap, end)
        else:
            heapq.heappush(heap, end)
    return len(heap)
```

**Time:** O(n log n) | **Space:** O(n)

**Answer:** The size of the heap at its peak = minimum rooms needed = maximum concurrent meetings.

---

## 6. Minimum Interval to Include Each Query (Hard)

**Problem:** For each query, find the smallest interval that contains it, or -1 if none.

**Approach:** Sort intervals by size, sort queries. Sweep with a min-heap.

```python
import heapq

def min_interval(intervals: list[list[int]], queries: list[int]) -> list[int]:
    intervals.sort()
    sorted_queries = sorted(enumerate(queries), key=lambda x: x[1])
    result = [-1] * len(queries)
    heap = []  # (size, end)
    i = 0

    for idx, q in sorted_queries:
        # Add intervals that start before or at q
        while i < len(intervals) and intervals[i][0] <= q:
            start, end = intervals[i]
            heapq.heappush(heap, (end - start + 1, end))
            i += 1
        # Remove intervals that end before q
        while heap and heap[0][1] < q:
            heapq.heappop(heap)
        if heap:
            result[idx] = heap[0][0]

    return result
```

**Time:** O((n+q) log n) | **Space:** O(n+q)
