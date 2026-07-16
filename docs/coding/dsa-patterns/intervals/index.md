---
title: Intervals
tags:
  - coding
  - dsa
  - intervals
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Intervals

## TL;DR

Problems involving ranges `[start, end]`. The key technique is **sort + sweep** — sort by start (or end) time, then process sequentially.

## Template

```python
def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    intervals.sort()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:  # overlap
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

## Types

| Type | Sort By | Example |
|---|---|---|
| Merge overlapping | Start time | Merge Intervals |
| Insert into sorted | Start time | Insert Interval |
| Find conflicts | Start time | Non-Overlapping Intervals |
| Count concurrent | Start + End events | Meeting Rooms II |

## ML Connection

- **Time-range feature engineering**: computing overlap counts between user sessions or event windows
- **Event overlap detection**: finding concurrent requests in serving systems, detecting conflicting scheduled training jobs
- **Scheduling in ML pipelines**: allocating GPU time slots, managing data processing windows, coordinating distributed training across time intervals

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are interval problems a distinct category, and what is the common pattern?", "options": ["Intervals are just arrays", "Interval problems involve overlapping/non-overlapping ranges - the common pattern is sorting by start or end time, then sweeping through to detect conflicts, merge, or count", "Intervals do not need sorting", "DP solves all interval problems"], "correct": 1, "explanation": "Interval problems are distinct because: (1) they represent ranges with start/end, requiring logic to detect overlaps (start1 <= end2 AND start2 <= end1), (2) common pattern - sort by start time (or end time), then sweep with one pass to merge overlapping intervals, count non-overlapping, or detect conflicts, (3) merge intervals - sort by start, merge if current.start <= prev.end, (4) meeting rooms - sort by start, check if any overlap by comparing start[i] with end[i-1]. Sorting is key - it converts an O(n²) all-pairs check into O(n log n + n) = O(n log n). This pattern appears in scheduling, calendar problems, and range queries."}]'></div>

<div class="flashcard-deck" data-deck-id="intervals-index" data-cards='[{"front": "What is the sort-and-sweep pattern for interval problems?", "back": "Sort intervals by start (or end) time, then sweep through with one pass. This converts O(n^2) all-pairs overlap checks into O(n log n + n) = O(n log n)."}, {"front": "What are the four main types of interval problems?", "back": "Merge overlapping (union), insert into sorted (merge if needed), find conflicts (non-overlapping count), count concurrent (sweep line with events). Each uses sorting but with different post-sort logic."}, {"front": "How do you detect interval overlap?", "back": "Two intervals [a1, a2] and [b1, b2] overlap if a1 <= b2 AND b1 <= a2. After sorting by start, you only need to check if current.start <= previous.end."}, {"front": "What ML problems map to interval patterns?", "back": "Time-range feature engineering, event overlap detection in serving systems, scheduling GPU time slots, managing data processing windows, and coordinating distributed training across time intervals."}, {"front": "What is the sweep line approach for concurrent intervals?", "back": "Create events (time, +1 for start, -1 for end), sort by time, process incrementally. The running count peaks at the maximum concurrency. Useful for meeting rooms and resource allocation."}]'></div>
