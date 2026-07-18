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

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Interval Problem?"} --> Sort["Sort Intervals"]
    Sort --> Overlap{"Merge or<br>Detect?"}
    Overlap -->|Merge| MergeI["Merge Overlapping<br>Sort by Start"]
    Overlap -->|Detect| Conf{"Conflicts or<br>Non-Overlap?"}
    Conf -->|Conflicts| Sweep["Sweep Line<br>Count Concurrent"]
    Conf -->|Non-Overlap| GreedyI["Greedy by End Time<br>Earliest Finish First"]
    MergeI --> Insert{"Also Insert?"}
    Insert -->|Yes| InsertI["Insert + Merge<br>Three-Phase Pattern"]
    GreedyI --> Rooms["Meeting Rooms II<br>Min-Heap of End Times"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

<div class="quiz" data-questions='[{"question": "Why are interval problems a distinct category, and what is the common pattern?", "options": ["Intervals are just arrays", "Interval problems involve overlapping/non-overlapping ranges - the common pattern is sorting by start or end time, then sweeping through to detect conflicts, merge, or count", "Intervals do not need sorting", "DP solves all interval problems"],     "correct": 1, "explanation": "Interval problems are distinct because: (1) they represent ranges with start/end, requiring logic to detect overlaps (start1 <= end2 AND start2 <= end1), (2) common pattern - sort by start time (or end time), then sweep with one pass to merge overlapping intervals, count non-overlapping, or detect conflicts, (3) merge intervals - sort by start, merge if current.start <= prev.end, (4) meeting rooms - sort by start, check if any overlap by comparing start[i] with end[i-1]. Sorting is key - it converts an O(n²) all-pairs check into O(n log n + n) = O(n log n). This pattern appears in scheduling, calendar problems, and range queries."}]'></div>

<div class="flashcard-deck" data-deck-id="intervals" data-cards='[
  {"front": "What is the universal first step for interval problems?", "back": "Sort — by start time (merge, detect conflicts) or by end time (activity selection, non-overlapping count). Sorting converts O(n^2) to O(n log n)."},
  {"front": "How do you detect overlapping intervals?", "back": "Two intervals [s1,e1] and [s2,e2] overlap if s1 <= e2 AND s2 <= e1. After sorting by start, compare start[i] with end of the previous interval."},
  {"front": "What is the sweep line technique for intervals?", "back": "Treat each interval as two events: (+1 at start, -1 at end+1). Sort events and scan, maintaining a running count. The peak count = maximum concurrency."},
  {"front": "What type of interval problem sorts by end time rather than start?", "back": "Non-overlapping / activity selection — sort by end time and greedily pick the earliest-finishing interval to maximize remaining capacity."},
  {"front": "What ML systems problem maps directly to interval patterns?", "back": "GPU time-slot scheduling, data processing window allocation, and concurrent request detection all use interval overlap and sweep-line techniques."}
]'></div>
