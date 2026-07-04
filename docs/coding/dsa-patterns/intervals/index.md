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
