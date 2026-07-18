---
title: Heap / Priority Queue
tags:
  - coding
  - dsa
  - heap
  - priority-queue
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Heap / Priority Queue

## TL;DR

A heap provides O(log n) insert and O(1) peek at the min (or max). Python's `heapq` is a min-heap — negate values for max-heap behavior. Essential for top-K problems, streaming data, and scheduling.

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Repeatedly Need<br>Min/Max?"} -->|No| Other["Use Sort or Array"]
    Q -->|Yes| Kth{"Top-K /<br>K-th Element?"}
    Kth -->|Yes| MinHeap["Min-Heap of Size k<br>for k Largest"]
    Kth -->|No| Med{"Streaming<br>Median?"}
    Med -->|Yes| TwoH["Two Heaps<br>Max + Min"]
    Med -->|No| Merge{"Merge K<br>Sorted Lists?"}
    Merge -->|Yes| KHeap["Min-Heap of k Heads"]
    Merge -->|No| Sched{"Schedule by<br>Priority?"}
    Sched -->|Yes| MaxH["Max-Heap"]
    MaxH --> Done["O(log n) per op"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| "K-th largest/smallest" | Heap of size k |
| "Merge k sorted" | Min-heap of k heads |
| "Streaming median" | Two heaps (max + min) |
| "Schedule by priority" | Max-heap |

## Template: Top-K with Min-Heap

```python
import heapq

def top_k(stream, k):
    heap = []
    for val in stream:
        if len(heap) < k:
            heapq.heappush(heap, val)
        elif val > heap[0]:
            heapq.heapreplace(heap, val)
    return heap  # k largest elements
```

## Decision Guide

| Scenario | Best Choice |
|---|---|
| Top-K from stream | Min-heap of size k |
| Merge K sorted lists | Min-heap of k elements |
| Continuous median | Two heaps (max-heap lower, min-heap upper) |
| Find max repeatedly | Max-heap (negate values) |
| K-th largest in array | Quickselect for O(n) average |

## Complexity

| Operation | Time |
|---|---|
| Push | O(log n) |
| Pop | O(log n) |
| Peek | O(1) |
| Heapify | O(n) |
| Top-K (heap of size k) | O(n log k) |

## Common Mistakes

- **Max-heap:** Python only has min-heap. Negate values: push `-val`, pop `-heapq.heappop(heap)`
- **heapq.nlargest:** Convenient but creates a full sorted list internally — less efficient for streaming
- **Stale heap entries:** In some designs, mark entries as deleted rather than removing them

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When is a heap/priority queue the right data structure?", "options": ["For any sorting problem", "When you need efficient access to the minimum/maximum element repeatedly (O(log n) insert/extract) - useful for top-k problems, median tracking, and scheduling problems", "Heaps are rarely useful", "Arrays are always better"], "correct": 1, "explanation": "Heaps are ideal for: (1) top-k problems - maintain k largest/smallest elements by using a min-heap (for k largest) or max-heap (for k smallest) of size k, (2) median tracking - use two heaps (max-heap for lower half, min-heap for upper half) to find median in O(1), (3) merge k sorted lists - use min-heap to always get the next smallest element across all lists, (4) scheduling - process tasks by priority or deadline. Heap provides O(log n) insert/extract-min/max, better than O(n) for unsorted arrays or O(1) access but O(n) insert for sorted arrays. If you are repeatedly getting min/max, think heap."}]'></div>

<div class="flashcard-deck" data-deck-id="heap-priority-queue" data-cards='[
  {"front": "What is a heap and what are its core operations?", "back": "A heap is a tree-based data structure where the smallest (min-heap) or largest (max-heap) element is always at the root. Core operations: push O(log n), pop O(log n), peek O(1), heapify O(n)."},
  {"front": "How do you simulate a max-heap in Python using heapq?", "back": "Negate values when pushing (-val) and negate again when popping (-heapq.heappop()). Python's heapq is a min-heap only, so negation flips the ordering for max-heap behavior."},
  {"front": "What is the complexity of finding top-k elements from a stream?", "back": "O(n log k) using a min-heap of size k. For each element, if larger than the heap root, pop root and push new element. The heap always contains the k largest elements seen so far."},
  {"front": "When should you use a heap instead of sorting the entire dataset?", "back": "Use a heap when you only need the top-k elements or need repeated min/max access on a dynamic stream. Use full sorting only when you need the entire collection sorted once."},
  {"front": "What is the heap approach for merging k sorted lists?", "back": "Insert the first element of each list into a min-heap. Repeatedly pop the minimum, add to result, and push the next element from that list. O(n log k) where n is total elements and k is the number of lists."}
]'></div>
