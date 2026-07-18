---
title: Two Pointers
tags:
  - coding
  - dsa
  - two-pointers
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Two Pointers

## TL;DR

Two pointers traverse a data structure from different positions, converging or moving in the same direction. This eliminates nested loops, reducing O(n²) to O(n) for many problems on sorted data.

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Linear Structure?"} --> Sorted{"Sorted or<br>Sortable?"}
    Sorted -->|Yes| Opp{"Opposite<br>Direction?"}
    Opp -->|Pair Sum| Pair["Two Sum: Adjust by Sum"]
    Opp -->|Area| Area["Container: Move Shorter Line"]
    Opp -->|Palindrome| Pal["Compare Ends, Move Inward"]
    Sorted -->|No| Dir{"Same<br>Direction?"}
    Dir -->|Fast/Slow| FS["Cycle Detection / Middle"]
    Dir -->|Sliding| SW["Sliding Window Pattern"]
    Pair --> Done["O(n) Time, O(1) Space"]
    Area --> Done
    Pal --> Done

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| Sorted array, find pair/triplet | Opposite-direction two pointers |
| Palindrome check | Opposite-direction two pointers |
| Partition / move elements | Same-direction two pointers |
| Container/area optimization | Opposite-direction two pointers |

## Prerequisites

- Array must be **sorted** (or sortable) for opposite-direction pattern
- For unsorted arrays, consider hash map approach instead

## Templates

### Opposite Direction (Converging)

```python
def two_pointers(arr):
    left, right = 0, len(arr) - 1
    while left < right:
        current = arr[left] + arr[right]  # or some condition
        if current == target:
            return [left, right]
        elif current < target:
            left += 1
        else:
            right -= 1
```

### Same Direction (Fast/Slow)

Covered in [Linked List — Fast/Slow Pointers](../linked-list/fast-slow-pointers.md).

## Decision Guide

| Scenario | Best Choice |
|---|---|
| Sorted array + pair finding | Two pointers (O(1) space) |
| Unsorted array + pair finding | Hash map (O(n) time, O(n) space) |
| Three elements → sort + fix one + two pointers | O(n²) |

## Complexity

- **Two pointers on sorted array:** O(n) time, O(1) space
- **Three pointers (3Sum):** O(n²) time, O(1) space
- **Four pointers (4Sum):** O(n³) time, O(1) space

## Common Mistakes

- **Forgetting to skip duplicates** in 3Sum — causes duplicate triplets
- **Off-by-one:** `left < right` vs `left <= right` depends on the problem
- **Not sorting first** when the input isn't guaranteed sorted

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When is the two-pointer technique applicable?", "options": ["Only for sorted arrays", "When you have a linear structure (array, linked list, string) and need to search pairs, subarrays, or subsequences - often reducing O(n²) nested loops to O(n) single pass", "Two pointers only work on small arrays", "Never use two pointers"], "correct": 1, "explanation": "Two pointers apply when: (1) you have a linear structure that supports indexing or traversal in two directions, (2) you are searching for pairs (two sum in sorted array), subarrays (container with most water), or subsequences (is subsequence), and (3) you can make progress by moving pointers based on conditions - if sum too large, move right pointer left; if too small, move left pointer right. This reduces O(n²) brute force (checking all pairs) to O(n) single pass. The pattern requires being able to make progress from both ends or with fast/slow pointers."}]'></div>

<div class="flashcard-deck" data-deck-id="two-pointers" data-cards='[
  {"front": "What signal words indicate a two-pointer problem?", "back": "Sorted array + pair/triplet, palindrome check, partition or move elements, container or area optimization. These all suggest opposite or same-direction pointers."},
  {"front": "How do you decide between two pointers and hash map for pair finding?", "back": "If the array is sorted, two pointers give O(1) space. If unsorted, hash map gives O(n) time but O(n) space. Sort first only if O(n log n) is acceptable."},
  {"front": "What is the complexity progression for multi-pointer problems?", "back": "Two pointers on sorted: O(n) time, O(1) space. Three pointers (3Sum): O(n2). Four pointers: O(n3). Each additional fixed element adds a factor of n."},
  {"front": "What is the most common bug in two-pointer problems?", "back": "Forgetting to skip duplicates in k-sum problems, which produces duplicate triplets or quadruplets in the output."},
  {"front": "When is a sorted array a prerequisite for two pointers?", "back": "Only for opposite-direction pair finding. Same-direction fast/slow and palindrome checking work on unsorted or arbitrary data."}
]'></div>
