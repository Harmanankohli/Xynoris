---
title: Sliding Window
tags:
  - coding
  - dsa
  - sliding-window
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Sliding Window

## TL;DR

Maintain a window over a contiguous subarray/substring that expands or contracts based on a condition. Converts O(n²) brute-force enumeration of all subarrays into O(n) single-pass solutions.

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Contiguous Subarray<br>or Substring?"} -->|No| Other["Not SW: Try Other Pattern"]
    Q -->|Yes| Fixed{"Fixed Window<br>Size k Given?"}
    Fixed -->|Yes| FixP["Fixed-Size Window<br>Running Sum / Counter"]
    Fixed -->|No| Var{"Longest / Shortest<br>Satisfying Condition?"}
    Var -->|Yes| VarP["Variable-Size Window<br>Expand -> Shrink"]
    Var -->|No| Map{"All Characters<br>from Pattern?"}
    Map -->|Yes| MatchP["Fixed Window<br>Match Counter"]
    FixP --> Done["O(n) Single Pass"]
    VarP --> Done
    MatchP --> Done

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| "Find min/max subarray of size k" | Fixed-size window |
| "Longest/shortest substring with condition" | Variable-size window |
| "Contains all characters" | Variable-size window |
| "Contiguous subarray" | Sliding window |

## Key Insight

If brute force checks all O(n²) subarrays, sliding window is likely O(n) — each element enters and leaves the window at most once.

## Templates

### Fixed-Size Window

```python
def fixed_window(arr: list[int], k: int) -> int:
    window = sum(arr[:k])  # initial window
    result = window
    for i in range(k, len(arr)):
        window += arr[i] - arr[i - k]  # slide: add right, remove left
        result = max(result, window)
    return result
```

### Variable-Size Window

```python
def variable_window(arr: list[int], condition) -> int:
    left = 0
    result = 0
    for right in range(len(arr)):
        # Expand: add arr[right] to window
        update_window(arr[right])
        # Shrink: while window is invalid
        while window_invalid():
            shrink(arr[left])
            left += 1
        # Update result with valid window
        result = max(result, right - left + 1)
    return result
```

## Decision Guide

| Scenario | Window Type | Key Data Structure |
|---|---|---|
| Fixed size k given | Fixed | Running sum/counter |
| "Longest substring with at most k distinct" | Variable | Hash map for counts |
| "Smallest subarray with sum >= target" | Variable | Running sum |
| "Contains all characters of pattern" | Fixed | Counter + match count |

## Common Mistakes

- **Off-by-one on window boundaries:** `right - left + 1` is the window size
- **Forgetting to shrink:** Variable window must have a `while` loop to contract
- **Not tracking window state efficiently:** Use hash map/counter, not re-computing from scratch

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What type of problems is the sliding window pattern designed to solve efficiently?", "options": ["Any array problem", "Contiguous subarray/substring problems with constraints - finding max/min/longest/count that satisfies a condition, reducing O(n²) or O(n³) brute force to O(n)", "Only string problems", "Sliding window is rarely used"], "correct": 1, "explanation": "Sliding window solves contiguous subarray/substring problems: (1) the answer involves a contiguous sequence (subarray sum, substring with constraints), (2) there is a condition to satisfy (max sum with length k, longest substring with at most k distinct chars), and (3) you can maintain the condition incrementally as you expand/shrink the window. This reduces brute force checking all subarrays O(n²) or O(n³) to O(n) single pass. Key insight: instead of recalculating from scratch for each subarray, slide the window and update incrementally (add new element, remove old element)."}]'></div>

<div class="flashcard-deck" data-deck-id="sliding-window" data-cards='[
  {"front": "What problems does sliding window solve efficiently?", "back": "Contiguous subarray or substring problems with constraints. Converts O(n²) brute force enumeration of all subarrays into O(n) single pass by incremental updates."},
  {"front": "What is the fixed-size window template?", "back": "Initialize window with first k elements. For each step, add the new right element and subtract the outgoing left element. Update result. This is O(n) and O(1) extra space."},
  {"front": "What is the variable-size window template?", "back": "Expand right pointer adding elements to the window. While the window is invalid, shrink from the left. Update result with valid window. All elements enter and leave at most once."},
  {"front": "When is sliding window NOT applicable?", "back": "When the optimal solution is not contiguous (requires subsequence, not substring), or when window validity cannot be maintained incrementally and requires full recalculation."},
  {"front": "What are the most common sliding window bugs?", "back": "Off-by-one on window boundaries (right - left + 1), forgetting to shrink in variable window, and recomputing window state from scratch instead of updating incrementally."}
]'></div>
