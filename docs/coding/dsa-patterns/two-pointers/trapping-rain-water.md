---
title: Trapping Rain Water
tags:
  - coding
  - dsa
  - two-pointers
  - monotonic-stack
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Trapping Rain Water

**Problem:** Given an elevation map where each bar has width 1, compute how much water can be trapped after rain.

This is a classic hard problem that tests multiple pattern knowledge. It's a common question at Google and Meta.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine filling a bathtub with an uneven floor — water collects wherever the floor dips below the rim on both sides. For each column, the water level above it equals the minimum of the tallest wall on its left and the tallest wall on its right, minus the column's own height. Two pointers do this in one pass: keep track of the highest wall seen from each side, and the shorter side always determines the water level at the current position.

## Algorithm Flowchart: Two-Pointer Rain Water

```mermaid
flowchart TD
    Input["height[]"] --> Init["left=0, right=n-1\nleft_max=0, right_max=0\nwater=0"]
    Init --> Loop{"left < right?"}
    Loop -->|Yes| Cmp{"height[left] < height[right]?"}
    Cmp -->|Yes| CheckL{"height[left] >=\nleft_max?"}
    CheckL -->|Yes| UpdateL["left_max = height[left]"]
    CheckL -->|No| AddL["water += left_max - height[left]"]
    UpdateL --> AdvanceL["left += 1"]
    AddL --> AdvanceL
    Cmp -->|No| CheckR{"height[right] >=\nright_max?"}
    CheckR -->|Yes| UpdateR["right_max = height[right]"]
    CheckR -->|No| AddR["water += right_max - height[right]"]
    UpdateR --> AdvanceR["right -= 1"]
    AddR --> AdvanceR
    AdvanceL --> Loop
    AdvanceR --> Loop
    Loop -->|No| Return["Return water"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Approach 1: Two Pointers (Optimal)

Track `left_max` and `right_max` from both ends. Water at each position is `min(left_max, right_max) - height[i]`.

```python
def trap(height: list[int]) -> int:
    left, right = 0, len(height) - 1
    left_max = right_max = water = 0

    while left < right:
        if height[left] < height[right]:
            if height[left] >= left_max:
                left_max = height[left]
            else:
                water += left_max - height[left]
            left += 1
        else:
            if height[right] >= right_max:
                right_max = height[right]
            else:
                water += right_max - height[right]
            right -= 1

    return water
```

**Time:** O(n) | **Space:** O(1)

**Key insight:** If `height[left] < height[right]`, we know `right_max >= height[right] > height[left]`, so the water level at `left` is determined solely by `left_max`. This is why we can safely process the left side.

## Approach 2: Prefix Max Arrays

Compute the max height from left and right for each position.

```python
def trap_prefix(height: list[int]) -> int:
    n = len(height)
    left_max = [0] * n
    right_max = [0] * n

    left_max[0] = height[0]
    for i in range(1, n):
        left_max[i] = max(left_max[i - 1], height[i])

    right_max[n - 1] = height[n - 1]
    for i in range(n - 2, -1, -1):
        right_max[i] = max(right_max[i + 1], height[i])

    return sum(min(left_max[i], right_max[i]) - height[i] for i in range(n))
```

**Time:** O(n) | **Space:** O(n)

Easier to understand but uses extra space.

## Approach 3: Monotonic Stack

Use a decreasing stack of indices. When a taller bar is found, pop and compute water for the popped bar.

```python
def trap_stack(height: list[int]) -> int:
    stack = []  # indices of decreasing heights
    water = 0
    for i, h in enumerate(height):
        while stack and height[stack[-1]] < h:
            bottom = stack.pop()
            if not stack:
                break
            width = i - stack[-1] - 1
            water += width * (min(height[stack[-1]], h) - height[bottom])
        stack.append(i)
    return water
```

**Time:** O(n) | **Space:** O(n)

## Step-by-Step Walkthrough

```text
Heights: [0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]

Position:  0  1  2  3  4  5  6  7  8  9 10 11
Height:    0  1  0  2  1  0  1  3  2  1  2  1
Water:     0  0  1  0  1  2  1  0  0  1  0  0
Total: 6
```

At position 5 (height 0): left_max=2, right_max=3, water = min(2,3) - 0 = 2

## Trade-offs

| Approach | Time | Space | Notes |
|---|---|---|---|
| Two Pointers | O(n) | O(1) | Optimal, harder to reason about |
| Prefix Max | O(n) | O(n) | Easy to understand and implement |
| Monotonic Stack | O(n) | O(n) | Natural fit if you know the pattern |

## ML Connection

Histogram-based feature engineering: computing areas under curves, finding valleys in loss landscapes, analyzing activation distributions.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key insight that makes trapping rain water solvable with two pointers in O(n) time?", "options": ["Using more memory", "Water trapped at position i depends on min(left_max, right_max) - by tracking max heights from both ends and moving the pointer with the smaller max, you can calculate water in one pass", "It requires dynamic programming", "Trapping rain water is not solvable in O(n)"], "correct": 1, "explanation": "The two-pointer solution relies on the insight that: (1) water trapped at index i is min(left_max, right_max) - height[i], where left_max is the tallest bar to the left and right_max is the tallest to the right, (2) by maintaining left and right pointers with their respective max heights, you can calculate water at the pointer with smaller max (because that side is the bottleneck), (3) move that pointer inward and update the water, repeating until pointers meet. This achieves O(n) time and O(1) space, versus the brute force O(n²) or the DP O(n) time + O(n) space approaches."}]'></div>

<div class="flashcard-deck" data-deck-id="trapping-rain-water" data-cards='[
  {"front": "What is the water-at-position formula?", "back": "Water at index i = min(left_max, right_max) - height[i]. Left_max is the tallest bar to the left, right_max is the tallest to the right."},
  {"front": "Why can you process the side with the smaller max height?", "back": "If height[left] < height[right], then right_max >= height[right] > height[left], so the water level at left is determined solely by left_max. The taller side guarantees the bottleneck."},
  {"front": "What are the three approaches to trapping rain water?", "back": "Two pointers (O(n) time, O(1) space, optimal but tricky), prefix max arrays (O(n) time, O(n) space, easiest), monotonic stack (O(n) time, O(n) space, natural if you know the pattern)."},
  {"front": "When should you use the two-pointer approach over prefix arrays?", "back": "When space is constrained. The two-pointer approach achieves O(1) space by computing water on the fly instead of storing left_max and right_max arrays."},
  {"front": "What is the sentinel pattern in monotonic stack solutions?", "back": "Append a sentinel value (like 0) at the end of the array to force processing of all remaining elements in the stack. Without it, bars left in the stack are never computed."}
]'></div>
