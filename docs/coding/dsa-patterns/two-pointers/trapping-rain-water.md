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
