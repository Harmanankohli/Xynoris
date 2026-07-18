---
title: Monotonic Stack
tags:
  - coding
  - dsa
  - stack
  - monotonic-stack
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Monotonic Stack

A monotonic stack maintains elements in strictly increasing or decreasing order. When a new element violates the order, elements are popped until the invariant is restored. Each element is pushed and popped at most once, giving O(n) total time.

???+ eli5 "🧸 Explain Like I'm 5"
    A monotonic stack is like a queue of people sorted by height — if a tall person arrives, all shorter people behind them get dismissed because they can no longer be the "next taller person" for anyone waiting. This instantly answers "what is the next greater element to the right of each element?" in one linear pass. Every element enters and leaves the stack at most once, making it O(n) despite looking like a nested loop.

## Algorithm Flowchart: Next Greater Element

```mermaid
flowchart TD
    Input["nums[]"] --> Init["result = [-1]*n\nstack = []"]
    Init --> Loop{"For Each i, num\nin nums"}
    Loop --> Pop{"stack not empty AND\nnums[stack[-1]] < num?"}
    Pop -->|Yes| Prev["prev = stack.pop()\nresult[prev] = num"]
    Prev --> Pop
    Pop -->|No| Push["stack.append(i)"]
    Push --> Loop
    Loop -->|Done| Return["Return result"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When to Use

- **Next greater element:** Monotonic decreasing stack (pop smaller elements)
- **Next smaller element:** Monotonic increasing stack (pop larger elements)
- **Histogram problems:** Monotonic increasing stack

---

## 4. Generate Parentheses (Medium)

**Problem:** Generate all valid combinations of `n` pairs of parentheses.

**Approach:** Backtracking with a stack-like constraint — track open and close counts.

```python
def generate_parenthesis(n: int) -> list[str]:
    result = []

    def backtrack(current: str, open_count: int, close_count: int) -> None:
        if len(current) == 2 * n:
            result.append(current)
            return
        if open_count < n:
            backtrack(current + '(', open_count + 1, close_count)
        if close_count < open_count:
            backtrack(current + ')', open_count, close_count + 1)

    backtrack('', 0, 0)
    return result
```

**Time:** O(4^n / sqrt(n)) — Catalan number | **Space:** O(n) recursion depth

**Note:** Not strictly a stack problem, but tests understanding of valid parentheses structure. The constraint `close_count < open_count` ensures validity at every step.

---

## 5. Daily Temperatures (Medium)

**Problem:** For each day, find how many days you must wait until a warmer temperature.

**Approach:** Monotonic decreasing stack of indices. When current temperature is warmer than stack top, pop and record the difference.

```python
def daily_temperatures(temps: list[int]) -> list[int]:
    n = len(temps)
    result = [0] * n
    stack = []  # indices of days waiting for a warmer day

    for i, temp in enumerate(temps):
        while stack and temps[stack[-1]] < temp:
            prev_day = stack.pop()
            result[prev_day] = i - prev_day
        stack.append(i)

    return result
```

**Time:** O(n) | **Space:** O(n)

**Key insight:** The stack stores indices of days that haven't found a warmer day yet. When a warmer day arrives, all cooler days on the stack get their answer.

---

## 6. Car Fleet (Medium)

**Problem:** Cars at different positions with different speeds head toward a target. A faster car that catches a slower car forms a fleet (travels at the slower speed). How many fleets arrive at the target?

**Approach:** Sort by position descending (closest to target first). Use a stack — if a car's time to target is greater than the fleet ahead, it forms a new fleet.

```python
def car_fleet(target: int, position: list[int], speed: list[int]) -> int:
    cars = sorted(zip(position, speed), reverse=True)
    stack = []  # times to reach target for each fleet

    for pos, spd in cars:
        time = (target - pos) / spd
        if not stack or time > stack[-1]:
            stack.append(time)

    return len(stack)
```

**Time:** O(n log n) | **Space:** O(n)

**Key insight:** Cars closer to the target are processed first. If a car behind takes less time, it catches up and joins the fleet. If it takes more time, it's a new (slower) fleet.

---

## 7. Largest Rectangle in Histogram (Hard)

**Problem:** Find the area of the largest rectangle that fits entirely within the histogram.

**Approach:** Monotonic increasing stack of indices. When a shorter bar is found, pop taller bars and compute their maximum rectangle.

```python
def largest_rectangle_area(heights: list[int]) -> int:
    stack = []  # indices of increasing heights
    max_area = 0

    for i, h in enumerate(heights + [0]):  # sentinel 0 to flush stack
        while stack and heights[stack[-1]] > h:
            height = heights[stack.pop()]
            width = i if not stack else i - stack[-1] - 1
            max_area = max(max_area, height * width)
        stack.append(i)

    return max_area
```

**Time:** O(n) | **Space:** O(n)

**Key insight:** When popping a bar at index `j`, the width of its rectangle extends from `stack[-1] + 1` (new stack top) to `i - 1` (current index). The sentinel `0` at the end ensures all bars are processed.

**Why this works:** Each bar "waits" in the stack until a shorter bar arrives. At that point, the shorter bar defines the right boundary, and the new stack top defines the left boundary.

**Prerequisite for:** Maximal Rectangle (2D DP problem — apply this row by row on accumulated heights).

**Common mistake:** Forgetting the sentinel value — without it, remaining bars in the stack are never processed.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What problem does a monotonic stack solve that brute force cannot solve efficiently?", "options": ["Sorting problems", "Finding the next greater/smaller element for each element in O(n) time, versus O(n²) brute force nested loops", "All stack problems", "Monotonic stacks are not useful"], "correct": 1, "explanation": "Monotonic stack solves next greater/smaller element in O(n): (1) brute force is O(n²) - for each element, scan right until finding a greater element, (2) monotonic decreasing stack maintains elements in decreasing order - when you encounter a greater element, pop all smaller ones (they have found their next greater), (3) each element is pushed once and popped once → O(n) total, (4) this pattern appears in 20+ problems - daily temperatures, largest rectangle in histogram, stock span. The key: by maintaining a monotonic order, you defer decisions until the condition is met, eliminating nested loops."}]'></div>

<div class="flashcard-deck" data-deck-id="monotonic-stack" data-cards='[
  {"front": "How does a monotonic stack achieve O(n) for next greater element?", "back": "Maintain elements in decreasing order. When a new element is greater than the top, pop all smaller elements they have found their next greater. Each element is pushed and popped at most once."},
  {"front": "How do you choose between increasing and decreasing monotonic stacks?", "back": "Decreasing stack (pop on greater): find next greater element. Increasing stack (pop on smaller): find next smaller element. The popped elements find their answer when the violating element arrives."},
  {"front": "What is the deferred decision pattern in monotonic stacks?", "back": "Elements wait in the stack until a violating element arrives. At that point, all waiting elements that violated the invariant get their answer. This defers the decision to when sufficient information is available."},
  {"front": "How does the histogram rectangle area calculation work?", "back": "Use an increasing stack of indices. When a shorter bar arrives, pop taller bars. For each popped bar, its rectangle width extends from the new stack top + 1 to i - 1. A sentinel 0 at the end flushes remaining bars."},
  {"front": "What is the car fleet pattern?", "back": "Sort cars by position descending. Compute time to target for each. Stack stores fleet times: if a car takes longer than the fleet ahead, it forms a new fleet. Otherwise it catches up and joins the existing fleet."}
]'></div>
