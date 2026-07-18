---
title: Climbing & House Robber
tags:
  - coding
  - dsa
  - dynamic-programming
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Climbing & House Robber

???+ eli5 "🧸 Explain Like I'm 5"
    **Climbing stairs**: You can take 1 or 2 steps at a time. To reach step 10, you must come from either step 8 (then jump +2) or step 9 (then jump +1). So ways(10) = ways(8) + ways(9). Write down the answer for each step once, then just look it up — no recalculating. **House robber**: Houses in a row, each with cash. Rob neighbors and the alarm goes off. At house 5: either (1) rob it + take the max from 2 houses back, or (2) skip it + take the max from 1 house back. Pick the bigger option. Write it down. Move to house 6. Same logic, but now you look up house 5 and 4. The pattern: current decision depends only on the last 1-2 results.

## Algorithm Flow

```mermaid
flowchart TD
    Base["dp[0]=1, dp[1]=1"] --> Loop["i from 2 to n"]
    Loop --> Recur["dp[i] = dp[i-1] + dp[i-2]"]
    Recur --> Loop
    Loop --> Result["Return dp[n]"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Climbing Stairs (Easy)

**Problem:** You can climb 1 or 2 steps. How many distinct ways to reach step n?

**Recurrence:** `dp[i] = dp[i-1] + dp[i-2]` — reach step i from either i-1 or i-2.

```python
def climb_stairs(n: int) -> int:
    if n <= 2:
        return n
    prev2, prev1 = 1, 2
    for _ in range(3, n + 1):
        prev2, prev1 = prev1, prev2 + prev1
    return prev1
```

**Time:** O(n) | **Space:** O(1)

---

## 2. Min Cost Climbing Stairs (Easy)

**Problem:** Each step has a cost. You can climb 1 or 2 steps. Find minimum cost to reach the top (past the last step).

```python
def min_cost_climbing_stairs(cost: list[int]) -> int:
    prev2, prev1 = cost[0], cost[1]
    for i in range(2, len(cost)):
        prev2, prev1 = prev1, cost[i] + min(prev2, prev1)
    return min(prev2, prev1)
```

**Time:** O(n) | **Space:** O(1)

**Recurrence:** `dp[i] = cost[i] + min(dp[i-1], dp[i-2])`

---

## 3. House Robber (Medium)

**Problem:** Rob houses for maximum money. Can't rob two adjacent houses.

**Recurrence:** `dp[i] = max(dp[i-1], dp[i-2] + nums[i])` — skip house i (take dp[i-1]) or rob house i (take dp[i-2] + nums[i]).

```python
def rob(nums: list[int]) -> int:
    prev2, prev1 = 0, 0
    for num in nums:
        prev2, prev1 = prev1, max(prev1, prev2 + num)
    return prev1
```

**Time:** O(n) | **Space:** O(1)

---

## 4. House Robber II (Medium)

**Problem:** Houses are arranged in a circle. Can't rob first and last house together.

**Key insight:** First and last houses are adjacent in a circle. Run House Robber twice: on `nums[0..n-2]` and `nums[1..n-1]`.

```python
def rob(nums: list[int]) -> int:
    if len(nums) == 1:
        return nums[0]

    def rob_range(nums: list[int]) -> int:
        prev2, prev1 = 0, 0
        for num in nums:
            prev2, prev1 = prev1, max(prev1, prev2 + num)
        return prev1

    return max(rob_range(nums[:-1]), rob_range(nums[1:]))
```

**Time:** O(n) | **Space:** O(1)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core DP pattern in climbing stairs and house robber problems?", "options": ["They are unrelated", "Both use the recurrence dp[i] = function(dp[i-1], dp[i-2]) - at each step, make a choice that depends on previous one or two steps, building up the solution incrementally", "They require 2D DP", "Greedy works better"],     "correct": 1, "explanation": "Climbing stairs / house robber pattern: (1) climbing stairs - ways to reach step i = ways to reach i-1 (take 1 step) + ways to reach i-2 (take 2 steps) → dp[i] = dp[i-1] + dp[i-2], (2) house robber - max money robbing house i = max(rob i + dp[i-2], skip i + dp[i-1]) → dp[i] = max(nums[i] + dp[i-2], dp[i-1]), (3) both are 1D DP where each state depends only on previous 1-2 states, (4) space can be optimized to O(1) by only storing last 2 values. This pattern appears in 20+ problems - any time choices at step i depend on i-1 and i-2."}]'></div>

<div class="flashcard-deck" data-deck-id="climbing-and-house-robber" data-cards='[
  {"front": "What pattern do climbing stairs and house robber share?", "back": "Both use dp[i] = f(dp[i-1], dp[i-2]) where each state depends only on the previous one or two steps — a linear 1D recurrence with O(1) space optimization."},
  {"front": "How does the recurrence differ between climbing stairs and house robber?", "back": "Climbing stairs sums: dp[i] = dp[i-1] + dp[i-2] (count ways). House robber takes max: dp[i] = max(dp[i-1], nums[i] + dp[i-2]) (maximize value with adjacency constraint)."},
  {"front": "When should you run house robber twice on the same array?", "back": "When houses are in a circle (House Robber II) — first and last are adjacent. Run on nums[1:] and nums[:-1], take the max of both results."},
  {"front": "What signal in a problem suggests the climbing-stairs pattern?", "back": "Problems asking for number of ways to reach a target where each step has a fixed set of moves (1 or 2 steps, dice rolls, etc.) and order matters."},
  {"front": "Why can space be O(1) for these problems?", "back": "Because dp[i] depends only on dp[i-1] and dp[i-2]. Store just two rolling variables instead of the full array."},
  {"front": "What adjacent-constraint pattern does house robber generalize?", "back": "Any problem where selecting an element prohibits selecting its immediate neighbors — warehouse packing, event scheduling, seat allocation."}
]'></div>
