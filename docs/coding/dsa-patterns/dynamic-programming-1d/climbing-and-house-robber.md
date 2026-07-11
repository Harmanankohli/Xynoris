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
    Dynamic programming is like filling in a memo pad so you never compute the same thing twice. Climbing stairs: to know how many ways to reach step 10, you only need to know the answers for step 9 and step 8 — you filled those in already. House robber: you can't rob two adjacent houses, so at each house you choose "rob this one (skip the neighbor)" or "skip this one." The answer at each step depends only on the two previous answers — never a full re-solve from scratch.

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
