---
title: 1-D Dynamic Programming
tags:
  - coding
  - dsa
  - dynamic-programming
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# 1-D Dynamic Programming

## TL;DR

DP solves problems with **optimal substructure** (solution built from subproblems) and **overlapping subproblems** (same subproblem solved multiple times). The 1D variant uses a single array `dp[i]` where each element depends on previous elements.

## DP Framework

1. **Define state:** What does `dp[i]` represent?
2. **Transition:** How does `dp[i]` relate to smaller subproblems?
3. **Base case:** What are `dp[0]`, `dp[1]`?
4. **Answer:** Which `dp[i]` contains the final answer?

## Top-Down vs Bottom-Up

| Approach | Pros | Cons |
|---|---|---|
| Top-down (memoization) | Natural recursion, computes only needed states | Recursion stack overhead |
| Bottom-up (tabulation) | No recursion overhead, easy to space-optimize | Computes all states |

**Rule of thumb:** Start with top-down (easier to reason about), convert to bottom-up if you need space optimization.

## Space Optimization

If `dp[i]` only depends on `dp[i-1]` and `dp[i-2]`, use two variables instead of an array:

```python
# Before: O(n) space
dp = [0] * n
dp[0], dp[1] = base0, base1
for i in range(2, n):
    dp[i] = dp[i-1] + dp[i-2]

# After: O(1) space
prev2, prev1 = base0, base1
for i in range(2, n):
    curr = prev1 + prev2
    prev2, prev1 = prev1, curr
```

## Common Categories

| Category | Pattern | Example |
|---|---|---|
| Linear | `dp[i]` depends on `dp[i-1]`, `dp[i-2]` | Climbing Stairs |
| Decision | Choose or skip at each step | House Robber |
| String | `dp[i]` based on string properties | Palindrome, Decode Ways |
| Knapsack | Include/exclude items | Coin Change, Subset Sum |

## Anti-Pattern

Don't jump to DP without first trying greedy or brute force. If greedy works, it's simpler and faster. DP is for when you need to consider all choices.

## Common Mistakes

- **Wrong base case:** Always verify base cases with small examples
- **Off-by-one:** `dp[i]` vs `dp[i-1]` — draw the table for small inputs
- **Not identifying overlapping subproblems:** If subproblems don't overlap, divide-and-conquer is more appropriate
