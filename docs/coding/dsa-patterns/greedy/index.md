---
title: Greedy
tags:
  - coding
  - dsa
  - greedy
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Greedy

## TL;DR

Make the locally optimal choice at each step, hoping to reach a globally optimal solution. Works when the problem has the **greedy choice property** — a locally optimal choice leads to a global optimum.

## When Greedy Works

- **Greedy choice property:** Making the best local choice doesn't prevent reaching the global optimum
- **Optimal substructure:** The problem can be broken into subproblems

## Greedy vs DP

| Greedy | DP |
|---|---|
| One choice per step (no backtrack) | Considers all choices |
| Faster (usually O(n) or O(n log n)) | Slower (usually O(n²) or O(n·k)) |
| Requires proof of correctness | Always correct if defined properly |

**Proof technique:** Exchange argument — show that deviating from the greedy choice can never improve the result.

## Common Strategies

1. **Sort then process:** Sort by some criterion, then greedily select
2. **Interval scheduling:** Sort by end time, select non-overlapping
3. **Always pick the best option:** Max-heap or tracking extremes

## When Greedy Fails

Coin change with arbitrary denominations: `[1, 3, 4]`, target = 6. Greedy picks 4+1+1 = 3 coins. Optimal is 3+3 = 2 coins.

When greedy fails, try DP.

## Common Mistakes

- **Not proving greedy works:** Just because it "feels" right doesn't mean it is
- **Wrong sorting criterion:** The sort order determines correctness
- **Missing edge cases:** Empty input, single element, all same values
