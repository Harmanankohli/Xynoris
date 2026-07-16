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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When is a greedy approach correct versus requiring DP?", "options": ["Greedy always works", "Greedy works when locally optimal choices lead to globally optimal solutions (greedy choice property) - if counterexamples exist where greedy fails, DP is needed", "DP is always better", "There is no difference"], "correct": 1, "explanation": "Greedy correctness depends on the greedy choice property: (1) greedy works when the locally optimal choice at each step leads to a globally optimal solution - activity selection (pick earliest finish time), Huffman coding (merge smallest frequencies), (2) greedy fails when local choices hurt future options - 0/1 knapsack (greedy by value/weight ratio fails), many DP problems, (3) proving correctness requires exchange arguments or contradiction - show any non-greedy solution can be transformed into the greedy solution without worse result. Greedy is faster (often O(n log n)) but only works for specific problem structures. If unsure, check small examples for counterexamples."}]'></div>

<div class="flashcard-deck" data-deck-id="greedy-index" data-cards='[{"front": "What is the greedy choice property and how do you verify it?", "back": "The locally optimal choice leads to a globally optimal solution. Verify with proof (exchange argument, contradiction) or counterexamples. If a counterexample exists where greedy fails, DP is needed."}, {"front": "What are the common greedy strategies?", "back": "Sort then process, interval scheduling (sort by end time, select non-overlapping), and always pick the best option (max-heap or tracking extremes). Each solves a specific class of problems."}, {"front": "How do you distinguish between greedy and DP problems?", "back": "Greedy makes one choice per step with no backtracking. DP considers all choices. If making a locally optimal choice could ever prevent reaching the global optimum, the problem needs DP."}, {"front": "What is the exchange argument for proving greedy correctness?", "back": "Show that any optimal solution can be transformed into the greedy solution without worsening the result. This proves that the greedy choice is always at least as good as any other choice."}, {"front": "What is a classic example of greedy failure?", "back": "Coin change with denominations [1, 3, 4], target = 6. Greedy picks 4+1+1 = 3 coins. Optimal is 3+3 = 2 coins. Greedy fails because the local choice (largest coin) doesn't lead to global optimum."}]'></div>
