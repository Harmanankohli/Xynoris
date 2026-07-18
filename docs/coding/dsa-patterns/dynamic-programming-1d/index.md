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

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Optimal Substructure<br>+ Overlapping Subprobs?"} -->|No| Greedy{"Greedy Works?"}
    Greedy -->|Yes| GreedyUse["Use Greedy"]
    Greedy -->|No| Other["Divide & Conquer / Other"]
    Q -->|Yes| Dim{"One State<br>Variable?"}
    Dim -->|Yes| Cat{"Problem Type?"}
    Dim -->|No| TwoD["Use 2D DP"]
    Cat -->|Fibonacci-like| Fib["Linear: dp[i]=f(dp[i-1],dp[i-2])"]
    Cat -->|Choose/Skip| Decision["Decision: max(choose, skip)"]
    Cat -->|Knapsack| KS["Knapsack: include/exclude items"]
    Cat -->|String| Str["String DP: prefix/suffix"]
    Fib --> Optimize["Space: O(1) if only last 2 needed"]
    Decision --> Optimize

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes dynamic programming problems recognizable?", "options": ["They always involve arrays", "DP problems exhibit optimal substructure (optimal solution contains optimal subsolutions) and overlapping subproblems (same subproblem computed multiple times in recursion)", "DP is for graph problems only", "DP problems are always easy"], "correct": 1, "explanation": "DP problem characteristics: (1) optimal substructure - the best solution for problem(n) uses best solutions for subproblems problem(n-1), problem(n-2), etc. (e.g., Fibonacci), (2) overlapping subproblems - naive recursion recomputes the same values many times (fib(5) calls fib(3) multiple times), (3) DP optimizes by storing subproblem results (memoization or tabulation), reducing exponential recursion to polynomial time. If a problem asks for optimization (minimum, maximum, count) and choices at each step affect future choices, think DP. Common keywords: minimum/maximum cost, number of ways, longest/shortest sequence."}]'></div>

<div class="flashcard-deck" data-deck-id="dynamic-programming-1d-index" data-cards='[{"front": "What are the two essential properties that make DP applicable?", "back": "Optimal substructure (solution built from subproblem solutions) and overlapping subproblems (same subproblem solved multiple times). Both must hold for DP to be useful."}, {"front": "What is the DP framework for solving any DP problem?", "back": "Define state (what dp[i] represents), transition (how dp[i] relates to subproblems), base case (dp[0], dp[1]), answer (which dp[i] contains the result)."}, {"front": "When should you choose top-down vs bottom-up DP?", "back": "Top-down (memoization) is more natural and computes only needed states. Bottom-up (tabulation) avoids recursion overhead and enables space optimization. Start top-down, convert if needed."}, {"front": "How do you space-optimize 1D DP?", "back": "If dp[i] only depends on dp[i-1] and dp[i-2], replace the array with two variables tracking the last two values. This reduces O(n) space to O(1)."}, {"front": "What is the anti-pattern for DP?", "back": "Jumping to DP without trying greedy first. If greedy works it is simpler and faster. DP is for when you must consider all choices. Not all optimization problems need DP."}]'></div>
