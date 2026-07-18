---
title: Advanced DP
tags:
  - coding
  - dsa
  - dynamic-programming
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Advanced DP

???+ eli5 "🧸 Explain Like I'm 5"
    Advanced DP problems have states beyond just "position in array" — like "do I currently hold a stock?" or "am I on cooldown?" Instead of a 1D table, you track multiple states at each position. Think of it as a scorecard with several columns: for each day, you write down the best outcome if you're holding, selling, or resting. Each day's column depends only on the previous day's column — you never revisit earlier days.

## Algorithm Flow

```mermaid
flowchart TD
    Init["hold=-inf, sold=0, rest=0"] --> Loop["For Each Price"]
    Loop --> Calc["new_hold = max(hold, rest-price)"]
    Loop --> CalcS["new_sold = hold+price"]
    Loop --> CalcR["new_rest = max(rest, sold)"]
    Calc --> Update["Update States"]
    CalcS --> Update
    CalcR --> Update
    Update --> Loop
    Loop --> Result["Return max(sold, rest)"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 7. Best Time to Buy and Sell Stock with Cooldown (Medium)

**Problem:** Buy/sell stocks with unlimited transactions, but must wait one day after selling before buying again.

**Approach:** State machine DP with three states: hold, sold, rest.

```python
def max_profit(prices: list[int]) -> int:
    hold, sold, rest = float('-inf'), 0, 0
    for price in prices:
        prev_hold, prev_sold, prev_rest = hold, sold, rest
        hold = max(prev_hold, prev_rest - price)   # keep holding or buy
        sold = prev_hold + price                     # sell today
        rest = max(prev_rest, prev_sold)             # rest or cooldown
    return max(sold, rest)
```

**Time:** O(n) | **Space:** O(1)

---

## 8. Coin Change II (Medium)

**Problem:** Count the number of combinations (not permutations) that make up an amount.

```python
def change(amount: int, coins: list[int]) -> int:
    dp = [0] * (amount + 1)
    dp[0] = 1
    for coin in coins:          # outer loop: coins (avoids counting permutations)
        for i in range(coin, amount + 1):
            dp[i] += dp[i - coin]
    return dp[amount]
```

**Time:** O(amount · coins) | **Space:** O(amount)

**Key:** Iterate coins in the outer loop. If the inner loop iterated coins, we'd count permutations (e.g., 1+2 and 2+1 as different).

---

## 9. Target Sum (Medium)

**Problem:** Add +/- to each number to reach a target sum. Count ways.

**Approach:** Convert to subset sum — find subset P where `P = (target + total) / 2`.

```python
from collections import Counter

def find_target_sum_ways(nums: list[int], target: int) -> int:
    total = sum(nums)
    if (target + total) % 2 != 0 or abs(target) > total:
        return 0
    subset_sum = (target + total) // 2

    dp = [0] * (subset_sum + 1)
    dp[0] = 1
    for num in nums:
        for j in range(subset_sum, num - 1, -1):
            dp[j] += dp[j - num]
    return dp[subset_sum]
```

**Time:** O(n · subset_sum) | **Space:** O(subset_sum)

---

## 10. Burst Balloons (Hard)

**Problem:** Burst balloons to maximize coins. Bursting balloon `i` gives `nums[i-1] * nums[i] * nums[i+1]` coins.

**Approach:** Interval DP — think about which balloon is burst LAST in each subarray, not first.

```python
def max_coins(nums: list[int]) -> int:
    nums = [1] + nums + [1]
    n = len(nums)
    dp = [[0] * n for _ in range(n)]

    for length in range(2, n):  # gap between i and j
        for i in range(0, n - length):
            j = i + length
            for k in range(i + 1, j):  # k is the last balloon burst in (i, j)
                dp[i][j] = max(dp[i][j],
                    dp[i][k] + dp[k][j] + nums[i] * nums[k] * nums[j])

    return dp[0][n-1]
```

**Time:** O(n³) | **Space:** O(n²)

**Key insight:** Instead of "which balloon to burst first," think "which balloon is burst last in range (i, j)." The last balloon gets the boundary values as multipliers.

---

## 11. Regular Expression Matching (Hard)

**Problem:** Implement regex matching with `.` (any single char) and `*` (zero or more of preceding char).

```python
def is_match(s: str, p: str) -> bool:
    m, n = len(s), len(p)
    dp = [[False] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = True

    # Handle patterns like a*, a*b*, a*b*c* that can match empty string
    for j in range(2, n + 1):
        if p[j-1] == '*':
            dp[0][j] = dp[0][j-2]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if p[j-1] == '*':
                # Zero occurrences of preceding char
                dp[i][j] = dp[i][j-2]
                # One or more occurrences (if preceding char matches)
                if p[j-2] == '.' or p[j-2] == s[i-1]:
                    dp[i][j] = dp[i][j] or dp[i-1][j]
            elif p[j-1] == '.' or p[j-1] == s[i-1]:
                dp[i][j] = dp[i-1][j-1]

    return dp[m][n]
```

**Time:** O(m·n) | **Space:** O(m·n)

**Key insight:** `*` can match zero or more of the preceding character. Zero: `dp[i][j-2]`. More: if current chars match, `dp[i-1][j]` (stay at same `*` pattern).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes advanced DP problems harder than basic DP?", "options": ["They use more memory", "Advanced DP requires complex state definitions (3D+ DP, bitmask DP for subsets), non-obvious recurrence relations, or combining DP with other techniques (DP + greedy, DP + graph)", "Advanced DP is unsolvable", "They just have larger inputs"],     "correct": 1, "explanation": "Advanced DP adds complexity through: (1) higher dimensions - some problems need dp[i][j][k] or more (buy/sell stock with cooldown, 3-way LCS), (2) bitmask DP - use bitmask to represent subsets in O(2ⁿ) state space (traveling salesman, assignment problems), (3) state minimization - recognize that you can reduce state space (buy/sell stock seems to need many states but can be done with 2-4), (4) combining techniques - some problems need DP + monotonic deque (sliding window maximum), DP + binary search. Basic DP has clear states and recurrences; advanced DP requires creative state design and non-obvious optimizations."}]'></div>

<div class="flashcard-deck" data-deck-id="advanced-dp" data-cards='[
  {"front": "What pattern does state-machine DP (buy/sell stock with cooldown) illustrate?", "back": "Track multiple states at each position (hold, sold, rest) where each state depends on the previous days states. O(n) time, O(1) space with rolling variables."},
  {"front": "How do you count combinations vs permutations in coin change II?", "back": "Iterate coins in the outer loop and amounts in the inner loop (combinations). Reversing makes coins in inner loop count permutations (1+2 and 2+1 as different)."},
  {"front": "What is the key insight for burst balloons (interval DP)?", "back": "Think about which balloon is burst LAST in range (i,j), not first. The last balloon gets the boundary values as multipliers, and subranges are independent."},
  {"front": "How does target sum reduce to subset sum?", "back": "Let P be positive subset. Sum(P) - Sum(N) = target, Sum(P) + Sum(N) = total. So Sum(P) = (target + total) / 2. Find subsets summing to this value."},
  {"front": "What is the regex matching * (star) recurrence?", "back": "Zero occurrences: dp[i][j] = dp[i][j-2]. One or more: if preceding char matches s[i-1], dp[i][j] = dp[i-1][j] (stay at same pattern, consume one char)."}
]'></div>
