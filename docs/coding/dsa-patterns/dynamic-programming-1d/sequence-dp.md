---
title: Sequence DP
tags:
  - coding
  - dsa
  - dynamic-programming
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Sequence DP

???+ eli5 "🧸 Explain Like I'm 5"
    Sequence DP problems find the best way to make up a total from smaller pieces. Coin change: what is the fewest coins to make 11 cents? You fill a table — "best way to make 0 cents, 1 cent, 2 cents, ... 11 cents" — by building on smaller solved totals. Each new total just checks "which coin can I add to a smaller solved total to land here cheaply?" The answer to the big question pops out of the final cell in the table.
## Algorithm Flow

```mermaid
flowchart TD
    Init["dp[0]=0, rest=inf"] --> Loop["For amount 1..target"]
    Loop --> Try["Try Each Coin"]
    Try --> Min["dp[a] = min(dp[a], dp[a-c]+1)"]
    Min --> Loop
    Loop --> Result["Return dp[target]"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 9. Coin Change (Medium)

**Problem:** Find the fewest coins to make up an amount. Each coin can be used unlimited times.

**Recurrence:** `dp[amount] = min(dp[amount - coin] + 1)` for each coin.

```python
def coin_change(coins: list[int], amount: int) -> int:
    dp = [float('inf')] * (amount + 1)
    dp[0] = 0
    for i in range(1, amount + 1):
        for coin in coins:
            if coin <= i and dp[i - coin] != float('inf'):
                dp[i] = min(dp[i], dp[i - coin] + 1)
    return dp[amount] if dp[amount] != float('inf') else -1
```

**Time:** O(amount · coins) | **Space:** O(amount)

**Note:** This is an unbounded knapsack variant — each coin can be used multiple times.

---

## 10. Maximum Product Subarray (Medium)

**Problem:** Find the contiguous subarray with the largest product.

**Key insight:** Track both max AND min at each position — a negative number times the minimum becomes the maximum.

```python
def max_product(nums: list[int]) -> int:
    result = nums[0]
    curr_max = curr_min = nums[0]

    for num in nums[1:]:
        if num < 0:
            curr_max, curr_min = curr_min, curr_max
        curr_max = max(num, curr_max * num)
        curr_min = min(num, curr_min * num)
        result = max(result, curr_max)

    return result
```

**Time:** O(n) | **Space:** O(1)

**Why track min?** `negative * negative = positive`. The worst minimum can become the best maximum.

---

## 11. Longest Increasing Subsequence (Medium)

**Problem:** Find the length of the longest strictly increasing subsequence.

**Approach 1:** DP — O(n²)

```python
def length_of_lis(nums: list[int]) -> int:
    n = len(nums)
    dp = [1] * n
    for i in range(1, n):
        for j in range(i):
            if nums[j] < nums[i]:
                dp[i] = max(dp[i], dp[j] + 1)
    return max(dp)
```

**Approach 2:** Binary search — O(n log n)

```python
import bisect

def length_of_lis_bs(nums: list[int]) -> int:
    tails = []  # tails[i] = smallest tail of all increasing subsequences of length i+1
    for num in nums:
        pos = bisect.bisect_left(tails, num)
        if pos == len(tails):
            tails.append(num)
        else:
            tails[pos] = num
    return len(tails)
```

**Time:** O(n log n) | **Space:** O(n)

**Key insight for binary search:** `tails` is always sorted. `tails[i]` stores the smallest possible tail element for subsequences of length `i+1`.

---

## 12. Partition Equal Subset Sum (Medium)

**Problem:** Can the array be partitioned into two subsets with equal sum?

**Approach:** 0/1 knapsack — can we select elements summing to `total/2`?

```python
def can_partition(nums: list[int]) -> bool:
    total = sum(nums)
    if total % 2:
        return False
    target = total // 2
    dp = [False] * (target + 1)
    dp[0] = True
    for num in nums:
        for j in range(target, num - 1, -1):  # reverse to avoid using same element twice
            dp[j] = dp[j] or dp[j - num]
    return dp[target]
```

**Time:** O(n · target) | **Space:** O(target)

**Key technique:** Iterate `j` in reverse to ensure each element is used at most once (0/1 knapsack).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key pattern for sequence DP problems (longest increasing subsequence, longest common subsequence)?", "options": ["They always use O(n²) space", "Sequence DP typically uses dp[i] to represent the best solution ending at or including element i, building solutions by considering previous elements", "Greedy always works better", "They require 2D arrays"],     "correct": 1, "explanation": "Sequence DP pattern: (1) dp[i] represents the best solution (longest, maximum, count) ending at or including index i, (2) to compute dp[i], consider all previous indices j < i and check if element i can extend the solution at j, (3) longest increasing subsequence - dp[i] = max(dp[j] + 1) for all j where arr[j] < arr[i], (4) this is O(n²) but can be optimized to O(n log n) with binary search + patience sorting for LIS. The pattern: each element decides whether to extend a previous subsequence or start fresh. This differs from climbing stairs where you only look back 1-2 steps."}]'></div>

<div class="flashcard-deck" data-deck-id="sequence-dp" data-cards='[
  {"front": "What defines sequence DP versus simple linear DP?", "back": "Sequence DP considers all previous indices j < i when computing dp[i], not just the last 1-2. This gives O(n²) time, unlike linear DPs O(n)."},
  {"front": "How does the 0/1 knapsack pattern differ from unbounded knapsack in DP?", "back": "0/1 knapsack iterates capacity in reverse to prevent reusing items; unbounded iterates forward, allowing unlimited reuse of each item."},
  {"front": "What is the key insight for maximum product subarray?", "back": "Track both max and min at each position because a negative number times a minimum can become the maximum. Swap max and min when encountering a negative value."},
  {"front": "When can LIS be optimized from O(n^2) to O(n log n)?", "back": "Use patience sorting with a tails array where tails[i] = smallest tail of all increasing subsequences of length i+1. Binary search finds the insertion position."},
  {"front": "What partition problem pattern maps to 0/1 knapsack?", "back": "Partition Equal Subset Sum — check if a subset sums to total/2. Use 1D boolean dp with reverse iteration to avoid reuse. If the target cannot be achieved, it is impossible."}
]'></div>
