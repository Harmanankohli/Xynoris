---
title: Array Greedy
tags:
  - coding
  - dsa
  - greedy
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Array Greedy

???+ eli5 "🧸 Explain Like I'm 5"
    Greedy algorithms make the locally best choice at each step without reconsidering earlier choices. "Maximum subarray" — Kadane's algorithm: walk through the array, and at each number, decide "should I extend the existing sum or start fresh?" If the running sum goes negative, throw it away and start fresh. The key insight is that the locally best choice (keep or restart) always leads to the globally best answer — no backtracking needed.

## 1. Maximum Subarray (Medium)

**Problem:** Find the contiguous subarray with the largest sum.

**Approach:** Kadane's algorithm — at each step, decide: extend the current subarray or start a new one.

```python
def max_sub_array(nums: list[int]) -> int:
    curr_sum = max_sum = nums[0]
    for num in nums[1:]:
        curr_sum = max(num, curr_sum + num)
        max_sum = max(max_sum, curr_sum)
    return max_sum
```

**Time:** O(n) | **Space:** O(1)

**Key insight:** If the running sum goes negative, it's better to start fresh at the current element.

**ML connection:** Finding maximum gain/loss segments in time-series data, identifying best training windows.

---

## 2. Jump Game (Medium)

**Problem:** Given jump lengths at each position, determine if you can reach the last index.

**Approach:** Track the farthest reachable index. If at any point the current index exceeds it, return False.

```python
def can_jump(nums: list[int]) -> bool:
    farthest = 0
    for i, jump in enumerate(nums):
        if i > farthest:
            return False
        farthest = max(farthest, i + jump)
    return True
```

**Time:** O(n) | **Space:** O(1)

---

## 3. Jump Game II (Medium)

**Problem:** Find the minimum number of jumps to reach the last index.

**Approach:** BFS-like — track current range and farthest reachable. Increment jumps at each range boundary.

```python
def jump(nums: list[int]) -> int:
    jumps = 0
    current_end = 0
    farthest = 0
    for i in range(len(nums) - 1):
        farthest = max(farthest, i + nums[i])
        if i == current_end:
            jumps += 1
            current_end = farthest
    return jumps
```

**Time:** O(n) | **Space:** O(1)

**Key insight:** Each "level" of the BFS represents one jump. Process all positions in the current level before incrementing the jump count.

---

## 4. Gas Station (Medium)

**Problem:** Find the starting gas station to complete a circular route, or -1 if impossible.

**Approach:** If total gas >= total cost, a solution exists. Find the start by resetting when the tank goes negative.

```python
def can_complete_circuit(gas: list[int], cost: list[int]) -> int:
    if sum(gas) < sum(cost):
        return -1
    start = 0
    tank = 0
    for i in range(len(gas)):
        tank += gas[i] - cost[i]
        if tank < 0:
            start = i + 1
            tank = 0
    return start
```

**Time:** O(n) | **Space:** O(1)

**Proof:** If we can't reach station `j` from station `i`, then we can't reach `j` from any station between `i` and `j` either (they'd have even less fuel).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the common pattern in array greedy problems (jump game, gas station)?", "options": ["Always pick the maximum", "Track a running quantity (max reach, remaining gas) that represents feasibility, greedily making choices that maximize or maintain this quantity", "Greedy does not work on arrays", "DP is always needed"], "correct": 1, "explanation": "Array greedy pattern: (1) jump game - track max reachable index, for each position update max_reach = max(max_reach, i + nums[i]), check if you can reach end, (2) gas station - track running gas surplus/deficit, if total gas >= total cost there is a solution, start from first station where surplus does not go negative, (3) the pattern: maintain a running metric that represents problem feasibility, make greedy choices that optimize this metric. Greedy works when the locally best choice (max reach, first non-negative start) leads to the global solution. These are O(n) vs O(n²) or exponential for DP."}]'></div>

<div class="flashcard-deck" data-deck-id="greedy-array-greedy" data-cards='[{"front": "What is Kadane's algorithm and when is it applicable?", "back": "Track running sum, reset to 0 when negative. At each element, decide: extend current subarray or start fresh. O(n) time, O(1) space. Works when the optimal subarray can discard negative prefixes."}, {"front": "What is the farthest-reach pattern for jump game problems?", "back": "Track the maximum reachable index. If current index exceeds farthest, return False. Update farthest = max(farthest, i + nums[i]). Greedily extend reach without considering exact paths."}, {"front": "How does Jump Game II use BFS levels?", "back": "Track current_end (boundary of current jump). Process all positions in current window, updating farthest. When i hits current_end, increment jumps and set current_end = farthest. Each level is one jump."}, {"front": "What is the tank-reset pattern for gas station?", "back": "If total gas >= total cost, solution exists. Track running tank; if tank goes negative, reset start to next station and tank to 0. Proof: if you can't reach j from i, you can't reach j from any station between i and j."}, {"front": "What is the proof technique for gas station correctness?", "back": "If the running tank goes negative at station j, all stations between the start and j are unreachable as starting points. The proof uses contradiction: if station k between start and j worked, the tank would have stayed non-negative at j."}]'></div>
