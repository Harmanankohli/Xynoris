---
title: Fixed & Variable Window Problems
tags:
  - coding
  - dsa
  - sliding-window
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Fixed & Variable Window Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Sliding window is like looking through a moving peephole in a long wall. A fixed-size window keeps the same hole size and slides right. A variable-size window expands and contracts: you grow the right edge until the window satisfies a condition, then shrink the left edge to find the smallest valid window. Both replace an O(n²) double loop with O(n) — you never reprocess the same element twice.

## Algorithm Flowchart: Window Type Decision

```mermaid
flowchart TD
    Q{"Window Size\nGiven?"} -->|Yes| Fixed["Fixed Window\nsum = sum(arr[:k])\nfor i in k..n-1:\nsum += arr[i] - arr[i-k]"]
    Q -->|No| Var["Variable Window\nExpand Right\nWhile Invalid: Shrink Left"]
    Fixed --> Max["Return max/sum"]
    Var --> Long{"Longest or\nSmallest?"}
    Long -->|Longest| MaxLen["Update max\nafter shrink"]
    Long -->|Smallest| MinLen["Update min\nbefore shrink"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Best Time to Buy and Sell Stock (Easy)

**Problem:** Given daily prices, find the maximum profit from one buy-sell transaction.

**Approach:** Track the minimum price seen so far. At each day, compute profit if selling today.

```python
def max_profit(prices: list[int]) -> int:
    min_price = float('inf')
    max_profit = 0
    for price in prices:
        min_price = min(min_price, price)
        max_profit = max(max_profit, price - min_price)
    return max_profit
```

**Time:** O(n) | **Space:** O(1)

**Alternative view:** Sliding window where the window starts at the minimum price and extends to the current price.

**ML connection:** Tracking the best model checkpoint during training — the point of minimum loss before overfitting begins.

---

## 2. Longest Substring Without Repeating Characters (Medium)

**Problem:** Find the length of the longest substring with all unique characters.

**Approach:** Variable-size window with hash map tracking character positions. When a duplicate is found, shrink the window past the previous occurrence.

```python
def length_of_longest_substring(s: str) -> int:
    char_index = {}  # char -> last seen index
    left = 0
    max_len = 0

    for right, ch in enumerate(s):
        if ch in char_index and char_index[ch] >= left:
            left = char_index[ch] + 1
        char_index[ch] = right
        max_len = max(max_len, right - left + 1)

    return max_len
```

**Time:** O(n) | **Space:** O(min(n, charset))

**Key technique:** Only shrink `left` when the duplicate is *within the current window*. Characters seen before the window start are irrelevant.

**Common mistake:** Moving `left` to `char_index[ch] + 1` without checking if the duplicate is in the current window.

---

## 3. Longest Repeating Character Replacement (Medium)

**Problem:** Given a string and integer k, find the longest substring where you can replace at most k characters to make all characters the same.

**Approach:** Maintain a window where `window_size - count_of_most_frequent_char <= k`. If this condition breaks, shrink from the left.

```python
def character_replacement(s: str, k: int) -> int:
    count = {}
    left = 0
    max_freq = 0
    max_len = 0

    for right, ch in enumerate(s):
        count[ch] = count.get(ch, 0) + 1
        max_freq = max(max_freq, count[ch])

        # Window is invalid if we need more than k replacements
        while (right - left + 1) - max_freq > k:
            count[s[left]] -= 1
            left += 1

        max_len = max(max_len, right - left + 1)

    return max_len
```

**Time:** O(n) | **Space:** O(26) = O(1)

**Key insight:** You don't need to update `max_freq` when shrinking — it only affects suboptimal windows. A suboptimal window can never produce a longer result than the optimal one, so keeping a stale `max_freq` is safe.

**Common mistake:** Recomputing `max_freq` from the count dict on every iteration — unnecessary and O(26) each time.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How do you recognize whether a sliding window problem requires a fixed or variable window?", "options": ["All windows are fixed size", "Fixed window: problem specifies exact window size (max sum of k elements); Variable window: problem asks for longest/shortest satisfying a condition (longest substring with ≤k distinct characters)", "Variable windows are always harder", "Window type does not matter"], "correct": 1, "explanation": "Window type depends on problem wording: (1) Fixed window - problem gives exact size (max sum of ANY k consecutive elements, average of subarrays of size k) - you slide a k-size window across the array, (2) Variable window - problem asks for optimal length satisfying a condition (LONGEST substring with at most 2 distinct characters, SMALLEST subarray with sum ≥target) - you expand the window while valid, shrink when invalid. Fixed window has constant size; variable window expands/shrinks dynamically. Template: fixed uses `right - left + 1 == k`, variable uses `while (invalid) shrink`."}]'></div>

<div class="flashcard-deck" data-deck-id="fixed-and-variable-window" data-cards='[
  {"front": "How do you recognize fixed vs variable window problems?", "back": "Fixed window: problem gives exact size k. Variable window: problem asks for longest or shortest substring satisfying a condition, or finding optimal subarray under constraints."},
  {"front": "What is the buy-sell stock pattern?", "back": "Track the minimum price seen so far and compute profit at each step as current price minus min price. This is a degenerate sliding window where the left pointer only moves when a new minimum is found."},
  {"front": "How do you handle duplicates in longest substring without repeating characters?", "back": "Use a hash map tracking the last seen index of each character. When a duplicate is found within the current window, move the left pointer past the previous occurrence."},
  {"front": "What is the key optimization for longest repeating character replacement?", "back": "Track max_freq within the window. Do not recompute it when shrinking a stale max_freq is safe because a suboptimal max_freq can never produce a longer valid window than the true optimum."},
  {"front": "What is the window validity condition for character replacement?", "back": "window_size - max_freq <= k. If the number of characters that need replacement (total minus most frequent) exceeds k, the window is invalid and must shrink."}
]'></div>
