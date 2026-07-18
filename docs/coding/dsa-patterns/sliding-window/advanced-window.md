---
title: Advanced Window Problems
tags:
  - coding
  - dsa
  - sliding-window
  - deque
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Advanced Window Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Advanced sliding windows track richer state inside the window — like a character frequency map — while still moving the two pointers in one pass. "Does this window contain a permutation of the target?" — maintain a count of how many required characters are satisfied, and slide the window: add the right character to the counts, remove the left when the window is too large. If the satisfied count matches, you found it. Still O(n).

## Algorithm Flowchart: Minimum Window Substring

```mermaid
flowchart TD
    Input["s, t"] --> Need["Build Counter of t\nmissing = len(t)"]
    Need --> Expand["Expand Right Pointer\nDecrement need[ch]"]
    Expand --> Check{"missing == 0?"}
    Check -->|No| Expand
    Check -->|Yes| Record["Record Window\nif Shorter than Best"]
    Record --> Shrink["Shrink Left Pointer\nIncrement need[s[left]]"]
    Shrink --> Still{"missing == 0?"}
    Still -->|Yes| Record
    Still -->|No| Expand
    Expand --> End{"right >= len(s)?"}
    End -->|Yes| Return["Return Shortest\nor '' if None"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 4. Permutation in String (Medium)

**Problem:** Check if s2 contains a permutation of s1 as a substring.

**Approach:** Fixed-size window (size = `len(s1)`) with character frequency matching. Use a "matches" counter tracking how many characters have matching frequencies.

```python
from collections import Counter

def check_inclusion(s1: str, s2: str) -> bool:
    if len(s1) > len(s2):
        return False

    count1 = Counter(s1)
    count2 = Counter()
    matches = 0

    for i, ch in enumerate(s2):
        count2[ch] = count2.get(ch, 0) + 1

        # Update matches for the added character
        if count2[ch] == count1.get(ch, 0):
            matches += 1
        elif count2[ch] == count1.get(ch, 0) + 1:
            matches -= 1

        # Remove leftmost character when window exceeds size
        if i >= len(s1):
            left_ch = s2[i - len(s1)]
            if count2[left_ch] == count1.get(left_ch, 0):
                matches += 1
            elif count2[left_ch] == count1.get(left_ch, 0) + 1:
                matches -= 1
            count2[left_ch] -= 1

        if matches == len(count1):
            return True

    return False
```

**Time:** O(n) | **Space:** O(26) = O(1)

**Key technique:** Instead of comparing full Counter objects each step, track a `matches` count — increment when a character reaches the target frequency, decrement when it exceeds.

---

## 5. Minimum Window Substring (Hard)

**Problem:** Find the smallest substring of `s` that contains all characters of `t`.

**Approach:** Variable-size window. Expand until all characters of `t` are covered, then shrink to find the minimum.

```python
from collections import Counter

def min_window(s: str, t: str) -> str:
    need = Counter(t)
    missing = len(t)  # total characters still needed
    left = 0
    best_start, best_len = 0, float('inf')

    for right, ch in enumerate(s):
        if need[ch] > 0:
            missing -= 1
        need[ch] -= 1

        # All characters covered — shrink from left
        while missing == 0:
            if right - left + 1 < best_len:
                best_start, best_len = left, right - left + 1
            need[s[left]] += 1
            if need[s[left]] > 0:
                missing += 1
            left += 1

    return s[best_start:best_start + best_len] if best_len != float('inf') else ''
```

**Time:** O(n) | **Space:** O(t) where t = unique characters in `t`

**Step-by-step:**
1. Expand `right` until all characters of `t` are in the window (`missing == 0`)
2. Record the window if it's the smallest so far
3. Shrink `left` until the window becomes invalid (missing a character)
4. Repeat

**Common mistake:** Not handling duplicate characters in `t` — need to count each occurrence.

---

## 6. Sliding Window Maximum (Hard)

**Problem:** Return the maximum value in each sliding window of size `k`.

**Approach:** Monotonic decreasing deque — the front is always the maximum. Store indices, not values.

```python
from collections import deque

def max_sliding_window(nums: list[int], k: int) -> list[int]:
    dq = deque()  # stores indices, nums[dq[0]] is the max
    result = []

    for i, num in enumerate(nums):
        # Remove indices outside the window
        while dq and dq[0] <= i - k:
            dq.popleft()

        # Maintain decreasing order: remove smaller elements from back
        while dq and nums[dq[-1]] <= num:
            dq.pop()

        dq.append(i)

        # Start recording once we have a full window
        if i >= k - 1:
            result.append(nums[dq[0]])

    return result
```

**Time:** O(n) — each element is pushed and popped at most once | **Space:** O(k)

**Key technique:** The deque stores indices in decreasing order of their values. The front is always the window's maximum. When a new element is larger, all smaller elements at the back are useless (they'll never be the max), so remove them.

**ML connection:** Streaming max/min for real-time feature computation, rolling statistics in time-series analysis, peak detection in signal processing.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes advanced sliding window problems harder than basic ones?", "options": ["They use different data structures", "Advanced problems require complex validity checks (maintaining multiple constraints simultaneously), or clever window state management (hash maps for frequency, deques for monotonic order), or non-obvious shrinking conditions", "They are unsolvable", "Advanced sliding window is not used in interviews"], "correct": 1, "explanation": "Advanced sliding window adds complexity in: (1) validity checks - problems like minimum window substring require checking if all target characters are present, needing hash map counts and match tracking, (2) state management - longest repeating character replacement needs both character frequency AND a calculation of max_freq to determine valid windows, (3) non-obvious shrinking - sometimes you shrink one element, sometimes multiple until valid, (4) multiple constraints - some problems combine sum limits with frequency limits. The sliding pattern is the same, but the window validity logic is significantly more complex than simple fixed windows."}]'></div>

<div class="flashcard-deck" data-deck-id="advanced-window" data-cards='[
  {"front": "How does the matches counter optimization work for permutation matching?", "back": "Instead of comparing full Counter objects each step, track a matches count that increments when a character reaches target frequency and decrements when it exceeds. Only check when matches == len(target_counter)."},
  {"front": "What is the expansion-contraction pattern for minimum window substring?", "back": "Expand right pointer until all target characters are covered (missing == 0), then shrink left pointer until the window becomes invalid. Track the shortest valid window seen."},
  {"front": "How does the monotonic deque work for sliding window maximum?", "back": "Store indices in decreasing order of their values. The front is always the max. When a new element arrives, pop smaller elements from the back since they will never be the max. Pop indices outside the window from the front."},
  {"front": "What makes a sliding window problem advanced?", "back": "Complex validity checks with hash maps and match tracking, non-obvious shrinking conditions, multiple simultaneous constraints, or needing a deque for order-based queries."},
  {"front": "How do you handle duplicate characters in substring search?", "back": "Use a running frequency counter and a matches counter that tracks how many character frequencies match the target. Decrement matches when frequency differs from target."}
]'></div>
