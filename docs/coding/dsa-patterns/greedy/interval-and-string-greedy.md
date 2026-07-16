---
title: Interval & String Greedy
tags:
  - coding
  - dsa
  - greedy
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Interval & String Greedy

???+ eli5 "🧸 Explain Like I'm 5"
    Interval greedy problems ask how to schedule or merge overlapping intervals. The trick: sort by start (or end) time, then process them in order, making a greedy decision at each step — "does this interval overlap the last one? If yes, merge; if no, start a new group." String greedy problems are similar: process characters left to right and make the locally best choice each step — the kind of choice that's provably safe to commit to without looking ahead.

## 5. Hand of Straights (Medium)

**Problem:** Determine if a hand of cards can be rearranged into groups of consecutive cards of size W.

**Approach:** Sort + greedily form consecutive groups using Counter.

```python
from collections import Counter

def is_n_straight_hand(hand: list[int], group_size: int) -> bool:
    if len(hand) % group_size != 0:
        return False
    count = Counter(hand)
    for card in sorted(count):
        if count[card] > 0:
            need = count[card]
            for i in range(card, card + group_size):
                if count[i] < need:
                    return False
                count[i] -= need
    return True
```

**Time:** O(n log n) | **Space:** O(n)

---

## 6. Merge Triplets to Form Target Triplet (Medium)

**Problem:** Given triplets and a target, find if any subset of triplets can be merged to form the target.

**Approach:** Only consider triplets where no value exceeds the target. Track the max of each position.

```python
def merge_triplets(triplets: list[list[int]], target: list[int]) -> bool:
    result = [0, 0, 0]
    for t in triplets:
        if t[0] <= target[0] and t[1] <= target[1] and t[2] <= target[2]:
            result = [max(result[i], t[i]) for i in range(3)]
    return result == target
```

**Time:** O(n) | **Space:** O(1)

**Key insight:** Any triplet with a value exceeding the target in any position is useless — it can never contribute to the answer.

---

## 7. Partition Labels (Medium)

**Problem:** Partition a string into as many parts as possible so that each letter appears in at most one part.

**Approach:** Track the last occurrence of each character. Extend the partition until the current position reaches the max last occurrence of all characters in the partition.

```python
def partition_labels(s: str) -> list[int]:
    last = {c: i for i, c in enumerate(s)}
    result = []
    start = end = 0
    for i, c in enumerate(s):
        end = max(end, last[c])
        if i == end:
            result.append(end - start + 1)
            start = i + 1
    return result
```

**Time:** O(n) | **Space:** O(1) — at most 26 characters

---

## 8. Valid Parenthesis String (Medium)

**Problem:** Check if a string with `(`, `)`, and `*` is valid. `*` can be `(`, `)`, or empty.

**Approach:** Track the range [lo, hi] of possible open parentheses count.

```python
def check_valid_string(s: str) -> bool:
    lo = hi = 0
    for ch in s:
        if ch == '(':
            lo += 1; hi += 1
        elif ch == ')':
            lo -= 1; hi -= 1
        else:  # '*'
            lo -= 1; hi += 1
        if hi < 0:
            return False
        lo = max(lo, 0)
    return lo == 0
```

**Time:** O(n) | **Space:** O(1)

**Key insight:** `lo` tracks the minimum possible open count (treating `*` as `)` or empty). `hi` tracks the maximum (treating `*` as `(`). If `hi` goes negative, too many `)`. If `lo` is 0 at the end, valid.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does sorting often precede greedy algorithms (interval scheduling, string concatenation)?", "options": ["Sorting is always needed", "Sorting imposes an order that makes the greedy choice property visible - earliest end time for intervals, custom order for string concatenation - enabling locally optimal choices", "Sorting is unrelated to greedy", "Greedy never needs sorting"], "correct": 1, "explanation": "Sorting enables greedy: (1) interval scheduling - sorting by end time makes the greedy choice obvious (pick earliest finish, maximizing room for future intervals), random order hides this, (2) non-overlapping intervals - sort by start or end time, then greedily remove conflicts, (3) string concatenation - custom sort by comparing a+b vs b+a makes greedy order correct, (4) fractional knapsack - sort by value/weight ratio. Sorting is O(n log n) but reveals structure that makes greedy work in O(n) after. The pattern: if problem has ordering dependencies, sort first to expose the greedy structure."}]'></div>

<div class="flashcard-deck" data-deck-id="greedy-interval-and-string-greedy" data-cards='[{"front": "How does sorting enable greedy for interval problems?", "back": "Sorting by end time reveals the optimal greedy choice: pick the interval that ends earliest. Without sorting, the optimal choice isn't visible. Sorting converts hidden structure into obvious greedy decisions."}, {"front": "What is the last-occurrence tracking pattern for partition labels?", "back": "Map each character to its last index. Walk through the string, extending end = max(end, last[c]). When i == end, a partition ends. This greedy maximizes the number of partitions."}, {"front": "What is the range tracking pattern for valid parenthesis with wildcards?", "back": "Track lo (minimum possible open count) and hi (maximum possible open count). Treat * as ) (lo decreases) or as ( (hi increases). If hi goes negative, invalid. Return lo == 0 at end."}, {"front": "How does the triplets merging pattern work?", "back": "Only consider triplets where no value exceeds the target — any triplet exceeding target is useless. Track the max of each position from valid triplets. If result equals target, it is achievable."}, {"front": "How does the consecutive groups pattern work for Hand of Straights?", "back": "Sort unique cards. For each card with remaining count, form a consecutive group of size group_size, decrementing counts. If any card has insufficient count for its group, return False."}]'></div>
