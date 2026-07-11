---
title: Set & Counting Patterns
tags:
  - coding
  - dsa
  - arrays
  - hash-set
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Set & Counting Patterns

???+ eli5 "🧸 Explain Like I'm 5"
    A set is like a bag that refuses duplicates — if you try to add an item that's already there, it just ignores you. Counting patterns track how many times each thing appears. Together they answer "are there any repeats?" or "what's the most common item?" with one loop through the data. Many "check validity" or "find frequency" problems reduce to building a set or a frequency counter and inspecting it.

## 8. Valid Sudoku (Medium)

**Problem:** Determine if a 9x9 Sudoku board is valid. Each row, column, and 3x3 box must contain no duplicate digits.

**Approach:** Use hash sets per row, column, and 3x3 box. Process each cell once.

```python
def is_valid_sudoku(board: list[list[str]]) -> bool:
    rows = [set() for _ in range(9)]
    cols = [set() for _ in range(9)]
    boxes = [set() for _ in range(9)]

    for r in range(9):
        for c in range(9):
            val = board[r][c]
            if val == '.':
                continue
            box_idx = (r // 3) * 3 + (c // 3)
            if val in rows[r] or val in cols[c] or val in boxes[box_idx]:
                return False
            rows[r].add(val)
            cols[c].add(val)
            boxes[box_idx].add(val)
    return True
```

**Time:** O(81) = O(1) — fixed 9x9 board

**Space:** O(81) = O(1)

**Key insight:** Box index formula `box_idx = (row // 3) * 3 + (col // 3)` maps each cell to one of 9 boxes. Alternatively, use `(row // 3, col // 3)` as a tuple key.

**Common mistake:** Forgetting that we only need to validate (not solve). Each constraint is checked independently.

---

## 9. Longest Consecutive Sequence (Medium)

**Problem:** Given an unsorted array, find the length of the longest consecutive elements sequence. Must run in O(n) time.

**Approach:** Hash set — for each element, only start counting if it's the start of a sequence (no left neighbor exists).

```python
def longest_consecutive(nums: list[int]) -> int:
    num_set = set(nums)
    longest = 0

    for num in num_set:
        # Only start counting from sequence starts
        if num - 1 not in num_set:
            current = num
            streak = 1
            while current + 1 in num_set:
                current += 1
                streak += 1
            longest = max(longest, streak)

    return longest
```

**Time:** O(n) — each element is visited at most twice (once in outer loop, once in while loop)

**Space:** O(n)

**Why O(n)?** The key optimization is `if num - 1 not in num_set` — this ensures we only start counting from the beginning of each sequence. Each element participates in exactly one while-loop traversal.

**Common mistake:** Sorting the array first → O(n log n). The interviewer specifically asks for O(n).

**ML connection:** Finding contiguous segments in time-series data, identifying runs of consecutive predictions in sequence labeling.
