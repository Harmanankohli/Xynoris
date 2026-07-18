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

## Algorithm Flowchart: Longest Consecutive Sequence

```mermaid
flowchart TD
    Input["nums[]"] --> Set["Build Hash Set"]
    Set --> Loop{"For Each num in Set"}
    Loop --> Start{"num-1 in Set?"}
    Start -->|Yes| Loop
    Start -->|No| Count["Streak = 1\ncurr = num"]
    Count --> Extend{"curr+1 in Set?"}
    Extend -->|Yes| Inc["curr += 1\nstreak += 1"]
    Inc --> Extend
    Extend -->|No| Update["max = max(max, streak)"]
    Update --> Loop
    Loop -->|Done| Result["Return max"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When should you use a hash set vs. a hash map in interview problems?", "options": ["Always use hash maps", "Use hash sets for existence checks and deduplication (O(1) lookup without values), and hash maps when you need to store associated data like counts, indices, or mappings", "Sets and maps are identical", "Never use sets"], "correct": 1, "explanation": "Choose based on what you need to store: (1) hash set - when you only care about existence (does this element exist?), deduplication (remove duplicates), or membership checking (is this in the allowed set?). Examples: longest consecutive sequence (check if x-1 exists), contains duplicate (check if seen before). Sets use less memory than maps. (2) hash map - when you need associated data: counts (character frequency), indices (two sum stores value→index), groups (group anagrams stores signature→[words]). The rule: if you only need yes/no, use set; if you need to retrieve data, use map."}]'></div>

<div class="flashcard-deck" data-deck-id="set-and-counting" data-cards='[
  {"front": "What is the key insight for O(n) consecutive sequence finding?", "back": "Use a hash set for O(1) lookups and only start counting from elements that have no left neighbor (num-1 not in set). This ensures each element is visited at most twice total."},
  {"front": "When should you validate constraints with hash sets?", "back": "When a problem involves multiple independent constraints on the same data, like rows, columns, and boxes in Sudoku. Use separate sets per constraint and check membership before adding."},
  {"front": "How do you distinguish set problems from map problems?", "back": "If you only need existence yes/no, use a set. If you need associated data like counts, indices, or groupings, use a map. This is the fundamental decision rule."},
  {"front": "What is the box-index formula pattern for 2D validation?", "back": "box_idx = (row // 3) * 3 + (col // 3) maps any cell in a 9x9 grid to one of 9 sub-boxes. Generalizes to any grid with partition_size x partition_size subgrids."},
  {"front": "What does the start-of-sequence optimization cost?", "back": "O(n) extra space for the set, but ensures O(n) time by only processing each element in its sequence once, avoiding O(n log n) sorting or O(n2) repeated scanning."}
]'></div>
