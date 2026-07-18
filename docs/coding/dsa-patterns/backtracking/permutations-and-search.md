---
title: Permutations & Search
tags:
  - coding
  - dsa
  - backtracking
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Permutations & Search

???+ eli5 "🧸 Explain Like I'm 5"
    Backtracking is like trying every combination on a combination lock — you turn the first dial to 1, then try every position of the second dial, then the third. If nothing opens, you go back and turn the first dial to 2, and repeat. Permutation and search problems explore a tree of choices, pruning branches early when you know they can't lead to the answer, so you don't waste time on guaranteed dead ends.

## Algorithm Flow

```mermaid
flowchart TD
    Start["Empty Path"] --> Loop{"Remaining?"}
    Loop -->|Yes| Choose["Pick Element"]
    Choose --> Recurse["Recurse with Remaining"]
    Recurse --> Backtrack["Backtrack"]
    Backtrack --> Loop
    Loop -->|No| Record["Record Permutation"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 5. Permutations (Medium)

**Problem:** Return all possible orderings of distinct integers.

```python
def permute(nums: list[int]) -> list[list[int]]:
    result = []

    def backtrack(path: list[int], remaining: set[int]) -> None:
        if not remaining:
            result.append(path[:])
            return
        for num in list(remaining):
            remaining.remove(num)
            path.append(num)
            backtrack(path, remaining)
            path.pop()
            remaining.add(num)

    backtrack([], set(nums))
    return result
```

**Time:** O(n · n!) | **Space:** O(n)

**Alternative:** Swap-based approach — swap `nums[i]` with `nums[start]`, recurse, swap back.

---

## 6. Word Search (Medium)

**Problem:** Given a 2D board and a word, determine if the word exists by following adjacent cells.

```python
def exist(board: list[list[str]], word: str) -> bool:
    rows, cols = len(board), len(board[0])

    def dfs(r: int, c: int, i: int) -> bool:
        if i == len(word):
            return True
        if r < 0 or r >= rows or c < 0 or c >= cols or board[r][c] != word[i]:
            return False

        temp = board[r][c]
        board[r][c] = '#'  # mark visited

        found = (dfs(r+1, c, i+1) or dfs(r-1, c, i+1) or
                 dfs(r, c+1, i+1) or dfs(r, c-1, i+1))

        board[r][c] = temp  # unmark
        return found

    for r in range(rows):
        for c in range(cols):
            if dfs(r, c, 0):
                return True
    return False
```

**Time:** O(m·n·4^L) where L = word length | **Space:** O(L) recursion

**Key technique:** Mark visited cells by modifying the board in-place (set to `#`), then restore after recursion.

---

## 7. Palindrome Partitioning (Medium)

**Problem:** Partition a string such that every substring is a palindrome. Return all valid partitions.

```python
def partition(s: str) -> list[list[str]]:
    result = []

    def backtrack(start: int, path: list[str]) -> None:
        if start == len(s):
            result.append(path[:])
            return
        for end in range(start + 1, len(s) + 1):
            if s[start:end] == s[start:end][::-1]:
                path.append(s[start:end])
                backtrack(end, path)
                path.pop()

    backtrack(0, [])
    return result
```

**Time:** O(n · 2^n) | **Space:** O(n)

---

## 8. Letter Combinations of a Phone Number (Medium)

**Problem:** Given a digit string, return all possible letter combinations (phone keypad mapping).

```python
def letter_combinations(digits: str) -> list[str]:
    if not digits:
        return []
    mapping = {
        '2': 'abc', '3': 'def', '4': 'ghi', '5': 'jkl',
        '6': 'mno', '7': 'pqrs', '8': 'tuv', '9': 'wxyz'
    }
    result = []

    def backtrack(i: int, path: list[str]) -> None:
        if i == len(digits):
            result.append(''.join(path))
            return
        for ch in mapping[digits[i]]:
            path.append(ch)
            backtrack(i + 1, path)
            path.pop()

    backtrack(0, [])
    return result
```

**Time:** O(4^n · n) | **Space:** O(n)

---

## 9. N-Queens (Hard)

**Problem:** Place `n` queens on an `n×n` board so no two queens attack each other.

```python
def solve_n_queens(n: int) -> list[list[str]]:
    result = []

    def backtrack(row: int, cols: set, diags: set, anti_diags: set, board: list[str]) -> None:
        if row == n:
            result.append(board[:])
            return
        for col in range(n):
            if col in cols or (row - col) in diags or (row + col) in anti_diags:
                continue
            cols.add(col)
            diags.add(row - col)
            anti_diags.add(row + col)
            board.append('.' * col + 'Q' + '.' * (n - col - 1))
            backtrack(row + 1, cols, diags, anti_diags, board)
            board.pop()
            cols.remove(col)
            diags.remove(row - col)
            anti_diags.remove(row + col)

    backtrack(0, set(), set(), set(), [])
    return result
```

**Time:** O(n!) | **Space:** O(n²)

**Key insight:** Track three sets — columns, diagonals (`row - col` is constant along diagonals), and anti-diagonals (`row + col` is constant). This gives O(1) conflict checking.

**ML connection:** Constraint satisfaction problems, search in combinatorial spaces, hyperparameter grid search with constraints.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does permutation backtracking differ from subset backtracking?", "options": ["They are identical", "Permutations use all elements in different orders, requiring tracking of used elements (visited set or swap-based approach), while subsets choose which elements to include regardless of order", "Permutations are easier", "Permutations do not need backtracking"], "correct": 1, "explanation": "Permutation backtracking differences: (1) permutations use ALL n elements, just in different orders → n! solutions vs 2ⁿ subsets, (2) need to track which elements are used - use a visited set or in-place swapping, (3) template: `def backtrack(path): if len(path)==n: result.append(path[:]); for i in range(n): if not used[i]: used[i]=True; path.append(nums[i]); backtrack(path); path.pop(); used[i]=False`, (4) subsets choose elements, permutations arrange elements. Both use choose → explore → unchoose pattern, but permutations need used-tracking and generate more solutions."}]'></div>

<div class="flashcard-deck" data-deck-id="permutations-and-search" data-cards='[
  {"front": "How does permutation backtracking differ from subset backtracking?", "back": "Permutations use all elements in different orders, requiring tracking of used elements via a visited set or swap-based approach. Subsets choose which elements to include regardless of order. Permutations produce n! results vs 2^n for subsets."},
  {"front": "What is the swap-based approach for generating permutations?", "back": "Swap nums[i] with nums[start], recurse on start+1, then swap back. This avoids a separate visited set and builds permutations in-place without extra space for tracking used elements."},
  {"front": "How do you handle visited cells in grid backtracking like Word Search?", "back": "Mark cells in-place by modifying the grid (e.g., set to '#'), recurse, then restore after recursion. This avoids a separate visited set and is memory efficient, using the grid itself for tracking."},
  {"front": "What is the N-Queens conflict detection pattern?", "back": "Track three sets: columns (col), main diagonals (row - col), and anti-diagonals (row + col). A position is safe if not in any set. This gives O(1) conflict checking without checking all other queens."},
  {"front": "What is the key pruning technique in palindrome partitioning?", "back": "Check if the current substring is a palindrome before recursing. If not, skip it. This avoids exploring partitions that contain non-palindromic substrings, and is the main pruning since input is consumed linearly."}
]'></div>
