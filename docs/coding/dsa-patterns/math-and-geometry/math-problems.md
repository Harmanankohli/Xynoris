---
title: Math Problems
tags:
  - coding
  - dsa
  - math
  - geometry
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Math Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Math and geometry problems convert a visual operation into an index formula. "Rotate a matrix 90 degrees" sounds hard until you notice that the element at row r, column c moves to column (n-1-r), row c — a simple formula. Similarly, spiral traversal just tracks four boundaries (top, bottom, left, right) and peels the matrix layer by layer. Recognizing the underlying mathematical pattern turns apparent complexity into a few arithmetic lines.

## Algorithm Flowchart: Matrix Rotation

```mermaid
flowchart TD
    Input["n x n Matrix"] --> Transpose["Transpose\nSwap (i,j) with (j,i)"]
    Transpose --> Reverse["Reverse Each Row"]
    Reverse --> Done["Matrix Rotated 90\u00b0 CW"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Rotate Image (Medium)

**Problem:** Rotate an n×n matrix 90° clockwise in-place.

**Approach:** Transpose + reverse each row.

```python
def rotate(matrix: list[list[int]]) -> None:
    n = len(matrix)
    # Transpose
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
    # Reverse each row
    for row in matrix:
        row.reverse()
```

**Time:** O(n²) | **Space:** O(1)

---

## 2. Spiral Matrix (Medium)

**Problem:** Return all elements of a matrix in spiral order.

```python
def spiral_order(matrix: list[list[int]]) -> list[int]:
    result = []
    top, bottom, left, right = 0, len(matrix) - 1, 0, len(matrix[0]) - 1
    while top <= bottom and left <= right:
        for c in range(left, right + 1): result.append(matrix[top][c])
        top += 1
        for r in range(top, bottom + 1): result.append(matrix[r][right])
        right -= 1
        if top <= bottom:
            for c in range(right, left - 1, -1): result.append(matrix[bottom][c])
            bottom -= 1
        if left <= right:
            for r in range(bottom, top - 1, -1): result.append(matrix[r][left])
            left += 1
    return result
```

**Time:** O(m·n) | **Space:** O(1)

---

## 3. Set Matrix Zeroes (Medium)

**Problem:** If an element is 0, set its entire row and column to 0. Do it in-place.

**Approach:** Use first row and column as markers.

```python
def set_zeroes(matrix: list[list[int]]) -> None:
    rows, cols = len(matrix), len(matrix[0])
    first_row_zero = any(matrix[0][j] == 0 for j in range(cols))
    first_col_zero = any(matrix[i][0] == 0 for i in range(rows))

    for i in range(1, rows):
        for j in range(1, cols):
            if matrix[i][j] == 0:
                matrix[i][0] = matrix[0][j] = 0

    for i in range(1, rows):
        for j in range(1, cols):
            if matrix[i][0] == 0 or matrix[0][j] == 0:
                matrix[i][j] = 0

    if first_row_zero:
        for j in range(cols): matrix[0][j] = 0
    if first_col_zero:
        for i in range(rows): matrix[i][0] = 0
```

**Time:** O(m·n) | **Space:** O(1)

---

## 4. Happy Number (Easy)

**Problem:** Determine if a number eventually reaches 1 when replaced by the sum of squares of its digits.

**Approach:** Cycle detection with fast/slow pointers.

```python
def is_happy(n: int) -> bool:
    def next_num(num: int) -> int:
        return sum(int(d) ** 2 for d in str(num))

    slow = fast = n
    while True:
        slow = next_num(slow)
        fast = next_num(next_num(fast))
        if fast == 1: return True
        if slow == fast: return False
```

**Time:** O(log n) | **Space:** O(1)

---

## 5. Plus One (Easy)

**Problem:** Increment a large integer represented as a digit array.

```python
def plus_one(digits: list[int]) -> list[int]:
    for i in range(len(digits) - 1, -1, -1):
        if digits[i] < 9:
            digits[i] += 1
            return digits
        digits[i] = 0
    return [1] + digits
```

**Time:** O(n) | **Space:** O(1)

---

## 6. Pow(x, n) (Medium)

**Problem:** Implement x^n efficiently.

**Approach:** Fast exponentiation — `x^n = (x^(n/2))²` for even n.

```python
def my_pow(x: float, n: int) -> float:
    if n < 0:
        x, n = 1/x, -n
    result = 1
    while n:
        if n % 2:
            result *= x
        x *= x
        n //= 2
    return result
```

**Time:** O(log n) | **Space:** O(1)

---

## 7. Multiply Strings (Medium)

**Problem:** Multiply two non-negative integers represented as strings.

```python
def multiply(num1: str, num2: str) -> str:
    m, n = len(num1), len(num2)
    result = [0] * (m + n)
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            mul = int(num1[i]) * int(num2[j])
            p1, p2 = i + j, i + j + 1
            total = mul + result[p2]
            result[p2] = total % 10
            result[p1] += total // 10
    return ''.join(map(str, result)).lstrip('0') or '0'
```

**Time:** O(m·n) | **Space:** O(m+n)

---

## 8. Detect Squares (Medium)

**Problem:** Design a data structure to count axis-aligned squares from a set of points.

```python
from collections import defaultdict

class CountSquares:
    def __init__(self):
        self.points = defaultdict(int)

    def add(self, point: list[int]) -> None:
        self.points[tuple(point)] += 1

    def count(self, point: list[int]) -> int:
        x1, y1 = point
        count = 0
        for (x2, y2), cnt in self.points.items():
            if x2 != x1 and abs(x2 - x1) == abs(y2 - y1):
                count += cnt * self.points.get((x1, y2), 0) * self.points.get((x2, y1), 0)
        return count
```

**Time:** O(n) per count, O(1) per add | **Space:** O(n)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are common mathematical patterns that appear repeatedly in coding interviews?", "options": ["Each problem is unique", "Common patterns: GCD/LCM (Euclidean algorithm), primality (Sieve of Eratosthenes), modular arithmetic (for large numbers), cycle detection (Floyd), factorization, powers (fast exponentiation)", "Higher mathematics like calculus is always needed", "Math problems require no patterns"], "correct": 1, "explanation": "Recurring math patterns: (1) GCD/LCM - Euclidean algorithm for greatest common divisor, LCM = (a×b)/GCD(a,b), appears in fraction problems, (2) primes - Sieve of Eratosthenes for finding primes up to n in O(n log log n), (3) modular arithmetic - (a+b) mod m = ((a mod m) + (b mod m)) mod m, prevents overflow in large number problems, (4) cycle detection - Floyd&#39;s algorithm for detecting cycles in sequences (happy number), (5) fast exponentiation - compute x^n in O(log n) using binary exponentiation. These patterns solve 80% of interview math problems - knowing them converts math problems from insight puzzles to pattern application."}]'></div>


<div class="flashcard-deck" data-deck-id="math-problems" data-cards='[{"front": "How does the set matrix zeroes O(1) space trick work?", "back": "Use the first row and first column as markers. Scan the interior; if cell (i,j) is zero, mark matrix[i][0]=0 and matrix[0][j]=0. Then zero rows/cols based on markers. Handle first row/col separately."}, {"front": "What two approaches work for happy number cycle detection?", "back": "Use a hash set to detect repeated values, or Floyds fast/slow pointer (tortoise and hare) for O(1) space: compute next number at different speeds, detect when slow == fast."}, {"front": "How does plus one handle the carry propagation?", "back": "Scan from rightmost digit: if digit < 9, increment and return. If digit is 9, set to 0 and continue. If all digits were 9, prepend 1 to result."}, {"front": "How do you multiply two string numbers without converting to int?", "back": "Use an array of size m+n. For each digit pair (i,j), multiply and add to position i+j (carry) and i+j+1 (digit). Strip leading zeros at the end."}, {"front": "What is the key insight for multiply strings carry handling?", "back": "Place the multiplication result in positions p1 = i+j and p2 = i+j+1. p1 gets the carry (total // 10), p2 gets the digit (total % 10). Accumulate all contributions."}]'></div>