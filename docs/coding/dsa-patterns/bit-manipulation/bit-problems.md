---
title: Bit Manipulation Problems
tags:
  - coding
  - dsa
  - bit-manipulation
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Bit Manipulation Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Bit manipulation works directly with the 0s and 1s inside a number instead of its decimal value. XOR is the magic trick: anything XOR'd with itself becomes zero, and anything XOR'd with zero stays unchanged. So if you XOR all numbers in a list, paired duplicates cancel out and you're left with the lone number. Bit shifts multiply or divide by 2 instantly — handy when you want to count how many 1-bits a number contains.

## 1. Single Number (Easy)

**Problem:** Every element appears twice except one. Find the single one.

```python
def single_number(nums: list[int]) -> int:
    result = 0
    for num in nums:
        result ^= num
    return result
```

**Time:** O(n) | **Space:** O(1)

**Why it works:** XOR is commutative and associative. Duplicates cancel out (`a ^ a = 0`), leaving only the unique element.

---

## 2. Number of 1 Bits (Easy)

**Problem:** Count the number of '1' bits in an integer.

**Approach:** Brian Kernighan's algorithm — `n & (n-1)` clears the lowest set bit.

```python
def hamming_weight(n: int) -> int:
    count = 0
    while n:
        n &= n - 1
        count += 1
    return count
```

**Time:** O(k) where k = number of set bits | **Space:** O(1)

---

## 3. Counting Bits (Easy)

**Problem:** For each number from 0 to n, count the number of 1 bits.

```python
def count_bits(n: int) -> list[int]:
    dp = [0] * (n + 1)
    for i in range(1, n + 1):
        dp[i] = dp[i >> 1] + (i & 1)
    return dp
```

**Time:** O(n) | **Space:** O(n)

**Recurrence:** `dp[i] = dp[i // 2] + (i % 2)` — shifting right by 1 removes the last bit.

---

## 4. Reverse Bits (Easy)

**Problem:** Reverse the bits of a 32-bit unsigned integer.

```python
def reverse_bits(n: int) -> int:
    result = 0
    for _ in range(32):
        result = (result << 1) | (n & 1)
        n >>= 1
    return result
```

**Time:** O(1) — always 32 iterations | **Space:** O(1)

---

## 5. Missing Number (Easy)

**Problem:** Given n distinct numbers in [0, n], find the missing one.

```python
def missing_number(nums: list[int]) -> int:
    result = len(nums)
    for i, num in enumerate(nums):
        result ^= i ^ num
    return result
```

**Time:** O(n) | **Space:** O(1)

**Why it works:** XOR all indices (0 to n) with all values. Everything cancels except the missing number.

**Alternative:** `n*(n+1)//2 - sum(nums)` — sum formula.

---

## 6. Sum of Two Integers (Medium)

**Problem:** Add two integers without using + or -.

```python
def get_sum(a: int, b: int) -> int:
    mask = 0xFFFFFFFF
    while b & mask:
        carry = (a & b) << 1
        a = a ^ b
        b = carry
    return a if b == 0 else a & mask
```

**Time:** O(32) = O(1) | **Space:** O(1)

**Key insight:** XOR gives sum without carry, AND gives carry bits (shifted left). Repeat until no carry.

---

## 7. Reverse Integer (Medium)

**Problem:** Reverse the digits of a signed 32-bit integer.

```python
def reverse(x: int) -> int:
    sign = 1 if x >= 0 else -1
    x = abs(x)
    result = 0
    while x:
        digit = x % 10
        # Check overflow before multiplying
        if result > (2**31 - 1) // 10:
            return 0
        result = result * 10 + digit
        x //= 10
    return sign * result
```

**Time:** O(log n) — number of digits | **Space:** O(1)

**Common mistake:** Not checking for overflow before `result * 10`.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the essential bitwise operations and their common use cases in interview problems?", "options": ["Only AND and OR are used", "Essential ops: AND (&) for masking, OR (|) for setting, XOR (^) for toggling/finding unique, NOT (~) for flipping, left shift (<<) for multiplying by 2, right shift (>>) for dividing by 2", "Bit operations are not useful", "Higher-level operations are always better"], "correct": 1, "explanation": "Bitwise operations and uses: (1) AND (x & y) - masking, check if bit is set (x & (1<<i)), clear bit (x & ~(1<<i)), (2) OR (x | y) - set bit (x | (1<<i)), combine flags, (3) XOR (x ^ y) - toggle bit (x ^ (1<<i)), find unique element (a^a=0, a^0=a), swap without temp (a^=b; b^=a; a^=b), (4) NOT (~x) - flip all bits, (5) shifts - left shift (x << k) multiplies by 2^k, right shift (x >> k) divides by 2^k. Common patterns: XOR for cancellation (single number), AND for checking bits (power of two), shifts for powers of 2. These enable O(1) set operations and efficient algorithms."}]'></div>

<div class="flashcard-deck" data-deck-id="bit-manipulation-bit-problems" data-cards='[{"front": "What is the counting bits DP recurrence?", "back": "dp[i] = dp[i >> 1] + (i & 1). Shifting right removes the last bit. The count of bits in i equals the count in i//2 plus the last bit. O(n) time to compute for all numbers 0..n."}, {"front": "How do you reverse bits of a 32-bit integer?", "back": "Iterate 32 times. For each step: shift result left by 1, OR with the least significant bit of n, shift n right by 1. This extracts bits from LSB of n and builds result from MSB to LSB."}, {"front": "What is the missing number XOR pattern?", "back": "XOR all indices (0 to n) with all values. Everything present cancels out (a ^ a = 0), leaving only the missing number. Alternative: n*(n+1)//2 - sum(nums) but XOR avoids overflow."}, {"front": "How do you add two integers without the + operator?", "back": "Use XOR for sum (without carry) and AND + left shift for carry. Repeat: a = a ^ b (sum without carry), b = (a_old & b) << 1 (carry). Stop when carry is 0. Mask for 32-bit integer overflow."}, {"front": "What is the reverse integer overflow check pattern?", "back": "Before multiplying result by 10, check if result > (2^31 - 1) // 10. If so, the next multiplication will overflow. Also check the last digit boundary. Use sign variable and work with absolute value."}]'></div>
