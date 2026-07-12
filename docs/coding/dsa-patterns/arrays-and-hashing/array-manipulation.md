---
title: Array Manipulation
tags:
  - coding
  - dsa
  - arrays
  - prefix-sum
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Array Manipulation

???+ eli5 "🧸 Explain Like I'm 5"
    Array manipulation problems are like rearranging items on a shelf according to a rule — "put every duplicate next to each other" or "reverse the order without using extra boxes." The trick is almost always doing it in one or two passes through the array without extra memory. Each pattern (prefix sums, two passes, in-place swaps) is a different reusable trick you recognize and apply.

## 6. Product of Array Except Self (Medium)

**Problem:** Given an integer array, return an array where each element is the product of all other elements. You cannot use division.

**Approach:** Compute prefix products (left pass) and suffix products (right pass).

```python
def product_except_self(nums: list[int]) -> list[int]:
    n = len(nums)
    result = [1] * n

    # Left pass: result[i] = product of nums[0..i-1]
    for i in range(1, n):
        result[i] = result[i - 1] * nums[i - 1]

    # Right pass: multiply by product of nums[i+1..n-1]
    right = 1
    for i in range(n - 1, -1, -1):
        result[i] *= right
        right *= nums[i]

    return result
```

**Time:** O(n) | **Space:** O(1) extra (output array doesn't count)

**Key insight:** At each position, the answer is `product_of_everything_left * product_of_everything_right`. Two passes compute these independently.

**Common mistake:** Trying to use division — fails when the array contains zeros (division by zero) and requires special-case handling.

**ML connection:** Gradient computation often involves prefix/suffix product patterns. In batch normalization, computing per-feature statistics requires similar multi-pass techniques.

---

## 7. Encode and Decode Strings (Medium)

**Problem:** Design an algorithm to encode a list of strings into a single string and decode it back.

**Approach:** Length-prefixed encoding — store each string as `"length#string"`. The delimiter `#` after the length number prevents ambiguity.

```python
def encode(strs: list[str]) -> str:
    return ''.join(f'{len(s)}#{s}' for s in strs)

def decode(s: str) -> list[str]:
    result = []
    i = 0
    while i < len(s):
        # Find the '#' delimiter
        j = s.index('#', i)
        length = int(s[i:j])
        result.append(s[j + 1:j + 1 + length])
        i = j + 1 + length
    return result
```

**Time:** O(n) total where n = total characters across all strings

**Why this encoding works:** The length prefix tells us exactly how many characters to read after `#`, so there's no ambiguity even if strings contain `#` or digits.

**Common mistake:** Using a delimiter like `|` or `,` — breaks if the strings contain that character.

**ML connection:** Serialization for distributed feature stores, tokenizer vocabulary encoding, storing embeddings metadata.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key insight that distinguishes efficient array manipulation from brute force?", "options": ["Using more loops", "Recognizing when you can solve in a single pass with constant space, often by leveraging array properties (sorted order, index relationship, prefix sums) instead of nested loops", "Always using extra space", "Array manipulation does not need optimization"], "correct": 1, "explanation": "Efficient array manipulation relies on: (1) single-pass thinking - can I solve this with one pass instead of nested loops, often using hash maps or two pointers, (2) leveraging properties - if the array is sorted, binary search is O(log n) vs O(n); if you need subarray sums, prefix sums avoid O(n²) recalculation, (3) constant space when possible - many problems that seem to need O(n) space can be solved in O(1) with clever indexing or in-place modification, and (4) index mathematics - problems like product except self use index relationships to avoid division. Brute force uses nested loops; optimized solutions recognize structure."}]'></div>
