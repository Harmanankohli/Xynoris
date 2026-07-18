---
title: Opposite Direction Two Pointers
tags:
  - coding
  - dsa
  - two-pointers
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Opposite Direction Two Pointers

???+ eli5 "🧸 Explain Like I'm 5"
    Opposite-direction two pointers put one finger at the start of an array and one at the end, then move them toward each other. "Is this a palindrome?" — compare the outermost characters; if they match, move both pointers inward. If the pointers ever meet or cross, you've checked everything. This avoids nested loops by using the sorted (or bounded) structure of the data to guarantee one linear pass is enough.

## Algorithm Flowchart: 3Sum

```mermaid
flowchart TD
    Input["nums[]"] --> Sort["Sort Array"]
    Sort --> Loop{"For i in 0..n-3"}
    Loop --> Dup{"i > 0 AND\nnums[i] == nums[i-1]?"}
    Dup -->|Yes| Loop
    Dup -->|No| Pointers["left = i+1\nright = n-1"]
    Pointers --> TwoLoop{"left < right?"}
    TwoLoop -->|Yes| Sum["total = nums[i]+nums[left]+nums[right]"]
    Sum --> Cmp{"total vs 0"}
    Cmp -->|"< 0"| LInc["left += 1"]
    Cmp -->|"> 0"| RDec["right -= 1"]
    Cmp -->|"= 0"| Found["Add to Result\nSkip Duplicates\nleft += 1, right -= 1"]
    LInc --> TwoLoop
    RDec --> TwoLoop
    Found --> TwoLoop
    TwoLoop -->|No| Loop
    Loop -->|Done| Return["Return Result"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Valid Palindrome (Easy)

**Problem:** Determine if a string is a palindrome considering only alphanumeric characters and ignoring case.

**Approach:** Two pointers from both ends, skip non-alphanumeric characters.

```python
def is_palindrome(s: str) -> bool:
    left, right = 0, len(s) - 1
    while left < right:
        while left < right and not s[left].isalnum():
            left += 1
        while left < right and not s[right].isalnum():
            right -= 1
        if s[left].lower() != s[right].lower():
            return False
        left += 1
        right -= 1
    return True
```

**Time:** O(n) | **Space:** O(1)

**Common mistake:** Not handling empty string or single character — both are palindromes by definition.

---

## 2. Two Sum II — Input Array Is Sorted (Medium)

**Problem:** Given a sorted array, find two numbers that sum to target. Return 1-indexed positions.

**Approach:** Two pointers — if sum is too small, move left right; if too large, move right left.

```python
def two_sum_sorted(numbers: list[int], target: int) -> list[int]:
    left, right = 0, len(numbers) - 1
    while left < right:
        total = numbers[left] + numbers[right]
        if total == target:
            return [left + 1, right + 1]
        elif total < target:
            left += 1
        else:
            right -= 1
    return []
```

**Time:** O(n) | **Space:** O(1)

**Why two pointers over hash map:** Input is sorted, so we get O(1) space instead of O(n).

---

## 3. 3Sum (Medium)

**Problem:** Find all unique triplets that sum to zero.

**Approach:** Sort the array. Fix one element, use two pointers on the remainder. Skip duplicates at every level.

```python
def three_sum(nums: list[int]) -> list[list[int]]:
    nums.sort()
    result = []
    for i in range(len(nums) - 2):
        # Skip duplicates for the fixed element
        if i > 0 and nums[i] == nums[i - 1]:
            continue
        left, right = i + 1, len(nums) - 1
        while left < right:
            total = nums[i] + nums[left] + nums[right]
            if total < 0:
                left += 1
            elif total > 0:
                right -= 1
            else:
                result.append([nums[i], nums[left], nums[right]])
                # Skip duplicates for both pointers
                while left < right and nums[left] == nums[left + 1]:
                    left += 1
                while left < right and nums[right] == nums[right - 1]:
                    right -= 1
                left += 1
                right -= 1
    return result
```

**Time:** O(n²) | **Space:** O(1) extra (excluding output)

**Key technique:** Duplicate skipping at three levels — outer loop, left pointer, right pointer.

**Common mistake:** Not skipping duplicates → duplicate triplets in output.

**Variations:**
- **3Sum Closest:** Find triplet with sum closest to target
- **4Sum:** Fix two elements + two pointers → O(n³)

---

## 4. Container With Most Water (Medium)

**Problem:** Given n vertical lines, find two that form a container holding the most water.

**Approach:** Two pointers from both ends. Always move the shorter line inward — moving the taller line can never increase area (width decreases, height bounded by shorter line).

```python
def max_area(height: list[int]) -> int:
    left, right = 0, len(height) - 1
    max_water = 0
    while left < right:
        water = min(height[left], height[right]) * (right - left)
        max_water = max(max_water, water)
        if height[left] < height[right]:
            left += 1
        else:
            right -= 1
    return max_water
```

**Time:** O(n) | **Space:** O(1)

**Proof of correctness:** At each step, we've already found the best container using the shorter line (because we started with maximum width). Moving it inward is the only chance to find a taller line that compensates for the reduced width.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key decision-making rule for opposite-direction two pointers?", "options": ["Always move both pointers", "Based on the current state (sum, area, comparison), decide which pointer to move to improve or maintain the solution - moving the pointer that limits progress", "Move pointers randomly", "Never move both pointers"], "correct": 1, "explanation": "Opposite-direction pointers require strategic movement: (1) evaluate the current state - in two sum, is sum too large or too small? in container with most water, which line is shorter?, (2) move the pointer that limits progress - if sum is too large, the right pointer (larger value) must move left; if the left line is shorter, it limits area so move it right to possibly find a taller line, and (3) do NOT move both pointers simultaneously unless the problem requires it. The pattern is: calculate → evaluate → move one pointer based on logic → repeat. Blindly moving both pointers breaks the invariant."}]'></div>

<div class="flashcard-deck" data-deck-id="opposite-direction" data-cards='[
  {"front": "What determines which pointer to move in converging two pointers?", "back": "Evaluate the current state: if sum is too large, move the right pointer left; if too small, move the left right. For container problems, move the shorter line inward since it limits the area."},
  {"front": "How do you skip duplicates in k-sum problems?", "back": "Skip at three levels: the outer fixed element, and both pointers after finding a valid triplet. Compare with the previous element and advance while equal."},
  {"front": "What is the key insight for Container With Most Water?", "back": "The shorter line determines the water level. Moving the taller line inward can never increase area because width decreases and height is bounded by the shorter line."},
  {"front": "Why does palindrome checking use two-pointers?", "back": "A palindrome reads the same forward and backward. Comparing characters from both ends moving inward checks symmetry in one pass with O(1) space."},
  {"front": "When should you skip non-alphanumeric characters in a palindrome check?", "back": "When the problem says only alphanumeric characters matter. Use while loops at each step to advance pointers past invalid characters before comparing."}
]'></div>
