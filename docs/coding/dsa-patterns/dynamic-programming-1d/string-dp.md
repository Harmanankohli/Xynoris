---
title: String DP
tags:
  - coding
  - dsa
  - dynamic-programming
  - strings
  - "difficulty: medium"
last_reviewed: 2026-07
---

# String DP

???+ eli5 "🧸 Explain Like I'm 5"
    String DP problems answer questions like "what is the longest palindrome hiding inside this word?" by checking every possible substring. The trick is: instead of re-checking from scratch each time, you build a table of "is the substring from position i to j a palindrome?" and fill it in from short substrings to long ones. By the time you reach the full string, all the smaller answers are already in the table.

## Algorithm Flow

```mermaid
flowchart TD
    S["String s"] --> Loop["For Each Center"]
    Loop --> Expand["Expand While Palindrome"]
    Expand --> Check{"Longer than Max?"}
    Check -->|Yes| Update["Update Max"]
    Check -->|No| Loop
    Update --> Loop
    Loop --> Result["Return Longest"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 5. Longest Palindromic Substring (Medium)

**Problem:** Find the longest palindromic substring.

**Approach:** Expand around center — for each index (and each pair of adjacent indices), expand outward while characters match.

```python
def longest_palindrome(s: str) -> str:
    def expand(left: int, right: int) -> str:
        while left >= 0 and right < len(s) and s[left] == s[right]:
            left -= 1
            right += 1
        return s[left + 1:right]

    result = ''
    for i in range(len(s)):
        odd = expand(i, i)
        even = expand(i, i + 1)
        result = max(result, odd, even, key=len)
    return result
```

**Time:** O(n²) | **Space:** O(1)

**Alternative:** DP approach with `dp[i][j] = is s[i..j] palindrome?` — same time complexity, O(n²) space.

---

## 6. Palindromic Substrings (Medium)

**Problem:** Count all palindromic substrings.

```python
def count_substrings(s: str) -> int:
    count = 0
    def expand(left: int, right: int) -> None:
        nonlocal count
        while left >= 0 and right < len(s) and s[left] == s[right]:
            count += 1
            left -= 1
            right += 1

    for i in range(len(s)):
        expand(i, i)      # odd length
        expand(i, i + 1)   # even length
    return count
```

**Time:** O(n²) | **Space:** O(1)

---

## 7. Decode Ways (Medium)

**Problem:** Count the number of ways to decode a string of digits into letters (1→A, 2→B, ..., 26→Z).

**Recurrence:** `dp[i] = dp[i-1]` (if valid single digit) + `dp[i-2]` (if valid two-digit)

```python
def num_decodings(s: str) -> int:
    if s[0] == '0':
        return 0

    prev2, prev1 = 1, 1
    for i in range(1, len(s)):
        curr = 0
        if s[i] != '0':
            curr += prev1
        if s[i-1] == '1' or (s[i-1] == '2' and s[i] <= '6'):
            curr += prev2
        prev2, prev1 = prev1, curr

    return prev1
```

**Time:** O(n) | **Space:** O(1)

**Edge cases:** '0' (invalid single digit), leading zeros, '00' (invalid)

---

## 8. Word Break (Medium)

**Problem:** Determine if a string can be segmented into words from a dictionary.

**Recurrence:** `dp[i] = True` if any `dp[j]` is True and `s[j:i]` is in the dictionary.

```python
def word_break(s: str, word_dict: list[str]) -> bool:
    word_set = set(word_dict)
    n = len(s)
    dp = [False] * (n + 1)
    dp[0] = True

    for i in range(1, n + 1):
        for j in range(i):
            if dp[j] and s[j:i] in word_set:
                dp[i] = True
                break

    return dp[n]
```

**Time:** O(n² · L) where L = max word length | **Space:** O(n)

**ML connection:** Tokenization as a word break problem — greedy BPE vs optimal segmentation.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does DP apply to string problems like palindrome partitioning and word break?", "options": ["Strings cannot use DP", "String DP uses dp[i] to represent whether substring [0...i] satisfies the condition, checking all possible splits or extensions", "String problems always use recursion only", "DP does not work on strings"],     "correct": 1, "explanation": "String DP pattern: (1) dp[i] represents whether substring s[0...i] satisfies the condition (is breakable, is palindromic), (2) word break - dp[i] = true if any j < i where dp[j] is true AND s[j+1...i] is in dictionary, checking all possible last-word splits, (3) palindrome partitioning - dp[i][j] stores if s[i...j] is palindrome, checking if s[i]==s[j] AND dp[i+1][j-1], (4) this is 1D or 2D DP depending on the problem. The pattern: try all possible splits or extensions of the string, using DP to avoid recomputing."}]'></div>

<div class="flashcard-deck" data-deck-id="string-dp" data-cards='[
  {"front": "What is the string DP partition pattern?", "back": "dp[i] represents whether the prefix s[0..i] satisfies a condition. For each i, check all splits j < i: if dp[j] is true and s[j+1..i] is valid, then dp[i] = true."},
  {"front": "How can you solve longest palindromic substring in O(1) space?", "back": "Expand around center — for each index (odd) and each pair (even), expand outward while characters match. O(n^2) time but O(1) space, unlike DP's O(n^2) space."},
  {"front": "What recurrence does Decode Ways use?", "back": "dp[i] = dp[i-1] (valid single digit) + dp[i-2] (valid two-digit 10-26). Edge case: 0 can only be part of a two-digit code (10 or 20)."},
  {"front": "What makes a string problem a 2D DP rather than 1D?", "back": "When the answer depends on substring ranges s[i..j] (palindrome partitioning, longest palindromic substring) rather than just prefixes s[0..i], requiring dp[i][j] with interval filling order."},
  {"front": "What ML concept maps to the word break pattern?", "back": "Tokenization — segmenting text into valid tokens from a vocabulary. Greedy BPE vs optimal segmentation mirrors the word break decision pattern."}
]'></div>
