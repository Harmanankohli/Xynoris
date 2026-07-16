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

<div class="quiz" data-questions='[{"question": "How does DP apply to string problems like palindrome partitioning and word break?", "options": ["Strings cannot use DP", "String DP uses dp[i] to represent whether substring [0...i] satisfies the condition, checking all possible splits or extensions", "String problems always use recursion only", "DP does not work on strings"], "correct": 1, "explanation": "String DP pattern: (1) dp[i] represents whether substring s[0...i] satisfies the condition (is breakable, is palindromic), (2) word break - dp[i] = true if any j < i where dp[j] is true AND s[j+1...i] is in dictionary, checking all possible last-word splits, (3) palindrome partitioning - dp[i][j] stores if s[i...j] is palindrome, checking if s[i]==s[j] AND dp[i+1][j-1], (4) this is 1D or 2D DP depending on the problem. The pattern: try all possible splits or extensions of the string, using DP to avoid recomputing."}]'></div>

<div class="flashcard-deck" data-deck-id="dynamic-programming-1d-string-dp" data-cards='[{"front": "What is the expand-around-center pattern for palindrome problems?", "back": "For each position (and each gap between positions), expand outward while characters match. O(n^2) time but O(1) space. Handles both odd and even length palindromes."}, {"front": "What is the string DP pattern for decode ways and word break?", "back": "dp[i] depends on substring ending at i. For decode ways: dp[i] = dp[i-1] + dp[i-2] (checking 1-digit and 2-digit validity). For word break: dp[i] = any dp[j] where s[j:i] is in dictionary."}, {"front": "What are the key edge cases in string DP problems?", "back": "Leading zeros ('0' alone invalid), consecutive invalid characters ('00'), empty string handling, and off-by-one in substring indices. Always verify base cases with small examples."}, {"front": "How does the word break pattern relate to tokenization?", "back": "Word break finds if a string can be segmented into dictionary words. Tokenization in NLP follows the same pattern but adds a scoring function (BPE, unigram LM) to find the optimal segmentation."}, {"front": "When is expand-around-center preferred over DP for palindrome problems?", "back": "When space matters — expand-around-center uses O(1) space while DP uses O(n^2). Both have O(n^2) time. For counting or finding all palindromes, expand-around-center is simpler."}]'></div>
