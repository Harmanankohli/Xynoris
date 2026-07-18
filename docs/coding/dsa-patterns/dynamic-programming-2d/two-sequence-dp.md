---
title: Two-Sequence DP
tags:
  - coding
  - dsa
  - dynamic-programming
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Two-Sequence DP

???+ eli5 "🧸 Explain Like I'm 5"
    Two-sequence DP compares two strings by filling a 2D grid where rows represent one string and columns represent the other. Each cell answers "what's the best answer considering the first i characters of string A and the first j characters of string B?" To find the longest common subsequence of "ABCDE" and "ACE," you fill the grid left-to-right, top-to-bottom, and read the final answer from the bottom-right corner.

## Algorithm Flow

```mermaid
flowchart TD
    S1["String A"], S2["String B"] --> Table["Build 2D Table"]
    Table --> Loop["i from 1..m, j from 1..n"]
    Loop --> Match{"A[i-1]==B[j-1]?"}
    Match -->|Yes| Diag["dp[i][j]=dp[i-1][j-1]+1"]
    Match -->|No| Max["dp[i][j]=max(dp[i-1][j], dp[i][j-1])"]
    Diag --> Loop
    Max --> Loop
    Loop --> Result["Return dp[m][n]"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 3. Longest Common Subsequence (Medium)

**Problem:** Find the length of the longest common subsequence of two strings.

**Recurrence:** If `s1[i-1] == s2[j-1]`: `dp[i][j] = dp[i-1][j-1] + 1`. Else: `max(dp[i-1][j], dp[i][j-1])`.

```python
def longest_common_subsequence(text1: str, text2: str) -> int:
    m, n = len(text1), len(text2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if text1[i-1] == text2[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]
```

**Time:** O(m·n) | **Space:** O(m·n), reducible to O(min(m,n))

**ML connection:** Sequence alignment in bioinformatics, diff algorithms, string similarity metrics.

---

## 4. Edit Distance (Medium)

**Problem:** Find the minimum number of operations (insert, delete, replace) to convert word1 to word2.

```python
def min_distance(word1: str, word2: str) -> int:
    m, n = len(word1), len(word2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if word1[i-1] == word2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j],    # delete
                                    dp[i][j-1],    # insert
                                    dp[i-1][j-1])  # replace
    return dp[m][n]
```

**Time:** O(m·n) | **Space:** O(m·n)

**ML connection:** Levenshtein distance for spelling correction, fuzzy string matching, DNA sequence alignment.

---

## 5. Distinct Subsequences (Hard)

**Problem:** Count the number of subsequences of `s` that equal `t`.

**Recurrence:** If `s[i-1] == t[j-1]`: `dp[i][j] = dp[i-1][j-1] + dp[i-1][j]`. Else: `dp[i][j] = dp[i-1][j]`.

```python
def num_distinct(s: str, t: str) -> int:
    m, n = len(s), len(t)
    dp = [0] * (n + 1)
    dp[0] = 1
    for i in range(1, m + 1):
        for j in range(n, 0, -1):
            if s[i-1] == t[j-1]:
                dp[j] += dp[j-1]
    return dp[n]
```

**Time:** O(m·n) | **Space:** O(n)

---

## 6. Interleaving String (Medium)

**Problem:** Check if s3 is an interleaving of s1 and s2 (characters maintain relative order).

```python
def is_interleave(s1: str, s2: str, s3: str) -> bool:
    if len(s1) + len(s2) != len(s3):
        return False
    m, n = len(s1), len(s2)
    dp = [False] * (n + 1)
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 and j == 0:
                dp[j] = True
            elif i == 0:
                dp[j] = dp[j-1] and s2[j-1] == s3[j-1]
            elif j == 0:
                dp[j] = dp[j] and s1[i-1] == s3[i-1]
            else:
                dp[j] = (dp[j] and s1[i-1] == s3[i+j-1]) or (dp[j-1] and s2[j-1] == s3[i+j-1])
    return dp[n]
```

**Time:** O(m·n) | **Space:** O(n)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the standard recurrence for comparing two sequences in DP (LCS, edit distance)?", "options": ["They always match character by character", "If characters match: dp[i][j] = dp[i-1][j-1] + 1 (or cost); if they do not match: try all options (skip from s1, skip from s2, replace) and take min/max", "Two sequence DP is unsolvable", "Use 1D DP"],     "correct": 1, "explanation": "Two-sequence DP pattern: (1) dp[i][j] represents the best solution considering s1[0...i] and s2[0...j], (2) if s1[i] == s2[j], characters match - extend solution from dp[i-1][j-1] (LCS: +1, edit distance: no cost), (3) if s1[i] != s2[j], try all operations: skip s1[i] → dp[i-1][j], skip s2[j] → dp[i][j-1], replace → dp[i-1][j-1] + cost, take min for edit distance or max for LCS, (4) base cases: dp[0][j] and dp[i][0] for empty strings. This pattern solves 10+ problems: LCS, edit distance, distinct subsequences, interleaving strings, regex matching."}]'></div>

<div class="flashcard-deck" data-deck-id="two-sequence-dp" data-cards='[
  {"front": "What is the standard recurrence for two-sequence DP?", "back": "If chars match: dp[i][j] = dp[i-1][j-1] + 1 (or 0 cost). If not: take min (edit distance) or max (LCS) of skip i, skip j, or replace."},
  {"front": "How do you adapt two-sequence DP for counting distinct subsequences?", "back": "If s[i-1] == t[j-1]: dp[i][j] = dp[i-1][j-1] + dp[i-1][j] (match + skip). Else: dp[i][j] = dp[i-1][j] (skip only). Use 1D rolling array with reverse iteration."},
  {"front": "What two operations does interleaving string check test?", "back": "Whether s3 can be formed by interleaving s1 and s2. dp[i][j] = (dp[i-1][j] AND s1[i-1]==s3[i+j-1]) OR (dp[i][j-1] AND s2[j-1]==s3[i+j-1])."},
  {"front": "What distinguishes two-sequence DP from standard 2D grid DP?", "back": "Two-sequence DP uses dp[i][j] to compare prefixes of two sequences (strings, arrays). The fill direction is determined by index comparison, not spatial position."},
  {"front": "What base cases are needed in two-sequence DP?", "back": "dp[0][j] = j (edit distance) or 0 (LCS) representing one empty sequence; dp[i][0] = i (edit distance) or 0 (LCS)."}
]'></div>
