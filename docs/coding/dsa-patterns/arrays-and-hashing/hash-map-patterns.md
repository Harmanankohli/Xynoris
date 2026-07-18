---
title: Hash Map Patterns
tags:
  - coding
  - dsa
  - arrays
  - hashing
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Hash Map Patterns

???+ eli5 "🧸 Explain Like I'm 5"
    A hash map is like a coat check at a theater — you hand in an item and get a numbered ticket; when you want it back, you hand in the ticket and instantly get your item. In coding, you use a hash map to remember things you've seen before so you can answer "have I seen this before?" or "what was paired with this?" in O(1) time instead of searching the whole list. Most "check if X exists" or "count occurrences of X" problems need a hash map.

## Algorithm Flowchart: Complement Lookup

```mermaid
flowchart TD
    Input["nums[], target"] --> Init["seen = {}"]
    Init --> Loop{"More Elements?"}
    Loop -->|Yes| Num["Get Next num"]
    Num --> Comp["complement = target - num"]
    Comp --> Found{"complement\nin seen?"}
    Found -->|Yes| Return["Return [seen[comp], i]"]
    Found -->|No| Store["Store num in seen"]
    Store --> Loop
    Loop -->|No| None["Return []"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Contains Duplicate (Easy)

**Problem:** Given an integer array, return `True` if any value appears at least twice.

**Approach:** Hash set — add each element, check if already exists.

```python
def contains_duplicate(nums: list[int]) -> bool:
    seen = set()
    for num in nums:
        if num in seen:
            return True
        seen.add(num)
    return False
```

**Time:** O(n) | **Space:** O(n)

**Common mistake:** One-liner `len(set(nums)) != len(nums)` works but creates the full set even if duplicate is at index 1.

**Variations:**
- **Contains Duplicate II:** Return true if duplicates exist within distance k → sliding window hash set
- **Contains Duplicate III:** Duplicates within value difference t → bucket sort or sorted set

---

## 2. Valid Anagram (Easy)

**Problem:** Given two strings, determine if one is an anagram of the other.

**Approach:** Character frequency counting with Counter.

```python
from collections import Counter

def is_anagram(s: str, t: str) -> bool:
    return Counter(s) == Counter(t)
```

**Time:** O(n) | **Space:** O(1) — at most 26 characters

**Why O(1) space:** The alphabet is fixed (lowercase English), so the counter never grows beyond 26 entries.

**Common mistake:** Not checking `len(s) == len(t)` first — though `Counter` handles this implicitly.

**Variations:**
- **Group Anagrams** (next problem) — uses sorted string as key
- Unicode anagrams — space is O(k) where k is the character set size

---

## 3. Two Sum (Easy)

**Problem:** Given an array of integers and a target, return indices of two numbers that add up to target.

**Approach:** Hash map storing `complement → index`. For each element, check if its complement is already in the map.

```python
def two_sum(nums: list[int], target: int) -> list[int]:
    seen = {}  # value -> index
    for i, num in enumerate(nums):
        complement = target - num
        if complement in seen:
            return [seen[complement], i]
        seen[num] = i
    return []
```

**Time:** O(n) | **Space:** O(n)

**Why this matters:** The most classic DSA problem. Tests hash map intuition and single-pass design.

**Common mistake:** Using the same element twice. The complement must be from a different index.

**Variations:**
- **Two Sum II (sorted array):** Use two pointers instead → O(1) space
- **Three Sum / Four Sum:** Sort + two pointers on the inner loop

---

## 4. Group Anagrams (Medium)

**Problem:** Given an array of strings, group anagrams together.

**Approach:** Use sorted string (or character count tuple) as hash key. All anagrams share the same sorted form.

```python
from collections import defaultdict

def group_anagrams(strs: list[str]) -> list[list[str]]:
    groups = defaultdict(list)
    for s in strs:
        key = tuple(sorted(s))  # or: ''.join(sorted(s))
        groups[key].append(s)
    return list(groups.values())
```

**Time:** O(n · k · log k) where k = max string length (sorting each string)

**Space:** O(n · k)

**Optimization:** Use character count tuple as key → O(n · k) time:

```python
def group_anagrams_optimal(strs: list[str]) -> list[list[str]]:
    groups = defaultdict(list)
    for s in strs:
        count = [0] * 26
        for c in s:
            count[ord(c) - ord('a')] += 1
        groups[tuple(count)].append(s)
    return list(groups.values())
```

**Common mistake:** Using a list as dict key — lists are not hashable. Convert to tuple.

---

## 5. Top K Frequent Elements (Medium)

**Problem:** Given an integer array, return the k most frequent elements.

**Approach 1:** Counter + heap → O(n log k)

```python
import heapq
from collections import Counter

def top_k_frequent(nums: list[int], k: int) -> list[int]:
    count = Counter(nums)
    return heapq.nlargest(k, count.keys(), key=count.get)
```

**Approach 2:** Bucket sort → O(n)

```python
from collections import Counter

def top_k_frequent_bucket(nums: list[int], k: int) -> list[int]:
    count = Counter(nums)
    # Bucket: index = frequency, value = list of elements with that frequency
    buckets = [[] for _ in range(len(nums) + 1)]
    for num, freq in count.items():
        buckets[freq].append(num)

    result = []
    for freq in range(len(buckets) - 1, 0, -1):
        for num in buckets[freq]:
            result.append(num)
            if len(result) == k:
                return result
    return result
```

**Time:** O(n) | **Space:** O(n)

**Trade-offs:**
- Heap: better when k << n, streaming data
- Bucket sort: better when you need guaranteed O(n), know the max frequency

**ML connection:** Top-k frequent words in NLP vocabulary building, feature selection by frequency threshold.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most common hash map optimization pattern in interviews?", "options": ["Using hash maps for everything", "Trading O(n) space for O(1) lookup to eliminate nested loops - storing complements, frequencies, or indices in a map to reduce O(n²) brute force to O(n)", "Hash maps do not optimize solutions", "Using arrays instead of hash maps"], "correct": 1, "explanation": "The core hash map optimization is trading space for time: (1) brute force two sum is O(n²) with nested loops checking every pair, (2) optimized is O(n) by storing complements in a hash map - for each element x, check if target-x exists in O(1), (3) this pattern appears in 50+ problems - group anagrams stores signature→words, subarray sum stores prefix sum→index, longest consecutive sequence stores all elements for O(1) existence checks. The pattern is always: precompute something in a hash map to enable O(1) lookups, eliminating nested loops."}]'></div>

<div class="flashcard-deck" data-deck-id="hash-map-patterns" data-cards='[
  {"front": "What is the complement lookup pattern?", "back": "Store each element as you iterate and check if its complement (target - current) already exists. Used for pair-finding problems like Two Sum, reducing O(n2) to O(n)."},
  {"front": "When should you use a Counter vs a regular hash map?", "back": "Use Counter when you need frequency counts or most-common queries. Use a regular hash map when you need custom key-value associations like value-to-index mappings."},
  {"front": "What is the grouping pattern with hash maps?", "back": "Derive a canonical key from each element (sorted string, character count tuple) and group elements with the same key. Used for Group Anagrams and similar categorization problems."},
  {"front": "How do you choose between heap vs bucket sort for top-k problems?", "back": "Use heap when k is much smaller than n or for streaming data. Use bucket sort when you need guaranteed O(n) and know the maximum frequency bound."},
  {"front": "When is sorting better than a hash map?", "back": "When space is constrained (O(1) vs O(n)), or when order matters (binary search after sort), or when the problem requires ordering like closest/nearest rather than existence."}
]'></div>
