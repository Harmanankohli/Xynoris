---
title: Arrays & Hashing
tags:
  - coding
  - dsa
  - arrays
  - hashing
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Arrays & Hashing

## TL;DR

Hash maps trade O(n) space for O(1) lookup, turning O(n²) brute-force problems into O(n) single-pass solutions. This is the most fundamental pattern — nearly every other pattern builds on it.

## Decision Flowchart

```mermaid
flowchart TD
    Q["Problem Involves Data Lookup?"] --> Found{"Need to Find<br>or Count?"}
    Found -->|Find| Pair{"Find Pair<br>or Group?"}
    Found -->|Count| Freq{"Count<br>Occurrences?"}
    Pair -->|Yes| Map["Use Hash Map<br>(Key → Value)"]
    Pair -->|No| Set["Use Hash Set<br>(Existence Check)"]
    Freq -->|Yes| Counter["Use Counter"]
    Freq -->|No| Map
    Map --> Done["O(n) Time, O(n) Space"]
    Set --> Done
    Counter --> Done

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| "Find duplicates" | Hash set |
| "Group by property" | Hash map with derived key |
| "Count occurrences" | Counter / hash map |
| "Check if exists" | Hash set |
| "Two elements that sum to..." | Hash map (complement lookup) |

## Core Technique

**Brute force:** For each element, scan all others → O(n²)

**With hash map:** Store each element as you go, look up complement in O(1) → O(n)

```python
# Hash map lookup pattern
def find_pairs(nums: list[int], target: int) -> list[tuple[int, int]]:
    seen = set()
    pairs = []
    for num in nums:
        complement = target - num
        if complement in seen:
            pairs.append((complement, num))
        seen.add(num)
    return pairs
```

## Templates

### Hash Map (defaultdict / Counter)

```python
from collections import defaultdict, Counter

# Grouping
groups = defaultdict(list)
for item in items:
    key = derive_key(item)
    groups[key].append(item)

# Counting
count = Counter(items)
most_common = count.most_common(k)
```

### Hash Set

```python
seen = set()
for item in items:
    if item in seen:
        return True  # duplicate found
    seen.add(item)
```

## Decision Guide

| Scenario | Best Choice | Why |
|---|---|---|
| Need O(1) lookup | Hash map / set | Constant-time average |
| Need ordering | Sort + binary search | Hash doesn't preserve order |
| Need grouping | Hash map with list values | Key → group mapping |
| Need counting | Counter | Built-in frequency analysis |
| Memory constrained | Sort in-place | O(1) space vs O(n) |

## Complexity Characteristics

- **Time:** O(n) typical — single pass with O(1) hash operations
- **Space:** O(n) — storing n elements in hash structure

## Common Mistakes

- **Mutable keys:** Lists can't be dict keys; use tuples instead
- **Hash collisions:** Rare in interviews, but know that worst-case hash lookup is O(n)
- **Off-by-one in counting:** `Counter` handles this correctly; manual counting often has bugs
- **Modifying dict during iteration:** Collect keys first, then modify

## ML Connections

- **Token frequency counting** in NLP pipelines (Counter is your best friend)
- **Feature hashing** for high-dimensional sparse features
- **Caching** repeated computations in inference (memoization with dict)
- **Deduplication** of training examples (hash set)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are arrays and hash maps considered fundamental patterns that must be mastered first?", "options": ["They are the easiest patterns", "They appear in 40%+ of interview problems either as the primary pattern or as building blocks for other patterns, and mastering O(1) lookup is critical for optimizing solutions", "They are only for junior roles", "Other patterns do not use arrays"], "correct": 1, "explanation": "Arrays and hash maps are foundational because: (1) they appear in 40%+ of interview problems directly (two sum, group anagrams, subarray sums), (2) they are building blocks for other patterns - sliding window uses arrays, graph adjacency lists use hash maps, (3) hash maps provide O(1) lookup, which is THE key optimization technique - most brute force O(n²) solutions can be optimized to O(n) using a hash map, and (4) they test fundamental programming skills - array indexing, hash collisions, edge cases. If you cannot solve hash map problems fluently, you will struggle with all advanced patterns."}]'></div>

<div class="flashcard-deck" data-deck-id="arrays-and-hashing" data-cards='[
  {"front": "What signal words indicate an array or hashing problem?", "back": "Find duplicates, group by property, count occurrences, check if exists, or two elements that sum to a target. These all point to hash set, hash map, or frequency counter patterns."},
  {"front": "When should you use a hash set vs hash map?", "back": "Use a hash set when you only need existence checks or deduplication. Use a hash map when you need associated data: counts, indices, or grouped elements."},
  {"front": "What is the space-time tradeoff in hashing?", "back": "Hash maps trade O(n) space for O(1) lookup, converting O(n2) brute-force nested loops into O(n) single-pass solutions. This is the most common optimization in DSA."},
  {"front": "Why can lists not be used as dictionary keys?", "back": "Lists are mutable and not hashable. Use tuples instead when you need a sequence as a key, such as a character count array converted to tuple for anagram grouping."},
  {"front": "What is the decision guide for choosing a hash-based structure?", "back": "Need O(1) lookup: hash map or set. Need ordering: sort first. Need grouping: hash map with list values. Need counting: Counter. Memory constrained: sort in-place."}
]'></div>
