---
title: Pattern Cheat Sheet
tags:
  - coding
  - dsa
  - patterns
  - cheat-sheet
  - neetcode
last_reviewed: 2026-07
---

# Pattern Cheat Sheet

Master reference card for all 18 DSA patterns. Use this for quick review before interviews.

???+ eli5 "🧸 Explain Like I'm 5"
    This cheat sheet is like a field guide to animal tracks: you see a shape in the mud (a problem), look it up in the guide, and it tells you "that's a two-pointer problem" or "that's a sliding window." Most coding problems are variations of 18 core patterns. Once you recognize the pattern, you already know roughly what the code looks like — the cheat sheet is the quick key for pattern recognition.

## Pattern Selection Flowchart

```mermaid
flowchart TD
    Start[Given a problem] --> Q1{Input sorted?}
    Q1 -->|Yes| Q2{Find pair/group?}
    Q2 -->|Yes| TP[Two Pointers]
    Q2 -->|No| BS[Binary Search]
    Q1 -->|No| Q3{All combinations?}
    Q3 -->|Yes| BT[Backtracking]
    Q3 -->|No| Q4{Tree/Graph?}
    Q4 -->|Yes| Q5{Shortest path?}
    Q5 -->|Yes| BFS[BFS]
    Q5 -->|No| DFS[DFS]
    Q4 -->|No| Q6{Optimize subproblems?}
    Q6 -->|Yes| Q7{Two dimensions?}
    Q7 -->|Yes| DP2[2D DP]
    Q7 -->|No| DP1[1D DP]
    Q6 -->|No| Q8{Need O(1) lookup?}
    Q8 -->|Yes| HM[Hash Map]
    Q8 -->|No| Q9{Need min/max?}
    Q9 -->|Yes| HP[Heap]
    Q9 -->|No| Q10{Contiguous subarray?}
    Q10 -->|Yes| SW[Sliding Window]
    Q10 -->|No| Q11{Prefix matching?}
    Q11 -->|Yes| TR[Trie]
    Q11 -->|No| Q12{Connected components?}
    Q12 -->|Yes| UF[Union Find]
    Q12 -->|No| Q13{Ranges/intervals?}
    Q13 -->|Yes| INT[Intervals]
    Q13 -->|No| Q14{Locally optimal?}
    Q14 -->|Yes| GR[Greedy]
    Q14 -->|No| OT["Other: Math, Bits, Stack"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## All 18 Patterns at a Glance

| # | Pattern | When to Use | Template Complexity | Key Insight |
|---|---|---|---|---|
| 1 | **Arrays & Hashing** | Count, group, lookup | O(n) time, O(n) space | Trade space for time |
| 2 | **Two Pointers** | Sorted arrays, pairs | O(n) time, O(1) space | Converge from ends |
| 3 | **Sliding Window** | Contiguous subarray/string | O(n) time, O(k) space | Expand/shrink window |
| 4 | **Stack** | Matching, next greater | O(n) time, O(n) space | LIFO for monotonic |
| 5 | **Binary Search** | Sorted, search space | O(log n) time, O(1) space | Halve each step |
| 6 | **Linked List** | Node manipulation | O(n) time, O(1) space | Dummy head, fast/slow |
| 7 | **Trees** | Hierarchical data | O(n) time, O(h) space | DFS or BFS |
| 8 | **Heap** | Top-K, streaming | O(n log k) time | Min-heap of size k |
| 9 | **Backtracking** | All combinations | O(2^n) or O(n!) | Explore + undo |
| 10 | **Tries** | Prefix search | O(L) per operation | Character branching |
| 11 | **Graphs** | Relationships | O(V+E) time | BFS/DFS/Topo/UF |
| 12 | **Advanced Graphs** | Weighted paths | O((V+E) log V) | Dijkstra, MST |
| 13 | **1D DP** | Linear optimization | O(n) time | State + transition |
| 14 | **2D DP** | Two sequences/grid | O(m·n) time | Draw the table |
| 15 | **Greedy** | Local optimal | O(n) or O(n log n) | Prove correctness |
| 16 | **Intervals** | Ranges | O(n log n) time | Sort + sweep |
| 17 | **Math & Geometry** | Matrix, numbers | Varies | Transpose, boundaries |
| 18 | **Bit Manipulation** | O(1) space tricks | O(1) or O(n) | XOR, shifts |

## Quick Templates

### Hash Map
```python
seen = {}
for item in items:
    if item in seen: ...
    seen[item] = i
```

### Two Pointers
```python
left, right = 0, len(arr) - 1
while left < right:
    if condition: left += 1
    else: right -= 1
```

### Sliding Window (Variable)
```python
left = 0
for right in range(len(arr)):
    # expand
    while invalid():  # shrink
        left += 1
    # update result
```

### Binary Search
```python
left, right = 0, len(arr) - 1
while left <= right:
    mid = left + (right - left) // 2
    if arr[mid] == target: return mid
    elif arr[mid] < target: left = mid + 1
    else: right = mid - 1
```

### Backtracking
```python
def backtrack(path, remaining):
    if is_solution(path): result.append(path[:]); return
    for choice in remaining:
        path.append(choice)
        backtrack(path, next_remaining)
        path.pop()
```

### BFS
```python
queue = deque([start])
visited = {start}
while queue:
    node = queue.popleft()
    for neighbor in graph[node]:
        if neighbor not in visited:
            visited.add(neighbor)
            queue.append(neighbor)
```

### Dijkstra
```python
heap = [(0, source)]
dist = {source: 0}
while heap:
    d, u = heapq.heappop(heap)
    for v, w in graph[u]:
        if d + w < dist.get(v, inf):
            dist[v] = d + w
            heapq.heappush(heap, (d + w, v))
```

### Union Find
```python
parent = list(range(n))
def find(x):
    if parent[x] != x: parent[x] = find(parent[x])
    return parent[x]
def union(x, y):
    px, py = find(x), find(y)
    if px == py: return False
    parent[py] = px; return True
```

## NeetCode 150 Problem List

### Arrays & Hashing (9 problems)
- [ ] Contains Duplicate (Easy)
- [ ] Valid Anagram (Easy)
- [ ] Two Sum (Easy)
- [ ] Group Anagrams (Medium)
- [ ] Top K Frequent Elements (Medium)
- [ ] Product of Array Except Self (Medium)
- [ ] Encode and Decode Strings (Medium)
- [ ] Valid Sudoku (Medium)
- [ ] Longest Consecutive Sequence (Medium)

### Two Pointers (5 problems)
- [ ] Valid Palindrome (Easy)
- [ ] Two Sum II (Medium)
- [ ] 3Sum (Medium)
- [ ] Container With Most Water (Medium)
- [ ] Trapping Rain Water (Hard)

### Sliding Window (6 problems)
- [ ] Best Time to Buy/Sell Stock (Easy)
- [ ] Longest Substring Without Repeating (Medium)
- [ ] Longest Repeating Character Replacement (Medium)
- [ ] Permutation in String (Medium)
- [ ] Minimum Window Substring (Hard)
- [ ] Sliding Window Maximum (Hard)

### Stack (7 problems)
- [ ] Valid Parentheses (Easy)
- [ ] Min Stack (Medium)
- [ ] Evaluate RPN (Medium)
- [ ] Generate Parentheses (Medium)
- [ ] Daily Temperatures (Medium)
- [ ] Car Fleet (Medium)
- [ ] Largest Rectangle in Histogram (Hard)

### Binary Search (7 problems)
- [ ] Binary Search (Easy)
- [ ] Search a 2D Matrix (Medium)
- [ ] Koko Eating Bananas (Medium)
- [ ] Find Min in Rotated Sorted (Medium)
- [ ] Search in Rotated Sorted (Medium)
- [ ] Time Based Key-Value Store (Medium)
- [ ] Median of Two Sorted Arrays (Hard)

### Linked List (11 problems)
- [ ] Reverse Linked List (Easy)
- [ ] Merge Two Sorted Lists (Easy)
- [ ] Reorder List (Medium)
- [ ] Remove Nth From End (Medium)
- [ ] Linked List Cycle (Easy)
- [ ] Find Duplicate Number (Medium)
- [ ] Copy List with Random Pointer (Medium)
- [ ] Add Two Numbers (Medium)
- [ ] LRU Cache (Medium)
- [ ] Merge K Sorted Lists (Hard)
- [ ] Reverse Nodes in K-Group (Hard)

### Trees (15 problems)
- [ ] Invert Binary Tree (Easy)
- [ ] Maximum Depth (Easy)
- [ ] Diameter (Easy)
- [ ] Balanced Binary Tree (Easy)
- [ ] Same Tree (Easy)
- [ ] Subtree of Another Tree (Easy)
- [ ] Level Order Traversal (Medium)
- [ ] Right Side View (Medium)
- [ ] Count Good Nodes (Medium)
- [ ] LCA of BST (Medium)
- [ ] Validate BST (Medium)
- [ ] Kth Smallest in BST (Medium)
- [ ] Construct from Preorder/Inorder (Medium)
- [ ] Max Path Sum (Hard)
- [ ] Serialize/Deserialize (Hard)

### Heap / Priority Queue (7 problems)
- [ ] Kth Largest in Stream (Easy)
- [ ] Last Stone Weight (Easy)
- [ ] K Closest Points (Medium)
- [ ] Kth Largest in Array (Medium)
- [ ] Task Scheduler (Medium)
- [ ] Design Twitter (Medium)
- [ ] Find Median from Data Stream (Hard)

### Backtracking (9 problems)
- [ ] Subsets (Medium)
- [ ] Subsets II (Medium)
- [ ] Combination Sum (Medium)
- [ ] Combination Sum II (Medium)
- [ ] Permutations (Medium)
- [ ] Word Search (Medium)
- [ ] Palindrome Partitioning (Medium)
- [ ] Letter Combinations (Medium)
- [ ] N-Queens (Hard)

### Tries (3 problems)
- [ ] Implement Trie (Medium)
- [ ] Design Add/Search Words (Medium)
- [ ] Word Search II (Hard)

### Graphs (13 problems)
- [ ] Number of Islands (Medium)
- [ ] Max Area of Island (Medium)
- [ ] Rotting Oranges (Medium)
- [ ] Pacific Atlantic Water Flow (Medium)
- [ ] Surrounded Regions (Medium)
- [ ] Clone Graph (Medium)
- [ ] Walls and Gates (Medium)
- [ ] Word Ladder (Hard)
- [ ] Course Schedule (Medium)
- [ ] Course Schedule II (Medium)
- [ ] Graph Valid Tree (Medium)
- [ ] Connected Components (Medium)
- [ ] Redundant Connection (Medium)

### Advanced Graphs (6 problems)
- [ ] Network Delay Time (Medium)
- [ ] Cheapest Flights K Stops (Medium)
- [ ] Swim in Rising Water (Hard)
- [ ] Min Cost Connect Points (Medium)
- [ ] Reconstruct Itinerary (Hard)
- [ ] Alien Dictionary (Hard)

### 1-D Dynamic Programming (12 problems)
- [ ] Climbing Stairs (Easy)
- [ ] Min Cost Climbing Stairs (Easy)
- [ ] House Robber (Medium)
- [ ] House Robber II (Medium)
- [ ] Longest Palindromic Substring (Medium)
- [ ] Palindromic Substrings (Medium)
- [ ] Decode Ways (Medium)
- [ ] Word Break (Medium)
- [ ] Coin Change (Medium)
- [ ] Max Product Subarray (Medium)
- [ ] Longest Increasing Subsequence (Medium)
- [ ] Partition Equal Subset Sum (Medium)

### 2-D Dynamic Programming (11 problems)
- [ ] Unique Paths (Medium)
- [ ] Longest Increasing Path (Hard)
- [ ] LCS (Medium)
- [ ] Edit Distance (Medium)
- [ ] Distinct Subsequences (Hard)
- [ ] Interleaving String (Medium)
- [ ] Buy/Sell Stock Cooldown (Medium)
- [ ] Coin Change II (Medium)
- [ ] Target Sum (Medium)
- [ ] Burst Balloons (Hard)
- [ ] Regular Expression Matching (Hard)

### Greedy (8 problems)
- [ ] Maximum Subarray (Medium)
- [ ] Jump Game (Medium)
- [ ] Jump Game II (Medium)
- [ ] Gas Station (Medium)
- [ ] Hand of Straights (Medium)
- [ ] Merge Triplets (Medium)
- [ ] Partition Labels (Medium)
- [ ] Valid Parenthesis String (Medium)

### Intervals (6 problems)
- [ ] Insert Interval (Medium)
- [ ] Merge Intervals (Medium)
- [ ] Non-Overlapping Intervals (Medium)
- [ ] Meeting Rooms (Easy)
- [ ] Meeting Rooms II (Medium)
- [ ] Min Interval Include Query (Hard)

### Math & Geometry (8 problems)
- [ ] Rotate Image (Medium)
- [ ] Spiral Matrix (Medium)
- [ ] Set Matrix Zeroes (Medium)
- [ ] Happy Number (Easy)
- [ ] Plus One (Easy)
- [ ] Pow(x,n) (Medium)
- [ ] Multiply Strings (Medium)
- [ ] Detect Squares (Medium)

### Bit Manipulation (7 problems)
- [ ] Single Number (Easy)
- [ ] Number of 1 Bits (Easy)
- [ ] Counting Bits (Easy)
- [ ] Reverse Bits (Easy)
- [ ] Missing Number (Easy)
- [ ] Sum of Two Integers (Medium)
- [ ] Reverse Integer (Medium)

## Complexity Reference

| Data Structure | Access | Search | Insert | Delete |
|---|---|---|---|---|
| Array | O(1) | O(n) | O(n) | O(n) |
| Hash Map | — | O(1) avg | O(1) avg | O(1) avg |
| BST (balanced) | O(log n) | O(log n) | O(log n) | O(log n) |
| Heap | — | O(n) | O(log n) | O(log n) |
| Trie | — | O(L) | O(L) | O(L) |
| Union Find | — | O(α(n)) | O(α(n)) | — |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How should you use a DSA pattern cheat sheet during interview preparation?", "options": ["Memorize it word-for-word", "Use it as a quick reference to identify patterns from problem descriptions and recall solution templates, practicing until pattern recognition becomes automatic", "Copy-paste solutions during interviews", "Only review it once"], "correct": 1, "explanation": "Cheat sheets are training wheels for pattern recognition: (1) during practice, when you read a problem, check the cheat sheet to identify the pattern (contiguous subarray with constraint → sliding window), (2) recall the template for that pattern and adapt it to the problem, (3) over time, pattern recognition becomes automatic - you no longer need the cheat sheet because you have internalized the patterns, and (4) the night before interviews, review the cheat sheet as a quick refresher. The goal is NOT to memorize templates blindly, but to recognize which pattern fits each problem type."}]'></div>
