# DSA Patterns & NeetCode 150 — Comprehensive Implementation Plan

> **Inspired by:** [LeetCode Cheatsheet](https://jwl-7.github.io/leetcode-cheatsheet/) (pattern templates & techniques) + [NeetCode 150](https://neetcode.io/practice/practice/neetcode150) (curated problem set)
>
> **Purpose:** The existing `docs/coding/dsa-for-ml/` section has 5 pages that touch on DSA with an ML flavor but lack depth, problem coverage, and pattern mastery. This plan replaces that section with a comprehensive, pattern-organized DSA resource that covers all 18 NeetCode 150 categories, 150 curated problems, and every major algorithmic pattern with reusable code templates. Each pattern page teaches the technique, provides the template, walks through representative problems, and connects to ML applications where relevant.
>
> **Estimated new pages:** ~55
> **Dependencies:** Phase 0 and Phase 1 of the initial plan must be complete (repo, templates, nav skeleton).

---

## What This Plan Adds

The existing `dsa-for-ml/` section has 5 pages with surface-level coverage:

| Current Page | Coverage | Problem |
|---|---|---|
| arrays-strings.md | Two Sum, Sliding Window Max, a few more | Mixes patterns (hashing, sliding window, two pointers) in one page |
| trees-graphs.md | Basic BFS/DFS, trie mention | No graph algorithms (Dijkstra, Union Find, Topological Sort) |
| dynamic-programming.md | Fibonacci, knapsack basics | No 2D DP, no problem taxonomy, no progression |
| sorting-searching.md | Binary search, merge sort | No advanced binary search patterns (search space reduction) |
| common-patterns.md | Two pointers, sliding window templates | Duplicates content from other pages |

This plan replaces all 5 pages with **~55 pages** organized by pattern, covering:

| Area | Current | What This Plan Adds |
|---|---|---|
| Pattern categories | 5 mixed pages | 18 dedicated pattern sections (matching NeetCode 150) |
| Problems covered | ~15 problems | 150 curated NeetCode problems + bonus problems per pattern |
| Code templates | 3 templates | Reusable templates for every pattern |
| Advanced algorithms | None | Dijkstra, Union Find, Topological Sort, Kruskal/Prim, Monotonic Stack, Segment Trees |
| Difficulty progression | Flat | Easy → Medium → Hard within each pattern |
| Complexity analysis | Inconsistent | Every problem includes time/space analysis |
| Pattern recognition | Ad hoc | "When to use this pattern" decision guide per section |
| Cheat sheets | None | Quick-reference template cards per pattern |

---

## Content Philosophy

Each pattern section follows this structure:

1. **Pattern Overview** — What it is, when to recognize it, complexity characteristics
2. **Code Template** — Reusable skeleton that applies to 80%+ of problems in this pattern
3. **Core Problems** — NeetCode 150 problems for this pattern, ordered Easy → Medium → Hard
4. **Each Problem Includes:**
   - Problem statement (concise, no LeetCode copy — rewritten)
   - Intuition & approach (how to think about it)
   - Clean Python solution with inline comments only where non-obvious
   - Complexity analysis (time + space)
   - Common mistakes / edge cases
   - Variations & follow-ups
5. **Pattern Variations** — Sub-patterns and when each applies
6. **ML Connections** — Where this pattern appears in ML systems (brief, not forced)

---

## Phase DSA-0 — Section Restructure & Navigation

> **Goal:** Replace the flat `dsa-for-ml/` section with the new pattern-organized structure. Create all placeholder files and wire up navigation.

### DSA-0.1 — New Directory Structure & Placeholder Files

**Task:** Create the expanded `docs/coding/dsa-patterns/` directory structure with all placeholder files. Update `mkdocs.yml` navigation. Remove the old `docs/coding/dsa-for-ml/` section from nav (keep files until new content is written, then delete).

**Input:** Current `mkdocs.yml`, this plan.

**Output:** Full directory structure as defined below, with every `.md` file containing `# Title` and a one-line description placeholder.

**New folder structure under `docs/coding/dsa-patterns/`:**
```
docs/coding/dsa-patterns/
├── index.md                                    # Section landing page with pattern roadmap
│
├── arrays-and-hashing/                         # NeetCode category 1
│   ├── index.md                                # Pattern overview + template + decision guide
│   ├── hash-map-patterns.md                    # Contains Duplicate, Valid Anagram, Two Sum, Group Anagrams, Top K Frequent
│   ├── array-manipulation.md                   # Product of Array Except Self, Encode/Decode Strings
│   └── set-and-counting.md                     # Valid Sudoku, Longest Consecutive Sequence
│
├── two-pointers/                               # NeetCode category 2
│   ├── index.md                                # Pattern overview + template
│   ├── opposite-direction.md                   # Valid Palindrome, Two Sum II, 3Sum, Container With Most Water
│   └── trapping-rain-water.md                  # Trapping Rain Water (dedicated — classic hard)
│
├── sliding-window/                             # NeetCode category 3
│   ├── index.md                                # Pattern overview + fixed vs variable window templates
│   ├── fixed-and-variable-window.md            # Best Time to Buy/Sell Stock, Longest Substring Without Repeating, Longest Repeating Character Replacement
│   └── advanced-window.md                      # Permutation in String, Minimum Window Substring, Sliding Window Maximum
│
├── stack/                                      # NeetCode category 4
│   ├── index.md                                # Pattern overview + template
│   ├── basic-stack.md                          # Valid Parentheses, Min Stack, Evaluate Reverse Polish Notation
│   └── monotonic-stack.md                      # Generate Parentheses, Daily Temperatures, Car Fleet, Largest Rectangle in Histogram
│
├── binary-search/                              # NeetCode category 5
│   ├── index.md                                # Pattern overview + 3 templates (exact, left bound, right bound, search space)
│   ├── classic-binary-search.md                # Binary Search, Search a 2D Matrix
│   └── search-space-reduction.md               # Koko Eating Bananas, Find Min in Rotated Sorted Array, Search in Rotated Sorted Array, Time Based Key-Value Store, Median of Two Sorted Arrays
│
├── linked-list/                                # NeetCode category 6
│   ├── index.md                                # Pattern overview + templates (reversal, fast/slow, merge)
│   ├── basic-operations.md                     # Reverse Linked List, Merge Two Sorted Lists, Reorder List, Remove Nth Node From End
│   ├── fast-slow-pointers.md                   # Linked List Cycle, Find the Duplicate Number
│   └── advanced-linked-list.md                 # Copy List with Random Pointer, Add Two Numbers, LRU Cache, Merge k Sorted Lists, Reverse Nodes in k-Group
│
├── trees/                                      # NeetCode category 7
│   ├── index.md                                # Pattern overview + DFS/BFS templates
│   ├── tree-basics.md                          # Invert Binary Tree, Maximum Depth, Diameter, Balanced Binary Tree, Same Tree, Subtree of Another Tree
│   ├── bfs-patterns.md                         # Level Order Traversal, Right Side View, Count Good Nodes
│   ├── bst-patterns.md                         # Lowest Common Ancestor, Validate BST, Kth Smallest Element in BST
│   └── advanced-trees.md                       # Construct Tree from Preorder/Inorder, Binary Tree Maximum Path Sum, Serialize and Deserialize Binary Tree
│
├── heap-priority-queue/                        # NeetCode category 8
│   ├── index.md                                # Pattern overview + heapq template
│   ├── top-k-patterns.md                       # Kth Largest Element in a Stream, Last Stone Weight, K Closest Points to Origin, Kth Largest Element in Array
│   └── advanced-heap.md                        # Task Scheduler, Design Twitter, Find Median from Data Stream
│
├── backtracking/                               # NeetCode category 9
│   ├── index.md                                # Pattern overview + backtracking template
│   ├── subsets-and-combinations.md             # Subsets, Subsets II, Combination Sum, Combination Sum II
│   └── permutations-and-search.md              # Permutations, Word Search, Palindrome Partitioning, Letter Combinations, N-Queens
│
├── tries/                                      # NeetCode category 10
│   └── trie-patterns.md                        # Implement Trie, Design Add and Search Words, Word Search II
│
├── graphs/                                     # NeetCode category 11
│   ├── index.md                                # Pattern overview + BFS/DFS/Union Find templates
│   ├── grid-traversal.md                       # Number of Islands, Max Area of Island, Rotting Oranges, Pacific Atlantic Water Flow, Surrounded Regions
│   ├── graph-bfs-dfs.md                        # Clone Graph, Walls and Gates, Word Ladder
│   ├── topological-sort.md                     # Course Schedule, Course Schedule II
│   └── union-find.md                           # Graph Valid Tree, Number of Connected Components, Redundant Connection
│
├── advanced-graphs/                            # NeetCode category 12
│   ├── index.md                                # Pattern overview + Dijkstra/MST templates
│   ├── shortest-path.md                        # Network Delay Time, Cheapest Flights Within K Stops, Swim in Rising Water
│   └── mst-and-advanced.md                     # Min Cost to Connect All Points, Reconstruct Itinerary, Alien Dictionary
│
├── dynamic-programming-1d/                     # NeetCode category 13
│   ├── index.md                                # Pattern overview + DP framework (state, transition, base case)
│   ├── climbing-and-house-robber.md            # Climbing Stairs, Min Cost Climbing Stairs, House Robber, House Robber II
│   ├── string-dp.md                            # Longest Palindromic Substring, Palindromic Substrings, Decode Ways, Word Break
│   └── sequence-dp.md                          # Coin Change, Maximum Product Subarray, Longest Increasing Subsequence, Partition Equal Subset Sum
│
├── dynamic-programming-2d/                     # NeetCode category 14
│   ├── index.md                                # Pattern overview + 2D DP templates (grid, two-sequence, interval)
│   ├── grid-dp.md                              # Unique Paths, Longest Increasing Path in a Matrix
│   ├── two-sequence-dp.md                      # Longest Common Subsequence, Edit Distance, Distinct Subsequences, Interleaving String
│   └── advanced-dp.md                          # Best Time to Buy/Sell Stock with Cooldown, Coin Change II, Target Sum, Burst Balloons, Regular Expression Matching
│
├── greedy/                                     # NeetCode category 15
│   ├── index.md                                # Pattern overview + greedy proof template
│   ├── array-greedy.md                         # Maximum Subarray, Jump Game, Jump Game II, Gas Station
│   └── interval-and-string-greedy.md           # Hand of Straights, Merge Triplets, Partition Labels, Valid Parenthesis String
│
├── intervals/                                  # NeetCode category 16
│   ├── index.md                                # Pattern overview + interval template (sort + sweep)
│   └── interval-problems.md                    # Insert Interval, Merge Intervals, Non-Overlapping Intervals, Meeting Rooms, Meeting Rooms II, Minimum Interval to Include Each Query
│
├── math-and-geometry/                          # NeetCode category 17
│   ├── index.md                                # Pattern overview
│   └── math-problems.md                        # Rotate Image, Spiral Matrix, Set Matrix Zeroes, Happy Number, Plus One, Pow(x,n), Multiply Strings, Detect Squares
│
├── bit-manipulation/                           # NeetCode category 18
│   ├── index.md                                # Pattern overview + bit operation cheat sheet
│   └── bit-problems.md                         # Single Number, Number of 1 Bits, Counting Bits, Reverse Bits, Missing Number, Sum of Two Integers, Reverse Integer
│
└── cheat-sheet/                                # Quick-reference
    └── pattern-cheat-sheet.md                  # Master cheat sheet: all patterns, templates, time complexities, "when to use" at a glance
```

**Acceptance Criteria:**
- `mkdocs serve` shows the full expanded navigation tree under "DSA Patterns"
- Every link resolves (no broken nav entries)
- Each placeholder page renders with its title
- Old `dsa-for-ml/` entries removed from nav

**Dependencies:** Phase 0 (0.1, 0.3) from initial plan.

---

### DSA-0.2 — Section Landing Page

**Task:** Write `docs/coding/dsa-patterns/index.md` as a rich section landing page.

**Output:** `docs/coding/dsa-patterns/index.md` with:
- Hero: "DSA Patterns — Master 150 Problems Through 18 Patterns"
- Source attribution: "Curated from NeetCode 150 + LeetCode Cheatsheet patterns"
- Pattern roadmap: visual guide showing recommended order (fundamentals → intermediate → advanced)
- Stats: "18 pattern categories · 150 curated problems · reusable code templates · ML connections"
- Self-assessment: "Pick a pattern, try the first Easy problem cold, then read the template — can you solve the Medium problems using the template?"
- Mermaid diagram: pattern dependency graph showing prerequisites (e.g., arrays before sliding window, trees before graphs, 1D DP before 2D DP)
- Quick-start guide: "If you have 2 weeks / 4 weeks / 8 weeks" — which patterns to prioritize
- NeetCode 150 progress tracker: HTML/JS widget with checkboxes grouped by pattern category
- Connections to other sections: how DSA relates to implement-from-scratch, system design, etc.

**Acceptance Criteria:**
- Page is visually polished
- All links resolve
- Progress tracker saves state to localStorage

**Dependencies:** DSA-0.1

---

## Phase DSA-1 — Foundational Patterns (Arrays, Two Pointers, Sliding Window, Stack)

> **Goal:** Cover the four most fundamental patterns that form the building blocks for everything else. These patterns should be learned first.

### DSA-1.1 — Arrays & Hashing

**Task:** Fill in all files under `docs/coding/dsa-patterns/arrays-and-hashing/`.

#### DSA-1.1a — Arrays & Hashing Index (`index.md`)

**Content requirements:**
- Pattern overview: hash maps for O(1) lookup, frequency counting, grouping
- When to use: "find duplicates," "group by property," "count occurrences," "check if exists"
- Core technique: trading space for time — O(n²) brute force → O(n) with hash map
- Template: hash map lookup pattern, Counter/defaultdict pattern
- Decision guide: hash map vs. hash set vs. sorting — when each is best
- Time/space characteristics: O(n) time, O(n) space typical
- Common mistakes: hash collision awareness, mutable keys, off-by-one in counting

**Dependencies:** DSA-0.1

#### DSA-1.1b — Hash Map Patterns (`hash-map-patterns.md`)

**Content requirements — solve each NeetCode 150 problem:**

1. **Contains Duplicate** (Easy)
   - Problem: Given array, return true if any value appears twice
   - Approach: Hash set — add each element, check if already exists
   - Solution: clean Python, O(n) time, O(n) space
   - Variation: Contains Duplicate II (within k distance), Contains Duplicate III (within t value)

2. **Valid Anagram** (Easy)
   - Problem: Given two strings, determine if one is anagram of the other
   - Approach: Character frequency counting with Counter
   - Solution: O(n) time, O(1) space (26 chars)
   - Variation: Group Anagrams (sorted string as key), Unicode anagrams

3. **Two Sum** (Easy)
   - Problem: Find two indices that sum to target
   - Approach: Hash map storing complement → index
   - Solution: O(n) time, O(n) space
   - Why this matters: the most classic DSA problem, tests hash map intuition
   - Variation: Two Sum II (sorted array — use two pointers instead)

4. **Group Anagrams** (Medium)
   - Problem: Group strings that are anagrams of each other
   - Approach: Sorted string as hash key, or character count tuple as key
   - Solution: O(n·k·log k) with sorting, O(n·k) with count key
   - Common mistake: using list as dict key (not hashable)

5. **Top K Frequent Elements** (Medium)
   - Problem: Return k most frequent elements
   - Approach 1: Counter + heap → O(n log k)
   - Approach 2: Bucket sort (frequency as index) → O(n)
   - Both solutions shown, trade-offs discussed
   - ML connection: top-k frequent words in NLP, feature selection by frequency

**Dependencies:** DSA-1.1a

#### DSA-1.1c — Array Manipulation (`array-manipulation.md`)

**Content requirements:**

6. **Product of Array Except Self** (Medium)
   - Problem: Return array where each element is product of all others (no division)
   - Approach: Prefix and suffix products
   - Solution: O(n) time, O(1) extra space (output array doesn't count)
   - Common mistake: trying to use division (fails on zeros)
   - ML connection: gradient computation involves similar prefix/suffix product patterns

7. **Encode and Decode Strings** (Medium)
   - Problem: Design encode/decode for list of strings into single string
   - Approach: Length-prefixed encoding (e.g., "4#word")
   - Solution: O(n) time
   - ML connection: serialization for distributed feature stores, tokenizer encoding

**Dependencies:** DSA-1.1a

#### DSA-1.1d — Set & Counting (`set-and-counting.md`)

**Content requirements:**

8. **Valid Sudoku** (Medium)
   - Problem: Determine if a 9x9 Sudoku board is valid
   - Approach: Hash sets per row, column, and 3x3 box
   - Solution: O(81) = O(1) time, O(81) = O(1) space
   - Key insight: box index = (row // 3, col // 3)

9. **Longest Consecutive Sequence** (Medium)
   - Problem: Find length of longest consecutive elements sequence in O(n)
   - Approach: Hash set — find sequence starts (no left neighbor), then count forward
   - Solution: O(n) time, O(n) space
   - Common mistake: O(n log n) sorting approach (interviewer wants O(n))
   - ML connection: finding contiguous segments in time-series data

**Dependencies:** DSA-1.1a

---

### DSA-1.2 — Two Pointers

**Task:** Fill in all files under `docs/coding/dsa-patterns/two-pointers/`.

#### DSA-1.2a — Two Pointers Index (`index.md`)

**Content requirements:**
- Pattern overview: two pointers converging from opposite ends, or both moving same direction
- When to use: sorted arrays, palindromes, pair finding, partitioning
- Prerequisites: array must be sorted (or sortable) for opposite-direction pattern
- Templates:
  1. Opposite direction: `left, right = 0, len(arr)-1`
  2. Same direction (fast/slow): covered in linked list section
- Decision guide: two pointers vs. hash map for pair problems (sorted → two pointers, unsorted → hash map)
- Time characteristics: O(n) or O(n²) for three-pointer problems
- Common mistakes: forgetting to skip duplicates in 3Sum

**Dependencies:** DSA-0.1

#### DSA-1.2b — Opposite Direction Problems (`opposite-direction.md`)

**Content requirements:**

1. **Valid Palindrome** (Easy)
   - Problem: Determine if string is palindrome (alphanumeric only, case-insensitive)
   - Approach: Two pointers from ends, skip non-alphanumeric
   - Solution: O(n) time, O(1) space
   - Common mistake: not handling empty string or single character

2. **Two Sum II — Input Array is Sorted** (Medium)
   - Problem: Find two numbers that sum to target (1-indexed)
   - Approach: Two pointers — if sum > target, move right left; if < target, move left right
   - Solution: O(n) time, O(1) space
   - Why two pointers over hash map: input is sorted, so O(1) space possible

3. **3Sum** (Medium)
   - Problem: Find all unique triplets that sum to zero
   - Approach: Sort + fix one element + two pointers on remainder
   - Solution: O(n²) time, O(1) extra space
   - Key technique: skipping duplicates for both the outer loop and inner pointers
   - Common mistake: not skipping duplicates → duplicate triplets in output
   - Variation: 3Sum Closest, 4Sum

4. **Container With Most Water** (Medium)
   - Problem: Find two lines that form container with most water
   - Approach: Two pointers — always move the shorter line inward
   - Solution: O(n) time, O(1) space
   - Key insight: moving the taller line can never increase area (width decreases, height bounded by shorter)

**Dependencies:** DSA-1.2a

#### DSA-1.2c — Trapping Rain Water (`trapping-rain-water.md`)

**Content requirements:**

5. **Trapping Rain Water** (Hard)
   - Problem: Given elevation map, compute trapped water
   - Approach 1: Two pointers with left_max, right_max tracking → O(n) time, O(1) space
   - Approach 2: Prefix max arrays → O(n) time, O(n) space (easier to understand)
   - Approach 3: Monotonic stack → O(n) time, O(n) space
   - All three approaches shown with trade-offs
   - Step-by-step walkthrough with diagram (ASCII or description)
   - Why this is a classic: tests multiple pattern knowledge, common Google/Meta question
   - ML connection: histogram-based feature engineering, computing areas under curves

**Dependencies:** DSA-1.2a

---

### DSA-1.3 — Sliding Window

**Task:** Fill in all files under `docs/coding/dsa-patterns/sliding-window/`.

#### DSA-1.3a — Sliding Window Index (`index.md`)

**Content requirements:**
- Pattern overview: maintaining a window over a contiguous subarray/substring
- Two types:
  1. Fixed-size window: window size is given
  2. Variable-size window: window expands/contracts based on a condition
- Templates:
  ```
  Fixed window:
    for right in range(len(arr)):
        window.add(arr[right])
        if right >= k - 1:
            process(window)
            window.remove(arr[right - k + 1])
  
  Variable window:
    left = 0
    for right in range(len(arr)):
        update_window(arr[right])
        while window_invalid():
            shrink(arr[left])
            left += 1
        update_result()
  ```
- When to use: "find min/max subarray of size k," "longest/shortest substring with condition," "contains all characters"
- Key insight: if brute force is O(n²) checking all subarrays, sliding window is likely O(n)
- Common mistakes: off-by-one on window boundaries, forgetting to shrink

**Dependencies:** DSA-0.1

#### DSA-1.3b — Fixed & Variable Window (`fixed-and-variable-window.md`)

**Content requirements:**

1. **Best Time to Buy and Sell Stock** (Easy)
   - Problem: Find max profit from one buy-sell transaction
   - Approach: Track min price so far, compute max profit at each step
   - Solution: O(n) time, O(1) space
   - Alternative view: sliding window where window starts at min and extends to max profit
   - ML connection: tracking best model checkpoint during training (min loss → max improvement)

2. **Longest Substring Without Repeating Characters** (Medium)
   - Problem: Find length of longest substring with all unique characters
   - Approach: Variable-size window with hash set/map tracking characters in window
   - Solution: O(n) time, O(min(n, charset)) space
   - Key technique: when duplicate found, shrink window from left past the duplicate

3. **Longest Repeating Character Replacement** (Medium)
   - Problem: Longest substring after replacing at most k characters to make all same
   - Approach: Window where (window_size - count_of_most_frequent) <= k
   - Solution: O(n) time, O(26) space
   - Key insight: you don't need to decrease max_freq when shrinking (it only affects suboptimal windows)

**Dependencies:** DSA-1.3a

#### DSA-1.3c — Advanced Window (`advanced-window.md`)

**Content requirements:**

4. **Permutation in String** (Medium)
   - Problem: Check if s2 contains a permutation of s1
   - Approach: Fixed-size window (size = len(s1)) with character frequency match
   - Solution: O(n) time, O(26) space
   - Key technique: "matches" counter tracking how many character frequencies match

5. **Minimum Window Substring** (Hard)
   - Problem: Find smallest substring of s containing all characters of t
   - Approach: Variable-size window, expand until valid, shrink until invalid, track minimum
   - Solution: O(n) time, O(t) space
   - Step-by-step walkthrough
   - Common mistakes: not handling duplicate characters in t

6. **Sliding Window Maximum** (Hard)
   - Problem: Return max in each window of size k
   - Approach: Monotonic decreasing deque — front is always the max
   - Solution: O(n) time, O(k) space
   - Key technique: deque stores indices, remove from front if out of window, remove from back if smaller than new element
   - ML connection: streaming max/min for real-time feature computation, rolling statistics in time-series

**Dependencies:** DSA-1.3a

---

### DSA-1.4 — Stack

**Task:** Fill in all files under `docs/coding/dsa-patterns/stack/`.

#### DSA-1.4a — Stack Index (`index.md`)

**Content requirements:**
- Pattern overview: LIFO structure for matching, nesting, and "next greater/smaller" problems
- When to use: matching brackets, parsing expressions, "next greater element," histogram problems
- Templates:
  1. Matching/nesting: push open, pop on close, validate match
  2. Monotonic stack: maintain increasing or decreasing order for "next greater/smaller"
- Decision guide: stack vs. recursion — iterative stack is explicit, avoids stack overflow
- Time characteristics: O(n) — each element pushed and popped at most once

**Dependencies:** DSA-0.1

#### DSA-1.4b — Basic Stack (`basic-stack.md`)

**Content requirements:**

1. **Valid Parentheses** (Easy)
   - Problem: Determine if string with ()[]​{} has valid matching
   - Approach: Stack — push open brackets, pop and match on close brackets
   - Solution: O(n) time, O(n) space
   - Common mistake: not checking stack is empty at end

2. **Min Stack** (Medium)
   - Problem: Design stack that supports push, pop, top, and getMin in O(1)
   - Approach: Two stacks — one for values, one for minimums
   - Solution: all operations O(1)
   - Alternative: store (value, current_min) tuples in one stack

3. **Evaluate Reverse Polish Notation** (Medium)
   - Problem: Evaluate expression in postfix notation
   - Approach: Stack — push numbers, pop two on operator, push result
   - Solution: O(n) time, O(n) space
   - Common mistake: operator order (second popped is left operand)

**Dependencies:** DSA-1.4a

#### DSA-1.4c — Monotonic Stack (`monotonic-stack.md`)

**Content requirements:**
- Monotonic stack explanation: what it is, why it works, ascending vs descending

4. **Generate Parentheses** (Medium)
   - Problem: Generate all valid combinations of n pairs of parentheses
   - Approach: Backtracking with stack-like constraint (open_count, close_count)
   - Solution: O(4^n / sqrt(n)) — Catalan number
   - Note: Not strictly a stack problem, but tests understanding of valid parentheses structure

5. **Daily Temperatures** (Medium)
   - Problem: For each day, find how many days until warmer temperature
   - Approach: Monotonic decreasing stack of indices
   - Solution: O(n) time, O(n) space
   - Key insight: stack stores indices of days waiting for a warmer day; pop when current day is warmer

6. **Car Fleet** (Medium)
   - Problem: Cars with different positions and speeds heading to target — how many fleets?
   - Approach: Sort by position descending, use stack — a car forms a new fleet if its time to target > top of stack
   - Solution: O(n log n) time, O(n) space

7. **Largest Rectangle in Histogram** (Hard)
   - Problem: Find largest rectangle area in histogram
   - Approach: Monotonic increasing stack of indices — pop when current bar is shorter
   - Solution: O(n) time, O(n) space
   - Step-by-step walkthrough with diagram
   - Key insight: when popping, the width is from current index to new stack top
   - This is a prerequisite for "Maximal Rectangle" in 2D DP

**Dependencies:** DSA-1.4a

---

## Phase DSA-2 — Core Patterns (Binary Search, Linked List, Trees, Heap)

> **Goal:** Cover the four core data structure patterns that build on the fundamentals.

### DSA-2.1 — Binary Search

**Task:** Fill in all files under `docs/coding/dsa-patterns/binary-search/`.

#### DSA-2.1a — Binary Search Index (`index.md`)

**Content requirements:**
- Pattern overview: halving the search space each iteration → O(log n)
- Three templates:
  1. **Exact match:** classic `while left <= right`, return mid
  2. **Left bound (bisect_left):** find first element >= target
  3. **Right bound (bisect_right):** find last element <= target
  4. **Search space reduction:** binary search on answer — when you can verify a candidate answer in O(n)
- When to use: sorted array, "minimize the maximum," "find the minimum that satisfies," monotonic predicate
- Key insight: binary search works whenever there's a monotonic condition — not just sorted arrays
- Common mistakes: infinite loops from wrong mid calculation, off-by-one in bounds

**Dependencies:** DSA-0.1

#### DSA-2.1b — Classic Binary Search (`classic-binary-search.md`)

**Content requirements:**

1. **Binary Search** (Easy)
   - Problem: Find target in sorted array
   - All three template variations shown
   - Common mistake: `mid = (left + right) // 2` overflow (use `left + (right - left) // 2`)

2. **Search a 2D Matrix** (Medium)
   - Problem: Search in row-sorted, column-sorted matrix
   - Approach: Treat as 1D sorted array — index mapping: `row = mid // cols, col = mid % cols`
   - Solution: O(log(m·n)) time, O(1) space
   - Alternative: staircase search from top-right → O(m+n)

**Dependencies:** DSA-2.1a

#### DSA-2.1c — Search Space Reduction (`search-space-reduction.md`)

**Content requirements:**

3. **Koko Eating Bananas** (Medium)
   - Problem: Find minimum eating speed to finish all bananas within h hours
   - Approach: Binary search on speed (1 to max(piles)), verify feasibility
   - Solution: O(n log max(piles)) time
   - Key pattern: "binary search on answer" — binary search the solution space, not the input

4. **Find Minimum in Rotated Sorted Array** (Medium)
   - Problem: Find minimum element in rotated sorted array
   - Approach: Binary search — compare mid with right to determine which half is sorted
   - Solution: O(log n) time
   - Key insight: if `nums[mid] > nums[right]`, min is in right half

5. **Search in Rotated Sorted Array** (Medium)
   - Problem: Search for target in rotated sorted array
   - Approach: Binary search — determine which half is sorted, then check if target is in that half
   - Solution: O(log n) time
   - Common mistake: not handling edge case when mid equals left or right

6. **Time Based Key-Value Store** (Medium)
   - Problem: Store key-value pairs with timestamps, retrieve value at or before given timestamp
   - Approach: Dict of lists + binary search (bisect_right - 1) on timestamps
   - Solution: O(log n) per get, O(1) per set

7. **Median of Two Sorted Arrays** (Hard)
   - Problem: Find median of two sorted arrays in O(log(min(m,n)))
   - Approach: Binary search on partition position in smaller array
   - Solution: O(log(min(m,n))) time
   - Step-by-step walkthrough — this is one of the hardest binary search problems
   - Key insight: partitioning both arrays such that left halves contain exactly half the total elements

**Dependencies:** DSA-2.1a

---

### DSA-2.2 — Linked List

**Task:** Fill in all files under `docs/coding/dsa-patterns/linked-list/`.

#### DSA-2.2a — Linked List Index (`index.md`)

**Content requirements:**
- Pattern overview: node-based sequential data structure
- Three key techniques:
  1. **Reversal:** iterative (prev, curr, next) and recursive
  2. **Fast/slow pointers:** cycle detection, finding middle
  3. **Dummy head:** simplifies edge cases for insertion/deletion at head
  4. **Merge:** merging sorted lists
- Template: ListNode class definition, dummy head pattern
- Common mistakes: losing reference to next node during reversal, not handling null

**Dependencies:** DSA-0.1

#### DSA-2.2b — Basic Operations (`basic-operations.md`)

**Content requirements:**

1. **Reverse Linked List** (Easy)
   - Iterative and recursive solutions
   - O(n) time, O(1) space (iterative) / O(n) space (recursive)

2. **Merge Two Sorted Lists** (Easy)
   - Dummy head technique
   - O(n+m) time, O(1) space

3. **Reorder List** (Medium)
   - Find middle → reverse second half → interleave
   - Combines three techniques in one problem

4. **Remove Nth Node From End of List** (Medium)
   - Two pointers: advance fast n steps, then move both until fast reaches end
   - O(n) time, single pass

**Dependencies:** DSA-2.2a

#### DSA-2.2c — Fast/Slow Pointers (`fast-slow-pointers.md`)

**Content requirements:**

5. **Linked List Cycle** (Easy)
   - Floyd's cycle detection: slow moves 1 step, fast moves 2 steps
   - O(n) time, O(1) space
   - Follow-up: find cycle start (reset one pointer to head, both move 1 step)

6. **Find the Duplicate Number** (Medium)
   - Problem: array of n+1 integers in range [1,n], find the duplicate
   - Approach: Floyd's cycle detection treating array values as next pointers
   - O(n) time, O(1) space (no modifying array)
   - Key insight: converting array problem to linked list cycle problem

**Dependencies:** DSA-2.2a

#### DSA-2.2d — Advanced Linked List (`advanced-linked-list.md`)

**Content requirements:**

7. **Copy List with Random Pointer** (Medium)
   - Approach: hash map (old → new node), two passes
   - O(n) time, O(n) space
   - Alternative: interleaving approach with O(1) extra space

8. **Add Two Numbers** (Medium)
   - Reverse-order linked list addition with carry
   - O(max(m,n)) time

9. **LRU Cache** (Medium)
   - OrderedDict approach or doubly-linked list + hash map
   - O(1) get and put
   - ML connection: LRU caching in model serving, feature caching

10. **Merge k Sorted Lists** (Hard)
    - Approach 1: Min-heap of list heads → O(n log k)
    - Approach 2: Divide and conquer merge → O(n log k)
    - Both approaches shown
    - ML connection: merging sorted prediction lists from ensemble/distributed models

11. **Reverse Nodes in k-Group** (Hard)
    - Reverse every k nodes, leave remainder as-is
    - O(n) time, O(1) space
    - Key technique: check if k nodes remain before reversing

**Dependencies:** DSA-2.2a

---

### DSA-2.3 — Trees

**Task:** Fill in all files under `docs/coding/dsa-patterns/trees/`.

#### DSA-2.3a — Trees Index (`index.md`)

**Content requirements:**
- Pattern overview: hierarchical data structure, binary trees and BSTs
- Two traversal paradigms:
  1. **DFS (Depth-First):** preorder, inorder, postorder — recursive and iterative
  2. **BFS (Breadth-First):** level-order using queue
- Templates:
  ```
  DFS recursive:
    def dfs(node):
        if not node: return base_case
        left = dfs(node.left)
        right = dfs(node.right)
        return combine(left, right, node.val)
  
  BFS:
    queue = deque([root])
    while queue:
        for _ in range(len(queue)):
            node = queue.popleft()
            process(node)
            if node.left: queue.append(node.left)
            if node.right: queue.append(node.right)
  ```
- Decision guide: DFS vs BFS — DFS for path problems and tree properties, BFS for level-order and shortest path
- BST property: left < node < right — enables O(log n) search, insert, delete
- TreeNode class definition

**Dependencies:** DSA-0.1

#### DSA-2.3b — Tree Basics (`tree-basics.md`)

**Content requirements:**

1. **Invert Binary Tree** (Easy) — recursive swap left/right children
2. **Maximum Depth of Binary Tree** (Easy) — `1 + max(depth(left), depth(right))`
3. **Diameter of Binary Tree** (Easy) — max of `left_height + right_height` at each node
4. **Balanced Binary Tree** (Easy) — heights differ by at most 1 at every node
5. **Same Tree** (Easy) — simultaneous DFS on both trees
6. **Subtree of Another Tree** (Easy) — check Same Tree at every node

For each: problem statement, approach, clean solution, complexity, common mistakes.

**Dependencies:** DSA-2.3a

#### DSA-2.3c — BFS Patterns (`bfs-patterns.md`)

**Content requirements:**

7. **Binary Tree Level Order Traversal** (Medium)
   - BFS with level tracking (process queue in batches of current level size)
   - Variation: zigzag level order, bottom-up level order

8. **Binary Tree Right Side View** (Medium)
   - BFS taking last element of each level, or DFS visiting right before left

9. **Count Good Nodes in Binary Tree** (Medium)
   - DFS tracking max value on path from root
   - A node is "good" if no node on the path from root has greater value

**Dependencies:** DSA-2.3a

#### DSA-2.3d — BST Patterns (`bst-patterns.md`)

**Content requirements:**

10. **Lowest Common Ancestor of BST** (Medium)
    - Exploit BST property: split point where p and q diverge
    - O(log n) average, O(n) worst case

11. **Validate Binary Search Tree** (Medium)
    - DFS with valid range [min, max] passed down
    - Common mistake: only checking immediate children, not entire subtree range
    - Alternative: inorder traversal must be strictly increasing

12. **Kth Smallest Element in BST** (Medium)
    - Inorder traversal (gives sorted order), return k-th element
    - Iterative inorder with stack preferred (can stop early)

**Dependencies:** DSA-2.3a

#### DSA-2.3e — Advanced Trees (`advanced-trees.md`)

**Content requirements:**

13. **Construct Binary Tree from Preorder and Inorder Traversal** (Medium)
    - Preorder first element = root, find in inorder to split left/right subtrees
    - O(n) with hash map for inorder index lookup

14. **Binary Tree Maximum Path Sum** (Hard)
    - DFS returning max single-path sum, updating global max with both paths through node
    - Key insight: at each node, max path = node.val + max(0, left) + max(0, right)
    - Common mistake: including negative paths (clamp to 0)

15. **Serialize and Deserialize Binary Tree** (Hard)
    - Preorder with null markers
    - Serialize: preorder DFS, append "null" for None
    - Deserialize: iterator over tokens, recursive build
    - ML connection: serializing model architectures (tree-structured neural networks)

**Dependencies:** DSA-2.3a

---

### DSA-2.4 — Heap / Priority Queue

**Task:** Fill in all files under `docs/coding/dsa-patterns/heap-priority-queue/`.

#### DSA-2.4a — Heap Index (`index.md`)

**Content requirements:**
- Pattern overview: heap for efficient min/max extraction, top-k problems
- Python's heapq: min-heap by default, negate values for max-heap
- Template: push/pop pattern, heapify, nlargest/nsmallest
- When to use: "k-th largest/smallest," "merge k sorted," "continuous median," scheduling
- Time characteristics: O(log n) push/pop, O(n) heapify, O(n log k) for top-k
- Decision guide: heap vs sorting — heap when streaming or k << n

**Dependencies:** DSA-0.1

#### DSA-2.4b — Top-K Patterns (`top-k-patterns.md`)

**Content requirements:**

1. **Kth Largest Element in a Stream** (Easy)
   - Min-heap of size k — top is k-th largest
   - O(log k) per add

2. **Last Stone Weight** (Easy)
   - Max-heap simulation (negate values), smash two largest

3. **K Closest Points to Origin** (Medium)
   - Max-heap of size k by distance, or quickselect for O(n) average
   - ML connection: k-nearest neighbors, finding closest embeddings

4. **Kth Largest Element in an Array** (Medium)
   - Quickselect (Hoare's algorithm) → O(n) average, O(n²) worst
   - Heap approach → O(n log k)
   - Both shown with trade-offs

**Dependencies:** DSA-2.4a

#### DSA-2.4c — Advanced Heap (`advanced-heap.md`)

**Content requirements:**

5. **Task Scheduler** (Medium)
   - Greedy + max-heap: always schedule most frequent task
   - O(n) time where n = total tasks
   - Key insight: idle slots = (max_freq - 1) * (n - count_of_most_frequent_tasks + 1)

6. **Design Twitter** (Medium)
   - OOP design + merge k sorted lists (recent tweets from followees)
   - Heap merging most recent tweets from each followed user
   - O(k log f) where f = number of followees

7. **Find Median from Data Stream** (Hard)
   - Two heaps: max-heap for lower half, min-heap for upper half
   - O(log n) addNum, O(1) findMedian
   - Key technique: balance heaps so they differ by at most 1 in size
   - ML connection: streaming median for real-time statistics, online feature normalization

**Dependencies:** DSA-2.4a

---

## Phase DSA-3 — Recursive & Graph Patterns (Backtracking, Tries, Graphs)

> **Goal:** Cover recursive exploration and graph algorithms.

### DSA-3.1 — Backtracking

**Task:** Fill in all files under `docs/coding/dsa-patterns/backtracking/`.

#### DSA-3.1a — Backtracking Index (`index.md`)

**Content requirements:**
- Pattern overview: explore all possibilities, undo choices that don't work
- Template:
  ```
  def backtrack(candidates, path, result):
      if is_solution(path):
          result.append(path[:])
          return
      for candidate in candidates:
          if is_valid(candidate, path):
              path.append(candidate)
              backtrack(next_candidates, path, result)
              path.pop()
  ```
- When to use: "generate all combinations/permutations/subsets," "find all paths," constraint satisfaction
- Three types: subsets (include/exclude), combinations (choose k from n), permutations (all orderings)
- Pruning: early termination when partial solution can't lead to valid solution
- Time characteristics: typically O(2^n) for subsets, O(n!) for permutations — exponential by nature

**Dependencies:** DSA-0.1

#### DSA-3.1b — Subsets & Combinations (`subsets-and-combinations.md`)

**Content requirements:**

1. **Subsets** (Medium)
   - Generate all subsets (power set)
   - Approach: include/exclude each element, or iterative bit masking
   - O(n · 2^n) time

2. **Subsets II** (Medium)
   - Subsets with duplicates — sort first, skip duplicates at same level

3. **Combination Sum** (Medium)
   - Find combinations that sum to target (elements reusable)
   - Backtrack with start index to avoid duplicate combinations

4. **Combination Sum II** (Medium)
   - Each element used at most once, skip duplicates

**Dependencies:** DSA-3.1a

#### DSA-3.1c — Permutations & Search (`permutations-and-search.md`)

**Content requirements:**

5. **Permutations** (Medium)
   - Generate all orderings
   - Swap-based or used-array approach

6. **Word Search** (Medium)
   - 2D grid DFS with backtracking (mark visited, unmark)
   - O(m·n·4^L) where L = word length

7. **Palindrome Partitioning** (Medium)
   - Backtrack all ways to partition string into palindromes

8. **Letter Combinations of a Phone Number** (Medium)
   - Map digits to letters, backtrack all combinations

9. **N-Queens** (Hard)
   - Place n queens on n×n board with no attacks
   - Track columns, diagonals, anti-diagonals
   - ML connection: constraint satisfaction, search in combinatorial spaces

**Dependencies:** DSA-3.1a

---

### DSA-3.2 — Tries

**Task:** Fill in `docs/coding/dsa-patterns/tries/trie-patterns.md`.

**Content requirements:**
- Pattern overview: prefix tree for string searching, autocomplete
- TrieNode class: children dict + is_end flag
- When to use: prefix search, word validation, autocomplete, word break problems

1. **Implement Trie (Prefix Tree)** (Medium)
   - insert, search, startsWith operations
   - O(L) per operation where L = word length
   - ML connection: tokenizer vocabulary storage, autocomplete in search systems

2. **Design Add and Search Words Data Structure** (Medium)
   - Trie + DFS for wildcard '.' matching

3. **Word Search II** (Hard)
   - Trie built from word list + 2D DFS on board
   - Optimization: remove found words from trie (pruning)
   - O(m·n·4^L) but trie pruning makes it practical

**Dependencies:** DSA-0.1

---

### DSA-3.3 — Graphs

**Task:** Fill in all files under `docs/coding/dsa-patterns/graphs/`.

#### DSA-3.3a — Graphs Index (`index.md`)

**Content requirements:**
- Pattern overview: vertices and edges, directed/undirected, weighted/unweighted
- Representations: adjacency list (preferred), adjacency matrix, edge list
- Four key techniques:
  1. **BFS:** shortest path in unweighted graphs, level-order
  2. **DFS:** connected components, cycle detection, path finding
  3. **Topological Sort:** ordering with dependencies (DAGs)
  4. **Union Find:** connected components, cycle detection in undirected graphs
- Templates for each technique
- When to use which: BFS for shortest path, DFS for exhaustive search, Topological Sort for dependencies, Union Find for dynamic connectivity
- ML connections: knowledge graphs, dependency graphs in pipeline orchestration, graph neural networks

**Dependencies:** DSA-0.1

#### DSA-3.3b — Grid Traversal (`grid-traversal.md`)

**Content requirements:**

1. **Number of Islands** (Medium)
   - BFS or DFS from each unvisited '1', mark visited
   - O(m·n) time

2. **Max Area of Island** (Medium)
   - DFS returning area count

3. **Rotting Oranges** (Medium)
   - Multi-source BFS from all rotten oranges simultaneously
   - Key insight: BFS level = time step

4. **Pacific Atlantic Water Flow** (Medium)
   - Reverse BFS/DFS from each ocean, find intersection
   - Key insight: search from ocean inward (water flows uphill = reversed)

5. **Surrounded Regions** (Medium)
   - DFS from border O's (not surrounded), flip remaining O's
   - Key insight: "not surrounded" = connected to border

**Dependencies:** DSA-3.3a

#### DSA-3.3c — Graph BFS/DFS (`graph-bfs-dfs.md`)

**Content requirements:**

6. **Clone Graph** (Medium)
   - BFS/DFS with hash map (old → cloned node)
   - O(V+E) time

7. **Walls and Gates** (Medium)
   - Multi-source BFS from all gates
   - O(m·n) time

8. **Word Ladder** (Hard)
   - BFS with one-character transformations
   - Optimization: wildcard pattern matching (h*t → hat, hot, hit)
   - O(n·L²) where n = wordList size, L = word length

**Dependencies:** DSA-3.3a

#### DSA-3.3d — Topological Sort (`topological-sort.md`)

**Content requirements:**
- Topological sort explanation: ordering of vertices such that for every edge u→v, u comes before v
- Two approaches: Kahn's algorithm (BFS with in-degree), DFS with post-order
- Templates for both approaches

9. **Course Schedule** (Medium)
   - Detect cycle in directed graph (if cycle → can't finish all courses)
   - Kahn's BFS: if all nodes processed, no cycle
   - DFS: three-color marking (unvisited, in-progress, completed)

10. **Course Schedule II** (Medium)
    - Return valid course ordering (topological order)
    - Kahn's BFS: collect nodes as they reach in-degree 0
    - ML connection: DAG scheduling for ML training pipelines, feature dependency resolution

**Dependencies:** DSA-3.3a

#### DSA-3.3e — Union Find (`union-find.md`)

**Content requirements:**
- Union Find (Disjoint Set Union) explanation: track connected components
- Template: find with path compression, union by rank
  ```
  class UnionFind:
      def __init__(self, n):
          self.parent = list(range(n))
          self.rank = [0] * n
      
      def find(self, x):
          if self.parent[x] != x:
              self.parent[x] = self.find(self.parent[x])
          return self.parent[x]
      
      def union(self, x, y):
          px, py = self.find(x), self.find(y)
          if px == py: return False
          if self.rank[px] < self.rank[py]: px, py = py, px
          self.parent[py] = px
          if self.rank[px] == self.rank[py]: self.rank[px] += 1
          return True
  ```
- Time: O(α(n)) per operation (nearly O(1) with path compression + union by rank)

11. **Graph Valid Tree** (Medium)
    - Tree = connected + no cycles = n nodes, n-1 edges, all connected
    - Union Find: if union returns False (same component), cycle exists

12. **Number of Connected Components in Undirected Graph** (Medium)
    - Union Find: count distinct roots after all unions

13. **Redundant Connection** (Medium)
    - Find the edge that creates a cycle — first edge where union returns False

**Dependencies:** DSA-3.3a

---

### DSA-3.4 — Advanced Graphs

**Task:** Fill in all files under `docs/coding/dsa-patterns/advanced-graphs/`.

#### DSA-3.4a — Advanced Graphs Index (`index.md`)

**Content requirements:**
- Pattern overview: weighted graphs, shortest paths, minimum spanning trees
- Key algorithms:
  1. **Dijkstra:** shortest path from source in non-negative weighted graph — O((V+E) log V)
  2. **Bellman-Ford:** shortest path with negative weights — O(V·E)
  3. **Kruskal/Prim:** minimum spanning tree — O(E log E)
- Templates: Dijkstra with min-heap, Kruskal with Union Find
- When to use: weighted shortest path → Dijkstra, negative weights → Bellman-Ford, MST → Kruskal

**Dependencies:** DSA-0.1

#### DSA-3.4b — Shortest Path (`shortest-path.md`)

**Content requirements:**

1. **Network Delay Time** (Medium)
   - Classic Dijkstra: shortest path from source to all nodes
   - Return max of all shortest paths (time for last node to receive signal)
   - O((V+E) log V) with min-heap

2. **Cheapest Flights Within K Stops** (Medium)
   - Modified Bellman-Ford with at most k+1 edges
   - Or BFS with level limit (k stops = k+1 edges)
   - Key: standard Dijkstra doesn't work here because of the k-stops constraint

3. **Swim in Rising Water** (Hard)
   - Binary search + BFS, or Dijkstra treating grid as graph
   - Find minimum t such that path exists from (0,0) to (n-1,n-1) with all values ≤ t

**Dependencies:** DSA-3.4a

#### DSA-3.4c — MST & Advanced (`mst-and-advanced.md`)

**Content requirements:**

4. **Min Cost to Connect All Points** (Medium)
   - Kruskal's MST: sort all edges, Union Find to avoid cycles
   - Or Prim's: start from one node, greedily add closest unvisited

5. **Reconstruct Itinerary** (Hard)
   - Eulerian path: visit every edge exactly once
   - Hierholzer's algorithm with DFS + post-order collection
   - Sort destinations lexicographically, use stack

6. **Alien Dictionary** (Hard)
   - Topological sort on character ordering derived from word comparisons
   - Edge cases: invalid ordering (cycle), prefix edge case ("abc" before "ab" = invalid)
   - O(C) where C = total characters

**Dependencies:** DSA-3.4a

---

## Phase DSA-4 — Dynamic Programming

> **Goal:** Cover 1D and 2D dynamic programming — the most feared and most tested advanced pattern.

### DSA-4.1 — 1-D Dynamic Programming

**Task:** Fill in all files under `docs/coding/dsa-patterns/dynamic-programming-1d/`.

#### DSA-4.1a — 1-D DP Index (`index.md`)

**Content requirements:**
- Pattern overview: optimal substructure + overlapping subproblems
- DP framework:
  1. **Define state:** what does dp[i] represent?
  2. **Transition:** how does dp[i] relate to smaller subproblems?
  3. **Base case:** what are dp[0], dp[1]?
  4. **Answer:** which dp[i] contains the final answer?
- Top-down (memoization) vs bottom-up (tabulation) — when to use each
- Space optimization: if dp[i] only depends on dp[i-1] and dp[i-2], use two variables
- Common DP categories: climbing (linear), string DP, sequence DP, decision DP
- Anti-pattern: jumping to DP without first trying greedy or brute force

**Dependencies:** DSA-0.1

#### DSA-4.1b — Climbing & House Robber (`climbing-and-house-robber.md`)

**Content requirements:**

1. **Climbing Stairs** (Easy)
   - dp[i] = dp[i-1] + dp[i-2] (Fibonacci variant)
   - O(n) time, O(1) space with two variables

2. **Min Cost Climbing Stairs** (Easy)
   - dp[i] = cost[i] + min(dp[i-1], dp[i-2])

3. **House Robber** (Medium)
   - dp[i] = max(dp[i-1], dp[i-2] + nums[i]) — rob or skip
   - O(n) time, O(1) space

4. **House Robber II** (Medium)
   - Circular array — run House Robber twice: nums[0..n-2] and nums[1..n-1]
   - Key insight: first and last house are adjacent, so can't rob both

**Dependencies:** DSA-4.1a

#### DSA-4.1c — String DP (`string-dp.md`)

**Content requirements:**

5. **Longest Palindromic Substring** (Medium)
   - Expand around center: O(n²) time, O(1) space
   - DP approach: dp[i][j] = is s[i..j] palindrome
   - Manacher's algorithm: O(n) — mention but don't require

6. **Palindromic Substrings** (Medium)
   - Count all palindromic substrings — expand around center
   - O(n²) time

7. **Decode Ways** (Medium)
   - dp[i] = dp[i-1] (if valid single) + dp[i-2] (if valid double)
   - Edge cases: '0' (invalid single), '00' (invalid), leading zeros

8. **Word Break** (Medium)
   - dp[i] = True if any dp[j] and s[j:i] in wordDict
   - O(n² · L) where L = max word length
   - ML connection: tokenization as a word break problem (greedy vs optimal segmentation)

**Dependencies:** DSA-4.1a

#### DSA-4.1d — Sequence DP (`sequence-dp.md`)

**Content requirements:**

9. **Coin Change** (Medium)
   - dp[amount] = min coins to make amount
   - dp[i] = min(dp[i - coin] + 1) for each coin
   - O(amount · coins) time
   - Unbounded knapsack variant

10. **Maximum Product Subarray** (Medium)
    - Track both max and min at each position (negative × negative = positive)
    - O(n) time, O(1) space

11. **Longest Increasing Subsequence** (Medium)
    - DP: O(n²) — dp[i] = LIS ending at i
    - Binary search: O(n log n) — maintain sorted tails array
    - Both approaches shown

12. **Partition Equal Subset Sum** (Medium)
    - 0/1 knapsack: can we select elements summing to total/2?
    - dp[j] = True if sum j is achievable
    - O(n · sum) time

**Dependencies:** DSA-4.1a

---

### DSA-4.2 — 2-D Dynamic Programming

**Task:** Fill in all files under `docs/coding/dsa-patterns/dynamic-programming-2d/`.

#### DSA-4.2a — 2-D DP Index (`index.md`)

**Content requirements:**
- Pattern overview: state depends on two dimensions (two strings, grid, interval)
- Three common types:
  1. **Grid DP:** dp[i][j] = answer for grid position (i,j)
  2. **Two-sequence DP:** dp[i][j] = answer for s1[0..i] and s2[0..j]
  3. **Interval DP:** dp[i][j] = answer for subarray/substring s[i..j]
- Space optimization: if dp[i][j] depends only on dp[i-1][...], use 1D rolling array
- Visualization: draw the DP table, fill direction matters

**Dependencies:** DSA-0.1

#### DSA-4.2b — Grid DP (`grid-dp.md`)

**Content requirements:**

1. **Unique Paths** (Medium)
   - dp[i][j] = dp[i-1][j] + dp[i][j-1]
   - O(m·n) time, O(n) space with 1D rolling
   - Alternative: combinatorics C(m+n-2, m-1)

2. **Longest Increasing Path in a Matrix** (Hard)
   - DFS with memoization (dp[i][j] = longest path starting at (i,j))
   - O(m·n) time (each cell visited once)
   - Alternative: topological sort by value

**Dependencies:** DSA-4.2a

#### DSA-4.2c — Two-Sequence DP (`two-sequence-dp.md`)

**Content requirements:**

3. **Longest Common Subsequence** (Medium)
   - dp[i][j] = LCS of s1[0..i] and s2[0..j]
   - If match: dp[i-1][j-1] + 1; else: max(dp[i-1][j], dp[i][j-1])
   - O(m·n) time
   - ML connection: sequence alignment in bioinformatics, diff algorithms

4. **Edit Distance** (Medium)
   - dp[i][j] = min edits to convert s1[0..i] to s2[0..j]
   - Insert, delete, replace — min of three transitions
   - O(m·n) time
   - ML connection: Levenshtein distance for spelling correction, fuzzy matching

5. **Distinct Subsequences** (Hard)
   - dp[i][j] = number of subsequences of s[0..i] that equal t[0..j]

6. **Interleaving String** (Medium)
   - dp[i][j] = can s1[0..i] and s2[0..j] interleave to form s3[0..i+j]

**Dependencies:** DSA-4.2a

#### DSA-4.2d — Advanced DP (`advanced-dp.md`)

**Content requirements:**

7. **Best Time to Buy and Sell Stock with Cooldown** (Medium)
   - State machine DP: hold, sold, rest states
   - O(n) time, O(1) space

8. **Coin Change II** (Medium)
   - Count combinations (not permutations) — unbounded knapsack
   - dp[i] += dp[i - coin]
   - Key: iterate coins in outer loop (avoids counting permutations)

9. **Target Sum** (Medium)
   - 0/1 knapsack variant: partition into two groups, difference = target
   - dp[j] += dp[j - num]

10. **Burst Balloons** (Hard)
    - Interval DP: dp[i][j] = max coins from bursting balloons i..j
    - Key insight: think about which balloon is burst LAST (not first)
    - O(n³) time

11. **Regular Expression Matching** (Hard)
    - dp[i][j] = does s[0..i] match p[0..j]
    - Handle '.', '*' — '*' can match zero or more of previous char
    - O(m·n) time

**Dependencies:** DSA-4.2a

---

## Phase DSA-5 — Specialized Patterns (Greedy, Intervals, Math, Bits)

> **Goal:** Cover the remaining NeetCode 150 categories that don't fit neatly into the core data structure patterns.

### DSA-5.1 — Greedy

**Task:** Fill in all files under `docs/coding/dsa-patterns/greedy/`.

#### DSA-5.1a — Greedy Index (`index.md`)

**Content requirements:**
- Pattern overview: make locally optimal choice at each step → globally optimal solution
- When greedy works: greedy choice property + optimal substructure
- Proving greedy: exchange argument, show that deviating from greedy can't improve
- Greedy vs DP: greedy = one choice per step (no backtrack), DP = consider all choices
- Common greedy strategies: sort then process, interval scheduling, activity selection
- When greedy fails: examples where greedy gives wrong answer (coin change with arbitrary denominations)

**Dependencies:** DSA-0.1

#### DSA-5.1b — Array Greedy (`array-greedy.md`)

**Content requirements:**

1. **Maximum Subarray** (Medium)
   - Kadane's algorithm: max(nums[i], current_sum + nums[i]) at each step
   - O(n) time, O(1) space
   - ML connection: finding maximum gain/loss segments in time-series

2. **Jump Game** (Medium)
   - Track farthest reachable index
   - O(n) time

3. **Jump Game II** (Medium)
   - BFS-like: track current range and farthest reachable, increment jumps at range boundary
   - O(n) time

4. **Gas Station** (Medium)
   - If total gas >= total cost, solution exists; find start by resetting when tank goes negative
   - O(n) time, single pass

**Dependencies:** DSA-5.1a

#### DSA-5.1c — Interval & String Greedy (`interval-and-string-greedy.md`)

**Content requirements:**

5. **Hand of Straights** (Medium)
   - Sort + greedily form consecutive groups using Counter
   - O(n log n) time

6. **Merge Triplets to Form Target Triplet** (Medium)
   - Greedy: include triplet only if no value exceeds target
   - O(n) time

7. **Partition Labels** (Medium)
   - Track last occurrence of each char, extend partition until current position reaches max last occurrence
   - O(n) time

8. **Valid Parenthesis String** (Medium)
   - Track range [lo, hi] of possible open parentheses count
   - '*' can be '(', ')', or empty — expand range accordingly
   - O(n) time, O(1) space

**Dependencies:** DSA-5.1a

---

### DSA-5.2 — Intervals

**Task:** Fill in all files under `docs/coding/dsa-patterns/intervals/`.

#### DSA-5.2a — Intervals Index (`index.md`)

**Content requirements:**
- Pattern overview: problems involving ranges [start, end]
- Key technique: sort by start time, then process sequentially
- Template: sort + sweep pattern
- Types: merge overlapping, insert into sorted, find conflicts, count concurrent
- ML connection: time-range feature engineering, event overlap detection, scheduling in ML pipelines

**Dependencies:** DSA-0.1

#### DSA-5.2b — Interval Problems (`interval-problems.md`)

**Content requirements:**

1. **Insert Interval** (Medium)
   - Three phases: add intervals before overlap, merge overlapping, add intervals after
   - O(n) time

2. **Merge Intervals** (Medium)
   - Sort by start, extend end if overlapping
   - O(n log n) time
   - ML connection: merging overlapping time windows for feature aggregation

3. **Non-Overlapping Intervals** (Medium)
   - Greedy: sort by end time, count overlaps to remove (activity selection inverse)
   - O(n log n) time

4. **Meeting Rooms** (Easy)
   - Sort by start, check if any overlap
   - O(n log n) time

5. **Meeting Rooms II** (Medium)
   - Min-heap tracking end times, or sweep line with start/end events
   - O(n log n) time
   - Answer: max concurrent meetings = min rooms needed

6. **Minimum Interval to Include Each Query** (Hard)
   - Sort intervals by size, sort queries — sweep with min-heap
   - O((n+q) log n) time

**Dependencies:** DSA-5.2a

---

### DSA-5.3 — Math & Geometry

**Task:** Fill in all files under `docs/coding/dsa-patterns/math-and-geometry/`.

#### DSA-5.3a — Math & Geometry Index (`index.md`)

**Content requirements:**
- Pattern overview: problems requiring mathematical insight rather than standard data structures
- Key techniques: modular arithmetic, matrix manipulation, number theory basics
- When these come up: matrix rotation, spiral traversal, power computation, string multiplication

**Dependencies:** DSA-0.1

#### DSA-5.3b — Math Problems (`math-problems.md`)

**Content requirements:**

1. **Rotate Image** (Medium) — rotate 90° in-place: transpose + reverse rows
2. **Spiral Matrix** (Medium) — track boundaries (top, bottom, left, right), shrink inward
3. **Set Matrix Zeroes** (Medium) — use first row/column as markers, O(1) space
4. **Happy Number** (Easy) — cycle detection with fast/slow pointers on digit sum sequence
5. **Plus One** (Easy) — handle carry propagation
6. **Pow(x, n)** (Medium) — fast exponentiation: x^n = (x^(n/2))² for even n
7. **Multiply Strings** (Medium) — grade-school multiplication, result[i+j+1] += digit_i × digit_j
8. **Detect Squares** (Medium) — hash map of points, enumerate diagonal pairs

For each: concise problem statement, approach, clean solution, complexity.

**Dependencies:** DSA-5.3a

---

### DSA-5.4 — Bit Manipulation

**Task:** Fill in all files under `docs/coding/dsa-patterns/bit-manipulation/`.

#### DSA-5.4a — Bit Manipulation Index (`index.md`)

**Content requirements:**
- Pattern overview: operating on individual bits for O(1) space solutions
- Bit operation cheat sheet:
  - AND `&`: check if bit set, clear bits
  - OR `|`: set bits
  - XOR `^`: toggle bits, find unique (a ^ a = 0, a ^ 0 = a)
  - NOT `~`: flip all bits
  - Left shift `<<`: multiply by 2
  - Right shift `>>`: divide by 2
  - Check bit i: `n & (1 << i)`
  - Set bit i: `n | (1 << i)`
  - Clear bit i: `n & ~(1 << i)`
  - Count set bits: `bin(n).count('1')` or Brian Kernighan's algorithm
- When to use: "single unique element," "count bits," "no extra space," power of 2 checks

**Dependencies:** DSA-0.1

#### DSA-5.4b — Bit Problems (`bit-problems.md`)

**Content requirements:**

1. **Single Number** (Easy) — XOR all elements: duplicates cancel out
2. **Number of 1 Bits** (Easy) — Brian Kernighan's: n & (n-1) clears lowest set bit, count iterations
3. **Counting Bits** (Easy) — dp[i] = dp[i >> 1] + (i & 1)
4. **Reverse Bits** (Easy) — extract last bit, shift result left, shift n right
5. **Missing Number** (Easy) — XOR indices with values, or sum formula
6. **Sum of Two Integers** (Medium) — carry = a & b, sum = a ^ b, repeat with carry shifted left
7. **Reverse Integer** (Medium) — extract digits with mod, check overflow before multiply

For each: concise approach, clean solution, complexity.

**Dependencies:** DSA-5.4a

---

## Phase DSA-6 — Cheat Sheet & Integration

> **Goal:** Create the master cheat sheet and integrate everything.

### DSA-6.1 — Pattern Cheat Sheet

**Task:** Fill in `docs/coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md`.

**Content requirements:**
- Master reference card — all 18 patterns on one page
- For each pattern:
  - One-line description
  - When to use (recognition signals)
  - Template (minimal code)
  - Time/space complexity
  - Representative problem
- Pattern selection flowchart: "Given a problem, which pattern should I try?"
  - Mermaid decision tree:
    ```
    Input is sorted? → Binary Search / Two Pointers
    Find all combinations/permutations? → Backtracking
    Tree/graph structure? → BFS / DFS
    Optimization over subproblems? → DP
    Need O(1) lookup? → Hash Map
    Need min/max efficiently? → Heap
    Contiguous subarray? → Sliding Window
    String prefix matching? → Trie
    Connected components? → Union Find
    Ranges/intervals? → Sort + Sweep
    ```
- NeetCode 150 complete problem list organized by pattern with difficulty tags
- Complexity reference table: all major data structure operations

**Dependencies:** All previous phases.

---

### DSA-6.2 — Section Integration & Cleanup

**Task:** Update `docs/coding/index.md` to reference the new DSA Patterns section. Remove old `dsa-for-ml/` references. Update cross-references in other sections that pointed to old DSA pages.

**Content requirements:**
- Update coding index page: replace "DSA for ML" subsection with "DSA Patterns" subsection
- Update description to reflect comprehensive coverage (18 patterns, 150 problems)
- Update the "Recommended Reading Order" to integrate DSA Patterns
- Update the "Connections to Other Sections" table
- Remove old `docs/coding/dsa-for-ml/` directory and files
- Search all `.md` files for links to `dsa-for-ml/` and update to `dsa-patterns/`
- Update `mkdocs.yml`: remove old nav entries, ensure new nav is complete

**Dependencies:** All previous phases.

---

### DSA-6.3 — Delete Old DSA Files

**Task:** Remove the old `docs/coding/dsa-for-ml/` directory and all its files. This should only be done after DSA-6.2 has updated all references.

**Files to delete:**
- `docs/coding/dsa-for-ml/arrays-strings.md`
- `docs/coding/dsa-for-ml/trees-graphs.md`
- `docs/coding/dsa-for-ml/dynamic-programming.md`
- `docs/coding/dsa-for-ml/sorting-searching.md`
- `docs/coding/dsa-for-ml/common-patterns.md`

**Dependencies:** DSA-6.2

---

## Dependency Graph

```
DSA-0 (Section Restructure & Nav)
  ├── DSA-0.1 Placeholder files ──────── depends on Phase 0 (initial plan)
  └── DSA-0.2 Landing page ─────────── depends on DSA-0.1

DSA-1 (Foundational Patterns — 4 categories, ~16 pages)
  ├── DSA-1.1 Arrays & Hashing ──────── depends on DSA-0.1
  ├── DSA-1.2 Two Pointers ─────────── depends on DSA-0.1
  ├── DSA-1.3 Sliding Window ────────── depends on DSA-0.1
  └── DSA-1.4 Stack ────────────────── depends on DSA-0.1
  All four are parallelizable with each other.

DSA-2 (Core Patterns — 4 categories, ~16 pages)
  ├── DSA-2.1 Binary Search ─────────── depends on DSA-0.1
  ├── DSA-2.2 Linked List ──────────── depends on DSA-0.1
  ├── DSA-2.3 Trees ────────────────── depends on DSA-0.1
  └── DSA-2.4 Heap / Priority Queue ── depends on DSA-0.1
  All four are parallelizable with each other.
  DSA-2 is parallelizable with DSA-1.

DSA-3 (Recursive & Graph Patterns — 4 categories, ~12 pages)
  ├── DSA-3.1 Backtracking ─────────── depends on DSA-0.1
  ├── DSA-3.2 Tries ────────────────── depends on DSA-0.1
  ├── DSA-3.3 Graphs ───────────────── depends on DSA-0.1 (benefits from Trees knowledge)
  └── DSA-3.4 Advanced Graphs ──────── depends on DSA-3.3 (uses Union Find, Dijkstra from Graphs)
  DSA-3.1, DSA-3.2, DSA-3.3 are parallelizable.
  DSA-3.4 must come after DSA-3.3.

DSA-4 (Dynamic Programming — 2 categories, ~8 pages)
  ├── DSA-4.1 1-D DP ───────────────── depends on DSA-0.1
  └── DSA-4.2 2-D DP ───────────────── depends on DSA-4.1 (builds on 1D DP concepts)

DSA-5 (Specialized Patterns — 4 categories, ~8 pages)
  ├── DSA-5.1 Greedy ───────────────── depends on DSA-0.1
  ├── DSA-5.2 Intervals ────────────── depends on DSA-0.1
  ├── DSA-5.3 Math & Geometry ──────── depends on DSA-0.1
  └── DSA-5.4 Bit Manipulation ─────── depends on DSA-0.1
  All four are parallelizable with each other.
  DSA-5 is parallelizable with DSA-1 through DSA-4.

DSA-6 (Cheat Sheet & Integration)
  ├── DSA-6.1 Pattern Cheat Sheet ──── depends on ALL previous phases
  ├── DSA-6.2 Integration & Cleanup ── depends on DSA-6.1
  └── DSA-6.3 Delete Old Files ─────── depends on DSA-6.2
```

---

## Estimated Scope

| Phase | Sub-phases | New Pages | Parallelizable |
|---|---|---|---|
| DSA-0 — Restructure & Nav | 2 | Config + 1 landing page | No (sequential) |
| DSA-1 — Foundational Patterns | 4 categories | ~16 pages | Yes (all 4 categories) |
| DSA-2 — Core Patterns | 4 categories | ~16 pages | Yes (all 4 categories) |
| DSA-3 — Recursive & Graph | 4 categories | ~12 pages | Mostly (3.4 after 3.3) |
| DSA-4 — Dynamic Programming | 2 categories | ~8 pages | 4.2 after 4.1 |
| DSA-5 — Specialized Patterns | 4 categories | ~8 pages | Yes (all 4 categories) |
| DSA-6 — Cheat Sheet & Integration | 3 | ~2 pages + cleanup | Sequential |
| **Total** | **~23 sub-phases** | **~55 new pages** | |

---

## Recommended Implementation Order

For maximum interview prep value:

1. **DSA-0 (Restructure)** — set up the new section
2. **DSA-1 (Arrays, Two Pointers, Sliding Window, Stack)** — most common in interviews, foundational
3. **DSA-2 (Binary Search, Linked List, Trees, Heap)** — core data structures
4. **DSA-4 (Dynamic Programming)** — most tested advanced pattern, benefits from early practice
5. **DSA-3 (Backtracking, Tries, Graphs)** — graph problems are common at FAANG
6. **DSA-5 (Greedy, Intervals, Math, Bits)** — specialized but regularly tested
7. **DSA-6 (Cheat Sheet & Integration)** — final polish

---

## Content Guidelines

Every problem page in this plan should include:

1. **Problem statement** — concise, rewritten (not copied from LeetCode), with clear input/output examples
2. **Approach** — intuition first, then the algorithm step by step
3. **Solution** — clean, idiomatic Python 3 with type hints; no unnecessary comments
4. **Complexity** — time and space, with brief justification
5. **Common mistakes** — what trips people up (off-by-one, edge cases, wrong data structure)
6. **Variations** — follow-up questions interviewers commonly ask
7. **ML connection** — where relevant (not forced), how this pattern appears in ML systems

Code style:
- Use Python 3.10+ syntax (match/case not required, but type hints yes)
- Prefer list comprehensions over map/filter when clearer
- Use `collections.defaultdict`, `collections.Counter`, `heapq`, `collections.deque` — the standard library tools interviewers expect
- No imports beyond standard library
- Functions over classes unless the problem requires a class (like LRU Cache, Trie)

---

## Agent Handoff Checklist

When assigning a sub-phase to a coding agent, provide:

1. This document (for DSA plan context)
2. The main `initial_plan.md` (for overall project context)
3. The specific sub-phase number and description from this document
4. The concept template (`docs/_templates/concept-template.md`) — for index pages
5. The contributing guide (`docs/contributing.md`)
6. The `mkdocs.yml` config file
7. An existing completed pattern page as a reference for style and depth (e.g., `arrays-and-hashing/hash-map-patterns.md` once DSA-1.1 is done)
8. Clear instruction: "Output should be a PR with only the files specified in the sub-phase"
9. Reminder: Every problem must include complexity analysis and common mistakes
10. Reminder: Code should be clean, idiomatic Python 3 — no unnecessary comments
11. Reminder: Include the reusable code template in every index page
12. Reminder: ML connections only where natural — don't force them
