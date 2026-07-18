---
title: DSA Patterns
tags:
  - coding
  - dsa
  - patterns
  - neetcode
last_reviewed: 2026-07
---

# DSA Patterns — Master 150 Problems Through 18 Patterns

*Curated from [NeetCode 150](https://neetcode.io/practice) + [LeetCode Cheatsheet](https://jwl-7.github.io/leetcode-cheatsheet/) patterns*

## Why Pattern-Based Learning?

Memorizing 150 solutions is futile. Recognizing the **underlying pattern** behind each problem is what lets you solve novel questions under interview pressure. This section organizes the NeetCode 150 into 18 pattern categories, each with reusable code templates, difficulty progression, and ML connections.

**18 pattern categories · 150 curated problems · reusable code templates · ML connections**

```mermaid
flowchart LR
    ROOT["DSA Patterns"]

    subgraph SG0["Fundamentals"]
        N0_0["Arrays & Hashing"]
        N0_1["Two Pointers"]
        N0_2["Sliding Window"]
    end

    subgraph SG1["Core"]
        N1_0["Binary Search"]
        N1_1["Trees"]
        N1_2["Graphs"]
    end

    subgraph SG2["Advanced"]
        N2_0["Dynamic Programming"]
        N2_1["Backtracking"]
        N2_2["Greedy"]
    end

    subgraph SG3["Specialized"]
        N3_0["Intervals"]
        N3_1["Bit Manipulation"]
        N3_2["Math & Geometry"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Pattern Roadmap

```mermaid
graph TD
    subgraph Fundamentals
        AH["Arrays & Hashing"]
        TP[Two Pointers]
        SW[Sliding Window]
        ST[Stack]
    end

    subgraph Core
        BS[Binary Search]
        LL[Linked List]
        TR[Trees]
        HP[Heap / Priority Queue]
    end

    subgraph Recursive
        BT[Backtracking]
        TR2[Tries]
        GR[Graphs]
        AGR[Advanced Graphs]
    end

    subgraph DP
        DP1[1-D Dynamic Programming]
        DP2[2-D Dynamic Programming]
    end

    subgraph Specialized
        GR2[Greedy]
        INT[Intervals]
        MG["Math & Geometry"]
        BIT[Bit Manipulation]
    end

    AH --> TP
    AH --> SW
    AH --> ST
    AH --> BS
    AH --> HP
    TR --> GR
    GR --> AGR
    TR --> DP1
    DP1 --> DP2
    AH --> BT
    AH --> TR2
    SW --> INT

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Quick-Start Guide

### 2-Week Sprint (Interview Next Week)

Focus on the highest-frequency patterns:

1. **Arrays & Hashing** — appears in ~40% of all problems
2. **Two Pointers** — foundation for many optimization problems
3. **Sliding Window** — string and subarray problems
4. **Binary Search** — sorted data and search space reduction
5. **Trees (DFS/BFS)** — almost every company tests these

### 4-Week Preparation

Add to the 2-week plan:

6. **Stack** — monotonic stack is a common interview pattern
7. **Linked List** — pointer manipulation fundamentals
8. **Heap / Priority Queue** — top-K and streaming problems
9. **Graphs** — BFS/DFS on grids and adjacency lists
10. **1-D Dynamic Programming** — classic optimization problems

### 8-Week Deep Dive

Complete all 18 patterns with the remaining categories:

11. **Backtracking** — combinatorial search
12. **Tries** — prefix-based problems
13. **Advanced Graphs** — Dijkstra, MST
14. **2-D Dynamic Programming** — sequence alignment, grid optimization
15. **Greedy** — locally optimal strategies
16. **Intervals** — scheduling and overlap problems
17. **Math & Geometry** — matrix manipulation, number theory
18. **Bit Manipulation** — O(1) space tricks

## Self-Assessment

For each pattern:

1. Try the first **Easy** problem cold (no template, no hints)
2. Read the pattern template
3. Solve all **Medium** problems using the template
4. Attempt the **Hard** problems — if stuck, study the approach then retry

## NeetCode 150 Progress Tracker

Your progress is saved locally in your browser.

<div id="dsa-progress-tracker"></div>

<script>
(function() {
    const STORAGE_KEY = 'dsa-patterns-progress';
    const patterns = [
        { id: 'arrays-hashing', name: 'Arrays & Hashing', problems: ['Contains Duplicate', 'Valid Anagram', 'Two Sum', 'Group Anagrams', 'Top K Frequent Elements', 'Product of Array Except Self', 'Encode and Decode Strings', 'Valid Sudoku', 'Longest Consecutive Sequence'] },
        { id: 'two-pointers', name: 'Two Pointers', problems: ['Valid Palindrome', 'Two Sum II', '3Sum', 'Container With Most Water', 'Trapping Rain Water'] },
        { id: 'sliding-window', name: 'Sliding Window', problems: ['Best Time to Buy/Sell Stock', 'Longest Substring Without Repeating', 'Longest Repeating Character Replacement', 'Permutation in String', 'Minimum Window Substring', 'Sliding Window Maximum'] },
        { id: 'stack', name: 'Stack', problems: ['Valid Parentheses', 'Min Stack', 'Evaluate RPN', 'Generate Parentheses', 'Daily Temperatures', 'Car Fleet', 'Largest Rectangle in Histogram'] },
        { id: 'binary-search', name: 'Binary Search', problems: ['Binary Search', 'Search a 2D Matrix', 'Koko Eating Bananas', 'Find Min in Rotated Sorted', 'Search in Rotated Sorted', 'Time Based Key-Value Store', 'Median of Two Sorted Arrays'] },
        { id: 'linked-list', name: 'Linked List', problems: ['Reverse Linked List', 'Merge Two Sorted Lists', 'Reorder List', 'Remove Nth From End', 'Linked List Cycle', 'Find Duplicate Number', 'Copy List with Random Pointer', 'Add Two Numbers', 'LRU Cache', 'Merge K Sorted Lists', 'Reverse Nodes in K-Group'] },
        { id: 'trees', name: 'Trees', problems: ['Invert Binary Tree', 'Maximum Depth', 'Diameter', 'Balanced Binary Tree', 'Same Tree', 'Subtree of Another Tree', 'Level Order Traversal', 'Right Side View', 'Count Good Nodes', 'LCA of BST', 'Validate BST', 'Kth Smallest in BST', 'Construct from Preorder/Inorder', 'Max Path Sum', 'Serialize/Deserialize'] },
        { id: 'heap', name: 'Heap / Priority Queue', problems: ['Kth Largest in Stream', 'Last Stone Weight', 'K Closest Points', 'Kth Largest in Array', 'Task Scheduler', 'Design Twitter', 'Find Median from Data Stream'] },
        { id: 'backtracking', name: 'Backtracking', problems: ['Subsets', 'Subsets II', 'Combination Sum', 'Combination Sum II', 'Permutations', 'Word Search', 'Palindrome Partitioning', 'Letter Combinations', 'N-Queens'] },
        { id: 'tries', name: 'Tries', problems: ['Implement Trie', 'Design Add/Search Words', 'Word Search II'] },
        { id: 'graphs', name: 'Graphs', problems: ['Number of Islands', 'Max Area of Island', 'Rotting Oranges', 'Pacific Atlantic Water Flow', 'Surrounded Regions', 'Clone Graph', 'Walls and Gates', 'Word Ladder', 'Course Schedule', 'Course Schedule II', 'Graph Valid Tree', 'Number of Connected Components', 'Redundant Connection'] },
        { id: 'advanced-graphs', name: 'Advanced Graphs', problems: ['Network Delay Time', 'Cheapest Flights K Stops', 'Swim in Rising Water', 'Min Cost Connect Points', 'Reconstruct Itinerary', 'Alien Dictionary'] },
        { id: 'dp-1d', name: '1-D Dynamic Programming', problems: ['Climbing Stairs', 'Min Cost Climbing Stairs', 'House Robber', 'House Robber II', 'Longest Palindromic Substring', 'Palindromic Substrings', 'Decode Ways', 'Word Break', 'Coin Change', 'Max Product Subarray', 'Longest Increasing Subsequence', 'Partition Equal Subset Sum'] },
        { id: 'dp-2d', name: '2-D Dynamic Programming', problems: ['Unique Paths', 'Longest Increasing Path', 'LCS', 'Edit Distance', 'Distinct Subsequences', 'Interleaving String', 'Buy/Sell Stock Cooldown', 'Coin Change II', 'Target Sum', 'Burst Balloons', 'Regular Expression Matching'] },
        { id: 'greedy', name: 'Greedy', problems: ['Maximum Subarray', 'Jump Game', 'Jump Game II', 'Gas Station', 'Hand of Straights', 'Merge Triplets', 'Partition Labels', 'Valid Parenthesis String'] },
        { id: 'intervals', name: 'Intervals', problems: ['Insert Interval', 'Merge Intervals', 'Non-Overlapping Intervals', 'Meeting Rooms', 'Meeting Rooms II', 'Min Interval Include Query'] },
        { id: 'math-geometry', name: 'Math & Geometry', problems: ['Rotate Image', 'Spiral Matrix', 'Set Matrix Zeroes', 'Happy Number', 'Plus One', 'Pow(x,n)', 'Multiply Strings', 'Detect Squares'] },
        { id: 'bit-manipulation', name: 'Bit Manipulation', problems: ['Single Number', 'Number of 1 Bits', 'Counting Bits', 'Reverse Bits', 'Missing Number', 'Sum of Two Integers', 'Reverse Integer'] }
    ];

    function load() {
        try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}'); } catch { return {}; }
    }
    function save(state) {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    }

    const state = load();
    const container = document.getElementById('dsa-progress-tracker');
    let totalDone = 0, totalProblems = 0;

    let html = '<div class="dsa-tracker">';
    patterns.forEach(p => {
        const done = p.problems.filter(pr => state[pr]).length;
        totalDone += done;
        totalProblems += p.problems.length;
        const pct = p.problems.length ? Math.round(100 * done / p.problems.length) : 0;
        html += `<details class="dsa-category"><summary><strong>${p.name}</strong> — ${done}/${p.problems.length} (${pct}%)</summary><ul>`;
        p.problems.forEach(pr => {
            const checked = state[pr] ? 'checked' : '';
            html += `<li><label><input type="checkbox" ${checked} data-problem="${pr}"> ${pr}</label></li>`;
        });
        html += '</ul></details>';
    });
    html += '</div>';
    html += `<p><strong>Total: ${totalDone}/${totalProblems} problems completed (${totalProblems ? Math.round(100 * totalDone / totalProblems) : 0}%)</strong></p>`;

    container.innerHTML = html;

    container.addEventListener('change', e => {
        if (e.target.type === 'checkbox') {
            const s = load();
            if (e.target.checked) s[e.target.dataset.problem] = true;
            else delete s[e.target.dataset.problem];
            save(s);
        }
    });
})();
</script>

## Connections to Other Sections

| Section | How DSA Patterns Connect |
|---|---|
| [Implement from Scratch](../implement-from-scratch/linear-regression.md) | Implementing ML algorithms from scratch requires strong DSA fundamentals |
| [ML System Design](../../ml-system-design/design-framework.md) | System design interviews often have a coding round — DSA patterns help |
| [Python for ML](../python-for-ml/numpy-essentials.md) | Python standard library tools (`heapq`, `collections`, `bisect`) power these solutions |
| [SQL for ML](../sql-for-ml/window-functions.md) | Window functions are sliding windows over ordered data |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is pattern-based learning more effective than solving random LeetCode problems?", "options": ["Patterns are easier to memorize", "Patterns help you recognize problem structures and apply proven solution templates, reducing a vast problem space to ~15 core patterns that cover 80% of interview questions", "Random solving is faster", "Patterns are only for beginners"], "correct": 1, "explanation": "Pattern-based learning is effective because: (1) it reduces 2000+ LeetCode problems to ~15 core patterns (sliding window, two pointers, BFS/DFS, DP, etc.), making the space learnable, (2) you learn to recognize problem structures (Two sum is hash map pattern, Meeting rooms is interval pattern) and apply templates, (3) once you know a pattern deeply, you can solve variants quickly (if you master sliding window, you can solve 30+ problems using the same template), and (4) it builds transferable intuition - in interviews, you think What pattern is this? not How do I solve this from scratch?. Random solving does not build this structured thinking."}, {"question": "What is the recommended progression for learning DSA patterns?", "options": ["Start with the hardest patterns", "Start with fundamental patterns (arrays/hashing, two pointers, sliding window) that build intuition, then progress to structural patterns (trees, graphs), then advanced patterns (DP, backtracking) that require strong foundations", "Learn all patterns simultaneously", "Skip easy patterns and focus only on hard ones"], "correct": 1, "explanation": "The recommended progression follows dependency order: (1) fundamental patterns first - arrays/hashing, two pointers, sliding window build core algorithmic intuition and are used in 40% of problems, (2) structural patterns next - linked lists, stacks, trees, graphs require understanding data structures before algorithms, (3) advanced patterns last - DP and backtracking build on all prior patterns and require strong problem decomposition skills. Trying to learn DP before mastering two pointers is like learning calculus before algebra - you lack the foundations. Follow the dependency graph in the index."}]'></div>
