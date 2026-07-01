---
title: Common Patterns for ML Interviews
tags:
  - coding
  - dsa
  - patterns
  - "difficulty: intermediate"
---

# Common Patterns for ML Interviews

This page catalogs recurring algorithmic patterns that appear in ML interviews. Recognizing these patterns lets you quickly map unfamiliar problems to known solutions.

## Pattern 1: Two Pointers

Two pointers traverse a structure from different positions, converging or diverging. This eliminates nested loops and reduces O(n²) to O(n).

**When to use:** Sorted arrays, linked lists, palindrome checks, partitioning.

**Template:**
```python
def two_pointers(arr):
    left, right = 0, len(arr) - 1
    while left < right:
        # Process based on condition
        if condition(arr[left], arr[right]):
            left += 1
        else:
            right -= 1
```

**ML Applications:**
- Merging sorted prediction lists from ensemble models
- Partitioning feature arrays by threshold (like quicksort partition)
- Finding pairs of features with target correlation

**Example: Container With Most Water**
```python
def max_area(heights: list[int]) -> int:
    left, right = 0, len(heights) - 1
    max_water = 0
    while left < right:
        water = min(heights[left], heights[right]) * (right - left)
        max_water = max(max_water, water)
        if heights[left] < heights[right]:
            left += 1
        else:
            right -= 1
    return max_water
```

## Pattern 2: Sliding Window

A window of variable or fixed size slides over the data, maintaining a running aggregate. This avoids recomputation for each position.

**When to use:** Contiguous subarrays, substring problems, fixed-size windows, variable-size windows.

**Template:**
```python
def sliding_window(arr, k):
    window_sum = sum(arr[:k])
    max_val = window_sum
    for i in range(k, len(arr)):
        window_sum += arr[i] - arr[i - k]
        max_val = max(max_val, window_sum)
    return max_val
```

**ML Applications:**
- Computing rolling statistics (mean, variance) over training batches
- Finding optimal context windows in NLP
- Monitoring loss trends over sliding time windows

**Example: Minimum Window Substring**
```python
from collections import Counter

def min_window(s: str, t: str) -> str:
    need = Counter(t)
    missing = len(t)
    left = 0
    best_start, best_len = 0, float("inf")
    for right, ch in enumerate(s):
        if need[ch] > 0:
            missing -= 1
        need[ch] -= 1
        while missing == 0:
            if right - left + 1 < best_len:
                best_start, best_len = left, right - left + 1
            need[s[left]] += 1
            if need[s[left]] > 0:
                missing += 1
            left += 1
    return s[best_start:best_start + best_len] if best_len != float("inf") else ""
```

## Pattern 3: Hash Map / Counter

Hash maps provide O(1) lookup and counting. They are the default tool for frequency analysis, deduplication, and caching.

**When to use:** Counting occurrences, finding duplicates, grouping, memoization.

**ML Applications:**
- Token frequency counting in NLP pipelines
- Feature hashing for high-dimensional sparse features
- Caching repeated computations in inference

**Example: Top K Frequent Elements**
```python
from collections import Counter
import heapq

def top_k_frequent(nums: list[int], k: int) -> list[int]:
    count = Counter(nums)
    return heapq.nlargest(k, count.keys(), key=count.get)
```

**Time:** O(n log k) | **Space:** O(n)

## Pattern 4: Divide and Conquer

Break a problem into independent subproblems, solve each, and combine. This is the basis of efficient sorting, search, and many tree algorithms.

**When to use:** Problems that split naturally, independent subproblems, recursive structure.

**Template:**
```python
def divide_conquer(arr, left, right):
    if left >= right:
        return base_case
    mid = (left + right) // 2
    left_result = divide_conquer(arr, left, mid)
    right_result = divide_conquer(arr, mid + 1, right)
    return combine(left_result, right_result)
```

**ML Applications:**
- Building balanced decision trees
- Parallel computation in distributed training
- Efficient nearest-neighbor search (KD-trees)

**Example: Maximum Subarray (Divide and Conquer)**
```python
def max_subarray_dc(nums: list[int]) -> int:
    def helper(left, right):
        if left == right:
            return nums[left]
        mid = (left + right) // 2
        left_max = helper(left, mid)
        right_max = helper(mid + 1, right)
        cross_max = max_crossing(left, mid, right)
        return max(left_max, right_max, cross_max)

    def max_crossing(left, mid, right):
        left_sum = float("-inf")
        curr = 0
        for i in range(mid, left - 1, -1):
            curr += nums[i]
            left_sum = max(left_sum, curr)
        right_sum = float("-inf")
        curr = 0
        for i in range(mid + 1, right + 1):
            curr += nums[i]
            right_sum = max(right_sum, curr)
        return left_sum + right_sum

    return helper(0, len(nums) - 1)
```

## Pattern 5: BFS / DFS on Graphs

Graph traversal is fundamental to exploring state spaces, computing connected components, and processing tree-structured models.

**When to use:** Shortest path (BFS), cycle detection (DFS), topological sort (DFS), level-order processing (BFS).

**BFS Template:**
```python
from collections import deque

def bfs(graph, start):
    visited = {start}
    queue = deque([start])
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return order
```

**DFS Template:**
```python
def dfs(graph, start, visited=None):
    if visited is None:
        visited = set()
    visited.add(start)
    for neighbor in graph[start]:
        if neighbor not in visited:
            dfs(graph, neighbor, visited)
    return visited
```

**ML Applications:**
- BFS: Layer-wise processing in neural networks, shortest path in RL
- DFS: Computation graph validation, dependency resolution, backtracking in search

## Pattern 6: Heap / Priority Queue

Heaps maintain a partially ordered structure, giving O(log n) insert and O(1) peek-min/max. Essential for streaming top-K and scheduling.

**When to use:** Top-K problems, streaming data, scheduling, merge K sorted lists.

**Template:**
```python
import heapq

def top_k_stream(stream, k):
    heap = []
    for val in stream:
        if len(heap) < k:
            heapq.heappush(heap, val)
        elif val > heap[0]:
            heapq.heapreplace(heap, val)
    return heap
```

**ML Applications:**
- Maintaining top-K candidates in beam search
- Streaming median computation for feature normalization
- Priority-based sampling in experience replay

**Example: Merge K Sorted Lists**
```python
import heapq

def merge_k_sorted(lists: list[list[int]]) -> list[int]:
    heap = []
    for i, lst in enumerate(lists):
        if lst:
            heapq.heappush(heap, (lst[0], i, 0))
    result = []
    while heap:
        val, list_idx, elem_idx = heapq.heappop(heap)
        result.append(val)
        if elem_idx + 1 < len(lists[list_idx]):
            next_val = lists[list_idx][elem_idx + 1]
            heapq.heappush(heap, (next_val, list_idx, elem_idx + 1))
    return result
```

## Pattern 7: Union-Find (Disjoint Set Union)

Union-Find tracks connected components with near-constant-time operations. Essential for clustering and graph connectivity.

**When to use:** Connected components, cycle detection in undirected graphs, clustering.

**Template:**
```python
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        return True
```

**ML Applications:**
- Clustering data points by similarity threshold
- Detecting cycles in feature dependency graphs
- Efficient set operations in graph neural networks

## Pattern 8: Monotonic Stack / Queue

A stack or queue that maintains elements in monotonic order. Useful for next-greater/smaller element problems.

**When to use:** Next greater element, stock span, histogram problems, sliding window maximum.

**Template:**
```python
def next_greater(nums):
    n = len(nums)
    result = [-1] * n
    stack = []
    for i in range(n):
        while stack and nums[stack[-1]] < nums[i]:
            result[stack.pop()] = nums[i]
        stack.append(i)
    return result
```

**ML Applications:**
- Finding next higher-confidence prediction in sequence
- Computing spans of activation patterns
- Efficient windowed aggregations in time-series models

## Pattern 9: Backtracking

Systematic exploration of all possibilities with pruning. Essential for combinatorial problems and search in model architecture space.

**When to use:** Permutations, combinations, subsets, constraint satisfaction.

**Template:**
```python
def backtrack(candidates, path, result):
    if is_solution(path):
        result.append(path[:])
        return
    for candidate in candidates:
        if is_valid(candidate, path):
            path.append(candidate)
            backtrack(remaining(candidates, candidate), path, result)
            path.pop()
```

**ML Applications:**
- Feature subset selection with constraints
- Hyperparameter grid search with pruning
- Generating diverse predictions in ensemble methods

## Pattern Recognition Guide

| Clue in Problem | Likely Pattern |
|---|---|
| "Contiguous subarray" | Sliding window or Kadane's |
| "Top K" | Heap or quickselect |
| "Sorted array" | Binary search or two pointers |
| "All combinations" | Backtracking |
| "Connected components" | Union-Find or BFS/DFS |
| "Next greater element" | Monotonic stack |
| "Shortest path (unweighted)" | BFS |
| "Optimal substructure" | Dynamic programming |
| "Frequency counting" | Hash map |
| "Merge K sorted" | Heap |
| "Minimum/maximum window" | Sliding window |
| "Grid traversal" | BFS/DFS |

## Interview Strategy

1. **Identify the pattern first.** Read the problem, map it to one or two patterns, then code.
2. **State the pattern explicitly.** Tell the interviewer "this looks like a sliding window problem." It shows structured thinking.
3. **Start with brute force.** State the naive O(n²) or O(2^n) solution, then optimize using the pattern.
4. **Combine patterns.** Many problems require two patterns: hash map + sliding window, heap + BFS, etc.
5. **Practice pattern transitions.** If one pattern doesn't work, quickly pivot to another. This flexibility impresses interviewers.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What is the primary benefit of the two-pointer technique?","options":["It reduces space complexity to O(1)","It eliminates nested loops, reducing O(n²) to O(n)","It works only on sorted arrays","It eliminates the need for extra data structures"],"correct":1,"explanation":"Two pointers traverse from different positions and converge or diverge, eliminating the need for a nested loop. This reduces time complexity from O(n²) to O(n) for problems like pair finding and partitioning."},{"question":"In the Union-Find data structure, what does path compression do?","options":["It sorts the parent array","It flattens the tree structure during find operations for near-constant time lookups","It merges smaller trees into larger ones","It prevents cycles in the graph"],"correct":1,"explanation":"Path compression makes every node on the find path point directly to the root. Combined with union by rank, this gives amortized near-O(1) (inverse Ackermann) time per operation."},{"question":"Which pattern is most appropriate for the problem clue 'next greater element'?","options":["Sliding window","Binary search","Monotonic stack","BFS"],"correct":2,"explanation":"A monotonic stack maintains elements in decreasing order. When a larger element is encountered, it pops smaller elements and assigns the current element as their 'next greater,' solving the problem in O(n)."},{"question":"What is the time complexity of the Merge K Sorted Lists solution using a heap?","options":["O(nk)","O(n log k)","O(n log n)","O(nk log k)"],"correct":1,"explanation":"With k lists and n total elements, each heap operation is O(log k). Since we do n heap operations total, the time complexity is O(n log k)."},{"question":"When should you choose BFS over DFS for graph traversal?","options":["When detecting cycles","When finding shortest path in unweighted graphs","When performing topological sort","When space is a primary concern"],"correct":1,"explanation":"BFS explores nodes level by level, guaranteeing the shortest path in unweighted graphs. DFS is better for cycle detection, topological sort, and when memory is constrained (uses O(h) vs O(w) space)."}]'></div>
<script src="../../../assets/javascripts/quiz.js"></script>
