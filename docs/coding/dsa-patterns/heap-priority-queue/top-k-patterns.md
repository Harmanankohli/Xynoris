---
title: Top-K Patterns
tags:
  - coding
  - dsa
  - heap
  - top-k
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Top-K Patterns

???+ eli5 "🧸 Explain Like I'm 5"
    Finding the top-K elements would naively require sorting everything — O(n log n). A heap shortcut: maintain a bucket of only K items. When a new number arrives, compare it to the smallest in the bucket. If it's bigger, swap them out. The bucket always holds the K largest numbers seen so far, and you never need to sort the whole list. This runs in O(n log k) — much faster when k is small.

## Algorithm Flow

```mermaid
flowchart TD
    Stream["Data Stream"] --> Heap["Min-Heap of Size k"]
    Heap --> Cmp{"New Val > Heap[0]?"}
    Cmp -->|Yes| Pop["Pop Smallest"]
    Pop --> Push["Push New Value"]
    Cmp -->|No| Skip["Skip"]
    Push --> Top["Heap[0] = kth Largest"]
    Skip --> Top

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Kth Largest Element in a Stream (Easy)

**Problem:** Design a class that finds the kth largest element in a stream.

**Approach:** Min-heap of size k. The top of the heap is the kth largest.

```python
import heapq

class KthLargest:
    def __init__(self, k: int, nums: list[int]):
        self.k = k
        self.heap = nums
        heapq.heapify(self.heap)
        while len(self.heap) > k:
            heapq.heappop(self.heap)

    def add(self, val: int) -> int:
        heapq.heappush(self.heap, val)
        if len(self.heap) > self.k:
            heapq.heappop(self.heap)
        return self.heap[0]
```

**Time:** O(n log k) init, O(log k) per add | **Space:** O(k)

**Key insight:** A min-heap of size k keeps the k largest elements. The smallest of these (heap top) is the kth largest overall.

---

## 2. Last Stone Weight (Easy)

**Problem:** Repeatedly smash the two heaviest stones. If they differ, the difference remains. Return the last stone's weight (or 0).

**Approach:** Max-heap (negate values in Python's min-heap).

```python
import heapq

def last_stone_weight(stones: list[int]) -> int:
    heap = [-s for s in stones]
    heapq.heapify(heap)
    while len(heap) > 1:
        y = -heapq.heappop(heap)
        x = -heapq.heappop(heap)
        if y != x:
            heapq.heappush(heap, -(y - x))
    return -heap[0] if heap else 0
```

**Time:** O(n log n) | **Space:** O(n)

---

## 3. K Closest Points to Origin (Medium)

**Problem:** Find the k points closest to the origin.

**Approach 1:** Max-heap of size k.

```python
import heapq

def k_closest(points: list[list[int]], k: int) -> list[list[int]]:
    heap = [(-(x*x + y*y), x, y) for x, y in points[:k]]
    heapq.heapify(heap)
    for x, y in points[k:]:
        dist = -(x*x + y*y)
        if dist > heap[0][0]:
            heapq.heapreplace(heap, (dist, x, y))
    return [[x, y] for _, x, y in heap]
```

**Approach 2:** Quickselect — O(n) average.

**ML connection:** K-nearest neighbors, finding closest embeddings in vector search.

---

## 4. Kth Largest Element in an Array (Medium)

**Problem:** Find the kth largest element without fully sorting.

**Approach 1:** Min-heap of size k → O(n log k)

```python
import heapq

def find_kth_largest(nums: list[int], k: int) -> int:
    return heapq.nlargest(k, nums)[-1]
```

**Approach 2:** Quickselect → O(n) average

```python
import random

def find_kth_largest_qs(nums: list[int], k: int) -> int:
    target = len(nums) - k

    def quickselect(left, right):
        pivot = random.randint(left, right)
        nums[pivot], nums[right] = nums[right], nums[pivot]
        store = left
        for i in range(left, right):
            if nums[i] <= nums[right]:
                nums[store], nums[i] = nums[i], nums[store]
                store += 1
        nums[store], nums[right] = nums[right], nums[store]

        if store == target:
            return nums[store]
        elif store < target:
            return quickselect(store + 1, right)
        else:
            return quickselect(left, store - 1)

    return quickselect(0, len(nums) - 1)
```

**Trade-offs:** Heap is O(n log k) guaranteed. Quickselect is O(n) average but O(n²) worst case. In interviews, both are acceptable.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why use a min-heap of size k to find the k largest elements (seems counterintuitive)?", "options": ["It is a trick question", "A min-heap of size k maintains the k largest seen so far - when heap size exceeds k, remove the smallest (heap root), ensuring only the k largest remain", "Max-heap is always correct for k largest", "It does not work"], "correct": 1, "explanation": "The min-heap trick for k largest: (1) maintain a min-heap of size k as you iterate, (2) when you encounter an element larger than the heap&#39;s minimum (root), the current min is no longer in the top k - remove it and add the new element, (3) after processing all n elements, the heap contains exactly the k largest, (4) time O(n log k) vs O(n log n) for full sort. Why min-heap not max-heap? The heap&#39;s minimum is the threshold - elements smaller than this threshold are not in top k. For k smallest, reverse the logic and use max-heap of size k. The heap size k is the constraint, the heap type determines the threshold."}]'></div>

<div class="flashcard-deck" data-deck-id="top-k-patterns" data-cards='[
  {"front": "How does a min-heap of size k find the k largest elements?", "back": "Maintain a min-heap of size k. When a new element is larger than the root (the smallest in the heap), pop the root and push the new element. After processing all elements, the heap contains the k largest, with the root being the kth largest."},
  {"front": "When should you use quickselect instead of a heap for top-k?", "back": "Quickselect gives O(n) average time vs O(n log k) for heap, but has O(n^2) worst case. Use quickselect when you need a single kth element from a static array. Use heap for streams or guaranteed performance."},
  {"front": "How do you find the k closest points to origin using a heap?", "back": "Use a max-heap of size k keyed by squared distance. When a new point is closer than the farthest in the heap (root), pop the root and push the new point. The heap contains the k closest points."},
  {"front": "How does the heap approach work for the last stone weight problem?", "back": "Push all weights into a max-heap. Repeatedly pop the two heaviest stones. If they differ, push back the difference. The heap automatically provides access to the two largest elements each iteration."},
  {"front": "What is the general approach for maintaining top-k elements from a stream?", "back": "Use a min-heap for k largest (root is the threshold) or a max-heap for k smallest (root is the threshold). For each new element, compare to the root: if it should replace the root, pop and push. Heap size stays at k, giving O(log k) per insertion."}
]'></div>
