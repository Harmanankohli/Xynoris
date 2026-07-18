---
title: Advanced Heap Problems
tags:
  - coding
  - dsa
  - heap
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Advanced Heap Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Advanced heap problems use a priority queue as the core data structure for simulation or scheduling. A heap is like a bucket where the lightest (or heaviest) ball always floats to the top. "Task Scheduler" simulates a CPU: at each time unit, the heap pops the most frequent remaining task, runs it, and cools it down. These problems track multiple competing priorities at once — the heap handles the "always process the most urgent thing next" logic automatically.

## Algorithm Flow

```mermaid
flowchart TD
    Tasks["Task Frequencies"] --> Heap["Max-Heap"]
    Heap --> Schedule["Pop Most Frequent"]
    Schedule --> Execute["Execute Task"]
    Execute --> Cooldown["Add to Cooldown Queue"]
    Cooldown --> Check{"Cooldown Ready?"}
    Check -->|Yes| RePush["Push Back to Heap"]
    Check -->|No| Schedule
    RePush --> Time["Increment Time"]
    Time --> Heap

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 5. Task Scheduler (Medium)

**Problem:** Given tasks and cooldown `n`, find the minimum time to complete all tasks (same task must have at least `n` units between executions).

**Approach:** Greedy + max-heap. Always schedule the most frequent task.

```python
from collections import Counter
import heapq

def least_interval(tasks: list[str], n: int) -> int:
    count = Counter(tasks)
    max_heap = [-c for c in count.values()]
    heapq.heapify(max_heap)

    time = 0
    while max_heap:
        temp = []
        cycle = n + 1
        while cycle > 0 and max_heap:
            cnt = -heapq.heappop(max_heap)
            if cnt > 1:
                temp.append(-(cnt - 1))
            cycle -= 1
            time += 1
        for item in temp:
            heapq.heappush(max_heap, item)
        if max_heap:
            time += cycle  # idle time

    return time
```

**Time:** O(n) where n = total tasks | **Space:** O(1) — at most 26 task types

**Key insight:** The bottleneck is the most frequent task. Idle slots = `(max_freq - 1) * (cooldown - count_of_max_freq_tasks + 1)`.

---

## 6. Design Twitter (Medium)

**Problem:** Design a simplified Twitter with `postTweet`, `getNewsFeed`, `follow`, `unfollow`.

**Approach:** OOP design + merge k sorted lists (recent tweets from followees using a heap).

```python
import heapq
from collections import defaultdict

class Twitter:
    def __init__(self):
        self.time = 0
        self.tweets = defaultdict(list)     # userId -> [(time, tweetId)]
        self.following = defaultdict(set)    # userId -> set of followees

    def post_tweet(self, userId: int, tweetId: int) -> None:
        self.tweets[userId].append((self.time, tweetId))
        self.time -= 1  # min-heap: earlier time = more recent

    def get_news_feed(self, userId: int) -> list[int]:
        candidates = self.tweets[userId][-10:]  # last 10 tweets
        for followee in self.following[userId]:
            candidates.extend(self.tweets[followee][-10:])
        heapq.heapify(candidates)
        feed = []
        while candidates and len(feed) < 10:
            _, tweetId = heapq.heappop(candidates)
            feed.append(tweetId)
        return feed

    def follow(self, followerId: int, followeeId: int) -> None:
        if followerId != followeeId:
            self.following[followerId].add(followeeId)

    def unfollow(self, followerId: int, followeeId: int) -> None:
        self.following[followerId].discard(followeeId)
```

**Time:** O(k log f) for `getNewsFeed` where f = followees

---

## 7. Find Median from Data Stream (Hard)

**Problem:** Design a data structure that supports adding numbers and finding the median.

**Approach:** Two heaps — max-heap for the lower half, min-heap for the upper half. Balance so they differ by at most 1.

```python
import heapq

class MedianFinder:
    def __init__(self):
        self.lo = []  # max-heap (negated) for lower half
        self.hi = []  # min-heap for upper half

    def add_num(self, num: int) -> None:
        heapq.heappush(self.lo, -num)
        # Ensure max of lo <= min of hi
        heapq.heappush(self.hi, -heapq.heappop(self.lo))
        # Balance sizes: lo can have at most 1 more than hi
        if len(self.hi) > len(self.lo):
            heapq.heappush(self.lo, -heapq.heappop(self.hi))

    def find_median(self) -> float:
        if len(self.lo) > len(self.hi):
            return -self.lo[0]
        return (-self.lo[0] + self.hi[0]) / 2
```

**Time:** O(log n) per add, O(1) per find | **Space:** O(n)

**Key technique:** The max-heap (lower half) contains the smaller elements, the min-heap (upper half) contains the larger elements. The median is always at the tops of the two heaps.

**ML connection:** Streaming median for real-time feature normalization, online statistics for anomaly detection.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How do you use two heaps to track the median of a data stream in O(1) time?", "options": ["It is impossible", "Maintain a max-heap for the lower half and a min-heap for the upper half, balancing sizes - the median is either the max-heap root (odd count) or average of both roots (even count)", "Use a single heap", "Sort the entire stream every time"], "correct": 1, "explanation": "Two-heap median tracking: (1) max-heap stores the smaller half of numbers (root is the largest of the small numbers), (2) min-heap stores the larger half (root is the smallest of the large numbers), (3) balance heaps so sizes differ by at most 1, (4) median is the middle element - if odd count, the root of the larger heap; if even count, average of both roots. Insert is O(log n) (add to heap, rebalance), median query is O(1). This beats O(n log n) full sort per insertion. The key: heaps give you access to the middle elements efficiently by splitting the data."}]'></div>

<div class="flashcard-deck" data-deck-id="advanced-heap" data-cards='[
  {"front": "When should you use a heap for scheduling problems?", "back": "Use a max-heap when you always need to process the most frequent or highest-priority item next. Combine with a cooldown queue to handle items that cannot be processed consecutively."},
  {"front": "What is the two-heap pattern for streaming median?", "back": "Use a max-heap for the lower half and a min-heap for the upper half. Balance sizes to differ by at most 1. The median is the max-heap root (odd count) or average of both roots (even count)."},
  {"front": "How do you merge k sorted lists using a heap?", "back": "Push the head of each list into a min-heap. Repeatedly pop the smallest, add it to the result, and push the next node from that list. O(n log k) time where n is total elements."},
  {"front": "What is the heap approach for simulation problems like Task Scheduler?", "back": "Use a max-heap of task frequencies. In each cycle, pop the most frequent task, execute it, push it into a cooldown queue. After cooldown, push it back. Always process the highest-priority remaining task."},
  {"front": "How do you handle stale entries in a heap without O(n) removal?", "back": "Mark stale entries as deleted and skip them when popped. Push new entries for updates and ignore old ones. This avoids the cost of finding and removing specific elements from the heap."}
]'></div>
