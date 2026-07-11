---
title: Advanced Linked List Problems
tags:
  - coding
  - dsa
  - linked-list
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Advanced Linked List Problems

???+ eli5 "🧸 Explain Like I'm 5"
    Advanced linked list problems involve trickier pointer surgery — cloning a list with extra random pointers, detecting cycles, or reordering nodes without extra memory. The technique almost always involves careful pointer reassignment: store the next pointer before overwriting it, use a dummy head to avoid special cases, and consider interleaving new nodes with old ones to solve the clone problem without a hash map.

## 7. Copy List with Random Pointer (Medium)

**Problem:** Deep copy a linked list where each node has a `next` and `random` pointer.

**Approach 1:** Hash map — map old nodes to new nodes in two passes.

```python
def copy_random_list(head: 'Node | None') -> 'Node | None':
    if not head:
        return None

    old_to_new = {}
    curr = head
    while curr:
        old_to_new[curr] = Node(curr.val)
        curr = curr.next

    curr = head
    while curr:
        old_to_new[curr].next = old_to_new.get(curr.next)
        old_to_new[curr].random = old_to_new.get(curr.random)
        curr = curr.next

    return old_to_new[head]
```

**Time:** O(n) | **Space:** O(n)

**Approach 2:** Interleaving — create new nodes next to old nodes, then extract. O(1) extra space.

---

## 8. Add Two Numbers (Medium)

**Problem:** Two numbers represented as reversed linked lists, return their sum as a reversed list.

```python
def add_two_numbers(l1: ListNode | None, l2: ListNode | None) -> ListNode | None:
    dummy = ListNode(0)
    curr = dummy
    carry = 0
    while l1 or l2 or carry:
        val = carry
        if l1:
            val += l1.val
            l1 = l1.next
        if l2:
            val += l2.val
            l2 = l2.next
        carry, digit = divmod(val, 10)
        curr.next = ListNode(digit)
        curr = curr.next
    return dummy.next
```

**Time:** O(max(m,n)) | **Space:** O(max(m,n))

---

## 9. LRU Cache (Medium)

**Problem:** Design a cache with O(1) `get` and `put` that evicts the least recently used item when full.

**Approach:** Doubly-linked list + hash map. The list maintains usage order (most recent at tail), and the map provides O(1) node access.

```python
class Node:
    def __init__(self, key=0, val=0):
        self.key, self.val = key, val
        self.prev = self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.cap = capacity
        self.cache = {}  # key -> Node
        self.head, self.tail = Node(), Node()  # dummy head/tail
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        node.prev.next = node.next
        node.next.prev = node.prev

    def _add_to_tail(self, node: Node) -> None:
        node.prev = self.tail.prev
        node.next = self.tail
        self.tail.prev.next = node
        self.tail.prev = node

    def get(self, key: int) -> int:
        if key not in self.cache:
            return -1
        node = self.cache[key]
        self._remove(node)
        self._add_to_tail(node)
        return node.val

    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            self._remove(self.cache[key])
        node = Node(key, value)
        self.cache[key] = node
        self._add_to_tail(node)
        if len(self.cache) > self.cap:
            lru = self.head.next
            self._remove(lru)
            del self.cache[lru.key]
```

**Time:** O(1) per operation | **Space:** O(capacity)

**Alternative:** Python's `OrderedDict` provides the same functionality in fewer lines.

**ML connection:** LRU caching in model serving, feature caching, KV cache eviction strategies.

---

## 10. Merge k Sorted Lists (Hard)

**Problem:** Merge `k` sorted linked lists into one sorted list.

**Approach 1:** Min-heap of list heads.

```python
import heapq

def merge_k_lists(lists: list[ListNode | None]) -> ListNode | None:
    dummy = ListNode(0)
    curr = dummy
    heap = []
    for i, node in enumerate(lists):
        if node:
            heapq.heappush(heap, (node.val, i, node))

    while heap:
        val, i, node = heapq.heappop(heap)
        curr.next = node
        curr = curr.next
        if node.next:
            heapq.heappush(heap, (node.next.val, i, node.next))

    return dummy.next
```

**Time:** O(n log k) | **Space:** O(k)

**Approach 2:** Divide and conquer — merge pairs of lists recursively. Same time complexity, O(log k) space.

**ML connection:** Merging sorted prediction lists from ensemble models, combining ranked results from distributed systems.

---

## 11. Reverse Nodes in k-Group (Hard)

**Problem:** Reverse every `k` consecutive nodes. If remaining nodes < k, leave them as-is.

```python
def reverse_k_group(head: ListNode | None, k: int) -> ListNode | None:
    # Check if k nodes remain
    count = 0
    node = head
    while node and count < k:
        node = node.next
        count += 1
    if count < k:
        return head

    # Reverse k nodes
    prev, curr = None, head
    for _ in range(k):
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt

    # Recurse for remaining list
    head.next = reverse_k_group(curr, k)
    return prev
```

**Time:** O(n) | **Space:** O(n/k) recursion stack

**Key technique:** Check if `k` nodes remain before reversing. If not, return the head as-is.
