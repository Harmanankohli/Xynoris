---
title: Arrays & Strings for ML Interviews
tags:
  - coding
  - dsa
  - arrays
  - "difficulty: intermediate"
---

# Arrays & Strings for ML Interviews

Arrays and strings are the most frequently tested data structures in ML interviews. Unlike generic coding interviews, ML-specific questions emphasize numerical computation, tensor manipulation, and data pipeline operations.

## Core Concepts

### Array Fundamentals

Arrays are contiguous memory blocks. In ML, they represent feature vectors, weight matrices, and training data. Understanding cache locality and memory layout (row-major vs column-major) directly impacts performance when working with NumPy or PyTorch tensors.

**Key operations and their complexities:**
- Access by index: O(1)
- Search (unsorted): O(n)
- Insert/delete at end: O(1) amortized
- Insert/delete at position: O(n)

### String Fundamentals

Strings in ML contexts appear in tokenization, text preprocessing, and NLP pipelines. Interview questions often test sliding window, two-pointer, and hashing techniques applied to text data.

## Problem 1: Two Sum (Feature Pair Selection)

Given an array of feature values and a target sum, find two indices whose values sum to the target. This pattern appears in feature engineering when selecting complementary features.

```python
def two_sum(features: list[float], target: float) -> tuple[int, int]:
    seen = {}
    for i, val in enumerate(features):
        complement = target - val
        if complement in seen:
            return (seen[complement], i)
        seen[val] = i
    return (-1, -1)
```

**Time:** O(n) | **Space:** O(n)

**ML Application:** Finding pairs of features whose correlation matches a target value. In recommendation systems, identifying item pairs with complementary rating patterns.

## Problem 2: Sliding Window Maximum (Batch Loss Tracking)

Given an array of per-sample losses and window size k, find the maximum loss in each sliding window. This models tracking worst-case performance over training batches.

```python
from collections import deque

def max_sliding_window(losses: list[float], k: int) -> list[float]:
    dq = deque()  # stores indices
    result = []
    for i, val in enumerate(losses):
        while dq and losses[dq[-1]] <= val:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            result.append(losses[dq[0]])
    return result
```

**Time:** O(n) | **Space:** O(k)

**ML Application:** Monitoring peak loss values during training to detect gradient explosions. Computing rolling maximum activation values for layer normalization.

## Problem 3: Product of Array Except Self (Feature Normalization)

Given a feature vector, compute for each position the product of all other elements. This tests understanding of prefix/suffix computation patterns.

```python
def product_except_self(features: list[float]) -> list[float]:
    n = len(features)
    result = [1.0] * n
    # Left pass: result[i] = product of features[0..i-1]
    for i in range(1, n):
        result[i] = result[i - 1] * features[i - 1]
    # Right pass: multiply by product of features[i+1..n-1]
    right = 1.0
    for i in range(n - 1, -1, -1):
        result[i] *= right
        right *= features[i]
    return result
```

**Time:** O(n) | **Space:** O(1) excluding output

**ML Application:** Computing Jacobian diagonal elements efficiently. Feature scaling where each dimension is normalized by the product of other dimensions.

## Problem 4: Longest Substring Without Repeats (Token Windows)

Find the longest substring with all unique characters. In NLP, this models finding the longest unique-token window for context extraction.

```python
def longest_unique_substring(text: str) -> int:
    char_index = {}
    max_len = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in char_index and char_index[ch] >= start:
            start = char_index[ch] + 1
        char_index[ch] = i
        max_len = max(max_len, i - start + 1)
    return max_len
```

**Time:** O(n) | **Space:** O(min(n, alphabet_size))

**ML Application:** Determining optimal context window sizes in tokenization. Finding maximum unique feature spans in sequence data.

## Problem 5: Rotate Array (Circular Buffer for Streaming Data)

Rotate an array by k positions. This models circular buffers used in experience replay for reinforcement learning.

```python
def rotate_array(data: list, k: int) -> list:
    n = len(data)
    k %= n
    def reverse(left, right):
        while left < right:
            data[left], data[right] = data[right], data[left]
            left += 1
            right -= 1
    reverse(0, n - 1)
    reverse(0, k - 1)
    reverse(k, n - 1)
    return data
```

**Time:** O(n) | **Space:** O(1)

**ML Application:** Shifting weight vectors in circular convolution operations. Managing rolling buffers for streaming inference.

## Problem 6: Group Anagrams (Feature Bucketing)

Group strings that are anagrams. This tests hashing and grouping, directly applicable to feature bucketing.

```python
from collections import defaultdict

def group_anagrams(words: list[str]) -> list[list[str]]:
    groups = defaultdict(list)
    for word in words:
        key = tuple(sorted(word))
        groups[key].append(word)
    return list(groups.values())
```

**Time:** O(n * k log k) where k is max word length | **Space:** O(nk)

**ML Application:** Grouping equivalent feature representations. Clustering text samples with identical token distributions.

## Interview Tips

1. **Clarify constraints early:** Ask about array size, value ranges, and whether the input is sorted. This reveals the intended approach.
2. **Start with brute force:** State the O(n²) solution, then optimize. Interviewers want to see your optimization process.
3. **Consider edge cases:** Empty arrays, single elements, all identical values, negative numbers.
4. **Think in passes:** Many array problems reduce to "can you solve it in one or two passes?" Prefix sums, suffix products, and two-pointer techniques are your tools.
5. **ML context matters:** When the interviewer mentions features, tensors, or batches, connect the algorithm to the ML application. This distinguishes ML candidates from generic SWE candidates.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What is the time complexity of the Two Sum solution using a hash map?","options":["O(n²)","O(n log n)","O(n)","O(1)"],"correct":2,"explanation":"The hash map approach makes a single pass through the array, doing O(1) lookups at each step. This gives O(n) time complexity with O(n) space for the hash map."},{"question":"In the Sliding Window Maximum solution, what data structure is used to maintain the window?","options":["A max-heap","A sorted list","A monotonic deque","A balanced BST"],"correct":2,"explanation":"A monotonic deque stores indices in decreasing order of their values. This allows O(1) access to the maximum and efficient removal of out-of-window elements, achieving O(n) overall time."},{"question":"How does the Product of Array Except Self solution achieve O(1) extra space (excluding output)?","options":["It uses division to compute the total product","It uses a single reverse pass","It uses two passes (left and right) with a running product variable","It sorts the array first"],"correct":2,"explanation":"The solution uses a forward pass to accumulate prefix products into the result array, then a backward pass that multiplies in suffix products using a single running variable, avoiding additional arrays."},{"question":"What is the key condition that triggers a window start update in the Longest Substring Without Repeats solution?","options":["The character has appeared anywhere in the string","The character has appeared at or after the current window start","The window size exceeds a threshold","The character is a duplicate of the previous character"],"correct":1,"explanation":"The window start only moves forward when a repeated character is found within the current window (char_index[ch] >= start). Characters seen before the window start are irrelevant."},{"question":"What technique does the Rotate Array solution use to achieve O(1) space?","options":["Cyclic replacements","Three reverses","A temporary array","Recursive swapping"],"correct":1,"explanation":"The three-reverse technique first reverses the entire array, then reverses the first k elements and the remaining elements separately. This achieves rotation in O(n) time and O(1) space."}]'></div>
<script src="../../../assets/javascripts/quiz.js"></script>
