---
title: Dynamic Programming for ML Interviews
tags:
  - coding
  - dsa
  - dynamic-programming
  - "difficulty: advanced"
---

# Dynamic Programming for ML Interviews

Dynamic programming (DP) is central to many ML algorithms: sequence alignment in bioinformatics, Viterbi decoding in HMMs, backtracking in CRFs, and attention computation. ML interviews test DP through problems that directly map to these algorithmic foundations.

## Core Concepts

### DP Fundamentals

DP solves problems by breaking them into overlapping subproblems. Two approaches:
- **Top-down (memoization):** Recursive with caching. Natural for problems with tree-like subproblem structure.
- **Bottom-up (tabulation):** Iterative with a table. Better space efficiency and no recursion overhead.

**Key ingredients:**
1. Define subproblems clearly
2. Write recurrence relation
3. Identify base cases
4. Determine computation order

### Why DP Matters for ML

Many ML algorithms are DP in disguise:
- **Viterbi algorithm:** DP over HMM state sequences
- **Forward-backward algorithm:** DP for computing marginals in graphical models
- **Sequence alignment:** Needleman-Wunsch and Smith-Waterman are classic DP
- **Beam search:** Truncated DP for decoding in sequence models

## Problem 1: Longest Increasing Subsequence (Ordered Feature Selection)

Find the length of the longest strictly increasing subsequence. This models selecting an ordered subset of features or time steps.

```python
import bisect

def lis_length(nums: list[int]) -> int:
    tails = []
    for num in nums:
        pos = bisect.bisect_left(tails, num)
        if pos == len(tails):
            tails.append(num)
        else:
            tails[pos] = num
    return len(tails)
```

**Time:** O(n log n) | **Space:** O(n)

**ML Application:** Finding monotonic trends in time-series features. Sequence alignment in genomics models. Selecting increasing confidence thresholds in cascade classifiers.

## Problem 2: Edit Distance (String Similarity for NLP)

Compute the minimum edit operations (insert, delete, replace) to transform one string into another. This is the foundation of many NLP metrics.

```python
def edit_distance(word1: str, word2: str) -> int:
    m, n = len(word1), len(word2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if word1[i - 1] == word2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]
```

**Time:** O(mn) | **Space:** O(mn), reducible to O(min(m,n))

**ML Application:** Computing token-level similarity for text deduplication. Levenshtein distance for speech recognition evaluation. String alignment in bioinformatics.

## Problem 3: 0/1 Knapsack (Resource Allocation)

Given items with weights and values, maximize value within a weight constraint. This directly models resource allocation in ML: choosing which features to include, selecting model components under memory constraints.

```python
def knapsack(weights: list[int], values: list[int], capacity: int) -> int:
    n = len(weights)
    dp = [0] * (capacity + 1)
    for i in range(n):
        for w in range(capacity, weights[i] - 1, -1):
            dp[w] = max(dp[w], dp[w - weights[i]] + values[i])
    return dp[capacity]
```

**Time:** O(n * capacity) | **Space:** O(capacity)

**ML Application:** Feature selection under compute budget. Model compression: choosing which parameters to keep under memory constraints. Selecting which layers to quantize.

## Problem 4: Viterbi Algorithm (HMM Decoding)

Find the most likely sequence of hidden states in a Hidden Markov Model. This is pure DP applied to probabilistic graphical models.

```python
import math

def viterbi(observations: list[int], states: list[int],
            start_prob: dict, trans_prob: dict, emit_prob: dict) -> list[int]:
    n_obs = len(observations)
    n_states = len(states)

    # dp[t][s] = log probability of most likely path ending in state s at time t
    dp = [[-math.inf] * n_states for _ in range(n_obs)]
    backptr = [[0] * n_states for _ in range(n_obs)]

    # Initialize
    for s in range(n_states):
        dp[0][s] = math.log(start_prob[states[s]]) + math.log(emit_prob[states[s]][observations[0]])

    # Recurse
    for t in range(1, n_obs):
        for s in range(n_states):
            for prev_s in range(n_states):
                score = dp[t - 1][prev_s] + math.log(trans_prob[states[prev_s]][states[s]]) + math.log(emit_prob[states[s]][observations[t]])
                if score > dp[t][s]:
                    dp[t][s] = score
                    backptr[t][s] = prev_s

    # Backtrack
    best_last = max(range(n_states), key=lambda s: dp[n_obs - 1][s])
    path = [states[best_last]]
    for t in range(n_obs - 1, 0, -1):
        best_last = backptr[t][best_last]
        path.append(states[best_last])
    return path[::-1]
```

**Time:** O(T * S²) | **Space:** O(T * S)

**ML Application:** POS tagging with HMMs. Speech recognition decoding. Gene sequence annotation. Named entity recognition with CRFs.

## Problem 5: Longest Common Subsequence (Sequence Alignment)

Find the longest common subsequence of two sequences. This is the basis of sequence alignment in bioinformatics and text comparison.

```python
def lcs(text1: str, text2: str) -> str:
    m, n = len(text1), len(text2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if text1[i - 1] == text2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    # Reconstruct
    i, j = m, n
    result = []
    while i > 0 and j > 0:
        if text1[i - 1] == text2[j - 1]:
            result.append(text1[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] > dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return "".join(reversed(result))
```

**Time:** O(mn) | **Space:** O(mn)

**ML Application:** DNA/protein sequence alignment. Computing BLEU-like scores for text generation evaluation. Diff algorithms for model versioning.

## Problem 6: Coin Change (Minimum Operations)

Find the minimum number of coins to make a target amount. This models minimum-step optimization problems.

```python
def coin_change(coins: list[int], amount: int) -> int:
    dp = [float("inf")] * (amount + 1)
    dp[0] = 0
    for a in range(1, amount + 1):
        for coin in coins:
            if coin <= a:
                dp[a] = min(dp[a], dp[a - coin] + 1)
    return dp[amount] if dp[amount] != float("inf") else -1
```

**Time:** O(amount * len(coins)) | **Space:** O(amount)

**ML Application:** Minimum quantization levels for target precision. Minimum number of pruning steps for target sparsity. Step-size optimization in gradient methods.

## Problem 7: Maximum Subarray (Kadane's Algorithm)

Find the contiguous subarray with the largest sum. This is fundamental to change-point detection and anomaly detection.

```python
def max_subarray(nums: list[int]) -> int:
    max_sum = nums[0]
    current_sum = nums[0]
    for i in range(1, len(nums)):
        current_sum = max(nums[i], current_sum + nums[i])
        max_sum = max(max_sum, current_sum)
    return max_sum
```

**Time:** O(n) | **Space:** O(1)

**ML Application:** Detecting anomalous regions in time-series data. Finding optimal windows for attention mechanisms. Change-point detection in streaming data.

## Interview Tips

1. **Start with recurrence:** Define the state and transition before writing code. The recurrence is the hard part; implementation follows naturally.
2. **Optimize space:** Most 1D DP problems can reduce from O(n²) to O(n) by keeping only the previous row. For 2D problems, consider rolling arrays.
3. **Recognize DP patterns:** If you can define "the answer for the first i elements," you likely have a DP problem. Common patterns: prefix/suffix, interval, subset, knapsack.
4. **Connect to ML:** When discussing Viterbi, mention HMMs. When discussing edit distance, mention NLP evaluation. Interviewers reward this domain knowledge.
5. **Practice reconstruction:** Many DP problems ask for the optimal value AND the solution path. Practice backtracking through the DP table.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What is the time complexity of the optimized LIS solution using binary search?","options":["O(n²)","O(n log n)","O(n)","O(n² log n)"],"correct":1,"explanation":"The optimized LIS uses bisect to maintain a tails array, doing O(log n) binary search per element. This reduces the time from O(n²) dynamic programming to O(n log n)."},{"question":"In the Viterbi algorithm, what does the backptr table store?","options":["The log probability of each state","The previous state that maximized the path probability to each current state","The emission probability for each observation","The initial state distribution"],"correct":1,"explanation":"The backptr table records which previous state led to the maximum probability at each time step. This enables backtracking to recover the most likely hidden state sequence after the forward pass."},{"question":"What is the key insight behind Kadane\\'s algorithm for Maximum Subarray?","options":["Use divide and conquer to split the array","At each position, decide whether to extend the current subarray or start a new one","Sort the array and pick the largest elements","Use a sliding window of fixed size"],"correct":1,"explanation":"Kadane\\'s algorithm maintains a running sum and resets it when it becomes negative. At each position, it decides whether to extend the previous subarray or start fresh, achieving O(n) time."},{"question":"How can the edit distance DP table space be reduced from O(mn)?","options":["Use a hash map instead of a 2D array","Keep only the previous row, reducing to O(min(m,n))","Use recursion with memoization","Compress the strings first"],"correct":1,"explanation":"Since each row of the DP table only depends on the previous row, you can keep just two rows (or one with careful updating), reducing space from O(mn) to O(min(m,n))."},{"question":"Which ML algorithm is described as \\'DP over HMM state sequences\\'?","options":["Forward-backward algorithm","Viterbi algorithm","Beam search","Needleman-Wunsch alignment"],"correct":1,"explanation":"The Viterbi algorithm uses dynamic programming to find the most likely sequence of hidden states in an HMM. It maintains log probabilities at each time step and backtracks to recover the optimal path."}]'></div>
<script src="../../../assets/javascripts/quiz.js"></script>
