---
title: Stack
tags:
  - coding
  - dsa
  - stack
  - monotonic-stack
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Stack

## TL;DR

A LIFO structure for matching, nesting, and "next greater/smaller" problems. The monotonic stack variant maintains elements in sorted order for O(n) solutions to problems that seem to require O(n²).

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| Matching brackets/parentheses | Stack (push open, pop on close) |
| "Next greater/smaller element" | Monotonic stack |
| Parsing expressions | Stack (operator + operand) |
| Histogram/rectangle problems | Monotonic increasing stack |

## Templates

### Matching/Nesting

```python
def is_valid(s: str) -> bool:
    stack = []
    pairs = {')': '(', ']': '[', '}': '{'}
    for ch in s:
        if ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
        else:
            stack.append(ch)
    return not stack
```

### Monotonic Stack (Next Greater Element)

```python
def next_greater(nums: list[int]) -> list[int]:
    n = len(nums)
    result = [-1] * n
    stack = []  # indices of elements waiting for a greater element
    for i in range(n):
        while stack and nums[stack[-1]] < nums[i]:
            result[stack.pop()] = nums[i]
        stack.append(i)
    return result
```

## Decision Guide

| Scenario | Best Choice |
|---|---|
| Matching/nesting validation | Stack |
| Next greater/smaller element | Monotonic stack |
| Evaluate expression | Stack (two stacks: operands + operators) |
| Iterative DFS | Explicit stack |
| Min in O(1) | Auxiliary min stack |

## Complexity

- **Stack operations:** O(1) per push/pop
- **Monotonic stack:** O(n) total — each element pushed and popped at most once
- **Space:** O(n) worst case (all elements in stack simultaneously)

## Common Mistakes

- **Empty stack check:** Always verify stack is non-empty before popping
- **Monotonic direction:** Increasing stack gives "next greater"; decreasing gives "next smaller"
- **Stack stores values vs indices:** Store indices when you need position information

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When is a stack the right data structure for a problem?", "options": ["For any array problem", "When you need LIFO (Last-In-First-Out) access - problems involving matching/nesting (parentheses), recent history (undo/back button), or deferred decisions (monotonic stack for next greater element)", "Stacks are rarely useful", "Only for string problems"], "correct": 1, "explanation": "Stacks are ideal for: (1) matching/nesting - valid parentheses needs to match the most recent opening bracket (LIFO), (2) recent history - browser back button, undo operations naturally use LIFO, (3) deferred decisions - when you need to wait to make a decision until you see more data (monotonic stack waits to find next greater element), and (4) depth-first traversal - tree/graph DFS naturally uses a stack (recursive call stack or explicit stack). The key signal: if the problem involves most recent or innermost first, think stack."}]'></div>
