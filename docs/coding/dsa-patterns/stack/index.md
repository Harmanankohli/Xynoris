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

## Decision Flowchart

```mermaid
flowchart TD
    Q{"LIFO / Most Recent<br>Processing?"} -->|No| Mono{"Next Greater /<br>Smaller Element?"}
    Mono -->|No| Hist{"Histogram /<br>Rectangle?"}
    Hist -->|No| Iter{"Iterative DFS?"}
    Iter -->|No| Other["Use Different Pattern"]
    Q -->|Yes| Match{"Matching /<br>Nesting?"}
    Match -->|Yes| Paren["Push Open, Pop Close<br>Check Match"]
    Match -->|No| Eval{"Expression<br>Evaluation?"}
    Eval -->|Yes| OpSt["Two Stacks<br>Operands + Operators"]
    Eval -->|No| MinSt{"Need Min<br>in O(1)?"}
    MinSt -->|Yes| Aux["Auxiliary Min Stack"]
    Mono -->|Yes| MonoSt["Monotonic Stack<br>O(n) Deferred Decision"]
    Hist -->|Yes| MonoInc["Monotonic Increasing<br>Compute Width/Height"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

<div class="flashcard-deck" data-deck-id="stack" data-cards='[
  {"front": "What signals indicate a stack problem?", "back": "Matching or nesting (parentheses), next greater or smaller element, expression parsing, histogram or rectangle problems, and any problem requiring most-recent processing."},
  {"front": "What is the difference between basic stack and monotonic stack?", "back": "Basic stack just pushes and pops for LIFO access. Monotonic stack maintains elements in sorted order by popping when a new element violates the order, enabling next-greater-element style problems."},
  {"front": "Should a stack store values or indices?", "back": "Store values when you only need the element. Store indices when you need position information, such as computing distances (daily temperatures) or widths (largest rectangle)."},
  {"front": "What is the monotonic increasing vs decreasing decision?", "back": "Increasing stack (pop larger elements) gives next smaller element. Decreasing stack (pop smaller elements) gives next greater element. Choose based on which direction of comparison you need."},
  {"front": "When should you use an explicit stack vs recursion?", "back": "Use recursion with the implicit call stack for simple DFS or divide-and-conquer. Use an explicit stack when you need to avoid stack overflow, or when you need more control over processing order."}
]'></div>
