---
title: Basic Stack Problems
tags:
  - coding
  - dsa
  - stack
  - "difficulty: easy"
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Basic Stack Problems

???+ eli5 "🧸 Explain Like I'm 5"
    A stack is like a stack of plates — you can only add or remove from the top. Parentheses matching uses this perfectly: when you see an open bracket, push it. When you see a close bracket, check if the top of the stack is the matching open bracket, then pop it. If everything matches and the stack is empty at the end, the parentheses are valid. Stacks shine for any "track what I last opened and close it in reverse order" problem.

## Algorithm Flowchart: Valid Parentheses

```mermaid
flowchart TD
    Input["String s"] --> Loop{"For Each Char"}
    Loop --> Open{"Is Opening\nBracket?"}
    Open -->|Yes| Push["Push to Stack"]
    Open -->|No| Close{"Is Closing\nBracket?"}
    Close -->|Yes| Empty{"Stack\nEmpty?"}
    Empty -->|Yes| False["Return False"]
    Empty -->|No| Match{"Top Matches?"}
    Match -->|Yes| Pop["Pop Stack"]
    Match -->|No| False
    Pop --> Loop
    Close -->|No| Loop
    Loop -->|Done| Final{"Stack Empty?"}
    Final -->|Yes| True["Return True"]
    Final -->|No| False

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 1. Valid Parentheses (Easy)

**Problem:** Given a string with `()[]{}`, determine if the brackets are valid (properly nested and matched).

**Approach:** Stack — push opening brackets, pop and verify match on closing brackets.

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
    return len(stack) == 0
```

**Time:** O(n) | **Space:** O(n)

**Common mistakes:**
- Not checking if stack is empty before `stack[-1]`
- Not checking if stack is empty at the end (unmatched opening brackets)

---

## 2. Min Stack (Medium)

**Problem:** Design a stack that supports `push`, `pop`, `top`, and `getMin` — all in O(1).

**Approach:** Two stacks — one for values, one for minimums. Or store `(value, current_min)` tuples.

```python
class MinStack:
    def __init__(self):
        self.stack = []       # values
        self.min_stack = []   # running minimums

    def push(self, val: int) -> None:
        self.stack.append(val)
        min_val = min(val, self.min_stack[-1] if self.min_stack else val)
        self.min_stack.append(min_val)

    def pop(self) -> None:
        self.stack.pop()
        self.min_stack.pop()

    def top(self) -> int:
        return self.stack[-1]

    def get_min(self) -> int:
        return self.min_stack[-1]
```

**Time:** O(1) per operation | **Space:** O(n)

**Why it works:** `min_stack[i]` stores the minimum of all elements from index 0 to i. Popping from both stacks maintains this invariant.

**Alternative:** Single stack with `(value, current_min)` tuples — same complexity, slightly cleaner.

---

## 3. Evaluate Reverse Polish Notation (Medium)

**Problem:** Evaluate an arithmetic expression in Reverse Polish Notation (postfix).

**Approach:** Stack — push numbers, pop two when an operator is encountered, push the result.

```python
def eval_rpn(tokens: list[str]) -> int:
    stack = []
    for token in tokens:
        if token in {'+', '-', '*', '/'}:
            b, a = stack.pop(), stack.pop()  # order matters
            if token == '+': stack.append(a + b)
            elif token == '-': stack.append(a - b)
            elif token == '*': stack.append(a * b)
            else: stack.append(int(a / b))  # truncate toward zero
        else:
            stack.append(int(token))
    return stack[0]
```

**Time:** O(n) | **Space:** O(n)

**Common mistake:** Operator order — `b` is popped first (right operand), then `a` (left operand). For subtraction and division, order matters: `a - b`, not `b - a`.

**Note on division:** Python's `//` rounds toward negative infinity. For truncation toward zero, use `int(a / b)`.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the pattern for using a stack to solve bracket/parentheses matching problems?", "options": ["Push everything onto the stack", "For each opening bracket push onto stack; for each closing bracket pop and check if it matches the opener - if mismatch or stack empty, invalid", "Use arrays instead of stacks", "Counting brackets is sufficient"], "correct": 1, "explanation": "The bracket matching pattern is: (1) iterate through the string, (2) for opening brackets `(`, `[`, `{`, push onto stack (waiting for their matching closer), (3) for closing brackets `)`, `]`, `}`, pop from stack and check if it matches the opener - if stack is empty (no opener) or types mismatch (e.g., `[` popped but `)` encountered), return invalid, (4) after iterating, if stack is non-empty (unclosed openers), return invalid. This is LIFO - the most recent opening bracket must match the next closing bracket. The same pattern extends to HTML/XML tag matching and expression parsing."}]'></div>

<div class="flashcard-deck" data-deck-id="basic-stack" data-cards='[
  {"front": "What is the LIFO pattern in stack problems?", "back": "Last-In-First-Out: the most recently added element is processed first. Used for matching most recent opening bracket, evaluating postfix expressions, and tracking recent history."},
  {"front": "How does the bracket matching pattern work?", "back": "Push opening brackets onto stack. For each closing bracket, pop the top and check it matches. If stack is empty on pop or mismatch, invalid. After all characters, stack must be empty."},
  {"front": "What is the two-stack min-tracking pattern?", "back": "Maintain a value stack and a min stack. The min stack stores the current minimum at each push. Push the min of (new value, top of min stack) to keep O(1) getMin."},
  {"front": "What is the operator precedence gotcha in RPN evaluation?", "back": "When popping operands, the first pop is the right operand (b), the second pop is the left operand (a). For subtraction and division, do a - b or a / b, not b - a."},
  {"front": "What extends the bracket matching pattern beyond parentheses?", "back": "HTML/XML tag validation, expression parsing with multiple operator types, and any problem involving properly nested structures where innermost elements must close first."}
]'></div>
