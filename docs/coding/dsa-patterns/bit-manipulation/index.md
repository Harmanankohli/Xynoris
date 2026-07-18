---
title: Bit Manipulation
tags:
  - coding
  - dsa
  - bit-manipulation
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Bit Manipulation

## TL;DR

Operating on individual bits for O(1) space solutions. The XOR trick (`a ^ a = 0`, `a ^ 0 = a`) is the foundation for many "find unique" problems.

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Bit-Level Operation<br>or Constraint?"} -->|No| Other["Use Standard Pattern"]
    Q -->|Yes| Find{"Find Unique<br>or Missing?"}
    Find -->|Yes| XOR["Use XOR: a ^ a = 0"]
    Find -->|No| Count{"Count Set Bits?"}
    Count -->|Yes| Kern["Brian Kernighan's<br>n & (n-1)"]
    Count -->|No| Power{"Power of 2?"}
    Power -->|Yes| PowCheck["n & (n-1) == 0"]
    Power -->|No| Mask{"Bit Mask /<br>Subset Enum?"}
    Mask -->|Yes| BitMask["Use (1 << i)"]
    Mask -->|No| Ops["AND / OR / Shift"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Bit Operation Cheat Sheet

| Operation | Code | Use Case |
|---|---|---|
| AND | `n & (1 << i)` | Check if bit i is set |
| OR | `n \| (1 << i)` | Set bit i |
| XOR | `a ^ b` | Toggle bits, find unique |
| NOT | `~n` | Flip all bits |
| Left shift | `n << 1` | Multiply by 2 |
| Right shift | `n >> 1` | Divide by 2 |
| Clear bit i | `n & ~(1 << i)` | Clear bit i |
| Brian Kernighan | `n & (n-1)` | Clear lowest set bit |

## When to Use

| Signal in Problem | Technique |
|---|---|
| "Single unique element" | XOR all |
| "Count set bits" | Brian Kernighan's or `bin(n).count('1')` |
| "No extra space" | Bit manipulation as O(1) storage |
| "Power of 2" | `n & (n-1) == 0` |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are bit manipulation problems considered high-signal in interviews despite being a small category?", "options": ["They are always easy", "Bit manipulation tests low-level understanding of binary representation and bitwise operators, revealing candidates who understand computer fundamentals beyond high-level abstractions", "Bit manipulation is not important", "They are only for systems programming roles"], "correct": 1, "explanation": "Bit manipulation signals: (1) low-level understanding - candidates who know how computers represent data in binary, not just abstract data structures, (2) efficiency - bit operations are O(1) and extremely fast, useful for optimization (bitmask DP, set operations), (3) problem-solving - bit problems require creative thinking (single number uses XOR, counting bits uses Brian Kernighan&#39;s algorithm), (4) these appear in systems programming, game development, embedded systems, and optimization problems. While a small category, they test fundamental CS knowledge and are common at companies with performance-critical systems."}]'></div>


<div class="flashcard-deck" data-deck-id="index" data-cards='[{"front": "What is the XOR trick and why does it work?", "back": "a ^ a = 0 (self-cancellation), a ^ 0 = a (identity). XOR is commutative and associative, so paired duplicates cancel out, leaving the unique element."}, {"front": "What does n & (n-1) do?", "back": "Brian Kernighans algorithm \u2014 clears the lowest set bit. Used to count set bits in O(k) where k = number of 1-bits, and to check if n is a power of two (n & (n-1) == 0)."}, {"front": "How do you check, set, and clear a specific bit?", "back": "Check: n & (1 << i). Set: n | (1 << i). Clear: n & ~(1 << i). Toggle: n ^ (1 << i)."}, {"front": "What bit pattern lets you add two integers without using +?", "back": "XOR gives sum without carry (a ^ b). AND gives carry bits shifted left ((a & b) << 1). Repeat until carry is 0. Mask to 32 bits for signed integer handling."}, {"front": "What is the DP recurrence for counting bits (0 to n)?", "back": "dp[i] = dp[i >> 1] + (i & 1) \u2014 shift right removes the last bit, (i & 1) checks if the removed bit was 1. Same as dp[i] = dp[i // 2] + (i % 2)."}]'></div>