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

<div class="quiz" data-questions='[{"question": "Why are bit manipulation problems considered high-signal in interviews despite being a small category?", "options": ["They are always easy", "Bit manipulation tests low-level understanding of binary representation and bitwise operators, revealing candidates who understand computer fundamentals beyond high-level abstractions", "Bit manipulation is not important", "They are only for systems programming roles"], "correct": 1, "explanation": "Bit manipulation signals: (1) low-level understanding - candidates who know how computers represent data in binary, not just abstract data structures, (2) efficiency - bit operations are O(1) and extremely fast, useful for optimization (bitmask DP, set operations), (3) problem-solving - bit problems require creative thinking (single number uses XOR, counting bits uses Brian Kernighan\'s algorithm), (4) these appear in systems programming, game development, embedded systems, and optimization problems. While a small category, they test fundamental CS knowledge and are common at companies with performance-critical systems."}]'></div>

<div class="flashcard-deck" data-deck-id="bit-manipulation-index" data-cards='[{"front": "What are the essential bitwise operations and their use cases?", "back": "AND (&) for masking/checking bits, OR (|) for setting bits, XOR (^) for toggling/finding unique, NOT (~) for flipping, left shift (<<) for multiply by 2, right shift (>>) for divide by 2."}, {"front": "What is the XOR trick and why does it work?", "back": "a ^ a = 0 (duplicates cancel), a ^ 0 = a (identity). XOR all elements in a list where each element appears twice except one: the result is the unique element. Works because XOR is commutative and associative."}, {"front": "What does n & (n-1) do and when is it useful?", "back": "Clears the lowest set bit. Used in Brian Kernighan's algorithm to count set bits (repeatedly clear lowest bit until n = 0). Also checks power of 2: n & (n-1) == 0 for n > 0."}, {"front": "What signals indicate a bit manipulation problem?", "back": "Single unique element, count set bits, power of 2 checks, no extra space constraint, subset generation, and problems involving exactly 26 lowercase letters (bitmask as presence vector)."}, {"front": "What is the bitmask DP pattern?", "back": "Use an integer bitmask to represent subsets, where bit i = 1 means element i is included. dp[mask] stores the optimal value for that subset. Common for traveling salesman, partition, and assignment problems."}]'></div>
