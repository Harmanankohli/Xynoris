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
