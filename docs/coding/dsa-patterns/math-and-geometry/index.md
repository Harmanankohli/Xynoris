---
title: Math & Geometry
tags:
  - coding
  - dsa
  - math
  - geometry
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Math & Geometry

## TL;DR

Problems requiring mathematical insight rather than standard data structures. Key techniques: modular arithmetic, matrix manipulation, number theory.

## Key Techniques

| Technique | When to Use |
|---|---|
| Transpose + reverse | Matrix rotation |
| Boundary tracking | Spiral traversal |
| Fast exponentiation | Compute x^n in O(log n) |
| Digit extraction | Reverse integer, happy number |
| Coordinate hashing | Detect squares, point problems |
| GCD / LCM | Fraction simplification, cycle detection |
| Modular inverse | Hash function design, combinatorics |

## ML Connection

- **Matrix rotation and transposition** appear in image augmentation pipelines and convolutional filter operations
- **Modular arithmetic** is used in hash-based feature engineering, consistent hashing for distributed systems, and reservoir sampling
- **Coordinate geometry** underlies bounding box calculations in object detection, IoU computation, and spatial indexing for nearest-neighbor search

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are math and geometry problems challenging in coding interviews despite often being conceptually simple?", "options": ["They require advanced mathematics", "Math/geometry problems require recognizing mathematical patterns (GCD, modular arithmetic, area formulas) or geometric insights (coordinate systems, rotations) that are not obvious from brute force", "They are the easiest problems", "Math is not tested in interviews"], "correct": 1, "explanation": "Math/geometry challenges: (1) pattern recognition - problems like happy number require recognizing cycle detection, spiral matrix requires understanding rotation, (2) mathematical properties - GCD/LCM problems need Euclidean algorithm knowledge, prime problems need sieve understanding, (3) geometric insights - area overlap requires coordinate intersection logic, rotation requires matrix transformations, (4) these are not algorithmic patterns like DP or BFS - they require domain-specific knowledge or mathematical insight that brute force does not reveal. Practice exposes you to common patterns (modular arithmetic, prime factorization, coordinate geometry)."}]'></div>
