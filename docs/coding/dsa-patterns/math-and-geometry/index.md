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

<div class="flashcard-deck" data-deck-id="math-and-geometry-index" data-cards='[{"front": "What are the key techniques in math and geometry problems?", "back": "Transpose + reverse for matrix rotation, boundary tracking for spiral traversal, fast exponentiation for x^n, digit extraction for reverse integer, coordinate hashing for point problems, and GCD/LCM for fraction problems."}, {"front": "What is the insight behind spiral matrix traversal?", "back": "Track four boundaries (top, bottom, left, right) and peel the matrix layer by layer. Shrink boundaries after each completed row or column. Stop when boundaries cross."}, {"front": "How do you detect if a number is happy?", "back": "Use Floyd's cycle detection (fast/slow pointers) on the digit-sum-of-squares sequence. If the sequence reaches 1, it's happy. If it enters a cycle without reaching 1, it's unhappy."}, {"front": "What is the pattern for rotate image (90 degrees in-place)?", "back": "Two steps: transpose the matrix (swap [i][j] with [j][i] above the diagonal), then reverse each row. This is O(n^2) time, O(1) space. For 180 degrees, reverse rows then columns."}, {"front": "What is the fast exponentiation pattern?", "back": "Binary exponentiation: x^n = (x^(n/2))^2 for even n. Square x and halve n in each iteration. If n is odd, multiply result by x first. O(log n) time versus O(n) naive multiplication."}]'></div>
