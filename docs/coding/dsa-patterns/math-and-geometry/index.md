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

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Math / Geometry<br>Problem?"} --> Matrix{"Matrix<br>Operation?"}
    Matrix -->|Rotate| Trans["Transpose + Reverse"]
    Matrix -->|Spiral| Bound["Boundary Tracking<br>Top/Bottom/Left/Right"]
    Matrix -->|Zeroes| Marker["Use First Row/Col<br>as Markers"]
    Matrix -->|No| Num{"Number<br>Properties?"}
    Num -->|GCD/LCM| Euclid["Euclidean Algorithm"]
    Num -->|Exponentiation| FastExp["Fast Exponentiation<br>O(log n)"]
    Num -->|Digit Ops| Digit["Digit Extraction<br>Modulo / Division"]
    Num -->|Coordinate| Coord["Coordinate Hashing"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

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


<div class="flashcard-deck" data-deck-id="index" data-cards='[{"front": "What common pattern unifies matrix rotation, spiral traversal, and set-zeroes?", "back": "All convert a visual/geometric operation into index manipulations \u2014 transpose + reverse for rotation, boundary tracking for spiral, using first row/col as markers for zeroes."}, {"front": "What is the transpose + reverse trick for matrix rotation?", "back": "Rotating 90 degrees clockwise = transpose (swap rows/cols) + reverse each row. Rotating counter-clockwise = transpose + reverse each column."}, {"front": "What is the boundary-tracking pattern for spiral traversal?", "back": "Track top, bottom, left, right boundaries. Peel the matrix layer by layer: traverse top row, increment top; traverse right column, decrement right; etc."}, {"front": "How do you detect squares from a set of points?", "back": "For each point (x2,y2) that could form a diagonal with the query (x1,y1), check that |x2-x1| == |y2-y1| (valid diagonal). The other two corners are guaranteed at (x1,y2) and (x2,y1)."}, {"front": "What is fast exponentiation and why is it O(log n)?", "back": "x^n = (x^(n/2))^2 for even n. Halve the exponent each step. Process bits of n: square x each iteration, multiply result when current bit is 1."}]'></div>