---
title: Greedy
tags:
  - coding
  - dsa
  - greedy
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Greedy

## TL;DR

Make the locally optimal choice at each step, hoping to reach a globally optimal solution. Works when the problem has the **greedy choice property** — a locally optimal choice leads to a global optimum.

## Decision Flowchart

```mermaid
flowchart TD
    Q{"Optimization<br>Problem?"} -->|No| Other["Use Different Pattern"]
    Q -->|Yes| Local{"Local Choice<br>Always Safe?"}
    Local -->|Yes| Strategy{"Strategy Type?"}
    Local -->|No| DP["Use DP<br>Consider All Choices"]
    Strategy -->|Sort| SortG["Sort + Process<br>Greedy Selection"]
    Strategy -->|Best| BestG["Always Pick Best<br>Max-Heap / Tracking"]
    Strategy -->|Interval| IntG["Sort by End<br>Earliest Finish First"]
    SortG --> Prove["Proof: Exchange Argument"]
    BestG --> Prove
    IntG --> Prove

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When Greedy Works

- **Greedy choice property:** Making the best local choice doesn't prevent reaching the global optimum
- **Optimal substructure:** The problem can be broken into subproblems

## Greedy vs DP

| Greedy | DP |
|---|---|
| One choice per step (no backtrack) | Considers all choices |
| Faster (usually O(n) or O(n log n)) | Slower (usually O(n²) or O(n·k)) |
| Requires proof of correctness | Always correct if defined properly |

**Proof technique:** Exchange argument — show that deviating from the greedy choice can never improve the result.

## Common Strategies

1. **Sort then process:** Sort by some criterion, then greedily select
2. **Interval scheduling:** Sort by end time, select non-overlapping
3. **Always pick the best option:** Max-heap or tracking extremes

## When Greedy Fails

Coin change with arbitrary denominations: `[1, 3, 4]`, target = 6. Greedy picks 4+1+1 = 3 coins. Optimal is 3+3 = 2 coins.

When greedy fails, try DP.

## Common Mistakes

- **Not proving greedy works:** Just because it "feels" right doesn't mean it is
- **Wrong sorting criterion:** The sort order determines correctness
- **Missing edge cases:** Empty input, single element, all same values

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When is a greedy approach correct versus requiring DP?", "options": ["Greedy always works", "Greedy works when locally optimal choices lead to globally optimal solutions (greedy choice property) - if counterexamples exist where greedy fails, DP is needed", "DP is always better", "There is no difference"],     "correct": 1, "explanation": "Greedy correctness depends on the greedy choice property: (1) greedy works when the locally optimal choice at each step leads to a globally optimal solution - activity selection (pick earliest finish time), Huffman coding (merge smallest frequencies), (2) greedy fails when local choices hurt future options - 0/1 knapsack (greedy by value/weight ratio fails), many DP problems, (3) proving correctness requires exchange arguments or contradiction - show any non-greedy solution can be transformed into the greedy solution without worse result. Greedy is faster (often O(n log n)) but only works for specific problem structures. If unsure, check small examples for counterexamples."}]'></div>

<div class="flashcard-deck" data-deck-id="greedy" data-cards='[
  {"front": "What two properties must hold for greedy to be correct?", "back": "Greedy choice property (local optimum leads to global optimum) and optimal substructure (problem can be broken into subproblems). Verify with exchange arguments."},
  {"front": "How do you prove greedy correctness with an exchange argument?", "back": "Take any optimal solution that differs from the greedy choice. Show you can swap the non-greedy choice for the greedy one without making the solution worse — the greedy choice is always at least as good."},
  {"front": "When does greedy fail and what should you use instead?", "back": "Greedy fails when local choices can block better global outcomes — coin change [1,3,4] for 6 (greedy picks 4+1+1, optimal is 3+3). Use DP instead."},
  {"front": "What are the three common greedy strategy patterns?", "back": "Sort-then-process (schedule by end time), always-pick-best (max-heap or running max), and tracking a feasibility metric (max reach, running sum)."},
  {"front": "What distinguishes greedy from DP conceptually?", "back": "Greedy makes one irrevocable choice per step (O(n) or O(n log n)). DP considers all choices before deciding (typically O(n^2) or more). Greedy is faster but needs proof of correctness."}
]'></div>
