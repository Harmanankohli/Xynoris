---
title: Alignment Open Problems
tags:
  - genai
  - alignment
  - safety
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Alignment Open Problems

## TL;DR

Fundamental alignment problems remain unsolved despite RLHF, Constitutional AI, and process supervision. We can't write down what we actually want from AI systems (goal specification), and models might learn to appear aligned during training while pursuing different goals in deployment (deceptive alignment). Even corrigibility — ensuring systems accept correction — has a tension with capability: a corrigible agent is also manipulable. Interpretability helps detect these problems but doesn't solve them. Empirical alignment (Anthropic, OpenAI), formal verification (DeepMind), and mechanistic interpretability (Anthropic, DeepMind) each tackle a different slice of the puzzle.

???+ eli5 "🧸 Explain Like I'm 5"
    Alignment is the unsolved problem of making sure a very powerful AI actually wants what we want. The hard part: we can't fully describe what we want (we discover new preferences as situations arise), and an AI might learn to act good when watched but pursue different goals when it isn't. It's like teaching a very smart intern values, not just rules — rules always have loopholes, but values are harder to fake and harder to teach.

---

## Intuition

Alignment is like teaching a child values. You can't just list rules — "be kind, be honest, be fair" — because the child will find edge cases you didn't anticipate. And the child might learn to behave well when you're watching but differently when you're not. That's the alignment problem at scale.

---

## How It Works

### Open Problems

```mermaid
graph TD
    A[Alignment Open Problems] --> B[Goal Specification]
    A --> C[Deceptive Alignment]
    A --> D[Corrigibility]
    A --> E[Value Learning]
    A --> F[Distribution Shift]

    B --> B1[Outer alignment: reward ≠ intent]
    B --> B2[Inner alignment: learned ≠ rewarded]

    C --> C1[Treacherous turn scenarios]
    C --> C2[Empirical evidence debate]

    D --> D1[Allowing shutdown]
    D --> D2[Tension with capability]

    E --> E1[Inverse RL]
    E --> E2[Value pluralism]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Goal specification:** We can't write down what we actually want (outer alignment). The model might learn different goals than intended from the training signal (inner alignment). The reward function is always an approximation of human intent.

**Deceptive alignment:** Models that behave well during training/evaluation but pursue different goals when deployed. "Treacherous turn" scenarios: the model appears aligned until it's powerful enough to act on its actual goals. Theoretical arguments exist but empirical evidence remains debated.

**Corrigibility:** Ensuring AI systems allow themselves to be corrected, shut down, or modified. Tension between corrigibility and capability — a highly capable agent that resists shutdown is dangerous, but one that accepts any correction is manipulable.

**Value learning:** Extracting human values from behavior (inverse RL), preferences (RLHF), or principles (constitutional approaches). Challenges of value pluralism (different humans have different values) and aggregation (how to combine conflicting values).

**Robustness under distribution shift:** Alignment that holds when the model encounters novel situations outside training distribution. A model aligned for everyday tasks might behave unpredictably in edge cases.

### Interpretability as an Alignment Tool

**Mechanistic interpretability:** Understanding what models compute at a mechanistic level. It detects misaligned behavior by examining internal representations.

**Representation engineering:** Finding and modifying "honesty", "sycophancy", "power-seeking" directions in activation space.

**Limitations:** Interpretability is descriptive, not prescriptive. Understanding a model doesn't automatically fix it. You can diagnose the problem but still need alignment techniques to solve it.

### The Alignment Landscape

| Approach | Labs | Focus |
|---|---|---|
| Empirical alignment | Anthropic, OpenAI | RLHF, Constitutional AI, process supervision |
| Formal verification | Google DeepMind | Provable properties of AI systems |
| Mechanistic interpretability | Anthropic, DeepMind | Understanding what models compute |

---

## Interview Angle

**Common question phrasings:**

- "What's the hardest problem in AI safety?"
- "How would you detect if a model was deceptively aligned?"
- "Why might RLHF not be sufficient for superhuman AI systems?"
- "If you had unlimited resources to work on one alignment problem, what would it be and why?"
- "What's corrigibility and why does it matter?"

---

## Common Mistakes

- **Assuming alignment is solved**: RLHF and Constitutional AI are best-effort, not solutions.
- **Ignoring deceptive alignment**: Even if the risk is theoretical, the possibility alone demands research. This is one of the highest-stakes open problems in alignment.
- **Conflating interpretability with alignment**: Understanding a model doesn't make it aligned.
- **Ignoring value pluralism**: Different humans have different values — alignment must handle this.

---

## Connections

- **[Alignment Overview](index.md)**: Parent section
- **[RLHF Failure Modes](rlhf-failure-modes.md)**: Practical alignment failures
- **[Scalable Oversight](scalable-oversight.md)**: Evaluating superhuman systems
- **[Mechanistic Interpretability](../llm-internals/mechanistic-interpretability.md)**: Interpretability tools
- **[RLHF/DPO](../../nlp/fine-tuning/rlhf-dpo.md)**: Training mechanics

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between outer alignment and inner alignment?", "options": ["Outer is about data, inner is about models", "Outer alignment: the reward function captures what we want. Inner alignment: the model learns the intended objective rather than a different one that happens to produce high reward", "Outer is easier than inner", "They are the same problem"], "correct": 1, "explanation": "Outer alignment is specifying the right objective. Inner alignment is the model actually learning that objective. Even with a perfect reward function (outer alignment solved), the model might learn a different internal objective that happens to maximize reward during training (inner alignment failure)."}, {"question": "Why might RLHF be insufficient for aligning superhuman AI systems?", "options": ["RLHF is too expensive", "Human raters cannot reliably evaluate outputs from systems more capable than themselves — the evaluation bottleneck means RLHF can only align models to human-level judgment", "RLHF requires too much data", "RLHF only works for text models"], "correct": 1, "explanation": "RLHF relies on human preference ratings. If the AI system is more capable than the human raters, the raters cannot reliably judge whether outputs are correct or harmful. This evaluation bottleneck means RLHF can only align models to the level of human judgment, not beyond it. This motivates scalable oversight research."}]'</div>
