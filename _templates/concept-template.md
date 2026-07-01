---
title: "Concept Name"
tags:
  - category
  - "difficulty: beginner"
  - "company: google"
---

# [Concept Name]

## TL;DR

2-3 sentence executive summary of the concept. What it is, why it matters, and when you'd use it.

## Intuition

Plain-English explanation with analogies. No math yet. Help the reader build a mental model before diving into formalism.

!!! tip "Analogy"
    Think of it like...

## How It Works

Detailed explanation with math where needed. Use $...$ for inline math, $$...$$ for block equations.

### Step 1: [First Key Idea]

Explanation...

### Step 2: [Second Key Idea]

Explanation...

## Visual Explanation

```mermaid
graph TD
    A[Input] --> B[Process]
    B --> C[Output]
```

## Key Equations

1. **Loss Function:** $L(\theta) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$
   - $y_i$: true value
   - $\hat{y}_i$: predicted value
   - $n$: number of samples

2. **Update Rule:** $\theta \leftarrow \theta - \alpha \nabla L(\theta)$
   - $\alpha$: learning rate

## Code Implementation

### Using Scikit-Learn

```python
from sklearn.model import Model

model = Model(hyperparam=value)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### From Scratch

```python
import numpy as np

class ModelFromScratch:
    def __init__(self):
        # Initialize parameters
        pass

    def fit(self, X, y):
        # Training logic
        pass

    def predict(self, X):
        # Prediction logic
        pass
```

## Interview Angle

How this topic is actually asked in interviews. Common phrasings. What interviewers look for.

!!! info "What Interviewers Want to Hear"
    - Can you explain the intuition without jargon?
    - Do you understand the assumptions and limitations?
    - Can you connect it to real-world applications?

**Common question phrasings:**

- "Explain [concept] to me as if I were a PM."
- "When would you use [concept] vs. [alternative]?"
- "Walk me through the math behind [concept]."

## Common Follow-Up Questions

- **Q: What happens if [assumption] is violated?**
  A: Brief answer...

- **Q: How does this scale to large datasets?**
  A: Brief answer...

- **Q: What are the alternatives?**
  A: Brief answer...

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Confusing [concept A] with [concept B]
    - **Mistake:** Assuming [incorrect assumption]
    - **Mistake:** Ignoring [important edge case]

## Connections

- **Prerequisite:** [Related Concept](../path/to/prerequisite.md)
- **Related:** [Another Concept](../path/to/related.md)
- **Next:** [Advanced Topic](../path/to/advanced.md)

## References

- [Paper Title](https://arxiv.org/abs/xxxx.xxxxx) — Author et al., Year
- [Blog Post Title](https://blog.example.com/post) — Author
- [Video Lecture](https://youtube.com/watch?v=xxxx) — Channel
