---
title: Contributing
tags:
  - contributing
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Contributing to Xynoris

This guide explains how to author content for Xynoris. Whether you're a human contributor or an AI agent, follow these standards to ensure consistency.

## Templates

Every content page uses one of four templates. Find them in `../_templates/`:

| Template | Use For | Sections |
|----------|---------|----------|
| `concept-template.md` | ML concepts, algorithms, techniques | TL;DR, Intuition, How It Works, Math, Code, Interview Angle |
| `question-template.md` | Interview questions with answers | Hint, Solution, Code, Scoring Rubric |
| `system-design-template.md` | ML system design case studies | Architecture, Data, Model, Serving, Evaluation |
| `company-guide-template.md` | Company-specific interview guides | Process, Rounds, Values, FAQ, Checklist |

## Required Sections

Every **concept page** must include:

1. **TL;DR** — 2-3 sentence summary
2. **Intuition** — Plain-English explanation with analogy
3. **How It Works** — Detailed explanation
4. **Key Equations** — Math with variable definitions
5. **Code Implementation** — Working Python code
6. **Interview Angle** — How it's asked, what interviewers want
7. **Common Mistakes** — What candidates get wrong
8. **Connections** — Links to related pages

Every **question page** must include:

1. **Hint** — Expandable hint (use `??? tip`)
2. **Solution** — Step-by-step approach
3. **Code** — Working implementation (if applicable)
4. **Scoring Rubric** - Great / Good / Poor criteria
5. **Follow-Up Questions** — What the interviewer asks next

## Markdown Extensions

### Admonitions

```markdown
!!! info "Title"
    Informational content.

!!! warning "Watch Out"
    Caution content.

!!! tip "Pro Tip"
    Helpful advice.

!!! question "Interview Question"
    A question an interviewer might ask.
```

### Tabs

```markdown
=== "Scikit-Learn"

    ```python
    from sklearn.linear_model import LinearRegression
    ```

=== "From Scratch"

    ```python
    import numpy as np
    # Implementation here
    ```
```

### Math

Inline math: $L(\theta) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$

Block math:

$$
\hat{\theta} = (X^TX)^{-1}X^Ty
$$
<!-- eli5-skip: authoring example -->

This is the ordinary least squares solution for linear regression.

### ELI5 Math Explainers

Every display equation (`$$`) on the site must be followed by a collapsible ELI5 (Explain
Like I'm 5) admonition block or a reasoned skip comment. The block translates the equation
into everyday language for readers who find the math intimidating.

**Format:**

```markdown
???+ eli5 "🧸 Explain Like I'm 5"
    Concrete kid-friendly scene that maps to what the formula does. 2–5 sentences,
    zero LaTeX, zero jargon. Indent body 4 spaces.
```

**Rules:**

1. Marker must be `???+ eli5` (collapsible, open by default).
2. Title always `"🧸 Explain Like I'm 5"` — never change it.
3. 2–5 sentences, ≤ 90 words, no `$…$` or Greek letters or jargon.
4. Start with a concrete scene (toys, cookies, hills, guessing games, sorting socks, etc.);
   map it to the formula; end with why it matters.
5. Never reuse the same analogy family twice on the same page.
6. **Exempt from the usual Chip Huyen voice** — simpler words and shorter sentences
   are expected inside ELI5 blocks. Everything outside keeps the established voice.

**Placement:** One block per `$$` equation, placed after the equation's prose explanation
and numeric example. Up to 3 related equations in the same subsection may share one block.
To skip an equation (pure notation restatement), add on the line after `$$`:

```markdown
<!-- eli5-skip: notation restatement of previous equation -->
```

See `../_templates/STYLE.md` (ELI5 section) for the full contract and `../_templates/STYLE-RUBRIC.md`
(items 17–20) for the quality checklist.

### Mermaid Diagrams

````text
```mermaid
graph TD
    A[Start] --> B[Process]
    B --> C[End]
```
````

### Code Blocks

Always specify the language:

````markdown
```python
def hello():
    print("Hello, world!")
```
````

### Expandable Sections

```markdown
??? tip "Click to expand"
    Hidden content here.
```

## File Naming Conventions

- Use **lowercase** with **hyphens** as separators
- Be descriptive but concise
- Examples:
  - `linear-regression.md` ✓
  - `Linear_Regression.md` ✗
  - `lr.md` ✗

## Tagging Conventions

Every page must have frontmatter with:

```yaml
---
title: Page Title
tags:
  - category-name
  - "difficulty: beginner"  # or intermediate, advanced
  - "company: google"       # if relevant
---
```

Difficulty levels:

- **beginner** — Can be answered with basic understanding
- **intermediate** — Requires solid fundamentals
- **advanced** — Requires deep expertise or production experience

## Quality Bar

Every concept page must meet these standards:

- [ ] Has intuition that a junior engineer can understand
- [ ] Includes mathematical formulation where applicable
- [ ] Contains working Python code (scikit-learn + from-scratch)
- [ ] Has at least 3 interview questions with answers
- [ ] Lists common mistakes candidates make
- [ ] Links to related pages on the site
- [ ] All math renders correctly
- [ ] All code blocks are syntactically valid

## Cross-References

### Prerequisites

Every advanced page should include a prerequisite admonition after the frontmatter and H1, before the TL;DR:

```markdown
!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Attention Mechanisms](../deep-learning/architectures/attention.md)
    - [Transformer Architecture](../deep-learning/architectures/transformers.md)
```

Use the `prerequisite` admonition type (styled with a blue info theme). Only add prerequisites where the page genuinely requires prior reading — do not add prerequisites to introductory/index pages.

### "Where to Go Next"

Foundational pages should include a "Where to go next" footer at the bottom:

```markdown
!!! tip "Where to go next"
    Now that you understand [topic], explore:

    - [Advanced topic A](link) — builds directly on this
    - [System Design: X](link) — see this concept applied at scale
    - [Implement from Scratch: X](link) — code it yourself
```

### Connections Section

Every page must include a "Connections" section linking to 3–5 related pages. Prefer deep links (to specific sections) over top-level index links.

## Submitting Content

1. Fork the repository
2. Create a branch: `git checkout -b add/your-topic`
3. Write content using the appropriate template
4. Test locally: `uv run mkdocs serve`
5. Submit a PR with a clear description

### PR Checklist

- [ ] Uses the correct template
- [ ] All required sections are present
- [ ] Math renders correctly
- [ ] Code blocks are valid Python
- [ ] Internal links resolve
- [ ] Frontmatter has title and tags
- [ ] Content is > 100 words (not a stub)
