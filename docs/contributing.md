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
    ```text

=== "From Scratch"

    ```python
    import numpy as np
    # Implementation here
    ```text
```

### Math

Inline math: $L(\theta) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$

Block math:

$$
\hat{\theta} = (X^TX)^{-1}X^Ty
$$

???+ eli5 "🧸 Explain Like I'm 5"
    The hat on θ̂ means "our best guess at the slope." X is a table of inputs (features), y is a column of real answers, and the formula finds the exact line through the data that minimizes the total squared gap between the line's predictions and the true values. X^T X captures how features relate to each other; inverting it and multiplying by X^T y finds the bottom of the error valley in one shot — no iterative guessing needed. Think of it as a GPS route calculation: given all the roads (features) and destinations (y), it instantly returns the optimal route.

This is the ordinary least squares solution for linear regression.

### ELI5 Math Explainers


This equation gives the formal version of the idea in ELI5 Math Explainers.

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

linkStyle default stroke:#888,stroke-width:1.5px;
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
- [ ] ELI5 blocks follow all guidelines
- [ ] No broken cross-references
- [ ] Local preview tested at `http://localhost:8000`

## Review Process

### What Happens After You Submit

1. **Automated Checks** (< 5 min): CI pipeline validates:
   * Markdown syntax
   * Internal link integrity
   * Math rendering
   * Code syntax
   * Frontmatter completeness

2. **Content Review** (1-3 days): A maintainer reviews for:
   * Technical accuracy
   * Interview relevance
   * Writing clarity
   * Template compliance

3. **Feedback & Iteration**: Reviewers may request changes via PR comments. Address feedback by pushing new commits to your branch.

4. **Approval & Merge**: Once approved, a maintainer merges your PR. Your content appears on the site within minutes.

### Common Feedback Themes

* **"Add interview angle"**: Every concept needs a section on how it's tested in interviews
* **"Needs code example"**: Technical concepts require working Python implementations
* **"ELI5 too technical"**: ELI5 blocks must avoid jargon and LaTeX
* **"Missing connections"**: Link to 3-5 related pages in the Connections section
* **"Template mismatch"**: Use the right template (concept vs question vs system design)

## Local Testing

### Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/Xynoris.git
cd Xynoris

# Install dependencies (requires uv)
uv sync

# Start local server
uv run mkdocs serve
```

Open `http://localhost:8000` in your browser. The site auto-reloads when you save changes.

### Testing Checklist

Before submitting your PR:

- [ ] All pages load without errors
- [ ] Search finds your new content
- [ ] Math equations render properly
- [ ] Code blocks have syntax highlighting
- [ ] All internal links work (no 404s)
- [ ] Mobile view looks correct (test in responsive mode)
- [ ] ELI5 blocks collapse/expand correctly
- [ ] Progress tracking marks your page completable

### Troubleshooting Local Issues

**Port 8000 already in use?**
```bash
uv run mkdocs serve -a localhost:8001
```

**Changes not reflecting?**
* Hard refresh: Ctrl+Shift+R (Cmd+Shift+R on Mac)
* Clear browser cache
* Restart mkdocs serve

**Math not rendering?**
* Check for unescaped underscores (use `\_` in text)
* Ensure `$` blocks are on their own lines
* Validate LaTeX syntax with an online checker

**Build fails?**
```bash
# Validate your markdown
uv run mkdocs build --strict
# This shows exactly which file/line has errors
```

## Good vs Poor Examples

### ✅ Good Concept Page

* **Clear TL;DR**: "Attention is a weighted sum over values, where weights come from query-key similarity."
* **Concrete analogy**: "Like a search engine scoring documents by relevance to your query."
* **Working code**: Full implementations in scikit-learn and from-scratch
* **Interview angle**: "Interviewers often ask: why is attention better than RNNs for long sequences?"
* **Practical mistakes**: "Forgetting to scale by √d_k causes unstable gradients"

### ❌ Poor Concept Page

* **Vague TL;DR**: "Attention is an important mechanism in neural networks."
* **No analogy**: Jumps straight into equations
* **Incomplete code**: "# Implementation left as exercise"
* **Missing interview angle**: No guidance on how this appears in interviews
* **Generic mistakes**: "Make sure your code is correct"

### ✅ Good Question Page

* **Hint reveals partial path**: "Think about what Q, K, V represent in a retrieval system"
* **Solution walks through reasoning**: Step 1, Step 2, Step 3 with justification
* **Scoring rubric differentiates levels**: Great (mentions scaled dot-product + softmax), Good (mentions similarity weighting), Poor (vague "it focuses on important parts")
* **Follow-ups build on answer**: "Now explain multi-head attention" or "How does this scale to long sequences?"

### ❌ Poor Question Page

* **Hint gives it away**: "The answer is scaled dot-product attention"
* **Solution is just the answer**: "Attention(Q,K,V) = softmax(QK^T/√d_k)V" with no explanation
* **Rubric is pass/fail**: "Either you know it or you don't"
* **No follow-ups**: Ends abruptly after solution

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is comprehensive coverage of ML interview topics important?", "options": ["To memorize everything", "Interviews test breadth across fundamentals, algorithms, systems, and domain-specific knowledge - gaps in any area can eliminate you regardless of strengths elsewhere", "Depth in one area is always sufficient", "Interview topics do not matter"], "correct": 1, "explanation": "Modern ML interviews are multi-dimensional: (1) ML fundamentals (supervised/unsupervised, evaluation, overfitting), (2) algorithms (DSA, DP, graphs), (3) systems (distributed training, serving, monitoring), (4) domain-specific (GenAI, RecSys, CV/NLP), and (5) communication/design. Companies use multi-round formats where each round tests different dimensions. A candidate strong in modeling but weak in coding will fail coding rounds before demonstrating ML depth. Comprehensive preparation ensures you pass all rounds, not just ones matching your strengths. The bar is AND, not OR."}]'></div>
