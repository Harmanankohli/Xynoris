# Contributing to EpochZero

Thank you for your interest in contributing to this ML interview prep repository. This guide covers everything you need to get started.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/<your-username>/EpochZero.git`
3. Create a branch: `git checkout -b feature/your-topic-name`
4. Make your changes
5. Push and open a PR

## PR Process

### Before You Submit

- Ensure your content is accurate and well-sourced
- Follow the file structure and naming conventions used in the repository
- Check that existing content is not duplicated
- Proofread for spelling and grammar
- Run `python scripts/lint_content.py` to check for basic content issues
- For style‑related changes, also run `python scripts/lint_content.py --style`
- If modifying prose in math‑bearing files, run `python scripts/check_frozen_content.py --base main <your-files>` to verify equations and code blocks are intact

### PR Requirements

- One logical change per PR (don't bundle unrelated topics)
- Descriptive title summarizing the change
- Fill out the PR template completely
- Link any related issues using `Closes #<issue-number>`

### Review Process

1. A maintainer will review your PR within 7 days
2. Address any requested changes promptly
3. Once approved, a maintainer will merge your PR
4. Stale PRs with unresolved feedback may be closed after 30 days

## Content Guidelines

### Topic Coverage

Content should cover material commonly asked in ML/AI interviews at top-tier companies. This includes but is not limited to:

- Machine Learning fundamentals
- Deep Learning architectures
- Natural Language Processing
- Computer Vision
- Recommender Systems
- ML System Design
- Probability and Statistics
- Coding challenges related to ML

### Writing Standards

- **Clarity**: Explain concepts in plain language before diving into formalism
- **Accuracy**: Verify technical claims against primary sources
- **Structure**: Use consistent headings, bullet points, and formatting
- **Examples**: Include concrete examples or code snippets where applicable
- **Sources**: Cite papers, textbooks, or authoritative references

### File Naming Conventions

- Use lowercase with hyphens: `transformer-attention.md`
- Group related topics in directories
- Use descriptive names that reflect the content

### Writing Style

All prose under `docs/` should follow the [EpochZero Writing Style Guide](_templates/STYLE.md) — a conversational, authoritative voice inspired by Chip Huyen's writing. Key rules:

- **Conversational formality** — Contractions are fine, use direct address for advice
- **Active voice, present tense** — Default to active constructions
- **Opinions stated, then justified** — State a position, then back it up
- **Trade-offs get explicit framing** — Name the axis (e.g., `**Speed vs. Accuracy**`), present both sides, weigh in
- **Math gets plain-English wrapping** — Intuition sentence before every `$$`, "in plain terms" sentence after
- **Equations are frozen** — Never change LaTeX inside `$…$` or `$$…$$`

See the [Style Guide](_templates/STYLE.md) for the full rules, banned phrases list, and worked exemplars. The [Style Rubric](_templates/STYLE-RUBRIC.md) provides a 15-item checklist that every rewritten article must pass.

### Content Format

Each content file should include:

1. **Title** — Clear topic name
2. **Overview** — Brief introduction to the concept
3. **Key Concepts** — Core ideas broken into digestible sections
4. **Examples** — Worked examples or code
5. **Common Interview Questions** — What interviewers typically ask
6. **References** — Links to papers, articles, or books

## How to Submit Content

### New Topic

1. Check existing issues to see if the topic is already requested
2. Open a [Content Request](../../issues/new?template=content-request.md) issue
3. Wait for maintainer approval before starting work
4. Fork, create a branch, and submit a PR

### Interview Question

1. Open a [Question Submission](../../issues/new?template=question-submission.md) issue
2. Include the question, context, and a reference answer
3. A maintainer will review and integrate it

### Bug Fix

1. Open a [Bug Report](../../issues/new?template=bug-report.md) issue
2. Fork, fix, and submit a PR referencing the issue

## Code of Conduct

Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md). We are committed to providing a welcoming and inclusive experience for everyone.

## Questions?

If you have questions about contributing, open a general issue or reach out to the maintainers. We're happy to help.
