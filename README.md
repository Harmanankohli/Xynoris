# Xynoris

**A build-first path from AI/ML foundations to production systems and credible research.**

## What Is Xynoris?

Xynoris is an open-source curriculum and practice platform for people who want to understand modern AI, build its core machinery, run trustworthy experiments, and prepare for demanding ML roles.

It supports two complementary paths:

- **Builder/research path:** Start with Python and mathematical intuition, implement autodiff and a miniature language model, learn training and systems, reproduce a paper, then complete an original scoped study.
- **Interview path:** Use role, company, and timeline plans to prepare ML theory, coding, system design, GenAI, and behavioral rounds.

The site is broad by design, but the learning loop is simple: **derive, implement, test, measure, explain**. Progress is based on artifacts you can reproduce and defend, not pages you have read.

## Features

- **700+ learning pages** spanning math, classical ML, deep learning, GenAI, systems, coding, research practice, and career preparation
- **Zero-to-Frontier Builder Track** with project-based mastery gates from beginner tooling to original research
- **First-principles implementations** including an autograd engine, neural networks, tokenizers, transformers, inference kernels, and a miniature GPT
- **Research workflows** for reading papers, controlled experiments, ablations, reproducibility, and technical reports
- **50+ ML system design case studies** with architecture diagrams
- **Interactive quizzes** and flashcards for self-assessment
- **Company-specific guides** for big-tech teams, frontier labs, and AI product companies
- **Study plans** for 4-week, 8-week, and 12-week timelines
- **Dark mode** and fully responsive design
- **MathJax** for equations and **Mermaid** for diagrams

## Start Here

- [Zero-to-Frontier Builder Track](docs/study-plans/zero-to-frontier.md) — for durable skill, projects, and research output
- [Study Plans](docs/study-plans/index.md) — for time-bounded interview preparation
- [How to Use Xynoris](docs/how-to-use.md) — for the active learning loop and site features
- [Research Practice](docs/research-practice/index.md) — for papers, experiments, and project execution

## Local Development

```bash
# Clone the repo
git clone https://github.com/HarmananKohli/Xynoris.git
cd Xynoris

# Install dependencies (requires uv: https://docs.astral.sh/uv/)
uv sync

# Serve locally
uv run mkdocs serve
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## Contributing

See [Contributing Guide](docs/contributing.md) for content authoring guidelines.

## License

MIT
