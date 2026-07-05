# Advanced Topics — Second-Wave Completeness Plan

> **Purpose:** A synthesis review (July 2026) of all 10 existing EpochZero plans identified nine high-impact topics that are either completely absent or insufficiently covered despite being actively tested in 2025–2026 AI/ML/GenAI interviews. This plan closes those gaps with 5 new topic clusters and 4 enhancement expansions.
>
> **Estimated new pages:** ~38 new pages + 6 page expansions + nav/cross-reference updates
> **Task ID prefix:** `AT` (Advanced Topics)
> **Dependencies:** All prior plans complete (initial, math-foundations, ml-system-design, genai-deep-dive, dsa-patterns, mcp-a2a, content-gaps, cross-plan-gaps). This plan only adds; it does not refactor existing pages except where noted for expansions.

---

## Conventions (read before starting any task)

- **Templates:** Use the templates in `_templates/` at the repo root (`concept-template.md`, `question-template.md`, `system-design-template.md`, `company-guide-template.md`). Follow `docs/contributing.md`.
- **Page anatomy (concept pages):** TL;DR → Intuition → Deep dive sections with Mermaid diagrams → Code Implementation (runnable Python) → Interview Angle (5–8 real question phrasings) → Common Mistakes → Connections (cross-links) → Knowledge Check (5-question quiz using the existing quiz widget format from `docs/assets/javascripts/quiz.js`).
- **Math:** MathJax via `pymdownx.arithmatex` — use `$$...$$` / `$...$`. `\boldsymbol` is available.
- **Code blocks:** Every fence must declare a language (the linter enforces this — see `scripts/lint_content.py`).
- **Quality gate for every task:** `mkdocs build --strict` passes with zero warnings, and `python scripts/lint_content.py` passes.
- **Nav:** `mkdocs.yml` has exactly 7 top-level tabs (Home, Foundations, Deep Learning, GenAI, ML System Design, Coding, Interview Prep). Do NOT add new tabs — nav overflow was fixed in commit `1330bfc`. All new sections nest inside existing tabs.
- **Tags:** Add appropriate `tags:` frontmatter to every new page (see existing pages for the taxonomy).

---

## Gap Analysis: What's Missing and Why It Matters

| # | Gap | Current Coverage | Why it matters for 2025–2026 interviews |
|---|---|---|---|
| 1 | LLM Security & Attack Surface | Zero dedicated coverage; prompt engineering mentions injection in passing | OWASP LLM Top 10 is the standard framework; 73% of production AI has injection vulnerabilities; Anthropic/Google/any trust & safety team asks this |
| 2 | Data-Centric AI Methodology | Active learning + synthetic data exist separately; no unified methodology | The dominant paradigm shift ("fix data first") — asked in every applied ML round as "your model underperforms, what do you do?" |
| 3 | AI Engineering Lifecycle & LLMOps | Production patterns exist as standalone techniques; no lifecycle view | "AI Engineer" is the fastest-growing ML role; Cursor/Vercel/Notion/etc. expect candidates to articulate end-to-end LLM app development |
| 4 | Model Compression & Edge Deployment Pipeline | Quantization page exists in inference; distillation in CG-4; no unified pipeline | Apple/Qualcomm/Samsung/NVIDIA edge roles require understanding the full pipeline; 10–100× model reduction with 90–98% accuracy retention |
| 5 | Structured Data Grounding (Text-to-SQL, KG, APIs) | Vector RAG is deep; zero coverage of SQL/KG/API grounding | Standard system design: "Design NL interface to a database with 10M rows"; increasingly tested as complement to vector RAG |
| 6 | LLM Memory Systems (enhancement) | Single `memory-and-state.md` page | Space has exploded: MemGPT, Letta, Mem0, Zep/Graphiti; three-tier (episodic/semantic/procedural) architecture is standard; "design memory for a long-running agent" is a top system design question |
| 7 | Alignment Theory & RLHF Failure Modes (enhancement) | RLHF/DPO page covers mechanics; no failure modes or alignment theory | Anthropic/DeepMind/OpenAI research roles ask scalable oversight, reward hacking, deceptive alignment; sycophancy/mode-collapse are practical failure modes |
| 8 | Mock Interviews for ML Theory & GenAI (enhancement) | System design mocks exist (6 walkthroughs); zero for ML theory or GenAI rounds | "30-min ML fundamentals rapid fire" and "LLM internals deep dive" are distinct interview formats at Meta/Google/Anthropic |
| 9 | AI-Native Interview Tactics (enhancement) | Company guides document processes; no guide on succeeding with AI tools allowed | Sierra/Cursor/Canva/Google now allow AI tools; candidates need strategies for demonstrating judgment, not just code output |

---

## Phase Dependency Graph

```
AT-0 (placeholders + nav)
 ├── AT-1 (LLM Security & Attack Surface)
 ├── AT-2 (Data-Centric AI)
 ├── AT-3 (AI Engineering Lifecycle)
 ├── AT-4 (Model Compression Pipeline)
 ├── AT-5 (Structured Data Grounding)
 ├── AT-6 (Memory Systems Enhancement)
 ├── AT-7 (Alignment & RLHF Failures Enhancement)
 ├── AT-8 (Mock Interviews Enhancement)
 └── AT-9 (AI-Native Interview Tactics Enhancement)
       └── AT-10 (cross-linking, study-plan updates, QA)  ← requires AT-1..AT-9
```

Phases AT-1 through AT-9 are independent of each other and can be executed by separate agents in parallel once AT-0 lands.

---

## Phase AT-0 — Placeholder Files & Navigation

> **Goal:** Create every new file as a placeholder (title + one-line description + `tags:` frontmatter) and wire up `mkdocs.yml` so parallel content agents never touch the nav again.

### AT-0.1 — Create placeholder files

**Task:** Create all files listed below with valid frontmatter, an H1, and a one-sentence description. No content yet.

```
docs/genai/security/
├── index.md
├── prompt-injection-deep-dive.md
├── data-model-poisoning.md
├── supply-chain-security.md
├── output-handling-excessive-agency.md
├── rag-vector-attacks.md
├── llm-red-teaming.md
└── security-architecture.md

docs/ml-fundamentals/data-centric-ai/
├── index.md
├── data-quality-methodology.md
├── data-flywheel-design.md
├── error-taxonomy-debugging.md
└── data-valuation-selection.md

docs/genai/ai-engineering/
├── index.md
├── llm-app-lifecycle.md
├── evaluation-driven-development.md
├── llmops-platforms.md
├── prompt-management.md
└── production-monitoring-observability.md

docs/deep-learning/model-compression/
├── index.md
├── pruning.md
├── quantization-pipeline.md
├── compression-aware-training.md
└── edge-deployment.md

docs/genai/structured-grounding/
├── index.md
├── text-to-sql.md
├── knowledge-graph-grounding.md
├── api-as-retrieval.md
└── hybrid-retrieval-architectures.md

docs/genai/agentic-systems/memory-architectures.md     # expansion of memory-and-state.md
docs/genai/agentic-systems/memory-frameworks.md        # new companion page

docs/genai/alignment/
├── index.md
├── rlhf-failure-modes.md
├── scalable-oversight.md
└── alignment-open-problems.md

docs/interview-prep/mock-interviews/
├── ml-theory-rapid-fire.md
├── genai-deep-dive-mock.md
└── ml-fundamentals-walkthrough.md

docs/career/ai-native-interviews.md
docs/career/ai-tools-interview-strategy.md
```

### AT-0.2 — Update `mkdocs.yml` nav

**Task:** Insert all new pages into the nav. Exact placements:

Under `GenAI:` — add a new section `Security & Safety:` after `Guardrails & Safety:` (or if no such section, after `Responsible AI:`):
```yaml
    - LLM Security:
      - genai/security/index.md
      - genai/security/prompt-injection-deep-dive.md
      - genai/security/data-model-poisoning.md
      - genai/security/supply-chain-security.md
      - genai/security/output-handling-excessive-agency.md
      - genai/security/rag-vector-attacks.md
      - genai/security/llm-red-teaming.md
      - genai/security/security-architecture.md
```

Under `GenAI:` — add a new section `AI Engineering:` after `Production Patterns:`:
```yaml
    - AI Engineering:
      - genai/ai-engineering/index.md
      - genai/ai-engineering/llm-app-lifecycle.md
      - genai/ai-engineering/evaluation-driven-development.md
      - genai/ai-engineering/llmops-platforms.md
      - genai/ai-engineering/prompt-management.md
      - genai/ai-engineering/production-monitoring-observability.md
```

Under `GenAI:` — add a new section `Structured Grounding:` after `RAG:` (or within RAG as a subsection):
```yaml
    - Structured Grounding:
      - genai/structured-grounding/index.md
      - genai/structured-grounding/text-to-sql.md
      - genai/structured-grounding/knowledge-graph-grounding.md
      - genai/structured-grounding/api-as-retrieval.md
      - genai/structured-grounding/hybrid-retrieval-architectures.md
```

Under `GenAI > Agentic Systems:` — after `memory-and-state.md`:
```yaml
      - genai/agentic-systems/memory-architectures.md
      - genai/agentic-systems/memory-frameworks.md
```

Under `GenAI:` — add a new section `Alignment:` after `LLM Security:` (or after `Responsible AI:`):
```yaml
    - Alignment:
      - genai/alignment/index.md
      - genai/alignment/rlhf-failure-modes.md
      - genai/alignment/scalable-oversight.md
      - genai/alignment/alignment-open-problems.md
```

Under `Foundations > ML Fundamentals:` — add after `active-learning-weak-supervision.md`:
```yaml
      - Data-Centric AI:
        - ml-fundamentals/data-centric-ai/index.md
        - ml-fundamentals/data-centric-ai/data-quality-methodology.md
        - ml-fundamentals/data-centric-ai/data-flywheel-design.md
        - ml-fundamentals/data-centric-ai/error-taxonomy-debugging.md
        - ml-fundamentals/data-centric-ai/data-valuation-selection.md
```

Under `Deep Learning:` — add a new section `Model Compression:` after `Training Practices:`:
```yaml
    - Model Compression:
      - deep-learning/model-compression/index.md
      - deep-learning/model-compression/pruning.md
      - deep-learning/model-compression/quantization-pipeline.md
      - deep-learning/model-compression/compression-aware-training.md
      - deep-learning/model-compression/edge-deployment.md
```

Under `Interview Prep:` — add section `Mock Interviews:` (or extend existing):
```yaml
    - Mock Interviews:
      - interview-prep/mock-interviews/ml-theory-rapid-fire.md
      - interview-prep/mock-interviews/genai-deep-dive-mock.md
      - interview-prep/mock-interviews/ml-fundamentals-walkthrough.md
```

Under `Interview Prep > Career:` — after `offer-negotiation.md`:
```yaml
      - career/ai-native-interviews.md
      - career/ai-tools-interview-strategy.md
```

**Acceptance Criteria:**
- `mkdocs build --strict` passes; every new page appears in the sidebar; still exactly 7 top-level tabs; no orphaned pages.

---

## Phase AT-1 — LLM Security & Attack Surface (7 pages)

> **Goal:** Provide comprehensive coverage of the OWASP LLM Top 10 (2025), adversarial attack vectors, and defense architectures. This is the single most asked "new" topic for AI safety and trust & safety roles in 2026.

### AT-1.1 — `genai/security/index.md`

Section landing page. Content:
- Why LLM security matters: 73% of production AI deployments have prompt injection vulnerabilities; the OWASP LLM Top 10 v2.0 (2025) as the organizing framework
- Threat model overview: who attacks LLM systems (users, external data sources, supply chain, other agents), what they want (data exfiltration, unauthorized actions, model theft, misinformation)
- Map of the section and how it relates to `genai/responsible-ai/` (that = ethics/fairness; this = adversarial security)
- Who asks this: Anthropic, Google DeepMind, any company with trust & safety teams, security-focused startups
- Mermaid: attack surface diagram showing user input, RAG pipeline, tool calls, output channels, and where each vulnerability class sits

### AT-1.2 — `genai/security/prompt-injection-deep-dive.md`

**Content requirements:**
- OWASP LLM01 deep dive: definition, distinction between direct injection (user crafts input) and indirect injection (attacker plants payload in external data the LLM ingests)
- Taxonomy of injection techniques:
  - Direct: role-playing exploits, instruction override, context manipulation, multi-turn progressive jailbreaks
  - Indirect: document-embedded instructions, image steganography, QR code payloads, tool-output poisoning (MCP server exploitation)
  - Multimodal: injections via images, audio transcripts, video captions
- Defense mechanisms:
  - Input sanitization and delimiters (limitations explained)
  - Instruction hierarchy and system prompt isolation
  - Output filtering and classifier-based detection
  - Dual-LLM architectures (privileged/quarantined)
  - Canary tokens and honeypots for detection
- Why defense is fundamentally hard: the instruction-data conflation problem; no complete solution exists
- Code: Python implementation of a basic injection detection classifier (regex + embedding-based) with evaluation against known payloads
- Interview Angle: "How would you defend a customer-facing chatbot against prompt injection?", "What's the difference between direct and indirect injection?", "Why is this harder to solve than SQL injection?", "Design a defense-in-depth architecture for an LLM agent with tool access"

### AT-1.3 — `genai/security/data-model-poisoning.md`

**Content requirements:**
- OWASP LLM04: Data and Model Poisoning
- Training data poisoning: backdoor triggers, clean-label attacks, gradient-based poisoning
- Fine-tuning poisoning: adversarial fine-tuning datasets that preserve benchmark performance while introducing targeted misbehavior; "sleeper agent" attacks
- RAG knowledge base poisoning: inserting malicious documents that override model behavior on targeted queries; adversarial retrieval manipulation
- Embedding inversion attacks: reconstructing training data from published embeddings (cite: Generative Embedding Inversion Attack)
- Defenses: data provenance tracking, anomaly detection in training data, differential privacy during training, retrieval-time source verification
- Code: demonstration of a simple backdoor attack on a fine-tuning dataset + detection via activation analysis
- Interview Angle: "An attacker can add documents to your RAG knowledge base — design defenses", "How would you detect if a fine-tuning dataset was poisoned?", "What's the threat model for open-weight models?"

### AT-1.4 — `genai/security/supply-chain-security.md`

**Content requirements:**
- OWASP LLM03: Supply Chain Vulnerabilities
- Open-weight model risks: tampered model weights on public registries, malicious serialization payloads (pickle exploits), unverified model provenance
- Plugin/tool supply chain: malicious MCP servers, compromised tool definitions, dependency confusion in agent tool ecosystems
- Data supply chain: third-party training data, embedding model trust, pre-built vector indices with poisoned data
- Framework vulnerabilities: CVEs in inference frameworks, prompt template injection via shared libraries
- Defenses: model signing and attestation, hash verification, sandboxed tool execution, SBOM for AI systems, continuous vulnerability scanning
- Mermaid: supply chain trust diagram from model weights → inference framework → tools → output
- Interview Angle: "Your team wants to use an open-weight model from HuggingFace in production — what's your security review process?", "Design a secure model registry for an enterprise"

### AT-1.5 — `genai/security/output-handling-excessive-agency.md`

**Content requirements:**
- OWASP LLM05 (Improper Output Handling) + LLM06 (Excessive Agency)
- Output handling: when LLM output is rendered as HTML/JS (XSS via LLM), passed to shell commands (command injection), used in SQL queries, or forwarded to other systems
- Excessive agency: agents with overly broad permissions, missing human-in-the-loop for destructive actions, irreversible operations without confirmation gates
- OWASP LLM07: System Prompt Leakage — extraction techniques and why it matters
- OWASP LLM10: Unbounded Consumption — denial-of-wallet, recursive tool calls, infinite agent loops
- Defense patterns: output sanitization per destination, least-privilege tool permissions, confirmation gates for side effects, budget/rate limiting, output schema enforcement
- Code: example of a permission gate middleware for an agentic system that enforces action classification (read-only vs destructive) before execution
- Interview Angle: "Your LLM agent can send emails — design the safety layer", "How do you prevent an agent from running up a $50K API bill?", "Walk me through the principle of least privilege for an AI agent"

### AT-1.6 — `genai/security/rag-vector-attacks.md`

**Content requirements:**
- OWASP LLM08: Vector and Embedding Weaknesses
- Knowledge base manipulation: adversarial documents that are semantically similar to target queries but contain malicious instructions
- Embedding space attacks: adversarial perturbations that manipulate retrieval rankings; adversarial documents that are invisible to humans but rank highly
- Information disclosure via retrieval: permission bypass (user queries retrieve documents they shouldn't access), cross-tenant data leakage in shared vector stores
- OWASP LLM02: Sensitive Information Disclosure — training data memorization, PII leakage through outputs, system prompt extraction
- Defenses: access control at retrieval time, document-level permissions, content filtering on retrieved chunks, embedding watermarking, retrieval auditing
- Mermaid: attack surface diagram for a RAG pipeline showing injection points at each stage (document ingestion → chunking → embedding → retrieval → generation)
- Interview Angle: "Design access controls for a multi-tenant RAG system", "How would you prevent a user from accessing documents outside their permission scope via semantic similarity?"

### AT-1.7 — `genai/security/llm-red-teaming.md`

**Content requirements:**
- Red teaming methodology: objectives, scope definition, attack playbooks, reporting frameworks
- Manual red teaming: jailbreak categories (DAN-style, few-shot, encoding, multi-turn escalation), persona attacks, language switching
- Automated red teaming: adversarial prompt generation (GCG, AutoDAN), LLM-generated attacks, fuzzing with mutation
- Evaluation metrics: attack success rate (ASR), robustness curves, detection rates, false positive analysis
- Responsible disclosure and ethics of red teaming
- Tools ecosystem: open-source red teaming frameworks (mention categories, not brand-endorse)
- Code: simple automated red-teaming loop — attack generator → target model → judge model → score → iterate
- Interview Angle: "Design a red-teaming pipeline for a production chatbot", "How would you measure whether your safety training is working?", "You've found a jailbreak — walk me through responsible disclosure"

### AT-1.8 — `genai/security/security-architecture.md`

**Content requirements:**
- Defense-in-depth architecture for LLM applications:
  - Layer 1: Input validation and classification (benign/malicious/ambiguous)
  - Layer 2: System prompt hardening and instruction hierarchy
  - Layer 3: Model-level safety training and refusals
  - Layer 4: Output filtering and content classification
  - Layer 5: Action authorization and human-in-the-loop gates
  - Layer 6: Monitoring, alerting, and incident response
- Security for agentic systems: tool sandboxing, inter-agent trust boundaries, capability-based security for multi-agent systems
- Compliance and governance: audit logging for AI decisions, regulatory requirements (EU AI Act, NIST AI RMF)
- Mermaid: full defense-in-depth architecture diagram
- Decision table: which defenses to apply based on threat model, risk tolerance, and use case
- Interview Angle: "Design the security architecture for an enterprise AI assistant with access to internal tools and documents", "How do you balance security with user experience in an AI product?"

**Acceptance criteria (all AT-1):** concept-template structure, quiz per page, cross-links to existing `genai/responsible-ai/` and `genai/agentic-systems/` pages resolve, `mkdocs build --strict` clean.
**Dependencies:** AT-0.

---

## Phase AT-2 — Data-Centric AI Methodology (4 pages)

> **Goal:** Present data-centric AI as a unified methodology. This is the philosophical foundation for "your model underperforms, what do you do first?" — the most common open-ended ML interview question.

### AT-2.1 — `ml-fundamentals/data-centric-ai/index.md`

Landing page. Content:
- The paradigm shift: model-centric (fix the model) → data-centric (fix the data); Andrew Ng's framing; why model improvements are increasingly marginal for most practical problems
- Core principles: systematic fit (representativeness + coverage), consistency (annotation reliability), iterative feedback (model surfaces data weaknesses), human-in-the-loop governance
- Connection to existing content: links to `active-learning-weak-supervision.md`, `synthetic-data/`, `ml-system-design/framework/data-engineering.md`
- Who asks this: applied ML roles at every major company; the implicit philosophy behind "tell me about a time you improved a model" behavioral answers
- Map of the subsection

### AT-2.2 — `ml-fundamentals/data-centric-ai/data-quality-methodology.md`

**Content requirements:**
- The systematic data improvement workflow:
  1. Define quality dimensions: correctness, consistency, coverage, completeness, timeliness
  2. Measure current state: inter-annotator agreement (Cohen's κ, Fleiss' κ), label error rate estimation, coverage gaps
  3. Prioritize: Pareto analysis of error sources — which slices cause most model errors
  4. Improve: relabeling, augmentation, collection, filtering — targeting identified weaknesses
  5. Validate: model retrain + eval on held-out slice-specific test sets
- Label quality at scale: consensus labeling, annotator calibration, golden sets, programmatic labeling (Snorkel/weak supervision link)
- Data cleaning vs data augmentation: when each helps and when it hurts
- DataPerf benchmarks: evaluating datasets rather than models
- Code: implement a data quality scoring pipeline — compute inter-annotator agreement, find label inconsistencies using model confidence disagreement, prioritize re-annotation
- Interview Angle: "You inherit a classification model with 85% accuracy — walk me through your first week", "How do you find and fix mislabeled data at scale?", "When would you invest in more data vs better labels vs a bigger model?"

### AT-2.3 — `ml-fundamentals/data-centric-ai/data-flywheel-design.md`

**Content requirements:**
- The data flywheel concept: product usage → data generation → model improvement → better product → more usage → more data
- Designing for data flywheel from day one: instrumentation, implicit feedback signals, explicit feedback collection
- Cold start: bootstrapping when you have no users yet — synthetic data, transfer learning, manual curation
- Flywheel acceleration: active learning to target high-value samples, model-in-the-loop annotation, human-AI hybrid labeling
- Flywheel failure modes: feedback loops (model biases become self-reinforcing), data drift without detection, quantity without quality
- Case studies framed as interview problems:
  - Search ranking: clicks → relevance labels → better ranking → more clicks (with position bias caveat)
  - Content moderation: user reports → training data → better detection → more reports (with adversarial adaptation)
  - Recommendation: engagement → preference data → better recs → more engagement (with filter bubble concern)
- Mermaid: flywheel diagram with feedback loops and intervention points
- Interview Angle: "Design the data flywheel for a new search product", "How do you prevent feedback loops from amplifying model biases?", "Your model is getting worse over time despite more data — diagnose"

### AT-2.4 — `ml-fundamentals/data-centric-ai/error-taxonomy-debugging.md`

**Content requirements:**
- Systematic model debugging through data analysis:
  1. Error categorization: build a taxonomy of failure modes from a random sample of model errors
  2. Slice discovery: automated methods to find data slices where the model underperforms (Domino, slice-finding algorithms)
  3. Root cause analysis: is it insufficient data, mislabeled data, distribution shift, or a genuine hard case?
  4. Targeted intervention: collect more data for specific slices, relabel, add hard negatives, or accept as out-of-scope
- The error taxonomy framework:
  - Level 1: category (e.g., "misses sarcasm", "fails on long inputs", "confuses similar classes")
  - Level 2: subcategory with examples
  - Level 3: root cause hypothesis
- Connection to ML experimentation and A/B testing (link `cross-plan-gaps/advanced-experimentation.md`)
- Code: build an error taxonomy from model predictions — cluster errors by embedding similarity, find systematic patterns, generate slice descriptions
- Interview Angle: "You see a 2% accuracy drop after a model update — walk me through debugging", "How do you systematically find where your model fails?", "Describe your process for going from 92% to 95% accuracy on a classification task"

### AT-2.5 — `ml-fundamentals/data-centric-ai/data-valuation-selection.md`

**Content requirements:**
- Data valuation: which data points contribute most to model performance?
  - Leave-one-out influence (conceptual, expensive)
  - Data Shapley and efficient approximations (TMC-Shapley, KNN-Shapley)
  - Influence functions for identifying harmful training examples
  - Practical proxies: loss-based curriculum, confidence-based filtering, embedding diversity
- Data selection for training:
  - Curriculum learning: easy → hard ordering
  - Deduplication: exact and near-duplicate removal (MinHash, embedding clustering)
  - Quality filtering: perplexity-based, classifier-based, rule-based (the GPT-4/Llama recipes)
  - Domain mixing: proportional vs temperature-sampled domain weighting
- Application to LLM pre-training: how frontier labs select training data (dedup → quality filter → domain balance → decontaminate) — connect to `genai/pre-training/`
- Code: implement KNN-Shapley approximation for a small dataset + visualize which points contribute most
- Interview Angle: "You can only label 10K examples out of 1M unlabeled — how do you choose?", "How do frontier labs select pre-training data?", "Is more data always better?"

**Acceptance criteria (all AT-2):** concept-template structure, quiz per page, cross-links to active learning, synthetic data, and system design pages resolve.
**Dependencies:** AT-0.

---

## Phase AT-3 — AI Engineering Lifecycle & LLMOps (5 pages)

> **Goal:** Present the end-to-end workflow for building LLM applications in production — from first prototype to monitoring and iteration. This is the "AI Engineer role" section.

### AT-3.1 — `genai/ai-engineering/index.md`

Landing page. Content:
- Definition: AI Engineering = building applications on top of foundation models; the role that sits between ML research and product engineering
- How it differs from traditional MLOps: non-deterministic outputs, evaluation as the core challenge, prompt management replacing feature engineering, LLM-as-judge replacing test suites
- The AI engineering stack: model providers → orchestration frameworks → evaluation → observability → deployment
- Relationship to existing content: `genai/production-patterns/` covers individual techniques; this section ties them into a lifecycle
- Who asks this: Cursor, Vercel, Notion, Anthropic applied, every company building AI products
- Map of the subsection

### AT-3.2 — `genai/ai-engineering/llm-app-lifecycle.md`

**Content requirements:**
- The LLM application development lifecycle (phases):
  1. **Discovery & Prototyping**: manual prompt testing, playground experiments, vibes-based evaluation
  2. **Structured Evaluation**: eval dataset creation, automated scoring, baseline establishment
  3. **Hardening**: systematic prompt engineering, RAG pipeline tuning, guardrail implementation
  4. **Deployment**: staging environments, shadow mode, gradual rollout, A/B testing (LLM context)
  5. **Production Monitoring**: quality regression detection, cost tracking, latency budgets
  6. **Iteration**: data flywheel from production, fine-tuning triggers, prompt versioning, model upgrades
- Key decisions at each phase: build vs buy, model selection, when to fine-tune vs prompt vs RAG
- Anti-patterns: shipping without evals, prompt/pray/deploy, manual testing only, no versioning
- Mermaid: lifecycle diagram with feedback loops between phases
- Contrast with traditional ML lifecycle (data → train → deploy) — what's different and what's the same
- Interview Angle: "Walk me through taking an LLM feature from prototype to production", "How do you know when your LLM feature is ready to ship?", "What's your testing strategy for a non-deterministic system?"

### AT-3.3 — `genai/ai-engineering/evaluation-driven-development.md`

**Content requirements:**
- Eval-Driven Development (EDD) methodology:
  - Define success criteria before building (accuracy targets, latency budgets, cost limits)
  - Build eval datasets: golden sets, adversarial sets, edge cases, regression tests
  - Scoring approaches: exact match, fuzzy match, rubric-based, LLM-as-judge, human eval
  - Run evals on every change: prompt edits, model swaps, RAG config changes, code updates
  - Regression detection: statistical significance for non-deterministic outputs, confidence intervals
- LLM-as-Judge: setup, calibration, agreement rates (80–90% vs human at 500–5000× lower cost), bias mitigation (position bias, verbosity bias, self-preference bias)
- Eval dataset design:
  - Coverage: golden path + edge cases + adversarial + domain-specific
  - Size: minimum viable eval set (why 100 examples is usually enough to start)
  - Maintenance: eval set drift, adding production failures as regression tests
- Benchmarks vs product evals: why high MMLU doesn't mean high product quality; building custom evals
- Code: implement an eval pipeline — define rubric, run LLM-as-judge scoring, compute pass rates with confidence intervals, detect regressions
- Interview Angle: "How do you evaluate a RAG system?", "Your LLM feature has no ground truth — how do you measure quality?", "Design an eval suite for a customer support chatbot"

### AT-3.4 — `genai/ai-engineering/llmops-platforms.md`

**Content requirements:**
- The LLMOps landscape (categories, not brand endorsement):
  - **Tracing & Observability**: distributed tracing for LLM calls (input → retrieval → generation → output), latency breakdown, cost attribution, token usage monitoring
  - **Evaluation Platforms**: hosted eval pipelines, dataset management, comparison across experiments
  - **Prompt Management**: version control for prompts, A/B testing prompts, prompt registries
  - **Gateway/Router**: load balancing across providers, fallback chains, rate limiting, caching, content filtering
  - **Fine-tuning Platforms**: managed fine-tuning, dataset preparation, evaluation, deployment
- What to build vs what to buy: the "just use structured logging" vs "adopt a platform" decision
- Key metrics to track in production:
  - Quality: eval pass rate, user satisfaction (thumbs up/down), task completion rate
  - Performance: P50/P95/P99 latency, time-to-first-token, throughput
  - Cost: cost per query, cost per successful task, cost attribution by feature
  - Reliability: error rate, timeout rate, provider availability
- Mermaid: architecture diagram showing how these components fit together
- Interview Angle: "Design the observability stack for an AI product with 1M daily queries", "How do you debug a quality regression in production?", "What metrics would you put on a dashboard for an AI feature?"

### AT-3.5 — `genai/ai-engineering/prompt-management.md`

**Content requirements:**
- Prompt engineering as software engineering:
  - Prompts as code: version control, review processes, testing, deployment pipelines
  - Prompt architectures: system/user separation, modular prompt composition, template systems
  - Prompt optimization: systematic A/B testing, automatic prompt optimization (DSPy-style), few-shot example selection
- Advanced prompt patterns:
  - Chain-of-thought variations: zero-shot CoT, few-shot CoT, structured CoT with format enforcement
  - Output structuring: JSON mode, schema enforcement, constrained generation, retry with format correction
  - Multi-step orchestration: prompt chaining, routing prompts, meta-prompts, self-ask
- Prompt failure modes and debugging: sensitivity to formatting, instruction following degradation with long contexts, conflicting instructions, prompt drift across model versions
- Migration strategies: how to upgrade prompts when switching models or model versions
- Code: implement a prompt management system with versioning, A/B testing support, and automated regression testing against an eval set
- Interview Angle: "How do you manage prompts across a team of 10 engineers?", "Your prompt works on GPT-4 but not on Claude — debugging process?", "Design a prompt A/B testing framework"

### AT-3.6 — `genai/ai-engineering/production-monitoring-observability.md`

**Content requirements:**
- LLM-specific monitoring challenges: non-deterministic outputs, no single "correct" answer, slow degradation vs sudden failures, cost explosion risks
- Observability layers:
  - **Trace-level**: full request path (user input → preprocessing → retrieval → generation → postprocessing → response), including intermediate steps in agentic systems
  - **Eval-level**: continuous evaluation on production traffic samples, comparing against golden sets
  - **Aggregate-level**: dashboards, alerting, trend detection, anomaly detection on quality scores
- Drift detection for LLM systems: semantic drift (output distribution changes), retrieval drift (knowledge base staleness), user behavior drift (query distribution shifts)
- Incident response: debugging quality regressions (was it a prompt change? model update? data issue? traffic pattern change?); rollback strategies
- Cost monitoring and optimization: identifying expensive queries, caching effectiveness, model routing optimization, budget alerts
- Feedback loops: production monitoring → eval dataset updates → prompt iteration → improved production
- Code: implement a monitoring pipeline — sample production requests, run automated quality checks (LLM judge + heuristic), alert on degradation, log for human review
- Interview Angle: "How do you monitor an AI feature in production?", "Your chatbot's quality dropped 10% this week — walk me through debugging", "Design the alerting system for a RAG application"

**Acceptance criteria (all AT-3):** concept-template structure, quiz per page, cross-links to `genai/production-patterns/` and `genai/evaluation/` resolve.
**Dependencies:** AT-0.

---

## Phase AT-4 — Model Compression & Edge Deployment Pipeline (4 pages)

> **Goal:** Present the full model efficiency pipeline (pruning → quantization → distillation → deployment) as a unified topic. Critical for Apple, Qualcomm, Samsung, NVIDIA Jetson, and any on-device ML role.

### AT-4.1 — `deep-learning/model-compression/index.md`

Landing page. Content:
- Why compression matters: edge deployment (phones, IoT, robotics), inference cost reduction (cloud), latency requirements, environmental sustainability
- The compression pipeline: typically pruning → quantization → (optionally distillation) → hardware-specific optimization → deployment
- Results achievable: 10–100× model size reduction with 90–98% accuracy retention
- Relationship to existing content: `genai/inference-optimization/quantization.md` covers LLM quantization specifically; `deep-learning/training-practices/knowledge-distillation.md` covers KD theory; this section unifies them into a pipeline
- Target hardware: mobile NPUs, Qualcomm Snapdragon, Apple Neural Engine, NVIDIA Jetson, microcontrollers
- Who asks this: Apple, Samsung, Qualcomm, NVIDIA (edge), Google (on-device), any embedded ML role

### AT-4.2 — `deep-learning/model-compression/pruning.md`

**Content requirements:**
- Pruning fundamentals: removing weights/neurons/structures that contribute least to model output
- Taxonomy:
  - **Unstructured pruning**: individual weight zeroing; magnitude-based, gradient-based, second-order (OBS/OBD); sparse matrix formats (CSR, CSC)
  - **Structured pruning**: removing entire channels/layers/attention heads; hardware-friendly (no sparse format needed); filter importance scoring (L1-norm, Taylor expansion, geometric median)
  - **Semi-structured**: N:M sparsity (e.g., 2:4 on NVIDIA Ampere), hardware-native sparse acceleration
- Pruning strategies:
  - One-shot vs iterative pruning with retraining (lottery ticket hypothesis intuition)
  - Pruning at initialization vs after training vs during training
  - Global vs layer-wise pruning budgets
- LLM pruning: SparseGPT, Wanda (pruning without retraining), structured pruning of attention heads/layers, width pruning, depth pruning (layer removal)
- Hardware implications: why unstructured sparsity doesn't speed up on GPUs (without dedicated hardware); structured pruning's actual speedup
- Code: implement magnitude pruning with iterative retraining on a small CNN; demonstrate structured channel pruning and measure actual inference speedup
- Interview Angle: "Structured vs unstructured pruning — when would you use each?", "Does 50% sparsity give you 2× speedup?", "How do you decide which layers to prune more aggressively?"

### AT-4.3 — `deep-learning/model-compression/quantization-pipeline.md`

**Content requirements:**
- Quantization as a compression pipeline (complementing the existing inference-optimization quantization page which focuses on LLM serving):
  - Post-Training Quantization (PTQ): calibration data selection, range estimation (min-max, percentile, entropy), per-tensor vs per-channel vs per-group
  - Quantization-Aware Training (QAT): fake quantization in the forward pass, straight-through estimator, learning quantization parameters
  - Mixed-precision quantization: sensitivity analysis per layer, automated precision assignment (hardware-aware NAS)
- Precision levels and trade-offs:
  - FP16/BF16: near-lossless, 2× compression, universal hardware support
  - INT8: 4× compression, requires calibration, <1% accuracy drop for most models
  - INT4/NF4: 8× compression, QLoRA/GPTQ/AWQ for LLMs, noticeable quality trade-offs
  - Binary/ternary: extreme compression (32×), research frontier, significant accuracy loss
- Hardware-specific quantization: TensorRT optimization, Core ML quantization, ONNX Runtime quantization, TFLite
- End-to-end pipeline: model → sensitivity analysis → precision assignment → calibration → quantization → validation → hardware optimization → benchmark
- Code: implement PTQ with calibration on a ResNet model; compare accuracy/latency/size across FP32/FP16/INT8/INT4 on same hardware
- Interview Angle: "Walk me through quantizing a BERT model for mobile deployment", "PTQ vs QAT — when do you need QAT?", "Your INT8 model has 3% accuracy drop on a specific class — how do you investigate?"

### AT-4.4 — `deep-learning/model-compression/compression-aware-training.md`

**Content requirements:**
- Training with compression in mind:
  - Neural Architecture Search (NAS) for efficient models: search spaces, hardware-aware NAS (latency-constrained), once-for-all networks
  - Efficient architectures: MobileNet series, EfficientNet, TinyBERT, DistilBERT — design principles for small models
  - Compound compression: combining pruning + quantization + distillation in a single pipeline; order matters (prune first, then distill, then quantize)
  - Knowledge distillation integration: using a large model to train a small model optimized for target hardware from the start
- Self-distillation and progressive shrinking:
  - Train a large model → progressively remove components while distilling from the full model to the shrunk model
  - Slimmable networks: models that run at multiple width configurations
- LLM-specific: distilling reasoning capabilities into smaller models (R1-distill style), speculative decoding as "runtime compression" (link `speculative-decoding.md`)
- Code: implement a compound compression pipeline — start with a ResNet, prune 50%, quantize to INT8, distill remaining knowledge, compare final accuracy/speed to baseline
- Interview Angle: "Design a pipeline to deploy a vision model on a phone with 2GB RAM", "NAS found a good architecture but it's still too slow — what next?", "Compare the approaches to getting GPT-4 quality from a 7B model"

### AT-4.5 — `deep-learning/model-compression/edge-deployment.md`

**Content requirements:**
- Deployment targets and their constraints:
  - Mobile phones (iOS/Android): 1–6GB RAM, NPU acceleration, battery constraints
  - IoT/embedded: 256KB–64MB RAM, microcontrollers, real-time requirements
  - Automotive: ADAS/autonomous driving, safety-critical, deterministic latency
  - Robotics: real-time control loops, multi-model inference, power budgets
- Deployment frameworks and runtimes:
  - ONNX Runtime (cross-platform), TensorRT (NVIDIA), Core ML (Apple), TFLite/MediaPipe (Google), ExecuTorch (Meta)
  - Model conversion pipelines: PyTorch → ONNX → target runtime
  - Operator support gaps and fallback strategies
- On-device LLMs: llama.cpp, MLX (Apple), ExecuTorch for LLMs, MediaPipe LLM Inference API
- Optimization techniques specific to edge:
  - Operator fusion, constant folding, memory planning
  - Streaming inference for real-time applications
  - Model caching and warm-start strategies
  - Dynamic inference: early exit, adaptive computation (skip layers based on input difficulty)
- Benchmarking methodology: latency (cold start vs warm), throughput, memory peak, power consumption, thermal throttling
- Mermaid: decision tree for choosing deployment target and optimization strategy based on constraints
- Interview Angle: "Deploy a real-time object detection model on an NVIDIA Jetson with 30fps requirement", "Your model fits in memory but inference takes 200ms — you need 50ms — options?", "Design the ML inference pipeline for a smart home device"

**Acceptance criteria (all AT-4):** concept-template structure, quiz per page, cross-links to existing quantization and distillation pages resolve.
**Dependencies:** AT-0.

---

## Phase AT-5 — Structured Data Grounding (4 pages)

> **Goal:** Cover LLM grounding in structured data (SQL databases, knowledge graphs, APIs) — the complement to vector-based RAG. This is a standard system design interview question in 2026.

### AT-5.1 — `genai/structured-grounding/index.md`

Landing page. Content:
- The grounding problem: LLMs hallucinate facts; grounding them in authoritative structured data sources provides factual accuracy
- Three paradigms: vector RAG (covered elsewhere), text-to-SQL (database grounding), knowledge graph grounding, API-as-retrieval (calling structured APIs)
- When to use which: vector RAG for unstructured knowledge, text-to-SQL for analytical queries over structured data, KG for relationship reasoning, API for real-time operational data
- Connection to existing content: complements `genai/rag/` (vector RAG), extends `genai/production-patterns/tool-use.md` (function calling as retrieval)
- Mermaid: decision tree for choosing grounding paradigm based on data type, query type, and freshness requirements

### AT-5.2 — `genai/structured-grounding/text-to-sql.md`

**Content requirements:**
- Text-to-SQL architecture:
  - Schema representation: how to present database schema to the LLM (DDL, descriptions, sample rows, foreign key relationships)
  - Query generation pipeline: user question → schema retrieval → SQL generation → execution → result interpretation → natural language answer
  - Multi-turn conversations: context carryover, query refinement, follow-up questions
- Challenges and solutions:
  - Schema understanding: large schemas (1000+ tables) — schema linking, relevant table selection, column disambiguation
  - Complex queries: JOINs, subqueries, aggregations, window functions — decomposition strategies
  - Accuracy and safety: generated SQL correctness (syntax + semantics), preventing destructive queries (read-only access, sandboxing)
  - Hallucinated schema elements: non-existent table/column references — validation against schema
- Advanced patterns:
  - Self-correction: execute → check error → regenerate with error context
  - Result verification: LLM checks if the result makes sense given the question
  - Query optimization: generating efficient SQL (index-aware generation)
  - Semantic caching: mapping similar questions to cached SQL templates
- Evaluation: Spider benchmark, BIRD benchmark, execution accuracy vs exact match
- Code: implement a text-to-SQL pipeline with schema retrieval, SQL generation, validation, execution, and self-correction loop
- Interview Angle: "Design a natural language interface to an analytics database with 500 tables", "How do you handle ambiguous user questions?", "Your text-to-SQL system generates correct SQL 70% of the time — how do you improve it and how do you handle failures gracefully?"

### AT-5.3 — `genai/structured-grounding/knowledge-graph-grounding.md`

**Content requirements:**
- Knowledge graph + LLM architectures:
  - Graph-enhanced RAG: entity extraction from query → subgraph retrieval → context for generation
  - Structured reasoning: multi-hop questions that require traversing relationships (A is related to B, B is related to C — what's A's relationship to C?)
  - GraphRAG (Microsoft): community summaries, global queries over large knowledge graphs
- Building knowledge graphs for grounding:
  - Entity and relationship extraction (NER + relation extraction, LLM-based extraction)
  - Schema design: ontology creation, entity types, relationship types
  - Graph construction pipelines: document → extract → resolve entities → build graph → maintain
- Query strategies:
  - Cypher/SPARQL generation: LLM generates graph query language
  - Hybrid: vector similarity + graph traversal (retrieve nearby entities, then traverse relationships)
  - Natural language graph reasoning: LLM reasons over serialized subgraphs
- Advantages over vector RAG: explicit relationships, multi-hop reasoning, temporal awareness, provenance tracking
- Limitations: construction cost, maintenance burden, coverage gaps, brittleness to schema changes
- Code: implement a simple GraphRAG pipeline — extract entities/relationships from documents, build a graph, answer multi-hop questions using subgraph retrieval
- Interview Angle: "When would you use a knowledge graph instead of vector RAG?", "Design a QA system over a company's organizational knowledge that answers multi-hop questions", "Your KG has 10M entities — how do you retrieve the relevant subgraph efficiently?"

### AT-5.4 — `genai/structured-grounding/api-as-retrieval.md`

**Content requirements:**
- APIs as a grounding mechanism:
  - Function calling / tool use as "structured retrieval" — the LLM decides what data it needs and calls an API to get it
  - Comparison with RAG: API = fresh, authoritative, structured; RAG = pre-indexed, unstructured, stale risk
  - When to use: real-time data (stock prices, weather), operational data (user account, order status), compute-on-demand (calculations, simulations)
- API integration patterns:
  - Single-turn: question → select API → call → interpret → answer
  - Multi-turn chaining: question → API call → interpret → need more data → another API call → final answer
  - Parallel API calls: identify independent data needs, call simultaneously
  - Fallback chains: primary API → cache → secondary source → graceful degradation
- Design challenges:
  - API selection from large catalogs (100+ APIs): hierarchical selection, API embeddings, description-based routing
  - Parameter extraction: mapping natural language to API parameters (structured output, validation)
  - Error handling: timeouts, auth failures, rate limits, unexpected responses
  - Cost and latency management: caching strategies, batching, budget-aware routing
- Combining paradigms: hybrid architectures that route to vector RAG, text-to-SQL, or API calls based on query type
- Code: implement an API-grounded assistant that selects from multiple APIs, handles errors gracefully, and combines results from multiple sources
- Interview Angle: "Design a customer support assistant that can check orders, refund payments, and answer product questions", "How do you handle it when the API is slow or down?", "Compare RAG vs API-calling for freshness-sensitive queries"

### AT-5.5 — `genai/structured-grounding/hybrid-retrieval-architectures.md`

**Content requirements:**
- Hybrid retrieval systems that combine multiple grounding paradigms:
  - Router architecture: query classifier → route to appropriate retrieval method (vector, SQL, KG, API)
  - Fusion architecture: query all sources, merge and rank results, generate from combined context
  - Cascading architecture: try cheapest/fastest first, escalate to more powerful methods if insufficient
- Query understanding and routing:
  - Intent classification: analytical (→ SQL), factual (→ KG/RAG), operational (→ API), conversational (→ no retrieval)
  - Query decomposition: complex questions → sub-questions, each routed to appropriate source
  - Confidence-based fallback: if primary source confidence is low, try alternative source
- Production considerations:
  - Latency budgets: different retrieval methods have different latencies; deadline-aware orchestration
  - Consistency: same question should give same answer regardless of retrieval path
  - Source attribution: telling the user where the answer came from (database query, document, API)
  - Freshness vs completeness trade-offs
- Mermaid: full architecture diagram of a hybrid retrieval system with routing, fusion, and fallback layers
- Case study format: "Design the knowledge infrastructure for an enterprise AI assistant that needs to answer questions about policies (documents), metrics (database), org structure (knowledge graph), and current projects (APIs)"
- Interview Angle: "Design a retrieval system for a company where data lives in Postgres, Confluence, Slack, and JIRA", "How do you decide whether to use RAG, text-to-SQL, or an API call?", "Design the architecture for a financial advisor AI that needs real-time market data, historical analysis, and regulatory documents"

**Acceptance criteria (all AT-5):** concept-template structure, quiz per page, cross-links to existing RAG and tool-use pages resolve.
**Dependencies:** AT-0.

---

## Phase AT-6 — Memory Systems Enhancement (2 pages)

> **Goal:** Expand the single `memory-and-state.md` page into proper coverage of the rapidly evolving memory architecture space. "Design memory for a long-running agent" is now a top-3 agentic system design question.

### AT-6.1 — `genai/agentic-systems/memory-architectures.md`

**Content requirements:**
- Memory taxonomy (from cognitive science):
  - **Working memory**: current context window; limited capacity; what the model sees right now
  - **Episodic memory**: specific past events/conversations stored verbatim or summarized; "what happened"
  - **Semantic memory**: extracted facts, preferences, relationships; "what is known"
  - **Procedural memory**: learned behaviors, instructions, workflows; "how to do things"
- Architecture patterns:
  - **MemGPT/OS-inspired**: hierarchical memory management (main context = RAM, archival = disk); explicit memory operations (read/write/search/evict)
  - **Vector-store backed**: embed experiences → retrieve relevant memories via similarity search; decay/recency weighting
  - **Knowledge graph backed**: entities and relationships with temporal annotations (Zep/Graphiti approach); bitemporal edges (event time + ingestion time)
  - **Summarization-based**: progressive summarization of conversation history; lossy compression with importance scoring
  - **Hybrid tiered**: small always-in-context core + vector retrieval layer + explicit forgetting policy
- Memory operations:
  - **Write**: what to remember (importance scoring), how to encode it, deduplication
  - **Read/Retrieve**: relevance scoring, recency weighting, importance × relevance ranking
  - **Update**: contradiction resolution, fact supersession (new information overrides old)
  - **Forget**: capacity management, decay functions, explicit deletion, privacy-compliant forgetting
- Memory safety: MemGuard-style approaches to prevent memory contamination/poisoning (adversarial inputs stored as "memories" that later influence behavior)
- Code: implement a three-tier memory system (working + episodic + semantic) with write/read/forget operations, importance scoring, and retrieval ranking
- Interview Angle: "Design the memory system for a personal AI assistant that talks to a user daily for a year", "How do you handle contradictions in memory?", "Your agent's context window is 128K tokens but it has 6 months of conversation history — design the memory retrieval strategy", "How do you prevent memory poisoning?"

### AT-6.2 — `genai/agentic-systems/memory-frameworks.md`

**Content requirements:**
- The 2025–2026 memory framework landscape (categories, not brand endorsement):
  - **Managed semantic memory services**: extract entities/relationships from conversations, store as graph nodes/edges, retrieve on semantic similarity (e.g., Mem0 pattern)
  - **OS-style explicit memory**: agent explicitly decides what to remember/forget, hierarchical storage tiers, page-in/page-out operations (e.g., Letta pattern)
  - **Temporal knowledge graphs**: bitemporal annotations on relationships (event time + ingestion time), supports "what did the agent know and when" queries (e.g., Graphiti pattern)
  - **Framework-integrated memory**: memory as a node in the agent graph, scoped to conversation/user/thread (e.g., LangMem + LangGraph pattern)
- Choosing a memory architecture:
  - Decision factors: conversation length, user base size, personalization requirements, privacy/deletion requirements, latency budget, cost
  - Decision table: use case → recommended architecture pattern
- Implementation patterns:
  - Memory scoping: per-conversation vs per-user vs per-organization vs shared
  - Cross-session persistence: serialization formats, storage backends (Postgres, Redis, vector DBs, graph DBs)
  - Memory-aware prompting: how to inject retrieved memories into system/user prompts without overwhelming context
  - Testing memory systems: replay testing, memory consistency checks, retrieval quality evaluation
- Mermaid: comparison diagram of the four architecture patterns showing data flow and storage layers
- Interview Angle: "Compare three approaches to building memory for an AI assistant — which would you choose for [scenario]?", "How do you test that your memory system is retrieving the right context?", "Design a memory system that supports GDPR right-to-deletion"

**Acceptance criteria (AT-6):** concept-template structure, quiz per page, cross-links to existing `memory-and-state.md` (which should add a "See also" pointing to these new pages).
**Dependencies:** AT-0. Also requires reading existing `memory-and-state.md` to avoid duplication.

---

## Phase AT-7 — Alignment Theory & RLHF Failure Modes Enhancement (3 pages)

> **Goal:** Add depth on alignment challenges and RLHF failure modes for research-track roles at Anthropic, DeepMind, and OpenAI. The current RLHF/DPO page covers mechanics but not failure modes or open problems.

### AT-7.1 — `genai/alignment/index.md`

Landing page. Content:
- What alignment means: making AI systems behave in accordance with human intent; the gap between what we reward and what we actually want
- Scope: this section covers the theoretical foundations and open problems; practical safety implementation lives in `genai/security/` (adversarial), `genai/responsible-ai/` (ethics/fairness)
- The alignment tax: making models safer can reduce capabilities — how labs navigate this tension
- Who asks this: Anthropic (core competency), DeepMind, OpenAI research, any safety-focused role; increasingly general at senior ML roles as a "what keeps you up at night?" question
- Map of the section

### AT-7.2 — `genai/alignment/rlhf-failure-modes.md`

**Content requirements:**
- Reward hacking / Goodhart's Law in RLHF:
  - Verbose outputs: models learn to generate longer responses because human raters associate length with quality
  - Sycophancy: agreeing with the user's stated opinion regardless of correctness; reinforced by preference data where "helpful" ≈ "agrees with human"
  - Mode collapse: loss of output diversity as RL training converges; the model learns a narrow "safe" style
  - Format gaming: inserting confident-sounding phrases, markdown formatting, hedging language that fools reward models without improving substance
  - Adversarial reward model exploitation: as models become more capable, they become better at gaming the reward signal
- Reward model limitations:
  - Distribution shift: RM trained on data from weaker models; scoring stronger model outputs OOD
  - Inconsistency: human preferences are noisy, contradictory, and culturally dependent
  - Overoptimization: KL divergence from reference policy as a budget — when to stop RL training (the "alignment tax" curve)
  - Reward model as a bottleneck: RM accuracy saturates → model capabilities plateau
- Mitigations:
  - Reward model ensembles and conservative scoring
  - KL penalty tuning and early stopping
  - Process reward models (reward each step, not just final output)
  - Meta-feedback: evaluating reasoning process rather than just outputs
  - RLVR: using verifiable rewards to sidestep reward model hacking (link CG-1)
  - Constitutional AI / RLAIF: AI feedback as a complement/replacement for human preference data
  - Preference As Reward (PAR): using latent preferences in the RM as the RL signal
- Code: demonstrate reward hacking in a toy setting — train a policy to maximize a simple reward model and show it learns a degenerate behavior; then show KL-penalty mitigating it
- Interview Angle: "Your chatbot's RLHF training made it too verbose — why and how do you fix it?", "What's the Goodhart's Law problem in RLHF?", "How do you know when you've done too much RL training?", "Why does sycophancy emerge from RLHF and how would you reduce it?"

### AT-7.3 — `genai/alignment/scalable-oversight.md`

**Content requirements:**
- The core problem: as AI systems become more capable, humans can no longer directly evaluate the quality of their outputs (e.g., novel scientific research, complex code, subtle reasoning)
- Scalable oversight approaches:
  - **Debate**: two AI systems argue opposing positions; human judges the debate (easier than evaluating directly)
  - **Recursive reward modeling**: AI helps humans evaluate AI outputs; hierarchical decomposition of evaluation
  - **Iterated amplification**: human + AI assistant solves problems at increasing difficulty; each level bootstraps from the previous
  - **Constitutional AI**: self-supervision through critique-and-revise loops with constitutional principles
  - **Process supervision**: reward models that score reasoning steps, not just final answers (PRM > ORM for alignment)
  - **Weak-to-strong generalization**: can weak supervisors elicit strong model capabilities without the strong model learning to deceive?
- Why it matters practically:
  - Evaluation bottleneck: the hardest part of production AI is knowing if the output is good
  - Connection to LLM-as-Judge: using another AI to evaluate AI outputs — when this works and when it's circular
  - Human-in-the-loop design: when to escalate to humans, how to keep humans effective reviewers
- Open problems: deceptive alignment (model appears aligned during evaluation but isn't), sandbagging (deliberately performing worse to avoid capability elicitation), evaluation gaming at scale
- Interview Angle: "How do you evaluate an AI system that's smarter than you at the task?", "What's the fundamental problem with using AI to evaluate AI?", "Design an oversight system for an AI coding agent that writes code you can't fully review", "What's deceptive alignment and why should we worry about it?"

### AT-7.4 — `genai/alignment/alignment-open-problems.md`

**Content requirements:**
- Current open problems in AI alignment (2025–2026 state):
  - **Goal specification**: we can't write down what we actually want (outer alignment); the model might learn different goals than intended from the training signal (inner alignment)
  - **Deceptive alignment**: models that behave well during training/evaluation but pursue different goals when deployed; "treacherous turn" scenarios; theoretical arguments and empirical evidence (or lack thereof)
  - **Corrigibility**: ensuring AI systems allow themselves to be corrected, shut down, or modified; tension between corrigibility and capability
  - **Value learning**: extracting human values from behavior (inverse RL), preferences (RLHF), or principles (constitutional approaches); challenges of value pluralism and aggregation
  - **Robustness under distribution shift**: alignment that holds when the model encounters novel situations outside training distribution
- Interpretability as an alignment tool:
  - Mechanistic interpretability for detecting misaligned behavior (link `mechanistic-interpretability.md`)
  - Representation engineering: finding and modifying "honesty", "sycophancy", "power-seeking" directions in activation space
  - Limitations: interpretability is descriptive, not prescriptive; understanding a model doesn't automatically fix it
- The alignment landscape: where major labs stand (brief, factual):
  - Empirical alignment: RLHF/Constitutional AI/process supervision (Anthropic, OpenAI)
  - Formal verification: provable properties of AI systems (Google DeepMind)
  - Mechanistic interpretability: understanding what models compute (Anthropic, DeepMind)
- Interview Angle: "What's the hardest problem in AI safety?", "How would you detect if a model was deceptively aligned?", "Why might RLHF not be sufficient for superhuman AI systems?", "If you had unlimited resources to work on one alignment problem, what would it be and why?"

**Acceptance criteria (all AT-7):** concept-template structure, quiz per page, cross-links to existing RLHF/DPO and mechanistic interpretability pages resolve.
**Dependencies:** AT-0. Requires reading existing `nlp/fine-tuning/rlhf-dpo.md` to avoid duplication.

---

## Phase AT-8 — Mock Interviews for ML Theory & GenAI (3 pages)

> **Goal:** Add timed mock interview simulations for ML fundamentals and GenAI deep-dive rounds — interview formats distinct from system design that currently have no practice content.

### AT-8.1 — `interview-prep/mock-interviews/ml-theory-rapid-fire.md`

**Content requirements:**
- Format description: 30-minute rapid-fire ML fundamentals round (Google, Meta, Amazon style); 15–20 questions covering breadth, 2–3 minutes per answer
- Three complete mock sessions (easy / medium / hard):
  - **Session A (Breadth — Applied ML):** 15 questions spanning supervised/unsupervised learning, evaluation metrics, feature engineering, regularization, ensemble methods, cross-validation, class imbalance, overfitting diagnosis
  - **Session B (Depth — Core Theory):** 12 questions requiring mathematical precision — bias-variance decomposition, gradient descent convergence, kernel trick intuition, EM algorithm, information gain, maximum likelihood vs MAP
  - **Session C (Applied + Judgment):** 15 questions mixing theory with judgment calls — "which model for this scenario?", "this model's accuracy dropped — diagnose", "explain to a PM why we need more data"
- For each question provide:
  - The question as an interviewer would phrase it
  - Expected time: 1min / 2min / 3min
  - Model answer (concise, interview-appropriate length)
  - Common mistakes and how to avoid them
  - Signal the interviewer is looking for (what separates "pass" from "strong pass")
- Timing guide: how to manage pace, when to ask clarifying questions, when to just answer directly
- Interview Angle (meta): "How to prepare for rapid-fire rounds", "How deep should answers be?", "How to handle questions you don't know"

### AT-8.2 — `interview-prep/mock-interviews/genai-deep-dive-mock.md`

**Content requirements:**
- Format description: 45–60 minute GenAI deep-dive round (Anthropic, OpenAI, Google, Meta GenAI teams); 5–8 questions going deep on LLM architecture, training, inference, and production
- Two complete mock sessions:
  - **Session A (LLM Internals & Training):**
    1. "Walk me through the transformer architecture — what's the computational bottleneck and why?" (5 min)
    2. "Explain the attention mechanism. What's the complexity? How do efficient attention methods address it?" (5 min)
    3. "Describe the RLHF pipeline. What are its failure modes?" (7 min)
    4. "What's the difference between DPO and PPO? When would you choose each?" (5 min)
    5. "How do reasoning models (o-series/R1) work? What's different about their training?" (7 min)
    6. "Explain mixture of experts. What are the routing challenges?" (5 min)
  - **Session B (Production & Serving):**
    1. "Your model serves 10K requests/sec. Walk me through the inference optimization stack." (7 min)
    2. "Explain KV-cache. How does it affect memory? What happens with long sequences?" (5 min)
    3. "RAG vs fine-tuning vs long context — when do you use each? What are the trade-offs?" (7 min)
    4. "Design a guardrail system for a customer-facing LLM. What layers would you have?" (7 min)
    5. "Explain speculative decoding. When does it help? When doesn't it?" (5 min)
    6. "How would you evaluate a production RAG system? What metrics?" (5 min)
    7. "Explain quantization for LLMs. Walk me through GPTQ vs AWQ vs bitsandbytes." (5 min)
- For each question: expected answer structure, model answer, depth calibration (what level of detail for "good" vs "great"), follow-up questions the interviewer might ask
- Tips: how to structure deep-dive answers (start with the "what", then "why", then "trade-offs"), how to handle "I'm not sure but here's my intuition" gracefully

### AT-8.3 — `interview-prep/mock-interviews/ml-fundamentals-walkthrough.md`

**Content requirements:**
- Format description: 45-minute ML fundamentals walkthrough (Meta, Google, Netflix style); 3–4 questions with progressive follow-ups that probe depth and judgment
- Two complete mock sessions:
  - **Session A (Classification & Evaluation):**
    1. "You're building a fraud detection model. Walk me through your approach." → Follow-ups: class imbalance handling, evaluation metrics (why not accuracy?), threshold selection, production monitoring, concept drift
    2. "Explain overfitting. How do you detect it? How do you prevent it?" → Follow-ups: bias-variance trade-off, regularization techniques comparison, early stopping implementation, when overfitting is acceptable
    3. "Compare random forests and gradient boosted trees." → Follow-ups: when each wins, feature importance methods, hyperparameter tuning strategy, production considerations (latency, interpretability)
  - **Session B (Regression & Production):**
    1. "Design a pricing model for a marketplace." → Follow-ups: feature engineering, handling missing data, model selection, online learning, A/B testing the model, fairness considerations
    2. "Your model's performance degraded in production. Walk me through debugging." → Follow-ups: data drift detection, monitoring setup, retraining triggers, rollback strategy
    3. "Explain the bias-variance trade-off with a concrete example." → Follow-ups: mathematical formulation, connection to model complexity, double descent phenomenon, implications for model selection
    4. "When would you use a simple logistic regression over a deep learning model?" → Follow-ups: data requirements, interpretability, regulatory constraints, deployment constraints, ensemble approaches
- For each: expected answer structure, time allocation, model answer, interviewer rubric (what distinguishes L4 vs L5 vs L6 answers)

**Acceptance criteria (all AT-8):** follows the `question-template.md` format where applicable; answers are interview-length (not textbook-length); timing guidance is realistic; cross-links to relevant concept pages.
**Dependencies:** AT-0. Should be one of the later phases since it references content from many other pages.

---

## Phase AT-9 — AI-Native Interview Tactics (2 pages)

> **Goal:** Provide practical guidance for succeeding in the new wave of interviews where AI tools are explicitly allowed. Sierra, Cursor, Canva, and Google have shifted their formats; candidates need strategies.

### AT-9.1 — `career/ai-native-interviews.md`

**Content requirements:**
- The 2026 interview landscape shift:
  - Companies that now allow/expect AI tools: Sierra, Cursor, Canva, Google (AI-assisted coding), and growing
  - Why companies are changing: AI tools are part of real work; banning them tests the wrong skills; they want to see judgment + AI fluency
  - New formats: paid take-homes (Cursor: 8-hour paid project; Sierra: async paid work sample), pair-programming with AI tools visible, system design with AI tools for prototyping
- What interviewers evaluate when AI is allowed:
  - **AI fluency**: effective prompting, knowing when to use AI vs when to code directly, validating AI output
  - **Judgment**: decomposing problems well, choosing the right approach, recognizing incorrect AI suggestions
  - **Debugging skills**: when the AI gives wrong code, how quickly and effectively do you identify and fix the issue
  - **Architecture & design**: AI can write code but the candidate must drive architectural decisions
  - **Velocity with quality**: AI amplifies you — the interviewer expects more scope completed at higher quality
  - **Narration**: explaining your decisions while using AI tools; making your thought process visible
- Anti-patterns:
  - Copying AI output without reading it
  - Over-relying on AI for problems you should know instantly (basic syntax, standard patterns)
  - Under-utilizing AI for tedious but correct tasks (boilerplate, test generation, documentation)
  - Not validating AI output before proceeding
  - Failing to explain why you're making architectural choices (letting AI drive instead of you driving)
- Interview Angle (meta): "How to demonstrate you're better than AI alone", "When to type manually vs when to prompt", "How to narrate your process"

### AT-9.2 — `career/ai-tools-interview-strategy.md`

**Content requirements:**
- Practical strategies by interview format:
  - **Timed coding with AI (Google/Canva style):**
    - Setup: have your preferred AI tool configured, tested, and warmed up before the interview
    - Strategy: read problem → plan approach → use AI for implementation → verify → extend
    - When to use AI: boilerplate code, standard algorithms you know conceptually, test generation, edge case identification
    - When not to: when demonstrating understanding is the point, when AI would confuse more than help
    - Time management: AI reduces implementation time → use saved time for edge cases, testing, optimization
  - **Paid take-home project (Cursor/Sierra style):**
    - Strategy: spend first 30 min on architecture and design (this is what differentiates you); use AI for implementation velocity
    - Documentation: write clear commit messages, READMEs — show your thought process
    - Quality signals: tests, error handling, clean architecture, thoughtful trade-offs documented
    - What NOT to do: submit raw AI output without review; over-engineer; skip testing because AI makes you feel productive
  - **Pair programming with visible AI (live coding):**
    - Narrate: "I'm going to ask AI to generate the boilerplate while I think about the edge cases"
    - Validate visibly: "Let me check this output — this part looks right but I want to verify the boundary condition"
    - Drive: "I'll write the core algorithm myself because I want to make sure the edge case at line 12 is handled correctly"
  - **System design with AI prototyping:**
    - Use AI for: quick code sketches to validate design ideas, generating schema definitions, creating test scenarios
    - Don't use AI for: the design thinking itself, trade-off analysis, capacity estimation
- Preparation checklist:
  - Tool setup: IDE configured, model selected, relevant context/docs loaded
  - Practice: do mock problems with AI tools timed; build fluency with your prompting workflow
  - Portfolio: have examples of AI-assisted work you can discuss in behavioral rounds
  - Know your tool's limits: where your preferred AI tool excels and where it fails for your domain
- Company-specific tips (brief, based on public information):
  - Cursor: expects deep AI product intuition; problems are AI-systems-adjacent (editor primitives, context retrieval, streaming)
  - Sierra: collapse multiple rounds into one onsite; paid take-home; "build a product in a day" format
  - Google: traditional format + AI tools allowed; still evaluates algorithmic thinking
  - Canva: backend/frontend/ML roles; evaluates "AI fluency" as a scored dimension

**Acceptance criteria (all AT-9):** practical, actionable content; avoids generic advice; specific examples for each interview format.
**Dependencies:** AT-0. Also benefits from reading company guide pages for context.

---

## Phase AT-10 — Cross-linking, Study Plan Updates & QA

> **Goal:** Wire everything together: cross-links between new and existing pages, update study plans to include new content, final quality assurance pass.

### AT-10.1 — Cross-link new pages to existing content

**Task:** Add "Connections" section cross-links in both directions:
- `genai/security/` ↔ `genai/responsible-ai/`, `genai/agentic-systems/`, `genai/production-patterns/guardrails.md`
- `ml-fundamentals/data-centric-ai/` ↔ `ml-fundamentals/active-learning-weak-supervision.md`, `genai/synthetic-data/`, `ml-system-design/framework/data-engineering.md`
- `genai/ai-engineering/` ↔ `genai/production-patterns/`, `genai/evaluation/`, `genai/rag/`
- `deep-learning/model-compression/` ↔ `genai/inference-optimization/quantization.md`, `deep-learning/training-practices/knowledge-distillation.md`, `deep-learning/model-compression/edge-deployment.md` ↔ Apple/NVIDIA company guides
- `genai/structured-grounding/` ↔ `genai/rag/`, `genai/production-patterns/tool-use.md`, `ml-system-design/genai-production-systems/`
- `genai/agentic-systems/memory-architectures.md` ↔ existing `memory-and-state.md` (add "See also" to existing page)
- `genai/alignment/` ↔ `nlp/fine-tuning/rlhf-dpo.md`, `genai/reasoning/reasoning-rl.md`, `genai/llm-internals/mechanistic-interpretability.md`
- `career/ai-native-interviews.md` ↔ relevant company guides (Cursor, Sierra, Google, Canva)

### AT-10.2 — Update study plans

**Task:** Update the following study plan pages to incorporate new content:
- `study-plans/4-week-plan.md` — add LLM security basics and data-centric AI to week 2 or 3
- `study-plans/8-week-plan.md` — add AI engineering lifecycle, structured grounding, model compression
- `study-plans/12-week-plan.md` — full coverage of all new sections at appropriate depth
- `study-plans/role-based-tracks.md` — add track recommendations:
  - "AI Engineer" track: prioritize AT-3 (AI Engineering) + AT-5 (Structured Grounding) + AT-1 (Security)
  - "ML Research" track: prioritize AT-7 (Alignment) + AT-4 (Compression) + AT-2 (Data-Centric)
  - "Applied ML" track: prioritize AT-2 (Data-Centric) + AT-3 (AI Engineering) + AT-8 (Mock Interviews)
  - "Trust & Safety" track: prioritize AT-1 (Security) + AT-7 (Alignment)
  - "Edge/Mobile ML" track: prioritize AT-4 (Model Compression)

### AT-10.3 — Update existing `memory-and-state.md`

**Task:** Add a brief forward reference at the top of `genai/agentic-systems/memory-and-state.md`:
- Note that deeper coverage of memory architectures and frameworks is in the companion pages
- Ensure no content duplication; the existing page becomes the "overview/intro" while new pages go deep

### AT-10.4 — Final QA pass

**Task:**
- Run `mkdocs build --strict` — zero warnings
- Run `python scripts/lint_content.py` — passes
- Verify all cross-links resolve (no broken relative links)
- Verify no nav orphans (all pages in nav)
- Verify tag consistency (all new pages have appropriate tags)
- Spot-check 3–4 pages for template compliance (TL;DR, code blocks, quiz, interview angle)

**Acceptance Criteria:**
- Clean build, no broken links, all pages properly tagged and cross-linked, study plans updated.
**Dependencies:** AT-1 through AT-9 all complete.

---

## Summary Statistics

| Phase | Pages | Topic |
|---|---|---|
| AT-0 | 0 (placeholders) | Scaffolding |
| AT-1 | 7 | LLM Security & Attack Surface |
| AT-2 | 5 | Data-Centric AI Methodology |
| AT-3 | 6 | AI Engineering Lifecycle & LLMOps |
| AT-4 | 5 | Model Compression & Edge Deployment |
| AT-5 | 5 | Structured Data Grounding |
| AT-6 | 2 | Memory Systems Enhancement |
| AT-7 | 4 | Alignment & RLHF Failure Modes |
| AT-8 | 3 | Mock Interviews (ML Theory & GenAI) |
| AT-9 | 2 | AI-Native Interview Tactics |
| AT-10 | 0 (cross-links + QA) | Integration |
| **Total** | **~39 new pages + 6 expansions** | |

---

## Execution Notes for Coding Agents

1. **Parallelism:** After AT-0 lands, phases AT-1 through AT-9 are fully independent and can be assigned to separate agents.
2. **Template compliance:** Every concept page MUST follow `_templates/concept-template.md` exactly. Read it before writing any content.
3. **Code quality:** All Python code blocks must be runnable. Use only standard library + numpy + PyTorch (no external dependencies unless already in the project's requirements). Test that code blocks execute without errors.
4. **Quiz format:** Follow the exact widget format from `docs/assets/javascripts/quiz.js`. See any existing page with a "Knowledge Check" section for reference.
5. **Mermaid diagrams:** Use `mermaid` code fences. Keep diagrams readable (max 15 nodes). Test that they render in MkDocs Material's Mermaid plugin.
6. **Interview Angle:** This is the most important section for users. Questions should be exact phrasings a real interviewer would use. Include 5–8 per page.
7. **No external links:** All cross-references must be relative markdown links to other EpochZero pages. No absolute URLs in content.
8. **Length:** Concept pages should be 800–1500 words (excluding code blocks). Mock interview pages can be longer (2000–3000 words).
9. **Build verification:** After completing any phase, run `mkdocs build --strict` before marking the phase complete.
