# Style Guide: Xynoris Writing Voice

This guide codifies the writing style for all content under `docs/`. It targets the voice of
Chip Huyen's blog, defined by two source articles:

- ["Building A Generative AI Platform"](https://huyenchip.com/2024/07/25/genai-platform.html) —
  canonical for **systems and architecture prose**: conversationally authoritative, concrete before
  abstract, deliberate about trade-offs.
- ["Generation Configurations: Temperature, Top-K, and Top-P"](https://huyenchip.com/2024/01/16/sampling.html) —
  canonical for **mathematical writing**: the Mathematics rules below (10–15) are derived from
  observed practice in this article.

**How to read the examples.** Excerpts marked with a file path are real, current repo text.
Excerpts marked *(synthetic contrast)* are invented illustrations — the corpus contains no real
instance of that failure. The corpus is already partly in-style: several ✅ examples below are
current repo text held up as exemplars. **Rewrite only where a rule is actually violated.** Text
that already follows the rules should pass through unchanged; do not churn good prose to leave
fingerprints.

---

## Voice and Tone

### 1. Conversational formality

Contractions are fine (`it's`, `you'll`, `don't`). Use direct second-person address for advice
("you can mitigate this with…"); third person for description ("A router typically consists of…").
Sound knowledgeable but never patronizing.

- ❌ `"Note that Apple's secrecy culture means there is less public information about their GenAI interview process than any other major tech company"` — from `docs/company-guides/apple.md:48`
- ✅ `"Apple's secrecy culture means there is less public information about their GenAI interview process than any other major tech company"`
- **Rationale:** Prefatory hedges like "note that" or "it is important to note that" add noise, not signal.

- ❌ `"One should consider using an ensemble when the data is high-dimensional."` *(synthetic contrast)*
- ✅ `"For high-dimensional data, use an ensemble. Here's why."`
- **Rationale:** Direct address is more engaging and memorable.

### 2. Active voice, present tense

Default to active voice and present tense. Passive constructions obscure agency.

- ❌ `"LLM-as-Judge can be used to select the most informative examples for human evaluation"` — from `docs/nlp/evaluation/llm-as-judge.md:277`
- ✅ `"Use LLM-as-Judge to select the most informative examples for human evaluation"`
- **Rationale:** Active voice tells the reader what to do, not just what happens.

- ❌ `"It was found that HNSW achieves higher recall than LSH."` *(synthetic contrast)*
- ✅ `"HNSW achieves higher recall than LSH."`
- **Rationale:** Present tense reads as established fact, not temporary observation.

### 3. Opinions stated, then justified

State a position clearly, then back it up. Never hedge without reason. Strategic hedging is fine
("It's unclear whether…", "My guess is…") when the evidence genuinely runs out.

- ❌ `"Semantic caching might have some issues that could affect performance."` *(synthetic contrast)*
- ✅ `"Semantic caching's value is more dubious — here's why."`
- **Rationale:** A strong claim followed by evidence is more useful than a weak claim.

- ❌ `"Hybrid search is generally considered better than vector search alone."` *(synthetic contrast)*
- ✅ `"Hybrid search is essential. Vector search alone misses exact keyword matches (important for names, acronyms, technical terms). BM25 catches those."`
- **Rationale:** Drop the safety cushion. State the claim, then prove it.

### 4. Deliberate sentence-length variation

Short declarative sentences carry the key claims. Longer sentences carry the mechanics.

- ❌ `"Guardrails help reduce AI risks and protect not just your users but also you, the developers, and they should be placed whenever there is potential for failures."` *(synthetic contrast)*
- ✅ `"Guardrails protect not just your users but also you. Place them wherever failures can occur."`
- **Rationale:** Short sentences land. They're the punchline. Long sentences are the explanation.

---

## The TL;DR

Every article's TL;DR is held to a stricter standard than body prose:

- **At most 6 sentences.**
- **Lead with the key claim**, not a definition. "Bayesian methods provide principled uncertainty
  quantification that frequentist methods struggle to match" is a claim; "Bayesian inference is a
  method of statistical inference" is a dictionary entry.
- **No passive voice.** Every sentence has an explicit subject performing the action.
- **No scope-listing filler** ("This page covers X, Y, and Z…") beyond one sentence, if any.

---

## Explanation Technique

### 5. Progressive complexity

Start from the simplest version of the idea. Add one layer at a time. Name the pattern before the
acronym: `…a pattern known as retrieval-augmented generation (RAG).`

- ❌ `"RAG (Retrieval-Augmented Generation) consists of a generator and a retriever."` *(synthetic contrast)*
- ✅ `"The most well-known pattern for context construction is RAG: retrieval-augmented generation. It has two components — a generator (the language model) and a retriever, which fetches relevant information from external sources."`
- **Rationale:** The reader should understand what RAG *is* before learning its mechanics.

- ❌ `"MH uses a proposal distribution q(θ*|θ(t))."` *(synthetic contrast — appears without context)*
- ✅ `"Metropolis-Hastings proposes a candidate, then accepts or rejects it. Start at θ(0). At each step, propose a new value θ* from a distribution centered on your current position."`
- **Rationale:** Describe the dance before writing the acceptance-ratio formula.

### 6. Analogies ground abstractions

Prefer analogies stated as equivalences: "Context construction for foundation models is equivalent
to feature engineering for classical ML models. They serve the same purpose." A simile ("like a
highway") is fine **when it maps one-to-one onto the mechanism** — what to avoid is a decorative
comparison that names a thing without explaining it.

- ❌ `"Like a skip list for high-dimensional space."` — from `docs/coding/genai-from-scratch/vector-search.md:40` (names a structure most readers don't know; maps nothing)
- ✅ `"HNSW builds a multi-layer graph. Upper layers have long-range connections (like highways), lower layers have short-range connections (like local streets). Search starts at the top, greedily finding the nearest node, then descends to refine."` — current text at `docs/coding/genai-from-scratch/vector-search.md:558`; the same file gets it right later
- **Rationale:** Analogies work when each part of the analogy corresponds to a part of the mechanism.

- ✅ Exemplar (current repo text, `docs/genai/agentic-systems/memory-architectures.md:23-30`): `"Think of a well-organized research library. Working memory is the desk. Episodic memory is the archive room — every past session is recorded verbatim. Semantic memory is the card catalog. Procedural memory is the operations manual."`
- **Rationale:** Extended analogies give the reader a complete mental model to hang new facts on. Preserve and propagate this pattern.

### 7. Concrete before abstract

Introduce a mechanism with a real scenario or worked mini-example, then generalize. Where the
source material supports it, ground claims in **real systems and real numbers** ("INT8 is nearly
lossless; INT4 loses 0–2% on benchmarks") rather than unquantified assertions ("quantization can
reduce quality"). Never invent numbers — use figures already present in the article or verifiable
from its references.

- ❌ `"The ELBO is a lower bound on the log marginal likelihood."` *(synthetic contrast — then jumps to equation)*
- ✅ `"Start from what we want: log p(D). We can't compute it directly, so we lower-bound it. The ELBO is that bound: log p(D) ≥ ELBO(φ). Maximizing the ELBO tightens the bound."`
- **Rationale:** The concrete "why we need it" comes before the abstract "what it is."

### 8. Bracketed terminology clarifications

Inline clarifications: `term-based retrieval (also called lexical or keyword retrieval)`.

- ❌ `"For K-category data, the posterior is Dirichlet(α + n)."` *(synthetic contrast — assumes reader knows Dirichlet)*
- ✅ `"For K-category data (each data point falls into one of K buckets), use the Dirichlet distribution — the generalization of the Beta distribution to multiple categories."`
- **Rationale:** Clarifying terms inline keeps the reading flow uninterrupted.

### 9. Trade-offs get explicit framing

Name the trade-off (`Reliability vs. latency`), present both sides fairly, then weigh in with a
recommendation and the reason.

- ❌ `"Caching can reduce latency but might cause stale results."` *(synthetic contrast)*
- ✅ `"**Reliability vs. latency**: Caching reduces latency, but stale cache entries hurt accuracy. For frequent, slowly-changing queries, cache aggressively. For time-sensitive or user-specific queries, skip the cache."`
- **Rationale:** Naming the trade-off axis gives the reader a reusable framework, not just a fact.

- ✅ Exemplar (current repo text, `docs/ml-system-design/framework/model-selection-and-training.md:13`): `"The goal is not to pick the most powerful model — it's to pick the model that best fits your data regime, latency budget, interpretability needs, and team capacity."`
- **Rationale:** This is the ideal form. Preserve and propagate this pattern.

---

## Banned Boilerplate Phrases

Zero occurrences allowed in rewritten prose. This list is the source of truth for the
`lint_content.py --style` check and rubric item 6. (As of July 2026 the corpus is nearly clean of
these — the list mainly guards newly written text.)

- `In this article we will`
- `It is important to note that`
- `It should be noted`
- `It is worth mentioning`
- `Note that` (as a sentence opener)
- `delve`
- `in order to` (use `to`)
- `not only … but also`

---

## Mathematics

The [sampling article](https://huyenchip.com/2024/01/16/sampling.html) repeats one pedagogical
scaffold for temperature, top-k, and top-p alike:

> **intuitive motivation → conceptual explanation in prose → the formalism → a numeric example →
> (existing) visualization → practical implications**

Math-heavy sections should read the same way. Reorder surrounding prose to achieve this if needed;
never reorder or alter the equations themselves.

All equation examples below use **byte-identical LaTeX from
`docs/math-foundations/probability-statistics/bayesian-inference.md`** — the equations themselves
are never altered (Rule 13); only the prose around them changes.

### 10. Plain-English intuition immediately before every display equation

A purpose sentence precedes the formalism. Huyen's pattern: "To convert logits to probabilities, a
softmax layer is often used" — then the equation. The reader should be able to predict roughly what
the equation will say before seeing it.

❌ Before (current text — the lead-in labels the equation but gives no intuition):

> Bayes' theorem for continuous parameters:
>
> $$\underbrace{p(\theta \mid \mathcal{D})}_{\text{posterior}} = \frac{\overbrace{p(\mathcal{D} \mid \theta)}^{\text{likelihood}} \cdot \overbrace{p(\theta)}^{\text{prior}}}{\underbrace{p(\mathcal{D})}_{\text{marginal likelihood}}}$$

✅ After (intuition before the equation; the equation's bytes unchanged):

> Bayes' theorem tells us how to update a belief when new data arrives. The posterior (what you believe after seeing the data) is proportional to the likelihood (how probable the data is under your hypothesis) times the prior (what you believed before). The denominator normalizes everything so it integrates to one:
>
> $$\underbrace{p(\theta \mid \mathcal{D})}_{\text{posterior}} = \frac{\overbrace{p(\mathcal{D} \mid \theta)}^{\text{likelihood}} \cdot \overbrace{p(\theta)}^{\text{prior}}}{\underbrace{p(\mathcal{D})}_{\text{marginal likelihood}}}$$

### 11. One "in plain terms" sentence immediately after every display equation

State what the equation means operationally. The article already does this in places — for the
marginal likelihood it follows the integral with:

> $$p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta) \, p(\theta) \, d\theta$$
>
> This integral is typically intractable, which is the central computational challenge of Bayesian inference.

That sentence is already in-style (`bayesian-inference.md:32`). Keep it; if anything, extend it:
"the marginal likelihood averages the likelihood over all parameter values, weighted by the prior."

**Vary the framing.** With hundreds of equations rewritten in parallel, the single biggest failure
mode is every equation getting the identical stock sentence. `"In plain terms:"` is allowed but
must not become a tic — within one article, use it on at most half the display equations.
Alternatives that carry the same job:

- `"Operationally, this says …"`
- `"Read this as: …"`
- `"What this means in practice: …"`
- A bare declarative sentence with no connective at all (as in the intractability example above — often the best choice).

### 12. Every symbol defined at first use — preferably in prose *before* the equation

Huyen sets up notation narratively, so the reader meets every symbol with an antecedent before it
appears in a formula: "Let's say the model has a vocabulary of N and the logit vector is
[x₁, x₂, …, xₙ]. The probability for the iᵗʰ token, pᵢ, is computed as follows." Use that
prose-first pattern where it reads naturally; a compact symbol list directly under the equation is
the fallback when the equation has too many symbols for one sentence.

❌ Before (current text at `bayesian-inference.md:72` — symbols defined earlier but scattered):

> $$\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2}, \qquad \mu_n = \tau_n^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{n\bar{x}}{\sigma^2}\right)$$

✅ After (equation bytes unchanged; compact symbol list directly under it):

> $$\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2}, \qquad \mu_n = \tau_n^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{n\bar{x}}{\sigma^2}\right)$$
>
> | Symbol | Meaning |
> |---|---|
> | $\mu_n$, $\tau_n^2$ | posterior mean and variance |
> | $\mu_0$, $\tau_0^2$ | prior mean and variance |
> | $\bar{x}$ | sample mean of the $n$ observations |
> | $\sigma^2$ | known observation variance |

### 13. Equations are frozen content

The LaTeX inside `$…$` and `$$…$$` must not change — not even whitespace normalization —
unless it is verifiably wrong (which is a separate bug report, not a style edit).

This is enforced by `scripts/check_frozen_content.py`. If you suspect an equation contains an
error, file a bug. Do not fix it as part of a style rewrite. When quoting an equation in
surrounding prose or in this guide, quote it byte-for-byte — never a simplified paraphrase.

The freeze also means **no new LaTeX**: numeric examples added under Rule 14 use plain text or code
spans for numbers, exactly as the sampling article does (`[0.12, 0.88]`), never new `$…$` spans.

### 14. Worked numeric example after load-bearing equations

2–5 lines, real numbers. Show what the formula *does* — across parameter values where relevant, so
the reader sees the knob turning, not just one output. The model example, from the sampling article:

> Imagine that we have a model that has only two possible outputs: A and B. The logits computed
> from the last layer are `[1, 3]`. The logit for A is 1 and B is 3. Without using temperature,
> equivalent to temperature = 1, the softmax probabilities are `[0.12, 0.88]`. The model picks B
> 88% of the time. With temperature = 0.5, the probabilities are `[0.02, 0.98]`.

❌ Before (current text at `bayesian-inference.md:56` — result stated, never instantiated):

> $$\boxed{p \mid \mathcal{D} \sim \text{Beta}(\alpha + k, \, \beta + n - k)}$$

✅ After (equation bytes unchanged; numeric example added below):

> $$\boxed{p \mid \mathcal{D} \sim \text{Beta}(\alpha + k, \, \beta + n - k)}$$
>
> Suppose your prior is Beta(2, 2) (weakly believing the coin is fair). After 3 heads in 5 flips, the posterior is Beta(5, 4). The posterior mean is 5/9 ≈ 0.56, between the prior mean of 0.5 and the MLE of 0.6.

Note the numbers are plain text — no new LaTeX (Rule 13).

### 15. Parenthetical asides; keep prose-to-math around 70/30

Resolve small confusions inline without breaking flow, the way the sampling article does:

> (log(1) = 0, and log of all positive values less than 1 is negative)

Prefer these over footnotes or extra subsections. And keep the overall balance: the sampling
article is roughly 70% prose, 30% math — equations are supporting evidence, not primary content. A
wall of consecutive display equations with no connective prose fails rubric items 2–3 by
construction; if a derivation genuinely needs several chained equations, thread one connecting
sentence between each step ("Substituting the prior:", "Collecting the exponents:").

---

### 16. ELI5 blocks — "Explain Like I'm 5" for every equation

Every display equation on the site gets a dedicated, visually distinct **ELI5 block** — a
collapsible admonition that explains the equation in terms a smart five-year-old could understand.
This complements (does not replace) the practitioner-level intuition sentences required by rules
10–11.

#### Exact format

Immediately **after** the plain-terms sentence that follows a display equation (and after the
worked numeric example, if present), insert:

```markdown
???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're walking up a bumpy hill wearing a blindfold. You slide your foot around
    in a little circle to feel which way the ground rises fastest — that direction is the
    gradient. The steeper the ground feels, the bigger the gradient. Computers do the same
    foot-sliding trick with math so they know which way to walk to get better at their job.
```

#### Content rules

1. **Marker:** `???+ eli5` — collapsible, **open by default**. Title is always exactly
   `"🧸 Explain Like I'm 5"`. Never `!!!` (not dismissible) and never `???` (hidden by default).
2. **Length:** 4–12 sentences. Hard cap: 250 words.
3. **Zero notation:** no LaTeX, no `$…$`, no Greek letters, no variable names, no jargon (not
   even "vector," "probability," or "log" — say "arrow," "chance," "how many times you double").
   This also keeps the frozen-content verifier strict: ELI5 blocks add **no** math spans, so
   `check_frozen_content.py` still guarantees zero equation changes.
4. **Structure:** concrete scene first (toys, cookies, hills, guessing games, sorting socks…),
   then map the scene onto what the formula does, then one sentence on why anyone bothers.
5. **Vary the imagery.** Never reuse the same analogy family (e.g. "hill") more than once per
   page. No stock openers — do not begin every block with "Imagine…".
6. **Register carve-out:** ELI5 blocks are deliberately *below* the site's Chip Huyen voice —
   simpler words, shorter sentences, second person throughout. This block type is **exempt**
   from the voice and tone rules (1–4) and the explanation-technique rules (5–9). Everything
   *outside* the block stays in the established voice.
7. **Indentation:** body indented 4 spaces under the marker, per `pymdownx.details`.

#### Placement and clustering

- **Default:** one ELI5 block per display (`$$`) equation, placed after the equation's
  operational-meaning sentence and numeric example, before the next heading.
- **Clusters:** up to **3 consecutive, closely related** equations in the same `###` subsection
  (e.g. a definition and its expanded/vectorized form) may share **one** block placed after the
  last equation in the cluster. The block must touch every equation it covers.
- **Opt-out:** an equation that is pure notation restatement may be skipped with an HTML comment
  on the line directly after its closing `$$`:
  `<!-- eli5-skip: notation restatement of previous equation -->`. Use sparingly; the reason is
  mandatory.
- **Inline-math-only sections:** pages/sections with no `$$` but with a load-bearing inline
  formula get **one block per concept section**.
- Never place a block inside a table, list item, code fence, or another admonition.
- Never modify, move, or reorder anything else — equations, prose, code, quizzes, links,
  frontmatter (except `last_reviewed`, updated to the current month per repo convention).

#### ELI5 worked examples

These pages demonstrate the ELI5 pattern and serve as quality references:
- [Derivatives & Gradients](../docs/math-foundations/calculus/derivatives-gradients.md)
- [Backpropagation](../docs/deep-learning/neural-network-basics/backpropagation.md)
- [Attention Variants](../docs/genai/llm-internals/attention-variants.md)

---

## What Is NOT Prose (Never Rewrite)

These content classes are **frozen**. Do not modify them during a style rewrite.

| Class | What to Preserve | Notes |
|---|---|---|
| **YAML frontmatter** | `title`, `tags`, `last_reviewed`, etc. | Only `last_reviewed` may be updated to the current month |
| **LaTeX math** | All `$…$` and `$$…$$` spans | See Rule 13; not even whitespace |
| **Fenced code blocks** | ```` ``` ```` content | Including language tag, indentation, comments |
| **Mermaid blocks** | ` ```mermaid ` → ` ``` ` | Diagrams, flowcharts |
| **Link targets** | URLs and relative paths in `[text](target)` | Link text *may* be polished |
| **Table data cells** | Cell contents | Header text and caption prose may be polished |
| **Admonition syntax** | `!!! type "title"` | Body text inside is in scope |
| **HTML/div blocks** | `<div class="quiz">` etc. | Content inside data attributes is frozen |
| **Images** | `![alt](path)` | Alt text may be polished |
| **Headings** | All `#`/`##`/`###` heading text | Anchors are generated from headings at every level; rewording breaks deep links. Deliberately stricter than the plan's `##`-level minimum. |

---

## Worked Exemplars

These articles have been rewritten to fully demonstrate the target style. Use them as reference:

| Content Type | Exemplar | Key Rules Demonstrated |
|---|---|---|
| Concept page | [Memory Architectures](../docs/genai/agentic-systems/memory-architectures.md) | Library analogy (Rule 6), trade-off framing (Rule 9), voice/tone |
| Math page | [Bayesian Inference](../docs/math-foundations/probability-statistics/bayesian-inference.md) | Rules 10–15 on 17 display equations, TL;DR lead with claim |
| System-design page | [Model Selection & Training](../docs/ml-system-design/framework/model-selection-and-training.md) | Lead with constraint, trade-off framing (Rule 9) on every alternative |
| Coding / from-scratch | [Vector Search from Scratch](../docs/coding/genai-from-scratch/vector-search.md) | Prose around frozen code blocks, display equation prose |
| Company guide | [OpenAI Interview Guide](../docs/company-guides/openai.md) | Light-touch voice/tone (Rules 1–4) |
| Mock interview | [45-Min RAG System](../docs/ml-system-design/mock-interviews/45-min-rag-system.md) | Lightest-touch style, trade-off language in comparison contexts |

---

## Per-Page-Type Notes

### Concept pages (`docs/genai/`, `docs/deep-learning/`, `docs/nlp/`, `docs/ml-fundamentals/`)

- Lead the TL;DR with the key claim, not a definition (see **The TL;DR** above).
- Use the Intuition section for analogy-first explanations (Rule 6).
- Every equation gets rules 10–15.
- Interview Angle: frame answers as trade-off decisions (Rule 9).

### Math pages (`docs/math-foundations/`)

- Rules 10–15 are mandatory for every display equation.
- Structure each concept on the sampling article's scaffold: motivation → prose explanation →
  formalism → numeric example → visualization → practical implications.
- The Intuition section should use a concrete running example (e.g., coin flips for Beta-Binomial).
- Key Equations section: group related equations; add plain-terms sentences — with varied framing (Rule 11).
- Never skip the "in plain terms" sentence (Rule 11) — math pages have the most to gain.

### System-design pages (`docs/ml-system-design/framework/`)

- Lead with the constraint, not the model. `"The goal is not to pick the most powerful model — it's to pick the model that fits your constraints."`
- Every alternative gets a trade-off table (Rule 9).
- Multi-stage diagrams should be annotated with why each stage exists.

### Coding / from-scratch pages (`docs/coding/`)

- Prose around code only. Code blocks are frozen.
- Use the Step-by-Step Walkthrough section to explain *why* each implementation decision was made.
- Comparison tables (accuracy vs. speed vs. memory) should frame each entry's trade-off.

### Company guides (`docs/company-guides/`)

- Light touch: voice and tone only. Rules 1–4 apply; rules 5–14 are optional.
- Keep the factual structure (process, rounds, preparation checklist) as-is.
- Add opinionated framing where appropriate: `"OpenAI's coding interviews are among the hardest in the industry."`

### Mock interviews / study plans (`docs/ml-system-design/mock-interviews/`, `docs/study-plans/`, `docs/interview-prep/`)

- Lightest touch. Apply rules 1–4 (voice, tone, sentence variety).
- The scoring rubrics and minute-by-minute scripts are informational — preserve their structure.
- Add trade-off language where interviewers compare approaches.
