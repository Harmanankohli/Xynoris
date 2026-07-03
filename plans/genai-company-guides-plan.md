# GenAI Company Interview Guides — Implementation Plan

> **Purpose:** The company-guides section (`docs/company-guides/`) currently covers big tech (Google, Meta, Amazon, Apple, Microsoft, Netflix, TikTok/ByteDance), four frontier/infra players (OpenAI, Anthropic, DeepMind, xAI), NVIDIA, Databricks, and one generic "AI Startups" archetype page. This plan adds **dedicated guides for the GenAI-native companies candidates are actually interviewing at in 2025–2026** — Mistral, Cohere, Perplexity, Scale AI, Hugging Face, Cursor, ElevenLabs, Character.AI, inference providers (Together/Fireworks/Groq), Sierra, and the stealth frontier labs (SSI, Thinking Machines) — plus fixes to the section index, which currently omits 5 guides that already exist.
>
> **Estimated new pages:** 11 new guides + 1 index rewrite
> **Dependencies:** None — the section, template (`_templates/company-guide-template.md`), nav structure, and quiz widget already exist. Each phase is independently shippable.
> **Research basis:** Web research conducted July 2026; per-company findings and sources are inlined below so implementing agents do not need to redo the research (though they may verify/refresh specifics).

---

## Repo Conventions (read before writing any page)

1. **Follow the existing guides, not just the template.** Read `docs/company-guides/xai.md` and `docs/company-guides/databricks.md` first — they are the most recent and best examples. Every guide must have these sections in this order:
   - YAML frontmatter: `title`, `tags` (include `company-guides`, a company slug tag, and `"difficulty: intermediate"`)
   - Intro paragraph (company context, founding, what they build, why the interview is shaped the way it is)
   - `## Interview Process` — table: Stage | Format | Duration | Focus
   - `## Round-by-Round Breakdown` — one `###` per round
   - `## Key Technical Topics` — 3–4 `###` subsections of company-specific depth (this is what differentiates a good guide from a Glassdoor summary)
   - `## What They Value`
   - `## Frequently Asked Questions` — 4–6 Q&As (selectivity, comp, PhD requirement, team size, remote policy)
   - `## Preparation Checklist` — 8–10 checkboxes
   - `## Resources` — real links (company blog, docs, key papers)
   - `## Knowledge Check` — quiz widget (see below)

2. **Quiz widget format** (`<div class="quiz" data-questions='[...]'></div>`):
   - The `data-questions` attribute is single-quoted HTML wrapping JSON. **Never use ASCII apostrophes (`'`) or straight quotes inside the JSON text** — they terminate the attribute. Use typographic apostrophes (`'`) instead (see commit `aabe29c` which fixed 15 broken widgets). Avoid the problem entirely by phrasing without contractions/possessives where possible.
   - 3 questions per guide, `question`/`options` (4)/`correct` (index)/`explanation` keys. Close the div as `'></div>` (attribute quote before `>`).

3. **Length target:** 100–180 lines per guide (matches existing guides). Minimum 100 words body content (lint-enforced).

4. **Validation (run after each phase):**
   ```bash
   uv run python scripts/lint_content.py          # frontmatter, links, code fences, length
   uv run mkdocs build 2>&1 | grep -i "warning\|error"   # nav + link integrity
   ```
   Also validate each quiz JSON parses: extract the attribute value and run it through `json.loads`.

5. **Nav:** add each new page to `mkdocs.yml` in the company-guides nav block (currently lines ~635–649). Keep ordering consistent with the index page grouping defined in Phase 0.

6. **Do not touch `site/` or `.cache/`** — build outputs.

7. **Tone/accuracy:** These guides describe fast-moving private companies. State facts that were true as of mid-2026 without fake precision (write "reportedly", "as of 2026", avoid inventing round counts where research is thin). Where a claim comes from candidate reports (Glassdoor/Blind/1point3acres), say "candidates report...".

---

## Phase 0 — Fix the section index (small, do first)

`docs/company-guides/index.md` lists only 9 guides; **NVIDIA, TikTok/ByteDance, xAI, Databricks, and AI Startups exist and are in the nav but are missing from the index page**. Rewrite the "Company Guides" section of the index with grouped categories, adding entries for all existing + all new guides as each phase lands:

- **Big Tech ML** — Google, Meta, Amazon, Apple, Microsoft, Netflix, TikTok/ByteDance, NVIDIA
- **Frontier Labs** — OpenAI, Anthropic, Google DeepMind, xAI, Mistral AI *(Phase 1)*, Frontier Stealth Labs (SSI & Thinking Machines) *(Phase 3)*
- **GenAI Product Companies** — Perplexity, Cursor, Character.AI, ElevenLabs, Sierra *(Phases 1–2)*
- **AI Infrastructure & Platforms** — Databricks, Scale AI, Hugging Face, Cohere, AI Inference Providers *(Phases 1–2)*
- **Archetype** — AI Startups (generic)

Keep the per-company blurb + "Interview style:" one-liner format already used. Also update the "Connections to Other Sections" table if new cross-links make sense.

---

## Phase 1 — Tier 1 guides (highest candidate volume)

### 1.1 `docs/company-guides/mistral.md` — Mistral AI

**Research brief:** Europe's frontier lab (Paris), open-weight strategy, MoE pioneers (Mixtral), La Plateforme + Le Chat products. Process: 3–5 rounds over 2–4 weeks — recruiter screen (30 min), technical screen (60 min, medium-hard coding), then 2–5 technical exercises reflecting real work, plus a values conversation. Distinctive round: a **45–60 min LLM knowledge quiz** covering transformer internals, inference optimization, and architecture tradeoffs at academic depth. Coding is practical Python (backend workflows, APIs, data pipelines) more than abstract LeetCode; expects clean idiomatic Python 3.11+ (type hints, Pydantic), C++/CUDA for inference roles, Rust for some infra. Key technical topics section should cover: MoE architectures (Mixtral-style sparse routing), open-weight vs API strategy tradeoffs, inference optimization (their models are deployed on-prem by EU enterprises), European AI regulation context (EU AI Act awareness is a real plus here).
Sources: [techinterview.org Mistral guide](https://www.techinterview.org/companies/mistral/), [norahq applied AI engineer guide](https://interview.norahq.com/interview-guides/mistral-ai-applied-ai-engineer-interview-guide-2026), [Glassdoor Mistral interviews](https://www.glassdoor.com/Interview/Mistral-AI-Interview-Questions-E9945031.htm), [Mistral careers](https://mistral.ai/careers/).

### 1.2 `docs/company-guides/perplexity.md` — Perplexity

**Research brief:** AI-powered answer engine; interviews center on **search/retrieval + low-latency systems**. Process: 3–5 rounds over 1–3 weeks. Coding rounds in Python (recommended over other languages), medium difficulty, emphasis on runtime tradeoffs; later technical rounds are systems-leaning — concurrency, large inputs, memory optimization. Design round: ranking system design, retrieval flows, LLM pipelines, load balancing. Behavioral probes ownership, autonomy, shipping velocity. Candidates report a fair, discussion-oriented format. Key technical topics: RAG at web scale (crawl → index → retrieve → rerank → generate with citations), latency budgets for answer engines, freshness/index update pipelines, model routing (they route across multiple frontier models), hallucination control via grounding. Note Perplexity publishes its own [interview guide](https://www.perplexity.ai/hub/careers/interview-guide) — link it in Resources.
Sources: [Perplexity official interview guide](https://www.perplexity.ai/hub/careers/interview-guide), [interviewquery prep guide](https://www.interviewquery.com/prep-guides/perplexity-ai-software-engineer), [norahq SWE guide](https://interview.norahq.com/interview-guides/perplexity-ai-software-engineer-interview-guide-2025), [Glassdoor](https://www.glassdoor.com/Interview/Perplexity-AI-Software-Engineer-Interview-Questions-EI_IE8515634.0,13_KO14,31.htm).

### 1.3 `docs/company-guides/cursor.md` — Cursor (Anysphere)

**Research brief:** The most distinctive process in the industry — cover it as the flagship example of **AI-native interviewing**. Four stages: recruiter screen (30 min), two 60-min technical screens (medium-hard, applied problems tilted toward editor/AI-systems primitives: syntax-aware edits, streaming LLM output handling, file-tree diffing; TypeScript for product, Rust for perf-critical, Python for ML), then the decision round: an **8-hour paid onsite project** in a slice of Cursor's real codebase where AI tools (including Cursor itself) are explicitly allowed — but you must defend every line. Candidates who don't genuinely use the product daily reportedly sink fast. Key technical topics: tab-prediction/custom model training, code-context retrieval (repo-level indexing/embeddings), streaming UX for agentic editing, evaluating code-gen quality. What they value: product obsession, taste, speed, working *with* AI tooling effectively.
Sources: [techinterview.org Cursor guide](https://www.techinterview.org/companies/cursor/), [Exponent Cursor SWE guide](https://www.tryexponent.com/guides/cursor-software-engineer-interview), [interviewcoder.co](https://www.interviewcoder.co/blog/cursor-software-engineer-interview), [a16z on Cursor's onsite](https://www.linkedin.com/posts/a16z_cursor-hires-every-engineer-and-designer-activity-7393733147504345090-vZTv).

### 1.4 `docs/company-guides/scale-ai.md` — Scale AI

**Research brief:** Data engine for frontier labs + enterprise GenAI (and post-2025, deep Meta relationship — mention it in the intro). Process: recruiter screen → **take-home ML challenge (CV or NLP, ~1 week window)** or online assessment → hiring-manager technical → loop with coding, ML deep dive, system design, behavioral; 1–3 weeks total. Distinctive rounds candidates report: **debugging an LLM fine-tuning script**, and an LLM deep dive covering transformers, attention, decoding, post-training methods, evaluation, adversarial attacks, pipeline debugging. Key technical topics: data quality/labeling pipelines with quality guarantees, RLHF data operations (preference data collection at scale), evaluation design (they run major eval businesses incl. SEAL leaderboards), human-in-the-loop systems. Behavioral probes handling disagreement, low direction, long-project motivation.
Sources: [Exponent Scale AI process](https://www.tryexponent.com/blog/scale-ai-interview-process), [interviewquery Scale guide](https://www.interviewquery.com/interview-guides/scale), [Glassdoor MLE interviews](https://www.glassdoor.com/Interview/Scale-Machine-Learning-Engineer-Interview-Questions-EI_IE1656849.0,5_KO6,31.htm).

### 1.5 `docs/company-guides/cohere.md` — Cohere

**Research brief:** Enterprise-focused LLM lab (Toronto; Command/Embed/Rerank models, strong RAG + multilingual via Aya). Process: recruiter screen → technical screen with hiring manager/senior engineer → deep-dive loop (3–5 interviews) split between hands-on technical and conceptual discussion. Coding emphasis is **tensor manipulation and vectorization (PyTorch), not generic LeetCode** — e.g., implement model components, manipulate tensors; plus architectural discussions of generative models. Medium-hard difficulty; a few weeks end to end. Key technical topics: RAG + reranking (their Rerank product is an interview staple — cross-encoders vs bi-encoders), embedding models and contrastive training, enterprise deployment constraints (private deployments, fine-tuning for enterprise data), multilingual modeling. What they value: pragmatic enterprise focus over AGI-speculation, production ML maturity.
Sources: [dataford Cohere MLE guide](https://dataford.io/interview-guides/cohere/machine-learning-engineer), [Glassdoor Cohere](https://www.glassdoor.ca/Interview/Cohere-Interview-Questions-E1779417.htm), [norahq Cohere MLE guide](https://interview.norahq.com/interview-guides/cohere-machine-learning-engineer-interview-guide-2026). **Caution:** much search content conflates Cohere with "Cohere Health" (a different company) — do not use Cohere Health sources.

### 1.6 `docs/company-guides/hugging-face.md` — Hugging Face

**Research brief:** Open-source ML platform (Transformers, Hub, datasets, Spaces). Process is lighter and less standardized than labs: application where the **cover letter / open-source passion genuinely matters**, recruiter call (30 min), 1-hour technical screen (their APIs, ML models, engineering practices), then take-home project or "job talk" presentation + final panel for team/culture fit. Remote-first, async-friendly culture. Python fluency with clean idiomatic code is the bar; **your open-source footprint (GitHub, Hub contributions, model cards, community engagement) functions as part of the interview**. Key technical topics: Transformers library internals (how `from_pretrained`/pipelines work), the Hub ecosystem (safetensors, GGUF, spaces), fine-tuning stack (PEFT/LoRA, TRL), on-device/edge inference (their optimum tooling). What they value: community-mindedness, written communication, self-direction.
Sources: [interviewquery HF MLE guide](https://www.interviewquery.com/interview-guides/huggingface-machine-learning-engineer), [Glassdoor HF MLE](https://www.glassdoor.com/Interview/Hugging-Face-Machine-Learning-Engineer-Interview-Questions-EI_IE6487302.0,12_KO13,38.htm), [exgenex HF process](https://www.exgenex.com/article/huggingface-interview-process).

**Phase 1 nav insert** (after `company-guides/xai.md`, before `databricks.md` — or reorder the whole block to match the Phase 0 index grouping; either way keep nav and index consistent):
```yaml
      - company-guides/mistral.md
      - company-guides/perplexity.md
      - company-guides/cursor.md
      - company-guides/scale-ai.md
      - company-guides/cohere.md
      - company-guides/hugging-face.md
```

---

## Phase 2 — Tier 2 guides

### 2.1 `docs/company-guides/elevenlabs.md` — ElevenLabs

**Research brief:** Voice AI leader (TTS, voice cloning, dubbing, conversational agents). Process: recruiter screen (projects, end-to-end work) → **asynchronous take-home on CoderPad: 90 minutes, 2–3 questions**, no interviewer → technical coding round on a practical problem (audio file management, processing pipelines, dubbing workflows) → a **product decomposition round** (rare hybrid of system design + product/UI thinking). Hiring philosophy: "founders who happen to be looking for a job" — they favor ex-founders and end-to-end builders; culture fit centers on shipping products, not trait checklists. Remote-first, high-intensity. Key technical topics: TTS/voice-cloning fundamentals (mention diffusion/flow-based audio models at survey depth), streaming audio latency budgets, conversational agent orchestration (their Agents platform), audio data pipelines.
Sources: [Exponent ElevenLabs SWE guide](https://www.tryexponent.com/guides/elevenlabs-software-engineer-interview), [jobsbyculture ElevenLabs prep](https://jobsbyculture.com/blog/elevenlabs-interview-prep-2026), [Glassdoor](https://www.glassdoor.com/Interview/ElevenLabs-Software-Engineer-Interview-Questions-EI_IE9081894.0,10_KO11,28.htm).

### 2.2 `docs/company-guides/character-ai.md` — Character.AI

**Research brief:** Consumer AI companionship/roleplay platform; post-2024 Google licensing deal, pivoted from pre-training frontier models to product + efficient serving (their inference-optimization blog posts are famous — int8 training, MQA, cache sharing). Process: recruiter screen → ~1 hr technical assessment → onsite of 4–5 rounds ≈45 min each: **LeetCode-style coding, system design, ML coding, culture fit**; 3–4 weeks typical (2 fast-tracked). Key technical topics: inference efficiency at consumer scale (serving huge QPS cheaply — KV-cache optimizations, quantization), safety for consumer AI (minors, content policy — a live interview topic given 2025 scrutiny), personalization/memory systems for long conversations, engagement vs safety tradeoffs. 
Sources: [interviewquery Character.ai MLE guide](https://www.interviewquery.com/interview-guides/character-ai-machine-learning-engineer), [interviewquery SWE guide](https://www.interviewquery.com/interview-guides/character-ai-software-engineer), [Glassdoor](https://www.glassdoor.com/Interview/Character-AI-Interview-Questions-E8035202.htm).

### 2.3 `docs/company-guides/inference-providers.md` — AI Inference Providers (Together AI, Fireworks AI, Groq, Baseten)

**Research brief:** Archetype guide (like `ai-startups.md`) for the inference-infrastructure category — one page, four companies compared. Together AI process: recruiter screen (30 min) → technical screen (60 min, medium-hard) → loop; coding in Python/C++/CUDA depending on role, problems tilted to ML-systems work (implement an attention primitive, streaming generation, request batching); senior/research roles may get a 4–8 hr take-home, often CUDA kernel optimization for inference roles. Differentiate the players: Groq (custom LPU hardware, deterministic dataflow — hardware-adjacent interviews), Fireworks (production/agentic focus — function calling, structured output), Together (open-model platform + fine-tuning API), Baseten (deployment platform). Key technical topics: continuous batching & paged attention, speculative decoding, quantization formats, CUDA kernel basics, multi-tenant GPU scheduling, cost-per-token economics. Cross-link `docs/genai/inference-optimization/` (exists per genai-deep-dive plan) heavily.
Sources: [techinterview.org Together AI guide](https://www.techinterview.org/companies/together-ai/), [dataford Together MLE](https://dataford.io/interview-guides/together-ai/machine-learning-engineer), [prachub Together SWE](https://prachub.com/companies/together-ai/positions/software-engineer).

### 2.4 `docs/company-guides/sierra.md` — Sierra

**Research brief:** Bret Taylor's agents-for-customer-service company (~$10B valuation); the other flagship **AI-native interview**. They publicly removed coding/algorithm interviews ([their blog post](https://sierra.ai/blog/the-ai-native-interview)) and replaced them with: recruiter call (30 min: background, why Sierra) → AI-native onsite with a **planning working session** (define a product to build) and a **2-hour build phase using AI tooling of the candidate's choice** (Claude Code, Codex, etc.). They evaluate initiative, ownership, judgment, system understanding, product thinking — "designing and honing the machine, not building it." Roles include Agent Engineer / forward-deployed style APX roles. Key technical topics: agent architectures for customer service (tool use, guardrails, escalation to humans), evaluation of agent quality, working effectively with coding agents (prompting, decomposition, verification), enterprise deployment. This guide should also serve as the section's general primer on **how to interview when AI tools are allowed** — a callout box with tactics (narrate intent, verify AI output, show judgment about what to delegate).
Sources: [Sierra: The AI-native interview](https://sierra.ai/blog/the-ai-native-interview), [Exponent Sierra Agent Engineer experience](https://www.tryexponent.com/courses/ai-company-interview-experiences/sierra-ai-agent-engineer-may-2025), [Glassdoor Sierra](https://www.glassdoor.com/Interview/Sierra-Interview-Questions-E10032095.htm).

**Phase 2 nav insert:** add the four pages to `mkdocs.yml` + index, in the Phase 0 groupings.

---

## Phase 3 — Tier 3 (optional, lower volume / thinner public info)

### 3.1 `docs/company-guides/frontier-stealth-labs.md` — SSI & Thinking Machines Lab

**Research brief:** One combined page — both labs are small, secretive, and hire mostly through networks, so a full per-company guide is not warranted; the page's honest value is explaining **how hiring at stealth frontier labs works**. SSI: Ilya Sutskever's lab (Palo Alto + Tel Aviv, ~20–50 people, $30B+ valuation as of March 2025), no product, single mission; hiring emphasizes exceptional research talent + genuine commitment to safety-first development; expect research deep dives and referral-driven entry. Thinking Machines Lab: Mira Murati's lab (Tinker fine-tuning API); note the 2025 talent raids (e.g., Meta recruiting co-founder Andrew Tulloch) as evidence of how fluid this tier is. Cover: what these labs screen for (research taste, published work or exceptional systems work, mission alignment), how to get in (referrals, research visibility, open-source contributions), realistic expectations (tiny headcount ≈ very few offers), and how to prepare (frontier-lab prep from the OpenAI/Anthropic/xAI guides transfers directly — cross-link them). Keep speculation clearly labeled; public info is thin and the page should say so.
Sources: [SSI careers](https://ssi.inc), [Wikipedia: Safe Superintelligence Inc.](https://en.wikipedia.org/wiki/Safe_Superintelligence_Inc.), [Built In on Meta Superintelligence Labs](https://builtin.com/artificial-intelligence/meta-superintelligence-labs).

### 3.2 `docs/company-guides/media-genai.md` — Media GenAI (Runway, Midjourney, Pika, Luma)

**Research brief:** Archetype page for creative/media GenAI. Runway (NYC, ~20-day process): intro call → coding and/or system design relevant to role → behavioral; research roles need diffusion/video-model depth. Midjourney/Pika/Luma have little public interview data — cover them at the archetype level. Key technical topics: diffusion models (DDPM/latent diffusion at interview depth), video generation architecture survey, GPU-heavy serving for image/video (batching long-running jobs vs token streaming), creative-tool product sense. Cross-link `docs/genai/multimodal/` (from the genai-deep-dive plan) if it exists at implementation time.
Sources: [Glassdoor Runway](https://www.glassdoor.com/Interview/Runway-NYC-Interview-Questions-E5638023.htm), [scoutify runway-ml](https://scoutify.com/companies/runway-ml/interview/).

### 3.3 Refresh `docs/company-guides/ai-startups.md`

The generic archetype page name-drops Perplexity, Cursor, Scale, Mistral, Cohere, Sierra — once dedicated guides exist, add links to them from that page (first paragraph and the technical-screen bullets) so it becomes a router into the specific guides rather than the terminal resource.

---

## Cross-cutting tasks (do with whichever phase lands last, or as its own pass)

1. **Cross-links from other sections:** 
   - `docs/genai/index.md` and `docs/ml-system-design/mock-interviews/index.md` — add "preparing for a specific GenAI company?" pointers to the new guides where a natural hook exists (do not force it).
   - Each new guide's Resources/body should cross-link relevant existing content: RAG pages for Perplexity/Cohere, inference-optimization for inference-providers/Character.AI/Mistral, agents content for Sierra/Cursor, take-home guidance (`docs/career/take-home-assignments.md`) for Scale/ElevenLabs/HF.
2. **Preparation Timeline + How-to-Use tables in `index.md`:** add a row/note that AI-native interviews (Cursor, Sierra) require *practicing with* coding agents, not just LeetCode.
3. **Behavioral section (out of scope, note only):** `docs/behavioral/company-specific/` has no GenAI companies. Do **not** expand it in this plan; add at most a line in `docs/behavioral/company-specific/startups.md`-adjacent index pointing to the new company guides.

---

## Acceptance criteria (per guide)

- [ ] Follows the section structure listed in Repo Conventions (all 10 sections present)
- [ ] Frontmatter has `title`, `tags` incl. `company-guides` + `"difficulty: intermediate"`
- [ ] Interview process table reflects the research brief (no invented rounds; hedged where public info is thin)
- [ ] ≥3 company-specific Key Technical Topics subsections with real depth (not restated generic ML)
- [ ] Quiz widget: 3 questions, valid JSON, **no ASCII apostrophes/quotes inside the JSON**, closes `'></div>`
- [ ] All internal links resolve; external links are real URLs from the sources above
- [ ] Added to `mkdocs.yml` nav **and** `docs/company-guides/index.md` (consistent ordering/grouping)
- [ ] `uv run python scripts/lint_content.py` passes; `uv run mkdocs build` emits no new warnings

## Suggested agent task split

| Task | Scope | Parallelizable |
|---|---|---|
| T0 | Phase 0 index rewrite + nav reorder | First, alone |
| T1a | mistral.md, cohere.md, hugging-face.md (model labs/platforms) | Yes, after T0 |
| T1b | perplexity.md, cursor.md, scale-ai.md (product/data companies) | Yes, after T0 |
| T2 | elevenlabs.md, character-ai.md, inference-providers.md, sierra.md | Yes, after T0 |
| T3 | frontier-stealth-labs.md, media-genai.md, ai-startups.md refresh | Yes, after T0 |
| T4 | Cross-cutting links + final validation pass | Last, alone |
