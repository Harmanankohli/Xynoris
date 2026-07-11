# Colibri / OpenClaw Content Additions — Implementation Plan

> **Purpose:** A July 2026 review of two external resources found two coverage gaps worth
> closing, plus a set of cheap cross-links:
>
> 1. **MoE offloading & expert streaming** — the memory-hierarchy side of MoE inference
>    (running 600B+ open-weight MoE models on consumer hardware by streaming experts from
>    disk). Motivated by [Colibri](https://github.com/JustVugg/colibri). We cover expert
>    parallelism only from the datacenter angle and offloading only for KV-cache.
> 2. **Personal AI assistant (self-hosted, multi-channel)** — a system-design case study for
>    the "AI assistant reachable through existing messaging apps" architecture. Motivated by
>    the [OpenClaw architecture overview](https://ppaolo.substack.com/p/openclaw-system-architecture-overview).
>    The existing `ai-agent-platform.md` case study is a generic enterprise platform and does
>    not touch channel adapters, per-channel trust boundaries, or self-hosted deployment.
> 3. **Cross-links** from existing pages to the two new ones, plus a real-world-example
>    callout in `agent-harness-engineering.md`.
>
> **Deliverables:** 2 new pages + 1 cross-link/callout pass. Three independent PRs.
> **Task ID prefix:** `CO` (Colibri/OpenClaw)
> **Dependencies:** The writing-style unification (`plans/writing-style-plan.md`) is fully
> rolled out — every new page must be *born* in the target style; there is no later rewrite
> wave to catch sloppy prose.
>
> **Decision already made — do not relitigate:** neither project gets its own page. Colibri
> and OpenClaw appear as *real-world examples* inside concept-first pages. Do not add Colibri
> to the serving-frameworks comparison table (it serves one model family and does not compete
> with vLLM/Ollama as a general choice).

---

## Conventions (read before starting any task)

Read **all three** of these before writing anything:

1. `plans/writing-style-batch-protocol.md` — this plan adopts its **§4 gates, §5 frozen-content
   rules, §7 commit format, §8 PR template, and §9 progress tracking** wholesale, with the
   deltas noted below.
2. `_templates/STYLE.md` + `_templates/STYLE-RUBRIC.md` — every new page is written in this
   voice and self-reviewed against the rubric before commit. The PR description includes the
   rubric table per file (protocol §8 format).
3. One already-styled exemplar page from the target section (named per task below).

Deltas from the batch protocol (this is a content plan, not a style-rewrite wave):

- **Branch naming:** `content/co-<n>-<slug>` (e.g. `content/co-1-moe-offloading`), not
  `style/…`. One task per branch, one branch per PR.
- **Commit format:** `feat(<section>): <summary>` conventional commits, body listing every
  file touched. End commit messages per repo convention.
- **Frozen content (§5) applies to *edits of existing files* only.** New files are obviously
  not frozen. When a task edits an existing page, everything in the §5 table is untouchable
  except where the task spec explicitly says otherwise. **Adding new rows to an index table
  or new lines to `mkdocs.yml` nav is allowed and required** — §5 freezes existing cells and
  targets, not the addition of new ones.
- **Progress tracking:** append to `plans/colibri-openclaw-progress.md` (create it with a
  `# Colibri / OpenClaw Content — Progress` header if missing), one line per task:
  `- [ ] CO-<n> — <branch> — PR #<number>`.

Page conventions (same as all prior content plans):

- **Frontmatter:** `title`, `tags` (existing taxonomy, include a `"difficulty: …"` tag),
  `last_reviewed: 2026-07`. Nothing else.
- **Concept-page anatomy:** TL;DR → Intuition → deep-dive sections (Mermaid where a diagram
  earns its place) → Code Implementation (runnable Python) → Interview Angle (5–8 real
  question phrasings) → Common Mistakes → Connections (cross-links) → Knowledge Check
  (5-question quiz using the existing `<div class="quiz" data-questions='…'>` widget format —
  copy the escaping style from a neighbor page).
- **Case-study anatomy:** mirror `docs/ml-system-design/genai-case-studies/ai-agent-platform.md`
  exactly: Problem Statement → Clarifying Questions to Ask → High-Level Architecture (Mermaid)
  → Step 1: Problem Formulation → Step 2: Data → Step 3: Model → Step 4: Serving & Inference →
  Step 5: Evaluation & Iteration → Step 6: Edge Cases & Scale → Common Mistakes → 30-Minute
  Walkthrough Outline → Knowledge Check.
- **Math:** MathJax (`$$…$$` / `$…$`), STYLE.md rules 10–15 mandatory: intuition sentence
  before every display equation, plain-terms sentence after, every symbol defined in prose
  first, worked numeric example after load-bearing equations (plain text / code spans, no new
  LaTeX walls), ~70/30 prose-to-math.
- **Code fences:** every fence declares a language (`scripts/lint_content.py` enforces).
- **Nav:** `mkdocs.yml` has exactly 7 top-level tabs — never add a tab; new pages nest inside
  the existing subsection lists at the positions given per task.
- **Size band:** match section neighbors (~280–350 lines; spot-check two neighbors). No
  6,000-word monsters, no 400-word stubs.

### Gates (every task, before commit — protocol §4)

```bash
python scripts/lint_content.py --style          # clean for changed files
mkdocs build --strict                           # zero warnings
# additionally, for any task that edits existing files:
python scripts/check_frozen_content.py --base main <existing-files-only>
```

For CO-3, the frozen-content check runs on all edited files; the only expected diff classes
are new prose, new admonition blocks, new cross-link list items, and `last_reviewed` (use
`--allow-frontmatter-field last_reviewed`).

---

## Source Material (embedded so agents need not re-fetch)

### Colibri (github.com/JustVugg/colibri)

Pure-C, zero-dependency inference engine that runs **GLM-5.2 (744B-parameter MoE)** on a
consumer machine with **~25 GB RAM**. Key facts to use as the real-world example:

- Keeps the **dense layers permanently resident** in RAM; **streams expert weights from
  disk (NVMe) on demand** as the router selects them.
- **LRU expert cache** with **learned pinning** of hot experts; automatic RAM budgeting and
  cache sizing.
- **Multi-token prediction (MTP) speculative decoding**: 2.2–2.8 tokens accepted per forward
  pass — this matters because each forward pass pays the expert-streaming cost, so accepting
  more tokens per pass amortizes disk reads.
- OpenAI-compatible HTTP server; optional CUDA backend for resident tensors; ~3.2k stars,
  validated token-exact against reference implementations.
- Peer systems to cite alongside it: **ktransformers**, **PowerInfer**, **llama.cpp**'s
  mmap-based weight paging, **AirLLM** (layer-wise streaming for dense models).

### OpenClaw (ppaolo.substack.com/p/openclaw-system-architecture-overview)

Self-hosted "operating system for AI agents": connects LLMs to messaging apps the user
already has (WhatsApp, Telegram, Discord, iMessage). Key architecture facts:

- **Hub-and-spoke around a Gateway control plane** (WebSocket server): channel adapters
  normalize inbound/outbound messages; the Gateway routes to the agent runtime and owns
  session state and security.
- **Agent runtime** = context assembly, model invocation, tool execution, state persistence.
- **Per-channel trust tiers**: main operator vs. DM vs. group chat, each mapped to a
  sandbox policy; **Docker-based tool sandboxing** for untrusted sessions.
- **Persistent memory**: SQLite-backed semantic search over conversation history.
- **Dynamic system-prompt composition** from config files and skills (textbook harness
  engineering — this is the hook for the CO-3 callout).
- **Access control**: allowlists, device pairing approval, channel-level restrictions,
  loopback-only network default, prompt-injection defenses for untrusted inbound messages.

---

## CO-1 — New page: MoE Offloading & Expert Streaming

- **Branch:** `content/co-1-moe-offloading`
- **New file:** `docs/genai/inference-optimization/moe-inference-offloading.md`
- **Also edits:** `mkdocs.yml`, `docs/genai/inference-optimization/index.md`
- **Exemplar to read first:** `docs/genai/inference-optimization/speculative-decoding.md`
  (size band ~315 lines) and `docs/genai/inference-optimization/hardware-aware-optimization.md`
  (for the memory-hierarchy framing and quiz escaping style).

### Content spec (concept-page anatomy)

- **Title:** `"MoE Offloading & Expert Streaming"`. Suggested tags: `genai`,
  `inference-optimization`, `mixture-of-experts`, `offloading`, `expert-streaming`,
  `local-inference`, `"difficulty: intermediate"`.
- **TL;DR:** the claim is that MoE sparsity turns "the model must fit in fast memory" into
  "the *active* parameters must fit in fast memory," which extends the serving memory
  hierarchy one level down (HBM → CPU DRAM → NVMe) and is why 600B+ open-weight MoE models
  run on consumer hardware at all.
- **Intuition:** library/librarian-style analogy — you don't buy every book (all experts);
  you keep the reference desk (dense layers) at hand and fetch books from the stacks (disk)
  as requests arrive, keeping recently used ones on a cart (LRU cache).
- **Deep-dive sections:**
  1. *Why sparsity makes streaming viable* — per-token active-parameter math. Worked numeric
     example with a GLM-5.2-class model: 744B total, top-k routing activates only a few
     experts per layer per token, so active bytes per token are a small fraction of total
     bytes; state the general formula as one display equation (active params = dense params
     + k × params-per-expert × MoE-layer count), rules 10–15 scaffold around it.
  2. *The extended memory hierarchy* — HBM → DRAM → NVMe with a bandwidth/capacity table
     (order-of-magnitude numbers: HBM ~TB/s, DDR ~100 GB/s, NVMe ~5–14 GB/s). Connect to
     the arithmetic-intensity story the section already teaches: decode is bandwidth-bound,
     so the question is whether expert-fetch bandwidth can hide behind compute or must
     serialize with it.
  3. *Expert caching policies* — LRU eviction, learned/static pinning of hot experts,
     prefetching from router logits of earlier layers; expert-locality across consecutive
     tokens is the empirical fact that makes caching pay.
  4. *Latency math* — worked numeric example (plain text): bytes fetched per token on a
     cache miss vs. NVMe bandwidth → added ms/token; show how hit rate moves the average.
  5. *Synergy with speculative decoding / MTP* — each forward pass pays the streaming cost
     once, so accepting 2–3 tokens per pass (Colibri's MTP) divides the per-token streaming
     overhead; cross-link `speculative-decoding.md`.
  6. *Systems that do this* — short prose survey: Colibri (pure C, GLM-5.2 on 25 GB RAM),
     ktransformers, PowerInfer (hot/cold neuron split), llama.cpp mmap paging, AirLLM.
     Explicit trade-off framing (STYLE.md rule 9): expert streaming vs. quantization vs.
     smaller dense model vs. datacenter expert parallelism — when each wins.
- **Code Implementation:** small runnable Python simulation of an LRU expert cache — random
  vs. locality-skewed (e.g. Zipfian) routing traces, print hit rate and effective ms/token
  for a couple of cache sizes. No external deps beyond stdlib/`random`.
- **Mermaid:** one diagram of the tiered hierarchy with the expert fetch/evict path.
- **Interview Angle:** 5–8 phrasings, e.g. "How would you serve a 700B MoE on a single
  workstation?", "Why does MoE change the offloading calculus vs. a dense model?", "What
  breaks first as expert cache shrinks?", "Why does speculative decoding matter more for
  disk-offloaded inference than for HBM-resident inference?".
- **Common Mistakes:** treating total params as the memory requirement; assuming expert
  routing is uniform (it's skewed — that's why caching works); ignoring that streaming
  shifts the bottleneck from bandwidth to IOPS/latency at small batch; comparing tok/s
  against datacenter serving as if they compete.
- **Connections:** `model-parallelism.md` (datacenter EP is the other answer to the same
  problem), `hardware-aware-optimization.md`, `speculative-decoding.md`, `quantization.md`
  (composable: quantized experts stream faster), `small-language-models.md`,
  `serving-frameworks.md`.
- **Knowledge Check:** 5 questions in the existing quiz-widget format.

### Wiring

- **Nav:** in `mkdocs.yml`, add
  `genai/inference-optimization/moe-inference-offloading.md` to the
  `Inference Optimization` list **immediately after**
  `genai/inference-optimization/hardware-aware-optimization.md` (end of that list).
- **Index:** add one row/entry for the new page to
  `docs/genai/inference-optimization/index.md`, matching the existing table/list style
  (see how `small-language-models.md` is listed around lines 77 and 87). Do not modify
  existing rows. Update the index's `last_reviewed` only if the file already carries one.

### Commit

```
feat(genai): add MoE offloading & expert streaming page

- docs/genai/inference-optimization/moe-inference-offloading.md (new)
- docs/genai/inference-optimization/index.md (add entry)
- mkdocs.yml (nav entry)
```

---

## CO-2 — New case study: Personal AI Assistant (Self-Hosted, Multi-Channel)

- **Branch:** `content/co-2-personal-ai-assistant`
- **New file:** `docs/ml-system-design/genai-case-studies/personal-ai-assistant.md`
- **Also edits:** `mkdocs.yml`, `docs/ml-system-design/genai-case-studies/index.md`
- **Exemplar to read first:** `docs/ml-system-design/genai-case-studies/ai-agent-platform.md`
  (anatomy) and `voice-ai-assistant.md` (size band ~310 lines). Match their heading
  structure exactly.

### Content spec (case-study anatomy)

- **Title:** `"Design a Personal AI Assistant (Self-Hosted, Multi-Channel)"`. Suggested
  tags: `ml-system-design`, `genai-case-studies`, `agents`, `gateway`, `sandboxing`,
  `"difficulty: advanced"`.
- **Problem statement:** design an assistant one user (or household/small team) reaches
  through messaging apps they already use — WhatsApp, Telegram, Discord, iMessage — running
  on infrastructure they control (laptop/VPS), with persistent memory and tool access.
- **Clarifying questions:** single-user vs. multi-tenant? which channels at launch? tool
  surface (shell/browser/files vs. read-only)? self-hosted hard requirement or preference?
  latency expectations per channel? who else can message it (groups, unknown senders)?
- **High-level architecture (Mermaid):** hub-and-spoke — channel adapters → Gateway control
  plane (WebSocket, session state, authn/authz) → agent runtime (context assembly, model
  call, tool loop) → sandboxed tool executors + memory store. Use OpenClaw as the named
  reference architecture throughout, but keep every section concept-first.
- **The distinctive design content (spread across Steps 1–6):**
  - *Control plane vs. agent runtime separation* — channels are dumb adapters that
    normalize to one message schema; the Gateway owns routing, sessions, and security so
    the runtime stays channel-agnostic. Trade-off vs. per-channel bots.
  - *Trust tiering* — owner DM vs. known-group vs. unknown sender, each tier mapped to a
    tool policy and sandbox level (no sandbox / Docker / no tools). This is the load-bearing
    security idea; frame prompt injection as "untrusted inbound messages are attacker
    input to your agent" and cross-link `genai/agentic-systems/agent-safety-guardrails.md`
    and `genai/prompt-engineering/prompt-security.md`.
  - *Session & memory isolation* — per-channel/per-peer sessions; SQLite + embedding search
    is genuinely enough at personal scale (state the opinion, justify it: single-writer,
    ~10⁴–10⁵ messages, no ops burden); what leaks if group and DM share memory.
  - *Model strategy* — hosted API vs. local model trade-off (privacy/cost/capability);
    routing cheap-model-first for chitchat, strong model for tool use; cross-link
    `genai/production-patterns/model-routing.md` and (if CO-1 is merged)
    `genai/inference-optimization/moe-inference-offloading.md` for the local-model option.
  - *Serving & operations* — always-on daemon on a VPS vs. laptop; loopback-default
    network posture, device pairing, allowlists; delivery semantics when a channel
    disconnects (queue + replay); one worked cost estimate (tokens/day × price) in plain
    text.
  - *Evaluation* — hard to eval a personal assistant offline; emphasize trace review,
    canary sessions, tool-call success rate, and a red-team pass on the untrusted-channel
    path.
  - *Edge cases & scale* — group-chat mention gating, concurrent messages from two
    channels, long-running tool calls vs. messaging-app timeouts, migrating memory between
    hosts.
- **Common Mistakes:** designing it as "a bot per channel" (duplicated state, no shared
  memory); one global trust level; letting group-chat content into the operator's context
  without provenance tags; skipping the sandbox because "it's my own machine."
- **30-Minute Walkthrough Outline** and **Knowledge Check** (5 questions), matching the
  section's format.

### Wiring

- **Nav:** in `mkdocs.yml`, add
  `ml-system-design/genai-case-studies/personal-ai-assistant.md` to the `GenAI Case Studies`
  list **immediately after** `ml-system-design/genai-case-studies/ai-agent-platform.md`.
- **Index:** add one row to the table in
  `docs/ml-system-design/genai-case-studies/index.md` (see rows around line 81), directly
  after the AI Agent Platform row: focus-column text like
  `Gateway control plane, channel adapters, trust tiers, sandboxing`. Do not modify
  existing rows.

### Commit

```
feat(ml-system-design): add personal AI assistant case study

- docs/ml-system-design/genai-case-studies/personal-ai-assistant.md (new)
- docs/ml-system-design/genai-case-studies/index.md (add row)
- mkdocs.yml (nav entry)
```

---

## CO-3 — Cross-links + harness real-world callout

- **Branch:** `content/co-3-crosslinks`
- **Depends on:** CO-1 **and** CO-2 merged to `main` first (this task links to both new
  pages; `mkdocs build --strict` fails on dangling links otherwise).
- **Edits (existing files only — frozen-content rules in full force):**

| File | Change |
|---|---|
| `docs/genai/inference-optimization/model-parallelism.md` | In the FAQ item about expert parallelism for MoE (line ~285), append one sentence pointing to the new page as the single-machine counterpart: EP shards experts across GPUs; expert *streaming* pages them from disk when you have one machine. Link `[MoE Offloading & Expert Streaming](moe-inference-offloading.md)`. |
| `docs/genai/inference-optimization/hardware-aware-optimization.md` | In the Connections section (line ~658 area), add one cross-link entry for the new page, matching the existing entry format. |
| `docs/genai/inference-optimization/serving-frameworks.md` | In the Ollama/local-deployment prose (NOT the comparison table — table cells are frozen and the decision above excludes Colibri from it), add 1–2 sentences: single-model specialist engines (Colibri for GLM-5.2-class MoE, PowerInfer) exist beyond general frameworks, with a link to the new page. |
| `docs/genai/context-engineering/agent-harness-engineering.md` | Add a short real-world-example admonition (`!!! example "Real-world example: OpenClaw"`, ~4–6 sentences) after the System-Prompt Architecture section: OpenClaw's dynamic prompt composition from config + skills, per-channel session state, and Docker tool sandboxing as a public, inspectable implementation of the page's ideas. Link the case study `[Personal AI Assistant](../../ml-system-design/genai-case-studies/personal-ai-assistant.md)` (verify the relative path against how sibling pages cross-link across sections) and the OpenClaw article URL. |
| `docs/genai/agentic-systems/agent-safety-guardrails.md` | In its Connections section, add one cross-link to the new case study (trust tiers + sandboxing in practice), matching existing entry format. |

- **Rules:** new prose, new list items, and new admonition blocks only. No edits inside
  existing sentences except where a task row above explicitly appends to one. Update
  `last_reviewed: 2026-07` on every touched file. Run the frozen-content gate with
  `--allow-frontmatter-field last_reviewed` on all five files.

### Commit

```
feat(genai): cross-link MoE offloading page and personal-assistant case study

- docs/genai/inference-optimization/model-parallelism.md
- docs/genai/inference-optimization/hardware-aware-optimization.md
- docs/genai/inference-optimization/serving-frameworks.md
- docs/genai/context-engineering/agent-harness-engineering.md
- docs/genai/agentic-systems/agent-safety-guardrails.md
```

---

## Execution order & PR checklist

1. **CO-1** and **CO-2** are independent — run in parallel, separate branches/PRs.
2. **CO-3** starts only after both are merged.
3. Every PR description uses the protocol §8 template (files list, STYLE-RUBRIC table with
   all 16 columns per authored/rewritten file — CO-3's small insertions still get a row —
   and the three gate checkboxes).
4. Every PR appends its line to `plans/colibri-openclaw-progress.md`.
