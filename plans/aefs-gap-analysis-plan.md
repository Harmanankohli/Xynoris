# AEFS Gap Analysis — AI Engineering from Scratch Curriculum Alignment Plan

> **Purpose:** A July 2026 comparison of the [AI Engineering from Scratch](https://aiengineeringfromscratch.com/)
> (AEFS) curriculum (20 phases, ~503 lessons) against the Xynoris codebase identified topics that AEFS
> covers in depth but Xynoris either lacks entirely or treats only at surface level. This plan closes
> those gaps, organized by AEFS phase, prioritized by interview relevance.
>
> **Source:** `github.com/rohitg00/ai-engineering-from-scratch` — MIT-licensed, math-first curriculum
> covering setup through autonomous swarms in Python, TypeScript, Rust, and Julia.
>
> **Scope:** This plan does NOT replicate AEFS's hands-on "build from scratch" pedagogy — Xynoris
> is an interview-prep resource. Instead, it identifies *conceptual and topical gaps* where AEFS
> coverage reveals missing interview-relevant content.
>
> **Estimated new pages:** ~85–95 new pages + ~15 enhancement/refresh tasks
> **Task ID prefix:** `AE` (AEFS alignment)
> **Dependencies:** All prior plans (initial, math-foundations, ml-system-design, genai-deep-dive,
> dsa-patterns, mcp-a2a, content-gaps, cross-plan-gaps, missing-topics-2026, research-frontiers,
> advanced-topics, rag-agentic-patterns, writing-style) should be complete. This plan only adds;
> it does not refactor existing pages except where cross-links are added.

---

## Conventions (read before starting any task)

- **Templates:** Use `_templates/` (`concept-template.md`, `question-template.md`,
  `system-design-template.md`, `company-guide-template.md`). Follow `docs/contributing.md`.
- **Page anatomy (concept pages):** TL;DR → Intuition → Deep dive sections with Mermaid diagrams →
  Code Implementation (runnable Python) → Interview Angle (5–8 real question phrasings) → Common
  Mistakes → Connections (cross-links) → Knowledge Check (5-question quiz using the existing quiz
  widget format from `docs/assets/javascripts/quiz.js`).
- **Math:** MathJax via `pymdownx.arithmatex` — use `$$...$$` / `$...$`.
- **Code blocks:** Every fence must declare a language (`scripts/lint_content.py` enforces this).
- **Quality gate for every task:** `mkdocs build --strict` passes with zero warnings, and
  `python scripts/lint_content.py` passes.
- **Nav:** `mkdocs.yml` has exactly 7 top-level tabs (Home, Foundations, Deep Learning, GenAI,
  ML System Design, Coding, Interview Prep). Do NOT add new tabs — all new sections nest inside
  existing tabs.
- **Tags:** Every new page gets `tags:` frontmatter following the existing taxonomy.
- **Writing style:** Follow `_templates/STYLE.md` and `_templates/STYLE-RUBRIC.md`. Every new
  page must be born in the target style.
- **Quizzes:** Every new content page MUST include a 5-question quiz widget at the bottom.

---

## Coverage Summary: AEFS Phases vs. Xynoris

| AEFS Phase | Coverage | Notes |
|---|---|---|
| 00 — Setup & Tooling | 🔴 None | Not interview-critical; skip most, add selected practical topics |
| 01 — Math Foundations | 🟡 Partial | Core covered; advanced topics (Fourier, convex opt, graph theory) missing |
| 02 — ML Fundamentals | 🟢 Strong | Minor gaps (KNN concept page, imbalanced data, ML pipelines) |
| 03 — Deep Learning Core | 🟢 Strong | Minor gap (JAX intro) |
| 04 — Computer Vision | 🟡 Partial | Architecture pages exist; missing CV-specific deep dives (detection, segmentation, 3D) |
| 05 — NLP Foundations | 🟡 Partial | Modern NLP well covered; classical NLP tasks missing (sentiment, QA, summarization, seq2seq) |
| 06 — Speech & Audio | 🔴 Minimal | Single summary page vs. 17 AEFS lessons |
| 07 — Transformers | 🟢 Strong | Well covered across genai/llm-internals/ and deep-learning/ |
| 08 — Generative AI | 🟡 Partial | Diffusion/flow covered; GAN variants, evaluation metrics missing |
| 09 — Reinforcement Learning | 🟡 Partial | Fundamentals + bandits covered; core algorithms (Q-learning, DQN, PPO) missing |
| 10 — LLMs from Scratch | 🟢 Strong | Well covered across genai/ and coding/genai-from-scratch/ |
| 11 — LLM Engineering | 🟢 Strong | Excellent coverage |
| 12 — Multimodal AI | 🟢 Strong | Good coverage; specific model architecture deep-dives could be added |
| 13 — Tools & Protocols | 🟡 Partial | MCP/A2A covered; missing transport/security/gateway details |
| 14 — Agent Engineering | 🟡 Partial | Architecture covered; specific patterns, SDKs, benchmarks missing |
| 15 — Autonomous Systems | 🟡 Partial | Reasoning/safety covered; long-horizon autonomy gaps |
| 16 — Multi-Agent & Swarms | 🔴 Minimal | Only multi-agent orchestration page; swarm patterns/protocols missing |
| 17 — Infrastructure & Production | 🟢 Strong | Good coverage; serving framework internals could be deeper |
| 18 — Ethics, Safety & Alignment | 🟡 Partial | Good base; advanced alignment, jailbreaking, governance missing |
| 19 — Capstone Projects | 🟡 Different | Xynoris has from-scratch + mock interviews; no end-to-end project guides |

---

## Phase Dependency Graph

```
AE-0  (Placeholders + Nav wiring)
 ├── AE-1  (Math & ML Foundations gaps)
 ├── AE-2  (Computer Vision deep dives)
 ├── AE-3  (NLP classical tasks)
 ├── AE-4  (Speech & Audio section)
 ├── AE-5  (Reinforcement Learning completeness)
 ├── AE-6  (Generative AI gaps)
 ├── AE-7  (Tools, Protocols & MCP depth)
 ├── AE-8  (Agent Engineering patterns)
 ├── AE-9  (Autonomous & Multi-Agent systems)
 ├── AE-10 (Infrastructure & Serving depth)
 ├── AE-11 (Ethics, Safety & Alignment depth)
 └── AE-12 (From-scratch coding expansions)
       └── AE-13 (Cross-links, nav polish, QA)  ← requires AE-1..AE-12
```

Phases AE-1 through AE-12 are independent and can run in parallel once AE-0 lands.

---

## Phase AE-0 — Placeholder Files & Navigation

> **Goal:** Create every new file as a placeholder (title + one-line description + `tags:` frontmatter)
> and wire up `mkdocs.yml` so parallel content agents never touch the nav again.

### AE-0.1 — Create all placeholder files

**Task:** Create all files listed in phases AE-1 through AE-12 below with valid frontmatter, an H1,
and a one-sentence description. No content yet.

### AE-0.2 — Wire up mkdocs.yml navigation

**Task:** Add all new files to `mkdocs.yml` nav in appropriate locations within the existing 7-tab
structure. Follow existing section organization patterns.

### AE-0.3 — Create progress tracker

**Task:** Create `plans/aefs-gap-analysis-progress.md` with one row per task, columns for status
and style-rubric pass/fail.

---

## Phase AE-1 — Math & ML Foundations Gaps

> **AEFS Phases:** 01 (Math Foundations), 02 (ML Fundamentals)
> **Tab:** Foundations
> **Estimated pages:** 10 new + 2 enhancements

### AE-1.1 — Advanced Math Topics

These topics appear in AEFS Phase 01 but are absent from Xynoris. Prioritized by interview frequency.

| Task | File | AEFS Source | Interview Relevance |
|---|---|---|---|
| AE-1.1a | `docs/math-foundations/linear-algebra/norms-and-distances.md` | Phase 01-14 | L1/L2/cosine distance asked in embedding, regularization, retrieval contexts |
| AE-1.1b | `docs/math-foundations/calculus/numerical-stability.md` | Phase 01-13 | Underflow/overflow in softmax, log-sum-exp; debugging DL training |
| AE-1.1c | `docs/math-foundations/calculus/optimization-methods.md` | Phase 01-08, 01-18 | Gradient descent variants, convex vs non-convex, convergence — foundational for DL |
| AE-1.1d | `docs/math-foundations/probability-statistics/sampling-methods.md` | Phase 01-16 | MCMC, rejection sampling, importance sampling — used in RL, Bayesian, generative models |
| AE-1.1e | `docs/math-foundations/linear-algebra/tensor-operations.md` | Phase 01-12 | Einstein notation, broadcasting, contraction — PyTorch/JAX interview questions |

**Lower priority** (add only if bandwidth allows):

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-1.1f | `docs/math-foundations/information-theory/fourier-transforms.md` | Phase 01-20 | Relevant for audio/signal processing roles; niche |
| AE-1.1g | `docs/math-foundations/information-theory/graph-theory-foundations.md` | Phase 01-21 | Prerequisite for GNNs; partially covered in DSA graphs |
| AE-1.1h | `docs/math-foundations/probability-statistics/stochastic-processes.md` | Phase 01-22 | Markov chains, random walks — RL prerequisite |

### AE-1.2 — ML Fundamentals Gaps

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-1.2a | `docs/ml-fundamentals/supervised-learning/knn.md` | Phase 02-06 | We have knn from-scratch but no concept page; frequently asked |
| AE-1.2b | `docs/ml-fundamentals/imbalanced-data.md` | Phase 02-17 | Oversampling, undersampling, SMOTE, class weights — standard ML question |
| AE-1.2c | `docs/ml-fundamentals/ml-pipelines.md` | Phase 02-13 | End-to-end pipeline concepts (preprocessing → training → validation → deployment) |

### AE-1.3 — Enhance existing pages

| Task | Target | Enhancement |
|---|---|---|
| AE-1.3a | `docs/ml-fundamentals/supervised-learning/gradient-boosting.md` | Add AEFS-inspired coverage of histogram-based boosting (LightGBM), ordered boosting (CatBoost) |
| AE-1.3b | `docs/math-foundations/linear-algebra/eigendecomposition.md` | Add connection to PCA and spectral methods per AEFS Phase 01-10 |

---

## Phase AE-2 — Computer Vision Deep Dives

> **AEFS Phase:** 04 (Computer Vision — 28 lessons)
> **Tab:** Deep Learning
> **Estimated pages:** 8–10 new
>
> **Current state:** Xynoris has `deep-learning/architectures/cnns.md`, `modern-vision-backbones.md`,
> and `ml-system-design/computer-vision/` (5 system design pages). AEFS has 28 dedicated CV lessons
> covering the full stack from pixels to world models.

### AE-2.1 — Core CV Concepts (High Priority)

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-2.1a | `docs/deep-learning/computer-vision/object-detection.md` | Phase 04-06 | YOLO, Faster R-CNN, anchor-based vs anchor-free; complements system-design page |
| AE-2.1b | `docs/deep-learning/computer-vision/semantic-segmentation.md` | Phase 04-07 | U-Net, FCN, DeepLab; essential for CV roles |
| AE-2.1c | `docs/deep-learning/computer-vision/instance-segmentation.md` | Phase 04-08 | Mask R-CNN, panoptic segmentation |
| AE-2.1d | `docs/deep-learning/computer-vision/image-fundamentals.md` | Phase 04-01 | Pixels, channels, color spaces, convolution operations — foundational |
| AE-2.1e | `docs/deep-learning/computer-vision/convolutions-deep-dive.md` | Phase 04-02 | Kernel mechanics, stride, padding, dilated/depthwise convolutions |

### AE-2.2 — Advanced CV Topics

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-2.2a | `docs/deep-learning/computer-vision/3d-vision.md` | Phase 04-13, 04-22 | NeRF, Gaussian splatting — AR/VR/robotics roles |
| AE-2.2b | `docs/deep-learning/computer-vision/multi-object-tracking.md` | Phase 04-27 | SORT, DeepSORT, ByteTrack — video/surveillance roles |
| AE-2.2c | `docs/deep-learning/computer-vision/keypoint-pose-estimation.md` | Phase 04-21 | OpenPose, MediaPipe — robotics/AR roles |
| AE-2.2d | `docs/deep-learning/computer-vision/image-retrieval.md` | Phase 04-20 | Metric learning, contrastive loss, image search — e-commerce/search roles |
| AE-2.2e | `docs/deep-learning/computer-vision/depth-estimation.md` | Phase 04-26 | Monocular depth, stereo vision — autonomous driving roles |

### AE-2.3 — Create section index

| Task | File | Notes |
|---|---|---|
| AE-2.3a | `docs/deep-learning/computer-vision/index.md` | Section index linking to all CV pages |

### AE-2.4 — Wire nav under Deep Learning tab

**Task:** Add `Computer Vision:` subsection under `Deep Learning` tab in `mkdocs.yml`, after
`Architectures` and before `Training Practices`.

---

## Phase AE-3 — NLP Classical Tasks

> **AEFS Phase:** 05 (NLP Foundations — 29 lessons)
> **Tab:** Deep Learning (under NLP subsection)
> **Estimated pages:** 8–10 new
>
> **Current state:** Xynoris NLP covers tokenization, embeddings, language models (BERT/GPT/T5),
> fine-tuning, and evaluation. AEFS reveals gaps in classical NLP tasks that remain interview staples.

### AE-3.1 — Classical NLP Tasks (High Priority)

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-3.1a | `docs/nlp/classical-nlp/sentiment-analysis.md` | Phase 05-05 | Lexicon-based → ML → DL approaches; complements text-classification |
| AE-3.1b | `docs/nlp/classical-nlp/sequence-to-sequence.md` | Phase 05-09 | Encoder-decoder architecture, teacher forcing, beam search |
| AE-3.1c | `docs/nlp/classical-nlp/question-answering.md` | Phase 05-13 | Extractive vs abstractive, SQuAD-style, open-domain QA |
| AE-3.1d | `docs/nlp/classical-nlp/summarization.md` | Phase 05-12 | Extractive vs abstractive, ROUGE evaluation, modern approaches |
| AE-3.1e | `docs/nlp/classical-nlp/machine-translation.md` | Phase 05-11 | Statistical → neural MT, transformer-based, BLEU evaluation |

### AE-3.2 — NLP Analysis Tasks

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-3.2a | `docs/nlp/classical-nlp/topic-modeling.md` | Phase 05-15 | LDA, NMF, neural topic models; complements clustering |
| AE-3.2b | `docs/nlp/classical-nlp/pos-tagging-parsing.md` | Phase 05-07 | POS tags, dependency parsing, constituency parsing |
| AE-3.2c | `docs/nlp/classical-nlp/coreference-resolution.md` | Phase 05-24 | Mention detection, entity clustering, neural coref |
| AE-3.2d | `docs/nlp/classical-nlp/relation-extraction.md` | Phase 05-26 | Knowledge graph construction, entity-relation triples |
| AE-3.2e | `docs/nlp/classical-nlp/multilingual-nlp.md` | Phase 05-18 | mBERT, XLM-R, cross-lingual transfer |

---

## Phase AE-4 — Speech & Audio Section

> **AEFS Phase:** 06 (Speech & Audio — 17 lessons)
> **Tab:** Deep Learning
> **Estimated pages:** 6–8 new
>
> **Current state:** Xynoris has a single page `genai/multimodal/speech-audio.md`. AEFS has 17
> dedicated lessons. Audio/speech is increasingly relevant for Apple, Google, Meta, and voice-AI
> startup interviews.
>
> **Strategy:** Don't replicate all 17 AEFS lessons. Create a focused section covering the
> interview-essential topics.

### AE-4.1 — Core Speech & Audio

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-4.1a | `docs/deep-learning/speech-audio/index.md` | — | Section overview and navigation |
| AE-4.1b | `docs/deep-learning/speech-audio/audio-fundamentals.md` | Phase 06-01, 06-02 | Waveforms, sampling, FFT, spectrograms, mel features |
| AE-4.1c | `docs/deep-learning/speech-audio/speech-recognition.md` | Phase 06-04, 06-05 | ASR architectures, CTC, Whisper, end-to-end models |
| AE-4.1d | `docs/deep-learning/speech-audio/text-to-speech.md` | Phase 06-07 | TTS architectures, Tacotron, VITS, neural vocoders |
| AE-4.1e | `docs/deep-learning/speech-audio/voice-agents.md` | Phase 06-12, 06-14, 06-15 | Voice assistant pipelines, VAD, turn-taking, streaming S2S |
| AE-4.1f | `docs/deep-learning/speech-audio/audio-language-models.md` | Phase 06-10, 06-13 | Neural audio codecs (EnCodec, SNAC), audio LMs |
| AE-4.1g | `docs/deep-learning/speech-audio/speaker-recognition.md` | Phase 06-06 | Speaker verification, voice biometrics |

### AE-4.2 — Enhance existing page

| Task | Target | Enhancement |
|---|---|---|
| AE-4.2a | `docs/genai/multimodal/speech-audio.md` | Add cross-links to new section; refocus as multimodal integration overview |

---

## Phase AE-5 — Reinforcement Learning Completeness

> **AEFS Phase:** 09 (Reinforcement Learning — 12 lessons)
> **Tab:** Deep Learning (under Reinforcement Learning subsection)
> **Estimated pages:** 5–7 new
>
> **Current state:** Xynoris has `rl-fundamentals.md`, `policy-gradient-methods.md`,
> `mcts-and-search.md`, `multi-armed-bandits.md`. AEFS reveals gaps in core RL algorithms
> (Q-learning, DQN, PPO) that are standard interview questions.

### AE-5.1 — Core RL Algorithms

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-5.1a | `docs/deep-learning/reinforcement-learning/dynamic-programming.md` | Phase 09-02 | Value/policy iteration, Bellman equations — RL theory foundation |
| AE-5.1b | `docs/deep-learning/reinforcement-learning/q-learning.md` | Phase 09-04 | Q-learning, SARSA, temporal difference — the most-asked RL algorithm |
| AE-5.1c | `docs/deep-learning/reinforcement-learning/deep-q-networks.md` | Phase 09-05 | DQN, experience replay, target networks, Double DQN, Dueling DQN |
| AE-5.1d | `docs/deep-learning/reinforcement-learning/actor-critic-methods.md` | Phase 09-07 | A2C, A3C, advantage estimation — bridge from PG to PPO |
| AE-5.1e | `docs/deep-learning/reinforcement-learning/ppo.md` | Phase 09-08 | PPO algorithm, clipped objective, implementation — the RLHF workhorse |

### AE-5.2 — Applied RL Topics

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-5.2a | `docs/deep-learning/reinforcement-learning/multi-agent-rl.md` | Phase 09-10 | MARL, MADDPG, cooperative vs competitive — pairs with multi-agent systems |
| AE-5.2b | `docs/deep-learning/reinforcement-learning/sim-to-real.md` | Phase 09-11 | Domain randomization, system identification — robotics roles |

---

## Phase AE-6 — Generative AI Gaps

> **AEFS Phase:** 08 (Generative AI — 14 lessons)
> **Tab:** GenAI (under Multimodal) or Deep Learning (under Architectures)
> **Estimated pages:** 5–6 new
>
> **Current state:** Xynoris covers diffusion, flow matching, VAEs, and GANs at architecture level.
> AEFS reveals gaps in GAN variants and generative evaluation.

### AE-6.1 — GAN Variants & Techniques

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-6.1a | `docs/deep-learning/architectures/conditional-gans.md` | Phase 08-03, 08-04 | cGAN, Pix2Pix, image-to-image translation |
| AE-6.1b | `docs/deep-learning/architectures/stylegan.md` | Phase 08-05 | Style mixing, progressive growing, latent space manipulation |

### AE-6.2 — Generative Model Evaluation

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-6.2a | `docs/genai/evaluation/generative-evaluation-metrics.md` | Phase 08-14 | FID, IS, CLIP score, LPIPS — essential for any generative model discussion |

### AE-6.3 — Generation Techniques

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-6.3a | `docs/genai/multimodal/inpainting-editing.md` | Phase 08-09 | Inpainting, outpainting, image editing — practical diffusion applications |
| AE-6.3b | `docs/genai/multimodal/3d-generation.md` | Phase 08-12 | NeRF-based, SDS, multi-view diffusion — emerging role category |
| AE-6.3c | `docs/genai/multimodal/controlnet-conditioning.md` | Phase 08-08 | ControlNet, LoRA for diffusion, conditioning mechanisms |

---

## Phase AE-7 — Tools, Protocols & MCP Depth

> **AEFS Phase:** 13 (Tools & Protocols — 23 lessons)
> **Tab:** GenAI (under Agentic Systems or new Production Patterns subsection)
> **Estimated pages:** 6–8 new
>
> **Current state:** Xynoris has MCP/A2A overview pages and from-scratch implementations.
> AEFS goes deeper into MCP internals, transports, security, and gateway patterns.

### AE-7.1 — MCP Depth

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-7.1a | `docs/genai/agentic-systems/mcp-transports.md` | Phase 13-09 | stdio, SSE, streamable HTTP; transport selection criteria |
| AE-7.1b | `docs/genai/agentic-systems/mcp-security.md` | Phase 13-15, 13-16 | Tool poisoning, OAuth 2.1, trust boundaries |
| AE-7.1c | `docs/genai/agentic-systems/mcp-advanced-patterns.md` | Phase 13-10, 13-11, 13-12, 13-13 | Resources, prompts, sampling, roots, elicitation, async tasks |
| AE-7.1d | `docs/genai/agentic-systems/mcp-gateways.md` | Phase 13-17, 13-18 | Gateways, registries, production auth patterns |

### AE-7.2 — Tool Ecosystem

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-7.2a | `docs/genai/agentic-systems/tool-schema-design.md` | Phase 13-05 | Tool schema best practices, error handling, validation |
| AE-7.2b | `docs/genai/production-patterns/opentelemetry-genai.md` | Phase 13-20 | OTel GenAI semantic conventions, trace/span design |
| AE-7.2c | `docs/genai/production-patterns/llm-routing.md` | Phase 13-21 | Model routing strategies, fallback chains, cost-quality tradeoffs |
| AE-7.2d | `docs/genai/agentic-systems/agent-sdks.md` | Phase 13-22 | Skills, agent SDKs, framework comparison |

---

## Phase AE-8 — Agent Engineering Patterns

> **AEFS Phase:** 14 (Agent Engineering — 42 lessons)
> **Tab:** GenAI (under Agentic Systems)
> **Estimated pages:** 10–12 new
>
> **Current state:** Xynoris has 14+ agentic systems pages covering architectures, memory,
> orchestration, tool use, and specialized agents. AEFS has 42 lessons going much deeper into
> specific agent patterns, memory architectures, planning strategies, and SDK-specific patterns.

### AE-8.1 — Agent Reasoning Patterns (High Priority)

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-8.1a | `docs/genai/agentic-systems/plan-and-execute.md` | Phase 14-02 | ReWOO, plan-then-execute, structured planning |
| AE-8.1b | `docs/genai/agentic-systems/verbal-rl-reflexion.md` | Phase 14-03 | Reflexion, verbal reinforcement, self-correction loops |
| AE-8.1c | `docs/genai/agentic-systems/tree-search-agents.md` | Phase 14-04 | Tree of Thoughts, LATS, search-guided reasoning |
| AE-8.1d | `docs/genai/agentic-systems/self-refine.md` | Phase 14-05 | Self-refine, CRITIC, iterative refinement patterns |

### AE-8.2 — Agent Memory Deep Dives

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-8.2a | `docs/genai/agentic-systems/virtual-context-memory.md` | Phase 14-07 | MemGPT, virtual context management, memory paging |
| AE-8.2b | `docs/genai/agentic-systems/sleep-time-compute.md` | Phase 14-08 | Memory blocks, background processing, sleep-time compute |
| AE-8.2c | `docs/genai/agentic-systems/skill-libraries.md` | Phase 14-10 | Voyager-style skill acquisition, reusable action libraries |

### AE-8.3 — Agent Frameworks & SDKs

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-8.3a | `docs/genai/agentic-systems/langgraph-patterns.md` | Phase 14-13 | Stateful graphs, cycles, conditional edges, state management |
| AE-8.3b | `docs/genai/agentic-systems/agent-framework-comparison.md` | Phase 14-14, 14-15, 14-16, 14-17, 14-18 | AutoGen vs CrewAI vs LangGraph vs OpenAI SDK vs Claude SDK vs Agno |
| AE-8.3c | `docs/genai/agentic-systems/voice-agents.md` | Phase 14-22 | Pipecat, LiveKit, real-time voice agent architectures |

### AE-8.4 — Agent Evaluation & Production

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-8.4a | `docs/genai/agentic-systems/agent-benchmarks.md` | Phase 14-19, 14-20 | SWE-bench, GAIA, AgentBench, WebArena, OSWorld — expand existing evaluation page |
| AE-8.4b | `docs/genai/agentic-systems/agent-failure-modes.md` | Phase 14-26 | Common failure patterns, debugging strategies, recovery |

---

## Phase AE-9 — Autonomous & Multi-Agent Systems

> **AEFS Phases:** 15 (Autonomous Systems — 22 lessons), 16 (Multi-Agent & Swarms — 25 lessons)
> **Tab:** GenAI
> **Estimated pages:** 8–10 new
>
> **Current state:** Xynoris covers multi-agent orchestration at a high level. AEFS reveals deep
> gaps in swarm coordination, autonomous system safety, and multi-agent communication protocols.

### AE-9.1 — Autonomous Systems (High Priority)

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-9.1a | `docs/genai/agentic-systems/long-horizon-agents.md` | Phase 15-01, 15-02 | METR-style evaluation, STaR/V-STaR reasoning, long-horizon planning |
| AE-9.1b | `docs/genai/agentic-systems/evolutionary-agents.md` | Phase 15-03, 15-04 | AlphaEvolve, Darwin Gödel, evolutionary coding |
| AE-9.1c | `docs/genai/agentic-systems/self-improving-agents.md` | Phase 15-07, 15-08 | Recursive self-improvement, bounded improvement, AI Scientist v2 |
| AE-9.1d | `docs/genai/agentic-systems/agent-safety-mechanisms.md` | Phase 15-12, 15-13, 15-14 | Durable execution, cost governors, kill switches, canary tokens |

### AE-9.2 — Multi-Agent Coordination

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-9.2a | `docs/genai/agentic-systems/multi-agent-communication.md` | Phase 16-03, 16-12 | Communication protocols, message passing, A2A integration |
| AE-9.2b | `docs/genai/agentic-systems/multi-agent-patterns.md` | Phase 16-05, 16-06, 16-07, 16-08 | Supervisor, hierarchical, debate, role specialization |
| AE-9.2c | `docs/genai/agentic-systems/swarm-architectures.md` | Phase 16-09, 16-19 | Parallel swarms, PSO, ACO, emergent behavior |
| AE-9.2d | `docs/genai/agentic-systems/shared-memory-consensus.md` | Phase 16-13, 16-14 | Blackboard systems, consensus protocols, BFT for agents |
| AE-9.2e | `docs/genai/agentic-systems/generative-agents.md` | Phase 16-17, 16-18 | Generative agents simulation, theory of mind, emergent social behavior |
| AE-9.2f | `docs/genai/agentic-systems/multi-agent-evaluation.md` | Phase 16-24 | Coordination benchmarks, evaluation frameworks for multi-agent |

---

## Phase AE-10 — Infrastructure & Serving Depth

> **AEFS Phase:** 17 (Infrastructure & Production — 28 lessons)
> **Tab:** GenAI (Inference Optimization, Production Patterns) and ML System Design (Infrastructure)
> **Estimated pages:** 6–8 new
>
> **Current state:** Xynoris has strong coverage across inference optimization (16 pages),
> production patterns (6 pages), and ML infrastructure (13 pages). AEFS reveals depth gaps
> in specific serving frameworks and production operations.

### AE-10.1 — Serving Framework Internals

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-10.1a | `docs/genai/inference-optimization/vllm-internals.md` | Phase 17-04 | PagedAttention, continuous batching, chunked prefill — the dominant serving framework |
| AE-10.1b | `docs/genai/inference-optimization/sglang-internals.md` | Phase 17-06 | RadixAttention, constrained decoding, frontend DSL |
| AE-10.1c | `docs/genai/inference-optimization/tensorrt-llm.md` | Phase 17-07 | TensorRT-LLM, FP8, Blackwell optimizations |

### AE-10.2 — Production Operations

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-10.2a | `docs/genai/production-patterns/ai-gateways.md` | Phase 17-19 | LiteLLM, Portkey, Kong AI Gateway — routing and proxy patterns |
| AE-10.2b | `docs/genai/production-patterns/deployment-strategies.md` | Phase 17-20, 17-21 | Shadow, canary, progressive rollout, A/B testing for LLMs |
| AE-10.2c | `docs/genai/production-patterns/sre-for-ai.md` | Phase 17-23, 17-24 | SRE practices, chaos engineering, load testing for LLM APIs |
| AE-10.2d | `docs/genai/production-patterns/finops-llms.md` | Phase 17-27 | Unit economics, cost allocation, budget management for LLM workloads |
| AE-10.2e | `docs/genai/inference-optimization/cold-start-mitigation.md` | Phase 17-10 | Warm pools, model preloading, speculative loading strategies |

---

## Phase AE-11 — Ethics, Safety & Alignment Depth

> **AEFS Phase:** 18 (Ethics, Safety & Alignment — 30 lessons)
> **Tab:** GenAI (Guardrails & Safety, Alignment, Security)
> **Estimated pages:** 8–10 new
>
> **Current state:** Xynoris has 9 guardrails pages, 7 security pages, and 3 alignment pages.
> AEFS has 30 lessons going much deeper into adversarial attacks, governance, and frontier safety.

### AE-11.1 — Advanced Alignment (High Priority)

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-11.1a | `docs/genai/alignment/deceptive-alignment.md` | Phase 18-06, 18-07 | Mesa-optimization, sleeper agents, persistent deception |
| AE-11.1b | `docs/genai/alignment/scheming-and-control.md` | Phase 18-08, 18-09, 18-10 | In-context scheming, alignment faking, AI control under subversion |
| AE-11.1c | `docs/genai/alignment/frontier-safety-frameworks.md` | Phase 18-18 | RSP, Preparedness Framework, Frontier Safety Framework — Anthropic/OpenAI/DeepMind |

### AE-11.2 — Advanced Adversarial Techniques

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-11.2a | `docs/genai/security/many-shot-jailbreaking.md` | Phase 18-13 | Many-shot, visual jailbreaks, multi-turn attacks |
| AE-11.2b | `docs/genai/security/red-team-tooling.md` | Phase 18-16 | Garak, PyRIT, Llama Guard — automated red-teaming tools |
| AE-11.2c | `docs/genai/security/dual-use-evaluation.md` | Phase 18-17, 18-30 | WMDP benchmark, dual-use risk assessment (cyber/bio/chem) |

### AE-11.3 — Governance & Compliance

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-11.3a | `docs/genai/guardrails-safety/model-cards.md` | Phase 18-26 | Model cards, dataset cards, system cards — documentation standards |
| AE-11.3b | `docs/genai/guardrails-safety/data-provenance.md` | Phase 18-27 | Data provenance, training data governance, C2PA |
| AE-11.3c | `docs/genai/guardrails-safety/fairness-criteria.md` | Phase 18-21 | Group, individual, counterfactual fairness — mathematical definitions |
| AE-11.3d | `docs/genai/guardrails-safety/differential-privacy-llms.md` | Phase 18-22 | DP-SGD for LLMs, privacy-utility tradeoffs |

---

## Phase AE-12 — From-Scratch Coding Expansions

> **AEFS Phase:** 19 (Capstone Projects — 85 lessons) + scattered build-it exercises
> **Tab:** Coding
> **Estimated pages:** 6–8 new
>
> **Current state:** Xynoris has 10 implement-from-scratch and 19 genai-from-scratch pages.
> AEFS capstones reveal additional from-scratch implementations that are interview-relevant.

### AE-12.1 — GenAI From-Scratch Additions

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-12.1a | `docs/coding/genai-from-scratch/flash-attention.md` | Phase 07-12 | IO-aware attention, tiling, memory-efficient computation |
| AE-12.1b | `docs/coding/genai-from-scratch/rag-pipeline.md` | Phase 19-69 (end-to-end RAG) | Complete RAG from scratch: chunk → embed → index → retrieve → generate |
| AE-12.1c | `docs/coding/genai-from-scratch/reward-model.md` | Phase 09-09 | Bradley-Terry reward model from scratch |
| AE-12.1d | `docs/coding/genai-from-scratch/mini-gpt.md` | Phase 10-04 | Train a mini GPT (124M params) from scratch — the canonical LLM exercise |

### AE-12.2 — ML From-Scratch Additions

| Task | File | AEFS Source | Notes |
|---|---|---|---|
| AE-12.2a | `docs/coding/implement-from-scratch/svm.md` | Phase 02-05 | SVM with SMO solver from scratch |
| AE-12.2b | `docs/coding/implement-from-scratch/naive-bayes.md` | Phase 02-14 | Gaussian/Multinomial Naive Bayes from scratch |
| AE-12.2c | `docs/coding/implement-from-scratch/word2vec.md` | Phase 05-03 | Skip-gram + negative sampling from scratch |
| AE-12.2d | `docs/coding/implement-from-scratch/cnn.md` | Phase 04-02, 04-03 | Convolution + pooling + LeNet from scratch |

---

## Phase AE-13 — Cross-Links, Nav Polish & QA

> **Depends on:** AE-1 through AE-12 complete
> **Goal:** Wire everything together and ensure site integrity.

### AE-13.1 — Cross-linking

**Task:** Add cross-links between all new pages and relevant existing content:

- New CV pages ↔ existing `ml-system-design/computer-vision/`
- New NLP tasks ↔ existing `nlp/language-models/`
- New RL algorithms ↔ existing `genai/reasoning/reasoning-rl.md` and `nlp/fine-tuning/rlhf-dpo.md`
- New speech pages ↔ `genai/multimodal/speech-audio.md`
- New agent patterns ↔ existing `genai/agentic-systems/`
- New safety pages ↔ existing `genai/guardrails-safety/` and `genai/security/`
- New from-scratch pages ↔ corresponding concept pages

### AE-13.2 — Study plan updates

**Task:** Update existing study plans to incorporate new pages:

- `docs/study-plans/4-week-plan.md` — add RL/CV basics
- `docs/study-plans/8-week-plan.md` — add agent patterns, safety depth
- `docs/study-plans/12-week-plan.md` — add full coverage
- `docs/study-plans/role-based-tracks.md` — add CV track, NLP track, safety/alignment track
- Company-specific plans — add relevant new pages per company focus

### AE-13.3 — Nav validation

**Task:** Verify `mkdocs.yml` structure:
- All new files are wired
- No orphan pages
- Section ordering is logical
- `mkdocs build --strict` passes with zero warnings

### AE-13.4 — Final QA pass

**Task:**
- Run `python scripts/lint_content.py` on all new files
- Run `python scripts/lint_content.py --style` on all new files
- Verify all quiz widgets render correctly
- Check all Mermaid diagrams compile
- Verify all MathJax expressions render

---

## What We're NOT Adding (And Why)

These AEFS topics are intentionally excluded from this plan:

| AEFS Topic | Reason for exclusion |
|---|---|
| Phase 00: Setup & Tooling (12 lessons) | Dev environment setup, Docker, terminal, Linux basics — not interview content; Xynoris's `coding/python-for-ml/` covers the relevant subset |
| JAX introduction (Phase 03-12) | Niche; PyTorch dominates interview expectations; can be a future addition |
| Music generation (Phase 06-09) | Extremely niche; not asked in interviews |
| Voice cloning (Phase 06-08) | Ethical concerns; not standard interview content |
| Anti-spoofing & audio watermarking (Phase 06-16) | Specialized security topic; very niche |
| Chatbots: rule-to-neural (Phase 05-17) | Outdated progression; modern chatbot coverage exists in GenAI section |
| Dialogue state tracking (Phase 05-29) | Niche NLP; rarely asked outside specific NLP roles |
| Generative model taxonomy/history (Phase 08-01) | Better as blog post; our index pages serve this purpose |
| Full capstone project tracks (Phase 19) | Different pedagogy; Xynoris's mock interviews + from-scratch serve this role |
| Agent workbench deep-build (Phase 14-31 to 14-42) | Too implementation-specific; better covered by AEFS directly |
| Complex numbers, Fourier transforms (Phase 01-19, 01-20) | Rarely asked outside audio/signal processing roles; add only if Phase AE-4 creates demand |
| FIPA-ACL heritage (Phase 16-02) | Historical; not asked in modern interviews |
| Negotiation/bargaining (Phase 16-16) | Game theory niche; not interview content |
| Agent economies (Phase 16-21) | Speculative; not tested in interviews |

---

## Priority Ordering for Partial Execution

If bandwidth is limited, execute phases in this order:

1. **AE-5** (RL completeness) — Q-learning, DQN, PPO are foundational and cross-referenced everywhere
2. **AE-8** (Agent patterns) — Hottest 2026 interview topic area
3. **AE-2** (CV deep dives) — Object detection/segmentation asked at every CV-relevant company
4. **AE-11** (Safety depth) — Critical for Anthropic, OpenAI, DeepMind roles
5. **AE-3** (NLP tasks) — Classical NLP remains interview staples
6. **AE-7** (MCP/tools depth) — Growing in importance for AI engineer roles
7. **AE-9** (Autonomous/multi-agent) — Frontier topic, increasing interview frequency
8. **AE-10** (Infrastructure depth) — Serving framework internals for infra roles
9. **AE-12** (From-scratch) — Differentiating coding exercises
10. **AE-6** (Generative gaps) — GAN variants less critical but still asked
11. **AE-4** (Speech & Audio) — Important for specific roles only
12. **AE-1** (Math gaps) — Nice-to-have; core math already strong

---

## Metrics

| Metric | Target |
|---|---|
| New pages created | 85–95 |
| Existing pages enhanced | ~15 |
| `mkdocs build --strict` warnings | 0 |
| `lint_content.py` violations | 0 |
| Style rubric compliance | 100% of new pages |
| Quiz coverage | 100% of new content pages |
| Cross-link coverage | Every new page links to 3–5 existing pages |
