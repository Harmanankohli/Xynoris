# Big Tech Company Guides — GenAI Content Updates Plan

> **Purpose:** The 8 "Big Tech ML" company guides (`docs/company-guides/{google,microsoft,meta,amazon,apple,netflix,tiktok-bytedance,nvidia}.md`) were written as traditional ML interview guides. As of mid-2026, every one of these companies has major GenAI teams — Google (Gemini), Microsoft (Copilot/Azure OpenAI), Meta (LLaMA/Meta AI), Amazon (Bedrock/Nova), Apple (Apple Intelligence), Netflix (LLM-powered search/content), TikTok/ByteDance (LLM infrastructure + product features), NVIDIA (TensorRT-LLM/NIM). Candidates interviewing for GenAI-specific roles at these companies encounter transformer internals, fine-tuning, RAG, RLHF, agentic workflows, and inference optimization questions that these guides currently do not cover.
>
> **What this plan does NOT do:** These guides should not be rewritten from scratch. The existing ML content is accurate and valuable — many roles at these companies still follow the traditional ML interview loop. This plan **adds** GenAI-specific sections to each guide so candidates targeting GenAI teams know what additional preparation is needed.
>
> **Estimated scope:** ~40–80 new lines per guide (varies by company), plus index/cross-link updates.
> **Dependencies:** None — the existing guides, section structure, and quiz widget all exist. Each phase is independently shippable.
> **Research basis:** Web research conducted July 2026; per-company findings and sources are inlined below.

---

## Repo Conventions (read before editing any guide)

1. **Read the existing guide fully before editing.** Understand the current structure — do not duplicate content that already exists.

2. **Sections to add/modify per guide:**
   - Add a `### GenAI / LLM-Specific Roles` subsection inside the `## Round-by-Round Breakdown` section (after the existing rounds) explaining how the interview loop differs for GenAI teams at this company. If the difference is minor (same loop, different question topics), say so and point to the Key Technical Topics section.
   - Add a `## Key GenAI Technical Topics` section (after `## What They Value` or, if a `## Key Technical Topics` section exists, add GenAI subsections within it). This should contain 2–4 `###` subsections with company-specific GenAI depth — not restated generic LLM knowledge. Focus on what is distinctive about this company's GenAI interview.
   - Update the `## ML System Design Round` description (or equivalent) to include 1–2 GenAI-flavored design prompts alongside the existing ML ones.
   - Add 3–5 GenAI-specific items to the `## Preparation Checklist`.
   - Add 1–2 GenAI-specific entries to `## Resources`.
   - Add 2 GenAI-focused questions to the `## Knowledge Check` quiz widget (bringing totals from 5 to 7 questions per guide, or from 3–4 to 5–6).

3. **Quiz widget rules** (same as `genai-company-guides-plan.md`):
   - The `data-questions` attribute is single-quoted HTML wrapping JSON. **Never use ASCII apostrophes (`'`) or straight quotes inside the JSON text** — use `&#39;` or typographic apostrophes (`'`) instead. Avoid the problem entirely by phrasing without contractions/possessives where possible.
   - Each question: `question`/`options` (4)/`correct` (0-indexed)/`explanation` keys. Close the div as `'></div>`.

4. **Tone:** These are updates to existing guides, not rewrites. Match the existing voice and depth. State facts from 2025–2026 research without fake precision — write "candidates report...", "as of 2026", "reportedly" where sourced from Glassdoor/Blind.

5. **Validation (run after each phase):**
   ```bash
   uv run python scripts/lint_content.py
   uv run mkdocs build 2>&1 | grep -i "warning\|error"
   ```
   Also validate each quiz JSON parses: extract the `data-questions` attribute value and run it through `json.loads`.

6. **Do not touch `site/` or `.cache/`** — build outputs.

---

## Phase 0 — NVIDIA audit (skip or minimal)

NVIDIA's guide already has substantial GenAI content: KV cache, continuous batching, speculative decoding, quantization, tensor/pipeline parallelism, and LLM inference serving design prompts. **Audit it and add only what is missing:**

- [ ] Add a brief note about **TensorRT-LLM** specifically (the library, not just TensorRT) — it is now the canonical reference in NVIDIA inference interviews. Mention FP8 on H100, the Build Engine workflow, and plugin development as interview-relevant topics.
- [ ] Add 1–2 lines about **NVIDIA NIM** (inference microservices) if not already covered — it comes up in system design questions about deploying LLMs as managed services.
- [ ] Add 1 prep checklist item: "Review TensorRT-LLM APIs and the Build Engine workflow".
- [ ] No new quiz questions needed — the existing 4 are already GenAI-focused.

**This phase is small and can be done as part of Phase 1 or skipped entirely if the agent judges existing coverage sufficient.**

---

## Phase 1 — Tier 1: Google, Meta, Microsoft (highest GenAI interview volume)

These three companies have the most GenAI-specific hiring and the best-documented GenAI interview processes. Each gets a substantial update.

### 1.1 `docs/company-guides/google.md` — Google

**Current state:** Pure traditional ML. Mentions Transformer/BERT only as papers to read. No GenAI interview rounds, no LLM system design, no Gemini content.

**Research brief:** In 2025–2026, Google ML interviews have shifted significantly for Gemini and Cloud AI teams. The core loop structure (2 coding, 1 ML design, 1 ML fundamentals, 1 Googleyness) remains, but question content for GenAI teams now includes:

- **ML System Design round now includes GenAI prompts:** "Design a RAG-powered customer support agent for Google Cloud", "Design the ranking pipeline for Gemini's web-grounded answers", "Design a code completion system for Android Studio". Interviewers expect discussion of embedding storage, retrieval strategies, prompt construction, token cost budgets, and serving latency — not just traditional recsys/classifier design.
- **ML Fundamentals round now probes GenAI depth:** Transformer architecture internals (multi-head attention, positional encoding, layer norm placement), fine-tuning methods (LoRA, PEFT), RLHF/DPO alignment, context window optimization, tokenization (BPE vs SentencePiece). Classical ML fluency is still expected at expert level — you cannot skip it.
- **Gemini-specific topics:** Distributed training at scale (model/data/tensor parallelism for 175B+ models), multi-modal architecture (how Gemini handles text + image + video jointly), on-device ML (Gemini Nano on Android), and evaluation of generative models (human eval, automated rubrics, safety benchmarks).
- **Agentic workflows:** As of 2026, Google is investing heavily in Agentspace and agent-based products. Design questions increasingly involve tool use, multi-step reasoning, and agent orchestration.

**What to add:**
- `### GenAI / LLM-Specific Roles` subsection in Round-by-Round: same loop structure, different question topics for Gemini/Cloud AI teams. Note that ML design round now heavily weights "ship it and keep it alive at billion-query scale" skills.
- `## Key GenAI Technical Topics` section with subsections:
  - `### Transformer Architecture & Training at Scale` — multi-head attention, positional encoding, distributed training (data/tensor/pipeline parallelism), mixed-precision training, scaling laws
  - `### RAG & Retrieval Systems` — embedding models, vector search, chunking strategies, retrieval-augmented generation pipelines, grounding and citation
  - `### Alignment & Safety` — RLHF, DPO, constitutional AI concepts, safety benchmarks, content filtering, prompt injection protection
  - `### Agentic AI & Multi-Modal` — tool use, function calling, multi-step agent orchestration, Gemini's multi-modal architecture (text + image + video)
- Update ML System Design round description to include 2 GenAI design prompts.
- Add 4–5 GenAI prep checklist items: transformers, fine-tuning, RAG system design, Gemini architecture, agentic workflows.
- Add resources: Google Gemini technical reports, Agentspace docs, relevant arXiv papers.
- Add 2 GenAI quiz questions.

Sources: [aiofferly Google ML 2025/2026 guide](https://www.aiofferly.com/career-guide/google-ml-interview-questions), [datainterview Google MLE 2026](https://www.datainterview.com/blog/google-machine-learning-engineer-interview), [interviewquery Google AI Engineer 2026](https://www.interviewquery.com/prep-guides/google-ai-engineer), [linkjob Gemini ML interview 2026](https://www.linkjob.ai/interview-questions/gemini-machine-learning-interview/), [Exponent Google MLE guide](https://www.tryexponent.com/guides/google-machine-learning-engineer-interview).

---

### 1.2 `docs/company-guides/meta.md` — Meta

**Current state:** Mentions Transformers as one architecture among CNNs/RNNs. LLaMA appears only in the prep checklist ("Study Meta's published ML papers... LLaMA"). No GenAI-specific interview rounds or technical topics.

**Research brief:** Meta's GenAI surface is expanding fast with the Meta AI assistant and the LLaMA model family. Zuckerberg's 2026 roadmap puts AI at the top of the stack. For GenAI-specific teams:

- **ML System Design round evolves:** "Design a conversational AI agent for Meta's enterprise knowledge base" and "Design a content moderation pipeline using LLMs for Instagram" are now reported prompts. The round still tests end-to-end thinking, but candidates must now discuss RAG pipelines, LLM orchestration, token cost management, and agentic tool use alongside traditional recsys design.
- **ML Theory round adds LLM depth:** Transformer internals, attention mechanisms, fine-tuning (LoRA/QLoRA), RLHF vs DPO alignment, open-source vs closed-source model tradeoffs (this is distinctly Meta — they champion open-weight models). Candidates report being asked "When would you use open-source vs closed-source? What are the three dimensions?" (data privacy, cost at scale, customization).
- **LLaMA-specific interview topics:** Open-weight model deployment at scale, QLoRA fine-tuning on proprietary data, self-hosted inference cost optimization (5–8x cheaper than API pricing at high volumes), PyTorch-native agentic frameworks.
- **Infrastructure focus:** Meta's GPU clusters are among the world's largest. Distributed training with FSDP (Fully Sharded Data Parallelism), PyTorch 2.0 compile mode, and efficient serving at massive QPS are all interview-relevant.

**What to add:**
- `### GenAI / LLM-Specific Roles` subsection in Round-by-Round: same fast loop, different question topics for Meta AI / LLaMA teams.
- `## Key GenAI Technical Topics` section with subsections:
  - `### Open-Weight LLMs & LLaMA Ecosystem` — open vs closed-source tradeoffs (Meta's distinctive angle), LLaMA architecture, fine-tuning with QLoRA/LoRA, deployment of self-hosted models
  - `### RAG & Agentic Workflows` — RAG pipeline design, tool use and function calling, multi-agent orchestration, Meta's PyTorch-native agent frameworks
  - `### Alignment & Post-Training` — RLHF, DPO, ORPO (2026 trend: eliminates separate reference model), instruction tuning, safety for consumer-facing AI
  - `### Distributed Training & Serving` — FSDP, PyTorch compile mode, serving LLaMA at Meta AI scale, cost-per-token optimization
- Update ML System Design round description with 2 GenAI design prompts.
- Add 4–5 GenAI prep checklist items.
- Add resources: LLaMA technical reports, Meta AI blog, FSDP documentation.
- Add 2 GenAI quiz questions.

Sources: [datainterview Meta MLE 2026](https://www.datainterview.com/blog/meta-machine-learning-engineer-interview), [Exponent Meta MLE guide](https://www.tryexponent.com/guides/meta-machine-learning-engineer-interview), [prachub GenAI system design 2026](https://prachub.com/resources/genai-llm-system-design-interview-guide-2026), [myengineeringpath LLaMA guide](https://myengineeringpath.dev/tools/llama-guide/), [systemdesignhandbook GenAI 2026](https://www.systemdesignhandbook.com/guides/generative-ai-system-design-interview/).

---

### 1.3 `docs/company-guides/microsoft.md` — Microsoft

**Current state:** Mentions OpenAI partnership and LLMs in one FAQ answer ("Having experience with LLMs, prompt engineering, or RLHF is valuable for these roles") and one prep checklist item ("Practice 4+ ML system design problems including LLM-related systems"). No GenAI-specific rounds or technical depth.

**Research brief:** Microsoft's GenAI interview surface is the broadest of any big tech company, spanning Copilot (M365, GitHub, Windows), Azure OpenAI Service, Azure AI Foundry, and Bing Chat. In 2025–2026:

- **ML System Design round now includes GenAI:** "Design a RAG-based knowledge assistant for enterprise customers using Azure OpenAI", "Design the code completion pipeline for GitHub Copilot", "Design a multi-tenant LLM serving platform on Azure". Interviewers expect discussion of prompt engineering, retrieval strategies, embedding management, guardrails, and cost-aware model routing.
- **New focus areas:** Prompt engineering and RAG are core methods for adapting generative models to enterprise needs. RAG combines LLMs with domain-specific knowledge bases using vector search and embedding retrieval. Multi-Granular Hierarchical RAG (layered indexes for better semantic retrieval) is an advanced topic. Knowledge graphs to enhance reasoning and prevent hallucinations.
- **Azure-specific topics:** Bedrock equivalent — Azure AI Foundry (formerly Azure AI Studio), Azure OpenAI Service, Foundry Agent Service (managed agents with tool use, code interpreter, MCP servers). Understanding how to deploy and manage LLMs on Azure infrastructure is a differentiator.
- **Responsible AI remains core:** Microsoft's responsible AI emphasis now extends to LLM safety — content filtering, jailbreak mitigation, PII redaction, bias in generative outputs. This was already a differentiator and is even more so for GenAI roles.

**What to add:**
- `### GenAI / LLM-Specific Roles` subsection in Round-by-Round: same structure including AA round, but Copilot/Azure OpenAI teams focus on LLM system design and GenAI depth.
- `## Key GenAI Technical Topics` section with subsections:
  - `### RAG & Enterprise Knowledge Systems` — RAG pipeline architecture, embedding models, vector search (Azure AI Search), chunking strategies, multi-granular hierarchical retrieval, grounding and citation
  - `### LLM Deployment on Azure` — Azure OpenAI Service, AI Foundry, model routing (GPT-4 vs GPT-4o-mini cost tradeoffs), fine-tuning on Azure, managed agent orchestration (Foundry Agent Service)
  - `### Copilot Architecture` — code completion pipeline (GitHub Copilot), context gathering from repo/workspace, streaming LLM output, prompt construction, Copilot extensibility
  - `### Responsible GenAI` — content filtering for LLM outputs, jailbreak mitigation, PII redaction, bias detection in generative outputs, Azure Content Safety service
- Update ML System Design round description with 2 GenAI design prompts.
- Add 4–5 GenAI prep checklist items.
- Add resources: Azure OpenAI docs, GitHub Copilot architecture blog posts, Microsoft Responsible AI for GenAI.
- Add 2 GenAI quiz questions.

Sources: [linkjob Microsoft AI Engineer 2026](https://www.linkjob.ai/interview-questions/microsoft-ai-engineer-interview/), [dataford Microsoft AI Engineer 2026](https://dataford.io/interview-guides/microsoft/ai-engineer), [aiofferly Microsoft ML 2025/2026](https://www.aiofferly.com/career-guide/microsoft-ml-interview-questions), [cloudsoftsol Azure AI 2026](https://cloudsoftsol.com/interview-questions/azure-ai-advanced-interview-questions-2026/), [igotanoffer GenAI system design](https://igotanoffer.com/en/advice/generative-ai-system-design-interview).

---

## Phase 2 — Tier 2: Amazon, TikTok/ByteDance (significant GenAI content)

These companies have growing GenAI interview content but it is more tightly scoped to specific product areas.

### 2.1 `docs/company-guides/amazon.md` — Amazon

**Current state:** Pure traditional ML. No mentions of Bedrock, Nova, LLMs, RAG, or GenAI anywhere in the guide.

**Research brief:** Amazon's GenAI interview surface centers on AWS (Bedrock, AgentCore, SageMaker) and internal products (Alexa AI, Rufus shopping assistant, Amazon Q). In 2025–2026:

- **ML System Design round now includes GenAI:** "Design a Bedrock Knowledge Bases–based RAG assistant for Amazon Seller Support that answers policy questions from 5 million PDFs in S3 with p95 latency under 2 seconds. Specify chunking, embedding refresh strategy, OpenSearch vector index design, and how you prevent outdated answers after daily policy updates." Also: "Design an agentic RAG workflow using Bedrock AgentCore for Amazon customer service — must meet compliance requirements (PII redaction, audit logs) while limiting hallucinations."
- **Amazon's unique evaluation:** The 6-pager culture hits GenAI engineers hard — design docs that get read silently in a room full of senior engineers who then grill you line by line. This extends to GenAI system design.
- **AWS-specific GenAI stack:** Bedrock (foundation model API), AgentCore (managed agent service), SageMaker (training/fine-tuning), OpenSearch (vector search), Lambda/DynamoDB/S3 for serverless GenAI pipelines. Expert proficiency in deploying GenAI on AWS is a differentiator.
- **Leadership Principles still dominate:** GenAI roles are no exception — LP behavioral rounds carry equal weight. "Customer Obsession" now includes: how do you ensure the AI agent actually helps the customer vs. hallucinating? "Dive Deep" includes: explain the retrieval-augmented generation architecture in detail.

**What to add:**
- `### GenAI / LLM-Specific Roles` subsection in Round-by-Round: same LP-heavy loop, GenAI system design questions emphasize AWS constraints and customer impact.
- `## Key GenAI Technical Topics` section with subsections:
  - `### RAG on AWS` — Bedrock Knowledge Bases, OpenSearch vector indexes, chunking and embedding refresh strategies, latency optimization for enterprise RAG, handling stale data
  - `### Agentic AI & Bedrock AgentCore` — agent orchestration, tool schemas, guardrails, compliance (PII redaction, audit logs), multi-agent workflows, observability and rollback signals
  - `### LLM Evaluation & Safety` — hallucination detection, guardrails implementation, model evaluation frameworks (Amazon has invested heavily in eval — Bedrock Guardrails), A/B testing GenAI features
- Update ML System Design round description with 2 GenAI design prompts (the Seller Support RAG and customer service agent prompts from research).
- Add 3–4 GenAI prep checklist items.
- Add resources: AWS Bedrock docs, AgentCore docs, Amazon Science GenAI publications.
- Add 2 GenAI quiz questions.

Sources: [datainterview Amazon AI Engineer 2026](https://www.datainterview.com/blog/amazon-ai-engineer-interview), [aiofferly Amazon ML 2025/2026](https://www.aiofferly.com/career-guide/amazon-ml-interview-questions), [digiqt AWS AI Engineer 2026](https://digiqt.com/blog/interview-questions-for-aws-ai-engineers/), [datainterview Amazon MLE 2026](https://www.datainterview.com/blog/amazon-machine-learning-engineer-interview), [prachub GenAI system design 2026](https://prachub.com/resources/genai-llm-system-design-interview-guide-2026).

---

### 2.2 `docs/company-guides/tiktok-bytedance.md` — TikTok / ByteDance

**Current state:** Mentions "large language models" once in the intro. ByteDance Research is noted as focusing on "LLMs and computer vision" in the FAQ. Coding rounds mention "implementing a simplified attention computation" as an ML-flavored coding problem. No dedicated GenAI sections.

**Research brief:** ByteDance has significant LLM infrastructure and increasingly asks LLM-specific questions for certain teams (ByteDance Research, Doubao/chatbot teams, content understanding):

- **LLM-focused interview questions now reported:** FlashAttention (what problem it solves), KV cache and how it helps in LLM inference, BPE vs WordPiece vs character-level tokenization and their tradeoffs, encoder-only vs decoder-only vs encoder-decoder architectures (and why decoder-only dominates even for non-generation tasks).
- **GenAI system design:** "Design a GenAI system to handle traffic spikes without overwhelming the model provider", quantization and model distillation for inference optimization, cost vs quality tradeoffs.
- **ByteDance-specific context:** Doubao (ByteDance's ChatGPT competitor in China), content understanding pipelines using LLMs for video summarization/tagging, LLM-augmented recommendation (using LLM embeddings as features in the recsys pipeline).
- **Coding rounds may include LLM-specific problems:** Implementing attention mechanisms, building a simplified tokenizer, writing KV cache logic.

**What to add:**
- `### GenAI / LLM-Specific Roles` subsection in Round-by-Round: ByteDance Research and Doubao teams have LLM-focused rounds; TikTok product roles increasingly blend recsys with LLM features.
- Add subsections within the existing `## Key Technical Topics` section:
  - `### LLM Architecture & Inference` — transformer internals (attention, positional encoding, layer norm), FlashAttention, KV cache mechanics, tokenization methods (BPE vs WordPiece), decoder-only dominance
  - `### LLM-Augmented Recommendations` — using LLM embeddings as features in the recsys pipeline, content understanding with LLMs (video summarization, tagging), hybrid recsys + LLM architectures
  - `### GenAI System Design` — handling traffic spikes for LLM serving, quantization for inference cost reduction, model routing and distillation, cost vs quality tradeoffs
- Add 3–4 GenAI prep checklist items.
- Add 1–2 resources: ByteDance LLM papers, Doubao technical blog.
- Add 2 GenAI quiz questions.

Sources: [Exponent TikTok MLE guide 2026](https://www.tryexponent.com/guides/tiktok-machine-learning-engineer-interview), [igotanoffer TikTok MLE](https://igotanoffer.com/en/advice/tiktok-machine-learning-engineer-interview), [prachub TikTok MLE questions](https://prachub.com/companies/tiktok/positions/machine-learning-engineer), [ophyai TikTok interview guide 2026](https://ophyai.com/blog/company-guides/tiktok-interview-guide), [jobright ByteDance tech interview 2026](https://jobright.ai/blog/bytedance-technical-interview-questions-complete-2026-guide/).

---

## Phase 3 — Tier 3: Apple, Netflix (lighter GenAI additions)

These companies have less publicly documented GenAI interview content. The additions are smaller and more carefully hedged.

### 3.1 `docs/company-guides/apple.md` — Apple

**Current state:** Zero GenAI mentions. Focused on on-device ML, privacy, and hardware constraints — all of which are still the primary focus.

**Research brief:** Apple Intelligence launched in 2024–2025, bringing on-device LLMs and cloud-based GenAI features. The interview process remains team-specific, but GenAI-relevant changes include:

- **ML Fundamentals round now probes GenAI where relevant:** Transformer architecture, RAG vs fine-tuning tradeoffs, but always through Apple's on-device/privacy lens: "How would you deploy a language model on an iPhone with 6GB of RAM?" "Compare on-device vs cloud inference for a writing assistant — what are the privacy tradeoffs?"
- **ML System Design rounds increasingly include GenAI:** "Design the on-device text summarization feature for Apple Intelligence", "Design a privacy-preserving cloud LLM inference system (Apple's Private Cloud Compute architecture)". The constraints remain tighter than cloud-first companies — model size, latency, battery, and privacy are non-negotiable.
- **Apple-specific GenAI topics:** On-device LLM optimization (quantization, distillation, Neural Engine support for transformer ops), Private Cloud Compute (Apple's approach to cloud GenAI that processes data without Apple being able to access it), differential privacy for GenAI training data, Core ML support for transformer models.
- **Apple's secrecy culture amplifies uncertainty:** There is less public information about Apple's GenAI interview process than any other company on this list. The additions should be hedged appropriately.

**What to add:**
- `### GenAI / LLM-Specific Roles` subsection in Round-by-Round: same team-specific loop, but Apple Intelligence / Siri teams now ask GenAI questions through the privacy-first lens.
- `## Key GenAI Technical Topics` section with subsections:
  - `### On-Device LLMs` — deploying transformer models on Apple Silicon (Neural Engine constraints), quantization for mobile (INT4/INT8), distillation to fit device memory, Core ML transformer support
  - `### Privacy-Preserving GenAI` — Private Cloud Compute architecture, differential privacy for training data, on-device vs cloud inference privacy tradeoffs, federated fine-tuning concepts
  - `### Apple Intelligence Features` — writing tools, text summarization, image generation (Image Playground), Siri + LLM integration — understanding these products helps frame system design answers
- Add 3–4 GenAI prep checklist items.
- Add 1–2 resources: Apple Machine Learning Research blog (GenAI papers), Core ML transformer docs.
- Add 2 GenAI quiz questions.

Sources: [datainterview Apple MLE 2026](https://www.datainterview.com/blog/apple-machine-learning-engineer-interview), [Exponent Apple MLE guide](https://www.tryexponent.com/guides/apple-machine-learning-engineer-interview), [interviewnode Apple ML 2026](https://www.interviewnode.com/post/apple-ml-interview-top-25-questions-expert-answers-2026-version), [aiofferly Apple ML 2025/2026](https://www.aiofferly.com/career-guide/apple-ml-interview-questions), [ophyai Apple interview guide 2026](https://ophyai.com/blog/company-guides/apple-interview-guide).

---

### 3.2 `docs/company-guides/netflix.md` — Netflix

**Current state:** Zero GenAI mentions. Entirely focused on recommendations, personalization, A/B testing, and the take-home assignment.

**Research brief:** Netflix's GenAI adoption is the most nascent of the 8 companies. As of mid-2026:

- **GenAI is emerging but not yet a core interview focus.** Netflix interviewers have discussed combining LLM and knowledge graph approaches, and using knowledge graphs for entity resolution. LLM-powered content understanding and search are active areas, but GenAI is not yet a standard part of the ML interview loop.
- **Take-home assignments may incorporate GenAI:** As Netflix adopts LLMs for content tagging, search, and internal tooling, take-home assignments could involve building an LLM-powered feature — but this is speculative based on industry trends, not confirmed by candidate reports.
- **What is confirmed:** Netflix values practical ML applied to business problems. If GenAI appears in an interview, it will be framed as "how does this LLM feature improve member experience or retention?" — never as abstract LLM theory.

**What to add (lighter than other guides):**
- `### Emerging GenAI Focus` subsection in Round-by-Round: brief note that GenAI is an emerging area at Netflix, primarily in content understanding and search. Not yet a standard interview focus, but candidates should be aware.
- `## Key GenAI Technical Topics` section with subsections (shorter than other guides):
  - `### LLM-Powered Content Understanding` — using LLMs for content tagging, metadata enrichment, semantic search across Netflix's catalog, knowledge graph augmentation with LLM-extracted entities
  - `### GenAI for Personalization` — LLM-generated content descriptions, personalized marketing copy, conversational search/discovery interfaces
- Add 2–3 GenAI prep checklist items (lighter: "Review how LLMs can augment recommendation and search systems", "Understand knowledge graph + LLM integration patterns").
- Add 1 resource.
- Add 1 GenAI quiz question (not 2 — the coverage is thinner).

Sources: [Exponent Netflix MLE guide 2026](https://www.tryexponent.com/guides/netflix-machine-learning-engineer-interview-guide), [medium Netflix ML interview prep 2026](https://medium.com/@santosh.rout.cr7/netflix-ml-interview-prep-insights-and-recommendations-2026-version-a8a75d4a3917), [interviewquery Netflix MLE](https://www.interviewquery.com/interview-guides/netflix-machine-learning-engineer).

---

## Phase 4 — Cross-cutting updates

### 4.1 Update `docs/company-guides/index.md`

The index page already categorizes companies and has a "Connections to Other Sections" table. Updates:

- [ ] Add a note in the "How to Use These Guides" section: "Each big tech guide now includes a **Key GenAI Technical Topics** section. If you are interviewing for a GenAI-specific team, focus your preparation on both the traditional ML content and the GenAI sections."
- [ ] In each Big Tech company card (the blurb + "Interview style:" line), add a one-line GenAI callout where appropriate. For example, Google's card should mention Gemini; Microsoft's should mention Copilot/Azure OpenAI; Meta's should mention LLaMA. Keep it to one line — the detail is in the guide itself.
- [ ] Add a row to the "Connections to Other Sections" table: `GenAI fundamentals for big tech interviews` → `[GenAI Deep Dive](../genai/index.md)`.

### 4.2 Cross-links from GenAI section

- [ ] In `docs/genai/index.md`, add a callout: "Preparing for a GenAI interview at a big tech company? See [Company Interview Guides](../company-guides/index.md) — each big tech guide now includes GenAI-specific technical topics and preparation checklists."
- [ ] Where specific GenAI topic pages exist (RAG, inference optimization, fine-tuning), add brief cross-links to relevant company guides. For example, the RAG page could note "See the Google, Microsoft, and Amazon company guides for company-specific RAG system design questions."

### 4.3 Cross-links from existing company guides to GenAI deep-dive pages

Each company guide's new GenAI sections should cross-link to the relevant GenAI deep-dive pages (if they exist):

| Company | Cross-link targets |
|---|---|
| Google | `docs/genai/` (transformers, RAG, agents) |
| Meta | `docs/genai/` (fine-tuning, RLHF, open-source models) |
| Microsoft | `docs/genai/` (RAG, agents, enterprise deployment) |
| Amazon | `docs/genai/` (RAG, agents, evaluation) |
| Apple | `docs/genai/inference-optimization/` (on-device, quantization) |
| Netflix | `docs/genai/` (content understanding, search) |
| TikTok/ByteDance | `docs/genai/inference-optimization/` (attention, KV cache) |
| NVIDIA | Already well cross-linked |

**Only add cross-links to pages that actually exist at implementation time.** Do not create broken links.

---

## Acceptance Criteria (per guide)

- [ ] New GenAI sections are clearly separated from existing ML content — a reader targeting a traditional ML role can skip them, and a reader targeting a GenAI role can find them quickly
- [ ] GenAI content is company-specific, not restated generic LLM knowledge (e.g., Google's section discusses Gemini and billion-query-scale serving; Apple's discusses on-device LLM constraints and Private Cloud Compute)
- [ ] Quiz widget JSON is valid: no ASCII apostrophes inside the JSON, attribute closes as `'></div>`
- [ ] All internal cross-links resolve; external links are real URLs
- [ ] Existing ML content is untouched — no deletions, no reorganization of existing sections (except minor updates to ML System Design round descriptions to add GenAI prompts)
- [ ] `uv run python scripts/lint_content.py` passes; `uv run mkdocs build` emits no new warnings
- [ ] Guide length stays under 200 lines (current guides are 90–155 lines; adding ~40–80 lines keeps them under 200)

---

## Suggested Agent Task Split

| Task | Scope | Parallelizable |
|---|---|---|
| T0 | Phase 0: NVIDIA audit (minimal) | First, alone — or skip |
| T1a | Phase 1.1: Google GenAI update | Yes, after T0 |
| T1b | Phase 1.2: Meta GenAI update | Yes, after T0 |
| T1c | Phase 1.3: Microsoft GenAI update | Yes, after T0 |
| T2a | Phase 2.1: Amazon GenAI update | Yes, after T0 |
| T2b | Phase 2.2: TikTok/ByteDance GenAI update | Yes, after T0 |
| T3a | Phase 3.1: Apple GenAI update | Yes, after T0 |
| T3b | Phase 3.2: Netflix GenAI update | Yes, after T0 |
| T4 | Phase 4: Index updates + cross-links + final validation | Last, alone |

All T1/T2/T3 tasks are independent and can run in parallel. T4 depends on all others completing first.
