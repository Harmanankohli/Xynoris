---
title: Company Interview Guides
tags:
  - company-guides
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Company Interview Guides

## TL;DR

Company-specific preparation guides for ML/AI/GenAI roles. Each guide covers the interview process, round-by-round breakdown, key technical topics, what the company values, and a preparation checklist. Tailored for 2025–2026 hiring.

## Why This Section Matters

The same technical skills get evaluated differently at each company. Google emphasizes algorithmic depth and system design rigor. Meta values speed and product impact. Amazon maps everything to Leadership Principles. Cursor lets you use AI tools in the onsite. Knowing the company's interview culture is the difference between a strong hire and a borderline pass.

!!! tip "Don't Skip This"
    Spending 1–2 hours reading the guide for your target company before the interview loop is one of the highest-ROI preparation activities. You'll know what to emphasize, what to skip, and what questions to expect.

## How to Use These Guides

Each guide follows the same structure:

| Section | What You'll Learn |
|---|---|
| **Interview Process** | Number of rounds, types, timeline |
| **Round-by-Round Breakdown** | What to expect in each round with specific tips |
| **Key Technical Topics** | Company-specific deep dives that differentiate good prep from generic prep |
| **Key GenAI Technical Topics** | GenAI/LLM-specific topics for candidates targeting GenAI teams at this company |
| **What They Value** | Company-specific values and how they map to your answers |
| **Frequently Asked Questions** | Real questions reported by candidates |
| **Preparation Checklist** | Actionable checklist specific to this company |

!!! tip "GenAI-Specific Preparation"
    Each big tech guide now includes a **Key GenAI Technical Topics** section covering company-specific GenAI interview content — transformer internals, RAG, agentic workflows, alignment, and inference optimization tailored to each company's products and infrastructure. If you are interviewing for a GenAI-specific team, focus your preparation on both the traditional ML content and the GenAI sections.

!!! note "AI-Native Interviews"
    Some companies (Cursor, Sierra) now allow or encourage AI tooling during interviews. These guides cover how to prepare for that format — practicing with coding agents is a different skill from LeetCode.

```mermaid
flowchart LR
    ROOT["Company Guides"]

    subgraph SG0["Big Tech ML"]
        N0_0["Google"]
        N0_1["Meta"]
        N0_2["Amazon"]
        N0_3["Apple"]
        N0_4["Microsoft"]
    end

    subgraph SG1["Frontier Labs"]
        N1_0["OpenAI"]
        N1_1["Anthropic"]
        N1_2["DeepMind"]
    end

    subgraph SG2["GenAI Products"]
        N2_0["Perplexity"]
        N2_1["Cursor"]
        N2_2["Scale AI"]
    end

    subgraph SG3["Infrastructure"]
        N3_0["Databricks"]
        N3_1["Hugging Face"]
        N3_2["Cohere"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Company Guides

### Big Tech ML

#### [:material-search-web: Google](google.md)

The gold standard for ML interviews. Rigorous technical bar, emphasis on algorithmic thinking and system design depth. Expect multiple coding rounds plus a dedicated ML system design round. Research-heavy culture — they value principled reasoning over quick answers. **GenAI focus:** Gemini, Cloud AI, Agentspace — RAG, agentic workflows, and billion-query-scale LLM serving are now standard interview topics for GenAI teams.

**Interview style:** Deep dives, follow-up questions, "what if we scale this 100x?"

---

#### [:material-facebook: Meta](meta.md)

Speed and impact-oriented. Meta interviews are fast-paced — they want to see you move quickly through problems while maintaining quality. Strong emphasis on product sense and how ML drives business metrics. Llama/open-source ecosystem knowledge is a plus. **GenAI focus:** LLaMA/Meta AI — open-weight model tradeoffs, QLoRA fine-tuning, FSDP distributed training, and RAG/agentic system design.

**Interview style:** Fast-paced, product-oriented, "how does this drive engagement?"

---

#### [:material-cart: Amazon](amazon.md)

Every answer maps to Leadership Principles. The bar raiser round is unique — a trained interviewer who evaluates whether you raise the bar for the team. ML interviews include system design with strong emphasis on operational excellence and customer obsession. **GenAI focus:** Bedrock, AgentCore, SageMaker — RAG on AWS, agentic workflows with compliance, and LLM evaluation (hallucination detection, Bedrock Guardrails).

**Interview style:** LP-driven, STAR format, "tell me about a time when..."

---

#### [:material-apple: Apple](apple.md)

Privacy-first ML culture. Emphasis on on-device inference, model efficiency, and working within hardware constraints. Less open-source, more proprietary — they value craftsmanship and attention to detail. Expect questions about model compression and edge deployment. **GenAI focus:** Apple Intelligence — on-device LLMs (quantization, Neural Engine), Private Cloud Compute, privacy-preserving GenAI.

**Interview style:** Detail-oriented, hardware-aware, "how would this work on an iPhone?"

---

#### [:material-microsoft: Microsoft](microsoft.md)

Enterprise AI focus — Azure, Copilot, enterprise deployment. Broad ML knowledge valued over deep specialization. Strong emphasis on responsible AI and accessibility. Expect questions about deploying ML at enterprise scale. **GenAI focus:** Copilot, Azure OpenAI Service, AI Foundry — enterprise RAG, Copilot architecture, responsible GenAI (content filtering, jailbreak mitigation).

**Interview style:** Collaborative, enterprise-focused, responsible AI emphasis

---

#### [:material-television: Netflix](netflix.md)

Recommendation systems and personalization at scale. A/B testing culture — everything is an experiment. Strong emphasis on data-driven decision making and understanding business impact. Less structured interview process than FAANG. **GenAI focus:** Emerging — LLM-powered content understanding, knowledge graph + LLM integration, and personalized discovery interfaces.

**Interview style:** Conversational, data-driven, "how would you measure success?"

---

#### [:material-video: TikTok / ByteDance](tiktok-bytedance.md)

Short-video recommendation at extreme scale. Strong emphasis on recommendation systems, ranking models, and content understanding. ByteDance's infrastructure is among the largest in the world. Interviews test ML depth alongside systems thinking. **GenAI focus:** LLM-augmented recommendations, FlashAttention/KV cache internals, Doubao chatbot teams, and GenAI system design for traffic spikes.

**Interview style:** Systems-oriented, recommendation-focused, "how would you rank billions of videos?"

---

#### [:material-chip: NVIDIA](nvidia.md)

The GPU company — deep hardware-software co-design culture. ML interviews cover CUDA programming, GPU architecture, and accelerated computing. Strong emphasis on performance optimization and understanding the full stack from silicon to frameworks. **GenAI focus:** TensorRT-LLM, NIM inference microservices, LLM serving at scale — KV cache, continuous batching, speculative decoding, FP8 quantization.

**Interview style:** Performance-oriented, hardware-aware, "how would you optimize this kernel?"

---

### Frontier Labs

#### [:material-flask: OpenAI](openai.md)

Cutting-edge GenAI research and products. Deep understanding of LLM internals, scaling laws, and RLHF expected. Research scientist roles require publication-track record. Engineering roles focus on building reliable systems at massive scale. Safety and alignment are core values.

**Interview style:** Research-informed, safety-conscious, "walk me through the RLHF pipeline"

---

#### [:material-shield-check: Anthropic](anthropic.md)

Safety-first AI company. Constitutional AI, interpretability, and alignment are core to the culture. Deep understanding of RLHF/RLAIF, red teaming, and responsible scaling expected. Technical interviews test both engineering skill and alignment thinking.

**Interview style:** Safety-oriented, research-informed, "how would you ensure this system is safe?"

---

#### [:material-atom: Google DeepMind](deepmind.md)

Research-heavy — the most academically rigorous interview process. Strong publication record expected for research roles. Covers the full breadth of AI: RL, optimization, neuroscience-inspired AI, AlphaFold-style scientific applications. TPU infrastructure knowledge is a plus.

**Interview style:** Academic rigor, paper discussions, "prove this property" or "derive this result"

---

#### [:material-star-four-points: xAI](xai.md)

Elon Musk's AI company building Grok. Research- and infra-heavy culture with one of the world's largest GPU clusters (Colossus). Fast-moving, high-ownership environment. Strong emphasis on reasoning, RL, and distributed training at scale.

**Interview style:** Research-informed, infra-heavy, "how would you train this at 10,000 GPU scale?"

---

#### [:material-airplane: Mistral AI](mistral.md)

Europe's frontier lab based in Paris. Open-weight strategy and MoE pioneers (Mixtral). Interviews include a distinctive LLM knowledge quiz at academic depth. Coding is practical Python (backend workflows, APIs, data pipelines) more than abstract LeetCode. EU AI Act awareness is a real plus.

**Interview style:** Practical coding, LLM knowledge quiz, "explain the MoE routing mechanism"

---

#### [:material-incognito: Frontier Stealth Labs (SSI & Thinking Machines)](frontier-stealth-labs.md)

Ilya Sutskever's SSI and Mira Murati's Thinking Machines Lab — small, secretive labs that hire mostly through networks. This guide explains how hiring at stealth frontier labs works, what they screen for, and how to get in.

**Interview style:** Research deep dives, referral-driven, "show me your best work"

---

### GenAI Product Companies

#### [:material-magnify: Perplexity](perplexity.md)

AI-powered answer engine. Interviews center on search/retrieval and low-latency systems. Coding rounds in Python with emphasis on runtime tradeoffs; design rounds cover ranking, retrieval flows, and LLM pipelines. Candidates report a fair, discussion-oriented format.

**Interview style:** Systems-leaning, retrieval-focused, "design a RAG pipeline at web scale"

---

#### [:material-code-brackets: Cursor](cursor.md)

The most distinctive process in the industry — flagship example of AI-native interviewing. Includes an 8-hour paid onsite project in Cursor's real codebase where AI tools are explicitly allowed, but you must defend every line. Candidates who don't use the product daily reportedly sink fast.

**Interview style:** AI-native, product-obsessed, "show me how you work with AI tooling"

---

#### [:material-creation: Character.AI](character-ai.md)

Consumer AI companionship platform. Post-2024 Google licensing deal shifted focus from pre-training to product and efficient serving. Interviews cover inference optimization at consumer scale, safety for consumer AI, and personalization systems.

**Interview style:** ML coding + system design, "how would you serve 100M conversations cheaply?"

---

#### [:material-microphone: ElevenLabs](elevenlabs.md)

Voice AI leader — TTS, voice cloning, dubbing, conversational agents. Process includes an async take-home on CoderPad and a rare product decomposition round. Hiring philosophy: "founders who happen to be looking for a job." Remote-first, high-intensity.

**Interview style:** Practical coding + product decomposition, "how would you design a voice cloning pipeline?"

---

#### [:material-robot: Sierra](sierra.md)

Bret Taylor's agents-for-customer-service company. Publicly removed coding/algorithm interviews and replaced them with AI-native formats: a planning working session and a 2-hour build phase using AI tools of your choice. This guide also serves as a primer on how to interview when AI tools are allowed.

**Interview style:** AI-native, judgment-focused, "design and hone the machine, not build it"

---

### AI Infrastructure & Platforms

#### [:material-database: Databricks](databricks.md)

Data and AI platform built on Apache Spark. ML hiring spans platform engineering (MLflow, feature stores), GenAI product development, and applied ML. Interviews test both ML depth and data engineering fundamentals.

**Interview style:** Data + ML hybrid, "how does this interact with the lakehouse?"

---

#### [:material-tag: Scale AI](scale-ai.md)

Data engine for frontier labs and enterprise GenAI. Process includes a take-home ML challenge and distinctive rounds like debugging an LLM fine-tuning script. Strong emphasis on data quality pipelines, RLHF data operations, and evaluation design.

**Interview style:** ML deep dive + take-home, "debug this fine-tuning script"

---

#### [:material-face-agent: Hugging Face](hugging-face.md)

Open-source ML platform (Transformers, Hub, Spaces). Lighter, less standardized process where your open-source footprint functions as part of the interview. Remote-first, async-friendly culture. Python fluency with clean idiomatic code is the bar.

**Interview style:** Open-source-first, take-home or job talk, "show me your Hub contributions"

---

#### [:material-server: Cohere](cohere.md)

Enterprise-focused LLM lab (Toronto). Command, Embed, and Rerank models with strong RAG and multilingual capabilities. Coding emphasis is tensor manipulation and vectorization (PyTorch), not generic LeetCode. Pragmatic enterprise focus over AGI speculation.

**Interview style:** Tensor-level coding, enterprise ML, "implement a cross-encoder reranker"

---

#### [:material-cloud: AI Inference Providers](inference-providers.md)

Archetype guide for Together AI, Fireworks AI, Groq, and Baseten. Covers the inference-infrastructure category: continuous batching, speculative decoding, CUDA kernels, and cost-per-token economics. Hardware-adjacent interviews at Groq, production/agentic focus at Fireworks.

**Interview style:** ML-systems coding, "implement an attention primitive" or "optimize this CUDA kernel"

---

### Media GenAI

#### [:material-palette: Media GenAI (Runway, Midjourney, Pika, Luma)](media-genai.md)

Archetype guide for creative/media GenAI companies. Covers diffusion models, video generation architectures, and GPU-heavy serving for image and video workloads. Research roles need diffusion/video-model depth.

**Interview style:** Research-oriented, "explain latent diffusion at interview depth"

---

### Archetype

#### [:material-rocket-launch: AI Startups](ai-startups.md)

Generic archetype guide for interviewing at AI startups. Covers the founder screen, technical screen variants, product sense round, and equity/stage trade-offs. Use this as a starting point, then read the company-specific guides for deeper preparation.

**Interview style:** Full-stack, product-oriented, "build something fast and talk about trade-offs"

---

## Preparation Timeline

| Timeframe | Action |
|---|---|
| **2+ weeks before** | Read the company guide, identify gaps, start targeted prep |
| **1 week before** | Practice mock interviews for the company's style (30-min or 45-min format) |
| **2–3 days before** | Review the company's recent ML blog posts and papers |
| **Night before** | Review the preparation checklist, get rest |

!!! tip "AI-Native Interview Prep"
    For Cursor and Sierra, add **practicing with coding agents** (Claude Code, Codex, Cursor itself) to your prep. The skill is decomposing problems, verifying AI output, and showing judgment — not just writing code faster.

## Connections to Other Sections

<div class="topic-nav" data-graph='{"current":{"id":"company-guides","label":"Company Guides","url":"./"},"related":[{"id":"system-design","label":"System Design practice","url":"../ml-system-design/mock-interviews/index.md","desc":"ML System Design: Mock Interviews"},{"id":"behavioral","label":"Behavioral prep","url":"../behavioral/index.md","desc":"Behavioral Interview Prep"},{"id":"genai","label":"GenAI-specific topics","url":"../genai/index.md","desc":"GenAI Deep Dive"},{"id":"company-arch","label":"Company ML architectures","url":"../ml-system-design/company-architectures/index.md","desc":"Company Architectures"},{"id":"coding-practice","label":"Coding practice","url":"../coding/index.md","desc":"Coding for ML Interviews"},{"id":"take-home","label":"Take-home assignments","url":"../career/take-home-assignments.md","desc":"Take-Home Assignments"},{"id":"inference-opt","label":"Inference optimization","url":"../genai/inference-optimization/index.md","desc":"Inference Optimization"}]}'></div>
