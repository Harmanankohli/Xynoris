---
title: "GenAI System Design — Case Studies Index"
tags:
  - genai
  - system-design
  - overview
  - index
last_reviewed: 2026-07
---

# GenAI System Design — Case Studies Index

## How GenAI System Design Differs from Traditional ML

Generative AI systems introduce design challenges that traditional ML pipelines don't face. Understanding these differences is critical for framing any GenAI system design interview.

```mermaid
flowchart LR
    ROOT["GenAI Case Studies"]

    subgraph SG0["RAG and Search"]
        N0_0["RAG Enterprise Search"]
        N0_1["Document Understanding"]
    end

    subgraph SG1["Gateways and Platforms"]
        N1_0["LLM Gateway"]
        N1_1["AI Agent Platform"]
        N1_2["Personal AI Assistant"]
    end

    subgraph SG2["Generation"]
        N2_0["Code Generation"]
        N2_1["Content Generation Pipeline"]
    end

    subgraph SG3["Voice and Audio"]
        N3_0["Voice AI Assistant"]
    end

    subgraph SG4["Research"]
        N4_0["Deep Research System"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Dimension | Traditional ML | Generative AI |
|-----------|---------------|---------------|
| **Output** | Fixed categories, scores, rankings | Open-ended text, code, images |
| **Determinism** | Same input → same output | Non-deterministic; same prompt can yield different outputs |
| **Cost per inference** | $0.0001–$0.01 (classification, ranking) | $0.01–$1.00+ (LLM tokens, image generation) |
| **Latency** | 10–100ms typical | 500ms–30s (depends on generation length) |
| **Evaluation** | Precision, recall, AUC, NDCG | Faithfulness, hallucination rate, human preference, task completion |
| **Failure mode** | Wrong prediction (quantifiable) | Hallucination, toxicity, prompt injection (harder to detect) |
| **Data pipeline** | Feature engineering, labeling | Prompt engineering, RAG indexing, fine-tuning data curation |
| **Iteration** | Retrain model on new data | Update prompts, RAG index, fine-tune, or swap base model |

## Framework Adaptation for GenAI

The [ML System Design Framework](../design-framework.md) still applies, but emphasis shifts:

```mermaid
flowchart LR
    A["Clarify"] --> B["Prompt / Generation Strategy"]
    B --> C["Data: RAG, Fine-tuning, Eval Sets"]
    C --> D["Model Selection & Serving"]
    D --> E["Guardrails & Safety"]
    E --> F["Evaluation: Auto + Human"]
    F --> G["Cost & Latency Optimization"]
    G -->|"Iterate"| B

    style A fill:#4A90D9,color:#fff
    style B fill:#E8A838,color:#fff
    style C fill:#50B86C,color:#fff
    style D fill:#D9534F,color:#fff
    style E fill:#9B59B6,color:#fff
    style F fill:#E8A838,color:#fff
    style G fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Key Shifts

1. **Prompt as the new feature engineering**: Prompt design, few-shot examples, and context assembly replace traditional feature pipelines. Poor prompts → poor outputs, just like poor features → poor models.

2. **RAG replaces feature stores**: Instead of precomputing features, you retrieve relevant context at inference time. The retrieval quality directly bounds the generation quality.

3. **Evaluation is harder**: There's no single "ground truth" for generated text. You need a combination of automated metrics (faithfulness, toxicity) and human evaluation (accuracy, helpfulness, tone).

4. **Cost matters more**: At $0.01–$1.00 per inference call, cost optimization (caching, model tiering, prompt compression) is a first-class design concern, not an afterthought.

5. **Safety is non-negotiable**: LLMs can generate harmful content, leak training data, or be manipulated via prompt injection. Guardrails must be built into the architecture, not bolted on.

## When to Use GenAI vs. Traditional ML

| Use GenAI When | Use Traditional ML When |
|----------------|------------------------|
| Output is natural language, code, or creative content | Output is a fixed category or numeric score |
| Task requires reasoning over unstructured context | Task is well-defined classification or regression |
| Few-shot or zero-shot is sufficient (limited labeled data) | Large labeled dataset is available |
| Non-determinism is acceptable | Deterministic, reproducible output is required |
| Cost per inference is justified by value | High-throughput, low-cost inference is needed |
| Examples: chatbots, content generation, code assist, document QA | Examples: fraud detection, ad ranking, recommendation |

## Case Studies in This Section

| Case Study | Key GenAI Challenge |
|------------|-------------------|
| [RAG Enterprise Search](rag-enterprise-search.md) | Hybrid retrieval, access control, citation grounding |
| [LLM Gateway](llm-gateway.md) | Multi-provider abstraction, cost tracking, guardrails at scale |
| [Code Generation](code-generation-system.md) | Context gathering, fill-in-the-middle, <200ms latency |
| [AI Agent Platform](ai-agent-platform.md) | Multi-step tool use, memory, multi-agent orchestration |
| [Personal AI Assistant](personal-ai-assistant.md) | Gateway control plane, channel adapters, trust tiers, sandboxing |
| [Content Generation Pipeline](content-generation-pipeline.md) | Brand voice, personalization at scale, quality assurance |
| [Voice AI Assistant](voice-ai-assistant.md) | Real-time streaming ASR→LLM→TTS, turn-taking, barge-in |
| [Document Understanding](document-understanding.md) | OCR+VLM hybrid extraction, schema validation, human-in-the-loop |
| [Deep Research System](deep-research-system.md) | Autonomous research agent with multi-step planning, tool use, citation management |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How do GenAI case studies differ from traditional ML system design case studies?", "options": ["They use different programming languages", "GenAI case studies focus on LLM-specific patterns like RAG, prompt engineering, agent orchestration, and managing non-deterministic outputs, while traditional ML focuses on training pipelines and feature engineering", "GenAI is always simpler", "GenAI does not need evaluation"], "correct": 1, "explanation": "GenAI case studies emphasize LLM-specific challenges: (1) retrieval-augmented generation (RAG) for grounding responses in knowledge bases, (2) prompt engineering and chain-of-thought reasoning, (3) agent orchestration with tool use and multi-step planning, (4) managing non-deterministic outputs (same input can produce different outputs), and (5) cost management (token-based pricing). Traditional ML case studies emphasize labeled data pipelines, feature engineering, model training, and deterministic evaluation. The design patterns are fundamentally different."}]'></div>
