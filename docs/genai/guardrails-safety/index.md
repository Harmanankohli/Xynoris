---
title: Guardrails & Safety
tags:
  - genai
  - guardrails
  - safety
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Guardrails & Safety

## TL;DR

LLM safety is non-negotiable for production deployment. This section covers the full safety stack: alignment techniques to steer model behavior, content filtering to block harmful outputs, hallucination detection to catch factual errors, bias and fairness auditing to prevent discrimination, red teaming to find vulnerabilities, watermarking and content provenance to identify AI-generated content, machine unlearning to remove training data, regulation compliance for legal requirements, and copyright and data governance for training data rights.

```mermaid
flowchart LR
    ROOT["Guardrails and Safety"]

    subgraph SG0["Alignment"]
        N0_0["Alignment Techniques"]
        N0_1["Red Teaming"]
    end

    subgraph SG1["Content Safety"]
        N1_0["Content Filtering"]
        N1_1["Hallucination Detection"]
        N1_2["Bias and Fairness"]
    end

    subgraph SG2["Data Governance"]
        N2_0["Copyright and Data Governance"]
        N2_1["Machine Unlearning"]
        N2_2["Watermarking and Detection"]
    end

    subgraph SG3["Compliance"]
        N3_0["Regulation Compliance"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Section Map

| Page | Focus |
|------|-------|
| [Alignment Techniques](alignment-techniques.md) | RLHF, DPO, constitutional AI, supervised fine-tuning |
| [Bias & Fairness](bias-fairness.md) | Measuring and mitigating demographic bias, fairness metrics |
| [Content Filtering](content-filtering.md) | Input/output filtering, blocklists, category classifiers |
| [Copyright & Data Governance](copyright-data-governance.md) | Training data rights, licensing, opt-out mechanisms |
| [Hallucination Detection](hallucination-detection.md) | Factuality metrics, retrieval grounding, self-check |
| [Machine Unlearning](machine-unlearning.md) | Removing data influence from trained models |
| [Red Teaming](red-teaming.md) | Adversarial testing, jailbreak discovery, automation |
| [Regulation & Compliance](regulation-compliance.md) | EU AI Act, executive orders, industry standards |
| [Watermarking & Content Detection](watermarking-and-content-detection.md) | Provenance, statistical watermarking, AI text detection |

## Recommended Reading Order

| Order | Page | Why |
|-------|------|-----|
| 1 | [Alignment Techniques](alignment-techniques.md) | Foundation — how models learn to follow instructions |
| 2 | [Content Filtering](content-filtering.md) | First line of defense in production |
| 3 | [Hallucination Detection](hallucination-detection.md) | Critical for user-facing applications |
| 4 | [Red Teaming](red-teaming.md) | Find weaknesses before attackers do |
| 5 | [Bias & Fairness](bias-fairness.md) | Ethical deployment requirement |
| 6 | [Watermarking & Content Detection](watermarking-and-content-detection.md) | Content provenance |
| 7 | [Copyright & Data Governance](copyright-data-governance.md) | Legal compliance |
| 8 | [Machine Unlearning](machine-unlearning.md) | Right-to-be-forgotten compliance |
| 9 | [Regulation & Compliance](regulation-compliance.md) | Regulatory landscape |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is LLM safety considered non-negotiable for production deployment?", "options": ["It is only required by large companies", "LLMs can generate harmful content, leak training data, be manipulated via prompt injection, and produce hallucinations - safety guardrails must be built into the architecture", "Safety only matters for customer-facing applications", "Safety is handled by the model provider"], "correct": 1, "explanation": "LLMs introduce unique failure modes: harmful content generation, training data leakage, prompt injection manipulation, and hallucination. Unlike traditional software where failures are predictable, LLM failures are open-ended. Safety guardrails must be defense-in-depth, covering input filtering, output validation, continuous monitoring, and human oversight."}]'></div>
