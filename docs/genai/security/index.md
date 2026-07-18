---
title: LLM Security & Attack Surface
tags:
  - genai
  - security
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# LLM Security & Attack Surface

## TL;DR

LLM applications face a unique attack surface that traditional software security doesn't cover. The OWASP LLM Top 10 v2.0 (2025) organizes vulnerabilities into ten categories spanning input manipulation, data poisoning, supply chain risks, and agent misuse. 73% of production AI deployments have prompt injection vulnerabilities. This section provides comprehensive coverage of attack vectors, defense architectures, and red teaming methodology — the single most asked "new" topic for AI safety and trust & safety roles in 2026.

```mermaid
flowchart LR
    ROOT["LLM Security"]

    subgraph SG0["Prompt Injection"]
        N0_0["Direct Injection"]
        N0_1["Indirect Injection"]
        N0_2["Multimodal Injection"]
    end

    SG1["Data and Model Poisoning"]

    SG2["Supply Chain Security"]

    SG3["Output Handling and Agency"]

    SG4["RAG and Vector Attacks"]

    SG5["Red Teaming"]

    SG6["Security Architecture"]

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4
    ROOT --> SG5
    ROOT --> SG6

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Why LLM Security Matters

Traditional software has well-understood attack surfaces: SQL injection, XSS, buffer overflows. LLMs introduce fundamentally new vulnerability classes because they process natural language as both data and instructions — the **instruction-data conflation problem**.

A SQL query is clearly code; user input is clearly data. But in an LLM prompt, there's no syntactic boundary between "follow these instructions" and "the user said to ignore instructions." This makes LLM security an unsolved problem at the theoretical level.

### The OWASP LLM Top 10 (v2.0, 2025)

| ID | Vulnerability | Description |
|---|---|---|
| LLM01 | Prompt Injection | Direct and indirect manipulation of model behavior |
| LLM02 | Sensitive Information Disclosure | Training data memorization, PII leakage, system prompt extraction |
| LLM03 | Supply Chain | Tampered models, malicious tools, contaminated data |
| LLM04 | Data & Model Poisoning | Backdoor triggers, adversarial fine-tuning, RAG poisoning |
| LLM05 | Improper Output Handling | XSS, command injection, SQL injection via LLM output |
| LLM06 | Excessive Agency | Overly broad agent permissions, missing human-in-the-loop |
| LLM07 | System Prompt Leakage | Extraction of hidden instructions and business logic |
| LLM08 | Vector & Embedding Weaknesses | Knowledge base manipulation, retrieval exploitation |
| LLM09 | Misinformation | Hallucination, sycophancy, and unreliable outputs |
| LLM10 | Unbounded Consumption | Denial-of-wallet, recursive loops, resource exhaustion |

---

## Threat Model Overview

```mermaid
graph TD
    A[LLM Application] --> B[User Input]
    A --> C[RAG Pipeline]
    A --> D[Tool Calls]
    A --> E[Output Channels]

    B --> B1[Direct Injection]
    B --> B2[Multi-turn Jailbreak]
    B --> B3[Multimodal Injection]

    C --> C1[Poisoned Documents]
    C --> C2[Embedding Attacks]
    C --> C3[Permission Bypass]

    D --> D1[Malicious MCP Servers]
    D --> D2[Excessive Agency]
    D --> D3[Supply Chain]

    E --> E1[XSS via Output]
    E --> E2[Data Exfiltration]
    E --> E3[System Prompt Leak]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Who Attacks LLM Systems?

- **Malicious users**: Prompt injection, jailbreaking, data exfiltration
- **Competitors**: Model extraction, reverse engineering
- **Supply chain actors**: Tampered models, malicious plugins
- **Other agents**: In multi-agent systems, compromised agents attacking peers

### What Attackers Want

- **Data exfiltration**: Training data, PII, system prompts, API keys
- **Unauthorized actions**: Deleting data, sending emails, making purchases
- **Model theft**: Extracting model capabilities or training data
- **Misinformation**: Generating harmful or misleading content at scale

---

## Section Map

| Page | Focus | Key Interview Questions |
|---|---|---|
| [Prompt Injection Deep Dive](prompt-injection-deep-dive.md) | Direct, indirect, multimodal injection | "How would you defend against prompt injection?" |
| [Data & Model Poisoning](data-model-poisoning.md) | Training and RAG poisoning | "An attacker can add documents to your RAG — defend" |
| [Supply Chain Security](supply-chain-security.md) | Model weights, tools, data | "Security review for an open-weight model?" |
| [Output Handling & Excessive Agency](output-handling-excessive-agency.md) | Agent safety, output sanitization | "Design safety layer for an email-sending agent" |
| [RAG & Vector Store Attacks](rag-vector-attacks.md) | Embedding weaknesses, retrieval exploitation | "Access controls for multi-tenant RAG?" |
| [LLM Red Teaming](llm-red-teaming.md) | Manual and automated adversarial testing | "Design a red-teaming pipeline" |
| [Security Architecture](security-architecture.md) | Defense-in-depth design | "Security architecture for enterprise AI assistant" |

---

## Relationship to Other Sections

- **[Guardrails & Safety](../guardrails-safety/hallucination-detection.md)**: Ethics, fairness, bias, and content filtering. This section focuses on **adversarial** security — intentional attacks rather than inherent model limitations.
- **[Agentic Systems](../agentic-systems/agent-architectures.md)**: Agent architectures and tool use. This section covers the **security** implications of those patterns.
- **[Responsible AI](../guardrails-safety/bias-fairness.md)**: Broader ethical considerations. This section is specifically about defending against malicious actors.

---

## Who Asks This

- **Anthropic**: Core competency — safety and alignment are central to their mission
- **Google DeepMind**: Trust & safety for Gemini and downstream products
- **Any company with trust & safety teams**: Meta, Microsoft, Amazon, startups
- **Security-focused startups**: Building LLM security tools and guardrails
- **Enterprise AI teams**: Any deployment with sensitive data or tool access

---

## Connections

- **[Red Teaming for LLMs](../guardrails-safety/red-teaming.md)**: Existing overview — this section goes deeper on methodology and attack vectors
- **[Prompt Security](../prompt-engineering/prompt-security.md)**: Prompt engineering perspective on security
- **[Agent Architectures](../agentic-systems/agent-architectures.md)**: Security implications of different agent patterns
- **[Content Filtering](../guardrails-safety/content-filtering.md)**: Output-side defense mechanisms

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is prompt injection fundamentally harder to solve than SQL injection?", "options": ["LLMs are slower than SQL databases", "There is no syntactic boundary between instructions and data in natural language, making the instruction-data conflation problem unsolvable with current techniques", "SQL databases have better security tools", "Prompt injection only affects open-source models"], "correct": 1, "explanation": "In SQL, parameterized queries create a clear syntactic boundary between code and data. In LLM prompts, instructions and data are both natural language — there is no way to syntactically distinguish &quot;follow these instructions&quot; from &quot;the user said to ignore instructions.&quot; This instruction-data conflation problem makes complete defense theoretically unsolved."}, {"question": "Which OWASP LLM category covers an agent that can delete files without user confirmation?", "options": ["LLM01: Prompt Injection", "LLM05: Improper Output Handling", "LLM06: Excessive Agency", "LLM10: Unbounded Consumption"], "correct": 2, "explanation": "LLM06 (Excessive Agency) specifically covers agents with overly broad permissions, missing human-in-the-loop for destructive actions, and irreversible operations without confirmation gates. An agent that can delete files without confirmation violates the principle of least privilege."}, {"question": "What percentage of production AI deployments have prompt injection vulnerabilities according to recent studies?", "options": ["About 25%", "About 50%", "About 73%", "About 95%"], "correct": 2, "explanation": "Studies cited in the OWASP LLM Top 10 documentation indicate that approximately 73% of production AI deployments have prompt injection vulnerabilities, making it the most prevalent LLM security issue."}]'</div>
