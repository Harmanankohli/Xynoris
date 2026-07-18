---
title: "Open-Source vs. Closed-Source Models"
tags:
  - genai
  - comparisons
  - model-selection
  - "difficulty: intermediate"
  - "company: meta"
  - "company: google"
last_reviewed: 2026-07
---

# Open-Source vs. Closed-Source Models

## TL;DR

The model spectrum ranges from fully closed (GPT-4, Claude) to weights-available (Llama, Mistral) to fully open (training data + code + weights). **Closed APIs** offer best-in-class performance with zero ops. **Open-weights self-hosted** offers data privacy, customization, and cost control at scale. The crossover point where self-hosting becomes cheaper than API calls depends on query volume, model size, and infrastructure efficiency.

???+ eli5 "🧸 Explain Like I'm 5"
    A closed model is like renting a car — someone else maintains it, you just drive. An open-weights model is like buying a car — you own it, modify it, but also maintain it. Closed APIs are best when you need top performance with no infrastructure headaches. Open models are best when you have sensitive data that can't leave your servers, or when you're calling the model so often that self-hosting becomes cheaper than paying per call.

## Decision Flowchart

```mermaid
graph TD
    A[Need an LLM?] --> B{Does data leave your network?}
    B -->|No, data must stay private| C[Self-hosted open-weights]
    B -->|Yes, API is fine| D{Do you need to fine-tune?}
    D -->|Yes, deep customization| C
    D -->|No| E{Query volume?}
    E -->|Low <100K/month| F[Closed API]
    E -->|High >1M/month| G{Have GPU infrastructure?}
    G -->|Yes| C
    G -->|No| H[Cost analysis needed]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Closed API"

<div class="comparison-table" data-rows='[
  {"Dimension":"Performance","Closed API":"Best (GPT-4, Claude)","Open-Weights Self-Hosted":"Good (Llama 3 70B) but gap closing"},
  {"Dimension":"Cost model","Closed API":"Per-token pricing","Open-Weights Self-Hosted":"Fixed GPU cost + ops"},
  {"Dimension":"Cost at scale","Closed API":"Expensive at high volume","Open-Weights Self-Hosted":"Cheaper at high volume"},
  {"Dimension":"Latency control","Closed API":"Limited (provider SLAs)","Open-Weights Self-Hosted":"Full control"},
  {"Dimension":"Data privacy","Closed API":"Data leaves your network","Open-Weights Self-Hosted":"Data stays on your infra"},
  {"Dimension":"Customization","Closed API":"Prompt engineering, fine-tuning (limited)","Open-Weights Self-Hosted":"Full fine-tuning, architecture changes"},
  {"Dimension":"Reliability","Closed API":"Provider uptime (99.9%+)","Open-Weights Self-Hosted":"Your ops team\u2019s reliability"},
  {"Dimension":"Compliance","Closed API":"Depends on provider","Open-Weights Self-Hosted":"Full control"},
  {"Dimension":"Vendor lock-in","Closed API":"High","Open-Weights Self-Hosted":"Low (switch providers easily)"},
  {"Dimension":"Time to deploy","Closed API":"Minutes","Open-Weights Self-Hosted":"Days\u2013weeks"}
]'></div>

    **Use when:** Low volume (<100K queries/month), top performance needed, no data privacy constraints, no GPU infrastructure

=== "Open-Weights Self-Hosted"

    **Performance:** Good — Llama 3 70B, Mistral, Qwen (gap closing)
    **Cost model:** Fixed GPU cost + operations
    **Cost at scale:** Cheaper at high volume
    **Latency control:** Full control
    **Data privacy:** Data stays on your infrastructure
    **Customization:** Full fine-tuning, architecture changes
    **Reliability:** Your ops team's responsibility
    **Vendor lock-in:** Low
    **Time to deploy:** Days to weeks

    **Use when:** High volume (>100K queries/month), data privacy critical, deep customization needed, GPU infrastructure available

=== "When to Choose"

    **Cost crossover** — at what volume does self-hosting win?

    Example: Llama 3 70B vs. GPT-4 API
    - GPT-4: ~$0.03/1K input, ~$0.06/1K output
    - Self-hosted: ~$2/hour (A100) + ops

    For 1M queries/day (avg 500 tokens each): API = $30K/month, self-hosted = ~$2K/month. **Crossover ~100K queries/month.**

    **Hybrid routing** — route by query complexity:

    ```python
    def route_query(query):
        if estimate_complexity(query) == "high":
            return call_gpt4(query)
        else:
            return call_llama70b(query)
    ```

    | Scenario | Recommended |
    |----------|------------|
    | Low volume, top quality needed | Closed API |
    | High volume, data privacy | Self-hosted |
    | Variable complexity | Hybrid routing |
    | Compliance-sensitive | Self-hosted |
    | Quick prototype | Closed API |

```mermaid
quadrantChart
    title Open vs Closed Models: Capability vs Control
    x-axis "Low Control" --> "High Control"
    y-axis "Lower Capability" --> "Higher Capability"
    quadrant-1 "Closed API (High capability, Low control)"
    quadrant-2 "Closed + Self-hosted (Best of both)"
    quadrant-3 "Self-hosted Open (Lower capability, High control)"
    quadrant-4 "Neither (Low capability, Low control)"
    "Closed API (GPT-4)": [0.2, 0.9]
    "Self-hosted (Llama)": [0.85, 0.6]
    "Hybrid routing": [0.5, 0.75]
```

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Assuming open-source is always cheaper. At low volume, APIs are cheaper — you only pay per token, not for idle GPUs.
    - **Mistake:** Ignoring operational burden. Self-hosting requires GPU management, scaling, monitoring, and reliability engineering.
    - **Mistake:** Not considering hybrid approaches. Route simple queries to cheap models, complex queries to expensive ones.
    - **Mistake:** Choosing based on benchmarks alone. Production factors (latency, cost, privacy) matter more than benchmark scores.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Clear decision framework, not dogma
    - Cost awareness: know the crossover point
    - Privacy/compliance considerations
    - Hybrid routing as a practical solution
    - Trade-offs, not "open is always better"

**Common question phrasings:**

- "Your startup needs to build an AI feature. You have limited GPU budget. How do you choose between calling Claude/GPT vs. hosting Llama?"
- "When would you choose a closed-source model over an open-source one?"
- "How would you design a system that routes between multiple models?"

## Connections

- **Related:** [Serving Frameworks](../inference-optimization/serving-frameworks.md) — how to serve open models
- **Related:** [Model Routing](../production-patterns/model-routing.md) — routing between models
- **Related:** [Cost Optimization](../inference-optimization/cost-optimization.md) — reducing serving costs
- **Next:** [Agents vs. Pipelines](agents-vs-pipelines.md) — another key decision

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "At approximately what query volume does self-hosting become cheaper than API calls?",
    "options": [
      "1K queries/month",
      "100K queries/month",
      "10M queries/month",
      "Always cheaper to use APIs"
    ],
    "correct": 1,
    "explanation": "The crossover point is typically around100K queries/month for a70B model vs. GPT-4 API, though this depends on token volume and GPU pricing."
  },
  {
    "question": "What is the main advantage of closed-source APIs over self-hosted models?",
    "options": [
      "Better data privacy",
      "Zero ops burden, best-in-class performance, instant deployment",
      "Lower cost at scale",
      "More customization options"
    ],
    "correct": 1,
    "explanation": "Closed APIs require zero infrastructure management, offer the best model performance, and can be deployed in minutes — ideal for getting started quickly."
  },
  {
    "question": "When is a hybrid architecture (routing between models) useful?",
    "options": [
      "Never — pick one model",
      "When query complexity varies and you want to optimize cost/quality trade-off",
      "Only for research",
      "Only when you have unlimited budget"
    ],
    "correct": 1,
    "explanation": "Hybrid routing sends complex queries to expensive models (GPT-4) and simple queries to cheaper models (Llama8B), optimizing cost without sacrificing quality."
  },
  {
    "question": "What is the main risk of self-hosting open-source models?",
    "options": [
      "Lower model quality",
      "Operational burden: GPU management, scaling, monitoring, reliability",
      "Licensing issues",
      "No fine-tuning support"
    ],
    "correct": 1,
    "explanation": "Self-hosting requires managing GPU infrastructure, handling scaling, monitoring model performance, and ensuring reliability — significant operational overhead."
  },
  {
    "question": "Which license allows the most freedom for commercial use and redistribution?",
    "options": [
      "Meta Llama license",
      "Apache 2.0 (Mistral, Qwen)",
      "OpenAI API terms",
      "All are equivalent"
    ],
    "correct": 1,
    "explanation": "Apache 2.0 is the most permissive license — it allows commercial use, fine-tuning, and redistribution with minimal restrictions."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="open-vs-closed-models" data-cards='[
  {"front": "What are the three tiers of the model openness spectrum?", "back": "Fully closed APIs like GPT-4 and Claude, weights-available models like Llama and Mistral, and fully open models with training data, code, and weights all released."},
  {"front": "At what query volume does self-hosting become cheaper than APIs?", "back": "Approximately 100,000 queries per month for a 70B model versus GPT-4 API. Below that, APIs are cheaper. Above that, self-hosting wins on cost."},
  {"front": "What are the main advantages of closed-source APIs?", "back": "Zero ops burden, best-in-class performance, instant deployment in minutes, and provider-managed reliability with 99.9 percent uptime SLAs."},
  {"front": "What are the main advantages of self-hosted open-weight models?", "back": "Data privacy, full customization including fine-tuning, cost control at scale, no vendor lock-in, and full latency control without relying on provider SLAs."},
  {"front": "When is a hybrid architecture routing between models useful?", "back": "When query complexity varies. Route simple queries to cheap small models and complex queries to expensive large models, optimizing the cost-quality trade-off across the traffic mix."},
  {"front": "What is the main risk of self-hosting open-source models?", "back": "Significant operational burden: GPU management, scaling, monitoring, reliability engineering, and infrastructure costs even when GPUs are idle."},
  {"front": "Which model license allows the most freedom for commercial use?", "back": "Apache 2.0, used by Mistral and Qwen, allows commercial use, fine-tuning, and redistribution with minimal restrictions. Meta Llama license has specific conditions."}
]'></div>
