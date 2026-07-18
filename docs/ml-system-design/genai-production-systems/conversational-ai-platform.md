---
title: Conversational AI Platform
tags:
  - ml-system-design
  - genai
  - conversational-ai
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Conversational AI Platform

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [KV-Cache](../../genai/llm-internals/kv-cache.md)
    - [Serving Frameworks](../../genai/inference-optimization/serving-frameworks.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A conversational AI platform is the plumbing behind a smart customer service chat: it figures out what the user wants (intent routing), looks up relevant answers from a knowledge base, maintains the conversation thread across many turns, escalates to a human when stuck, and does all of this across email, chat, and phone simultaneously. The engineering challenge is that each channel, user, and session has different state that must be stored and retrieved efficiently to give consistent, coherent responses.

## Problem Statement

Design a conversational AI platform for customer service that handles multi-turn dialogs, routes intents, maintains consistent persona, grounds responses in knowledge bases, executes business functions, and escalates to humans when needed — across multiple channels.

---

## Why This Matters

Customer service is the highest-volume LLM deployment use case. The platform must handle millions of conversations with consistent quality, brand-appropriate tone, and reliable task completion. Failures are directly measurable in CSAT and cost.

Interviewers ask this to test your ability to design a production conversational system that balances automation with reliability.

---

## Multi-Turn Dialog

### Context Management

```mermaid
graph TB
    subgraph "Conversation Context"
        A["System Prompt: Persona + Rules"]
        B["Knowledge Context: Retrieved docs"]
        C["Conversation History: Recent turns"]
        D["User Profile: Account info, history"]
        E["Current State: Intent, slots, workflow"]
    end

    A --> F[Token Budget Manager]
    B --> F
    C --> F
    D --> F
    E --> F
    F --> G[LLM Context Window]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Token Budget Allocation

| Context Type | % of Window | Priority |
|-------------|-------------|----------|
| System prompt | 10% | Fixed |
| Knowledge retrieval | 25% | Dynamic |
| Conversation history | 30% | Sliding window |
| User profile | 10% | Fixed |
| Current state | 5% | Fixed |
| Reserved for response | 20% | Fixed |

### Conversation History Management

```python
class ConversationManager:
    def __init__(self, max_turns: int = 20, max_tokens: int = 3000):
        self.max_turns = max_turns
        self.max_tokens = max_tokens

    def get_history(self, conversation: Conversation) -> list[Message]:
        turns = conversation.get_recent_turns(self.max_turns)

        # If within token budget, return all
        if self.count_tokens(turns) <= self.max_tokens:
            return turns

        # Compress: summarize older turns, keep recent ones intact
        recent = turns[-6:]  # Last 3 exchanges
        older = turns[:-6]
        summary = self.summarize(older)

        return [SystemMessage(content=f"Previous context: {summary}")] + recent

    def summarize(self, turns: list[Message]) -> str:
        # Use smaller model for summarization
        return self.summarizer.generate(
            f"Summarize this conversation in 2-3 sentences:\n{self.format(turns)}"
        )
```

### Topic Tracking

Detect topic shifts to manage context correctly:

```python
TOPIC_SHIFTS = [
    ("I have a different question", "new_topic"),
    ("Going back to my earlier issue", "topic_return"),
    ("While I have you...", "related_topic"),
    ("Actually, never mind that", "topic_abandon"),
]
```

On topic shift: archive current state, start fresh context for new topic.

---

## Intent Routing

```mermaid
graph TB
    A[User Message] --> B[Intent Classifier]
    B --> C{Intent}
    C -->|FAQ| D[Knowledge Retrieval]
    C -->|Transactional| E[Function Calling]
    C -->|Complaint| F[Empathy Handler]
    C -->|Account Issue| G[Authentication Flow]
    C -->|Unknown| H[Clarification Request]
    C -->|Escalation| I[Human Handoff]

    D --> J[Response Generator]
    E --> J
    F --> J
    G --> J
    H --> J

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Intent Classification

```python
INTENTS = {
    "order_status": {"examples": 150, "handler": "transactional"},
    "return_request": {"examples": 100, "handler": "transactional"},
    "billing_question": {"examples": 120, "handler": "knowledge"},
    "product_question": {"examples": 200, "handler": "knowledge"},
    "complaint": {"examples": 80, "handler": "empathy"},
    "cancel_subscription": {"examples": 60, "handler": "transactional"},
    "technical_support": {"examples": 100, "handler": "knowledge"},
}
```

Classification approach: Small fine-tuned model (not LLM) for speed. Target: < 20ms, > 95% accuracy.

Fallback: If confidence < 0.7, use LLM for classification or ask for clarification.

---

## Persona Management

### Brand Voice Configuration

```yaml
persona:
  name: "Alex"
  role: "Customer Support Specialist"
  company: "Acme Corp"

  tone:
    formality: "professional but friendly"
    empathy: "high"
    humor: "light, appropriate"
    technical_level: "adjust to customer"

  rules:
    - "Never blame the customer"
    - "Acknowledge frustration before solving"
    - "Offer alternatives when saying no"
    - "Use customer's name periodically"
    - "Never say 'I'm just an AI'"

  forbidden:
    - "Competitor mentions"
    - "Unapproved discounts"
    - "Legal commitments"
    - "Personal opinions"
```

### Consistency Enforcement

```python
PERSONA_SYSTEM_PROMPT = """
You are {name}, a {role} at {company}.

Communication style:
- {tone.formality}
- Show {tone.empathy} empathy
- {tone.humor} humor when appropriate

Rules:
{rules}

Never do:
{forbidden}

Current customer: {user.name}, {user.tier} tier member since {user.join_date}
Previous interactions: {interaction_count}
Sentiment: {current_sentiment}
"""
```

---

## Knowledge Grounding (RAG)

!!! info "Content organization"
    Core RAG concepts — including the full pipeline, retrieval strategies, chunking, and embedding models — are covered in [RAG Fundamentals](../../genai/rag/rag-fundamentals.md). This section focuses on RAG as it applies to conversational AI systems.

```mermaid
graph LR
    A[User Query] --> B[Query Rewriter]
    B --> C[Embedding Search]
    B --> D[Keyword Search]
    C --> E[Result Merger]
    D --> E
    E --> F[Relevance Reranker]
    F --> G[Top-K Documents]
    G --> H[Context Assembly]
    H --> I[LLM Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Knowledge Base Structure

| Source | Content | Update Frequency |
|--------|---------|-----------------|
| Help center | FAQs, guides | Daily |
| Product docs | Specifications, features | Weekly |
| Policy docs | Return policy, warranty | On change |
| Internal KB | Troubleshooting, procedures | Real-time |
| Past tickets | Resolved issues | Continuous |

### Grounding Guardrails

Verify that response claims are supported by retrieved sources. Extract claims from the response, check each against source documents, and flag unsupported claims. Target: < 5% unsupported claims in production.

**→ See [RAG Fundamentals](../../genai/rag/rag-fundamentals.md)** for the complete pipeline, retrieval strategies, chunking techniques, embedding models, and advanced RAG patterns.

---

## Function Calling

### Supported Operations

| Function | Auth Required | Side Effect | Approval |
|----------|--------------|-------------|----------|
| lookup_order | Yes | No | No |
| initiate_return | Yes | Yes | No |
| process_refund | Yes | Yes | > $100 |
| update_address | Yes | Yes | No |

### Confirmation Flow

Functions with side effects require user confirmation before execution. High-value actions (refunds > $100) additionally require human manager approval. The confirmation prompt includes action details and parameters for transparency.

---

## Escalation

### Handoff Detection

| Trigger | Condition | Priority |
|---------|-----------|----------|
| Explicit request | "speak to a human", "transfer me" | High |
| Negative sentiment | Score < -0.5 for 2+ consecutive turns | Medium |
| Repeated failure | Same intent 3+ times without resolution | High |
| High value | Order > $500 or enterprise customer | Medium |
| Safety risk | Legal threat, safety concern | Critical |
| Complexity | 3+ different intents in one conversation | Low |

### Seamless Transition

```mermaid
graph LR
    A[AI Conversation] --> B[Escalation Trigger]
    B --> C[Generate Summary]
    C --> D[Transfer to Agent]
    D --> E[Agent sees summary + history]
    E --> F[Customer continues seamlessly]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Summary includes:
- Customer issue in 1-2 sentences
- What the AI tried
- Current state of any workflows
- Customer sentiment
- Recommended next steps

---

## Multi-Channel

| Channel | Context | Constraints |
|---------|---------|-------------|
| Web chat | Full context, rich UI | Real-time typing indicators |
| Mobile app | Same as web | Smaller screen, push notifications |
| Voice (phone) | STT/TTS pipeline | No formatting, shorter responses |
| Email | Async, full context | Longer responses, formal tone |
| SMS | Async, limited | 160 char segments, no rich formatting |
| Social media | Public | Brief, redirect to DM for details |

### Channel Adapter

```python
class ChannelAdapter:
    def adapt_response(self, response: str, channel: str) -> str:
        if channel == "voice":
            return self.to_speech(response)  # Remove markdown, shorten
        elif channel == "sms":
            return self.truncate(response, max_length=320)
        elif channel == "email":
            return self.to_email_format(response)  # Add greeting, signature
        elif channel == "social":
            return self.truncate(response, max_length=280)
        return response
```

---

## Evaluation Metrics

| Metric | Target | Measurement |
|--------|--------|-------------|
| Task completion rate | > 80% | Did the user accomplish their goal? |
| CSAT | > 4.0/5.0 | Post-conversation survey |
| Containment rate | > 70% | % resolved without human escalation |
| Average handle time | < 5 min | Time to resolution |
| First contact resolution | > 75% | Resolved in one conversation |
| Escalation rate | < 30% | % transferred to human |
| Hallucination rate | < 1% | Grounding check failures |

---

## Architecture Overview

```mermaid
graph TB
    subgraph "Channels"
        A1[Web Chat]
        A2[Mobile]
        A3[Voice]
        A4[Email]
        A5[SMS]
    end

    subgraph "Platform"
        B[Channel Router]
        C[Auth Service]
        D[Conversation Manager]
        E[Intent Classifier]
        F[Knowledge Retrieval]
        G[Response Generator]
        H[Function Executor]
        I[Escalation Manager]
        J[Persona Engine]
    end

    subgraph "Data"
        K[(Conversation DB)]
        L[(Knowledge Base)]
        M[(User Profiles)]
        N[(Analytics)]
    end

    A1 --> B
    A2 --> B
    A3 --> B
    A4 --> B
    A5 --> B

    B --> C
    C --> D
    D --> E
    E --> F
    E --> H
    E --> I
    F --> G
    H --> G
    J --> G
    D --> K
    F --> L
    C --> M
    D --> N

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Interview Tips

**Start with:** "The key challenge is maintaining conversation quality across millions of interactions while keeping brand consistency and reliably completing tasks."

**Key decisions to discuss:**
1. Intent classification: fine-tuned model vs LLM (speed vs accuracy)
2. Knowledge retrieval: when to search vs rely on model knowledge
3. Escalation triggers: being too aggressive costs money, too passive frustrates customers

**Common follow-ups:**
- "How do you handle angry customers?" → Sentiment detection, empathy prompting, fast escalation threshold
- "What about hallucination in responses?" → RAG with citation, grounding checker, prefer "I don't know" over fabrication
- "How do you measure ROI?" → Containment rate × agent cost savings, minus AI costs and CSAT impact

**Anti-patterns to mention:**
- No escalation path (trapping users in AI loop)
- Inconsistent persona across channels
- Function calling without confirmation for side effects
- Knowledge base that's stale (AI confidently gives wrong policy info)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the conversation manager summarize older turns and keep only the most recent exchanges intact, rather than including the full history?", "options": ["Full history causes the LLM to repeat itself verbatim", "The context window has a fixed token budget; summarizing older turns preserves key information while staying within budget for knowledge retrieval and response generation", "Older turns contain outdated information that would confuse the LLM", "Summarization is required to maintain persona consistency"], "correct": 1, "explanation": "The token budget manager allocates specific percentages of the context window across system prompt, knowledge retrieval, conversation history, user profile, current state, and response. With a 30% allocation for conversation history, fitting 20+ turns of raw dialogue would exceed this budget. Summarizing older turns compresses them into a few sentences while preserving the essential context, freeing tokens for knowledge retrieval and the response."}, {"question": "Why does the platform use a small fine-tuned model for intent classification instead of the LLM?", "options": ["Fine-tuned models are more accurate than LLMs for classification", "Intent classification must complete in under 20ms for responsive dialog; LLMs add hundreds of milliseconds of latency that would make the conversation feel sluggish", "LLMs cannot handle more than 5 intent categories", "Fine-tuned models require no training data"], "correct": 1, "explanation": "Intent classification runs on every user message and is on the critical path of the conversation turn. A small fine-tuned model (e.g., a distilled classifier) can classify in under 20ms, while an LLM call takes 300-500ms minimum. At millions of conversations, this latency difference compounds into a noticeably worse user experience. The fine-tuned model handles the common cases at speed, while the LLM fallback covers low-confidence edge cases where the extra latency is justified."}, {"question": "What is the grounding guardrail check, and why is the target set at less than 5% unsupported claims?", "options": ["It checks that the LLM response matches the user query; 5% is the typo tolerance", "It extracts claims from the response and verifies each against retrieved source documents; even a small rate of unsupported claims erodes user trust and can cause harmful misinformation", "It validates that function calls have the correct parameters; 5% is the error rate target", "It checks that the response does not contain PII; 5% is the acceptable leakage rate"], "correct": 1, "explanation": "The grounding guardrail decomposes the generated response into individual factual claims and checks whether each is supported by the retrieved knowledge base documents. Unsupported claims are hallucinations — the AI confidently stating something not backed by any source. Even a 5% hallucination rate means 1 in 20 claims is fabricated, which can lead to wrong policy information, incorrect troubleshooting steps, or false promises to customers. The target keeps this risk acceptably low."}, {"question": "Why does the platform require user confirmation for side-effect functions like process_refund, and additional manager approval for amounts over $100?", "options": ["Confirmation is required by GDPR regulations", "Side effects are irreversible actions that affect real systems and accounts; confirmation prevents accidental execution, and the $100 threshold adds a second layer of oversight for high-value impacts", "The LLM sometimes generates incorrect function parameters", "Confirmation flows reduce the total number of function calls and lower costs"], "correct": 1, "explanation": "Functions like process_refund have real-world side effects — money leaves the company account. Without confirmation, a misclassified intent or hallucinated function call could trigger an unintended refund. The user confirmation step ensures the customer explicitly approves the action. For high-value refunds over $100, a human manager approval adds institutional oversight to prevent both AI errors and potential fraud, balancing automation speed with financial risk management."}, {"question": "What information should the escalation summary include when transferring to a human agent, and why is this important for containment rate?", "options": ["Only the customer name and account number for authentication", "Customer issue, AI attempts, current workflow state, sentiment, and recommended next steps — so the agent can resolve quickly without asking the customer to repeat themselves, improving first-contact resolution", "Only the last 3 messages of the conversation", "The full raw conversation transcript with no summarization"], "correct": 1, "explanation": "A well-structured escalation summary gives the human agent everything they need to continue seamlessly: the customer issue in 1-2 sentences, what the AI already tried, the current state of any in-progress workflows (e.g., a return that is half-completed), the customer sentiment trajectory, and recommended next steps. This context prevents the customer from having to repeat their story, reduces handle time, and improves the agent effectiveness — all of which directly impact the containment rate and CSAT metrics."}]'></div>
