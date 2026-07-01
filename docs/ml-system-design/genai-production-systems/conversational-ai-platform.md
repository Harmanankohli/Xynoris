# Conversational AI Platform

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
        A[System Prompt: Persona + Rules]
        B[Knowledge Context: Retrieved docs]
        C[Conversation History: Recent turns]
        D[User Profile: Account info, history]
        E[Current State: Intent, slots, workflow]
    end

    A --> F[Token Budget Manager]
    B --> F
    C --> F
    D --> F
    E --> F
    F --> G[LLM Context Window]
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
