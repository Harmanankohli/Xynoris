---
title: Personalized AI Assistant
tags:
  - ml-system-design
  - genai
  - personalization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Personalized AI Assistant

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [KV-Cache](../../genai/llm-internals/kv-cache.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A personalized AI assistant remembers that you prefer bullet points, always ask about Python, and get frustrated by long preambles — and uses that knowledge to tailor every response. The engineering challenge is that the model's context window is finite, so you can't just stuff all past conversations in. The system must decide what to remember long-term (your preferences, key facts), what to retrieve on demand (past conversations about a topic), and what to forget — all while respecting privacy rules about what can be stored.

## Problem Statement

Design a personalized AI assistant that learns from user behavior across sessions, adapts its responses to individual preferences, and maintains long-term memory — while respecting privacy constraints and managing context window limits.

---

## Why This Matters

Generic AI assistants treat every user the same. Personalization transforms an assistant from a tool into a collaborator that understands your communication style, domain expertise, preferences, and history. This drives engagement, retention, and task completion.

Interviewers ask this to test your ability to design systems that balance personalization with privacy, and manage persistent state across sessions.

---

## User Modeling

### Explicit Preferences

Directly stated by the user:

```python
@dataclass
class ExplicitPreferences:
    communication_style: str = "concise"  # concise, detailed, casual
    expertise_level: str = "expert"       # beginner, intermediate, expert
    preferred_language: str = "English"
    timezone: str = "America/New_York"
    topics_of_interest: list[str] = field(default_factory=list)
    avoided_topics: list[str] = field(default_factory=list)
    output_format: str = "markdown"       # markdown, plain, structured
```

Collection methods:
- Onboarding questionnaire (optional)
- Settings page
- In-conversation corrections ("be more brief", "explain like I'm 5")
- Feedback signals (thumbs up/down, "too verbose", "not what I meant")

### Implicit Behavior

Learned from interaction patterns:

```python
@dataclass
class ImplicitProfile:
    avg_query_complexity: float = 0.0    # 0-1 scale
    preferred_detail_level: float = 0.0  # How much detail they read
    active_hours: dict[int, float] = field(default_factory=dict)  # Hour -> activity
    topic_distribution: dict[str, float] = field(default_factory=dict)
    interaction_style: str = ""           # questions, commands, exploratory
    session_length_avg: float = 0.0       # Minutes
    feature_usage: dict[str, int] = field(default_factory=dict)
```

### Interaction History

Structured record of past interactions:

```python
@dataclass
class InteractionSummary:
    timestamp: datetime
    topic: str
    intent: str
    outcome: str           # completed, abandoned, escalated
    satisfaction_signal: float  # -1 to 1
    key_entities: list[str]     # People, projects, concepts mentioned
    summary: str               # 1-2 sentence summary
```

---

## Long-Term Memory

### Memory Architecture

```mermaid
graph TB
    subgraph "Memory Layers"
        A["Episodic: Specific interactions"]
        B["Semantic: Facts and preferences"]
        C["Procedural: How user likes things done"]
    end

    A --> D[Vector Store]
    B --> E[Structured Store]
    C --> E

    D --> F[Memory Retrieval]
    E --> F
    F --> G[Relevance Ranking]
    G --> H[Context Assembly]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Memory Types

| Type | Content | Storage | Retrieval |
|------|---------|---------|-----------|
| Episodic | "Last Tuesday we discussed the API redesign" | Vector DB, embeddings | Semantic search |
| Semantic | "User prefers Python over JavaScript" | Key-value store | Direct lookup |
| Procedural | "User likes code examples in responses" | Key-value store | Rule-based |
| Relational | "Sarah is the user's manager" | Graph store | Relationship queries |

### Memory Operations

**Store:** Episodic memories go to vector store (embeddings + metadata). Semantic facts go to key-value store. Each user gets isolated namespaces.

**Retrieve:** Semantic search for episodic memories, direct lookup for semantic facts, then rank and merge by relevance.

**Forget:** Delete by criteria — all memories, by topic, or by time range. Supports user-initiated "forget everything" requests.

### Memory Extraction

After each conversation, use an LLM to extract: user facts (preferences, background), key decisions, topics discussed, and corrections to previous assumptions. Store with confidence scores. Target: extract 3-8 memories per meaningful conversation.

---

## Personalized Generation

### Adaptation Dimensions

```mermaid
graph LR
    A[User Query] --> B[Personalization Engine]
    B --> C[Tone Adjustment]
    B --> D[Detail Level]
    B --> E[Domain Depth]
    B --> F[Format Preference]
    B --> G[Language Style]

    C --> H[Personalized Prompt]
    D --> H
    E --> H
    F --> H
    G --> H
    H --> I[LLM]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Prompt Construction

Build the system prompt by combining: user profile (communication style, expertise level, format preference), relevant memories (top-K by semantic similarity), and learned preferences. Reference past context naturally without explicitly saying "I remember" unless the user asks.

### Adaptation Examples

| User Type | Query: "Explain Docker" | Adaptation |
|-----------|------------------------|------------|
| Beginner | "Docker is a tool that packages applications into containers — think of it like a shipping box for software..." | Simple analogies, step-by-step |
| Expert | "Docker uses Linux namespaces and cgroups for container isolation. Key concepts: images (layers via UnionFS), containers (runtime instances)..." | Technical depth, assume knowledge |
| Manager | "Docker helps your team: faster deployments, consistent environments, easier scaling. ROI: 40% reduction in deployment issues..." | Business value, non-technical |

---

## Privacy

### What to Remember vs Forget

```python
class PrivacyManager:
    # Always store (with consent)
    STORE = [
        "communication preferences",
        "topic interests",
        "expertise level",
        "project context"
    ]

    # Never store automatically
    NEVER_STORE = [
        "passwords or credentials",
        "financial account numbers",
        "health information",
        "private conversations about others"
    ]

    # Store only with explicit consent
    CONSENT_REQUIRED = [
        "personal relationships",
        "work context and employer",
        "location information",
        "calendar and schedule"
    ]
```

### User Control

```python
class MemoryControls:
    def get_controls(self, user_id: str) -> dict:
        return {
            "view_all_memories": self.get_all_memories(user_id),
            "delete_memory": self.delete_memory,
            "delete_by_topic": self.delete_by_topic,
            "delete_all": self.delete_all,
            "pause_memory": self.pause_collection,
            "export_memories": self.export,
            "memory_categories": self.get_categories(user_id)
        }

    def pause_collection(self, user_id: str, duration: timedelta = None):
        """Temporarily or permanently stop storing memories."""
        self.set_flag(user_id, "memory_paused", True, until=duration)
```

### Forget Requests

Support four forget modes: specific memories (by ID), by topic, by time range, and "forget everything" (nuclear option that also resets the profile). All forget actions are audit-logged without the content for compliance.

---

## Context Management

### Personalization + Task Context Within Token Limits

Allocate token budget across context types: system prompt (10%), memories (25%), conversation history (40%), task context (25%). Reserve 20% of total window for response generation. Prioritize memories by: current task > recent interactions > relevant facts > user profile > historical.

### Memory Priority

| Priority | Type | Example |
|----------|------|---------|
| 1 | Current task context | Active project details |
| 2 | Recent interactions | Last 3 sessions |
| 3 | Relevant semantic facts | Preferences related to query topic |
| 4 | User profile | Communication style, expertise |
| 5 | Historical episodic | Older interactions |

---

## Multi-Device

### Consistent Experience

```mermaid
graph TB
    subgraph "Devices"
        A[Web]
        B[Mobile]
        C[Desktop App]
        D[Voice Assistant]
    end

    subgraph "Sync Layer"
        E[User Profile Sync]
        F[Memory Sync]
        G[Conversation Sync]
    end

    subgraph "Storage"
        H[(User Profile DB)]
        I[(Memory Store)]
        J[(Conversation Store)]
    end

    A --> E
    B --> E
    C --> E
    D --> E
    E --> H
    F --> I
    G --> J

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Sync Strategy

| Data | Sync Mode | Latency |
|------|-----------|---------|
| Preferences | Immediate (write-through) | < 100ms |
| New memories | Near real-time (event-driven) | < 5s |
| Conversation history | On-demand (when device opens) | < 2s |
| Learned behaviors | Periodic batch | < 1 hour |

### Device-Specific Adaptation

Adapt response format by device: mobile (shorten to 500 chars), voice (remove markdown, conversational format), smartwatch (summarize to 100 chars), web/desktop (full response). Content remains consistent; presentation changes.

---

## Evaluation

| Metric | Target | Measurement |
|--------|--------|-------------|
| User satisfaction | > 4.2/5 | Post-interaction survey |
| Personalization accuracy | > 80% | Predicted preference vs actual |
| Memory relevance | > 75% | % of retrieved memories used in response |
| Retention (7-day) | > 60% | Users returning within 7 days |
| Task completion | > 85% | Personalized vs generic comparison |
| Privacy compliance | 100% | Audit of data handling |

### Measuring Personalization Impact

A/B test personalized vs generic assistant over 14 days with min 1000 users. Track: task completion rate, session length, 7-day return rate, satisfaction score, and correction rate (how often users correct the assistant). Expected: 15-25% improvement in task completion, 10-20% improvement in retention.

---

## Architecture Overview

```mermaid
graph TB
    subgraph "User Interface"
        A1[Web App]
        A2[Mobile App]
        A3[Voice]
    end

    subgraph "Core Platform"
        B[API Gateway]
        C[Auth Service]
        D[Conversation Manager]
        E[Personalization Engine]
        F[Memory Service]
        G[Privacy Manager]
    end

    subgraph "AI Layer"
        H[Prompt Builder]
        I[LLM Gateway]
        J[Memory Extractor]
        K[Preference Learner]
    end

    subgraph "Storage"
        L[(User Profiles)]
        M[(Memory Store)]
        N[(Conversations)]
        O[(Audit Log)]
    end

    A1 --> B
    A2 --> B
    A3 --> B
    B --> C
    C --> D
    D --> E
    E --> F
    E --> H
    H --> I
    D --> J
    J --> F
    K --> L
    F --> M
    D --> N
    G --> O

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Interview Tips

**Start with:** "Personalization is a memory problem. The assistant needs to remember the right things, retrieve them at the right time, and respect the user's control over that memory."

**Key decisions to discuss:**
1. What to store vs infer on-the-fly (storage cost vs latency)
2. How to handle privacy (consent model, forget functionality)
3. Context budget allocation (memories vs conversation vs task)

**Common follow-ups:**
- "How do you prevent stale memories?" → Recency weighting, confidence decay, explicit corrections
- "What about cross-user learning?" → Aggregate patterns (anonymized) improve defaults; no cross-user personal data
- "How do you handle contradictory memories?" → Recency wins, explicit corrections override, confidence scoring

**Anti-patterns to mention:**
- Storing everything (privacy risk, noise in retrieval)
- No user control over memory (trust erosion)
- Ignoring context limits (memories crowd out task context)
- Same personalization across devices (voice needs different adaptation than web)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the four types of memory in a personalized AI assistant?", "options": ["Cache, buffer, database, and file storage", "Episodic, semantic, procedural, and relational", "Short-term, medium-term, long-term, and permanent", "User, system, context, and session memory"], "correct": 1, "explanation": "Episodic memory stores specific interactions (vector DB), semantic memory stores facts and preferences (key-value store), procedural memory stores how the user likes things done, and relational memory stores relationships between entities (graph store)."}, {"question": "What is the recommended token budget allocation for personalization context?", "options": ["System prompt 50%, memories 50%", "System prompt 10%, memories 25%, conversation history 40%, task context 25%", "Equal allocation across all context types", "Conversation history 80%, everything else 20%"], "correct": 1, "explanation": "The recommended allocation reserves 10% for system prompt, 25% for memories, 40% for conversation history, and 25% for task context, with 20% of the total window reserved for response generation. This prevents memories from crowding out task context."}, {"question": "How should contradictory memories be resolved?", "options": ["Always trust the oldest memory", "Delete both and start fresh", "Recency wins, explicit corrections override, with confidence scoring", "Average the conflicting values"], "correct": 2, "explanation": "Contradictions are resolved by recency (newer memories take precedence), explicit corrections (user-stated overrides inferred facts), and confidence scoring (higher-confidence memories are preferred). This prevents stale information from overriding current preferences."}, {"question": "What privacy category requires explicit user consent before storing?", "options": ["Communication preferences and topic interests", "Passwords, financial account numbers, and health information", "Personal relationships, work context, location, and calendar data", "Expertise level and output format preferences"], "correct": 2, "explanation": "The CONSENT_REQUIRED category includes personal relationships, work context/employer, location information, and calendar/schedule. These are sensitive but not inherently private — the user may want the assistant to know them, but only with explicit permission."}, {"question": "What is the expected improvement in task completion from personalization, based on A/B testing?", "options": ["1-5% improvement", "5-10% improvement", "15-25% improvement", "50%+ improvement"], "correct": 2, "explanation": "A/B testing personalized vs generic assistant over 14 days with 1000+ users shows expected 15-25% improvement in task completion and 10-20% improvement in retention. This demonstrates the significant business value of personalization."}]'></div>
