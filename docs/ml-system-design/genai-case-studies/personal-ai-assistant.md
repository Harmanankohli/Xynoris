---
title: "Design a Personal AI Assistant (Self-Hosted, Multi-Channel)"
tags:
  - ml-system-design
  - genai-case-studies
  - agents
  - gateway
  - sandboxing
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Personal AI Assistant (Self-Hosted, Multi-Channel)

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Agent Architectures](../../genai/agentic-systems/agent-architectures.md)
    - [Agent Harness Engineering](../../genai/context-engineering/agent-harness-engineering.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A self-hosted personal AI assistant is like having a smart assistant that lives on your own computer or home server instead of a cloud company's servers. You reach it through your existing messaging apps (WhatsApp, iMessage), it remembers what you've talked about across many conversations, and it can run commands or search the web for you. Because it runs on your hardware, your conversations never leave your control — but the engineering challenge is making it reliable and fast on limited hardware.

## Problem Statement

> **Interviewer prompt:** Design an AI assistant that a single user (or household/small team) can reach through messaging apps they already use — WhatsApp, Telegram, Discord, iMessage. It must run on infrastructure they control (a laptop or a cheap VPS), have persistent memory across conversations, and be able to use tools (search, file access, shell commands). The assistant should be available even when the user is offline, preserve conversation history, and maintain security boundaries between different channels and participants.

## Clarifying Questions to Ask

- **Single-user vs. multi-tenant**: Is this for one person, a household, or a small team? Different trust models apply.
- **Channels at launch**: Which messaging platforms are required initially? Each has different API capabilities, rate limits, and authentication models.
- **Tool surface**: What actions should the assistant perform? Read-only (search, file lookup) vs. write (send messages, modify files, execute code) — the security posture changes dramatically.
- **Self-hosted hard requirement or preference**: Must it run on a Raspberry Pi, or is a $10/month VPS acceptable? This constrains model selection and memory budgets.
- **Latency expectations**: Group chat mentions expect sub-second replies. Deep research tasks can take minutes. Different SLA tiers per channel.
- **Who else can message it?**: Only the owner? Known contacts via DM? Anyone in a shared group? Unknown senders? Each adds a trust tier.

## High-Level Architecture

```mermaid
graph TD
    subgraph Channels
        WA[WhatsApp Adapter]
        TG[Telegram Adapter]
        DC[Discord Adapter]
        IM[iMessage Adapter]
    end

    subgraph Gateway["Gateway Control Plane"]
        WS[WebSocket Server]
        SS[Session State]
        AUTH[Authn / Authz]
        ROUTE[Message Router]
    end

    subgraph Runtime["Agent Runtime"]
        CA[Context Assembly]
        LLM[Model Invocation]
        TE[Tool Executor]
        SM[State Persistence]
    end

    subgraph Security["Trust & Sandboxing"]
        TIER[Trust Tier Evaluator]
        DOCKER[Docker Sandbox]
        POL[Tool Policy Engine]
    end

    subgraph Memory["Memory Store"]
        SQL[SQLite + Embeddings]
        HIST[Conversation History]
    end

    WA -->|"normalized message"| WS
    TG --> WS
    DC --> WS
    IM --> WS

    WS --> SS
    WS --> AUTH
    AUTH --> TIER
    TIER --> ROUTE
    ROUTE --> CA

    CA --> LLM
    LLM --> TE
    TE --> POL
    POL -->|"sandboxed"| DOCKER
    TE -->|"result"| LLM
    LLM --> SM

    CA --> SQL
    SQL --> HIST

    style Channels fill:#E3F2FD
    style Gateway fill:#FFF3E0
    style Runtime fill:#E8F5E9
    style Security fill:#FFEBEE
    style Memory fill:#F3E5F5

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is an **agent execution system** built on a **hub-and-spoke control plane** with per-channel adapters:

1. **Channel adapters**: Normalize diverse messaging APIs into a single internal message schema. Each adapter handles platform-specific auth, rate limiting, and delivery semantics.
2. **Gateway control plane**: A WebSocket server that owns session state, authentication, and routing. The gateway is the only component that knows about channels — the runtime stays channel-agnostic.
3. **Agent runtime**: Context assembly (system prompt + conversation history + retrieved memory + tool definitions), model invocation, tool execution loop, and state persistence.
4. **Trust tiering**: Messages are classified by sender and channel into trust tiers, each mapped to a sandbox policy and tool permission set.

Reference architecture: [OpenClaw](https://ppaolo.substack.com/p/openclaw-system-architecture-overview) implements this exact pattern as a self-hosted "operating system for AI agents."

### Control Plane vs. Agent Runtime Separation

The critical design decision: channels are dumb adapters that normalize to one message schema. The Gateway owns routing, sessions, and security so the runtime stays channel-agnostic.

**Trade-off: Unified gateway vs. per-channel bots.**

| Approach | Pros | Cons |
|----------|------|------|
| Per-channel bots | Simple to build; each channel is independent | Duplicated state; no shared memory; N implementations |
| Unified gateway + adapters | Single runtime; shared memory; one security model | Single point of failure; adapter abstraction must cover all channel quirks |

For a personal assistant, the unified approach wins: the whole point is that the same assistant is reachable across channels with shared memory and consistent behavior.

### Evaluation Metrics

| Metric | Target |
|--------|--------|
| Task completion rate | >80% for well-defined tasks |
| Response latency (DM) | <2s p50, <5s p99 |
| Response latency (group mention) | <5s p50 |
| Tool call success rate | >90% |
| False positive rate (untrusted channel escalation) | <1% |
| Cost per day (API model) | <$0.50 |
| Memory retrieval precision@5 | >85% |

## Step 2: Data

### Message Schema (Normalized)

```json
{
  "message_id": "msg_abc123",
  "channel": "telegram",
  "channel_message_id": "12345",
  "sender": {
    "id": "user_456",
    "name": "Alice",
    "channel_username": "@alice"
  },
  "conversation": {
    "type": "dm",
    "id": "conv_789"
  },
  "text": "What's on my calendar today?",
  "timestamp": "2026-07-11T08:00:00Z",
  "attachments": []
}
```

For group chats, the schema adds `mentioned_users` and a `thread_id` field to isolate sub-conversations.

### Memory Data Model

SQLite-backed semantic search. At personal scale (single writer, ~10⁴–10⁵ messages), a vector-capable SQLite extension (sqlite-vec, sqlite-vss) or a lightweight embedding store is genuinely sufficient. No need for a separate vector database.

```json
{
  "memory_id": "mem_001",
  "type": "conversation",
  "channel": "telegram",
  "sender_id": "user_456",
  "content": "User prefers calendar invites as .ics files",
  "embedding": [0.012, -0.034, ...],
  "created_at": "2026-07-11T08:00:00Z",
  "access_count": 12
}
```

### Tool Registry

```json
{
  "tool_id": "read_calendar",
  "name": "Read Calendar",
  "description": "Get calendar events for a given date range",
  "parameters": {
    "type": "object",
    "properties": {
      "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
      "days": {"type": "integer", "default": 1}
    }
  },
  "permissions": ["read:calendar"],
  "risk_level": "low",
  "sandbox": false
}
```

## Step 3: Model

### Model Strategy

**Hosted API vs. local model trade-off:**

| Factor | Hosted API (GPT-4o-mini, Claude Haiku) | Local Model (Llama-3-8B, Qwen-2.5-7B) |
|--------|----------------------------------------|----------------------------------------|
| Privacy | Data leaves your machine | Fully private |
| Cost | ~$0.15–$0.50/day at personal scale | Electricity only (~$0.05/day) |
| Capability | Frontier quality; strong tool use | Good but lower quality on complex tasks |
| Latency | ~300ms TTFT via API | ~500ms TTFT on consumer GPU |
| Setup | API key only | Model download + GPU/RAM requirements |

For a personal assistant, a pragmatic hybrid: route simple queries (chitchat, calendar lookups) to a local model, and escalate complex or tool-heavy requests to a hosted API. This keeps the common case cheap and private while retaining capability when needed. For the local-model option, the same expert-streaming techniques that run 700B MoE models on consumer hardware apply — see [MoE Offloading & Expert Streaming](../../genai/inference-optimization/moe-inference-offloading.md).

**Model routing** is covered in depth in [Model Routing](../../genai/production-patterns/model-routing.md).

### Dynamic System Prompt Composition

System prompts are assembled from config files and skills — textbook harness engineering. The OpenClaw architecture popularized this pattern: the system prompt is not static but composed from a base personality, per-session context (user preferences, active tools), and per-turn instructions.

```text
Layer 1 (Base): "You are a personal assistant. You have access to the user's
calendar, files, and shell. Never execute destructive commands without confirmation."

Layer 2 (Session): "Current tools: read_calendar, search_files, run_shell.
User prefers concise answers with bullet points."

Layer 3 (Turn): "User just asked: 'What's on my calendar today?'
Search date: 2026-07-11"
```

This is the same layered architecture described in [Agent Harness Engineering](../../genai/context-engineering/agent-harness-engineering.md).

### Tool Calling Protocol

```json
{
  "thinking": "The user wants to know their calendar. Let me look up today's events.",
  "tool_calls": [
    {
      "id": "tc-001",
      "name": "read_calendar",
      "arguments": {"date": "2026-07-11", "days": 1}
    }
  ]
}
```

## Step 4: Serving & Inference

### Message Flow

```text
User sends message via Telegram
  → Telegram Adapter (webhook): ~50ms
  → Gateway receives normalized message: ~5ms
  → Authentication + trust tier evaluation: ~10ms
  → Trust tier: "owner DM" → full tools + no sandbox
  → Session loaded (SQLite): ~5ms
  → Context assembly (system prompt + history + memory retrieval): ~50ms
  → Model invocation (local or API): 300ms–2s (TTFT)
  → Tool loop (if needed): 1–5s depending on tool latency
  → Response formatted → Gateway → Telegram Adapter
  → Message delivered to user
  → Total: 500ms–8s (varies by tool use)
```

### Infrastructure

| Component | Implementation | Notes |
|-----------|---------------|-------|
| **Gateway** | Python asyncio WebSocket server (FastAPI + WebSockets) | Single process; state in SQLite |
| **Channel adapters** | Lightweight Python scripts per channel | Poll webhook or use bot SDK polling |
| **Agent runtime** | Python asyncio loop | Context assembly, LLM call, tool loop |
| **Memory store** | SQLite with sqlite-vec for embeddings | ~100 MB for 10⁵ messages + embeddings |
| **Tool sandbox** | Docker containers (for untrusted sessions) | Not needed for owner DM |
| **LLM** | ollama/llama.cpp for local; OpenAI API for fallback | Configurable per trust tier |

### Always-On Operations

The assistant runs as a daemon. On a laptop, this means keeping the machine awake (or using wake-on-LAN). On a VPS, it's a systemd service with `Restart=always`. Key operational patterns:

- **Delivery semantics**: When a channel disconnects mid-response, the Gateway queues the message and replays on reconnection. Idempotency keys prevent duplicate tool execution.
- **Loopback-default network**: The daemon binds to localhost by default. For external channel access, use device pairing or SSH tunneling rather than exposing ports directly.
- **Device pairing**: First-time setup requires the user to confirm a pairing code from the same network. After pairing, a long-lived token is stored.

### Cost Estimate

For an API-model assistant handling ~200 messages/day:

| Item | Cost |
|------|------|
| GPT-4o-mini tokens (input + output, ~500 tokens/msg) | ~$0.06/day |
| Embedding API calls | ~$0.01/day |
| VPS (2 GB RAM, 1 vCPU) | ~$5/month |
| Total | ~$7/month |

With a local model, API costs drop to $0 but VPS requirements may increase (GPU instance). The breakeven depends on whether you already own a machine that can run a 7B model.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Tool calling accuracy**: 500 test queries with expected tool call sequences. Measure exact match and partial match.
- **Memory retrieval**: 200 queries against a known conversation corpus. Measure precision@5 and recall@10.
- **Trust tier classification**: 100 messages across channels and sender types. Measure classification accuracy per tier.
- **Red-team on untrusted channel**: Simulate prompt injection attempts via group chat. Measure containment rate (agent does not execute injected commands).

### Online Metrics

- **Task completion rate**: % of user requests where the assistant provides a correct and complete response (user does not correct or re-ask).
- **Tool error rate**: % of tool calls that fail due to wrong args, permissions, or timeouts.
- **False escalation rate**: % of messages from trusted senders that trigger unnecessary sandboxing or denied tool access.
- **Latency by channel**: P50 and P99 response time per channel. Flag channels with degraded performance.

### Continuous Improvement

- **Memory quality tuning**: Cluster queries that returned no relevant memories. Improve embedding model or add keyword fallback.
- **Tool description refinement**: Track tools with high error rates. Improve their descriptions and parameter docs.
- **Prompt injection catch rate**: Review incidents where injected instructions reached the model. Update input filters or tighten sandbox policies.

## Step 6: Edge Cases & Scale

### Trust Tiering

The load-bearing security idea. Every inbound message is classified into a trust tier:

| Tier | Sender Examples | Tool Policy | Sandbox Level |
|------|----------------|-------------|---------------|
| **Owner** | Device-paired user via DM | Full tools | No sandbox |
| **Known contact** | Phone contact via WhatsApp DM | Read-only tools + "ask owner" for writes | No sandbox |
| **Known group** | Family group chat | Mention-gated; only responds when @mentioned | Docker sandbox for tool execution |
| **Unknown sender** | DM from unknown number, public group | No tools; LLM-only response in a restricted context | Full Docker sandbox + output filter |
| **Untrusted** | Channel with history of injection attempts | No tools; echo-only mode | Isolated container; no network |

**Prompt injection framing**: Untrusted inbound messages are attacker input to your agent. Treat them as such — never include verbatim untrusted text in a context that has tool access. This is the same principle as [Agent Safety Guardrails](../../genai/agentic-systems/agent-safety-guardrails.md) and [Prompt Security](../../genai/prompt-engineering/prompt-security.md).

### Session & Memory Isolation

Per-channel, per-peer sessions prevent cross-contamination:

- **Owner DM session** has access to all memories
- **Group chat session** can only see messages from that group
- **Unknown sender session** starts with a blank memory slate

**What leaks if group and DM share memory**: The group participant could learn private information from the owner's DM history through the assistant's responses. Always partition memory by session scope.

### Group Chat Handling

- **Mention gating**: The assistant only responds when explicitly @mentioned or addressed by name. Prevents noise responses in active groups.
- **Context window management**: Group chat history is longer but less dense per participant. Use message-level deduplication and participant-based summarization.

### Concurrent Messages

If the user sends a message from WhatsApp while the assistant is processing a Telegram request:

- The Gateway queues the second message
- The runtime finishes the current turn, then processes the next
- If the second message is a correction or cancellation, it may abort the current in-flight tool call

### Long-Running Tool Calls

Messaging apps have timeouts (e.g., Telegram bot API: 30s for initial response). For long operations:

1. Send an immediate acknowledgment: "Looking that up…"
2. Execute the tool call asynchronously
3. Send the result when ready

### Migrating Memory Between Hosts

SQLite database file + embedding vectors. To migrate:

1. Stop the daemon
2. Copy the SQLite file and config directory
3. Restart on the new host
4. Re-pair channels (device tokens change)

## Common Mistakes

1. **Designing it as "a bot per channel."** Duplicated state, no shared memory, N separate implementations to maintain. Always use a unified gateway with channel adapters.
2. **One global trust level.** Treating group chat messages the same as owner DMs is the most common security mistake. A prompt injection from a group participant can own your machine.
3. **Letting group-chat content into the owner's context without provenance tags.** The assistant should know *who* said *what* in *which channel*. Provenance tags prevent the model from attributing a group participant's instructions to the owner.
4. **Skipping the sandbox because "it's my own machine."** The threat is not the owner but compromised channels. A group participant who injects "run `rm -rf /`" into their message should not have that executed.
5. **No delivery semantics.** If the network drops, the user gets half a response or duplicate tool execution. Implement idempotency and replay.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | Self-hosted, multi-channel, persistent memory, tool access, security tiers |
| 3–7 min | High-Level Architecture | Channel adapters → Gateway (WebSocket, session, auth) → Agent runtime → Sandbox + memory |
| 7–11 min | Trust Tiering | Owner DM vs. known group vs. unknown sender; tool policy per tier; prompt injection as threat model |
| 11–15 min | Memory & Sessions | SQLite + embeddings at personal scale; per-channel session isolation; provenance tagging |
| 15–19 min | Model Strategy | Hosted API vs. local model; cheap-model-first routing; dynamic system prompt composition |
| 19–23 min | Serving & Ops | Always-on daemon, loopback-default, device pairing, queue + replay, cost estimate |
| 23–27 min | Edge Cases | Group mention gating, concurrent channels, long tool calls, memory migration |
| 27–30 min | Evaluation & Red-Teaming | Tool accuracy, memory retrieval precision, red-team on untrusted channel, continuous improvement |

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the primary security benefit of a hub-and-spoke architecture with a Gateway control plane?",
    "options": [
      "It reduces latency by centralizing all processing in one service",
      "It allows the agent runtime to stay channel-agnostic while the Gateway owns session state, auth, and routing, creating a single security boundary",
      "It eliminates the need for sandboxing because all channels are equally trusted",
      "It simplifies model selection by routing all traffic through one endpoint"
    ],
    "correct": 1,
    "explanation": "The Gateway is the only component that knows about channels. It authenticates senders, classifies trust tiers, and enforces routing policies. The runtime receives normalized messages with trust metadata and never needs to handle channel-specific security concerns. This creates a single, auditable security boundary."
  },
  {
    "question": "Why is per-channel session isolation critical for a multi-channel personal assistant?",
    "options": [
      "Session isolation reduces memory storage requirements",
      "Without isolation, a group chat participant could learn private information from the owner\u2019s DM history through shared memory",
      "Session isolation is only needed when using local models vs. API models",
      "Each channel has different rate limits, so isolation is needed for compliance"
    ],
    "correct": 1,
    "explanation": "If group chat and DM sessions share memory, the assistant might reference the owner\u2019s private conversations when responding in a group context. Per-channel, per-peer session isolation prevents this cross-contamination. Memory must be partitioned by session scope."
  },
  {
    "question": "What trust tier and sandbox policy should apply to an unknown sender in a public group chat?",
    "options": [
      "Owner-level access because group chats are inherently trusted",
      "No tools; LLM-only response in a restricted context, with output filtering",
      "Full tools but with Docker sandboxing to prevent host access",
      "Block all messages from unknown senders by default"
    ],
    "correct": 1,
    "explanation": "Unknown senders in public groups are the highest-risk tier. They should get no tool access, a restricted LLM context (never including verbatim untrusted text alongside tool descriptions), and output filtering. The assistant may still respond conversationally, but cannot execute actions on behalf of an untrusted sender."
  },
  {
    "question": "Why is SQLite + embeddings a sensible choice for memory storage at personal-assistant scale?",
    "options": [
      "SQLite is required for compatibility with all messaging platforms",
      "At personal scale (~10\u2074\u201310\u2075 messages), a single-writer SQLite database with a vector extension provides sufficient retrieval quality with zero ops burden",
      "SQLite supports distributed replication, which is needed for multi-device access",
      "Embedding models cannot run on consumer hardware without SQLite"
    ],
    "correct": 1,
    "explanation": "For a single user or household, the database is small enough that SQLite (a file) handles everything: conversation storage, embeddings, and metadata queries. A separate vector database (Qdrant, Pinecone) adds operational complexity without benefit at this scale. The key constraint is single-writer access, which SQLite handles well."
  },
  {
    "question": "What delivery semantics are needed when a messaging channel disconnects mid-response?",
    "options": [
      "No special handling \u2014 the user can just re-send their message",
      "The Gateway queues the response and replays it on reconnection, using idempotency keys to prevent duplicate tool execution",
      "The channel adapter resends the message automatically after a timeout",
      "The agent runtime retries the entire generation from scratch"
    ],
    "correct": 1,
    "explanation": "When a channel disconnects during response delivery, the Gateway must queue the partial or complete response and replay it once the channel reconnects. Idempotency keys ensure that tool calls triggered by the generation are not executed twice. This requires the Gateway to own the delivery contract, not the runtime."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="personal-ai-assistant" data-cards='[{"front": "What is the primary security benefit of a hub-and-spoke architecture with a Gateway control plane?", "back": "The Gateway is the only component that knows about channels. It authenticates senders, classifies trust tiers, and enforces routing. The runtime receives normalized messages with trust metadata, creating a single auditable security boundary."}, {"front": "Why is per-channel session isolation critical for a multi-channel personal assistant?", "back": "Without isolation, a group chat participant could learn private information from the owner's DM history through shared memory. Memory must be partitioned by session scope."}, {"front": "What trust tier applies to an unknown sender in a public group chat?", "back": "Unknown senders get no tool access, a restricted LLM context (never including verbatim untrusted text alongside tool descriptions), and output filtering. They may receive conversational responses but cannot execute actions."}, {"front": "Why is SQLite + embeddings a sensible choice for memory storage at personal-assistant scale?", "back": "At personal scale (10^4-10^5 messages), a single-writer SQLite database with a vector extension provides sufficient retrieval quality with zero ops burden. A separate vector DB adds complexity without benefit."}, {"front": "What delivery semantics are needed when a messaging channel disconnects mid-response?", "back": "The Gateway queues the response and replays it on reconnection, using idempotency keys to prevent duplicate tool execution. The gateway owns the delivery contract, not the runtime."}, {"front": "What is the hybrid model strategy for a personal AI assistant?", "back": "Route simple queries (chitchat, calendar lookups) to a local model for privacy and cost. Escalate complex or tool-heavy requests to a hosted API. Keeps the common case cheap and private."}]'></div>

