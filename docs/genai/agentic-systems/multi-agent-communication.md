---
title: "Multi-Agent Communication"
tags:
  - agentic-systems
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Multi-Agent Communication

## TL;DR

Multi-agent communication is the backbone of coordination — agents must exchange messages, share context, and resolve conflicts without human intervention. Protocols range from simple direct messaging (one agent calls another) to structured agent-to-agent (A2A) integration with capability discovery, task delegation, and status tracking. The key design dimensions are synchrony (sync vs. async), topology (point-to-point vs. broadcast vs. pub/sub), and message schema (free text vs. structured JSON vs. typed protocols). A2A is the emerging standard for inter-agent communication across organizational boundaries, providing agent cards for discovery, structured task lifecycles, and push notifications for long-running work.

**Interview key**: Design a communication protocol for a fleet of agents from different organizations that need to collaborate on a shared task — how do they discover each other, agree on message format, handle partial failures, and ensure security?

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a team of chefs cooking a big meal. One chef needs to tell another: "I need the carrots you're chopping." If they just shout across the kitchen, someone might hear wrong. So they write orders on tickets and slide them through a window. Multi-agent communication is the same: chefs (agents) need a system for passing messages — who talks to whom, what the messages look like, and what happens if a message gets lost. A good system means the soup arrives on time and nothing burns.

---

## Intuition — The Kitchen Brigade System

A professional kitchen uses a brigade system. The head chef (orchestrator) calls out orders. Each station — grill, sauté, pastry — has a specialist. Communication happens through a combination of:
- **Verbal call-outs** ("Ordering fire on table 4!" — broadcast)
- **Tickets** (written orders — point-to-point messages)
- **Pass** (the final plating area — shared memory space)

Mistranslations burn dishes. A good brigade has clear protocols: repeat back orders, confirm when a dish is ready, escalate when something goes wrong.

Multi-agent communication works the same way. Each agent is a station. The communication protocol is the brigade system — it defines who can talk to whom, what messages look like, how to confirm receipt, and what to do when a message gets lost.

```mermaid
flowchart TB
    subgraph "Communication Topologies"
        P2P["Point-to-Point<br/>Agent A → Agent B"]
        PUBSUB["Pub/Sub<br/>Agent publishes, subscribers receive"]
        BROADCAST["Broadcast<br/>One agent, all others"]
        BLACKBOARD["Blackboard<br/>Shared memory space"]
    end

    subgraph "Protocol Stack"
        L1["Layer 1: Transport<br/>HTTP, WebSocket, gRPC"]
        L2["Layer 2: Message Format<br/>JSON-RPC, Protocol Buffers"]
        L3["Layer 3: Schema<br/>Structured task definitions"]
        L4["Layer 4: Discovery<br/>Agent Cards, registries"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. Communication Topologies

| Topology | Description | Use Case |
|---|---|---|
| **Point-to-point** | Direct message from one agent to another | Supervisor delegates to worker |
| **Broadcast** | One agent sends to all others | Alert: "Rate limit reached!" |
| **Pub/Sub** | Agents subscribe to topics; publishers send to topics | "Code review complete" events |
| **Blackboard** | Shared memory space all agents read/write | Collaborative document editing |

### 2. Agent-to-Agent (A2A) Protocol

A2A is Google's open protocol for inter-agent communication. Key concepts:

**Agent Card**: Each agent publishes a JSON document at `/.well-known/agent.json` describing its identity, capabilities, skills, and authentication requirements.

```json
{
  "name": "research-agent-v2",
  "description": "Deep research agent with web search and analysis",
  "url": "https://agents.example.com/research",
  "capabilities": {
    "streaming": true,
    "push_notifications": true
  },
  "skills": [
    {
      "id": "web_research",
      "name": "Web Research",
      "description": "Search and synthesize information from the web",
      "input_schema": {
        "type": "object",
        "properties": {
          "query": {"type": "string"},
          "depth": {"type": "string", "enum": ["quick", "deep"]}
        }
      }
    }
  ],
  "authentication": {
    "schemes": [{"scheme": "bearer"}]
  }
}
```

**Task Lifecycle**: A task in A2A follows a state machine:

```mermaid
stateDiagram-v2
    [*] --> SUBMITTED: Agent sends task
    SUBMITTED --> WORKING: Agent accepts
    WORKING --> INPUT_REQUIRED: Needs more info
    INPUT_REQUIRED --> WORKING: Agent provides input
    WORKING --> COMPLETED: Task done
    WORKING --> FAILED: Error occurred
    WORKING --> CANCELED: Client cancels
    COMPLETED --> [*]
    FAILED --> [*]
    CANCELED --> [*]
```

**Communication Modes**:

| Mode | Mechanism | Best For |
|---|---|---|
| **Synchronous** | `tasks/send` — HTTP POST, wait for response | Quick tasks under 30s |
| **Streaming** | `tasks/sendSubscribe` — SSE stream | Real-time progress updates |
| **Push** | Webhook callback on completion | Long-running tasks (minutes to hours) |
| **Polling** | `tasks/get` — fetch result by task ID | When webhooks aren't available |

### 3. Message Passing in Frameworks

**LangGraph**: Agents share state through a common `StateGraph`. Nodes read/write a shared TypedDict. Communication is implicit — agents don't message each other directly; they modify shared state that downstream nodes read.

```mermaid
sequenceDiagram
    participant Supervisor
    participant Router
    participant WorkerA
    participant WorkerB

    Note over Supervisor,WorkerB: Shared State Object (TypedDict)
    Supervisor->>Router: Write routing decision to state["next"]
    Router->>WorkerA: Route to worker A
    WorkerA->>WorkerB: Write result to state["scratchpad"]["analysis"]
    WorkerB->>Supervisor: Read state["scratchpad"] and synthesize
```

**AutoGen**: Agents communicate via explicit message passing. Each agent has a `receive` method. The GroupChatManager routes messages between participants.

**CrewAI**: Tasks have explicit `context` dependencies. One task's output becomes context for the next. Communication is defined through the task graph.

### 4. Structured Message Formats

Messages in multi-agent systems should follow a consistent schema:

```json
{
  "id": "msg_abc123",
  "sender": "supervisor-agent",
  "recipient": "research-agent",
  "message_type": "task_delegation",
  "timestamp": "2026-07-17T10:30:00Z",
  "content": {
    "task_id": "task_456",
    "instruction": "Find latest papers on multi-agent communication",
    "constraints": {
      "max_tokens": 4000,
      "deadline": "2026-07-17T11:00:00Z"
    }
  },
  "metadata": {
    "trace_id": "trace_789",
    "priority": "high",
    "ttl": 300
  }
}
```

**Required fields for production**:
- **Unique message ID** — enables idempotent processing and deduplication
- **Sender/recipient** — routing and access control
- **Message type** — schema versioning and routing logic
- **Timestamp** — ordering and staleness detection
- **Correlation ID / trace ID** — observability across the agent mesh

---

## Code Implementation

### A2A Client — Task Submission with Polling

```python
import json
import time
import requests
from dataclasses import dataclass, asdict
from typing import Optional

@dataclass
class A2ATaskRequest:
    jsonrpc: str = "2.0"
    method: str = "tasks/send"
    params: dict = None
    task_id: str = ""

    def to_payload(self):
        return {
            "jsonrpc": self.jsonrpc,
            "method": self.method,
            "params": {
                "id": self.task_id,
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": self.params.get("instruction", "")}]
                }
            }
        }

class A2AClient:
    def __init__(self, agent_card_url: str):
        self.agent_card_url = agent_card_url
        self.agent_url = self._discover_agent_url()

    def _discover_agent_url(self) -> str:
        response = requests.get(f"{self.agent_card_url}/.well-known/agent.json")
        response.raise_for_status()
        card = response.json()
        return card["url"]

    def send_task(self, instruction: str, task_id: str) -> dict:
        request = A2ATaskRequest(
            params={"instruction": instruction},
            task_id=task_id
        )
        response = requests.post(
            f"{self.agent_url}/tasks/send",
            json=request.to_payload(),
            headers={"Content-Type": "application/json"}
        )
        return response.json()

    def get_task_result(self, task_id: str) -> Optional[dict]:
        response = requests.post(
            f"{self.agent_url}/tasks/get",
            json={"jsonrpc": "2.0", "method": "tasks/get", "params": {"id": task_id}}
        )
        result = response.json()
        task_state = result.get("result", {}).get("status", {}).get("state")
        if task_state == "COMPLETED":
            return result
        return None

    def submit_and_wait(self, instruction: str, task_id: str, poll_interval: float = 2.0, max_polls: int = 30) -> dict:
        self.send_task(instruction, task_id)
        for _ in range(max_polls):
            result = self.get_task_result(task_id)
            if result:
                return result
            time.sleep(poll_interval)
        raise TimeoutError(f"Task {task_id} did not complete within {max_polls * poll_interval}s")

client = A2AClient("https://research-agent.example.com")
result = client.submit_and_wait(
    instruction="Find recent papers on LLM agent communication protocols",
    task_id=f"task_{int(time.time())}"
)
print(json.dumps(result, indent=2))
```

### Message Bus — Pub/Sub Communication

```python
import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class AgentMessage:
    topic: str
    sender: str
    payload: dict
    message_id: str = ""

class MessageBus:
    def __init__(self):
        self.subscribers: dict[str, list[Callable]] = defaultdict(list)
        self.message_log: list[AgentMessage] = []

    def subscribe(self, topic: str, callback: Callable):
        self.subscribers[topic].append(callback)

    def unsubscribe(self, topic: str, callback: Callable):
        self.subscribers[topic] = [cb for cb in self.subscribers[topic] if cb != callback]

    async def publish(self, message: AgentMessage):
        self.message_log.append(message)
        if message.topic in self.subscribers:
            await asyncio.gather(
                *[cb(message) for cb in self.subscribers[message.topic]],
                return_exceptions=True
            )

    def get_messages_by_topic(self, topic: str) -> list[AgentMessage]:
        return [m for m in self.message_log if m.topic == topic]

async def code_review_agent(message: AgentMessage):
    print(f"[CodeReview] Received: {message.payload['pr_url']}")
    await asyncio.sleep(0.5)
    print(f"[CodeReview] Review complete for {message.payload['pr_url']}")

async def test_agent(message: AgentMessage):
    print(f"[TestAgent] Running tests for: {message.payload['branch']}")
    await asyncio.sleep(0.3)
    print(f"[TestAgent] Tests passed for {message.payload['branch']}")

async def main():
    bus = MessageBus()
    bus.subscribe("pr.opened", code_review_agent)
    bus.subscribe("pr.opened", test_agent)

    msg = AgentMessage(
        topic="pr.opened",
        sender="github-webhook",
        payload={"pr_url": "https://github.com/org/repo/pull/42", "branch": "feature/agents"}
    )
    await bus.publish(msg)

asyncio.run(main())
```

### Structured Message Router

```python
import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from dataclasses import dataclass, asdict

class MessageType(str, Enum):
    TASK_DELEGATION = "task_delegation"
    STATUS_UPDATE = "status_update"
    RESULT_RETURN = "result_return"
    ERROR_REPORT = "error_report"
    HEARTBEAT = "heartbeat"

@dataclass
class Envelope:
    message_id: str
    sender: str
    recipient: str
    message_type: MessageType
    timestamp: str
    payload: dict
    trace_id: str = ""
    ttl_seconds: int = 60

class MessageRouter:
    def __init__(self):
        self.handlers: dict[MessageType, list] = {}
        self.agents: dict[str, str] = {}  # agent_id -> endpoint

    def register_agent(self, agent_id: str, endpoint: str):
        self.agents[agent_id] = endpoint

    def register_handler(self, message_type: MessageType, handler):
        self.handlers.setdefault(message_type, []).append(handler)

    def create_message(self, sender: str, recipient: str, msg_type: MessageType, payload: dict) -> Envelope:
        return Envelope(
            message_id=str(uuid.uuid4()),
            sender=sender,
            recipient=recipient,
            message_type=msg_type,
            timestamp=datetime.now(timezone.utc).isoformat(),
            payload=payload,
            trace_id=str(uuid.uuid4())
        )

    async def route(self, envelope: Envelope):
        if envelope.recipient not in self.agents:
            raise ValueError(f"Unknown recipient: {envelope.recipient}")

        if envelope.message_type in self.handlers:
            for handler in self.handlers[envelope.message_type]:
                await handler(envelope)

        endpoint = self.agents[envelope.recipient]
        print(f"[Router] Routing {envelope.message_type.value} to {envelope.recipient} at {endpoint}")
        return endpoint

router = MessageRouter()
router.register_agent("research-agent", "https://research.example.com/agent")
router.register_agent("writer-agent", "https://writer.example.com/agent")

envelope = router.create_message(
    sender="supervisor",
    recipient="research-agent",
    msg_type=MessageType.TASK_DELEGATION,
    payload={"task": "Find papers on agent communication protocols"}
)
```

---

## Interview Angle

**Q: What are the trade-offs between synchronous and asynchronous communication in multi-agent systems?**

A: Synchronous (block until response) is simpler — you get the result immediately, error handling is straightforward. But it couples agents together: if the callee is slow, the caller blocks. Async decouples agents — the caller fires and forgets, then receives results via callback or polling. Async is essential for long-running tasks and loose coupling, but adds complexity: you need message persistence, idempotent processing, and a retry mechanism. Default to sync for quick subtasks (< 5s), async for everything longer.

**Q: How do you handle message loss in agent communication?**

A: Three layers: (1) at-least-once delivery — persist the message before processing, retry on failure; (2) idempotent processing — deduplicate by message ID so retries don't double-execute; (3) timeout and escalation — if no response within TTL, escalate to a fallback agent or human. A2A's idempotent task submission (same task ID returns existing result) handles this at the protocol level.

**Q: How do agents discover each other's capabilities?**

A: Two patterns. Centralized registry: agents register with a directory service (name, capabilities, endpoint). Clients query the registry. Decentralized discovery: each agent publishes an Agent Card at a well-known URL (`.well-known/agent.json`). Client agents crawl or are given agent URLs. A2A uses the latter — it's more resilient (no single point of failure) and works across organizational boundaries.

**Q: What security concerns arise with inter-agent communication?**

A: Authentication (each agent must verify the sender's identity), authorization (does the sender have permission to request this?), data in transit (encrypt all messages), data leakage (agents may expose sensitive information in messages), and replay attacks (use nonces, timestamps, and message IDs). A2A supports OAuth with DPoP binding for agent-to-agent authentication.

---

## Common Follow-Up Questions

1. **What happens if an agent sends a malformed message?**

   Schema validation at the transport layer rejects it. Return a structured error with enough detail for the sender to fix the issue (schema violation, missing field, wrong type).

2. **How do you handle broadcast storms in large agent swarms?**

   Implement topic-based filtering, rate limiting per agent, and TTL on messages. Use pub/sub with selective subscriptions rather than full broadcast. Monitor message volume per agent and throttle aggressive senders.

3. **What is the difference between A2A and MCP?**

   MCP connects agents to tools (standardized tool access). A2A connects agents to agents (task delegation, discovery, coordination). They're complementary: an agent might use MCP to call a database tool, then use A2A to delegate analysis to another agent.

4. **When should you use structured messages vs. free text?**

   Use structured messages (JSON schema) for task delegation, results, and errors — they're machine-parseable, validatable, and versionable. Use free text for brainstorming, debate, and creative tasks where structure would constrain the response.

5. **How do you version communication protocols?**

   Include a version field in every message. Support backward-compatible schema evolution (add optional fields, don't remove required ones). Run integration tests between agent versions before deploying protocol changes.

---

## Common Mistakes

- **No message ID or deduplication**: Without unique IDs, retries cause duplicate execution. A database insert runs twice. A payment is charged twice. Always include message IDs and check for duplicates before processing.
- **Tight coupling through shared state**: Agents that directly read each other's internal state create dependency chains. One agent changes its state representation, and all downstream agents break. Use message passing or blackboard patterns instead.
- **Ignoring message ordering**: Agents assume messages arrive in the order they were sent. In distributed systems, this is false. Add sequence numbers or use vector clocks for causal ordering.
- **No timeout on synchronous calls**: A synchronous call to a slow agent blocks the caller indefinitely. Always set timeouts (start with 30s) and have a fallback plan.
- **Over-relying on broadcast**: Broadcasting every message to every agent doesn't scale. Topic-based pub/sub reduces noise and allows agents to subscribe only to relevant messages.

---

## Connections

- **[A2A Deep Dive](a2a-deep-dive.md)**: Complete reference for the A2A protocol — agent cards, task lifecycle, streaming, push notifications, and security.
- **[MCP + A2A Integration](mcp-a2a-integration.md)**: How MCP (tool access) and A2A (agent communication) compose in production architectures.
- **[Multi-Agent Orchestration](multi-agent-orchestration.md)**: The orchestration layer that uses communication protocols to coordinate agents. Communication is the transport; orchestration is the logic.
- **[Multi-Agent Patterns](multi-agent-patterns.md)**: Communication topologies vary by pattern — debate uses broadcast, supervisor uses point-to-point, blackboard uses shared memory.
- **[Shared Memory and Consensus](shared-memory-consensus.md)**: Alternative to message passing — agents communicate through a shared memory space with consensus protocols for consistency.
- **[Agent Safety Guardrails](agent-safety-guardrails.md)**: Communication-level safety — message filtering, rate limiting, and content inspection for inter-agent messages.

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "What is the primary purpose of an Agent Card in A2A?",
        "options": [
            "To authenticate the agent with OAuth tokens",
            "To describe the agent&#39;s capabilities, skills, and endpoint for discovery",
            "To store task execution history",
            "To define rate limits for the agent"
        ],
        "correct": 1,
        "explanation": "An Agent Card is a JSON document at /.well-known/agent.json that describes what an agent can do — its name, skills, capabilities, endpoint URL, and authentication schemes. It enables capability discovery so client agents can find the right remote agent for a task."
    },
    {
        "question": "Which communication topology is most appropriate for an agent that needs to alert all other agents of a system-wide event like a rate limit breach?",
        "options": [
            "Point-to-point",
            "Blackboard",
            "Broadcast",
            "Sequential pipeline"
        ],
        "correct": 2,
        "explanation": "Broadcast sends a message from one agent to all others simultaneously. This is the right pattern for system-wide alerts (rate limits, shutdown, configuration changes) where every agent needs to know immediately. Pub/sub with a &#39;system.alerts&#39; topic is a more scalable alternative."
    },
    {
        "question": "What problem does message deduplication solve in agent communication?",
        "options": [
            "It reduces network bandwidth",
            "It prevents duplicate processing when messages are retried due to network failures",
            "It compresses message payloads",
            "It speeds up message routing"
        ],
        "correct": 1,
        "explanation": "When a message is sent over an unreliable network, the sender may retry if no acknowledgment is received. Without deduplication, the receiver processes the same message multiple times — potentially causing duplicate charges, duplicate database inserts, or duplicate API calls. Unique message IDs enable idempotent processing."
    },
    {
        "question": "In A2A, what should you use for a task that takes 30 minutes to complete?",
        "options": [
            "Synchronous tasks/send with a long timeout",
            "Push notifications with webhook callbacks",
            "SSE streaming via tasks/sendSubscribe",
            "Polling tasks/get every 100ms"
        ],
        "correct": 1,
        "explanation": "For very long tasks, push notifications are ideal. The client registers a webhook URL and disconnects. The agent calls the webhook when done, and the client can then fetch results. SSE streaming is for real-time progress over minutes. Synchronous calls are for quick tasks under ~30 seconds."
    },
    {
        "question": "What is the key difference between A2A and MCP?",
        "options": [
            "A2A connects agents to tools; MCP connects agents to agents",
            "MCP connects agents to tools; A2A connects agents to agents",
            "A2A is for local communication; MCP is for remote communication",
            "There is no difference — A2A and MCP are the same protocol"
        ],
        "correct": 1,
        "explanation": "MCP (Model Context Protocol) standardizes how agents connect to external tools and data sources. A2A (Agent-to-Agent) standardizes how agents discover and delegate tasks to each other. They solve different problems and are complementary — an agent uses MCP for tool access and A2A for inter-agent coordination."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="multi-agent-communication" data-cards='[
    {"front": "What is an Agent Card in A2A?", "back": "A JSON document at /.well-known/agent.json describing the agent&#39;s identity, capabilities, skills, and authentication. Enables dynamic discovery."},
    {"front": "What are the four communication topologies for multi-agent systems?", "back": "Point-to-point (direct message), Broadcast (one-to-all), Pub/Sub (topic-based), Blackboard (shared memory)."},
    {"front": "What are the three layers of message loss prevention?", "back": "At-least-once delivery (persist before processing), Idempotent processing (deduplicate by message ID), Timeout and escalation (fallback on failure)."},
    {"front": "When should you use synchronous vs. async communication?", "back": "Sync for quick subtasks under 5s with simple error handling. Async for long-running tasks, loose coupling, and cross-org communication."},
    {"front": "What fields are required in a production message envelope?", "back": "Unique message ID, sender, recipient, message type, timestamp, correlation/trace ID, TTL."},
    {"front": "How do agents discover each other?", "back": "Centralized registry (directory service) or decentralized (Agent Card at well-known URL). A2A uses decentralized discovery for cross-org resilience."}
]'></div>
