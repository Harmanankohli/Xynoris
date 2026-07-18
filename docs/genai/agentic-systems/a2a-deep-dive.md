---
title: "A2A Protocol Deep Dive"
tags:
  - genai
  - agentic-systems
  - a2a
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# A2A Protocol Deep Dive

## TL;DR

A2A is the HTTP of the agent world — an open standard that lets independently deployed agents discover each other, negotiate capabilities, delegate tasks, and exchange results across frameworks and organizations. It builds on JSON-RPC 2.0 over HTTP, defining a task lifecycle, Agent Cards for capability discovery, streaming via SSE, and push notifications. Where MCP connects LLMs to tools, A2A connects agents to agents.

**Interview key**: A2A solves interoperability between autonomous agents built on different frameworks. Understand the Agent Card, the task state machine, and the streaming model, and you understand the protocol's core.

???+ eli5 "🧸 Explain Like I'm 5"
    A2A is like a common language that lets robot helpers from different companies talk to each other. Imagine every robot speaks its own dialect — one speaks French, one Spanish — and they can't work together. A2A is like English: every agent publishes a "business card" (Agent Card) saying what it can do, another agent reads the card and sends it a task, and it gets status updates as the work progresses. Suddenly robots built by different teams can collaborate.

---

## Intuition — The International Shipping Analogy

Imagine you run a logistics company. You need to ship packages through multiple carriers — FedEx, DHL, local couriers. Without standards, every carrier has its own forms, tracking numbers, and handoff protocols. You spend more time on logistics than on actual shipping.

A2A is the Universal Postal Union for agents. Every agent publishes a card (like a business card) describing what it can do. A client agent finds the right remote agent, hands off a task (like a shipping order), and gets real-time tracking updates. The agents don't need to share code, frameworks, or even programming languages — they just speak A2A.

Before A2A, inter-agent communication was framework-specific. LangChain agents could only talk to LangChain agents. CrewAI agents only talked to CrewAI. A2A is the interoperability layer that breaks these silos.

---

## How It Works

### 1. Architecture — Client Agent ↔ Remote Agent

A2A defines two roles:
- **Client Agent**: Initiates tasks (the requester, the orchestrator)
- **Remote Agent**: Executes tasks (the worker, the specialist)

These roles are per-interaction, not per-agent. An agent can be a client in one conversation and a remote in another.

```mermaid
flowchart LR
    subgraph "Client Agent"
        CA[Agent Runtime]
        CC[Capability Discovery]
    end

    subgraph "Remote Agent"
        RA[A2A Server]
        RS["Skills & Tools"]
        RT[Task Manager]
    end

    CC -->|"GET /.well-known/agent.json"| RA
    CA -->|"tasks/send"| RT
    RT --> RS
    RS -->|"Task Result"| CA

    style CA fill:#e1f5fe
    style RA fill:#fff3e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 2. Wire Protocol — JSON-RPC 2.0 over HTTP

A2A uses JSON-RPC 2.0 as its message format, carried over HTTP(S). This is deliberate: JSON-RPC is simple, well-understood, and language-agnostic. Every major language has JSON-RPC libraries.

```mermaid
sequenceDiagram
    participant Client as Client Agent
    participant Server as Remote Agent

    Note over Client,Server: Discovery Phase
    Client->>Server: GET /.well-known/agent.json
    Server-->>Client: Agent Card (capabilities, skills)

    Note over Client,Server: Task Delegation
    Client->>Server: POST / (JSON-RPC: tasks/send)
    Server-->>Client: JSON-RPC Response (task ID, status)

    Note over Client,Server: Polling / Streaming
    Client->>Server: POST / (JSON-RPC: tasks/get)
    Server-->>Client: JSON-RPC Response (task state, artifacts)

    Note over Client,Server: Completion
    Server-->>Client: Task status: completed
    Client->>Server: tasks/get (fetch final artifacts)
```

### 3. Sessions — Stateless with Optional State

A2A is fundamentally stateless: each request carries everything needed to process it. But tasks provide a lightweight session mechanism via `task IDs`. A client can submit a task, poll for status, and retrieve results over multiple requests — all keyed by the same task ID.

---

## Agent Cards — The Discovery Layer

An Agent Card is a JSON document served at `/.well-known/agent.json` that describes what an agent can do. It's the agent's resume — before a client can delegate work, it needs to know what the remote agent is capable of.

### Full Schema

```json
{
  "name": "travel-planner-agent",
  "description": "Plans multi-city itineraries with flight, hotel, and activity bookings",
  "url": "https://travel-agent.example.com/a2a",
  "version": "1.0.0",
  "provider": {
    "organization": "TravelCo",
    "url": "https://travelco.example.com"
  },
  "capabilities": {
    "streaming": true,
    "pushNotifications": true,
    "stateTransitionHistory": true
  },
  "skills": [
    {
      "id": "plan-itinerary",
      "name": "Itinerary Planning",
      "description": "Creates a day-by-day travel itinerary for multi-city trips",
      "tags": ["travel", "planning", "itinerary"],
      "examples": [
        "Plan a 7-day trip to Japan covering Tokyo, Kyoto, and Osaka"
      ]
    },
    {
      "id": "book-flights",
      "name": "Flight Booking",
      "description": "Searches and books flights between cities",
      "tags": ["flights", "booking", "travel"]
    }
  ],
  "authentication": {
    "schemes": ["Bearer"],
    "credentials": "Requires API key in Authorization header"
  },
  "defaultInputModes": ["text/plain", "application/json"],
  "defaultOutputModes": ["text/plain", "application/json"]
}
```

### Key Fields Explained

| Field | Purpose |
|---|---|
| `name` | Human-readable identifier for the agent |
| `description` | What the agent does — used for semantic matching |
| `url` | The A2A endpoint for JSON-RPC calls |
| `capabilities` | What A2A features this agent supports (streaming, push, etc.) |
| `skills` | Granular capabilities with IDs, descriptions, and examples |
| `authentication` | How to authenticate with this agent |
| `defaultInputModes` / `defaultOutputModes` | MIME types this agent accepts/produces |

### Discovery Patterns

```mermaid
flowchart TD
    A[Agent Discovery] --> B{Strategy?}
    B -->|Well-Known URL| C["GET /.well-known/agent.json"]
    B -->|Central Registry| D["Query registry by capability/tags"]
    B -->|DNS-Based| E["SRV record lookup for _a2a._tcp"]

    C --> F[Parse Agent Card]
    D --> F
    E --> F
    F --> G["Cache & Validate"]
    G --> H[Delegate Task]

    style A fill:#e8f5e9
    style H fill:#fff3e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

- **Well-known URL**: Simplest approach. Hit the agent's domain at `/.well-known/agent.json`. Works for known agent endpoints.
- **Centralized registry**: A marketplace or registry where agents publish their cards. Clients search by capability, tags, or domain. Think "app store for agents."
- **DNS-based**: Use DNS SRV records to discover A2A endpoints for a domain. Good for enterprise environments with DNS infrastructure.

---

## Task Lifecycle Management

Tasks are the core abstraction in A2A. A task represents a unit of work delegated from a client to a remote agent. Every task has a lifecycle governed by a state machine.

### State Machine

```mermaid
stateDiagram-v2
    [*] --> submitted: tasks/send
    submitted --> working: Agent starts processing
    working --> completed: Task finished successfully
    working --> failed: Task encountered an error
    working --> canceled: Client requested cancellation
    working --> input_required: Agent needs more info
    input_required --> working: Client provides input
    input_required --> canceled: Client abandons task

    completed --> [*]
    failed --> [*]
    canceled --> [*]
```

### Valid State Transitions

| From | To | Trigger |
|---|---|---|
| `submitted` | `working` | Agent begins processing |
| `working` | `completed` | Task finishes successfully |
| `working` | `failed` | Unrecoverable error |
| `working` | `canceled` | Client sends cancellation |
| `working` | `input-required` | Agent needs clarification |
| `input-required` | `working` | Client provides requested input |
| `input-required` | `canceled` | Client abandons the task |

### Task Object

```json
{
  "id": "task-abc-123",
  "sessionId": "session-xyz-789",
  "status": {
    "state": "working",
    "message": {
      "role": "agent",
      "parts": [{"type": "text", "text": "Searching for flights..."}]
    },
    "timestamp": "2026-07-01T10:30:00Z"
  },
  "history": [
    {
      "role": "user",
      "parts": [{"type": "text", "text": "Find flights from SFO to NRT on July 15"}]
    }
  ],
  "artifacts": [],
  "metadata": {}
}
```

### Key Properties

- **Idempotency**: Sending the same `tasks/send` with the same `id` is idempotent — the agent returns the existing task rather than creating a duplicate.
- **Task history**: The `history` array records all messages exchanged, providing an audit trail.
- **Session grouping**: The optional `sessionId` groups related tasks (e.g., a multi-turn travel planning conversation).

---

## Communication Patterns

A2A supports three communication patterns, each suited to different latency and scale requirements.

### 1. Synchronous — `tasks/send`

The simplest pattern. The client sends a request and blocks until the agent responds.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server

    C->>S: tasks/send {message: "Book a flight"}
    Note over S: Processing...
    S-->>C: {status: "completed", artifacts: [...]}
```

Best for: Quick tasks (< 30s), simple request-response flows.

### 2. Streaming — `tasks/sendSubscribe`

The client opens an SSE (Server-Sent Events) connection and receives real-time updates as the task progresses.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server

    C->>S: tasks/sendSubscribe {message: "Plan trip"}
    S-->>C: SSE: status → "working"
    S-->>C: SSE: artifact (partial itinerary)
    S-->>C: SSE: artifact (updated itinerary)
    S-->>C: SSE: status → "completed"
```

SSE events include:
- `TaskStatusUpdateEvent`: State transitions and status messages
- `TaskArtifactUpdateEvent`: Streaming artifacts (partial results)

Best for: Long-running tasks, progress feedback, streaming LLM outputs.

### 3. Push Notifications — Async with Webhooks

For very long tasks, the client registers a webhook URL. The agent calls the webhook when the task completes.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    participant W as Webhook

    C->>S: tasks/send {message: "Research topic"}
    S-->>C: {status: "submitted", id: "task-123"}
    Note over C,S: Client disconnects, agent works in background
    S->>W: POST webhook {taskId: "task-123", status: "completed"}
    C->>S: tasks/get {id: "task-123"}
    S-->>C: {status: "completed", artifacts: [...]}
```

Push notifications include JWKS (JSON Web Key Set) verification to ensure authenticity.

Best for: Tasks that take minutes/hours, mobile clients, unreliable connections.

---

## Message & Part Model

Messages in A2A consist of **Parts** — typed content blocks that can carry text, files, or structured data.

### Part Types

| Type | MIME | Use Case |
|---|---|---|
| `TextPart` | `text/plain` | Natural language text, LLM outputs |
| `FilePart` | Any | Binary files, images, PDFs |
| `DataPart` | `application/json` | Structured data, JSON payloads |

### Multi-Part Messages

A single message can contain multiple parts, enabling rich multi-modal communication:

```json
{
  "role": "user",
  "parts": [
    {
      "type": "text",
      "text": "Analyze this invoice and extract the totals."
    },
    {
      "type": "file",
      "file": {
        "name": "invoice.pdf",
        "mimeType": "application/pdf",
        "bytes": "base64-encoded-content..."
      }
    }
  ]
}
```

This model parallels how modern APIs handle multipart requests — a single logical message can carry text instructions alongside binary attachments and structured metadata.

---

## Artifacts

Artifacts are named outputs produced by a remote agent during task execution. Unlike status messages (which convey progress), artifacts contain the actual deliverables.

### Artifact Structure

```json
{
  "name": "itinerary",
  "description": "7-day Japan travel itinerary",
  "parts": [
    {
      "type": "text",
      "text": "Day 1: Arrive Tokyo..."
    }
  ],
  "index": 0,
  "append": false,
  "lastChunk": true
}
```

### Streaming Artifacts

When streaming, artifacts can arrive incrementally:

- **`append: true`**: New parts are appended to the existing artifact (growing a document)
- **`append: false`**: Each update replaces the previous artifact (snapshot model)
- **`lastChunk: true`**: Signals the final chunk — the artifact is complete

A task can produce multiple artifacts (e.g., a flight booking artifact + a hotel booking artifact).

---

## Enterprise Patterns

### Agent Registries & Marketplaces

```mermaid
flowchart TD
    A[Agent Registry] --> B[Travel Agents]
    A --> C[Code Review Agents]
    A --> D[Data Analysis Agents]

    B --> B1[Flight Planner]
    B --> B2[Hotel Booker]
    B --> B3[Itinerary Builder]

    C --> C1[Security Scanner]
    C --> C2[Style Checker]

    D --> D1[SQL Analyst]
    D --> D2[Chart Generator]

    style A fill:#e8eaf6

linkStyle default stroke:#888,stroke-width:1.5px;
```

Enterprises deploy agent registries where internal agents publish their Agent Cards. Client agents query the registry by capability, domain, or SLA requirements before delegating tasks.

### Cross-Org Trust

For multi-organization agent communication:
- **mTLS**: Mutual TLS for agent-to-agent authentication
- **OAuth 2.0**: Token-based access with scoped permissions
- **Federated identity**: Agents present credentials from their home org

### Agent-to-Agent Task Handoff

```mermaid
sequenceDiagram
    participant C as Client Agent
    participant A as Agent Alpha
    participant B as Agent Beta
    participant R as Agent Gamma

    C->>A: tasks/send: Research topic
    A-->>C: Accepted (working)
    A->>B: tasks/send: Find sources
    B-->>A: Relevant sources
    A->>R: tasks/send: Verify facts
    R-->>A: Fact-check report
    A-->>C: Task result: completed
    C->>A: tasks/get: Fetch artifacts
    A-->>C: Final research document
```

### Multi-Party Delegation Chains

```mermaid
flowchart LR
    A[Orchestrator Agent] --> B[Research Agent]
    A --> C[Writing Agent]
    B --> D[Web Search Agent]
    B --> E[Database Agent]
    C --> F[Grammar Check Agent]

    style A fill:#e1f5fe
    style D fill:#fff3e0
    style E fill:#fff3e0
    style F fill:#fff3e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

Agents can delegate sub-tasks to other agents, creating chains. Each hop uses A2A, and the task ID propagates through the chain for traceability.

### SLA Management

Agent Cards can express SLA hints (latency, throughput, cost) that clients use for routing decisions — choosing between multiple agents that offer the same skill based on reliability and performance.

---

## Error Handling

### JSON-RPC Error Responses

A2A uses standard JSON-RPC error codes:

| Code | Meaning | When |
|---|---|---|
| `-32700` | Parse error | Malformed JSON |
| `-32600` | Invalid request | Missing required fields |
| `-32601` | Method not found | Unknown JSON-RPC method |
| `-32602` | Invalid params | Bad parameter types/values |
| `-32603` | Internal error | Server-side failure |

### Graceful Degradation

```python
# Pattern: partial results on failure
{
    "id": "task-123",
    "status": {
        "state": "failed",
        "message": {
            "role": "agent",
            "parts": [{"type": "text", "text": "Flight search failed; hotel results partial."}]
        }
    },
    "artifacts": [
        {
            "name": "hotel-results",
            "parts": [{"type": "data", "data": {"hotels": [...]}}]
        }
    ]
}
```

Even on failure, artifacts may contain partial results. Clients should check for artifacts regardless of final status.

### Task Cancellation

Clients can cancel in-progress tasks via `tasks/cancel`. The agent should:
1. Stop processing as soon as possible
2. Transition to `canceled` state
3. Release any held resources

Cancellation is best-effort — the agent may complete before the cancellation arrives.

---

## A2A vs Alternatives

| Dimension | A2A | REST APIs | Message Queues | gRPC |
|---|---|---|---|---|
| **Discovery** | Agent Cards (standardized) | OpenAPI/Swagger | Manual config | Proto files |
| **Async support** | Native (SSE + push) | Polling only | Native | Streaming |
| **Multi-modal** | Parts model (text, file, data) | Request body | Raw bytes | Proto messages |
| **State mgmt** | Task lifecycle built-in | Stateless by design | Queue semantics | Stateless |
| **Interoperability** | Language/framework agnostic | Language agnostic | Broker-dependent | Proto-dependent |
| **Agent semantics** | Purpose-built for agent delegation | Generic HTTP | Generic messaging | Generic RPC |
| **Streaming** | SSE with artifact events | WebSockets / SSE | Consumer streams | Bidirectional |

**When to use A2A**: Agent-to-agent delegation, cross-organization agent collaboration, multi-agent orchestration where agents are independently deployed.

**When to use alternatives**: Simple API calls (REST), high-throughput event streaming (Kafka), strict schema contracts (gRPC).

---

## Code Implementation

### A2A Server with FastAPI

```python
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI()

# --- Agent Card ---

AGENT_CARD = {
    "name": "research-agent",
    "description": "Performs web research and returns summarized findings",
    "url": "https://research.example.com/a2a",
    "version": "1.0.0",
    "provider": {
        "organization": "ResearchCo",
        "url": "https://research.example.com",
    },
    "capabilities": {
        "streaming": True,
        "pushNotifications": False,
        "stateTransitionHistory": True,
    },
    "skills": [
        {
            "id": "web-research",
            "name": "Web Research",
            "description": "Searches the web and summarizes findings on a topic",
            "tags": ["research", "search", "summarization"],
            "examples": ["Research the latest advances in quantum computing"],
        }
    ],
    "authentication": {"schemes": ["Bearer"]},
    "defaultInputModes": ["text/plain"],
    "defaultOutputModes": ["text/plain", "application/json"],
}


@app.get("/.well-known/agent.json")
async def get_agent_card():
    return JSONResponse(content=AGENT_CARD)


# --- Task State Machine ---

class TaskState(str, Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    INPUT_REQUIRED = "input-required"


VALID_TRANSITIONS = {
    TaskState.SUBMITTED: {TaskState.WORKING},
    TaskState.WORKING: {
        TaskState.COMPLETED,
        TaskState.FAILED,
        TaskState.CANCELED,
        TaskState.INPUT_REQUIRED,
    },
    TaskState.INPUT_REQUIRED: {TaskState.WORKING, TaskState.CANCELED},
}


def can_transition(current: TaskState, target: TaskState) -> bool:
    return target in VALID_TRANSITIONS.get(current, set())


class TaskStatus(BaseModel):
    state: TaskState
    message: dict[str, Any] | None = None
    timestamp: str


class Task(BaseModel):
    id: str
    session_id: str | None = None
    status: TaskStatus
    history: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}


# In-memory task store (use a database in production)
tasks: dict[str, Task] = {}


# --- JSON-RPC Handler ---

def make_response(request_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def make_error(request_id: Any, code: int, message: str) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


async def handle_tasks_send(params: dict, request_id: Any) -> dict:
    task_id = params.get("id", str(uuid.uuid4()))
    message = params.get("message", {})
    session_id = params.get("sessionId")

    if task_id in tasks:
        # Idempotent: return existing task
        return make_response(request_id, tasks[task_id].model_dump())

    task = Task(
        id=task_id,
        session_id=session_id,
        status=TaskStatus(
            state=TaskState.SUBMITTED,
            timestamp=datetime.now(timezone.utc).isoformat(),
        ),
        history=[message] if message else [],
    )
    tasks[task_id] = task

    # Transition to working
    task.status = TaskStatus(
        state=TaskState.WORKING,
        message={"role": "agent", "parts": [{"type": "text", "text": "Processing..."}]},
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    # Simulate work and complete
    task.artifacts.append(
        {
            "name": "research-result",
            "parts": [
                {"type": "text", "text": "Here are the research findings on your topic..."}
            ],
            "index": 0,
            "lastChunk": True,
        }
    )
    task.status = TaskStatus(
        state=TaskState.COMPLETED,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    return make_response(request_id, task.model_dump())


async def handle_tasks_get(params: dict, request_id: Any) -> dict:
    task_id = params.get("id")
    if task_id not in tasks:
        return make_error(request_id, -32602, f"Task not found: {task_id}")
    return make_response(request_id, tasks[task_id].model_dump())


async def handle_tasks_cancel(params: dict, request_id: Any) -> dict:
    task_id = params.get("id")
    if task_id not in tasks:
        return make_error(request_id, -32602, f"Task not found: {task_id}")

    task = tasks[task_id]
    if not can_transition(task.status.state, TaskState.CANCELED):
        return make_error(request_id, -32603, f"Cannot cancel task in state: {task.status.state}")

    task.status = TaskStatus(
        state=TaskState.CANCELED,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    return make_response(request_id, task.model_dump())


@app.post("/a2a")
async def a2a_endpoint(request: Request):
    body = await request.json()
    method = body.get("method")
    params = body.get("params", {})
    request_id = body.get("id")

    if method == "tasks/send":
        return await handle_tasks_send(params, request_id)
    elif method == "tasks/get":
        return await handle_tasks_get(params, request_id)
    elif method == "tasks/cancel":
        return await handle_tasks_cancel(params, request_id)
    elif method == "tasks/sendSubscribe":
        return await handle_send_subscribe(params, request_id)
    else:
        return JSONResponse(
            content=make_error(request_id, -32601, f"Method not found: {method}")
        )


# --- SSE Streaming ---

async def handle_send_subscribe(params: dict, request_id: Any):
    task_id = params.get("id", str(uuid.uuid4()))
    message = params.get("message", {})

    async def event_stream():
        # Working status
        yield f"data: {TaskStatus(state=TaskState.WORKING, message={'role': 'agent', 'parts': [{'type': 'text', 'text': 'Researching...'}]}, timestamp=datetime.now(timezone.utc).isoformat()).model_dump_json()}\n\n"

        # Streaming artifact
        yield f'data: {{"name": "research-result", "parts": [{{"type": "text", "text": "Partial finding 1..."}}], "index": 0, "append": false, "lastChunk": false}}\n\n'

        yield f'data: {{"name": "research-result", "parts": [{{"type": "text", "text": "Additional finding 2..."}}], "index": 0, "append": true, "lastChunk": true}}\n\n'

        # Completed status
        yield f"data: {TaskStatus(state=TaskState.COMPLETED, timestamp=datetime.now(timezone.utc).isoformat()).model_dump_json()}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
```

### A2A Client

```python
import json
import httpx


class A2AClient:
    def __init__(self, base_url: str, auth_token: str | None = None):
        self.base_url = base_url
        self.headers = {"Content-Type": "application/json"}
        if auth_token:
            self.headers["Authorization"] = f"Bearer {auth_token}"

    async def discover(self) -> dict:
        """Fetch the Agent Card from the remote agent."""
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"{self.base_url}/.well-known/agent.json",
                headers=self.headers,
            )
            resp.raise_for_status()
            return resp.json()

    async def send_task(self, message: str, task_id: str | None = None) -> dict:
        """Send a task synchronously via tasks/send."""
        payload = {
            "jsonrpc": "2.0",
            "id": task_id or "req-1",
            "method": "tasks/send",
            "params": {
                "id": task_id,
                "message": {"role": "user", "parts": [{"type": "text", "text": message}]},
            },
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                self.base_url, json=payload, headers=self.headers
            )
            resp.raise_for_status()
            return resp.json()

    async def get_task(self, task_id: str) -> dict:
        """Poll for task status via tasks/get."""
        payload = {
            "jsonrpc": "2.0",
            "id": f"get-{task_id}",
            "method": "tasks/get",
            "params": {"id": task_id},
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                self.base_url, json=payload, headers=self.headers
            )
            resp.raise_for_status()
            return resp.json()

    async def cancel_task(self, task_id: str) -> dict:
        """Cancel an in-progress task."""
        payload = {
            "jsonrpc": "2.0",
            "id": f"cancel-{task_id}",
            "method": "tasks/cancel",
            "params": {"id": task_id},
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                self.base_url, json=payload, headers=self.headers
            )
            resp.raise_for_status()
            return resp.json()

    async def subscribe_stream(self, message: str):
        """Subscribe to SSE streaming updates for a task."""
        payload = {
            "jsonrpc": "2.0",
            "id": "stream-1",
            "method": "tasks/sendSubscribe",
            "params": {
                "message": {"role": "user", "parts": [{"type": "text", "text": message}]},
            },
        }
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST", self.base_url, json=payload, headers=self.headers
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        event_data = json.loads(line[6:])
                        yield event_data


# --- Usage ---

async def main():
    client = A2AClient("https://research.example.com/a2a", auth_token="sk-xxx")

    # 1. Discover capabilities
    card = await client.discover()
    print(f"Agent: {card['name']} — Skills: {[s['name'] for s in card['skills']]}")

    # 2. Send a task
    result = await client.send_task("Research quantum computing advances in 2026")
    task = result.get("result", {})
    print(f"Task {task['id']}: {task['status']['state']}")

    # 3. Stream a task
    async for event in client.subscribe_stream("Summarize A2A protocol"):
        print(f"Event: {event}")
```

---

## Interview Angle

**Q1: What problem does A2A solve that REST APIs don't?**
A: REST APIs are generic HTTP interfaces. A2A adds agent-specific semantics: capability discovery via Agent Cards, a standardized task lifecycle with state machines, streaming with artifact semantics, and push notifications with security. It's the difference between "any HTTP endpoint" and "a standardized agent communication protocol."

**Q2: How does A2A handle long-running tasks?**
A: Three patterns: (1) Synchronous polling via `tasks/get` for moderate tasks. (2) SSE streaming via `tasks/sendSubscribe` for real-time progress. (3) Push notifications via webhooks for very long tasks where the client may disconnect. All three use the same task state machine underneath.

**Q3: How do A2A and MCP relate?**
A: They're complementary. MCP connects agents to tools (local capability augmentation). A2A connects agents to agents (remote delegation). An agent uses MCP to access databases and APIs, and uses A2A to delegate sub-tasks to other specialized agents. An orchestrator agent might use MCP for its own tools and A2A to coordinate with peer agents.

**Q4: What guarantees does A2A provide for task execution?**
A: A2A guarantees at-most-once delivery (idempotent task submission), state consistency (valid transitions only), and artifact integrity (lastChunk signals completion). It does NOT guarantee execution time, success, or exactly-once semantics across failures — those are agent-level concerns.

**Q5: How would you implement cross-organization agent trust in A2A?**
A: Agent Cards declare authentication schemes. For cross-org trust: (1) mTLS for mutual authentication at the transport layer. (2) OAuth 2.0 tokens with scoped permissions for authorization. (3) JWKS verification for push notification authenticity. (4) Agent registries act as trust brokers, validating agent identity before listing.

---

## Common Follow-Up Questions

1. **Can an agent refuse a task?**

   Yes. If the agent can't handle the request (wrong domain, overloaded, unauthorized), it returns a JSON-RPC error or transitions the task to `failed` with a descriptive status message.

2. **How does A2A handle multi-turn conversations?**

   Via the `sessionId` field. Multiple tasks can share a session ID, allowing the agent to maintain conversation context. The `input-required` state enables back-and-forth within a single task.

3. **What about rate limiting and backpressure?**

   Not defined by the protocol. Agents implement their own rate limiting and can reject requests with HTTP 429 or JSON-RPC errors. Agent Cards could include rate limit hints in metadata.

4. **How are Agent Cards secured?**

   Cards are public by design (discovery). But they should be served over HTTPS, and sensitive metadata (pricing, internal endpoints) should be omitted. Authentication details go in the `authentication` field, not in the card content.

5. **Can tasks have dependencies?**

   Not natively. A client agent orchestrates dependencies by creating multiple tasks and managing their ordering. The orchestration logic lives in the client, not in the protocol.

---

## Common Mistakes

- **Treating A2A as a replacement for MCP**: A2A and MCP solve different problems. A2A is agent-to-agent delegation; MCP is agent-to-tool integration. Using A2A to call a database is overengineering — use MCP for that.

- **No Agent Card caching**: Fetching the Agent Card on every request adds latency and load. Cache the card with appropriate TTL (hours to days, depending on how often capabilities change).

- **Ignoring the `input-required` state**: Many implementations treat tasks as fire-and-forget. The `input-required` state is critical for interactive workflows — the agent asks a clarifying question, the client responds, the agent continues.

- **Synchronous-only thinking**: Defaulting to `tasks/send` for everything. Long-running tasks should use SSE or push notifications. Synchronous blocking wastes resources and creates timeout issues.

- **Missing idempotency**: Not implementing idempotent task submission. If a client retries due to a network timeout, the agent should return the existing task, not create a duplicate.

---

## Connections

- **[Multi-Agent Orchestration](multi-agent-orchestration.md)**: A2A is the transport layer that enables multi-agent systems. Orchestration patterns (hierarchical, swarm, pipeline) use A2A for inter-agent communication.
- **[Agent Architectures](agent-architectures.md)**: Different agent architectures (ReAct, plan-and-execute, multi-agent) leverage A2A differently for delegation and coordination.
- **[MCP Deep Dive](mcp-deep-dive.md)**: MCP handles tool integration within an agent; A2A handles communication between agents. They're complementary layers.
- **[MCP + A2A Integration](mcp-a2a-integration.md)**: Patterns for combining both protocols — agents use MCP locally and A2A for remote delegation.
- **[Streaming Architecture](../production-patterns/streaming-architecture.md)**: A2A's SSE streaming model connects to broader streaming patterns for real-time AI systems.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary purpose of an Agent Card in A2A?", "options": ["To authenticate the agent with OAuth tokens", "To describe the agent&#39;s capabilities, skills, and endpoint for discovery", "To store task execution history", "To define rate limits for the agent"], "correct": 1, "explanation": "An Agent Card is a JSON document at /.well-known/agent.json that describes what an agent can do — its name, skills, capabilities, endpoint URL, and authentication schemes. It enables capability discovery so client agents can find the right remote agent for a task."}, {"question": "Which A2A communication pattern is best for a task that takes 30 minutes to complete?", "options": ["Synchronous tasks/send with a long timeout", "SSE streaming via tasks/sendSubscribe", "Push notifications with webhook callbacks", "Polling tasks/get every 100ms"], "correct": 2, "explanation": "For very long tasks, push notifications are ideal. The client registers a webhook URL and disconnects. The agent calls the webhook when done, and the client can then fetch results via tasks/get. SSE streaming is for real-time progress over minutes, and synchronous calls are for quick tasks under ~30 seconds."}, {"question": "What happens if you send tasks/send with the same task ID twice?", "options": ["A duplicate task is created", "The agent returns an error", "The agent returns the existing task (idempotent behavior)", "The original task is overwritten"], "correct": 2, "explanation": "A2A task submission is idempotent. Sending the same task ID returns the existing task rather than creating a duplicate. This is critical for reliability — clients can safely retry on network timeouts without worrying about duplicate work."}, {"question": "How do A2A and MCP complement each other?", "options": ["They are competing protocols — choose one", "MCP handles agent-to-tool integration; A2A handles agent-to-agent delegation", "A2A is the successor to MCP", "MCP handles agent-to-agent communication; A2A handles agent-to-tool integration"], "correct": 1, "explanation": "MCP and A2A operate at different layers. MCP connects agents to tools (databases, APIs, filesystems). A2A connects agents to agents, enabling task delegation and coordination across independently deployed agents. They work together: an agent uses MCP for its own tools and A2A to communicate with other agents."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="a2a-deep-dive" data-cards='[{"front": "What problem does A2A solve?", "back": "Interoperability between agents built on different frameworks — allowing independently deployed agents to discover each other, delegate tasks, and exchange results across organizational boundaries."}, {"front": "What is an Agent Card in A2A?", "back": "A JSON document at /.well-known/agent.json that describes an agent's capabilities, skills, endpoint URL, authentication schemes, and supported MIME types. It is the discovery layer that lets client agents find the right remote agent."}, {"front": "What wire protocol does A2A use?", "back": "JSON-RPC 2.0 over HTTP, chosen for its simplicity, broad language support, and well-understood semantics."}, {"front": "What are the three A2A communication patterns?", "back": "Synchronous via tasks/send for quick tasks, SSE streaming via tasks/sendSubscribe for real-time progress, and push notifications via webhooks for long-running tasks where the client may disconnect."}, {"front": "What states can an A2A task be in?", "back": "submitted, working, completed, failed, canceled, and input-required. The input-required state enables back-and-forth within a single task."}, {"front": "How does A2A guarantee task idempotency?", "back": "Sending tasks/send with the same task ID returns the existing task rather than creating a duplicate, allowing safe retries on network timeouts."}, {"front": "What are the three part types in A2A messages?", "back": "TextPart for natural language text, FilePart for binary files with any MIME type, and DataPart for structured JSON payloads."}, {"front": "How does A2A handle multi-turn conversations?", "back": "Via the optional sessionId field, which groups related tasks across multiple turns, allowing the agent to maintain conversation context."}, {"front": "How do A2A and MCP relate?", "back": "They are complementary: MCP connects agents to tools (local capability augmentation), while A2A connects agents to agents (remote delegation). An agent uses MCP for tools and A2A to coordinate with peer agents."}, {"front": "What is a common mistake when implementing A2A?", "back": "Treating A2A as a replacement for MCP. A2A is for agent-to-agent delegation, not agent-to-tool integration. Using A2A to call a database is overengineering — use MCP for that."}]'></div>
