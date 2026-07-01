---
title: MCP & A2A Protocols
tags:
  - genai
  - agentic-systems
  - mcp
  - "difficulty: advanced"
---

# MCP & A2A Protocols

## TL;DR

**MCP (Model Context Protocol)** is Anthropic's open standard for connecting LLMs to external tools and data sources — a universal plugin interface. **A2A (Agent-to-Agent Protocol)** is Google's open standard for agent-to-agent communication across process and organizational boundaries. MCP solves "how does an agent access tools?" while A2A solves "how do agents talk to each other?"

**Interview key**: MCP is USB-C for AI tools. A2A is HTTP for agents. They're complementary, not competing.

---

## Intuition — The USB-C and HTTP Analogy

Before USB-C, every device had its own charger. MCP is USB-C for AI: a single standard interface that any tool provider can implement and any LLM client can consume. Plug in a database, a search engine, or a code runner — same protocol.

A2A is HTTP for agents: a standard way for independently deployed agents (possibly built by different teams or companies) to discover each other, negotiate capabilities, and exchange messages. Just as HTTP let heterogeneous web services interoperate, A2A lets heterogeneous agents collaborate.

---

## How It Works

### MCP (Model Context Protocol)

#### Architecture

```mermaid
flowchart LR
    subgraph MCP Host
        H[LLM Application]
        MC[MCP Client]
    end

    subgraph MCP Servers
        S1[Database Server]
        S2[Web Search Server]
        S3[File System Server]
        S4[GitHub Server]
    end

    H <--> MC
    MC <-->|JSON-RPC 2.0| S1
    MC <-->|JSON-RPC 2.0| S2
    MC <-->|JSON-RPC 2.0| S3
    MC <-->|JSON-RPC 2.0| S4
```

#### Three Core Primitives

| Primitive | Description | Example |
|-----------|-------------|---------|
| **Tools** | Functions the model can call | `search(query)`, `run_sql(sql)` |
| **Resources** | Data the model can read | File contents, database schemas |
| **Prompts** | Reusable prompt templates | `code-review(file)`, `summarize(doc)` |

#### Connection Lifecycle

```mermaid
sequenceDiagram
    participant Host as MCP Host (App)
    participant Client as MCP Client
    participant Server as MCP Server

    Host->>Client: Initialize client
    Client->>Server: initialize (capabilities)
    Server-->>Client: initialize response (capabilities)
    Client->>Server: initialized (ack)

    Note over Client,Server: Session established

    Host->>Client: List tools
    Client->>Server: tools/list
    Server-->>Client: Tool definitions (JSON Schema)

    Host->>Client: Call tool
    Client->>Server: tools/call (name, args)
    Server-->>Client: Tool result
    Client-->>Host: Result
```

#### Transport Options

1. **stdio**: Server runs as a subprocess. Client sends JSON-RPC over stdin, reads from stdout. Simple, local.
2. **SSE (Server-Sent Events)**: Server runs as an HTTP service. Client connects via SSE for streaming. Supports remote servers.
3. **Streamable HTTP**: Newer transport for stateful HTTP connections with streaming.

### A2A (Agent-to-Agent Protocol)

#### Architecture

```mermaid
flowchart TD
    subgraph Client Agent
        CA[Agent Logic]
        CC[A2A Client]
    end

    subgraph Remote Agent A
        AA[Agent Logic]
        AC[A2A Server]
        AD[Agent Card]
    end

    subgraph Remote Agent B
        BA[Agent Logic]
        BC[A2A Server]
        BD[Agent Card]
    end

    CA --> CC
    CC -->|HTTP + JSON-RPC| AC
    CC -->|HTTP + JSON-RPC| BC
    AC --> AA
    BC --> BA
```

#### Agent Discovery via Agent Cards

Each agent publishes an **Agent Card** (JSON document) describing its capabilities:

```json
{
  "name": "travel-booking-agent",
  "description": "Books flights and hotels",
  "url": "https://travel.example.com/a2a",
  "capabilities": {
    "streaming": true,
    "pushNotifications": true
  },
  "skills": [
    {
      "id": "book-flight",
      "name": "Book Flight",
      "description": "Search and book flights between cities"
    },
    {
      "id": "book-hotel",
      "name": "Book Hotel",
      "description": "Search and book hotel rooms"
    }
  ],
  "authentication": {
    "schemes": ["bearer"]
  }
}
```

#### Task Lifecycle

```mermaid
sequenceDiagram
    participant CA as Client Agent
    participant RA as Remote Agent

    CA->>RA: POST /a2a (tasks/send)
    Note over CA,RA: Task created with unique ID
    RA-->>CA: Task accepted (status: working)

    loop Progress updates
        RA->>CA: SSE: status update (working)
    end

    RA->>CA: SSE: artifact (final result)
    RA-->>CA: Task complete (status: completed)

    Note over CA,RA: Or: task failed / input-required / canceled
```

#### Key A2A Concepts

| Concept | Description |
|---------|-------------|
| **Task** | A unit of work with a lifecycle (submitted → working → completed/failed) |
| **Message** | Communication within a task (user/agent roles) |
| **Artifact** | Output produced by the agent (files, text, structured data) |
| **Part** | Individual content unit within a message (text, file, data) |
| **Push Notifications** | Webhook-based updates for long-running tasks |

---

## Code Implementation

### Building an MCP Server

```python
# pip install mcp
from mcp.server import Server
from mcp.types import Tool, TextContent
import mcp.server.stdio

server = Server("my-tools")

@server.list_tools()
async def list_tools():
    return [
        Tool(
            name="get_weather",
            description="Get current weather for a city",
            inputSchema={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "get_weather":
        city = arguments["city"]
        # Real implementation would call weather API
        return [TextContent(type="text", text=f"Weather in {city}: 22°C, sunny")]
    raise ValueError(f"Unknown tool: {name}")

async def main():
    async with mcp.server.stdio.stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

import asyncio
asyncio.run(main())
```

### Connecting an MCP Client

```python
from mcp.client import ClientSession
from mcp.client.stdio import stdio_client
from contextlib import AsyncExitStack

async def use_mcp_server():
    exit_stack = AsyncExitStack()

    # Connect to server as subprocess
    transport = await exit_stack.enter_async_context(
        stdio_client("python", "my_mcp_server.py")
    )
    read, write = transport
    session = await exit_stack.enter_async_context(
        ClientSession(read, write)
    )

    # Initialize connection
    await session.initialize()

    # Discover tools
    tools = await session.list_tools()
    print(f"Available tools: {[t.name for t in tools.tools]}")

    # Call a tool
    result = await session.call_tool("get_weather", {"city": "Tokyo"})
    print(f"Result: {result.content[0].text}")

    await exit_stack.aclose()
```

### A2A Client Implementation

```python
import httpx
import json

class A2AClient:
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.client = httpx.AsyncClient()

    async def discover(self) -> dict:
        """Fetch the agent card."""
        resp = await self.client.get(f"{self.base_url}/.well-known/agent.json")
        return resp.json()

    async def send_task(self, message: str, task_id: str = None) -> dict:
        """Send a task to the remote agent."""
        payload = {
            "jsonrpc": "2.0",
            "id": "1",
            "method": "tasks/send",
            "params": {
                "id": task_id or "task-001",
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": message}]
                }
            }
        }
        resp = await self.client.post(
            f"{self.base_url}/a2a",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        return resp.json()

    async def get_task_status(self, task_id: str) -> dict:
        """Check task status."""
        payload = {
            "jsonrpc": "2.0",
            "id": "2",
            "method": "tasks/get",
            "params": {"id": task_id}
        }
        resp = await self.client.post(f"{self.base_url}/a2a", json=payload)
        return resp.json()

# Usage
async def main():
    client = A2AClient("https://travel-agent.example.com")

    # Discover capabilities
    card = await client.discover()
    print(f"Agent: {card['name']}")
    print(f"Skills: {[s['name'] for s in card['skills']]}")

    # Send a task
    result = await client.send_task("Book a flight from SFO to JFK on July 15")
    print(f"Task result: {result}")
```

---

## Interview Angle

**Q: What is MCP and why does it matter?**
A: MCP is a standard protocol for connecting LLMs to external tools and data. Before MCP, every integration was custom — each LLM provider had its own function calling format, and tools had to be reimplemented for each provider. MCP gives tool providers a write-once, work-everywhere interface. It's the USB-C moment for AI tooling.

**Q: How is MCP different from OpenAI function calling?**
A: Function calling is a model-level feature (how the model invokes tools). MCP is a protocol-level standard (how tools are discovered, connected, and communicated with). MCP sits below the model — it handles transport, schema discovery, and execution. The model still decides when to call a tool; MCP handles how.

**Q: What problem does A2A solve that MCP doesn't?**
A: MCP connects an agent to tools. A2A connects agents to agents. When you have independently deployed agents (possibly different teams, companies, or frameworks) that need to collaborate, you need a standard for discovery, task delegation, and status tracking. MCP is for tools; A2A is for peers.

**Q: Can you use MCP and A2A together?**
A: Yes. An agent can expose its capabilities via A2A (so other agents can delegate tasks to it) while internally using MCP to access its tools. A2A handles inter-agent communication; MCP handles agent-tool communication.

---

## Common Follow-Up Questions

1. **Is MCP just for Anthropic models?** — No. MCP is an open standard. Any LLM client (OpenAI, Anthropic, local models) can implement an MCP client. Claude Code, Cursor, and other tools already support it.

2. **How does MCP handle authentication?** — The server declares auth requirements in its configuration. The client handles OAuth flows or API key injection before connecting. MCP itself doesn't define auth — it delegates to standard HTTP auth mechanisms.

3. **What about latency with MCP?** — stdio transport is fast (local subprocess). SSE/HTTP adds network latency. For production, run MCP servers close to the client (same region/container).

4. **How does A2A handle long-running tasks?** — Tasks have a lifecycle: submitted → working → completed/failed. The client can poll, use SSE for streaming updates, or register a webhook for push notifications. The task state is persisted server-side.

5. **What's the relationship between A2A and agent frameworks?** — A2A is protocol-level (how agents communicate). LangGraph, Crew AI, etc. are framework-level (how agents are built). An agent built with LangGraph can expose an A2A interface so agents built with other frameworks can call it.

---

## Common Mistakes

- **Confusing MCP with function calling**: MCP is a transport/protocol layer. Function calling is a model capability. MCP servers provide tools; the model decides when to call them.
- **Exposing too many tools via MCP**: Same as the tool overload problem. Use dynamic tool discovery — let the client filter tools by relevance before passing to the model.
- **No error handling in MCP servers**: Tool execution failures must return structured errors, not crash the server. Use try/except and return error content.
- **A2A without capability negotiation**: Always check the Agent Card before sending tasks. Don't assume capabilities — discover them.
- **Ignoring security**: MCP servers can access databases, file systems, and APIs. Run them with least-privilege permissions. A2A agents should authenticate each other.

---

## Connections

- **Tool Use**: MCP is the standardized implementation of tool use. Instead of custom tool registration per framework, MCP provides a universal interface.
- **Agent Architectures**: Every agent architecture (ReAct, Supervisor, etc.) uses tools. MCP provides those tools. A2A enables the Supervisor pattern across organizational boundaries.
- **Multi-Agent Orchestration**: A2A is the protocol for multi-agent systems that span multiple deployments. LangGraph handles intra-system agents; A2A handles inter-system agents.
- **Memory & State**: MCP resources can expose memory systems. A2A tasks carry state through their lifecycle. Both protocols need state management patterns.
- **Open Standards**: MCP (Anthropic, open-source) and A2A (Google, open-source) are the two emerging standards for agent interoperability. Understanding both is essential for system design interviews.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What is the primary distinction between MCP and A2A in terms of what they connect?","options":["MCP connects agents to agents; A2A connects agents to tools","MCP connects agents to tools; A2A connects agents to agents","MCP handles authentication; A2A handles data transfer","MCP is for local connections; A2A is for remote connections only"],"correct":1,"explanation":"MCP (Model Context Protocol) is a standard for connecting LLMs to external tools and data sources, acting as a universal plugin interface. A2A (Agent-to-Agent Protocol) enables independently deployed agents to discover, communicate, and delegate tasks to each other. They solve fundamentally different connectivity problems."},{"question":"In the A2A protocol, what is an Agent Card and how is it discovered?","options":["A certificate for TLS authentication, discovered via DNS TXT records","A JSON document describing agent capabilities, discovered at /.well-known/agent.json","A binary protocol buffer shared during the handshake phase","An API key that grants access to the agent\'s internal tools"],"correct":1,"explanation":"An Agent Card is a JSON document published by each A2A agent that describes its name, capabilities (streaming, push notifications), skills, and authentication requirements. Clients discover it by fetching the well-known URL /.well-known/agent.json, similar to how web services expose metadata."},{"question":"Which MCP transport option runs the server as a subprocess and communicates over stdin/stdout?","options":["SSE (Server-Sent Events)","Streamable HTTP","stdio","WebSocket"],"correct":2,"explanation":"The stdio transport runs the MCP server as a subprocess of the client application. The client sends JSON-RPC messages to the server\'s stdin and reads responses from its stdout. This is the simplest transport, ideal for local tool integrations with minimal latency overhead."},{"question":"In the A2A task lifecycle, which sequence of statuses is correct?","options":["pending → active → done","submitted → working → completed or failed","created → processing → finished","initialized → running → terminated"],"correct":1,"explanation":"A2A tasks follow a defined lifecycle: submitted (task created) → working (agent is processing) → completed or failed. Additional statuses like input-required and canceled are also supported. The client can track progress via SSE streaming, polling, or webhook push notifications."},{"question":"Why are MCP and A2A considered complementary rather than competing protocols?","options":["They were developed by the same organization for different use cases","MCP handles agent-to-tool communication while A2A handles agent-to-agent communication at different layers of the stack","They operate on different network layers — MCP is application-layer while A2A is transport-layer","MCP only works with Anthropic models while A2A only works with Google models"],"correct":1,"explanation":"MCP and A2A operate at different levels of the agent stack. MCP standardizes how an agent discovers and invokes tools (databases, APIs, file systems). A2A standardizes how independently deployed agents communicate, delegate tasks, and exchange results. An agent can use MCP internally for its tools while exposing A2A for inter-agent collaboration."}]'></div>
<script src="../../../assets/javascripts/quiz.js"></script>
