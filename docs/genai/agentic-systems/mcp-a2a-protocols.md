---
title: MCP & A2A Protocols
tags:
  - genai
  - agentic-systems
  - mcp
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# MCP & A2A Protocols

## TL;DR

MCP is USB-C for AI tools; A2A is HTTP for agents. **MCP (Model Context Protocol)** is Anthropic's open standard for connecting LLMs to tools; **A2A (Agent-to-Agent Protocol)** is Google's open standard for agent-to-agent communication. MCP answers "how does an agent access tools?" while A2A answers "how do agents talk to each other?"

**Interview key**: MCP is USB-C for AI tools. A2A is HTTP for agents. They're complementary, not competing.

???+ eli5 "🧸 Explain Like I'm 5"
    Before USB-C, every device needed a different cable — phone charger, laptop charger, headphone jack. MCP is USB-C for AI: one standard plug so any tool (database, search, code runner) works with any AI model. A2A is like the internet protocol — instead of connecting a model to a tool, it connects one AI agent to another AI agent. One standard inside, one standard between: together they let any agent work with any tool and any other agent.

---

## Intuition — The USB-C and HTTP Analogy

Before USB-C, every device had its own charger. MCP is USB-C for AI: a single standard interface that any tool provider can implement and any LLM client can consume. Plug in a database, a search engine, or a code runner — same protocol.

A2A is HTTP for agents: a standard way for independently deployed agents (possibly built by different teams or companies) to discover each other, negotiate capabilities, and exchange messages. Just as HTTP let heterogeneous web services interoperate, A2A lets heterogeneous agents collaborate.

---

## How It Works

### MCP at a Glance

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

linkStyle default stroke:#888,stroke-width:1.5px;
```

MCP connects an agent to its tools via three primitives:

| Primitive | Description | Example |
|-----------|-------------|---------|
| **Tools** | Functions the model can call | `search(query)`, `run_sql(sql)` |
| **Resources** | Data the model can read | File contents, database schemas |
| **Prompts** | Reusable prompt templates | `code-review(file)`, `summarize(doc)` |

The protocol uses JSON-RPC 2.0 over three transport options: **stdio** (local subprocess, lowest latency), **SSE** (HTTP streaming, for remote servers), and **Streamable HTTP** (newest, recommended for new remote deployments).

### A2A at a Glance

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

linkStyle default stroke:#888,stroke-width:1.5px;
```

A2A connects agents to agents. Each agent publishes an **Agent Card** at `/.well-known/agent.json` describing its capabilities and skills. Tasks flow through a lifecycle: `submitted → working → completed/failed/canceled`, with optional `input-required` pauses for human interaction.

Communication happens via three patterns: **synchronous** (`tasks/send`), **streaming** (`tasks/sendSubscribe` over SSE), and **push notifications** (webhook-based for long-running tasks).

### MCP vs A2A — Quick Comparison

| Dimension | MCP | A2A |
|-----------|-----|-----|
| **Connects** | Agent ↔ Tool | Agent ↔ Agent |
| **Wire protocol** | JSON-RPC 2.0 | JSON-RPC 2.0 over HTTP |
| **Discovery** | Server config (hosts declare servers) | Agent Card at `/.well-known/agent.json` |
| **Key primitive** | Tool (function call with JSON Schema) | Task (lifecycle-managed unit of work) |
| **Transport** | stdio, SSE, Streamable HTTP | HTTP |
| **Lifecycle** | Request/response | submitted → working → completed |
| **Primary use** | Agent accesses database, API, file system | Agent delegates work to another agent |

---

## Code Implementation

### MCP Server (Minimal)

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
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "get_weather":
        return [TextContent(type="text", text=f"Weather in {arguments['city']}: 22°C, sunny")]
    raise ValueError(f"Unknown tool: {name}")

async def main():
    async with mcp.server.stdio.stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

import asyncio
asyncio.run(main())
```

### A2A Client (Minimal)

```python
import httpx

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
            "jsonrpc": "2.0", "id": "1", "method": "tasks/send",
            "params": {
                "id": task_id or "task-001",
                "message": {"role": "user", "parts": [{"type": "text", "text": message}]}
            }
        }
        resp = await self.client.post(f"{self.base_url}/a2a", json=payload)
        return resp.json()

# Usage
async def main():
    client = A2AClient("https://travel-agent.example.com")
    card = await client.discover()
    print(f"Agent: {card['name']} | Skills: {[s['name'] for s in card['skills']]}")
    result = await client.send_task("Book a flight from SFO to JFK on July 15")
    print(f"Task result: {result}")
```

---

## Interview Angle

**Q: What is MCP and why does it matter?**

A: MCP is a standard protocol for connecting LLMs to external tools and data. Before MCP, every integration was custom. MCP gives tool providers a write-once, work-everywhere interface — the USB-C moment for AI tooling.

**Q: How is MCP different from OpenAI function calling?**

A: Function calling is a model-level feature (how the model invokes tools). MCP is a protocol-level standard (how tools are discovered, connected, and communicated with). MCP handles transport, schema discovery, and execution below the model layer.

**Q: What problem does A2A solve that MCP doesn't?**

A: MCP connects an agent to tools. A2A connects agents to agents. When independently deployed agents need to collaborate, you need a standard for discovery, task delegation, and status tracking. MCP is for tools; A2A is for peers.

**Q: Can you use MCP and A2A together?**

A: Yes. An agent can expose its capabilities via A2A (so other agents can delegate tasks to it) while internally using MCP to access its tools. A2A handles inter-agent communication; MCP handles agent-tool communication.

**Q: Is MCP just for Anthropic models?**

A: No. MCP is an open standard. Any LLM client can implement an MCP client. Claude Code, Cursor, and other tools already support it.

---

## Common Mistakes

- **Confusing MCP with function calling**: MCP is a transport/protocol layer. Function calling is a model capability.
- **Exposing too many tools via MCP**: Use dynamic tool discovery — let the client filter tools by relevance.
- **No error handling in MCP servers**: Tool execution failures must return structured errors, not crash the server.
- **A2A without capability negotiation**: Always check the Agent Card before sending tasks.
- **Ignoring security**: MCP servers can access databases and APIs. Run them with least-privilege. A2A agents should authenticate each other.

---

## Where to Go Next

- **Want to go deep on MCP?** → [MCP Deep Dive](mcp-deep-dive.md) — transport protocols, advanced features (Sampling, Roots, Elicitation), OAuth 2.1, security model, production patterns
- **Want to go deep on A2A?** → [A2A Deep Dive](a2a-deep-dive.md) — Agent Card schema, task state machine, streaming, push notifications, enterprise patterns, error handling
- **Want to see how they work together?** → [MCP + A2A Integration Patterns](mcp-a2a-integration.md) — gateway agent, agent mesh, hierarchical orchestration, MCP-over-A2A bridge, reference architecture
- **Want to design a system using both?** → [Agent Interoperability Platform](../../ml-system-design/genai-production-systems/agent-interoperability-platform.md) — full system design case study
- **Want to implement them from scratch?** → [MCP Server from Scratch](../../coding/genai-from-scratch/mcp-server.md) and [A2A Server from Scratch](../../coding/genai-from-scratch/a2a-server.md)

---

## Connections

- **[Tool Use](tool-use.md):** MCP is the standardized implementation of tool use — a universal interface instead of custom registration per framework.
- **[Agent Architectures](agent-architectures.md):** Every agent architecture uses tools (MCP provides them). A2A enables the Supervisor pattern across organizational boundaries.
- **[Multi-Agent Orchestration](multi-agent-orchestration.md):** A2A is the protocol for multi-agent systems that span multiple deployments.
- **[Memory & State](memory-and-state.md):** MCP resources can expose memory systems. A2A tasks carry state through their lifecycle.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary distinction between MCP and A2A?", "options": ["MCP connects agents to agents; A2A connects agents to tools", "MCP connects agents to tools; A2A connects agents to agents", "MCP handles authentication; A2A handles data transfer", "MCP is for local connections; A2A is for remote connections only"], "correct": 1, "explanation": "MCP is a standard for connecting LLMs to external tools and data sources. A2A enables independently deployed agents to discover, communicate, and delegate tasks to each other. They solve fundamentally different connectivity problems."}, {"question": "Where does an A2A agent publish its capabilities for discovery?", "options": ["In a DNS TXT record", "At /.well-known/agent.json", "In a centralized registry only", "During the TCP handshake"], "correct": 1, "explanation": "Each A2A agent publishes an Agent Card at /.well-known/agent.json. This JSON document describes the agent name, capabilities (streaming, push notifications), skills, and authentication requirements."}, {"question": "Which MCP transport runs the server as a subprocess communicating over stdin/stdout?", "options": ["SSE", "Streamable HTTP", "stdio", "WebSocket"], "correct": 2, "explanation": "The stdio transport runs the MCP server as a subprocess. The client sends JSON-RPC messages to stdin and reads from stdout. It is the simplest transport with lowest latency, ideal for local tool integrations."}, {"question": "When should you use A2A instead of MCP?", "options": ["When an agent needs to call a database query", "When an agent needs to read a file", "When two independently deployed agents need to collaborate on a task", "When an agent needs to access an API"], "correct": 2, "explanation": "A2A is for agent-to-agent communication. Use it when independently deployed agents (possibly different teams, companies, or frameworks) need to discover each other, delegate tasks, and track status. MCP handles direct tool access for databases, files, and APIs."}]'></div>

<div class="flashcard-deck" data-deck-id="mcp-a2a-protocols" data-cards='[{"front": "Primary distinction between MCP and A2A?", "back": "MCP connects agents to tools (USB-C for AI). A2A connects agents to agents (HTTP for agents)."}, {"front": "Where does A2A publish capabilities?", "back": "At /.well-known/agent.json with name, capabilities, skills, and auth requirements."}, {"front": "Which MCP transport is local-only subprocess?", "back": "stdio: communicates over stdin/stdout pipes. Lowest latency, zero network config."}, {"front": "When to use A2A instead of MCP?", "back": "When independently deployed agents need to discover, delegate, and track tasks."}, {"front": "What are the three MCP primitives?", "back": "Tools (actions), Resources (data by URI), Prompts (reusable templates)."}, {"front": "Can MCP and A2A be used together?", "back": "Yes. Agent exposes A2A externally, uses MCP internally for tools."}]'></div>

