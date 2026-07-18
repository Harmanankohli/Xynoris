---
title: "MCP Transports"
tags:
  - mcp
  - agentic-systems
  - transports
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# MCP Transports

## TL;DR

MCP is transport-agnostic — the same JSON-RPC messages work over pipes, HTTP streams, or WebSockets. Three transports are currently specified: **stdio** (local subprocess over stdin/stdout), **Streamable HTTP** (single HTTP endpoint with optional streaming), and the deprecated **SSE** (two-endpoint Server-Sent Events). stdio gives the lowest latency and simplest setup for local tools; Streamable HTTP is the recommended choice for all remote deployments. The transport layer handles connection lifecycle, message framing, and session management — everything above it (tool calls, resource reads, capability negotiation) is identical regardless of transport.

**Interview key**: Transport choice determines the latency, security, and deployment characteristics of your MCP setup. Know when to use each one and why Streamable HTTP replaces SSE.

???+ eli5 "🧸 Explain Like I'm 5"
    Think of MCP transports like different ways to send a letter. stdio is like passing a note to someone sitting next to you — fastest, but you both have to be in the same room. SSE is like having two walkie-talkies on different channels — one for talking, one for listening. Streamable HTTP is like having a single mailbox — you drop off your letter and the reply comes back to the same box. The message inside the envelope is always the same (JSON-RPC), but how it gets delivered changes.

---

## Intuition — The Postal Service Analogy

Imagine you run a package delivery service. The packages themselves are JSON-RPC messages — their contents don't change. But how they travel does:

- **stdio** is hand-delivery: you walk the package directly to the recipient's desk. No addresses, no stamps, no sorting facility. Minimum delay, but the recipient has to be in the same building.
- **Streamable HTTP** is a standard mailbox: you drop your package at a single location, the carrier picks it up, and the reply comes back to the same box. One address, one drop-off point, one pickup.
- **SSE (deprecated)** was two mailboxes: one for sending letters, a different one for receiving replies. You had to check both boxes, and if the mail carrier changed routes, your letters might get lost.

The critical insight is that **transport is a implementation detail** of the MCP protocol. Every transport carries the same JSON-RPC 2.0 messages — `tools/call`, `resources/read`, `prompts/get` — framed differently for the underlying channel. A server written for stdio can be adapted to Streamable HTTP by changing only the transport layer.

```mermaid
flowchart TB
    subgraph Application["MCP Application Layer"]
        Tools["tools/list, tools/call"]
        Resources["resources/read, resources/subscribe"]
        Prompts["prompts/get, prompts/list"]
    end

    subgraph Transport["Transport Layer"]
        Stdio["stdio<br/>stdin/stdout pipes"]
        Http["Streamable HTTP<br/>POST endpoint"]
        SSE["SSE (deprecated)<br/>2 endpoints"]
    end

    Application --> Transport

    Stdio --> P1["Local subprocess<br/>Zero network config"]
    Http --> P2["Remote server<br/>OAuth, scaling"]
    SSE --> P3["Legacy remote<br/>Migrate to HTTP"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### Message Framing

Every MCP transport must frame JSON-RPC 2.0 messages. The framing mechanism differs by transport:

| Transport | Framing | Delimiter |
|---|---|---|
| **stdio** | Newline-delimited JSON | `\n` |
| **Streamable HTTP** | HTTP request/response body | Content-Length header |
| **SSE** | SSE `data:` field per JSON-RPC notification | `\n\n` (SSE protocol) |

### Transport Comparison

```mermaid
flowchart LR
    subgraph StdioFlow["stdio Transport"]
        H1["Host"] -->|"spawns"| P["Child Process"]
        P -->|"stdin: JSON-RPC"| S1["MCP Server"]
        S1 -->|"stdout: JSON-RPC"| P
    end

    subgraph HttpFlow["Streamable HTTP Transport"]
        H2["Host"] -->|"POST /mcp"| E["HTTP Endpoint"]
        E -->|"session"| S2["MCP Server"]
        E -->|"SSE stream (optional)"| H2
    end

    subgraph SSEFlow["SSE Transport (deprecated)"]
        H3["Host"] -->|"POST /message"| S3["MCP Server"]
        S3 -->|"SSE /events"| H3
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### stdio Transport

The simplest transport: the host spawns the MCP server as a child process and communicates over standard pipes.

```text
Host spawns: python my_server.py
Host → Server: {"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}
Server → Host: {"jsonrpc":"2.0","id":1,"result":{"tools":[...]}}
```

**Characteristics:**
- Lowest possible latency — no network stack, no serialization beyond JSON
- Zero configuration — no ports, no auth, no DNS
- Process lifecycle tied to the host — when the host exits, the server goes with it
- Each host gets its own server process (no sharing between hosts)
- Security is implicit — the server runs as the same user, same filesystem

**Data flow:**

```mermaid
sequenceDiagram
    participant H as Host
    participant S as Server Process

    H->>H: Spawn server (fork/exec)
    H->>S: stdin: {"method":"initialize","params":{...}}
    S->>H: stdout: {"result":{"capabilities":{...}}}
    H->>S: stdin: {"method":"tools/list"}
    S->>H: stdout: {"result":{"tools":[...]}}
    H->>S: stdin: {"method":"tools/call","params":{"name":"search","arguments":{...}}}
    S->>H: stdout: {"result":{"content":[...]}}
    H->>S: stdin: {"method":"shutdown"}
    S->>S: Exit process
```

### Streamable HTTP Transport

The recommended transport for all remote MCP servers. Uses a single HTTP POST endpoint for bidirectional communication.

```text
POST https://mcp.example.com/mcp
Content-Type: application/json

{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}
```

**Response (non-streaming):**
```json
{"jsonrpc":"2.0","id":1,"result":{"tools":[...]}}
```

**Response (streaming — SSE):**
```text
Content-Type: text/event-stream

event: message
data: {"jsonrpc":"2.0","id":1,"result":{"tools":[...]}}

event: message
data: {"jsonrpc":"2.0","method":"notifications/resources/updated","params":{...}}
```

**Key features:**
- **Session support**: Optional `sessionId` cookie for stateful connections. Without it, each request is stateless.
- **Streaming**: Server responses can stream JSON-RPC messages over SSE from a single POST request.
- **Standard HTTP features**: Works with load balancers, reverse proxies, CDNs, and existing auth middleware.
- **OAuth 2.1**: The discovery-first OAuth flow authenticates clients before they reach the MCP endpoint.

### SSE Transport (Deprecated)

The original HTTP transport with two separate endpoints:

```text
Client → Server: POST https://mcp.example.com/message
Server → Client: SSE stream at https://mcp.example.com/events
```

**Why it's deprecated:**
- Two endpoints to configure and secure
- No session management — reconnection loses state
- Server-initiated messages require an open SSE connection (no polling fallback)
- Streamable HTTP does everything SSE does with one endpoint and better session support

---

## Key Transport Metrics

The transport layer directly impacts system performance. Three metrics matter most:

**End-to-end latency per tool call:**

$$L_{total} = L_{connect} + L_{serialize} + L_{transfer} + L_{execute} + L_{deserialize}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Every tool call passes through a pipeline of steps, each taking time. L_total is just their
    sum. L_connect is the handshake (zero for stdio which is always connected; 15ms for an HTTPS
    TLS handshake). L_serialize is JSON encoding. L_transfer is moving bytes across the pipe or
    network. L_execute is the actual server work. L_deserialize is parsing the JSON response.
    For long-running tool calls (500ms query), the transport overhead is negligible. For
    fast operations (5ms lookup), a 15ms TLS handshake triples the latency — that's where
    transport choice really matters.

Read this as: total latency is the sum of connection setup, JSON serialization, data transfer, server execution, and JSON deserialization. stdio minimizes `L_{connect}` and `L_{transfer}` by eliminating the network stack.

| Symbol | Meaning |
|---|---|
| $L_{connect}$ | Time to establish the transport channel |
| $L_{serialize}$ | Time to encode JSON-RPC message |
| $L_{transfer}$ | Time to transmit bytes over the channel |
| $L_{execute}$ | Time for the server to process the request |
| $L_{deserialize}$ | Time to decode JSON-RPC response |

**Mini-example:** A `tools/call` for a simple database query: `L_{connect}` = 2ms (stdio) vs 15ms (HTTP TLS handshake), `L_{transfer}` = 0.1ms (stdio) vs 5ms (HTTP round trip). The transport overhead difference is ~18ms — negligible for a 500ms query, dominant for sub-50ms operations.

**Throughput under concurrent requests:**

$$T = \frac{N}{L_{serialize} + L_{transfer} + \max(L_{execute})}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Throughput T is how many concurrent requests can complete per unit time. The denominator is
    the critical path: serialization + transfer + the slowest execution time. With N concurrent
    requests, the bottleneck is the single slowest worker. For stdio (near-zero transfer), the
    denominator shrinks — more throughput. For HTTP where L_transfer = 5ms and L_execute = 50ms,
    the denominator is ~55ms per request. With N=100 concurrent requests, T ≈ 100/0.055 ≈ 1800
    req/s. Reducing transfer time gives diminishing returns once execution dominates.

Read this as: throughput is the number of concurrent requests divided by the critical path through serialization, transfer, and the slowest execution. stdio excels here because `L_{transfer}` is near zero and there's no connection pool limit.

| Symbol | Meaning |
|---|---|
| $N$ | Number of concurrent requests |
| $L_{execute}$ | Execution time of the slowest concurrent request |

**Connection overhead ratio:**

$$R = \frac{L_{connect}}{L_{connect} + L_{serialize} + L_{transfer} + L_{execute}}$$


Read this as: the fraction of total time spent on connection setup. For stdio, `R` approaches 0 after the initial spawn. For HTTP, `R` can be 10-30% unless connection pooling is used.

| Symbol | Meaning |
|---|---|
| $R$ | Proportion of total time spent on connection overhead |

???+ eli5 "🧸 Explain Like I'm 5"
    Latency is like ordering a pizza. stdio means the pizzeria is in your kitchen — no travel time. HTTP means ordering from across town — you wait for the driver to come, then wait for them to go back. The cooking time (execution) is the same either way. If the pizza takes 30 seconds to cook, the delivery time matters a lot. If it takes 30 minutes, delivery is barely noticeable. Same with MCP — choose stdio for fast operations (file reads, simple queries) and HTTP for slow operations (complex analysis, multi-step tool chains).

---

## Code Implementation

### stdio Transport: Python MCP Client

```python
import asyncio
import json
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server_params = StdioServerParameters(
        command="python",
        args=["-m", "my_mcp_server"],
        env={"MCP_DEBUG": "1"},
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print(f"Discovered {len(tools.tools)} tools via stdio")

            result = await session.call_tool(
                "query_database",
                arguments={"query": "SELECT * FROM users LIMIT 5"},
            )
            print(f"Result: {result.content[0].text}")


asyncio.run(main())
```

### Streamable HTTP Transport: Python Client

```python
import asyncio
from mcp import ClientSession
from mcp.client.http import http_client


async def main():
    async with http_client(
        url="https://mcp.example.com/mcp",
        headers={"Authorization": "Bearer mcp-token-abc123"},
        timeout=30,
    ) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print(f"Remote server offers {len(tools.tools)} tools")

            result = await session.call_tool(
                "search_issues",
                arguments={"repo": "myorg/myapp", "status": "open"},
            )
            print(f"Found {result.content[0].text}")


asyncio.run(main())
```

### Health Check and Retry Logic

```python
import asyncio
import time
from mcp import ClientSession
from mcp.client.http import http_client


class MCPTransportClient:
    def __init__(self, url: str, token: str, max_retries: int = 3):
        self.url = url
        self.headers = {"Authorization": f"Bearer {token}"}
        self.max_retries = max_retries
        self.session: ClientSession | None = None

    async def connect(self) -> bool:
        for attempt in range(self.max_retries):
            try:
                self._read, self._write = await http_client(
                    url=self.url, headers=self.headers
                ).__aenter__()
                self.session = await ClientSession(
                    self._read, self._write
                ).__aenter__()
                await self.session.initialize()
                return True
            except Exception as e:
                delay = 2 ** attempt
                print(f"Connection attempt {attempt + 1} failed: {e}")
                print(f"Retrying in {delay}s...")
                await asyncio.sleep(delay)
        return False

    async def ping(self) -> float:
        start = time.monotonic()
        try:
            await self.session.ping()
            return time.monotonic() - start
        except Exception:
            return -1.0

    async def close(self):
        if self.session:
            await self.session.__aexit__(None, None, None)


async def main():
    client = MCPTransportClient(
        url="https://mcp.example.com/mcp",
        token="mcp-token-abc123",
        max_retries=3,
    )

    if await client.connect():
        latency_ms = (await client.ping()) * 1000
        print(f"Transport healthy — ping: {latency_ms:.1f}ms")
        await client.close()
    else:
        print("Failed to connect after retries")


asyncio.run(main())
```

---

## Interview Angle

**Q1: Compare stdio and Streamable HTTP transports. When would you choose each?**

A: stdio runs the server as a subprocess with stdin/stdout — lowest latency, zero network config, but local-only. Streamable HTTP uses a single POST endpoint with optional streaming — supports remote deployment, OAuth, and horizontal scaling. Choose stdio for filesystem access or local database tools where latency under 1ms matters. Choose Streamable HTTP for SaaS integrations, multi-tenant servers, or when you need authentication.

**Q2: Why is SSE deprecated in favor of Streamable HTTP?**

A: SSE required two endpoints (POST for client→server, SSE stream for server→client). This doubled the surface area for configuration, security, and failure modes. Streamable HTTP uses a single endpoint, supports optional session IDs for stateful connections, and works with standard HTTP infrastructure. SSE's forced persistent connection also prevented stateless request patterns that load balancers handle naturally.

**Q3: What happens to the transport layer when a server needs to push notifications to the client?**

A: With stdio, the server writes JSON-RPC notifications to stdout as newline-delimited JSON — the client reads from the pipe. With Streamable HTTP, the server sends SSE events on the open response stream. With SSE (deprecated), the server writes to the persistent SSE connection. The transport handles push differently, but the JSON-RPC notification format (`{"jsonrpc":"2.0","method":"notifications/..."}`) is identical.

**Q4: How does transport choice affect security posture?**

A: stdio is implicitly secure — only the local host process can communicate with the server. No network exposure, no auth needed. Streamable HTTP exposes an endpoint — you need OAuth 2.1, TLS, rate limiting, and input validation. SSE's two endpoints double the attack surface. For sensitive data, prefer stdio when possible; when remote access is required, use Streamable HTTP with a gateway that handles auth centrally.

**Q5: How do you handle transport-level retries and reconnection?**

A: For stdio, the host detects the process exit (via exit code or broken pipe) and respawns the server — this is fast because it's local. For Streamable HTTP, implement exponential backoff with jitter (start at 1s, max 60s). SSE reconnection is trickier because the SSE stream is stateful — you must re-establish capabilities after reconnection. Stateless Streamable HTTP avoids this problem entirely.

**Q6: Can a single MCP server support multiple transports simultaneously?**

A: Yes. The MCP server library handles transport as a pluggable layer. A server can listen on stdio for local clients and expose an HTTP endpoint for remote clients. Each incoming connection negotiates transport independently. This is common in development (stdio for debugging, HTTP for production) and in hybrid deployments.

**Q7: What's the latency budget for each transport in a real system?**

A: stdio adds 0.1–0.5ms per round trip (pipe overhead only). Streamable HTTP adds 5–20ms (TLS + HTTP framing). SSE adds 3–10ms (persistent connection reduces TLS overhead but adds SSE framing). For context: a typical LLM tool call takes 500–2000ms for execution — transport overhead is negligible. But for high-frequency operations like file reads or vector lookups under 50ms, transport choice matters significantly.

---

## Common Mistakes

- **Using stdio for remote servers**: stdio is a local subprocess transport. You can't pipe stdin/stdout over SSH and call it production. If the server needs to run on a different machine, use Streamable HTTP.
- **Assuming all transports support sessions**: stdio has implicit sessions (the process lifetime). Streamable HTTP without session IDs is stateless — each request is independent. If your server needs state, enable sessions or design for statelessness.
- **Ignoring backpressure**: stdio pipes have finite buffers. If the server writes faster than the client reads, pipes fill up and the process blocks or crashes. Use flow control or async readers.
- **No health checks on HTTP transports**: A load balancer can route to a dead server. Implement `ping` responses and health check endpoints that the gateway can probe.
- **Confusing SSE with Streamable HTTP**: SSE sends server→client messages over a persistent connection. Streamable HTTP can also use SSE for streaming responses, but it's optional — the key difference is the single endpoint vs. two endpoints.
- **Hardcoding transport configuration**: A server that can only do stdio isn't reusable. Design servers to accept transport as a configuration parameter. The `FastMCP` library supports this with `mcp.run(transport="stdio")` or `mcp.run(transport="http")`.

---

## Connections

- **[MCP Deep Dive](mcp-deep-dive.md)**: The core protocol page. Transports are the bottom layer of MCP — everything above them (tools, resources, prompts, capability negotiation) works identically regardless of transport.
- **[MCP Security](mcp-security.md)**: Transport choice determines your security surface. stdio is implicitly secure; HTTP requires OAuth, TLS, and input validation. The security page covers transport-specific threat models.
- **[MCP Gateways](mcp-gateways.md)**: Gateways sit between hosts and servers over HTTP transports. They handle auth, rate limiting, and health checking — all transport-layer concerns at scale.
- **[Tool Schema Design](tool-schema-design.md)**: Tool schemas are the payload that travels over any transport. Transport affects latency but not schema structure.
- **[AI Gateways](../production-patterns/ai-gateways.md)**: General-purpose AI gateway patterns that apply to MCP HTTP deployments — rate limiting, auth, observability.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Which MCP transport is recommended for new remote server deployments?", "options": ["stdio", "SSE", "Streamable HTTP", "WebSocket"], "correct": 2, "explanation": "Streamable HTTP is the recommended transport for all new remote MCP servers. It uses a single HTTP POST endpoint with optional streaming and session support. stdio is local-only. SSE is deprecated in favor of Streamable HTTP."}, {"question": "What is the primary advantage of stdio transport over HTTP transports?", "options": ["Built-in authentication", "Lower latency due to no network stack overhead", "Support for multiple concurrent clients", "Automatic load balancing"], "correct": 1, "explanation": "stdio eliminates the network stack entirely — no TLS handshakes, no HTTP framing, no DNS resolution. This gives sub-millisecond round-trip latency compared to 5-20ms for HTTP. The trade-off is that stdio is local-only."}, {"question": "Why was SSE transport deprecated in MCP?", "options": ["It had security vulnerabilities", "It required two separate endpoints (POST + SSE stream), doubling configuration and failure surface", "It was too slow for production use", "It only worked with WebSocket"], "correct": 1, "explanation": "SSE required two endpoints: one for client-to-server messages (POST) and one for server-to-client messages (SSE stream). Streamable HTTP replaces both with a single endpoint, simplifying configuration, security, and failure handling."}, {"question": "How does stdio transport handle JSON-RPC message framing?", "options": ["HTTP Content-Length headers", "Newline-delimited JSON (each message followed by a newline character)", "Base64 encoding with length prefix", "Fixed-size message frames of 4096 bytes"], "correct": 1, "explanation": "stdio uses newline-delimited JSON framing. Each JSON-RPC message is serialized to a single line and followed by a newline character. The client reads lines from stdout, the server reads lines from stdin. This is the simplest possible framing mechanism."}, {"question": "What happens to server state when an HTTP transport reconnects without session IDs?", "options": ["State is preserved automatically", "State is lost — each request is independent and capabilities must be re-negotiated", "State is stored in a distributed cache", "The server crashes"], "correct": 1, "explanation": "Without session IDs, Streamable HTTP is stateless. Each POST request is independent. The client must send initialize on each new connection and capabilities must be re-negotiated. Session IDs enable stateful connections where state persists across requests."}]'></div>

