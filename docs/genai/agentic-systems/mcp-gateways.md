---
title: "MCP Gateways"
tags:
  - mcp
  - production-patterns
  - gateways
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# MCP Gateways

## TL;DR

An MCP gateway is a reverse proxy that sits between MCP hosts and servers, centralizing authentication, rate limiting, logging, load balancing, and health checking. Without a gateway, every host manages these concerns independently — duplicated effort, inconsistent policies, and no unified observability. Gateways also host MCP registries (server directories) that enable dynamic discovery: hosts ask the registry for available servers instead of hardcoding connection strings. Production deployments should use a gateway for auth (single OAuth 2.1 provider), routing (multi-tenant server selection), and observability (every tool call logged once). The gateway is transparent to the protocol — hosts and servers still speak standard MCP over Streamable HTTP.

**Interview key**: Gateways are the operational layer of MCP. They solve the problems you hit when you run more than a handful of servers — consistent auth, unified monitoring, and server discovery.

???+ eli5 "🧸 Explain Like I'm 5"
    An MCP gateway is like a security desk at a office building. Instead of every visitor calling each employee directly, they check in at the desk. The desk verifies their ID (authentication), checks the visitor log (audit), tells them which floor to go to (routing), and makes sure not too many people enter at once (rate limiting). The employees don't need their own security — the desk handles it for everyone.

---

## Intuition — The Office Building Analogy

Imagine a large office building with 50 companies, each in its own suite. Without a front desk:

- Each visitor must know exactly which suite to visit and which employee to ask for
- Each company maintains its own visitor log
- There's no central way to know who's in the building
- If too many people enter the elevator at once, it stalls

Now add a front desk (the gateway):

- Every visitor checks in at the front desk — ID verification, badge issue, destination logged
- The desk knows which companies are in the building (registry)
- The desk regulates elevator flow (rate limiting)
- The desk can redirect visitors if a company is closed (load balancing, health checks)

MCP without a gateway works for small deployments — a few servers, one host. As you scale to dozens of servers across multiple teams, the gateway becomes essential.

```mermaid
flowchart TB
    subgraph WithoutGateway["Without Gateway"]
        H1["Host A"] --> S1["Server 1"]
        H1 --> S2["Server 2"]
        H2["Host B"] --> S1
        H2 --> S3["Server 3"]
        H1 -.->|"Each host manages<br/>auth, rate limits,<br/>logging separately"| N1["⚠️"]
    end

    subgraph WithGateway["With Gateway"]
        H3["Host A"] --> G["MCP Gateway"]
        H4["Host B"] --> G
        G --> R["Server Registry"]
        G --> S4["Server 1 (pool)"]
        G --> S5["Server 2"]
        G --> S6["Server 3 (pool)"]
        G -.->|"Centralized auth,<br/>rate limits, logging"| N2["✅"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### Gateway Architecture

The gateway sits between MCP hosts and servers, proxying JSON-RPC messages:

```mermaid
sequenceDiagram
    participant H as MCP Host
    participant G as MCP Gateway
    participant A as Auth Provider
    participant S as MCP Server
    participant Reg as Server Registry

    H->>G: MCP initialize (with token)
    G->>A: Validate token
    A-->>G: User identity + scopes
    G->>Reg: Look up server for host
    Reg-->>G: Server endpoint
    G->>S: Forward initialize
    S-->>G: Server capabilities
    G-->>H: Proxy capabilities

    H->>G: tools/call
    G->>G: Check rate limit
    G->>G: Audit log
    G->>S: Forward tool call
    S-->>G: Result
    G->>G: Audit log result
    G-->>H: Proxy result
```

### Gateway Capabilities

| Feature | Description | Without Gateway | With Gateway |
|---|---|---|---|
| **Authentication** | Verify host identity and scopes | Each host manages tokens | Single OAuth 2.1 provider |
| **Rate limiting** | Per-user, per-tool, per-server quotas | Inconsistent, per-host | Centralized policies |
| **Audit logging** | Record every tool invocation | Spread across hosts | Single log stream |
| **Load balancing** | Distribute requests across server replicas | Not possible (direct connections) | Round-robin, least-connections |
| **Health checks** | Detect and route around unhealthy servers | Host must implement | Gateway probes periodically |
| **Server registry** | Discover available servers | Hardcoded URLs | Dynamic discovery |
| **Multi-tenancy** | Route requests to tenant-specific server instances | Each tenant needs separate host config | Tenant routing via gateway |

### MCP Server Registry

A registry is a directory of available MCP servers. Think npm for MCP — users discover, install, and configure servers from a registry.

**Registry entry schema:**

```json
{
  "name": "github-mcp",
  "version": "2.1.0",
  "description": "GitHub integration: issues, PRs, repos, code search",
  "serverUrl": "https://mcp.internal.example.com/github",
  "transport": "streamable-http",
  "auth": {
    "type": "oauth2",
    "scopes": ["tools:read", "tools:write"],
    "authUrl": "https://auth.internal.example.com/oauth/authorize"
  },
  "capabilities": ["tools", "resources"],
  "tools": [
    {
      "name": "search_issues",
      "description": "Search GitHub issues by query"
    },
    {
      "name": "create_pr",
      "description": "Create a pull request"
    }
  ],
  "healthEndpoint": "/health",
  "maintainer": {
    "name": "Platform Team",
    "email": "platform@example.com"
  }
}
```

**Registry operations:**

```text
GET /v1/servers              → List all available servers
GET /v1/servers/github-mcp   → Get server details
POST /v1/servers             → Register a new server
PUT /v1/servers/github-mcp   → Update server metadata
DELETE /v1/servers/github-mcp→ Unregister a server
GET /v1/search?q=postgres    → Search servers by keyword
```

### Production Authentication Patterns

**Pattern 1: Gateway as OAuth Proxy**

The gateway handles OAuth 2.1 so individual servers don't need to:

```mermaid
sequenceDiagram
    participant H as Host
    participant G as Gateway
    participant A as OAuth Provider
    participant S as Server

    H->>G: Request (Bearer token)
    G->>A: Validate token (introspection)
    A-->>G: Token valid (scopes, user)
    G->>G: Enforce scope policy
    G->>S: Forward (no auth headers)
    S-->>G: Response
    G-->>H: Response
```

The server sees only the gateway's internal IP — it doesn't need to validate tokens.

**Pattern 2: API Key for Internal Servers**

For internal deployments, the gateway accepts a shared API key and maps it to a server allowlist:

```text
Host → Gateway: POST /mcp, Header: X-API-Key: sk-internal-abc123
Gateway → Database: Validate key → Team: "platform-team"
Gateway → Route: Only "platform-team" servers
```

**Pattern 3: mTLS for Zero-Trust**

Mutual TLS between host and gateway, and between gateway and server:

```text
Host ──mTLS──→ Gateway ──mTLS──→ Server A
                              ──→ Server B
```

No tokens, no shared secrets — identity is in the certificate.

---

## Load Balancing Strategies

**Round-robin**: Simple distribution across healthy server replicas. Works when all replicas are identical and requests are lightweight.

**Least-connections**: Route to the replica with the fewest active connections. Better for servers with variable request durations.

**Sticky sessions**: Route the same host to the same replica when session state is required. Use with caution — it reduces the benefits of horizontal scaling.

```mermaid
flowchart LR
    G["Gateway"] --> LB["Load Balancer"]
    LB --> R1["Server Replica 1"]
    LB --> R2["Server Replica 2"]
    LB --> R3["Server Replica 3"]
    LB -->|"Health check: 404"| R4["Server Replica 4<br/>Unhealthy — removed"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Key Equations

**Effective throughput with gateway:**

$$T_{eff} = \frac{N_{replicas} \times T_{per\_server}}{1 + L_{gateway}/L_{server}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Effective throughput = (number of servers × throughput per server) divided by a slowdown
    factor from the gateway. L_gateway/L_server is the fraction of total request time the gateway
    adds. If the gateway adds 5ms to a 100ms request, that's +5%, so throughput is 300/1.05 ≈
    286 req/s instead of 300. A fast gateway with slow servers barely dents throughput. A slow
    gateway in front of fast servers dominates total latency and significantly reduces throughput.
    This formula helps decide whether to add a gateway and how much to invest in gateway performance.

Read this as: effective throughput scales linearly with server replicas, discounted by the fraction of total latency spent in the gateway. If the gateway adds 5ms and the server takes 100ms, the discount is ~5%. If the server takes 5ms, the discount is ~50%.

| Symbol | Meaning |
|---|---|
| $N_{replicas}$ | Number of server replicas |
| $T_{per\_server}$ | Throughput of a single server replica |
| $L_{gateway}$ | Additional latency from gateway |
| $L_{server}$ | Server processing latency |

**Mini-example:** 3 replicas, each handling 100 req/s, L_gateway=10ms, L_server=50ms. T_eff = 3 × 100 / (1 + 10/50) = 300 / 1.2 = 250 req/s. The gateway imposes a 17% throughput penalty.

**Cache hit ratio for gateway-level caching:**

$$R_{cache} = \frac{L_{idempotent}}{L_{total}} \times P_{repeat}$$


Read this as: cache hit ratio is the fraction of idempotent (repeatable) operations multiplied by the probability those operations repeat. Read-only tools benefit most; write tools should never be cached.

| Symbol | Meaning |
|---|---|
| $L_{idempotent}$ | Number of idempotent (read-only) tool calls |
| $L_{total}$ | Total tool calls |
| $P_{repeat}$ | Probability the same call repeats |

???+ eli5 "🧸 Explain Like I'm 5"
    A gateway is like a school crossing guard. Without one, every kid (host) has to watch for cars themselves — some are careful, some aren't. With the guard, all kids cross at the same spot, the guard stops traffic (rate limiting), keeps a count of who crossed (audit), and if one crossing gets too crowded, sends kids to the next one over (load balancing). The guard adds a few seconds to each crossing, but makes everything safer and more organized.

---

## Code Implementation

### Basic MCP Gateway

```python
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class GatewayConfig:
    port: int = 8080
    rate_limit_per_user: int = 100
    rate_limit_window: int = 60  # seconds
    oauth_introspection_url: str = "https://auth.example.com/introspect"
    registry_url: str = "https://registry.internal.example.com"


@dataclass
class ServerRoute:
    name: str
    url: str
    healthy: bool = True
    last_health_check: float = 0.0
    active_connections: int = 0


class MCPGateway:
    """Centralized MCP gateway handling auth, rate limiting, and routing."""

    def __init__(self, config: GatewayConfig):
        self.config = config
        self.routes: dict[str, list[ServerRoute]] = defaultdict(list)
        self._rate_counts: dict[str, list[float]] = defaultdict(list)
        self._client = httpx.AsyncClient(timeout=10)

    async def validate_token(self, token: str) -> dict[str, Any]:
        """Validate OAuth token via introspection."""
        resp = await self._client.post(
            self.config.oauth_introspection_url,
            data={"token": token},
        )
        if resp.status_code != 200:
            raise PermissionError("Invalid token")
        return resp.json()

    async def discover_servers(self) -> list[dict]:
        """Fetch available servers from registry."""
        resp = await self._client.get(
            f"{self.config.registry_url}/v1/servers"
        )
        return resp.json()

    def check_rate_limit(self, user_id: str) -> bool:
        now = time.time()
        cutoff = now - self.config.rate_limit_window
        self._rate_counts[user_id] = [
            t for t in self._rate_counts[user_id] if t > cutoff
        ]
        if len(self._rate_counts[user_id]) >= self.config.rate_limit_per_user:
            return False
        self._rate_counts[user_id].append(now)
        return True

    def route_request(
        self, server_name: str
    ) -> ServerRoute | None:
        """Select a healthy server replica."""
        candidates = [
            r for r in self.routes[server_name] if r.healthy
        ]
        if not candidates:
            return None
        # Least-connections routing
        return min(candidates, key=lambda r: r.active_connections)

    async def proxy_request(
        self, server: ServerRoute, body: dict
    ) -> dict:
        """Forward JSON-RPC request to server and return response."""
        server.active_connections += 1
        try:
            resp = await self._client.post(
                server.url,
                json=body,
                headers={"Content-Type": "application/json"},
            )
            return resp.json()
        finally:
            server.active_connections -= 1

    async def health_check(self, server: ServerRoute) -> bool:
        """Check if a server is healthy."""
        try:
            resp = await self._client.get(
                f"{server.url}/health", timeout=5
            )
            return resp.status_code == 200
        except Exception:
            return False

    async def run_health_checks(self):
        """Periodically check all registered servers."""
        while True:
            for routes in self.routes.values():
                for route in routes:
                    healthy = await self.health_check(route)
                    if route.healthy and not healthy:
                        print(
                            f"Server {route.name} at {route.url} "
                            f"is DOWN"
                        )
                    route.healthy = healthy
            await asyncio.sleep(30)

    async def handle_request(
        self, token: str, server_name: str, body: dict
    ) -> dict:
        # Validate auth
        claims = await self.validate_token(token)
        user_id = claims.get("sub", "unknown")

        # Rate limit
        if not self.check_rate_limit(user_id):
            return {
                "jsonrpc": "2.0",
                "error": {
                    "code": -32000,
                    "message": "Rate limit exceeded",
                },
            }

        # Route
        server = self.route_request(server_name)
        if not server:
            return {
                "jsonrpc": "2.0",
                "error": {
                    "code": -32001,
                    "message": "No healthy server available",
                },
            }

        # Proxy
        result = await self.proxy_request(server, body)

        # Audit log
        self._audit_log(user_id, server_name, body, result)

        return result

    def _audit_log(
        self,
        user_id: str,
        server: str,
        request: dict,
        response: dict,
    ):
        entry = {
            "timestamp": time.time(),
            "user_id": user_id,
            "server": server,
            "method": request.get("method", "unknown"),
            "response_code": response.get("error", {}).get(
                "code", 0
            ),
        }
        print(f"AUDIT: {json.dumps(entry)}")
```

### Registry Server

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="MCP Server Registry")

# In-memory registry
registry: dict[str, dict] = {}


class ServerRegistration(BaseModel):
    name: str
    version: str
    description: str
    serverUrl: str
    transport: str = "streamable-http"
    auth: dict | None = None
    capabilities: list[str] = ["tools"]
    healthEndpoint: str = "/health"
    maintainer: dict | None = None


@app.get("/v1/servers")
def list_servers():
    return [
        {
            "name": name,
            "version": info["version"],
            "description": info["description"],
            "capabilities": info["capabilities"],
        }
        for name, info in registry.items()
    ]


@app.get("/v1/servers/{name}")
def get_server(name: str):
    if name not in registry:
        raise HTTPException(status_code=404, detail="Server not found")
    return registry[name]


@app.post("/v1/servers")
def register_server(server: ServerRegistration):
    if server.name in registry:
        raise HTTPException(
            status_code=409, detail="Server already registered"
        )
    registry[server.name] = server.model_dump()
    return {"status": "registered", "name": server.name}


@app.delete("/v1/servers/{name}")
def unregister_server(name: str):
    if name not in registry:
        raise HTTPException(status_code=404, detail="Server not found")
    del registry[name]
    return {"status": "unregistered", "name": name}


@app.get("/v1/search")
def search_servers(q: str = ""):
    results = []
    for name, info in registry.items():
        if q.lower() in name.lower() or q.lower() in info.get(
            "description", ""
        ).lower():
            results.append(
                {
                    "name": name,
                    "description": info["description"],
                    "capabilities": info["capabilities"],
                }
            )
    return results
```

### Gateway Client Integration

```python
class GatewayMCPClient:
    """MCP client that routes through a gateway."""

    def __init__(self, gateway_url: str, token: str):
        self.gateway_url = gateway_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient()

    async def call_server(
        self, server_name: str, method: str, params: dict | None = None
    ) -> dict:
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params or {},
        }
        resp = await self._client.post(
            f"{self.gateway_url}/{server_name}",
            json=body,
            headers=self.headers,
        )
        return resp.json()

    async def list_tools(self, server_name: str) -> dict:
        return await self.call_server(server_name, "tools/list")

    async def call_tool(
        self, server_name: str, tool: str, args: dict
    ) -> dict:
        return await self.call_server(
            server_name,
            "tools/call",
            {"name": tool, "arguments": args},
        )
```

---

## Interview Angle

**Q1: What problems does an MCP gateway solve?**

A: Authentication (single OAuth provider vs. each host managing tokens), rate limiting (centralized per-user quotas), audit logging (single log stream for all tool calls), health checking (gateway probes servers and removes unhealthy ones), load balancing (distribute across replicas), and server discovery (registry lets hosts find servers dynamically). Without a gateway, every host implements these independently with inconsistent policies.

**Q2: How does a gateway handle server discovery?**

A: The gateway integrates with an MCP server registry — a directory of available servers with metadata (name, URL, capabilities, auth requirements). Hosts query the gateway for available servers rather than hardcoding connection strings. The registry supports CRUD operations, search, and versioning. This is analogous to a service mesh control plane or an API gateway with a service registry.

**Q3: What's the latency impact of adding a gateway?**

A: One additional HTTP hop plus token validation — typically 5-15ms added to each request. For most LLM tool calls (500-2000ms), this is negligible. For high-frequency operations under 50ms, the gateway overhead becomes significant. Mitigations: caching (for idempotent tools), connection pooling, and co-locating the gateway with servers.

**Q4: How does multi-tenancy work through a gateway?**

A: The gateway authenticates the host, identifies the tenant from the token claims, and routes to the appropriate server instance. Each tenant gets isolated server resources (or isolated data access within shared servers). Tenant routing can be path-based, header-based, or token-claim-based. The gateway ensures Tenant A's data never reaches Tenant B's server.

**Q5: What happens when the gateway goes down?**

A: All MCP traffic stops. Production gateways should be deployed as a cluster (2+ instances behind a load balancer). The gateway should be stateless (or use external session storage) so any instance can handle any request. Implement circuit breakers so downstream servers can bypass the gateway in emergency mode.

**Q6: How does rate limiting differ at the gateway vs. the server?**

A: Gateway rate limiting is coarse-grained — per-user, per-server. Server rate limiting is fine-grained — per-tool, per-resource. Use both: the gateway prevents abuse at the user level; the server prevents resource exhaustion at the tool level. The gateway gives the first line of defense; the server gives the last.

**Q7: Can a gateway support multiple MCP protocol versions?**

A: Yes. The gateway can inspect the `protocolVersion` during initialization and route to version-compatible servers. For mixed-version deployments, the gateway maintains a version-to-server mapping. New protocol features degrade gracefully — the gateway doesn't need to understand every feature, just proxy the messages.

---

## Common Mistakes

- **No gateway health checks**: If the gateway doesn't probe server health, it routes to dead servers. Implement periodic health checks with automatic server removal.
- **Gateway becomes a bottleneck**: Single-instance gateway handles all traffic. Deploy as a cluster behind a load balancer. Ensure the gateway is stateless or uses shared session storage.
- **Sticky sessions without understanding trade-offs**: Sticky sessions prevent effective load balancing and complicate failover. Design servers to be stateless; use session IDs for state.
- **Registry without versioning**: Server schemas change. Without versioning, updating a server breaks existing hosts. Use semantic versioning and allow multiple versions to coexist.
- **Overly permissive gateway auth**: The gateway passes all authenticated requests to all servers. Enforce scope-based routing — a host authenticated for GitHub tools should not reach database servers.
- **No gateway-level caching**: Read-only, idempotent tools benefit from response caching. The gateway can cache results for a TTL (e.g., 30 seconds) and serve cached responses for identical requests.

---

## Connections

- **[MCP Deep Dive](mcp-deep-dive.md)**: The core protocol page. Gateways operate at the transport and host level, proxying standard MCP messages. The primitives (tools, resources, prompts) pass through unchanged.
- **[MCP Security](mcp-security.md)**: Gateways are the operational layer of MCP security. They enforce authentication, rate limiting, and audit — the checklist from the security page.
- **[MCP Transports](mcp-transports.md)**: Gateways require Streamable HTTP transport. stdio can't route through a gateway. The transport choice determines whether a gateway is viable.
- **[AI Gateways](../production-patterns/ai-gateways.md)**: General-purpose AI gateway patterns. MCP gateways share the same principles (auth, rate limiting, observability) but operate at the MCP protocol level rather than the API level.
- **[Agent Safety & Guardrails](agent-safety-guardrails.md)**: Gateways implement the safety policies that guardrails define — authentication, rate limiting, and audit logging are guardrail mechanisms.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary purpose of an MCP gateway?", "options": ["To convert MCP messages to REST API calls", "To centralize authentication, rate limiting, logging, and health checking for MCP servers", "To host large language models for MCP servers", "To replace MCP servers entirely"], "correct": 1, "explanation": "An MCP gateway is a reverse proxy that centralizes cross-cutting concerns: authentication (single OAuth provider), rate limiting (per-user quotas), audit logging (single log stream), health checking, and load balancing. It sits between hosts and servers and is transparent to the MCP protocol."}, {"question": "How does an MCP server registry work with a gateway?", "options": ["The registry replaces the gateway entirely", "The registry is a directory of available servers that the gateway queries for dynamic discovery", "The registry stores authentication tokens for all users", "The registry is only used for deployment, not runtime"], "correct": 1, "explanation": "The MCP server registry is a directory of available servers with metadata (name, URL, capabilities, auth). The gateway queries the registry to discover servers dynamically instead of requiring hosts to hardcode URLs. This enables service discovery analogous to an API gateway with a service registry."}, {"question": "What is the latency impact of adding an MCP gateway to a request?", "options": ["0ms — gateways are transparent", "Typically 5-15ms for the additional HTTP hop and token validation", "50-100ms due to protocol conversion", "500ms+ due to rate limit computation"], "correct": 1, "explanation": "A gateway adds one additional HTTP hop plus token validation overhead — typically 5-15ms. For most LLM tool calls (500-2000ms server execution), this is negligible. For sub-50ms high-frequency operations, the overhead becomes significant and may warrant direct connections or caching."}, {"question": "How does multi-tenancy work through an MCP gateway?", "options": ["Each tenant deploys their own gateway", "The gateway authenticates hosts, identifies the tenant from token claims, and routes to tenant-specific server instances", "Multi-tenancy is not supported through gateways", "The gateway uses the Host header to determine the tenant"], "correct": 1, "explanation": "The gateway authenticates the host via OAuth token introspection, extracts the tenant identity from token claims, and routes to the appropriate tenant-specific server instance or data context. This ensures Tenant A&#39;s data never reaches Tenant B&#39;s server."}, {"question": "What happens when a gateway routes to a server that fails health checks?", "options": ["The gateway retries three times, then crashes", "The gateway marks the server as unhealthy and routes to healthy replicas, periodically re-checking", "The gateway ignores health checks for production servers", "The gateway stops all traffic to prevent cascading failures"], "correct": 1, "explanation": "The gateway periodically probes server health endpoints. Unhealthy servers are removed from the routing pool, and requests go to healthy replicas. The gateway continues to re-check unhealthy servers and restores them when they recover. No healthy servers = error response to the host."}]'></div>

