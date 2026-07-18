---
title: "MCP Server from Scratch"
tags:
  - coding
  - genai
  - mcp
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# MCP Server from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [MCP Deep Dive](../../genai/agentic-systems/mcp-deep-dive.md)

## TL;DR

The Model Context Protocol (MCP) is an open standard that lets LLMs interact with external tools and data sources through a unified interface. At its core, MCP is JSON-RPC 2.0 over stdio with a capability negotiation handshake and a tool registry. We build a minimal MCP server from scratch in Python — no SDK, no dependencies beyond the standard library.

???+ eli5 "🧸 Explain Like I'm 5"
    MCP is like a power strip with a universal adapter: instead of every tool needing its own special plug to connect to an LLM, they all use the same socket. The LLM says "what tools can you offer?" and the server replies with a menu. The LLM picks one, sends the right inputs, and gets results back — like ordering from a standardized menu at any restaurant that uses the same kitchen protocol.

## Architecture

```mermaid
flowchart LR
    LLM["LLM Client"] -->|JSON-RPC| MCP["MCP Server"]
    MCP --> Handshake["Capability Handshake"]
    Handshake --> Tools["Tool Registry"]
    Tools --> Tool1["Tool A"]
    Tools --> Tool2["Tool B"]
    Tools --> Tool3["Tool C"]
    LLM -->|Call Tool| MCP
    MCP -->|Result| LLM

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Intuition

Think of an MCP server as a waiter in a restaurant. The LLM (client) places an order (tool call), the waiter (server) routes it to the kitchen (tool implementation), and brings back the dish (result). The handshake at the start is like the waiter showing you the menu — the server advertises what tools it offers, and the client confirms it understands the protocol.

!!! tip "Why No SDK?"
    The MCP Python SDK hides the protocol details behind decorators and framework code. Implementing from scratch reveals the actual wire format, the request/response lifecycle, and the error handling contract. Once you understand the raw protocol, using any SDK becomes trivial.

## How It Works

### Protocol Lifecycle

1. **Client sends `initialize`** with its capabilities and protocol version.
2. **Server responds** with its own capabilities (tools, resources, etc.) and protocol version.
3. **Client sends `initialized`** notification to confirm the handshake.
4. **Client sends `tools/list`** to discover available tools.
5. **Client sends `tools/call`** to execute a specific tool with arguments.
6. **Server responds** with tool results or errors.

### Message Format

Every message is a single line of JSON (newline-delimited JSON-RPC 2.0):

```json
{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {...}}
```

- **Request**: has `id` + `method` — expects a response with the same `id`.
- **Notification**: has `method` but no `id` — fire-and-forget, no response.
- **Response**: has `id` + `result` or `error` — sent back for requests.

### Error Codes

| Code | Meaning | When to Use |
|------|---------|-------------|
| -32600 | Invalid Request | Malformed JSON-RPC envelope |
| -32601 | Method Not Found | Unknown method name |
| -32602 | Invalid Params | Wrong parameter types or missing required fields |
| -32603 | Internal Error | Unexpected server-side failure |
| -32000 | Tool Execution Error | Tool raised an exception during execution |

## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Parse one message | $O(n)$ | $O(n)$ |
| List tools | $O(T)$ | $O(T)$ |
| Execute one tool | $O(f(n))$ | $O(f(n))$ |
| Full session | $O(M \cdot n)$ | $O(T + n)$ |

where $n$ = message size in bytes, $T$ = number of registered tools, $M$ = number of messages, $f(n)$ = tool-specific complexity.

!!! warning "Blocking I/O"
    Our implementation reads from stdin line-by-line, which blocks until input arrives. This is correct for stdio transport but would be wrong for a network-based server. Production MCP servers use async I/O (asyncio, uvloop) to handle concurrent clients.

=== "Full Implementation"

    ```python
    import sys
    import json
    from typing import Any, Callable
    
    
    # --- JSON-RPC 2.0 Message Types ---
    
    class JsonRpcRequest:
        """A JSON-RPC 2.0 request: has id + method, expects a response."""
    
        def __init__(self, id: int | str, method: str, params: dict | None = None):
            self.id = id
            self.method = method
            self.params = params or {}
    
        def to_response(self, result: Any) -> dict:
            return {"jsonrpc": "2.0", "id": self.id, "result": result}
    
        def to_error(self, code: int, message: str, data: Any = None) -> dict:
            error = {"code": code, "message": message}
            if data is not None:
                error["data"] = data
            return {"jsonrpc": "2.0", "id": self.id, "error": error}
    
    
    class JsonRpcNotification:
        """A JSON-RPC 2.0 notification: has method but no id, no response expected."""
    
        def __init__(self, method: str, params: dict | None = None):
            self.method = method
            self.params = params or {}
    
    
    # --- Error Codes (JSON-RPC 2.0 standard + MCP extension) ---
    
    ERROR_METHOD_NOT_FOUND = -32601
    ERROR_INVALID_PARAMS = -32602
    ERROR_INTERNAL = -32603
    ERROR_TOOL_EXECUTION = -32000
    
    
    # --- MCP Server ---
    
    class MCPServer:
        """
        Minimal MCP server over stdio transport.
    
        Supports:
        - initialize / initialized handshake
        - tools/list for tool discovery
        - tools/call for tool execution
        """
    
        def __init__(self, name: str = "mcp-from-scratch", version: str = "0.1.0"):
            self.name = name
            self.version = version
            self.tools: dict[str, dict] = {}        # name -> {description, inputSchema, fn}
            self._initialized = False
    
        # --- Tool Registration ---
    
        def tool(self, name: str, description: str, input_schema: dict):
            """Decorator to register a tool with name, description, and JSON Schema."""
            def decorator(fn: Callable):
                self.tools[name] = {
                    "description": description,
                    "inputSchema": input_schema,
                    "fn": fn,
                }
                return fn
            return decorator
    
        # --- Message Parsing ---
    
        def parse_message(self, raw: str) -> JsonRpcRequest | JsonRpcNotification:
            """
            Parse a raw JSON string into a Request or Notification.
    
            A request has an 'id' field; a notification does not.
            """
            data = json.loads(raw)
            method = data.get("method")
            if not method:
                raise ValueError("Missing 'method' field in JSON-RPC message")
    
            params = data.get("params")
    
            if "id" in data:
                return JsonRpcRequest(id=data["id"], method=method, params=params)
            else:
                return JsonRpcNotification(method=method, params=params)
    
        # --- Message Handling ---
    
        def handle_request(self, req: JsonRpcRequest) -> dict:
            """Dispatch a JSON-RPC request to the appropriate handler."""
            handlers = {
                "initialize": self._handle_initialize,
                "tools/list": self._handle_tools_list,
                "tools/call": self._handle_tools_call,
            }
    
            handler = handlers.get(req.method)
            if handler is None:
                return req.to_error(
                    ERROR_METHOD_NOT_FOUND,
                    f"Method not found: {req.method}",
                )
    
            try:
                return handler(req)
            except Exception as e:
                return req.to_error(ERROR_INTERNAL, f"Internal error: {e}")
    
        def handle_notification(self, notif: JsonRpcNotification) -> None:
            """Handle a JSON-RPC notification (no response)."""
            if notif.method == "initialized":
                self._initialized = True
            # Unknown notifications are silently ignored per the spec
    
        # --- Protocol Handlers ---
    
        def _handle_initialize(self, req: JsonRpcRequest) -> dict:
            """Respond to the initialize request with server capabilities."""
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {},
                },
                "serverInfo": {
                    "name": self.name,
                    "version": self.version,
                },
            }
            return req.to_response(result)
    
        def _handle_tools_list(self, req: JsonRpcRequest) -> dict:
            """Return the list of all registered tools."""
            tool_list = []
            for name, tool_def in self.tools.items():
                tool_list.append({
                    "name": name,
                    "description": tool_def["description"],
                    "inputSchema": tool_def["inputSchema"],
                })
            return req.to_response({"tools": tool_list})
    
        def _handle_tools_call(self, req: JsonRpcRequest) -> dict:
            """Execute a tool by name with the given arguments."""
            params = req.params
    
            tool_name = params.get("name")
            if not tool_name:
                return req.to_error(
                    ERROR_INVALID_PARAMS,
                    "Missing required parameter: 'name'",
                )
    
            if tool_name not in self.tools:
                return req.to_error(
                    ERROR_INVALID_PARAMS,
                    f"Unknown tool: {tool_name}",
                )
    
            arguments = params.get("arguments", {})
            if not isinstance(arguments, dict):
                return req.to_error(
                    ERROR_INVALID_PARAMS,
                    "'arguments' must be an object",
                )
    
            tool_fn = self.tools[tool_name]["fn"]
    
            try:
                result = tool_fn(**arguments)
            except TypeError as e:
                return req.to_error(
                    ERROR_INVALID_PARAMS,
                    f"Invalid arguments for tool '{tool_name}': {e}",
                )
            except Exception as e:
                return req.to_error(
                    ERROR_TOOL_EXECUTION,
                    f"Tool '{tool_name}' execution failed: {e}",
                )
    
            return req.to_response({
                "content": [{"type": "text", "text": str(result)}],
            })
    
        # --- Main Loop ---
    
        def run(self):
            """
            Read JSON-RPC messages from stdin, dispatch, write responses to stdout.
    
            Each message is a single line of JSON (newline-delimited).
            """
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
    
                try:
                    message = self.parse_message(line)
                except (json.JSONDecodeError, ValueError) as e:
                    error_resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {e}"},
                    }
                    self._send(error_resp)
                    continue
    
                if isinstance(message, JsonRpcNotification):
                    self.handle_notification(message)
                else:
                    response = self.handle_request(message)
                    self._send(response)
    
        def _send(self, message: dict):
            """Write a JSON message to stdout as a single line and flush."""
            sys.stdout.write(json.dumps(message) + "\n")
            sys.stdout.flush()
    
    
    # --- Demo Server ---
    
    server = MCPServer()
    
    
    @server.tool(
        name="add",
        description="Add two numbers together",
        input_schema={
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "First number"},
                "b": {"type": "number", "description": "Second number"},
            },
            "required": ["a", "b"],
        },
    )
    def add(a: float, b: float) -> float:
        return a + b
    
    
    @server.tool(
        name="greet",
        description="Generate a greeting message",
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name to greet"},
            },
            "required": ["name"],
        },
    )
    def greet(name: str) -> str:
        return f"Hello, {name}! Welcome to MCP from scratch."
    
    
    @server.tool(
        name="fibonacci",
        description="Calculate the nth Fibonacci number",
        input_schema={
            "type": "object",
            "properties": {
                "n": {"type": "integer", "description": "Index in the Fibonacci sequence (0-indexed)"},
            },
            "required": ["n"],
        },
    )
    def fibonacci(n: int) -> int:
        if n < 0:
            raise ValueError("n must be non-negative")
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a
    
    
    if __name__ == "__main__":
        server.run()
    
    ```

=== "Step-by-Step"

    ### 1. JSON-RPC Message Parsing

    The `parse_message` method distinguishes requests from notifications by checking for the `id` field. This is the single most important distinction in the protocol — requests need a response, notifications do not. Getting this wrong causes the client to hang waiting for a response that never comes, or to receive an unexpected response.

    ```python
    # --- JSON-RPC 2.0 Message Types ---
    ```

    ### 2. Capability Negotiation

    The `initialize` / `initialized` handshake is the MCP-specific layer on top of JSON-RPC. The client sends its protocol version and capabilities, and the server responds with its own. This lets both sides agree on what features are supported before any tool calls happen.

    ### 3. Tool Registration via Decorator

    The `@server.tool(...)` decorator stores the tool's metadata (name, description, JSON Schema) alongside its implementation function. This is a clean pattern: the schema is declared at the same point as the code, making it impossible for them to drift apart.

    ```python
        # --- Tool Registration ---
    ```

    ### 4. Tool Execution with Validation

    When `tools/call` arrives, the server looks up the tool by name, extracts the arguments, and calls the function with `**arguments`. The `try/except TypeError` catches argument mismatches (wrong names, missing required args), while the broader `except Exception` catches runtime errors in the tool itself. Both produce proper JSON-RPC errors.

    ```python
        # --- Tool Registration ---
    ```

    ### 5. Newline-Delimited Transport

    Each message is exactly one line of JSON followed by a newline. The `for line in sys.stdin` loop handles this naturally. The `_send` method appends `\n` and flushes to ensure the client receives the response immediately.



## Test the Implementation

Save the code above as `mcp_server.py`, then run these commands:

**1. Initialize handshake:**

```bash
echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}}' | python mcp_server.py
```

Expected output:
```json
{"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "mcp-from-scratch", "version": "0.1.0"}}}
```

**2. List all tools:**

```bash
echo '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' | python mcp_server.py
```

Expected output (formatted):
```json
{"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "add", "description": "Add two numbers together", "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}, {"name": "greet", "description": "Generate a greeting message", "inputSchema": {...}}, {"name": "fibonacci", "description": "Calculate the nth Fibonacci number", "inputSchema": {...}}]}}
```

**3. Call a tool:**

```bash
echo '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"add","arguments":{"a":17,"b":25}}}' | python mcp_server.py
```

Expected output:
```json
{"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "42.0"}]}}
```

**4. Test error handling — unknown method:**

```bash
echo '{"jsonrpc":"2.0","id":4,"method":"unknown/method","params":{}}' | python mcp_server.py
```

Expected output:
```json
{"jsonrpc": "2.0", "id": 4, "error": {"code": -32601, "message": "Method not found: unknown/method"}}
```

**5. Test error handling — tool execution failure:**

```bash
echo '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"fibonacci","arguments":{"n":-1}}}' | python mcp_server.py
```

Expected output:
```json
{"jsonrpc": "2.0", "id": 5, "error": {"code": -32000, "message": "Tool 'fibonacci' execution failed: n must be non-negative"}}
```

**6. Full session with multiple messages:**

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}}\n{"jsonrpc":"2.0","method":"initialized"}\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"greet","arguments":{"name":"World"}}}\n' | python mcp_server.py
```

This sends initialize, initialized (notification), tools/list, and tools/call in a single pipeline.

## What the Interviewer is Testing

!!! info "What Interviewers Want to Hear"
    - MCP is JSON-RPC 2.0 with a specific lifecycle: handshake, discovery, execution
    - Requests have `id` (expect response), notifications do not (fire-and-forget)
    - Tool registration should be declarative — name, description, and JSON Schema in one place
    - Error handling must distinguish protocol errors (method not found, invalid params) from tool errors (execution failure)
    - Stdout must be flushed after every response, or the client hangs
    - The `initialize` / `initialized` handshake is not optional — it's how capability negotiation works

**Common question phrasings:**

- "How would you implement an MCP server without using the SDK?"
- "What's the difference between a JSON-RPC request and a notification?"
- "Walk me through the MCP handshake lifecycle."
- "How does tool discovery work in MCP?"

## Common Bugs

!!! warning "Watch Out"
    - **Not distinguishing requests from notifications**: If you respond to a notification, the client receives an unexpected message. If you don't respond to a request, the client hangs forever. Check for `id` to decide.
    - **Blocking on stdin**: `sys.stdin.read()` blocks until EOF. Use `for line in sys.stdin` which yields one line at a time. For production servers, use async I/O.
    - **Incorrect error codes**: JSON-RPC 2.0 defines specific codes (-32600 through -32699 for standard, -32000 through -32099 for server-defined). Mixing these up breaks client error handling.
    - **Forgetting to flush stdout**: `sys.stdout.write(...)` buffers by default. Without `flush()`, the response sits in the buffer and the client never receives it. This is the #1 "works in testing, fails in production" bug.
    - **Not wrapping tool execution in try/except**: A tool that raises an unhandled exception crashes the entire server. Always catch exceptions and return a proper JSON-RPC error.
    - **Missing `jsonrpc` field**: Every JSON-RPC 2.0 message must include `"jsonrpc": "2.0"`. Omitting it makes the message invalid and some clients will reject it.
    - **Responding to notifications**: Notifications (no `id`) must not receive a response. Sending a response to a notification violates the protocol and can confuse the client's message correlation logic.

## Connections

- **Prerequisite:** [BPE Tokenizer](bpe-tokenizer.md) — tokenized input is what gets sent to LLMs, which then call MCP tools
- **Related:** [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification) — the wire protocol underlying MCP
- **Next:** Tool-calling LLMs use MCP servers to extend their capabilities — understanding the protocol demystifies how agents interact with external systems

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between a JSON-RPC request and a notification?", "options": ["Requests use POST, notifications use GET", "Requests have an &#39;id&#39; field and expect a response; notifications have no &#39;id&#39; and expect no response", "Requests are synchronous, notifications are asynchronous", "Requests contain a &#39;method&#39; field, notifications do not"], "correct": 1, "explanation": "The presence of the &#39;id&#39; field is the sole discriminator. If &#39;id&#39; exists, it&#39;s a request and the server must respond with the same &#39;id&#39;. If &#39;id&#39; is absent, it&#39;s a notification — the server must not respond, and the client is not waiting for one."}, {"question": "Why must you call sys.stdout.flush() after writing a response?", "options": ["To ensure the response is encoded in UTF-8", "To prevent the output buffer from holding the response until it fills up, which would cause the client to hang waiting", "To add a newline delimiter to the message", "To reset the stdin buffer for the next message"], "correct": 1, "explanation": "Python&#39;s sys.stdout is line-buffered when connected to a pipe (not a terminal). Without flush(), the response stays in the buffer indefinitely. The client reads from the pipe and sees nothing, causing a deadlock. Calling flush() forces the buffer to be written to the underlying file descriptor immediately."}, {"question": "What error code should you return when a client calls a method that doesn&#39;t exist?", "options": ["-32600 (Invalid Request)", "-32601 (Method Not Found)", "-32602 (Invalid Params)", "-32000 (Server Error)"], "correct": 1, "explanation": "JSON-RPC 2.0 reserves -32601 specifically for &#39;Method not found&#39;. -32600 is for malformed JSON-RPC envelopes, -32602 is for wrong parameter types, and -32000 is for server-defined errors (we use it for tool execution failures). Using the wrong code breaks client-side error handling logic."}, {"question": "During the MCP handshake, what is the purpose of the &#39;initialized&#39; notification?", "options": ["It carries the client&#39;s tool preferences", "It confirms the client received the server&#39;s capabilities and is ready to proceed", "It triggers the server to start listening for requests", "It authenticates the client to the server"], "correct": 1, "explanation": "The &#39;initialized&#39; notification is a confirmation signal. After the server responds to &#39;initialize&#39; with its capabilities, the client sends &#39;initialized&#39; (with no id, so no response) to acknowledge it received and processed the server&#39;s capabilities. Only after this does tool listing and calling begin."}, {"question": "What happens if a tool function raises an exception during execution?", "options": ["The server crashes and stops responding", "The server returns a JSON-RPC error with code -32000 and a message describing the failure", "The server returns an empty result", "The server retries the tool call automatically"], "correct": 1, "explanation": "Tool execution errors must be caught and converted to JSON-RPC errors. Using code -32000 (the start of the server-defined range) signals this is a tool-level failure, not a protocol error. The error message should describe what went wrong so the client (or LLM) can decide whether to retry or report the failure."}]'></div>

## Try It Yourself

<div class="playground" data-code="import json
import sys
from io import StringIO

class MCPServer:
    def __init__(self, name, version=\"1.0.0\"):
        self.name = name
        self.version = version
        self.tools = {}
        self.capabilities = {\"tools\": {\"listChanged\": False}}
    
    def register_tool(self, name, description, input_schema):
        \"\"\"Register a tool with the server.\"\"\"
        self.tools[name] = {
            \"name\": name,
            \"description\": description,
            \"inputSchema\": input_schema
        }
    
    def handle_request(self, request):
        \"\"\"Handle a JSON-RPC request.\"\"\"
        method = request.get(\"method\")
        params = request.get(\"params\", {})
        id = request.get(\"id\")
        
        # Handle initialize
        if method == \"initialize\":
            return self._handle_initialize(id, params)
        
        # Handle tools/list
        elif method == \"tools/list\":
            return self._handle_tools_list(id)
        
        # Handle tools/call
        elif method == \"tools/call\":
            return self._handle_tools_call(id, params)
        
        # Method not found
        else:
            return self._error(id, -32601, f\"Method not found: {method}\")
    
    def _handle_initialize(self, id, params):
        return {
            \"jsonrpc\": \"2.0\",
            \"id\": id,
            \"result\": {
                \"protocolVersion\": \"2024-11-05\",
                \"capabilities\": self.capabilities,
                \"serverInfo\": {
                    \"name\": self.name,
                    \"version\": self.version
                }
            }
        }
    
    def _handle_tools_list(self, id):
        return {
            \"jsonrpc\": \"2.0\",
            \"id\": id,
            \"result\": {
                \"tools\": list(self.tools.values())
            }
        }
    
    def _handle_tools_call(self, id, params):
        tool_name = params.get(\"name\")
        arguments = params.get(\"arguments\", {})
        
        if tool_name not in self.tools:
            return self._error(id, -32602, f\"Tool not found: {tool_name}\")
        
        try:
            # Execute tool
            result = self.tools[tool_name][\"function\"](arguments)
            return {
                \"jsonrpc\": \"2.0\",
                \"id\": id,
                \"result\": {
                    \"content\": [{\"type\": \"text\", \"text\": str(result)}]
                }
            }
        except Exception as e:
            return self._error(id, -32000, f\"Tool execution error: {str(e)}\")
    
    def _error(self, id, code, message):
        return {
            \"jsonrpc\": \"2.0\",
            \"id\": id,
            \"error\": {\"code\": code, \"message\": message}
        }

# Example usage
server = MCPServer(\"demo-server\", \"1.0.0\")

# Register tools
server.register_tool(
    \"add\",
    \"Add two numbers\",
    {\"type\": \"object\", \"properties\": {\"a\": {\"type\": \"number\"}, \"b\": {\"type\": \"number\"}}}
)
server.tools[\"add\"][\"function\"] = lambda args: args[\"a\"] + args[\"b\"]

server.register_tool(
    \"greet\",
    \"Greet a person\",
    {\"type\": \"object\", \"properties\": {\"name\": {\"type\": \"string\"}}}
)
server.tools[\"greet\"][\"function\"] = lambda args: f\"Hello, {args['name']}!\"

# Simulate client requests
print('=== MCP Server Demo ===')
print()

# 1. Initialize
init_request = {\"jsonrpc\": \"2.0\", \"id\": 1, \"method\": \"initialize\", \"params\": {}}
init_response = server.handle_request(init_request)
print('1. Initialize:')
print(f'   Server: {init_response[\"result\"][\"serverInfo\"][\"name\"]}')
print(f'   Version: {init_response[\"result\"][\"serverInfo\"][\"version\"]}')
print()

# 2. List tools
list_request = {\"jsonrpc\": \"2.0\", \"id\": 2, \"method\": \"tools/list\"}
list_response = server.handle_request(list_request)
print('2. Available tools:')
for tool in list_response[\"result\"][\"tools\"]:
    print(f'   - {tool[\"name\"]}: {tool[\"description\"]}')
print()

# 3. Call tool
call_request = {\"jsonrpc\": \"2.0\", \"id\": 3, \"method\": \"tools/call\", \"params\": {\"name\": \"add\", \"arguments\": {\"a\": 5, \"b\": 3}}}
call_response = server.handle_request(call_request)
print('3. Call add(5, 3):')
print(f'   Result: {call_response[\"result\"][\"content\"][0][\"text\"]}')
print()

# 4. Call another tool
call_request2 = {\"jsonrpc\": \"2.0\", \"id\": 4, \"method\": \"tools/call\", \"params\": {\"name\": \"greet\", \"arguments\": {\"name\": \"World\"}}}
call_response2 = server.handle_request(call_request2)
print('4. Call greet(\"World\"):')
print(f'   Result: {call_response2[\"result\"][\"content\"][0][\"text\"]}')
\"></div>

<div class="flashcard-deck" data-deck-id="mcp-server" data-cards='[{"front": "What is the key difference between a JSON-RPC request and a notification?", "back": "Requests have an 'id' field and expect a response. Notifications have no 'id' and expect no response (fire-and-forget)."}, {"front": "Why must sys.stdout.flush() be called after writing an MCP response?", "back": "Python's stdout is line-buffered when piped. Without flush(), the response stays in the buffer and the client never receives it, causing a deadlock."}, {"front": "What error code should you return when a client calls an unknown method?", "back": "-32601 (Method Not Found). JSON-RPC 2.0 reserves this code specifically for unknown methods."}, {"front": "What is the MCP initialize/initialized handshake?", "back": "The client sends 'initialize' with its capabilities and protocol version. The server responds with its capabilities. The client then sends 'initialized' notification to confirm."}, {"front": "Why must tool execution be wrapped in try/except in MCP?", "back": "A tool that raises an unhandled exception crashes the entire server. Always catch exceptions and return a proper JSON-RPC error (-32000 for tool execution errors)."}, {"front": "What transport does MCP use by default?", "back": "Newline-delimited JSON-RPC 2.0 over stdio. Each message is a single line of JSON followed by a newline. Production servers may use async I/O over network."}]'></div>

