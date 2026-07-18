---
title: "A2A Server from Scratch"
tags:
  - coding
  - genai
  - a2a
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# A2A Server from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [A2A Deep Dive](../../genai/agentic-systems/a2a-deep-dive.md)

## TL;DR

The Agent-to-Agent (A2A) protocol is Google's open standard for agent interoperability. It defines a JSON-RPC 2.0 interface over HTTP that lets any agent discover, communicate with, and delegate tasks to any other agent — regardless of framework. We implement a fully A2A-compliant server from scratch using only Python's standard library `http.server`, covering the agent card, task lifecycle, and SSE streaming.

???+ eli5 "🧸 Explain Like I'm 5"
    A2A is like a universal phone standard: instead of every company building its own proprietary walkie-talkie, every agent speaks the same language so any agent can call any other agent. One agent says "hey, I have a task that needs a research specialist," looks up the specialist's phone number in a shared directory (the agent card), and sends a message in a format they both understand. Building a server from scratch means writing the "phone exchange" yourself so you understand every call that goes through it.

## Intuition

Think of A2A as a universal job ticket system for AI agents. A client agent sends a task (like "summarize this document") to a server agent. The server accepts it, works on it, and returns the result. The protocol standardizes everything: how you discover what an agent can do (the Agent Card), how you send tasks (JSON-RPC), how tasks progress through states (submitted → working → completed/failed), and how you get real-time updates (Server-Sent Events).

!!! tip "Why A2A Matters"
    Without a standard protocol, every agent framework is an island. A LangChain agent can't talk to an AutoGen agent. A2A is the HTTP of agent communication — a shared contract that lets any two agents interoperate.

## Architecture

```mermaid
flowchart LR
    Client["Client Agent"] -->|JSON-RPC| Server["A2A Server"]
    Server --> Card["Agent Card<br>/.well-known/agent.json"]
    Server --> Tasks["Task Manager"]
    Tasks --> State["State Machine<br>submitted→working→completed"]
    Tasks --> SSE["SSE Streaming"]
    Client -->|Discover| Card

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### 1. Agent Discovery

Every A2A server exposes an Agent Card at `/.well-known/agent.json`. This JSON document describes the agent's identity, capabilities, skills, and supported input/output modes. Clients fetch this to learn what the agent can do before sending any tasks.

### 2. Task Lifecycle

Tasks follow a strict state machine:

```text
submitted → working → completed
                   ↘ failed
```

Each task has a unique ID, a status, a history of messages, and optional artifacts (files, structured data) produced during processing.

### 3. JSON-RPC Dispatch

All task operations are JSON-RPC 2.0 calls to `/a2a`. The server inspects the `method` field to route requests:

| Method | Description |
|--------|-------------|
| `tasks/send` | Send a message to a task, get the result synchronously |
| `tasks/get` | Retrieve current task state and artifacts |
| `tasks/sendSubscribe` | Send a message and receive updates via SSE |

### 4. SSE Streaming

For real-time updates, `tasks/sendSubscribe` returns a `text/event-stream` response. The server pushes `TaskStatusUpdateEvent` and `TaskArtifactUpdateEvent` messages as the task progresses, then closes the stream.

## Key Equations

The JSON-RPC 2.0 request envelope:

```json
{
  "jsonrpc": "2.0",
  "id": "<request-id>",
  "method": "<method-name>",
  "params": { ... }
}
```

The SSE wire format for streaming:

```text
event: TaskStatusUpdateEvent
data: {"jsonrpc":"2.0","method":"tasks/statusUpdate","params":{...}}

event: TaskArtifactUpdateEvent
data: {"jsonrpc":"2.0","method":"tasks/artifactUpdate","params":{...}}

```

Each event block is terminated by `\n\n`. The `event:` line names the event type; `data:` carries the JSON payload.

## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Agent card lookup | $O(1)$ | $O(S)$ card size |
| Task creation | $O(1)$ | $O(H)$ per task |
| Task lookup | $O(1)$ | $O(1)$ hash lookup |
| Message append | $O(1)$ | $O(M)$ message size |
| SSE stream | $O(E)$ events | $O(E)$ buffered |

where $S$ = agent card size, $H$ = history depth, $M$ = message payload, $E$ = number of events streamed.

!!! warning "In-Memory Only"
    This implementation stores tasks in a Python dict — everything vanishes on restart. Production systems need persistent storage, authentication, and multi-tenant isolation.

=== "Full Implementation"

    ```python
    import json
    import uuid
    from http.server import HTTPServer, BaseHTTPRequestHandler
    from datetime import datetime, timezone
    
    
    # ---------------------------------------------------------------------------
    # Agent Card — describes what this agent can do
    # ---------------------------------------------------------------------------
    
    AGENT_CARD = {
        "name": "echo-agent",
        "description": "A minimal A2A agent that echoes messages back and summarizes documents.",
        "url": "http://localhost:8000",
        "version": "1.0.0",
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "skills": [
            {
                "id": "echo",
                "name": "Echo",
                "description": "Echoes the user's message back as the agent's response.",
                "tags": ["echo", "test"],
            }
        ],
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
    }
    
    
    # ---------------------------------------------------------------------------
    # In-memory task store
    # ---------------------------------------------------------------------------
    
    tasks: dict[str, dict] = {}
    
    
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
    
    
    # ---------------------------------------------------------------------------
    # Task state machine
    # ---------------------------------------------------------------------------
    
    VALID_TRANSITIONS = {
        "submitted": {"working", "failed"},
        "working": {"completed", "failed"},
        "completed": set(),
        "failed": set(),
    }
    
    
    class TaskError(Exception):
        def __init__(self, code: int, message: str):
            self.code = code
            self.message = message
    
    
    def create_task(task_id: str | None = None) -> dict:
        tid = task_id or str(uuid.uuid4())
        if tid in tasks:
            raise TaskError(-32001, f"Task {tid} already exists")
        task = {
            "id": tid,
            "status": {
                "state": "submitted",
                "timestamp": now_iso(),
            },
            "history": [],
            "artifacts": [],
        }
        tasks[tid] = task
        return task
    
    
    def transition_task(task: dict, new_state: str) -> None:
        current = task["status"]["state"]
        if new_state not in VALID_TRANSITIONS.get(current, set()):
            raise TaskError(
                -32002,
                f"Invalid transition: {current} → {new_state}",
            )
        task["status"]["state"] = new_state
        task["status"]["timestamp"] = now_iso()
    
    
    def append_message(task: dict, role: str, text: str) -> None:
        task["history"].append({
            "role": role,
            "parts": [{"type": "text", "text": text}],
            "timestamp": now_iso(),
        })
    
    
    def process_message(user_text: str) -> tuple[str, list[dict]]:
        """Run the agent's 'logic' on a user message. Returns (response_text, artifacts)."""
        if user_text.strip().lower().startswith("summarize:"):
            doc = user_text.strip()[len("summarize:"):].strip()
            words = doc.split()
            summary = " ".join(words[:20]) + ("..." if len(words) > 20 else "")
            artifacts = [{
                "name": "summary.txt",
                "parts": [{"type": "text", "text": summary}],
            }]
            return f"I've summarized the document into {len(words[:20])} words.", artifacts
        return f"Echo: {user_text}", []
    
    
    # ---------------------------------------------------------------------------
    # JSON-RPC dispatch
    # ---------------------------------------------------------------------------
    
    def jsonrpc_error(request_id, code: int, message: str) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }
    
    
    def jsonrpc_result(request_id, result) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": result,
        }
    
    
    def handle_tasks_send(request_id, params: dict) -> dict:
        task_id = params.get("id") or str(uuid.uuid4())
        message = params.get("message", {})
        parts = message.get("parts", [])
        user_text = ""
        for part in parts:
            if part.get("type") == "text":
                user_text += part.get("text", "")
    
        # Create or retrieve task
        if task_id in tasks:
            task = tasks[task_id]
        else:
            task = create_task(task_id)
    
        # Append user message to history
        append_message(task, "user", user_text)
    
        # Transition: submitted → working
        if task["status"]["state"] == "submitted":
            transition_task(task, "working")
    
        # Process the message
        response_text, artifacts = process_message(user_text)
    
        # Append agent response to history
        append_message(task, "agent", response_text)
    
        # Attach artifacts
        task["artifacts"].extend(artifacts)
    
        # Transition: working → completed
        transition_task(task, "completed")
    
        return jsonrpc_result(request_id, task)
    
    
    def handle_tasks_get(request_id, params: dict) -> dict:
        task_id = params.get("id")
        if not task_id:
            return jsonrpc_error(request_id, -32602, "Missing task id")
        task = tasks.get(task_id)
        if not task:
            return jsonrpc_error(request_id, -32003, f"Task {task_id} not found")
        return jsonrpc_result(request_id, task)
    
    
    def dispatch(request_id, method: str, params: dict) -> dict:
        if method == "tasks/send":
            return handle_tasks_send(request_id, params)
        elif method == "tasks/get":
            return handle_tasks_get(request_id, params)
        else:
            return jsonrpc_error(request_id, -32601, f"Method not found: {method}")
    
    
    # ---------------------------------------------------------------------------
    # SSE helpers
    # ---------------------------------------------------------------------------
    
    def sse_event(event_type: str, data: dict) -> bytes:
        """Format one SSE event block."""
        lines = [
            f"event: {event_type}",
            f"data: {json.dumps(data)}",
            "",  # blank line terminates the event
            "",
        ]
        return "\n".join(lines).encode("utf-8")
    
    
    def sse_status_event(task: dict) -> bytes:
        return sse_event("TaskStatusUpdateEvent", {
            "jsonrpc": "2.0",
            "method": "tasks/statusUpdate",
            "params": {
                "id": task["id"],
                "status": task["status"],
            },
        })
    
    
    def sse_artifact_event(task_id: str, artifact: dict) -> bytes:
        return sse_event("TaskArtifactUpdateEvent", {
            "jsonrpc": "2.0",
            "method": "tasks/artifactUpdate",
            "params": {
                "id": task_id,
                "artifact": artifact,
            },
        })
    
    
    def handle_tasks_send_subscribe(request_id, params: dict, handler: BaseHTTPRequestHandler) -> None:
        """Handle tasks/sendSubscribe — stream results via SSE."""
        task_id = params.get("id") or str(uuid.uuid4())
        message = params.get("message", {})
        parts = message.get("parts", [])
        user_text = ""
        for part in parts:
            if part.get("type") == "text":
                user_text += part.get("text", "")
    
        # Create or retrieve task
        if task_id in tasks:
            task = tasks[task_id]
        else:
            task = create_task(task_id)
    
        append_message(task, "user", user_text)
    
        # Send HTTP headers for SSE
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "keep-alive")
        handler.end_headers()
    
        # Event 1: transition to working
        transition_task(task, "working")
        handler.wfile.write(sse_status_event(task))
        handler.wfile.flush()
    
        # Process the message
        response_text, artifacts = process_message(user_text)
        append_message(task, "agent", response_text)
    
        # Event 2: stream each artifact
        for artifact in artifacts:
            task["artifacts"].append(artifact)
            handler.wfile.write(sse_artifact_event(task_id, artifact))
            handler.wfile.flush()
    
        # Event 3: transition to completed
        transition_task(task, "completed")
        handler.wfile.write(sse_status_event(task))
        handler.wfile.flush()
    
    
    # ---------------------------------------------------------------------------
    # HTTP request handler
    # ---------------------------------------------------------------------------
    
    class A2AHandler(BaseHTTPRequestHandler):
    
        def do_GET(self):
            if self.path == "/.well-known/agent.json":
                body = json.dumps(AGENT_CARD, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404, "Not found")
    
        def do_POST(self):
            if self.path != "/a2a":
                self.send_error(404, "Not found")
                return
    
            content_length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(content_length)
    
            try:
                request = json.loads(raw)
            except json.JSONDecodeError:
                body = json.dumps(jsonrpc_error(None, -32700, "Parse error")).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
    
            request_id = request.get("id")
            method = request.get("method", "")
            params = request.get("params", {})
    
            if method == "tasks/sendSubscribe":
                handle_tasks_send_subscribe(request_id, params, self)
                return
    
            try:
                response = dispatch(request_id, method, params)
            except TaskError as e:
                response = jsonrpc_error(request_id, e.code, e.message)
    
            body = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    
        def log_message(self, format, *args):
            print(f"[{now_iso()}] {format % args}")
    
    
    # ---------------------------------------------------------------------------
    # Entry point
    # ---------------------------------------------------------------------------
    
    def main():
        server = HTTPServer(("0.0.0.0", 8000), A2AHandler)
        print("A2A server listening on http://localhost:8000")
        print("Agent card: http://localhost:8000/.well-known/agent.json")
        print("JSON-RPC endpoint: POST http://localhost:8000/a2a")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")
            server.server_close()
    
    
    if __name__ == "__main__":
        main()
    
    ```

=== "Step-by-Step"

    ### Step 1

    ```python
    import json
    import uuid
    from http.server import HTTPServer, BaseHTTPRequestHandler
    from datetime import datetime, timezone
    # ---------------------------------------------------------------------------
    # Agent Card — describes what this agent can do
    # ---------------------------------------------------------------------------
    AGENT_CARD = {
        "name": "echo-agent",
        "description": "A minimal A2A agent that echoes messages back and summarizes documents.",
        "url": "http://localhost:8000",
        "version": "1.0.0",
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "skills": [
            {
                "id": "echo",
                "name": "Echo",
                "description": "Echoes the user's message back as the agent's response.",
                "tags": ["echo", "test"],
            }
        ],
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
    }
    # ---------------------------------------------------------------------------
    # In-memory task store
    # ---------------------------------------------------------------------------
    tasks: dict[str, dict] = {}
    ```

    ### now_iso

    ```python
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
    # ---------------------------------------------------------------------------
    # Task state machine
    # ---------------------------------------------------------------------------
    VALID_TRANSITIONS = {
        "submitted": {"working", "failed"},
        "working": {"completed", "failed"},
        "completed": set(),
        "failed": set(),
    }
    ```

    ### TaskError

    ```python
    class TaskError(Exception):
    ```

    ### __init__

    ```python
        def __init__(self, code: int, message: str):
            self.code = code
            self.message = message
    ```

    ### create_task

    ```python
    def create_task(task_id: str | None = None) -> dict:
        tid = task_id or str(uuid.uuid4())
        if tid in tasks:
            raise TaskError(-32001, f"Task {tid} already exists")
        task = {
            "id": tid,
            "status": {
                "state": "submitted",
                "timestamp": now_iso(),
            },
            "history": [],
            "artifacts": [],
        }
        tasks[tid] = task
        return task
    ```

    ### transition_task

    ```python
    def transition_task(task: dict, new_state: str) -> None:
        current = task["status"]["state"]
        if new_state not in VALID_TRANSITIONS.get(current, set()):
            raise TaskError(
                -32002,
                f"Invalid transition: {current} → {new_state}",
            )
        task["status"]["state"] = new_state
        task["status"]["timestamp"] = now_iso()
    ```

    ### append_message

    ```python
    def append_message(task: dict, role: str, text: str) -> None:
        task["history"].append({
            "role": role,
            "parts": [{"type": "text", "text": text}],
            "timestamp": now_iso(),
        })
    ```

    ### process_message

    ```python
    def process_message(user_text: str) -> tuple[str, list[dict]]:
        """Run the agent's 'logic' on a user message. Returns (response_text, artifacts)."""
        if user_text.strip().lower().startswith("summarize:"):
            doc = user_text.strip()[len("summarize:"):].strip()
            words = doc.split()
            summary = " ".join(words[:20]) + ("..." if len(words) > 20 else "")
            artifacts = [{
                "name": "summary.txt",
                "parts": [{"type": "text", "text": summary}],
            }]
            return f"I've summarized the document into {len(words[:20])} words.", artifacts
        return f"Echo: {user_text}", []
    # ---------------------------------------------------------------------------
    # JSON-RPC dispatch
    # ---------------------------------------------------------------------------
    ```

    ### jsonrpc_error

    ```python
    def jsonrpc_error(request_id, code: int, message: str) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }
    ```

    ### jsonrpc_result

    ```python
    def jsonrpc_result(request_id, result) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": result,
        }
    ```

    ### handle_tasks_send

    ```python
    def handle_tasks_send(request_id, params: dict) -> dict:
        task_id = params.get("id") or str(uuid.uuid4())
        message = params.get("message", {})
        parts = message.get("parts", [])
        user_text = ""
        for part in parts:
            if part.get("type") == "text":
                user_text += part.get("text", "")
        # Create or retrieve task
        if task_id in tasks:
            task = tasks[task_id]
        else:
            task = create_task(task_id)
        # Append user message to history
        append_message(task, "user", user_text)
        # Transition: submitted → working
        if task["status"]["state"] == "submitted":
            transition_task(task, "working")
        # Process the message
        response_text, artifacts = process_message(user_text)
        # Append agent response to history
        append_message(task, "agent", response_text)
        # Attach artifacts
        task["artifacts"].extend(artifacts)
        # Transition: working → completed
        transition_task(task, "completed")
        return jsonrpc_result(request_id, task)
    ```

    ### handle_tasks_get

    ```python
    def handle_tasks_get(request_id, params: dict) -> dict:
        task_id = params.get("id")
        if not task_id:
            return jsonrpc_error(request_id, -32602, "Missing task id")
        task = tasks.get(task_id)
        if not task:
            return jsonrpc_error(request_id, -32003, f"Task {task_id} not found")
        return jsonrpc_result(request_id, task)
    ```

    ### dispatch

    ```python
    def dispatch(request_id, method: str, params: dict) -> dict:
        if method == "tasks/send":
            return handle_tasks_send(request_id, params)
        elif method == "tasks/get":
            return handle_tasks_get(request_id, params)
        else:
            return jsonrpc_error(request_id, -32601, f"Method not found: {method}")
    # ---------------------------------------------------------------------------
    # SSE helpers
    # ---------------------------------------------------------------------------
    ```

    ### sse_event

    ```python
    def sse_event(event_type: str, data: dict) -> bytes:
        """Format one SSE event block."""
        lines = [
            f"event: {event_type}",
            f"data: {json.dumps(data)}",
            "",  # blank line terminates the event
            "",
        ]
        return "\n".join(lines).encode("utf-8")
    ```

    ### sse_status_event

    ```python
    def sse_status_event(task: dict) -> bytes:
        return sse_event("TaskStatusUpdateEvent", {
            "jsonrpc": "2.0",
            "method": "tasks/statusUpdate",
            "params": {
                "id": task["id"],
                "status": task["status"],
            },
        })
    ```

    ### sse_artifact_event

    ```python
    def sse_artifact_event(task_id: str, artifact: dict) -> bytes:
        return sse_event("TaskArtifactUpdateEvent", {
            "jsonrpc": "2.0",
            "method": "tasks/artifactUpdate",
            "params": {
                "id": task_id,
                "artifact": artifact,
            },
        })
    ```

    ### handle_tasks_send_subscribe

    ```python
    def handle_tasks_send_subscribe(request_id, params: dict, handler: BaseHTTPRequestHandler) -> None:
        """Handle tasks/sendSubscribe — stream results via SSE."""
        task_id = params.get("id") or str(uuid.uuid4())
        message = params.get("message", {})
        parts = message.get("parts", [])
        user_text = ""
        for part in parts:
            if part.get("type") == "text":
                user_text += part.get("text", "")
        # Create or retrieve task
        if task_id in tasks:
            task = tasks[task_id]
        else:
            task = create_task(task_id)
        append_message(task, "user", user_text)
        # Send HTTP headers for SSE
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "keep-alive")
        handler.end_headers()
        # Event 1: transition to working
        transition_task(task, "working")
        handler.wfile.write(sse_status_event(task))
        handler.wfile.flush()
        # Process the message
        response_text, artifacts = process_message(user_text)
        append_message(task, "agent", response_text)
        # Event 2: stream each artifact
        for artifact in artifacts:
            task["artifacts"].append(artifact)
            handler.wfile.write(sse_artifact_event(task_id, artifact))
            handler.wfile.flush()
        # Event 3: transition to completed
        transition_task(task, "completed")
        handler.wfile.write(sse_status_event(task))
        handler.wfile.flush()
    # ---------------------------------------------------------------------------
    # HTTP request handler
    # ---------------------------------------------------------------------------
    ```

    ### A2AHandler

    ```python
    class A2AHandler(BaseHTTPRequestHandler):
    ```

    ### do_GET

    ```python
        def do_GET(self):
            if self.path == "/.well-known/agent.json":
                body = json.dumps(AGENT_CARD, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404, "Not found")
    ```

    ### do_POST

    ```python
        def do_POST(self):
            if self.path != "/a2a":
                self.send_error(404, "Not found")
                return
            content_length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(content_length)
            try:
                request = json.loads(raw)
            except json.JSONDecodeError:
                body = json.dumps(jsonrpc_error(None, -32700, "Parse error")).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            request_id = request.get("id")
            method = request.get("method", "")
            params = request.get("params", {})
            if method == "tasks/sendSubscribe":
                handle_tasks_send_subscribe(request_id, params, self)
                return
            try:
                response = dispatch(request_id, method, params)
            except TaskError as e:
                response = jsonrpc_error(request_id, e.code, e.message)
            body = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    ```

    ### log_message

    ```python
        def log_message(self, format, *args):
            print(f"[{now_iso()}] {format % args}")
    # ---------------------------------------------------------------------------
    # Entry point
    # ---------------------------------------------------------------------------
    ```

    ### main

    ```python
    def main():
        server = HTTPServer(("0.0.0.0", 8000), A2AHandler)
        print("A2A server listening on http://localhost:8000")
        print("Agent card: http://localhost:8000/.well-known/agent.json")
        print("JSON-RPC endpoint: POST http://localhost:8000/a2a")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")
            server.server_close()
    if __name__ == "__main__":
        main()
    ```




## Test the Implementation

Start the server in one terminal:

```bash
python a2a_server.py
```

### 1. Fetch the Agent Card

```bash
curl http://localhost:8000/.well-known/agent.json
```

You should see the full agent card JSON with skills, capabilities, and supported modes.

### 2. Send a Task (Synchronous)

```bash
curl -X POST http://localhost:8000/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "1",
    "method": "tasks/send",
    "params": {
      "id": "task-001",
      "message": {
        "role": "user",
        "parts": [{"type": "text", "text": "Hello, A2A!"}]
      }
    }
  }'
```

Expected response: the task object with `status.state` = `"completed"` and an echo response in the history.

### 3. Retrieve a Task

```bash
curl -X POST http://localhost:8000/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "2",
    "method": "tasks/get",
    "params": {"id": "task-001"}
  }'
```

### 4. Test Summarization

```bash
curl -X POST http://localhost:8000/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "3",
    "method": "tasks/send",
    "params": {
      "id": "task-002",
      "message": {
        "role": "user",
        "parts": [{"type": "text", "text": "summarize: The quick brown fox jumped over the lazy dog and then ran across the field before finally resting under a large oak tree near the river bank"}]
      }
    }
  }'
```

The response should include an artifact with the summarized text.

### 5. SSE Streaming

```bash
curl -N http://localhost:8000/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "4",
    "method": "tasks/sendSubscribe",
    "params": {
      "id": "task-003",
      "message": {
        "role": "user",
        "parts": [{"type": "text", "text": "Hello with streaming!"}]
      }
    }
  }'
```

You should see two SSE events: a `TaskStatusUpdateEvent` (working) followed by a `TaskStatusUpdateEvent` (completed), each separated by blank lines.

## What the Interviewer is Testing

!!! info "What Interviewers Want to Hear"
    - A2A is a protocol for agent interoperability, not a specific framework — it's the "HTTP for agents"
    - The Agent Card enables discovery: agents describe their capabilities before any task is sent
    - Tasks have a strict state machine (submitted → working → completed/failed) that prevents illegal transitions
    - JSON-RPC 2.0 is the transport layer: method routing, error codes, request/response correlation
    - SSE streaming enables real-time progress updates without polling — critical for long-running agent tasks
    - The `text/event-stream` content type and `\n\n` delimiter are the wire format contract

**Common question phrasings:**

- "How would you build an agent server from scratch without using any SDK?"
- "Explain the A2A protocol and implement a minimal server."
- "What's the difference between A2A and MCP?"
- "How does an agent discover what another agent can do?"

## Common Bugs

!!! warning "Watch Out"
    - **Missing `Content-Type: text/event-stream`**: The client won't recognize the response as SSE without this header. Every SSE response must set it explicitly.
    - **Not flushing the SSE buffer**: After writing each event, you must call `wfile.flush()`. Otherwise the data sits in Python's write buffer and the client never receives it.
    - **Missing `\n\n` delimiter**: SSE events must be terminated by a blank line (`\n\n`). A single `\n` makes the client wait forever for the event boundary.
    - **Task ID collisions**: If a client reuses a task ID with `tasks/send`, you must either reject it or handle the existing task. Silently creating a duplicate corrupts state.
    - **Race conditions on task state**: Two concurrent requests to the same task can read stale state. This in-memory version is single-threaded (safe), but production needs locking.
    - **Not handling existing task IDs**: The `tasks/send` handler must check if the task already exists before calling `create_task`, otherwise you get a `TaskError` on every follow-up message.
    - **Incorrect JSON-RPC error codes**: Use -32700 for parse errors, -32600 for invalid requests, -32601 for method not found, -32602 for invalid params. Custom errors should use -32000 to -32099.

## Connections

- **Prerequisite:** [HTTP Fundamentals](https://developer.mozilla.org/en-US/docs/Web/HTTP) — A2A rides on HTTP
- **Related:** [JSON-RPC 2.0 Spec](https://www.jsonrpc.org/specification) — the wire protocol A2A uses
- **Related:** [MCP (Model Context Protocol)](https://modelcontextprotocol.io) — A2A's complement; MCP connects agents to tools, A2A connects agents to agents
- **Next:** [Multi-Agent Orchestration](https://cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/overview) — coordinating multiple A2A agents

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Where does an A2A server publish its Agent Card?", "options": ["/api/agent", "/.well-known/agent.json", "/a2a/card", "/agent.json"], "correct": 1, "explanation": "The A2A spec requires the Agent Card to be served at /.well-known/agent.json — a well-known URI pattern (like robots.txt or sitemap.xml). This lets any client discover agent capabilities via a simple GET request without prior configuration."}, {"question": "What HTTP content type must an SSE response use?", "options": ["application/json", "text/plain", "text/event-stream", "application/stream"], "correct": 2, "explanation": "Server-Sent Events require the Content-Type header to be set to text/event-stream. This tells the client to parse the response as a stream of events rather than a single JSON document. Missing this header is one of the most common SSE bugs."}, {"question": "What is the correct state transition for a new task?", "options": ["working → submitted → completed", "submitted → completed → working", "submitted → working → completed", "submitted → working → submitted → completed"], "correct": 2, "explanation": "Tasks start in the submitted state, transition to working when processing begins, and then move to either completed (success) or failed (error). The submitted → working → completed path is the happy path. Tasks cannot move backward (e.g., completed → working)."}, {"question": "Why must SSE events be terminated with a blank line (\\n\\n)?", "options": ["It is a convention from the HTML spec but has no functional purpose", "The SSE specification uses the blank line as the event boundary delimiter so the client knows where one event ends and the next begins", "Python requires it for buffer flushing", "It reduces network packet size"], "correct": 1, "explanation": "The SSE wire format uses a blank line (two consecutive newlines) as the delimiter between events. The client parser reads lines until it hits an empty line, at which point it dispatches the accumulated event. Without the delimiter, the client cannot determine where one event ends and the next begins."}, {"question": "How does A2A differ from MCP (Model Context Protocol)?", "options": ["A2A connects agents to tools; MCP connects agents to other agents", "A2A connects agents to agents; MCP connects agents to tools and resources", "They are identical protocols with different names", "A2A is for synchronous communication; MCP is for asynchronous communication"], "correct": 1, "explanation": "A2A and MCP are complementary protocols. A2A defines how agents discover and communicate with each other (agent-to-agent). MCP defines how agents connect to external tools, data sources, and resources (agent-to-environment). Together they form the full agent communication stack."}]'></div>

## Try It Yourself

<div class="playground" data-code="import json
from datetime import datetime

class A2AServer:
    def __init__(self, name, description, url):
        self.name = name
        self.description = description
        self.url = url
        self.tasks = {}
    
    def get_agent_card(self):
        \"\"\"Return the Agent Card for discovery.\"\"\"
        return {
            \"name\": self.name,
            \"description\": self.description,
            \"url\": self.url,
            \"version\": \"1.0.0\",
            \"skills\": [
                {\"name\": \"summarize\", \"description\": \"Summarize a document\"},
                {\"name\": \"translate\", \"description\": \"Translate text between languages\"}
            ],
            \"defaultInputModes\": [\"text\"],
            \"defaultOutputModes\": [\"text\"]
        }
    
    def handle_task(self, method, params):
        \"\"\"Handle a JSON-RPC task request.\"\"\"
        if method == \"tasks/send\":
            return self._send_task(params)
        elif method == \"tasks/get\":
            return self._get_task(params)
        else:
            return {\"error\": {\"code\": -32601, \"message\": f\"Method not found: {method}\"}}
    
    def _send_task(self, params):
        task_id = params.get(\"id\", \"task-1\")
        message = params.get(\"message\", {})
        
        # Create or retrieve task
        if task_id not in self.tasks:
            self.tasks[task_id] = {
                \"id\": task_id,
                \"status\": {\"state\": \"submitted\"},
                \"messages\": []
            }
        
        task = self.tasks[task_id]
        task[\"messages\"].append(message)
        
        # Process task
        task[\"status\"][\"state\"] = \"working\"
        
        # Simulate processing
        result = f\"Processed: {message.get('content', 'No content')}\"
        task[\"status\"][\"state\"] = \"completed\"
        task[\"artifacts\"] = [{\"type\": \"text\", \"content\": result}]
        
        return {
            \"id\": task_id,
            \"status\": task[\"status\"],
            \"artifacts\": task[\"artifacts\"]
        }
    
    def _get_task(self, params):
        task_id = params.get(\"id\")
        if task_id in self.tasks:
            return self.tasks[task_id]
        return {\"error\": {\"code\": -32602, \"message\": f\"Task not found: {task_id}\"}}

# Example usage
server = A2AServer(
    name=\"research-agent\",
    description=\"An agent that researches and summarizes topics\",
    url=\"http://localhost:8000\"
)

print('=== A2A Server Demo ===')
print()

# 1. Get Agent Card
card = server.get_agent_card()
print('1. Agent Card:')
print(f'   Name: {card[\"name\"]}')
print(f'   Description: {card[\"description\"]}')
print(f'   Skills: {[s[\"name\"] for s in card[\"skills\"]]}')
print()

# 2. Send a task
task_request = {
    \"id\": \"task-1\",
    \"method\": \"tasks/send\",
    \"params\": {
        \"id\": \"task-1\",
        \"message\": {\"role\": \"user\", \"content\": \"Summarize the latest AI research\"}
    }
}
result = server.handle_task(task_request[\"method\"], task_request[\"params\"])
print('2. Send task:')
print(f'   Task ID: {result[\"id\"]}')
print(f'   Status: {result[\"status\"][\"state\"]}')
print(f'   Result: {result[\"artifacts\"][0][\"content\"]}')
print()

# 3. Get task status
get_request = {\"method\": \"tasks/get\", \"params\": {\"id\": \"task-1\"}}
task_status = server.handle_task(get_request[\"method\"], get_request[\"params\"])
print('3. Get task status:')
print(f'   State: {task_status[\"status\"][\"state\"]}')
print(f'   Messages: {len(task_status[\"messages\"])}')
\"></div>

<div class="flashcard-deck" data-deck-id="a2a-server" data-cards='[{"front": "Where does an A2A server publish its Agent Card?", "back": "At /.well-known/agent.json. This well-known URI pattern lets any client discover agent capabilities via a simple GET request without prior configuration."}, {"front": "What HTTP content type must an SSE response use?", "back": "text/event-stream. This tells the client to parse the response as a stream of events rather than a single JSON document."}, {"front": "What is the correct state transition for a new task in A2A?", "back": "submitted -> working -> completed (happy path) or submitted -> working -> failed (error path). Tasks cannot move backward."}, {"front": "Why must SSE events be terminated with a blank line (\\n\\n)?", "back": "The SSE specification uses the blank line as the event boundary delimiter. The client parser reads lines until it hits an empty line, then dispatches the event."}, {"front": "What is the difference between A2A and MCP?", "back": "MCP connects agents to tools. A2A connects agents to agents. They are complementary protocols for different interoperability needs."}, {"front": "How does an A2A server handle task ID collisions?", "back": "If a client reuses a task ID with tasks/send, the server retrieves the existing task and appends the new message rather than creating a duplicate."}, {"front": "What are the three JSON-RPC methods defined by A2A?", "back": "tasks/send (send message, get result synchronously), tasks/get (retrieve current task state), tasks/sendSubscribe (send message and receive updates via SSE)."}]'></div>

