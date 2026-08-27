---
title: "Streaming Architecture"
tags: ["genai", "production", "streaming", "sse", "websockets", "async", "react"]
last_reviewed: 2026-07
---

# Streaming Architecture

## TL;DR

Streaming delivers LLM tokens as they're generated, reducing perceived latency from seconds to milliseconds. The transport uses **SSE** or **WebSockets**; backend **async generators** handle backpressure. Streaming composes with structured output and tool use but adds complexity around error handling, cancellation, and retry semantics.

---

## Intuition — The Water Pipe Analogy

Imagine filling a bucket from a fire hydrant versus a garden hose. The hydrant (batch response) dumps everything at once — fast but overwhelming, and you wait while the tank fills. The hose (streaming) delivers a steady flow — you see water immediately, even though the total delivery time is similar. Users perceive the hose as faster because they see progress from the first drop.

For LLMs generating 100+ tokens, batch mode means staring at a blank screen for 2-5 seconds. Streaming shows the first token in ~200ms. That 10x perceived latency improvement is the difference between "responsive" and "laggy" UX.

---

## How It Works

### 1. SSE vs WebSockets

| Aspect | SSE (Server-Sent Events) | WebSockets |
|--------|--------------------------|------------|
| Direction | Unidirectional (server → client) | Bidirectional |
| Protocol | HTTP/1.1 or HTTP/2 | WebSocket protocol (upgrade) |
| Reconnection | Built-in auto-reconnect | Manual |
| Proxy/CDN friendly | Yes (standard HTTP) | Sometimes problematic |
| Use case | LLM token streaming | Chat with interruption/correction |

For LLM streaming, **SSE is the default choice**. The server pushes tokens; the client rarely needs to send data mid-stream.

### 2. Token-by-Token Streaming

The LLM API returns a stream of chunks, each containing one or more tokens:

```text
data: {"choices":[{"delta":{"content":"Hello"}}]}
data: {"choices":[{"delta":{"content":" world"}}]}
data: {"choices":[{"delta":{"content":"!"}}]}
data: [DONE]
```

The client accumulates these deltas into the full response.

### 3. SSE Protocol Detail

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    participant L as LLM API

    C->>S: POST /chat (Accept: text/event-stream)
    S->>L: chat.completions.create(stream=True)
    L-->>S: chunk: "Hello"
    S-->>C: data: {"delta":"Hello"}
    L-->>S: chunk: " world"
    S-->>C: data: {"delta":" world"}
    L-->>S: chunk: "!"
    S-->>C: data: {"delta":"!"}
    L-->>S: [DONE]
    S-->>C: data: [DONE]
```

### 4. Streaming + Structured Output

When streaming structured JSON, you accumulate partial JSON strings. Each partial is *not* valid JSON yet:

```text
chunk 1: '{"name":'
chunk 2: '"Alice",'
chunk 3: '"age":'
chunk 4: '30}'
```

Only parse after the stream completes. With constrained decoding, the final parse is guaranteed to succeed.

### 5. Streaming + Tool Use

Tool calls stream as deltas too — partial function names and partial JSON arguments:

```text
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"get_wea"}}]}}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"ther","arguments":""}}]}}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"ci"}}]}}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\":"}}]}}]}
```

You accumulate the name and arguments separately, then execute once complete.

### Client-Server Streaming with Tool Interruption

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    participant L as LLM
    participant T as Tool Executor

    C->>S: POST /chat stream=true
    S->>L: stream=True
    L-->>S: token: "The"
    S-->>C: data: {"delta":"The"}
    L-->>S: token: " answer"
    S-->>C: data: {"delta":" answer"}
    L-->>S: token: tool_call
    S->>T: Execute tool
    T-->>S: Tool result
    S->>L: Feed result back
    L-->>S: token: " is"
    S-->>C: data: {"delta":" is"}
    L-->>S: [DONE]
    S-->>C: data: [DONE]
```

### 6. Backend Architecture

```mermaid
flowchart TD
    A[Client Request] --> B[API Server]
    B --> C[LLM Stream Generator]
    C --> D[Async Generator]
    D --> E{Token Type}
    E -->|Text| F[Stream to Client]
    E -->|Tool Call| G[Accumulate Args]
    G --> H{Complete?}
    H -->|No| D
    H -->|Yes| I[Execute Tool]
    I --> J[Feed Result Back]
    J --> C
    E -->|Error| K[Stream Error Event]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Key Equations

**Time to first token (TTFT)** — the latency the user perceives before seeing any output:

$$\text{TTFT} = t_{\text{network}} + t_{\text{queue}} + t_{\text{prefill}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.

where $t_{\text{prefill}}$ is the time to process the prompt through the model. Streaming doesn't change TTFT for the *first* token — it changes how quickly subsequent tokens arrive.

**Perceived latency** — without streaming, the user waits for the full response:

$$\text{Perceived}_{\text{batch}} = \text{TTFT} + n \cdot t_{\text{token}}$$

With streaming, perceived latency is approximately:

$$\text{Perceived}_{\text{stream}} = \text{TTFT} + k \cdot t_{\text{token}}$$

where $k \ll n$ — the user starts reading after the first few tokens arrive, even while the rest stream in.

**Backpressure threshold** — when the producer (LLM) outpaces the consumer (client):

$$\text{buffer size} > B_{\max} \implies \text{pause producer or drop tokens}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The four equations describe latency at each stage. TTFT is the delay before the first character
    appears: how long the packet took to arrive (t_network) plus how long it waited in the queue
    (t_queue) plus the full prompt-processing time (t_prefill). Without streaming, the total wait is
    TTFT plus n×t_token — you wait for every token to be generated before anything appears. With
    streaming, you only wait for k tokens (typically 1-5) before starting to read; the rest arrive
    as you read. For a 500-token response at 30 tokens/second, batch = 17 seconds wait, stream = 0.1
    seconds to first character. The backpressure rule prevents buffer overflow: if the LLM generates
    tokens faster than the client can consume them, pause or drop rather than fill memory.

---

## Code Implementation

### FastAPI SSE Backend

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import OpenAI
import json

app = FastAPI()
client = OpenAI()

async def generate_stream(prompt: str):
    stream = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield f"data: {json.dumps({'text': chunk.choices[0].delta.content})}\n\n"
    yield "data: [DONE]\n\n"

@app.post("/chat")
async def chat(prompt: str):
    return StreamingResponse(
        generate_stream(prompt),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable nginx buffering
        }
    )
```

### Async Generator with Backpressure

```python
import asyncio
from collections import deque

class StreamBuffer:
    def __init__(self, max_size: int = 100):
        self.queue = asyncio.Queue(maxsize=max_size)
        self.done = False

    async def produce(self, token: str):
        await self.queue.put(token)  # Blocks if buffer full (backpressure)

    async def consume(self):
        while not self.done or not self.queue.empty():
            try:
                token = await asyncio.wait_for(self.queue.get(), timeout=30.0)
                yield token
            except asyncio.TimeoutError:
                break

    async def close(self):
        self.done = True
```

### React Hook for SSE Consumption

```typescript
import { useState, useCallback, useRef } from "react";

interface StreamState {
  text: string;
  isStreaming: boolean;
  error: string | null;
}

function useLLMStream() {
  const [state, setState] = useState<StreamState>({
    text: "",
    isStreaming: false,
    error: null,
  });
  const abortRef = useRef<AbortController | null>(null);

  const stream = useCallback(async (prompt: string) => {
    abortRef.current?.abort();
    abortRef.current = new AbortController();

    setState({ text: "", isStreaming: true, error: null });

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
        signal: abortRef.current.signal,
      });

      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let accumulated = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });
        for (const line of chunk.split("\n")) {
          if (line.startsWith("data: ") && line !== "data: [DONE]") {
            const data = JSON.parse(line.slice(6));
            accumulated += data.text;
            setState((s) => ({ ...s, text: accumulated }));
          }
        }
      }

      setState((s) => ({ ...s, isStreaming: false }));
    } catch (err: any) {
      if (err.name !== "AbortError") {
        setState((s) => ({ ...s, error: err.message, isStreaming: false }));
      }
    }
  }, []);

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    setState((s) => ({ ...s, isStreaming: false }));
  }, []);

  return { ...state, stream, cancel };
}
```

### Streaming Tool Calls

```python
async def stream_with_tools(messages: list, tools: list):
    stream = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=tools,
        stream=True
    )

    tool_calls = {}
    for chunk in stream:
        delta = chunk.choices[0].delta

        if delta.content:
            yield {"type": "text", "data": delta.content}

        if delta.tool_calls:
            for tc in delta.tool_calls:
                idx = tc.index
                if idx not in tool_calls:
                    tool_calls[idx] = {"id": "", "name": "", "arguments": ""}
                if tc.id:
                    tool_calls[idx]["id"] = tc.id
                if tc.function:
                    if tc.function.name:
                        tool_calls[idx]["name"] += tc.function.name
                    if tc.function.arguments:
                        tool_calls[idx]["arguments"] += tc.function.arguments

    # Execute completed tool calls
    for idx, tc in tool_calls.items():
        args = json.loads(tc["arguments"])
        result = execute_tool(tc["name"], args)
        yield {"type": "tool_result", "tool_call_id": tc["id"], "data": result}
```

---

## Interview Angle

**Q: Why SSE over WebSockets for LLM streaming?**

A: SSE is simpler, HTTP-native, auto-reconnects, and works through proxies/CDNs without upgrade negotiation. LLM streaming is unidirectional — the server pushes tokens, the client doesn't need to send data mid-stream. WebSockets add complexity for a capability (bidirectional) we don't need. Use WebSockets only if you need client-to-server mid-stream events (like interruption or real-time correction).

**Q: How do you handle cancellation?**

A: The client sends an abort signal (AbortController in JS, closing the connection). The server detects the disconnect and stops the LLM stream. With OpenAI, you can also cancel the underlying API request. Important: cancellation saves tokens and cost — always implement it.

**Q: What about backpressure when the client is slow?**

A: The server buffers tokens in an async queue. If the buffer fills (client can't keep up), the producer blocks until the consumer catches up. This prevents memory exhaustion. Set a reasonable buffer size (50-100 tokens) and a timeout to detect dead clients.

**Q: How does streaming interact with retries?**

A: You can't retry mid-stream transparently — the client has already seen partial output. Strategies: (1) buffer a small window before sending, allowing silent retry within the window; (2) send an error event and let the client request continuation from the last received token; (3) use idempotency keys to resume from a checkpoint.

---

## Common Follow-Up Questions

1. **Do you need HTTP/2 for SSE?**

   No, SSE works over HTTP/1.1. HTTP/2 multiplexes streams over one connection, which is more efficient for concurrent streams, but not required.

2. **How do you test streaming code?**

   Mock the LLM stream with a deterministic async generator. Test token accumulation, error handling, cancellation, and timeout behavior. Don't rely on real API calls in tests.

3. **What about token rate limiting?**

   Implement server-side throttling — yield tokens at a fixed rate (e.g., 50 tokens/sec) even if the LLM generates faster. Prevents overwhelming slow clients and smooths the UX.

4. **Can you cache streamed responses?**

   Yes, but only after the stream completes. Cache the full assembled response. You can also cache partial prefixes for prompt caching (see Caching Strategies).

5. **How do you handle markdown/code in streams?**

   Use a streaming markdown renderer (like `react-markdown` with plugins) that handles incremental updates. For code blocks, wait for the closing ``` before syntax highlighting to avoid flicker.

---

## Common Mistakes

- **Buffering in proxies**: Nginx and other reverse proxies buffer SSE by default. Add `X-Accel-Buffering: no` header and configure proxy buffer sizes. This is the #1 "streaming doesn't work" issue.
- **Not handling cancellation**: Users close tabs, hit back, navigate away. Without cancellation handling, the server continues generating tokens (and incurring cost) for a dead connection.
- **Parsing partial JSON**: Don't `JSON.parse()` each streamed chunk when expecting structured output. Accumulate until `[DONE]`, then parse once.
- **Missing error propagation**: If the LLM API errors mid-stream, the SSE connection may silently close. Always send an error event before closing.
- **No timeout on stream reads**: A stalled LLM can hang the connection indefinitely. Set read timeouts (30-60s per token) and close stale connections.
- **Forgetting `Cache-Control: no-cache`**: Browsers and CDNs may cache SSE responses without this header.

---

## Connections

- **Structured Output**: Streaming structured JSON requires accumulation and deferred parsing. Constrained decoding guarantees the final parse succeeds.
- **Tool Use**: Tool calls stream as deltas — partial names and arguments. You accumulate, then execute once complete. Multi-step tool loops compound the streaming complexity.
- **LLM Observability**: Streaming affects tracing — you need to capture the full assembled response, not individual chunks, for logging and cost tracking.
- **Caching Strategies**: Prompt caching (prefix caching) works at the token level, which aligns naturally with streaming. But response caching requires the full assembled output.
- **Model Routing**: Routing decisions should happen before streaming starts. Once a stream begins, switching models mid-stream is not practical.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is SSE preferred over WebSockets for LLM token streaming?", "options": ["SSE supports bidirectional communication while WebSockets do not", "SSE is simpler, HTTP-native, auto-reconnects, and LLM streaming is unidirectional", "WebSockets cannot handle high-throughput token streams", "SSE provides built-in backpressure while WebSockets do not"], "correct": 1, "explanation": "LLM streaming is unidirectional (server pushes tokens to the client), so the bidirectional capability of WebSockets is unnecessary. SSE is simpler, works over standard HTTP, auto-reconnects, and is proxy/CDN friendly without requiring protocol upgrade negotiation."}, {"question": "What is the most common cause of streaming not working in production deployments?", "options": ["The LLM API does not support streaming", "Client-side JavaScript lacks SSE support", "Reverse proxies like Nginx buffer SSE responses by default", "Streaming requires HTTP/3 which is not widely supported"], "correct": 2, "explanation": "Nginx and other reverse proxies buffer SSE by default, which prevents tokens from reaching the client incrementally. Adding the X-Accel-Buffering: no header and configuring proxy buffer sizes is the number one fix for this issue."}, {"question": "When streaming structured JSON output from an LLM, when should you parse the accumulated chunks?", "options": ["After each chunk arrives to validate incremental progress", "Only after the stream completes and all chunks are accumulated", "After every 5 chunks to balance validation and performance", "Parsing is unnecessary if constrained decoding is used"], "correct": 1, "explanation": "Each streamed chunk is a partial JSON string that is not valid on its own. You must accumulate all chunks until the stream completes (receives [DONE]), then parse the full JSON string once. With constrained decoding, this final parse is guaranteed to succeed."}, {"question": "Why is implementing cancellation important in streaming architectures?", "options": ["It improves the visual rendering speed of the frontend", "It prevents the server from continuing to generate tokens for dead connections, saving cost", "It allows the client to switch between different LLM models mid-stream", "It enables real-time collaboration between multiple users"], "correct": 1, "explanation": "When users close tabs or navigate away, without cancellation handling the server continues generating tokens and incurring API cost for a connection nobody is listening to. Cancellation via AbortController (JS) or connection close detection stops the stream and saves tokens."}, {"question": "How does backpressure manifest in a streaming architecture, and how is it handled?", "options": ["The client sends a pause signal to the LLM API directly", "The server buffers tokens in an async queue; if the buffer fills, the producer blocks until the consumer catches up", "The LLM automatically reduces its token generation rate", "Backpressure does not apply to streaming since tokens are small"], "correct": 1, "explanation": "When the producer (LLM) outpaces the consumer (client), tokens accumulate in a server-side buffer. Using an async queue with a max size, the producer blocks when the buffer is full, preventing memory exhaustion. A reasonable buffer size is 50-100 tokens with a timeout to detect dead clients."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="streaming-architecture" data-cards='[{"front": "Why is SSE preferred over WebSockets for LLM streaming?", "back": "LLM streaming is unidirectional from server to client, so the bidirectional capability of WebSockets is unnecessary. SSE is simpler, works over standard HTTP, auto-reconnects, and is proxy and CDN friendly without upgrade negotiation."}, {"front": "What is time to first token?", "back": "The latency before the user sees any output: t_network plus t_queue plus t_prefill. Streaming does not change TTFT for the first token but dramatically improves perceived latency because the user starts reading after a few tokens."}, {"front": "How do you handle backpressure when the client is slow?", "back": "The server buffers tokens in an async queue with a maximum size. When the buffer fills, the producer blocks until the consumer catches up, preventing memory exhaustion. Set a buffer size of 50-100 tokens with a timeout."}, {"front": "How does streaming interact with retries?", "back": "You cannot retry mid-stream transparently because the client has already seen partial output. Strategies include buffering a small window before sending, sending an error event for client-side continuation, and using idempotency keys for checkpoint resumption."}, {"front": "What is the most common cause of streaming not working in production?", "back": "Reverse proxies like Nginx buffer SSE responses by default, preventing tokens from reaching the client incrementally. Add the X-Accel-Buffering no header and configure proxy buffer sizes."}, {"front": "When should you parse streamed structured JSON?", "back": "Only after the stream completes and all chunks are accumulated. Each individual chunk is a partial JSON string that is not valid on its own. With constrained decoding, the final parse is guaranteed to succeed."}, {"front": "How do you implement cancellation in streaming?", "back": "The client uses AbortController to abort the connection. The server detects the disconnect and stops the LLM stream. Cancellation saves tokens and cost — always implement it for production systems."}, {"front": "How do tool calls look in a stream?", "back": "Tool calls stream as deltas with partial function names and partial JSON arguments. The client accumulates the name and arguments separately, then executes the tool call once all deltas for that call are complete."}, {"front": "What is the perceived latency improvement from streaming?", "back": "Without streaming, perceived latency equals TTFT plus n times t_token. With streaming, it approximates TTFT plus k times t_token where k is much smaller than n. The user starts reading after the first few tokens arrive."}, {"front": "What headers are important for SSE streaming?", "back": "Cache-Control no-cache prevents caching, Connection keep-alive maintains the connection, and X-Accel-Buffering no disables Nginx buffering. Without these, streaming may not work through reverse proxies."}]'></div>
