---
title: Memory & State Management
tags:
  - genai
  - agentic-systems
  - memory
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Memory & State Management

## TL;DR

Without memory, every agent interaction starts from zero. Three layers matter — **short-term** (conversation context), **long-term** (vector stores), and **structured state** (task progress, knowledge graphs) — and the hard trade-off pits context window limits against retrieval accuracy against cost. Every agent system must solve the memory problem.

**Interview key**: Every agent system must solve the memory problem.

!!! info "See Also"
    For deeper coverage of memory architectures and frameworks, see the companion pages:
    - [Memory Architectures](memory-architectures.md) — Memory taxonomy (working/episodic/semantic/procedural) and architecture patterns
    - [Memory Frameworks](memory-frameworks.md) — The 2025–2026 framework landscape and implementation patterns

???+ eli5 "🧸 Explain Like I'm 5"
    Without memory, an AI agent starts fresh every time you talk to it — like a goldfish that forgets you the moment you leave. Memory gives agents a way to remember: short-term memory holds the current conversation (like working notes on a whiteboard), long-term memory saves important facts in a database (like a filing cabinet), and structured state tracks task progress (like a checklist). Getting the right information back out at the right time is the hard part.

---

## Intuition — The Whiteboard Analogy

A person solving a complex problem uses three kinds of memory:

- **Short-term / Working memory**: The whiteboard. You write down what you're currently thinking, recent calculations, and active variables. Limited space — you erase old stuff to make room for new.

- **Long-term memory**: The filing cabinet. Past solutions, reference documents, learned patterns. You don't carry it around — you look things up when needed.

- **Structured state**: The project tracker. "Step 3 of 7 complete, waiting on approval for step 4." Not just facts — structured progress and decisions.

An agent's memory system mirrors this: a context window (whiteboard), a vector store (filing cabinet), and a state manager (project tracker).

---

```mermaid
classDiagram
    class ShortTermMemory {
        +List~Message~ context_window
        +int max_tokens
        +summarize()
        +truncate()
    }
    class LongTermMemory {
        +VectorStore store
        +retrieve(query)
        +store(key, value)
        +update(key, value)
    }
    class StructuredState {
        +Dict~str, Task~ tasks
        +Dict~str, any~ variables
        +update_state(task_id)
        +get_progress()
    }
    class MemoryManager {
        +ShortTermMemory short_term
        +LongTermMemory long_term
        +StructuredState state
        +get_context(query)
        +consolidate()
    }
    MemoryManager "1" --> "1" ShortTermMemory
    MemoryManager "1" --> "1" LongTermMemory
    MemoryManager "1" --> "1" StructuredState
```

## How It Works

### 1. Short-Term Memory (Conversation Context)

The simplest form: the full conversation history is passed to the LLM each turn.

```mermaid
flowchart LR
    U1[User msg 1] --> CTX[Context Window]
    A1[Agent msg 1] --> CTX
    U2[User msg 2] --> CTX
    A2[Agent msg 2] --> CTX
    U3[User msg 3] --> CTX
    CTX --> LLM[LLM Call]
    LLM --> A3[Agent msg 3]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Problem**: Context windows are finite (8K–200K tokens). Long conversations overflow.

**Solutions**:
- **Sliding window**: Keep last N messages, drop oldest
- **Summary compression**: Periodically summarize old messages, keep the summary + recent messages
- **Hierarchical**: Keep summaries of old turns, full detail for recent turns

```mermaid
flowchart TD
    subgraph "Before Compression"
        M1["Msg 1: full"] --> M2["Msg 2: full"]
        M2 --> M3["Msg 3: full"]
        M3 --> M4["Msg 4: full"]
        M4 --> M5["Msg 5: full"]
    end

    subgraph "After Compression"
        S[Summary of msgs 1-3] --> M4b["Msg 4: full"]
        M4b --> M5b["Msg 5: full"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 2. Long-Term Memory (Retrieval-Augmented Memory)

Store past interactions in a vector database. Retrieve relevant memories when needed.

```mermaid
flowchart TD
    U[User Message] --> E[Embed Message]
    E --> V[Vector Store Query]
    V -->|Top-K relevant| R[Retrieve Memories]
    R --> CTX[Inject into Context]
    CTX --> LLM[LLM Call]
    LLM --> R[Response]

    LLM -->|After turn| S[Store Interaction]
    S --> V2[Vector Store]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Storage types**:

| Type | Content | Example |
|------|---------|---------|
| **Episodic** | Past conversation turns | "User asked about Python decorators on Jan 5" |
| **Semantic** | Facts and knowledge | "User prefers TypeScript over JavaScript" |
| **Procedural** | Learned patterns | "When user says 'fix this', check error logs first" |

### 3. Structured State (Task/Agent State)

Explicit data structures that track agent progress, decisions, and intermediate results.

```mermaid
flowchart LR
    subgraph "Agent State Schema"
        T["Task Status: in_progress"]
        S["Step: 3/7"]
        R["Results: {step1: ..., step2: ...}"]
        D["Decisions: {chose approach A}"]
        E["Errors: {step 2 failed, retried}"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Patterns**:
- **Typed state objects**: Pydantic models or TypedDict that agents read/write
- **Scratchpad**: Free-form text the agent appends to during reasoning
- **Knowledge graph**: Structured entities and relationships that persist across sessions

### 4. Memory Management Patterns

#### Write-Through Memory

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant M as Memory Store
    participant V as Vector DB

    U->>A: Message
    A->>M: Read relevant memories
    M-->>A: Retrieved context
    A->>A: Generate response
    A->>U: Response
    A->>M: Store interaction
    A->>V: Embed and store
```

#### Memory Consolidation

Periodically batch-process stored interactions to extract:
- User preferences
- Key facts
- Decision patterns
- Discard noise

```mermaid
flowchart TD
    RAW[Raw Interactions] --> BATCH[Batch Processor]
    BATCH --> PREF[User Preferences]
    BATCH --> FACTS[Key Facts]
    BATCH --> PATTERNS[Decision Patterns]
    BATCH -->|Discard| NOISE[Redundant / Low-value]
    PREF --> LTM[Long-Term Memory]
    FACTS --> LTM
    PATTERNS --> LTM

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Code Implementation

### Conversation Memory with Summarization

```python
from dataclasses import dataclass, field
from typing import List
import openai

@dataclass
class ConversationMemory:
    messages: List[dict] = field(default_factory=list)
    summary: str = ""
    max_messages: int = 20
    summary_threshold: int = 15

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        if len(self.messages) > self.summary_threshold:
            self._compress()

    def _compress(self):
        """Summarize old messages, keep recent ones."""
        old_messages = self.messages[:10]
        recent_messages = self.messages[10:]

        # Summarize old messages
        summary_prompt = [
            {"role": "system", "content": "Summarize this conversation concisely, preserving key facts and decisions."},
            {"role": "user", "content": str(old_messages)}
        ]
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=summary_prompt
        )
        self.summary = response.choices[0].message.content

        # Keep summary + recent messages
        self.messages = [
            {"role": "system", "content": f"Previous conversation summary: {self.summary}"}
        ] + recent_messages

    def get_context(self) -> List[dict]:
        return self.messages

# Usage
memory = ConversationMemory()
memory.add("user", "I'm building a Python web app with FastAPI")
memory.add("assistant", "Great choice! FastAPI is excellent for building APIs...")
memory.add("user", "How do I add authentication?")
# ... many more turns ...
# Auto-compresses when threshold is exceeded
```

### Vector Store Long-Term Memory

```python
from dataclasses import dataclass
from typing import List, Optional
import chromadb
import openai

@dataclass
class Memory:
    content: str
    metadata: dict
    embedding: Optional[List[float]] = None

class LongTermMemory:
    def __init__(self, collection_name: str = "agent_memory"):
        self.client = chromadb.PersistentClient(path="./memory_db")
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def _embed(self, text: str) -> List[float]:
        response = openai.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding

    def store(self, content: str, metadata: dict = None):
        """Store a memory with embedding."""
        embedding = self._embed(content)
        self.collection.add(
            documents=[content],
            embeddings=[embedding],
            metadatas=[metadata or {}],
            ids=[f"mem_{self.collection.count() + 1}"]
        )

    def recall(self, query: str, n_results: int = 5) -> List[dict]:
        """Retrieve relevant memories."""
        query_embedding = self._embed(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        memories = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            memories.append({
                "content": doc,
                "metadata": meta,
                "relevance": 1 - dist  # cosine similarity
            })
        return memories

    def consolidate(self):
        """Remove low-relevance duplicates (simplified)."""
        all_memories = self.collection.get()
        # In practice: use an LLM to identify and merge redundant memories
        pass

# Usage
ltm = LongTermMemory()
ltm.store("User prefers Python over JavaScript", {"type": "preference"})
ltm.store("User's project uses FastAPI and PostgreSQL", {"type": "project"})

relevant = ltm.recall("What language does the user prefer?")
# Returns: [{"content": "User prefers Python over JavaScript", "relevance": 0.92}]
```

### Structured Agent State (LangGraph)

```python
from typing import TypedDict, List, Optional, Annotated
from pydantic import BaseModel
import operator

class TaskProgress(BaseModel):
    step: int
    total_steps: int
    status: str  # "pending", "in_progress", "completed", "failed"
    result: Optional[str] = None

class AgentState(TypedDict):
    # Conversation
    messages: Annotated[list, operator.add]

    # Task state
    task_description: str
    progress: List[TaskProgress]
    current_step: int

    # Working memory (scratchpad)
    scratchpad: dict  # Free-form key-value store

    # Retrieved context
    relevant_memories: List[str]

    # Output
    final_output: Optional[str]

def agent_step(state: AgentState) -> AgentState:
    """Execute one step, update state."""
    current = state["progress"][state["current_step"]]

    # Mark step in progress
    progress = state["progress"].copy()
    progress[state["current_step"]] = TaskProgress(
        step=current.step,
        total_steps=current.total_steps,
        status="in_progress"
    )

    # Execute step (LLM call + tools)
    result = execute_step(state)

    # Mark step complete
    progress[state["current_step"]] = TaskProgress(
        step=current.step,
        total_steps=current.total_steps,
        status="completed",
        result=result
    )

    return {
        **state,
        "progress": progress,
        "current_step": state["current_step"] + 1,
        "scratchpad": {**state["scratchpad"], f"step_{current.step}": result}
    }
```

---

## Interview Angle

**Q: How do you handle context window limits in long conversations?**

A: Three strategies, often combined: (1) sliding window — drop oldest messages, (2) summarization — compress old messages into a summary, (3) retrieval — store everything in a vector DB, retrieve relevant context per turn. Production systems use all three: summarize for compression, vector store for recall, sliding window as a safety net.

**Q: What's the difference between RAG and agent memory?**

A: RAG retrieves from a fixed knowledge base (documents, wiki). Agent memory stores and retrieves from the agent's own experience (past conversations, decisions, user preferences). RAG is read-only; agent memory is read-write — the agent creates its own memories over time.

**Q: How do you prevent memory from polluting the context with irrelevant information?**

A: Relevance scoring — only inject memories above a similarity threshold. Recency weighting — prefer recent memories. Memory consolidation — periodically clean and merge memories. Explicit tagging — let the agent categorize memories and filter by type.

**Q: How do multi-agent systems share state?**

A: Three patterns: (1) shared state object (LangGraph) — all agents read/write a common typed state, (2) message passing — agents communicate via structured messages, (3) blackboard — shared memory space that agents read/write asynchronously. LangGraph's approach is most common because it's explicit and debuggable.

---

## Common Follow-Up Questions

1. **How do you handle memory for stateless serverless deployments?**

   Externalize all state. Use Redis for short-term, vector DB for long-term, and a relational DB for structured state. The agent process is stateless; the memory stores are persistent.

2. **What about privacy in long-term memory?**

   Implement data retention policies. Let users delete their memories. Encrypt sensitive memories at rest. Use PII detection to auto-redact before storage.

3. **How do you evaluate memory quality?**

   Measure retrieval precision (are retrieved memories relevant?), recall (are important memories retrieved?), and downstream task performance (does memory improve agent accuracy?).

4. **Vector DB choices?**

   Chroma (simple, embedded), Pinecone (managed, scalable), Weaviate (hybrid search), pgvector (Postgres extension). For production, consider latency, cost, and operational complexity.

5. **Memory for code agents specifically?**

   Store: past bug fixes (problem + solution), user coding style preferences, project architecture decisions, common error patterns. Retrieve by: error message similarity, file path, function name.

---

## Common Mistakes

- **Storing everything**: Not every interaction is worth remembering. Use importance scoring — store decisions, preferences, and key facts. Discard small talk and routine confirmations.
- **No memory cleanup**: Memories accumulate. Without consolidation, retrieval becomes noisy. Periodically merge similar memories and delete stale ones.
- **Retrieving too much**: More memories in context = more tokens = more cost. Use aggressive relevance filtering. 3-5 highly relevant memories beat 20 marginally relevant ones.
- **Ignoring memory freshness**: Old memories may be outdated. Tag memories with timestamps and prefer recent ones when relevance scores are similar.
- **State schema drift**: In multi-agent systems, if agents modify state with different expectations, you get silent data corruption. Use strict typed schemas and validate at boundaries.

---

## Walkthrough

???+ example "Step 1: Short-Term Memory — Conversation Context"
    The simplest memory: pass the full conversation history to the LLM each turn. This works until the context window fills up (8K–200K tokens). Three solutions for overflow: **sliding window** keeps the last N messages, dropping the oldest — simple but loses earlier context. **Summary compression** uses an LLM to summarize old messages, keeping the summary + recent messages — preserves key facts but adds an LLM call. **Hierarchical** keeps full detail for recent turns and summaries for older ones. In production, combine all three: sliding window as safety net, summarization for compression, and retrieval for recall of specific past details.

??? example "Step 2: Long-Term Memory — Vector Store Retrieval"
    Store past interactions in a vector database for retrieval when needed. At each turn, embed the current query, retrieve relevant memories (top-k), and inject them into context. After each turn, store the interaction. Three memory types: **episodic** (past conversation turns — "user asked about Python decorators on Jan 5"), **semantic** (facts and preferences — "user prefers TypeScript"), **procedural** (learned patterns — "when user says 'fix this', check error logs first"). The key challenge is relevance: only inject memories above a similarity threshold, prefer recent ones, and periodically consolidate to merge duplicates and discard noise.

??? example "Step 3: Structured State — Task Progress & Decisions"
    Beyond raw conversation, agents need structured state to track progress: "Step 3 of 7 complete, waiting for step 4 approval." Use TypedDict or Pydantic models that agents read/write. LangGraph's state graph is the standard approach — each node reads and modifies a shared typed state. Include: task status, current step, completed results, decisions made, errors encountered, and a scratchpad for intermediate reasoning. Structured state is critical for Plan-and-Execute and Supervisor patterns where agents must coordinate. The schema must be versioned and validated — silent state corruption from schema drift is a common production failure.

??? example "Step 4: Memory Management Patterns — Write-Through and Consolidation"
    **Write-through memory** stores every interaction in real time: read relevant memories at the start of each turn, generate a response, store the interaction. This ensures the agent always has access to recent context but can be noisy — not every interaction is worth remembering. **Memory consolidation** periodically batch-processes stored interactions to extract user preferences, key facts, decision patterns, and discard noise. Run consolidation as a background job (hourly or daily) using an LLM to summarize, merge, and prune. Implement importance scoring: store decisions, preferences, and key facts; discard small talk and routine confirmations.

??? example "Step 5: Production Considerations — Privacy, Freshness, and Scale"
    Four production concerns. **Privacy**: implement data retention policies, let users delete memories, encrypt sensitive memories, and auto-redact PII before storage. **Freshness**: tag memories with timestamps and prefer recent ones when relevance scores are similar — old preferences may be outdated. **Scale**: externalize all state (Redis for short-term, vector DB for long-term, relational DB for structured state) so agent processes remain stateless and horizontally scalable. **Multi-agent state**: shared state object (LangGraph) is most common, but require strict typed schemas validated at every boundary to prevent silent data corruption. Measure retrieval precision and downstream task improvement to evaluate memory quality.

## Connections

- **Tool Use**: Memory retrieval can be implemented as a tool (`search_memory(query)`). The agent decides when to recall, just like any other tool.
- **Agent Architectures**: Deep Agents depend heavily on long-term memory for self-reflection across iterations. Plan-and-Execute needs structured state to track plan progress.
- **Multi-Agent Orchestration**: Shared state is the backbone of multi-agent coordination. LangGraph's state graph is a memory management pattern.
- **MCP & A2A**: MCP resources can expose memory systems as standardized data sources. A2A tasks carry state through their lifecycle. Both protocols need state management patterns. See [MCP Deep Dive](mcp-deep-dive.md) for MCP resources and [A2A Deep Dive](a2a-deep-dive.md) for task state management.
- **RAG**: RAG is a memory retrieval pattern — the vector store is long-term memory, the retrieval step is recall. Agent memory generalizes RAG to include episodic and procedural memory.
- **→ [Conversational RAG](../rag/conversational-rag.md)**: Session memory and query contextualization for multi-turn RAG, bridging agent memory patterns with document retrieval.
- **→ [Context Engineering](../context-engineering/index.md)**: Context budgeting, compaction, and agent harness engineering are the system-level counterparts to memory management.
- **→ [Long Context Engineering](../inference-optimization/long-context-engineering.md)**: Production techniques for million-token context — the infrastructure layer that memory systems build on.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between RAG and agent memory?", "options": ["RAG uses embeddings while agent memory uses keyword search", "RAG retrieves from a fixed knowledge base; agent memory stores and retrieves from the agent&#39;s own experience in a read-write fashion", "RAG is for short-term context; agent memory is for long-term context only", "RAG requires a vector database; agent memory works only with relational databases"], "correct": 1, "explanation": "RAG retrieves from a static, read-only knowledge base like documents or wikis. Agent memory is read-write — it stores the agent&#39;s own past conversations, decisions, and user preferences, creating new memories over time. This makes agent memory dynamic and personalized, while RAG is fixed and shared."}, {"question": "Which memory compression strategy replaces a block of old messages with an LLM-generated summary while retaining recent messages in full?", "options": ["Sliding window", "Summary compression / hierarchical compression", "Token pruning", "Embedding-based deduplication"], "correct": 1, "explanation": "Summary compression uses an LLM to distill older messages into a condensed summary, then keeps that summary alongside the most recent messages in full. This preserves key facts and decisions from the past while staying within the context window. The sliding window approach simply drops the oldest messages without summarization."}, {"question": "In the vector store long-term memory pattern, what does a cosine similarity score of 1 - distance represent?", "options": ["The cost of retrieving the memory", "The freshness of the stored memory", "The relevance of the retrieved memory to the query", "The number of times the memory has been accessed"], "correct": 2, "explanation": "When querying a vector store with cosine distance, the relevance score is computed as 1 - distance. A score close to 1.0 means the stored memory is highly semantically similar to the query. Scores above 0.8 are typically considered strong matches for memory retrieval."}, {"question": "What are the three patterns for memory management in multi-agent systems?", "options": ["Centralized, decentralized, and federated", "Shared state object (LangGraph), message passing (AutoGen), and blackboard (shared memory space)", "Episodic, semantic, and procedural", "Sliding window, summarization, and retrieval-augmented"], "correct": 1, "explanation": "Three patterns: (1) shared state object — all agents read/write a common typed state (LangGraph approach), (2) message passing — agents communicate via structured messages (AutoGen), (3) blackboard — shared memory space that agents read/write asynchronously. LangGraph&#39;s shared state is most common because it&#39;s explicit and debuggable."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="memory-and-state" data-cards='[{"front": "What are the three layers of agent memory?", "back": "Short-term memory holds the current conversation context. Long-term memory stores past interactions in a vector database. Structured state tracks task progress, decisions, and intermediate results."}, {"front": "How do you handle context window limits in long conversations?", "back": "Three strategies combined: sliding window (drop oldest messages), summarization (compress old messages into a summary), and retrieval-augmented (store everything in a vector DB, retrieve relevant context per turn)."}, {"front": "What is the difference between RAG and agent memory?", "back": "RAG retrieves from a fixed read-only knowledge base. Agent memory is read-write — the agent creates its own memories over time from past conversations, decisions, and user preferences."}, {"front": "What are the three storage types in long-term memory?", "back": "Episodic stores past conversation turns verbatim. Semantic stores extracted facts and preferences. Procedural stores learned patterns and tool usage habits."}, {"front": "How do you prevent memory pollution with irrelevant information?", "back": "Use relevance scoring above a similarity threshold, recency weighting to prefer newer memories, periodic consolidation to merge duplicates, and explicit tagging to filter by memory type."}, {"front": "What is memory consolidation?", "back": "A periodic batch process that extracts user preferences, key facts, and decision patterns from raw interactions, merges similar memories, and discards low-value noise like pleasantries."}, {"front": "How do multi-agent systems share state?", "back": "Three patterns: shared state object (LangGraph — all agents read/write a common typed state), message passing, and blackboard (shared memory space for asynchronous access)."}, {"front": "What is a common mistake with vector store retrieval?", "back": "Retrieving too many memories. 3-5 highly relevant memories beat 20 marginally relevant ones, because excessive context wastes tokens and can confuse the LLM."}, {"front": "How do you handle privacy in long-term agent memory?", "back": "Implement data retention policies, allow users to delete their memories, encrypt sensitive memories at rest, and auto-redact PII before storage."}, {"front": "What is state schema drift and how do you prevent it?", "back": "When agents modify shared state with different expectations, causing silent data corruption. Prevent by using strict typed schemas like Pydantic models and validating at every state boundary."}]'></div>
