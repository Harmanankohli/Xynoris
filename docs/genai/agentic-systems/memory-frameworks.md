---
title: Memory Frameworks
tags:
  - genai
  - agentic-systems
  - memory
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Memory Frameworks

## TL;DR

Four framework families dominate the 2025–2026 memory landscape: **managed semantic** (Mem0 — automatic entity/relationship extraction with minimal agent involvement), **OS-style explicit** (Letta — agent-controlled read/write/evict with hierarchical tiers), **temporal knowledge graph** (Graphiti — bitemporal edges supporting "what did the agent know and when" queries), and **framework-integrated** (LangMem + LangGraph — memory as a node in the agent graph). Choosing between them depends on conversation length, personalization depth, privacy requirements, and latency budget. Implementation requires solving scoping (per-user vs. per-org), cross-session persistence, memory-aware prompting, and evaluation.

**Interview key**: Know the tradeoffs between automatic extraction (Mem0) vs. agent-controlled management (Letta) vs. temporal KG (Graphiti), and when to pick each.

---

## Intuition — The Filing System Analogy

Imagine you're choosing a filing system for a law firm:

- **Managed semantic** (Mem0) is like hiring a paralegal who reads every document, extracts key facts, and files them automatically. You don't decide what to file — the paralegal does. Fast to set up, but you lose fine-grained control.
- **OS-style explicit** (Letta) is like giving each lawyer their own filing cabinet with explicit rules: "keep this on your desk, archive that, discard this." The lawyer decides what matters. More overhead, but full control.
- **Temporal knowledge graph** (Graphiti) is like a case management system that tracks not just what happened, but when each fact was known and by whom. Essential for litigation ("what did you know and when?"). More complex, but irreplaceable for temporal reasoning.
- **Framework-integrated** (LangMem) is like building the filing system into the office workflow itself — filing happens as part of the work, not as a separate step. Tight integration, but coupled to the framework.

The right choice depends on whether you need automation (Mem0), control (Letta), temporal reasoning (Graphiti), or tight framework integration (LangMem).

---

## How It Works

### 1. Managed Semantic Memory — Mem0

Mem0 extracts entities and relationships from conversations automatically. The agent doesn't decide what to remember — the memory service does.

```mermaid
flowchart TD
    subgraph Conversation
        U["User: I prefer dark mode and use VS Code"]
    end

    subgraph Mem0
        EXTRACT["Entity Extraction LLM"]
        ENTITIES["Entities:<br/>User → prefers → dark_mode<br/>User → uses → VS_Code"]
        STORE["Graph Store"]
    end

    U --> EXTRACT
    EXTRACT --> ENTITIES
    ENTITIES --> STORE

    subgraph Retrieval
        Q["Next conversation"] --> SEARCH["Semantic search"]
        SEARCH --> STORE
        STORE --> RESULTS["Relevant memories injected"]
    end
```

```python
from mem0 import Memory

# Initialize with your LLM provider
m = Memory()

# Store — Mem0 extracts entities/relationships automatically
m.add("I prefer dark mode and use VS Code for Python development", user_id="alice")
# Internally creates:
#   Entity: Alice → preference → dark_mode
#   Entity: Alice → uses → VS_Code
#   Entity: Alice → language → Python

# Retrieve — semantic search over extracted graph
memories = m.search("What editor does Alice use?", user_id="alice")
# Returns: [{"memory": "Alice uses VS Code", "score": 0.94}]

# Get all memories for a user
all_memories = m.get_all(user_id="alice")

# Update a specific memory
m.update(memory_id="mem_123", text="Alice now uses Cursor instead of VS Code")

# Delete
m.delete(memory_id="mem_123")
m.delete_all(user_id="alice")  # GDPR compliance
```

**When to use**: Customer support bots, personal assistants, any system where you want memory "for free" without the agent managing it explicitly. Works well when conversations are short-to-medium and the extraction quality is acceptable.

**Limitation**: Extraction is lossy — the LLM may miss nuances, extract wrong relationships, or hallucinate entities. No temporal reasoning (when was this fact true?). Limited control over what gets stored.

### 2. OS-Style Explicit Memory — Letta

Letta (formerly MemGPT) gives the agent explicit memory operations. The agent decides what to remember, what to evict, and what to search.

```mermaid
flowchart TD
    subgraph Agent["Letta Agent"]
        LLM["LLM Core"]
        CM["Core Memory<br/>(always in context)"]
        AM["Archival Memory<br/>(vector store)"]
        RM["Recall Memory<br/>(conversation log)"]
    end

    LLM -->|"core_memory_replace"| CM
    LLM -->|"archival_memory_insert"| AM
    LLM -->|"archival_memory_search"| AM
    LLM -->|"conversation_search"| RM
    CM -->|"always present"| LLM
    AM -->|"retrieve on demand"| LLM
```

```python
from letta import create_client

client = create_client()

# Create an agent with explicit memory blocks
agent = client.create_agent(
    name="research-assistant",
    memory_blocks=[
        {
            "label": "persona",
            "value": "I am a research assistant who helps with literature reviews.",
        },
        {
            "label": "human",
            "value": "The user is a PhD student studying NLP.",
        },
    ],
    tools=["archival_memory_insert", "archival_memory_search",
           "core_memory_append", "core_memory_replace",
           "conversation_search"],
)

# The agent manages memory through tool calls in its responses:
# - archival_memory_insert: store long-term facts
# - archival_memory_search: retrieve from long-term storage
# - core_memory_append/replace: update always-present context
# - conversation_search: search past conversation history

# Send a message — the agent decides what to remember
response = client.send_message(
    agent_id=agent.id,
    message="I found that BERT outperforms GPT on NLU benchmarks.",
    role="user",
)
# Agent may internally call:
#   archival_memory_insert("BERT outperforms GPT on NLU benchmarks (2024)")
#   core_memory_replace("human", "PhD student studying NLP, focused on BERT vs GPT comparisons")
```

**When to use**: Long-running research agents, personal assistants with deep user history, any system where the agent needs fine-grained control over its own memory. When you want the agent to reason about what's worth remembering.

**Limitation**: More expensive — every memory decision is an LLM tool call. The agent may make poor memory choices (forgetting important things, storing noise). Requires careful system prompt design to guide memory behavior.

### 3. Temporal Knowledge Graph — Graphiti

Graphiti builds a knowledge graph with bitemporal annotations. Each edge tracks both when something happened (event time) and when the agent learned it (ingestion time).

```mermaid
flowchart LR
    subgraph Graph["Graphiti Knowledge Graph"]
        direction TB
        N1["User: Alice"] -->|"works_at<br/>valid: 2024-01 → present<br/>ingested: 2024-03-10"| N2["Company: Acme"]
        N1 -->|"works_at<br/>valid: 2023-01 → 2023-12<br/>ingested: 2024-03-10"| N3["Company: Beta Inc"]
        N1 -->|"prefers<br/>valid: 2024-06 → present<br/>ingested: 2024-06-15"| N4["Language: Python"]
        N2 -->|"uses_stack<br/>valid: 2024-01 → present"| N5["Tech: AWS"]
    end
```

```python
from graphiti_core import Graphiti

# Initialize with Neo4j backend
graphiti = Graphiti(
    neo4j_uri="bolt://localhost:7687",
    neo4j_user="neo4j",
    neo4j_password="password",
)

# Ingest an episode (conversation, document, event)
await graphiti.add_episode(
    body="Alice mentioned she switched from Beta Inc to Acme in January 2024.",
    source="conversation",
    source_description="Chat with Alice",
    reference_time="2024-03-10",  # When this was said
)
# Graphiti automatically:
#   - Extracts entities: Alice, Beta Inc, Acme
#   - Creates/updates edges: Alice → works_at → Acme (valid_from: 2024-01)
#   - Invalidates old edge: Alice → works_at → Beta Inc (valid_to: 2023-12)
#   - Tags ingestion time: 2024-03-10

# Query with temporal filtering
results = await graphiti.search(
    query="Where does Alice work?",
    num_results=5,
)
# Returns current facts: Alice works at Acme

# Bitemporal query: what did we know as of February 2024?
results = await graphiti.search(
    query="Where does Alice work?",
    num_results=5,
    search_filter={"valid_at": "2024-02-15"},  # Before we learned about the switch
)
# Returns: Alice works at Beta Inc (we hadn't learned about Acme yet)
```

**When to use**: Enterprise knowledge management, compliance-heavy domains (finance, legal, healthcare), any system that needs to answer "what did we know and when?" Temporal reasoning is the killer feature — if you don't need it, simpler patterns suffice.

**Limitation**: Highest complexity. Requires a graph database (Neo4j). Entity extraction quality depends on the LLM. Query patterns are more complex than vector similarity search. Higher latency than simple vector retrieval.

### 4. Framework-Integrated Memory — LangMem + LangGraph

LangMem integrates memory directly into LangGraph's agent graph. Memory operations are graph nodes, not external service calls.

```mermaid
flowchart TD
    subgraph LangGraph["LangGraph Agent"]
        A1["Agent Node"] -->|"writes"| MEM["Memory Node<br/>(LangMem)"]
        MEM -->|"stores"| VS["Vector Store"]
        A1 -->|"reads"| RET["Retrieval Node"]
        RET -->|"queries"| VS
        RET -->|"context"| A1
    end
```

```python
from langmem import create_memory_store_manager
from langgraph.graph import StateGraph, MessagesState

# Create a memory manager scoped to a namespace
memory_manager = create_memory_store_manager(
    "anthropic/claude-sonnet-4-20250514",
    namespace=("memories", "{user_id}"),  # Per-user scoping
)

# Define a LangGraph agent with memory integration
def agent_node(state: MessagesState):
    # Retrieve relevant memories
    memories = memory_manager.search(state["messages"][-1]["content"])
    # Inject into context and call LLM
    response = llm.invoke(
        [{"role": "system", "content": f"Relevant memories: {memories}"}]
        + state["messages"]
    )
    return {"messages": [response]}

def memory_node(state: MessagesState):
    # Extract and store memories from the conversation
    memory_manager.add(state["messages"])
    return state

# Build the graph
graph = StateGraph(MessagesState)
graph.add_node("agent", agent_node)
graph.add_node("memory", memory_node)
graph.add_edge("agent", "memory")
# Memory runs after every agent turn
```

**When to use**: When you're already using LangGraph and want memory as a first-class citizen in the agent graph. Best for per-user or per-thread memory that's tightly coupled to the conversation flow.

**Limitation**: Tied to the LangGraph ecosystem. Less flexible for cross-framework use. Memory quality depends on the extraction LLM.

### 5. Choosing an Architecture

```mermaid
flowchart TD
    START["Need agent memory?"] --> Q1{"How long are conversations?"}
    Q1 -->|"Short (< 10 turns)"| SIMPLE["Simple: summary compression<br/>or sliding window"]
    Q1 -->|"Medium to long"| Q2{"Need temporal reasoning?<br/>(what did we know and when)"}
    Q2 -->|"Yes"| GRAPHITI["Graphiti<br/>Temporal KG"]
    Q2 -->|"No"| Q3{"Agent should control<br/>its own memory?"}
    Q3 -->|"Yes"| LETTA["Letta<br/>OS-style explicit"]
    Q3 -->|"No, auto-manage"| Q4{"Already using LangGraph?"}
    Q4 -->|"Yes"| LANGMEM["LangMem<br/>Framework-integrated"]
    Q4 -->|"No"| MEM0["Mem0<br/>Managed semantic"]
```

| Factor | Mem0 | Letta | Graphiti | LangMem |
|--------|------|-------|----------|---------|
| **Setup complexity** | Low | Medium | High | Medium |
| **Agent control** | None (automatic) | Full (tool-based) | Partial (extraction auto) | Partial (graph nodes) |
| **Temporal reasoning** | No | No | Yes (bitemporal) | No |
| **Scalability** | High | Medium | Medium | High |
| **Cost per turn** | Low (1 extraction call) | High (N tool calls) | Medium (extraction + graph) | Medium (extraction + retrieval) |
| **Best for** | Chatbots, support | Research, personalization | Enterprise, compliance | LangGraph projects |

### 6. Implementation Patterns

#### Memory Scoping

```python
# Per-user scoping: each user has isolated memories
namespace = ("memories", user_id)

# Per-organization scoping: shared team knowledge
namespace = ("memories", "org", org_id)

# Per-conversation scoping: thread-local memory
namespace = ("memories", "thread", thread_id)

# Hierarchical: user memories within an org
namespace = ("memories", "org", org_id, "user", user_id)
```

#### Memory-Aware Prompting

Injecting retrieved memories without overwhelming the context:

```python
def build_memory_augmented_prompt(
    query: str,
    memories: list[dict],
    max_memory_tokens: int = 500,
) -> str:
    """Inject memories into prompt with token budget control."""
    memory_section = []
    token_count = 0

    for mem in memories:
        content = mem["content"]
        tokens = estimate_tokens(content)
        if token_count + tokens > max_memory_tokens:
            break
        memory_section.append(f"- {content}")
        token_count += tokens

    if not memory_section:
        return ""

    return (
        "## Relevant memories from past conversations\n"
        "Use these for context, but verify before stating as current fact.\n\n"
        + "\n".join(memory_section)
    )
```

#### Memory Evaluation

```python
class MemoryEvaluator:
    """Evaluate memory system quality across three dimensions."""

    def evaluate_retrieval_precision(
        self, queries: list[dict], memories: list[dict]
    ) -> float:
        """Are retrieved memories relevant to the query?"""
        correct = 0
        for q in queries:
            results = memories  # Simplified
            if any(self._is_relevant(q, r) for r in results):
                correct += 1
        return correct / len(queries)

    def evaluate_retrieval_recall(
        self, queries: list[dict], all_stored: list[dict]
    ) -> float:
        """Are important memories being retrieved?"""
        # Compare retrieved set against ground truth of important memories
        ...

    def evaluate_consistency(self, memories: list[dict]) -> float:
        """Do stored memories contradict each other?"""
        contradictions = 0
        for i, m1 in enumerate(memories):
            for m2 in memories[i + 1:]:
                if self._contradicts(m1, m2):
                    contradictions += 1
        return 1.0 - (contradictions / max(len(memories), 1))

    def _is_relevant(self, query: dict, memory: dict) -> bool:
        # LLM-as-judge or semantic similarity threshold
        ...

    def _contradicts(self, m1: dict, m2: dict) -> bool:
        # LLM-as-judge for contradiction detection
        ...
```

---

## Interview Angle

**Q: Compare Mem0 and Letta — when would you pick one over the other?**
A: Mem0 for automatic, low-overhead memory — the service extracts and stores without agent involvement. Good for chatbots and support agents. Letta for agent-controlled memory — the agent explicitly decides what to remember, search, and evict. Good for research agents and personal assistants. The tradeoff is control vs. cost: Letta makes more LLM calls per turn.

**Q: What's the killer feature of Graphiti that other frameworks lack?**
A: Bitemporal reasoning. Graphiti tracks event time and ingestion time, enabling "what did the agent believe about X on February 1st?" queries — even if the agent learned about a change in March. Critical for compliance, auditing, and debugging.

**Q: How do you scope memories across a multi-tenant system?**
A: Namespace-based scoping: `("memories", org_id, user_id)`. Queries are scoped to a namespace, so User A never sees User B's memories. The namespace hierarchy should mirror your access control model.

**Q: How do you evaluate whether a memory system is working?**
A: Three metrics: retrieval precision (are top-K results relevant?), retrieval recall (are important memories found?), and consistency (do memories contradict each other?). Beyond these, measure downstream task quality vs. a no-memory baseline.

**Q: What's the challenge with memory-aware prompting?**
A: Token budget management. Retrieved memories compete for context space. Too many crowds out the conversation; too few misses useful context. Solution: a token budget (e.g., 500 tokens), ranked by relevance, with a clear separator.

**Q: When would you roll your own instead of using a framework?**
A: When needs are very simple (short conversations, no personalization) or very specialized (domain-specific extraction, custom temporal reasoning). A vector-store-plus-recency-scoring implementation is 50 lines and covers 80% of use cases.

---

## Common Mistakes

- **Choosing Graphiti when you don't need temporal reasoning**: The complexity of a bitemporal knowledge graph is only justified if you need "what did we know and when?" queries. For simple personalization, Mem0 or a vector store is simpler and cheaper.
- **Letting Mem0 extract without quality checks**: Automatic extraction is lossy. Periodically audit what the extraction LLM is creating — hallucinated entities and wrong relationships silently degrade memory quality.
- **No memory scoping in multi-tenant systems**: Without namespace isolation, memories leak between users. This is a data privacy bug, not just a quality issue.
- **Ignoring memory evaluation**: Teams build memory systems and never measure retrieval precision, recall, or consistency. Without evaluation, you can't tell if memory is helping or hurting.
- **Over-injecting memories into context**: Stuffing 15 memories into every prompt wastes tokens and can confuse the LLM. Use a token budget and aggressive relevance filtering.
- **Tight coupling to one framework**: LangMem only works with LangGraph. If you might switch frameworks, keep the memory logic abstracted behind an interface.

---

## Connections

- **[Memory Architectures](memory-architectures.md)**: The theoretical foundations. This page maps architecture patterns (OS-inspired, vector-store, KG-backed) to concrete framework implementations.
- **[Memory & State Management](memory-and-state.md)**: The companion overview page covering short-term, long-term, and structured state at a higher level.
- **[Agent Architectures](agent-architectures.md)**: Deep Agents use long-term memory for self-reflection. Plan-and-Execute uses structured state to track progress. The memory framework you choose constrains which agent patterns you can support.
- **[Multi-Agent Orchestration](multi-agent-orchestration.md)**: Shared memory across agents requires careful scoping. LangGraph's state graph is a natural integration point for LangMem.
- **[Tool Use](tool-use.md)**: In Letta, memory operations are tools. In Mem0, memory is a background service. The choice between tool-based and service-based memory affects the agent's control and cost.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between Mem0 and Letta in terms of who controls memory?", "options": ["Mem0 uses vector stores while Letta uses knowledge graphs", "Mem0 extracts memories automatically; Letta gives the agent explicit tools to read/write/evict memory", "Mem0 is cloud-hosted while Letta runs locally", "Mem0 stores only text while Letta stores structured data"], "correct": 1, "explanation": "The fundamental difference is control. Mem0 runs an extraction LLM that automatically identifies entities and relationships from conversations — the agent has no say in what gets stored. Letta exposes memory operations (archival_memory_insert, core_memory_replace, etc.) as tools that the agent calls explicitly. This gives the agent full control over its own memory at the cost of more LLM calls per turn."}, {"question": "What does Graphiti track that makes it suitable for compliance-heavy domains?", "options": ["Memory access logs and user permissions", "Bitemporal annotations: both event time (when something happened) and ingestion time (when the agent learned it)", "Encryption keys and data residency metadata", "Cost per memory operation and token counts"], "correct": 1, "explanation": "Graphiti annotates every edge in its knowledge graph with two timestamps: valid_from/valid_to (when the fact was true in the real world) and ingested_at (when the agent learned it). This bitemporal model enables queries like \"what did the agent know about X on date Y?\" — essential for audit trails, regulatory compliance, and debugging agent behavior over time."}, {"question": "When should you choose LangMem over Mem0 for memory management?", "options": ["When you need bitemporal reasoning", "When you need maximum agent control over memory", "When you are already using LangGraph and want memory as a first-class graph node", "When you need the lowest possible latency"], "correct": 2, "explanation": "LangMem is designed for tight integration with LangGraph. Memory operations become nodes in the agent graph, running automatically after each agent turn. Choose LangMem when you are already committed to the LangGraph ecosystem and want memory to be a natural part of the agent workflow rather than an external service. For agent-controlled memory, choose Letta; for temporal reasoning, choose Graphiti."}, {"question": "What is the recommended approach for memory scoping in a multi-tenant SaaS application?", "options": ["Use a single global memory store and filter results at query time", "Use namespace-based scoping that mirrors your access control model, e.g., (org_id, user_id)", "Deploy a separate memory service instance per tenant", "Store all memories in one database with a tenant_id column"], "correct": 1, "explanation": "Namespace-based scoping creates isolated memory spaces per tenant using a hierarchical key like (memories, org_id, user_id). Queries are automatically scoped to the namespace, preventing cross-tenant data leakage. This mirrors the access control model and scales better than per-tenant instances while being safer than post-query filtering."}, {"question": "What three metrics should you track to evaluate a memory system\'s quality?", "options": ["Latency, throughput, and cost", "Retrieval precision, retrieval recall, and memory consistency", "Storage size, embedding dimension, and query count", "User satisfaction, response time, and error rate"], "correct": 1, "explanation": "Retrieval precision measures whether the top-K retrieved memories are actually relevant to the query. Retrieval recall measures whether important stored memories are being found. Memory consistency checks whether stored memories contradict each other. Together these three metrics capture the quality of the memory pipeline from storage through retrieval."}]'</div>
