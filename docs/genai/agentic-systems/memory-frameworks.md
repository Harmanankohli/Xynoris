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

The right memory framework depends on conversation length, personalization depth, privacy, and latency — and the wrong choice is expensive to undo. Four families dominate the 2025–2026 landscape: **managed semantic** (Mem0), **OS-style explicit** (Letta), **temporal knowledge graph** (Graphiti), and **framework-integrated** (LangMem + LangGraph). Each trades off automation against control differently.

**Interview key**: Understand the tradeoffs between automatic extraction (Mem0), agent-controlled management (Letta), and temporal KG (Graphiti), and when to pick each.

???+ eli5 "🧸 Explain Like I'm 5"
    Memory frameworks are pre-built tools that handle the "remember this" problem for your agent. Mem0 is like a smart assistant who reads your notes and highlights the important parts automatically. Letta gives the agent explicit read/write control, like its own mental filing cabinet. Graphiti stores facts as a timeline so the agent knows not just what is true, but when it became true. Picking the right one depends on how much control versus automation you want.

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

=== "Mem0"

    **Type:** Managed semantic memory — automatic entity extraction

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

- **Control:** Low — automatic extraction, no agent decision
    - **Temporal:** No — no tracking of when facts were true
    - **Best for:** Customer support bots, personal assistants, memory "for free"
    - **Limitation:** Extraction is lossy, no temporal reasoning, limited control

=== "Letta"

    **Type:** OS-style explicit memory — agent decides what to remember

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

- **Control:** High — agent decides what to store/evict/search
    - **Temporal:** No
    - **Best for:** Long-running research agents, deep user history, fine-grained control
    - **Limitation:** Expensive (LLM tool calls per memory decision), poor memory choices possible

=== "Graphiti"

    **Type:** Temporal knowledge graph — bitemporal annotations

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

- **Control:** Medium — automatic KG extraction
    - **Temporal:** Yes — tracks valid_from/ingested time per edge
    - **Best for:** Scenarios requiring temporal reasoning, fact evolution tracking
    - **Limitation:** Requires Neo4j infra, more complex setup

=== "When to Choose"

    **LangMem** — Framework-integrated memory (tight LangChain coupling)

    - **Control:** Medium — graph node integration
    - **Temporal:** No
    - **Best for:** LangChain/LangGraph ecosystem users
    - **Limitation:** Tied to LangGraph ecosystem

    | Scenario | Recommended |
    |----------|------------|
    | Quick setup, automatic | Mem0 |
    | Agent-controlled memory | Letta |
    | Temporal reasoning | Graphiti |
    | LangGraph project | LangMem |

    **Choosing an architecture:**
    - Short conversations (<10 turns) → sliding window, no framework needed
    - Medium-long, need temporal reasoning → Graphiti
    - Medium-long, need agent control → Letta
    - Medium-long, automatic → Mem0 (or LangMem if on LangGraph)

    **Implementation patterns:**
    - **Memory scoping:** `("memories", org_id, user_id)` for multi-tenant isolation
    - **Memory-aware prompting:** Token budget of ~500 tokens, ranked by relevance
    - **Evaluation:** Measure retrieval precision, recall, and consistency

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

<div class="quiz" data-questions='[{"question": "What is the key difference between Mem0 and Letta in terms of who controls memory?", "options": ["Mem0 uses vector stores while Letta uses knowledge graphs", "Mem0 extracts memories automatically; Letta gives the agent explicit tools to read/write/evict memory", "Mem0 is cloud-hosted while Letta runs locally", "Mem0 stores only text while Letta stores structured data"], "correct": 1, "explanation": "The fundamental difference is control. Mem0 runs an extraction LLM that automatically identifies entities and relationships from conversations — the agent has no say in what gets stored. Letta exposes memory operations (archival_memory_insert, core_memory_replace, etc.) as tools that the agent calls explicitly. This gives the agent full control over its own memory at the cost of more LLM calls per turn."}, {"question": "What does Graphiti track that makes it suitable for compliance-heavy domains?", "options": ["Memory access logs and user permissions", "Bitemporal annotations: both event time (when something happened) and ingestion time (when the agent learned it)", "Encryption keys and data residency metadata", "Cost per memory operation and token counts"], "correct": 1, "explanation": "Graphiti annotates every edge in its knowledge graph with two timestamps: valid_from/valid_to (when the fact was true in the real world) and ingested_at (when the agent learned it). This bitemporal model enables queries like \"what did the agent know about X on date Y?\" — essential for audit trails, regulatory compliance, and debugging agent behavior over time."}, {"question": "When should you choose LangMem over Mem0 for memory management?", "options": ["When you need bitemporal reasoning", "When you need maximum agent control over memory", "When you are already using LangGraph and want memory as a first-class graph node", "When you need the lowest possible latency"], "correct": 2, "explanation": "LangMem is designed for tight integration with LangGraph. Memory operations become graph nodes in the agent&#39;s execution flow, making memory a first-class citizen in the orchestration. Choose LangMem when you are already invested in the LangGraph ecosystem and want seamless memory integration without adding an external service."}, {"question": "What is the main limitation of automatic extraction in Mem0?", "options": ["It is too slow for real-time applications", "Extraction is lossy — the LLM may miss nuances, extract wrong relationships, or hallucinate entities", "It requires a GPU to run the extraction model", "It cannot store more than 1000 memories per user"], "correct": 1, "explanation": "Mem0 uses an LLM to extract entities and relationships from conversations. This extraction is lossy: the LLM may miss subtle context, extract incorrect relationships (e.g., \"user dislikes Python\" instead of \"user dislikes JavaScript\"), or hallucinate entities. Without periodic quality audits, silently degraded memory erodes the agent&#39;s understanding of the user."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="memory-frameworks" data-cards='[{"front": "What are the four memory framework families in 2025-2026?", "back": "Mem0 for managed semantic automatic extraction, Letta for OS-style explicit agent-controlled memory, Graphiti for temporal knowledge graph with bitemporal annotations, and LangMem for framework-integrated memory within LangGraph."}, {"front": "What is the key difference between Mem0 and Letta?", "back": "Mem0 extracts memories automatically via a background service — the agent has no control over what is stored. Letta gives the agent explicit tool calls to read, write, search, and evict its own memory."}, {"front": "What is Graphiti's killer feature?", "back": "Bitemporal reasoning — it tracks both event time (valid_from, valid_to) and ingestion time (when the agent learned the fact), enabling what did the agent believe about X on date Y queries critical for compliance and auditing."}, {"front": "When should you choose LangMem over other frameworks?", "back": "When you are already using LangGraph and want memory as a first-class graph node tightly integrated into the agent workflow. The trade-off is tight coupling to the LangChain ecosystem."}, {"front": "How do you scope memories across a multi-tenant system?", "back": "Use namespace-based scoping with (org_id, user_id) hierarchy that mirrors the access control model. Queries are scoped to a namespace so User A never sees User B's memories."}, {"front": "What three metrics evaluate whether a memory system is working?", "back": "Retrieval precision (are top-K results relevant?), retrieval recall (are important memories found?), and consistency (do memories contradict each other?). Measure downstream task quality vs a no-memory baseline."}, {"front": "What is memory-aware prompting?", "back": "Retrieved memories compete for context space within a token budget around 500 tokens, ranked by relevance with a clear separator. Too many memories crowd out the conversation; too few miss useful context."}, {"front": "When would you roll your own memory instead of using a framework?", "back": "When needs are very simple with short conversations and no personalization, or very specialized with domain-specific extraction needs. A vector-store with recency scoring is about 50 lines and covers 80 percent of use cases."}, {"front": "What trade-off exists between automation and control in memory frameworks?", "back": "Mem0 gives high automation with low control but risks lossy extraction. Letta gives full agent control with more LLM calls per turn. Graphiti gives temporal precision at the cost of Neo4j infrastructure complexity."}, {"front": "What is a common mistake with Mem0 automatic extraction?", "back": "Not auditing the extraction LLM periodically. Hallucinated entities and wrong relationships silently degrade memory quality over time without any visible error signal."}]'></div>
