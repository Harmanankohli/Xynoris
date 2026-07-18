---
title: "Virtual Context & Memory"
tags:
  - agentic-systems
  - memory
  - context-management
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Virtual Context & Memory

## TL;DR

Agents hit the context window ceiling on long conversations, large codebases, or extended research. Virtual context memory solves this by treating the LLM's context window as fast-access RAM and an external store as infinite disk — paging relevant memories in and out as needed. MemGPT (now Letta) pioneered this: the agent self-manages its own context by writing to and reading from archival storage using explicit tools. Three key operations power this: **paging** (evict/load memory blocks), **summarization** (compress old context into condensed representations), and **retrieval** (find relevant memories from vector storage). The hard problems are deciding what to evict, when to summarize, and how to maintain coherence across context swaps.

**Interview key**: Design a virtual memory system for a long-running agent, explain the paging policy, and discuss the coherence problem.

???+ eli5 "🧸 Explain Like I'm 5"
    Your desk can only hold a few papers at a time. When you need more papers, you have to move some papers into a filing cabinet and take different ones out. But you can't just throw papers away — you might need them later. Virtual context memory is the filing cabinet for the agent's brain. The agent decides which memories stay on the desk (context window) and which go into the cabinet (external storage). The trick is knowing which papers to grab from the cabinet before you need them.

---

## Intuition — The Librarian's Desk

Imagine a librarian working at a small desk. The desk can hold only 5 books at a time. A patron asks a complex research question that requires 30 books. The librarian:

1. Starts with 5 books most relevant to the question.
2. As she reads, some books become irrelevant and others become necessary.
3. She pages books out (back to the shelf) and pages new books in.
4. She might write notes (summaries) about the books she returned, so she remembers what they said without pulling them again.

This is exactly what virtual context memory does. The desk is the context window. The shelf is a vector database. The notes are compressed summaries. The librarian's judgment about what to page in/out is the memory management policy.

```mermaid
flowchart TD
    subgraph FastMemory["Fast Memory (Context Window)"]
        W[Working Context<br/>~128K tokens]
    end

    subgraph SlowMemory["Slow Memory (External Store)"]
        A1[Archival Storage<br/>Vector DB]
        A2[Summary Store<br/>LLM-compressed]
        A3[Conversation Logs<br/>Raw history]
    end

    W <-->|Page in/out| M[Memory Manager]
    M -->|Retrieve relevant| A1
    M -->|Compress & store| A2
    M -->|Log full history| A3

    M -->|Eviction policy| P{Which to evict?}
    P -.->|Least recently used| W
    P -.->|Lowest relevance| W
    P -.->|Oldest| W

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. MemGPT Architecture

MemGPT (Packed et al., 2023) introduces an operating-system-inspired memory hierarchy:

- **Core memory**: The context window itself. Contains system prompt, recent conversation, and active task state. Fast to read/write but limited capacity.
- **Archival memory**: A vector database storing all past conversation chunks, documents, and learned facts. Queryable by semantic similarity. Slow to read but unlimited capacity.
- **Memory manager**: A special system module that decides when to page data between core and archival memory. The agent triggers this by calling functions like `archival_memory_insert`, `core_memory_replace`, or `conversation_search`.

```python
# MemGPT-style memory management functions
functions = [
    {
        "name": "conversation_search",
        "description": "Search past conversations for similar content",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"}
            }
        }
    },
    {
        "name": "archival_memory_insert",
        "description": "Store a memory in archival storage",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Memory to store"}
            }
        }
    }
]
```

### 2. Paging Policies

Three strategies for deciding what to evict from the context window:

| Policy | Mechanism | Best For |
|---|---|---|
| **LRU (Least Recently Used)** | Evict memories not accessed in the longest time | General-purpose, simple to implement |
| **Relevance-based** | Evict memories with lowest relevance score to current task | Task-focused conversations |
| **Importance-based** | Assign importance scores during memory creation; evict lowest | When memory quality varies widely |
| **Hybrid** | Score = relevance × recency × importance | Production systems |

The agent can also **pin** critical context (system prompt, user identity, active task) to prevent eviction.

### 3. Summarization-Based Compression

When too much old context exists, compress it into a summary:

```text
Original (500 tokens):
  "The user said they prefer PostgreSQL over MySQL because of better JSON support.
  They use AWS RDS for hosting. In the last conversation, they asked about migration
  strategies from MySQL to PostgreSQL. The user mentioned their team is moving to
  microservices and needs a database that handles JSON well."

Summary (80 tokens):
  "User prefers PostgreSQL for JSON support, uses AWS RDS. Currently migrating from
  MySQL as part of microservices transition."
```

The agent can retrieve the original context later if needed, but the summary is sufficient for most interactions. This is analogous to an LRU cache with compression: old entries get compressed rather than deleted.

---

## Key Equations

### Context Budget Management

The agent's context window usage at time $t$:

$$C(t) = C_{\text{system}} + C_{\text{active}}(t) + C_{\text{retrieved}}(t) + C_{\text{summary}}(t) \leq C_{\text{max}}$$

<!-- eli5-skip: explained in prose above -->

Each component is a block of tokens. The sum must stay under the model's context limit.

| Symbol | Meaning |
|---|---|
| $C_{\text{system}}$ | System prompt and agent definition (fixed) |
| $C_{\text{active}}(t)$ | Current task and recent conversation |
| $C_{\text{retrieved}}(t)$ | Memories paged in from archival storage |
| $C_{\text{summary}}(t)$ | Compressed history summaries |
| $C_{\text{max}}$ | Model's maximum context window |

**Mini-example:** GPT-4o has 128K token limit. System = 2K. Active conversation = 30K. Retrieved memories = 40K. Summary = 20K. Total = 92K — 36K headroom. When active grows to 50K, something must be evicted or summarized.

???+ eli5 "🧸 Explain Like I'm 5"
    Your backpack has room for 10 toys. You always keep your favorite toy (system prompt). You take 3 toys to play with today (active). You bring 4 toys from your closet that match today's game (retrieved). And you have 2 toys that are squished into a tiny ball (summary). That's all 10 — if you want one more toy, one has to go back to the closet.

### Retrieval Score

The relevance of a stored memory $m$ to the current context $q$:

$$S(m, q) = \text{sim}(\text{emb}(m), \text{emb}(q)) \cdot \alpha^{\Delta t} \cdot \beta^{\text{access count}}$$

<!-- eli5-skip: explained in prose above -->

where $\alpha < 1$ applies recency decay and $\beta < 1$ penalizes frequently retrieved memories (to prevent the same memories from dominating).

| Symbol | Meaning |
|---|---|
| $\text{sim}$ | Cosine similarity of embeddings |
| $\alpha$ | Recency decay factor (e.g., 0.95) |
| $\Delta t$ | Time since memory was created |
| $\beta$ | Frequency penalty factor (e.g., 0.9) |
| $\text{access count}$ | Number of times this memory was retrieved |

**Mini-example:** Memory has similarity 0.85, is 10 days old ($\alpha^{10} = 0.95^{10} = 0.60$), and was accessed 5 times ($\beta^{5} = 0.9^{5} = 0.59$). Score = 0.85 × 0.60 × 0.59 = 0.30. A newer, less-accessed memory with the same similarity would score higher.

???+ eli5 "🧸 Explain Like I'm 5"
    You have a journal with memory notes. When you need to remember something, you look for notes that match what you're thinking about. But you also consider: old memories fade a little (you forget details), and if you keep reading the same note over and over, you should maybe look at other notes too. The score combines how well it matches, how fresh it is, and how many times you've already read it.

---

## Code Implementation

### Virtual Context Manager with Paging

```python
import json
import numpy as np
from openai import OpenAI
from typing import List, Dict, Optional
from dataclasses import dataclass, field

client = OpenAI()

@dataclass
class MemoryBlock:
    content: str
    token_count: int
    timestamp: float
    access_count: int = 0
    importance: float = 0.5
    embedding: Optional[List[float]] = None

class VirtualContextManager:
    def __init__(self, max_context_tokens: int = 128000):
        self.max_context = max_context_tokens
        self.core_memory: List[MemoryBlock] = []
        self.archival_memory: List[MemoryBlock] = []
        self.summary_cache: Dict[str, MemoryBlock] = {}

    def _get_embedding(self, text: str) -> List[float]:
        resp = client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
        )
        return resp.data[0].embedding

    def add_to_working_context(self, content: str, importance: float = 0.5):
        emb = self._get_embedding(content)
        block = MemoryBlock(
            content=content,
            token_count=len(content.split()),
            timestamp=__import__("time").time(),
            importance=importance,
            embedding=emb,
        )
        self.core_memory.append(block)
        self._evict_if_needed()

    def _evict_if_needed(self):
        current = sum(b.token_count for b in self.core_memory)
        while current > self.max_context and self.core_memory:
            # Score: lower = better to evict
            def evict_score(block: MemoryBlock) -> float:
                recency = block.timestamp  # newer = higher
                importance = block.importance
                access = block.access_count + 1
                return importance * recency / access

            worst = min(self.core_memory, key=evict_score)
            self.core_memory.remove(worst)
            self.archival_memory.append(worst)
            current -= worst.token_count

    def retrieve_relevant(self, query: str, k: int = 5) -> List[str]:
        query_emb = self._get_embedding(query)
        candidates = self.archival_memory + list(self.summary_cache.values())

        scored = []
        for block in candidates:
            if block.embedding is None:
                continue
            sim = np.dot(query_emb, block.embedding) / (
                np.linalg.norm(query_emb) * np.linalg.norm(block.embedding)
            )
            scored.append((sim, block))
            block.access_count += 1

        scored.sort(reverse=True)
        return [block.content for _, block in scored[:k]]

    def compress_oldest(self, n_blocks: int = 5):
        oldest = sorted(self.core_memory, key=lambda b: b.timestamp)[:n_blocks]
        combined = "\n".join(b.content for b in oldest)

        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"Summarize this conversation concisely:\n{combined}",
            }],
        )
        summary = resp.choices[0].message.content

        for block in oldest:
            self.core_memory.remove(block)

        summary_emb = self._get_embedding(summary)
        summary_block = MemoryBlock(
            content=summary,
            token_count=len(summary.split()),
            timestamp=__import__("time").time(),
            embedding=summary_emb,
        )
        self.summary_cache[summary] = summary_block
        self.core_memory.append(summary_block)

    def get_context(self) -> str:
        return "\n".join(b.content for b in self.core_memory)

# Usage
vcm = VirtualContextManager(max_context_tokens=4000)

# Simulate a long conversation
for i in range(50):
    vcm.add_to_working_context(
        f"User message {i}: I'm working on project planning...",
        importance=0.3 if i % 5 != 0 else 0.9,
    )

# Compress when needed
vcm.compress_oldest(n_blocks=10)

# Retrieve relevant past
results = vcm.retrieve_relevant("What did we decide about deadlines?")
for r in results:
    print(r)
```

---

## Interview Angle

Interviewers probe virtual context to test your understanding of memory management under constrained context windows.

!!! info "What Interviewers Want to Hear"
    - **Memory hierarchy**: Core (fast, small), archival (slow, large), summary (compressed). Like CPU cache hierarchy.
    - **Eviction policy**: LRU is simple, but importance-weighted hybrid policies work better. Pin critical context.
    - **Coherence problem**: Paging memories out and back in can cause the agent to "forget" context. Summaries help but lose information.

**Common question phrasings:**

1. "Design a memory system for an agent that operates continuously for 30 days."
2. "Your agent keeps forgetting what the user said 10 messages ago. How do you fix this?"
3. "Compare MemGPT's approach to the sliding window approach for long conversations."
4. "How do you handle conflicting memories when paging information back into context?"
5. "Design an importance scoring function for determining what stays in the context window."
6. "What happens when the agent needs information that was archived but not summarized well?"
7. "How would you test whether your virtual memory system is actually improving recall?"
8. "Compare the summarization approach vs. the retrieval approach for long-context tasks."

## Common Mistakes

- **No access frequency tracking**: The same memory gets paged in and out repeatedly (thrashing). Track access frequency and add a retrieval cost penalty.
- **Summary too aggressive**: Summarizing everything into 10 tokens loses all signal. Keep at least 20-30% compression ratio per summarization.
- **Forgetting to pin system instructions**: System prompt gets evicted because it wasn't marked as high-importance. Pin system + safety rules.
- **One-size-fits-all importance**: Giving every user message the same importance score. Use the LLM to dynamically score importance during writing.
- **No vector index on archival memory**: Linear scan over 10,000 memories is too slow. Build an HNSW or IVF index for approximate nearest neighbor search.
- **Context fragmentation**: Paged-in memories have no temporal order, confusing the agent. Always include timestamps with paged-in blocks.

## Connections

- **Prerequisite:** [Memory Architectures](memory-architectures.md) — The four memory taxonomy is the foundation for virtual context management.
- **Related:** [Memory Frameworks](memory-frameworks.md) — Mem0, Letta, LangMem implement virtual context differently. Compare their approaches.
- **Related:** [Sleep-Time Compute](sleep-time-compute.md) — Background consolidation of memories during idle periods.
- **Related:** [Long-Horizon Agents](long-horizon-agents.md) — Virtual context is essential for agents that run for hours or days.
- **Paper:** [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) — Packed et al., 2023.
- **Next:** [Sleep-Time Compute](sleep-time-compute.md) — Processing and consolidating memories during agent idle time.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental analogy MemGPT draws from operating systems?", "options": ["LLM = CPU, prompt = hard drive", "Context window = RAM (fast, limited), external storage = disk (slow, unlimited)", "Memory = cache, tools = GPU", "Context window = network, archival = local storage"], "correct": 1, "explanation": "MemGPT treats the context window as RAM — fast access but limited capacity. Archival storage (vector DB) is the disk — slower but effectively infinite. The agent explicitly manages what gets paged into RAM and what gets evicted to disk, just like an OS manages virtual memory."}, {"question": "What is the context coherence problem in virtual memory systems?", "options": ["The agent runs out of disk space", "After paging memories in and out, the agent loses situational awareness and produces inconsistent responses", "The agent can&#39;t find the right memory because the vector index is too slow", "Summarization loses all important details"], "correct": 1, "explanation": "When memories are paged out and then back in, the agent may lose track of temporal ordering, miss subtle connections between facts, or contradict itself. For example, it might agree to a deadline that was already established and archived. Timestamps, summary context, and pinned working memory help maintain coherence."}, {"question": "What is the optimal eviction policy for a general-purpose agent memory system?", "options": ["Always evict the oldest memory (FIFO)", "Always evict the least recently used (LRU)", "A hybrid policy scoring importance, recency, and access frequency", "Never evict — just compress"], "correct": 2, "explanation": "LRU alone misses high-importance memories that were accessed recently but are critical. FIFO ignores access patterns entirely. A hybrid policy combines: importance (how valuable is this memory), recency (how fresh), and access frequency (how often it&#39;s needed). Each factor gets a weight tuned to the use case."}, {"question": "What happens if the summarization compression ratio is too aggressive?", "options": ["The summary takes more tokens than the original", "Critical details get lost, causing the agent to miss important context", "The agent runs faster because there&#39;s less to process", "The vector index becomes corrupted"], "correct": 1, "explanation": "Overly aggressive summarization (e.g., compressing 1000 tokens into 10) loses most details. The agent keeps generic summary context but misses specifics — dates, names, decisions, preferences. A 20-30% compression ratio typically preserves the most important signal while reducing token count."}, {"question": "How should the agent handle memories that directly contradict each other?", "options": ["Ignore the older memory", "Flag both with timestamps and let the task context determine which to use", "Delete both memories", "Average the embeddings of both memories"], "correct": 1, "explanation": "Contradictory memories happen when user preferences change or when the agent was wrong. Preserve both with timestamps. The task context determines which to use: recent preference changes override old ones, but sometimes you need the old information (e.g., &#39;the user used to prefer MySQL&#39;). Never silently delete or average contradictory memories."}]'></div>

