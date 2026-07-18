---
title: Conversational / Memory-Augmented RAG
tags:
  - genai
  - rag
  - conversational-rag
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Conversational / Memory-Augmented RAG

## TL;DR

Standard RAG treats every query as if it's the first one you've ever asked. In a conversation, this is catastrophic — "What about that company's revenue?" is meaningless without knowing *which* company was just discussed. Conversational RAG solves this by rewriting queries to be self-contained using conversation history and by maintaining session memory (short-term, medium-term, long-term) that feeds into retrieval alongside the document corpus. The cost is extra LLM calls per turn for contextualization and the engineering complexity of managing memory stores.

## Intuition

Imagine joining a meeting 10 minutes late. Everyone is discussing "the acquisition." You have no idea which acquisition, which company, or what context. You need someone to catch you up. That's what conversational RAG does for every turn — it catches the system up by rewriting each query in the full conversation context.

A conversational RAG system works like a good research assistant who remembers what you've discussed:

- **Short-term memory**: They recall the last few exchanges verbatim (sliding window).
- **Medium-term memory**: They can summarize what you talked about in the last hour.
- **Long-term memory**: They remember your preferences from previous sessions — "last time you asked about European AI regulations, you wanted the TL;DR version."

## How It Works

### Problem: Anaphoric Queries Fail Without Context

Without conversation history, these queries fail:

| Raw Query | What It Actually Means |
|-----------|----------------------|
| "What about that company's revenue?" | "What was [previously mentioned company]'s [previously discussed metric, e.g., 2025 annual] revenue?" |
| "Compare it to its competitors." | "Compare [entity from prior turn] to its competitors on [metric from prior turn]." |
| "Show me the source for that." | "What is the source document for [the claim from the last generated answer]?" |
| "Tell me more." | "Tell me more about [the topic of the last 3 exchanges]." |

### Query Contextualization

Before retrieval, rewrite the user's raw query into a self-contained question using conversation history. Two approaches:

**1. LLM-based contextualization** (recommended): Ask the LLM to rewrite. The prompt looks like:

```text
Given the conversation history and the user's latest query,
rewrite the query to be a self-contained question that doesn't
reference any prior context.

History:
User: What was Google's revenue in 2025?
Assistant: Google's 2025 revenue was $350 billion.

Latest query: "What about Microsoft?"

Rewritten: "What was Microsoft's revenue in 2025?"
```

**2. Template-based**: For simpler systems, use regex and slot-filling. This is brittle but zero-cost.

### Query Contextualization Flow

```mermaid
sequenceDiagram
    participant U as User
    participant CR as Contextualizer
    participant R as Retriever
    participant M as Memory Store
    participant L as LLM

    U->>CR: Follow-up query
    CR->>CR: Load history
    CR->>CR: Rewrite query
    CR->>R: Search documents
    CR->>M: Retrieve memories
    R-->>CR: Relevant chunks
    M-->>CR: User context
    CR->>L: Full context
    L-->>U: Context-aware answer
    CR->>M: Update memory
```

### Session Memory Architecture

Three tiers of memory, each with different persistence:

```mermaid
flowchart TD
    subgraph Memory[Session Memory Store]
        ST[Short-Term<br/>Sliding Window<br/>Last N turns]
        MT[Medium-Term<br/>Summarized History<br/>Last session]
        LT[Long-Term<br/>User Vector Store<br/>Cross-session]
    end

    U[User Query] --> C[Query Contextualizer]
    H[Conversation History] --> C
    C --> RQ[Rewritten Query]

    RQ --> R1[Document Retrieval]
    RQ --> R2[Memory Retrieval]

    ST --> R2
    MT --> R2
    LT --> R2

    R1 --> M[Merge Results]
    R2 --> M
    M --> G[Generate Answer]
    G --> ST
    G --> MT
    G --> LT

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Memory Tier | Storage | Duration | Contents | Retrieval Method |
|-------------|---------|----------|----------|-----------------|
| Short-term | In-memory list | Last 5-20 turns | Raw conversation turns | Sliding window |
| Medium-term | Key-value store | Per-session | LLM-generated summary of the session so far | Prompt injection |
| Long-term | Vector store | Cross-session | User interests, preferences, facts | Embedding similarity |

### Short-Term Memory (Sliding Window)

Keep the last $n$ turns of raw conversation. Simple to implement, consumes context window tokens.

$$C_t = \{(u_{t-n}, a_{t-n}), \ldots, (u_{t-1}, a_{t-1})\}$$

<!-- eli5-skip: explained in prose above -->

Where $u_i$ is user utterance at turn $i$, $a_i$ is assistant response. Pass $C_t$ into the query rewriter and generation prompt.

**Why $n$ matters**: Too small ( < 3 ) and you lose context for multi-turn references. Too large ( > 20 ) and you burn context window and tokens on irrelevant history. Sweet spot is 5-10 turns for most applications.

???+ eli5 "🧸 Explain Like I'm 5"
    Short-term memory is the recent conversation the model keeps handy to understand follow-ups. Picture joining a call late: someone says "What about that company?" and you have no idea which one. Keeping the last several turns — each pair being a user utterance and the assistant's reply — lets the model follow "What about Microsoft?" when the prior turn was about Google. Too few turns lose context; too many bury the point in chatter. The sweet spot is about 5-10 recent exchanges.

### Medium-Term Memory (Summarized History)

After every $k$ turns (or when a topic boundary is detected), ask the LLM to produce a running summary:

```text
Previous summary: [summary from turn 10]
Recent exchanges: [turns 11-15]

Updated summary: [new summary up to turn 15]
```

This gives the system access to the entire session's important content without cramming every raw turn into the prompt. The summary is updated incrementally to minimize cost.

### Long-Term Memory (User Vector Store)

After each session, extract key facts about the user and store them as embeddings in a user-specific vector store:

```text
User ID: 42
Session facts:
  - User prefers TL;DR summaries over detailed explanations
  - User asked about European AI regulations
  - User works at a healthcare startup
```

At the start of the next session, retrieve relevant facts and inject them into the system prompt. This personalizes the experience without requiring the user to repeat themselves.

### Dual Retrieval: Document Corpus + User Memory

At query time, retrieve from two sources in parallel:

1. **Document corpus**: Standard RAG retrieval from your knowledge base.
2. **User memory store**: Retrieve relevant user preferences and session facts.

Merge results from both sources. The merge can be simple concatenation (documents first, then memory) or weighted (boost memory results for personalization queries, document results for factual queries).

## Architecture Patterns

### Simple: Rewrite → RAG

```mermaid
flowchart LR
    Q[Raw Query] --> CR[Contextualize & Rewrite]
    H[History] --> CR
    CR --> RQ[Rewritten Query]
    RQ --> R[Retrieve]
    R --> G[Generate]
    H --> G
    G --> A[Answer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Pros: Simple, minimal changes to existing RAG pipeline. Cons: No memory retrieval, limited personalization.

### Advanced: Rewrite + Memory Retrieval → Merge → Generate

```mermaid
flowchart LR
    Q[Raw Query] --> CR[Contextualize & Rewrite]
    H[History] --> CR
    CR --> RQ[Rewritten Query]
    RQ --> DR[Document Retrieval]
    RQ --> MR[Memory Retrieval]
    Mem[(Memory Store)] --> MR
    DR --> Merge
    MR --> Merge
    Merge --> G[Generate]
    H --> G
    G --> A[Answer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Pros: Full personalization, memory-aware. Cons: More moving parts, twice the retrieval latency.

## Pitfalls

**History context window overflow**: 20 turns of detailed conversation can consume 8K+ tokens before you even retrieve documents. Use summarization aggressively. Consider hard limits on total history tokens passed to the rewriter and generator.

**Topic drift**: The user shifts from "AI regulation in the EU" to "what's for lunch." The sliding window still contains the EU discussion. The query rewriter may produce confused outputs. Detect topic drift with an embedding similarity check between consecutive turns — if similarity drops below a threshold, reset the short-term window.

**Memory staleness**: A user might say "I prefer TL;DR answers" in session 1, then "Actually, I want detailed explanations now" in session 5. Long-term memory doesn't update itself. Use recency-weighted retrieval — more recent memory entries get higher scores.

**Hallucinated user preferences**: The LLM may hallucinate facts during memory extraction. "User prefers detailed answers" when the user never said that. Validate extracted facts against the conversation before storing.

## Code Implementation

### Query Contextualization

```python
from openai import OpenAI

client = OpenAI()

def contextualize_query(
    query: str,
    history: list[dict],
    model: str = "gpt-4o-mini",
) -> str:
    """Rewrite query to be self-contained using conversation history."""
    history_text = "\n".join(
        f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content']}"
        for msg in history[-6:]  # Last 3 exchanges
    )

    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": (
                f"Given the conversation history and the user's latest query, "
                f"rewrite the latest query as a self-contained question that "
                f"doesn't reference any prior context. "
                f"Answer ONLY with the rewritten query.\n\n"
                f"History:\n{history_text}\n\n"
                f"Latest query: {query}"
            ),
        }],
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()
```

### Conversational RAG with Session Memory

```python
class SessionMemory:
    def __init__(self, max_short_term: int = 10):
        self.short_term: list[dict] = []  # Raw conversation
        self.medium_term: str = ""  # Running summary
        self.long_term: dict = {}  # Cross-session user facts
        self.max_short_term = max_short_term

    def add_turn(self, user_msg: str, assistant_msg: str) -> None:
        self.short_term.append({"role": "user", "content": user_msg})
        self.short_term.append({"role": "assistant", "content": assistant_msg})

        # Trim short-term to max window
        if len(self.short_term) > self.max_short_term * 2:
            self.short_term = self.short_term[-(self.max_short_term * 2):]

    def update_summary(self) -> None:
        """Generate or update the medium-term summary."""
        recent = self.short_term[-4:]  # Last 2 exchanges
        recent_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in recent
        )
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": (
                    f"Previous summary: {self.medium_term or 'None'}\n\n"
                    f"Recent conversation:\n{recent_text}\n\n"
                    f"Write an updated summary of the conversation so far. "
                    f"Include key facts, preferences, and entities mentioned."
                ),
            }],
            temperature=0.0,
        )
        self.medium_term = response.choices[0].message.content.strip()

    def extract_long_term_facts(self) -> None:
        """Extract user preferences and facts for cross-session memory."""
        history_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in self.short_term
        )
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": (
                    f"Extract user preferences, interests, and personal facts "
                    f"from this conversation. Return as bullet points:\n\n{history_text}"
                ),
            }],
            temperature=0.0,
        )
        facts = response.choices[0].message.content.strip()
        # Store in vector store keyed by user ID
        self.long_term["extracted_facts"] = facts

def conversational_rag(
    query: str,
    user_id: str,
    memory: SessionMemory,
    documents: list[str],
) -> str:
    """Full conversational RAG pipeline."""
    # Step 1: Contextualize query with history
    rewritten = contextualize_query(query, memory.short_term)

    # Step 2: Dual retrieval — document corpus + long-term memory
    doc_results = retrieve_documents(rewritten, documents)

    # Build context from short-term memory, medium-term summary,
    # long-term facts, and retrieved documents
    short_term_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in memory.short_term[-4:]
    )

    context_parts = []
    if memory.medium_term:
        context_parts.append(f"Session summary: {memory.medium_term}")
    if memory.long_term:
        context_parts.append(f"About the user: {memory.long_term.get('extracted_facts', '')}")
    context_parts.append(f"Previous exchange:\n{short_term_text}")
    context_parts.append(f"Retrieved documents:\n" + "\n".join(doc_results))

    full_context = "\n\n".join(context_parts)

    # Step 3: Generate
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": f"Context:\n{full_context}\n\nQuestion: {rewritten}",
        }],
    )
    answer = response.choices[0].message.content

    # Step 4: Update memory
    memory.add_turn(query, answer)
    if len(memory.short_term) % 6 == 0:  # Update summary every 3 exchanges
        memory.update_summary()

    return answer

def retrieve_documents(query: str, documents: list[str], top_k: int = 5) -> list[str]:
    """Dense retrieval. Replace with real embedding search."""
    return documents[:top_k]
```

## Interview Angle

- **"How do you handle multi-turn conversations in a RAG system?"** — Query contextualization: rewrite the user's raw query into a self-contained question using conversation history before retrieval. This handles anaphoric references, follow-ups, and topic shifts.

- **"What's the difference between short-term, medium-term, and long-term memory in conversational RAG?"** — Short-term is a sliding window of raw turns (last 5-20). Medium-term is a running LLM-generated summary of the session. Long-term is a user-specific vector store of preferences and facts persisted across sessions.

- **"How do you prevent the short-term memory from overflowing the context window?"** — Hard limit on tokens for history (e.g., 4K tokens max). Use medium-term summarization to compress older turns. Detect topic drift and reset the window.

- **"When would you use dual retrieval (document corpus + user memory) vs. simpler contextualization?"** — Dual retrieval for personalization-heavy apps (recommendation, personal assistant). Simple contextualization is sufficient for knowledge-base Q&A where user identity doesn't matter.

- **"How do you handle topic drift in long conversations?"** — Monitor embedding similarity between consecutive queries. If similarity drops below a threshold, the topic has shifted — reset the short-term window and start a new medium-term summary.

- **"What happens if the query rewriter hallucinates context that wasn't in the history?"** — It happens. Mitigate by (1) using low temperature (0.0) for rewriting, (2) validating the rewritten query against the history (does it reference entities that exist?), (3) falling back to the raw query if confidence is low.

## Common Follow-Up Questions

1. How do you evaluate query rewriting quality independently of generation quality?
2. How do you handle multi-session conversations spanning days?
3. What's the latency cost of the query rewriter and how do you mitigate it?
4. How do you handle conflicting user preferences across sessions?
5. How do you implement memory for group conversations with multiple users?

## Common Mistakes

- **No query contextualization.** Raw queries passed directly to retrieval in a multi-turn setting. This is the single most common failure in conversational RAG. Always rewrite.

- **Treating all memory tiers as optional.** If you skip query rewriting, retrieval quality collapses on follow-up queries. If you skip long-term memory, the user repeats themselves every session. Each tier solves a specific failure mode.

- **Infinite history growth.** Raw conversation history grows without bound. Set hard token limits. Use summarization. Delete old sessions. Unbounded history is the fastest path to context window overflow and $50+ per conversation in token costs.

- **Stale long-term memory.** User preferences change. Store timestamps with long-term facts and decay their relevance scores over time. Let users explicitly clear their memory.

- **No topic drift detection.** The sliding window contains irrelevant context after a topic shift. The query rewriter produces confused outputs. Detect topic shifts and reset.

## System Design Angle

Conversational RAG is the difference between a stateless API and a persistent assistant. The engineering challenge is managing state.

**State management architecture**:

```text
Conversation Session
  ├── Short-Term Memory (Redis, in-memory)
  │     └── Last 10 turns, indexed by session_id
  ├── Medium-Term Memory (Redis)
  │     └── Running summary, updated every K turns
  └── Long-Term Memory (Vector DB: Pinecone, Weaviate)
        └── User preferences, keyed by user_id
```

**Latency budget**:
- Query rewriting: ~500ms (GPT-4o-mini)
- Document retrieval: ~50ms
- Memory retrieval: ~50ms
- Generation: ~1-3s
- Total: ~2-4s with rewriting vs. ~1.5-3s without. The extra 500ms is usually worth it.

**Storage costs**:
- Short-term: negligible (in-memory, ~1KB per session)
- Medium-term: negligible (key-value, ~200 bytes per session)
- Long-term: 1 embedding per user fact at ~$0.0001/embedding. For 1M users with 10 facts each: ~$1K in embedding storage.

**Scaling**: Memory components are easy to scale because they're key-value stores. The bottleneck is the generation LLM, not the memory. Design your session store for horizontal scaling with session affinity.

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: Conversational RAG layers memory and contextualization on the standard RAG pipeline.
- **→ [Memory Architectures](../agentic-systems/memory-architectures.md)**: The three-tier memory model (short/medium/long-term) is a specific instance of general memory architectures used in agentic systems.
- **→ [Memory & State Management](../agentic-systems/memory-and-state.md)**: Covers the broader patterns for state management in conversational AI, including persistence, checkpointing, and conflict resolution.
- **→ [Cache-Augmented Generation](cache-augmented-generation.md)**: Cache responses for repeated queries to avoid redundant contextualization and retrieval.
- **→ [Advanced RAG](advanced-rag.md)**: Query decomposition and multi-hop techniques apply within turns of a conversational RAG system.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary failure mode of standard RAG in multi-turn conversations?", "options": ["It is too slow for real-time chat", "It treats each query independently, so anaphoric queries like what about that company revenue fail without conversation history", "It cannot retrieve from vector databases", "It requires too much GPU memory for chat applications"], "correct": 1, "explanation": "Standard RAG has no concept of conversation state. A follow-up query like what about that company revenue is meaningless without knowing which company was previously discussed. Query contextualization solves this by rewriting the query to be self-contained using history."}, {"question": "What are the three tiers of memory in conversational RAG?", "options": ["Episodic, semantic, and procedural memory", "Short-term (sliding window of raw turns), medium-term (summarized session), and long-term (cross-session user facts)", "Cache, database, and file storage", "Input, hidden, and output memory"], "correct": 1, "explanation": "Short-term memory keeps the last 5-20 raw turns. Medium-term memory is a running LLM-generated summary of the session. Long-term memory stores user preferences and facts in a vector store, persisted across sessions for personalization."}, {"question": "What is query contextualization in conversational RAG?", "options": ["Measuring how relevant the query is to the conversation", "Rewriting the user raw query into a self-contained question by incorporating conversation history before retrieval", "Shortening the query to fit the context window", "Translating the query into multiple languages"], "correct": 1, "explanation": "Query contextualization passes the raw query plus conversation history to an LLM, which rewrites it as a standalone question. For example, what about Microsoft becomes what was Microsoft revenue in 2025 when the prior turn discussed Google revenue."}, {"question": "How should you handle topic drift in a long conversation?", "options": ["Keep all history in the context window", "Monitor embedding similarity between consecutive queries and reset the short-term window when a topic shift is detected", "Ask the user to confirm the topic before every response", "Always use the full conversation history regardless of topic"], "correct": 1, "explanation": "Topic drift makes the sliding window contain irrelevant context. By monitoring embedding similarity between consecutive user queries, you can detect when the topic has shifted and reset the short-term window. This prevents the query rewriter from producing confused outputs that mix unrelated topics."}, {"question": "What is the latency cost of adding query contextualization to a RAG pipeline?", "options": ["~500ms (one extra LLM call to a cheap model like GPT-4o-mini)", "~5 seconds", "Negligible because it runs in parallel with retrieval", "~2 seconds because it requires a large model"], "correct": 0, "explanation": "Query contextualization adds approximately 500ms latency using a cheap model like GPT-4o-mini. This is usually acceptable given the dramatic improvement in retrieval quality for follow-up queries. For latency-critical apps, cache the rewritten query for repeated conversation patterns."}]'></div>
<div class="flashcard-deck" data-deck-id="conversational-rag" data-cards='[{"front": "How does conversational RAG differ from single-turn RAG?", "back": "Conversational RAG maintains conversation history and uses it to contextualize queries. It resolves anaphora (references like it or that), tracks information needs across turns, and decides when to retrieve vs use existing context."}, {"front": "What is conversational query rewriting?", "back": "Rewriting the current user utterance in the context of conversation history to create a self-standing query for retrieval. For example, What about the other one becomes What other recommendation systems are there."}, {"front": "How does conversational RAG handle multi-turn information needs?", "back": "The system tracks what information has already been retrieved and what the user has confirmed. It retrieves new information only for uncovered aspects, avoiding redundant retrievals and maintaining coherent context across turns."}, {"front": "What is the role of memory in conversational RAG?", "back": "Conversation history is stored in short-term memory for context. Retrieved chunks can be cached in working memory. User preferences and past interactions inform future retrievals. Memory also tracks which information the user has seen."}, {"front": "When should a conversational RAG system retrieve vs generate from memory?", "back": "Retrieve when the current query introduces new information needs not satisfied by existing context. Generate from memory when the answer is already in the conversation history. An explicit retrieval gate decides this based on query novelty."}, {"front": "What are the evaluation metrics specific to conversational RAG?", "back": "Conversation-level metrics: information completeness across turns, anaphora resolution accuracy, redundancy (re-retrieving same info), and consistency across turns. Turn-level metrics: retrieval relevance and answer faithfulness."}, {"front": "What is contextual retrieval in conversational settings?", "back": "The query is embedded together with conversation summaries or recent history to provide context for similarity search. This helps the retriever understand the temporal and topical context of the current question."}]'></div>


