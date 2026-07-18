---
title: "Context Budgeting"
tags:
  - genai
  - context-engineering
  - budgeting
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Context Budgeting

## TL;DR

Every LLM call has a fixed token budget — 32K, 100K, or 200K tokens — and every component competes for space in it. Instructions, tool definitions, retrieved documents, conversation history, and few-shot examples all consume tokens with diminishing marginal returns. Context budgeting is the practice of allocating that fixed resource rationally: measuring utilization per component, applying marginal-value thinking, and enforcing overflow policies. Most production failures come from budget violations, not capability gaps.

## Intuition

You have a suitcase. Instructions are the clothes — you need them, but you can pack only what's essential. Tool definitions are the shoes — bulky but necessary for specific activities. Retrieved documents are the books — valuable but heavy. Conversation history is your travel journal — nice to have, but three months of daily entries weigh a ton.

A good packer knows the marginal value of each item: the third pair of shoes is worthless if it means leaving your passport behind. A good context budgeter knows the marginal value of each token: the fifteenth retrieved chunk may be noise if it costs you the last ten turns of conversation history.

## The Budget Mindset

```mermaid
graph LR
    subgraph "Token Pool (C)"
        A[Instructions 10%]
        B[Tool Definitions 20%]
        C[Retrieved Docs 30%]
        D[History 35%]
        E[Examples 5%]
    end
    A --> F{Maximize Task Success}
    B --> F
    C --> F
    D --> F
    E --> F
    style F fill:#e8f5e9

linkStyle default stroke:#888,stroke-width:1.5px;
```

You have $C$ tokens per turn — the model's context window. Every component you add consumes a slice of $C$. The budgeter's job is to decide the allocation $A$ that maximizes task success $S$:

$$S = f(\text{instructions}, \text{tools}, \text{retrieval}, \text{history}, \text{examples}) \quad \text{subject to} \quad \sum \text{tokens}_i \leq C$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of the context window as a suitcase with a fixed weight limit C. Each component (system
    prompt, tool definitions, retrieved chunks, chat history, examples) takes up space — tokens.
    The equation says: task success S depends on how you fill the suitcase, subject to the total
    not exceeding C. There is no magic formula for f; the point is that adding more of any one
    component forces you to cut something else. More retrieved documents = less history. More
    tools = less room for examples. Context budgeting is the art of packing the suitcase to
    maximize the chance of a good response.

Read this as: you have a fixed container. Every component trades off against every other. Adding 2,000 more tokens of retrieval means 2,000 fewer tokens of history. The goal is allocation, not maximization of any single component.

### Marginal Value Per Token

Not all tokens are equally valuable. The marginal value — the improvement in output quality from one more token of a given component — follows a steep decay curve.

| Component | Marginal Value Profile | Typical Budget |
|-----------|----------------------|----------------|
| **Instructions / System prompt** | High initial, flat decay. The first 500 tokens establish behavior. Tokens beyond 2K rarely improve compliance. | 1,000–3,000 |
| **Tool definitions** | High for active tools, negative for unused ones. Each tool consumes ~200–500 tokens. 50 tools = 10K–25K tokens. | Variable (see below) |
| **Few-shot examples** | High for the first 3-5, near-zero beyond 10. Diminishing returns hit fast. | 3–5 examples |
| **Retrieved documents** | High for top-2, sharply declining. Position bias means only the first few results influence output. | 2–3 chunks |
| **Conversation history** | Recency-weighted. Last 5 turns carry most signal. Older turns add marginal value and may add noise. | Last 5–10 turns |
| **Memory (summaries)** | High if structured and current. Low if stale or poorly formatted. | 500–1,500 tokens |

### Token Accounting

Production teams measure token consumption per component on every call:

```python
import tiktoken

class ContextBudget:
    def __init__(self, model: str = "gpt-4", limit: int = 32000):
        self.encoder = tiktoken.encoding_for_model(model)
        self.limit = limit
        self.components = {}

    def add(self, name: str, content: str | list[dict]) -> int:
        """Register a component and return its token count."""
        if isinstance(content, list):
            text = "".join(m.get("content", "") for m in content)
        else:
            text = content
        tokens = len(self.encoder.encode(text))
        self.components[name] = tokens
        return tokens

    def total(self) -> int:
        return sum(self.components.values())

    def summary(self) -> dict:
        return {
            "total": self.total(),
            "limit": self.limit,
            "available": self.limit - self.total(),
            "usage_pct": round(100 * self.total() / self.limit, 1),
            "breakdown": dict(sorted(self.components.items(), key=lambda x: -x[1])),
        }
```

Context utilization — the fraction of the window consumed — is the first metric to monitor. Agents running at >90% utilization are one long document away from truncation or failure.

### Cost and Latency Coupling

Tokens are not free. Every input token incurs both monetary cost and latency. Doubling context doubles prefill time — the model processes every token before generating a single output. For a 32K context, prefill can take 2–5 seconds on standard inference stacks.

This coupling means context budgeting affects serving economics directly. Reducing context from 32K to 16K cuts both API cost and latency by roughly half, and the per-call savings compound across millions of requests.

- **[Cost Optimization](../inference-optimization/cost-optimization.md)**: Deeper treatment of token-cost economics at production scale.
- **[Prefix Caching](../inference-optimization/prefix-caching.md)**: Shared prefixes (system prompt, tool defs) get cached, so their prefill cost amortizes across conversations.

## Prompt and Context Compression

When you exceed the budget, three strategies exist:

**Summarization** replaces verbose history with a condensed version. The best fidelity preservation but requires an extra LLM call and can lose detail.

**Truncation** drops the oldest content. Simple, fast, but loses potentially useful information. The default in most frameworks.

**Eviction policies** selectively remove low-value content. Drops by importance score, recency, or relevance — more nuanced than truncation.

LLMLingua-style compression goes further: it prunes tokens within documents by removing those a smaller model predicts as low-information. This can achieve 2–5x compression with <2% quality loss on retrieval tasks.

### Just-in-Time Retrieval vs. Preloading

The decision to preload context or retrieve on demand is a latency vs. reliability trade-off.

| Strategy | When It Wins | Cost |
|----------|-------------|------|
| **Preload** | Context is small, known in advance, and needed on every turn | Wastes tokens if not all content is used |
| **Just-in-time** | Context is large or unpredictable; only retrieve what the current query needs | Adds a retrieval step per call |

For most agent architectures, the right answer is hybrid: preload core instructions and active tool definitions (fixed overhead), retrieve documents and memory on demand (variable overhead). The fixed overhead should consume no more than 30–40% of the budget, leaving headroom for dynamic content.

### Tool-Schema Slimming

Tool definitions dominate budgets in tool-using agents. A single tool with 3 parameters and 2 sentences of description costs 300–500 tokens. Fifty tools consume 15K–25K tokens before a single user message.

Techniques to slim tool schemas:

- **Progressive disclosure**: Only load tool definitions relevant to the current task phase. A customer support agent doesn't need the refund tool visible during authentication.
- **Descriptions as filters**: Use short, keyword-dense descriptions. "Refund — process a refund for order" beats "This tool processes refunds for customer orders and should be used when..."
- **Parameter elision**: Omit rarely-used parameters unless the user explicitly asks for them. Define them in the tool description instead of the schema.

## Code: Context Assembler

```python
import tiktoken
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class Component:
    name: str
    content: str | None
    budget: int          # max tokens for this component
    priority: int        # lower = evicted first
    required: bool = False

class ContextAssembler:
    def __init__(self, model: str = "gpt-4", window: int = 32000):
        self.encoder = tiktoken.encoding_for_model(model)
        self.window = window
        self.components: list[Component] = []

    def register(self, component: Component):
        self.components.append(component)

    def assemble(self, dynamic_loaders: dict[str, Callable] = None) -> str:
        """Build a context string respecting per-component budgets."""
        parts = []
        total = 0

        for comp in sorted(self.components, key=lambda c: c.priority):
            if comp.content is None and dynamic_loaders and comp.name in dynamic_loaders:
                comp.content = dynamic_loaders[comp.name]()

            if comp.content is None and comp.required:
                raise ValueError(f"Required component '{comp.name}' has no content")

            if comp.content is None:
                continue

            tokens = len(self.encoder.encode(comp.content))

            if tokens > comp.budget:
                # Truncate to budget
                truncated = self._truncate(comp.content, comp.budget)
                parts.append(truncated)
                total += comp.budget
            else:
                parts.append(comp.content)
                total += tokens

            if total > self.window:
                overflow = total - self.window
                # Evict low-priority components until under budget
                for evict_candidate in sorted(self.components, key=lambda c: c.priority):
                    if evict_candidate.name == comp.name:
                        continue
                    evict_tokens = len(self.encoder.encode(parts[-1]))
                    parts.pop()
                    total -= evict_tokens
                    if total <= self.window:
                        break

        return "\n\n".join(parts)

    def _truncate(self, text: str, max_tokens: int) -> str:
        tokens = self.encoder.encode(text)
        return self.encoder.decode(tokens[:max_tokens])
```

Usage:

```python
assembler = ContextAssembler(window=32000)
assembler.register(Component("system_prompt", "You are a coding assistant...", budget=2000, priority=0, required=True))
assembler.register(Component("tools", tool_definitions_json, budget=8000, priority=1))
assembler.register(Component("history", None, budget=10000, priority=2))  # loaded dynamically
assembler.register(Component("retrieved_docs", None, budget=8000, priority=3))

def load_history():
    return "\n".join(f"User: {m['user']}\nAssistant: {m['assistant']}" for m in recent_messages)

def load_retrieval():
    return "\n".join(doc.text for doc in retrieve(query))

context = assembler.assemble({"history": load_history, "retrieved_docs": load_retrieval})
```

### Overflow Policies

When the budget is exceeded, the assembler applies overflow policies in priority order:

1. **Drop lowest-priority dynamic content** — first retrieved docs, then history. Never drop required components.
2. **Truncate oldest within each component** — keep the most recent messages, drop the oldest.
3. **Compress** — replace verbose content with summaries. An extra LLM call but preserves more signal than truncation.

## Interview Angle

Interviewers frame budgeting questions around concrete constraints. The best answers start with measurement: "Let me check where the tokens are going."

**Common question phrasings:**

- "Your agent's context is 80% tool definitions — fix it."
- "Which gets cut first: history or retrieved chunks, and why?"
- "Your agent uses GPT-4 32K. The user uploads a 40K-token document. Walk through your options."
- "How do you measure context utilization in production?"
- "You have 3,000 tokens left in the context window. Do you add another example, another retrieved chunk, or more conversation history? Justify."
- "Your system prompt is 4,000 tokens. Cut it to 1,000 without losing behavior."
- "When would you preload a 10K-token knowledge base vs. retrieve from it on each turn?"
- "Your tool definitions cost 20K tokens and use is down to 10 tools. How do you decide which tools to make visible?"

## Common Mistakes

- **Ignoring marginal returns.** The fifth retrieved chunk is rarely worth as much as the first. Treating all tokens as equal leads to flat budget allocation and poor utilization.
- **No budget per component.** A single unbounded component (history, retrieval) can silently consume the entire window. Always set per-component limits.
- **Preloading everything.** Loading every tool, every memory, and every document at the start leaves no room for the actual conversation. Load dynamically.
- **Forgetting prefix caching.** System prompts and tool definitions repeat across calls in the same session. Their prefill cost amortizes. Don't count them as fresh cost every call.
- **Treating the budget as static.** What fits in the window at turn 1 may not at turn 50. Compaction and eviction are continuous operations, not setup steps.

## Walkthrough

???+ example "Step 1: Understand the Token Budget — Allocation Mindset"
    Every LLM call has a fixed token window (32K, 100K, or 200K). Components compete for space: instructions (10%), tool definitions (20%), retrieved docs (30%), conversation history (35%), examples (5%). Context budgeting is the practice of allocating this fixed resource rationally. The core equation: S = f(instructions, tools, retrieval, history, examples) subject to Σ tokens_i ≤ C. Adding 2000 more tokens of retrieval means 2000 fewer tokens of history. The goal is optimal allocation, not maximization of any single component. Measure context utilization — the fraction of the window consumed — as the first production metric. Agents at >90% utilization are one long document away from truncation failure.

??? example "Step 2: Marginal Value Per Token — Which Components Matter Most"
    Not all tokens are equally valuable. Instructions: high initial value, flat decay after 2K tokens. Tool definitions: high for active tools, negative for unused ones (each costs 200–500 tokens). Few-shot examples: high for first 3–5, near-zero beyond. Retrieved documents: high for top-2, sharply declining — position bias means only the first few results influence output. Conversation history: recency-weighted — last 5 turns carry most signal. Always set per-component budgets: a single unbounded component (history, retrieval) can silently consume the entire window. Token-account each component on every call using tiktoken and log the breakdown.

??? example "Step 3: Tool-Schema Slimming & Compression"
    Tool definitions are the largest budget consumer in agent architectures. A single tool costs 200–500 tokens; 50 tools consume 15K–25K tokens. Three slimming techniques: **Progressive disclosure** — only load tool definitions relevant to the current task phase (a refund tool isn't needed during authentication). **Descriptions as filters** — use short, keyword-dense descriptions. **Parameter elision** — omit rarely-used parameters from the schema, describe them in the description instead. When the budget is exceeded, apply overflow policies in order: drop lowest-priority dynamic content, truncate oldest within each component, then compress verbose content with summaries.

??? example "Step 4: Context Assembly & Overflow Policies"
    A ContextAssembler component manages budget allocation: register components with budgets and priorities, then assemble respecting per-component limits. Implement a priority-based eviction system: low-priority dynamic content (retrieved docs, history) is dropped first; required components (system prompt, active tool defs) are never dropped. If a component exceeds its budget, truncate from the oldest end. A more sophisticated approach uses LLMLingua-style token pruning — removing tokens a smaller model predicts as low-information, achieving 2–5x compression with <2% quality loss on retrieval tasks. The fixed overhead (instructions + active tools) should consume no more than 30–40% of the budget, leaving headroom for dynamic content.

??? example "Step 5: Cost-Latency Coupling & Hybrid Preloading"
    Tokens cost money and time. Every input token incurs monetary cost ($ per 1K tokens) and latency (prefill time). Doubling context roughly doubles prefill time — for a 32K context, prefill can take 2–5 seconds. Reducing context from 32K to 16K cuts both cost and latency by roughly half. **Just-in-time retrieval vs. preloading**: preload when context is small and needed every turn; retrieve on demand when context is large or unpredictable. The hybrid approach preloads core instructions and active tool defs (fixed overhead, 30–40% of budget) and retrieves documents and memories on demand (variable overhead). Prefix caching amortizes the prefill cost of repeated components across calls. Monitor context utilization as a continuous operation: what fits at turn 1 may not at turn 50.

## Connections

- **[Context Rot](context-rot.md)**: What happens when the budget is poorly managed — degradation across turns.
- **[Compaction and Memory](compaction-and-memory.md)**: The solution to budget overflows — compression and external storage.
- **[Agent Harness Engineering](agent-harness-engineering.md)**: Tool-schema slimming and progressive disclosure as budgeting strategies.
- **[Cost Optimization](../inference-optimization/cost-optimization.md)**: Token economics and the dollar cost of context bloat.
- **[Prefix Caching](../inference-optimization/prefix-caching.md)**: How shared prefixes reduce the prefill cost of repeated context components.
- **[Prompting Techniques](../prompt-engineering/prompting-techniques.md)**: Few-shot example selection under budget constraints.
- **[Context Windows](../llm-internals/context-windows.md)**: The hardware-level limit that budgeting operates within.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What typically consumes the most tokens in a tool-using agent\u2019s context window?",
    "options": [
      "User messages",
      "Tool definitions and schemas",
      "System prompt",
      "Retrieved documents"
    ],
    "correct": 1,
    "explanation": "Tool definitions are the largest budget consumer in most agent architectures. A single tool costs 200\u2013500 tokens, and 50 tools can consume 15K\u201325K tokens before any user message."
  },
  {
    "question": "How does context utilization affect latency?",
    "options": [
      "Larger contexts reduce latency because the model has more information",
      "Larger contexts increase prefill time because the model processes all input tokens before generating",
      "Context size has no effect on latency",
      "Smaller contexts increase latency"
    ],
    "correct": 1,
    "explanation": "The model must process every input token during prefill before it can generate output. Doubling context roughly doubles prefill time."
  },
  {
    "question": "What is the most effective strategy for reducing tool-definition token usage?",
    "options": [
      "Remove all tool descriptions",
      "Progressive disclosure \u2014 only load tool definitions relevant to the current task phase",
      "Merge all tools into one combined tool",
      "Use shorter function names"
    ],
    "correct": 1,
    "explanation": "Progressive disclosure keeps the budget lean by only exposing tools the agent currently needs. Shorter names save trivial tokens; removing descriptions breaks functionality."
  },
  {
    "question": "Which overflow policy best preserves task-relevant information when the budget is exceeded?",
    "options": [
      "Always truncate the oldest content first",
      "Drop dynamic content by priority, then truncate oldest within each component, then compress",
      "Compress everything before dropping anything",
      "Randomly drop sections of the context"
    ],
    "correct": 1,
    "explanation": "The recommended policy drops low-priority dynamic content first (retrieved docs before history), truncates oldest within each component, and only compresses when necessary to preserve the most signal."
  },
  {
    "question": "How many few-shot examples typically capture the task pattern before diminishing returns kick in?",
    "options": [
      "10\u201315 examples",
      "3\u20135 examples",
      "Exactly 1 example",
      "20+ examples"
    ],
    "correct": 1,
    "explanation": "The marginal value of few-shot examples drops sharply after 3\u20135. Quality and diversity of examples matter far more than quantity."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="context-budgeting" data-cards='[{"front": "What consumes the most tokens in a tool-using agent?", "back": "Tool definitions. Each tool costs 200-500 tokens; 50 tools can use 15K-25K tokens before any user message."}, {"front": "How does context size affect latency?", "back": "Larger contexts increase prefill time. The model processes all input tokens before generating output. Doubling context roughly doubles prefill time."}, {"front": "Best strategy for reducing tool-definition tokens?", "back": "Progressive disclosure: load only tools relevant to the current task phase. No refund tool during authentication."}, {"front": "Best overflow policy when budget is exceeded?", "back": "Drop low-priority dynamic content first, truncate oldest within components, then compress as last resort."}, {"front": "How many few-shot examples before diminishing returns?", "back": "3-5 examples. Quality and diversity matter far more than quantity."}, {"front": "What percentage should fixed overhead consume?", "back": "No more than 30-40% of the budget, leaving headroom for dynamic content."}]'></div>

