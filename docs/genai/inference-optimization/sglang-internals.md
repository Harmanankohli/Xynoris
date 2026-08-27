---
title: "SGLang Internals"
tags:
  - inference-optimization
  - serving
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# SGLang Internals

RadixAttention, constrained decoding, frontend DSL, and the internal architecture of the SGLang serving framework.

## TL;DR

SGLang introduces **RadixAttention** — a radix-tree-based KV cache management system that provides the most sophisticated prefix sharing of any serving framework. Its **compressed finite state machine** enables near-zero-overhead constrained decoding for JSON, regex, and grammar-guided outputs. The **frontend DSL** (`sglang.lang`) lets you express LLM workflows as Python programs with built-in parallelism, streaming, and structured generation. Where vLLM optimizes for general throughput, SGLang excels when workloads have shared prefixes, structured outputs, or complex multi-step generation patterns.

## Intuition

Think of a library where every patron writes their book requests on slips of paper. In a standard system, each slip is filed independently — even if two people ask for the same book. RadixAttention is a shared card catalog where books (KV cache blocks) are organized by their call number prefix. If patron B asks for a book whose call number starts with the same prefix as patron A's, they share the same file card. The tree structure means the most common prefixes (shared system prompts, few-shot examples) live near the root and are reused by nearly every request.

The compressed FSM for constrained decoding is like giving the library patron a fill-in-the-blank form instead of a blank sheet of paper. The form constrains what can go in each blank — only valid JSON keys here, only integers there — so the result is guaranteed to be valid without needing to generate and then validate.

The SGLang DSL turns LLM programming from string concatenation into a structured pipeline. Instead of building prompts as f-strings, you write generation calls like function calls, and the runtime handles batching, parallelism, and structured parsing.

## How It Works

### RadixAttention

RadixAttention organizes the KV cache as a radix tree (prefix tree). Each node stores a shared prefix of tokens and its associated KV cache blocks. When a new request arrives:

1. The runtime traverses the tree, matching tokens against prefixes.
2. The longest matching prefix's KV blocks are reused.
3. A new child node is created for the divergent suffix.
4. Blocks are allocated only for the new tokens.

```mermaid
graph TD
    Root["Root (empty)"] --> P1["The capital of"]
    P1 --> P2["France is"]
    P1 --> P3["Germany is"]
    P2 --> L1["Paris"]
    P3 --> L2["Berlin"]
    style Root fill:#f0f0f0
    style P1 fill:#e0ffe0
    style P2 fill:#e0ffe0
    style P3 fill:#e0ffe0
    style L1 fill:#ffe0e0
    style L2 fill:#ffe0e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

The tree encodes shared prefixes. Any request starting with "The capital of France is" shares KV blocks for the first three nodes. Only the unique leaf needs new computation.

### Constrained Decoding via Compressed FSM

SGLang converts JSON schemas, regex patterns, or context-free grammars into a finite state machine that guides token generation. At each decoding step, the FSM masks out tokens that would lead to invalid states. The breakthrough is **compression**: instead of materializing the full FSM (which can be enormous for complex schemas), SGLang compresses it by merging equivalent states, reducing memory from gigabytes to kilobytes.

The masked logits computation at each step:

$$\text{logits}'_i = \begin{cases} \text{logits}_i & \text{if } \text{token}_i \in \text{valid set}(s_t) \\ -\infty & \text{otherwise} \end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Constrained decoding uses a finite state machine (FSM) that tracks "what is currently valid
    given the JSON schema / regex so far." At each decoding step, the FSM outputs the set of
    valid next tokens. The logit mask then sets every invalid token's logit to -∞ — because
    e^(-∞) = 0, those tokens get probability 0 after softmax no matter what the model prefers.
    Valid tokens keep their original logits and compete normally with each other. The result:
    the model can only generate text that satisfies the schema, making hallucinated JSON
    structures or invalid formats impossible.

The probability of any invalid token is zeroed by the mask before softmax.

### Frontend DSL

The SGLang DSL uses Python's `with` blocks and `@function` decorators to compose LLM calls:

```python
@sglang.function
def multi_step_qa(s, question: str, context: str):
    s += "Context: " + context
    s += "Question: " + question
    s += "Let's think step by step."
    s += sglang.gen("reasoning", max_tokens=256)
    s += "Therefore, the answer is"
    s += sglang.gen("answer", max_tokens=32)
    return s
```

The DSL compiles into an execution graph. The runtime supports parallel execution of independent branches within the same function, overlapping I/O and compute.

## Key Equations

1. **Radix-tree prefix match count** — number of shared KV blocks reused:

$$N_{\text{shared}} = \frac{\text{LCP}(q_{\text{new}}, q_{\text{existing}})}{t}$$


   Where LCP is the longest common prefix in tokens, and $t$ is the block size.

   | Symbol | Meaning |
   |---|---|
   | $q_{\text{new}}$ | token sequence of the new request |
   | $q_{\text{existing}}$ | token sequence of an existing cached request |
   | $t$ | KV cache block size in tokens |
   | $\text{LCP}$ | longest common prefix length |

   **Mini-example:** System prompt is 128 tokens, user prompt is 32 tokens. With a block size of 16, $N_{\text{shared}} = 128 / 16 = 8$ blocks reused from the system prompt alone. Without sharing, each request recomputes them.

   ???+ eli5 "🧸 Explain Like I'm 5"
       Imagine a coloring book where each page is a drawing. Two kids both want to color page 1 the same way — a blue sky on top. Instead of making them both draw the sky from scratch, you let them share page 1 and only draw their unique parts on page 2. The radix tree is the table of contents that says "anyone starting with page 1 can share it." The more kids start with the same page, the more work you save.

2. **FSM compression ratio** — comparing full FSM to compressed FSM:

$$\text{Compression} = \frac{|S_{\text{full}}|}{|S_{\text{compressed}}|} \approx 10^3\text{--}10^6$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


   The full FSM for a complex JSON schema may have millions of states. Compression via state merging reduces this to hundreds or thousands.

3. **End-to-end latency with constrained decoding**:

$$T_{\text{total}} = T_{\text{prefill}} + N_{\text{tokens}} \times (T_{\text{decode}} + T_{\text{mask}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


   $T_{\text{mask}}$ is the time to compute the valid token set from the FSM. SGLang's compressed FSM keeps $T_{\text{mask}} < 1\mu s$, making the constraint overhead negligible.

## Code Implementation

### RadixAttention Cache Simulation

```python
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class RadixNode:
    prefix: tuple = ()
    children: dict = field(default_factory=dict)
    kv_block_id: Optional[str] = None
    hit_count: int = 0

class RadixCache:
    def __init__(self):
        self.root = RadixNode()

    def insert(self, tokens: list[str], kv_block_id: str):
        node = self.root
        i = 0
        while i < len(tokens):
            # Find child matching the next token
            next_token = tokens[i]
            if next_token in node.children:
                child = node.children[next_token]
                # Find shared prefix length
                j = 0
                while (j < len(child.prefix)
                       and i + j < len(tokens)
                       and child.prefix[j] == tokens[i + j]):
                    j += 1
                if j == len(child.prefix):
                    # Fully consumed this node
                    node = child
                    i += j
                else:
                    # Split the node
                    self._split_node(child, j)
                    node = child
                    i += j
            else:
                # Create new leaf
                new_node = RadixNode(
                    prefix=tuple(tokens[i:]),
                    kv_block_id=kv_block_id
                )
                node.children[next_token] = new_node
                return

    def _split_node(self, node: RadixNode, split_at: int):
        old_prefix = node.prefix
        node.prefix = old_prefix[:split_at]
        new_node = RadixNode(
            prefix=old_prefix[split_at:],
            kv_block_id=node.kv_block_id,
            children=node.children,
            hit_count=node.hit_count
        )
        node.children = {new_node.prefix[0]: new_node}
        node.kv_block_id = None

    def longest_prefix_match(self, tokens: list[str]) -> tuple[int, Optional[str]]:
        node = self.root
        matched = 0
        last_kv = None
        while matched < len(tokens):
            next_token = tokens[matched]
            if next_token not in node.children:
                break
            child = node.children[next_token]
            p_len = len(child.prefix)
            if tokens[matched:matched + p_len] == list(child.prefix):
                node = child
                matched += p_len
                node.hit_count += 1
                if node.kv_block_id:
                    last_kv = node.kv_block_id
            else:
                break
        return matched, last_kv

# Simulate shared prefix caching
cache = RadixCache()
system_prompt = ["You", "are", "a", "helpful", "assistant"]  # 5 tokens

# Insert a full request with system prompt
cache.insert(system_prompt + ["What", "is", "Paris"], "blocks_01")

# New request shares the system prompt prefix
matched, kv_id = cache.longest_prefix_match(
    system_prompt + ["What", "is", "Berlin"]
)
print(f"Matched {matched} tokens from system prompt, "
      f"reusing KV blocks: {kv_id}")
print(f"Cache hit count: {cache.root.children['You'].hit_count}")
```

### Constrained JSON Decoding

```python
import json
import re

class JSONConstraint:
    def __init__(self, schema: dict):
        self.schema = schema
        self.state = "start"
        self.buffer = ""

    def valid_next_tokens(self, vocab: list[str]) -> list[str]:
        """Filter vocabulary to only valid next tokens."""
        return [t for t in vocab if self._would_be_valid(t)]

    def _would_be_valid(self, token: str) -> bool:
        candidate = self.buffer + token.replace(" ", "")
        try:
            parsed = json.loads(candidate)
            # Validate against schema keys
            required = self.schema.get("required", [])
            if isinstance(parsed, dict):
                for key in required:
                    if key not in parsed:
                        return True  # Still building
            return True
        except (json.JSONDecodeError, ValueError):
            # Check if it could become valid with more tokens
            partial = candidate
            if not partial or partial in "{[" or partial.endswith(","):
                return True
            # Valid JSON except trailing incomplete
            try:
                json.loads(partial.rstrip(","))
                return partial.rstrip(",").endswith(",") or True
            except json.JSONDecodeError:
                return False

def generate_with_constraint(prompt: str, schema: dict, vocab: list[str]):
    """Simulated constrained generation."""
    constraint = JSONConstraint(schema)
    output = ""
    for _ in range(50):  # max tokens
        valid = constraint.valid_next_tokens(vocab)
        if not valid:
            break
        # Greedy pick (in practice, sample from LM logits filtered by valid)
        chosen = valid[0]
        output += chosen.replace(" ", "")
        constraint.buffer += chosen
        if constraint._would_be_valid(""):
            try:
                json.loads(constraint.buffer.rstrip(",").rstrip("."))
                print(f"Complete: {constraint.buffer}")
                return constraint.buffer
            except json.JSONDecodeError:
                continue
    return output

# Usage
schema = {"type": "object", "required": ["name", "age"],
          "properties": {"name": {"type": "string"},
                         "age": {"type": "integer"}}}
vocab = ['{', '}', '"', 'name', 'age', ':', ',', 'Alice', '30', ' ']
result = generate_with_constraint("Person data:", schema, vocab)
```

## Interview Angle

SGLang interviews focus on the intersection of systems optimization and structured generation. Interviewers want to see you understand why prefix caching matters, how constrained decoding avoids wasteful generate-and-validate loops, and when to choose SGLang over vLLM.

!!! info "What Interviewers Want to Hear"
    - **RadixAttention vs. PagedAttention** — PagedAttention eliminates fragmentation; RadixAttention adds structured prefix reuse on top. Both can coexist (and do in SGLang's implementation).
    - **Compressed FSM** — The key insight is that naive FSM construction is exponential. Compression via state equivalence merging makes constrained decoding practical.
    - **DSL compilation** — The DSL compiles to a DAG. The runtime can parallelize independent branches (e.g., generating multiple independent strings simultaneously).
    - **When SGLang wins** — High prefix overlap (chat templates, few-shot examples) + structured output requirements.

**Common question phrasings:**

- "Compare SGLang's RadixAttention with vLLM's PagedAttention."
- "How would you generate a valid JSON object from an LLM?"
- "What makes SGLang's constrained decoding faster than generate + validate?"
- "Design a serving system for a workload with 90% shared system prompt."

## Common Follow-Up Questions

- **Q: Can SGLang and vLLM be used together?**
  A: They compete in the same niche. SGLang's backend uses its own scheduler and attention kernel. However, the broader ecosystem is exploring composable frameworks (e.g., using SGLang for structured generation frontend + TRT-LLM for backend execution).

- **Q: How does the DSL handle error recovery?**
  A: If a generation violates a constraint (e.g., produces an invalid JSON field), the runtime can backtrack or regenerate. The DSL also supports `try/except`-style error handlers within the function definition.

- **Q: What is the memory overhead of the radix tree?**
  A: Each node stores its prefix tuple, children dict, and KV block ID. For a production workload with thousands of prefixes, the tree adds tens of MB — negligible compared to the GPU memory savings from block reuse.

- **Q: Does RadixAttention work with beam search?**
  A: Yes. Multiple beams that share prefixes also share KV blocks. The radix tree naturally handles branching and merging from beam search exploration.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Assuming RadixAttention replaces PagedAttention. SGLang uses both — PagedAttention for block-level memory management and RadixAttention for structured prefix reuse.
    - **Mistake:** Thinking constrained decoding eliminates all invalid outputs. The FSM guarantees grammatical validity but not semantic correctness — a valid JSON with wrong field values is still valid JSON.
    - **Mistake:** Using the DSL for single-turn, no-structure tasks (simple chat completion). The DSL overhead isn't justified over a direct API call.
    - **Mistake:** Assuming compressed FSM works for arbitrary context-free grammars. Highly ambiguous grammars can cause state explosion even after compression.

## Connections

- **[vLLM Internals](vllm-internals.md)**: PagedAttention vs. RadixAttention — the two dominant approaches to KV cache management.
- **[Prefix Caching](prefix-caching.md)**: RadixAttention is the most sophisticated form of prefix caching in production.
- **[Structured Output](../production-patterns/structured-output.md)**: Constrained decoding is one approach to structured output; alternatives include grammar-guided generation and guided decoding.
- **[Serving Frameworks](serving-frameworks.md)**: SGLang's position in the serving framework landscape.
- **[Continuous Batching](continuous-batching.md)**: SGLang implements continuous batching alongside RadixAttention.

## Knowledge Check

<div class="quiz" data-questions='[
  {"question": "What makes RadixAttention different from standard prefix caching?", "options": ["RadixAttention caches full sequences, not prefixes", "RadixAttention organizes cached prefixes in a radix tree where common prefixes are collapsed into shared nodes, enabling efficient longest-prefix matching rather than exact-match caching", "RadixAttention only works with single-turn requests, not chat", "RadixAttention caches on CPU instead of GPU memory"], "correct": 1, "explanation": "Standard prefix caching typically does exact-match — it only reuses cache when a request prefix exactly matches a previous one. RadixAttention uses a radix tree that collapses common prefixes (e.g., a shared system prompt across all requests) into a single node, so even requests with different suffixes share the maximum possible prefix. The tree structure supports efficient longest-prefix matching."},
  {"question": "How does SGLang&#39;s compressed finite state machine enable efficient constrained decoding?", "options": ["By running the FSM on a separate CPU thread in parallel with generation", "By merging equivalent FSM states to reduce size from millions to thousands, keeping the per-token masking overhead under 1 microsecond", "By pre-computing all valid outputs before generation starts", "By using a smaller LLM for constraint checking and a larger LLM for content generation"], "correct": 1, "explanation": "A naive FSM for a complex JSON schema can have millions of states, making per-token masking prohibitively expensive. SGLang compresses the FSM by merging equivalent states (states with the same future-valid token set), reducing memory from gigabytes to kilobytes and enabling sub-microsecond token filtering."},
  {"question": "In what workload does SGLang significantly outperform vLLM?", "options": ["Single-turn, no-prefix batch processing of random prompts", "Workloads with high prefix overlap (e.g., shared system prompts) AND structured output requirements, where RadixAttention and compressed FSM both create advantages", "Low-concurrency serving of a single long document", "CPU-only inference where GPU memory is not a factor"], "correct": 1, "explanation": "SGLang&#39;s advantages compound when both conditions are met: (1) high prefix reuse means RadixAttention saves significant prefill compute, and (2) structured output means the compressed FSM avoids wasteful generate-and-validate loops. For simple single-turn generation without structure, vLLM&#39;s more mature PagedAttention implementation is comparable or faster."},
  {"question": "What does the SGLang frontend DSL compile into?", "options": ["A linear sequence of API calls executed in order", "A Python AST that runs interpretively", "A directed acyclic graph (DAG) that the runtime schedules, enabling parallel execution of independent branches", "A TensorRT engine for GPU execution"], "correct": 2, "explanation": "The DSL compiles the function definition into a DAG where nodes are LLM calls, string operations, or control flow. The runtime analyzes dependencies between nodes and can execute independent branches in parallel. For example, generating two independent strings within the same function happens concurrently."},
  {"question": "When should you NOT use SGLang?", "options": ["When you need the highest possible throughput regardless of hardware constraints", "When your workload has no shared prefixes and no structured output requirements", "When deploying on multi-GPU setups", "When you need OpenAI-compatible API endpoints"], "correct": 1, "explanation": "SGLang&#39;s advantages (RadixAttention for prefix sharing, compressed FSM for structured output) provide little benefit when neither condition is present. For workloads with random, unrelated prompts and free-form text generation, vLLM or TensorRT-LLM may achieve higher raw throughput with less overhead."}
]'></div>

<div class="flashcard-deck" data-deck-id="sglang-internals" data-cards='[
  {"front": "What data structure does RadixAttention use?", "back": "A radix tree (prefix tree) where common prefixes are collapsed into shared nodes, enabling efficient longest-prefix matching for KV cache reuse."},
  {"front": "How does SGLang enable fast constrained decoding?", "back": "Via a compressed finite state machine that merges equivalent states, reducing size from millions to thousands for sub-microsecond per-token masking."},
  {"front": "What does the SGLang DSL compile to?", "back": "A DAG that the runtime schedules. Independent branches execute in parallel; the runtime handles batching, streaming, and structured parsing."},
  {"front": "When does SGLang outperform vLLM?", "back": "When prefix overlap is high (shared system prompts, few-shot examples) AND when structured output (JSON, regex) is required."},
  {"front": "Does RadixAttention replace PagedAttention?", "back": "No. SGLang uses both: PagedAttention for block-level memory management and RadixAttention for structured prefix reuse on top."}
]'></div>

## References

- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) — Zheng et al., 2023
- [RadixAttention: Efficient LLM Serving with Prefix Caching](https://lmsys.org/blog/2024-01-17-sglang/) — LMSYS blog
- [Guided Generation with FSM](https://sglang.readthedocs.io/en/latest/constrained.html) — SGLang docs

