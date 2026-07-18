---
title: "Design a Code Generation System"
tags:
  - genai
  - code-generation
  - ide
  - lsp
  - completion
  - developer-tools
last_reviewed: 2026-07
---

# Design a Code Generation System

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Decoding Strategies](../../genai/llm-internals/decoding-strategies.md)
    - [Speculative Decoding](../../genai/inference-optimization/speculative-decoding.md)

???+ eli5 "🧸 Explain Like I'm 5"
    GitHub Copilot watches you type and suggests the next line of code before you finish asking. To do that in under 200ms, it needs to understand not just the current file but the whole project — your other open files, recent changes, and coding style. The system encodes all of that context into a prompt, sends it to an LLM, and streams the suggestion character by character so it feels instant. It also has to filter suggestions that might contain stolen code or leaked secrets.

## Problem Statement

> **Interviewer prompt:** Design a Copilot-style code completion system that integrates into developers' IDEs. The system must provide real-time inline suggestions (<200ms latency), use project-wide context (open files, git history, project structure), support fill-in-the-middle, and maintain high acceptance rates. It must also detect and avoid suggesting code with license violations, hardcoded secrets, or known vulnerabilities.

## Clarifying Questions to Ask

- **Latency**: What's the hard latency cutoff? Is 200ms for the first suggestion acceptable, or do users expect <100ms?
- **Languages**: Must we support all languages equally, or can we prioritize a subset (Python, TypeScript, Java)?
- **Context scope**: Is the context limited to the current file, or can we use the entire repository? How much context can the model handle?
- **Offline mode**: Must the system work offline (local model), or is a network connection always available?
- **Privacy**: Can code be sent to external APIs, or must everything run on-premise?

## High-Level Architecture

```mermaid
graph LR
    A[IDE Plugin<br/>VS Code / JetBrains] --> B[Context Gatherer<br/>LSP Client]
    B --> C[Context Assembler]
    C --> D[Request Proxy<br/>Debounce + Cache]
    D --> E[Model Router]
    E --> F["Fast Model<br/>Inline Completions<br/>&lt;200ms"]
    E --> G["Quality Model<br/>Multi-line / Chat<br/>&lt;2s"]
    F --> H[Post-Processor]
    G --> H
    H --> I[Safety Filter]
    I --> J[Suggestion to IDE]

    K[Project Indexer<br/>Background] --> L[Code Embeddings<br/>Vector DB]
    L --> C

    M[Feedback Pipeline] --> N[Acceptance Logs]
    N --> O[Model Fine-tuning]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **code language modeling system** with context augmentation and safety layers:

1. **Fill-in-the-middle (FIM)**: The core model predicts the code that should be inserted at the cursor position, given the prefix (code before cursor) and suffix (code after cursor).
2. **Context retrieval**: RAG over the project's codebase to find relevant functions, types, and patterns that inform the completion.
3. **Safety classification**: Detect and filter suggestions containing license-copied code, secrets, or vulnerable patterns.

### Model Architecture

The model is a **decoder-only transformer** trained with the FIM objective:

- **Input**: `<PRE> {prefix} <SUF> {suffix} <MID> {middle}` — the model generates the middle portion.
- **Prefix**: Current file content before the cursor (up to 2048 tokens).
- **Suffix**: Content after the cursor (up to 512 tokens). Less weight since it's less informative.
- **Context injections**: Retrieved snippets from RAG prepended as comments or docstrings.

### Evaluation Metrics

| Metric | Target |
|--------|--------|
| Inline completion acceptance rate | >30% |
| Multi-line suggestion acceptance rate | >15% |
| Latency (p50) | <150ms |
| Latency (p99) | <300ms |
| Exact match on HumanEval | >70% pass@1 |
| Secret detection recall | >99% |
| License violation detection | >95% |

## Step 2: Data

### Training Data

- **Source code**: 1TB+ of permissively licensed code (Apache-2.0, MIT, BSD) from GitHub. Filter out copyleft (GPL) and non-code files.
- **FIM training**: Randomly mask spans of 1–100 tokens in source files. Train the model to predict the masked span given prefix and suffix.
- **Quality filtering**: Remove auto-generated code, minified files, and files with fewer than 10 lines. Deduplicate near-identical files.

### Project Context Data

- **Current file**: Full content above and below the cursor.
- **Open files**: Other files open in the IDE tabs — often indicate what the user is actively referencing.
- **Recently edited files**: Files modified in the last 30 minutes. High signal for the user's current task.
- **Imported modules**: Follow import statements to gather type definitions, function signatures, and docstrings.
- **Git history**: Recent commits to the current file for understanding the direction of changes.

### Project Indexing (Background)

- **Code embeddings**: Embed all function signatures, class definitions, and docstrings using a code-specific embedding model (CodeBERT or StarEncoder).
- **Symbol index**: Parse the codebase with tree-sitter to build a symbol table (functions, classes, types, variables).
- **Update frequency**: Re-index on file save (debounced to 5s) and full re-index on git checkout.

## Step 3: Model

### Inline Completion Model

- **Model**: DeepSeek-Coder-6.7B or StarCoder2-7B, fine-tuned with FIM objective.
- **Quantization**: 4-bit GPTQ for GPU serving, INT8 for CPU fallback.
- **Context window**: 4096 tokens (prefix + suffix + context snippets).
- **Inference**: ~50ms for 128 output tokens on A10G GPU with speculative decoding.

### Quality Model (Multi-line / Chat)

- **Model**: DeepSeek-Coder-33B or CodeLlama-34B for complex multi-line completions and chat interactions.
- **Trigger**: User explicitly requests multi-line generation, refactoring, or explanation.
- **Context window**: 16K tokens. Can ingest entire files or multiple files.
- **Inference**: ~1–2s on A100 GPU.

### Context Retrieval

- **Embedding model**: CodeBERT-base (125M params) or StarEncoder for code-specific embeddings.
- **Retrieval**: Embed the current function signature + docstring. Search the project index for similar functions, type definitions, and usage patterns.
- **Injection**: Prepend top-3 retrieved snippets as comments in the prompt:

```python
# Related: utils/parser.py:parse_config
# def parse_config(path: str) -> Config:
#     """Load and validate config from YAML file."""

# Related: models/user.py:User
# class User(BaseModel):
#     name: str
#     email: str

# Current file context:
def process_user_request(request: Request):
    user = User(█)
```

### Safety Models

- **Secret detection**: Regex patterns (API keys, passwords, tokens) + entropy-based detection for high-randomness strings.
- **License similarity**: Encode suggestion with CodeBERT, search against a database of known copyleft snippets. Flag if cosine similarity > 0.9.
- **Vulnerability detection**: Fine-tuned classifier on CWE-labeled code patterns. Flag suggestions matching known vulnerability signatures.

## Step 4: Serving & Inference

### Request Flow

```text
User types in IDE (50K concurrent developers, ~5 completions/min/dev)
  → IDE plugin captures prefix + suffix + cursor context
  → Context gatherer collects open files, imports, retrieved snippets (~20ms)
  → Debounce (300ms idle before firing): reduces requests by ~60%
  → Cache lookup (exact prefix match): ~5ms
  → [If cache miss] Model inference:
      Fast model (6.7B, 4-bit): ~50ms for 128 tokens
  → Post-processing (filter duplicates, trim to cursor line): ~5ms
  → Safety filter (secrets, license, vulns): ~10ms
  → Stream first suggestion to IDE
  → Total: <200ms p50, <300ms p99
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Concurrent developers | 50,000 |
| Completions per developer per min | 5 |
| Requests per second | ~4,200 (avg), ~8,000 (peak) |
| Model instances (A10G) | 30 (fast), 8 (quality) |
| Tokens per request (avg) | 128 output, 2048 input |
| Cache hit rate | 20–30% |
| GPU utilization target | 70–80% |

### Infrastructure

- **Serving**: vLLM with continuous batching on A10G GPUs. Fast model (6.7B, 4-bit) fits on a single GPU with ~4GB VRAM.
- **Load balancing**: Route by developer hash to maintain prefix cache affinity (vLLM's RadixAttention).
- **Debounce**: Client-side 300ms debounce + server-side request coalescing for identical prefixes.
- **Caching**: Redis LRU cache for recent (prefix → completion) pairs. 10M entries, ~5GB.

!!! tip "Prefix Cache Affinity"
    vLLM's RadixAttention caches KV-computed prefixes across requests. By routing the same developer to the same GPU, repeated prefixes (common in typing) reuse cached KV states, cutting latency by 40–60%.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **HumanEval / MBPP**: Standard code generation benchmarks. Target: >70% pass@1 on HumanEval.
- **FIM benchmarks**: Evaluate on held-out FIM spans from GitHub code. Measure exact match and BLEU score.
- **Context relevance**: Ablation study — how much does project context improve acceptance rate? Measure with/without RAG.

### Online Metrics

- **Acceptance rate**: % of suggestions the developer accepts (presses Tab). Track per language, per model, per context type.
- **Partial acceptance**: % of suggestions where the user accepts part of the suggestion and manually edits the rest.
- **Time-to-accept**: How quickly after suggestion appears does the user accept? Fast accept = high confidence.
- **Dismissal patterns**: Track how quickly users dismiss suggestions. Rapid dismissal (<200ms) suggests low relevance.

### Feedback Loop

- Log (prefix, suffix, context, suggestion, accepted: bool) tuples.
- Fine-tune models monthly on high-acceptance examples.
- A/B test new models with 5% of traffic before full rollout.

## Step 6: Edge Cases & Scale

### Multi-Language Support

- **Primary languages**: Python, TypeScript, JavaScript, Java, Go, Rust (covers 80% of usage).
- **Language detection**: Use tree-sitter or file extension. Route to language-specific prompts if the model supports it.
- **Low-resource languages**: Fall back to a general-purpose model. Accept lower acceptance rates for niche languages.

### Cold Start

- New projects have no indexed context. The system relies on the current file's context only.
- Background indexer runs immediately on project open. First few completions may have lower quality.
- Mitigation: Pre-index popular open-source libraries (React, Django, Spring) so common imports are always available.

### Large Files

- Files >10K lines exceed the model's context window. Strategy:
  - Use only the 2048 tokens immediately before and after the cursor.
  - Add relevant function signatures from elsewhere in the file via the symbol index.
  - Prioritize recently edited regions of the file.

### Rate Limiting & Fairness

- Per-developer rate limit: 60 completions/minute. Prevents abuse and ensures fair GPU allocation.
- Burst allowance: Allow short bursts (10 completions in 10s) for active coding sessions.
- Priority tiers: Enterprise developers get higher limits than free-tier users.

### Network Latency

- IDE plugins must handle network interruptions gracefully. Show cached suggestions when offline.
- Regional deployment: Model servers in US-East, EU-West, AP-Southeast. Route to nearest region.

## Common Mistakes

1. **No debounce**: Firing a completion request on every keystroke wastes GPU and creates jittery UX. Always debounce with 200–300ms idle threshold.
2. **Ignoring suffix context**: Prefix-only models produce worse FIM completions. Always include suffix, even if it's shorter.
3. **No safety filter**: LLMs can reproduce verbatim code from training data, including copyleft-licensed code and hardcoded secrets. Always run safety checks.
4. **Synchronous context gathering**: Fetching project context (imports, symbols) synchronously adds latency. Gather context in parallel with the request debounce window.
5. **One model for everything**: A 6.7B model handles inline completions well but struggles with complex multi-line generation. Use a tiered model strategy.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | <200ms latency, IDE integration, 50K developers, multi-language |
| 3–7 min | Context Gathering | LSP, open files, imports, git history, project index |
| 7–11 min | Model Design | FIM architecture, prefix/suffix, RAG context injection |
| 11–15 min | Serving | vLLM continuous batching, prefix cache affinity, debounce |
| 15–19 min | Project Indexing | Background indexer, code embeddings, symbol table |
| 19–23 min | Safety | Secret detection, license similarity, vulnerability patterns |
| 23–27 min | Evaluation | Acceptance rate, HumanEval, feedback loop, A/B testing |
| 27–30 min | Edge Cases | Cold start, large files, offline mode, multi-language |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fill-in-the-middle (FIM) objective in code generation models?", "options": ["The model generates code only from the beginning of a file forward", "The model fills in missing imports at the top of a file", "The model predicts code to insert at the cursor given both the prefix before and suffix after the cursor", "The model generates the middle layer of a neural network architecture"], "correct": 2, "explanation": "FIM training masks spans of code in source files and trains the model to predict the masked portion given both the prefix (code before the cursor) and suffix (code after the cursor). The input format is <PRE> prefix <SUF> suffix <MID> middle, enabling the model to produce contextually appropriate completions at any cursor position."}, {"question": "Why does the code generation system use a 300ms debounce before sending completion requests to the model?", "options": ["To allow the network connection to stabilize after each keystroke", "To reduce unnecessary GPU requests by waiting for the user to pause typing, cutting requests by approximately 60%", "To give the LLM more time to warm up its attention layers", "To comply with rate limiting requirements from LLM API providers"], "correct": 1, "explanation": "Firing a completion request on every keystroke wastes GPU resources and creates jittery UX. A 300ms debounce waits for the user to pause typing before sending the request, reducing the total number of model inference calls by approximately 60% while still feeling responsive to the developer."}, {"question": "What is prefix cache affinity in vLLM, and why does the system route the same developer to the same GPU?", "options": ["It caches developer IDE preferences for faster plugin loading", "vLLM RadixAttention caches KV-computed prefixes across requests, so repeated prefixes from the same developer reuse cached states, cutting latency by 40-60%", "It stores completed suggestions in a database to avoid regenerating identical code", "It maintains a persistent TCP connection between the IDE and GPU server"], "correct": 1, "explanation": "vLLM RadixAttention caches the key-value states computed for prefix tokens across requests. When the same developer types incrementally, the prefix is largely the same as the previous request. By routing that developer to the same GPU, the cached KV states can be reused, reducing computation and cutting latency by 40–60%."}, {"question": "Why must a code generation system include a safety filter for license violations?", "options": ["LLMs always generate GPL-licensed code by default", "Open-source licenses require all code generators to implement filtering", "Safety filters improve the quality of code suggestions beyond just legal compliance", "LLMs can reproduce verbatim code from their training data, including copyleft-licensed snippets that would create legal liability"], "correct": 3, "explanation": "LLMs are trained on large corpora of source code and can reproduce verbatim snippets from their training data. This includes copyleft-licensed code (GPL) that would impose legal obligations on users. The system encodes suggestions with a code model, searches against a database of known copyleft snippets, and flags matches with cosine similarity above a threshold."}, {"question": "What tiered model strategy does the code generation system use for different completion types?", "options": ["A fast 6.7B model for inline completions under 200ms and a larger 33B quality model for complex multi-line and chat interactions", "A single large model handles all completion types for consistency", "A small model for simple files and a large model for complex files based on file size", "The same model with different temperature settings for single-line versus multi-line completions"], "correct": 0, "explanation": "The system uses a tiered approach: a fast model (6.7B, 4-bit quantized) serves inline completions within the 200ms latency budget, while a larger quality model (33B) handles complex multi-line generation and chat interactions where latency up to 2 seconds is acceptable. This balances cost, latency, and quality across different use cases."}]'></div>

<div class="flashcard-deck" data-deck-id="code-generation-system" data-cards='[{"front": "What is the fill-in-the-middle (FIM) objective in code generation models?", "back": "The model predicts code to insert at the cursor given both the prefix (code before cursor) and suffix (code after cursor). Input format is <PRE> prefix <SUF> suffix <MID>."}, {"front": "Why does the code generation system use a 300ms debounce?", "back": "Firing a completion request on every keystroke wastes GPU resources and creates jittery UX. A 300ms debounce waits for the user to pause typing, reducing requests by approximately 60%."}, {"front": "What is prefix cache affinity in vLLM and why is it used?", "back": "vLLM RadixAttention caches KV-computed prefixes across requests. By routing the same developer to the same GPU, repeated prefixes reuse cached KV states, cutting latency by 40-60%."}, {"front": "Why does the system use two models instead of one?", "back": "A fast 6.7B model handles inline completions with <200ms latency. A larger quality model handles complex multi-line generation and chat. A single model cannot optimize for both speed and quality."}, {"front": "What safety filters are applied to code suggestions before showing them?", "back": "Secret detection (regex + entropy for API keys, passwords), license similarity (CodeBERT against copyleft database), and vulnerability detection (fine-tuned classifier on CWE-labeled patterns)."}, {"front": "What project context does the system gather for each completion?", "back": "Current file content, other open IDE files, recently edited files, imported modules, and git history. This context is assembled in parallel with the request debounce window."}]'></div>

