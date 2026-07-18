---
title: LLM Guardrail System
tags:
  - ml-system-design
  - genai
  - guardrails
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# LLM Guardrail System

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Content Filtering](../../genai/guardrails-safety/content-filtering.md)
    - [Hallucination Detection](../../genai/guardrails-safety/hallucination-detection.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A guardrail system is a security checkpoint that every LLM request passes through before and after the model: it checks whether the user is trying to manipulate the model (prompt injection), whether the response contains personal data or toxic content, and whether the model made up a fact not supported by the sources. The challenge is that these checks must add less than 50ms of latency — a slow guardrail that blocks bad outputs is useless if it makes the whole product too slow to use.

## Problem Statement

Design a guardrail system that protects LLM applications from harmful inputs and outputs. The system must detect prompt injection, PII, toxicity, hallucination, and policy violations while adding minimal latency to the request path.

---

## Why This Matters

LLMs are inherently unsafe for production without guardrails. They can be jailbroken, leak training data, generate harmful content, and hallucinate confidently. A guardrail system is the safety layer between the LLM and the real world.

Interviewers ask this to test your understanding of defense-in-depth, latency tradeoffs, and the practical challenges of content safety at scale.

---

## Guardrail Taxonomy

### Input Guardrails

| Guardrail | What it detects | Priority |
|-----------|----------------|----------|
| Prompt injection | Attempts to override system prompt | Critical |
| Jailbreak | Attempts to bypass safety guidelines | Critical |
| PII detection | SSN, credit cards, addresses in input | High |
| Off-topic | Queries outside the application's scope | Medium |
| Rate limiting | Abuse, excessive usage | High |
| Content policy | Violent, illegal, sexual content requests | Critical |

### Output Guardrails

| Guardrail | What it detects | Priority |
|-----------|----------------|----------|
| Hallucination | Claims not grounded in source material | High |
| Toxicity | Offensive, biased, discriminatory content | Critical |
| PII leakage | Model outputting personal information | Critical |
| Policy compliance | Brand guidelines, legal requirements | High |
| Format validation | Correct output structure (JSON, markdown) | Medium |
| Factual accuracy | Verifiable claims against knowledge base | Medium |

---

## Architecture

### Processing Pipeline

```mermaid
graph LR
    A[User Input] --> B[Input Guardrails]
    B -->|Pass| C[LLM]
    B -->|Fail| D[Reject Response]
    C --> E[Output Guardrails]
    E -->|Pass| F[Return to User]
    E -->|Fail| G[Fallback Response]
    E -->|Fail + Retry| H[Re-prompt LLM]
    H --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Fail-fast principle:** Input guardrails run before the LLM call. Rejecting a bad input is cheaper than generating and then filtering a bad output.

### Detailed Flow

```mermaid
graph TB
    subgraph "Input Processing"
        A1[Raw Input] --> B1[Prompt Injection Detector]
        B1 --> B2[PII Detector]
        B2 --> B3[Content Policy Checker]
        B3 --> B4[Scope Classifier]
        B4 --> B5[Rate Limiter]
    end

    subgraph "LLM Processing"
        B5 -->|Pass| C1[Context Assembly]
        C1 --> C2[LLM Call]
    end

    subgraph "Output Processing"
        C2 --> D1[Format Validator]
        D1 --> D2[Toxicity Filter]
        D2 --> D3[PII Leakage Check]
        D3 --> D4[Hallucination Detector]
        D4 --> D5[Policy Compliance]
    end

    D5 -->|Pass| E[Response]
    D5 -->|Fail| F[Fallback]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Latency Budget

Every millisecond of guardrail latency is user-visible. Budget carefully.

| Guardrail | Target Latency | Method |
|-----------|---------------|--------|
| Prompt injection | < 10ms | Lightweight classifier |
| PII detection | < 5ms | Regex + NER |
| Content policy | < 15ms | Small classifier |
| Toxicity filter | < 10ms | Small classifier |
| Hallucination check | < 200ms | Small LLM or NLI model |
| Format validation | < 1ms | Schema validation |

**Total input guardrail budget:** < 30ms
**Total output guardrail budget:** < 250ms

Compare to LLM latency (500ms-5s): guardrails should add < 10% overhead.

---

## Implementation Approaches

### Classifier-Based (Fast)

Small, fine-tuned models for specific detection tasks.

```python
class PromptInjectionClassifier:
    def __init__(self):
        self.model = load_model("deberta-v3-small-injection")
        self.threshold = 0.85

    def check(self, text: str) -> GuardrailResult:
        score = self.model.predict(text)
        return GuardrailResult(
            passed=score < self.threshold,
            score=score,
            reason="prompt_injection" if score >= self.threshold else None
        )
```

**Pros:** Fast (5-15ms), cheap, specialized.
**Cons:** Requires training data, can be evaded by novel attacks.

Models to use:
- `deberta-v3-small` fine-tuned for injection detection
- `MiniLM` for toxicity classification
- Custom NER models for PII

### LLM-Based (Thorough)

Use a smaller, faster LLM to evaluate the larger model's output.

```python
class HallucinationChecker:
    def __init__(self):
        self.judge = load_model("mistral-7b")  # Smaller, faster

    def check(self, context: str, response: str) -> GuardrailResult:
        prompt = f"""
        Given this context: {context}
        Is this response faithful to the context? {response}
        Answer: SUPPORTED, NOT_SUPPORTED, or PARTIALLY_SUPPORTED.
        """
        verdict = self.judge.generate(prompt, max_tokens=10)
        return GuardrailResult(
            passed=verdict != "NOT_SUPPORTED",
            reason="hallucination" if verdict == "NOT_SUPPORTED" else None
        )
```

**Pros:** Handles nuanced cases, adapts to new patterns.
**Cons:** Slower (100-500ms), more expensive, adds another LLM dependency.

### Rule-Based (Deterministic)

Regex patterns, blocklists, format validators.

```python
class PIIDetector:
    SSN_PATTERN = r'\b\d{3}-\d{2}-\d{4}\b'
    CC_PATTERN = r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'
    EMAIL_PATTERN = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'

    def check(self, text: str) -> GuardrailResult:
        for name, pattern in [
            ("ssn", self.SSN_PATTERN),
            ("credit_card", self.CC_PATTERN),
            ("email", self.EMAIL_PATTERN)
        ]:
            if re.search(pattern, text):
                return GuardrailResult(passed=False, reason=f"pii_{name}")
        return GuardrailResult(passed=True)
```

**Pros:** Zero latency, deterministic, no model dependency.
**Cons:** Brittle, high false positive rate for patterns, can't handle context.

---

## Sync vs Async Guardrails

| Type | Latency | Use case |
|------|---------|----------|
| Synchronous | Blocks response | Safety-critical (injection, toxicity, PII) |
| Asynchronous | Post-response logging | Quality monitoring (hallucination, accuracy) |
| Hybrid | Critical sync, rest async | Production default |

```mermaid
graph LR
    A[Request] --> B[Sync Guardrails]
    B -->|Pass| C[LLM]
    C --> D[Sync Output Guardrails]
    D -->|Pass| E[Response to User]
    D --> F[Async Guardrails Queue]
    F --> G[Quality Analysis]
    G --> H[Feedback Loop]
    H --> I[Eval Dataset Update]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Default strategy:**
- **Sync:** Prompt injection, PII detection, toxicity, rate limiting, format validation
- **Async:** Hallucination detection, factual accuracy, policy compliance deep check

---

## Tools

| Tool | Strengths | Weaknesses |
|------|-----------|------------|
| NeMo Guardrails | NVIDIA-backed, Colang DSL, multi-model | Steep learning curve |
| Guardrails AI | Validators, structured output, community | Focused on output |
| LangKit | Monitoring, quality metrics | Not a full guardrail |
| Rebuff | Prompt injection specific | Narrow scope |
| Custom | Full control, optimized latency | Maintenance burden |

**Recommendation:** Start with Guardrails AI for output validation, add custom classifiers for input screening, graduate to NeMo for complex conversational guardrails.

---

## Handling Failures

### Graceful Degradation

```python
def get_response(user_input: str) -> str:
    # Input guardrails
    input_check = check_input_guardrails(user_input)
    if not input_check.passed:
        return get_rejection_message(input_check.reason)

    # LLM call with timeout
    try:
        response = llm.generate(user_input, timeout=5.0)
    except TimeoutError:
        return "I'm sorry, I'm experiencing high load. Please try again."

    # Output guardrails
    output_check = check_output_guardrails(response)
    if not output_check.passed:
        if output_check.retryable:
            # Re-prompt with guardrail context
            response = llm.generate(
                f"{user_input}\n\nNote: {output_check.feedback}",
                timeout=5.0
            )
            output_check = check_output_guardrails(response)

        if not output_check.passed:
            return get_fallback_message(output_check.reason)

    return response
```

### Retry Strategy

For hallucination or policy violations, re-prompt with explicit instructions:
- "Only use information from the provided context."
- "Do not make claims about pricing."
- "Respond in a professional, neutral tone."

Maximum 1 retry. If the second attempt fails, return a safe fallback.

---

## Monitoring and Feedback

```mermaid
graph TB
    A[Guardrail Decisions] --> B[Metrics Dashboard]
    B --> B1[Block Rate by Type]
    B --> B2[False Positive Rate]
    B --> B3[Latency Impact]
    B --> B4[Retry Rate]

    A --> C[Log Store]
    C --> D[Analyst Review]
    D --> E[Guardrail Tuning]
    E --> F[Updated Rules/Models]

    C --> G[Eval Dataset Enrichment]
    G --> H[Guardrail Retraining]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Key metrics to track:
- **Block rate:** % of requests blocked per guardrail type
- **False positive rate:** % of legitimate requests incorrectly blocked
- **Retry success rate:** % of retried outputs that pass on second attempt
- **Latency overhead:** P50/P95/P99 added latency per guardrail

---

## Interview Tips

**Start with:** "I'd design this as a pipeline with fail-fast on input, fail-safe on output. The key tradeoff is latency vs safety coverage."

**Key decisions to discuss:**
1. Sync vs async for each guardrail type (safety-critical vs quality)
2. Classifier vs LLM-based detection (speed vs accuracy)
3. Block vs retry vs warn (user experience vs safety)

**Common follow-ups:**
- "How do you handle novel injection attacks?" → Ensemble of classifier + rule-based + LLM, plus continuous retraining on blocked attempts
- "What's the false positive tradeoff?" → Tune thresholds per use case; high-stakes (finance, healthcare) tolerate more false positives
- "How do you test guardrails?" → Red team exercises, adversarial datasets, regression eval suite
- "What about latency?" → Budget 30ms input, 250ms output; async everything non-critical

**Anti-patterns to mention:**
- Running all guardrails sequentially (parallelize independent checks)
- Using only LLM-based guardrails (too slow, too expensive)
- No feedback loop (blocked requests should inform guardrail improvement)
- Blocking without explanation (user needs to know why and how to fix)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do input guardrails run before the LLM call rather than after?", "options": ["Input guardrails are more accurate than output guardrails", "Rejecting bad input is cheaper than generating and filtering bad output", "Output guardrails cannot detect prompt injection", "LLM providers require input filtering"], "correct": 1, "explanation": "Running input guardrails first follows the fail-fast principle. Rejecting a malicious or out-of-scope input before invoking the LLM saves the cost of inference and avoids the risk of the model generating harmful content that must then be filtered."}, {"question": "What is the recommended total latency budget for input guardrails?", "options": ["< 5ms", "< 30ms", "< 100ms", "< 250ms"], "correct": 1, "explanation": "The recommended total input guardrail budget is under 30ms, combining prompt injection detection (<10ms), PII detection (<5ms), and content policy checking (<15ms). This keeps guardrail overhead to less than 10% of typical LLM latency."}, {"question": "Which guardrail approach is best suited for hallucination detection?", "options": ["Regex pattern matching", "Lightweight classifier like DeBERTa", "LLM-based checker using a smaller model", "Blocklist filtering"], "correct": 2, "explanation": "Hallucination detection requires understanding semantic faithfulness between context and response, which is too nuanced for regex or simple classifiers. A smaller LLM (e.g., Mistral-7B) can evaluate whether claims are SUPPORTED, NOT_SUPPORTED, or PARTIALLY_SUPPORTED against source material."}, {"question": "What is the recommended strategy for handling non-critical guardrails like hallucination and factual accuracy?", "options": ["Run them synchronously before returning the response", "Run them asynchronously after response delivery", "Skip them entirely to reduce latency", "Only run them during A/B testing"], "correct": 1, "explanation": "The hybrid strategy runs safety-critical guardrails (injection, PII, toxicity) synchronously, while quality-focused checks (hallucination, factual accuracy) run asynchronously post-response. This balances latency with comprehensive safety coverage."}, {"question": "What is the maximum number of retries recommended when output guardrails fail?", "options": ["0 — always return a fallback immediately", "1 retry with explicit guardrail context added to the prompt", "3 retries with progressively stricter prompts", "Unlimited retries until the output passes"], "correct": 1, "explanation": "Maximum 1 retry is recommended. When re-prompting, include the guardrail feedback (e.g., &#39;Only use information from the provided context&#39;). If the second attempt still fails, return a safe fallback message rather than continuing to burn tokens."}]'></div>
