---
title: Cost Optimization
tags: [cost, token-economics, prompt-caching, distillation, model-routing, break-even]
last_reviewed: 2026-07
---

# Cost Optimization

Reducing the cost per token while maintaining quality — the engineering and strategy layer on top of raw inference optimization.

## TL;DR

LLM cost is driven by **token volume × price per token**. Optimization levers: **prompt caching** (reuse KV cache for shared prefixes, 50-90% cost reduction on repetitive prompts), **prompt compression** (shorten inputs without losing meaning), **model routing** (send easy queries to cheap models, hard ones to expensive), **distillation** (train a small model to mimic a large one), and **fine-tuning vs prompting** (fine-tune to reduce prompt length). The **break-even** between self-hosting and APIs depends on utilization: at low volume, APIs are cheaper; at high volume (>10K-100K requests/day), self-hosting typically wins by 3-10x.

## Intuition

Think of LLM cost like a phone bill. You pay per minute (per token). To reduce the bill:
- **Prompt caching** = speed dial — don't re-dial the same prefix every time
- **Prompt compression** = talk less, say the same thing — remove filler words
- **Model routing** = use a landline for local calls, cell phone for international — match the tool to the task
- **Distillation** = train your kid to handle the easy calls — small model learns from the big one
- **Fine-tuning** = teach the operator your lingo so you don't have to explain everything each call

The big insight: most production traffic follows a power law. 80% of queries are simple (routing saves money). 80% of prompts share prefixes (caching saves money). 80% of use cases don't need the biggest model (distillation saves money).

## How It Works

### Token Economics

**API pricing (approximate, mid-2025):**

| Model | Input $/1M tokens | Output $/1M tokens | Relative |
|-------|-------------------|--------------------|----|
| GPT-4o | $2.50 | $10.00 | 1x |
| GPT-4o-mini | $0.15 | $0.60 | ~16x cheaper |
| Claude 3.5 Sonnet | $3.00 | $15.00 | ~1x |
| Claude 3.5 Haiku | $0.80 | $4.00 | ~3x cheaper |
| Llama 3.1 70B (hosted) | $0.35 | $0.40 | ~20x cheaper |
| Llama 3.1 8B (hosted) | $0.05 | $0.10 | ~100x cheaper |

**Key observations:**
- Output tokens cost 3-4x input tokens (generation is harder than processing)
- Mini/small models are 10-100x cheaper than frontier models
- Open-source self-hosted is 5-20x cheaper than API at scale

**Cost per request:**

$$\text{Cost} = \frac{P_{\text{in}} \times N_{\text{input}} + P_{\text{out}} \times N_{\text{output}}}{10^6}$$

???+ eli5 "🧸 Explain Like I'm 5"
    API cost is simply price per million tokens × how many tokens you used. Divide by 10⁶
    because prices are quoted "per million." Output tokens typically cost 3–5× more than input
    tokens because generating each token requires a full model forward pass, while reading input
    can be batched more efficiently. The formula splits into two parts: reading the prompt
    (P_in × N_input) and generating the reply (P_out × N_output). To reduce costs, shrink
    prompts (fewer input tokens) or cache repeated prompt prefixes, and constrain output length.

The total cost scales linearly with the number of input and output tokens.

```mermaid
pie title Typical LLM Cost Distribution
    "Input tokens (prefill)" : 35
    "Output tokens (generation)" : 45
    "KV cache storage" : 10
    "Overhead (routing, logging)" : 10
```

### Prompt Caching Strategies

**1. KV Cache Prefix Caching**

If multiple requests share the same system prompt or few-shot examples, compute the KV cache for the shared prefix once and reuse it.

```mermaid
graph LR
    subgraph Without Caching
        R1["Request 1:<br/>System + Query A"] --> P1[Process full prompt]
        R2["Request 2:<br/>System + Query B"] --> P2[Process full prompt]
    end
    subgraph With Caching
        R3[Request 1] --> C[Shared prefix<br/>KV cache]
        R4[Request 2] --> C
        C --> D1[Process only<br/>new tokens]
        C --> D2[Process only<br/>new tokens]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Savings:** If system prompt is 2K tokens and query is 200 tokens, caching saves ~90% of prefill compute for subsequent requests. API providers (OpenAI, Anthropic) offer automatic prompt caching with 50-90% discounts on cached input tokens.

**2. Semantic Caching**

Cache the *response* for semantically similar queries (not just exact matches):
- Embed the query
- Check vector store for similar past queries
- If similarity > threshold, return cached response

**Risk:** Semantic cache hits on *nearly* similar but *not identical* queries can return wrong answers. Use with caution on high-stakes applications.

**3. Response Caching**

Exact-match caching: if the same query comes in, return the same response. Works for deterministic settings (temperature=0) and factual queries.

### Prompt Compression

Reduce input token count without losing meaning:

**1. Manual compression:**
- Remove filler words, redundancy
- Use structured formats (bullet points vs prose)
- Summarize context before passing to the LLM

**2. LLMLingua (automated compression):**
- Uses a small model to compute per-token importance
- Removes low-importance tokens while preserving meaning
- Achieves 2-10x compression with <5% quality loss on benchmarks

**3. Context distillation:**
- Generate a summary of long context
- Use the summary instead of the full context in subsequent queries
- Two-pass: first pass summarizes, second pass answers

```python
# Example: prompt compression via summarization
def compress_context(long_context: str, llm) -> str:
    """Compress long context into a summary."""
    summary_prompt = f"""Summarize the following in 200 words, 
    preserving all key facts and details:
    
    {long_context}"""
    return llm.generate(summary_prompt)

# Use compressed context
compressed = compress_context(10000_token_document, small_llm)
# Now use compressed (~200 tokens) instead of full doc (~10000 tokens)
answer = large_llm.generate(f"Context: {compressed}\nQuestion: {query}")
```

### Model Routing

Route queries to the cheapest model that can handle them well:

```mermaid
graph TD
    A[Incoming Query] --> B{Classifier}
    B -->|Simple factual| C[8B model<br/>$0.05/1M tokens]
    B -->|Moderate reasoning| D[70B model<br/>$0.35/1M tokens]
    B -->|Complex/hard| E[Frontier model<br/>$2.50/1M tokens]
    B -->|Code generation| F[Code-specialized<br/>$0.40/1M tokens]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Routing strategies:**
- **Rule-based**: Route by keyword, task type, or metadata (e.g., "code" → code model)
- **Classifier-based**: Train a small classifier (BERT) to predict query difficulty
- **Confidence-based**: Run the small model first; if confidence < threshold, escalate to larger model
- **Cascade**: Start with cheapest, evaluate quality, escalate if needed

**Cost savings:** If 70% of queries route to the small model, average cost drops by 60-70%.

### Distillation

Train a small "student" model to mimic a large "teacher" model:

**1. Black-box distillation (API-level):**
- Generate responses from the teacher on a large dataset
- Fine-tune the student on (input, teacher_response) pairs
- Student learns the teacher's behavior without accessing weights

**2. White-box distillation (logit-level):**
- Student trains on teacher's output logits, not just final answers
- Soft targets preserve more information (dark knowledge)
- KL divergence loss between student and teacher distributions:

$$\mathcal{L} = \alpha \cdot \text{KL}(p_T \| p_S) + (1 - \alpha) \cdot \text{CE}(y, p_S)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Distillation trains a small student model to mimic a large teacher model. The loss has two
    terms: KL(p_T‖p_S) measures how different the student's full probability distribution is
    from the teacher's — the student learns soft targets ("I'm 60% sure about cat, 30% about
    dog") rather than hard labels ("cat"). CE(y, p_S) is the ordinary cross-entropy against
    the ground-truth label y. α controls the blend: α=1 means pure teacher imitation, α=0
    means pure label training, α≈0.5 works well in practice. Soft targets contain richer
    information than hard labels because they encode the teacher's uncertainty.

where $p_T$ is teacher distribution, $p_S$ is student, $y$ is ground truth.

**3. Task-specific distillation:**
- Fine-tune teacher on the specific task first
- Then distill into student
- Student specializes for the task, not general capability

**Typical results:**
| Teacher | Student | Quality retained | Cost reduction |
|---------|---------|-----------------|---------------|
| GPT-4 | GPT-4o-mini | 90-95% | 16x |
| Llama 70B | Llama 8B | 85-90% | ~10x |
| Claude Sonnet | Claude Haiku | 85-90% | 3-4x |

### Fine-Tune vs Prompt Engineering

| | Prompt Engineering | Fine-Tuning |
|---|---|---|
| **Setup cost** | Low (hours) | Medium (data + GPU hours) |
| **Per-request cost** | High (long prompts) | Low (short prompts) |
| **Flexibility** | High (change anytime) | Low (retrain to change) |
| **When to use** | Prototyping, diverse tasks | Production, consistent format |

**Break-even calculation:**

$$\text{Break-even requests} = \frac{\text{Fine-tune cost}}{\text{Prompt savings per request} \times \text{token price}}$$


If fine-tuning costs $100, and each request saves 1000 input tokens ($2.50/1M), break-even is $100 / ($0.0025) = 40,000 requests. After that, fine-tuning is cheaper per request.

### Self-Hosting vs API Break-Even

**Self-hosting cost model:**

$$\text{Cost}_{\text{self}} = \text{GPU cost/hour} \times \text{hours} + \text{engineering cost} + \text{ops overhead}$$


**API cost model:**

$$\text{Cost}_{\text{API}} = \text{Price/input token} \times N_{\text{in}} + \text{Price/output token} \times N_{\text{out}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Self-hosting cost = GPU-hours × GPU price + engineering salaries + ops overhead. It's
    largely fixed regardless of how much you use the GPU. API cost = tokens × per-token price —
    purely variable, zero when idle. Self-hosting wins at high, predictable volumes because the
    per-token cost drops as you fill the GPU. API wins at low or spiky volumes because you pay
    nothing when idle. The break-even formula for fine-tuning is analogous: fine-tune cost ÷
    (savings per request × token price) = how many requests you need before the investment pays
    off. If you expect fewer requests than the break-even number, keep using the base model.

**Break-even analysis:**

```python
def break_even_analysis(
    api_input_price_per_mtok: float,    # $/1M input tokens
    api_output_price_per_mtok: float,   # $/1M output tokens
    gpu_cost_per_hour: float,           # $/hour (cloud)
    num_gpus: int,
    self_hosted_throughput_tps: float,  # tokens/sec
    avg_input_tokens: int,
    avg_output_tokens: int,
    engineering_overhead_per_month: float = 5000,
):
    """Calculate requests/day where self-hosting breaks even with API."""
    # API cost per request
    api_cost_per_req = (
        api_input_price_per_mtok * avg_input_tokens / 1e6 +
        api_output_price_per_mtok * avg_output_tokens / 1e6
    )

    # Self-hosting cost per request (at full utilization)
    gpu_cost_per_sec = gpu_cost_per_hour * num_gpus / 3600
    tokens_per_req = avg_input_tokens + avg_output_tokens
    self_cost_per_req = gpu_cost_per_sec * tokens_per_req / self_hosted_throughput_tps

    # Break-even requests per day
    daily_gpu_cost = gpu_cost_per_hour * num_gpus * 24 + engineering_overhead_per_month / 30
    savings_per_req = api_cost_per_req - self_cost_per_req

    if savings_per_req <= 0:
        return float('inf')  # API is always cheaper

    break_even = daily_gpu_cost / savings_per_req
    print(f"API cost/request:     ${api_cost_per_req:.4f}")
    print(f"Self-host cost/req:   ${self_cost_per_req:.4f}")
    print(f"Break-even:           {break_even:.0f} requests/day")
    return break_even

# Example: Llama 3.1 70B self-hosted vs GPT-4o API
break_even_analysis(
    api_input_price_per_mtok=2.50,
    api_output_price_per_mtok=10.00,
    gpu_cost_per_hour=3.50,       # A100 spot
    num_gpus=4,                    # TP=4 for 70B INT4
    self_hosted_throughput_tps=2000,
    avg_input_tokens=500,
    avg_output_tokens=300,
)
# → Break-even: ~15,000-20,000 requests/day
```

## Key Equations

**Cost per request:**

$$C = \frac{P_{\text{in}} \cdot N_{\text{in}} + P_{\text{out}} \cdot N_{\text{out}}}{10^6}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The basic idea is that you are billed separately for the words you send in and the words you get back. Think of an LLM API like a phone bill: one rate per million input tokens and a higher rate per million output tokens. Output usually costs 3–4× more than input, so a reply twice as long roughly doubles the price. The formula just multiplies each rate by its token count and adds them. Send 500 input tokens at 2.50 dollars per million and get 300 output at 10 dollars per million and the call costs about 0.004 dollars — under half a cent.
**Distillation loss:**

$$\mathcal{L} = \alpha T^2 \cdot \text{KL}\left(\text{softmax}\left(\frac{z_T}{T}\right) \| \text{softmax}\left(\frac{z_S}{T}\right)\right) + (1 - \alpha) \cdot \text{CE}(y, z_S)$$


Temperature $T$ softens the distributions, exposing more information from the teacher.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that a softened teacher reveals *why* it prefers an answer, not just which one. Imagine a student studying a teacher's answer key. The teacher's probabilities are spread across many choices; turning up the temperature knob flattens them, showing the student that the teacher slightly favors B over C rather than just "B is right." The student learns that nuance through the KL divergence term (imitate the teacher's distribution), while the cross-entropy term keeps it honest on the true label. A mixing weight sets the balance between imitating the teacher and learning the correct answer directly.

**Fine-tune break-even:**

$$N_{\text{break-even}} = \frac{C_{\text{training}}}{C_{\text{prompt}} - C_{\text{fine-tuned}}}$$


**Effective cost with routing:**

$$C_{\text{routed}} = \sum_{i} p_i \cdot C_i$$


where $p_i$ is the fraction of queries routed to model $i$ and $C_i$ is its per-request cost.

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to send each query to the cheapest model that can handle it, then average. Picture a call center routing easy calls to a junior agent (cheap) and hard calls to a senior expert (expensive). If 70% of calls go to the junior and 30% to the senior, the average cost is the weighted sum of both. The formula multiplies each model's cost by its traffic share and adds them. Routing most queries to cheaper models drops the total bill far below using the expensive model for everything.

**Cache hit savings:**

$$C_{\text{cached}} = (1 - h) \cdot C_{\text{full}} + h \cdot C_{\text{cache hit}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


where $h$ is the cache hit rate and $C_{\text{cache hit}} \approx 0.1 \cdot C_{\text{full}}$ for typical API discounts.

## Code Implementation

```python
# --- Model Router ---
class ModelRouter:
    def __init__(self, models: dict[str, tuple[str, float]]):
        # {complexity_level: (model_name, cost_per_1M_tokens)}
        self.models = models
        self.classifier = None  # train a small classifier

    def classify(self, query: str) -> str:
        """Predict query complexity."""
        # Simple heuristic: length + keyword matching
        if len(query) < 100 and not any(w in query.lower() for w in 
            ["analyze", "compare", "reason", "code", "debug", "implement"]):
            return "simple"
        elif any(w in query.lower() for w in 
            ["implement", "architect", "design", "optimize"]):
            return "complex"
        return "moderate"

    def route(self, query: str) -> tuple[str, float]:
        """Route query to appropriate model."""
        complexity = self.classify(query)
        model_name, cost = self.models[complexity]
        return model_name, cost

router = ModelRouter({
    "simple": ("gpt-4o-mini", 0.15),
    "moderate": ("gpt-4o", 2.50),
    "complex": ("gpt-4o", 2.50),
})

# --- Semantic Cache ---
import hashlib, numpy as np

class SemanticCache:
    def __init__(self, embedder, threshold=0.95):
        self.embedder = embedder
        self.threshold = threshold
        self.cache: dict[str, tuple[np.ndarray, str]] = {}

    def get(self, query: str) -> str | None:
        embedding = self.embedder.encode(query)
        for key, (cached_emb, response) in self.cache.items():
            similarity = np.dot(embedding, cached_emb) / (
                np.linalg.norm(embedding) * np.linalg.norm(cached_emb)
            )
            if similarity > self.threshold:
                return response
        return None

    def put(self, query: str, response: str):
        embedding = self.embedder.encode(query)
        key = hashlib.md5(query.encode()).hexdigest()
        self.cache[key] = (embedding, response)

# --- Prompt Compression ---
def estimate_compression_savings(
    original_tokens: int,
    compression_ratio: float,  # e.g., 0.3 means 70% reduction
    input_price_per_mtok: float,
    requests_per_day: int,
):
    compressed_tokens = int(original_tokens * compression_ratio)
    saved_tokens = original_tokens - compressed_tokens
    daily_savings = saved_tokens * requests_per_day * input_price_per_mtok / 1e6
    print(f"Original: {original_tokens} → Compressed: {compressed_tokens} tokens")
    print(f"Daily savings: ${daily_savings:.2f}")
    print(f"Monthly savings: ${daily_savings * 30:.2f}")
    return daily_savings

estimate_compression_savings(2000, 0.3, 2.50, 50000)
# → ~$175/day, ~$5,250/month
```

## Interview Angle

**What interviewers ask:**
- "How would you reduce LLM serving costs by 10x?" — Combine strategies: route 70% of queries to a cheaper model (5x), cache shared prefixes (2x on remaining), compress prompts (1.5x). Net: ~10-15x reduction.
- "When does self-hosting beat APIs?" — Typically at 10K-100K requests/day for 70B models, depending on GPU cost and utilization. Below that, API overhead (engineering, ops) makes APIs cheaper. Calculate break-even with the formula above.
- "Explain distillation and when you'd use it" — Train a small model to mimic a large one's outputs. Use when you need the large model's quality but can't afford the cost/latency. Black-box distillation works with API-only access; white-box is better if you have model weights.
- "How do you decide between fine-tuning and prompt engineering?" — Fine-tune when you have consistent output format, high request volume (>40K), and can invest in data curation. Prompt-engineer when tasks are diverse, low volume, or change frequently.

**What they look for:**
- Systems thinking — cost optimization is a multi-lever problem, not a single trick
- Ability to do back-of-envelope cost calculations
- Understanding of the quality-cost tradeoff (cheaper isn't always better)

## Common Follow-Up Questions

1. **What's the risk of model routing?**

   Misclassification: sending a hard query to a cheap model produces bad output. Mitigate with confidence thresholds and human-in-the-loop escalation. Log routing decisions for analysis.
2. **How does prompt caching work with streaming?**

   The cached prefix is loaded instantly; only new tokens are generated with streaming. Users see faster TTFT for cached requests. Most frameworks handle this transparently.
3. **Can you combine distillation with quantization?**

   Yes, and you should. Distill to a small model, then quantize it. An INT4 distilled 8B model can be 100x cheaper than FP16 frontier while retaining 80-90% quality.
4. **What about spot/preemptible instances?**

   60-70% cheaper but can be interrupted. Good for batch/offline inference, risky for real-time serving. Use checkpointing and graceful shutdown for spot-tolerant workloads.

## Common Mistakes

- **Optimizing cost before measuring**: Profile first. Know your token distribution, cache hit rates, and query complexity distribution before choosing optimization strategies.
- **Aggressive routing without quality checks**: Routing 80% of queries to a cheap model saves money but may degrade user experience. A/B test routing strategies and monitor quality metrics.
- **Ignoring output token costs**: Output tokens cost 3-4x input tokens. Reducing max_tokens or using stop sequences is often more impactful than compressing input.
- **Over-caching stale responses**: Cached responses may be wrong if the underlying data changes. Implement cache invalidation or TTL (time-to-live) for dynamic content.
- **Forgetting engineering overhead in self-hosting**: GPU cost is visible; engineering time, on-call, monitoring, and infrastructure are not. A 2-person team managing self-hosted infrastructure costs $30K+/month fully loaded.

## Connections

- **[Quantization](quantization.md)**: Quantization reduces per-token compute and memory cost, enabling cheaper hardware or larger batches.
- **[Serving Frameworks](serving-frameworks.md)**: Framework choice determines raw throughput and thus cost/token. Faster framework = lower cost.
- **[Continuous Batching](continuous-batching.md)**: Higher throughput from better batching = more tokens per dollar.
- **[GPU Memory Management](gpu-memory-management.md)**: Memory determines which GPU tier you need. Fitting on A100 instead of H100 halves hardware cost.
- **[Model Routing](../production-patterns/model-routing.md)**: Route simple queries to cheaper models — the highest-ROI cost optimization at the application layer.
- **[Small Language Models](small-language-models.md)**: Distilled and compact models for cost-sensitive deployment at the edge or for high-volume simple tasks.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"In the distillation loss function L = α * KL(p_T || p_S) + (1-α) * CE(y, p_S), what does the temperature parameter T accomplish when applied to the softmax?","options":["It increases the model&#39;s inference speed during distillation","It softens the probability distributions, exposing dark knowledge — richer information about the teacher&#39;s relative preferences between classes","It controls the learning rate of the student model during training","It determines how many training epochs to run before stopping"],"correct":1,"explanation":"Temperature T softens the softmax outputs, making the probability distributions less peaked. This reveals the teacher&#39;s dark knowledge — its relative confidence across all classes, not just the top prediction. A higher T produces softer targets that carry more information about inter-class relationships, helping the student learn richer representations."},{"question":"You are comparing self-hosting a Llama 70B model versus using GPT-4o API. At approximately what request volume does self-hosting typically become more cost-effective?","options":["100-500 requests/day","1,000-5,000 requests/day","10,000-100,000 requests/day","Over 1,000,000 requests/day"],"correct":2,"explanation":"The break-even point for self-hosting 70B models versus frontier APIs typically falls in the 10K-100K requests/day range, depending on GPU costs and utilization. Below this, the fixed costs of GPU rental plus engineering overhead make APIs cheaper. Above this, the lower per-token cost of self-hosted inference overcomes the fixed costs."},{"question":"What is the primary risk of using semantic caching in a production LLM system?","options":["It requires expensive GPU resources to compute embeddings","Semantically similar but not identical queries may receive incorrect cached responses, potentially returning wrong answers for subtly different questions","It can only cache responses for factual queries, not creative ones","It has higher latency than making a fresh LLM inference call"],"correct":1,"explanation":"Semantic caching matches queries by embedding similarity rather than exact match. The risk is that two queries may be semantically close enough to hit the cache threshold yet have materially different correct answers. This is especially dangerous in high-stakes applications where precision matters. Exact-match or low-threshold caching is safer."},{"question":"If you route 70% of queries to a cheap model (16x cheaper) and 30% to a frontier model, what is the approximate average cost reduction?","options":["~3x cheaper","~5x cheaper","~7x cheaper","~16x cheaper"],"correct":0,"explanation":"With 70% of queries at 1/16 the cost and 30% at full cost, the effective cost multiplier is 0.70*(1/16) + 0.30*1 = 0.04375 + 0.30 = 0.34375, which is roughly 1/0.34 ≈ 2.9x. The document confirms this, stating routing 70% to small models drops average cost by 60-70%, yielding approximately 3x savings."},{"question":"Why do output tokens cost 3-4x more than input tokens in LLM API pricing?","options":["API providers charge more because outputs are copyrighted content","Output tokens require autoregressive generation (one token at a time), which is memory-bandwidth-bound and cannot be parallelized like input token processing","Output tokens use higher precision floating point than input tokens","Output tokens require an additional safety filtering pass that input tokens do not"],"correct":1,"explanation":"Input tokens (prefill) are processed in parallel via matrix-matrix multiplication, which is compute-bound with high GPU utilization. Output tokens (decode) are generated one at a time via matrix-vector multiplication, which is memory-bandwidth-bound with low GPU utilization (5-15% MFU). This fundamental architectural difference means output generation uses GPU resources far less efficiently, driving higher per-token costs."}]'></div>

<div class="flashcard-deck" data-deck-id="cost-optimization" data-cards='[
  {"front": "What are the main levers for LLM cost optimization?", "back": "Prompt caching (50-90% reduction), prompt compression, model routing (easy queries to cheap models), distillation, and fine-tuning to reduce prompt length."},
  {"front": "When does self-hosting become cheaper than APIs?", "back": "At high volume (>10K-100K requests/day), self-hosting typically wins by 3-10x. Below that, APIs are cheaper due to fixed GPU costs."},
  {"front": "What cost reduction does routing 70% of queries to a 16x cheaper model achieve?", "back": "~3x total cost reduction. Effective cost = 0.70 x (1/16) + 0.30 x 1 = 0.344, or about 2.9x cheaper."},
  {"front": "Why do output tokens cost 3-4x more than input tokens?", "back": "Output tokens require autoregressive decode (memory-bandwidth-bound, 5-15% MFU). Input tokens are processed in parallel prefill (compute-bound, high MFU)."},
  {"front": "What is the primary risk of semantic caching?", "back": "Semantically similar but not identical queries may match the cache threshold yet have materially different correct answers, risking incorrect responses."},
  {"front": "What is prompt compression?", "back": "Techniques to shorten input prompts without losing meaning, reducing token count and thus cost. Includes extractive and abstractive compression methods."}
]'></div>

