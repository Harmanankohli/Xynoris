---
title: "FinOps for LLMs"
tags:
  - production-patterns
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# FinOps for LLMs

Unit economics, cost allocation, budget management, and financial operations for large-scale LLM inference workloads.

## TL;DR

LLM inference costs are dominated by GPU compute, not model training. A single 70B model serving 100M tokens/day costs $1,500-6,000/day depending on hardware and optimization. Three FinOps principles apply: **cost attribution** (track cost per user, per model, per feature), **unit economics** (calculate cost per request, per task, per dollar of revenue), and **cost optimization** (quantization, batching, smaller models, caching). The key metric is **cost per token** — everything else derives from it. Without FinOps, LLM costs grow unbounded: you can't optimize what you don't measure.

## Intuition

Think of LLM FinOps like managing a fleet of delivery trucks. Each truck (GPU) costs money whether it's moving (computing) or idling (idle between requests). The fuel (electricity) is a constant. The real cost optimization is in route planning (batching) and choosing the right vehicle for each package (model selection — don't send a semi-truck to deliver a letter).

Cost allocation is like itemizing the shipping costs per customer. Without it, you don't know which customers are profitable, which features cost too much to serve, or where to focus optimization efforts. A customer making 1000 short queries is profitable at $0.001/query. A customer making 10 long-document processing requests is unprofitable at $0.50/request. FinOps tells you which is which.

## How It Works

### LLM Cost Breakdown

The total cost of LLM serving breaks into four components:

1. **Compute (60-80%)**: GPU instance cost. An H100 costs $3-5/hour (on-demand, reserved pricing is 30-50% lower).
2. **Memory (10-20%)**: KV cache consumes GPU memory. The more concurrent requests, the more memory needed, the more GPUs required.
3. **Network (5-10%)**: Model download, weight streaming, RAG retrieval latency costs.
4. **Orchestration (5-10%)**: API gateway, load balancer, monitoring infrastructure.

```mermaid
pie title LLM Serving Cost Breakdown
    "Compute (GPU)" : 70
    "KV Cache Memory" : 15
    "Network & Storage" : 8
    "Orchestration" : 7
```

### Unit Economics — Cost Per Query

The fundamental equation for LLM unit economics:

$$C_{\text{query}} = C_{\text{input}} + C_{\text{output}} = (n_{\text{input}} \times p_{\text{input}}) + (n_{\text{output}} \times p_{\text{output}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Every LLM API call has a two-line bill: one for the words you sent in (input tokens × price per input token) and one for the words the model wrote back (output tokens × price per output token). Output costs 3–5× more than input because generating each token requires a full forward pass, while reading input uses the faster prefill phase. Multiply each count by the per-token rate and add them up. A 500-token prompt and 200-token response at GPT-4o rates costs (500 × 2.50 dollars per 1M tokens) + (200 × 10 dollars per 1M tokens) = 0.00325 dollars per call. At a million calls per day, that's 3,250 dollars per day — knowing the formula is how you catch surprises before they hit the bill.
| Symbol | Meaning |
|---|---|
| $C_{\text{query}}$ | total cost for one query |
| $n_{\text{input}}$ | number of input tokens |
| $n_{\text{output}}$ | number of output tokens |
| $p_{\text{input}}$ | cost per input token |
| $p_{\text{output}}$ | cost per output token |

**Mini-example:** GPT-4o costs $2.50/1M input tokens and $10.00/1M output tokens. A query with 500 input tokens and 200 output tokens costs: (500 × $2.50/1M) + (200 × $10.00/1M) = $0.00125 + $0.002 = $0.00325.

For self-hosted models:

$$C_{\text{query}} = \frac{\text{GPU cost per hour} \times \text{GPU hours per query}}{\text{num GPUs}}$$


Where:

$$\text{GPU hours per query} = \frac{n_{\text{input}} + n_{\text{output}}}{\text{throughput tok per sec per GPU} \times 3600}$$


**Mini-example:** Self-hosted Llama-70B on 2×H100 ($8/hr total), 2000 tok/s total throughput. A 1000-token query takes 0.5 seconds. Cost = $8/hr × (0.5 / 3600) = $0.0011 per query.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're running a lemonade stand. Each cup of lemonade costs you money for the lemon, sugar, water, and the cup. You need to know those costs to decide how much to charge. For LLMs, each "cup of lemonade" (API response) costs money for the GPU time, the electricity, and the model itself. If you don't know the cost per cup, you might charge 1 dollar for something that costs you 2 dollars to make — and you'll go out of business without knowing why.
### Cost Optimization Levers

| Lever | Typical Savings | Effort | Risk |
|---|---|---|---|
| Quantization (FP16 → FP8/INT4) | 40-60% GPU cost | Low | Quality loss (0-2% benchmark drop) |
| Continuous batching | 2-4x throughput | Low | None |
| Smaller model for simple tasks | 5-10x cost reduction | Medium | Quality loss for complex tasks |
| Prompt compression | 20-50% fewer input tokens | Low | Slight quality loss |
| Semantic caching | 20-40% fewer LLM calls | Medium | Stale responses |
| Speculative decoding | 1.5-2x throughput | Medium | Requires draft model |
| GPU reservation (vs. on-demand) | 30-50% GPU cost | Low | Committed spend |
| Model distillation | 3-10x cheaper inference | High | Training cost, quality loss |
| Disaggregated serving | 20-30% GPU cost | High | Infrastructure complexity |

### Cost Allocation Models

**Per-user cost tracking** — Every request is tagged with user_id, feature_id, model_id. Cost is allocated by summing token counts per tag:

$$\text{Cost}_{\text{user}} = \sum_{\text{requests by user}} (n_{\text{input}} \times p_{\text{input}} + n_{\text{output}} \times p_{\text{output}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Per-user cost is just the sum of individual query costs over all that user's requests. For
    each request, multiply input tokens by the input rate and output tokens by the output rate,
    then add those together. Sum across all requests the user made this month. Tagging each API
    call with a user_id (or team_id, feature_id) makes this summation possible. Without tagging,
    you can see total cost but not who is responsible for it — you can't optimize what you can't
    attribute.

**Chargeback model** — Each team or product pays for the LLM resources they consume. This creates incentive to optimize. Without chargeback, teams treat LLM calls as free and costs spiral.

**Showback model** — Teams see their costs but don't pay directly. Less friction than chargeback, but weaker optimization incentives.

**Budget-based allocation** — Each team gets a token budget. If they exceed it, their requests are throttled or queued. This prevents one team from exhausting the shared GPU pool.

## Code Implementation

### Cost Tracking Per Request

```python
import time
from dataclasses import dataclass, field
from collections import defaultdict

@dataclass
class CostConfig:
    input_cost_per_1k: float = 0.0025   # GPT-4o pricing
    output_cost_per_1k: float = 0.01
    gpu_cost_per_hour: float = 4.0      # H100 on-demand
    self_hosted_throughput: int = 2000  # tok/s total

class LLMCostTracker:
    def __init__(self, config: CostConfig):
        self.config = config
        self.costs: list[dict] = []
        self.by_user: dict[str, float] = defaultdict(float)
        self.by_model: dict[str, float] = defaultdict(float)
        self.by_feature: dict[str, float] = defaultdict(float)

    def track_request(self, user_id: str, model: str, feature: str,
                      input_tokens: int, output_tokens: int) -> dict:
        """Track cost for a single request."""
        if model.startswith("self-"):
            # Self-hosted: cost based on GPU time
            total_tokens = input_tokens + output_tokens
            gpu_seconds = total_tokens / self.config.self_hosted_throughput
            cost = self.config.gpu_cost_per_hour * (gpu_seconds / 3600)
            pricing_note = f"self-hosted ({gpu_seconds:.2f}s GPU time)"
        else:
            # API pricing
            input_cost = input_tokens * self.config.input_cost_per_1k / 1000
            output_cost = output_tokens * self.config.output_cost_per_1k / 1000
            cost = input_cost + output_cost
            pricing_note = f"${self.config.input_cost_per_1k:.4f}/1K in + ${self.config.output_cost_per_1k:.4f}/1K out"

        entry = {
            "user_id": user_id,
            "model": model,
            "feature": feature,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "pricing_note": pricing_note,
            "timestamp": time.time(),
        }
        self.costs.append(entry)
        self.by_user[user_id] += cost
        self.by_model[model] += cost
        self.by_feature[feature] += cost
        return entry

    def get_user_summary(self) -> dict:
        """Get cost breakdown by user."""
        return {
            user: {
                "total_cost": round(cost, 4),
                "request_count": sum(
                    1 for e in self.costs if e["user_id"] == user
                ),
                "avg_cost_per_request": round(
                    cost / sum(1 for e in self.costs if e["user_id"] == user), 6
                ),
            }
            for user, cost in sorted(
                self.by_user.items(), key=lambda x: x[1], reverse=True
            )
        }

    def get_model_summary(self) -> dict:
        return {
            model: {
                "total_cost": round(cost, 4),
                "total_tokens": sum(
                    e["input_tokens"] + e["output_tokens"]
                    for e in self.costs if e["model"] == model
                ),
            }
            for model, cost in sorted(
                self.by_model.items(), key=lambda x: x[1], reverse=True
            )
        }

# Demo
tracker = LLMCostTracker(CostConfig())
users = ["alice", "bob", "charlie"]
models = ["gpt-4o", "claude-3-opus", "self-llama-70b"]
features = ["chat", "summarization", "code-gen"]

for _ in range(100):
    user = users[_ % len(users)]
    model = models[_ % len(models)]
    feature = features[_ % len(features)]
    input_tokens = 50 + (_ * 10) % 1000
    output_tokens = 20 + (_ * 5) % 500
    tracker.track_request(user, model, feature, input_tokens, output_tokens)

print("Cost by User:")
for user, summary in tracker.get_user_summary().items():
    print(f"  {user}: ${summary['total_cost']:.4f} "
          f"({summary['request_count']} reqs, "
          f"${summary['avg_cost_per_request']:.6f}/req)")

print("\nCost by Model:")
for model, summary in tracker.get_model_summary().items():
    print(f"  {model}: ${summary['total_cost']:.4f} "
          f"({summary['total_tokens']} tokens)")

print(f"\nTotal cost: ${sum(e['cost'] for e in tracker.costs):.4f}")
```

### Budget Manager with Throttling

```python
import time
from collections import defaultdict

class BudgetManager:
    def __init__(self, daily_budget: float = 100.0):
        self.daily_budget = daily_budget
        self.user_budgets: dict[str, float] = {}  # user_id -> daily budget
        self.spend_today: dict[str, float] = defaultdict(float)
        self.last_reset_day = time.localtime().tm_yday

    def set_user_budget(self, user_id: str, daily_budget: float):
        self.user_budgets[user_id] = daily_budget

    def _check_reset(self):
        today = time.localtime().tm_yday
        if today != self.last_reset_day:
            self.spend_today.clear()
            self.last_reset_day = today

    def allow_request(self, user_id: str, estimated_cost: float) -> bool:
        """Check if a request is within budget."""
        self._check_reset()

        # Check global budget
        total_spend = sum(self.spend_today.values())
        if total_spend + estimated_cost > self.daily_budget:
            return False

        # Check user budget (if set)
        if user_id in self.user_budgets:
            user_spend = self.spend_today[user_id]
            if user_spend + estimated_cost > self.user_budgets[user_id]:
                return False

        self.spend_today[user_id] += estimated_cost
        return True

    def get_status(self) -> dict:
        self._check_reset()
        total_spend = sum(self.spend_today.values())
        return {
            "total_spend_today": round(total_spend, 2),
            "total_budget": self.daily_budget,
            "remaining": round(self.daily_budget - total_spend, 2),
            "utilization_pct": round(total_spend / self.daily_budget * 100, 1),
            "users": dict(self.spend_today),
        }

# Demo
budget = BudgetManager(daily_budget=50.0)
budget.set_user_budget("alice", 20.0)
budget.set_user_budget("bob", 10.0)

# Simulate requests through the day
import random
for user in ["alice", "bob", "charlie"]:
    for _ in range(10):
        cost = random.uniform(0.5, 3.0)
        allowed = budget.allow_request(user, cost)
        status = "✅" if allowed else "❌ Budget exceeded"
        if not allowed:
            print(f"{user}: Request (${cost:.2f}) {status}")
            break
        if _ == 9:
            print(f"{user}: All 10 requests within budget")

print(f"\nBudget status: {budget.get_status()}")
```

## Interview Angle

FinOps for LLMs tests your understanding of the business side of AI — not just what models can do, but what they cost and how to make them profitable.

!!! info "What Interviewers Want to Hear"
    - **Unit economics first** — Always start with cost per token. Every optimization (quantization, caching, smaller models) should be evaluated against its impact on cost per token.
    - **Cost attribution** — You can't optimize what you don't measure. Track cost per user, per feature, per model from day one. Without attribution, costs grow unbounded.
    - **The 10x cost spread** — Different models have 10-100x cost differences for similar tasks. Model selection is the single biggest cost optimization lever. Don't use GPT-4 for "translate this to French."
    - **Trade-off awareness** — Every cost optimization has a quality or latency trade-off. Articulate the trade-off clearly: quantization saves 50% but may cost 1% accuracy. Is that acceptable for your use case?

**Common question phrasings:**

- "Calculate the cost to serve 1M users per day with an LLM chatbot."
- "How would you reduce LLM inference costs by 50% without replacing the model?"
- "Design a cost allocation system for a multi-tenant LLM API."
- "What is the unit economics of a self-hosted vs. API-based LLM deployment?"
- "How do you set budgets and enforce them across teams consuming LLM resources?"
- "Walk me through the cost breakdown of one LLM request from end to end."

## Common Follow-Up Questions

- **Q: How does model quantization affect unit economics?**
  A: FP8 halves memory (fewer GPUs needed) and doubles throughput (more requests per GPU-hour). At $4/GPU-hour, a model serving 500 tok/s at FP16 becomes 1000 tok/s at FP8 — cost per token halves from $0.0022/1K to $0.0011/1K.

- **Q: When does self-hosting make sense vs. using an API?**
  A: Self-hosting breaks even at roughly 10-50M tokens/day, depending on the model size. Below that, API pricing (no GPU idle cost, no运维 overhead) is cheaper. Above it, self-hosting is 2-5x cheaper per token.

- **Q: How do you handle costs for retrieval-augmented generation (RAG)?**
  A: RAG costs add vector database compute, embedding model calls, and reranking. Typical RAG adds 20-50% to the base LLM cost. Optimize by caching embeddings, using smaller embedding models, and batching retrieval queries.

- **Q: What's the biggest hidden cost in LLM serving?**
  A: Cold start. Idle GPUs in warm pools cost money without generating revenue. For a system with 10 warm H100 replicas ($4/hr each), that's $960/day in idle cost. Right-sizing the warm pool is a FinOps optimization.

- **Q: How do you forecast LLM costs as traffic grows?**
  A: Build a unit cost model: cost_per_request × requests_per_day. Account for the non-linearity: throughput doesn't scale perfectly with GPUs (Amdahl's law). At higher throughput, you may need to add GPUs for KV cache memory before you need them for compute.

- **Q: How do you allocate shared GPU costs across tenants?**
  A: Proportional to tokens consumed, or proportional to GPU-hours reserved. Token-based is fairer for bursty traffic; reservation-based is simpler for budgeting. Both need a gateway-level tracking system.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Treating all tokens as equally expensive. Output tokens cost 3-4x more than input tokens (autoregressive decoding vs. parallel prefill). Optimize output length, not just input length.
    - **Mistake:** Forgetting the KV cache cost. A full KV cache consumes as much GPU memory as the model weights for long contexts. More concurrent requests = more KV cache = more GPUs needed.
    - **Mistake:** Assuming API pricing is the only cost. Self-hosted costs include GPU idle time (warm pools), network transfer, storage (model weights), and operational overhead. The "sticker price" of API tokens vs. self-hosting ignores these.
    - **Mistake:** Not accounting for quality-cost trade-offs. A cheap model that hallucinates 5x more than an expensive one may cost more in downstream failure costs. Total cost includes the cost of bad outputs.
    - **Mistake:** Optimizing cost without tracking user experience. A 50% cost reduction that increases latency by 3x may drive users away. Measure both cost and user-facing metrics.

## Connections

- **[AI Gateways](ai-gateways.md)**: The gateway is the data source for cost tracking. Every request's model, user, tokens, and latency pass through it — instrument it for cost attribution.
- **[Caching Strategies](caching-strategies.md)**: Semantic caching reduces cost per request by 20-40%. The cache hit rate directly improves unit economics.
- **[Cost Optimization](../inference-optimization/cost-optimization.md)**: Quantization, batching, and speculative decoding are cost optimization techniques that improve the unit economics of every request.
- **[SRE for AI](sre-for-ai.md)**: Error budgets have a cost dimension. A model that exhausts its error budget is wasting money on failed or low-quality outputs.
- **[Serving Frameworks](../inference-optimization/serving-frameworks.md)**: Framework choice (vLLM vs. TensorRT-LLM vs. TGI) directly impacts throughput per GPU, which determines cost per token.

## Knowledge Check

<div class="quiz" data-questions='[
  {"question": "What is the single biggest cost optimization lever for LLM serving?", "options": ["Switching cloud providers", "Model selection — using the smallest capable model for each task, since different models have 10-100x cost differences for similar quality", "Bulk GPU purchases", "Reducing employee headcount"], "correct": 1, "explanation": "Model selection dominates all other optimizations. GPT-4 is 10-50x more expensive than GPT-4o-mini for similar quality on simple tasks. Llama-70B self-hosted is ~$0.001/1K tokens vs. $0.01/1K for GPT-4o. Before optimizing quantization, batching, or caching, first ask: do you need this model, or can a smaller/cheaper model do the job?"},
  {"question": "How does the cost structure differ between self-hosted and API-based LLM serving?", "options": ["Self-hosting is always cheaper than API", "API pricing is simpler but costs more per token at high volume; self-hosting has higher fixed costs (GPU idle time, operational overhead) but lower marginal cost per token, breaking even at roughly 10-50M tokens/day", "Self-hosting has no GPU idle cost", "API and self-hosting have identical cost structures"], "correct": 1, "explanation": "API calls have no fixed cost but higher per-token pricing (includes provider margin and GPU amortization). Self-hosting has fixed GPU costs (including idle time when traffic is low) but lower per-token cost at scale. The break-even point depends on model size, GPU cost, and utilization. Below the break-even, API is cheaper; above it, self-hosting is 2-5x cheaper per token."},
  {"question": "Why do output tokens cost more than input tokens in LLM unit economics?", "options": ["They don&#39;t — input and output tokens cost the same", "Output tokens require autoregressive decoding (one forward pass per token) while input tokens are processed in parallel during prefill, making output 3-4x more expensive per token", "Output tokens use more GPU memory than input tokens", "Output tokens are billed at a higher API rate because they are more valuable"], "correct": 1, "explanation": "Prefill processes all input tokens in one parallel forward pass (O(1) per token). Decode generates one token per forward pass (O(n) for n output tokens). This makes output tokens 3-4x more expensive in both latency and compute. Optimizing output length (shorter responses, earlier stopping, better prompting) has an outsized impact on cost."},
  {"question": "What is the difference between chargeback and showback cost allocation models?", "options": ["They are identical terms for the same concept", "Chargeback: teams pay for their LLM usage from their budget (creates strong optimization incentives). Showback: teams see their costs but don&#39;t pay directly (less friction, weaker incentives)", "Showback is for APIs, chargeback is for self-hosted", "Chargeback only applies to training, not inference"], "correct": 1, "explanation": "Chargeback directly bills teams for their LLM consumption, creating strong incentives to optimize (use cheaper models, cache more, reduce output length). Showback reports costs to teams without charging them — they can see waste but have no financial incentive to fix it. Most organizations start with showback and move to chargeback as costs grow and optimization becomes critical."},
  {"question": "What hidden cost is most commonly overlooked in LLM FinOps?", "options": ["Software licensing fees", "GPU idle time from warm pools and cold start mitigation infrastructure — idle GPUs cost money without generating any revenue or serving any requests", "Cloud storage for model weights", "API documentation generation"], "correct": 1, "explanation": "Warm pools keep idle GPUs running with pre-loaded models to reduce cold start latency. If you have 10 warm H100 replicas at $4/hr each, that&#39;s $960/day of idle cost. Right-sizing the warm pool (balancing availability vs. cost) is a FinOps optimization that&#39;s often overlooked because the GPUs are technically &#39;ready&#39; — but they&#39;re idle, and idle GPU time is pure cost."}
]'></div>

<div class="flashcard-deck" data-deck-id="finops-llms" data-cards='[
  {"front": "What is the fundamental unit economics equation for LLMs?", "back": "Cost_per_query = (n_input x p_input) + (n_output x p_output). Output tokens cost 3-4x more."},
  {"front": "What is the single biggest cost optimization lever?", "back": "Model selection — use the smallest capable model for each task. Models have 10-100x cost differences."},
  {"front": "When does self-hosting break even vs. API?", "back": "Roughly 10-50M tokens/day, depending on model size. Above that, self-hosting is 2-5x cheaper."},
  {"front": "What is the difference between chargeback and showback?", "back": "Chargeback bills teams directly (strong optimization incentive). Showback reports costs without charging (weaker incentive)."},
  {"front": "What hidden cost is most commonly overlooked?", "back": "GPU idle time from warm pools. Idle H100s at $4/hr cost $960/day for 10 replicas without serving any requests."}
]'></div>

## References

- [FinOps for Machine Learning](https://www.finops.org/) — FinOps Foundation
- [LLM Cost Calculator](https://huyenchip.com/2024/07/25/genai-platform.html) — Chip Huyen
- [Understanding LLM Inference Costs](https://www.anyscale.com/blog/understanding-llm-inference-costs) — Anyscale
- [AWS Well-Architected for ML](https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/) — AWS

