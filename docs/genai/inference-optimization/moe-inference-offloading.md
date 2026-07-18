---
title: "MoE Offloading & Expert Streaming"
tags:
  - genai
  - inference-optimization
  - mixture-of-experts
  - offloading
  - expert-streaming
  - local-inference
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# MoE Offloading & Expert Streaming

## TL;DR

MoE sparsity transforms the memory requirement for inference: the whole model no longer needs to fit in fast memory — only the *active* parameters do. This extends the serving memory hierarchy one level down (HBM → CPU DRAM → NVMe) and is why 600B+ open-weight MoE models run on consumer hardware. Expert streaming keeps dense layers permanently resident and fetches expert weights from disk on demand as the router selects them. An LRU cache with learned pinning exploits the skewed expert-routing distribution typical of trained MoE models. Multi-token prediction (MTP) speculative decoding further amortizes the per-token streaming cost because each forward pass pays the disk read once for 2–3 accepted tokens. The approach is not a competitor to datacenter expert parallelism — it is the single-machine counterpart for the memory-constrained regime.

## Intuition

Think of a library. You don't buy every book (all experts) and keep them on your desk. You keep the reference desk (dense layers) always at hand. When a patron requests a book, you fetch it from the stacks (disk). If the same books are requested repeatedly, you keep them on a cart (LRU cache) so you don't walk back to the stacks each time. The library would be impossibly expensive if you had to shelve every book on the desktop. MoE offloading works the same way: sparsity means most parameters sit quietly on disk, and only the few that the router selects for each token need to be in fast memory.

## How Expert Streaming Works

### Why Sparsity Makes Streaming Viable

The key insight is simple arithmetic. A dense 744B-parameter model requires ~1.5 TB at FP16 — far beyond consumer hardware. But an MoE model of the same total size has dense layers (shared across all tokens) and expert layers (sparsely activated). Only a fraction of the expert parameters are active per token.

For a model with $L$ MoE layers, $E$ experts per layer, top-$k$ routing, and $P$ parameters per expert:

$$\text{Active params} = P_{\text{dense}} + k \times P_{\text{expert}} \times L$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a school with 100 classrooms full of teachers (**experts**) but a single front office (**dense layers**). Every student that walks in only needs to talk to 2 teachers (top-k), not all 100. The school could have 10,000 teachers on its payroll, but at any moment only a handful are working — the rest are in the break room. That is why one small building can serve a huge staff: you only pay for the chairs that are actually warm at any given second.

For GLM-5.2 (744B total, ~50B dense, 694B in experts across ~48 MoE layers, top-2 routing, ~7.2B per expert group): active parameters per token are roughly 50B + 2 × 7.2B × 1 = ~64B. That's **8.6%** of the total. At FP16, the active set is ~128 GB — still too large for consumer GPUs but small enough that streaming expert weights from NVMe becomes feasible.

The general result: MoE sparsity converts a memory-capacity problem into a bandwidth problem. You don't need to store everything in HBM; you need to *fetch* the right pieces fast enough.

### The Extended Memory Hierarchy

Expert streaming adds two new tiers below HBM:

| Level | Capacity | Bandwidth | Latency | Role |
|-------|----------|-----------|---------|------|
| HBM (GPU) | 16–192 GB | 3–8 TB/s | ~0.1 µs | Dense layers + hot expert cache |
| CPU DRAM | 32–256 GB | ~100 GB/s | ~100 ns | Full model weights (optionally) |
| NVMe (SSD) | 1–8 TB | 5–14 GB/s | ~10 µs | Expert weight archive |

For decode — which is bandwidth-bound, not compute-bound — the question is whether the expert-fetch bandwidth can keep up. A single cache miss that fetches a 7 GB expert group from NVMe at 7 GB/s adds ~1 second of latency. This is the central engineering challenge: make cache misses rare and cheap.

```mermaid
graph TD
    subgraph Fast_Memory["Fast Memory (HBM)"]
        Dense["Dense layers<br/>(permanently resident)"]
        Cache["Expert cache<br/>(LRU + pinned hot experts)"]
    end
    subgraph Medium_Memory["Medium Memory (CPU DRAM)"]
        Full["Full model weights<br/>(optional fallback)"]
    end
    subgraph Slow_Storage["Slow Storage (NVMe SSD)"]
        Disk["Expert weight archive<br/>(streamed on demand)"]
    end

    Router["Router selects experts"] -->|"cache hit"| Cache
    Router -->|"cache miss"| Disk
    Disk -->|"fetch & cache"| Cache
    Cache -->|"evicted"| Disk

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Expert Caching Policies

The effectiveness of expert streaming depends entirely on caching. Three complementary strategies:

**LRU eviction.** The simplest and most effective baseline. Expert locality across consecutive tokens is strong — a token at position $t$ and $t+1$ in the same sequence tend to route to similar experts. LRU captures this.

**Learned/static pinning.** Some experts are hot for *every* sequence — they handle common patterns (punctuation, stopwords, formatting). Profiling a few hundred prompts identifies these pinned experts. They stay in cache permanently and never get evicted.

**Prefetching from router logits.** The router computes a probability distribution over experts at each layer. If layer $l$'s router assigns high probability to expert $e$, layer $l+1$ is likely to route there too. Systems can prefetch the next layer's likely experts while the current layer computes — overlapping I/O with compute.

### Latency Math

For a model with 7 GB per expert group and NVMe bandwidth of 7 GB/s:

- **Cache hit**: no added latency beyond HBM read (~0.1 ms)
- **Cache miss**: 7 GB / 7 GB/s = **~1 second** of streaming latency

Average added latency per token = hit rate × 0 + (1 − hit rate) × 1000 ms

With a 90% hit rate: average = 100 ms added per token. With 99%: average = 10 ms. The gap between 90% and 99% is the difference between a usable system and a fast one. Colibri achieves high hit rates through learned pinning and its LRU cache with automatic RAM budgeting.

### Synergy with Speculative Decoding

Each forward pass pays the streaming cost once — you load the needed experts, do the computation, and the next token reuses those experts if they're cached. This makes speculative decoding especially valuable: if you accept 2–3 tokens per forward pass (Colibri's MTP speculative decoding), the per-token streaming overhead is divided by 2–3×.

See [Speculative Decoding](speculative-decoding.md) for the complete treatment of the technique.

### Systems That Do This

| System | Approach | Key Trade-off |
|--------|----------|---------------|
| **Colibri** | Pure C, LRU + learned pinning, MTP speculative decoding, GLM-5.2 on ~25 GB RAM | Single-model specialist; only GLM-family MoE models |
| **ktransformers** | Expert offloading with custom kernels for MoE layers | Broader model support, higher overhead |
| **PowerInfer** | Hot/cold neuron split — frequently activated neurons stay in HBM, cold ones on CPU | Neuron-level granularity adds complexity; works best with ReLU-based models |
| **llama.cpp (mmap)** | Memory-mapped weight paging; OS handles page-in/out | General approach, no MoE-specific optimization |
| **AirLLM** | Layer-wise streaming for dense models (not MoE-specific) | Each layer loaded from disk per forward pass — higher per-token latency |

**When expert streaming wins** vs. alternatives:

- **Expert streaming > quantization alone**: You keep full precision for the critical dense layers and hot experts. Quantization (e.g., INT4) can be composed on top of streaming for further gains.
- **Expert streaming > smaller dense model**: MoE models offer better quality-per-parameter. If you need the capability of a 600B+ model, streaming is the only single-machine option.
- **Expert streaming > datacenter expert parallelism**: These solve different problems. EP shards experts across GPUs for throughput. Streaming pages them from disk for capacity. They're complements, not substitutes — you could stream within each EP shard.

## Code Implementation

```python
import random
from collections import OrderedDict

class ExpertCache:
    """LRU expert cache with learned pinning and hit-rate tracking."""

    def __init__(self, capacity: int, pinned: set[int] | None = None):
        self.cache = OrderedDict()
        self.capacity = capacity
        self.pinned = pinned or set()
        self.hits = 0
        self.misses = 0
        self._pin_room = len(self.pinned)

    def access(self, expert_id: int) -> bool:
        """Return True on cache hit, False on miss."""
        if expert_id in self.cache:
            self.cache.move_to_end(expert_id)
            self.hits += 1
            return True

        self.misses += 1
        if len(self.cache) >= self.capacity:
            self._evict_one()
        self.cache[expert_id] = True
        return False

    def _evict_one(self):
        """Evict the least recently used non-pinned expert."""
        for eid in list(self.cache.keys()):
            if eid not in self.pinned:
                del self.cache[eid]
                return
        # All entries are pinned — cannot evict
        pass

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


def simulate_expert_routing(
    num_experts: int = 64,
    num_tokens: int = 10000,
    zipf_exponent: float = 1.2,
    locality_strength: float = 0.7,
) -> list[int]:
    """Generate a realistic expert-routing trace with locality."""
    trace = []
    prev_expert = random.randint(0, num_experts - 1)
    weights = [1.0 / (i + 1) ** zipf_exponent for i in range(num_experts)]

    for _ in range(num_tokens):
        if random.random() < locality_strength:
            # Stay near the previous expert
            expert = max(0, min(num_experts - 1,
                                int(random.gauss(prev_expert, 2))))
        else:
            expert = random.choices(range(num_experts), weights=weights)[0]
        trace.append(expert)
        prev_expert = expert

    return trace


def evaluate_cache(
    cache_capacity: int,
    num_pinned: int = 4,
    trace: list[int] | None = None,
) -> dict:
    """Evaluate cache performance on a routing trace."""
    if trace is None:
        trace = simulate_expert_routing()

    pinned = set(range(num_pinned))
    cache = ExpertCache(capacity=cache_capacity, pinned=pinned)

    for expert_id in trace:
        cache.access(expert_id)

    return {
        "capacity": cache_capacity,
        "pinned": num_pinned,
        "hit_rate": cache.hit_rate(),
        "hits": cache.hits,
        "misses": cache.misses,
    }


# Simulate: Zipfian routing trace with locality
trace = simulate_expert_routing()
print("Expert cache performance (Zipfian routing, 64 experts, 10K tokens):")
print(f"{'Capacity':<10} {'Pinned':<8} {'Hit Rate':<10} {'Misses':<8}")
print("-" * 36)
for cap in [4, 8, 16, 24, 32]:
    result = evaluate_cache(cache_capacity=cap, num_pinned=4, trace=trace)
    print(f"{result['capacity']:<10} {result['pinned']:<8} "
          f"{result['hit_rate']:<10.3f} {result['misses']:<8}")
```

## Interview Angle

- **"How would you serve a 700B MoE model on a single workstation?"** — Keep dense layers in GPU HBM, store expert weights on NVMe, and stream them on demand via an LRU cache with learned pinning of hot experts. Use speculative decoding or MTP to amortize the per-forward-pass I/O cost. Accept 100–500 ms/token depending on cache hit rate.
- **"Why does MoE change the offloading calculus vs. a dense model?"** — A dense model requires all parameters to be resident in fast memory because every parameter is active for every token. MoE's sparse activation means only a fraction of parameters are needed per token, making disk-backed streaming viable. The total parameter count is misleading — active parameter count is what matters.
- **"What breaks first as expert cache shrinks?"** — Hit rate drops, which adds streaming latency linearly. Once hit rate falls below ~80%, average latency becomes dominated by cache misses and the system becomes I/O-bound. The breakpoint depends on NVMe bandwidth, expert group size, and the routing distribution.
- **"Why does speculative decoding matter more for disk-offloaded inference than for HBM-resident inference?"** — Each forward pass pays the expert-streaming cost. If you accept 2–3 tokens per pass (via MTP or draft-verify), you divide the per-token I/O overhead. In HBM-resident inference, the marginal cost of a forward pass is already low, so the relative benefit is smaller.
- **"How would you choose between expert streaming, quantization, and a smaller dense model?"** — Quantization composes with any approach (stream quantized experts). If you need the capability of a 600B+ MoE model, streaming is the only single-machine option. If your quality needs are met by a ~70B dense model, quantization + no streaming is simpler and faster. Profile the trade-off: streaming adds ~10–100 ms/token; quantization loses 0–2% accuracy.
- **"What routing distribution makes caching effective?"** — Skewed distributions (Zipfian, with expert-locality across consecutive tokens). If routing were uniform, every token would need a different set of experts and caching would provide no benefit. Trained MoE models exhibit strong skew — that's why caching works.

## Common Mistakes

- **Treating total parameters as the memory requirement.** The whole point of MoE offloading is that most parameters are never active simultaneously. Always compute active parameters per token, not total parameters.
- **Assuming expert routing is uniform.** It isn't. Trained routers produce highly skewed distributions — some experts are hot for most inputs, others are rarely selected. Caching exploits this skew. Assuming uniformity leads to overestimating cache miss rates.
- **Ignoring that streaming shifts the bottleneck from bandwidth to IOPS/latency at small batch.** At batch size 1, the bottleneck is NVMe access latency (microseconds to read a few pages) rather than streaming bandwidth. As batch size grows, bandwidth becomes the limiter.
- **Comparing tok/s against datacenter serving as if they compete.** Streaming is for the memory-constrained regime — a single machine that cannot fit the full model. Datacenter expert parallelism serves hundreds of concurrent users at low latency. These serve different use cases.

## Connections

- **→ [Model Parallelism](model-parallelism.md)**: Datacenter expert parallelism (EP) is the other answer to the same problem — shard experts across GPUs instead of streaming from disk. They are complements.
- **→ [Hardware-Aware Optimization](hardware-aware-optimization.md)**: The extended memory hierarchy (HBM → DRAM → NVMe) is the core framing of hardware-aware inference.
- **→ [Speculative Decoding](speculative-decoding.md)**: MTP speculative decoding amortizes the per-forward-pass streaming cost across multiple accepted tokens.
- **→ [Quantization](quantization.md)**: Quantized experts stream faster. Compose quantization with offloading for 2–4× further bandwidth reduction.
- **→ [Small Language Models](small-language-models.md)**: The alternative to running a large MoE locally is a distilled SLM. Trade-off capability vs. latency and complexity.
- **→ [Serving Frameworks](serving-frameworks.md)**: Ollama and llama.cpp support mmap-based offloading; Colibri is a single-model specialist for GLM-family MoE.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "Why does MoE sparsity make expert streaming viable for consumer hardware?",
    "options": [
      "MoE models are smaller than dense models of equivalent capability",
      "Only a fraction of parameters are active per token (top-k routing), so the active set fits in fast memory even when the full model does not",
      "MoE models do not require KV-cache, freeing memory for weights",
      "Expert streaming only works with INT4 quantization applied"
    ],
    "correct": 1,
    "explanation": "MoE sparsity means each token activates only k out of E experts per layer. The active parameter count per token is a small fraction of the total parameter count, converting a memory-capacity problem into a bandwidth problem."
  },
  {
    "question": "What happens to average per-token latency when expert cache hit rate drops from 95% to 80% (assume 7 GB expert group, 7 GB/s NVMe)?",
    "options": [
      "Latency stays roughly the same because NVMe bandwidth does not change",
      "Average added latency increases from ~50ms to ~200ms per token",
      "Latency decreases because more experts are evicted, freeing cache space",
      "The system becomes compute-bound instead of I/O-bound"
    ],
    "correct": 1,
    "explanation": "At 95% hit rate: 5% misses \u00d7 1000ms = 50ms average. At 80% hit rate: 20% misses \u00d7 1000ms = 200ms average. The 15% drop in hit rate quadruples the I/O latency contribution."
  },
  {
    "question": "Why does speculative decoding (especially MTP) compound the benefit of expert streaming?",
    "options": [
      "Speculative decoding compresses expert weights before streaming",
      "Each forward pass pays the expert-streaming cost once, so accepting 2-3 tokens per pass divides the per-token I/O overhead by 2-3x",
      "Speculative decoding bypasses the router entirely, eliminating cache misses",
      "MTP replaces expert weights with smaller draft-model weights"
    ],
    "correct": 1,
    "explanation": "The dominant cost in streaming-based inference is loading expert weights per forward pass. If MTP accepts 2-3 tokens per forward pass, the streaming cost per token drops to 1/2 or 1/3 of what it would be without speculation."
  },
  {
    "question": "What routing distribution makes expert caching most effective?",
    "options": [
      "Uniform random routing \u2014 every expert equally likely for every token",
      "Skewed routing (Zipfian-like) with strong locality across consecutive tokens",
      "Round-robin routing across all experts in sequence",
      "Anti-skewed routing where the least-used expert is always chosen next"
    ],
    "correct": 1,
    "explanation": "Caching exploits skewed access patterns. If routing were uniform, every token would likely require different experts, making cache misses the norm. Trained MoE models exhibit strong skew and locality, which is what makes LRU caching effective."
  },
  {
    "question": "How does expert streaming compare to datacenter expert parallelism (EP)?",
    "options": [
      "They are the same technique applied at different scales",
      "Expert streaming pages experts from disk for a single machine; EP shards experts across GPUs for throughput. They are complements, not competitors",
      "Expert streaming is always faster than EP because disk has higher capacity",
      "EP replaces the need for expert streaming entirely"
    ],
    "correct": 1,
    "explanation": "EP distributes expert computation across GPUs to increase throughput and reduce per-token latency in datacenter settings. Expert streaming solves the capacity problem on a single machine. A combined approach \u2014 streaming within each EP shard \u2014 is possible."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="moe-inference-offloading" data-cards='[
  {"front": "Why must all MoE experts be loaded in memory even though only a few are active?", "back": "The router dynamically selects which experts to activate per token during inference. Any expert might be needed for any token in the batch, so all must be accessible."},
  {"front": "What is expert parallelism and when is it used?", "back": "Expert parallelism shards experts across GPUs, using AllToAll communication to route tokens to the correct GPU. Used in datacenter settings to increase throughput."},
  {"front": "What is expert streaming and when is it useful?", "back": "Paging experts from disk to GPU memory on demand for a single machine. Useful when GPU memory cannot fit all experts, trading latency for memory capacity."},
  {"front": "How do expert parallelism and expert streaming complement each other?", "back": "EP distributes computation across GPUs for throughput. Streaming solves capacity on a single machine. Combined: streaming within each EP shard."},
  {"front": "What is the key serving challenge unique to MoE models?", "back": "Memory capacity vs compute utilization imbalance. All experts must fit in GPU memory but only a fraction are active per token, wasting memory bandwidth on inactive experts."},
  {"front": "What determines which experts are loaded for a given token?", "back": "The router network computes affinity scores for all experts and selects the top-k (typically 2). The selection depends on the token&#39;s embedding in the current context."}
]'></div>

