---
title: "Cold Start Mitigation"
tags:
  - inference-optimization
  - serving
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Cold Start Mitigation

Warm pools, model preloading, speculative loading strategies, and cold start reduction for LLM serving endpoints.

## TL;DR

Cold starts — the latency spike when a model is first loaded or a new replica spins up — are the most common SLO violation in LLM serving. A 70B model takes 30-120 seconds to load onto GPU, and TensorRT-LLM engine loading adds another 10-20 seconds. Three strategies mitigate this: **warm pools** (pre-provisioned idle replicas), **model preloading** (load models into memory before traffic arrives), and **speculative loading** (predict which model a request needs and start loading it proactively). Combined, these can reduce cold start latency from minutes to milliseconds from the user's perspective, at the cost of idle GPU capacity.

## Intuition

Cold start mitigation is like a fire station. The fire trucks are fully fueled, the crew is ready, and the station is strategically located — all before any fire is reported. You can't respond to a fire by starting to build the fire truck when the alarm rings, just as you can't serve an LLM request by starting to load the model when the API call arrives.

Warm pools are the fire trucks themselves — fueled, staffed, and ready. Model preloading is keeping the truck's engine warm so it doesn't need a cold start. Speculative loading is the dispatcher who notices a pattern (neighborhood X has many kitchen fires) and pre-positions a truck near neighborhood X before the next call comes in.

## How It Works

### Warm Pools

A warm pool maintains a configurable number of idle serving replicas. Each replica has the model loaded on GPU and is ready to accept requests. When traffic increases, the orchestrator:

1. Takes a replica from the warm pool and adds it to the active serving set.
2. Signals the auto-scaler to start a new idle replica to replenish the pool.
3. The new replica loads the model in the background while the pool still has capacity.

```mermaid
graph LR
    subgraph "Warm Pool"
        R1[Idle Replica 1]
        R2[Idle Replica 2]
    end
    subgraph "Active Set"
        A1[Active Replica 1]
        A2[Active Replica 2]
    end
    Traffic --> LoadBalancer
    LoadBalancer --> ActiveSet
    ActiveSet -->|Scale up| WarmPool
    WarmPool -->|Replenish| AutoScaler
    AutoScaler -->|Start new| Loading[Loading Replica]
    Loading -->|Ready| WarmPool

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Model Preloading

Model preloading loads the model onto GPU before any request arrives. Techniques include:

- **Download-on-deploy**: Pull model weights from blob storage during container startup, before the health check passes.
- **Weight streaming**: Start serving as soon as the first few layers are loaded, streaming remaining weights in the background.
- **Persistent model cache**: Keep model weights on a local NVMe volume so new replicas load from disk instead of downloading over the network.

### Speculative Loading

Speculative loading predicts which model will be needed next and starts loading it preemptively. Approaches:

- **Prefix-based prediction**: If a request starts with a known system prompt prefix, predict which fine-tuned model variant it targets.
- **Traffic-pattern-based**: Use historical traffic patterns to anticipate model demand (e.g., a customer-facing chat model peaks during business hours; an internal analysis model peaks during nightly batch jobs).
- **Multi-model serving on one GPU**: Load multiple smaller models on the same GPU; switch between them without unloading by keeping weights in HBM.

### Cold Start Decomposition

The total cold start time breaks down as:

$$T_{\text{cold}} = T_{\text{download}} + T_{\text{load}} + T_{\text{compile}} + T_{\text{warmup}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Cold start time is the wait before a newly-launched container can serve its first token.
    It breaks into four sequential phases: download (copy model weights from storage to the
    machine — like downloading a huge file), load (copy from disk to GPU memory — the weights
    travel from NVMe to HBM), compile (JIT-compile CUDA kernels — the GPU figures out the
    fastest code path for these specific shapes), and warmup (run a dummy inference to trigger
    any remaining lazy initialization). Each phase must finish before the next starts, so total
    cold start is a sum. Reducing cold start means attacking each term independently: caching
    weights locally eliminates download, model preloading eliminates load, TensorRT eliminates
    compile, and synthetic requests handle warmup.

| Component | Typical time | Mitigation |
|-----------|-------------|------------|
| $T_{\text{download}}$ | 10-60s (50GB model over 10Gbps) | Local NVMe cache, weight streaming |
| $T_{\text{load}}$ | 5-30s (read weights from disk to GPU) | Model preloading on container start |
| $T_{\text{compile}}$ | 10-120s (JIT kernel compilation) | TensorRT engine, ahead-of-time compilation |
| $T_{\text{warmup}}$ | 1-5s (first inference to trigger compilation) | Synthetic warmup requests |

## Code Implementation

### Warm Pool Manager

```python
import asyncio
import time
from dataclasses import dataclass, field

@dataclass
class Replica:
    replica_id: str
    model_id: str
    status: str = "loading"  # loading, idle, active, draining
    loaded_at: float = 0.0
    requests_served: int = 0

class WarmPoolManager:
    def __init__(self, min_idle: int = 2, model_load_time: float = 30.0):
        self.min_idle = min_idle
        self.model_load_time = model_load_time
        self.pool: dict[str, Replica] = {}
        self.active: dict[str, Replica] = {}
        self._id = 0

    async def initialize(self):
        """Pre-warm the pool with idle replicas."""
        tasks = []
        for _ in range(self.min_idle):
            tasks.append(self._launch_replica())
        await asyncio.gather(*tasks)
        print(f"Warm pool initialized with {self.min_idle} replicas")

    async def _launch_replica(self) -> Replica:
        self._id += 1
        replica = Replica(
            replica_id=f"r{self._id}",
            model_id="llama-70b",
            status="loading"
        )
        # Simulate model loading
        await asyncio.sleep(self.model_load_time)
        replica.status = "idle"
        replica.loaded_at = time.time()
        self.pool[replica.replica_id] = replica
        return replica

    async def get_replica(self) -> Replica:
        """Get an idle replica from the warm pool."""
        idle = [r for r in self.pool.values() if r.status == "idle"]
        if not idle:
            raise RuntimeError("Warm pool exhausted")
        replica = idle[0]
        replica.status = "active"
        self.active[replica.replica_id] = replica
        del self.pool[replica.replica_id]
        # Trigger replenishment
        asyncio.create_task(self._replenish())
        return replica

    async def _replenish(self):
        await self._launch_replica()

    async def release_replica(self, replica_id: str):
        if replica_id in self.active:
            replica = self.active.pop(replica_id)
            replica.status = "draining"
            # Reset for reuse
            await asyncio.sleep(1)  # Graceful drain
            replica.status = "idle"
            self.pool[replica_id] = replica

    def stats(self) -> dict:
        return {
            "pool_size": len(self.pool),
            "idle": len([r for r in self.pool.values() if r.status == "idle"]),
            "active": len(self.active),
            "loading": len([r for r in self.pool.values() if r.status == "loading"]),
        }

# Simulate
async def demo():
    manager = WarmPoolManager(min_idle=3, model_load_time=2.0)
    await manager.initialize()
    print(f"Pool stats: {manager.stats()}")

    # Simulate traffic spike
    replica = await manager.get_replica()
    print(f"Acquired {replica.replica_id}, pool stats: {manager.stats()}")

    # Wait for replenishment
    await asyncio.sleep(3)
    print(f"After replenishment: {manager.stats()}")

asyncio.run(demo())
```

### Model Loading with Progressive Readiness

```python
import asyncio
import time

class ProgressiveModelLoader:
    """Simulates weight streaming: serve as soon as first N layers are loaded."""

    def __init__(self, num_layers: int = 80, load_time_per_layer: float = 0.2):
        self.num_layers = num_layers
        self.load_time_per_layer = load_time_per_layer
        self.loaded_layers = 0
        self.total_layers = num_layers

    async def stream_load(self, layers_before_ready: int = 10):
        """Load layers and signal readiness after first N layers."""
        for i in range(self.total_layers):
            await asyncio.sleep(self.load_time_per_layer)
            self.loaded_layers = i + 1
            if i == layers_before_ready - 1:
                print(f"Layer {i+1} loaded — replica is READY "
                      f"({(i+1)/self.total_layers*100:.0f}% loaded, "
                      f"remaining loading in background)")
                return True
        return True

    async def wait_fully_loaded(self):
        while self.loaded_layers < self.total_layers:
            await asyncio.sleep(0.5)
        print(f"All {self.total_layers} layers loaded — replica fully ready")

# Simulate progressive loading
async def demo_progressive():
    loader = ProgressiveModelLoader(num_layers=40, load_time_per_layer=0.1)
    ready = asyncio.create_task(loader.stream_load(layers_before_ready=5))

    # Start serving as soon as ready signal received
    await ready
    print(f"Replica accepting requests with {loader.loaded_layers} layers")

    # Background loading continues
    await loader.wait_fully_loaded()

asyncio.run(demo_progressive())
```

## Interview Angle

Cold start mitigation questions test your understanding of the full deployment lifecycle — not just inference optimization but also infrastructure engineering, cost trade-offs, and operational reliability.

!!! info "What Interviewers Want to Hear"
    - **Cost vs. latency trade-off** — Warm pools cost money (idle GPU hours). Calculate whether the SLO improvement justifies the cost. For a $5/GPU-hour H100, 2 idle replicas cost $8,760/month.
    - **Cold start decomposition** — Don't say "model loading is slow." Break it into download, load, compile, and warmup. Each has different mitigation.
    - **Warm pool sizing** — The right pool size depends on traffic growth rate, model load time, and auto-scaler latency. Formula: `pool_size = traffic_growth_per_load_time * model_load_time`.
    - **Progressive loading** — A clever mitigation that trades full readiness for fast readiness. Acceptable for serving where the first few requests can be slower.

**Common question phrasings:**

- "How would you reduce cold start latency for a multi-model serving platform?"
- "Design a warm pool strategy for an LLM API with unpredictable traffic spikes."
- "What's the cost of keeping idle replicas vs. the cost of cold start SLO violations?"
- "How does progressive loading work and when would you use it?"

## Common Follow-Up Questions

- **Q: Does model quantization help with cold starts?**
  A: Yes. INT4/FP8 models are half the size of FP16, so download and load times are halved. Quantization also reduces GPU memory requirements, letting you fit more idle replicas per GPU.

- **Q: How do serverless LLM providers (like Together.ai, Anyscale) handle cold starts?**
  A: They use a combination of warm pools (shared across customers), model preloading on every node, and predictive scaling based on historical traffic patterns. Some also use weight streaming to reduce time-to-readiness.

- **Q: What about cold starts for TensorRT-LLM engines?**
  A: TRT-LLM adds engine deserialization time (10-20 seconds for large models). The engine file must be read from disk or downloaded. Mitigations include keeping engine files on local NVMe and pre-loading engines during container initialization.

- **Q: How do you test cold start behavior?**
  A: Measure the time from `kubectl scale` (or API gateway trigger) to the first successful response with latency within SLO. Automate this in a chaos engineering pipeline. Track the P99 cold start latency as a separate SLO from runtime P99 latency.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Treating model download as the only component of cold start. Kernel compilation (JIT) can take longer than weight download for some frameworks.
    - **Mistake:** Setting the warm pool too small. If traffic doubles in the time it takes to load one replica (say, 60 seconds), you need enough idle capacity to absorb that growth.
    - **Mistake:** Not accounting for warm pool draining. When traffic decreases, draining idle replicas requires gracefully finishing in-flight requests. Rushing this causes dropped requests.
    - **Mistake:** Assuming all models have the same cold start profile. A 7B model loads in ~5 seconds; a 70B model takes 30-60 seconds. Multi-model platforms need per-model warm pool sizing.

## Connections

- **[Serving Frameworks](serving-frameworks.md)**: Different frameworks have different cold start profiles (vLLM: fast, TRT-LLM: slow due to engine build).
- **[Deployment Strategies](../production-patterns/deployment-strategies.md)**: Canary and blue-green deployments interact with cold start — new model versions must be warmed before receiving traffic.
- **[SRE for AI](../production-patterns/sre-for-ai.md)**: Cold start latency is a common SLO violation. Monitoring and alerting for cold starts is part of AI reliability engineering.
- **[Disaggregated Serving](disaggregated-serving.md)**: Separating prefill and decode can reduce cold start impact by only needing to warm one type of worker.

## Knowledge Check

<div class="quiz" data-questions='[
  {"question": "What are the four components of cold start time in LLM serving?", "options": ["Network latency, DNS resolution, TLS handshake, request parsing", "Model download, weight loading to GPU, kernel compilation, warmup inference", "Container startup, health check, readiness probe, traffic routing", "Tokenization, embedding, attention, generation"], "correct": 1, "explanation": "Cold start decomposes into: T_download (download weights from blob storage: 10-60s), T_load (transfer weights to GPU memory: 5-30s), T_compile (JIT kernel compilation: 10-120s), and T_warmup (first inference that triggers compilation: 1-5s). Each component has different mitigation strategies."},
  {"question": "How does a warm pool mitigate cold starts, and what is its cost?", "options": ["It pre-loads models into GPU memory before traffic arrives, trading idle GPU cost for reduced latency. Two idle H100 replicas cost ~$8,760/month at $5/GPU-hour", "It caches responses to avoid model invocation entirely", "It compresses model weights to reduce load time", "It uses CPU instead of GPU for initial requests"], "correct": 0, "explanation": "A warm pool maintains idle replicas with models already loaded on GPU. When traffic spikes, a replica moves from the pool to active serving in milliseconds instead of 30-120 seconds. The trade-off is the cost of idle GPU capacity. Sizing the pool correctly requires understanding traffic growth patterns and model load times."},
  {"question": "What is progressive model loading and when is it appropriate?", "options": ["Loading all layers simultaneously by using multiple GPUs", "Starting to serve as soon as the first N layers are loaded, streaming remaining layers in the background — appropriate when slightly degraded initial quality is acceptable", "Loading only the attention layers and skipping feed-forward layers", "Pre-compiling kernels before loading weights"], "correct": 1, "explanation": "Progressive loading allows a replica to become ready after loading only the first few layers (e.g., 10 of 80). The replica can serve requests at lower quality (e.g., higher latency as remaining layers load) while the rest loads in the background. This is useful when fast readiness is more important than initial throughput."},
  {"question": "How does speculative loading predict which model to pre-load?", "options": ["By loading all available models simultaneously on every GPU", "By analyzing request prefixes, user sessions, or historical traffic patterns to anticipate which model variant is needed next", "By requesting users specify which model they will use in advance", "By loading models in alphabetical order"], "correct": 1, "explanation": "Speculative loading uses signals like: request prefix matching (requests starting with the same system prompt likely target the same fine-tune), user session context (subsequent requests in a session use the same model), or historical patterns (certain models peak at specific times). The key is prediction accuracy — wrong predictions waste GPU time loading unused models."},
  {"question": "Why does kernel compilation contribute to cold start time, and how is it mitigated?", "options": ["Kernels must be downloaded from a package manager — pre-install them in the container image", "Frameworks like vLLM JIT-compile CUDA kernels on first use. Mitigation includes sending synthetic warmup requests or using ahead-of-time compiled engines like TensorRT-LLM", "Kernel compilation happens during model training, not serving", "Kernel compilation is instant on H100 GPUs — it is not a significant factor"], "correct": 1, "explanation": "Serving frameworks like vLLM and TGI use JIT compilation for CUDA kernels (e.g., FlashAttention, fused kernels). The first inference triggers compilation which can take 10-120 seconds. Synthetic warmup requests trigger compilation before user traffic arrives. TensorRT-LLM avoids this by compiling everything ahead of time during the engine build phase."}
]'></div>

<div class="flashcard-deck" data-deck-id="cold-start-mitigation" data-cards='[
  {"front": "What are the four components of cold start time?", "back": "T_download (10-60s), T_load (5-30s), T_compile (10-120s), T_warmup (1-5s)."},
  {"front": "How does a warm pool work?", "back": "Maintain idle replicas with pre-loaded models. On traffic spike, move one to active serving in milliseconds. Replenish pool in background."},
  {"front": "What is progressive model loading?", "back": "Serve after loading first N layers; stream remaining layers in background. Trade-off: faster readiness for slightly degraded initial quality."},
  {"front": "How does speculative loading predict which model to load?", "back": "Uses prefix matching, session context, or historical traffic patterns to anticipate model demand and start loading preemptively."},
  {"front": "How is kernel compilation mitigated?", "back": "Synthetic warmup requests trigger JIT compilation before user traffic. TensorRT-LLM avoids JIT via ahead-of-time engine compilation."}
]'></div>

## References

- [Cold Starts in Serverless Computing](https://arxiv.org/abs/2108.07652) — Shafiei et al., 2021
- [AWS Lambda SnapStart for LLM Serving](https://aws.amazon.com/blogs/compute/reducing-cold-starts-with-lambda-snapstart/) — AWS blog
- [Progressive Loading for LLMs](https://fireworks.ai/blog/progressive-loading) — Fireworks AI

