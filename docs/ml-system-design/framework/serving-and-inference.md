# Serving & Inference

Step 6 of the ML system design framework. Designing the production serving system that delivers predictions at scale. A brilliant model is worthless if it can't serve predictions within latency budgets, handle production traffic, and degrade gracefully under failure.

---

## Serving Patterns

The first architectural decision is **when** predictions are computed. This fundamentally shapes your infrastructure, latency, and cost.

```mermaid
flowchart LR
    subgraph Batch
        B1["Offline Job\n(Cron / Airflow)"] --> B2["Pre-computed\nPredictions Store"]
        B2 --> B3["Lookup at\nRequest Time"]
    end
    subgraph Near-Real-Time
        N1["Event Stream\n(Kafka / Kinesis)"] --> N2["Streaming Model\n(Flink / Spark)"]
        N2 --> N3["Feature Store\n+ Predictions"]
    end
    subgraph Real-Time
        R1["User Request"] --> R2["Feature\nRetrieval"]
        R2 --> R3["Model\nInference"]
        R3 --> R4["Response"]
    end

    style B1 fill:#4A90D9,color:#fff
    style N1 fill:#E8A838,color:#fff
    style R1 fill:#D9534F,color:#fff
```

| Pattern | Latency | Throughput | Cost | Use Cases |
|---|---|---|---|---|
| **Batch** | Hours (pre-computed), < 1ms (lookup) | Very high | Low per request | Email recommendations, ad targeting, content feeds |
| **Near-real-time** | Seconds to minutes | High | Medium | Push notifications, dynamic pricing, fraud alerts |
| **Real-time** | < 100ms | Limited by GPU | High per request | Search ranking, ads bidding, autocomplete |

### Pre-compute vs Compute on the Fly

| Approach | Pros | Cons |
|---|---|---|
| **Pre-compute all** | Ultra-low serving latency, simple serving infra | Stale predictions, storage cost, can't personalize to session |
| **Compute on the fly** | Fresh, personalized to real-time context | Latency, GPU cost, complex serving infra |
| **Hybrid** | Best of both — pre-compute base, real-time adjust | Complexity of two systems |

**Hybrid is the most common production pattern.** Pre-compute user/item embeddings nightly, then do real-time dot product + lightweight re-ranking at request time.

---

## Model Serving Infrastructure

| Framework | Framework Support | Highlights |
|---|---|---|
| **TF Serving** | TensorFlow, SavedModel | gRPC + REST, batching, model versioning |
| **TorchServe** | PyTorch | REST API, model archiver, multi-model serving |
| **Triton Inference Server** | Multi-framework (TF, PyTorch, ONNX, TensorRT) | Dynamic batching, concurrent model execution, GPU optimization |
| **vLLM** | LLMs (HuggingFace) | PagedAttention, continuous batching, high throughput |
| **ONNX Runtime** | Any (via ONNX export) | Cross-platform, hardware optimization, quantization |
| **BentoML** | Multi-framework | Packaging, deployment, CI/CD integration |

### Choosing a Serving Framework

| Criteria | Best Choice |
|---|---|
| TensorFlow-only shop | TF Serving |
| PyTorch + need multi-model | TorchServe or Triton |
| Multi-framework + GPU optimization | Triton |
| LLM serving | vLLM or TensorRT-LLM |
| Simple deployment, start fast | BentoML |

---

## Latency Optimization

Every millisecond matters in real-time serving. Here are the major levers, ordered by typical impact.

### Model-Level Optimizations

| Technique | Latency Reduction | Accuracy Impact | Effort |
|---|---|---|---|
| **Distillation** | 2–10x | Small (1–3% drop) | Medium |
| **Quantization** (FP16, INT8) | 1.5–4x | Minimal (FP16), small (INT8) | Low |
| **Pruning** | 1.5–3x | Small to moderate | Medium |
| **Architecture simplification** | 2–5x | Moderate | High |
| **ONNX conversion** | 1.2–2x | None | Low |

### System-Level Optimizations

| Technique | Description | Impact |
|---|---|---|
| **Caching** | Cache predictions for repeated inputs (popular items, repeated queries) | Eliminates inference entirely for cache hits |
| **Batching** | Group multiple requests into one GPU call (dynamic batching) | Higher throughput, amortized overhead |
| **Feature pre-computation** | Compute expensive features offline | Reduces serving-time latency |
| **Embedding pre-calculation** | Pre-compute user/item embeddings | Shifts cost to batch, reduces online latency |
| **Hardware acceleration** | GPU, TensorRT, custom ASICs | 5–50x speedup for neural models |

### Caching Strategy

```mermaid
flowchart TD
    REQ["Incoming Request"] --> CACHE{"Cache Hit?"}
    CACHE -->|"Yes"| RETURN["Return Cached\nPrediction"]
    CACHE -->|"No"| FEAT["Retrieve Features"]
    FEAT --> MODEL["Model Inference"]
    MODEL --> STORE["Store in Cache"]
    STORE --> RETURN2["Return Prediction"]

    style REQ fill:#4A90D9,color:#fff
    style CACHE fill:#E8A838,color:#fff
    style RETURN fill:#50B86C,color:#fff
    style MODEL fill:#D9534F,color:#fff
    style RETURN2 fill:#50B86C,color:#fff
```

| Cache Type | What to Cache | TTL | Hit Rate |
|---|---|---|---|
| **Prediction cache** | Full model output for same input | Minutes to hours | High for popular items |
| **Feature cache** | Expensive feature computations | Minutes | Medium |
| **Embedding cache** | User/item embeddings | Hours | High |
| **Negative cache** | "No result" responses | Seconds | Low but prevents stampede |

---

## Scaling

### Horizontal vs Vertical Scaling

| Dimension | Horizontal (Scale Out) | Vertical (Scale Up) |
|---|---|---|
| **Approach** | Add more instances | Use bigger machines (more GPU/CPU) |
| **Cost** | Linear scaling | Diminishing returns |
| **Complexity** | Load balancing, state management | Hardware limits |
| **Best for** | Stateless model serving | Large models that don't partition |

### Auto-Scaling Policies

| Metric | Threshold | Action |
|---|---|---|
| **GPU utilization** | > 80% for 2 min | Scale up |
| **Latency p99** | > budget for 1 min | Scale up |
| **Request queue depth** | > threshold | Scale up |
| **GPU utilization** | < 30% for 10 min | Scale down |
| **Error rate** | > 1% | Investigate, don't scale down |

### GPU vs CPU Serving

| Model Type | GPU | CPU |
|---|---|---|
| Deep learning (batch > 1) | 10–50x faster | Viable for low QPS |
| Tree ensembles (XGBoost) | Marginal benefit | Sufficient |
| Large LLMs | Required | Not practical |
| Small models (< 1M params) | Overkill | Sufficient |

---

## Multi-Model Serving Patterns

In production, you rarely serve just one model. Multiple model versions coexist during experiments, rollouts, and A/B tests.

### Deployment Strategies

```mermaid
flowchart TD
    subgraph "A/B Test"
        AB1["Request"] --> SPLIT{"Split\n(User ID)"}
        SPLIT -->|"50%"| MA["Model A"]
        SPLIT -->|"50%"| MB["Model B"]
        MA --> LOGA["Log + Metrics"]
        MB --> LOGB["Log + Metrics"]
    end
    subgraph "Shadow Mode"
        SH1["Request"] --> PRIM["Primary Model\n(serves response)"]
        SH1 --> SHAD["Shadow Model\n(logs only)"]
        PRIM --> RESP["Response to User"]
        SHAD --> COMP["Compare\nOffline"]
    end
    subgraph "Canary"
        CA1["Request"] --> ROUTE{"Route?"}
        ROUTE -->|"95%"| OLD["Old Model"]
        ROUTE -->|"5%"| NEW["New Model\n(canary)"]
        OLD --> RESPO["Response"]
        NEW --> RESPO
    end

    style AB1 fill:#4A90D9,color:#fff
    style SH1 fill:#E8A838,color:#fff
    style CA1 fill:#D9534F,color:#fff
```

| Strategy | Purpose | Risk | Rollback Speed |
|---|---|---|---|
| **A/B test** | Measure causal impact | Low — controlled split | Instant (switch routing) |
| **Shadow mode** | Validate new model with zero risk | None — no user impact | N/A (not serving) |
| **Canary** | Gradual rollout with monitoring | Low — small traffic % | Instant (reduce %) |
| **Blue-green** | Zero-downtime deployment | Low — instant switch | Instant (switch back) |
| **Multi-armed bandit** | Optimize while exploring | Medium — exploration cost | Dynamic reallocation |

### Multi-Armed Bandits vs A/B Tests

| Aspect | A/B Test | Multi-Armed Bandit |
|---|---|---|
| **Goal** | Measure difference | Maximize cumulative reward |
| **Exploration** | Fixed split | Adaptive allocation |
| **Duration** | Fixed (days/weeks) | Continuous |
| **Statistical rigor** | High (frequentist/Bayesian) | Lower (regret-based) |
| **Best for** | Decision-making | Continuous optimization |

---

## Feature Retrieval at Serving Time

The feature pipeline is often the hidden latency bottleneck. A model that takes 10ms to run is meaningless if features take 200ms to fetch.

### Feature Store Architecture

| Component | Purpose | Latency Target |
|---|---|---|
| **Online feature store** | Low-latency feature lookup (Redis, DynamoDB) | < 5ms |
| **Offline feature store** | Training data generation (Hive, BigQuery) | Minutes (batch) |
| **Feature computation** | Transform raw data to features | Pre-computed or < 10ms |

### Common Patterns

- **Pre-compute + serve from KV store.** User features computed hourly, stored in Redis. Fast, but stale.
- **Real-time feature computation.** Compute features from streaming events (last 10 clicks). Fresh, but adds latency.
- **Hybrid.** Pre-compute static features (user demographics), compute dynamic features (session context) at request time.

**Training-serving skew** is the #1 production ML bug. Use the same feature pipeline for training and serving — this is the core value proposition of a feature store.

---

## Fallback Strategies

Every ML system needs a fallback for when the model can't serve a prediction.

| Failure Mode | Fallback | Impact |
|---|---|---|
| **Model service down** | Default/popular items, rule-based scoring | Degraded but functional |
| **Feature store unavailable** | Use cached/default features | Stale but no crash |
| **Latency exceeds budget** | Return partial results, serve from cache | Slight staleness |
| **Model returns low confidence** | Escalate to human, show default | Safety over precision |
| **New user (cold start)** | Popularity-based, content-based | Less personalized |

**Interview tip:** Always discuss what happens when the model fails. A system without fallbacks is a system that will go down.

---

## GenAI Serving

LLMs and generative models introduce unique serving challenges that traditional ML serving doesn't face.

### Streaming

LLM responses are generated token by token. **Streaming** sends tokens to the client as they're generated, reducing time-to-first-token (TTFT) even though total latency is the same.

| Metric | Without Streaming | With Streaming |
|---|---|---|
| Time to first token | Full generation time | < 500ms |
| User perceived latency | High | Low |
| Server memory | Buffer full response | Stream state |

### KV-Cache

Transformer self-attention recomputes key-value pairs for all previous tokens at each generation step. **KV-cache** stores these to avoid recomputation.

- Without KV-cache: O(n²) computation per token.
- With KV-cache: O(n) computation per token, but O(n) memory per request.
- **PagedAttention** (vLLM): dynamically manages KV-cache memory like virtual memory, enabling higher throughput.

### Prompt Caching

For LLM applications with shared system prompts or common prefixes, **prompt caching** pre-computes and stores the KV-cache for prompt tokens across requests.

- Reduces TTFT for repeated prompts by 50–90%.
- Critical for chatbots with long system prompts.

### Model Routing in GenAI

```mermaid
flowchart TD
    REQ["User Query"] --> CLASSIFIER{"Query\nComplexity?"}
    CLASSIFIER -->|"Simple\n(greeting, FAQ)"| SMALL["Small Model\n(8B params)\n~$0.001/query"]
    CLASSIFIER -->|"Medium\n(summarization, QA)"| MEDIUM["Medium Model\n(70B params)\n~$0.01/query"]
    CLASSIFIER -->|"Complex\n(reasoning, code)"| LARGE["Large Model\n(400B+ params)\n~$0.10/query"]
    SMALL --> RESP["Response"]
    MEDIUM --> RESP
    LARGE --> RESP

    style REQ fill:#4A90D9,color:#fff
    style CLASSIFIER fill:#E8A838,color:#fff
    style SMALL fill:#50B86C,color:#fff
    style MEDIUM fill:#E8A838,color:#fff
    style LARGE fill:#D9534F,color:#fff
```

### Token Budgeting

LLM costs scale with tokens. **Token budgeting** caps the number of tokens per request or per user to control costs.

| Strategy | Description |
|---|---|
| **Max tokens per request** | Cap output length (e.g., 512 tokens) |
| **Context window management** | Truncate or summarize long conversations |
| **Rate limiting** | Requests per user per minute |
| **Cost caps** | Dollar limit per user / per API key |

---

## Cost Modeling

Serving costs are a first-class design constraint, not an afterthought.

| Component | Cost Driver | Typical Range |
|---|---|---|
| **GPU compute** | Model size, QPS, batch size | $1–$10/hr per GPU |
| **CPU compute** | Feature computation, pre/post-processing | $0.10–$1/hr per core |
| **Memory** | Model size, KV-cache, embedding tables | $0.50–$5/GB/month |
| **Storage** | Model artifacts, cached predictions | $0.02–$0.10/GB/month |
| **Network** | Cross-region traffic, model loading | Varies by provider |

### Cost Optimization Levers

1. **Use the smallest model that meets quality requirements.** Distill, quantize, prune.
2. **Batch aggressively.** Dynamic batching amortizes GPU overhead.
3. **Cache everything.** Predictions, features, embeddings.
4. **Right-size hardware.** Profile before provisioning. A CPU-only model on a GPU is waste.
5. **Model routing.** Send easy queries to cheap models, hard queries to expensive ones.

---

## Interview Angle

### What Interviewers Look For

1. **Request flow clarity.** Can you draw the full path from user request to response? "User hits the API gateway → feature retrieval from online store → model inference → post-processing → response."

2. **Latency awareness.** Do you know where latency hides? "The model runs in 10ms, but feature retrieval takes 50ms. We should pre-compute user features and cache them in Redis."

3. **Failure thinking.** Do you discuss what happens when things break? "If the model service times out, we fall back to a popularity-based ranking. If the feature store is down, we use cached features from the last known good state."

4. **Scale awareness.** Can you connect model complexity to infrastructure cost? "At 10K QPS, a 100ms model needs 1000 GPU-seconds per second. With batching and quantization, we can reduce this to 200 GPU-seconds."

5. **GenAI serving knowledge.** Do you understand LLM-specific challenges? "For an LLM chatbot, we'd use streaming for perceived latency, KV-cache to avoid recomputation, and prompt caching for shared system prompts."

### Common Questions

- "Walk me through the serving architecture for this system."
- "How would you reduce the latency of this model from 200ms to 50ms?"
- "What happens when the model service goes down?"
- "How would you serve multiple model versions simultaneously?"
- "How do you handle feature retrieval at serving time?"
- "Design the serving system for an LLM-based chatbot."

### Red Flags to Avoid

- Designing for accuracy only and ignoring latency budgets.
- Not discussing what happens when the model service fails.
- Forgetting about feature serving infrastructure (the hidden bottleneck).
- Not mentioning caching — it's almost always relevant.
- Ignoring cost as a serving constraint.
- Treating LLM serving like traditional ML serving without acknowledging KV-cache, streaming, and token economics.
