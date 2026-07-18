---
title: "Latency Optimization"
tags:
  - ml-system-design
  - model-serving
  - latency
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Latency Optimization

## TL;DR

Latency optimization reduces the time from request to response. The four core techniques — **quantization**, **distillation**, **caching**, and **dynamic batching** — attack different parts of the latency budget. A production system typically combines all four.

???+ eli5 "🧸 Explain Like I'm 5"
    Latency optimization makes model predictions faster without sacrificing too much accuracy. Quantization uses 8-bit numbers instead of 32-bit (less precise, but 4× smaller and faster). Distillation trains a tiny student model to mimic a large teacher (smaller model, similar quality). Caching stores common predictions so the model doesn't run at all. Batching groups multiple requests together so the GPU processes them in one pass. Real systems combine all four to hit sub-50ms budgets.

## Intuition

Imagine you're a chef in a busy restaurant. **Quantization** is using a cleaver instead of a scalpel — slightly less precise, but much faster. **Distillation** is training a sous-chef who learns your recipes but works faster. **Caching** is pre-making sauces you know you'll need. **Batching** is cooking multiple orders of the same dish simultaneously instead of one at a time.

Each technique has a cost: quantization may reduce accuracy, distillation requires training effort, caching adds memory and staleness, batching adds wait time. The art is combining them to hit your latency target with minimal accuracy loss.

## How It Works

```mermaid
sequenceDiagram
    participant C as Client
    participant P as Proxy Cache
    participant Q as Quantized Model
    participant D as Distilled Model

    C->>P: Request
    alt Cache hit
        P-->>C: Cached result
    else Cache miss
        P->>Q: Fast inference
        Q->>Q: INT8 compute
        alt Needs accuracy
            Q->>D: Fallback
            D-->>P: High-quality
        end
        P-->>C: Response
    end
```

### Quantization

Reduce the precision of model weights from 32-bit floats (FP32) to 16-bit (FP16), 8-bit integers (INT8), or even 4-bit. Lower precision means less memory, fewer bytes to move, and faster arithmetic.

- **Post-training quantization (PTQ)**: Convert weights after training. Simple, may lose 1–3% accuracy.
- **Quantization-aware training (QAT)**: Simulate quantization during training. Better accuracy preservation, higher training cost.
- **Mixed precision**: Use FP16 for most layers, FP32 for sensitive layers (e.g., attention softmax). Best of both worlds.

Speedup is hardware-dependent: INT8 on a modern GPU gives ~2–4x throughput improvement. On CPUs with VNNI instructions, INT8 can be 3–8x faster.

### Knowledge Distillation

Train a smaller "student" model to mimic a larger "teacher" model's outputs. The student learns from the teacher's soft probability distributions (dark knowledge), not just hard labels.

- **Teacher**: Large, accurate, slow (e.g., BERT-large)
- **Student**: Small, fast, slightly less accurate (e.g., DistilBERT)
- **Loss**: `L = α × CE(student, labels) + (1-α) × KL(teacher_logits/T, student_logits/T)`

DistilBERT retains 97% of BERT's accuracy while being 60% faster and 40% smaller. The temperature parameter T softens the probability distribution, revealing more information about the teacher's uncertainty.

### Caching

Store and reuse predictions for identical or semantically similar inputs.

- **Exact match cache**: Hash the input, return cached prediction if hit. Simple, bounded by input diversity.
- **Semantic cache**: Use an embedding model to find similar past inputs (e.g., cosine similarity > 0.95). Handles paraphrases and minor input variations.
- **Feature-level cache**: Cache intermediate representations (embeddings) rather than final predictions.

Cache hit rate determines effectiveness. A 90% hit rate means only 10% of requests hit the model.

### Dynamic Batching

Collect individual requests into a batch over a short time window, run inference once on the batch, then split and return results.

- **Max-batch-size**: Process when batch reaches N requests
- **Max-wait-time**: Process after T milliseconds even if batch is small
- **Trade-off**: Larger batches → higher throughput but higher per-request latency (waiting for batch to fill)

GPU inference is bandwidth-bound for small batches; batching amortizes kernel launch and memory transfer overhead across many requests.

## Key Equations

**Quantization range mapping** (affine quantization):

```text
q = round(x / scale + zero_point)
x_dequant = (q - zero_point) × scale
scale = (x_max - x_min) / (q_max - q_min)
```

**Distillation loss**:

```text
L_total = α × L_CE(y_student, y_true) + (1 - α) × T² × L_KL(softmax(z_teacher/T), softmax(z_student/T))
```

T² scaling ensures gradient magnitudes remain stable as temperature increases.

**Cache effective latency**:

```text
T_avg = hit_rate × T_cache + (1 - hit_rate) × T_model
```

If T_cache = 1 ms, T_model = 50 ms, and hit_rate = 0.8: T_avg = 10.8 ms.

**Dynamic batching throughput**:

```text
QPS = batch_size / (T_wait + T_inference(batch_size))
```

Optimal batch size maximizes QPS while keeping T_wait + T_inference below your latency SLA.

## Code Implementation

### INT8 Post-Training Quantization (ONNX)

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    model_input="model_fp32.onnx",
    model_output="model_int8.onnx",
    weight_type=QuantType.QInt8,
)
```

### Quantization-Aware Training (PyTorch)

```python
import torch.quantization as quant

model = MyModel()
model.train()

# Insert fake quantization nodes
model.qconfig = quant.get_default_qat_qconfig("fbgemm")
model_prepared = quant.prepare_qat(model)

# Train as usual (quantization simulated during forward pass)
for epoch in range(num_epochs):
    for x, y in train_loader:
        loss = criterion(model_prepared(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

# Convert to quantized model
model.eval()
model_quantized = quant.convert(model_prepared)
```

### Knowledge Distillation

```python
import torch
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.7):
    soft_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    soft_student = F.log_softmax(student_logits / temperature, dim=-1)
    kd_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)
    ce_loss = F.cross_entropy(student_logits, labels)
    return alpha * kd_loss + (1 - alpha) * ce_loss

# Training loop
teacher.eval()
for x, y in train_loader:
    with torch.no_grad():
        teacher_logits = teacher(x)
    student_logits = student(x)
    loss = distillation_loss(student_logits, teacher_logits, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

### Semantic Caching

```python
import hashlib
import numpy as np
from sentence_transformers import SentenceTransformer

class SemanticCache:
    def __init__(self, model_name="all-MiniLM-L6-v2", threshold=0.95):
        self.encoder = SentenceTransformer(model_name)
        self.threshold = threshold
        self.entries = []  # (embedding, prediction)

    def get(self, text: str):
        query_emb = self.encoder.encode(text)
        for emb, pred in self.entries:
            sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb))
            if sim >= self.threshold:
                return pred
        return None

    def put(self, text: str, prediction):
        emb = self.encoder.encode(text)
        self.entries.append((emb, prediction))
```

### Dynamic Batching (Triton-style)

```python
import asyncio
import time

class DynamicBatcher:
    def __init__(self, model_fn, max_batch_size=32, max_wait_ms=10):
        self.model_fn = model_fn
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.queue = []  # (input, future)
        self._lock = asyncio.Lock()

    async def predict(self, x):
        future = asyncio.get_event_loop().create_future()
        async with self._lock:
            self.queue.append((x, future))
            if len(self.queue) >= self.max_batch_size:
                await self._flush()
        await asyncio.sleep(self.max_wait_ms / 1000)
        async with self._lock:
            if self.queue:
                await self._flush()
        return await future

    async def _flush(self):
        batch = list(self.queue)
        self.queue.clear()
        inputs = [item[0] for item in batch]
        results = self.model_fn(inputs)
        for (_, future), result in zip(batch, results):
            future.set_result(result)
```

## Interview Angle

Interviewers test whether you understand the **latency budget**. A good answer decomposes total latency into components and identifies the bottleneck.

**Framework:**
1. **Measure first**: Profile to find where time is spent (inference vs. serialization vs. network).
2. **Match technique to bottleneck**: Slow inference? Quantization/distillation. High QPS with repeated inputs? Caching. Underutilized GPU? Batching.
3. **Quantify trade-offs**: "INT8 quantization gives 3x speedup with 1.5% accuracy drop on our eval set."
4. **Combine techniques**: "We use distilled model + INT8 + dynamic batching to hit 15ms p99."

**Red flags:**
- Jumping to optimization without measuring
- Not knowing hardware implications (GPU vs. CPU vs. edge)
- Ignoring accuracy impact of optimizations

## Common Follow-Up Questions

1. **"What if quantization drops accuracy too much?"**

   Mixed precision (FP16 for most, FP32 for sensitive layers), QAT instead of PTQ, or per-channel quantization. Also: is the accuracy drop on your production distribution or just benchmarks?

2. **"How do you pick the right cache hit rate threshold?"**

   Start with semantic similarity threshold = 0.98 (conservative), measure hit rate and accuracy of cached predictions on a validation set, then relax. Below 0.9 similarity, cached predictions may be wrong.

3. **"When does batching hurt?"**

   When latency SLA is tight (e.g., <10ms p99), the wait time to fill a batch may consume your entire budget. Also: highly variable input sizes cause padding waste.

4. **"Distillation vs. pruning vs. quantization?"**

   Distillation requires a teacher and training data. Pruning removes weights (structured pruning gives real speedup). Quantization reduces precision. They're orthogonal — combine all three for maximum compression.

5. **"How do you handle cache invalidation?"**

   For exact cache: TTL-based or model-version-keyed. For semantic cache: rebuild embeddings when model changes. Cache alongside the model version to avoid stale predictions.

## Common Mistakes

- **Optimizing before profiling.** Measure where latency actually comes from before applying fixes.
- **Using cosine similarity with wrong embedding model.** Generic embeddings (e.g., OpenAI ada) may not capture domain similarity; fine-tune or use domain-specific models.
- **Setting max-wait-time too high in dynamic batching.** You'll get great throughput but angry users waiting 200ms for their "real-time" prediction.
- **Ignoring quantization calibration data.** PTQ requires representative calibration data; using random data gives terrible accuracy.
- **Caching without monitoring hit rate.** A cache with 5% hit rate is just wasted memory.

## Connections

- **Serving Architectures**: Quantization and distillation make serverless viable by reducing cold start and model load time. Caching works across all architectures.
- **Model Monitoring**: Quantized models may drift differently; cache hit rates are a monitoring signal. Distilled models may fail on edge cases the teacher handled.
- **A/B Testing**: Test optimized vs. original model to quantify real-world accuracy impact before full rollout.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the effective latency formula when using caching and what does a 90% hit rate achieve?", "options": ["T_avg = T_model for all requests", "T_avg = hit_rate × T_cache + (1 - hit_rate) × T_model — with 90% hit rate, 1ms cache and 50ms model gives 5.9ms average", "Caching doesn&#39;t affect latency", "T_avg = T_cache always"], "correct": 1, "explanation": "With T_cache=1ms, T_model=50ms, and hit_rate=0.9: T_avg = 0.9×1 + 0.1×50 = 5.9ms. A 90% cache hit rate reduces average latency from 50ms to under 6ms — a 8.5x improvement. Cache hit rate is the single most impactful optimization for repeated inputs."}, {"question": "What is the distillation loss formula combining hard labels and soft teacher knowledge?", "options": ["L = cross_entropy only", "L = α × CE(student, labels) + (1-α) × T² × KL(teacher_logits/T, student_logits/T)", "L = MSE between teacher and student outputs", "L = KL divergence only"], "correct": 1, "explanation": "The distillation loss combines: (1) standard cross-entropy with true labels, and (2) KL divergence between teacher and student soft distributions at temperature T. The T² scaling ensures gradient magnitudes remain stable. DistilBERT retains 97% of BERT&#39;s accuracy using this approach."}, {"question": "When should you use mixed precision (FP16/FP32) instead of full INT8 quantization?", "options": ["Always use INT8 for maximum speed", "When INT8 quantization drops accuracy too much — use FP16 for most layers and FP32 for sensitive layers like attention softmax", "Never use mixed precision", "Only for training, never for inference"], "correct": 1, "explanation": "Mixed precision uses FP16 for most computations (2x speedup, negligible accuracy loss) and FP32 for sensitive layers (attention softmax, loss computation). This is the best of both worlds when full INT8 quantization causes unacceptable accuracy degradation."}, {"question": "What is semantic caching and when is it better than exact-match caching?", "options": ["Semantic caching stores larger results", "Semantic caching uses embedding similarity to find similar past inputs (e.g., cosine > 0.95), handling paraphrases and minor variations that exact-match caching misses", "Semantic caching is always slower", "They are the same thing"], "correct": 1, "explanation": "Exact-match caching only hits on identical inputs. Semantic caching encodes inputs into embeddings and returns cached predictions for semantically similar inputs (cosine similarity > threshold). This handles paraphrases: \\\"return policy\\\" and \\\"what is your return policy\\\" match semantically."}, {"question": "What is the trade-off in dynamic batching between batch size and per-request latency?", "options": ["Larger batches always reduce latency", "Larger batches improve throughput but increase per-request latency (waiting for batch to fill) — optimal batch size maximizes QPS while staying within latency SLA", "Smaller batches always reduce latency", "Batch size doesn&#39;t affect latency"], "correct": 1, "explanation": "Dynamic batching collects requests over a time window (max-wait-time) or until batch reaches max-batch-size. Larger batches amortize GPU overhead (higher throughput) but each request waits longer for the batch to fill. The optimal batch size maximizes QPS within your latency SLA."}]'></div>

<div class="flashcard-deck" data-deck-id="latency-optimization" data-cards='[{"front": "What is the effective latency formula when using caching?", "back": "T_avg = hit_rate x T_cache + (1 - hit_rate) x T_model \u2014 with 90% hit rate, 1ms cache and 50ms model gives 5.9ms average."}, {"front": "What is the distillation loss formula combining hard labels and soft teacher knowledge?", "back": "L = a x CE(student, labels) + (1-a) x T^2 x KL(teacher_logits/T, student_logits/T)."}, {"front": "When should you use mixed precision instead of full INT8 quantization?", "back": "When INT8 quantization drops accuracy too much \u2014 use FP16 for most layers and FP32 for sensitive layers like attention softmax."}, {"front": "What is semantic caching and when is it better than exact match caching?", "back": "Semantic caching uses embedding similarity to find similar past inputs, handling paraphrases and minor input variations that exact match would miss."}, {"front": "What are the four core latency optimization techniques?", "back": "Quantization, knowledge distillation, caching, and dynamic batching."}, {"front": "When does dynamic batching hurt performance?", "back": "When latency SLA is very tight (under 10ms), the wait time to fill a batch may consume the entire budget."}]'></div>
