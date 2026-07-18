---
title: "Serving Architectures"
tags:
  - ml-system-design
  - model-serving
  - architecture
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Serving Architectures

## TL;DR

Serving architecture defines how model predictions reach users. The three core patterns — **batch**, **real-time (online)**, and **serverless** — trade off latency, cost, and operational complexity. Choose based on whether your application needs answers in milliseconds, minutes, or hours.

???+ eli5 "🧸 Explain Like I'm 5"
    Serving architecture is about when and how your model runs predictions. Batch serving pre-computes predictions overnight for every user (cheap, but stale). Real-time serving runs the model the instant a user makes a request (fresh, but expensive and needs constant infra). Streaming serving processes events as they arrive — a middle ground. Most systems use a mix: batch for personalized homepages (precomputed), real-time for search (query-dependent), streaming for fraud (must act instantly).

## Intuition

Think of a restaurant kitchen. **Batch serving** is catering — you prepare hundreds of meals ahead of time and deliver them on schedule. **Real-time serving** is a live kitchen — every order triggers cooking from scratch. **Serverless** is a ghost kitchen that spins up only when an order arrives and shuts down when there's none.

No architecture is universally best. A fraud detection model must score every transaction in real-time. A nightly recommendation engine can afford batch. A low-traffic internal tool can tolerate serverless cold starts.

## How It Works

```mermaid
sequenceDiagram
    participant C as Client
    participant LB as Load Balancer
    participant MS as Model Server
    participant FS as Feature Store
    participant M as Model

    C->>LB: Prediction request
    LB->>MS: Route to replica
    MS->>FS: Fetch features
    FS-->>MS: Feature vector
    MS->>M: Run inference
    M-->>MS: Prediction
    MS-->>C: Response
```

### Batch Serving

Predictions are pre-computed on a schedule (e.g., hourly, daily) and stored in a lookup table or feature store. At request time, the application reads the pre-computed result.

- **Pipeline**: Data lake → Batch job (Spark, Airflow) → Prediction store → Application reads
- **Latency**: Milliseconds at read time (but predictions are stale)
- **Throughput**: Millions of predictions per batch run
- **Use cases**: Recommendations, content ranking, propensity scoring

### Real-Time (Online) Serving

Each request triggers model inference synchronously. A model server loads the model into memory and exposes an HTTP/gRPC endpoint.

- **Pipeline**: Client → Load balancer → Model server (TF Serving, TorchServe, Triton) → Response
- **Latency**: 10–200 ms per request
- **Throughput**: Thousands of QPS per instance
- **Use cases**: Fraud detection, search ranking, ad bidding, autonomous driving

Key components:
- **Model server**: Loads model artifacts, manages batching, handles versioning
- **Load balancer**: Distributes traffic across replicas
- **Auto-scaler**: Adjusts replica count based on traffic (CPU/GPU utilization, queue depth)

### Serverless Serving

The cloud provider manages infrastructure entirely. Functions spin up on demand, run inference, and shut down.

- **Pipeline**: Client → API Gateway → Lambda/Cloud Function → Model (loaded from S3 or container registry) → Response
- **Latency**: 50–500 ms (cold start penalty of 1–10s for first request)
- **Throughput**: Scales to zero; burst-friendly
- **Use cases**: Low-traffic APIs, prototypes, event-driven pipelines

## Key Equations

**Latency decomposition** for real-time serving:

```text
T_total = T_network + T_deserialize + T_inference + T_serialize + T_network
```

**Cost model** for choosing architecture:

```text
Cost_batch = (compute_hours × cost_per_hour) / predictions_per_run
Cost_realtime = instances × cost_per_instance_hour / QPS
Cost_serverless = invocations × cost_per_invocation + cold_start_penalty
```

**Batch staleness**:

```text
staleness = current_time - batch_completion_time
```

If staleness exceeds your SLA tolerance, batch is not viable.

## Code Implementation

### FastAPI Real-Time Server

```python
import time
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import onnxruntime as ort

app = FastAPI()

# Load model once at startup
session = ort.InferenceSession("model.onnx")
input_name = session.get_inputs()[0].name

class PredictRequest(BaseModel):
    features: list[float]

class PredictResponse(BaseModel):
    prediction: float
    latency_ms: float

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.perf_counter()
    arr = np.array([req.features], dtype=np.float32)
    result = session.run(None, {input_name: arr})[0][0]
    latency = (time.perf_counter() - start) * 1000
    return PredictResponse(prediction=float(result), latency_ms=round(latency, 2))
```

### Batch Prediction Pipeline

```python
import pandas as pd
import joblib

model = joblib.load("model.joblib")

def run_batch(input_path: str, output_path: str):
    df = pd.read_parquet(input_path)
    predictions = model.predict(df[feature_columns])
    df["prediction"] = predictions
    df["scored_at"] = pd.Timestamp.now()
    df.to_parquet(output_path, index=False)
```

### Serverless with AWS Lambda

```python
import json
import boto3
import numpy as np

s3 = boto3.client("s3")
model = None  # loaded on cold start

def load_model():
    import onnxruntime as ort
    s3.download_file("my-bucket", "model.onnx", "/tmp/model.onnx")
    return ort.InferenceSession("/tmp/model.onnx")

def handler(event, context):
    global model
    if model is None:
        model = load_model()
    features = json.loads(event["body"])["features"]
    arr = np.array([features], dtype=np.float32)
    input_name = model.get_inputs()[0].name
    result = model.run(None, {input_name: arr})[0][0]
    return {"statusCode": 200, "body": json.dumps({"prediction": float(result)})}
```

## Interview Angle

Interviewers ask: **"How would you serve this model in production?"** They want to see you reason about trade-offs, not just name a tool.

**Framework for answering:**
1. **Latency requirement**: Does the user wait? → Real-time. Can predictions be pre-computed? → Batch.
2. **Traffic pattern**: Steady high traffic → Real-time with auto-scaling. Spiky or low → Serverless.
3. **Staleness tolerance**: How stale can predictions be before they're useless?
4. **Team maturity**: Serverless is lowest ops burden; real-time requires monitoring, scaling, failover.

**Red flags interviewers watch for:**
- Defaulting to real-time without justifying latency needs
- Ignoring cold start in serverless
- Not mentioning model versioning or rollback
- Confusing batch training with batch serving

## Common Follow-Up Questions

1. **"What if traffic spikes 10x suddenly?"**

   Auto-scaling with warm pools; request queuing with backpressure; circuit breakers to shed load gracefully.

2. **"How do you handle model updates?"**

   Blue-green deployment (swap traffic atomically), canary deployment (route 5% to new model), shadow mode (new model receives traffic but responses aren't served).

3. **"What's the difference between TF Serving and Triton?"**

   TF Serving is TensorFlow-specific. Triton (NVIDIA) is framework-agnostic (TF, PyTorch, ONNX, TensorRT) and supports dynamic batching across concurrent requests on GPU.

4. **"How do you reduce cold start in serverless?"**

   Keep-alive pings, provisioned concurrency (Lambda), smaller model artifacts, SnapStart (Java), or switch to always-on containers if cold starts violate SLA.

5. **"When would you use a feature store?"**

   When features are expensive to compute and shared across models. A feature store (Feast, Tecton) pre-computes features in batch and serves them online, bridging batch and real-time.

## Common Mistakes

- **Over-engineering with real-time when batch suffices.** If predictions are consumed in a daily report, don't build a serving infrastructure.
- **Ignoring serialization overhead.** Protobuf/gRPC is 2–5x faster than JSON for high-QPS services.
- **No health checks or graceful shutdown.** Model servers must report readiness and drain connections during deploys.
- **Coupling model code to serving code.** Model artifacts should be versioned independently from the serving container.
- **Skipping shadow testing.** Always shadow-test a new model before routing production traffic to it.

## Connections

- **Latency Optimization**: Serving architecture sets the constraints; optimization techniques (quantization, batching) operate within them.
- **A/B Testing**: Real-time serving enables traffic splitting; batch serving makes A/B harder since predictions are pre-computed.
- **Model Monitoring**: Architecture determines what you can monitor — real-time gives you per-request logging; batch gives you per-run metrics.
- **Feature Engineering**: Feature stores are the bridge between batch-computed features and real-time serving.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key trade-off between batch, real-time, and serverless serving architectures?", "options": ["There is no trade-off — they are interchangeable", "Batch is cheapest but stale; real-time is fastest but most expensive; serverless scales to zero but has cold start latency", "Real-time is always the best choice", "Serverless is always the cheapest"], "correct": 1, "explanation": "Batch pre-computes predictions (milliseconds read, but stale). Real-time scores each request (10-200ms, expensive infrastructure). Serverless spins up on demand (50-500ms, cold start penalty of 1-10s). Choose based on latency requirements, traffic patterns, and staleness tolerance."}, {"question": "What is the latency decomposition formula for real-time serving?", "options": ["T = model inference time only", "T_total = T_network + T_deserialize + T_inference + T_serialize + T_network", "T = database query time + model time", "T = request size × model complexity"], "correct": 1, "explanation": "Total latency includes: network round-trip (both directions), deserialization of the request, model inference, and serialization of the response. Inference is often only 50-70% of total latency — serialization and network can dominate, especially with JSON over HTTP."}, {"question": "When should you choose serverless over always-on containers?", "options": ["Always use serverless for cost savings", "When traffic is spiky or low, cold start latency (1-10s) is acceptable, and you want zero operational overhead", "Always use containers for reliability", "Serverless is never appropriate for ML serving"], "correct": 1, "explanation": "Serverless is ideal for: low-traffic APIs (scales to zero), spiky traffic (burst-friendly), and prototyping (minimal setup). Avoid serverless when cold start violates SLA (real-time fraud detection), traffic is steady high (always-on is cheaper), or you need GPU inference."}, {"question": "What is the difference between blue-green and canary deployment for model updates?", "options": ["They are the same thing", "Blue-green swaps traffic atomically between two identical environments; canary routes a small percentage (1-5%) to the new model first and gradually increases", "Blue-green is always safer", "Canary is always faster"], "correct": 1, "explanation": "Blue-green runs both versions simultaneously and switches traffic atomically — instant rollback. Canary routes 1-5% of traffic to the new model, monitors metrics, then gradually increases (5% → 20% → 50% → 100%). Canary limits blast radius; blue-green enables instant rollback."}, {"question": "Why should model artifacts be versioned independently from the serving container?", "options": ["It&#39;s not necessary", "Decoupling enables deploying new model versions without rebuilding containers, and swapping serving infrastructure without changing models — independent evolution reduces deployment risk", "It saves storage space", "Containers don&#39;t support versioning"], "correct": 1, "explanation": "When model and container are coupled, every model update requires a new container build and deployment. Decoupling means: new model version = update the artifact reference in the config; new serving framework = rebuild container with same model. This reduces deployment risk and speeds up iteration."}]'></div>

<div class="flashcard-deck" data-deck-id="serving-architectures" data-cards='[{"front": "What is the key trade-off between batch, real-time, and serverless serving architectures?", "back": "Batch is cheapest but stale; real-time is fastest but most expensive; serverless scales to zero but has cold start latency."}, {"front": "What is the latency decomposition formula for real-time serving?", "back": "T_total = T_network + T_deserialize + T_inference + T_serialize + T_network."}, {"front": "When should you choose serverless over always-on containers?", "back": "When traffic is spiky or low, cold start latency (1-10s) is acceptable, and you want zero operational overhead."}, {"front": "What is batch staleness and how do you measure it?", "back": "Staleness = current_time - batch_completion_time. If staleness exceeds SLA tolerance, batch serving is not viable."}, {"front": "What are the three core serving architecture patterns?", "back": "Batch serving (pre-computed), real-time/online serving (request triggers inference), and serverless serving (on-demand)."}, {"front": "What is the cost model for choosing between batch, real-time, and serverless?", "back": "Cost_batch depends on compute hours per prediction; Cost_realtime depends on instances per QPS; Cost_serverless depends on invocations plus cold start penalty."}]'></div>
