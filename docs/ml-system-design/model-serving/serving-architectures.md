# Serving Architectures

## TL;DR

Serving architecture defines how model predictions reach users. The three core patterns — **batch**, **real-time (online)**, and **serverless** — trade off latency, cost, and operational complexity. Choose based on whether your application needs answers in milliseconds, minutes, or hours.

## Intuition

Think of a restaurant kitchen. **Batch serving** is catering — you prepare hundreds of meals ahead of time and deliver them on schedule. **Real-time serving** is a live kitchen — every order triggers cooking from scratch. **Serverless** is a ghost kitchen that spins up only when an order arrives and shuts down when there's none.

No architecture is universally best. A fraud detection model must score every transaction in real-time. A nightly recommendation engine can afford batch. A low-traffic internal tool can tolerate serverless cold starts.

## How It Works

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

```
T_total = T_network + T_deserialize + T_inference + T_serialize + T_network
```

**Cost model** for choosing architecture:

```
Cost_batch = (compute_hours × cost_per_hour) / predictions_per_run
Cost_realtime = instances × cost_per_instance_hour / QPS
Cost_serverless = invocations × cost_per_invocation + cold_start_penalty
```

**Batch staleness**:

```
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

1. **"What if traffic spikes 10x suddenly?"** — Auto-scaling with warm pools; request queuing with backpressure; circuit breakers to shed load gracefully.

2. **"How do you handle model updates?"** — Blue-green deployment (swap traffic atomically), canary deployment (route 5% to new model), shadow mode (new model receives traffic but responses aren't served).

3. **"What's the difference between TF Serving and Triton?"** — TF Serving is TensorFlow-specific. Triton (NVIDIA) is framework-agnostic (TF, PyTorch, ONNX, TensorRT) and supports dynamic batching across concurrent requests on GPU.

4. **"How do you reduce cold start in serverless?"** — Keep-alive pings, provisioned concurrency (Lambda), smaller model artifacts, SnapStart (Java), or switch to always-on containers if cold starts violate SLA.

5. **"When would you use a feature store?"** — When features are expensive to compute and shared across models. A feature store (Feast, Tecton) pre-computes features in batch and serves them online, bridging batch and real-time.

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
