---
title: Edge and On-Device ML
tags:
  - ml-system-design
  - infrastructure
  - edge-ml
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Edge and On-Device ML

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Data Quality Systems](data-quality-systems.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Edge ML runs the model on the device itself — your phone, a security camera, a car — instead of sending data to a cloud server. This makes it faster (no round-trip), more private (your photo never leaves your phone), and usable offline. The engineering challenge is that edge devices have tiny amounts of memory and compute compared to a server, so the model must be heavily compressed — often 10–100× smaller — while still being accurate enough to be useful.

## Why Edge ML

Running ML models on-device rather than in the cloud offers three fundamental advantages:

| Advantage | Description | Example |
|-----------|-------------|---------|
| **Latency** | No network round-trip, sub-10ms inference | Real-time camera effects |
| **Privacy** | Data never leaves the device | On-device voice assistant |
| **Offline** | Works without connectivity | Navigation, translation |

> Edge ML trades model complexity for speed, privacy, and availability.

---

## Model Compression

Large cloud models must be compressed to fit on-device constraints (memory, compute, power).

### Quantization

Reduce numerical precision from FP32 to INT8 or INT4:

| Precision | Size Reduction | Speed Improvement | Accuracy Impact |
|-----------|---------------|-------------------|-----------------|
| **FP32** | 1x (baseline) | 1x | None |
| **FP16** | 2x | 2x | Negligible |
| **INT8** | 4x | 2-4x | 1-2% drop |
| **INT4** | 8x | 3-5x | 2-5% drop |

### Quantization Methods

| Method | Description | Quality |
|--------|-------------|---------|
| **Post-training (PTQ)** | Quantize after training, calibrate on data | Good for INT8 |
| **Quantization-aware training (QAT)** | Simulate quantization during training | Better for INT4 |
| **GPTQ** | Layer-wise quantization for LLMs | Best for INT4 LLMs |
| **AWQ** | Activation-aware weight quantization | Best quality for INT4 |

### Pruning

Remove unnecessary weights or structures:

| Method | Description | Compression |
|--------|-------------|-------------|
| **Unstructured pruning** | Zero out individual weights | 2-5x (requires sparse hardware) |
| **Structured pruning** | Remove entire channels/layers | 2-4x (hardware-friendly) |
| **Movement pruning** | Prune based on weight trajectory during training | Better accuracy retention |

### Knowledge Distillation

Train a smaller "student" model to mimic a larger "teacher" model:

```mermaid
graph TB
    TEACHER[Large Teacher Model<br/>95% accuracy] --> SOFT[Soft Predictions<br/>probability distribution]
    HARD[Ground Truth Labels] --> STUDENT[Small Student Model]
    SOFT --> STUDENT
    STUDENT --> OUTPUT[Student Output<br/>92% accuracy<br/>10x smaller]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Distillation Type | Description | Example |
|-------------------|-------------|---------|
| **Logit distillation** | Match output probabilities | BERT → DistilBERT |
| **Feature distillation** | Match intermediate representations | ResNet-50 → MobileNet |
| **Self-distillation** | Model teaches itself | Born-again networks |

### Neural Architecture Search (NAS)

Automatically find efficient architectures for edge:

| Method | Search Space | Cost |
|--------|-------------|------|
| **DARTS** | Differentiable architecture | GPU hours |
| **Once-for-All (OFA)** | Train once, extract many architectures | Single training run |
| **Hardware-aware NAS** | Optimize for specific device | Device-specific |

---

## Deployment Formats

| Format | Platform | Framework | Key Feature |
|--------|----------|-----------|-------------|
| **TFLite** | Android, IoT | TensorFlow | Wide hardware support |
| **Core ML** | iOS, macOS | Apple | Apple Neural Engine integration |
| **ONNX Runtime Mobile** | Cross-platform | Any (via ONNX) | Framework-agnostic |
| **GGUF** | Desktop, server | llama.cpp | CPU-optimized LLM inference |
| **ExecuTorch** | Mobile, edge | PyTorch | PyTorch-native |
| **MediaPipe** | Mobile, web | Google | Pre-built ML pipelines |

### TFLite

The most widely deployed edge ML format. Convert and quantize with TensorFlow Lite:

```python
converter = tf.lite.TFLiteConverter.from_saved_model("saved_model/")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_model = converter.convert()
```

### Core ML

Apple's on-device ML format with Neural Engine support:

```python
import coremltools as ct

model = ct.convert(
    pytorch_model,
    inputs=[ct.ImageType(shape=(1, 3, 224, 224))],
    compute_units=ct.ComputeUnit.ALL,
)
model.save("Model.mlpackage")
```

### GGUF

The standard for on-device LLM inference. Quantize LLMs to GGUF format with multiple quantization levels (Q4_K_M, Q5_K_M, etc.) optimized for CPU inference via llama.cpp.

---

## On-Device Training

### Federated Learning on Mobile

```mermaid
graph TB
    SERVER[Cloud Server] -->|download model| PHONE1[Phone 1]
    SERVER -->|download model| PHONE2[Phone 2]
    SERVER -->|download model| PHONE3[Phone 3]

    PHONE1 -->|local training| UPDATE1[Local Update]
    PHONE2 -->|local training| UPDATE2[Local Update]
    PHONE3 -->|local training| UPDATE3[Local Update]

    UPDATE1 -->|upload gradients| SERVER
    UPDATE2 -->|upload gradients| SERVER
    UPDATE3 -->|upload gradients| SERVER

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Challenge | Solution |
|-----------|----------|
| **Limited compute** | Train on-device during charging/idle |
| **Non-IID data** | Personalized federated learning |
| **Communication** | Gradient compression, sparsification |
| **Privacy** | Differential privacy, secure aggregation |

### On-Device Personalization

Adapt models to individual users without sending data to the cloud:

| Approach | Description | Example |
|----------|-------------|---------|
| **Fine-tune last layer** | Update only final classification layer | Keyboard predictions |
| **Adapter layers** | Add small trainable modules | Personalized voice |
| **Retrieval augmentation** | Build personal knowledge base | Smart reply |
| **Prompt tuning** | Learn user-specific prompts | LLM personalization |

---

## Hardware

### Mobile NPUs (Neural Processing Units)

| Chip | Vendor | Performance | Devices |
|------|--------|-------------|---------|
| **Apple Neural Engine** | Apple | 15.8 TOPS (A17 Pro) | iPhone, iPad, Mac |
| **Qualcomm AI Engine** | Qualcomm | 45 TOPS (Snapdragon 8 Gen 3) | Android flagships |
| **Google Tensor** | Google | 8 TOPS (Tensor G3) | Pixel phones |
| **Samsung Exynos NPU** | Samsung | 14.7 TOPS (Exynos 2400) | Galaxy phones |
| **MediaTek APU** | MediaTek | 46 TOPS (Dimensity 9300) | Mid-range phones |

### Edge TPUs and Accelerators

| Device | Performance | Power | Use Case |
|--------|-------------|-------|----------|
| **Google Coral Edge TPU** | 4 TOPS | 2W | IoT, embedded |
| **Intel Movidius** | 4 TOPS | 1W | Drones, cameras |
| **NVIDIA Jetson Orin** | 275 TOPS | 15-60W | Robotics, autonomous |
| **Hailo-8** | 26 TOPS | 2.5W | Video analytics |

---

## Model Updates

### Over-the-Air (OTA) Delivery

| Strategy | Description | Risk |
|----------|-------------|------|
| **Full model replacement** | Download entire new model | Large download, rollback hard |
| **Delta updates** | Download only changes | Smaller download, complex |
| **Layer updates** | Update specific layers | Medium download, targeted |
| **Adapter updates** | Download new adapter weights | Tiny download, base model unchanged |

### A/B Testing on Device

```mermaid
graph TB
    CONFIG[Config Server] -->|assign| D1[Device Group A<br/>Model v1]
    CONFIG -->|assign| D2[Device Group B<br/>Model v2]

    D1 -->|metrics| COLLECT[Metrics Collection]
    D2 -->|metrics| COLLECT

    COLLECT --> ANALYZE[Analysis]
    ANALYZE --> DECIDE{Winner?}
    DECIDE -->|v2| ROLLOUT[Rollout v2 to all]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Challenges: devices may be offline, metrics arrive delayed, and you cannot instantly switch models on all devices.

---

## Apple Intelligence

Apple's approach to on-device and cloud AI:

### On-Device LLMs

| Component | Description |
|-----------|-------------|
| **Foundation model** | ~3B parameter model on-device |
| **Adapters** | Task-specific fine-tuned layers |
| **Semantic index** | On-device knowledge of user data |
| **Intent system** | Routes requests to appropriate model/tool |

### Private Cloud Compute

For requests too complex for on-device models:

```mermaid
graph LR
    DEVICE[Device] -->|encrypted request| PCC[Private Cloud Compute]
    PCC -->|process| MODEL[Larger Model]
    MODEL -->|encrypted response| DEVICE
    PCC -.->|no data retention| AUDIT[Audit Log]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Property | Implementation |
|----------|---------------|
| **No data retention** | Request processed, then deleted |
| **Stateless** | No persistent storage on server |
| **Verifiable** | Publicly auditable code |
| **Cryptographic attestation** | Device verifies server integrity |

---

## Power and Memory Constraints

### Power Budget

| Device | Power Budget | Implication |
|--------|-------------|-------------|
| **Smartphone** | 1-3W sustained | Must use NPU, cannot sustain GPU |
| **Smartwatch** | 100-500mW | Ultra-lightweight models only |
| **IoT sensor** | 10-100mW | MCU-class, tiny models |
| **Edge server** | 50-200W | Can run larger models |

### Memory Constraints

| Device | Available RAM | Model Size Limit |
|--------|--------------|-----------------|
| **Smartphone** | 6-12 GB (shared) | ~1-2 GB for model |
| **Smartwatch** | 1-2 GB (shared) | ~50-100 MB |
| **IoT device** | 256 MB - 1 GB | ~10-50 MB |
| **Jetson Orin** | 8-64 GB (dedicated) | ~4-30 GB |

### Optimization Strategies

| Strategy | Memory Savings | Latency Impact |
|----------|---------------|----------------|
| **Weight sharing** | 2-4x | Slight increase |
| **Activation checkpointing** | 50% | Recomputation cost |
| **Streaming inference** | Constant memory | Slight increase |

---

## Interview Angle

Edge ML comes up when discussing **latency-sensitive applications**, **privacy-preserving ML**, or **mobile ML systems**. Key talking points:

- **Why**: Latency (< 10ms), privacy (data stays on device), offline capability.
- **Compression**: Quantization (INT8/INT4), pruning, distillation — trade accuracy for size/speed.
- **Formats**: TFLite for Android, Core ML for Apple, ONNX for cross-platform, GGUF for on-device LLMs.
- **Hardware**: Apple Neural Engine, Qualcomm AI Engine, Google Edge TPU, NVIDIA Jetson.
- **Apple Intelligence**: On-device foundation model + adapters, Private Cloud Compute for complex requests.

---

## Common Follow-Up Questions

1. **How do you decide what to run on-device vs. cloud?**

   Run on-device if latency < 10ms is needed, data is sensitive, or offline capability is required. Use cloud for complex models, batch processing, or when on-device accuracy is insufficient.
2. **What is the most effective compression technique?**

   Quantization (INT8) for the best size/accuracy trade-off. For LLMs, GPTQ/AWQ INT4 quantization.
3. **How do you update models on millions of devices?**

   Staged rollout (1% → 10% → 100%), monitor crash rates and quality metrics, support rollback.
4. **Can you fine-tune on-device?**

   Yes, but only the last layers or adapter layers. Full fine-tuning is too expensive for mobile hardware.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most effective compression technique for the best size/accuracy trade-off?", "options": ["Pruning", "Knowledge distillation", "Quantization to INT8", "Neural architecture search"], "correct": 2, "explanation": "Quantization to INT8 provides the best size/accuracy trade-off — 4x size reduction and 2-4x speed improvement with only 1-2% accuracy drop. For LLMs, GPTQ/AWQ INT4 quantization is preferred. Pruning and distillation are complementary but quantization is the first step."}, {"question": "What is Apple&#39;s Private Cloud Compute approach for handling requests too complex for on-device models?", "options": ["Process requests on standard cloud servers with encryption", "Encrypted requests processed on stateless servers with no data retention, publicly auditable code, and cryptographic attestation", "Send unencrypted requests to Apple&#39;s data centers", "Offload computation to nearby iPhones via peer-to-peer networking"], "correct": 1, "explanation": "Private Cloud Compute ensures privacy through: no data retention (request processed then deleted), stateless servers (no persistent storage), publicly auditable code, and cryptographic attestation (device verifies server integrity). This extends on-device privacy guarantees to the cloud."}, {"question": "What is the standard format for on-device LLM inference?", "options": ["ONNX Runtime Mobile", "TFLite", "GGUF optimized for CPU inference via llama.cpp", "Core ML"], "correct": 2, "explanation": "GGUF has become the standard for on-device LLM inference, with multiple quantization levels (Q4_K_M, Q5_K_M, etc.) optimized for CPU inference via llama.cpp. It supports efficient CPU-based inference without requiring GPU hardware."}, {"question": "What are the three fundamental advantages of edge ML over cloud ML?", "options": ["Better accuracy, larger models, more training data", "Latency (sub-10ms), privacy (data never leaves device), and offline capability", "Lower cost, easier deployment, simpler architecture", "Faster training, more features, better monitoring"], "correct": 1, "explanation": "Edge ML trades model complexity for three key advantages: latency (no network round-trip, sub-10ms inference), privacy (data never leaves the device), and offline capability (works without connectivity). These are fundamental architectural trade-offs."}, {"question": "What is the recommended strategy for updating models on millions of devices?", "options": ["Push updates to all devices simultaneously", "Staged rollout (1% → 10% → 100%) with monitoring of crash rates and quality metrics, supporting rollback", "Never update models after initial deployment", "Let users manually download updates"], "correct": 1, "explanation": "Staged rollout minimizes risk: start with 1% of devices, monitor crash rates and quality metrics, then gradually expand to 10% and 100%. Support instant rollback if issues are detected. This is critical because you cannot instantly switch models on all devices."}]'></div>

<div class="flashcard-deck" data-deck-id="edge-and-on-device-ml" data-cards='[{"front": "What are the three fundamental advantages of edge ML over cloud ML?", "back": "Latency (sub-10ms inference, no network round-trip), privacy (data never leaves the device), and offline capability (works without connectivity for navigation, translation)."}, {"front": "What is the most effective compression technique for the best size/accuracy trade-off?", "back": "Quantization to INT8 provides the best trade-off: 4x size reduction and 2-4x speed improvement with only 1-2% accuracy drop. For LLMs, GPTQ/AWQ INT4 quantization is preferred."}, {"front": "What is Apple’s Private Cloud Compute approach for complex requests?", "back": "Encrypted requests processed on stateless servers with no data retention, publicly auditable code, and cryptographic attestation so the device can verify server integrity before sending data."}, {"front": "What is the standard format for on-device LLM inference?", "back": "GGUF with multiple quantization levels (Q4_K_M, Q5_K_M, etc.) optimized for CPU inference via llama.cpp. It supports efficient CPU-based inference without requiring GPU hardware."}, {"front": "How does federated learning work on mobile devices?", "back": "The server broadcasts the global model to devices. Each device trains locally on its own data and sends only gradient updates (not raw data) back. The server aggregates gradients and updates the global model."}, {"front": "How do you decide what to run on-device vs in the cloud?", "back": "Run on-device when latency < 10ms is needed, data is sensitive, or offline capability is required. Use cloud for complex models, batch processing, or when on-device accuracy is insufficient."}]'></div>

