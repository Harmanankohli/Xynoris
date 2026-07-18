---
title: "Privacy-Preserving ML"
tags:
  - ml-fundamentals
  - privacy
  - differential-privacy
  - federated-learning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Privacy-Preserving ML

Machine learning models can memorize and leak training data. Privacy-preserving ML provides formal guarantees against this, through differential privacy (DP), federated learning (FL), and defenses against inference attacks. These techniques power the privacy features in products from Apple, Google, and Meta.

## TL;DR

Standard ML models can inadvertently memorize and leak private training data. Two main defenses: **Differential Privacy (DP)** — add carefully calibrated random noise to the training process, guaranteeing that no single person's data has a measurable effect on the final model. Think of it as statistical plausible deniability: even if someone has your model's outputs, they can't determine whether any specific person was in the training data. **Federated Learning** — instead of sending all user data to a central server, keep data on each user's device and only share the weight updates (which encode much less private information). Large language models pose a specific risk: they sometimes memorize verbatim text from training data, meaning a user can extract private information by crafting the right prompt. Stronger privacy always comes with some accuracy cost — there is no free lunch.

## Intuition

Imagine you're surveying people about a sensitive topic. If you publish exact results, someone might figure out individual answers. Differential privacy is like adding random noise to each person's answer before aggregating — the aggregate result is still approximately correct, but no individual's answer can be determined with confidence.

Federated learning is like asking 1000 people to each compute a summary of their own data and send you only the summaries — you never see anyone's raw data, but you can combine the summaries to build a useful model.

## How It Works

### Differential Privacy: $\varepsilon$-$\delta$ Definition

A mechanism $\mathcal{M}$ satisfies $(\varepsilon, \delta)$-differential privacy if for all neighboring datasets $D, D'$ (differing in one record) and all subsets $S$:

$$P[\mathcal{M}(D) \in S] \leq e^\varepsilon \cdot P[\mathcal{M}(D') \in S] + \delta$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The core promise is that no single person's data can be detected in the output. Picture a jar of red and blue marbles: an auditor peeks, one marble is swapped, and peeks again — yet cannot say which one changed. Differential privacy **(ε, δ)** formalizes this: swapping one record **D ↔ D′** changes any output's probability by at most a factor of **e^ε**, plus a tiny slip chance **δ**. A smaller **ε** means the results look nearly identical whether or not your data is in the jar, so your presence stays hidden.

**Interpretation**:
- $\varepsilon$ (epsilon): Privacy budget. Smaller = more private. $\varepsilon = 1$ is considered strong privacy; $\varepsilon = 10$ is weak.
- $\delta$ (delta): Failure probability. The guarantee holds with probability $1 - \delta$. Typically set to $< 1/n$ where $n$ is dataset size.
- Adding/removing one person's data changes any output's probability by at most a factor of $e^\varepsilon$.

```mermaid
graph LR
    A["Dataset D"] --> B["Mechanism M"]
    B --> C["Output with noise"]
    D["Dataset D' (one record different)"] --> B
    E["Outputs are nearly indistinguishable"] --> F["Privacy guaranteed"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### The Privacy-Utility Tradeoff

```mermaid
graph TD
    A["Smaller ε → More Privacy"] --> B["More noise added"]
    B --> C["Lower model accuracy"]
    D["Larger ε → Less Privacy"] --> E["Less noise added"]
    E --> F["Higher model accuracy"]
    G["Choice depends on sensitivity of data and task requirements"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

No free lunch: stronger privacy guarantees require more noise, which degrades model utility. The art is finding the smallest $\varepsilon$ that provides meaningful privacy without destroying utility.

### DP-SGD (Differentially Private Stochastic Gradient Descent)

DP-SGD (Abadi et al., 2016) is the standard method for training neural networks with differential privacy:

1. **Per-sample gradient clipping**: Clip each sample's gradient to have norm at most $C$:

$$\tilde{g}_i = g_i \cdot \min\left(1, \frac{C}{\|g_i\|}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to stop any one data point from shouting louder than the rest. Each point contributes a gradient **gᵢ**, but a rare outlier could whisper (or rather, shout) so loudly it dominates the update. Clipping caps every gradient at volume **C**: when **‖gᵢ‖** exceeds **C**, the formula scales it down so no single voice overwhelms the choir. Without the cap, the noise we later add would have to be tuned to the loudest whisper and would drown out everyone else.

2. **Gaussian noise addition**: Add noise to the average gradient:

$$\tilde{g} = \frac{1}{B}\left(\sum_i \tilde{g}_i + \mathcal{N}(0, \sigma^2 C^2 I)\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Once every gradient is clipped to **C**, the algorithm averages them and stirs in Gaussian noise of standard deviation **σC**. That noise is calibrated so swapping one person's data barely moves the final average — the useful signal survives while individual contributions dissolve into static. A bigger **σ** means more static and stronger privacy, but at the cost of fuzzier learning.

3. **Privacy accounting**: Track cumulative privacy loss using Rényi DP or the moments accountant. Each training step consumes some privacy budget.

The clipping bounds each sample's influence (enabling DP), and the noise ensures the aggregate gradient doesn't reveal individual contributions.

### Federated Learning

Federated learning (McMahan et al., 2017) trains a shared model across decentralized data:

```mermaid
graph TD
    A["Server: Global Model"] --> B["Send model to devices"]
    B --> C["Device 1: Local training"]
    B --> D["Device 2: Local training"]
    B --> E["Device N: Local training"]
    C --> F["Send model updates"]
    D --> F
    E --> F
    F --> G["Server: Aggregate updates"]
    G --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

**FedAvg** (Federated Averaging):
1. Server sends global model to a subset of devices
2. Each device trains on its local data for $E$ epochs
3. Devices send model updates (not data) back to server
4. Server aggregates: $w_{t+1} = \sum_{k=1}^{K} \frac{n_k}{n} w_t^k$

**Systems challenges**:
- **Communication**: Model updates can be large. Compression, quantization, and sparse updates reduce bandwidth.
- **Heterogeneity**: Devices have different data distributions (non-IID), compute capabilities, and availability.
- **Stragglers**: Some devices are slow or drop out. Asynchronous updates and partial aggregation help.

**Secure aggregation**: Cryptographic protocols ensure the server can only see the aggregate of device updates, not individual updates. This prevents the server from inspecting any single device's model update.

### Membership Inference Attacks

An attacker tries to determine whether a specific record was in the training data.

**Attack model**: Train a binary classifier that takes a (model, record) pair and predicts "member" or "non-member." The classifier uses the model's confidence on the record — models tend to be more confident on training data.

**Defense**: Differential privacy. If the model satisfies $(\varepsilon, \delta)$-DP, the advantage of a membership inference attacker is bounded by $e^\varepsilon - 1$.

### Model Inversion Attacks

An attacker reconstructs training data from model outputs.

**Example**: Given a face recognition model, the attacker can reconstruct approximate face images of individuals in the training set by optimizing an input that maximizes the model's confidence for a specific identity.

**Defense**: DP training limits the model's memorization of individual records, making reconstruction harder.

### LLM Memorization and Extraction

Large language models memorize training data verbatim. Carlini et al. (2021) showed:

- GPT-2 can regenerate hundreds of complete training examples when prompted with specific prefixes
- Memorization increases with model size, data duplication, and training duration
- Sensitive data (PII, keys, passwords) can be extracted

**Training-data extraction attack**: Given an LLM, generate many completions and check them against training data. With enough queries, verbatim memorized passages can be recovered.

**Defenses**: DP training, data deduplication, canary insertion (to detect memorization), and output filtering.

### When Each Technique Is Actually Used

| Technique | Who Uses It | Application |
|-----------|-------------|-------------|
| **DP-SGD** | Google, Apple | Training models on sensitive data with formal guarantees |
| **Local DP** | Apple (iOS), Google (Chrome) | Collecting usage statistics with per-device noise |
| **Federated Learning** | Google (Gboard), Apple (Siri) | Training on-device models without centralizing data |
| **Secure Aggregation** | Meta, Google | Ensuring server sees only aggregated updates |
| **Data deduplication** | OpenAI, Anthropic | Reducing memorization in LLM pretraining |

**Apple**: Uses local differential privacy for emoji usage, Safari statistics, and health data. Each device adds noise before sending data to Apple.

**Google**: Federated learning for Gboard (next-word prediction), Chrome (URL suggestions). DP-SGD for training models on sensitive search data.

## Key Equations

### $(\varepsilon, \delta)$-Differential Privacy

This is the core definition — the probability of any output changes by at most a factor of $e^\varepsilon$ when you add or remove one record:

$$P[\mathcal{M}(D) \in S] \leq e^\varepsilon \cdot P[\mathcal{M}(D') \in S] + \delta$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The guarantee is that publishing a statistic shouldn't reveal whether any one household was in the data. A census worker reports average income, and removing one household should barely change it. The formula **P[M(D) ∈ S] ≤ e^ε · P[M(D′) ∈ S] + δ** makes that formal: the odds of any report change by at most a factor of **e^ε** when a single record **D ↔ D′** is swapped, up to a small failure chance **δ**. Your income stays hidden in the crowd because the report moves so little.

This ensures individual records have negligible influence on the output.

### Gaussian Mechanism

To achieve DP, add Gaussian noise calibrated to the function's sensitivity. The noise standard deviation scales with sensitivity and the desired privacy level:

$$\mathcal{M}(D) = f(D) + \mathcal{N}\left(0, \sigma^2 I\right), \quad \sigma = \frac{\Delta f \sqrt{2\ln(1.25/\delta)}}{\varepsilon}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The recipe is: compute the true answer, then blur it just enough to hide one person. You calculate the exact average **f(D)** and add bell-curve noise **𝒩(0, σ²I)**. The noise width **σ** is derived from how much the answer can swing when one person enters or leaves — the sensitivity **Δf** — together with the privacy level **ε** and slip chance **δ**. A larger **Δf** or stricter **ε** demands louder noise, so the census stays accurate on average yet no individual is pin-downable.

where $\Delta f = \max_{D, D'} \|f(D) - f(D')\|_2$ is the L2 sensitivity.

### DP-SGD Gradient

The DP-SGD gradient clips each per-sample gradient, averages them, and adds Gaussian noise to hide individual contributions:

$$\tilde{g} = \frac{1}{B}\left(\sum_i g_i \cdot \min\left(1, \frac{C}{\|g_i\|}\right) + \mathcal{N}(0, \sigma^2 C^2 I)\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is a group average where no single member can hijack the direction. Picture **B** hikers reporting distances, some wildly exaggerated. The algorithm first caps each report at **C** via the clipping step **min(1, C/‖gᵢ‖)**, then averages the capped values and adds Gaussian noise **𝒩(0, σ²C²I)** scaled to that cap. Because every hiker's influence is bounded by **C** before noise is added, one extreme hiker can't steer the group.

The clipping bounds each sample's influence, and the noise hides individual contributions in the aggregate. The privacy budget accumulates across training steps, tracked via a moments accountant.

### FedAvg Update

FedAvg averages model updates from all devices, weighted by their data fractions:

$$w_{t+1} = \sum_{k=1}^{K} \frac{n_k}{n} w_t^k$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to learn together without anyone sharing their private notes. In a group study, each student reviews a different chapter and writes summary **w_t^k**; the teacher blends all summaries, weighting each by **nₖ/n** according to how much that student read. The combined summary **w_{t+1}** beats any single student's notes. In federated learning each phone is such a student — it trains locally and shares only its summary, never the raw data.

where $w_t^k$ is device $k$'s model after local training and $n_k/n$ is its data fraction.

### Composition Theorem (Basic)

If mechanisms $\mathcal{M}_1, \ldots, \mathcal{M}_T$ each satisfy $(\varepsilon_i, \delta_i)$-DP, their composition satisfies $(\sum \varepsilon_i, \sum \delta_i)$-DP.

## Code Implementation

### DP-SGD in PyTorch (Simplified)

```python
import torch
import torch.nn as nn
import torch.optim as optim

class DPSGDTrainer:
    """Simplified DP-SGD training loop."""

    def __init__(self, model, lr=0.01, max_grad_norm=1.0, noise_multiplier=1.1,
                 batch_size=64):
        self.model = model
        self.lr = lr
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self.batch_size = batch_size

    def clip_gradients(self, per_sample_grads):
        """Clip each sample's gradient to max_grad_norm."""
        clipped = []
        for grad in per_sample_grads:
            grad_norm = torch.norm(grad)
            clip_factor = min(1.0, self.max_grad_norm / (grad_norm + 1e-8))
            clipped.append(grad * clip_factor)
        return clipped

    def add_noise(self, avg_grad):
        """Add calibrated Gaussian noise to the averaged gradient."""
        noise = torch.normal(
            mean=0,
            std=self.noise_multiplier * self.max_grad_norm / self.batch_size,
            size=avg_grad.shape
        )
        return avg_grad + noise

    def train_step(self, data, targets, loss_fn):
        """One DP-SGD training step."""
        self.model.train()

        # Compute per-sample gradients
        per_sample_grads = []
        for i in range(len(data)):
            self.model.zero_grad()
            output = self.model(data[i:i+1])
            loss = loss_fn(output, targets[i:i+1])
            loss.backward()

            # Collect flattened gradient
            grad = torch.cat([p.grad.flatten() for p in self.model.parameters()])
            per_sample_grads.append(grad)

        # Clip gradients
        clipped_grads = self.clip_gradients(per_sample_grads)

        # Average and add noise
        avg_grad = torch.stack(clipped_grads).mean(dim=0)
        noisy_grad = self.add_noise(avg_grad)

        # Apply noisy gradient
        idx = 0
        for param in self.model.parameters():
            param_size = param.numel()
            param.grad = noisy_grad[idx:idx+param_size].reshape(param.shape)
            idx += param_size

        # Update
        with torch.no_grad():
            for param in self.model.parameters():
                param -= self.lr * param.grad

        return loss.item()


# Example
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
trainer = DPSGDTrainer(model, max_grad_norm=1.0, noise_multiplier=1.1)
loss_fn = nn.MSELoss()

# Simulated training
for step in range(10):
    data = torch.randn(64, 10)
    targets = torch.randn(64, 1)
    loss = trainer.train_step(data, targets, loss_fn)
    if step % 3 == 0:
        print(f"Step {step}: loss={loss:.4f}")
```

## Interview Angle

**What interviewers ask:**

- "What is differential privacy?" — A mathematical guarantee that no single training example significantly affects the model's outputs. Formally, for neighboring datasets differing in one record, the probability of any output changes by at most a factor of $e^\varepsilon$. This is achieved by adding calibrated noise during training (DP-SGD) or to the data itself (local DP). The privacy-utility tradeoff is fundamental: more privacy means more noise and less accuracy.
- "How does federated learning work?" — The server sends a global model to participating devices. Each device trains on its local data and sends only model updates (not data) back to the server. The server aggregates updates (typically by averaging) to produce a new global model. This repeats for multiple rounds. Secure aggregation can ensure the server never sees individual device updates.
- "What is the privacy-utility tradeoff?" — Stronger privacy (smaller $\varepsilon$) requires more noise, which degrades model accuracy. There's no way to get both perfect privacy and perfect utility — the question is finding the smallest $\varepsilon$ that provides meaningful privacy for the application. In practice, $\varepsilon \leq 1$ is considered strong, $\varepsilon \leq 10$ is acceptable, and $\varepsilon > 10$ provides little meaningful privacy.
- "What is DP-SGD and why do we clip gradients?" — DP-SGD clips each sample's gradient to a maximum norm $C$, then adds Gaussian noise proportional to $C$ to the averaged gradient. Clipping bounds each sample's influence on the update — without it, a single outlier could dominate the gradient, and adding noise proportional to the unclipped gradient would destroy utility. The clipped gradient has bounded sensitivity, enabling meaningful noise calibration.
- "How do LLMs leak training data?" — LLMs memorize training data verbatim, especially duplicated or unique sequences. Attackers can extract memorized data by prompting the model with specific prefixes or by generating many completions and checking against known training data. Defenses include data deduplication, DP training, and output filtering.
- "What is a membership inference attack and how do you defend against it?" — An attacker determines whether a specific record was in the training data by exploiting the model's tendency to be more confident on training examples. Defense: differential privacy bounds the attacker's advantage by $e^\varepsilon - 1$. If $\varepsilon$ is small, the attacker can barely do better than random guessing.

**What they look for:**

- Clear understanding of $(\varepsilon, \delta)$-DP and its implications
- Knowledge of DP-SGD mechanics (clipping + noise)
- Understanding of federated learning's architecture and challenges
- Awareness of real-world deployments (Apple, Google)

## Common Mistakes & Misconceptions

- **Confusing local and global DP**: In global DP, the trusted server adds noise to the aggregated result. In local DP, each user adds noise to their own data before sending it. Local DP requires much more noise (per-user vs per-aggregate), giving worse utility for the same $\varepsilon$.
- **Thinking $\varepsilon = 1$ is always necessary**: The right $\varepsilon$ depends on the sensitivity of the data and the threat model. For some applications, $\varepsilon = 10$ with meaningful auditing is more practical than $\varepsilon = 0.1$ with unusable models.
- **Ignoring composition**: Each DP mechanism consumes some privacy budget. Running many mechanisms on the same data accumulates privacy loss. The moments accountant (Rényi DP) provides tighter composition bounds than basic composition.
- **Assuming federated learning is automatically private**: Federated learning without DP can still leak information through model updates. The updates can reveal properties of the local data. Secure aggregation + DP is needed for meaningful privacy.
- **Confusing DP with anonymization**: Removing names from data is not DP. DP provides a formal, quantifiable guarantee. Anonymization can be reversed through linkage attacks.

## Connections

- **[Regularization](regularization.md)**: DP noise acts as a form of regularization, sometimes improving generalization on small datasets. The gradient clipping in DP-SGD is analogous to gradient clipping in standard training.
- **[Distributed Training](../deep-learning/training-practices/distributed-training.md)**: Federated learning extends distributed training to settings where data cannot be centralized. The aggregation step is similar to all-reduce in distributed training.
- **[Model Explainability](model-explainability.md)**: Explainability can inadvertently reveal private information about training data. SHAP values on individual training examples could leak sensitive features.
- **[Mechanistic Interpretability](../genai/llm-internals/mechanistic-interpretability.md)**: Mech interp can detect memorized private data in models, connecting to training-data extraction attacks.
- **[Evaluation Metrics](evaluation-metrics/classification-metrics.md)**: Privacy-utility tradeoffs require evaluating model performance at different privacy levels. Metrics must account for the noise-induced accuracy degradation.
- **[Calibration](evaluation-metrics/calibration.md)**: DP noise degrades calibration — privacy-preserving models may produce less reliable probability estimates, requiring recalibration.

## Where to go next

- Continue your journey with [Data Privacy & Compliance](../ml-system-design/infrastructure/privacy-and-compliance.md)
- Explore [Federated Learning & Distributed Training](../deep-learning/training-practices/distributed-training.md)
- See [AI Safety & Alignment](../genai/guardrails-safety/alignment-techniques.md)
- For a complete glossary of terms, see the [Glossary](../resources/glossary.md)

## Knowledge Check

??? question "What does $(\varepsilon, \delta)$-differential privacy guarantee?"
    For any neighboring datasets $D$ and $D'$ differing in one record, and for any set of outputs $S$, the probability of the mechanism producing an output in $S$ differs by at most a factor of $e^\varepsilon$ plus $\delta$. This means no single record can significantly change the output distribution, providing a formal guarantee against membership inference and other privacy attacks. Smaller $\varepsilon$ means stronger privacy.

??? question "Why does DP-SGD clip gradients before adding noise?"
    Clipping bounds each sample's contribution to the gradient update, ensuring that no single sample can have outsized influence. Without clipping, the noise needed to hide a single sample's contribution would need to be proportional to the largest possible gradient, destroying utility. Clipping the per-sample gradients to norm $C$ makes the sensitivity bounded, enabling calibrated noise that preserves utility.

??? question "How does federated learning differ from standard distributed training?"
    In standard distributed training, data is centralized or accessible to all workers. In federated learning, data stays on each device and never leaves it. Only model updates are communicated. This adds challenges: non-IID data distributions across devices, communication constraints, heterogeneous compute, and the need for privacy-preserving aggregation. Secure aggregation ensures the server sees only the aggregate, not individual updates.

??? question "What is a membership inference attack and how does DP defend against it?"
    A membership inference attack determines whether a specific record was in the training data, typically by exploiting the model's higher confidence on training examples. DP defends by bounding the mechanism's sensitivity to any single record — if the model satisfies $(\varepsilon, \delta)$-DP, the attacker's advantage is bounded by $e^\varepsilon - 1$. With small $\varepsilon$, the attacker can barely do better than random guessing.

??? question "How do LLMs memorize and leak training data, and what are the defenses?"
    LLMs can memorize and regenerate verbatim training passages, especially duplicated or unique sequences. Attackers can extract this data through targeted prompting or by generating many completions and checking against known sources. Defenses include: data deduplication (removing repeated passages), DP training (limiting per-example influence), canary insertion (detecting memorization), and output filtering (blocking sensitive content in completions).

<div class="flashcard-deck" data-deck-id="privacy-preserving-ml" data-cards='[{"front": "What does epsilon-delta differential privacy guarantee?", "back": "For any two datasets differing in one record, the probability of any output changes by at most a factor of e to the epsilon plus delta. No single record can significantly change the output distribution."}, {"front": "Why does DP-SGD clip gradients before adding noise?", "back": "Clipping bounds each sample contribution to the gradient update, preventing any single sample from having outsized influence. This makes the sensitivity bounded so calibrated noise can be added."}, {"front": "How does federated learning differ from standard distributed training?", "back": "In federated learning, data stays on each device and never leaves. Only model updates are communicated, adding challenges of non-IID data, communication constraints, and heterogeneous compute."}, {"front": "What is a membership inference attack and how does DP defend against it?", "back": "An attacker determines if a record was in training data by exploiting higher model confidence on training examples. DP bounds the attacker advantage by e to the epsilon minus one."}, {"front": "How do LLMs memorize and leak training data?", "back": "LLMs can regenerate verbatim training passages, especially duplicated or unique sequences. Defenses include data deduplication, DP training, canary insertion, and output filtering."}, {"front": "What is the privacy-utility tradeoff?", "back": "Stronger privacy requires more noise, which degrades model accuracy. There is no way to achieve both perfect privacy and perfect utility. The goal is finding the smallest epsilon for meaningful privacy."}]'></div>

