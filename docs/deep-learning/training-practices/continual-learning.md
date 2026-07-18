---
title: "Continual Learning & Catastrophic Forgetting"
tags:
  - deep-learning
  - training-practices
  - continual-learning
  - catastrophic-forgetting
  - ewc
  - replay
  - llm-training
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Continual Learning & Catastrophic Forgetting

## TL;DR

**Continual learning** solves one problem: neural networks forget. When you train a model on new data (task B), the training process overwrites the weights that were important for the old task (task A) — this is called **catastrophic forgetting**. Think of learning a new phone number and accidentally overwriting the old one in your memory. Three approaches fight this: (1) **Penalty-based** — identify which weights matter most for old tasks and apply extra resistance to changing those weights; (2) **Replay-based** — keep a small sample of old training data and mix it in while learning new things, like reviewing old flashcards while studying new material; (3) **Architecture-based** — dedicate separate parts of the network to each task so they don't interfere. For large language models, catastrophic forgetting is a real production problem — fine-tuning on a narrow domain can destroy the model's general knowledge.

## Intuition

You learn a new phone number. Congratulations — you've forgotten the old one. That's catastrophic forgetting, and it's worse in neural networks than in humans because networks don't have episodic memory. They have one set of weights, and gradient descent on task B changes all of them to minimize task B's loss. The weights that encoded task A get overwritten.

The goal of continual learning: be like a musician who learns jazz without forgetting classical. Each new piece adds to the repertoire; nothing gets erased. The network needs a way to protect old knowledge while accommodating new information — and it needs to do this without storing all historical training data forever.

```mermaid
stateDiagram-v2
    [*] --> TaskA: Train on task A
    TaskA --> TaskB: New task arrives
    TaskB --> TaskA: Forgetting old task
    TaskB --> RetainA: Regularization protects A
    TaskB --> ReplayA: Replay buffer refreshes A
    RetainA --> TaskC: Add task C
    ReplayA --> TaskC: Add task C
    TaskC --> RetainAll: Hybrid strategy
    RetainAll --> [*]: All tasks preserved
```

## The Stability-Plasticity Dilemma

Every continual learning method navigates this fundamental tension:

- **Plasticity**: Ability to learn new tasks
- **Stability**: Ability to retain old tasks

$$\text{Optimal} = \arg \max_\theta \left[ \frac{1}{T} \sum_{t=1}^T \text{Acc}_t(\theta) \right]$$

where $\text{Acc}_t$ is accuracy on task $t$ after training on all $T$ tasks.

???+ eli5 "🧸 Explain Like I'm 5"
    You want one brain that stays good at every exam it has ever taken. The goal **Optimal = arg max_θ** is to find the study strategy **θ** that maximizes the average grade across all **T** exams, not just the latest one. Each exam contributes **Accₜ(θ)** — your score on it after studying everything — and the formula averages those. The hard part is that updating all the weights for a new subject overwrites the old ones, which is the catastrophic-forgetting trap. So every method trades plasticity against stability: maximum plasticity forgets the past entirely, maximum stability can't learn anything new, and continual learning picks a point on that curve.
## Continual Learning Strategies

### 1. Regularization-Based Methods

Add a penalty to the loss that discourages changing important parameters.

**Elastic Weight Consolidation (EWC)** — Kirkpatrick et al., 2017:

$$\mathcal{L}(\theta) = \mathcal{L}_B(\theta) + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_A^*)^2$$


???+ eli5 "🧸 Explain Like I'm 5"
    **ℒ_B(θ)** is the loss on the new task B — what you're trying to learn. **θ_A*** is where each parameter was after mastering task A (the "memory" of the old skill). **F_i** is the Fisher information for parameter **i** — a measure of how much task A relied on that parameter. **λ** controls the overall strength of the protection. The term **F_i(θ_i − θ_A*)²** adds a quadratic penalty for moving parameter **i** away from its task-A value, weighted by how important that parameter was. Parameters that barely mattered (**F_i ≈ 0**) can move freely; critical ones (**F_i** large) are protected by a stiff spring.

- $F_i$: Fisher information for parameter $i$ — measures importance to task A
- $\theta_A^*$: optimal parameter value for task A
- $\lambda$: regularization strength

The Fisher information is the expected squared gradient of the log-likelihood:

$$F_i = \mathbb{E}_{x \sim D_A} \left[ \left( \frac{\partial \log p(y|x, \theta)}{\partial \theta_i} \right)^2 \right]$$


???+ eli5 "🧸 Explain Like I'm 5"
    **log p(y|x, θ)** is the log-probability the model assigns to the correct label **y** given input **x**. Its gradient with respect to **θ_i** tells you how sensitive the model's correctness is to small changes in that parameter. **F_i** is the expected squared gradient over the task-A data distribution **D_A**. Large squared gradient = small changes in **θ_i** cause large swings in correctness = this parameter is important. Small squared gradient = the parameter barely affects performance = free to change. The expectation over **D_A** averages this sensitivity across all the task-A inputs.

High $F_i$ → parameter was critical for task A → changing it gets a large penalty. Low $F_i$ → parameter is free to adapt to the new task.

???+ eli5 "🧸 Explain Like I'm 5"
    EWC protects old skills by taxing changes to the ones that mattered most. It adds a penalty to the loss: **L = L_B(θ) + (λ/2) Σ Fᵢ(θᵢ − θ_A\*)²**. The **Fisher information Fᵢ** estimates how important each parameter was for the old task — a finger position crucial for Beethoven earns a high **Fᵢ**, a rarely used one earns a low **Fᵢ**. The penalty **Fᵢ(θᵢ − θ_A\*)²** then says: if that position mattered, don't stray far from where it was. The **λ** knob sets how fiercely you guard the old technique — too high and you can't learn the new style at all; too low and you forget Beethoven.
**Synaptic Intelligence (SI)** — Zenke et al., 2017:

Similar but computes importance online during training — measures how much each parameter contributed to reducing the loss. $\Omega_i = \sum_t \frac{\partial \mathcal{L}}{\partial \theta_i} \Delta \theta_i$, accumulated over the trajectory. More computationally efficient than EWC (no separate Fisher computation phase).

**L2/KL-Anchoring**:

Simpler alternative: just penalize the L2 distance from old parameters:

$$\mathcal{L}(\theta) = \mathcal{L}_B(\theta) + \frac{\lambda}{2} \|\theta - \theta_A^*\|^2$$


???+ eli5 "🧸 Explain Like I'm 5"
    This is EWC without the Fisher weights — all parameters get the same penalty for moving from **θ_A***. **‖θ − θ_A*‖²** is the total squared distance of current parameters from their task-A values. **λ** controls how strong the anchor is. It's simpler to implement than EWC (no Fisher computation) but less precise: it protects every parameter equally, even the unimportant ones, which limits the freedom to adapt to task B.

Treats all parameters equally. Less effective than EWC but trivial to implement. KL-anchoring uses a KL divergence penalty on output distributions instead of parameter distance — often better for LLMs.

**Hierarchical Layer-wise Regularization**:

Different layers get different $\lambda$ values. Early layers (general features) get high penalties; late layers (task-specific) get low penalties. Aligns with transfer learning theory — you want to preserve the general features and adapt the specific ones.

### 2. Replay-Based Methods

Store or generate data from old tasks and mix it with new data during training.

**Experience Replay**:

Maintain a memory buffer of old task examples. During training on task B, sample from the buffer:

$$\mathcal{L} = \mathcal{L}_B(\theta) + \lambda \cdot \mathcal{L}_A(\theta, \text{Buffer}_A)$$


???+ eli5 "🧸 Explain Like I'm 5"
    **ℒ_B(θ)** is the loss on new task B (the current training batch). **ℒ_A(θ, Buffer_A)** is the loss on old task A, computed using examples stored in **Buffer_A** (a small memory of old examples). **λ** controls how much old-task rehearsal to mix in. Each gradient step pushes the model toward fitting both: new task examples and replayed old ones. The buffer must be kept small (200–500 examples) to avoid storing all past data — so selection of which examples to keep matters.

Buffer size is typically 200-500 examples per task. The selection strategy matters:

???+ eli5 "🧸 Explain Like I'm 5"
    Rehearsal keeps the past alive by occasionally replaying it. The recipe **L = L_B(θ) + λ · L_A(θ, Buffer_A)** spends most effort on the new task **L_B** while also practicing from a small memory **Buffer_A** of old examples. That buffer holds just a few hundred samples — enough to recall the flavor, small enough to fit cheaply — and selects representative cases via **Herding** or **Reservoir sampling**. The **λ** balances new learning against old retention, so without the buffer you'd eventually forget how to make pasta entirely after enough Thai cooking.
- **Random sampling**: Simplest, works OK
- **Herding**: Select examples closest to class means — better decision boundary preservation
- **Reservoir sampling**: Uniform random over time — good for streaming
- **Gradient-based selection**: Pick examples with highest gradient diversity

**Generative Replay**:

Train a generative model (GAN, VAE) on old task data. When learning task B, sample synthetic old data from the generator, train on both real new data and synthetic old data, then update the generator.

$$\mathcal{L} = \underbrace{\mathcal{L}_B(\theta)}_{\text{new task}} + \underbrace{\mathcal{L}_A(\theta, G_A(z))}_{\text{generated old data}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Same structure as experience replay but **G_A(z)** replaces the buffer. **G_A** is a generative model (e.g., a VAE or GAN) trained on task A's data; **z** is random noise fed to it. Instead of storing real examples, you store a compressed generative model that can synthesize examples on demand. **ℒ_A(θ, G_A(z))** is the classification loss on these synthetic examples. The advantage: unlimited synthetic examples at the cost of memory for one generator. The disadvantage: the generator itself may forget over time.

Advantage: no memory buffer needed — generative model compresses old task knowledge. Disadvantage: the generator itself suffers from catastrophic forgetting (you're compounding the problem).

**FOREVER (Feature-based Replay)** — Pellegrini et al., 2020:

Instead of storing raw data, store and replay feature embeddings from intermediate layers. More memory-efficient (vectors instead of images/text). Preserves privacy since features are abstract. Common in on-device continual learning.

**Data Replay in LLM Post-Training**:

The most practical approach for production LLMs: always mix 5-20% of pre-training data into any fine-tuning run. This prevents catastrophic forgetting of general knowledge. OpenAI's scaling laws for RLHF explicitly recommend this.

### 3. Architecture-Based Methods

Allocate separate parameters per task, preventing interference entirely.

**Progressive Neural Networks** — Rusu et al., 2016:

```mermaid
flowchart LR
    subgraph Task_A["Task A Column"]
        A1[Layer 1] --> A2[Layer 2] --> A3[Output A]
    end
    subgraph Task_B["Task B Column"]
        B1[Layer 1] --> B2[Layer 2] --> B3[Output B]
    end
    A1 -.->|lateral| B1
    A2 -.->|lateral| B2

linkStyle default stroke:#888,stroke-width:1.5px;
```

Each new task gets a new column with randomly initialized weights. Lateral connections from old columns provide knowledge transfer. Old columns are frozen — no forgetting.

Problem: model size grows linearly with task count. 100 tasks → 100x the parameters.

**PackNet** — Mallya & Lazebnik, 2018:

Train one network, then prune unimportant weights for the current task → freed weights become available for the next task. Each task uses a binary mask. Multiple tasks are "packed" into the same network.

Advantage: no model growth. Disadvantage: capacity shrinks with each task; eventually you run out of weights.

**Parameter-Efficient Methods (LoRA, Adapters)**:

Fine-tune task-specific low-rank adapters or adapter modules while keeping the base model frozen. Each task = a tiny set of new parameters (0.1-1% of base model size). Switching tasks = swapping the adapter.

This is the dominant approach in LLM production. It solves forgetting trivially (the base model never changes) and scales to thousands of tasks. The cost: adapters don't allow knowledge transfer between tasks (each adapter is independent).

### 4. Prompt-Based Continual Learning

Learn task-specific "prompts" (soft tokens prepended to the input) that steer the frozen backbone toward the right behavior.

- **L2P (Learning to Prompt)** — Wang et al., 2022: Maintain a prompt pool; select relevant prompts per task with a key-query mechanism.
- **DualPrompt** — Wang et al., 2022: Separate G-prompt (general knowledge) and E-prompt (task-specific expertise).

No base model changes → no forgetting. Extremely parameter-efficient (a few hundred tokens per task). Works well when task identity is known at inference time.

## Mermaid: Strategy Comparison

```mermaid
flowchart TB
    subgraph Regularization["Regularization-Based"]
        direction TB
        R1["EWC<br/>Fisher info penalty"]
        R2["SI<br/>Online importance"]
        R3["L2/KL Anchoring<br/>Simple distance penalty"]
    end

    subgraph Replay["Replay-Based"]
        direction TB
        P1["Experience Replay<br/>Store + replay old data"]
        P2["Generative Replay<br/>Generate old samples"]
        P3["FOREVER<br/>Feature-level replay"]
    end

    subgraph Architecture["Architecture-Based"]
        direction TB
        A1["Progressive Nets<br/>New column per task"]
        A2["PackNet<br/>Prune + reallocate"]
        A3["LoRA / Adapters<br/>Frozen base + task adapters"]
    end

    subgraph Prompt["Prompt-Based"]
        direction TB
        PT1["L2P / DualPrompt<br/>Learned soft tokens"]
    end

    R1 & R2 & R3 -->|"penalize weight change"| Loss["Loss Function"]
    P1 & P2 & P3 -->|"mix old + new data"| Loss
    A1 & A2 & A3 -->|"isolated parameters"| NF["No Forgetting<br/>(by design)"]
    PT1 -->|"no weight change"| NF

    style NF fill:#2a6,color:#fff
    style Loss fill:#26a,color:#fff
    style Regularization fill:#44a4,color:#fff
    style Replay fill:#a4a4,color:#fff
    style Architecture fill:#4aa4,color:#fff
    style Prompt fill:#aa44,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key trade-offs**:

| Strategy | Memory Cost | Compute Cost | Forgetting Protection | Best For |
|----------|-------------|--------------|----------------------|----------|
| Regularization | $O(p)$ for Fisher matrix | Low (one extra loss term) | Medium | Few tasks, limited memory |
| Replay | $O(b \cdot d)$ for buffer | Low (standard training) | High | Most settings, practical |
| Architecture | $O(T \cdot p)$ or $O(p)$ | Low-Medium | Very High | Many tasks, frozen base |
| Prompt | $O(T \cdot k)$ tokens | Very Low | Very High | LLMs, many tasks |

## Continual Learning for LLMs

LLMs present unique challenges and opportunities:

**Continual Pre-Training**:
- The model is pre-trained on a general corpus, then continually pre-trained on domain-specific data (biomedical papers, legal documents, code repositories).
- Without regularization, the model forgets general knowledge — performance on general benchmarks (MMLU, HellaSwag) degrades.
- **Best practice**: mix in 10-30% of general pre-training data during domain-specific training. This is a replay strategy applied at massive scale.

**Spurious Forgetting**:
- A model fine-tuned on medical QA forgets how to write poetry or reason about common sense.
- This is worse in LLMs because capabilities are emergent and interdependent. Losing a small safety alignment capability can cascade into broken behavior.
- **Detection**: evaluate on a broad benchmark after any parameter update. MMLU, HumanEval, and safety benchmarks should all stay stable.

**Self-Distillation for Continual Learning**:

Use the model's own outputs from before fine-tuning as soft supervision:

$$\mathcal{L} = \mathcal{L}_{\text{new task}}(\theta) + \lambda \cdot \text{KL}\left(p_{\theta_{\text{old}}}(y|x) \parallel p_\theta(y|x)\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Before fine-tuning on a new task, freeze a copy of the model (the "old" model). As you
    train on the new task, a penalty checks: "are your output probabilities drifting from what
    the old model would say?" The KL divergence measures that drift — zero if the outputs are
    identical, large if they've changed a lot. λ controls how much you care about keeping
    outputs stable. This is exactly what RLHF uses as the KL penalty from the reference model:
    it lets the policy improve on the reward signal while staying close enough to the original
    behavior that it doesn't degrade in unexpected ways.

The KL term prevents the output distribution from drifting. Simple, effective, and widely used in RLHF pipelines (the KL penalty from the reference model is exactly this).

???+ eli5 "🧸 Explain Like I'm 5"
    After fine-tuning, you want the new voice to stay recognizable as the old one. The loss **L = L_new(θ) + λ · KL(p_old || p)** pushes you to learn the new style via **L_new**, while the **KL** term keeps your current behavior close to **p_old**. The **KL(p_old || p)** measures how far your new output distribution has drifted, pulling you back when you wander too far. This is exactly what RLHF does: the reference model's KL penalty stops the language model from becoming unrecognizable after tuning.
**Practical LLM Continual Learning Pipeline**:

```python
def continual_llm_update(
    model,
    new_dataloader,
    replay_dataloader,
    ref_model,              # frozen reference for KL
    lambda_kl: float = 0.1,
    lambda_replay: float = 0.2,
    lr: float = 1e-5,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for batch_new, batch_replay in zip(new_dataloader, replay_dataloader):
        # New task loss
        out_new = model(**batch_new)
        loss_new = out_new.loss

        # Replay loss (mix old data)
        out_replay = model(**batch_replay)
        loss_replay = out_replay.loss

        # KL against reference model
        with torch.no_grad():
            ref_out = ref_model(**batch_new)
        log_p = F.log_softmax(out_new.logits, dim=-1)
        p_ref = F.softmax(ref_out.logits, dim=-1)
        kl_loss = F.kl_div(log_p, p_ref, reduction="batchmean")

        loss = loss_new + lambda_replay * loss_replay + lambda_kl * kl_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
```

## Continual Learning for AI Agents

AI agents interact with environments over long horizons. They need to learn user preferences, remember past interactions, and adapt without forgetting.

**MemoryAgentBench**:
- Benchmark evaluating agents on retaining and recalling information across episodes
- Tests: user preference memory, fact retention over time, task-to-task knowledge transfer
- Findings: most LLM-based agents forget user preferences after 2-3 conversation turns without explicit memory

**Mem0**:
- A memory layer for AI agents that stores, retrieves, and updates knowledge at inference time
- Works like a database with importance scoring: key-value pairs with timestamps and relevance weights
- The agent writes memories during interaction and retrieves them via semantic search
- **Not weight-based continual learning** — it solves forgetting by externalizing memory. Much more reliable than fine-tuning on interactions.

**Letta (formerly MemGPT)**:
- Operating system for LLMs with virtual memory management
- Core architecture: "working memory" (context window) + "external memory" (archived storage)
- The LLM manages its own memory by issuing read/write/archive operations
- Memory is retrieved via relevance scoring and context window management
- Closer to architecture-based continual learning — the base model is frozen, memory is external

**The key insight for agents**: Weight-based continual learning is usually the wrong approach. You can't fine-tune the model every time a user shares a preference — you'd lose everything else. External memory (vector stores, databases, archival systems) solves the same problem with zero forgetting risk. The research question is: how does the agent decide what to remember, retrieve, and forget?

## Evaluation Metrics

**Average Accuracy** (primary metric):

$$A = \frac{1}{T} \sum_{t=1}^T a_{t,T}$$


???+ eli5 "🧸 Explain Like I'm 5"
    **a_{t,T}** is the accuracy on task **t** after the model has been trained on all **T** tasks in sequence. **A** averages those final accuracies across all tasks. A model that remembers all tasks equally well scores high; one that catastrophically forgets early tasks pulls **A** down even if it aces the latest task. This is the headline metric — the average GPA across all exams after the full sequential training.

where $a_{t,T}$ is accuracy on task $t$ after learning all $T$ tasks.

**Backward Transfer (BWT)** — measures forgetting:

$$\text{BWT} = \frac{1}{T-1} \sum_{t=1}^{T-1} (a_{t,T} - a_{t,t})$$


???+ eli5 "🧸 Explain Like I'm 5"
    **a_{t,t}** is accuracy on task **t** right after it was trained (the "peak" score). **a_{t,T}** is accuracy on task **t** at the very end, after all later tasks were learned. **a_{t,T} − a_{t,t}** is the change in that task's accuracy — negative means forgetting, positive means later training helped. **BWT** averages this change over all but the last task. Strongly negative BWT is a red flag for catastrophic forgetting; zero means the model maintained every task perfectly; rare positive BWT means new learning actually reinforced old skills.

Negative BWT = catastrophic forgetting. Zero BWT = perfect retention. Positive BWT (rare) = new tasks improved old task performance.

**Forward Transfer (FWT)** — measures transfer to new tasks:

$$\text{FWT} = \frac{1}{T-1} \sum_{t=2}^T (a_{t-1, t} - \bar{a}_{\text{init}, t})$$


???+ eli5 "🧸 Explain Like I'm 5"
    **a_{t-1,t}** is accuracy on task **t** right at the moment it starts being learned (i.e., before training on **t** but after training on tasks 1 through **t−1**). **ā_{init,t}** is the baseline accuracy on task **t** using only random initialization — what you'd get with no prior knowledge. **a_{t-1,t} − ā_{init,t}** measures how much the prior tasks "warmed up" the model for task **t**. Positive FWT means sequential learning helps new tasks; zero or negative means no transfer or interference.

where $\bar{a}_{\text{init}, t}$ is accuracy on task $t$ before any training on it. Positive FWT = learning earlier tasks helps with later ones.

**Stability Gap**: How much accuracy on task $t$ drops from its peak (right after training) to the end — a per-task forgetting measure, more granular than BWT:

$$\text{Stability Gap} = a_{t,t} - a_{t,T}$$


???+ eli5 "🧸 Explain Like I'm 5"
    **a_{t,t}** is task **t**'s accuracy at its peak (right after being trained). **a_{t,T}** is its accuracy at the very end of the whole curriculum. **Stability Gap = a_{t,t} − a_{t,T}** captures the total drop for this specific task. Unlike BWT (which averages), this is per-task, so you can see which tasks got hit hardest by later training. A gap of 0 means perfect retention; a large positive gap means the model learned task **t** well but then largely forgot it.

How much task $t$ accuracy drops from the moment it was learned to the end. Captures forgetting more granularly than BWT.

**Intransigence**: Measures the gap between actual sequential performance and the oracle (joint training on all tasks at once) — quantifies how much sequential learning itself hurts, independent of forgetting:

$$\mathcal{I} = \frac{1}{T-1} \sum_{t=2}^T (a_{\text{joint}, t} - a_{t,T})$$


???+ eli5 "🧸 Explain Like I'm 5"
    **a_{joint,t}** is the oracle accuracy on task **t** — what you'd get if you trained on all **T** tasks simultaneously (no sequential constraint). **a_{t,T}** is the actual accuracy after sequential training. **a_{joint,t} − a_{t,T}** is the performance gap that sequential learning incurs on task **t**. **ℐ** averages this gap over all tasks (except the first). High intransigence means even a perfect no-forgetting method would underperform joint training — the sequential constraint itself is the bottleneck, not just catastrophic forgetting.

where $a_{\text{joint}, t}$ is accuracy of a model trained jointly on all tasks. Measures how much the sequential constraint hurts performance compared to the oracle (joint training).

| Metric | Range | What It Tells You | Good Value |
|--------|-------|-------------------|------------|
| Average Accuracy | [0, 1] | Overall performance | High |
| BWT | [-1, 1] | How much old tasks suffered | ~0 |
| FWT | [-1, 1] | How much old tasks help new ones | > 0 |
| Stability Gap | [-1, 1] | Per-task retention | Small |
| Intransigence | [0, 1] | Cost of sequential vs. joint training | Low |

## Code Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- EWC on Permuted MNIST: Naive vs EWC comparison ---

class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int = 784, hidden: int = 256, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class EWC:
    """Elastic Weight Consolidation with diagonal Fisher approximation."""

    def __init__(self, model: nn.Module, dataloader: torch.utils.data.DataLoader):
        self.model = model
        self.old_params = [p.clone().detach() for p in model.parameters()]
        self.fisher = self._compute_fisher(dataloader)

    def _compute_fisher(self, dataloader) -> list[torch.Tensor]:
        """Empirical Fisher: expected squared gradient of log-likelihood."""
        self.model.eval()
        fisher = [torch.zeros_like(p) for p in self.model.parameters()]

        for x, y in dataloader:
            self.model.zero_grad()
            logits = self.model(x)
            log_probs = F.log_softmax(logits, dim=-1)
            loss = F.nll_loss(log_probs, y)
            loss.backward()

            for i, p in enumerate(self.model.parameters()):
                if p.grad is not None:
                    fisher[i] += p.grad.detach() ** 2 / len(dataloader.dataset)

        return fisher

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """Quadratic penalty on important weight changes."""
        loss = 0.0
        for old_p, f, new_p in zip(self.old_params, self.fisher, model.parameters()):
            loss += (f * (new_p - old_p) ** 2).sum()
        return loss


def evaluate(model, dataloader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in dataloader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def compare_naive_vs_ewc():
    from torchvision import datasets, transforms

    # Setup: Task 1 = standard MNIST, Task 2 = permuted MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.view(-1)),
    ])

    train_set = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    task1_train = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
    task1_test = torch.utils.data.DataLoader(test_set, batch_size=64)

    # Permuted MNIST: randomly shuffle pixels
    torch.manual_seed(42)
    perm = torch.randperm(784)
    train_set_perm = datasets.MNIST(root="./data", train=True, download=True,
                                     transform=transforms.Compose([
                                         transforms.ToTensor(),
                                         transforms.Lambda(lambda x: x.view(-1)[perm]),
                                     ]))
    test_set_perm = datasets.MNIST(root="./data", train=False, download=True,
                                    transform=transforms.Compose([
                                        transforms.ToTensor(),
                                        transforms.Lambda(lambda x: x.view(-1)[perm]),
                                    ]))
    task2_train = torch.utils.data.DataLoader(train_set_perm, batch_size=64, shuffle=True)
    task2_test = torch.utils.data.DataLoader(test_set_perm, batch_size=64)

    # --- Naive Fine-Tuning ---
    print("=" * 60)
    print("NAIVE FINE-TUNING (no protection)")
    print("=" * 60)

    naive_model = SimpleMLP()
    opt = torch.optim.Adam(naive_model.parameters(), lr=1e-3)

    # Train on task 1
    for epoch in range(5):
        for x, y in task1_train:
            loss = F.cross_entropy(naive_model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    acc1_before = evaluate(naive_model, task1_test)
    print(f"Task 1 accuracy after task 1: {acc1_before:.4f}")

    # Train on task 2 (naively)
    for epoch in range(5):
        for x, y in task2_train:
            loss = F.cross_entropy(naive_model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    acc1_after = evaluate(naive_model, task1_test)
    acc2 = evaluate(naive_model, task2_test)
    print(f"Task 1 accuracy after task 2: {acc1_after:.4f} "
          f"(forgot {acc1_before - acc1_after:.4f})")
    print(f"Task 2 accuracy: {acc2:.4f}")

    # --- EWC Training ---
    print("\n" + "=" * 60)
    print("EWC (protected training)")
    print("=" * 60)

    ewc_model = SimpleMLP()
    opt_ewc = torch.optim.Adam(ewc_model.parameters(), lr=1e-3)

    # Train on task 1
    for epoch in range(5):
        for x, y in task1_train:
            loss = F.cross_entropy(ewc_model(x), y)
            opt_ewc.zero_grad()
            loss.backward()
            opt_ewc.step()

    ewc_acc1_before = evaluate(ewc_model, task1_test)
    print(f"Task 1 accuracy after task 1: {ewc_acc1_before:.4f}")

    # Compute Fisher information on task 1
    ewc_regularizer = EWC(ewc_model, task1_train)

    # Train on task 2 with EWC penalty
    lambda_ewc = 100.0
    for epoch in range(5):
        for x, y in task2_train:
            logits = ewc_model(x)
            task_loss = F.cross_entropy(logits, y)
            ewc_loss = ewc_regularizer.penalty(ewc_model)
            total_loss = task_loss + (lambda_ewc / 2) * ewc_loss

            opt_ewc.zero_grad()
            total_loss.backward()
            opt_ewc.step()

    ewc_acc1_after = evaluate(ewc_model, task1_test)
    ewc_acc2 = evaluate(ewc_model, task2_test)
    print(f"Task 1 accuracy after task 2: {ewc_acc1_after:.4f} "
          f"(forgot {ewc_acc1_before - ewc_acc1_after:.4f})")
    print(f"Task 2 accuracy: {ewc_acc2:.4f}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Method':<20} {'Task 1 Retention':<20} {'Task 2 Acc':<15}")
    print(f"{'Naive':<20} {acc1_after:.4f} (lost {acc1_before - acc1_after:.4f}){'':<8} {acc2:.4f}")
    print(f"{'EWC':<20} {ewc_acc1_after:.4f} (lost {ewc_acc1_before - ewc_acc1_after:.4f}){'':<8} {ewc_acc2:.4f}")
    print(f"{'Forgetting prevented':<20} {(acc1_before - acc1_after) - (ewc_acc1_before - ewc_acc1_after):.4f}")


if __name__ == "__main__":
    compare_naive_vs_ewc()
```

## Interview Angle

- **"Explain catastrophic forgetting and why it happens in neural networks."** — Neural networks use distributed, overlapping representations — the same parameters encode knowledge about multiple tasks. When you train on a new task, gradient descent updates all parameters to minimize the new loss. This overwrites the weight configuration that was important for previous tasks. There's no built-in mechanism to protect old knowledge because gradient descent is myopic — it only sees the current batch. This is the stability-plasticity dilemma: you need plasticity to learn new things, but too much destroys old knowledge.

- **"How does EWC work, and what's the role of the Fisher information matrix?"** — EWC adds a quadratic penalty to the loss that discourages important weights from changing. The importance of each weight is measured by the diagonal Fisher information — the expected squared gradient of the log-likelihood on the old task. Parameters with high Fisher values (small changes caused large loss increases) get a high penalty for changing. Parameters with low Fisher are free to adapt. The λ hyperparameter controls the trade-off between retaining old knowledge and learning the new task.

- **"Compare regularization-based and replay-based continual learning. When would you choose each?"** — Regularization methods (EWC, SI) are memory-efficient — you only store importance scores (a vector per parameter). They work well for a small number of tasks with moderate similarity. Replay methods store or generate actual data from old tasks. They use more memory but are much more effective, especially for many tasks or tasks with very different distributions. In practice: use replay when you can afford the memory buffer (most server-side applications); use regularization when memory is constrained (mobile, edge devices) or when privacy prevents storing old data.

- **"How would you prevent catastrophic forgetting when fine-tuning an LLM for a new domain?"** — Three techniques, use all of them: (1) **Data replay** — mix 10-20% of pre-training data into the fine-tuning batches. This keeps general knowledge alive. (2) **KL regularization** — penalize divergence from the original model's output distribution. This prevents the model's behavior from drifting too far. (3) **LoRA** — fine-tune low-rank adapters instead of all parameters. The base model never changes, so it can't forget. In production, I'd use all three: LoRA for base protection, replay for general knowledge, and KL for behavioral stability.

- **"What is spurious forgetting in LLMs, and why is it dangerous?"** — Spurious forgetting is when an LLM loses capabilities that weren't the target of fine-tuning. Example: you fine-tune on medical QA and the model forgets how to write Python code. It's dangerous because (a) you might not realize it happened — you didn't test for code generation, (b) capabilities are interdependent — losing safety alignment can cause cascading failures, and (c) the loss can be severe even with small fine-tuning updates. The solution: always test on a broad capability benchmark after any parameter update.

- **"What's the difference between backward transfer and forward transfer in continual learning evaluation?"** — Backward transfer (BWT) measures how learning new tasks affects performance on old tasks. Negative BWT = forgetting. This is the primary concern in continual learning. Forward transfer (FWT) measures how learning earlier tasks helps with learning new tasks. Positive FWT = the model is accumulating knowledge that makes future learning easier. Most continual learning methods optimize for zero or slightly positive BWT; positive FWT is a bonus.

- **"Why is external memory (Mem0, Letta) often a better choice than weight-based continual learning for AI agents?"** — Weight-based continual learning modifies model parameters, which risks interference and requires careful regularization. For agents, the knowledge to remember is often specific facts ("the user's name is Alice") rather than general capabilities. External memory stores these facts without any weight modification — zero forgetting risk. It's also more interpretable (you can inspect the memory store) and more practical (you can scale the memory independently of the model). Use weight-based continual learning for general capability acquisition; use external memory for episodic knowledge.

- **"What happens if you set λ too high or too low in EWC?"** — λ too high → the model is heavily penalized for any weight change → it can't learn the new task at all (you get good retention of old tasks but zero new task performance). λ too low → the penalty is negligible → the model overwrites old weights freely (you get good new task performance but catastrophic forgetting). The optimal λ balances retention and plasticity. Tune it on a validation set that includes both old and new tasks.

## Common Mistakes

- **Only testing on the latest task.** If you evaluate on task B after training on task B, everything looks great. The forgetting is invisible. Always evaluate on all tasks after every training step.
- **Using a λ that's too large in EWC.** The model can't learn anything new. You'll see perfect old-task retention and terrible new-task performance. Tune λ on a multi-task validation set.
- **Assuming replay buffers are enough without good sampling.** A buffer of 500 random examples is much worse than 500 herding-selected examples. The diversity and representativeness of the buffer matters enormously.
- **Not mixing replay data during LLM fine-tuning.** Many teams fine-tune on a domain dataset without any pre-training data replay and wonder why the model gets dumber on general tasks. Always mix in old data.
- **Forgetting to evaluate emergent capabilities.** An LLM fine-tuned on legal docs might still score well on MMLU but lose chain-of-thought reasoning or safety alignment. Test broadly.
- **Using architecture-based methods for too many tasks.** Progressive neural networks grow linearly with task count. PackNet runs out of capacity. LoRA works for thousands of tasks but doesn't allow cross-task transfer. Plan for scalability.

## Connections

- **→ [Transfer Learning Theory](transfer-learning-theory.md)**: Transfer handles single adaptations; continual handles sequences. EWC is essentially a regularized transfer method.
- **→ [Fine-tuning (Practical)](transfer-learning.md)**: The most common transfer method — understanding its forgetting patterns is critical for continual learning.
- **→ [LoRA & PEFT](../../nlp/fine-tuning/lora-peft.md)**: Parameter-efficient methods are the dominant architecture-based continual learning strategy for LLMs.
- **→ [RLHF](../../nlp/fine-tuning/rlhf-dpo.md)**: RLHF is a continual learning process (model updates based on human feedback). The KL penalty from the reference model is a form of regularization-based continual learning.
- **→ [Self-Supervised Learning](self-supervised-learning.md)**: SSL objectives produce robust representations that often suffer less catastrophic forgetting.
- **→ [Knowledge Distillation](knowledge-distillation.md)**: Distillation is used in generative replay and can serve as a soft target for continual learning.
- **→ [Agent Memory Systems](../../genai/agentic-systems/memory-architectures.md)**: Mem0 and Letta operate at the inference layer, complementing weight-based continual learning.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What causes catastrophic forgetting in neural networks?",
    "options": [
      "The model runs out of GPU memory during sequential training",
      "Gradient descent updates all parameters to minimize the new task\u2019s loss, overwriting weights that were important for previous tasks",
      "New tasks use different input formats than old tasks",
      "The learning rate decays to zero over successive tasks"
    ],
    "correct": 1,
    "explanation": "Neural networks use distributed, overlapping representations \u2014 the same parameters participate in multiple tasks. When training on a new task, gradient descent changes all parameters to minimize the new loss, which destroys the configuration learned for old tasks. This is the stability-plasticity dilemma."
  },
  {
    "question": "In EWC, what does the Fisher information represent?",
    "options": [
      "The variance of the model\u2019s predictions on the new task",
      "The importance of each parameter to the old task, computed as the expected squared gradient of the log-likelihood",
      "The learning rate schedule for optimizing the new task",
      "The covariance between the source and target task losses"
    ],
    "correct": 1,
    "explanation": "The diagonal Fisher information measures how sensitive the old task\u2019s loss is to changes in each parameter. Parameters with high Fisher values were critical for the old task \u2014 changing them causes a large increase in old-task loss. EWC penalizes changes to these parameters proportionally to their Fisher values."
  },
  {
    "question": "Which continual learning approach is most commonly used in production LLM systems?",
    "options": [
      "Progressive neural networks (new column per task)",
      "Experience replay with a large memory buffer",
      "LoRA adapters (parameter-efficient fine-tuning with frozen base model)",
      "Generative replay with a separate language model"
    ],
    "correct": 2,
    "explanation": "LoRA dominates LLM production because it freezes the base model entirely (zero forgetting of the foundation model) while enabling task-specific adaptation through low-rank weight updates. Switching tasks is as simple as swapping the adapter weights. It scales to thousands of tasks and is computationally cheap."
  },
  {
    "question": "What does negative backward transfer (BWT) indicate?",
    "options": [
      "The model is learning new tasks faster than it learned old ones",
      "Learning new tasks has reduced performance on previously learned tasks \u2014 catastrophic forgetting",
      "The model has insufficient capacity for additional tasks",
      "The optimizer is using too high a learning rate"
    ],
    "correct": 1,
    "explanation": "Backward transfer measures how learning task t affects accuracy on tasks 1 through t-1. Negative BWT means old task accuracy decreased \u2014 exactly the catastrophic forgetting problem. The goal of continual learning is to keep BWT at or near zero (perfect retention) while still learning new tasks."
  },
  {
    "question": "Why is external memory (Mem0, Letta) a practical alternative to weight-based continual learning for AI agents?",
    "options": [
      "It requires less training data than model-based methods",
      "It stores knowledge in a separate database without modifying model weights, avoiding interference and forgetting entirely",
      "It uses a larger neural network to store memories implicitly",
      "It automatically fine-tunes the model on new information during idle time"
    ],
    "correct": 1,
    "explanation": "External memory systems decouple knowledge storage from model weights. The model is frozen; knowledge is written and retrieved from a database. This avoids the core challenge of weight-based continual learning (interference and forgetting) entirely. For agents that learn facts and preferences (rather than general capabilities), this is much more reliable and practical."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="continual-learning" data-cards='[
  {"front": "What causes catastrophic forgetting in neural networks?", "back": "Gradient descent updates all parameters to minimize the new task\u2019s loss, overwriting weights important for previous tasks. Neural networks use distributed representations where the same parameters participate in multiple tasks."},
  {"front": "What are the three families of continual learning strategies?", "back": "Regularization-based (EWC, SI: penalize weight changes), replay-based (experience replay, generative replay: mix old and new data), and architecture-based (LoRA, progressive nets: isolate parameters per task)."},
  {"front": "What does backward transfer (BWT) measure?", "back": "BWT measures how learning new tasks affects performance on previously learned tasks. Negative BWT indicates catastrophic forgetting. Zero BWT means perfect retention. This is the primary metric for continual learning."},
  {"front": "How do you prevent forgetting when fine-tuning LLMs for a new domain?", "back": "Three complementary techniques: (1) data replay mixing 10-20% of pre-training data, (2) KL regularization against the original model\u2019s output distribution, (3) LoRA adapters that keep the base model frozen."},
  {"front": "What is spurious forgetting in LLMs?", "back": "Losing capabilities that were not the target of fine-tuning (e.g., losing coding ability after fine-tuning on medical QA). Dangerous because capabilities are interdependent and losses can cascade. Always test on a broad benchmark after any update."},
  {"front": "Why is external memory (Mem0, Letta) preferred over weight-based continual learning for agents?", "back": "External memory stores knowledge in a database without modifying model weights, eliminating interference and forgetting entirely. It is more interpretable, scalable, and practical for storing episodic knowledge rather than general capabilities."},
  {"front": "What is the stability-plasticity dilemma in continual learning?", "back": "The model must balance stability (preserving knowledge of previous tasks) with plasticity (adapting to new tasks). Too much stability prevents learning new tasks; too much plasticity causes catastrophic forgetting of old tasks."},
  {"front": "How does Elastic Weight Consolidation (EWC) prevent catastrophic forgetting?", "back": "EWC identifies parameters important for previous tasks using the Fisher Information Matrix, then adds a quadratic penalty on changes to those parameters during new task learning. Important parameters are \u201celastic\u201d but constrained to stay near their previous values."},
  {"front": "How does experience replay help in continual learning?", "back": "Experience replay stores a small buffer of examples from previous tasks and interleaves them with new task data during training. This prevents the model from overfitting to the new task by periodically rehearsing old patterns."},
  {"front": "What is task-free continual learning and why is it harder?", "back": "In task-free CL, the model does not know when task boundaries occur. It must detect distribution shifts online and decide what to remember or forget without explicit task identifiers, making memory management more challenging."},
  {"front": "How does continual learning apply to LLM agents?", "back": "LLM agents maintain memory across sessions (conversation history, learned tools, user preferences). Key challenges include managing context window limits, updating knowledge without full retraining, and avoiding catastrophic forgetting of past interactions."}
]'></div>

## Sources

- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*.
- Zenke, F., Poole, B., & Ganguli, S. (2017). Continual learning through synaptic intelligence. *ICML*.
- Rusu, A. A., et al. (2016). Progressive neural networks. *arXiv:1606.04671*.
- Mallya, A., & Lazebnik, S. (2018). PackNet: Adding multiple tasks to a single network by iterative pruning. *CVPR*.
- Wang, Z., et al. (2022). Learning to prompt for continual learning. *CVPR*.
- McCloskey, M., & Cohen, N. J. (1989). Catastrophic interference in connectionist networks. *The Psychology of Learning and Motivation*.
- Pellegrini, L., et al. (2020). Latent replay for real-time continual learning. *IROS*.
- Scialom, T., et al. (2022). Fine-tuned language models are continual learners. *EMNLP*.
- Ramasesh, V., et al. (2022). When does fine-tuning work? *NeurIPS*.
- Luo, Y., et al. (2024). MemoryAgentBench: A benchmark for agent memory in continual learning settings.
- Mem0: The memory layer for AI agents. https://mem0.ai
- Letta (formerly MemGPT). https://letta.com


