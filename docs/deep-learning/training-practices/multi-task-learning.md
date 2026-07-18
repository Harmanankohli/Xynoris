---
title: "Multi-Task Learning"
tags:
  - deep-learning
  - training-practices
  - multi-task
  - "difficulty: advanced"
  - "company: google"
  - "company: meta"
  - "company: openai"
last_reviewed: 2026-07
---

# Multi-Task Learning

## TL;DR

Multi-task learning (MTL) trains one model on multiple related tasks simultaneously, sharing representations across tasks. The reward is data efficiency and better generalization — the shared backbone learns features useful for all tasks. The challenge is balancing task competition: gradients may conflict, one task may dominate, and negative transfer can make performance worse than training separately. Architecture has progressed from hard parameter sharing through shared-bottom towers to Mixture-of-Experts (MMoE, PLE). In 2026, instruction tuning is MTL at massive scale — thousands of tasks, one model, with careful data mixing replacing architecture as the primary knob.

## Intuition

A ranking model predicting click-through rate (CTR) and conversion rate (CVR) shares the same user and item features. Instead of training two separate models, you train one model with two output heads. The shared layers learn representations useful for both tasks; only the final task-specific layers diverge. If CTR and CVR require similar low-level patterns (user engagement, item popularity), sharing those layers is more data-efficient than learning them twice.

The catch: sometimes the tasks compete. CTR optimization may favor clickbait; CVR optimization favors genuine purchase intent. Gradient conflict means optimizing one head hurts the other.

!!! tip "Analogy"
    MTL is like a single employee handling customer support and sales. Both roles need product knowledge, communication skills, and system access (shared layers). But the scripts differ, and sometimes helping a customer (support) conflicts with upselling (sales). You need the right architecture to share what's useful and separate what conflicts.

## How It Works

### Architecture Progression

#### Hard Parameter Sharing

The most common and simplest MTL architecture. All tasks share the same hidden layers, with separate output heads per task. This reduces overfitting — the shared layers must work for all tasks, which acts as a strong regularizer.

Shared bottom: $h = f_{\text{shared}}(x)$, then $y_k = g_k(h)$ for each task $k$. Simple, works when tasks are closely related, fails when they conflict.

#### Soft Parameter Sharing

Each task has its own parameters, but a regularizer (e.g., $\ell_2$ distance, trace norm) encourages them to be similar. More flexible than hard sharing — each task can specialize — but has $O(K)$ parameters (one model per task). Cross-stitch networks learn linear combinations of task-specific hidden states.

#### Shared-Bottom → MMoE → PLE Progression

**Shared-bottom** is the baseline: one shared network, $K$ task towers. Cheap but brittle.

**MMoE (Multi-gate Mixture-of-Experts)** replaces the single shared bottom with multiple expert networks and a per-task gating network. Each task learns which experts to route through:

$$y_k = g_k(x) \cdot E(x)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a hospital where several specialists (experts) can each read an X-ray and give their
    opinion. MMoE has multiple expert networks that all see the same input x. Each task (say,
    classifying tumor type vs. estimating patient age) has its own receptionist gating network
    g_k that decides how much weight to give each specialist's opinion. The final prediction for
    task k is a blend of all the experts weighted by that task's gate. Task A might rely heavily
    on Experts 1 and 3; Task B on Experts 2 and 4. This lets related tasks share useful
    knowledge through common experts while letting each task route to the experts that help it
    most — much better than forcing all tasks through one shared bottleneck.

where $E(x)$ is the vector of expert outputs and $g_k(x)$ is the softmax gating vector for task $k$.

Read this as: for each task $k$, compute a weighted combination of expert outputs, where the weights depend on the input $x$. The gating network $g_k$ learns which experts are relevant for task $k$.

| Symbol | Meaning |
|---|---|
| $E(x)$ | expert outputs $[e_1(x), \ldots, e_m(x)]$ |
| $g_k(x)$ | $\text{softmax}(W_k x)$ — task-$k$ gate vector over $m$ experts |
| $y_k$ | prediction for task $k$ |

MMoE is the industry standard for multi-objective ranking. It handles task conflict naturally: if two tasks need different features, they learn different routing patterns through the experts.

???+ eli5 "🧸 Explain Like I'm 5"
    MMoE is like having a team of specialists (experts) and each task has its own manager who picks which specialists to listen to. CTR's manager might mostly listen to the "attention-grabbing" specialist, while CVR's manager listens to the "trustworthy" specialist. The same team serves both tasks, but each task assembles its own advisory panel for every input.

**PLE (Progressive Layered Extraction)** extends MMoE with multiple layers of experts and task-specific experts. Experts are organized hierarchically: shared experts at early layers, task-specific experts at later layers. The routing becomes deeper and more expressive. PLE improves on MMoE when tasks share some features at low levels but diverge at high levels.

```mermaid
graph TD
    subgraph "MMoE Architecture"
        X[Input x] --> G1[Gate: Task A]
        X --> G2[Gate: Task B]
        X --> E1[Expert 1]
        X --> E2[Expert 2]
        X --> E3[Expert 3]
        E1 --> M1[Weighted Sum - Task A]
        E2 --> M1
        E3 --> M1
        G1 --> M1
        E1 --> M2[Weighted Sum - Task B]
        E2 --> M2
        E3 --> M2
        G2 --> M2
        M1 --> T1[Task A Tower]
        M2 --> T2[Task B Tower]
        T1 --> O1[Output A]
        T2 --> O2[Output B]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Optimization Pathologies

#### Negative Transfer

Adding a task should help, not hurt. Negative transfer occurs when the shared representation learned with an extra task is worse for the original task than training alone. Causes: task labels are noisy, the task distribution is very different, or the extra task adds spurious correlations.

Diagnosis: train task A alone as baseline, then train A+B together. If A's performance drops, you have negative transfer. Mitigations: soft parameter sharing, gradient filtering, or removing the problematic task.

#### Gradient Conflict (PCGrad Intuition)

When task gradients point in opposing directions, updating the shared parameters for one task hurts the other. **PCGrad (Project Conflicting Gradients)** resolves conflicts by projecting each task's gradient onto the normal plane of any conflicting task's gradient.

Intuition: if gradient $g_1$ from task 1 and $g_2$ from task 2 have a negative dot product (they conflict), PCGrad replaces $g_1$ with $g_1 - \text{proj}_{g_2}(g_1)$ — the component of $g_1$ orthogonal to $g_2$, removing the conflicting direction. This prevents one task from undoing the other's progress.

#### Loss Balancing

Tasks have different loss scales. A task with loss 100.0 dominates gradient magnitude over a task with loss 0.1. Solutions:

- **Uncertainty weighting**: learn a task-specific noise parameter $\sigma_k$ for each task. The total loss is $\sum_k \frac{1}{2\sigma_k^2} \mathcal{L}_k + \log \sigma_k$. Tasks with high uncertainty (noise) get downweighted automatically.
- **Gradient normalization (GradNorm)**: adjust task weights so gradient magnitudes are balanced across tasks.
- **Dynamic weight averaging**: set task weights proportional to the inverse of each task's loss ratio (current loss / initial loss).

The simplest baseline that works: normalize each task's loss to be roughly $O(1)$ by dividing by the single-task baseline loss.

### Relationship to Instruction Tuning

Instruction tuning — training a single LLM on thousands of diverse tasks (summarization, QA, translation, coding, etc.) — is MTL at massive scale. The shared transformer backbone learns general language understanding; the training mixing ratio determines which tasks the model masters.

The optimization pathologies are the same: data-rich tasks (code, QA) can dominate, data-poor tasks (rare languages) get neglected. The MTL solution is also the same: careful data mixing, loss scaling, and periodic evaluation on all tasks.

The difference: architecture. LLMs don't use MMoE-style gating per task; they use a single decoder for all tasks, with the task identity communicated through the prompt. This works because the prompt acts as a "task gate" — the model learns to route its computations differently depending on the instruction. This is MTL where the input conditioning replaces architectural routing.

## Visual Explanation

```mermaid
graph TD
    subgraph "Hard Parameter Sharing"
        X1[Input] --> S1[Shared Layers]
        S1 --> T1A[Head A]
        S1 --> T1B[Head B]
    end
    subgraph "MMoE"
        X2[Input] --> G2A[Gate A]
        X2 --> G2B[Gate B]
        X2 --> E2[Experts 1..m]
        E2 --> M2A[Weighted Sum A]
        E2 --> M2B[Weighted Sum B]
        G2A --> M2A
        G2B --> M2B
        M2A --> H2A[Tower A]
        M2B --> H2B[Tower B]
    end
    subgraph "Instruction Tuning as MTL"
        X3["Input + Prompt<br/>(task as context)"] --> T3[Transformer Decoder]
        T3 --> O3[Output]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### MMoE Forward Pass with Two Task Heads

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class MMoE(nn.Module):
    """Multi-gate Mixture-of-Experts for two-task learning.

    Args:
        input_dim: input feature dimension
        num_experts: number of expert sub-networks
        expert_hidden_dim: hidden dim of each expert
        tower_hidden_dim: hidden dim of each task tower
        num_tasks: number of tasks (default 2)
    """

    def __init__(
        self,
        input_dim: int,
        num_experts: int = 4,
        expert_hidden_dim: int = 64,
        tower_hidden_dim: int = 32,
        num_tasks: int = 2,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_tasks = num_tasks

        # Expert networks (shared across tasks)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden_dim),
                nn.ReLU(),
                nn.Linear(expert_hidden_dim, expert_hidden_dim),
            )
            for _ in range(num_experts)
        ])

        # Gating networks (one per task)
        self.gates = nn.ModuleList([
            nn.Linear(input_dim, num_experts)
            for _ in range(num_tasks)
        ])

        # Task towers
        self.towers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(expert_hidden_dim, tower_hidden_dim),
                nn.ReLU(),
                nn.Linear(tower_hidden_dim, 1),
            )
            for _ in range(num_tasks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, input_dim)

        Returns:
            outputs: (batch, num_tasks)
        """
        # Expert outputs: (batch, num_experts, expert_hidden_dim)
        expert_outs = torch.stack(
            [expert(x) for expert in self.experts], dim=1
        )

        outputs = []
        for k in range(self.num_tasks):
            # Gate: (batch, num_experts) -> softmax
            gate_weights = F.softmax(self.gates[k](x), dim=-1)  # (batch, num_experts)
            gate_weights = gate_weights.unsqueeze(-1)  # (batch, num_experts, 1)

            # Weighted sum of experts: (batch, expert_hidden_dim)
            task_input = (gate_weights * expert_outs).sum(dim=1)

            # Task tower
            task_out = self.towers[k](task_input)
            outputs.append(task_out)

        return torch.cat(outputs, dim=-1)


def uncertainty_weighted_loss(
    losses: torch.Tensor, log_vars: torch.Tensor
) -> torch.Tensor:
    """Multi-task loss with uncertainty weighting.

    Args:
        losses: (num_tasks,) per-task losses
        log_vars: (num_tasks,) log of task noise parameters

    Returns:
        Scalar weighted loss.
    """
    # L_total = sum_k (1/(2*sigma_k^2)) * L_k + log(sigma_k)
    precision = torch.exp(-log_vars)
    return (precision * losses + 0.5 * log_vars).sum()


# --- Demo ---
if __name__ == "__main__":
    torch.manual_seed(42)
    model = MMoE(input_dim=16, num_experts=4, num_tasks=2)

    # Synthetic data: 2-task input
    x = torch.randn(32, 16)
    y1 = torch.randn(32, 1)  # CTR-style target
    y2 = torch.randn(32, 1)  # CVR-style target

    out = model(x)
    loss1 = F.mse_loss(out[:, 0:1], y1)
    loss2 = F.mse_loss(out[:, 1:2], y2)

    # Uncertainty-weighted total loss
    log_vars = torch.nn.Parameter(torch.zeros(2))
    total_loss = uncertainty_weighted_loss(
        torch.stack([loss1, loss2]), log_vars
    )

    print(f"Task 1 loss: {loss1.item():.4f}")
    print(f"Task 2 loss: {loss2.item():.4f}")
    print(f"Weighted total loss: {total_loss.item():.4f}")
    print(f"Learned noise params: {log_vars.exp().detach().numpy()}")
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **MMoE is the canonical architecture** for multi-objective ranking. Know the components: experts (shared feature extractors), per-task gates (which experts matter for this task), and task towers.
    - **Negative transfer is the key failure mode**: more tasks is not always better. Diagnose it, fix it with gradient surgery or task grouping.
    - **Instruction tuning = MTL**: frame it as MTL where the prompt is the task gate. This shows you connect old and new ideas.

**Common question phrasings:**

- "CTR and CVR in one ranking model — architecture and pitfalls?"
- "Your shared-bottom model for two tasks performs worse than two separate models. Why and what do you do?"
- "Design a recommendation model that predicts clicks, conversions, and dwell time — how do you handle conflicting gradients?"
- "Explain MMoE's gating mechanism. What if a task always uses all experts equally?"
- "What is negative transfer and how do you detect it?"
- "How is instruction tuning related to multi-task learning? Where does the analogy break?"
- "Your loss for task A is 100x larger than task B. How do you balance them?"
- "Compare hard parameter sharing to MMoE for 10 tasks with varying data sizes."

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Assuming more tasks always helps MTL**: Negative transfer is real. If task A's data is noisy or its distribution differs from task B, training together hurts both. Always compare MTL to single-task baselines.
    - **Ignoring loss scale differences**: A task with loss 100 will dominate gradients over a task with loss 0.1, even if both are equally important. Always normalize losses or use uncertainty weighting.
    - **Using uniform expert routing as a diagnostic**: If all gates always output uniform weights, the MMoE collapses to a shared-bottom. The experts are redundant. This indicates the tasks don't need the routing flexibility.
    - **Confusing MTL with transfer learning**: MTL trains all tasks simultaneously; transfer learning trains sequentially. MTL's shared representations are learned jointly, not inherited.
    - **Treating all multi-objective problems as MTL**: Some objectives (e.g., latency, fairness) are constraints, not tasks. Don't add them as output heads — enforce them through architecture or post-processing.
    - **Overlooking task data imbalance**: A task with 100M examples dominates a task with 10K examples. Under-sample the large task or up-weight the small one.

## Connections

- **[Multi-Objective Ranking](../../ml-system-design/recommendation-systems/multi-objective-ranking.md)**: MMoE and PLE are the architectures underlying every major multi-objective ranking system. This page is the theory; that page is the system design.
- **[Transfer Learning](transfer-learning.md)**: MTL is one form of transfer — inductive transfer via shared parameters. Fine-tuning a pre-trained model is sequential transfer.
- **[Distributed Training](distributed-training.md)**: MTL with many tasks and many experts is computationally expensive — expert parallelism is an active research area.
- **[Instruction Tuning](../../nlp/fine-tuning/instruction-tuning.md)**: Instruction tuning is MTL where the task is specified in the prompt. The same optimization challenges (data mixing, loss balancing) apply.
- **[Continual Learning](continual-learning.md)**: Adding tasks sequentially without forgetting previous ones — the temporal version of MTL.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key architectural innovation of MMoE over shared-bottom in multi-task learning?", "options": ["MMoE uses deeper networks for each task", "MMoE replaces the single shared bottom with multiple expert networks and per-task gating, allowing each task to learn different input representations from the same set of experts", "MMoE trains each task separately and averages the predictions", "MMoE uses attention to weight input features"], "correct": 1, "explanation": "Shared-bottom forces all tasks to use the same representation from a single shared network. MMoE has multiple expert networks and each task has its own gate that learns which experts are relevant for that task. This allows tasks to share computation where useful (same experts) but route differently where they diverge (different gate weights)."}, {"question": "What is negative transfer in multi-task learning?", "options": ["The sum of task losses being higher than individual losses", "A task\u2019s performance being worse when trained with other tasks than when trained alone", "The model forgetting task A when trained on task B", "Gradients from different tasks having negative dot products"], "correct": 1, "explanation": "Negative transfer means the shared representation learned with auxiliary tasks is worse for the original task than training alone. Causes include noisy labels in the auxiliary task, distribution mismatch, or the auxiliary task teaching spurious correlations. Diagnosis requires comparing single-task vs. multi-task performance."}, {"question": "How does uncertainty weighting balance losses in multi-task learning?", "options": ["It assigns higher weights to tasks with higher accuracy", "It learns a noise parameter \u03c3_k per task; the loss for each task is divided by 2\u03c3_k^2 plus a log\u03c3_k regularizer. Tasks with high noise (uncertainty) get automatically downweighted", "It normalizes all losses to have unit variance", "It uses gradient clipping to prevent any task from dominating"], "correct": 1, "explanation": "Uncertainty weighting treats each task\u2019s output as having task-specific noise. The total loss is L_total = \u03a3 (1/(2\u03c3_k^2)) L_k + log \u03c3_k. Tasks with high noise \u03c3_k have their loss downweighted (divided by larger \u03c3_k^2), and the log \u03c3_k term prevents \u03c3_k from growing unbounded. This is principled and automatic \u2014 no manual tuning."}, {"question": "In what sense is instruction tuning (fine-tuning an LLM on many tasks) a form of multi-task learning?", "options": ["Instruction tuning is unrelated to MTL because LLMs use a single decoder for all tasks", "Instruction tuning is MTL where the task identity is communicated through the prompt rather than through a gating architecture. The shared transformer backbone learns representations useful across all tasks, and the prompt acts as an implicit task selector", "Instruction tuning is MTL applied only to language tasks", "Instruction tuning uses a separate loss function per task unlike standard MTL"], "correct": 1, "explanation": "Instruction tuning trains a single model on thousands of tasks (summarization, QA, coding, etc.) by formatting each example as a task description + input. The shared transformer learns general-purpose representations; the prompt conditions the model on which task to perform. This is functionally MTL with in-context task routing rather than architectural gating."}, {"question": "What does PCGrad (Project Conflicting Gradients) do when two tasks produce gradients with negative dot product?", "options": ["It averages the two gradients", "It discards both gradients and uses the previous step\u2019s update", "It removes the conflicting component of each gradient by projecting it orthogonal to the other, preventing one task from undoing the other\u2019s progress", "It increases the learning rate to escape the conflict"], "correct": 2, "explanation": "PCGrad detects conflicting gradients (negative cosine similarity). For each pair of tasks, if g_i \u00b7 g_j < 0, it replaces g_i with g_i - proj_{g_j}(g_i) \u2014 the component of g_i orthogonal to g_j. This removes the part of g_i that conflicts with g_j while preserving the part that helps task i. The resulting updates are guaranteed to have non-negative dot products, preventing gradient conflict."}]'>
</div>

<div class="flashcard-deck" data-deck-id="multi-task-learning" data-cards='[
  {"front": "What is the key architectural innovation of MMoE over shared-bottom?", "back": "MMoE replaces the single shared bottom with multiple expert networks and per-task gating, allowing each task to learn different input representations from the same set of experts."},
  {"front": "What is negative transfer in multi-task learning?", "back": "A task performs worse when trained with other tasks than when trained alone. Causes include noisy labels, distribution mismatch, or spurious correlations from auxiliary tasks."},
  {"front": "How does uncertainty weighting balance losses in multi-task learning?", "back": "It learns a noise parameter per task; each loss is divided by twice the noise squared plus a log regularizer. High-noise tasks are automatically downweighted."},
  {"front": "What is gradient conflict and how does PCGrad resolve it?", "back": "When task gradients point in opposing directions, PCGrad projects each gradient onto the normal plane of conflicting gradients, removing the direction that would hurt the other task."},
  {"front": "How is instruction tuning related to multi-task learning?", "back": "Instruction tuning is MTL at massive scale where the prompt acts as a task gate, routing model computations differently depending on the instruction."},
  {"front": "What is the difference between hard and soft parameter sharing?", "back": "Hard sharing uses one shared network with separate output heads per task. Soft sharing gives each task its own parameters with regularization encouraging similarity between them."},
  {"front": "When might all gates in MMoE output uniform weights and what does it indicate?", "back": "Uniform gate weights mean MMoE has collapsed to a shared-bottom model, indicating the tasks do not need the routing flexibility that MMoE provides."}
]'></div>

