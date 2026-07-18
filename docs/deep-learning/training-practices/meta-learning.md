---
title: "Meta-Learning"
tags:
  - deep-learning
  - training-practices
  - meta-learning
  - "difficulty: advanced"
  - "company: google"
  - "company: meta"
  - "company: openai"
last_reviewed: 2026-07
---

# Meta-Learning

## TL;DR

Meta-learning frames "learning to learn" as a meta-level optimization: train on many tasks so you can adapt to a new task with few examples. The three families are metric-based (prototypical networks — classify by distance to prototypes), optimization-based (MAML — learn an initialization that fine-tunes quickly), and black-box (recurrent networks that ingest the support set). In 2026, in-context learning (ICL) has eaten most classic use cases — but meta-learning still wins in robotics adaptation, cold-start personalization, and drug discovery where ICL's context window is too small or the data is not text.

## Intuition

You're shown a few photos of a platypus and a few of an echidna — two animals you've never seen. You can probably tell them apart after seeing two or three examples. Meta-learning trains models to develop that ability: not to recognize platypuses, but to learn to distinguish new classes from few examples.

The framing is **episodic**: each training episode constructs a mini-task with a support set (labeled examples) and a query set (what to classify). The model learns across episodes, not across individual data points.

!!! tip "Analogy"
    Meta-learning is like teaching someone to fish instead of giving them fish. The model learns a strategy that lets it adapt quickly — not a fixed mapping from inputs to outputs, but a procedure for producing that mapping from few labeled examples.

## How It Works

### N-Way K-Shot Episodic Framing

Every episode samples $N$ classes (ways) and $K$ examples per class (shots) for the support set, plus additional examples for the query set. The model sees the support set, then makes predictions on the query set. The episode loss trains the model to generalize from few examples.

$N$ is typically 5–20; $K$ is 1–5. A 5-way 1-shot episode means 5 classes, 1 labeled example each. This is harder than 5-way 5-shot.

### Metric-Based Methods

**Prototypical Networks** learn an embedding function $f_\phi$ that maps inputs to a representation space. For each class $c$, the prototype is the mean of its support embeddings:

$$p_c = \frac{1}{|S_c|} \sum_{(x_i, y_i) \in S_c} f_\phi(x_i)$$

Read this as: the prototype for class $c$ is the average embedding of all support examples belonging to that class. Each class's cluster center in embedding space.

???+ eli5 "🧸 Explain Like I'm 5"
    Think of making a recipe for two new animals you just learned about. For each animal, you put your pictures into a blender and the blender outputs a smoothie (the prototype) that captures what that animal looks like. When you see a new picture, you slurp each animal's smoothie and measure which one tastes closer.

Classify a query point $x_q$ by softmax over distances to prototypes:

$$p(y = c \mid x_q) = \frac{\exp(-d(f_\phi(x_q), p_c))}{\sum_{c'} \exp(-d(f_\phi(x_q), p_{c'}))}$$

???+ eli5 "🧸 Explain Like I'm 5"
    After computing the class prototypes (average positions in embedding space), classifying
    a new query image is nearest-neighbor lookup with probability scores. Measure the distance
    from the query to each class centroid. The softmax converts distances to probabilities:
    closer class centroids get higher probability, farther ones get lower. The negative sign
    on the distance flips "closer = smaller number" into "closer = bigger exponent = higher
    probability." If the query is twice as far from class B as class A, class A wins by a
    lot. This is differentiable, so the embedding function f_φ gets gradient signals during
    training that push same-class embeddings closer together and different-class ones apart.

Distance $d$ is typically squared Euclidean. The model learns the embedding such that query points are close to their correct prototype and far from others.

**Matching Networks** are similar but use attention-weighted support examples rather than mean prototypes: the prediction is a weighted combination of support labels, with weights given by cosine similarity between query and support embeddings.

### Optimization-Based Methods

**MAML** (Model-Agnostic Meta-Learning) learns an initialization $\theta$ such that one or a few gradient steps on a new task produces good performance. The inner loop adapts to each task; the outer loop optimizes the initialization across tasks.

**Inner loop** (task-specific adaptation): for task $\mathcal{T}_i$, compute adapted parameters $\theta_i'$:

$$\theta_i' = \theta - \alpha \nabla_\theta \mathcal{L}_{\mathcal{T}_i}(f_\theta)$$

Read this as: start from the shared initialization $\theta$, take one gradient step toward solving task $\mathcal{T}_i$, and call the resulting parameters $\theta_i'$. The learning rate $\alpha$ is typically small.

**Outer loop** (meta-optimization): update the initialization to minimize the loss *after* adaptation:

$$\theta \leftarrow \theta - \beta \nabla_\theta \sum_{\mathcal{T}_i} \mathcal{L}_{\mathcal{T}_i}(f_{\theta_i'})$$

???+ eli5 "🧸 Explain Like I'm 5"
    MAML's trick is learning a starting point so good that a single step in any direction
    lands you on solid ground. The inner loop says: "for each new task, take one step from
    the shared weights θ using that task's gradient." The outer loop says: "after all tasks
    have done their inner step, check how well the adapted weights performed on fresh examples
    from each task — and update θ to make that after-one-step performance better." The
    gradient flows through the inner step (a gradient through a gradient), so θ is nudged
    toward a position where one step in any task direction quickly reaches good performance.
    It's like training to be a fast learner, not just a good performer on today's tasks.

Read this as: after adapting to each task, compute the loss on fresh query examples from that task using the adapted parameters. Then backpropagate through the entire inner-loop gradient step to update the initialization. This is a gradient through a gradient — a second-order derivative.

| Symbol | Meaning |
|---|---|
| $\theta$ | meta-learned initialization |
| $\theta_i'$ | task-adapted parameters |
| $\alpha$ | inner loop learning rate |
| $\beta$ | outer loop learning rate (meta step size) |
| $\mathcal{L}_{\mathcal{T}_i}$ | loss on task $\mathcal{T}_i$ |

The MAML gradient requires computing Hessian-vector products. **First-order MAML (FOMAML)** drops the second-order terms and still works well in practice — the Reptile algorithm simplifies this further by just moving the initialization toward the task-specific parameters.

???+ eli5 "🧸 Explain Like I'm 5"
    MAML is like learning to walk in any pair of shoes. Instead of learning just one pair (one model),
    you practice with different pairs every day. Each day you make a tiny adjustment to your stride
    to fit that day's shoes. After lots of practice, you've learned a starting stance that works
    well for almost any new pair of shoes — just one small adjustment and you're walking smoothly.
    The inner loop is the daily adjustment; the outer loop is the practice across many days.

### Black-Box Methods

Instead of a gradient-based adaptation, black-box meta-learners use a recurrent network (e.g., LSTM) or hypernetwork to ingest the entire support set and output task-specific parameters or predictions. The model processes support examples sequentially, accumulating a hidden state that represents the task, then uses that state to classify query points.

These are simpler to implement than MAML but less sample-efficient and harder to analyze. They work best when the task structure is highly regular and the support set is small.

## The Honest 2026 Note: ICL Ate Most Use Cases

In-context learning (ICL) — prefixing a few examples in a transformer's context window — achieves few-shot performance that matches or exceeds classic meta-learning on NLP tasks. The transformer's attention mechanism implicitly implements a meta-learning algorithm: the support examples are "stored" in the context, and the model's forward pass computes an adaptation.

Why ICL won:
- **No meta-training loop required** for the base model. Pre-training a single large model is cheaper than episodic training.
- **Scalability**: larger models get better at ICL without dedicated meta-training.
- **Flexibility**: swap support sets without retraining.

Where classic meta-learning survives:
- **Robotics**: you can't put robot trajectories in a language model's context window. The data is non-textual, high-dimensional, and the adaptation is at the policy level, not the token level.
- **Cold-start personalization**: recommendation models need to adapt to new users from their first few clicks. MAML-based personalization beats ICL because the model structure (including the embedding layers) adapts, not just the attention.
- **Drug discovery**: molecular property prediction with very few labeled compounds. ICL requires a pre-trained language model; molecular data may not fit that format well.

## Visual Explanation

```mermaid
graph TD
    subgraph "Episodic Training"
        E1[Episode 1] --> M[Meta-Learner f_θ]
        E2[Episode 2] --> M
        E3[Episode 3] --> M
        M --> L[Meta-Loss]
        L --> U[Update θ]
    end

    subgraph "Episode Structure"
        S[Support Set<br/>N classes × K examples] --> P[Compute Prototypes<br/>or Adapt Parameters]
        Q[Query Set] --> P
        P --> Pred[Predict Query Labels]
        Pred --> Loss[Episode Loss]
    end

    subgraph "Families"
        MB[Metric-Based<br/>Prototypical Nets]
        OB[Optimization-Based<br/>MAML]
        BB[Black-Box<br/>LSTM Meta-Learner]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

```mermaid
graph LR
    subgraph "MAML Inner/Outer"
        θ[Initial θ] -->|Inner step: α| θ1[θ₁' for Task 1]
        θ -->|Inner step: α| θ2[θ₂' for Task 2]
        θ1 --> L1[Loss on Task 1 Queries]
        θ2 --> L2[Loss on Task 2 Queries]
        L1 -->|Outer step: β| θ_new[Updated θ]
        L2 -->|Outer step: β| θ_new
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### Prototypical Network on Toy Data

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class PrototypicalNetwork(nn.Module):
    """Simple prototypical network for 5-way K-shot classification."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self, support: torch.Tensor, query: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute prototypes and classify queries.

        Args:
            support: (N * K, D) support embeddings
            query: (N * Q, D) query embeddings

        Returns:
            logits: (N * Q, N) class logits
            prototypes: (N, D) class prototypes
        """
        support_emb = self.encoder(support)
        query_emb = self.encoder(query)

        # Compute prototypes: one per class
        N, K = support.shape[0] // 5, support.shape[0] // 5
        # Assume support is ordered by class
        prototypes = support_emb.view(5, -1, support_emb.size(-1)).mean(dim=1)

        # Squared Euclidean distance from queries to prototypes
        dists = torch.cdist(query_emb, prototypes, p=2) ** 2
        logits = -dists  # negative distance = similarity

        return logits, prototypes


def create_episode(
    n_way: int, k_shot: int, q_query: int, dim: int, n_classes: int, rng: np.random.Generator
):
    """Create an N-way K-shot episode with synthetic Gaussian data."""
    # Sample N classes
    classes = rng.choice(n_classes, n_way, replace=False)

    all_support, all_query = [], []
    support_labels, query_labels = [], []

    for i, cls in enumerate(classes):
        # Each class has a different mean in dim space
        mean = rng.randn(dim) * 2 + cls * 0.5
        cov = np.eye(dim) * 0.3

        # K support + Q query examples
        n_total = k_shot + q_query
        samples = rng.multivariate_normal(mean, cov, size=n_total)

        all_support.append(samples[:k_shot])
        all_query.append(samples[k_shot:])
        support_labels.extend([i] * k_shot)
        query_labels.extend([i] * q_query)

    support = torch.tensor(np.concatenate(all_support), dtype=torch.float32)
    query = torch.tensor(np.concatenate(all_query), dtype=torch.float32)
    query_labels = torch.tensor(query_labels, dtype=torch.long)

    return support, query, query_labels


def train_protonet(
    n_episodes: int = 2000,
    n_way: int = 5,
    k_shot: int = 5,
    q_query: int = 10,
    input_dim: int = 64,
    hidden_dim: int = 128,
    output_dim: int = 64,
):
    """Train a prototypical network."""
    model = PrototypicalNetwork(input_dim, hidden_dim, output_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(42)

    for episode in range(n_episodes):
        support, query, query_labels = create_episode(
            n_way, k_shot, q_query, input_dim, n_classes=20, rng=rng
        )

        logits, prototypes = model(support, query)
        loss = F.cross_entropy(logits, query_labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if episode % 500 == 0:
            preds = logits.argmax(dim=1)
            acc = (preds == query_labels).float().mean().item()
            print(f"Episode {episode}: loss={loss.item():.4f}, acc={acc:.3f}")

    return model


if __name__ == "__main__":
    model = train_protonet()
    print("Training complete.")
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **MAML in two minutes**: "learn an initialization that adapts in one gradient step. Inner loop fine-tunes per task; outer loop optimizes the initialization across tasks. Needs second-order gradients for the full version."
    - **Meta-learning vs. transfer learning**: transfer learns a fixed representation; meta-learning learns a *procedure* for adapting. The difference matters when you have many diverse tasks, not just one downstream task.
    - **ICL as implicit meta-learning**: transformers attending over support examples implement a learned adaptation algorithm. This is the dominant form of few-shot learning in 2026.

**Common question phrasings:**

- "Explain MAML in two minutes — what's the inner loop and outer loop?"
- "Is few-shot prompting meta-learning? Argue both sides."
- "When would you use prototypical networks vs. MAML?"
- "Your recommendation system has cold-start users with 3 clicks — design the adaptation strategy."
- "Meta-learning is said to be dead — do you agree and why?"
- "Compare the sample efficiency of metric-based vs. optimization-based meta-learning."
- "How would you adapt a robot arm to a new task from 5 human demonstrations?"
- "Why can't you just use ICL for robotics control?"

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Confusing meta-learning with transfer learning**: Transfer learning fine-tunes a single pre-trained model on a target task. Meta-learning trains across many tasks so the model can adapt to *any* new task quickly. Different goals, different data requirements.
    - **Ignoring the episodic assumption**: Meta-learning assumes the test distribution matches the episode distribution. If test episodes have different N or K or class structure than training, performance collapses.
    - **Assuming MAML's inner loop must be one step**: Multi-step inner loops are more expressive but require storing the full gradient path through multiple steps. In practice, 1-3 steps work well.
    - **Overlooking the computational cost of MAML**: The second-order gradient requires computing Hessian-vector products. First-order approximations (FOMAML, Reptile) are cheaper and often close in performance.
    - **Treating all black-box methods the same**: Some ingest the full support set as a sequence (slow, order-dependent), others use set-input architectures (DeepSets, Transformer) that are permutation-invariant. The latter is strictly better.

## Connections

- **[Transfer Learning](transfer-learning.md)**: Standard transfer fine-tunes one model for one task. Meta-learning fine-tunes many models for many tasks within a meta-optimization loop.
- **[Transfer Learning Theory](transfer-learning-theory.md)**: Theoretical bounds on when representations transfer — meta-learning can be viewed as optimizing for transferability ex ante.
- **[GPT Family](../../nlp/language-models/gpt-family.md)**: In-context learning as implicit meta-learning — the GPT architecture's attention mechanism computes an implicit adaptation.
- **[Continual Learning](continual-learning.md)**: Meta-learning can mitigate catastrophic forgetting by learning how to update without overwriting — related but distinct problem.
- **[Self-Supervised Learning](self-supervised-learning.md)**: Pre-training tasks can be structured as a meta-learning problem (e.g., Jigsaw as "learn to solve many puzzles").

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In MAML, what does the inner loop optimize and what does the outer loop optimize?", "options": ["Inner loop optimizes the meta-initialization; outer loop adapts to each task", "Inner loop adapts to each task by taking gradient steps from the initialization; outer loop optimizes the initialization to make adaptation effective", "Both loops optimize the same objective with different learning rates", "Inner loop is for validation; outer loop is for training"], "correct": 1, "explanation": "The inner loop computes task-specific parameters \u03b8_i\u2019 = \u03b8 - \u03b1\u2207L(f_\u03b8) for each task. The outer loop updates the initialization \u03b8 to minimize the loss after adaptation: \u03b8 \u2190 \u03b8 - \u03b2\u2207\u03a3L_Ti(f_\u03b8_i\u2019). The outer loop\u2019s gradient goes through the inner loop\u2019s gradient step (second-order)."}, {"question": "What is the fundamental difference between prototypical networks and MAML?", "options": ["Prototypical networks use metric-based classification (distance to prototypes) to generalize to new classes; MAML uses gradient-based adaptation to fine-tune parameters", "Prototypical networks are only for images; MAML works for all modalities", "MAML requires a separate model per task; prototypical networks do not", "They are equivalent methods with different names"], "correct": 0, "explanation": "Prototypical networks learn an embedding space where new classes can be distinguished by distance to their support-set prototypes. No parameter update is needed for new tasks \u2014 just compute prototypes and classify. MAML explicitly computes gradient updates for each new task, adapting the model\u2019s parameters. This makes MAML more flexible (any differentiable model) but more expensive."}, {"question": "Why has in-context learning (ICL) largely replaced classic meta-learning for NLP tasks?", "options": ["ICL does not require any labeled data while meta-learning does", "ICL requires no meta-training loop \u2014 a single pre-trained transformer can adapt to new tasks by processing examples in its context, which is cheaper and more flexible than episodic training", "ICL is only useful for small models; meta-learning works better for large models", "ICL and meta-learning are mathematically identical"], "correct": 1, "explanation": "ICL leverages a pre-trained transformer\u2019s attention mechanism to \"adapt\" to new tasks from context examples. No dedicated meta-training phase is needed. Classic meta-learning requires an expensive episodic training loop where tasks must be sampled and gradients propagated through the adaptation procedure. For NLP, scaling the base model and using ICL achieves comparable or better few-shot performance at lower training cost."}, {"question": "In a 5-way 1-shot episode, how many total support examples does the model see before classifying queries?", "options": ["5", "1", "10", "25"], "correct": 0, "explanation": "5-way refers to 5 classes; 1-shot means 1 example per class. The support set has 5 \u00d7 1 = 5 examples total. The query set typically has additional examples per class for evaluation within the episode."}, {"question": "When would you choose meta-learning over transfer learning for a cold-start recommendation problem?", "options": ["Always \u2014 meta-learning is strictly better than transfer learning", "When you have access to many previous users\u2019 adaptation trajectories (user history \u2192 personalization), meta-learning can learn a personalization strategy that transfer learning\u2019s single fine-tune cannot capture", "Never \u2014 transfer learning is always more sample-efficient", "When the number of users is small"], "correct": 1, "explanation": "Transfer learning fine-tunes one model for one target task. Meta-learning requires many similar tasks (many users) and learns how to adapt to any new user. If you have 10,000 users who each personalized a recommendation model from their first clicks, meta-learning can learn a personalization procedure. With only one target domain, transfer learning is simpler and sufficient."}]'>
</div>

<div class="flashcard-deck" data-deck-id="meta-learning" data-cards='[
  {"front": "What are the three families of meta-learning?", "back": "Metric-based (prototypical networks classify by distance to prototypes), optimization-based (MAML learns an initialization that fine-tunes quickly), and black-box (recurrent networks that ingest the support set)."},
  {"front": "What is the episodic framing in meta-learning?", "back": "Each episode constructs a mini-task with a support set (labeled examples) and a query set (what to classify). The model learns across episodes, not individual data points."},
  {"front": "How does MAML's inner and outer loop work?", "back": "Inner loop adapts to each task by taking gradient steps from the shared initialization. Outer loop optimizes the initialization to minimize the loss after adaptation across all tasks."},
  {"front": "What is the key difference between prototypical networks and MAML?", "back": "Prototypical networks use metric-based classification via distance to support-set prototypes with no parameter update needed. MAML explicitly computes gradient updates for each new task."},
  {"front": "Why has in-context learning (ICL) largely replaced classic meta-learning for NLP?", "back": "ICL requires no meta-training loop, scales with model size, and allows swapping support sets without retraining, making it cheaper and more flexible."},
  {"front": "Where does classic meta-learning still beat ICL?", "back": "In robotics (non-textual data), cold-start personalization (model structure adapts), and drug discovery (few labeled compounds that do not fit text format)."},
  {"front": "What is the difference between meta-learning and transfer learning?", "back": "Transfer learning fine-tunes a single pre-trained model for one target task. Meta-learning trains across many tasks so the model can adapt to any new task quickly."}
]'></div>

