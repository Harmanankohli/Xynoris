---
title: "GPT Family"
tags:
  - nlp
  - language-models
  - gpt
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# GPT Family

Decoder-only autoregressive language models that scale from 117M to rumored trillions of parameters, demonstrating that next-token prediction at sufficient scale produces emergent capabilities like reasoning, code generation, and in-context learning.

## GPT Evolution

```mermaid
flowchart LR
    GPT1["GPT-1<br/>12 layers"] --> GPT2["GPT-2<br/>48 layers"]
    GPT2 --> GPT3["GPT-3<br/>96 layers"]
    GPT3 --> Instruct["InstructGPT<br/>RLHF"]
    Instruct --> GPT4["GPT-4<br/>MoE"]
    GPT4 --> GPT4o["GPT-4o<br/>Multimodal"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

GPT models use a decoder-only Transformer with causal masking to predict the next token given all previous tokens. GPT-1 proved the pre-train/fine-tune paradigm for generation tasks. GPT-2 showed zero-shot capability by scaling up. GPT-3 introduced in-context learning (few-shot prompting without fine-tuning), and GPT-3.5/ChatGPT added RLHF for instruction following. GPT-4 is a multimodal system with reportedly a mixture-of-experts architecture. The core thesis: a sufficiently large model trained on enough data with next-token prediction learns to do almost anything.

## Intuition

Imagine an apprentice writer who has read essentially the entire internet. Given any opening — a question, a code snippet, a poem's first line — they can continue it plausibly because they've seen similar patterns millions of times. They don't "understand" in a human sense, but their pattern completion is so sophisticated that it looks like understanding.

The GPT family's bet is simple: if you make the apprentice read more, write more practice continuations, and give them a bigger brain (more parameters), their continuations become not just plausible but genuinely useful. GPT-3's in-context learning is the breakthrough moment — the model can learn a new task from just a few examples in the prompt, no gradient updates needed.

## How It Works

### Core Architecture: Causal Decoder

All GPT models share the same fundamental architecture — stacked Transformer decoder blocks with **causal (left-to-right) masking**:

```mermaid
graph TD
    subgraph "GPT Architecture (All Versions)"
        A[Input Tokens] --> B[Token Embedding + Positional Embedding]
        B --> C["Causal Transformer Decoder Block ×L"]
        C --> D[Layer Norm]
        D --> E[Linear Head → Softmax]
        E --> F[Next Token Probabilities]
    end

    subgraph "Decoder Block"
        G[Input] --> H[Masked Multi-Head Self-Attention]
        H --> I["Add & Norm"]
        I --> J[Feed-Forward Network]
        J --> K["Add & Norm"]
        K --> L[Output]
    end

    subgraph "Causal Mask"
        M["1 0 0 0"] 
        N["1 1 0 0"]
        O["1 1 1 0"]
        P["1 1 1 1"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

The causal mask ensures position $i$ can only attend to positions $\leq i$. This is what makes generation possible: at each step, the model sees all previous tokens but none of the future.

### Architecture Evolution

```mermaid
graph LR
    subgraph "GPT-1 (2018)"
        A1["12 layers, 768d, 12 heads"]
        A2["117M params"]
        A3["BookCorpus (800M tokens)"]
        A4["Fine-tune on downstream tasks"]
    end

    subgraph "GPT-2 (2019)"
        B1["48 layers, 1600d, 25 heads"]
        B2["1.5B params"]
        B3["WebText (40GB, 800M tokens)"]
        B4["Zero-shot / few-shot"]
    end

    subgraph "GPT-3 (2020)"
        C1["96 layers, 12288d, 96 heads"]
        C2["175B params"]
        C3["300B tokens (CommonCrawl + more)"]
        C4["In-context learning (few-shot)"]
    end

    subgraph "GPT-3.5 / ChatGPT (2022)"
        D1["Similar scale to GPT-3"]
        D2["Code-davinci-002 base"]
        D3["Instruction tuning + RLHF"]
        D4["Conversational alignment"]
    end

    subgraph "GPT-4 (2023)"
        E1["Rumored MoE (~8×220B)"]
        E2["Multimodal (text + vision)"]
        E3["Unknown data scale"]
        E4["System-level alignment"]
    end

    A1 --> B1
    B1 --> C1
    C1 --> D1
    D1 --> E1

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Training Objective

The objective is always next-token prediction via cross-entropy loss:

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(x_t \mid x_1, x_2, \ldots, x_{t-1}; \theta)$$


where $x_t$ is the token at position $t$ and $\theta$ are the model parameters. This single objective, scaled up, is sufficient to learn translation, summarization, code generation, and reasoning — none of which are explicitly trained for.

### Scaling: What Each Generation Added

**GPT-1** (Radford et al., 2018): Proved the recipe works. Pre-train with causal LM, then fine-tune on labeled data with a task-specific head. 117M parameters, BookCorpus.

**GPT-2** (Radford et al., 2019): Scaled to 1.5B parameters and WebText. Showed that a large enough language model can do zero-shot tasks — just prompt it with a description and it completes. No fine-tuning needed for many tasks.

**GPT-3** (Brown et al., 2020): The in-context learning breakthrough. 175B parameters. At this scale, the model can learn new tasks from a few examples in the prompt:

$$P(\text{output} \mid \text{few-shot examples}, \text{query})$$


No gradient updates. The examples in the prompt effectively "program" the model. This emerged at scale — smaller models don't exhibit this capability reliably.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to learn the pattern from a few examples in the prompt, with no training. Imagine you're in a bakery and someone hands you a card reading "cat → chat, chien → dog, poisson → ?" You'd probably guess "fish" even though nobody taught you French — you picked up the pattern from three examples. GPT-3 does the same thing. The probability **P(output | few-shot examples, query)** asks: given the example pairs already in the prompt, what is the most likely completion for this new input? Those examples sit in the model's context window, and attention lets every new token peek at all of them. At 175 billion parameters this pattern-matching becomes good enough that the model can pick up entirely new tasks on the fly — no gradient updates, no retraining, just a handful of examples wired straight into the prompt.

**GPT-3.5 / ChatGPT** (2022): Added instruction tuning (supervised fine-tuning on human-written instruction-response pairs) and RLHF (reinforcement learning from human feedback) to align the model with human intent. This turned a powerful text completer into a useful assistant.

**GPT-4** (2023): Multimodal (accepts images + text). Reportedly uses a mixture-of-experts architecture with ~8 experts at ~220B parameters each (unconfirmed). Demonstrates significantly improved reasoning, coding, and safety over GPT-3.5.

### In-Context Learning Mechanism

How does in-context learning work mechanistically? The model implicitly performs gradient-descent-like updates within its forward pass through attention:

$$\mathbf{W}_{\text{eff}} \approx \mathbf{W}_0 + \Delta \mathbf{W}(\text{examples in context})$$


Recent theoretical work shows that a single linear self-attention layer can implement one step of gradient descent. At sufficient depth, Transformer layers can approximate multi-step learning algorithms. The in-context examples effectively steer the model's computation without changing its weights.

## Key Equations

1. **Autoregressive LM Objective:**
   This loss sums the negative log-probability of each ground-truth token given all preceding tokens, rewarding the model for assigning high probability to the actual next token at every position.

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(x_t \mid x_{<t}; \theta) = -\sum_{t=1}^{T} \log \frac{\exp(\mathbf{h}_t^T \mathbf{e}_{x_t})}{\sum_{v} \exp(\mathbf{h}_t^T \mathbf{e}_v)}$$

   During pre-training the model minimizes this objective, which forces the hidden states to encode information useful for predicting upcoming tokens.
   - $\mathbf{h}_t$: hidden state at position $t$
   - $\mathbf{e}_v$: embedding of vocabulary token $v$

2. **Causal Mask Attention:**
   This attention variant with a causal mask prevents each position from attending to future tokens, enforcing the left-to-right dependency that makes autoregressive generation possible.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T + M}{\sqrt{d_k}}\right)V$$

???+ eli5 "🧸 Explain Like I'm 5"
    The autoregressive loss -Σlog P(xₜ|x<t) trains the model by hiding the answer and asking
    "what token comes next?" at every position. The softmax fraction picks the next token: the
    numerator scores the actual token xₜ, the denominator sums scores for all vocabulary words,
    and taking the log turns a small probability into a large loss. The causal mask attention
    adds M to the raw attention scores before softmax: M=0 where a position can look (same or
    earlier tokens), M=−∞ where it can't (future tokens). e^(−∞) = 0, so future tokens
    completely disappear from the attention weights — the model can only "see" leftward.
    This is what lets GPT generate one token at a time without cheating by peeking at answers.

   The mask $M$ zeros out attention to future tokens while preserving full attention to past and current tokens, which lets the model generate one token at a time without peeking ahead.
   - $M_{ij} = 0$ if $i \geq j$, $M_{ij} = -\infty$ if $i < j$

3. **RLHF Objective (PPO):**
   This objective maximizes the expected reward from the learned reward model while penalizing large deviations from the reference policy via a KL divergence term.

$$\mathcal{L}_{\text{RLHF}} = \mathbb{E}_{(x, y) \sim \pi_\theta} \left[ r_\phi(x, y) - \beta \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right]$$

   The KL penalty prevents reward hacking by keeping the policy close to the supervised fine-tuned model, ensuring the model does not exploit the reward model's blind spots.
   - $r_\phi$: learned reward model
   - $\beta$: KL penalty coefficient
   - $\pi_{\text{ref}}$: reference (SFT) policy

4. **Scaling Law (Kaplan et al.):**
   This power law predicts how loss decreases as model size increases, following a smooth exponential decay as parameters grow.

$$L(N) \approx \left(\frac{N_c}{N}\right)^{\alpha_N}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The RLHF loss is a tug of war: r_φ(x,y) pulls the model toward responses humans like,
    while β·KL(π_θ‖π_ref) pulls it back toward safe pre-trained behavior. Without the KL brake
    the model "hacks" the reward model by saying whatever gets a high score rather than being
    genuinely helpful. The scaling law L(N) ≈ (N_c/N)^α_N is a power law: as you double the
    number of parameters N, loss drops by a fixed fraction. N_c is a constant that sets the
    scale, and α_N ≈ 0.076 is the exponent. Small α means each 10× increase in parameters
    gives diminishing but predictable returns — loss won't reach zero no matter how big N gets.
    This law lets researchers forecast how much larger a model needs to be to hit a target loss.

   The exponent $\alpha_N \approx 0.076$ means that each 10x increase in parameters reduces loss by a predictable, diminishing amount.
   - Loss decreases as a power law with model size $N$

## Code Implementation

### Text Generation with GPT-2

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')
model.eval()

# Few-shot prompt
prompt = """Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivrée
cheese =>"""

inputs = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=10,
        do_sample=False,  # greedy for demonstration
    )
print(tokenizer.decode(outputs[0]))
```

### Causal LM Training Loop

```python
import torch
import torch.nn as nn
from torch.optim import AdamW

def train_causal_lm(model, dataloader, epochs=3, lr=5e-5):
    optimizer = AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        for batch in dataloader:
            input_ids = batch["input_ids"]       # (B, T)
            attention_mask = batch["attention_mask"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits              # (B, T, V)

            # Shift: predict token t from position t-1
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()

            loss = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

### Implementing KV-Cache for Efficient Generation

```python
class KVCache:
    """Stores previously computed key-value pairs to avoid recomputation."""
    def __init__(self):
        self.key_cache = []
        self.value_cache = []

    def update(self, new_keys, new_values):
        self.key_cache.append(new_keys)
        self.value_cache.append(new_values)
        return torch.cat(self.key_cache, dim=-2), torch.cat(self.value_cache, dim=-2)

    def size(self):
        return self.key_cache[0].shape[-2] if self.key_cache else 0
```

## Interview Angle

**Common question phrasings:**
- "Explain in-context learning. How can a model learn without gradient updates?"
- "What changed between GPT-2 and GPT-3 that enabled few-shot learning?"
- "How does RLHF work, and why is it important for ChatGPT?"
- "Why can't BERT do what GPT does, and vice versa?"

**What interviewers want to hear:**
- In-context learning is an emergent capability that appears at sufficient scale — it's not just a bigger version of GPT-2
- The causal mask is what enables autoregressive generation; bidirectional models (BERT) cannot generate
- RLHF has three stages: SFT, reward model training, and PPO optimization — each has distinct failure modes
- Scaling laws predict performance from (N, D, C) — this is why companies invest in massive compute

## Common Follow-Up Questions

- **Q: Why does in-context learning work without gradient updates?**
  A: Attention layers can implicitly implement gradient-descent-like updates over the context window. The examples in the prompt steer the model's computation, effectively "programming" it for the task. This is a form of meta-learning the model learned during pre-training.

- **Q: What is the difference between fine-tuning and in-context learning?**
  A: Fine-tuning updates model weights via gradient descent on labeled data. In-context learning uses the forward pass only — the model adapts its behavior based on the prompt without changing weights. Fine-tuning is more powerful but requires labeled data and compute; in-context learning is zero-setup but limited by context window.

- **Q: Why does GPT-4 use a mixture-of-experts architecture?**
  A: MoE allows scaling total parameters (more knowledge capacity) while keeping per-token compute constant. Each token is routed to a subset of experts, so inference cost scales with expert size, not total parameters. This is more compute-efficient than a dense model of equivalent total size.

- **Q: What are the limitations of autoregressive generation?**
  A: Error accumulation (early mistakes propagate), slow inference (sequential token generation), and lack of bidirectional context (can't revise earlier tokens). Speculative decoding and non-autoregressive models address some of these.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Thinking GPT-3 was the first to do few-shot learning. GPT-2 could do zero-shot; GPT-3 made few-shot reliable and powerful. The jump was quantitative, not qualitative, but the emergent behavior was qualitatively new.
    - **Mistake:** Confusing in-context learning with fine-tuning. No weights change during in-context learning. The model uses the examples as soft prompts, not training data.
    - **Mistake:** Assuming RLHF teaches new capabilities. RLHF *aligns* existing capabilities — it steers the model toward helpful, harmless outputs. The base model already "knows" how to do the tasks; RLHF makes it reliably surface that knowledge.
    - **Mistake:** Thinking GPT models understand text. They perform sophisticated pattern completion. The distinction matters for reasoning tasks — the model may fail on out-of-distribution problems that require genuine understanding.

## Connections

- **Prerequisite:** [Transformers](../../deep-learning/architectures/transformers.md) — GPT uses the decoder half of the Transformer
- **Related:** [BERT Family](bert-family.md) — Encoder-only counterpart; compare bidirectional understanding vs autoregressive generation
- **Related:** [T5 & Encoder-Decoder Models](t5-encoder-decoder.md) — The encoder-decoder alternative that frames all tasks as text-to-text
- **Related:** [Scaling Laws](scaling-laws.md) — The theoretical framework explaining why GPT-3's scale was transformative
- **Related:** [Chain-of-Thought Prompting](../../genai/prompt-engineering/chain-of-thought.md) — A prompting technique that elicits reasoning from GPT models
- **Next:** [Alignment Techniques](../../genai/guardrails-safety/alignment-techniques.md) — How RLHF and related methods align these models with human intent

## References

- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) — Radford et al., 2018 (GPT-1)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Radford et al., 2019 (GPT-2)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — Brown et al., 2020 (GPT-3)
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — Ouyang et al., 2022 (InstructGPT/ChatGPT)
- [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774) — OpenAI, 2023

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is in-context learning, and why did it emerge in GPT-3 but not GPT-2?", "options": ["In-context learning is fine-tuning on prompt examples; GPT-2 lacked the training data", "In-context learning is the ability to learn tasks from examples in the prompt without gradient updates; it is an emergent capability that appears at sufficient model scale", "In-context learning requires a special architecture change introduced in GPT-3", "In-context learning is the same as few-shot prompting, which GPT-2 already supported"], "correct": 1, "explanation": "In-context learning allows the model to adapt to new tasks from examples in the prompt without any weight updates. This capability emerged at GPT-3&#39;s scale (175B parameters) — smaller models like GPT-2 (1.5B) could do zero-shot but not reliably learn from in-context examples. The mechanism involves attention layers implicitly implementing gradient-descent-like updates."}, {"question": "What is the role of the causal mask in GPT&#39;s architecture?", "options": ["It prevents the model from attending to padding tokens", "It ensures each position can only attend to itself and previous positions, enabling autoregressive generation", "It randomly drops attention connections for regularization", "It allows bidirectional attention during pre-training only"], "correct": 1, "explanation": "The causal mask sets attention scores to negative infinity for all future positions (i > j), ensuring position i can only attend to positions <= i. This is what makes autoregressive generation possible: at each step, the model sees all previous tokens but none of the future, so it can generate one token at a time."}, {"question": "Why is RLHF important for ChatGPT, and what does it actually do to the model?", "options": ["RLHF teaches the model new capabilities it could not perform before", "RLHF aligns existing capabilities — it steers the model toward helpful, harmless outputs by optimizing against a reward model trained on human preferences", "RLHF increases the model&#39;s parameter count for better performance", "RLHF replaces the pre-training objective with a new loss function"], "correct": 1, "explanation": "RLHF does not teach new capabilities — the base model already knows how to perform the tasks. RLHF aligns the model&#39;s behavior with human intent through three stages: SFT (instruction tuning), reward model training on human preferences, and PPO optimization. It makes the model reliably surface its knowledge in a helpful, safe way."}, {"question": "What advantage does a mixture-of-experts (MoE) architecture provide, as reportedly used in GPT-4?", "options": ["MoE reduces training data requirements by specializing experts on different domains", "MoE scales total parameter count (more knowledge capacity) while keeping per-token compute constant by routing each token to a subset of experts", "MoE eliminates the need for fine-tuning by having experts handle different tasks", "MoE makes the model deterministic by selecting the single best expert"], "correct": 1, "explanation": "In MoE, each token is routed to a subset of experts (e.g., 2 out of 8), so inference cost scales with expert size, not total parameters. This allows the model to have more total knowledge capacity (all expert parameters) while maintaining manageable compute cost per token."}, {"question": "How does GPT&#39;s training objective differ from BERT&#39;s, and what capability does this trade-off create?", "options": ["GPT uses next-token prediction (causal LM) which enables generation but lacks bidirectional context; BERT uses MLM which enables understanding but cannot generate", "GPT and BERT use identical objectives but different architectures", "GPT uses span corruption while BERT uses token-level masking", "GPT uses reinforcement learning while BERT uses supervised learning"], "correct": 0, "explanation": "GPT uses autoregressive next-token prediction with causal masking, which enables text generation but means each token only sees leftward context. BERT uses bidirectional MLM which produces richer representations for understanding tasks but cannot generate text. This is a fundamental architectural trade-off between generation and understanding."}]'></div>

<div class="flashcard-deck" data-deck-id="gpt-family" data-cards='[
  {"front": "What is in-context learning and why did it emerge in GPT-3 but not GPT-2?", "back": "In-context learning is the ability to learn tasks from examples in the prompt without gradient updates. It is an emergent capability at sufficient scale (175B params) - attention layers can implicitly implement gradient-descent-like updates over the context window."},
  {"front": "What is the role of the causal mask in the GPT architecture?", "back": "The causal mask ensures each position can only attend to itself and previous positions. This enables autoregressive generation where the model sees all previous tokens but none of the future tokens."},
  {"front": "Why is RLHF important for ChatGPT and what does it actually do?", "back": "RLHF aligns existing capabilities - it steers the model toward helpful, harmless outputs by optimizing a reward model trained on human preferences, with a KL penalty to prevent reward hacking. It does not teach new capabilities."},
  {"front": "How does the RLHF objective work?", "back": "The objective maximizes expected reward from the reward model while penalizing KL divergence from the reference policy: E[r_phi(x,y)] - beta * KL(pi_theta || pi_ref). The KL penalty prevents the policy from exploiting the reward model."},
  {"front": "Why does GPT-4 use a mixture-of-experts architecture?", "back": "MoE allows scaling total parameters (more knowledge capacity) while keeping per-token compute constant. Each token is routed to a subset of experts, making inference cost scale with expert size, not total parameters."},
  {"front": "What is the difference between fine-tuning and in-context learning?", "back": "Fine-tuning updates model weights via gradient descent. In-context learning uses only the forward pass - the model adapts based on the prompt without changing weights. Fine-tuning is more powerful but requires labeled data."},
  {"front": "What are the limitations of autoregressive generation?", "back": "Error accumulation (early mistakes propagate), slow inference (sequential token generation), and lack of bidirectional context (cannot revise earlier tokens). Speculative decoding addresses some of these."}
]'></div>
