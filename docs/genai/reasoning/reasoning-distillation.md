---
title: "Reasoning Distillation"
tags:
  - genai
  - reasoning
  - distillation
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Reasoning Distillation

## TL;DR

Reasoning distillation compresses the reasoning ability of a large teacher model (e.g., DeepSeek-R1 671B) into a smaller student model (e.g., Qwen-2.5 7B) via **supervised fine-tuning on the teacher's chain-of-thought traces**. The recipe: generate thousands of reasoning traces from the teacher, filter for correctness, and SFT the student on these traces. The result: a 7B model that "thinks like" a 671B model on math and code tasks. Distillation is cheaper and simpler than doing RL directly on the small model, and often produces better results because the small model benefits from the teacher's refined reasoning patterns. The trade-off: the student can never exceed the teacher's capabilities, and the approach requires a high-quality teacher.

## Intuition

Imagine teaching a chess strategy to a novice. You have two approaches:

1. **RL (learning by playing)**: Let the novice play thousands of games, reward wins, punish losses. They'll eventually learn good strategies, but it takes a very long time and they'll discover many bad strategies along the way.

2. **Distillation (learning from a master)**: Have a grandmaster play games while thinking out loud. Record the games with the grandmaster's commentary. Have the novice study these annotated games. The novice learns much faster because they're learning from refined, high-quality reasoning — not discovering it from scratch.

The key insight: **the teacher's reasoning traces contain more information than just the final answer**. The traces show *how* to break down problems, *when* to verify, *how* to backtrack — patterns that would take the student millions of RL episodes to discover independently.

!!! tip "Key Insight"
    Distillation transfers reasoning *patterns*, not just answers. A 7B model trained on R1's traces learns to say "let me verify" and "wait, that's wrong" — behaviors that took the 671B model extensive RL to discover. The student gets the "street smarts" without paying the exploration cost.

## The R1-Distill Recipe

### Step 1: Generate Teacher Traces

Sample the teacher model on a large set of problems:

```mermaid
graph LR
    A[Math/Code Problems] --> B["Teacher: R1-671B"]
    B --> C[Generate N traces per problem]
    C --> D[Raw traces with reasoning]

linkStyle default stroke:#888,stroke-width:1.5px;
```

For each problem $x_i$, generate $N$ completions $\{y_i^{(1)}, \ldots, y_i^{(N)}\}$ from the teacher. Each completion includes the full chain-of-thought reasoning and the final answer.

### Step 2: Filter by Correctness

Keep only traces where the final answer is correct:

```mermaid
graph TD
    A[Raw Teacher Traces] --> B{Answer Correct?}
    B -->|Yes| C[Keep trace]
    B -->|No| D[Discard]
    C --> E[Filtered dataset]
    E --> F[Quality checks]
    F --> G[Final SFT data]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why filter?** The teacher makes mistakes too. Training the student on incorrect reasoning is worse than not training at all — it teaches wrong patterns. By filtering for correctness, every trace in the training set demonstrates successful reasoning.

**Additional quality filters**:
- **Length filtering**: Remove traces that are too short (not enough reasoning) or too long (verbose padding).
- **Deduplication**: Remove near-duplicate traces to avoid overfitting to specific patterns.
- **Difficulty stratification**: Ensure the dataset covers a range of difficulties, not just easy problems.

### Step 3: SFT the Student

Fine-tune the student model on the filtered traces:

$$\mathcal{L}_{\text{SFT}} = -\sum_{(x, y) \in \mathcal{D}} \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$$

<!-- eli5-skip: explained in prose above -->

where $y$ includes the full chain-of-thought reasoning, not just the final answer.

???+ eli5 "🧸 Explain Like I'm 5"
    Think of fine-tuning as making the student less surprised by the teacher's every word. The SFT loss measures that surprise step by step — at each position it asks "how shocked was the student by the teacher's next word, given everything said so far?" — and we add up that surprise across all words in all traces to get one number to shrink. A lower loss means the student now predicts the teacher's moves confidently. The payoff is that it learns the entire chain-of-thought, not just the final answer, which is the difference between learning to reason and learning to parrot an answer.

**Critical**: The student learns to generate the *reasoning*, not just the answer. This is what makes distillation different from standard SFT on (question, answer) pairs.

### DeepSeek-R1 Distillation Results

| Student Model | Base | MATH-500 | AIME 2024 | GPQA Diamond |
|--------------|------|----------|-----------|--------------|
| R1-Distill-Qwen-1.5B | Qwen-2.5-1.5B | 83.9 | 28.9 | 33.8 |
| R1-Distill-Qwen-7B | Qwen-2.5-7B | 92.8 | 55.5 | 49.1 |
| R1-Distill-Qwen-14B | Qwen-2.5-14B | 93.9 | 69.7 | 59.1 |
| R1-Distill-Qwen-32B | Qwen-2.5-32B | 94.3 | 72.6 | 62.1 |
| R1-Distill-Llama-8B | Llama-3.1-8B | 89.1 | 50.4 | 49.0 |

The 7B distilled model achieves 92.8% on MATH-500 — comparable to much larger models. The 14B model exceeds GPT-4o on math benchmarks.

## Distillation vs Direct RL

### When Distillation Wins

- **Small models (≤14B)**: These models lack the capacity to explore complex reasoning strategies via RL. The search space is too large, and the model rarely discovers good strategies by chance. Distillation provides a strong prior — the model starts with good reasoning patterns.
- **Limited compute**: RL requires generating many completions per problem, computing rewards, and updating the policy. Distillation is just SFT — much cheaper.
- **Available teacher**: If you have a strong reasoning model, distillation is the fastest path to a small reasoning model.

### When Direct RL Wins

- **Large models (≥32B)**: These models have enough capacity to discover their own reasoning strategies. Direct RL can find strategies that are better suited to the model's specific architecture and knowledge.
- **Novel domains**: If the teacher hasn't been trained on your domain, distillation transfers the wrong patterns. Direct RL on domain-specific verifiable rewards is more targeted.
- **Exceeding the teacher**: Distillation can never surpass the teacher. Direct RL on the student model can, in principle, discover strategies the teacher never found.

### The Hybrid Approach

The best results often come from combining both:

```mermaid
graph TD
    A["Teacher: R1-671B"] --> B[Generate traces]
    B --> C[Filter by correctness]
    C --> D["SFT Student: 7B"]
    D --> E[Distilled 7B model]
    E --> F[RL on Student]
    F --> G[RLVR with GRPO]
    G --> H[Final 7B model]
    H --> I[May exceed teacher on specific domains]

linkStyle default stroke:#888,stroke-width:1.5px;
```

1. **Distill** first to get a strong starting point.
2. **RL** on the student to refine and potentially exceed the teacher on specific domains.

This is the DeepSeek-R1-Distill recipe: SFT on teacher traces, then optional RL refinement.

## Relationship to Classic Knowledge Distillation

### Classic KD (Soft Labels)

In classic knowledge distillation (Hinton et al., 2015), the student learns from the teacher's **soft output probabilities**:

$$\mathcal{L}_{\text{KD}} = \alpha \, \mathcal{L}_{\text{CE}}(y, \hat{y}_{\text{student}}) + (1 - \alpha) \, T^2 \, D_{\text{KL}}(p_{\text{teacher}}^{(T)} \| p_{\text{student}}^{(T)})$$

<!-- eli5-skip: explained in prose above -->

where $T$ is a temperature that softens the distributions.

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of just learning the winner, the student learns the teacher's whole ranking of guesses. The teacher says "cat" 80%, "dog" 10%, "bird" 5%, and we want the student's gut feeling to match that spread, not just pick cat. Two pieces enforce this in the loss: a cross-entropy term makes sure the right answer still wins, while a KL divergence term pulls the student's full distribution toward the teacher's. A temperature parameter softens the probabilities — turning the 80/10/5 split into gentler differences — so the student also learns from near-misses like "dog", not only the top guess.

### Reasoning Distillation (Hard Traces)

Reasoning distillation uses **full text traces** as training data — no soft probabilities needed. The student is trained with standard cross-entropy loss on the teacher's generated text.

| Aspect | Classic KD | Reasoning Distillation |
|--------|-----------|----------------------|
| Teacher signal | Soft logits over vocabulary | Full text traces |
| Training loss | KL divergence + CE | Standard SFT (CE) |
| Access needed | Teacher model at training time | Only teacher's generated text |
| What's transferred | Token-level uncertainty | Reasoning patterns and structure |
| Compute cost | High (run teacher every batch) | Low (generate traces once, reuse) |

Reasoning distillation is cheaper because you generate traces once and reuse them. Classic KD requires running the teacher during training.

## Trace Curation Strategies

### Rejection Sampling

Generate $N$ traces per problem, keep only the best ones:

```python
def rejection_sample_traces(
    teacher_model,
    problems: list[str],
    n_samples: int = 16,
    keep_top_k: int = 1,
) -> list[tuple[str, str, str]]:
    """Generate and filter teacher traces via rejection sampling.
    
    Returns list of (problem, reasoning, answer) tuples.
    """
    filtered_traces = []
    
    for problem in problems:
        traces = []
        for _ in range(n_samples):
            reasoning = teacher_model.generate(problem, max_tokens=4096)
            answer = extract_answer(reasoning)
            is_correct = verify_answer(problem, answer)
            traces.append((reasoning, answer, is_correct))
        
        # Keep only correct traces
        correct = [(r, a) for r, a, ok in traces if ok]
        
        if correct:
            # Keep the shortest correct trace (most efficient reasoning)
            best = min(correct, key=lambda x: len(x[0]))
            filtered_traces.append((problem, best[0], best[1]))
    
    return filtered_traces
```

### Diversity Sampling

Don't just keep the shortest correct trace — keep diverse reasoning approaches:

```python
def diverse_trace_selection(
    traces: list[str],
    max_traces: int = 5,
) -> list[str]:
    """Select diverse traces using embedding-based diversity."""
    from sentence_transformers import SentenceTransformer
    import numpy as np
    
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(traces)
    
    # Greedy diversity: pick traces that are far from already-selected ones
    selected = [0]  # Start with first trace
    for _ in range(max_traces - 1):
        # Compute min distance to selected traces
        dists = np.min([
            np.linalg.norm(embeddings - embeddings[i], axis=1)
            for i in selected
        ], axis=0)
        # Pick the most distant
        next_idx = np.argmax(dists)
        selected.append(next_idx)
    
    return [traces[i] for i in selected]
```

## Code Implementation

### Full Distillation Pipeline

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from datasets import Dataset

def distill_reasoning(
    teacher_name: str,
    student_name: str,
    problems: list[str],
    output_dir: str,
    n_samples_per_problem: int = 8,
    max_seq_length: int = 4096,
):
    """Full reasoning distillation pipeline.
    
    Args:
        teacher_name: HuggingFace model ID for teacher (e.g., "deepseek-ai/DeepSeek-R1").
        student_name: HuggingFace model ID for student (e.g., "Qwen/Qwen2.5-7B").
        problems: List of math/code problems.
        output_dir: Where to save the distilled model.
        n_samples_per_problem: Traces to generate per problem.
        max_seq_length: Max sequence length for SFT.
    """
    # Step 1: Generate teacher traces
    print("Generating teacher traces...")
    teacher = AutoModelForCausalLM.from_pretrained(teacher_name, torch_dtype=torch.bfloat16, device_map="auto")
    teacher_tok = AutoTokenizer.from_pretrained(teacher_name)
    
    sft_data = []
    for i, problem in enumerate(problems):
        prompt = f"Solve the following problem step by step:\n\n{problem}\n\nSolution:"
        inputs = teacher_tok(prompt, return_tensors="pt").to(teacher.device)
        
        correct_traces = []
        for _ in range(n_samples_per_problem):
            with torch.no_grad():
                output = teacher.generate(
                    **inputs,
                    max_new_tokens=max_seq_length - inputs["input_ids"].shape[1],
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                )
            trace = teacher_tok.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            answer = extract_final_answer(trace)
            
            if verify_answer(problem, answer):
                correct_traces.append(trace)
        
        if correct_traces:
            # Keep shortest correct trace
            best_trace = min(correct_traces, key=len)
            sft_data.append({"text": f"{prompt}\n{best_trace}"})
        
        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(problems)}, kept {len(sft_data)} traces")
    
    del teacher  # Free GPU memory
    print(f"Generated {len(sft_data)} training traces")
    
    # Step 2: SFT the student
    print("Training student model...")
    student = AutoModelForCausalLM.from_pretrained(student_name, torch_dtype=torch.bfloat16)
    student_tok = AutoTokenizer.from_pretrained(student_name)
    student_tok.pad_token = student_tok.eos_token
    
    dataset = Dataset.from_list(sft_data)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
    )
    
    trainer = SFTTrainer(
        model=student,
        args=training_args,
        train_dataset=dataset,
        processing_class=student_tok,
        max_seq_length=max_seq_length,
    )
    
    trainer.train()
    trainer.save_model(output_dir)
    print(f"Distilled model saved to {output_dir}")
```

## Interview Angle

- **"You need o-level math skills in a 7B model — walk me through it."** — Three approaches, in order of preference: (1) **Distillation**: Generate reasoning traces from R1-671B on math problems, filter for correctness, SFT the 7B model. Cheapest and fastest. (2) **Direct RL**: Train the 7B model with GRPO on verifiable math rewards. More expensive, but the model can discover its own strategies. (3) **Hybrid**: Distill first, then RL-refine. Best of both worlds — strong starting point from distillation, then RL pushes beyond the teacher on specific domains.

- **"Why does distillation outperform direct RL on small models?"** — Small models have limited capacity to explore complex reasoning strategies via RL. The search space is too vast — the model rarely discovers good strategies by chance. Distillation provides a strong prior: the model starts with proven reasoning patterns and only needs to learn to apply them, not discover them. It's the difference between learning chess from a grandmaster's annotated games vs learning by playing random moves.

- **"What's the difference between reasoning distillation and classic knowledge distillation?"** — Classic KD uses soft logits (probability distributions over the vocabulary) and requires the teacher at training time. Reasoning distillation uses full text traces and only requires the teacher's generated text — much cheaper. Classic KD transfers token-level uncertainty; reasoning distillation transfers reasoning patterns and structure.

- **"How do you curate high-quality traces for distillation?"** — (1) Rejection sampling: generate N traces per problem, keep only correct ones. (2) Length filtering: remove too-short (insufficient reasoning) and too-long (padded) traces. (3) Diversity: ensure traces cover different reasoning approaches, not just the most common one. (4) Difficulty stratification: cover the full difficulty range, not just easy problems. (5) Deduplication: remove near-duplicates to prevent overfitting.

- **"When would you NOT use distillation?"** — (1) No available teacher for your domain. (2) You need to exceed the teacher's capabilities. (3) The student is large enough (≥32B) to benefit from direct RL. (4) You have domain-specific verifiable rewards that are more informative than the teacher's general reasoning patterns.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Training on incorrect traces. If you don't filter for correctness, the student learns wrong reasoning patterns. Always verify the teacher's answers before using traces as training data.
    - **Mistake:** Only keeping the "best" trace per problem. This reduces diversity and can cause the student to overfit to one reasoning style. Keep multiple correct traces per problem when possible.
    - **Mistake:** Ignoring trace length. Very short traces don't contain enough reasoning to learn from. Very long traces often contain repetitive padding. Filter for a reasonable range (typically 200–3000 tokens for math problems).
    - **Mistake:** Assuming distillation replaces RL. Distillation is a starting point, not the end. For maximum performance, follow distillation with RL refinement on the student model.
    - **Mistake:** Using the wrong teacher format. The teacher must produce structured reasoning (step-by-step, with verification). If the teacher just outputs answers, distillation is no better than SFT on (question, answer) pairs.

## Connections

- **→ [Reasoning RL](reasoning-rl.md)**: Distillation and RL are complementary. Distill first for a strong starting point, then RL-refine for domain-specific improvement.
- **→ [Test-Time Compute](test-time-compute.md)**: Distilled reasoning models benefit from test-time compute scaling — the model knows how to reason, so allowing more thinking tokens improves accuracy.
- **→ [Synthetic Data](../synthetic-data/index.md)**: Teacher traces are synthetic training data. The curation pipeline (generation, filtering, deduplication) is the same as general synthetic data workflows.
- **→ [LLM Fine-Tuning](../llm-internals/index.md)**: Distillation is SFT with specially curated data. The training mechanics (learning rate, batch size, sequence length) follow standard fine-tuning best practices.
- **→ [Post-Training Pipeline](../post-training/post-training-pipeline.md)**: Distillation fits into the post-training pipeline as an alternative or complement to RL-based reasoning training.

## Knowledge Check

??? question "1. What is the core idea behind reasoning distillation?"
    Generate chain-of-thought reasoning traces from a large teacher model, filter for correctness, and SFT a smaller student model on these traces. The student learns reasoning patterns from the teacher without having to discover them via RL exploration.

??? question "2. Why does distillation often outperform direct RL on small models (≤14B)?"
    Small models have limited capacity to explore complex reasoning strategies via RL. The search space is too vast — the model rarely discovers good strategies by chance. Distillation provides a strong prior: the student starts with proven reasoning patterns and only needs to learn to apply them, not discover them from scratch.

??? question "3. What is the hybrid approach and why is it often best?"
    First distill (SFT on teacher traces) to get a strong starting point, then RL-refine (GRPO on verifiable rewards) to push beyond the teacher on specific domains. Distillation provides the reasoning patterns; RL adapts them to the student's specific strengths and the target domain.

??? question "4. How does reasoning distillation differ from classic knowledge distillation?"
    Classic KD uses soft logits (probability distributions) and requires the teacher at training time. Reasoning distillation uses full text traces and only needs the teacher's generated text — much cheaper. Classic KD transfers token-level uncertainty; reasoning distillation transfers reasoning structure and patterns.

??? question "5. What are the key quality filters for teacher traces?"
    (1) Correctness: only keep traces where the final answer is verified correct. (2) Length: remove too-short (insufficient reasoning) and too-long (padded) traces. (3) Diversity: cover different reasoning approaches. (4) Difficulty: span the full difficulty range. (5) Deduplication: remove near-duplicates to prevent overfitting.
<div class="flashcard-deck" data-deck-id="reasoning-distillation" data-cards='[{"front": "What is reasoning distillation and how does it work?", "back": "Generating chain-of-thought reasoning traces from a large teacher model (e.g., R1-671B), filtering for correctness, and SFT fine-tuning a smaller student model on these traces. The student learns reasoning patterns without RL exploration."}, {"front": "Why does distillation often outperform direct RL on small models?", "back": "Small models lack capacity to explore complex reasoning strategies via RL. Distillation provides a strong prior with proven reasoning patterns, like learning chess from a grandmaster annotated games rather than random play."}, {"front": "How does reasoning distillation differ from classic knowledge distillation?", "back": "Classic KD uses soft logits from the teacher and requires the teacher at training time. Reasoning distillation uses full text traces and only needs the teacher generated text once, making it much cheaper."}, {"front": "What is the hybrid approach combining distillation and RL?", "back": "First distill via SFT on teacher traces for a strong starting point, then refine with GRPO on verifiable rewards to potentially exceed the teacher on specific domains."}, {"front": "How do you curate high-quality traces for distillation?", "back": "Rejection sampling to keep only correct traces, length filtering to remove too-short and too-long traces, diversity sampling for varied reasoning approaches, difficulty stratification, and deduplication."}, {"front": "When does distillation fail and direct RL is preferred?", "back": "When no good teacher exists for your domain, when you need to exceed the teacher capabilities, when the student is large enough (32B+) for direct RL, or when you have domain-specific verifiable rewards."}]'></div>

