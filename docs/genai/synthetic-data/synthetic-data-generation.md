---
title: Synthetic Data Generation
tags:
  - genai
  - synthetic-data
  - data-generation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Synthetic Data Generation

LLMs can generate their own training data — and that changes how you think about data scarcity.

## TL;DR

LLMs can generate their own training data — that changes how you think about data scarcity. Self-Instruct, Evol-Instruct, and Humpback each bootstrap high-quality examples from seed data, but without careful quality control, synthetic data does more harm than good. The biggest risk is model collapse: training on synthetic data from the same model amplifies errors and reduces diversity over successive generations.

???+ eli5 "🧸 Explain Like I'm 5"
    AI models need lots of training examples — but real examples are expensive to collect and label. Synthetic data generation uses an existing AI to make more examples for training the next AI. It's like photocopying a textbook instead of writing it from scratch. The risk: if you keep photocopying copies, you get a degraded, blurry mess. You need quality filters to throw out the bad synthetic examples before they corrupt training.

## Intuition

Imagine you're a teacher who needs practice problems for students, but the textbook only has 100 examples. You could write more yourself (expensive, time-consuming) or ask a knowledgeable colleague to generate similar problems (faster, cheaper, but you need to verify quality). LLM-based synthetic data generation is that colleague — it can produce thousands of training examples quickly, but each one needs quality checking.

The key insight: LLMs have internalized vast knowledge from pretraining. With the right prompts, they can generate high-quality training data that covers edge cases, rare scenarios, and specific domains that real-world data might miss. The challenge is ensuring the synthetic data is diverse (not just variations of the same pattern), accurate (not hallucinated), and actually useful for the downstream task.

## How It Works

### Synthetic Data Pipeline

```mermaid
graph TD
    A[Seed Data / Prompts] --> B[LLM Generation]
    B --> C[Quality Filtering]
    C --> D[Diversity Filtering]
    D --> E[Deduplication]
    E --> F[Validation]
    F --> G[Training Dataset]

    C -->|Reject| H[Discard]
    D -->|Low diversity| H

    I[Domain Expert] -.->|Review samples| F
    J[Task-Specific Metrics] -.->|Score| C

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 1. Self-Instruct (Wang et al., 2023)

Generate instruction-following data from a small seed set of human-written tasks.

**Process:**
1. Start with 175 human-written seed tasks (instruction + input + output)
2. Sample a few seed tasks as demonstrations
3. Prompt the LLM to generate new instructions
4. Generate input-output pairs for each new instruction
5. Filter low-quality and duplicate examples
6. Add back to the task pool and repeat

**Prompt template:**
```text
Here are some tasks:
1. {seed_task_1}
2. {seed_task_2}
3. {seed_task_3}

Come up with a new task:
4.
```

**Key innovation:** The model bootstraps its own training data, creating a virtuous cycle where better models generate better data, which trains better models.

### 2. Evol-Instruct (Xu et al., 2023)

Evolve simple instructions into complex ones through iterative rewriting.

**Evolution strategies:**
- **Deepening**: Add constraints, requirements, or complexity
- **Widening**: Create variations that cover different aspects
- **Breadth**: Generate instructions for different task types
- **Mutation**: Rewrite with different phrasing or scenarios

```python
EVOLUTION_PROMPTS = {
    "deepen": (
        "Rewrite the following instruction to be more complex "
        "by adding constraints or multi-step reasoning:\n{instruction}"
    ),
    "widen": (
        "Generate 3 variations of the following instruction "
        "that test different aspects of the same skill:\n{instruction}"
    ),
    "constrain": (
        "Add specific constraints to the following instruction "
        "(format, length, style, domain):\n{instruction}"
    ),
}
```

**WizardLM** used Evol-Instruct to generate complex instructions that, when used for fine-tuning, produced models competitive with models trained on 10x more data.

### 3. Humpback (Li et al., 2023)

Self-alignment through self-instruct — the model generates, filters, and trains on its own data.

**Key difference from Self-Instruct:** Uses the model itself as a quality filter, not just a generator. The model scores its own outputs and only keeps high-quality examples.

### 4. Quality Control

The most critical step — synthetic data is only useful if it's accurate and diverse.

**Filtering strategies:**

| Method | What It Catches | How It Works |
|---|---|---|
| Length filtering | Too short / too long | Reject examples outside length bounds |
| Perplexity filtering | Nonsensical text | Reject high-perplexity outputs |
| Reward model scoring | Low quality | Score with a trained reward model |
| NLI-based filtering | Contradictions | Check for internal consistency |
| Embedding clustering | Low diversity | Cluster and subsample to ensure spread |
| Human review | All of the above | Sample and manually verify |

```python
class SyntheticDataFilter:
    def __init__(self, reward_model=None, embedder=None):
        self.reward_model = reward_model
        self.embedder = embedder

    def filter_batch(self, examples: list[dict]) -> list[dict]:
        filtered = []

        for ex in examples:
            # Length check
            if len(ex["output"].split()) < 10:
                continue

            # Reward model check
            if self.reward_model:
                score = self.reward_model.score(ex["instruction"], ex["output"])
                if score < 0.5:
                    continue

            # Diversity check (if embedder available)
            if self.embedder:
                embedding = self.embedder.encode(ex["output"])
                if self._is_too_similar(embedding, filtered):
                    continue

            filtered.append(ex)

        return filtered

    def _is_too_similar(self, embedding, existing, threshold=0.9):
        if not existing:
            return False
        existing_embs = [e["_embedding"] for e in existing if "_embedding" in e]
        if not existing_embs:
            return False
        similarities = cosine_similarity([embedding], existing_embs)[0]
        return similarities.max() > threshold
```

### 5. Domain-Specific Generation

Generating data for specialized domains (medical, legal, financial) requires domain expertise.

**Approaches:**
- **Seed with domain documents**: Use real domain documents as context for generation
- **Expert-in-the-loop**: Have domain experts validate generated examples
- **Structured output**: Generate data in domain-specific formats (medical notes, legal citations)
- **Constraint satisfaction**: Ensure generated data follows domain rules (drug dosages, legal citations)

### 6. Tools and Frameworks

**Argilla**: Open-source data curation platform. Supports human-in-the-loop annotation of synthetic data, quality scoring, and dataset management.

**Distilabel**: Synthetic data generation pipeline by Argilla. Automates generation, filtering, and evaluation with configurable LLM backends.

**Bonito**: Converts unannotated text into instruction-tuning datasets. Automatically generates task-specific training data from raw text.

## Code Implementation

### Self-Instruct Pipeline

```python
import random
from dataclasses import dataclass


@dataclass
class Task:
    instruction: str
    input: str
    output: str


class SelfInstruct:
    def __init__(self, llm, seed_tasks: list[Task]):
        self.llm = llm
        self.tasks = list(seed_tasks)

    def generate_instruction(self, num_demonstrations: int = 3) -> str:
        demos = random.sample(self.tasks, min(num_demonstrations, len(self.tasks)))
        prompt = "Here are some tasks:\n"
        for i, task in enumerate(demos, 1):
            prompt += f"{i}. {task.instruction}\n"
        prompt += "\nCome up with a new task:\n"
        return self.llm.generate(prompt).strip()

    def generate_input_output(self, instruction: str) -> tuple[str, str]:
        prompt = (
            f"Instruction: {instruction}\n\n"
            f"Input:\nOutput:"
        )
        output = self.llm.generate(prompt).strip()
        # For some tasks, generate a specific input first
        input_prompt = (
            f"Instruction: {instruction}\n\n"
            f"Generate an input for this instruction:"
        )
        input_text = self.llm.generate(input_prompt).strip()
        return input_text, output

    def generate_batch(self, n: int) -> list[Task]:
        new_tasks = []
        for _ in range(n):
            instruction = self.generate_instruction()
            input_text, output = self.generate_input_output(instruction)
            new_tasks.append(Task(
                instruction=instruction,
                input=input_text,
                output=output,
            ))
        return new_tasks

    def run(self, iterations: int, batch_size: int = 10):
        for _ in range(iterations):
            new_tasks = self.generate_batch(batch_size)
            # Filter and add
            filtered = self._filter_tasks(new_tasks)
            self.tasks.extend(filtered)
        return self.tasks

    def _filter_tasks(self, tasks: list[Task]) -> list[Task]:
        """Simple quality filter — use reward model in production."""
        return [
            t for t in tasks
            if len(t.output.split()) > 10
            and "I cannot" not in t.output
            and "I'm sorry" not in t.output
        ]
```

### Evol-Instruct Pipeline

```python
class EvolInstruct:
    def __init__(self, llm):
        self.llm = llm
        self.evolution_strategies = [
            self.deepen,
            self.widen,
            self.add_constraints,
        ]

    def deepen(self, instruction: str) -> str:
        prompt = (
            f"Rewrite the following instruction to be more complex "
            f"by adding multi-step reasoning or constraints:\n\n"
            f"Original: {instruction}\n\nRewritten:"
        )
        return self.llm.generate(prompt).strip()

    def widen(self, instruction: str) -> list[str]:
        prompt = (
            f"Generate 3 variations of this instruction that test "
            f"different aspects of the same skill:\n\n"
            f"Original: {instruction}\n\nVariations:"
        )
        variations = self.llm.generate(prompt).strip()
        return [v.strip() for v in variations.split("\n") if v.strip()]

    def add_constraints(self, instruction: str) -> str:
        prompt = (
            f"Add specific constraints (format, length, style, domain) "
            f"to this instruction:\n\n"
            f"Original: {instruction}\n\nConstrained:"
        )
        return self.llm.generate(prompt).strip()

    def evolve(self, instruction: str, rounds: int = 3) -> list[str]:
        evolved = [instruction]
        current = instruction
        for _ in range(rounds):
            strategy = random.choice(self.evolution_strategies)
            if strategy == self.widen:
                new_variations = self.widen(current)
                evolved.extend(new_variations)
                current = new_variations[0] if new_variations else current
            else:
                current = strategy(current)
                evolved.append(current)
        return evolved
```

## Interview Angle

**What interviewers ask:**
- "How would you generate synthetic training data for a domain-specific LLM?" — Start with seed data from the domain, use Self-Instruct or Evol-Instruct to generate variations, filter with domain-specific quality checks, and validate with domain experts. Emphasize the quality-diversity trade-off.
- "What's the risk of training on synthetic data?" — Model collapse: errors in synthetic data compound over generations. Diversity loss: the model's outputs converge to a narrow distribution. Always validate synthetic data against real data and use diverse generation strategies.
- "How do you ensure synthetic data quality?" — Multi-stage filtering: length checks, perplexity filtering, reward model scoring, NLI-based consistency checks, embedding-based diversity checks, and human review on samples.

**What they look for:**
- Understanding that synthetic data is a tool, not a silver bullet — it augments real data but doesn't replace it entirely
- Knowledge of specific techniques (Self-Instruct, Evol-Instruct) and their trade-offs
- Awareness of model collapse and how to mitigate it

## Common Follow-Up Questions

1. **Can synthetic data fully replace real data?**

   No. Synthetic data is useful for augmentation, bootstrapping, and covering rare scenarios, but it carries the biases and limitations of the generator model. Real data is still needed for grounding and validation.
2. **How do you measure synthetic data diversity?**

   Embedding-based clustering: generate embeddings, cluster, and measure coverage. The more clusters covered, the more diverse the data. Also measure lexical diversity (unique n-grams) and semantic diversity (topic coverage).
3. **What about synthetic data for code generation?**

   Works well because code has clear correctness criteria (does it compile? does it pass tests?). Generate code, execute it, keep only working examples. This is one of the strongest use cases for synthetic data.
4. **How does synthetic data affect model evaluation?**

   If you train on synthetic data and evaluate on synthetic data, you'll overestimate performance. Always evaluate on real, held-out data that the model hasn't seen during training.

## Common Mistakes & Misconceptions

- **No quality filtering**: Raw LLM output contains errors, hallucinations, and low-quality examples. Always filter before training.
- **Training on your own synthetic data without validation**: If the model generates data and trains on it without external validation, errors compound. Use a different model for generation, or validate against ground truth.
- **Ignoring diversity**: Generating 10,000 examples that are all minor variations of the same pattern is worse than 1,000 diverse examples. Measure and enforce diversity.
- **Confusing synthetic data with data augmentation**: Data augmentation (paraphrasing, back-translation) modifies existing data. Synthetic data generation creates new examples from scratch. Both are useful but serve different purposes.
- **Not tracking data provenance**: Synthetic data should be clearly labeled as synthetic. Mixing synthetic and real data without tracking makes debugging and evaluation harder.

## Connections

- **[LLM Data Labeling](llm-data-labeling.md)**: Synthetic data generation and LLM labeling are complementary — generation creates new examples, labeling annotates existing ones. Both use LLMs as data tools.
- **[Self-Improvement](self-improvement.md)**: Self-Instruct and self-improvement are closely related — the model generates its own training data. The key difference is whether the data is for capability improvement or alignment.
- **[Copyright and Data Governance](../guardrails-safety/copyright-data-governance.md)**: Synthetic data can reduce copyright risk, but the generator model's training data raises the same questions. Track provenance for both real and synthetic data.
- **[Model Collapse](self-improvement.md)**: Training on synthetic data without care leads to model collapse. Understanding this risk is essential for any synthetic data pipeline.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is model collapse in the context of synthetic data generation?", "options": ["The model runs out of memory during training", "Errors in synthetic data compound over successive generations, reducing diversity and quality", "The model overfits to the validation set", "The model stops improving after a fixed number of epochs"], "correct": 1, "explanation": "Model collapse occurs when a model trains on its own synthetic output across multiple generations. Errors and biases get amplified each cycle, causing the output distribution to narrow and degrade over time."}, {"question": "How does Evol-Instruct differ from Self-Instruct?", "options": ["Evol-Instruct uses human annotators while Self-Instruct is fully automated", "Evol-Instruct evolves existing instructions to increase complexity, while Self-Instruct generates new instructions from seed tasks", "Evol-Instruct only works for code generation tasks", "Self-Instruct requires a reward model while Evol-Instruct does not"], "correct": 1, "explanation": "Evol-Instruct takes existing instructions and applies strategies like deepening, widening, and mutation to make them more complex. Self-Instruct generates entirely new instructions by sampling demonstrations from a seed pool."}, {"question": "What is the key innovation of Humpback compared to Self-Instruct?", "options": ["It uses a larger seed dataset", "It uses the model itself as a quality filter, not just a generator", "It generates data in multiple languages", "It requires no prompt engineering"], "correct": 1, "explanation": "Humpback extends Self-Instruct by having the model score and filter its own outputs for quality, rather than only generating data. This self-alignment step ensures only high-quality examples are kept for training."}, {"question": "Why is embedding-based clustering used in synthetic data filtering?", "options": ["To increase the speed of data generation", "To ensure diversity by detecting and removing near-duplicate examples", "To convert text into numerical format for storage", "To improve the reward model accuracy"], "correct": 1, "explanation": "Embedding-based clustering groups similar synthetic examples together. By subsampling from clusters, you ensure the final dataset covers a diverse range of patterns rather than many minor variations of the same example."}, {"question": "Can synthetic data fully replace real data for training LLMs?", "options": ["Yes, if you generate enough examples", "Yes, but only for code generation tasks", "No, synthetic data augments real data but carries the biases and limitations of the generator model", "No, synthetic data is only useful for pre-training, not fine-tuning"], "correct": 2, "explanation": "Synthetic data is valuable for augmentation, bootstrapping, and covering rare scenarios, but it inherits the generator model biases. Real data is still needed for grounding, validation, and evaluating true generalization."}]'></div>

<div class="flashcard-deck" data-deck-id="synthetic-data-generation" data-cards='[
  {"front": "What is model collapse in synthetic data generation?", "back": "Errors in synthetic data compound over successive generations of training on model-generated data, reducing diversity and quality. Each generation loses information from the original distribution."},
  {"front": "How does Self-Instruct generate training data?", "back": "Starting from a small seed set of human-written tasks, the LLM generates new instructions, creates input-output pairs, filters low-quality examples, and adds them back to the task pool iteratively."},
  {"front": "How does Evol-Instruct differ from Self-Instruct?", "back": "Evol-Instruct evolves existing instructions into more complex ones through deepening, widening, and mutation strategies. Self-Instruct generates entirely new instructions from seed demonstrations."},
  {"front": "What are the key quality filtering methods for synthetic data?", "back": "Length filtering, perplexity filtering, reward model scoring, NLI-based consistency checks, embedding-based diversity checks, and human review on samples."},
  {"front": "What is the Humpback innovation over Self-Instruct?", "back": "Humpback uses the model itself as a quality filter, not just a generator. The model scores and filters its own outputs, keeping only high-quality examples for training."},
  {"front": "Can synthetic data fully replace real data for training?", "back": "No. Synthetic data augments real data and covers rare scenarios, but it carries the biases and limitations of the generator model. Real data is needed for grounding and validation."},
  {"front": "Why is embedding-based clustering used in synthetic data filtering?", "back": "To ensure diversity by detecting and removing near-duplicate examples. Clustering groups similar examples so you can subsample and cover a diverse range of patterns."}
]'></div>
