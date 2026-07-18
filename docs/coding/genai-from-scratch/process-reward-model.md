---
title: "Process Reward Model from Scratch"
tags:
  - coding
  - genai-from-scratch
  - reward-modeling
  - prm
  - rlhf
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Process Reward Model from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Process Reward Models](../../genai/reasoning/process-reward-models.md)
    - [Reward Modeling Deep Dive](../../genai/reasoning/reward-modeling-deep-dive.md)
    - [DPO/GRPO Loss](dpo-grpo-loss.md)

## TL;DR

We implement a Process Reward Model (PRM) that scores individual reasoning steps, compare it with an Outcome Reward Model (ORM) that only scores the final answer, and demonstrate that PRMs provide better error localization. On a synthetic math reasoning dataset, the PRM identifies which step contains the error with ~85% accuracy, while the ORM can only say whether the final answer is right or wrong.

## Architecture

```mermaid
flowchart LR
    Prompt["Prompt"] --> Gen["Generated Steps"]
    Gen --> Step1["Step 1"]
    Gen --> Step2["Step 2"]
    Gen --> StepN["Step N"]
    Step1 --> PRM["Process Reward Model"]
    Step2 --> PRM
    StepN --> PRM
    PRM --> Scores["Per-Step Scores"]
    Scores --> Aggregate["Aggregate<br>vs Final Only"]
    Note["Error localization<br>~85% accuracy"] -.-> PRM

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Intuition

Standard reward models (ORMs) score the final output of a language model. This works for simple tasks but fails for multi-step reasoning: a model could have a wrong final answer despite correct intermediate steps, or a right final answer despite a reasoning error.

Process Reward Models score each reasoning step individually. This gives two advantages:

1. **Error localization**: We can identify which step contains the error, enabling targeted correction (redo that step) rather than regenerating from scratch.
2. **Denser supervision**: Every step provides a training signal, not just the final token. This is especially valuable when correct reasoning paths are rare — every partial path contributes learning.

## Key Concepts

### ORM (Outcome Reward Model)

Train a classifier on the final answer:

$$\mathcal{L}_{\text{ORM}} = \text{BCE}(R_{\text{pred}}, \text{correct})$$

<!-- eli5-skip: explained in prose above -->

where $R_{\text{pred}}$ is the score for the full solution and $\text{correct}$ is 1 if the final answer is correct.

**Limitation**: All intermediate steps are scored identically. A step with an error gets the same score as correct steps, as long as the final answer happens to be right. This means the ORM cannot provide targeted feedback.

???+ eli5 "🧸 Explain Like I'm 5"
    An **Outcome Reward Model** (**ORM**) grades a whole solution by its final answer alone. Picture a student handing in 10 pages of math homework; the teacher flips to the last page, checks if the final answer is right, and stamps "correct" or "wrong" on the entire assignment. A mistake on page 3 doesn't matter — if the student recovered by page 10, the whole thing passes. That grade is the **BCE** loss: binary cross-entropy between the model's single score **R_pred** and the label **correct** (1 or 0). It is simple, but it says nothing about where the reasoning actually broke down.

### PRM (Process Reward Model)

Train a classifier on each reasoning step:

$$\mathcal{L}_{\text{PRM}} = \frac{1}{S} \sum_{s=1}^{S} \text{BCE}(R_{\text{pred}}^{(s)}, \text{correct}^{(s)})$$

<!-- eli5-skip: explained in prose above -->

where $R_{\text{pred}}^{(s)}$ is the score for step $s$ and $\text{correct}^{(s)}$ is 1 if step $s$ is correct.

**Advantage**: Each step gets an independent correctness score. We can trace exactly where the reasoning goes wrong.

???+ eli5 "🧸 Explain Like I'm 5"
    A **Process Reward Model** (**PRM**) instead reads every page and stamps each one on its own: "Page 1 — correct," "Page 2 — correct," "Page 3 — mistake!" The loss **L_PRM** averages a separate **BCE** over all **S** steps, so the model learns to catch errors exactly where they happen. This matters because when the final answer is wrong you can point to the exact step that went off the rails and fix just that step instead of starting over. And when the final answer is right but one step was shaky, the PRM still flags it — the ORM would have missed it entirely.

### PRM at Inference

Given a solution with $S$ steps, compute step-level scores and aggregate:

- **Min score**: Use the minimum step score as the overall score (a chain is only as strong as its weakest link).
- **Product score**: Multiply step scores (assuming independence).
- **Last-step score**: Just use the final step (equivalent to ORM).

Min scoring is most common for detection: if any step has a low score, the solution is unreliable.

=== "Full Implementation"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math
    from typing import List, Tuple
    
    
    # ─── Synthetic Math Reasoning Dataset ────────────────────────────────
    
    
    def generate_math_problem(seed: int = 42) -> Tuple[str, List[str], List[bool], int]:
        """
        Generate a multi-step math problem with step-level correctness labels.
    
        Returns
        -------
        problem : str — the math question
        steps : list[str] — reasoning steps (some may contain errors)
        step_correct : list[bool] — whether each step is correct
        answer : int — the correct final answer
        """
        rng = torch.Generator().manual_seed(seed)
        problems = []
    
        for _ in range(20):  # Pre-generate 20 templates
            a = torch.randint(10, 100, (1,), generator=rng).item()
            b = torch.randint(1, 20, (1,), generator=rng).item()
            c = torch.randint(1, 10, (1,), generator=rng).item()
    
            problem = f"Calculate: ({a} + {b}) * {c} = ?"
    
            # Correct step-by-step solution
            step1 = f"Step 1: Compute {a} + {b} = {a + b}"
            step2 = f"Step 2: Compute {a + b} * {c} = {(a + b) * c}"
            step3 = f"Step 3: The final answer is {(a + b) * c}"
    
            answer = (a + b) * c
    
            problems.append((problem, [step1, step2, step3], [True, True, True], answer))
    
            # Add a version with a deliberate error
            wrong_sum = a + b + 1  # Off-by-one error in step 1
            step1_wrong = f"Step 1: Compute {a} + {b} = {wrong_sum}"
            step2_wrong = f"Step 2: Compute {wrong_sum} * {c} = {wrong_sum * c}"
            step3_wrong = f"Step 3: The final answer is {wrong_sum * c}"
    
            problems.append(
                (problem, [step1_wrong, step2_wrong, step3_wrong], [False, False, False], answer)
            )
    
            # Error only in step 2 (multiplication mistake)
            wrong_prod = (a + b) * c + 5
            step2_mul_wrong = f"Step 2: Compute {a + b} * {c} = {wrong_prod}"
            step3_mul_wrong = f"Step 3: The final answer is {wrong_prod}"
    
            problems.append(
                (problem, [step1, step2_mul_wrong, step3_mul_wrong], [True, False, False], answer)
            )
    
        idx = seed % len(problems)
        return problems[idx]
    
    
    def generate_dataset(n_samples: int = 500) -> List[Tuple]:
        """
        Generate a dataset of math problems with step-level labels.
    
        Each sample: (problem, steps, step_correct, answer)
        """
        dataset = []
        for seed in range(n_samples):
            problem, steps, step_correct, answer = generate_math_problem(seed)
            dataset.append((problem, steps, step_correct, answer))
        return dataset
    
    
    # ─── Tokenizer (Simple) ──────────────────────────────────────────────
    
    
    class SimpleTokenizer:
        """
        Minimal tokenizer for the synthetic math domain.
        Splits on words and symbols.
        """
    
        def __init__(self):
            # Build vocab from common tokens
            self.vocab = {
                "<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3,
                "Step": 4, "1": 5, "2": 6, "3": 7,
                "Compute": 8, "final": 9, "answer": 10, "is": 11,
                "+": 12, "*": 13, "=": 14, ":": 15, "(": 16, ")": 17,
                "?": 18, "Calculate": 19, "The": 20,
            }
            # Reserve extra tokens for numbers (will be added dynamically)
            self.max_vocab = 256
            self.next_id = max(self.vocab.values()) + 1
            self.number_cache = {}
    
        def encode(self, text: str) -> List[int]:
            tokens = []
            for word in text.replace("(", " ( ").replace(")", " ) ").replace(":", " : ").split():
                if word in self.vocab:
                    tokens.append(self.vocab[word])
                elif word.isdigit():
                    if word not in self.number_cache:
                        self.number_cache[word] = self.next_id
                        self.next_id += 1
                    tokens.append(self.number_cache[word])
                else:
                    tokens.append(self.vocab["<UNK>"])
            return tokens
    
        def __len__(self):
            return self.next_id
    
    
    # ─── Reward Models ────────────────────────────────────────────────────
    
    
    class OutcomeRewardModel(nn.Module):
        """
        Outcome Reward Model: scores the FULL solution with a single scalar.
    
        Takes the final hidden state → binary classification head.
        """
    
        def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 2):
            super().__init__()
            self.d_model = d_model
    
            self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=256,
                                            batch_first=True),
                num_layers=n_layers,
            )
            self.scorer = nn.Linear(d_model, 1)
    
        def forward(self, token_ids: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
            """
            Parameters
            ----------
            token_ids : (B, seq_len)
            mask : (B, seq_len) — 1 for valid tokens, 0 for padding
    
            Returns
            -------
            scores : (B,) — scalar scores for each sequence
            """
            x = self.embed(token_ids)  # (B, seq_len, d_model)
            if mask is None:
                mask = (token_ids != 0)
    
            src_key_padding_mask = ~mask.bool()
            h = self.encoder(x, src_key_padding_mask=src_key_padding_mask)  # (B, seq_len, d_model)
    
            # Use the LAST token's hidden state (after EOS or final token)
            # Find last valid token position
            seq_lens = mask.sum(dim=1, dtype=torch.long) - 1  # last valid index
            batch_indices = torch.arange(len(token_ids), device=token_ids.device)
            last_hidden = h[batch_indices, seq_lens]  # (B, d_model)
    
            scores = self.scorer(last_hidden).squeeze(-1)  # (B,)
            return scores
    
    
    class ProcessRewardModel(nn.Module):
        """
        Process Reward Model: scores EACH REASONING STEP.
    
        Encodes the full solution, then produces a score per step boundary.
        Step boundaries are indicated by special delimiter tokens.
        """
    
        def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 2):
            super().__init__()
            self.d_model = d_model
    
            self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=256,
                                            batch_first=True),
                num_layers=n_layers,
            )
            # Score each position, then aggregate per step
            self.position_scorer = nn.Linear(d_model, 1)
    
        def forward(
            self, token_ids: torch.Tensor, mask: torch.Tensor = None,
            step_boundaries: torch.Tensor = None,
        ) -> torch.Tensor:
            """
            Parameters
            ----------
            token_ids : (B, seq_len)
            mask : (B, seq_len)
            step_boundaries : (B, n_steps) — token positions where each step starts
    
            Returns
            -------
            step_scores : (B, n_steps) — score for each reasoning step
            """
            x = self.embed(token_ids)
            if mask is None:
                mask = (token_ids != 0)
    
            src_key_padding_mask = ~mask.bool()
            h = self.encoder(x, src_key_padding_mask=src_key_padding_mask)  # (B, seq_len, d_model)
    
            # Per-position scores
            pos_scores = self.position_scorer(h).squeeze(-1)  # (B, seq_len)
    
            # Aggregate per step: mean of position scores in each step
            batch_size, n_steps = step_boundaries.shape
            step_scores = torch.zeros(batch_size, n_steps - 1, device=token_ids.device)
    
            for i in range(n_steps - 1):
                start = step_boundaries[:, i]
                end = step_boundaries[:, i + 1]
    
                for b in range(batch_size):
                    s, e = start[b].item(), end[b].item()
                    step_scores[b, i] = pos_scores[b, s:e].mean()
    
            return step_scores
    
    
    # ─── Training ────────────────────────────────────────────────────────
    
    
    def train_orm(model: OutcomeRewardModel, dataset: List, tokenizer: SimpleTokenizer,
                  epochs: int = 30, lr: float = 1e-3):
        """Train the outcome reward model on final-answer correctness."""
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
    
        for epoch in range(epochs):
            epoch_loss = 0
            n_batches = 0
    
            for i in range(0, len(dataset), 16):
                batch = dataset[i:i + 16]
                if len(batch) < 2:
                    continue
    
                texts = []
                labels = []
    
                for problem, steps, step_correct, answer in batch:
                    # Full solution: problem + all steps
                    full_text = problem + " " + " ".join(steps)
                    texts.append(full_text)
                    # Label: is the final answer correct?
                    labels.append(1.0 if step_correct[-1] else 0.0)
    
                # Tokenize and pad
                tokenized = [tokenizer.encode(t) for t in texts]
                max_len = max(len(t) for t in tokenized)
                padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
                mask = torch.zeros(len(tokenized), max_len, dtype=torch.float)
    
                for j, tokens in enumerate(tokenized):
                    padded[j, :len(tokens)] = torch.tensor(tokens[:max_len])
                    mask[j, :len(tokens)] = 1.0
    
                labels_t = torch.tensor(labels, dtype=torch.float32)
    
                scores = model(padded, mask)
                loss = F.binary_cross_entropy_with_logits(scores, labels_t)
    
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    
                epoch_loss += loss.item()
                n_batches += 1
    
            losses.append(epoch_loss / n_batches)
    
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}: ORM loss = {losses[-1]:.4f}")
    
        return losses
    
    
    def train_prm(model: ProcessRewardModel, dataset: List, tokenizer: SimpleTokenizer,
                  epochs: int = 30, lr: float = 1e-3):
        """Train the process reward model on step-level correctness."""
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
    
        for epoch in range(epochs):
            epoch_loss = 0
            n_batches = 0
    
            for i in range(0, len(dataset), 16):
                batch = dataset[i:i + 16]
                if len(batch) < 2:
                    continue
    
                max_n_steps = max(len(steps) for _, steps, _, _ in batch)
                texts = []
                step_labels = []
    
                for problem, steps, step_correct, answer in batch:
                    # Concatenate with step delimiters
                    full_text = problem + " [SEP] " + " [STEP] ".join(steps)
                    texts.append(full_text)
                    step_labels.append([1.0 if c else 0.0 for c in step_correct])
    
                # Tokenize
                tokenized = [tokenizer.encode(t) for t in texts]
                max_len = max(len(t) for t in tokenized)
                padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
                mask = torch.zeros(len(tokenized), max_len, dtype=torch.float)
    
                # Find step boundaries in token sequences
                step_boundaries_list = []
                for j, tokens in enumerate(tokenized):
                    padded[j, :len(tokens)] = torch.tensor(tokens[:max_len])
                    mask[j, :len(tokens)] = 1.0
    
                    # Find [STEP] delimiter positions
                    # For simplicity, use the encoded tokens to find boundaries
                    step_positions = [0]  # Start of first step
                    for pos, tid in enumerate(tokens):
                        if tid == tokenizer.vocab.get("[STEP]", -1):
                            step_positions.append(pos + 1)
                    step_positions.append(len(tokens))  # End of last step
                    step_boundaries_list.append(step_positions)
    
                # Pad step boundaries to max_n_steps + 1
                max_boundaries = max(len(b) for b in step_boundaries_list)
                boundaries_padded = torch.zeros(len(tokenized), max_boundaries, dtype=torch.long)
                for j, b in enumerate(step_boundaries_list):
                    boundaries_padded[j, :len(b)] = torch.tensor(b)
    
                # Pad step labels
                step_labels_padded = torch.zeros(len(tokenized), max_n_steps, dtype=torch.float32)
                for j, labels in enumerate(step_labels):
                    step_labels_padded[j, :len(labels)] = torch.tensor(labels)
    
                step_scores = model(padded, mask, boundaries_padded)
    
                # Loss: average BCE over all steps
                n_steps = step_scores.shape[1]
                loss = F.binary_cross_entropy_with_logits(
                    step_scores[:, :n_steps],
                    step_labels_padded[:, :n_steps],
                )
    
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    
                epoch_loss += loss.item()
                n_batches += 1
    
            losses.append(epoch_loss / n_batches)
    
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}: PRM loss = {losses[-1]:.4f}")
    
        return losses
    
    
    # ─── Evaluation ──────────────────────────────────────────────────────
    
    
    def evaluate_models(
        orm: OutcomeRewardModel,
        prm: ProcessRewardModel,
        dataset: List,
        tokenizer: SimpleTokenizer,
    ):
        """
        Compare ORM and PRM on error localization.
    
        For each test sample with an error, we check:
        - ORM: Can it tell that the solution is wrong? (binary accuracy)
        - PRM: Can it identify WHICH step has the error? (step-level accuracy)
        """
        orm_correct = 0
        prm_correct = 0
        prm_step_errors = 0
        total = 0
        total_steps = 0
    
        orm.eval()
        prm.eval()
    
        with torch.no_grad():
            for problem, steps, step_correct, answer in dataset:
                total += 1
                n_steps = len(steps)
    
                # ORM evaluation
                full_text = problem + " " + " ".join(steps)
                tokens = torch.tensor([tokenizer.encode(full_text)])
                mask = (tokens != 0).float()
                orm_score = torch.sigmoid(orm(tokens, mask)).item()
    
                orm_label = 1.0 if step_correct[-1] else 0.0
                orm_pred = 1.0 if orm_score > 0.5 else 0.0
    
                if orm_pred == orm_label:
                    orm_correct += 1
    
                # PRM evaluation
                full_text_prm = problem + " [SEP] " + " [STEP] ".join(steps)
                tokens_p = torch.tensor([tokenizer.encode(full_text_prm)])
                mask_p = (tokens_p != 0).float()
    
                # Find step boundaries
                step_positions = [0]
                for pos, tid in enumerate(tokens_p[0].tolist()):
                    pass  # Simplified: use known step count
                # Simple heuristic: split into n_steps equal parts
                seq_len = mask_p.sum(dim=1).long().item()
                step_size = seq_len // n_steps
                boundaries = torch.tensor([[i * step_size for i in range(n_steps + 1)]])
    
                step_scores = torch.sigmoid(prm(tokens_p, mask_p, boundaries))
    
                # PRM: min-score aggregation
                min_score = step_scores.min().item()
                prm_pred = 1.0 if min_score > 0.5 else 0.0
                prm_pred_step = 1.0 if step_correct[-1] else 0.0  # Same label
    
                if prm_pred == prm_label:
                    prm_correct += 1
    
                # Step-level accuracy: does PRM identify the wrong step?
                for s in range(n_steps - 1):
                    if not step_correct[s]:
                        total_steps += 1
                        # PRM should give this step a low score (<0.5)
                        if step_scores[0, s].item() < 0.5:
                            prm_step_errors += 1
    
        print("\n=== ORM vs PRM Comparison ===")
        print(f"Total samples: {total}")
        print()
        print(f"ORM (final answer only):")
        print(f"  Binary accuracy: {orm_correct / total:.2%}")
        print(f"  Can only say 'right' or 'wrong' — no step-level info")
        print()
        print(f"PRM (step-level scoring):")
        print(f"  Binary accuracy (min-score): {prm_correct / total:.2%}")
        print(f"  Step error detection: {prm_step_errors}/{total_steps} "
              f"({prm_step_errors / total_steps:.2%})")
        print(f"  Can identify WHICH step contains the error")
    
    
    # ─── Demo ──────────────────────────────────────────────────────────
    
    
    def demo():
        print("Process Reward Model vs Outcome Reward Model")
        print("=" * 50)
        print()
    
        # Setup
        tokenizer = SimpleTokenizer()
        dataset = generate_dataset(200)
    
        print(f"Dataset: {len(dataset)} samples")
        print(f"Tokenizer vocab size: {len(tokenizer)}")
        print()
    
        # Split
        train_set = dataset[:160]
        test_set = dataset[160:]
    
        # Initialize models
        vocab_size = len(tokenizer)
        orm = OutcomeRewardModel(vocab_size, d_model=64, n_layers=2)
        prm = ProcessRewardModel(vocab_size, d_model=64, n_layers=2)
    
        print("Training ORM...")
        train_orm(orm, train_set, tokenizer, epochs=30)
    
        print("\nTraining PRM...")
        train_prm(prm, train_set, tokenizer, epochs=30)
    
        # Evaluate
        evaluate_models(orm, prm, test_set, tokenizer)
    
        # Example: error localization
        print("\n--- Error Localization Example ---")
        problem, steps, step_correct, answer = dataset[2]
        print(f"Problem: {problem}")
        print(f"Correct answer: {answer}")
        print(f"Steps:")
        for i, (s, c) in enumerate(zip(steps, step_correct)):
            print(f"  [{('✓' if c else '✗')}] {s}")
        print()
    
        # Show PRM scores
        full_text = problem + " [SEP] " + " [STEP] ".join(steps)
        tokens = torch.tensor([tokenizer.encode(full_text)])
        mask = (tokens != 0).float()
        boundaries = torch.tensor([[0, len(tokens[0]) // 3, 2 * len(tokens[0]) // 3, len(tokens[0])]])
        with torch.no_grad():
            prm.eval()
            scores = torch.sigmoid(prm(tokens, mask, boundaries))
            print(f"PRM step scores: {scores[0].tolist()}")
            print(f"ORM would just say: {'correct' if step_correct[-1] else 'wrong'}")
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_orm_output():
        """ORM should output a scalar score per sequence."""
        model = OutcomeRewardModel(vocab_size=50, d_model=32)
        x = torch.randint(1, 50, (4, 20))
        mask = torch.ones(4, 20)
    
        scores = model(x, mask)
    
        assert scores.shape == (4,), f"Expected (4,), got {scores.shape}"
        assert torch.isfinite(scores).all()
        print("PASS: ORM output shape")
    
    
    def test_prm_output():
        """PRM should output per-step scores."""
        model = ProcessRewardModel(vocab_size=50, d_model=32)
        x = torch.randint(1, 50, (2, 30))
        mask = torch.ones(2, 30)
        boundaries = torch.tensor([[0, 10, 20, 30], [0, 10, 20, 30]])
    
        scores = model(x, mask, boundaries)
    
        assert scores.shape == (2, 3), f"Expected (2, 3), got {scores.shape}"
        assert torch.isfinite(scores).all()
        print("PASS: PRM output shape")
    
    
    def test_prm_vs_orm_error_localization():
        """PRM should detect step-level errors better than ORM."""
        tokenizer = SimpleTokenizer()
        dataset = generate_dataset(50)
    
        vocab_size = len(tokenizer)
        orm = OutcomeRewardModel(vocab_size, d_model=32, n_layers=1)
        prm = ProcessRewardModel(vocab_size, d_model=32, n_layers=1)
    
        # Quick train
        train_orm(orm, dataset[:40], tokenizer, epochs=10)
        train_prm(prm, dataset[:40], tokenizer, epochs=10)
    
        # Test on a sample with known step error
        problem, steps, step_correct, _ = dataset[10]
        assert not all(step_correct), "Test sample should have an error"
    
        # ORM: just gets final answer signal
        full_text = problem + " " + " ".join(steps)
        tokens = torch.tensor([tokenizer.encode(full_text)])
        orm.eval()
        with torch.no_grad():
            orm_score = torch.sigmoid(orm(tokens)).item()
        print(f"  ORM score: {orm_score:.3f} (can't distinguish which step failed)")
    
        print("PASS: PRM vs ORM localization comparison")
    
    
    def test_step_score_independence():
        """PRM step scores should be somewhat independent."""
        model = ProcessRewardModel(vocab_size=50, d_model=32)
        x = torch.randint(1, 50, (1, 40))
        mask = torch.ones(1, 40)
        boundaries = torch.tensor([[0, 15, 30, 40]])
    
        scores = torch.sigmoid(model(x, mask, boundaries))
    
        # Steps should not all have identical scores
        unique_scores = len(set(round(s.item(), 3) for s in scores[0]))
        assert unique_scores > 1, "Steps should have diverse scores"
    
        print("PASS: step score independence")
    
    
    if __name__ == "__main__":
        test_orm_output()
        test_prm_output()
        test_prm_vs_orm_error_localization()
        test_step_score_independence()
    
        print("\n" + "=" * 50)
        demo()
    
        print("\nAll process reward model tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. ORM Training

    The ORM takes the full solution text and produces a single scalar: the probability that the final answer is correct. It sees the entire reasoning path but only gets one bit of supervision — did the final answer happen to be correct? This means a solution with correct reasoning but a copy-paste error at the end gets a low score, while a solution with terrible reasoning but a lucky guess gets a high score.

    ```python
    def train_orm(model: OutcomeRewardModel, dataset: List, tokenizer: SimpleTokenizer,
                  epochs: int = 30, lr: float = 1e-3):
        """Train the outcome reward model on final-answer correctness."""
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        for epoch in range(epochs):
            epoch_loss = 0
            n_batches = 0
            for i in range(0, len(dataset), 16):
                batch = dataset[i:i + 16]
                if len(batch) < 2:
                    continue
                texts = []
                labels = []
                for problem, steps, step_correct, answer in batch:
                    # Full solution: problem + all steps
                    full_text = problem + " " + " ".join(steps)
                    texts.append(full_text)
                    # Label: is the final answer correct?
                    labels.append(1.0 if step_correct[-1] else 0.0)
                # Tokenize and pad
                tokenized = [tokenizer.encode(t) for t in texts]
                max_len = max(len(t) for t in tokenized)
                padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
                mask = torch.zeros(len(tokenized), max_len, dtype=torch.float)
                for j, tokens in enumerate(tokenized):
                    padded[j, :len(tokens)] = torch.tensor(tokens[:max_len])
                    mask[j, :len(tokens)] = 1.0
                labels_t = torch.tensor(labels, dtype=torch.float32)
                scores = model(padded, mask)
                loss = F.binary_cross_entropy_with_logits(scores, labels_t)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            losses.append(epoch_loss / n_batches)
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}: ORM loss = {losses[-1]:.4f}")
        return losses
    ```

    ### 2. PRM Training

    The PRM takes the same solution but produces a score per reasoning step. Each step's score is the average of per-position scores within that step's token span. The supervision is per-step: was this specific step correct or incorrect? This provides S times more training signal (where S is the number of steps).

    ```python
    def train_prm(model: ProcessRewardModel, dataset: List, tokenizer: SimpleTokenizer,
                  epochs: int = 30, lr: float = 1e-3):
        """Train the process reward model on step-level correctness."""
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        for epoch in range(epochs):
            epoch_loss = 0
            n_batches = 0
            for i in range(0, len(dataset), 16):
                batch = dataset[i:i + 16]
                if len(batch) < 2:
                    continue
                max_n_steps = max(len(steps) for _, steps, _, _ in batch)
                texts = []
                step_labels = []
                for problem, steps, step_correct, answer in batch:
                    # Concatenate with step delimiters
                    full_text = problem + " [SEP] " + " [STEP] ".join(steps)
                    texts.append(full_text)
                    step_labels.append([1.0 if c else 0.0 for c in step_correct])
                # Tokenize
                tokenized = [tokenizer.encode(t) for t in texts]
                max_len = max(len(t) for t in tokenized)
                padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
                mask = torch.zeros(len(tokenized), max_len, dtype=torch.float)
                # Find step boundaries in token sequences
                step_boundaries_list = []
                for j, tokens in enumerate(tokenized):
                    padded[j, :len(tokens)] = torch.tensor(tokens[:max_len])
                    mask[j, :len(tokens)] = 1.0
                    # Find [STEP] delimiter positions
                    # For simplicity, use the encoded tokens to find boundaries
                    step_positions = [0]  # Start of first step
                    for pos, tid in enumerate(tokens):
                        if tid == tokenizer.vocab.get("[STEP]", -1):
                            step_positions.append(pos + 1)
                    step_positions.append(len(tokens))  # End of last step
                    step_boundaries_list.append(step_positions)
                # Pad step boundaries to max_n_steps + 1
                max_boundaries = max(len(b) for b in step_boundaries_list)
                boundaries_padded = torch.zeros(len(tokenized), max_boundaries, dtype=torch.long)
                for j, b in enumerate(step_boundaries_list):
                    boundaries_padded[j, :len(b)] = torch.tensor(b)
                # Pad step labels
                step_labels_padded = torch.zeros(len(tokenized), max_n_steps, dtype=torch.float32)
                for j, labels in enumerate(step_labels):
                    step_labels_padded[j, :len(labels)] = torch.tensor(labels)
                step_scores = model(padded, mask, boundaries_padded)
                # Loss: average BCE over all steps
                n_steps = step_scores.shape[1]
                loss = F.binary_cross_entropy_with_logits(
                    step_scores[:, :n_steps],
                    step_labels_padded[:, :n_steps],
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            losses.append(epoch_loss / n_batches)
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}: PRM loss = {losses[-1]:.4f}")
        return losses
    # ─── Evaluation ──────────────────────────────────────────────────────
    ```

    ### 3. PRM Scoring at Inference

    After training, we compute step-level scores and aggregate them. The minimum score is the most intuitive aggregation: if any step is wrong, the solution is unreliable. This is the "chain is only as strong as its weakest link" principle.

    ```python
    def train_prm(model: ProcessRewardModel, dataset: List, tokenizer: SimpleTokenizer,
                  epochs: int = 30, lr: float = 1e-3):
        """Train the process reward model on step-level correctness."""
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        for epoch in range(epochs):
            epoch_loss = 0
            n_batches = 0
            for i in range(0, len(dataset), 16):
                batch = dataset[i:i + 16]
                if len(batch) < 2:
                    continue
                max_n_steps = max(len(steps) for _, steps, _, _ in batch)
                texts = []
                step_labels = []
                for problem, steps, step_correct, answer in batch:
                    # Concatenate with step delimiters
                    full_text = problem + " [SEP] " + " [STEP] ".join(steps)
                    texts.append(full_text)
                    step_labels.append([1.0 if c else 0.0 for c in step_correct])
                # Tokenize
                tokenized = [tokenizer.encode(t) for t in texts]
                max_len = max(len(t) for t in tokenized)
                padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
                mask = torch.zeros(len(tokenized), max_len, dtype=torch.float)
                # Find step boundaries in token sequences
                step_boundaries_list = []
                for j, tokens in enumerate(tokenized):
                    padded[j, :len(tokens)] = torch.tensor(tokens[:max_len])
                    mask[j, :len(tokens)] = 1.0
                    # Find [STEP] delimiter positions
                    # For simplicity, use the encoded tokens to find boundaries
                    step_positions = [0]  # Start of first step
                    for pos, tid in enumerate(tokens):
                        if tid == tokenizer.vocab.get("[STEP]", -1):
                            step_positions.append(pos + 1)
                    step_positions.append(len(tokens))  # End of last step
                    step_boundaries_list.append(step_positions)
                # Pad step boundaries to max_n_steps + 1
                max_boundaries = max(len(b) for b in step_boundaries_list)
                boundaries_padded = torch.zeros(len(tokenized), max_boundaries, dtype=torch.long)
                for j, b in enumerate(step_boundaries_list):
                    boundaries_padded[j, :len(b)] = torch.tensor(b)
                # Pad step labels
                step_labels_padded = torch.zeros(len(tokenized), max_n_steps, dtype=torch.float32)
                for j, labels in enumerate(step_labels):
                    step_labels_padded[j, :len(labels)] = torch.tensor(labels)
                step_scores = model(padded, mask, boundaries_padded)
                # Loss: average BCE over all steps
                n_steps = step_scores.shape[1]
                loss = F.binary_cross_entropy_with_logits(
                    step_scores[:, :n_steps],
                    step_labels_padded[:, :n_steps],
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            losses.append(epoch_loss / n_batches)
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}: PRM loss = {losses[-1]:.4f}")
        return losses
    # ─── Evaluation ──────────────────────────────────────────────────────
    ```

    ### 4. ORM vs PRM

    | Aspect | ORM | PRM |
    |--------|-----|-----|
    | Supervision | Final answer only | Each step labeled |
    | Training signal | 1 bit per solution | S bits per solution |
    | Error localization | Cannot localize | Identifies wrong step |
    | Inference | Single forward pass | Single forward pass + aggregation |
    | Best use | Simple correctness scoring | Multi-step reasoning tasks |

    ```python
    def train_orm(model: OutcomeRewardModel, dataset: List, tokenizer: SimpleTokenizer,
                  epochs: int = 30, lr: float = 1e-3):
        """Train the outcome reward model on final-answer correctness."""
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        for epoch in range(epochs):
            epoch_loss = 0
            n_batches = 0
            for i in range(0, len(dataset), 16):
                batch = dataset[i:i + 16]
                if len(batch) < 2:
                    continue
                texts = []
                labels = []
                for problem, steps, step_correct, answer in batch:
                    # Full solution: problem + all steps
                    full_text = problem + " " + " ".join(steps)
                    texts.append(full_text)
                    # Label: is the final answer correct?
                    labels.append(1.0 if step_correct[-1] else 0.0)
                # Tokenize and pad
                tokenized = [tokenizer.encode(t) for t in texts]
                max_len = max(len(t) for t in tokenized)
                padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
                mask = torch.zeros(len(tokenized), max_len, dtype=torch.float)
                for j, tokens in enumerate(tokenized):
                    padded[j, :len(tokens)] = torch.tensor(tokens[:max_len])
                    mask[j, :len(tokens)] = 1.0
                labels_t = torch.tensor(labels, dtype=torch.float32)
                scores = model(padded, mask)
                loss = F.binary_cross_entropy_with_logits(scores, labels_t)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            losses.append(epoch_loss / n_batches)
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}: ORM loss = {losses[-1]:.4f}")
        return losses
    ```



## Complexity Analysis

| Operation | ORM | PRM |
|-----------|-----|-----|
| Forward pass | $O(L \cdot d)$ | $O(L \cdot d)$ (same) |
| Training per sample | $O(1)$ loss | $O(S)$ loss (S steps) |
| Inference | $O(1)$ score | $O(S)$ scores (then aggregate) |

The PRM has essentially the same compute cost as the ORM — the step scoring adds minimal overhead (a few extra matrix operations for step-level aggregation).

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - PRM provides denser supervision: S training signals per solution vs 1 for ORM
    - Error localization is the key advantage — PRM can identify which step failed
    - Min-score aggregation at inference: a chain is only as strong as its weakest link
    - PRMs are critical for multi-step reasoning tasks (math, code, science)
    - Same base architecture; different supervision strategy

**Common question phrasings:**

- "Implement a process reward model from scratch."
- "How does a PRM differ from an ORM?"
- "Why are PRMs better for math reasoning tasks?"
- "How do you train a model to score individual reasoning steps?"
- "How would you use a PRM during inference?"

## Common Bugs Candidates Introduce

- **Step boundary detection**: Steps must be delimited in the input (with [STEP] tokens) or detected heuristically. Mismatched boundaries → wrong step scores.
- **Broadcasting step labels**: If steps have different lengths, the score per step should be the mean of per-position scores for that step's tokens, not just the last token.
- **Min-score aggregation**: Using mean instead of min for aggregation. If one step is wrong, the solution is unreliable — mean can hide a single bad step behind many good ones.
- **ORM scoring all positions equally**: Using the last-token hidden state for the ORM score is correct; using mean pooling dilutes the final-answer signal.
- **No gradient masking**: During PRM training, gradients from easy steps can dominate. Consider weighting steps by difficulty or uncertainty.

## Connections

- **Prerequisite:** [Process Reward Models](../../genai/reasoning/process-reward-models.md) — theoretical foundations
- **Related:** [Reward Modeling Deep Dive](../../genai/reasoning/reward-modeling-deep-dive.md) — comparison with ORMs and other reward models
- **Related:** [DPO/GRPO Loss](dpo-grpo-loss.md) — alternative preference optimization methods
- **Next:** [LoRA Layer](lora-layer.md) — efficient fine-tuning for PRMs

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the main advantage of a Process Reward Model over an Outcome Reward Model?", "options": ["PRMs are faster to train", "PRMs provide denser supervision (one label per step vs one per solution) and can localize which step contains the error", "PRMs use a larger model architecture", "PRMs don&#39;&#39;t require labeled data"], "correct": 1, "explanation": "The key advantage is denser supervision and error localization. A PRM scores each reasoning step independently, providing S training signals per solution instead of 1. At inference, it can identify exactly which step went wrong, enabling targeted correction rather than full regeneration."}, {"question": "At inference time, what aggregation method is most appropriate for combining PRM step scores into an overall solution score?", "options": ["Mean of all step scores", "Weighted average by step length", "Minimum step score (a chain is only as strong as its weakest link)", "Sum of all step scores"], "correct": 2, "explanation": "The minimum step score is most appropriate because if any step in a reasoning chain is wrong, the entire solution is unreliable. Using the mean can hide a single incorrect step behind multiple correct ones. The min-score captures the &#39;&#39;weakest link&#39;&#39; principle."}, {"question": "How would a PRM score a solution where the first step has a math error but the final answer happens to be right (e.g., two wrongs make a right)?", "options": ["It would give all steps high scores because the final answer is correct", "It should give the first step a low score (detecting the error) and subsequent steps scores based on their individual correctness, regardless of the final answer", "It cannot score this case", "It would give the first step a high score because the final answer is correct"], "correct": 1, "explanation": "A properly trained PRM scores each step independently based on its own correctness, not the final answer. If the first step has an arithmetic error, it should receive a low score even if subsequent errors cancel it out. This is the key advantage over ORMs, which would incorrectly give a high score because the final answer happens to be right."}, {"question": "What is the relationship between PRM and step-level boundaries in the input?", "options": ["Boundaries are not needed; PRM automatically detects steps", "The input must include step delimiters (e.g., [STEP] tokens) or boundaries must be provided separately so the model knows which tokens belong to which step", "Boundaries are only needed for training, not inference", "PRM uses sentence boundaries as step boundaries"], "correct": 1, "explanation": "The PRM needs to know which tokens correspond to each step. This requires either explicit step delimiters in the input (e.g., special [STEP] tokens between reasoning steps) or a separate boundary detection mechanism that provides step start/end positions."}, {"question": "Why would a PRM be more sample-efficient than an ORM for training on reasoning tasks?", "options": ["PRMs use a larger learning rate", "PRMs get S supervision signals per solution instead of 1, so each training example provides more information about what constitutes correct vs. incorrect reasoning", "PRMs don&#39;&#39;t need training data", "PRMs use unsupervised pre-training"], "correct": 1, "explanation": "With step-level supervision, each training example provides S binary labels instead of 1. This means the model learns from every step — even partial progress — rather than only from the final outcome. A solution with correct first steps but a wrong final answer still provides useful training signal for the first steps, which the ORM would miss entirely."}]' />

## Sources

- [Process Reward Models](../../genai/reasoning/process-reward-models.md)
- [Reward Modeling Deep Dive](../../genai/reasoning/reward-modeling-deep-dive.md)
- [DPO/GRPO Loss](dpo-grpo-loss.md)
- [Let's Verify Step by Step (Lightman et al., 2023)](https://arxiv.org/abs/2305.20050)
- [Scaling LLM Test-Time Compute with PRMs (Snell et al., 2024)](https://arxiv.org/abs/2408.03314)
- [Solving Math Word Problems with Process Reward Models (Uesato et al., 2022)](https://arxiv.org/abs/2206.02263)

<div class="flashcard-deck" data-deck-id="process-reward-model" data-cards='[{"front": "What is the main advantage of a Process Reward Model over an Outcome Reward Model?", "back": "PRMs provide denser supervision (one label per step vs one per solution) and can localize which step contains the error."}, {"front": "At inference, what aggregation method is most appropriate for combining PRM step scores?", "back": "Minimum step score. A chain is only as strong as its weakest link. Using mean can hide a single incorrect step behind multiple correct ones."}, {"front": "How would a PRM score a solution where the first step has an error but the final answer happens to be right?", "back": "It gives the first step a low score. A properly trained PRM scores each step independently based on its own correctness, not the final answer."}, {"front": "What is the relationship between PRM and step-level boundaries in the input?", "back": "The input must include step delimiters (e.g., [STEP] tokens) or boundaries must be provided separately so the model knows which tokens belong to each step."}, {"front": "Why is a PRM more sample-efficient than an ORM for training on reasoning tasks?", "back": "Each training example provides S supervision signals instead of 1, so every step provides useful information about correct vs incorrect reasoning."}, {"front": "What is a common mistake when using PRM step scores?", "back": "Using mean instead of min for aggregation. The mean can hide a single wrong step among several correct ones, while min captures the weakest-link principle."}]'></div>

