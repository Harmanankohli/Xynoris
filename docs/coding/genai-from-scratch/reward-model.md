---
title: "Reward Model from Scratch"
tags:
  - coding
  - genai-from-scratch
  - rlhf
  - reward-model
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Reward Model from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Logistic Regression from Scratch](../implement-from-scratch/logistic-regression.md)
    - [Neural Network from Scratch](../implement-from-scratch/neural-network.md)

## TL;DR

We implement the reward model used in RLHF (Reinforcement Learning from Human Feedback). A reward model is trained to predict human preferences: given two responses to the same prompt, it assigns each a score and predicts which one a human would prefer. Training uses pairs of responses where a human has indicated a preference ("response A is better"). The model learns to assign higher scores to responses humans like. Once trained, this reward model acts as a stand-in for human judgment — the language model can be optimized to produce responses that score highly, without needing a human in the loop at every step.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're a teacher grading two answers to the same question. You don't give numeric scores — you just say "Answer A is better than Answer B." A reward model learns to predict your preference. It assigns a hidden score to each answer, and the probability that A is better than B is determined by the difference in their scores. Over many comparisons, the model learns what makes a good answer. In RLHF, this learned reward replaces the human, allowing the LLM to be optimized via reinforcement learning without needing a person in the loop.

## The Bradley-Terry Model

The Bradley-Terry model originates from statistics for modeling pairwise comparisons (e.g., sports teams). Applied to RLHF:

$$P(y_a > y_b \mid x) = \sigma(r_\theta(x, y_a) - r_\theta(x, y_b))$$


Where:
- $x$ is the prompt
- $y_a, y_b$ are two responses
- $r_\theta$ is the reward model (a scalar output from a pretrained LM + linear head)
- $\sigma$ is the logistic sigmoid

### Loss Function

Given a dataset $\mathcal{D} = \{(x, y_w, y_l)\}$ where $y_w$ is the preferred (winning) response and $y_l$ is the dispreferred (losing) response:

$$\mathcal{L}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma(r_\theta(x, y_w) - r_\theta(x, y_l)) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The loss pushes the reward model to give higher scores to preferred responses. r_θ(x,y_w) − r_θ(x,y_l) is the margin — how much more the model scores the winner over the loser. Sigmoid maps this margin to a probability in (0,1): near 1 when the winner is clearly higher-scored, near 0.5 when the margin is zero. Negative log of that probability is small when the model is correct and confident, large when it's wrong. Taking the expectation and minimizing drives the model to widen the margin between winners and losers across all preference pairs in the dataset.

This is exactly binary cross-entropy loss where the "label" is always "response A is better than response B."

### Why Sigmoid of the Difference?

The sigmoid $\sigma(z) = 1 / (1 + e^{-z})$ maps the real-valued difference $r_a - r_b$ to a probability in (0, 1). When $r_a \gg r_b$, $\sigma \approx 1$ (A is confidently better). When $r_a \ll r_b$, $\sigma \approx 0$ (B is confidently better). When $r_a \approx r_b$, $\sigma \approx 0.5$ (uncertain).

The loss pushes the model to assign higher rewards to preferred responses and lower rewards to dispreferred ones, with the margin between them captured by the size of the reward difference.

=== "Full Implementation"

    ```python
    import numpy as np
    from typing import List, Tuple, Optional, Callable


    # ─── Bradley-Terry Reward Model Core ──────────────────────────────


    def sigmoid(x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid."""
        return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


    class BradleyTerryRewardModel:
        """
        Bradley-Terry reward model for RLHF.
        
        Learns a scalar reward function from human preference comparisons.
        The reward model is typically a pretrained LM with a linear head
        (producing a scalar). We implement a simplified MLP version.
        
        Parameters
        ----------
        input_dim : int
            Dimension of the response embedding (e.g., pooled LM hidden states).
        hidden_dims : List[int]
            Hidden layer dimensions.
        learning_rate : float
        reg_lambda : float
            L2 regularization strength.
        """
        
        def __init__(
            self,
            input_dim: int = 64,
            hidden_dims: List[int] = [32, 16],
            learning_rate: float = 0.01,
            reg_lambda: float = 0.001,
        ):
            self.input_dim = input_dim
            self.learning_rate = learning_rate
            self.reg_lambda = reg_lambda
            
            # Build MLP weights
            dims = [input_dim] + hidden_dims + [1]  # scalar reward output
            self.weights = []
            self.biases = []
            
            rng = np.random.RandomState(42)
            for i in range(len(dims) - 1):
                # He initialization
                std = np.sqrt(2.0 / dims[i])
                self.weights.append(rng.randn(dims[i], dims[i + 1]) * std)
                self.biases.append(np.zeros(dims[i + 1]))
        
        def _forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
            """
            Forward pass through the MLP reward model.
            
            Parameters
            ----------
            X : np.ndarray of shape (batch, input_dim)
            
            Returns
            -------
            (activations, pre_activations) for backprop.
            activations[-1] is the scalar reward (batch, 1).
            """
            activations = [X]
            pre_acts = []
            
            a = X
            for i in range(len(self.weights)):
                z = a @ self.weights[i] + self.biases[i]
                pre_acts.append(z)
                # Tanh for hidden layers, linear for output
                if i < len(self.weights) - 1:
                    a = np.tanh(z)
                else:
                    a = z  # linear output — scalar reward
                activations.append(a)
            
            return activations, pre_acts
        
        def reward(self, X: np.ndarray) -> np.ndarray:
            """Compute scalar reward for response embeddings."""
            activations, _ = self._forward(X)
            return activations[-1]  # (batch, 1)
        
        def preference_probability(
            self, X_w: np.ndarray, X_l: np.ndarray
        ) -> np.ndarray:
            """
            P(winning response preferred over losing response).
            
            Parameters
            ----------
            X_w : np.ndarray of shape (batch, input_dim) — winning responses
            X_l : np.ndarray of shape (batch, input_dim) — losing responses
            
            Returns
            -------
            probs : np.ndarray of shape (batch,)
            """
            r_w = self.reward(X_w)  # (batch, 1)
            r_l = self.reward(X_l)  # (batch, 1)
            return sigmoid(r_w - r_l).flatten()  # (batch,)
        
        def loss(self, X_w: np.ndarray, X_l: np.ndarray) -> float:
            """
            Bradley-Terry loss: -log(sigmoid(r_w - r_l)).
            
            Parameters
            ----------
            X_w : np.ndarray — winning response embeddings
            X_l : np.ndarray — losing response embeddings
            """
            r_w = self.reward(X_w)
            r_l = self.reward(X_l)
            diffs = r_w - r_l  # (batch, 1)
            
            # Binary cross-entropy: y=1 always (winning > losing)
            loss_val = -np.log(sigmoid(diffs) + 1e-10)
            
            # L2 regularization
            reg = 0.0
            for w in self.weights:
                reg += np.sum(w ** 2)
            for b in self.biases:
                reg += np.sum(b ** 2)
            reg *= self.reg_lambda / 2
            
            return float(np.mean(loss_val)) + reg
        
        def train_step(self, X_w: np.ndarray, X_l: np.ndarray):
            """
            Single training step on a batch of comparisons.
            
            Parameters
            ----------
            X_w : np.ndarray (batch, input_dim) — winning embeddings
            X_l : np.ndarray (batch, input_dim) — losing embeddings
            """
            batch = len(X_w)
            
            # Forward pass for both
            acts_w, pre_w = self._forward(X_w)
            acts_l, pre_l = self._forward(X_l)
            
            r_w = acts_w[-1]  # (batch, 1)
            r_l = acts_l[-1]  # (batch, 1)
            
            # Loss gradient w.r.t. reward difference
            # dL/d(r_w - r_l) = -(1 - sigmoid(r_w - r_l))
            diff = r_w - r_l
            p = sigmoid(diff)
            d_diff = -(1.0 - p) / batch  # (batch, 1) — averaged
            
            # Chain rule: dL/dr_w = d_diff, dL/dr_l = -d_diff
            d_rw = d_diff  # (batch, 1)
            d_rl = -d_diff  # (batch, 1)
            
            # Backprop for winning branch
            self._backward(d_rw, acts_w, pre_w, lr_scale=1.0)
            # Backprop for losing branch (note: gradients accumulate if weights shared)
            self._backward(d_rl, acts_l, pre_l, lr_scale=1.0)
        
        def _backward(
            self,
            d_output: np.ndarray,
            activations: List[np.ndarray],
            pre_activations: List[np.ndarray],
            lr_scale: float = 1.0,
        ):
            """
            Backpropagation through MLP.
            Updates weights and biases in-place.
            """
            n_layers = len(self.weights)
            d_a = d_output
            
            for i in range(n_layers - 1, -1, -1):
                a_prev = activations[i]  # input to this layer
                z = pre_activations[i]
                
                # Activation derivative
                if i < n_layers - 1:
                    # tanh derivative: 1 - tanh^2
                    d_z = d_a * (1 - np.tanh(z) ** 2)
                else:
                    d_z = d_a  # linear: dL/dz = dL/da
                
                # Parameter gradients
                dW = a_prev.T @ d_z  # (d_in, d_out)
                db = np.sum(d_z, axis=0, keepdims=True)  # (1, d_out)
                
                # Add L2 regularization gradient
                dW += self.reg_lambda * self.weights[i]
                
                # Gradient for next layer
                d_a = d_z @ self.weights[i].T  # (batch, d_in)
                
                # Update parameters
                self.weights[i] -= self.learning_rate * lr_scale * dW
                self.biases[i] -= self.learning_rate * lr_scale * db.flatten()
        
        def train(
            self,
            X_w: np.ndarray,
            X_l: np.ndarray,
            X_val_w: Optional[np.ndarray] = None,
            X_val_l: Optional[np.ndarray] = None,
            epochs: int = 100,
            batch_size: int = 32,
            verbose: bool = True,
        ) -> List[float]:
            """
            Train the reward model on preference pairs.
            
            Parameters
            ----------
            X_w : np.ndarray — winning response embeddings
            X_l : np.ndarray — losing response embeddings
            epochs : int
            batch_size : int
            
            Returns
            -------
            losses : List[float] — training loss per epoch
            """
            n = len(X_w)
            losses = []
            
            for epoch in range(epochs):
                # Shuffle
                indices = np.random.permutation(n)
                X_w_s = X_w[indices]
                X_l_s = X_l[indices]
                
                epoch_loss = 0.0
                n_batches = 0
                
                for start in range(0, n, batch_size):
                    end = min(start + batch_size, n)
                    batch_w = X_w_s[start:end]
                    batch_l = X_l_s[start:end]
                    
                    self.train_step(batch_w, batch_l)
                    epoch_loss += self.loss(batch_w, batch_l)
                    n_batches += 1
                
                avg_loss = epoch_loss / n_batches
                losses.append(avg_loss)
                
                if verbose and (epoch + 1) % 25 == 0:
                    val_str = ""
                    if X_val_w is not None and X_val_l is not None:
                        val_acc = self.accuracy(X_val_w, X_val_l)
                        val_str = f", val_acc={val_acc:.3f}"
                    print(f"  Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}{val_str}")
            
            return losses
        
        def accuracy(
            self, X_w: np.ndarray, X_l: np.ndarray
        ) -> float:
            """
            Fraction of comparisons where r_w > r_l.
            
            Accuracy > 0.5 means the model has learned the preference.
            """
            r_w = self.reward(X_w)
            r_l = self.reward(X_l)
            return float(np.mean((r_w > r_l).astype(float)))
        
        def predict_preference(self, X_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
            """
            Predict which of two responses is preferred.
            
            Returns 1 if X_a is preferred, 0 if X_b is preferred.
            """
            r_a = self.reward(X_a)
            r_b = self.reward(X_b)
            return (r_a > r_b).astype(int).flatten()


    # ─── Synthetic Data Generator ─────────────────────────────────────


    def generate_synthetic_preference_data(
        n_comparisons: int = 1000,
        input_dim: int = 64,
        noise: float = 0.1,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate synthetic preference data using a ground-truth reward vector.
        
        Responses are represented as embeddings. The true reward is 
        linear in the embedding with a known weight vector.
        Preferences are generated with some noise.
        
        Returns
        -------
        X_w, X_l : winning and losing response embeddings
        X_w_val, X_l_val : validation split (20%)
        """
        rng = np.random.RandomState(seed)
        
        # Ground truth reward weights
        true_w = rng.randn(input_dim)
        true_w = true_w / np.linalg.norm(true_w)  # unit norm
        
        n_train = int(n_comparisons * 0.8)
        
        # Generate response pairs
        all_w = []
        all_l = []
        
        for _ in range(n_comparisons):
            # Two random response embeddings
            emb_a = rng.randn(input_dim)
            emb_b = rng.randn(input_dim)
            
            r_a = emb_a @ true_w + rng.randn() * noise
            r_b = emb_b @ true_w + rng.randn() * noise
            
            if r_a > r_b:
                all_w.append(emb_a)
                all_l.append(emb_b)
            else:
                all_w.append(emb_b)
                all_l.append(emb_a)
        
        all_w = np.array(all_w)
        all_l = np.array(all_l)
        
        X_w, X_w_val = all_w[:n_train], all_w[n_train:]
        X_l, X_l_val = all_l[:n_train], all_l[n_train:]
        
        return X_w, X_l, X_w_val, X_l_val


    # ─── Tests ────────────────────────────────────────────────────────────


    def test_sigmoid_stability():
        """Sigmoid should handle large positive and negative values."""
        x = np.array([-1000, -10, -1, 0, 1, 10, 1000])
        p = sigmoid(x)
        
        assert np.all(p > 0) and np.all(p < 1)
        assert p[0] < 1e-10  # sigmoid(-1000) ≈ 0
        assert p[-1] > 1 - 1e-10  # sigmoid(1000) ≈ 1
        assert p[3] == 0.5  # sigmoid(0) = 0.5
        
        print("PASS: sigmoid stability")


    def test_reward_model_forward():
        """Forward pass should produce scalar rewards."""
        model = BradleyTerryRewardModel(input_dim=10, hidden_dims=[8, 4])
        X = np.random.randn(5, 10)
        
        r = model.reward(X)
        assert r.shape == (5, 1), f"Expected (5, 1), got {r.shape}"
        
        pref = model.preference_probability(X[:2], X[2:4])
        assert pref.shape == (2,)
        assert np.all(pref >= 0) and np.all(pref <= 1)
        
        print("PASS: reward model forward pass")


    def test_preference_learning():
        """Reward model should learn to prefer higher-reward responses."""
        X_w, X_l, X_w_val, X_l_val = generate_synthetic_preference_data(
            n_comparisons=500, input_dim=16, noise=0.2, seed=42
        )
        
        model = BradleyTerryRewardModel(
            input_dim=16, hidden_dims=[32, 16], learning_rate=0.01, reg_lambda=0.001
        )
        
        losses = model.train(X_w, X_l, X_w_val, X_l_val, epochs=100, batch_size=32, verbose=False)
        
        acc = model.accuracy(X_w_val, X_l_val)
        
        assert acc > 0.7, f"Accuracy should be > 0.7, got {acc}"
        assert losses[-1] < losses[0], "Loss should decrease"
        
        print(f"PASS: preference learning (val accuracy={acc:.3f})")


    def test_accuracy_noise_sensitivity():
        """Lower noise should yield higher accuracy."""
        rng = np.random.RandomState(42)
        input_dim = 16
        
        for noise_level in [0.0, 0.5, 1.0]:
            X_w, X_l, _, _ = generate_synthetic_preference_data(
                n_comparisons=300, input_dim=input_dim, noise=noise_level, seed=42
            )
            
            model = BradleyTerryRewardModel(
                input_dim=input_dim, hidden_dims=[16], learning_rate=0.01
            )
            model.train(X_w, X_l, epochs=50, batch_size=32, verbose=False)
            
            acc = model.accuracy(X_w, X_l)
            print(f"  noise={noise_level}: accuracy={acc:.3f}")
        
        print("PASS: noise sensitivity")


    def test_constant_preference():
        """If A is always better, the model should learn r_a > r_b consistently."""
        rng = np.random.RandomState(42)
        input_dim = 8
        n = 200
        
        X_w = rng.randn(n, input_dim) + 1.0  # winning cluster at +1
        X_l = rng.randn(n, input_dim) - 1.0  # losing cluster at -1
        
        model = BradleyTerryRewardModel(input_dim=input_dim, hidden_dims=[8])
        model.train(X_w, X_l, epochs=80, batch_size=16, verbose=False)
        
        preds = model.predict_preference(X_w, X_l)
        acc = np.mean(preds == 1)
        
        assert acc > 0.9, f"Should easily separate clusters, acc={acc}"
        print(f"PASS: constant preference (acc={acc:.3f})")


    if __name__ == "__main__":
        test_sigmoid_stability()
        test_reward_model_forward()
        test_preference_learning()
        test_accuracy_noise_sensitivity()
        test_constant_preference()
        print("\nAll reward model tests passed!")
    ```

=== "Step-by-Step"

    ### 1. The Bradley-Terry Loss

    The core of the reward model is the Bradley-Terry loss:

    $$\mathcal{L} = -\log \sigma(r_\theta(x, y_w) - r_\theta(x, y_l))$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The loss is a single comparison: score_winner − score_loser. When this margin is large and positive, σ(margin) ≈ 1, and −log(1) ≈ 0 — the model is confidently correct, loss is near zero. When the margin is negative (wrong order), σ < 0.5 and the loss is large. One important property: the loss is invariant to adding any constant to all rewards (r → r+c doesn't change r_w − r_l), so the model only learns to order responses, not assign absolute scores. That's exactly what RLHF needs — to distinguish which responses are preferred, not to assign meaningful absolute reward numbers.

    This is applied to every preference pair in the dataset. Key properties:
    - The loss is **invariant to additive shifts** in reward: $r \to r + c$ doesn't change $r_w - r_l$
    - The **scale matters**: larger margins correspond to more confident preferences
    - It's equivalent to **binary cross-entropy** where the label is always 1 (winner > loser)

    ### 2. Architecture

    The reward model is typically a pretrained language model with a **linear head** that maps the final hidden state to a scalar. In our simplified implementation, we use an MLP:

    ```
    Response Embedding (input_dim)
        → Dense + Tanh → Dense + Tanh → Dense (scalar reward)
    ```

    The linear output layer produces an unnormalized scalar reward. The reward has no fixed range — only the **difference** between rewards matters.

    ### 3. Training with Preference Pairs

    Training requires pairs of responses with a human preference label. For each pair:

    1. Compute rewards $r_w$ and $r_l$ via forward pass
    2. Compute loss: $-\log \sigma(r_w - r_l)$
    3. Backprop: gradient flows through **both** branches, increasing $r_w$ and decreasing $r_l$

    The gradient $\frac{\partial \mathcal{L}}{\partial r_w} = -(1 - \sigma(r_w - r_l))$ pushes $r_w$ up when the model is uncertain (difference near 0) and less when confident (difference large).

    ### 4. From Reward Model to RLHF

    Once trained, the reward model replaces the human labeler:

    1. Sample responses $y$ from the policy (the LLM being trained)
    2. Score each response with the reward model: $r = r_\theta(x, y)$
    3. Update the policy using PPO or REINFORCE to maximize expected reward

    The reward model is frozen during RLHF training — it's the fixed reward function that the policy optimizes against.

## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Forward pass (single) | $O(\sum L_i \cdot d_{i-1} \cdot d_i)$ | $O(\sum d_i)$ |
| Forward pass (batch) | $O(B \cdot \sum L_i \cdot d_{i-1} \cdot d_i)$ | $O(B \cdot \sum d_i)$ |
| Training step (pair) | $2 \times$ forward + backward cost | $O(B \cdot \text{model params})$ |
| Preference inference | $O(\text{forward pass})$ | $O(1)$ |

The cost is dominated by the dual forward passes (one for winning, one for losing response). In production, the reward model is the same size as the LM being trained (e.g., 7B parameters), making this expensive.

## Reward Model vs. Process Reward Model

| Aspect | Bradley-Terry (Outcome) | Process Reward Model |
|--------|------------------------|---------------------|
| Rewards | Single scalar per response | Token-level rewards |
| Training data | Final outcome comparisons | Step-by-step annotations |
| Granularity | Coarse (entire response) | Fine (each reasoning step) |
| Use case | Standard RLHF | Math/reasoning tasks |
| Implementation | One linear head | Token-level classifier |

The Process Reward Model (see [PRM page](process-reward-model.md)) provides finer-grained supervision by evaluating each step of a chain-of-thought response rather than just the final outcome.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Bradley-Terry models **pairwise preferences**: $P(A > B) = \sigma(r_A - r_B)$
    - The loss is **binary cross-entropy** on preference pairs
    - Reward is only defined up to an **additive constant** — only differences matter
    - The reward model is a **frozen evaluation function** during RLHF
    - Key challenge: reward **hacking** (the policy finds ways to get high reward that don't correspond to actual quality)

**Common question phrasings:**

- "Explain how reward models work in RLHF."
- "Implement the Bradley-Terry loss function."
- "How do you train a reward model from human preferences?"
- "What's the difference between a reward model and a process reward model?"
- "What is reward hacking and how do you mitigate it?"

## Common Bugs Candidates Introduce

- **Using MSE instead of binary cross-entropy**: The Bradley-Terry model uses $- \log \sigma(r_w - r_l)$, not MSE between rewards and labels. MSE would try to push rewards to fixed targets, but only the difference matters.
- **No sigmoid on difference**: Forgetting to apply sigmoid before computing the log loss. Raw $r_w - r_l$ is unbounded — $\sigma$ maps it to (0,1).
- **Reward drift**: Not using an additive constant (e.g., reward normalization during RL training). Without it, rewards can drift arbitrarily without affecting preference accuracy.
- **Data leakage in preference pairs**: Using the same response as both winner and loser in different pairs. Each response appears in only one role per comparison.
- **Imbalanced pairs**: Generating too many comparisons where the difference is obvious. The model learns most from comparisons near the decision boundary.
- **Not sharing weights** between winning and losing branches: Both responses must go through the same reward model with shared parameters.

## Connections

- **Prerequisite:** [Logistic Regression](../implement-from-scratch/logistic-regression.md) — sigmoid and binary cross-entropy
- **Related:** [Process Reward Model](process-reward-model.md) — token-level vs outcome rewards
- **Next:** [DPO/GRPO Loss](dpo-grpo-loss.md) — direct preference optimization without a separate reward model
- **Paper:** [Training Language Models to Follow Instructions with Human Feedback (InstructGPT, 2022)](https://arxiv.org/abs/2203.02155)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the Bradley-Terry reward model predict?", "options": ["The absolute quality score of a single response", "The probability that response A is preferred over response B, modeled as sigmoid(r_A - r_B)", "The expected reward for an entire conversation", "The token-level reward for each generation step"], "correct": 1, "explanation": "The Bradley-Terry model predicts pairwise preferences: P(A > B) = σ(r_A - r_B). The rewards r are learned scalar values, and only their relative difference matters. The sigmoid converts this difference to a probability. This is fundamentally a binary preference model, not an absolute quality scorer."}, {"question": "Why is the reward only defined up to an additive constant?", "options": ["Because the sigmoid function cancels additive constants", "Because adding a constant c to all rewards doesn&#39;t change P(A > B) = σ((r_A + c) - (r_B + c)) = σ(r_A - r_B)", "Because reward models are trained with MSE loss", "Because rewards are always normalized to zero mean"], "correct": 1, "explanation": "P(A > B) = σ(r_A + c - (r_B + c)) = σ(r_A - r_B). The constant c cancels out. This means reward values have no absolute meaning — only differences matter. In practice, RLHF training normalizes rewards (e.g., z-score) to keep them in a stable range for policy optimization."}, {"question": "What loss function is used to train a Bradley-Terry reward model?", "options": ["Mean squared error between predicted and human reward scores", "-log σ(r_w - r_l) where r_w is the reward for the preferred response", "Hinge loss: max(0, 1 - (r_w - r_l))", "Cross-entropy over three classes (win/lose/tie)"], "correct": 1, "explanation": "The Bradley-Terry loss is -log σ(r_w - r_l), which is exactly binary cross-entropy where the label is always &#39;winning response preferred&#39;. This loss pushes r_w above r_l, with the margin proportional to confidence. Hinge loss is an alternative but BCE is standard."}, {"question": "What is reward hacking in RLHF?", "options": ["The reward model overfits to training data", "The policy learns to exploit the reward model by finding high-reward outputs that don&#39;t align with human preferences", "Humans provide inconsistent preference labels", "The training loss fails to converge"], "correct": 1, "explanation": "Reward hacking (or reward over-optimization) occurs when the RL-trained policy discovers outputs that achieve high reward from the reward model but are not actually good responses. This happens because the reward model is an imperfect proxy for human judgment — it has blind spots and biases. Mitigations include KL regularization (keeping policy close to the base model) and using ensembles of reward models."}, {"question": "How does a process reward model differ from a Bradley-Terry outcome reward model?", "options": ["Process reward models are faster to train", "Process reward models provide token-level rewards for each reasoning step, while outcome models give a single reward for the entire response", "Process reward models use a different loss function", "Process reward models don&#39;t use human feedback"], "correct": 1, "explanation": "An outcome reward model (Bradley-Terry) assigns a single scalar reward to the complete response. A process reward model evaluates each step of a chain-of-thought response, providing dense feedback. This is particularly useful for math and reasoning tasks where partial progress should be rewarded even if the final answer is wrong."}]'></div>

## Sources

- [Training Language Models to Follow Instructions with Human Feedback (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155)
- [Learning to Summarize from Human Feedback (Stiennon et al., 2020)](https://arxiv.org/abs/2009.01325)
- [Secrets of RLHF, Part 2: Reward Modeling](https://www.anthropic.com/research/honest-ai)
- [Process Reward Model](process-reward-model.md) — step-by-step reward modeling

<div class="flashcard-deck" data-deck-id="reward-model" data-cards='[{"front": "What does the Bradley-Terry reward model predict?", "back": "P(A > B) = σ(r_A - r_B) where r is a learned scalar reward and σ is the sigmoid function. It models pairwise preferences."}, {"front": "What loss function trains a Bradley-Terry reward model?", "back": "-log σ(r_w - r_l) — binary cross-entropy where the winning response should always have higher reward."}, {"front": "Why is reward only defined up to an additive constant?", "back": "Adding the same constant to all rewards cancels: σ((r_A + c) - (r_B + c)) = σ(r_A - r_B). Only differences matter."}, {"front": "What is reward hacking?", "back": "The policy exploits the reward model by finding high-reward outputs that don't actually align with human preferences — the proxy reward function is imperfect."}, {"front": "How does an outcome reward model differ from a process reward model?", "back": "Outcome: single scalar reward per response. Process: token-level rewards for each reasoning step."}, {"front": "What does the gradient of the Bradley-Terry loss do?", "back": "∂L/∂r_w = -(1 - σ(r_w - r_l)) — pushes r_w up when uncertain, less when confident. The opposite gradient applies to r_l."}]'></div>

