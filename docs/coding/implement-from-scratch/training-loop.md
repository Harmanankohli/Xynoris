---
title: Implement a Training Loop from Scratch
tags:
  - coding
  - implement-from-scratch
  - training-loop
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Implement a Training Loop from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Backpropagation](../../deep-learning/neural-network-basics/backpropagation.md)

The training loop is the connective tissue of every ML system. It handles batching, forward pass, loss computation, backward pass, parameter updates, and evaluation. A well-written training loop is clean, correct, and debuggable. Interviewers use it to assess your overall ML engineering fluency.

???+ eli5 "🧸 Explain Like I'm 5"
    A training loop is like a practice drill for a sports team. You show the team a few plays (a batch of examples), they try to execute (forward pass), you count how many they got wrong (loss), tell each player what to fix (backward pass), and they adjust their positioning slightly (update weights). Then you do it all over again with the next batch — thousands of times until the team stops making mistakes.

## What a Training Loop Must Do

```text
for each epoch:
    shuffle training data
    for each mini-batch:
        forward pass → compute predictions
        compute loss
        backward pass → compute gradients
        update parameters
    compute validation metrics
    log / checkpoint
    (optional) early stopping
```

=== "Full Implementation"

    ```python
    import numpy as np
    
    
    class TrainingLoop:
        """
        A generic training loop that works with any model exposing
        forward/backward/predict methods (like our NeuralNetwork).
    
        Handles: batching, loss tracking, validation, early stopping, logging.
        """
    
        def __init__(self, model, loss_fn, learning_rate=0.01):
            self.model = model
            self.loss_fn = loss_fn
            self.lr = learning_rate
            self.history = {
                'train_loss': [],
                'val_loss': [],
                'train_acc': [],
                'val_acc': []
            }
    
        def _create_batches(self, X, y, batch_size, shuffle=True):
            """
            Split data into mini-batches.
    
            Returns list of (X_batch, y_batch) tuples.
            """
            m = len(X)
            indices = np.arange(m)
            if shuffle:
                np.random.shuffle(indices)
    
            batches = []
            for start in range(0, m, batch_size):
                end = min(start + batch_size, m)
                batch_idx = indices[start:end]
                batches.append((X[batch_idx], y[batch_idx]))
    
            return batches
    
        def _compute_accuracy(self, y_pred, y_true):
            """Classification accuracy."""
            if y_pred.ndim > 1:
                y_pred = np.argmax(y_pred, axis=1)
            return np.mean(y_pred == y_true)
    
        def train(self, X_train, y_train, X_val=None, y_val=None,
                  epochs=100, batch_size=32, early_stopping_patience=None,
                  verbose=True, log_every=10):
            """
            Full training loop.
    
            X_train: (m_train, n_features)
            y_train: (m_train,) -- integer labels
            X_val: optional validation features
            y_val: optional validation labels
            epochs: number of passes over the full dataset
            batch_size: samples per mini-batch
            early_stopping_patience: stop if val_loss doesn't improve
                                     for this many epochs (None = disabled)
            verbose: print progress
            log_every: print every N epochs
            """
            best_val_loss = np.inf
            patience_counter = 0
            best_params = None  # for restoring best model
    
            for epoch in range(epochs):
                # ============ Training phase ============
                epoch_losses = []
                epoch_preds = []
                epoch_targets = []
    
                batches = self._create_batches(
                    X_train, y_train, batch_size, shuffle=True
                )
    
                for X_batch, y_batch in batches:
                    # --- Forward pass ---
                    predictions = self.model.forward(X_batch)
    
                    # --- Compute loss ---
                    loss = self.loss_fn(predictions, y_batch)
                    epoch_losses.append(loss)
    
                    # --- Backward pass (updates weights internally) ---
                    self.model.backward(y_batch)
    
                    # --- Track predictions for accuracy ---
                    epoch_preds.append(predictions)
                    epoch_targets.append(y_batch)
    
                # Aggregate training metrics
                avg_train_loss = np.mean(epoch_losses)
                all_preds = np.vstack(epoch_preds)
                all_targets = np.concatenate(epoch_targets)
                train_acc = self._compute_accuracy(all_preds, all_targets)
    
                self.history['train_loss'].append(avg_train_loss)
                self.history['train_acc'].append(train_acc)
    
                # ============ Validation phase ============
                if X_val is not None and y_val is not None:
                    val_preds = self.model.forward(X_val)
                    val_loss = self.loss_fn(val_preds, y_val)
                    val_acc = self._compute_accuracy(val_preds, y_val)
    
                    self.history['val_loss'].append(val_loss)
                    self.history['val_acc'].append(val_acc)
    
                    # --- Early stopping check ---
                    if early_stopping_patience is not None:
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            patience_counter = 0
                            # Save best model state (snapshot)
                            best_params = self._get_params()
                        else:
                            patience_counter += 1
    
                        if patience_counter >= early_stopping_patience:
                            if verbose:
                                print(f"Early stopping at epoch {epoch + 1}")
                            # Restore best model
                            if best_params is not None:
                                self._set_params(best_params)
                            break
    
                # --- Logging ---
                if verbose and (epoch + 1) % log_every == 0:
                    msg = (f"Epoch {epoch + 1}/{epochs} -- "
                           f"loss: {avg_train_loss:.4f}, "
                           f"acc: {train_acc:.4f}")
                    if X_val is not None:
                        msg += (f", val_loss: {val_loss:.4f}, "
                                f"val_acc: {val_acc:.4f}")
                    print(msg)
    
            return self.history
    
        def _get_params(self):
            """Snapshot current model parameters."""
            return {
                'W1': self.model.W1.copy(),
                'b1': self.model.b1.copy(),
                'W2': self.model.W2.copy(),
                'b2': self.model.b2.copy()
            }
    
        def _set_params(self, params):
            """Restore model parameters from snapshot."""
            self.model.W1 = params['W1'].copy()
            self.model.b1 = params['b1'].copy()
            self.model.W2 = params['W2'].copy()
            self.model.b2 = params['b2'].copy()
    
    
    # --- Loss function (standalone, reusable) ---
    
    def cross_entropy_loss(predictions, targets):
        """
        Cross-entropy loss for multi-class classification.
    
        predictions: (m, K) -- raw probabilities from softmax
        targets: (m,) -- integer class labels
        """
        m = len(targets)
        # Clip to prevent log(0)
        preds_safe = np.clip(predictions, 1e-15, 1 - 1e-15)
        # Negative log-likelihood of correct class
        log_probs = np.log(preds_safe[np.arange(m), targets])
        return -np.mean(log_probs)
    
    
    # --- Usage example ---
    
    def demo():
        """Complete training example on synthetic data."""
        from neural_network import NeuralNetwork  # use our NN implementation
    
        # Generate synthetic multi-class data
        np.random.seed(42)
        n_samples = 500
        n_features = 20
        n_classes = 3
    
        X = np.random.randn(n_samples, n_features)
        # Create separable clusters
        y = np.zeros(n_samples, dtype=int)
        y[X[:, 0] > 0.5] = 1
        y[X[:, 1] > 1.0] = 2
    
        # Split into train/val
        split = int(0.8 * n_samples)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
    
        # Create model and trainer
        model = NeuralNetwork(
            input_size=n_features,
            hidden_size=32,
            output_size=n_classes,
            learning_rate=0.01
        )
        trainer = TrainingLoop(model, cross_entropy_loss)
    
        # Train
        history = trainer.train(
            X_train, y_train,
            X_val, y_val,
            epochs=50,
            batch_size=32,
            early_stopping_patience=10,
            verbose=True,
            log_every=5
        )
    
        print(f"Final train loss: {history['train_loss'][-1]:.4f}")
        print(f"Final val loss:   {history['val_loss'][-1]:.4f}")
    
    ```

=== "Step-by-Step"

    ### 1. Mini-Batch Creation

    `_create_batches` shuffles indices and splits them into chunks of `batch_size`. Shuffling is critical: without it, consecutive batches have correlated data, which biases gradient estimates. The last batch may be smaller if `m` isn't divisible by `batch_size` -- this is fine.

    ```python
    class TrainingLoop:
        """
        A generic training loop that works with any model exposing
        forward/backward/predict methods (like our NeuralNetwork).
        Handles: batching, loss tracking, validation, early stopping, logging.
        """
    ```

    ### 2. Training Phase

    For each batch: forward pass computes predictions, loss function measures error, backward pass computes gradients and updates weights. The loss is accumulated per batch and averaged for the epoch. Predictions are collected for accuracy computation.

    ```python
    class TrainingLoop:
        """
        A generic training loop that works with any model exposing
        forward/backward/predict methods (like our NeuralNetwork).
        Handles: batching, loss tracking, validation, early stopping, logging.
        """
    ```

    ### 3. Validation Phase

    After each epoch, evaluate on the validation set without gradient computation. This detects overfitting: if training loss keeps dropping but validation loss starts rising, the model is memorizing.

    ### 4. Early Stopping

    Tracks the best validation loss and counts how many epochs have passed without improvement. When patience runs out, training stops and the best model is restored. This prevents wasting compute on epochs that only overfit further.

    ```python
                    # --- Early stopping check ---
                    if early_stopping_patience is not None:
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            patience_counter = 0
                            # Save best model state (snapshot)
                            best_params = self._get_params()
                        else:
                            patience_counter += 1
                        if patience_counter >= early_stopping_patience:
                            if verbose:
                                print(f"Early stopping at epoch {epoch + 1}")
                            # Restore best model
                            if best_params is not None:
                                self._set_params(best_params)
                            break
    ```

    ### 5. Parameter Snapshots

    `_get_params` and `_set_params` save and restore model weights. This is essential for early stopping: we want the best model, not the last model. In production, this would use disk serialization.

    ### 6. Logging

    Periodic logging shows training progress. The `log_every` parameter controls frequency. In production, you'd log to TensorBoard, Weights & Biases, or a file.

    ```python
                # --- Logging ---
                if verbose and (epoch + 1) % log_every == 0:
                    msg = (f"Epoch {epoch + 1}/{epochs} -- "
                           f"loss: {avg_train_loss:.4f}, "
                           f"acc: {train_acc:.4f}")
                    if X_val is not None:
                        msg += (f", val_loss: {val_loss:.4f}, "
                                f"val_acc: {val_acc:.4f}")
                    print(msg)
            return self.history
    ```
## Complexity Analysis

The training loop itself adds O(m) overhead per epoch for batching and metric computation. The dominant cost is the model's forward/backward passes.

| Component | Per-epoch cost |
|-----------|---------------|
| Batch creation | O(m) for shuffling |
| Forward pass (all batches) | O(m · model_forward) |
| Backward pass (all batches) | O(m · model_backward) |
| Validation | O(m_val · model_forward) |
| Logging | O(1) per log event |

Total: O(m · (forward + backward)) per epoch, same order as the model itself.

## What the Interviewer Is Testing

1. **Correct batch/epoch structure**: The outer loop is epochs, inner loop is batches. Mixing these up is surprisingly common.
2. **Shuffling**: Must happen every epoch. Forgetting it causes the model to learn batch-order artifacts.
3. **Train vs. eval mode**: In the validation phase, you should not update weights. Our simple model doesn't have dropout/batch norm, but the concept matters.
4. **Early stopping implementation**: Can you implement the patience counter correctly? Off-by-one is common.
5. **Metric computation**: Accuracy must be computed on predictions (argmax) vs. targets, not on raw probabilities.
6. **Reproducibility**: Setting random seeds for numpy. Candidates who can't reproduce their results can't debug.

## Common Bugs Candidates Introduce

- **Not shuffling every epoch**: Shuffling once before training is not enough. The same batch order repeats, creating periodic biases.
- **Updating weights during validation**: The forward pass in validation should not trigger gradient computation or weight updates.
- **Computing loss on probabilities vs. log-probabilities**: If the model outputs log-probabilities, applying `log` again produces nonsense. Match the loss to the model's output format.
- **Early stopping off-by-one**: Starting the counter at 1 vs. 0, or using `>=` vs. `>` for the patience check, can cause one extra or one fewer epoch.
- **Not restoring best model**: Early stopping without restoring the best parameters means you get the last (worst) model.
- **Memory leak in history**: Appending full prediction arrays to history each epoch consumes O(epochs · m · K) memory. Only store scalars (loss, accuracy).
- **Batch size larger than dataset**: If `batch_size > m`, you get one batch per epoch. This is valid but suboptimal. Handle gracefully.
- **Forgetting to average batch losses**: Accumulating losses without dividing by the number of batches inflates the reported epoch loss.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must data be shuffled at the start of every epoch, not just once before training?", "options": ["Shuffling once is sufficient and this is redundant", "Without re-shuffling, the same batch order repeats each epoch, creating periodic biases in gradient estimates", "Shuffling improves the loss function", "The model requires different data each epoch"], "correct": 1, "explanation": "If data is shuffled only once, every epoch sees the same batch sequence. The model can learn artifacts of this ordering rather than the true data distribution. Re-shuffling each epoch ensures independent mini-batch composition across epochs."}, {"question": "During early stopping, why is it important to restore the best model parameters rather than keeping the last epoch&#39;s parameters?", "options": ["The last epoch is always underfit", "The last epoch&#39;s parameters have overfit further — the best parameters correspond to the lowest validation loss", "Restoring is faster than continuing training", "The best parameters use less memory"], "correct": 1, "explanation": "Early stopping triggers when validation loss has not improved for `patience` epochs. The last epoch&#39;s model has continued to overfit during those unproductive epochs. Restoring the snapshot from the epoch with the lowest validation loss gives the best generalizing model."}, {"question": "What is the difference between the training phase and validation phase in each epoch?", "options": ["They use different batch sizes", "Training updates weights via forward+backward pass; validation only does a forward pass without gradient computation", "Validation uses a different loss function", "Training uses the full dataset while validation uses mini-batches"], "correct": 1, "explanation": "The training phase performs forward pass, loss computation, backward pass (gradient computation), and weight updates for each batch. The validation phase only performs a forward pass to compute loss and accuracy — no gradients, no weight updates. This prevents information from the validation set from influencing the model."}, {"question": "Why does the cross-entropy loss implementation use np.arange(m) indexing to select the log-probabilities of the correct classes?", "options": ["To one-hot encode the targets", "To select the predicted probability assigned to the true class for each sample, computing the negative log-likelihood", "To normalize the probabilities", "To compute accuracy simultaneously"], "correct": 1, "explanation": "preds_safe[np.arange(m), targets] selects the probability the model assigned to the correct class for each of the m samples. The negative log-likelihood of these probabilities is the cross-entropy loss. This is more efficient than multiplying the full one-hot matrix."}, {"question": "What can happen if batch_size is larger than the number of training samples?", "options": ["The algorithm crashes with an error", "You get one batch per epoch, which is valid but suboptimal — it becomes full-batch gradient descent", "The model cannot learn", "The gradients become zero"], "correct": 1, "explanation": "When batch_size > m, the loop `for start in range(0, m, batch_size)` produces a single iteration covering all samples. This is mathematically valid (equivalent to batch gradient descent) but loses the regularization benefit of mini-batch noise and is slower per epoch than multiple smaller batches."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

# Simple neural network
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    return a * (1 - a)

# Generate data
np.random.seed(42)
X = np.random.randn(200, 2)
y = ((X[:, 0] ** 2 + X[:, 1] ** 2) > 1).astype(int).reshape(-1, 1)

# Initialize weights
W1 = np.random.randn(2, 4) * 0.5
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1) * 0.5
b2 = np.zeros((1, 1))

# Training loop
learning_rate = 0.1
batch_size = 32
n_epochs = 100
history = {'train_loss': [], 'train_acc': []}

for epoch in range(n_epochs):
    # Shuffle data
    indices = np.random.permutation(len(X))
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    
    epoch_loss = 0
    epoch_correct = 0
    
    for i in range(0, len(X), batch_size):
        # Mini-batch
        X_batch = X_shuffled[i:i+batch_size]
        y_batch = y_shuffled[i:i+batch_size]
        
        # Forward pass
        z1 = X_batch.dot(W1) + b1
        a1 = sigmoid(z1)
        z2 = a1.dot(W2) + b2
        a2 = sigmoid(z2)
        
        # Compute loss (binary cross-entropy)
        m = len(X_batch)
        loss = -np.mean(y_batch * np.log(a2 + 1e-15) + (1 - y_batch) * np.log(1 - a2 + 1e-15))
        epoch_loss += loss
        
        # Compute accuracy
        predictions = (a2 >= 0.5).astype(int)
        epoch_correct += np.sum(predictions == y_batch)
        
        # Backward pass
        dz2 = a2 - y_batch
        dW2 = a1.T.dot(dz2) / m
        db2 = np.mean(dz2, axis=0, keepdims=True)
        
        da1 = dz2.dot(W2.T)
        dz1 = da1 * sigmoid_derivative(a1)
        dW1 = X_batch.T.dot(dz1) / m
        db1 = np.mean(dz1, axis=0, keepdims=True)
        
        # Update weights
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
    
    # Record metrics
    avg_loss = epoch_loss / (len(X) // batch_size)
    accuracy = epoch_correct / len(X)
    history['train_loss'].append(avg_loss)
    history['train_acc'].append(accuracy)

print(f'Training complete!')
print(f'Final loss: {history[\"train_loss\"][-1]:.4f}')
print(f'Final accuracy: {history[\"train_acc\"][-1]:.2%}')
print(f'Loss decreased from {history[\"train_loss\"][0]:.4f} to {history[\"train_loss\"][-1]:.4f}')
print(f'Accuracy increased from {history[\"train_acc\"][0]:.2%} to {history[\"train_acc\"][-1]:.2%}')
"></div>

<div class="flashcard-deck" data-deck-id="training-loop" data-cards='[{"front": "Why must data be shuffled at the start of every epoch?", "back": "Without re-shuffling, the same batch order repeats each epoch, creating periodic biases in gradient estimates from correlated batches."}, {"front": "Why is it important to restore the best model parameters in early stopping?", "back": "The last epoch model overfit further during unproductive epochs. Restoring the epoch with lowest validation loss gives the best generalization."}, {"front": "What is the difference between the training phase and validation phase?", "back": "Training: forward pass, loss, backward pass, and weight updates. Validation: forward pass only with no gradients or weight updates."}, {"front": "Why use np.arange(m) indexing in cross-entropy loss computation?", "back": "It selects the predicted probability assigned to the true class for each sample, efficiently computing the negative log-likelihood."}, {"front": "What happens if batch_size exceeds the number of training samples?", "back": "You get one batch per epoch, effectively performing full-batch gradient descent. Valid but loses mini-batch noise regularization benefits."}, {"front": "What is the purpose of the patience counter in early stopping?", "back": "It allows validation loss to plateau for a specified number of epochs before stopping, preventing premature termination on noise."}]'></div>
