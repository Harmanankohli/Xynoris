---
title: PyTorch Essentials
tags:
  - coding
  - python
  - pytorch
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# PyTorch Essentials

Cheat-sheet for ML interviews: tensors, autograd, building models, training loops, and common gotchas.

???+ eli5 "🧸 Explain Like I'm 5"
    PyTorch is like a very smart calculator that also keeps a receipt of every math step it took. You build a model by stacking layers like LEGO bricks. When the model makes a mistake, PyTorch reads the receipt backwards and tells every brick exactly how much to adjust — that's the backpropagation step. The GPU runs thousands of those calculations at the same time, so training finishes in hours instead of years.

## Data Transformation Pipeline

```mermaid
graph LR
    Data["Data"] --> Tensor["Tensor Creation"]
    Tensor --> Device["Device Setup"]
    Device --> Model["Build Model"]
    Model --> Train["Training Loop"]
    Train --> Eval["Evaluation"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Tensor Creation

```python
import torch

# From data
t = torch.tensor([1, 2, 3])                   # int64
t = torch.tensor([1.0, 2.0, 3.0])             # float32
t = torch.tensor([[1, 2], [3, 4]])             # 2-D

# Common initializers
torch.zeros(3, 4)
torch.ones(2, 3)
torch.empty(2, 2)                              # uninitialized
torch.full((2, 2), 3.14)
torch.arange(0, 10, 2)
torch.linspace(0, 1, 5)
torch.eye(3)

# Random
torch.manual_seed(42)
torch.randn(3, 4)                              # N(0,1) float32
torch.rand(3, 4)                               # uniform [0, 1)
torch.randint(0, 10, (3,))                     # ints [0, 10)

# From NumPy (shared memory!)
import numpy as np
a = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(a)                        # shares memory with a
t = torch.tensor(a)                            # copies data

# Back to NumPy
t.numpy()
```

**Interview gotcha:** `torch.from_numpy` shares memory — modifying one modifies the other. `torch.tensor` copies. Default dtype is `float32` (not `float64` like NumPy).

## Tensor Properties and Reshaping

```python
t = torch.randn(2, 3, 4)

t.shape              # torch.Size([2, 3, 4])
t.size()             # same
t.dim()              # 3
t.numel()            # 24 (total elements)
t.dtype              # torch.float32
t.device             # device(type='cpu')

# Reshape
t.reshape(6, 4)
t.view(6, 4)         # same as reshape but requires contiguous memory
t.view(-1, 4)        # infer dim
t.flatten()          # 1-D

# Permute / Transpose
t.permute(2, 0, 1)   # reorder all dims
t.transpose(0, 1)    # swap two dims
t.T                  # 2-D transpose only

# Unsqueeze / Squeeze
t.unsqueeze(0)       # add dim at position 0 → (1, 2, 3, 4)
t.unsqueeze(-1)      # add dim at last position → (2, 3, 4, 1)
t.squeeze()          # remove all size-1 dims
t.squeeze(0)         # remove dim 0 if size 1
```

**Interview gotcha:** `view` requires contiguous memory. If you transposed the tensor, use `reshape` or call `.contiguous()` first. `reshape` handles non-contiguous tensors automatically.

## Device Management (CPU / GPU)

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

t = torch.randn(3, 4, device=device)          # create on device
t = t.to(device)                               # move existing tensor
t = t.to('cuda:0')                             # specific GPU
t = t.cpu()                                    # move to CPU

# Check device
t.device

# Move model to device
model = model.to(device)
```

**Interview pattern:** Always batch-move data and model to the same device. Mismatched devices cause runtime errors.

## Indexing and Slicing

Same as NumPy — this is by design.

```python
t = torch.arange(12).reshape(3, 4)

t[1, 2]            # scalar tensor(6)
t[1]               # row 1
t[:, 2]            # column 2
t[0:2, 1:3]        # 2x2 subarray
t[t > 5]           # boolean mask → 1-D tensor
t[[0, 2]]          # fancy indexing → rows 0, 2
```

## Autograd: Automatic Differentiation

```python
# Track gradients
x = torch.tensor([2.0, 3.0], requires_grad=True)
y = x ** 2 + 3 * x
y.sum().backward()       # compute gradients
x.grad                   # dy/dx = 2x + 3 → [7., 9.]

# Detach from computation graph
z = x.detach()           # no gradient tracking
z = x.detach().numpy()   # safe conversion to NumPy

# Stop gradient in-place
with torch.no_grad():
    # operations here won't track gradients
    w -= lr * w.grad

# Zero gradients (MUST do before each backward pass)
optimizer.zero_grad()
```

**Interview gotcha:** Call `.sum()` or a scalar loss before `.backward()`. PyTorch requires a scalar to backpropagate from. `x.grad` accumulates — you must call `optimizer.zero_grad()` or `x.grad.zero_()` each step.

## Building Models (nn.Module)

```python
import torch.nn as nn

# Sequential API — simple feedforward
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 10)
)

# Subclassing — flexible architectures
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

model = MLP(784, 256, 10)
```

**Interview gotcha:** Always call `super().__init__()`. Define layers in `__init__`, logic in `forward`. PyTorch auto-calls `forward` when you do `model(x)`.

## Common Layers

```python
# Linear (fully connected)
nn.Linear(in_features, out_features, bias=True)

# Convolution
nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0)
nn.Conv2d(3, 16, 3, padding=1)   # 3→16 channels, 3x3 kernel, same padding

# Pooling
nn.MaxPool2d(kernel_size=2, stride=2)
nn.AdaptiveAvgPool2d((1, 1))     # output always 1x1 regardless of input size

# Normalization
nn.BatchNorm1d(num_features)
nn.LayerNorm(normalized_shape)
nn.GroupNorm(num_groups, num_channels)

# Recurrent
nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
nn.GRU(input_size, hidden_size, num_layers, batch_first=True)

# Dropout
nn.Dropout(p=0.5)                # zeros elements with prob p during training
```

**Interview gotcha:** `Dropout` and `BatchNorm` behave differently in `model.train()` vs `model.eval()`. Always call `model.eval()` during inference.

## Loss Functions

```python
# Classification
loss_fn = nn.CrossEntropyLoss()           # includes softmax internally
loss = loss_fn(logits, targets)            # logits: (N, C), targets: (N,) int64

# Binary classification
loss_fn = nn.BCEWithLogitsLoss()          # includes sigmoid internally
loss = loss_fn(logits, targets)            # logits: (N,), targets: (N,) float

# Regression
loss_fn = nn.MSELoss()
loss = loss_fn(predictions, targets)
```

**Interview gotcha:** `CrossEntropyLoss` takes raw logits, NOT softmax outputs. Applying softmax before `CrossEntropyLoss` double-applies it and hurts training. Use `BCEWithLogitsLoss` instead of `Sigmoid` + `BCELoss` for the same reason.

## Training Loop

```python
model = MLP(784, 256, 10).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

model.train()
for epoch in range(num_epochs):
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        # Forward
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)

        # Backward
        optimizer.zero_grad()   # clear old gradients
        loss.backward()         # compute gradients
        optimizer.step()        # update weights

# Evaluation
model.eval()
with torch.no_grad():
    for batch_x, batch_y in val_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        logits = model(batch_x)
        # compute metrics
```

## Saving and Loading

```python
# Save model weights (recommended)
torch.save(model.state_dict(), 'model.pt')

# Load
model = MLP(784, 256, 10)
model.load_state_dict(torch.load('model.pt'))
model.eval()

# Save entire model (fragile — breaks if class changes)
torch.save(model, 'model_full.pt')
model = torch.load('model_full.pt')
```

**Interview gotcha:** Always save `state_dict()`, not the whole model. It's more portable and less fragile. When loading, you must instantiate the model class first.

## DataLoaders and Datasets

```python
from torch.utils.data import Dataset, DataLoader

class CustomDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

train_ds = CustomDataset(X_train, y_train)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
```

**Interview gotcha:** `shuffle=True` for training, `shuffle=False` for validation/test. `num_workers=0` means main process loads data (useful for debugging). Set `pin_memory=True` when using GPU for faster transfers.

## Shape Debugging Tips

```python
# PyTorch error messages often mention shapes — common issues:
# - matmul: (N, A) @ (B, M) fails if A != B
# - conv2d expects (N, C, H, W), not (N, H, W, C)
# - CrossEntropyLoss targets must be int64 (long), not float

# Quick shape check pattern
def forward(self, x):
    print(x.shape)          # temporary debug
    x = self.conv1(x)
    print(x.shape)
    return x
```

## Common Interview Patterns

| Task | Code |
|---|---|
| Freeze layers | `for p in model.layer1.parameters(): p.requires_grad = False` |
| Count parameters | `sum(p.numel() for p in model.parameters() if p.requires_grad)` |
| Gradient clipping | `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` |
| Learning rate scheduler | `scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)` |
| Mixed precision | `with torch.amp.autocast('cuda'): loss = model(x)` |
| Top-k predictions | `torch.topk(logits, k=5, dim=1)` |
| Softmax to probs | `torch.softmax(logits, dim=1)` |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between torch.from_numpy() and torch.tensor()?", "options": ["They are identical", "from_numpy shares memory with the NumPy array, tensor copies the data", "from_numpy always creates float64, tensor creates float32", "tensor shares memory, from_numpy copies"], "correct": 1, "explanation": "torch.from_numpy() creates a tensor that shares memory with the NumPy array — modifying one affects the other. torch.tensor() always copies the data, making it safe from side effects."}, {"question": "Why must you call optimizer.zero_grad() before each backward pass?", "options": ["To free GPU memory", "To reset the learning rate", "Because gradients accumulate by default — without zeroing, gradients from previous steps add to current ones", "To switch the model to training mode"], "correct": 2, "explanation": "PyTorch accumulates gradients by default (useful for gradient accumulation strategies). Without calling zero_grad(), gradients from all previous backward passes accumulate, leading to incorrect weight updates."}, {"question": "What mistake does CrossEntropyLoss silently tolerate but hurts training?", "options": ["Passing integer targets instead of long tensors", "Applying softmax to logits before passing them in", "Using a learning rate that is too high", "Forgetting to call model.train()"], "correct": 1, "explanation": "CrossEntropyLoss applies softmax internally. If you apply softmax before passing logits, softmax is applied twice, which compresses the probability distribution and hurts gradient flow during training."}, {"question": "What is the difference between view() and reshape()?", "options": ["view is faster but requires contiguous memory; reshape handles non-contiguous tensors automatically", "reshape is faster but requires contiguous memory", "They are identical in all cases", "view creates a copy, reshape creates a view"], "correct": 0, "explanation": "view() requires the tensor to have contiguous memory layout and will fail on transposed tensors. reshape() handles non-contiguous tensors by automatically calling contiguous() when needed, making it more flexible."}, {"question": "Why should you call model.eval() during inference?", "options": ["It disables gradient computation", "It changes Dropout and BatchNorm behavior — Dropout stops zeroing elements and BatchNorm uses running statistics", "It moves the model to CPU", "It freezes all model parameters"], "correct": 1, "explanation": "model.eval() switches Dropout to pass-through mode (no elements zeroed) and BatchNorm to use running mean/variance instead of batch statistics. Without this, inference results are non-deterministic and incorrect."}]'></div>

<div class="flashcard-deck" data-deck-id="pytorch-essentials" data-cards='[{"front": "What is the difference between torch.from_numpy() and torch.tensor()?", "back": "from_numpy shares memory with the NumPy array. tensor always copies the data."}, {"front": "Why must you call optimizer.zero_grad() before each backward pass?", "back": "PyTorch accumulates gradients by default. Without zeroing, gradients from all previous steps accumulate into the current step."}, {"front": "What mistake does CrossEntropyLoss silently tolerate but hurts training?", "back": "Applying softmax before passing logits to CrossEntropyLoss, which applies softmax internally, double-applying it and distorting gradients."}, {"front": "What is the difference between view() and reshape() in PyTorch?", "back": "view requires contiguous memory and fails on transposed tensors. reshape handles non-contiguous tensors automatically."}, {"front": "Why should you call model.eval() during inference?", "back": "It switches Dropout to pass-through mode and BatchNorm to use running statistics. Without it, inference results are non-deterministic."}, {"front": "What is the default dtype difference between PyTorch and NumPy?", "back": "PyTorch defaults to float32. NumPy defaults to float64. This is a common source of precision-related bugs."}, {"front": "When should you use torch.no_grad()?", "back": "During validation or inference to disable gradient tracking, saving memory and computation since gradients are not needed."}]'></div>
