---
title: Build an Autograd Engine from Scratch
tags:
  - coding
  - implement-from-scratch
  - autograd
  - backpropagation
  - "difficulty: intermediate"
last_reviewed: 2026-08
---

# Build an Autograd Engine from Scratch

!!! prerequisite "Before you build"
    Be comfortable with [derivatives and the chain rule](../../math-foundations/calculus/derivatives-gradients.md), [computational graphs](../../math-foundations/calculus/computational-graphs.md), and basic Python classes.

## TL;DR

An automatic differentiation engine records primitive operations during a forward pass, then applies the chain rule in reverse topological order. Building a scalar engine makes backpropagation concrete: each node stores a value, a gradient, its parents, and a local backward rule. Validate it against finite differences and PyTorch before using it to train a tiny multilayer perceptron (MLP).

## What You Are Building

```mermaid
flowchart LR
    X["x = -2"] --> M["multiply"]
    W["w = 3"] --> M
    M --> A["add bias"]
    B["b = 1"] --> A
    A --> R["ReLU"]
    R --> L["loss"]
    L -. "grad = 1" .-> R
    R -. "local derivative" .-> A
    A -. "accumulate" .-> M
    M -. "chain rule" .-> X
    M -. "chain rule" .-> W

linkStyle default stroke:#888,stroke-width:1.5px;
```

The solid edges compute values from inputs to output. The dotted edges carry derivatives from output to inputs. A production framework vectorizes this work over tensors and dispatches optimized kernels; the graph and chain-rule idea remain the same.

### The four contracts

Every `Value` node needs:

1. `data`: the scalar produced in the forward pass.
2. `grad`: the accumulated derivative of the final output with respect to this node.
3. `_prev`: parent nodes that produced it.
4. `_backward`: a function that sends the current gradient to those parents.

The word **accumulated** matters. If a value feeds two later operations, both paths contribute to its gradient. Assigning instead of adding is one of the most common autograd bugs.

## A Minimal Scalar Engine

Type this implementation yourself once. Reading it is not the exercise.

```python
from __future__ import annotations

import math
from collections.abc import Callable


class Value:
    def __init__(
        self,
        data: float,
        children: tuple[Value, ...] = (),
        op: str = "",
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(children)
        self._op = op
        self._backward: Callable[[], None] = lambda: None

    @staticmethod
    def _coerce(other: Value | float) -> Value:
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other: Value | float) -> Value:
        other = self._coerce(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        other = self._coerce(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> Value:
        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> Value:
        return self * -1

    def __sub__(self, other: Value | float) -> Value:
        return self + -self._coerce(other)

    def __radd__(self, other: Value | float) -> Value:
        return self + other

    def __rsub__(self, other: Value | float) -> Value:
        return self._coerce(other) - self

    def __rmul__(self, other: Value | float) -> Value:
        return self * other

    def __truediv__(self, other: Value | float) -> Value:
        return self * self._coerce(other) ** -1

    def exp(self) -> Value:
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward() -> None:
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        value = math.tanh(self.data)
        out = Value(value, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1 - value**2) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward() -> None:
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        order: list[Value] = []
        visited: set[Value] = set()

        def visit(node: Value) -> None:
            if node in visited:
                return
            visited.add(node)
            for parent in node._prev:
                visit(parent)
            order.append(node)

        visit(self)
        self.grad = 1.0
        for node in reversed(order):
            node._backward()

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
```

## Why Reverse Topological Order?

A node can send a correct gradient to its parents only after it has received every contribution from its children. Topological sorting places parents before children; reversing that order therefore visits the output first and each dependency only after downstream paths have contributed.

Consider `y = x * x + x`. The same node `x` reaches `y` through two paths. The multiplication contributes `2 * x`; the addition contributes `1`. At `x = 3`, the total gradient must be `7`, not `6` or `1`.

```python
x = Value(3.0)
y = x * x + x
y.backward()

assert y.data == 12.0
assert x.grad == 7.0
```

The visited set prevents the graph traversal from treating a shared node as two separate nodes. The `+=` operations preserve both gradient paths.

## Validate Before You Trust It

### 1. Compare with a finite difference

A centered finite difference estimates a derivative by nudging an input slightly in both directions. It is slow and approximate, which makes it a useful independent oracle for small tests.

```python
def finite_difference(function, x: float, epsilon: float = 1e-6) -> float:
    return (function(x + epsilon) - function(x - epsilon)) / (2 * epsilon)


x = Value(-1.25)
y = (x * x + 2 * x + 1).tanh()
y.backward()

expected = finite_difference(
    lambda value: math.tanh(value * value + 2 * value + 1),
    -1.25,
)
assert math.isclose(x.grad, expected, rel_tol=1e-5, abs_tol=1e-6)
```

Test negative and positive values, shared nodes, repeated operands, and deep expressions. Avoid testing ReLU exactly at zero because its mathematical derivative is not unique there; frameworks choose a convention.

### 2. Compare with PyTorch

```python
import torch

x_ours = Value(1.7)
w_ours = Value(-0.4)
loss_ours = (x_ours * w_ours + 0.2).tanh() ** 2
loss_ours.backward()

x_torch = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
w_torch = torch.tensor(-0.4, dtype=torch.float64, requires_grad=True)
loss_torch = torch.tanh(x_torch * w_torch + 0.2) ** 2
loss_torch.backward()

assert math.isclose(loss_ours.data, loss_torch.item(), rel_tol=1e-9)
assert math.isclose(x_ours.grad, x_torch.grad.item(), rel_tol=1e-9)
assert math.isclose(w_ours.grad, w_torch.grad.item(), rel_tol=1e-9)
```

Passing one expression is not enough. Generate dozens of small random expressions and compare both values and gradients.

## Build a Neural Network on Top

The engine becomes useful when a model is only ordinary Python composed from `Value` operations.

```python
import random


class Neuron:
    def __init__(self, inputs: int) -> None:
        self.weights = [Value(random.uniform(-1, 1)) for _ in range(inputs)]
        self.bias = Value(0.0)

    def __call__(self, features: list[Value | float]) -> Value:
        if len(features) != len(self.weights):
            raise ValueError(f"expected {len(self.weights)} features, got {len(features)}")
        activation = sum(
            (weight * feature for weight, feature in zip(self.weights, features)),
            self.bias,
        )
        return activation.tanh()

    def parameters(self) -> list[Value]:
        return self.weights + [self.bias]


class Layer:
    def __init__(self, inputs: int, outputs: int) -> None:
        self.neurons = [Neuron(inputs) for _ in range(outputs)]

    def __call__(self, features: list[Value | float]) -> list[Value]:
        return [neuron(features) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        return [parameter for neuron in self.neurons for parameter in neuron.parameters()]


class MLP:
    def __init__(self, inputs: int, widths: list[int]) -> None:
        sizes = [inputs] + widths
        self.layers = [
            Layer(sizes[index], sizes[index + 1])
            for index in range(len(widths))
        ]

    def __call__(self, features: list[float]) -> Value:
        values: list[Value | float] = features
        for layer in self.layers:
            values = layer(values)
        if len(values) != 1:
            raise ValueError("final layer must have one output")
        return values[0]

    def parameters(self) -> list[Value]:
        return [parameter for layer in self.layers for parameter in layer.parameters()]
```

A training step must clear old gradients, compute a fresh graph and loss, backpropagate, and update parameters.

```python
model = MLP(inputs=2, widths=[4, 4, 1])
features = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
targets = [-1.0, 1.0, 1.0, -1.0]  # XOR in {-1, +1}

for step in range(200):
    predictions = [model(row) for row in features]
    loss = sum((prediction - target) ** 2 for prediction, target in zip(predictions, targets))

    for parameter in model.parameters():
        parameter.grad = 0.0
    loss.backward()

    learning_rate = 0.05 * (1 - 0.9 * step / 200)
    for parameter in model.parameters():
        parameter.data -= learning_rate * parameter.grad
```

Do not use the final loss alone as proof. Print predictions, rerun with multiple seeds, and add a test that classifies all four points after training. Tiny neural networks can be sensitive to initialization and optimization choices.

## Common Bugs

| Symptom | Likely cause | Test |
|---|---|---|
| Shared expressions have small gradients | Used `=` instead of `+=` | Check `x * x + x` at `x = 3` |
| A parent runs before all child paths | Wrong traversal order | Test a diamond-shaped graph |
| A second training step explodes | Forgot to clear parameter gradients | Assert every gradient is zero before backward |
| Division has wrong signs or magnitudes | Incorrect reciprocal derivative | Compare random divisions with PyTorch |
| Finite differences fail near ReLU zero | Tested a nondifferentiable point | Move away from zero or document the convention |
| Memory grows across steps | Retained old graphs | Create a fresh forward graph on each iteration |

## Mastery Ladder

### Bronze: correct scalar reverse mode

- Implement `add`, `multiply`, `power`, `tanh`, `exp`, and `relu` without copying.
- Pass finite-difference checks for at least 50 generated expressions.
- Explain why gradients accumulate and why traversal order matters.

### Silver: usable neural network

- Build neurons, layers, and an MLP entirely from `Value` operations.
- Overfit XOR and a ten-example regression dataset.
- Plot or print the computation graph and gradients.

### Gold: tensor engine

- Replace scalars with multidimensional arrays.
- Implement broadcasting-aware gradient reduction.
- Add matrix multiplication, stable softmax, and cross-entropy.
- Compare forward values and gradients with PyTorch across random shapes.

### Frontier extension

- Add a context that disables gradient recording during evaluation.
- Free graph state after backward unless the caller asks to retain it.
- Profile Python overhead and explain why fused tensor kernels dominate production frameworks.
- Write a technical report deriving one operator, documenting one failed design, and reporting parity tests.

## Mastery Gate

You pass when you can rebuild the scalar engine from a blank file in one sitting, explain every local derivative, train the MLP, and make the parity suite pass. You have not passed if the demo trains but shared-node or finite-difference tests fail.

## Connections

- **Prerequisite:** [Engineering Foundations for ML](../python-for-ml/engineering-foundations.md)
- **Theory:** [Backpropagation](../../deep-learning/neural-network-basics/backpropagation.md)
- **Next:** [Neural Network from Scratch](neural-network.md)
- **Next:** [Training Loop from Scratch](training-loop.md)
- **Then:** [Mini-GPT](../genai-from-scratch/mini-gpt.md)
- **Track:** [Zero-to-Frontier Builder Track](../../study-plans/zero-to-frontier.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question":"Why must local backward rules add to a parent gradient instead of assigning it?","options":["Addition is faster","A node can influence the output through multiple paths, and every path contributes to the total derivative","Python forbids gradient assignment","Only recurrent networks reuse values"],"correct":1,"explanation":"The multivariable chain rule sums contributions from every downstream path. Assignment silently discards all but one path."},{"question":"Why does backward traverse the graph in reverse topological order?","options":["To reduce floating-point precision","So a node receives all downstream gradient contributions before it sends gradients to its parents","Because sets are unordered","To avoid computing the forward pass"],"correct":1,"explanation":"A node can propagate a complete gradient only after all of its children have contributed. Reverse topological order preserves that dependency."},{"question":"What is the strongest small-scale validation strategy?","options":["The loss decreased once","The code looks like a framework implementation","Values and gradients agree with finite differences and an independent framework across many expressions","The graph has few nodes"],"correct":2,"explanation":"Finite differences and framework parity provide independent checks. Random expressions and edge cases make the evidence much stronger than one training demo."}]'></div>
