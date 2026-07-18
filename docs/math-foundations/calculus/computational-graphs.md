---
title: "Computational Graphs"
tags:
  - math-foundations
  - calculus
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Computational Graphs

## TL;DR

A computational graph is a flowchart of operations: each box is a calculation (add, multiply, etc.) and each arrow shows which result feeds into the next calculation. Deep learning frameworks like PyTorch draw this flowchart automatically as you write code. When the network makes a wrong prediction, the framework walks backwards through the flowchart — tracing each step in reverse — to figure out how much each weight contributed to the mistake. This "walk backwards once" trick is why training neural networks is practical: it figures out the blame for every single weight in one pass, rather than testing each weight one by one.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "The Assembly Line Analogy"
        Think of a computational graph as a factory assembly line. Raw materials (inputs) enter at the top, pass through stations (operations), and a finished product (loss) comes out the bottom. The **forward pass** runs the assembly line. The **backward pass** is like running the line in reverse: each station tells the previous one "here is how much the final product would change if your output were slightly different." Each station multiplies the incoming sensitivity by its own local derivative and passes the result upstream. By the time the signal reaches the raw materials, every station knows its contribution to the final output.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **Forward mode** carries a **tangent** **ẋᵢ = ∂vᵢ/∂x** alongside each node's value **vᵢ**,
        tracking how much every intermediate result moves when a single chosen input **x** is nudged.
        At each node the tangent updates by the same chain rule as the value:
        **ẋᵢ = (∂f/∂vⱼ)·ẋⱼ + (∂f/∂vₖ)·ẋₖ** — sum up how much each parent's change feeds into this
        node. After one forward pass you get **ẋ_L = ∂L/∂x** for that single **x**, but nothing else.
        To get gradients for every parameter you must reset the chosen **x** and re-run the whole pass
        for each one — with a million parameters that means a million forward passes, which is why
        forward mode is impractical for training neural networks.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **Reverse mode** gives every node an **adjoint** **v̄ᵢ = ∂L/∂vᵢ** — how much the final loss
        **L** moves when node **vᵢ** moves. The backward pass starts by seeding **v̄_L = 1** (the
        loss is perfectly sensitive to itself) and then walks backward through the graph. At each step,
        a parent node **vⱼ** collects credit from every child **vᵢ** that used it:
        **v̄ⱼ += (∂vᵢ/∂vⱼ) · v̄ᵢ** — multiply the local derivative by the child's adjoint and
        accumulate. After one backward pass every leaf has its adjoint, giving **∂L/∂x** for *all*
        parameters at once. The cost is one backward pass ≈ one forward pass, regardless of how many
        parameters there are — which is exactly why training networks with millions of weights is
        feasible.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Read the backward-pass table as adjoint **v̄ᵢ = ∂L/∂vᵢ** flowing from the loss downward.
        **v̄₆ = 1** seeds the pass (loss is perfectly sensitive to itself). **v̄₅ = 14** because
        squaring a value of 7 has local slope **2·7 = 14**, and **14 × 1 = 14**. Both **b** and **v₃**
        feed into the add node with slope 1, so they inherit the same adjoint: **v̄₄ = v̄₃ = 14**.
        At the multiply node, **w** contributed **x = 2** to **v₃**, so **v̄_w = 14 × 2 = 28**; **x**
        contributed **w = 3**, so **v̄_x = 14 × 3 = 42**. These adjoints *are* the gradients —
        **∂L/∂x = 42**, **∂L/∂w = 28**, **∂L/∂b = 14** — and the same single backward sweep
        delivers all of them simultaneously no matter how many parameters the network has.

=== "Formal"

    ### What Is a Computational Graph?

    A computational graph is a directed flowchart of operations. Formally, it is a graph $G$ with nodes $V$ and directed edges $E$:

    - **Nodes**: each node computes one operation and stores the result — e.g., "add these two numbers" or "apply ReLU." Every node's output is a function of its parents' outputs.
    - **Edges**: an edge from $u$ to $v$ means "$v$ uses the output of $u$ as one of its inputs."
    - **Leaf nodes**: variables with no incoming edges — these are the inputs ($x$, $w$, $b$) and model parameters. No computation; just store a value.
    - **Root node**: the final output (the loss $L$) with no outgoing edges. The backward pass starts here.

    **Example**: $L = (x \cdot w + b)^2$

    ```text
            L
            |
         [square]
            |
            +
           / \
          *    b
         / \
        x    w
    ```

    This graph has 5 nodes and 4 edges. Every differentiable function can be decomposed this way.

    ### Forward Mode Autodiff

    Forward mode computes derivatives alongside values, flowing left-to-right through the graph. For each node $v_i$, you carry a **tangent** $\dot{v}_i$ — the derivative of that node's value with respect to one chosen input $x$:

    $$
    \dot{v}_i = \frac{\partial v_i}{\partial x} \quad \text{(tangent = "how does $v_i$ respond when I nudge $x$?")}
    $$

    At each node $v_i = f(v_j, v_k)$, the chain rule combines the tangents of its parents:

    $$
    \dot{v}_i = \frac{\partial f}{\partial v_j} \dot{v}_j + \frac{\partial f}{\partial v_k} \dot{v}_k
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture heat slowly conducting through a metal rod made of linked segments. You warm
        one end (nudge the input) and ask: how hot does each segment get? The first formula
        says each segment's "warmth" is just how fast it heats up when the input changes —
        that's the tangent, a little thermometer reading carried alongside the temperature
        itself. The second formula says: when two hot segments flow into a junction, you add
        up both contributions, scaled by how efficiently the junction transfers each one. You
        start at the cold end, warm it, and watch the heat ripple forward — by the time you
        reach the other end, you know how sensitive the output is to that one original nudge.
        The catch: you only tracked one input at a time, so learning the sensitivity for every
        input requires a separate ripple for each one.

    In words: "how does $v_i$ change when $x$ changes?" = (how much $v_j$ responds to $v_i$'s parent rule) × (how much $v_j$ responds to $x$) + same for $v_k$.

    **Cost**: One forward pass gives the gradient with respect to one specific input $x$. To get gradients for all $n$ inputs, you need $n$ separate forward passes.

    **When to use**: Forward mode is efficient when there are few inputs ($n$ small) and many outputs — rare in ML.

    ### Reverse Mode Autodiff (Backpropagation)

    Reverse mode flows backward through the graph, computing **adjoints** — how much the final loss $L$ responds to each node's value. For node $v_i$:

    $$
    \bar{v}_i = \frac{\partial L}{\partial v_i} \quad \text{(adjoint = "how does the total loss respond when $v_i$ changes?")}
    $$

    The backward pass starts at the loss with $\bar{L} = 1$ (the loss is perfectly sensitive to itself) and works backward in topological order. At each node $v_j$ that feeds into $v_i$, accumulate the adjoint:

    $$
    \bar{v}_j \mathrel{+}= \frac{\partial v_i}{\partial v_j} \cdot \bar{v}_i
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You baked a cake that turned out too salty, and you want to know who is to blame.
        Start with the cake itself: it gets full blame (score of 1). Now trace backward through
        every step you took. The first formula gives each step a "blame score" — how much
        tweaking that one step would fix the saltiness. The second formula passes blame upstream:
        multiply how much a step affected its child's output by how much the child is already
        blamed, and add that to the parent's running total. If one step (say, "add seasoning")
        fed into two later steps, you collect blame from both downstream paths and add them
        together. Walk all the way back to the raw ingredients, and every ingredient ends up
        with a precise blame score — without ever re-baking the cake. That is exactly what one
        backward pass does for every parameter in a neural network simultaneously.

    In words: "how does $L$ change when $v_j$ changes?" += (how much $v_i$ changes when $v_j$ changes) × (how much $L$ changes when $v_i$ changes). The $+=$  is needed because $v_j$ might feed multiple downstream nodes, so you sum all the paths.

    **Cost**: One backward pass gives gradients for *all* $n$ inputs simultaneously. Total cost ≈ one forward pass.

    **Why reverse mode is preferred for neural networks**: Neural networks have one scalar loss but millions of parameters. Reverse mode gets all $n$ gradients in one backward pass — forward mode would need $n$ separate passes.

    | Mode | Passes needed | Best when |
    |------|--------------|-----------|
    | Forward | $O(n)$ where $n$ = # inputs | Few inputs, many outputs |
    | Reverse | $O(1)$ | Many inputs, few outputs (scalar loss) |

    ### Step-by-Step Backpropagation Example

    Consider $L = (xw + b)^2$ with $x=2$, $w=3$, $b=1$.

    **Forward pass** (evaluate values):

    | Node | Computation | Value |
    |------|-------------|-------|
    | $v_1 = x$ | leaf | 2 |
    | $v_2 = w$ | leaf | 3 |
    | $v_3 = v_1 \cdot v_2$ | multiply | 6 |
    | $v_4 = b$ | leaf | 1 |
    | $v_5 = v_3 + v_4$ | add | 7 |
    | $v_6 = v_5^2$ | square | 49 |

    **Backward pass** (propagate adjoints):

    | Node | Local derivative | Adjoint computation | $\bar{v}_i$ |
    |------|-----------------|---------------------|-------------|
    | $v_6 = L$ | — | seed | 1 |
    | $v_5$ | $\frac{\partial v_6}{\partial v_5} = 2v_5 = 14$ | $14 \times 1$ | 14 |
    | $v_4 = b$ | $\frac{\partial v_5}{\partial v_4} = 1$ | $14 \times 1$ | 14 |
    | $v_3$ | $\frac{\partial v_5}{\partial v_3} = 1$ | $14 \times 1$ | 14 |
    | $v_2 = w$ | $\frac{\partial v_3}{\partial v_2} = x = 2$ | $14 \times 2$ | 28 |
    | $v_1 = x$ | $\frac{\partial v_3}{\partial v_1} = w = 3$ | $14 \times 3$ | 42 |

    **Verification** (analytical):

    $$
    L = (xw + b)^2 \implies \frac{\partial L}{\partial x} = 2(xw+b) \cdot w = 2(7)(3) = 42 \;\checkmark
    $$

    The gradient with respect to $w$ uses the same structure, but the chain rule travels through $x$ instead of $w$:

    $$
    \frac{\partial L}{\partial w} = 2(xw+b) \cdot x = 2(7)(2) = 28 \;\checkmark
    $$

    And for the bias, the derivative of the add node passes the gradient through unchanged:

    $$
    \frac{\partial L}{\partial b} = 2(xw+b) = 14 \;\checkmark
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        These three are just receipt checks — the backward-pass table already found the answers
        (42, 28, 14), and here we are double-checking with a calculator by a different route.
        Each check asks: "if I nudge just this one ingredient a tiny bit, how much does the
        total change?" For the first ingredient, the answer is 42 (it has the biggest lever
        — changing it changes the output a lot). For the second, 28. For the third, 14 (it
        has the smallest lever — the output barely moves when you tweak it). The checkmarks
        at the end just mean both routes — the backward walk and the direct formula — landed
        on the same number. When two methods of checking agree, you can trust the answer.

    All three gradients match the analytical derivatives. This same pattern — forward values, local derivatives, backward accumulation — scales to networks with millions of parameters.

    ### Complexity of Backpropagation

    For a graph with $n$ nodes and $m$ edges:

    - **Time**: $O(n + m)$ — same as forward pass (each edge processed once in each direction).
    - **Space**: $O(n)$ — must store all intermediate values from the forward pass for the backward pass. This is the **activation memory** bottleneck in deep learning.

    The space cost is why gradient checkpointing trades compute for memory: recompute some forward activations instead of storing them.

    ### Connection to PyTorch Autograd

    PyTorch builds a computational graph dynamically during the forward pass:

    ```python
    import torch

    x = torch.tensor(2.0, requires_grad=True)
    w = torch.tensor(3.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)

    # Forward — PyTorch records operations in a DAG
    v3 = x * w      # creates MulBackward node
    v5 = v3 + b     # creates AddBackward node
    L = v5 ** 2     # creates PowBackward node

    # Backward — traverses the DAG in reverse
    L.backward()

    print(x.grad)  # tensor(42.) — dL/dx
    print(w.grad)  # tensor(28.) — dL/dw
    print(b.grad)  # tensor(14.) — dL/db
    ```

    Key PyTorch concepts:

    - **`requires_grad=True`**: marks a tensor as a leaf node that needs gradient tracking.
    - **`grad_fn`**: each non-leaf tensor has a `grad_fn` attribute pointing to the backward function (e.g., `<MulBackward0>`).
    - **`L.backward()`**: triggers reverse-mode autodiff, populating `.grad` on all leaf tensors.
    - **`torch.no_grad()`**: disables graph construction (used during inference for speed).
    - **`retain_graph=True`**: by default, the graph is freed after `.backward()` to save memory; keep it if you need multiple backward passes.

    ### TensorFlow GradientTape

    TensorFlow 2.x uses a context manager instead of implicit graph building:

    ```python
    import tensorflow as tf

    x = tf.Variable(2.0)
    w = tf.Variable(3.0)
    b = tf.Variable(1.0)

    with tf.GradientTape() as tape:
        v3 = x * w
        v5 = v3 + b
        L = v5 ** 2

    grads = tape.gradient(L, [x, w, b])
    print(grads)  # [<tf.Tensor: 42.0>, <tf.Tensor: 28.0>, <tf.Tensor: 14.0>]
    ```

    `GradientTape` records operations inside the `with` block and replays them backward when `.gradient()` is called. The `persistent=True` flag allows multiple `.gradient()` calls on the same tape.

## Visual Explanation

```mermaid
flowchart TB
    subgraph Forward["Forward Pass (top → bottom)"]
        direction TB
        X["x = 2"] -->|"[×]"| V3["x·w = 6"]
        W["w = 3"] -->|"[×]"| V3
        V3 -->|"[+]"| V5["xw+b = 7"]
        B["b = 1"] -->|"[+]"| V5
        V5 -->|"[²]"| L["L = 49"]
    end

    subgraph Backward["Backward Pass (bottom → top)"]
        direction TB
        L2["L̄=1"] -->|"×2v₅=14"| V5b["v̄₅=14"]
        V5b -->|"×1"| V3b["v̄₃=14"]
        V5b -->|"×1"| Bb["b̄=14"]
        V3b -->|"×x=2"| Wb["w̄=28"]
        V3b -->|"×w=3"| Xb["x̄=42"]
    end

    L -.->|"reverse"| L2

    style Forward fill:#e8f5e9,stroke:#43a047
    style Backward fill:#e3f2fd,stroke:#1e88e5

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Forward mode tangent**: $\dot{v}_i = \sum_j \frac{\partial f}{\partial v_j} \dot{v}_j$ — propagate derivative alongside value, requires one pass per input.

2. **Reverse mode adjoint**: $\bar{v}_j \mathrel{+}= \frac{\partial v_i}{\partial v_j} \bar{v}_i$ — propagate sensitivity backward, one pass for all outputs.

3. **Complexity ratio**: Reverse mode costs $O(1)$ forward passes for scalar loss; forward mode costs $O(n)$ — this is why backprop dominates deep learning.

4. **Activation memory**: $O(n)$ intermediate values must be stored for backward pass, where $n$ is the number of operations in the graph.

5. **Chain rule on graphs**: $\frac{\partial L}{\partial v_j} = \sum_{i \in \text{children}(j)} \frac{\partial L}{\partial v_i} \cdot \frac{\partial v_i}{\partial v_j}$ — sum over all paths from $v_j$ to $L$.

6. **Gradient checkpointing tradeoff**: Store $O(\sqrt{n})$ activations and recompute the rest, reducing memory to $O(\sqrt{n})$ at the cost of $2\times$ compute.

## Code Implementation

### Minimal Autodiff Engine

```python
class Node:
    """A node in a computational graph."""

    def __init__(self, value, children=(), op=''):
        self.value = value
        self.grad = 0.0
        self._backward = lambda: None
        self._children = children
        self._op = op

    def __add__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        out = Node(self.value + other.value, (self, other), '+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        out = Node(self.value * other.value, (self, other), '*')

        def _backward():
            self.grad += other.value * out.grad
            other.grad += self.value * out.grad
        out._backward = _backward
        return out

    def __pow__(self, exp):
        out = Node(self.value ** exp, (self,), f'**{exp}')

        def _backward():
            self.grad += exp * self.value ** (exp - 1) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        """Reverse-mode autodiff via topological sort."""
        topo = []
        visited = set()

        def build_topo(v):
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
```

### Verification with PyTorch

```python
import torch

def verify_gradients():
    """Compare our engine with PyTorch."""
    # Our engine
    x_n = Node(2.0)
    w_n = Node(3.0)
    b_n = Node(1.0)
    L_n = (x_n * w_n + b_n) ** 2
    L_n.backward()

    # PyTorch
    x_t = torch.tensor(2.0, requires_grad=True)
    w_t = torch.tensor(3.0, requires_grad=True)
    b_t = torch.tensor(1.0, requires_grad=True)
    L_t = (x_t * w_t + b_t) ** 2
    L_t.backward()

    assert abs(x_n.grad - x_t.grad.item()) < 1e-8
    assert abs(w_n.grad - w_t.grad.item()) < 1e-8
    assert abs(b_n.grad - b_t.grad.item()) < 1e-8
    print("All gradients match!")

verify_gradients()
```

### Gradient Checkpointing Example

```python
import torch
from torch.utils.checkpoint import checkpoint

class DeepNetwork(torch.nn.Module):
    def __init__(self, n_layers=50):
        super().__init__()
        self.layers = torch.nn.ModuleList([
            torch.nn.Linear(256, 256) for _ in range(n_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            # Checkpoint every other layer:
            # stores only every other activation, recomputes the rest
            if self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
            x = torch.relu(x)
        return x
```

### Visualizing a Computational Graph with torchviz

```python
# pip install torchviz
import torch
from torchviz import make_dot

x = torch.randn(3, requires_grad=True)
W = torch.randn(3, 2, requires_grad=True)
b = torch.randn(2, requires_grad=True)

y = torch.relu(x @ W + b)
loss = y.sum()

# Generates a Graphviz visualization of the DAG
dot = make_dot(loss, params={'x': x, 'W': W, 'b': b})
dot.render('computational_graph', format='png')
```

## Interview Angle

!!! info "What Interviewers Ask"
    - **"Explain how autograd works."** — Walk through: (1) forward pass builds a DAG of operations, (2) each node stores its local derivative, (3) backward pass traverses the DAG in reverse topological order, multiplying local derivatives via the chain rule. Emphasize reverse mode for scalar loss.
    - **"What is the time complexity of backpropagation?"** — $O(V + E)$ where $V$ = nodes, $E$ = edges — same as forward pass. The constant factor is roughly 2-3× because backward operations are slightly more expensive (need to store and access saved tensors).
    - **"Why reverse mode and not forward mode?"** — Scalar loss (1 output) with millions of parameters (many inputs). Reverse mode gets all gradients in one pass. Forward mode would need one pass per parameter.
    - **"What is the memory bottleneck in backprop?"** — All intermediate activations must be stored for the backward pass. For a network with $L$ layers of width $d$ and batch size $B$, activation memory is $O(B \cdot d \cdot L)$. Gradient checkpointing reduces this at the cost of extra forward passes.

## Common Follow-Up Questions

**Q: What happens if you call `.backward()` twice in PyTorch?**

A: By default, PyTorch frees the computational graph after `.backward()` to save memory. A second call raises an error. Use `loss.backward(retain_graph=True)` if you need multiple backward passes (e.g., in GAN training where generator and discriminator share a graph).

**Q: What is the difference between `torch.autograd.grad` and `.backward()`?**

A: `.backward()` populates the `.grad` attribute of all leaf tensors (side-effect-based). `torch.autograd.grad(outputs, inputs)` returns the gradient as a tensor directly (functional). The functional form is cleaner for higher-order derivatives and for frameworks like `functorch`.

**Q: How does PyTorch handle non-differentiable operations like ReLU at zero?**

A: PyTorch uses subgradient conventions. For ReLU, the subgradient at 0 is defined as 0. For `argmax`, `round`, etc., gradients are zero or undefined — these operations create "discontinuities" in the graph. Straight-through estimators (STE) are used in quantization to bypass this.

**Q: Can computational graphs have cycles?**

A: Standard autodiff requires a DAG (no cycles). Recurrent networks unroll the graph through time, converting a cycle into a long chain. This is why RNNs have vanishing/exploding gradient problems — the chain rule multiplies many terms along the unrolled sequence.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Forgetting that `.backward()` accumulates gradients.** PyTorch adds gradients to `.grad` rather than replacing them. Always call `optimizer.zero_grad()` before each backward pass, or gradients from previous batches contaminate the current update.
    - **Confusing `detach()` with `no_grad()`.** `tensor.detach()` creates a new tensor that shares data but is disconnected from the graph. `torch.no_grad()` is a context manager that disables tracking for all operations inside it. Use `detach()` to cut a specific edge; use `no_grad()` for inference.
    - **Not storing intermediate values.** In a custom `Function`, if you don't `save_for_backward()`, the backward pass cannot access the forward values. Conversely, saving too many tensors wastes GPU memory.
    - **Assuming the graph is always built.** Operations on tensors without `requires_grad=True` do not create graph nodes. If you accidentally detach a tensor (e.g., by converting to NumPy and back), gradients stop flowing silently — no error, just wrong results.

## Connections

- **[Derivatives & Gradients](./derivatives-gradients.md)** — The chain rule is the mathematical foundation; computational graphs are the data structure that applies it efficiently.
- **[Backpropagation](../../deep-learning/neural-network-basics/backpropagation.md)** — Backpropagation is reverse-mode autodiff applied to the specific graph structure of neural networks (layers, weights, activations).
- **[PyTorch Essentials](../../coding/python-for-ml/pytorch-essentials.md)** — Practical guide to `autograd`, custom `Function` subclasses, and debugging gradient flow.
- **[SGD Variants](../../deep-learning/optimization/sgd-variants.md)** — The gradients computed by backprop feed directly into optimizers; Adam, SGD with momentum, etc. all consume `param.grad`.
- **[Matrix Calculus](../linear-algebra/matrix-calculus.md)** — Extends the scalar chain rule to matrix-valued operations (matrix multiply, convolution, attention).

## References

- Baydin et al. "Automatic Differentiation in Machine Learning: a Survey." *JMLR* 18 (2017). Comprehensive survey of AD techniques.
- PyTorch Documentation: [Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html).
- Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 6.5 (Gradient-Based Learning) and Chapter 8 (Optimization).
- Griewank & Walther. *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*. The definitive reference on AD theory.

## Where to go next

- Continue your journey with [Derivatives & Gradients](./derivatives-gradients.md)
- Explore [Multivariable Calculus](./multivariable-calculus.md)
- See [Backpropagation in Deep Learning](../../deep-learning/neural-network-basics/backpropagation.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is reverse-mode autodiff (backpropagation) preferred over forward-mode for training neural networks?", "options": ["Reverse mode is more numerically stable", "Neural networks have scalar loss with millions of parameters, so reverse mode computes all gradients in one pass", "Forward mode cannot handle nonlinear activation functions", "Reverse mode uses less memory than forward mode"], "correct": 1, "explanation": "Neural networks have a single scalar output (the loss) but millions of input parameters. Reverse mode computes gradients w.r.t. all inputs in one backward pass (O(1) forward passes), while forward mode would need one pass per parameter."}, {"question": "What is the time complexity of backpropagation on a computational graph with n nodes and m edges?", "options": ["O(n^2)", "O(m log n)", "O(n + m)", "O(n * m)"], "correct": 2, "explanation": "Backpropagation processes each edge once in each direction (forward and backward), giving O(n + m) time complexity — the same as the forward pass, with a constant factor overhead of roughly 2-3x."}, {"question": "What does the .backward() method in PyTorch do by default after computing gradients?", "options": ["Retains the computational graph for reuse", "Frees the computational graph to save memory", "Accumulates gradients into a separate buffer", "Re-runs the forward pass to verify gradients"], "correct": 1, "explanation": "By default, PyTorch frees the computational graph after .backward() to save memory. If you need multiple backward passes (e.g., in GAN training), you must pass retain_graph=True."}, {"question": "What is the memory bottleneck in backpropagation, and how does gradient checkpointing address it?", "options": ["The bottleneck is storing model parameters; checkpointing compresses them", "All intermediate activations must be stored; checkpointing recomputes some activations instead of storing them", "The bottleneck is the gradient tensor size; checkpointing reduces precision", "The bottleneck is the forward pass time; checkpointing parallelizes computation"], "correct": 1, "explanation": "Backpropagation requires storing all intermediate activations from the forward pass to compute gradients in the backward pass. Gradient checkpointing (activation recomputation) stores only a subset of activations (e.g., every sqrt(n)-th layer) and recomputes the rest during backward, trading compute for memory."}]'>
</div>

<div class="flashcard-deck" data-deck-id="computational-graphs" data-cards='[
  {"front": "Why is reverse-mode autodiff preferred over forward-mode for training neural networks?", "back": "Neural networks have a scalar loss with millions of parameters. Reverse mode computes all gradients in one backward pass, while forward mode would need one pass per parameter."},
  {"front": "What is the time complexity of backpropagation on a computational graph with n nodes and m edges?", "back": "Backpropagation processes each edge once in each direction, giving O(n + m) time complexity, with a constant factor overhead of roughly 2-3x."},
  {"front": "What does the .backward() method in PyTorch do by default after computing gradients?", "back": "By default, PyTorch frees the computational graph after .backward() to save memory. Set retain_graph=True for multiple backward passes."},
  {"front": "What is the memory bottleneck in backpropagation and how does gradient checkpointing help?", "back": "All intermediate activations must be stored for the backward pass. Checkpointing recomputes some activations instead of storing them, trading compute for memory."},
  {"front": "What is the difference between forward-mode and reverse-mode autodiff in terms of computational complexity?", "back": "Forward-mode costs O(n) per output dimension for all inputs. Reverse-mode costs O(n) per input dimension for all outputs. Choose based on whether inputs or outputs are more numerous."},
  {"front": "Why does automatic differentiation produce exact gradients unlike numerical differentiation?", "back": "Autodiff applies the chain rule to elementary operations at machine precision. Numerical differentiation uses finite differences with truncation and roundoff errors."}
]'></div>

