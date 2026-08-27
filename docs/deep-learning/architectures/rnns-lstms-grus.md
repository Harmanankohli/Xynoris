---
title: RNNs, LSTMs & GRUs
tags:
  - deep-learning
  - architectures
  - rnns
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# RNNs, LSTMs & GRUs

Recurrent architectures process sequential data by maintaining a hidden state that evolves over time steps, enabling the network to capture temporal dependencies in sequences of arbitrary length.

## TL;DR

**RNNs (Recurrent Neural Networks)** process sequences one element at a time (one word, one audio frame) while keeping a running "memory" of what they have seen so far. The problem: that memory fades — plain RNNs effectively forget anything more than about 20 steps back. **LSTMs** and **GRUs** fix this with "gates" — learned switches that decide what to keep in memory, what to discard, and what to read out at each step, allowing memory to survive hundreds of steps. Transformers have largely replaced RNNs for text, but RNNs still appear in audio processing, real-time streaming systems, and anywhere you need to process sequences one step at a time without looking ahead.

## Intuition

Think of reading a book. You don't process each word in isolation — you maintain a mental summary of what's happened so far. An RNN does the same: at each word, it combines the current input with its running "memory" (hidden state) to produce an updated understanding.

The problem with vanilla RNNs is like a game of telephone: information from early in the sequence gets diluted as it passes through many time steps. LSTMs fix this by adding a "conveyor belt" (cell state) that carries information forward with minimal degradation, plus gates that decide what to add, what to remove, and what to read from this belt at each step.

## Architecture & Equations & Code

=== "Architecture"

    ### Vanilla RNN

    At each time step $t$, the RNN takes the current input $x_t$ and the previous hidden state $h_{t-1}$ to compute:

    $$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        An RNN reads a sequence one step at a time, carrying a running summary. At each word **xₜ**, it combines that word with its previous summary **h_{t-1}** — the hidden state — using two weight matrices: **W_{hh}** mixes the old summary, **W_{xh}** mixes the new word. The **tanh** squashes the result into the −1 to 1 range to keep things stable. The new summary **hₜ** now carries information from every word seen so far, though early words get harder to recall as the sentence grows.
    The hidden state $h_t$ serves as the network's memory. To produce the output at each step, apply a linear transform to the hidden state:

    $$y_t = W_{hy} h_t + b_y$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Translating your running notes into an answer. You've read 5 words, h₅ is your summary (512-D vector). To predict word 6, project h₅ into vocabulary space: y₅ = W_hy × h₅ + b_y. If vocabulary = 10,000 words, y₅ is a 10,000-D vector of raw scores. Apply softmax → probabilities summing to 1. Example: [0.4 for "the", 0.25 for "a", 0.15 for "an", ...]. Pick the highest. Same W_hy and b_y used at every step — shared across all positions.

    **The vanishing gradient problem**: During backpropagation through time (BPTT), gradients are multiplied by $W_{hh}$ at each step. If the spectral radius of $W_{hh}$ is less than 1, gradients shrink exponentially; if greater than 1, they explode. This makes it nearly impossible to learn dependencies spanning more than ~10-20 time steps.

    ### LSTM (Long Short-Term Memory)

    The LSTM introduces three gates and a cell state to control information flow:

    **Forget gate** — what to erase from memory:

    $$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **[h_{t-1}, x_t]** is the concatenation of the previous hidden state and the current input. **W_f** and **b_f** are learned parameters. The sigmoid **σ** squashes the result to (0, 1). **f_t** is a vector of values between 0 and 1 — one per memory dimension. A value near 0 means "erase this memory slot"; near 1 means "keep it." This gate decides what from the past is no longer relevant.

    **Input gate** — what new information to store:

    $$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Same inputs as the forget gate, different weights **W_i**, **b_i**. **i_t** is also a (0,1) vector — one value per memory slot — deciding how much of the new candidate information to write. Near 0: ignore this slot in the new candidate; near 1: write it fully. The input gate controls the write, the forget gate controls the erase.

    **Candidate values** — the new candidate content:

    $$\tilde{C}_t = \tanh(W_C [h_{t-1}, x_t] + b_C)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **C̃_t** is what new information the network wants to potentially write. Same inputs again, different weights **W_C** and **b_C**, but uses **tanh** (range −1 to +1) instead of sigmoid — because this is actual content, not a gate. Values close to +1 mean "I strongly want to add this information"; close to −1 mean "I strongly want to subtract it." The input gate **i_t** decides which of these proposed values actually get written.

    **Cell state update** — the core memory update:

    $$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        This is the heart of the LSTM. **C_{t-1}** is last step's memory. **f_t ⊙ C_{t-1}** scales each memory dimension by the forget gate — partially or fully erasing it. **i_t ⊙ C̃_t** scales the new candidate by the input gate — writing some or all of it. Adding the two gives **C_t**: the updated memory. The additive structure is what solves vanishing gradients — gradients can flow backward through **C_t** without passing through sigmoid saturation, as long as **f_t** is near 1.

    **Output gate** — what to output from memory:

    $$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        A curtain controlling what memory to show publicly. Memory C_t holds everything (512 dimensions), but maybe you don't want to expose all of it. Output gate o_t = σ(W_o × [h_{t-1}, x_t] + b_o). Example: o_t = [0.9, 0.2, 0.95, ...]. Then h_t = o_t ⊙ tanh(C_t). If C_t[0]=0.78 and o_t[0]=0.9, then h_t[0] = 0.9 × tanh(0.78) ≈ 0.9 × 0.65 = 0.58. Dimension 0 is mostly exposed. If o_t[1]=0.2, dimension 1 is mostly private. This lets the LSTM keep "working memory" internal while only exposing relevant parts.

    **Hidden state**:

    $$h_t = o_t \odot \tanh(C_t)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        An LSTM is a conveyor belt of memory controlled by three gates. The cell state **Cₜ** is that belt. The forget gate **fₜ** is a dial between 0 and 1 deciding what to toss: **fₜ ⊙ C_{t-1}** scales the old memory. The input gate **iₜ** decides what new information **C̃ₜ** to place on the belt. The update **Cₜ = fₜ ⊙ C_{t-1} + iₜ ⊙ C̃ₜ** is the actual motion — old memory times forget, plus new memory times input. Finally the output gate **oₜ** reads from the belt to produce **hₜ = oₜ ⊙ tanh(Cₜ)**. The additive update is why gradients flow cleanly across hundreds of steps.
    The cell state $C_t$ is the key innovation. The forget gate controls a multiplicative factor on $C_{t-1}$, so gradients flow through this path with minimal decay. When the forget gate is near 1, information persists indefinitely.

    ### GRU (Gated Recurrent Unit)

    The GRU simplifies the LSTM by merging the cell state and hidden state, and using two gates instead of three:

    **Reset gate** — how much past state to use for the candidate:

    $$r_t = \sigma(W_r [h_{t-1}, x_t] + b_r)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        The GRU streamlines the LSTM into two dials. The reset gate **rₜ** decides how much of the old summary **h_{t-1}** to keep when forming the new candidate: multiply the old state by **rₜ** before mixing with the new word **xₜ**. If **rₜ** is near 0, the candidate ignores the past; if near 1, it remembers everything. The candidate **h̃ₜ** is then a fresh take on what the new word plus relevant history might mean.
    The reset gate produces a value between 0 and 1 for each hidden dimension.

    **Update gate** — how much to keep from the old state vs. accept the new:

    $$z_t = \sigma(W_z [h_{t-1}, x_t] + b_z)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **z_t** is the update gate — a (0,1) vector that acts as an interpolation weight. **W_z** and **b_z** are learned parameters applied to the concatenated inputs. Near 0 means "keep the old hidden state"; near 1 means "replace with the new candidate." Unlike the LSTM which has separate forget and input gates, **z_t** handles both with one gate: **(1 − z_t)** fraction of the old, and **z_t** fraction of the new.

    The update gate also produces a gating vector in [0, 1].

    **Candidate hidden state**:

    $$\tilde{h}_t = \tanh(W_h [r_t \odot h_{t-1}, x_t] + b_h)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **r_t ⊙ h_{t-1}** is the reset-gated old state — the previous hidden state with some dimensions zeroed out by the reset gate **r_t**. **x_t** is the current input. Concatenating them and applying **W_h** and **tanh** gives the candidate **h̃_t**: what the new hidden state would be if we replaced the old one entirely. The reset gate **r_t** decides how much of the past to mix into this candidate. If **r_t ≈ 0**, the candidate ignores history and starts fresh from **x_t**.

    **Hidden state update**:

    $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Blending old notes with new proposal using the update gate slider. Dimension 0: h_{t-1}[0]=0.5, h̃_t[0]=0.9, z_t[0]=0.2. Compute: h_t[0] = (1−0.2) × 0.5 + 0.2 × 0.9 = 0.8 × 0.5 + 0.18 = 0.4 + 0.18 = 0.58. Keep 80% old, blend 20% new. Dimension 1: z_t[1]=0.8 → keep 20% old, blend 80% new. When z_t≈0, h_t≈h_{t-1} (skip connection, old passes through). When z_t≈1, h_t≈h̃_t (full replacement). Most dimensions land in between, creating smooth updates.
    The update gate $z_t$ acts as an interpolation between the old state and the candidate. When $z_t \approx 0$, the old state passes through unchanged (analogous to the LSTM's forget gate being ~1).

    ### LSTM vs GRU

    | Aspect | LSTM | GRU |
    |---|---|---|
    | Gates | 3 (forget, input, output) | 2 (reset, update) |
    | State | Separate cell state $C_t$ and hidden $h_t$ | Single hidden state $h_t$ |
    | Parameters | More (4 linear layers) | Fewer (3 linear layers) |
    | Performance | Better on long sequences | Comparable on shorter sequences |
    | Training | Slower, more memory | Faster, less memory |

    In practice, the choice is often empirical. LSTM is the safer default for long-range dependencies; GRU is preferred when efficiency matters.

    ### Bidirectional RNNs

    For tasks where the entire sequence is available (e.g., named entity recognition), bidirectional RNNs process the sequence in both directions:

    $$\overrightarrow{h_t} = \text{RNN}_{\text{forward}}(x_t, \overrightarrow{h_{t-1}})$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **→h_t** is the forward hidden state at position **t** — a summary of all tokens from the start of the sequence up to **x_t**. **→h_{t-1}** is the previous step's forward summary. The forward RNN reads left-to-right, building up context as it goes. After the full forward pass, **→h_t** knows about tokens 1 through t but nothing about t+1 through n.

    The backward RNN processes the sequence in reverse, starting from the last token.

    $$\overleftarrow{h_t} = \text{RNN}_{\text{backward}}(x_t, \overleftarrow{h_{t+1}})$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **←h_t** is the backward hidden state at position **t** — built by reading the sequence right-to-left. **←h_{t+1}** is the "previous" step in the backward direction (the next word in the forward direction). After the full backward pass, **←h_t** knows about tokens t through n but nothing about 1 through t−1. Combined with the forward state **→h_t**, the concatenation **[→h_t; ←h_t]** gives full context — everything before and after position **t**.

    The forward and backward hidden states are concatenated at each position.

    $$h_t = [\overrightarrow{h_t} ; \overleftarrow{h_t}]$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Bidirectional RNNs read both directions at once. Imagine reading a sentence left-to-right and right-to-left simultaneously. The forward pass **→hₜ** builds a summary of everything before position **t**; the backward pass **←hₜ** builds a summary of everything after it. Concatenating them — **hₜ = [→hₜ ; ←hₜ]** — gives the network both past and future context at every word. That is why bidirectional RNNs excel at tasks like named entity recognition, where you need what comes before and after to decide if a word is a name.
    The final hidden state is the concatenation of both directions, giving the network access to both past and future context at every position.

=== "Key Equations"

    ### Vanilla RNN Gradient Flow

    The gradient of the hidden state with respect to its predecessor depends on the squared hidden state and the recurrent weight matrix.

    $$\frac{\partial h_t}{\partial h_{t-1}} = \text{diag}(1 - h_t^2) \cdot W_{hh}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        During backprop the gradient must travel backward through every time step. The formula **∂hₜ/∂h_{t-1} = diag(1 − hₜ²) · W_{hh}** tells you how much the hidden state at step **t** changes when you nudge the previous step. The **diag(1 − hₜ²)** factor comes from the **tanh** derivative — it is at most 1 and usually much smaller. Multiply by **W_{hh}** and you get the step-to-step gradient. The problem is that these step-to-step gradients get multiplied together across time.
    Through $k$ steps:

    $$\frac{\partial h_t}{\partial h_{t-k}} = \prod_{j=t-k+1}^{t} \text{diag}(1 - h_j^2) \cdot W_{hh}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Multiplying many small factors is what breaks long-range learning. Look at the full product across **k** steps: each factor is at most 1 (from the **tanh** derivative) and scaled by **W_{hh}**. If the spectral radius of **W_{hh}** is below 1, multiplying many small numbers makes the product shrink to nearly zero — the vanishing gradient. If it is above 1, the product grows without bound — exploding gradients. Either way, learning long-range dependencies becomes impossible with a vanilla RNN.
    When $\|W_{hh}\| < 1$, this product vanishes exponentially. When $\|W_{hh}\| > 1$, it explodes.

    ### LSTM Gate Activation Ranges

    All gates use sigmoid $\sigma(\cdot) \in (0, 1)$, providing soft switching:
    - Forget gate $f_t \approx 1$: preserve cell state
    - Forget gate $f_t \approx 0$: erase cell state
    - Input gate $i_t \approx 1$: write new information
    - Output gate $o_t \approx 1$: expose cell state to hidden state

    ### Number of Parameters

    For hidden size $h$ and input size $d$:
    - **Vanilla RNN**: $h^2 + dh + h$ (one set of weights)
    - **LSTM**: $4(h^2 + dh + h)$ (four sets — three gates + candidate)
    - **GRU**: $3(h^2 + dh + h)$ (three sets — two gates + candidate)

    ???+ eli5 "🧸 Explain Like I'm 5"
        Gating costs extra parameters, and that buys capacity. A vanilla RNN has one set of weights — **h² + dh + h** — mixing the hidden state and input. An LSTM multiplies that by **4** because it has four separate linear layers: forget gate, input gate, candidate, and output gate. A GRU sits in between at **3×** because it merges the cell state into the hidden state and drops one gate. More parameters means more expressive power but also more memory and compute, which is why the LSTM's extra capacity helps it handle long-range dependencies better than the GRU in many tasks.

=== "Implementation"

    ### PyTorch

    ```python
    import torch
    import torch.nn as nn

    class LSTMClassifier(nn.Module):
        def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, num_layers=2):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim)
            self.lstm = nn.LSTM(
                embed_dim, hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=0.3,
            )
            self.classifier = nn.Linear(hidden_dim * 2, num_classes)  # *2 for bidirectional

        def forward(self, x):
            # x: (batch, seq_len) — token indices
            embedded = self.embedding(x)            # (batch, seq_len, embed_dim)
            output, (h_n, c_n) = self.lstm(embedded) # output: (batch, seq_len, 2*hidden)
            # Use final hidden state from both directions
            h_forward = h_n[-2]   # last layer, forward
            h_backward = h_n[-1]  # last layer, backward
            h_cat = torch.cat([h_forward, h_backward], dim=1)
            return self.classifier(h_cat)

    class GRUFromScratch(nn.Module):
        """PyTorch GRU for comparison."""
        def __init__(self, input_dim, hidden_dim):
            super().__init__()
            self.hidden_dim = hidden_dim
            # All three gates share one matrix multiply for efficiency
            self.W_z = nn.Linear(input_dim + hidden_dim, hidden_dim)
            self.W_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
            self.W_h = nn.Linear(input_dim + hidden_dim, hidden_dim)

        def forward(self, x, h_0=None):
            # x: (batch, seq_len, input_dim)
            batch_size, seq_len, _ = x.shape
            if h_0 is None:
                h_0 = torch.zeros(batch_size, self.hidden_dim, device=x.device)

            h_t = h_0
            outputs = []
            for t in range(seq_len):
                x_t = x[:, t, :]
                combined = torch.cat([h_t, x_t], dim=1)
                z_t = torch.sigmoid(self.W_z(combined))
                r_t = torch.sigmoid(self.W_r(combined))
                combined_reset = torch.cat([r_t * h_t, x_t], dim=1)
                h_candidate = torch.tanh(self.W_h(combined_reset))
                h_t = (1 - z_t) * h_t + z_t * h_candidate
                outputs.append(h_t.unsqueeze(1))

            return torch.cat(outputs, dim=1), h_t
    ```

    ### From Scratch (NumPy)

    ```python
    import numpy as np

    class LSTMCell:
        def __init__(self, input_dim, hidden_dim):
            self.hidden_dim = hidden_dim
            # Xavier initialization
            scale = np.sqrt(2.0 / (input_dim + hidden_dim))
            # Combined weights for all 4 gates: [f, i, C~, o]
            self.W = np.random.randn(4 * hidden_dim, input_dim + hidden_dim) * scale
            self.b = np.zeros(4 * hidden_dim)

        def sigmoid(self, x):
            return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

        def forward(self, x_t, h_prev, c_prev):
            combined = np.concatenate([h_prev, x_t], axis=0)
            gates = self.W @ combined + self.b

            # Split into four gates
            f = self.sigmoid(gates[:self.hidden_dim])
            i = self.sigmoid(gates[self.hidden_dim:2*self.hidden_dim])
            c_tilde = np.tanh(gates[2*self.hidden_dim:3*self.hidden_dim])
            o = self.sigmoid(gates[3*self.hidden_dim:])

            c_t = f * c_prev + i * c_tilde
            h_t = o * np.tanh(c_t)

            return h_t, c_t

    class SimpleLSTM:
        def __init__(self, input_dim, hidden_dim):
            self.cell = LSTMCell(input_dim, hidden_dim)
            self.hidden_dim = hidden_dim

        def forward(self, inputs):
            """inputs: list of (input_dim,) arrays, one per time step."""
            h = np.zeros(self.hidden_dim)
            c = np.zeros(self.hidden_dim)
            outputs = []

            for x_t in inputs:
                h, c = self.cell.forward(x_t, h, c)
                outputs.append(h.copy())

            return outputs, (h, c)
    ```

## Interview Angle

**What interviewers ask:**
- "Explain the vanishing gradient problem in RNNs." — Gradient is a product of Jacobians; when spectral radius < 1, it vanishes exponentially. LSTMs fix this with the additive cell state update.
- "What does each LSTM gate do?" — Forget: erase irrelevant memory. Input: write new memory. Output: expose memory to hidden state. The cell state is the long-term memory; hidden state is the working memory.
- "LSTM vs GRU — when to use which?" — GRU has fewer parameters, trains faster. LSTM has more expressive gating. Empirical comparison is needed; LSTM is safer for very long sequences.
- "Why can't you just use a deeper vanilla RNN?" — More layers don't fix the fundamental issue. The gradient still has to flow through the recurrence at each time step. The problem is the sequential depth (number of time steps), not the network depth.

**What they look for:**
- Clear explanation of why multiplicative gradient flow causes vanishing/exploding
- Understanding of the additive cell state update as the core LSTM innovation
- Knowledge of gradient clipping as the standard solution for exploding gradients
- Awareness that Transformers have largely replaced RNNs, but understanding why RNNs still matter (streaming, memory efficiency, causal structure)

## Common Follow-Up Questions

1. **How does gradient clipping work for exploding gradients?**

   Clip the gradient norm to a threshold $g_{\text{max}}$: if $\|g\| > g_{\text{max}}$, scale $g \leftarrow g \cdot \frac{g_{\text{max}}}{\|g\|}$. Preserves direction, limits magnitude.
2. **What is teacher forcing?**

   During training, feed the ground-truth previous output as input instead of the model's own prediction. Speeds convergence but causes exposure bias at inference time.
3. **Why not use tanh in LSTM gates instead of sigmoid?**

   Sigmoid outputs are in $(0, 1)$, interpretable as probabilities/gates. Tanh outputs in $(-1, 1)$ would allow negative gating and wouldn't have the same "open/close" semantics.
4. **How do you handle variable-length sequences?**

   Pack sequences using `pack_padded_sequence` in PyTorch. Pad shorter sequences and use a mask to ignore padding during loss computation.

## Common Mistakes & Misconceptions

- **Confusing hidden state and cell state in LSTMs**: The cell state $C_t$ is the long-term memory that flows through the network with minimal modification. The hidden state $h_t$ is the output, derived from the cell state via the output gate.
- **Not initializing forget gate bias to 1**: A common trick is to initialize the forget gate bias to a positive value (e.g., 1 or 2) so the network starts by remembering everything, then learns what to forget. Without this, early training can be unstable.
- **Assuming RNNs are always sequential**: While the recurrence is inherently sequential, techniques like clockwork RNNs, dilated RNNs, and parallel scan algorithms can reduce the effective sequential depth.
- **Thinking bidirectional RNNs work for causal tasks**: You cannot use a bidirectional RNN for next-token prediction — it would see the future. Bidirectional is only for tasks where the full sequence is available at inference.
- **Ignoring the computational cost of LSTMs**: Each LSTM step requires 4 matrix multiplies. For long sequences, this adds up quickly. This is a major reason Transformers (with parallel attention) replaced RNNs for many tasks.

## Connections

- **[Transformers](transformers.md)**: Transformers replaced RNNs by processing all positions in parallel via self-attention, eliminating the sequential bottleneck.
- **[Attention Mechanisms](attention-mechanisms.md)**: Attention was originally developed to help RNNs handle long sequences by allowing direct access to any encoder hidden state.
- **[Regularization](../../ml-fundamentals/regularization.md)**: Recurrent dropout (applying dropout to the same positions across time steps) is essential for RNN generalization.
- **[Autoencoders & VAEs](autoencoders-vaes.md)**: Sequence-to-sequence autoencoders use RNN encoder-decoder pairs for text generation and compression.

## Where to go next

- Continue your journey with [Transformers](transformers.md)
- Explore [State Space Models](state-space-models.md)
- See also: [Context Windows & Long Sequences](../../genai/llm-internals/context-windows.md)

## Walkthrough

???+ example "Step 1: Unrolled RNN — 3 timesteps"
    
    Input sequence: **3 timesteps**, each with **2 features**: $\mathbf{x}_1 = [0.5, -0.2]$, $\mathbf{x}_2 = [0.3, 0.8]$, $\mathbf{x}_3 = [-0.1, 0.4]$.
    
    Hidden state size **h = 3**. Initial hidden $\mathbf{h}_0 = [0, 0, 0]$.
    
    Recurrence: $\mathbf{h}_t = \tanh(W_{hh} \mathbf{h}_{t-1} + W_{xh} \mathbf{x}_t + \mathbf{b}_h)$
    
    Weight matrices:

    $$W_{xh} = \begin{bmatrix} 0.5 & -0.2 \\ -0.3 & 0.4 \\ 0.1 & 0.6 \end{bmatrix}, \quad W_{hh} = \begin{bmatrix} 0.2 & -0.1 & 0.3 \\ 0.4 & 0.1 & -0.2 \\ -0.3 & 0.5 & 0.2 \end{bmatrix}, \quad \mathbf{b}_h = [0.1, -0.1, 0.0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


??? example "Step 2: Timestep 1 computation"
    
    $$W_{xh}\mathbf{x}_1 = [0.5\times0.5 + (-0.2)\times(-0.2), (-0.3)\times0.5 + 0.4\times(-0.2), 0.1\times0.5 + 0.6\times(-0.2)] = [0.29, -0.23, -0.07]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$W_{hh}\mathbf{h}_0 = [0, 0, 0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\mathbf{z}_1 = [0.29, -0.23, -0.07] + [0,0,0] + [0.1, -0.1, 0.0] = [0.39, -0.33, -0.07]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\mathbf{h}_1 = \tanh([0.39, -0.33, -0.07]) = [0.371, -0.319, -0.070]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Output: $\mathbf{y}_1 = \text{softmax}(W_{hy}\mathbf{h}_1 + \mathbf{b}_y)$

??? example "Step 3: Timesteps 2 and 3"
    
    Timestep 2: $\mathbf{h}_2 = \tanh(W_{hh}\mathbf{h}_1 + W_{xh}\mathbf{x}_2 + \mathbf{b}_h)$

    $$W_{hh}\mathbf{h}_1 = [0.2\times0.371 + (-0.1)\times(-0.319) + 0.3\times(-0.070), ...] = [0.083, 0.172, -0.239]$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$W_{xh}\mathbf{x}_2 = [0.5\times0.3 + (-0.2)\times0.8, -0.3\times0.3 + 0.4\times0.8, 0.1\times0.3 + 0.6\times0.8] = [-0.01, 0.23, 0.51]$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$\mathbf{h}_2 = \tanh([0.083-0.01+0.1, 0.172+0.23-0.1, -0.239+0.51+0.0]) = [0.172, 0.291, 0.265]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Timestep 3: $\mathbf{h}_3 = [-0.161, 0.256, 0.569]$ (computed similarly).

??? example "Step 4: Vanishing gradient — same RNN, longer sequence"
    
    Extend to **10 timesteps** with same weights. Compute gradient flow:
    $\frac{\partial \mathcal{L}}{\partial \mathbf{h}_1}$ involves $\prod_{t=2}^{10} \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}$
    
    $$\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}} = \text{diag}(1 - \tanh^2(\mathbf{z}_t)) \cdot W_{hh}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Spectral radius of $W_{hh}$: $\rho(W_{hh}) = 0.72 < 1$ → gradient norm shrinks by $0.72^{9} \approx 0.05$× over 9 steps.
    
    By step 1, gradient is only **5%** of its original magnitude — hard to learn long-range dependencies.

??? example "Step 5: LSTM cell state saves the day"
    
    LSTM forget gate $f_t = \sigma(W_f [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f)$
    
    Cell state update: $\mathbf{c}_t = f_t \odot \mathbf{c}_{t-1} + i_t \odot \tilde{\mathbf{c}}_t$
    
    When $f_t \approx 0.95$, gradient flows through cell state with $0.95^{9} \approx 0.63$× multiplier — **much better than 0.05×**.
    
    LSTM parameter count: $4 \times (h^2 + dh + h)$ vs RNN's $h^2 + dh + h$ — 4× more parameters but 12× better gradient retention.


## Walkthrough

???+ example "Step 1: Unrolled RNN — 3 timesteps"
    
    Input sequence: **3 timesteps**, each with **2 features**: $\mathbf{x}_1 = [0.5, -0.2]$, $\mathbf{x}_2 = [0.3, 0.8]$, $\mathbf{x}_3 = [-0.1, 0.4]$.
    
    Hidden state size **h = 3**. Initial hidden $\mathbf{h}_0 = [0, 0, 0]$.
    
    Recurrence: $\mathbf{h}_t = \tanh(W_{hh} \mathbf{h}_{t-1} + W_{xh} \mathbf{x}_t + \mathbf{b}_h)$
    
    Weight matrices:

    $$W_{xh} = \begin{bmatrix} 0.5 & -0.2 \\ -0.3 & 0.4 \\ 0.1 & 0.6 \end{bmatrix}, \quad W_{hh} = \begin{bmatrix} 0.2 & -0.1 & 0.3 \\ 0.4 & 0.1 & -0.2 \\ -0.3 & 0.5 & 0.2 \end{bmatrix}, \quad \mathbf{b}_h = [0.1, -0.1, 0.0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


??? example "Step 2: Timestep 1 computation"
    
    $$W_{xh}\mathbf{x}_1 = [0.5\times0.5 + (-0.2)\times(-0.2), (-0.3)\times0.5 + 0.4\times(-0.2), 0.1\times0.5 + 0.6\times(-0.2)] = [0.29, -0.23, -0.07]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$W_{hh}\mathbf{h}_0 = [0, 0, 0]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\mathbf{z}_1 = [0.29, -0.23, -0.07] + [0,0,0] + [0.1, -0.1, 0.0] = [0.39, -0.33, -0.07]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\mathbf{h}_1 = \tanh([0.39, -0.33, -0.07]) = [0.371, -0.319, -0.070]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Output: $\mathbf{y}_1 = \text{softmax}(W_{hy}\mathbf{h}_1 + \mathbf{b}_y)$

??? example "Step 3: Timesteps 2 and 3"
    
    Timestep 2: $\mathbf{h}_2 = \tanh(W_{hh}\mathbf{h}_1 + W_{xh}\mathbf{x}_2 + \mathbf{b}_h)$

    $$W_{hh}\mathbf{h}_1 = [0.2\times0.371 + (-0.1)\times(-0.319) + 0.3\times(-0.070), ...] = [0.083, 0.172, -0.239]$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$W_{xh}\mathbf{x}_2 = [0.5\times0.3 + (-0.2)\times0.8, -0.3\times0.3 + 0.4\times0.8, 0.1\times0.3 + 0.6\times0.8] = [-0.01, 0.23, 0.51]$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$\mathbf{h}_2 = \tanh([0.083-0.01+0.1, 0.172+0.23-0.1, -0.239+0.51+0.0]) = [0.172, 0.291, 0.265]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Timestep 3: $\mathbf{h}_3 = [-0.161, 0.256, 0.569]$ (computed similarly).

??? example "Step 4: Vanishing gradient — same RNN, longer sequence"
    
    Extend to **10 timesteps** with same weights. Compute gradient flow:
    $\frac{\partial \mathcal{L}}{\partial \mathbf{h}_1}$ involves $\prod_{t=2}^{10} \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}$
    
    $$\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}} = \text{diag}(1 - \tanh^2(\mathbf{z}_t)) \cdot W_{hh}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Spectral radius of $W_{hh}$: $\rho(W_{hh}) = 0.72 < 1$ → gradient norm shrinks by $0.72^{9} \approx 0.05$× over 9 steps.
    
    By step 1, gradient is only **5%** of its original magnitude — hard to learn long-range dependencies.

??? example "Step 5: LSTM cell state saves the day"
    
    LSTM forget gate $f_t = \sigma(W_f [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f)$
    
    Cell state update: $\mathbf{c}_t = f_t \odot \mathbf{c}_{t-1} + i_t \odot \tilde{\mathbf{c}}_t$
    
    When $f_t \approx 0.95$, gradient flows through cell state with $0.95^{9} \approx 0.63$× multiplier — **much better than 0.05×**.
    
    LSTM parameter count: $4 \times (h^2 + dh + h)$ vs RNN's $h^2 + dh + h$ — 4× more parameters but 12× better gradient retention.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the LSTM cell state solve the vanishing gradient problem that plagues vanilla RNNs?", "options": ["The cell state uses a larger hidden dimension than the hidden state, providing more capacity", "The cell state update is additive (C_t = f_t * C_{t-1} + i_t * C_tilde), so gradients flow through a multiplicative gate rather than repeated matrix multiplication", "The cell state is normalized after each time step, preventing gradient decay", "The cell state bypasses the activation function entirely, using only linear transformations"], "correct": 1, "explanation": "In vanilla RNNs, gradients are multiplied by W_hh at each time step, causing exponential decay or growth. The LSTM cell state uses an additive update controlled by the forget gate. When f_t ≈ 1, gradients flow through this path with near-constant magnitude, enabling learning over hundreds of time steps."}, {"question": "What is the key architectural difference between the GRU and LSTM that reduces parameter count?", "options": ["GRU uses only two gates instead of three, and merges the cell state and hidden state into a single state", "GRU replaces sigmoid gates with ReLU gates, requiring fewer parameters", "GRU removes the recurrent connection entirely, using only feedforward computation", "GRU shares weights across all time steps while LSTM uses separate weights per step"], "correct": 1, "explanation": "The GRU uses two gates (reset and update) versus LSTM&#39;s three (forget, input, output), and it eliminates the separate cell state by merging it with the hidden state. This results in 3 linear layers instead of 4, reducing the parameter count from 4(h²+dh+h) to 3(h²+dh+h)."}, {"question": "Why can&#39;t a bidirectional RNN be used for autoregressive next-token prediction?", "options": ["Bidirectional RNNs have too many parameters to train efficiently", "The backward pass interferes with the forward pass, causing gradient conflicts", "At inference time, the model would need access to future tokens that are not yet generated", "Bidirectional RNNs can only process fixed-length sequences, not variable-length ones"], "correct": 1, "explanation": "Next-token prediction requires that the model&#39;s output at position t depends only on tokens 1 through t (the causal property). A bidirectional RNN processes the sequence from both directions, so its representation at position t incorporates information from future positions t+1, t+2, etc. This is valid for tasks like NER where the full sequence is available, but not for generation."}, {"question": "What does initializing the forget gate bias to a positive value (e.g., 1 or 2) achieve in LSTM training?", "options": ["It increases the learning rate for the forget gate specifically", "It makes the network start by remembering everything, then gradually learn what to forget, stabilizing early training", "It forces the forget gate to always output 1, preventing any information loss", "It reduces the effective number of parameters by fixing one gate&#39;s behavior"], "correct": 1, "explanation": "With a zero-initialized forget gate, the network starts by forgetting everything (f ≈ 0.5 from sigmoid(0)), which destroys gradient flow through the cell state early in training. Setting the bias to a positive value makes f ≈ sigmoid(1) ≈ 0.73 or sigmoid(2) ≈ 0.88, so information persists initially and the network can learn gradually what to forget."}, {"question": "Why did Transformers largely replace RNNs for sequence modeling tasks?", "options": ["Transformers use fewer parameters than RNNs for the same task", "Transformers can process all positions in parallel via self-attention, eliminating the sequential computation bottleneck that makes RNNs slow to train on long sequences", "Transformers do not require gradient computation, making them more memory-efficient", "Transformers can handle variable-length sequences while RNNs require fixed-length inputs"], "correct": 1, "explanation": "RNNs process sequences one step at a time, making them inherently sequential and slow to parallelize on GPUs. Transformers use self-attention to compute relationships between all positions simultaneously, enabling full parallelization during training. While RNNs have advantages for streaming and causal inference, Transformers dominate in training efficiency and capturing long-range dependencies."}]'></div>

<div class="flashcard-deck" data-deck-id="rnns-lstms-grus" data-cards='[
  {"front": "Why does the LSTM cell state solve the vanishing gradient problem in vanilla RNNs?", "back": "The LSTM cell state update is additive (C_t = f_t * C_{t-1} + i_t * C_tilde). When the forget gate is near 1, gradients flow with near-constant magnitude, unlike vanilla RNN multiplicative decay."},
  {"front": "What architectural difference reduces the GRU parameter count compared to LSTM?", "back": "The GRU uses two gates instead of three and merges the cell state into the hidden state. This gives three linear layers instead of four, reducing parameters from 4(h^2+dh+h) to 3(h^2+dh+h)."},
  {"front": "Why cannot a bidirectional RNN be used for next-token prediction?", "back": "A bidirectional RNN processes the sequence in both directions, so each position incorporates future token information. Next-token prediction requires causal access to past tokens only."},
  {"front": "What does initializing the forget gate bias to a positive value achieve in LSTM training?", "back": "A positive bias makes the forget gate start near 0.73 or 0.88 instead of 0.5, preserving initial information flow through the cell state and stabilizing early training."},
  {"front": "Why did Transformers replace RNNs for most sequence modeling tasks?", "back": "RNNs process sequences one step at a time, creating a sequential bottleneck that is hard to parallelize on GPUs. Transformers process all positions simultaneously through self-attention."},
  {"front": "What is teacher forcing in RNN training and what problem does it cause?", "back": "Teacher forcing feeds the ground-truth previous output as input instead of the model prediction. It speeds convergence but causes exposure bias at inference when predictions may be wrong."},
  {"front": "How does gradient clipping fix exploding gradients in RNNs?", "back": "If the gradient norm exceeds a threshold, all gradients are scaled down proportionally, preserving direction while limiting magnitude. This prevents a single large step from destabilizing training."}
]'></div>

