---
title: Implement a Transformer Block from Scratch
tags:
  - coding
  - implement-from-scratch
  - transformer
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Implement a Transformer Block from Scratch

The Transformer block is the core repeatable unit of the Transformer architecture. It combines multi-head self-attention with a position-wise feedforward network, using residual connections and layer normalization. Every modern LLM (GPT, BERT, LLaMA) is built by stacking these blocks.

???+ eli5 "🧸 Explain Like I'm 5"
    One Transformer block is like one floor of a very tall building where ideas get refined. Each floor first lets every word "look around" at the other words (attention), then passes each word through a small thinking room that processes it independently (feedforward). A shortcut staircase (residual connection) keeps the original meaning alive so it doesn't get lost on the way up. Stack 96 floors and you have GPT-4.

## Architecture

```text
Input X
   |
   ├──→ LayerNorm → MultiHeadAttention → + (residual) → H₁
   |
   ├──→ LayerNorm → FeedForward → + (residual) → H₂
   |
Output H₂
```

This is the "Pre-Norm" variant (normalize before attention/FFN), which trains more stably than the original "Post-Norm" from "Attention Is All You Need."

=== "Full Implementation"

    ```python
    import numpy as np
    
    # --- Reusable building blocks ---
    
    def softmax(x, axis=-1):
        """Numerically stable softmax."""
        shifted = x - np.max(x, axis=axis, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    def gelu(x):
        """
        Gaussian Error Linear Unit (GELU) activation.
        Approximation used in practice: x * σ(1.702 * x)
        Smoother than ReLU, used in BERT and GPT.
        """
        return 0.5 * x * (1 + np.tanh(
            np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)
        ))
    
    def layer_norm(x, gamma, beta, eps=1e-5):
        """
        Layer normalization: normalize across the feature dimension.
    
        x: (seq_len, d_model)
        gamma: (d_model,) -- learnable scale
        beta: (d_model,) -- learnable shift
    
        Unlike batch norm, layer norm works per-sample and is standard
        in Transformers (no dependence on batch statistics).
        """
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + eps)
        return gamma * x_norm + beta
    
    
    class TransformerBlock:
        """
        One Transformer block (Pre-Norm variant).
    
        Architecture:
          x → LayerNorm → MultiHeadAttention → Residual
            → LayerNorm → FeedForward → Residual
        """
    
        def __init__(self, d_model, n_heads, d_ff=None):
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_k = d_model // n_heads
            self.d_ff = d_ff or 4 * d_model  # standard: 4x expansion
    
            scale = np.sqrt(2.0 / d_model)
    
            # --- Attention weights ---
            self.W_Q = np.random.randn(d_model, d_model) * scale
            self.W_K = np.random.randn(d_model, d_model) * scale
            self.W_V = np.random.randn(d_model, d_model) * scale
            self.W_O = np.random.randn(d_model, d_model) * scale
    
            # --- Feedforward weights ---
            self.W_ff1 = np.random.randn(d_model, self.d_ff) * scale
            self.b_ff1 = np.zeros(self.d_ff)
            self.W_ff2 = np.random.randn(self.d_ff, d_model) * scale
            self.b_ff2 = np.zeros(d_model)
    
            # --- LayerNorm parameters ---
            self.ln1_gamma = np.ones(d_model)
            self.ln1_beta = np.zeros(d_model)
            self.ln2_gamma = np.ones(d_model)
            self.ln2_beta = np.zeros(d_model)
    
        def _attention(self, X, mask=None):
            """
            Multi-head self-attention.
    
            X: (seq_len, d_model)
            Returns: (seq_len, d_model)
            """
            seq_len = X.shape[0]
    
            # Project to Q, K, V
            Q = X.dot(self.W_Q)
            K = X.dot(self.W_K)
            V = X.dot(self.W_V)
    
            # Split heads: (seq_len, d_model) -> (n_heads, seq_len, d_k)
            Q = Q.reshape(seq_len, self.n_heads, self.d_k).transpose(1, 0, 2)
            K = K.reshape(seq_len, self.n_heads, self.d_k).transpose(1, 0, 2)
            V = V.reshape(seq_len, self.n_heads, self.d_k).transpose(1, 0, 2)
    
            # Scaled dot-product attention per head
            scores = Q @ K.transpose(0, 2, 1) / np.sqrt(self.d_k)
            # scores: (n_heads, seq_len, seq_len)
    
            if mask is not None:
                scores = np.where(mask, -1e9, scores)
    
            weights = softmax(scores, axis=-1)
            attn_out = weights @ V  # (n_heads, seq_len, d_k)
    
            # Merge heads: (n_heads, seq_len, d_k) -> (seq_len, d_model)
            attn_out = attn_out.transpose(1, 0, 2).reshape(seq_len, self.d_model)
    
            # Output projection
            return attn_out.dot(self.W_O)
    
        def _feedforward(self, X):
            """
            Position-wise feedforward network.
    
            Two linear layers with GELU activation in between.
            Applied independently to each position (no mixing across positions).
            """
            # Expand: d_model -> d_ff
            hidden = gelu(X.dot(self.W_ff1) + self.b_ff1)
            # Compress: d_ff -> d_model
            return hidden.dot(self.W_ff2) + self.b_ff2
    
        def forward(self, X, mask=None):
            """
            Full Transformer block forward pass.
    
            X: (seq_len, d_model)
            mask: optional attention mask
    
            Returns: (seq_len, d_model)
            """
            # --- Sub-layer 1: Multi-Head Attention ---
            # Pre-norm -> attention -> residual
            normed = layer_norm(X, self.ln1_gamma, self.ln1_beta)
            attn_out = self._attention(normed, mask)
            X = X + attn_out  # residual connection
    
            # --- Sub-layer 2: Feedforward ---
            # Pre-norm -> FFN -> residual
            normed = layer_norm(X, self.ln2_gamma, self.ln2_beta)
            ff_out = self._feedforward(normed)
            X = X + ff_out  # residual connection
    
            return X
    
    ```

=== "Step-by-Step"

    ### 1. Layer Normalization

    `layer_norm` normalizes each token's feature vector to have zero mean and unit variance, then applies learnable scale (gamma) and shift (beta). Unlike batch normalization, it operates per-sample and per-position, making it compatible with variable-length sequences. The `eps=1e-5` prevents division by zero.

    ```python
    def layer_norm(x, gamma, beta, eps=1e-5):
        """
        Layer normalization: normalize across the feature dimension.
        x: (seq_len, d_model)
        gamma: (d_model,) -- learnable scale
        beta: (d_model,) -- learnable shift
        Unlike batch norm, layer norm works per-sample and is standard
        in Transformers (no dependence on batch statistics).
        """
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + eps)
        return gamma * x_norm + beta
    ```

    ### 2. Multi-Head Attention

    Inside the block, attention follows the same mechanics as the standalone attention implementation. The key difference: in a block, this is self-attention where Q, K, V all come from the same (normalized) input. The block calls `_attention` which handles projection, head splitting, attention, head merging, and output projection.

    ```python
            # --- Attention weights ---
            self.W_Q = np.random.randn(d_model, d_model) * scale
            self.W_K = np.random.randn(d_model, d_model) * scale
            self.W_V = np.random.randn(d_model, d_model) * scale
            self.W_O = np.random.randn(d_model, d_model) * scale
    ```

    ### 3. First Residual Connection

    `X = X + attn_out` adds the attention output back to the input. Residual connections solve the vanishing gradient problem in deep networks: gradients can flow directly through the skip connection, bypassing the attention computation. This allows training Transformers with 100+ layers.

    ### 4. Feedforward Network

    `_feedforward` applies two linear transformations with a GELU activation in between. It expands from d_model to d_ff (typically 4x), applies nonlinearity, then compresses back. Apply this position-wise: each token is processed independently, so the FFN acts as a per-token feature transformation.

    The FFN is where most of the model's parameters live (2 * d_model * d_ff vs. 4 * d_model² for attention). It's hypothesized to store factual knowledge.

    ```python
            # --- Feedforward weights ---
            self.W_ff1 = np.random.randn(d_model, self.d_ff) * scale
            self.b_ff1 = np.zeros(self.d_ff)
            self.W_ff2 = np.random.randn(self.d_ff, d_model) * scale
            self.b_ff2 = np.zeros(d_model)
    ```

    ### 5. Second Residual Connection

    Same pattern: `X = X + ff_out`. The output of the full block is the input transformed by attention (for mixing across positions) and FFN (for transforming per-position features), each gated by a residual connection.

    ### 6. Pre-Norm vs. Post-Norm

    This implementation uses Pre-Norm (normalize before sublayers). The original paper uses Post-Norm (normalize after). Pre-Norm trains more stably because the residual path is clean (no normalization on the skip connection), allowing gradients to flow unimpeded. Most modern Transformers use Pre-Norm.
## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Layer Norm (×2) | O(seq_len · d_model) | O(seq_len · d_model) |
| Q, K, V projection | O(3 · seq_len · d_model²) | O(3 · seq_len · d_model) |
| Attention scores | O(seq_len² · d_model) | O(n_heads · seq_len²) |
| Attention weighted sum | O(seq_len² · d_model) | O(seq_len · d_model) |
| Output projection | O(seq_len · d_model²) | O(seq_len · d_model) |
| FFN | O(seq_len · d_model · d_ff) | O(seq_len · d_ff) |
| **Total per block** | **O(seq_len² · d_model + seq_len · d_model · d_ff)** | **O(seq_len · d_ff)** |

For a full Transformer with L blocks, multiply by L.

## What the Interviewer Is Testing

1. **Architecture knowledge**: Can you draw and explain the block diagram from memory? Pre-Norm vs. Post-Norm?
2. **Why residual connections?**: Without them, deep Transformers cannot train. The gradient flow through skip connections is essential.
3. **Why layer norm, not batch norm?**: Batch norm depends on batch statistics, which is problematic for variable-length sequences and autoregressive generation.
4. **Position-wise FFN**: Each position is processed independently. The attention mixes information across positions; the FFN transforms it.
5. **Parameter counting**: Can you compute the number of parameters in one block? (4·d_model² for attention projections + 2·d_model·d_ff for FFN + 4·d_model for norms.)

## Common Bugs Candidates Introduce

- **Missing residual connections**: The block still "works" without residuals but trains much worse. Forgetting them is a common omission.
- **Wrong norm placement**: Applying norm after the residual (Post-Norm) vs. before (Pre-Norm) changes training dynamics. Mixing the two conventions produces incorrect results.
- **FFN applied across positions**: The FFN must process each position independently. Using a convolution or attention-like operation in the FFN would be architecturally wrong.
- **Not masking attention in decoder blocks**: Causal masking is required for autoregressive models. Without it, the model can peek at future tokens during training.
- **d_model not divisible by n_heads**: This causes a shape error in the head split. Always assert divisibility.
- **Forgetting output projection**: Without `W_O`, the concatenated heads don't mix information across heads, severely limiting expressiveness.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In the Pre-Norm Transformer block, where is layer normalization applied relative to the residual connection?", "options": ["After the residual addition, before the next sublayer", "Before the sublayer (attention or FFN), on the input to that sublayer, then the residual is added to the original input", "Only at the very end of the block, after both sublayers", "Layer norm is applied to the residual connection itself, not the sublayer input"], "correct": 1, "explanation": "In Pre-Norm, the input X is normalized before each sublayer: normed = LayerNorm(X), then the sublayer output is added back: X = X + sublayer(normed). The residual path is clean — no normalization on the skip connection — allowing gradients to flow unimpeded, which enables training of very deep Transformers."}, {"question": "Why is layer normalization preferred over batch normalization in Transformers?", "options": ["Layer norm has fewer parameters than batch norm", "Layer norm operates per-sample and per-position, so it works with variable-length sequences and does not depend on batch statistics", "Batch norm cannot be applied to the feature dimension", "Layer norm is faster to compute than batch norm"], "correct": 1, "explanation": "Batch normalization computes statistics across the batch dimension, which is problematic for variable-length sequences (different sequences have different lengths) and for autoregressive generation (batch size of 1 at inference). Layer norm normalizes across the feature dimension per sample, avoiding both issues."}, {"question": "In a Transformer block, what is the role of the position-wise feedforward network (FFN)?", "options": ["It mixes information across different token positions", "It transforms each token&#39;s features independently through two linear layers with a nonlinearity, acting as a per-token feature transformation", "It computes the attention weights between tokens", "It applies the causal mask to prevent future token access"], "correct": 1, "explanation": "The FFN applies two linear transformations with GELU activation to each token position independently — no information flows between positions in the FFN. Attention mixes information across positions; the FFN transforms the mixed representation per position. The FFN is hypothesized to store factual knowledge in its parameters."}, {"question": "Why are residual connections essential in deep Transformer architectures?", "options": ["They reduce the number of parameters in the model", "They allow gradients to flow directly through skip connections, solving the vanishing gradient problem and enabling training of 100+ layer networks", "They are required for the softmax to function correctly", "They ensure the output dimension matches the input dimension"], "correct": 1, "explanation": "Without residual connections, gradients must flow through every layer&#39;s computation during backpropagation, causing vanishing gradients in deep networks. Residual connections create a direct gradient highway through the skip path, allowing gradients to bypass complex sublayer computations and enabling training of very deep Transformers."}, {"question": "In a Transformer block, which component contains the majority of the model parameters?", "options": ["The multi-head attention projections (W_Q, W_K, W_V, W_O)", "The position-wise feedforward network (W_ff1, W_ff2)", "The layer normalization parameters (gamma, beta)", "The residual connections"], "correct": 1, "explanation": "The FFN has 2 × d_model × d_ff parameters. With d_ff = 4 × d_model, this equals 8 × d_model². The attention projections have 4 × d_model² parameters. So the FFN contains roughly twice as many parameters as attention. For d_model=512 and d_ff=2048: FFN has ~2.1M params vs attention&#39;s ~1M params."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def layer_norm(x, gamma, beta, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

def transformer_block(X, W_Q, W_K, W_V, W_O, W1, W2, b1, b2, gamma1, beta1, gamma2, beta2):
    seq_len, d_model = X.shape
    
    # Multi-head self-attention
    Q = X.dot(W_Q)
    K = X.dot(W_K)
    V = X.dot(W_V)
    
    # Scaled dot-product attention
    scores = Q.dot(K.T) / np.sqrt(d_model)
    weights = softmax(scores)
    attn_output = weights.dot(V)
    
    # Output projection
    attn_output = attn_output.dot(W_O)
    
    # Residual connection
    H1 = X + attn_output
    
    # Layer norm
    H1_norm = layer_norm(H1, gamma1, beta1)
    
    # Feedforward network
    FFN_output = gelu(H1_norm.dot(W1) + b1).dot(W2) + b2
    
    # Residual connection
    H2 = H1_norm + FFN_output
    
    # Layer norm
    H2_norm = layer_norm(H2, gamma2, beta2)
    
    return H2_norm

# Example
np.random.seed(42)
seq_len = 3
d_model = 8

# Input
X = np.random.randn(seq_len, d_model)

# Initialize weights
W_Q = np.random.randn(d_model, d_model) * 0.1
W_K = np.random.randn(d_model, d_model) * 0.1
W_V = np.random.randn(d_model, d_model) * 0.1
W_O = np.random.randn(d_model, d_model) * 0.1
W1 = np.random.randn(d_model, 4 * d_model) * 0.1
W2 = np.random.randn(4 * d_model, d_model) * 0.1
b1 = np.zeros(4 * d_model)
b2 = np.zeros(d_model)
gamma1 = np.ones(d_model)
beta1 = np.zeros(d_model)
gamma2 = np.ones(d_model)
beta2 = np.zeros(d_model)

# Forward pass
output = transformer_block(X, W_Q, W_K, W_V, W_O, W1, W2, b1, b2, gamma1, beta1, gamma2, beta2)

print('Input shape:', X.shape)
print('Output shape:', output.shape)
print('Output (first token):', np.round(output[0], 3))
print('Layer norm ensures output mean ~0, std ~1:')
print('  Mean:', np.round(np.mean(output, axis=-1), 4))
print('  Std:', np.round(np.std(output, axis=-1), 4))
"></div>

<div class="flashcard-deck" data-deck-id="transformer-block" data-cards='[{"front": "Where is layer normalization applied in the Pre-Norm Transformer block?", "back": "Before each sublayer (attention and FFN). The residual is then added to the original input, keeping the skip connection clean."}, {"front": "Why is layer normalization preferred over batch normalization in Transformers?", "back": "Layer norm operates per-sample and per-position, working with variable-length sequences without depending on batch statistics."}, {"front": "What is the role of the position-wise feedforward network (FFN)?", "back": "It transforms each token features independently through two linear layers with GELU activation. Attention mixes signals across positions; FFN transforms per position."}, {"front": "Why are residual connections essential in deep Transformer architectures?", "back": "They allow gradients to flow directly through skip connections, bypassing complex sublayer computations and enabling training of very deep networks."}, {"front": "Which component contains more parameters: attention or FFN?", "back": "The FFN has 8 x d_model^2 parameters (2 x d_model x d_ff with d_ff = 4 x d_model). Attention has 4 x d_model^2. FFN has roughly 2x the params."}, {"front": "What does GELU activation provide compared to ReLU?", "back": "GELU is a smoother activation function used in BERT and GPT. It has a non-zero gradient everywhere, unlike ReLU which is flat for negative inputs."}, {"front": "How does each position get processed in the FFN?", "back": "The FFN is applied independently per position with no mixing across positions. Each token passes through the same linear transformations independently."}]'></div>
