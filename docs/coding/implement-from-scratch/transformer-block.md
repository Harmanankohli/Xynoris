# Implement a Transformer Block from Scratch

The Transformer block is the core repeatable unit of the Transformer architecture. It combines multi-head self-attention with a position-wise feedforward network, using residual connections and layer normalization. Every modern LLM (GPT, BERT, LLaMA) is built by stacking these blocks.

## Architecture

```
Input X
   |
   ├──→ LayerNorm → MultiHeadAttention → + (residual) → H₁
   |
   ├──→ LayerNorm → FeedForward → + (residual) → H₂
   |
Output H₂
```

This is the "Pre-Norm" variant (normalize before attention/FFN), which trains more stably than the original "Post-Norm" from "Attention Is All You Need."

## Implementation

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

## Step-by-Step Walkthrough

### 1. Layer Normalization
`layer_norm` normalizes each token's feature vector to have zero mean and unit variance, then applies learnable scale (gamma) and shift (beta). Unlike batch normalization, it operates per-sample and per-position, making it compatible with variable-length sequences. The `eps=1e-5` prevents division by zero.

### 2. Multi-Head Attention
Inside the block, attention follows the same mechanics as the standalone attention implementation. The key difference: in a block, this is self-attention where Q, K, V all come from the same (normalized) input. The block calls `_attention` which handles projection, head splitting, attention, head merging, and output projection.

### 3. First Residual Connection
`X = X + attn_out` adds the attention output back to the input. Residual connections solve the vanishing gradient problem in deep networks: gradients can flow directly through the skip connection, bypassing the attention computation. This allows training Transformers with 100+ layers.

### 4. Feedforward Network
`_feedforward` applies two linear transformations with a GELU activation in between. It expands from d_model to d_ff (typically 4x), applies nonlinearity, then compresses back. This is applied position-wise: each token is processed independently, so the FFN can be seen as a per-token feature transformation.

The FFN is where most of the model's parameters live (2 * d_model * d_ff vs. 4 * d_model² for attention). It's hypothesized to store factual knowledge.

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
