---
title: Implement the Attention Mechanism from Scratch
tags:
  - coding
  - implement-from-scratch
  - attention
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Implement the Attention Mechanism from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Attention Mechanisms](../../deep-learning/architectures/attention-mechanisms.md)

The attention mechanism is the core building block of the Transformer architecture. It computes a weighted sum of values, where the weights are determined by the compatibility between queries and keys. Understanding it is essential for modern NLP, vision, and multimodal models.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're reading a sentence and trying to understand the word "bank." You look around at every other word — "river," "fish," "swim" — and give each one a score for how relevant it is. Then you blend together meanings from all the words, but the ones with higher scores matter more. Attention does exactly this: every word asks "who should I pay attention to?" and the answer is a weighted mix of all the other words in the sentence.

## The Math

Given a sequence of tokens represented as a matrix **X** of shape (seq_len, d_model):

**Scaled Dot-Product Attention**:
```text
Q = X·W_Q    # queries,  shape (seq_len, d_k)
K = X·W_K    # keys,     shape (seq_len, d_k)
V = X·W_V    # values,   shape (seq_len, d_v)

Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
```

The scaling factor `1/√d_k` prevents the dot products from growing too large, which would push softmax into regions with tiny gradients.

**Multi-Head Attention**: Run h attention heads in parallel, each with its own projections, then concatenate and project:
```text
head_i = Attention(X·W_Qᵢ, X·W_Kᵢ, X·W_Vᵢ)
MultiHead(X) = Concat(head_1, ..., head_h) · W_O
```

=== "Full Implementation"

    ```python
    import numpy as np
    
    def softmax(x, axis=-1):
        """Numerically stable softmax along given axis."""
        shifted = x - np.max(x, axis=axis, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    def scaled_dot_product_attention(Q, K, V, mask=None):
        """
        Compute scaled dot-product attention.
    
        Q: (seq_len_q, d_k) -- queries
        K: (seq_len_k, d_k) -- keys
        V: (seq_len_k, d_v) -- values
        mask: optional (seq_len_q, seq_len_k) boolean mask.
              True positions are masked (set to -inf before softmax).
    
        Returns: (seq_len_q, d_v) -- attention output
                 (seq_len_q, seq_len_k) -- attention weights
        """
        d_k = Q.shape[-1]
    
        # Attention scores: how much each query attends to each key
        # (seq_len_q, d_k) @ (d_k, seq_len_k) = (seq_len_q, seq_len_k)
        scores = Q.dot(K.T) / np.sqrt(d_k)
    
        # Apply mask (for causal/padding masking)
        if mask is not None:
            scores = np.where(mask, -1e9, scores)
    
        # Softmax over the key dimension: each row sums to 1
        weights = softmax(scores, axis=-1)  # (seq_len_q, seq_len_k)
    
        # Weighted sum of values
        output = weights.dot(V)  # (seq_len_q, d_v)
    
        return output, weights
    
    
    class MultiHeadAttention:
        """
        Multi-head attention with h parallel attention heads.
    
        Each head projects Q, K, V into a lower-dimensional space (d_k = d_model/h),
        computes attention independently, then concatenates and projects.
        """
    
        def __init__(self, d_model, n_heads):
            assert d_model % n_heads == 0, \
                "d_model must be divisible by n_heads"
    
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_k = d_model // n_heads  # dimension per head
    
            # Projection matrices for Q, K, V (shared across heads conceptually,
            # but implemented as one big matrix for efficiency)
            scale = np.sqrt(2.0 / d_model)  # He-like init
            self.W_Q = np.random.randn(d_model, d_model) * scale
            self.W_K = np.random.randn(d_model, d_model) * scale
            self.W_V = np.random.randn(d_model, d_model) * scale
    
            # Output projection
            self.W_O = np.random.randn(d_model, d_model) * scale
    
            # Cache for backward pass
            self._cache = {}
    
        def _split_heads(self, X):
            """
            Reshape (seq_len, d_model) into (n_heads, seq_len, d_k).
    
            This lets each head attend independently.
            """
            seq_len = X.shape[0]
            # Reshape to (seq_len, n_heads, d_k)
            X = X.reshape(seq_len, self.n_heads, self.d_k)
            # Transpose to (n_heads, seq_len, d_k) so each "slice" is one head
            return X.transpose(1, 0, 2)
    
        def _merge_heads(self, X):
            """
            Reshape (n_heads, seq_len, d_k) back to (seq_len, d_model).
            """
            # Transpose to (seq_len, n_heads, d_k)
            X = X.transpose(1, 0, 2)
            seq_len = X.shape[0]
            # Flatten last two dimensions
            return X.reshape(seq_len, self.d_model)
    
        def forward(self, X, mask=None):
            """
            Compute multi-head attention.
    
            X: (seq_len, d_model) -- input sequence
            mask: optional (seq_len, seq_len) mask
    
            Returns: (seq_len, d_model) -- attention output
            """
            seq_len = X.shape[0]
    
            # Project inputs to Q, K, V
            Q = X.dot(self.W_Q)  # (seq_len, d_model)
            K = X.dot(self.W_K)
            V = X.dot(self.W_V)
    
            # Split into multiple heads
            Q_heads = self._split_heads(Q)  # (n_heads, seq_len, d_k)
            K_heads = self._split_heads(K)
            V_heads = self._split_heads(V)
    
            # Compute attention for each head independently
            head_outputs = []
            all_weights = []
            for i in range(self.n_heads):
                out, weights = scaled_dot_product_attention(
                    Q_heads[i], K_heads[i], V_heads[i], mask
                )
                head_outputs.append(out)
                all_weights.append(weights)
    
            # Concatenate heads: (n_heads, seq_len, d_k) -> (seq_len, d_model)
            concat = np.stack(head_outputs, axis=0)  # (n_heads, seq_len, d_k)
            concat = self._merge_heads(concat)         # (seq_len, d_model)
    
            # Final linear projection
            output = concat.dot(self.W_O)  # (seq_len, d_model)
    
            # Cache for potential backward pass
            self._cache = {
                'X': X, 'Q': Q, 'K': K, 'V': V,
                'Q_heads': Q_heads, 'K_heads': K_heads, 'V_heads': V_heads,
                'weights': all_weights, 'concat': concat
            }
    
            return output
    
    ```

=== "Step-by-Step"

    ### 1. Projection to Q, K, V

    The input `X` is projected through three learned weight matrices to produce queries, keys, and values. Intuitively: queries ask "what am I looking for?", keys say "what do I contain?", values say "what do I provide if selected?". The shapes remain `(seq_len, d_model)` at this stage.

    ### 2. Head Splitting

    `_split_heads` reshapes the `(seq_len, d_model)` matrix into `(n_heads, seq_len, d_k)` where `d_k = d_model / n_heads`. This lets each head learn different attention patterns -- one head might attend to adjacent tokens while another attends to semantically similar tokens far away.

    ```python
        def _split_heads(self, X):
            """
            Reshape (seq_len, d_model) into (n_heads, seq_len, d_k).
            This lets each head attend independently.
            """
            seq_len = X.shape[0]
            # Reshape to (seq_len, n_heads, d_k)
            X = X.reshape(seq_len, self.n_heads, self.d_k)
            # Transpose to (n_heads, seq_len, d_k) so each "slice" is one head
            return X.transpose(1, 0, 2)
    ```

    ### 3. Scaled Dot-Product Attention

    For each head:
    1. `scores = Q·Kᵀ / √d_k` computes pairwise compatibility. Shape: `(seq_len, seq_len)`.
    2. The scaling by `1/√d_k` is critical: without it, large dot products push softmax into saturation, where gradients vanish.
    3. Optional masking sets certain positions to -inf (e.g., future tokens in causal decoding).
    4. `softmax` normalizes scores to a probability distribution over keys.
    5. `weights·V` computes the weighted sum of values.

    ```python
    def scaled_dot_product_attention(Q, K, V, mask=None):
        """
        Compute scaled dot-product attention.
        Q: (seq_len_q, d_k) -- queries
        K: (seq_len_k, d_k) -- keys
        V: (seq_len_k, d_v) -- values
        mask: optional (seq_len_q, seq_len_k) boolean mask.
              True positions are masked (set to -inf before softmax).
        Returns: (seq_len_q, d_v) -- attention output
                 (seq_len_q, seq_len_k) -- attention weights
        """
        d_k = Q.shape[-1]
        # Attention scores: how much each query attends to each key
        # (seq_len_q, d_k) @ (d_k, seq_len_k) = (seq_len_q, seq_len_k)
        scores = Q.dot(K.T) / np.sqrt(d_k)
        # Apply mask (for causal/padding masking)
        if mask is not None:
            scores = np.where(mask, -1e9, scores)
        # Softmax over the key dimension: each row sums to 1
        weights = softmax(scores, axis=-1)  # (seq_len_q, seq_len_k)
        # Weighted sum of values
        output = weights.dot(V)  # (seq_len_q, d_v)
        return output, weights
    ```

    ### 4. Head Concatenation and Output Projection

    `_merge_heads` reshapes back to `(seq_len, d_model)`. The output projection `W_O` mixes information across heads, allowing the model to combine different attention patterns.

    ```python
        def _merge_heads(self, X):
            """
            Reshape (n_heads, seq_len, d_k) back to (seq_len, d_model).
            """
            # Transpose to (seq_len, n_heads, d_k)
            X = X.transpose(1, 0, 2)
            seq_len = X.shape[0]
            # Flatten last two dimensions
            return X.reshape(seq_len, self.d_model)
    ```

    ### 5. Self-Attention vs. Cross-Attention

    This implementation is self-attention (Q, K, V all come from the same X). For cross-attention (e.g., in a decoder attending to encoder output), Q comes from the decoder and K, V come from the encoder.
## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Q, K, V projection | O(seq_len · d_model²) | O(seq_len · d_model) |
| Attention scores | O(n_heads · seq_len² · d_k) | O(n_heads · seq_len²) |
| Weighted sum | O(n_heads · seq_len² · d_k) | O(seq_len · d_model) |
| Output projection | O(seq_len · d_model²) | O(seq_len · d_model) |
| **Total** | **O(seq_len² · d_model + seq_len · d_model²)** | **O(seq_len² · h + seq_len · d_model)** |

The `seq_len²` term is the bottleneck for long sequences. This is why efficient attention variants (sparse, linear, flash) exist.

## What the Interviewer Is Testing

1. **Can you explain why scaling is necessary?** Without `1/√d_k`, gradients vanish as d_k grows. This is a deep understanding check.
2. **Shape tracking through heads**: The split/merge reshape and transpose operations are where most bugs hide.
3. **Why multi-head?** Single-head attention can only learn one attention pattern. Multiple heads capture different relationships.
4. **Masking intuition**: Causal masks prevent attending to future tokens. Padding masks ignore padded positions.
5. **Connection to retrieval**: Attention is a soft dictionary lookup: query matches key, returns value.

## Common Bugs Candidates Introduce

- **Forgetting to scale**: `Q.dot(K.T)` without dividing by `sqrt(d_k)`. Works for small d_k but fails for larger models.
- **Softmax on wrong axis**: Softmax must normalize over the key dimension (axis=-1). Normalizing over the query dimension produces nonsensical weights.
- **Transpose in score computation**: `K.dot(Q.T)` gives shape `(seq_len, seq_len)` but with the wrong semantics. `Q.dot(K.T)` is correct.
- **Shape errors in split/merge**: Reshaping `(seq_len, d_model)` to `(n_heads, seq_len, d_k)` requires `d_model = n_heads * d_k`. Forgetting to check this assertion causes silent shape bugs.
- **Masking after softmax**: Masking must happen before softmax. After softmax, masked positions already have non-zero probability.
- **Using the same weights for all heads**: The projections must be different per head (or equivalently, one big matrix that gets split).

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the dot product in scaled dot-product attention divided by √d_k?", "options": ["To make the computation faster by reducing matrix dimensions", "To prevent large dot products from pushing softmax into saturation regions where gradients vanish", "To ensure the output has the same scale as the input", "To normalize the key vectors to unit length"], "correct": 1, "explanation": "As d_k grows, the dot products Q·Kᵀ grow in magnitude (variance scales with d_k). Large values push softmax into its saturation regions where gradients are extremely small, causing vanishing gradients during training. Dividing by √d_k keeps the logits in a well-behaved range."}, {"question": "What is the shape transformation that occurs during head splitting in multi-head attention?", "options": ["(seq_len, d_model) → (seq_len, n_heads, d_k) via reshape only", "(seq_len, d_model) → (n_heads, seq_len, d_k) via reshape then transpose", "(seq_len, d_model) → (d_model, n_heads, seq_len) via transpose only", "(n_heads, d_model) → (seq_len, n_heads, d_k) via reshape"], "correct": 1, "explanation": "The split reshapes (seq_len, d_model) to (seq_len, n_heads, d_k) then transposes to (n_heads, seq_len, d_k). This makes each head&#39;s slice contiguous in memory so each head can attend independently. The transpose is critical — without it, the reshape would interleave head dimensions incorrectly."}, {"question": "In scaled dot-product attention, where must masking be applied relative to softmax?", "options": ["After softmax, to zero out unwanted positions", "Before softmax, by setting masked positions to -inf so they get zero probability after softmax", "Masking is not related to softmax", "During the weighted sum of values, not during softmax"], "correct": 1, "explanation": "Masking must happen before softmax. Setting masked positions to -inf ensures softmax assigns them zero probability. If masking were applied after softmax, the masked positions would already have non-zero probability, and removing them would break the normalization (probabilities would no longer sum to 1)."}, {"question": "Why does multi-head attention use multiple parallel heads instead of a single larger attention operation?", "options": ["Multiple heads are computationally cheaper than one large head", "Each head can learn different attention patterns — one might attend to adjacent tokens while another captures long-range semantic relationships", "Multiple heads are required for the softmax to converge", "A single head cannot process sequences longer than d_model tokens"], "correct": 1, "explanation": "Multiple heads let the model attend to different types of relationships simultaneously. One head might learn positional (adjacent token) patterns while another captures semantic similarity across distant tokens. A single attention operation can only learn one weighted combination of values."}, {"question": "What is the time complexity of the attention scores computation Q·Kᵀ/√d_k for a sequence of length n with d_model dimensions?", "options": ["O(n · d_model)", "O(n² · d_model)", "O(n² · d_k) per head, so O(n² · d_model) total", "O(n · d_model²)"], "correct": 2, "explanation": "Each head computes Q·Kᵀ where Q and K are (n, d_k), producing an (n, n) matrix. This is O(n² · d_k) per head. With h heads where d_k = d_model/h, the total is O(n² · d_model). The n² term is the bottleneck for long sequences, motivating efficient attention variants."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q.dot(K.T) / np.sqrt(d_k)
    
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    
    weights = softmax(scores)
    return weights.dot(V), weights

# Example: Simple self-attention on a sequence
np.random.seed(42)
seq_len = 4
d_model = 8
n_heads = 2
d_k = d_model // n_heads

# Random input sequence
X = np.random.randn(seq_len, d_model)

# Project to Q, K, V
W_Q = np.random.randn(d_model, d_k) * 0.1
W_K = np.random.randn(d_model, d_k) * 0.1
W_V = np.random.randn(d_model, d_k) * 0.1

Q = X.dot(W_Q)
K = X.dot(W_K)
V = X.dot(W_V)

# Compute attention
output, weights = scaled_dot_product_attention(Q, K, V)

print('Input shape:', X.shape)
print('Query shape:', Q.shape)
print('Attention weights shape:', weights.shape)
print('Output shape:', output.shape)
print()
print('Attention weights (each row sums to 1):')
print(np.round(weights, 3))
print()
print('Weight sums (should be ~1.0):')
print(np.round(np.sum(weights, axis=-1), 3))
"></div>

<div class="flashcard-deck" data-deck-id="attention-mechanism" data-cards='[{"front": "Why is the dot product in attention divided by sqrt(d_k)?", "back": "To prevent large dot products from pushing softmax into saturation where gradients vanish. Variance of dot products grows with d_k."}, {"front": "What is the shape transformation during head splitting in multi-head attention?", "back": "(seq_len, d_model) is reshaped to (seq_len, n_heads, d_k) then transposed to (n_heads, seq_len, d_k) for independent head processing."}, {"front": "Where must masking be applied relative to softmax in attention?", "back": "Before softmax. Masked positions are set to -inf so softmax assigns them zero probability. Masking after softmax breaks normalization."}, {"front": "Why use multiple parallel attention heads instead of one large head?", "back": "Each head can learn different attention patterns: one might capture positional relationships while another captures semantic similarity."}, {"front": "What is the time complexity of the attention scores computation?", "back": "O(n^2 * d_model) total. Each head computes O(n^2 * d_k) and there are h heads with d_k = d_model / h."}, {"front": "What is the role of the output projection W_O in multi-head attention?", "back": "It mixes information across the concatenated heads, allowing the model to combine different attention patterns into one output."}, {"front": "What is the difference between self-attention and cross-attention?", "back": "Self-attention: Q, K, V all come from the same sequence. Cross-attention: Q comes from one sequence, K and V from another."}]'></div>
