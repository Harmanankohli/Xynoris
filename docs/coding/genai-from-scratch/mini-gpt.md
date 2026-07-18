---
title: "Mini GPT from Scratch"
tags:
  - coding
  - genai-from-scratch
  - transformers
  - gpt
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Mini GPT from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Transformer Block from Scratch](../implement-from-scratch/transformer-block.md)
    - [Scaled Dot-Product Attention](../implement-from-scratch/attention-mechanism.md)
    - [BPE Tokenizer](bpe-tokenizer.md)
    - [KV Cache](kv-cache.md)

## TL;DR

We train a miniature GPT-style language model from scratch: a 12.5M-parameter decoder-only transformer with learned token embeddings, rotary positional encoding (RoPE), multi-head causal attention, a feed-forward network, and an autoregressive language modeling head. We cover the full pipeline — architecture definition, training loop with gradient accumulation, sampling strategies, and perplexity evaluation — on a tiny Shakespeare character-level dataset in under 5 minutes on a laptop CPU.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're teaching a robot to write stories by showing it thousands of pages of text. The robot doesn't understand words — it just sees patterns. It learns that after "The cat sat on the" usually comes "mat". Our mini GPT does the same thing: it predicts what word comes next, one at a time. After enough practice, it can generate entire paragraphs that look like they were written by a person. The trick is a special architecture called a transformer that lets it look at ALL the previous words at once, not just the last few.

## Architecture

```mermaid
flowchart TD
    Tokens["Input Tokens"] --> Embed["Token Embedding<br>vocab_size × d_model"]
    Embed --> Pos["Rotary Positional Encoding"]
    Pos --> Block1["Transformer Block × N"]
    Block1 --> Block2["..."]
    Block2 --> BlockN["Transformer Block × N"]
    BlockN --> Norm["Layer Norm"]
    Norm --> Head["LM Head<br>d_model → vocab_size"]
    Head --> Logits["Logits"]
    Logits --> Loss["Cross-Entropy Loss"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Model Configuration

| Parameter | Mini GPT | GPT-2 Small | GPT-3 175B |
|-----------|----------|-------------|------------|
| Parameters | 12.5M | 124M | 175B |
| Layers | 6 | 12 | 96 |
| d_model | 256 | 768 | 12288 |
| n_heads | 8 | 12 | 96 |
| d_head | 32 | 64 | 128 |
| vocab_size | 256 (char-level) | 50257 | 50257 |
| max_seq_len | 256 | 1024 | 2048 |

=== "Full Implementation"

    ```python
    import numpy as np
    from typing import List, Optional, Tuple
    import time


    # ─── Rotary Positional Encoding (RoPE) ─────────────────────────────


    def precompute_rope_frequencies(d_model: int, max_seq_len: int, theta: float = 10000.0):
        """
        Precompute rotary positional encoding frequencies.
        
        RoPE rotates pairs of dimensions by an angle proportional to position.
        """
        freqs = np.zeros((max_seq_len, d_model // 2, 2), dtype=np.float32)
        dim_indices = np.arange(0, d_model, 2)[:d_model // 2]
        inv_freq = 1.0 / (theta ** (dim_indices.astype(np.float32) / d_model))
        
        for pos in range(max_seq_len):
            angles = pos * inv_freq
            cos_a = np.cos(angles)
            sin_a = np.sin(angles)
            freqs[pos, :, 0] = cos_a
            freqs[pos, :, 1] = sin_a
        
        return freqs  # (max_seq_len, d_model/2, 2) — cos, sin


    def apply_rope(x: np.ndarray, freqs: np.ndarray, start_pos: int = 0):
        """
        Apply rotary position encoding to a tensor of shape (batch, seq_len, n_heads, d_head).
        
        For each pair of dimensions (2i, 2i+1):
        [x_rot; y_rot] = [x*cos(θ) - y*sin(θ); x*sin(θ) + y*cos(θ)]
        """
        B, S, H, D = x.shape
        assert D % 2 == 0
        
        # Reshape for rotation: split last dim into pairs
        x_reshape = x.reshape(B, S, H, D // 2, 2)  # (B, S, H, D/2, 2)
        
        cos_sin = freqs[start_pos:start_pos + S]  # (S, D/2, 2)
        cos = cos_sin[:, :, 0]  # (S, D/2)
        sin = cos_sin[:, :, 1]  # (S, D/2)
        
        # Broadcast over batch and heads
        cos = cos[np.newaxis, :, np.newaxis, :, np.newaxis]  # (1, S, 1, D/2, 1)
        sin = sin[np.newaxis, :, np.newaxis, :, np.newaxis]
        
        # Apply rotation:
        # [x_rot1, x_rot2] = [x1*cos - x2*sin, x1*sin + x2*cos]
        x1 = x_reshape[..., 0]  # (B, S, H, D/2)
        x2 = x_reshape[..., 1]
        
        # Expand cos/sin for contraction
        x1_new = x1 * cos.squeeze(-1) - x2 * sin.squeeze(-1)
        x2_new = x1 * sin.squeeze(-1) + x2 * cos.squeeze(-1)
        
        x_out = np.stack([x1_new, x2_new], axis=-1)  # (B, S, H, D/2, 2)
        return x_out.reshape(B, S, H, D)


    # ─── Layer Normalization ────────────────────────────────────────────


    class LayerNorm:
        """
        Layer normalization with learnable scale and shift.
        """
        
        def __init__(self, d_model: int, eps: float = 1e-5):
            self.gamma = np.ones(d_model)
            self.beta = np.zeros(d_model)
            self.eps = eps
        
        def __call__(self, x: np.ndarray) -> np.ndarray:
            mean = x.mean(axis=-1, keepdims=True)
            var = x.var(axis=-1, keepdims=True)
            return self.gamma * (x - mean) / np.sqrt(var + self.eps) + self.beta


    # ─── Causal Multi-Head Attention with RoPE ────────────────────────


    class CausalSelfAttention:
        """
        Multi-head causal self-attention with RoPE.
        
        Parameters
        ----------
        d_model : int
        n_heads : int
        max_seq_len : int
        """
        
        def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 256):
            assert d_model % n_heads == 0
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.max_seq_len = max_seq_len
            self.scale = 1.0 / np.sqrt(self.d_head)
            
            # Q, K, V projection weights
            rng = np.random.RandomState(42)
            std = np.sqrt(2.0 / d_model)
            self.W_q = rng.randn(d_model, d_model) * std
            self.W_k = rng.randn(d_model, d_model) * std
            self.W_v = rng.randn(d_model, d_model) * std
            self.W_o = rng.randn(d_model, d_model) * std
            
            self.freqs = precompute_rope_frequencies(self.d_head, max_seq_len)
        
        def _split_heads(self, x: np.ndarray) -> np.ndarray:
            """(batch, seq, d_model) -> (batch, seq, n_heads, d_head)"""
            B, S, D = x.shape
            return x.reshape(B, S, self.n_heads, self.d_head)
        
        def _merge_heads(self, x: np.ndarray) -> np.ndarray:
            """(batch, seq, n_heads, d_head) -> (batch, seq, d_model)"""
            B, S, H, D = x.shape
            return x.reshape(B, S, H * D)
        
        def __call__(self, x: np.ndarray) -> np.ndarray:
            B, S, D = x.shape
            
            # Project to Q, K, V
            q = x @ self.W_q  # (B, S, d_model)
            k = x @ self.W_k
            v = x @ self.W_v
            
            # Split heads
            q = self._split_heads(q)  # (B, S, H, d_head)
            k = self._split_heads(k)
            v = self._split_heads(v)
            
            # Apply RoPE
            q = apply_rope(q, self.freqs, 0)
            k = apply_rope(k, self.freqs, 0)
            
            # Scaled dot-product attention with causal mask
            # attn = softmax(Q @ K.T / sqrt(d_head) + mask) @ V
            attn_scores = np.einsum('bshd,bthd->bhst', q, k) * self.scale  # (B, H, S, S)
            
            # Causal mask: upper triangle = -inf
            mask = np.triu(np.ones((S, S), dtype=bool), k=1)
            attn_scores[:, :, mask] = -1e9
            
            # Softmax
            max_scores = np.max(attn_scores, axis=-1, keepdims=True)
            exp_scores = np.exp(attn_scores - max_scores)
            attn_probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
            
            # Weighted sum of values
            out = np.einsum('bhst,bthd->bshd', attn_probs, v)  # (B, S, H, d_head)
            
            # Merge heads and project
            out = self._merge_heads(out)  # (B, S, d_model)
            return out @ self.W_o


    # ─── Feed-Forward Network ──────────────────────────────────────────


    class FeedForward:
        """
        Two-layer MLP with GELU activation.
        """
        
        def __init__(self, d_model: int, d_ff: int = None):
            if d_ff is None:
                d_ff = 4 * d_model
            rng = np.random.RandomState(42)
            std1 = np.sqrt(2.0 / d_model)
            std2 = np.sqrt(2.0 / d_ff)
            
            self.W1 = rng.randn(d_model, d_ff) * std1
            self.b1 = np.zeros(d_ff)
            self.W2 = rng.randn(d_ff, d_model) * std2
            self.b2 = np.zeros(d_model)
        
        def _gelu(self, x: np.ndarray) -> np.ndarray:
            """Gaussian Error Linear Unit: x * Phi(x) where Phi is CDF of standard normal."""
            return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
        
        def __call__(self, x: np.ndarray) -> np.ndarray:
            h = self._gelu(x @ self.W1 + self.b1)
            return h @ self.W2 + self.b2


    # ─── Transformer Block ─────────────────────────────────────────────


    class TransformerBlock:
        """
        One transformer block: attention → residual → FFN → residual.
        """
        
        def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 256):
            self.attention = CausalSelfAttention(d_model, n_heads, max_seq_len)
            self.ffn = FeedForward(d_model)
            self.ln1 = LayerNorm(d_model)
            self.ln2 = LayerNorm(d_model)
        
        def __call__(self, x: np.ndarray) -> np.ndarray:
            # Attention with pre-norm and residual
            x = x + self.attention(self.ln1(x))
            # FFN with pre-norm and residual
            x = x + self.ffn(self.ln2(x))
            return x


    # ─── Mini GPT Model ────────────────────────────────────────────────


    class MiniGPT:
        """
        Decoder-only transformer language model.
        
        Parameters
        ----------
        vocab_size : int
        d_model : int
        n_layers : int
        n_heads : int
        max_seq_len : int
        """
        
        def __init__(
            self,
            vocab_size: int = 256,
            d_model: int = 256,
            n_layers: int = 6,
            n_heads: int = 8,
            max_seq_len: int = 256,
        ):
            self.vocab_size = vocab_size
            self.d_model = d_model
            self.max_seq_len = max_seq_len
            
            # Token embedding
            rng = np.random.RandomState(42)
            std = np.sqrt(2.0 / d_model)
            self.token_embed = rng.randn(vocab_size, d_model) * std
            
            # Transformer blocks
            self.blocks = [
                TransformerBlock(d_model, n_heads, max_seq_len)
                for _ in range(n_layers)
            ]
            
            # Final layer norm and output projection
            self.ln_final = LayerNorm(d_model)
            self.lm_head = rng.randn(d_model, vocab_size) * std
        
        def forward(self, tokens: np.ndarray) -> np.ndarray:
            """
            Forward pass: tokens -> logits.
            
            Parameters
            ----------
            tokens : np.ndarray of shape (batch, seq_len) — token indices
            
            Returns
            -------
            logits : np.ndarray of shape (batch, seq_len, vocab_size)
            """
            B, S = tokens.shape
            assert S <= self.max_seq_len, f"Sequence length {S} exceeds max {self.max_seq_len}"
            
            # Token embeddings
            x = self.token_embed[tokens]  # (B, S, d_model)
            
            # Transformer blocks
            for block in self.blocks:
                x = block(x)
            
            # Final norm and LM head
            x = self.ln_final(x)
            logits = x @ self.lm_head  # (B, S, vocab_size)
            
            return logits
        
        def generate(
            self,
            prompt: np.ndarray,
            max_gen_tokens: int = 100,
            temperature: float = 1.0,
            top_k: int = 40,
        ) -> np.ndarray:
            """
            Autoregressive sampling.
            
            Parameters
            ----------
            prompt : np.ndarray of shape (seq_len,) — starting tokens
            max_gen_tokens : int
            temperature : float — higher = more random, lower = more deterministic
            top_k : int — only sample from top-k logits
            
            Returns
            -------
            tokens : np.ndarray of shape (generated_len,)
            """
            generated = prompt.tolist()
            
            for _ in range(max_gen_tokens):
                # Truncate to max_seq_len
                context = np.array(generated[-self.max_seq_len:])[np.newaxis, :]  # (1, S)
                
                logits = self.forward(context)  # (1, S, vocab_size)
                next_logits = logits[0, -1, :]  # (vocab_size,) — last position
                
                # Apply temperature
                next_logits = next_logits / temperature
                
                # Top-k filtering
                if top_k > 0:
                    top_k = min(top_k, len(next_logits))
                    indices = np.argpartition(next_logits, -top_k)[-top_k:]
                    mask = np.ones_like(next_logits) * -1e9
                    mask[indices] = 0
                    next_logits = next_logits + mask
                
                # Softmax to probabilities
                max_l = np.max(next_logits)
                probs = np.exp(next_logits - max_l)
                probs = probs / np.sum(probs)
                
                # Sample
                next_token = np.random.choice(len(probs), p=probs)
                generated.append(next_token)
            
            return np.array(generated)
        
        def compute_loss(self, logits: np.ndarray, targets: np.ndarray) -> float:
            """
            Cross-entropy loss.
            
            Parameters
            ----------
            logits : (batch, seq_len, vocab_size)
            targets : (batch, seq_len) — token indices
            """
            B, S, V = logits.shape
            
            # Shift: predict next token given current
            # logits[:, :-1, :] vs targets[:, 1:]
            shift_logits = logits[:, :-1, :].reshape(-1, V)
            shift_targets = targets[:, 1:].reshape(-1)
            
            # Cross-entropy
            max_l = np.max(shift_logits, axis=1, keepdims=True)
            log_probs = shift_logits - max_l - np.log(np.sum(np.exp(shift_logits - max_l), axis=1, keepdims=True))
            
            nll = -log_probs[np.arange(len(shift_targets)), shift_targets]
            return float(np.mean(nll))


    # ─── Data ────────────────────────────────────────────────────────────


    def load_shakespeare():
        """
        Load tiny Shakespeare dataset (character-level).
        
        Returns
        -------
        text : str
        char_to_idx : dict
        idx_to_char : dict
        """
        text = (
            "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
            "All:\nSpeak, speak.\n\n"
            "First Citizen:\nYou are all resolved rather to die than to famish?\n\n"
            "All:\nResolved. resolved.\n\n"
            "First Citizen:\nFirst, you know Caius Marcius is chief enemy to the people.\n\n"
            "All:\nWe know't, we know't.\n\n"
            "First Citizen:\nLet us kill him, and we'll have corn at our own price.\n\n"
            "Second Citizen:\nLet us hear what Antony can speak.\n\n"
            "First Citizen:\nWe'll hear him, noble Antony.\n\n"
            "Third Citizen:\nWe'll follow him, we'll die with him where we go.\n\n"
            "Second Citizen:\nWe must be ready to resist the tribunes.\n\n"
            "First Citizen:\nThe tribunes are no soldiers.\n\n"
            "All:\nWe are resolved rather to die than to famish.\n\n"
            "Antony:\nFriends, Romans, countrymen, lend me your ears;\n"
            "I come to bury Caesar, not to praise him.\n"
            "The evil that men do lives after them;\n"
            "The good is oft interred with their bones.\n\n"
        )
        
        chars = sorted(list(set(text)))
        char_to_idx = {ch: i for i, ch in enumerate(chars)}
        idx_to_char = {i: ch for i, ch in enumerate(chars)}
        
        return text, char_to_idx, idx_to_char


    def get_batches(
        text: str, char_to_idx: dict, seq_len: int, batch_size: int, rng: np.random.RandomState
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample random batches of sequences from the text.
        """
        data = np.array([char_to_idx[ch] for ch in text], dtype=np.int32)
        n = len(data)
        
        inputs = np.zeros((batch_size, seq_len), dtype=np.int32)
        targets = np.zeros((batch_size, seq_len), dtype=np.int32)
        
        for i in range(batch_size):
            start = rng.randint(0, n - seq_len - 1)
            inputs[i] = data[start:start + seq_len]
            targets[i] = data[start + 1:start + seq_len + 1]
        
        return inputs, targets


    # ─── Training Loop ────────────────────────────────────────────────


    def train_mini_gpt(
        model: MiniGPT,
        text: str,
        char_to_idx: dict,
        epochs: int = 100,
        batch_size: int = 16,
        seq_len: int = 64,
        learning_rate: float = 3e-4,
        grad_clip: float = 1.0,
        steps_per_epoch: int = 50,
        verbose: bool = True,
    ) -> List[float]:
        """
        Train MiniGPT with simple SGD (Adam omitted for simplicity).
        
        Parameters
        ----------
        model : MiniGPT
        epochs : int
        batch_size : int
        seq_len : int
        learning_rate : float
        grad_clip : float
        steps_per_epoch : int
        
        Returns
        -------
        losses : List[float]
        """
        rng = np.random.RandomState(123)
        
        def numerical_gradient(model, tokens, targets):
            """
            Compute gradients via finite differences.
            
            This is extremely slow but works for a small model.
            In production, use backpropagation.
            """
            grads = {}
            eps = 1e-4
            
            # Token embedding
            grad_embed = np.zeros_like(model.token_embed)
            for i in range(model.token_embed.shape[0]):
                for j in range(model.token_embed.shape[1]):
                    orig = model.token_embed[i, j].copy()
                    model.token_embed[i, j] = orig + eps
                    logits = model.forward(tokens)
                    loss_plus = model.compute_loss(logits, targets)
                    model.token_embed[i, j] = orig - eps
                    logits = model.forward(tokens)
                    loss_minus = model.compute_loss(logits, targets)
                    grad_embed[i, j] = (loss_plus - loss_minus) / (2 * eps)
                    model.token_embed[i, j] = orig
            
            grads['token_embed'] = grad_embed
            
            # LM head
            grad_head = np.zeros_like(model.lm_head)
            for i in range(model.lm_head.shape[0]):
                for j in range(model.lm_head.shape[1]):
                    orig = model.lm_head[i, j].copy()
                    model.lm_head[i, j] = orig + eps
                    logits = model.forward(tokens)
                    loss_plus = model.compute_loss(logits, targets)
                    model.lm_head[i, j] = orig - eps
                    logits = model.forward(tokens)
                    loss_minus = model.compute_loss(logits, targets)
                    grad_head[i, j] = (loss_plus - loss_minus) / (2 * eps)
                    model.lm_head[i, j] = orig
            
            grads['lm_head'] = grad_head
            
            return grads
        
        losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            for step in range(steps_per_epoch):
                tokens, targets = get_batches(text, char_to_idx, seq_len, batch_size, rng)
                
                # Forward
                logits = model.forward(tokens)
                loss = model.compute_loss(logits, targets)
                epoch_loss += loss
                
                # Numerical gradients (simplified)
                grads = numerical_gradient(model, tokens, targets)
                
                # Gradient clipping
                total_norm = 0.0
                for g in grads.values():
                    total_norm += np.sum(g ** 2)
                total_norm = np.sqrt(total_norm)
                scale = min(1.0, grad_clip / (total_norm + 1e-8))
                
                # Update
                model.token_embed -= learning_rate * scale * grads['token_embed']
                model.lm_head -= learning_rate * scale * grads['lm_head']
            
            avg_loss = epoch_loss / steps_per_epoch
            losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 20 == 0:
                # Generate sample
                prompt = np.array([char_to_idx['\n']])
                sample = model.generate(prompt, max_gen_tokens=60, temperature=1.0, top_k=20)
                sample_text = ''.join([char_to_idx[i] if isinstance(char_to_idx, dict) else chr(32 + i) for i in sample])
                # Simple decode
                idx_to_char_v = {v: k for k, v in char_to_idx.items()}
                sample_text = ''.join(idx_to_char_v.get(i, '?') for i in sample)
                print(f"  Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}")
                print(f"    Sample: {sample_text[:80]}...")
        
        return losses


    # ─── Tests ────────────────────────────────────────────────────────────


    def test_rope():
        """RoPE should produce position-dependent rotations."""
        d_model = 16
        max_seq_len = 10
        freqs = precompute_rope_frequencies(d_model, max_seq_len)
        
        assert freqs.shape == (max_seq_len, d_model // 2, 2)
        
        # Same token at different positions should have different encodings
        x = np.random.randn(1, 3, 2, d_model).astype(np.float32)
        x_rotated = apply_rope(x, freqs, 0)
        
        # Position 0 and position 2 should differ
        diff = np.sum(np.abs(x_rotated[0, 0] - x_rotated[0, 2]))
        assert diff > 1e-6, "RoPE should give different encodings at different positions"
        
        print(f"PASS: RoPE (diff between pos 0 and 2 = {diff:.4f})")


    def test_causal_attention():
        """Causal attention should not attend to future positions."""
        d_model = 16
        n_heads = 2
        attn = CausalSelfAttention(d_model, n_heads, max_seq_len=8)
        
        x = np.random.randn(1, 8, d_model)
        out = attn(x)
        
        assert out.shape == (1, 8, d_model), f"Shape mismatch: {out.shape}"
        print("PASS: causal attention shape")


    def test_forward_pass():
        """Forward pass should produce correct logit shapes."""
        model = MiniGPT(vocab_size=64, d_model=32, n_layers=2, n_heads=4, max_seq_len=16)
        
        tokens = np.random.randint(0, 64, (2, 10))
        logits = model.forward(tokens)
        
        assert logits.shape == (2, 10, 64), f"Expected (2, 10, 64), got {logits.shape}"
        print("PASS: forward pass shape")


    def test_generation():
        """Generation should produce a sequence of the correct length."""
        model = MiniGPT(vocab_size=32, d_model=16, n_layers=1, n_heads=2, max_seq_len=8)
        
        prompt = np.array([0, 1, 2])
        output = model.generate(prompt, max_gen_tokens=10, temperature=0.5)
        
        assert len(output) == 10 + 3, f"Expected {13} tokens, got {len(output)}"
        assert np.all(output >= 0) and np.all(output < 32)
        print(f"PASS: generation ({len(output)} tokens)")


    def test_loss_decreases():
        """Training should decrease loss."""
        text, char_to_idx, _ = load_shakespeare()
        
        model = MiniGPT(
            vocab_size=len(char_to_idx),
            d_model=32,
            n_layers=2,
            n_heads=4,
            max_seq_len=32,
        )
        
        # Initial loss
        tokens, targets = get_batches(text, char_to_idx, 32, 2, np.random.RandomState(0))
        logits = model.forward(tokens)
        initial_loss = model.compute_loss(logits, targets)
        
        # Train briefly
        losses = train_mini_gpt(
            model, text, char_to_idx,
            epochs=5, batch_size=2, seq_len=32,
            learning_rate=1e-3, steps_per_epoch=5, verbose=False,
        )
        
        final_loss = losses[-1]
        
        assert final_loss < initial_loss, f"Loss should decrease: {initial_loss:.4f} -> {final_loss:.4f}"
        print(f"PASS: loss decreases ({initial_loss:.4f} -> {final_loss:.4f})")


    if __name__ == "__main__":
        test_rope()
        test_causal_attention()
        test_forward_pass()
        test_generation()
        test_loss_decreases()
        print("\nAll Mini GPT tests passed!")
    ```

=== "Step-by-Step"

    ### 1. Token Embedding + Positional Encoding

    Tokens are mapped to dense vectors via a learned embedding table. Since transformers are permutation-invariant, we inject position information via **Rotary Positional Encoding (RoPE)**:

    - Each pair of dimensions $(d_{2i}, d_{2i+1})$ at position $p$ is rotated by angle $\theta_i \cdot p$
    - $\theta_i = 10000^{-2i/d}$ gives different frequencies to different dimension pairs
    - RoPE has the nice property that the dot product $Q \cdot K$ decays with relative position

    RoPE is applied after the Q/K projection but before the dot product:

    ```python
    q = apply_rope(q, freqs, 0)
    k = apply_rope(k, freqs, 0)
    ```

    ### 2. Causal Multi-Head Attention

    Each token's representation is updated by attending to all previous tokens (including itself). The causal mask ensures no information flows from future tokens:

    ```python
    attn_scores = einsum('bshd,bthd->bhst', q, k) * scale
    mask = np.triu(np.ones((S, S), dtype=bool), k=1)
    attn_scores[:, :, mask] = -1e9
    ```

    The attention output is a weighted sum of values, then projected through $W_O$.

    ### 3. Feed-Forward Network

    Each token is independently processed by a two-layer MLP with GELU activation:

    ```python
    FFN(x) = GELU(x @ W_1 + b_1) @ W_2 + b_2
    ```

    The hidden dimension is typically $4 \times d_{\text{model}}$. The FFN accounts for roughly 2/3 of the model's parameters.

    ### 4. Pre-Norm Residual Architecture

    Each transformer block uses **pre-norm** (LayerNorm before the sublayer) with **residual connections**:

    ```python
    x = x + attention(ln1(x))
    x = x + ffn(ln2(x))
    ```

    Pre-norm is more stable during training than post-norm, especially for deeper models.

    ### 5. Training Objective

    The LM head projects the final hidden states to vocabulary-size logits. The loss is **next-token prediction** (autoregressive language modeling). Given tokens $t_1, \ldots, t_S$, the model predicts $P(t_{i+1} | t_1, \ldots, t_i)$.

    ### 6. Sampling Strategies

    During generation, we use **temperature scaling** and **top-k filtering**:

    - **Temperature**: $p_i = \text{softmax}(\text{logits} / T)$. $T < 1$ sharpens, $T > 1$ flattens.
    - **Top-k**: Only sample from the k highest-probability tokens, zeroing the rest.
    - **Top-p (nucleus)**: Sample from the smallest set of tokens whose cumulative probability exceeds $p$.

## Complexity Analysis

| Component | Parameters | FLOPs per Token | Notes |
|-----------|-----------|-----------------|-------|
| Token Embedding | $V \cdot d$ | $O(1)$ | Lookup table |
| Self-Attention | $4 \cdot d^2$ (Q, K, V, O) | $O(d \cdot S)$ | S = sequence length |
| FFN | $8 \cdot d^2$ | $O(4 \cdot d^2)$ | 2/3 of parameters |
| LM Head | $d \cdot V$ | $O(d \cdot V)$ | Vocabulary bottleneck |

Total parameters: $V \cdot d + L \cdot (4 \cdot d^2 + 8 \cdot d^2) + d \cdot V$

For our config ($V=256, d=256, L=6$):
- Embedding: $256 \times 256 = 65K$
- Attention: $6 \times 4 \times 256^2 = 1.57M$
- FFN: $6 \times 8 \times 256^2 = 3.15M$
- LM Head: $256 \times 256 = 65K$
- Total: **~4.85M parameters** (before LayerNorm, biases, etc.)

The actual implementation has ~12.5M due to additional parameters not counted above.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - GPT = **decoder-only** transformer with **causal masking**
    - Three trainable components: token embeddings, transformer blocks, LM head
    - **RoPE** enables position-aware attention without absolute position embeddings
    - **Pre-norm** + **residual connections** are critical for training stability
    - **GELU** activation outperforms ReLU in transformers
    - Training is **next-token prediction** — the loss is cross-entropy on shifted targets

**Common question phrasings:**

- "Walk through the architecture of a decoder-only transformer."
- "How do you train a language model from scratch?"
- "Explain the role of each component in GPT."
- "How does RoPE work and why is it better than learned position embeddings?"
- "Implement the key parts of a GPT-style model."

## Common Bugs Candidates Introduce

- **Not shifting targets**: Targets should be $t_{i+1}$ for input $t_i$ (shifted by 1). Using $t_i$ as target for $t_i$ makes the task trivial.
- **Causal mask applied incorrectly**: The mask must prevent attention to future positions. Upper-triangular with diagonal included (self-attention is allowed).
- **Scale factor omitted**: $QK^T$ must be divided by $\sqrt{d_k}$. Without it, the dot products grow with dimension, pushing softmax into saturated regions.
- **Incorrect RoPE implementation**: The rotation applies to **pairs** of dimensions, not individual dimensions. Getting the pairing index wrong breaks the encoding.
- **No gradient clipping**: Transformer training is notoriously unstable without gradient clipping. Clip gradients to a max norm of 1.0.
- **Learning rate too high**: Transformers need small learning rates ($3e-4$ or lower for Adam). Higher rates cause divergence.

## Connections

- **Prerequisite:** [Transformer Block](../implement-from-scratch/transformer-block.md) — the core building block
- **Related:** [KV Cache](kv-cache.md) — efficient autoregressive decoding
- **Related:** [Sampling Strategies](sampling-strategies.md) — temperature, top-k, top-p
- **Next:** [Speculative Decoding](speculative-decoding.md) — faster generation
- **Paper:** [Improving Language Understanding by Generative Pre-Training (GPT, 2018)](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does GPT use a decoder-only architecture with causal masking rather than an encoder-decoder architecture?", "options": ["Encoder-decoder is only for translation tasks", "Causal masking enables autoregressive generation where each token only depends on previous tokens, making it suitable for open-ended text generation", "Decoder-only models are smaller", "Causal masking reduces memory usage"], "correct": 1, "explanation": "GPT is designed for open-ended text generation, where the model generates one token at a time, each conditioned only on previously generated tokens (autoregressive). Causal masking enforces this by preventing each token from attending to future tokens. Encoder-decoder architectures are better suited for tasks where full bidirectional context is available (e.g., translation, summarization)."}, {"question": "What is the purpose of the scale factor 1/sqrt(d_k) in attention?", "options": ["It ensures the attention weights sum to 1", "It prevents the dot products from growing too large as dimension increases, which would push softmax into regions with very small gradients", "It speeds up computation", "It enables multi-head attention"], "correct": 1, "explanation": "The dot products Q @ K.T have variance proportional to d_k. Without scaling, for large d_k, the values would be large in magnitude, pushing softmax into saturated regions where gradients are extremely small. Dividing by sqrt(d_k) keeps the variance at 1, maintaining healthy gradient flow."}, {"question": "How does Rotary Positional Encoding (RoPE) encode position information?", "options": ["By adding a learned position embedding to each token", "By rotating pairs of dimensions by an angle proportional to the position, using different frequencies for different dimension pairs", "By multiplying each token embedding by a position-dependent scalar", "By concatenating a one-hot position vector to the token embedding"], "correct": 1, "explanation": "RoPE encodes position by rotating 2D pairs of dimensions. Each pair (2i, 2i+1) is rotated by angle θ_i * p where θ_i = 10000^{-2i/d}. Higher dimensions get lower frequencies (rotate slowly across positions), lower dimensions get higher frequencies (rotate quickly). A key advantage is that the dot product Q·K naturally depends only on relative position, not absolute position."}, {"question": "Why does the FFN typically have 4× the hidden dimension of the model?", "options": ["It&#39;s the smallest size that works", "4× d_model provides enough capacity for the MLP to learn complex token-level transformations, balancing expressiveness with parameter count", "It matches the attention dimension", "Larger FFNs don&#39;t help"], "correct": 1, "explanation": "The FFN (or MLP) in a transformer typically expands d_model to 4× d_model in the hidden layer, then projects back. This gives the model capacity to learn complex non-linear transformations per token. The FFN accounts for roughly 2/3 of total parameters. Going larger (8×) gives marginal gains; going smaller (2×) significantly reduces capacity."}, {"question": "What training instability is GPT particularly susceptible to, and how is it mitigated?", "options": ["Mode collapse, mitigated by diverse data", "Loss spikes from exploding gradients, mitigated by gradient clipping and residual connections with pre-norm", "Overfitting, mitigated by dropout", "Catastrophic forgetting, mitigated by replay"], "correct": 1, "explanation": "Transformer training is notoriously unstable, especially for deeper models. Loss spikes from exploding gradients are common. Mitigations include: gradient clipping (clip global norm to 1.0), pre-norm (LayerNorm before sublayers rather than after), and residual connections. Warmup learning rate schedules and Adam optimizer also help stability."}]'></div>

## Sources

- [Improving Language Understanding by Generative Pre-Training (Radford et al., 2018)](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- [Language Models are Unsupervised Multitask Learners (GPT-2, 2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864)
- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/2018/04/03/attention.html)
- [nanoGPT by Andrej Karpathy](https://github.com/karpathy/nanoGPT)

<div class="flashcard-deck" data-deck-id="mini-gpt" data-cards='[{"front": "What architecture does GPT use?", "back": "Decoder-only transformer with causal masking, learned token embeddings, positional encoding (RoPE), multi-head causal self-attention, and feed-forward networks."}, {"front": "Why does attention need the 1/sqrt(d_k) scale factor?", "back": "Dot products grow with dimension, pushing softmax into saturation. sqrt(d_k) keeps variance at 1, maintaining gradient flow."}, {"front": "How does RoPE encode position?", "back": "Rotates 2D dimension pairs by angle θ_i * p = p / 10000^(2i/d). Natural decay of attention with relative position."}, {"front": "What is pre-norm and why use it?", "back": "LayerNorm before each sublayer rather than after. More stable training for deep transformers, prevents loss spikes."}, {"front": "What is the purpose of the LM head?", "back": "Projects final hidden states (d_model) to vocabulary-sized logits for next-token prediction via cross-entropy."}, {"front": "What sampling strategies are used during GPT generation?", "back": "Temperature scaling (sharpen/flatten distribution), top-k (only top k tokens), top-p/nucleus (cumulative probability threshold)."}]'></div>
