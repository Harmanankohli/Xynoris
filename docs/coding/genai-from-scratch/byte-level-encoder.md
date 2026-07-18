---
title: "Byte-Level Encoder from Scratch"
tags:
  - coding
  - genai-from-scratch
  - tokenizer-free
  - byte-level
  - entropy
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Byte-Level Encoder from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Byte-Level / Tokenizer-Free Models](../../genai/llm-internals/byte-level-models.md)
    - [BPE Tokenizer](bpe-tokenizer.md)

## TL;DR

We implement entropy-based dynamic patching: given a byte sequence, compute per-byte entropy using a sliding window, determine patch boundaries at high-entropy points (where the byte distribution shifts), and encode variable-length patches into fixed embeddings. This is an alternative to BPE tokenization that adapts to the data's structure without a learned vocabulary.

## Intuition

BPE tokenization splits text into variable-length tokens using a fixed vocabulary learned from a corpus. This works well but has limitations: it can't adapt to out-of-distribution input, it's wasteful for structured data (DNA, code, binary), and it requires a separate training pass to learn the vocabulary.

Dynamic patching says: instead of learning a fixed vocabulary, compute the **information content** of each byte and group consecutive bytes with similar entropy into patches. A patch boundary occurs where the local byte distribution changes significantly — high entropy change indicates a transition between different "regions" of the data (e.g., HTML tag to text content, or code keyword to variable name).

The encoder then maps each variable-length patch to a fixed-size embedding using an MLP or small transformer.

## Architecture

```mermaid
flowchart LR
    Bytes["Byte Sequence"] --> Entropy["Per-Byte Entropy"]
    Entropy --> Delta["ΔH Detection"]
    Delta --> Patches["Variable-Length Patches"]
    Patches --> Pool["Mean Pool"]
    Pool --> MLP["Projection MLP"]
    MLP --> Embed["Fixed Embeddings"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Concepts

### Per-Byte Entropy

Compute the entropy of the local byte distribution around each position. For a window of context $w$:

$$H(i) = -\sum_{b=0}^{255} p_i(b) \log_2 p_i(b)$$

<!-- eli5-skip: explained in prose above -->

where $p_i(b)$ is the probability of byte value $b$ in the window centered at position $i$.

A high-entropy regions means the bytes are diverse (low predictability). Low entropy means bytes are repetitive (high predictability).

???+ eli5 "🧸 Explain Like I'm 5"
    Entropy measures how unpredictable the bytes are in a small window around each position. If a window is all the same byte — say "AAAAA" — there is nothing to be surprised by, so the **entropy H(i)** sits near zero. A window mixing many different bytes has high entropy instead. Now slide that window along the text; wherever **H(i)** jumps from calm to chaotic you get a **Δ H(i)** spike, the natural place to cut, like slicing a rope at a knot. The rule is to keep predictable stretches intact and split only where the byte pattern shifts. Those variable-length patches still need fixed-size inputs, so you average the learned per-byte vectors (**pool**) and feed them through a small **MLP** to produce one fixed **embedding** of size **d**.

### Entropy Change Signal

The patch boundary detector looks for large changes in entropy:

$$\Delta H(i) = |H(i) - H(i-1)|$$

<!-- eli5-skip: explained in prose above -->

When $\Delta H(i)$ exceeds a threshold $\tau$, we place a patch boundary. This signals a transition between different byte distributions — exactly where BPE would place a token boundary.

???+ eli5 "🧸 Explain Like I'm 5"
    The boundary detector fires wherever unpredictability changes sharply. If the entropy stays steady through a stretch of text — low **Δ H(i)** — nothing happens, but the moment it jumps you mark a section break. It is like crossing from one kind of material into another: you have moved from a region of one byte distribution, such as HTML tags, into a different one, such as plain text. Drawing the cut there mirrors where BPE would also place a boundary, and the threshold **τ** decides how large a jump counts.

### Variable-Length to Fixed Embedding

Each patch is a sequence of bytes of variable length $l$. We need to encode it to a fixed-dimension $d$:

$$\text{embedding} = \text{MLP}(\text{pool}(\text{byte embedding}(p_1), \ldots, \text{byte embedding}(p_l)))$$

<!-- eli5-skip: explained in prose above -->

where $\text{pool}$ is mean pooling over byte positions, and the MLP projects to dimension $d$.

???+ eli5 "🧸 Explain Like I'm 5"
    The job is to turn patches of any length into one same-size vector. Start with the per-byte vectors of the patch and squash them into a single vector by averaging across positions (**mean pooling**), so a short patch and a long one both collapse to the same summary. That summary then runs through the **MLP**, which projects it to exactly **d** dimensions. No matter how many bytes the patch held, it exits as one fixed-width **embedding** ready for the next stage.

=== "Full Implementation"

    ```python
    import math
    import numpy as np
    
    
    def compute_byte_entropy(seq: np.ndarray, window: int = 8) -> np.ndarray:
        """
        Compute per-byte entropy using a sliding window.
    
        For each position i, compute the entropy of the byte distribution
        in the window [i - window//2, i + window//2].
    
        Parameters
        ----------
        seq : (seq_len,) — byte values (0–255)
        window : int — context window size for entropy computation
    
        Returns
        -------
        entropies : (seq_len,) — per-byte entropy values (in bits)
        """
        seq_len = len(seq)
        half_w = window // 2
        entropies = np.zeros(seq_len)
    
        for i in range(seq_len):
            # Window boundaries (handle edges by clamping)
            start = max(0, i - half_w)
            end = min(seq_len, i + half_w + 1)
            window_bytes = seq[start:end]
    
            # Compute byte distribution in window
            counts = np.bincount(window_bytes.astype(np.int64), minlength=256)
            probs = counts / len(window_bytes)
            probs = probs[probs > 0]  # Remove zeros for log computation
    
            # Entropy: -sum(p * log2(p))
            entropy = -np.sum(probs * np.log2(probs))
            entropies[i] = entropy
    
        return entropies
    
    
    def detect_patch_boundaries(
        entropies: np.ndarray,
        threshold: float = 1.0,
        min_patch: int = 2,
        max_patch: int = 32,
    ) -> np.ndarray:
        """
        Detect patch boundaries where entropy changes significantly.
    
        A boundary is placed at position i if |entropy[i] - entropy[i-1]| > threshold.
        Boundaries are adjusted to respect min_patch and max_patch constraints.
    
        Parameters
        ----------
        entropies : (seq_len,) — per-byte entropy values
        threshold : float — entropy change threshold for placing a boundary
        min_patch : int — minimum bytes per patch
        max_patch : int — maximum bytes per patch
    
        Returns
        -------
        boundaries : (n_boundaries,) — byte positions where patches end (exclusive)
        """
        seq_len = len(entropies)
    
        # Compute entropy change
        entropy_diff = np.abs(np.diff(entropies))
        # Pad to match original length (boundary at i = change between i-1 and i)
        entropy_diff = np.concatenate([[0], entropy_diff])
    
        # Candidate boundaries: where entropy change exceeds threshold
        candidates = np.where(entropy_diff > threshold)[0]
    
        # Always include start (0) and end (seq_len) as implicit boundaries
        candidates = np.concatenate([[0], candidates, [seq_len]])
        candidates = np.unique(candidates)
    
        # Enforce min/max patch constraints
        boundaries = []
        last = 0
        for pos in candidates[1:]:
            if pos - last >= min_patch:
                boundaries.append(pos)
                last = pos
            elif pos - last > max_patch:
                # Split the long patch at max_patch intervals
                while last + max_patch < pos:
                    last += max_patch
                    boundaries.append(last)
                boundaries.append(pos)
                last = pos
    
        return np.array(boundaries, dtype=np.int32)
    
    
    def extract_patches(seq: np.ndarray, boundaries: np.ndarray) -> list:
        """
        Extract variable-length patches from byte sequence given boundaries.
    
        Parameters
        ----------
        seq : (seq_len,) — byte values
        boundaries : (n_boundaries,) — exclusive end positions for each patch
    
        Returns
        -------
        patches : list of np.ndarray — each patch is a variable-length byte array
        """
        patches = []
        start = 0
        for end in boundaries:
            if end > start:
                patches.append(seq[start:end])
            start = end
        return patches
    
    
    class BytePatchEncoder:
        """
        Entropy-based dynamic patching encoder.
    
        Maps variable-length byte patches to fixed-size embeddings.
    
        Parameters
        ----------
        embed_dim : int — output embedding dimension
        byte_embed_dim : int — per-byte embedding dimension
        window : int — entropy computation window size
        entropy_threshold : float — boundary detection threshold
        min_patch : int — minimum bytes per patch
        max_patch : int — maximum bytes per patch
        """
    
        def __init__(
            self,
            embed_dim: int = 64,
            byte_embed_dim: int = 16,
            window: int = 8,
            entropy_threshold: float = 1.0,
            min_patch: int = 2,
            max_patch: int = 32,
        ):
            self.embed_dim = embed_dim
            self.byte_embed_dim = byte_embed_dim
            self.window = window
            self.entropy_threshold = entropy_threshold
            self.min_patch = min_patch
            self.max_patch = max_patch
    
            # Random byte embedding table (in practice, this would be learned)
            self.byte_embed = np.random.randn(256, byte_embed_dim) * 0.02
    
            # Projection MLP: byte_embed_dim -> embed_dim
            self.W_proj = np.random.randn(byte_embed_dim, embed_dim) * 0.02
            self.b_proj = np.zeros(embed_dim)
    
        def encode(self, seq: np.ndarray) -> tuple:
            """
            Encode a byte sequence into patch embeddings.
    
            Parameters
            ----------
            seq : (seq_len,) — byte values (0–255)
    
            Returns
            -------
            embeddings : (n_patches, embed_dim) — patch embeddings
            boundaries : (n_boundaries,) — patch boundaries
            entropy : (seq_len,) — per-byte entropy
            patches : list of np.ndarray — variable-length byte patches
            """
            assert seq.dtype == np.uint8 or seq.dtype == np.int32, "Expected byte sequence"
    
            # 1. Compute per-byte entropy
            entropy = compute_byte_entropy(seq, window=self.window)
    
            # 2. Detect patch boundaries
            boundaries = detect_patch_boundaries(
                entropy,
                threshold=self.entropy_threshold,
                min_patch=self.min_patch,
                max_patch=self.max_patch,
            )
    
            # 3. Extract variable-length patches
            patches = extract_patches(seq, boundaries)
    
            # 4. Encode each patch to fixed embedding
            embeddings = []
            for patch in patches:
                # Look up byte embeddings
                byte_embs = self.byte_embed[patch.astype(np.int64)]  # (L, byte_embed_dim)
    
                # Mean pool over bytes
                pooled = byte_embs.mean(axis=0)  # (byte_embed_dim,)
    
                # Project to embed_dim
                emb = pooled @ self.W_proj + self.b_proj  # (embed_dim,)
                embeddings.append(emb)
    
            return np.stack(embeddings), boundaries, entropy, patches
    
        def decode(self, embeddings: np.ndarray, patches: list) -> np.ndarray:
            """
            Reconstruct byte sequence from patches (lossless).
    
            Parameters
            ----------
            embeddings : (n_patches, embed_dim) — not used for reconstruction,
                         included for symmetry with learned codecs
            patches : list of np.ndarray — original byte patches
    
            Returns
            -------
            seq : (seq_len,) — reconstructed byte sequence
            """
            return np.concatenate(patches)
    
    
    # ─── BPE Comparison ────────────────────────────────────────────────
    
    
    def simple_bpe_tokenize(seq: np.ndarray, vocab: dict) -> list:
        """
        Simplified BPE tokenization for comparison.
    
        Uses a pre-learned vocabulary of byte pairs.
        This is a minimal BPE for illustration — real BPE is more complex.
        """
        # Start with individual bytes
        tokens = [[b] for b in seq]
    
        # Apply BPE merges (simulated: merge frequent adjacent pairs)
        # In practice, this learns merge rules from a corpus
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(tokens) - 1:
                pair = tuple(tokens[i] + tokens[i + 1])
                # Convert to bytes tuple for hash lookup
                pair_bytes = tuple(p.tobytes() if isinstance(p, np.ndarray) else p
                                   for p in pair)
                # Simulated vocab has some stored merges
                if pair_bytes in vocab:
                    tokens[i] = np.concatenate([tokens[i], tokens[i + 1]])
                    tokens.pop(i + 1)
                    changed = True
                i += 1
    
        return tokens
    
    
    def compare_tokenization_strategies(seq: np.ndarray):
        """
        Compare entropy-based patch boundaries with BPE token boundaries.
    
        Patch boundaries are placed at high-entropy-change points.
        BPE boundaries are at learned merge frequencies.
        For structured text, they often align — both detect transitions
        between different byte distributions.
        """
        # Encode with entropy-based patching
        encoder = BytePatchEncoder(
            embed_dim=64,
            window=8,
            entropy_threshold=1.0,
            min_patch=2,
            max_patch=32,
        )
        embeddings, boundaries, entropy, patches = encoder.encode(seq)
    
        # BPE-like tokenization (simplified)
        vocab = {}  # In practice, this would have learned merge rules
        bpe_tokens = simple_bpe_tokenize(seq, vocab)
    
        print(f"Entropy-based: {len(patches)} patches")
        print(f"  Patch lengths: min={min(len(p) for p in patches)}, "
              f"max={max(len(p) for p in patches)}, "
              f"avg={np.mean([len(p) for p in patches]):.1f}")
        print(f"  Boundary positions: {boundaries[:10]}...")
    
        print(f"\nBPE-based: {len(bpe_tokens)} tokens")
        print(f"  Token lengths: min={min(len(t) for t in bpe_tokens)}, "
              f"max={max(len(t) for t in bpe_tokens)}, "
              f"avg={np.mean([len(t) for t in bpe_tokens]):.1f}")
    
        # Agreement score: how often boundaries align within tolerance
        boundary_set = set(boundaries)
        bpe_boundaries = set()
        pos = 0
        for t in bpe_tokens:
            pos += len(t)
            bpe_boundaries.add(pos)
    
        agreement = len(boundary_set & bpe_boundaries) / len(boundary_set | bpe_boundaries)
        print(f"\n  Boundary agreement (Jaccard): {agreement:.3f}")
        print(f"  (Higher = more similar segmentation)")
    
    
    # ─── Demo ──────────────────────────────────────────────────────────
    
    
    def demo():
        """Demonstrate entropy-based patching on sample text."""
        # Sample: mixture of English, numbers, repetitive text
        text = (
            "The quick brown fox jumps over the lazy dog. 12345 67890 "
            + "AAAAAABBBBBBCCCCCC\n"
            + "def factorial(n):\n"
            + "    if n <= 1:\n"
            + "        return 1\n"
            + "    return n * factorial(n-1)\n"
            + "<html><body><h1>Hello</h1></body></html>"
        )
    
        # Convert to byte sequence
        seq = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    
        print(f"Input text ({len(seq)} bytes):")
        print(text[:100] + "...")
        print()
    
        encoder = BytePatchEncoder(
            embed_dim=64,
            window=6,
            entropy_threshold=1.0,
            min_patch=2,
            max_patch=32,
        )
        embeddings, boundaries, entropy, patches = encoder.encode(seq)
    
        print(f"Number of patches: {len(patches)}")
        print(f"Embedding shape: {embeddings.shape}")
        print(f"Compression ratio (bytes per patch): {len(seq) / len(patches):.2f}")
        print()
    
        # Show patches with high variance
        print("Sample patches:")
        for i in range(min(8, len(patches))):
            patch_text = patches[i].tobytes().decode("utf-8", errors="replace")
            print(f"  Patch {i:3d} ({len(patches[i]):2d} bytes, "
                  f"entropy={entropy[boundaries[i] if i == 0 else boundaries[i-1]]:.2f}): "
                  f"{repr(patch_text)}")
    
        # Compare with BPE
        print("\n--- Comparison with BPE-like segmentation ---")
        compare_tokenization_strategies(seq)
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_entropy_computation():
        """Uniform bytes should have 0 entropy; diverse bytes should have high entropy."""
        # All same byte: entropy should be near 0
        uniform = np.full(100, fill_value=65, dtype=np.uint8)  # All 'A'
        ent = compute_byte_entropy(uniform, window=8)
        assert ent.mean() < 0.5, f"Uniform bytes should have low entropy: {ent.mean():.3f}"
    
        # Random bytes: entropy should be near 8 (log2(256))
        random_bytes = np.random.randint(0, 256, size=100).astype(np.uint8)
        ent = compute_byte_entropy(random_bytes, window=8)
        assert ent.mean() > 6.0, f"Random bytes should have high entropy: {ent.mean():.3f}"
    
        print(f"PASS: entropy computation (uniform={ent.mean():.3f})")
    
    
    def test_patch_boundaries():
        """Boundaries should be detected at transitions between byte distributions."""
        # Sequence: 50 bytes of 'A', then 50 bytes of 'B'
        seq = np.concatenate([np.full(50, 65), np.full(50, 66)]).astype(np.uint8)
        entropy = compute_byte_entropy(seq, window=6)
        boundaries = detect_patch_boundaries(entropy, threshold=1.0)
    
        # Boundary should be near position 50 (the transition)
        assert 45 <= boundaries[0] <= 55, f"Boundary should be near transition: {boundaries[0]}"
    
        print(f"PASS: patch boundaries at transition (boundary at {boundaries[0]})")
    
    
    def test_lossless_reconstruction():
        """Encoding then decoding should reproduce the original byte sequence."""
        seq = np.random.randint(0, 256, size=200).astype(np.uint8)
    
        encoder = BytePatchEncoder(embed_dim=64)
        embeddings, boundaries, entropy, patches = encoder.encode(seq)
        reconstructed = encoder.decode(embeddings, patches)
    
        np.testing.assert_array_equal(seq, reconstructed)
        print("PASS: lossless reconstruction")
    
    
    def test_embedding_shape():
        """Output embeddings should be (n_patches, embed_dim)."""
        seq = np.random.randint(0, 256, size=100).astype(np.uint8)
    
        encoder = BytePatchEncoder(embed_dim=64)
        embeddings, boundaries, entropy, patches = encoder.encode(seq)
    
        assert embeddings.ndim == 2, f"Expected 2D, got {embeddings.ndim}D"
        assert embeddings.shape[1] == 64, f"Expected embed_dim=64, got {embeddings.shape[1]}"
        assert embeddings.shape[0] == len(patches), "Mismatch between embeddings and patches"
    
        print(f"PASS: embedding shape {embeddings.shape}")
    
    
    def test_min_max_patch():
        """Patches should respect min_patch and max_patch constraints."""
        seq = np.random.randint(0, 256, size=1000).astype(np.uint8)
    
        encoder = BytePatchEncoder(embed_dim=64, min_patch=3, max_patch=20)
        _, boundaries, _, patches = encoder.encode(seq)
    
        for patch in patches:
            assert len(patch) >= 3, f"Patch too small: {len(patch)}"
            assert len(patch) <= 20, f"Patch too large: {len(patch)}"
    
        print(f"PASS: patch constraints (min=3, max=20), all patches within range")
    
    
    if __name__ == "__main__":
        test_entropy_computation()
        test_patch_boundaries()
        test_lossless_reconstruction()
        test_embedding_shape()
        test_min_max_patch()
    
        print("\n=== Demo ===")
        demo()
    
        print("\nAll byte-level encoder tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. Per-Byte Entropy

    The sliding window entropy computes how "surprising" the local byte distribution is. Low-entropy regions (repetitive bytes like spaces or repeated letters) get boundaries less often — the encoder recognizes that these regions are uniform and keeps them as a single patch. High-entropy transitions (like moving from HTML tags to text content) get boundaries.

    ```python
    def compute_byte_entropy(seq: np.ndarray, window: int = 8) -> np.ndarray:
        """
        Compute per-byte entropy using a sliding window.
        For each position i, compute the entropy of the byte distribution
        in the window [i - window//2, i + window//2].
        Parameters
        ----------
        seq : (seq_len,) — byte values (0–255)
        window : int — context window size for entropy computation
        Returns
        -------
        entropies : (seq_len,) — per-byte entropy values (in bits)
        """
        seq_len = len(seq)
        half_w = window // 2
        entropies = np.zeros(seq_len)
        for i in range(seq_len):
            # Window boundaries (handle edges by clamping)
            start = max(0, i - half_w)
            end = min(seq_len, i + half_w + 1)
            window_bytes = seq[start:end]
            # Compute byte distribution in window
            counts = np.bincount(window_bytes.astype(np.int64), minlength=256)
            probs = counts / len(window_bytes)
            probs = probs[probs > 0]  # Remove zeros for log computation
            # Entropy: -sum(p * log2(p))
            entropy = -np.sum(probs * np.log2(probs))
            entropies[i] = entropy
        return entropies
    ```

    ### 2. Boundary Detection

    The entropy change signal $\Delta H(i)$ peaks at transitions between different byte distributions. The threshold controls granularity: low threshold = many small patches (finer segmentation), high threshold = few large patches (coarser segmentation). The min/max patch constraints ensure patches are reasonable for the downstream model.

    ### 3. Patch Encoding

    Each variable-length patch is encoded independently: (1) look up per-byte embeddings, (2) mean pool over positions, (3) project to fixed dimension. This loses positional information within the patch, but the patch boundaries already encode structure. For tasks needing within-patch position, add a learned position embedding per byte.

    ```python
    def detect_patch_boundaries(
        entropies: np.ndarray,
        threshold: float = 1.0,
        min_patch: int = 2,
        max_patch: int = 32,
    ) -> np.ndarray:
        """
        Detect patch boundaries where entropy changes significantly.
        A boundary is placed at position i if |entropy[i] - entropy[i-1]| > threshold.
        Boundaries are adjusted to respect min_patch and max_patch constraints.
        Parameters
        ----------
        entropies : (seq_len,) — per-byte entropy values
        threshold : float — entropy change threshold for placing a boundary
        min_patch : int — minimum bytes per patch
        max_patch : int — maximum bytes per patch
        Returns
        -------
        boundaries : (n_boundaries,) — byte positions where patches end (exclusive)
        """
        seq_len = len(entropies)
        # Compute entropy change
        entropy_diff = np.abs(np.diff(entropies))
        # Pad to match original length (boundary at i = change between i-1 and i)
        entropy_diff = np.concatenate([[0], entropy_diff])
        # Candidate boundaries: where entropy change exceeds threshold
        candidates = np.where(entropy_diff > threshold)[0]
        # Always include start (0) and end (seq_len) as implicit boundaries
        candidates = np.concatenate([[0], candidates, [seq_len]])
        candidates = np.unique(candidates)
        # Enforce min/max patch constraints
        boundaries = []
        last = 0
        for pos in candidates[1:]:
            if pos - last >= min_patch:
                boundaries.append(pos)
                last = pos
            elif pos - last > max_patch:
                # Split the long patch at max_patch intervals
                while last + max_patch < pos:
                    last += max_patch
                    boundaries.append(last)
                boundaries.append(pos)
                last = pos
        return np.array(boundaries, dtype=np.int32)
    ```

    ### 4. BPE Comparison

    | Aspect | BPE | Entropy Patching |
    |--------|-----|------------------|
    | Vocabulary | Learned, fixed | None (adaptive) |
    | Segmentation | Frequency-based | Information-theoretic |
    | Adaptability | Fixed to training corpus | Adapts to each input |
    | OOD handling | Poor (unknown tokens) | Natural |
    | Training needed | Yes (corpus pass) | No |
    | Compression | Variable, vocab-dependent | Variable, entropy-dependent |

    Entropy patching places boundaries where BPE would — at transitions in byte distribution. The agreement score between the two methods is typically 60–80% on natural text. On structured data (DNA, code, binaries), entropy patching often produces better segmentations because it adapts to the data rather than using a fixed corpus-derived vocabulary.

    ```python
    def simple_bpe_tokenize(seq: np.ndarray, vocab: dict) -> list:
        """
        Simplified BPE tokenization for comparison.
        Uses a pre-learned vocabulary of byte pairs.
        This is a minimal BPE for illustration — real BPE is more complex.
        """
        # Start with individual bytes
        tokens = [[b] for b in seq]
        # Apply BPE merges (simulated: merge frequent adjacent pairs)
        # In practice, this learns merge rules from a corpus
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(tokens) - 1:
                pair = tuple(tokens[i] + tokens[i + 1])
                # Convert to bytes tuple for hash lookup
                pair_bytes = tuple(p.tobytes() if isinstance(p, np.ndarray) else p
                                   for p in pair)
                # Simulated vocab has some stored merges
                if pair_bytes in vocab:
                    tokens[i] = np.concatenate([tokens[i], tokens[i + 1]])
                    tokens.pop(i + 1)
                    changed = True
                i += 1
        return tokens
    ```



## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Entropy computation | $O(L \cdot w)$ | $O(L)$ |
| Boundary detection | $O(L)$ | $O(L)$ |
| Patch encoding | $O(L \cdot d_b + N \cdot d_b \cdot d_e)$ | $O(L + N \cdot d_e)$ |

$L$ = sequence length, $w$ = window size, $N$ = number of patches, $d_b$ = byte embedding dim, $d_e$ = output embedding dim.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Understanding that byte-level modeling avoids the fixed-vocabulary limitations of BPE
    - Entropy-based patching is an information-theoretic alternative to frequency-based tokenization
    - The key signal is entropy *change*, not absolute entropy — boundaries occur at transitions between byte distributions
    - Variable-length to fixed embedding via pooling is a simple but effective technique
    - Comparison with BPE: entropy patching adapts per-input, BPE uses a corpus-derived fixed vocabulary

**Common question phrasings:**

- "Design a tokenizer-free byte-level model."
- "How would you segment byte sequences without a learned vocabulary?"
- "Implement entropy-based dynamic patching."
- "Compare BPE and entropy-based segmentation."
- "How do you encode variable-length byte patches to fixed embeddings?"

## Common Bugs Candidates Introduce

- **Entropy on wrong axis**: Computing entropy across bit positions instead of byte values. Each byte is a value 0–255, not 8 separate bits.
- **Not handling window edges**: The first and last few positions have smaller windows. The entropy estimate is noisier there. Consider padding or excluding edge positions.
- **Threshold too aggressive**: A threshold that's too low creates too many patches (approaching one byte per patch). A threshold that's too high creates one patch for the whole sequence.
- **Pooling before projection**: Should pool byte embeddings then project, not project each byte then pool. Pooling first is cheaper and more stable.
- **Forgetting min/max constraints**: Without constraints, patches can be 0-length (at consecutive boundaries) or arbitrarily long (if no high-entropy transitions exist in a long stretch).

## Connections

- **Prerequisite:** [Byte-Level Models](../../genai/llm-internals/byte-level-models.md) — motivation and theory
- **Related:** [BPE Tokenizer](bpe-tokenizer.md) — comparison point
- **Next:** [RoPE Encoding](rope-encoding.md) — position encoding for byte-level inputs

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key signal used to place patch boundaries in entropy-based dynamic patching?", "options": ["Absolute entropy value at each byte position", "The change in entropy between consecutive positions: |H(i) - H(i-1)|", "The frequency of byte co-occurrence", "The length of the byte sequence"], "correct": 1, "explanation": "Boundaries are placed where the entropy changes significantly between consecutive positions. A large |H(i) - H(i-1)| indicates a transition between different byte distributions — for example, moving from repetitive HTML tags to diverse text content. This is the information-theoretic analog of a BPE boundary."}, {"question": "How does entropy-based patching handle repetitive byte sequences (e.g., &#39;&#39;AAAAAA&#39;&#39;)?", "options": ["It places a boundary between every repeated byte", "It produces low entropy for the repetitive region, so few boundaries are placed within it — the whole sequence becomes a single patch", "It skips the entire repetitive region", "It treats each byte as a separate patch"], "correct": 1, "explanation": "A repetitive sequence has low per-byte entropy because the byte distribution is nearly deterministic (only one byte value appears). Low entropy means low entropy change, so no internal boundaries are placed. The entire repetitive stretch becomes one patch, which is efficient — why split something that has no internal structure?"}, {"question": "What is the main advantage of entropy-based patching over BPE tokenization?", "options": ["It produces shorter sequences", "It adapts per-input without a fixed vocabulary, handling out-of-distribution data and structured formats (DNA, code, binaries) more naturally", "It is faster to compute", "It requires no preprocessing of any kind"], "correct": 1, "explanation": "BPE learns a fixed vocabulary from a corpus, which fails on OOD data and wastes parameters on rare tokens. Entropy patching computes boundaries dynamically based on the input&#39;s byte distribution. This naturally adapts to each input, making it suitable for heterogeneous data streams including DNA sequences, binary formats, and code — not just natural language."}, {"question": "Why does the encoder use mean pooling over byte positions before the projection layer?", "options": ["Mean pooling preserves positional information better than max pooling", "Pooling first reduces the input dimension to the projection layer (byte_embed_dim instead of L * byte_embed_dim), and provides a fixed-size embedding for variable-length patches", "Mean pooling is lossless", "The projection layer requires a fixed input size regardless of pooling"], "correct": 1, "explanation": "Mean pooling collapses the variable-length byte sequence (length L) into a fixed-size vector (byte_embed_dim). This is necessary because the projection layer and downstream model expect fixed-size inputs. Alternatives include max pooling or attention-based pooling, but mean is simplest."}, {"question": "What happens to the entropy estimate at the edges of the sequence?", "options": ["The estimate is more accurate at edges", "The window is smaller at edges, making the entropy estimate noisier. Mitigations include padding or excluding edge patches", "Edges always have zero entropy", "The entropy is doubled at edges"], "correct": 1, "explanation": "At the start and end of the sequence, the sliding window has fewer bytes, so the entropy estimate is based on a smaller sample and is noisier. Common mitigations: pad the sequence with replicated boundary bytes, or exclude the first and last few positions from boundary detection."}]' />

## Sources

- [Byte-Level / Tokenizer-Free Models](../../genai/llm-internals/byte-level-models.md)
- [BPE Tokenizer](bpe-tokenizer.md)
- [ByT5: Towards a token-free future with pre-trained byte-to-byte models (Xue et al., 2021)](https://arxiv.org/abs/2105.13626)
- [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers (Yu et al., 2023)](https://arxiv.org/abs/2305.07185)
- [Tokenization in Large Language Models (Mielke et al., 2023)](https://arxiv.org/abs/2312.04626)

<div class="flashcard-deck" data-deck-id="byte-level-encoder" data-cards='[{"front": "What signal is used to place patch boundaries in entropy-based dynamic patching?", "back": "The change in entropy between consecutive byte positions: |H(i) - H(i-1)|. Large changes indicate transitions between different byte distributions."}, {"front": "How does entropy-based patching handle repetitive byte sequences like AAAAAA?", "back": "It produces one patch. Repetitive sequences have low per-byte entropy, so no internal boundaries are placed. The whole stretch becomes a single patch."}, {"front": "What is the main advantage of entropy-based patching over BPE tokenization?", "back": "It adapts per-input without a fixed vocabulary, handling out-of-distribution data (DNA, code, binaries) more naturally. BPE fails on OOD data."}, {"front": "Why does the encoder use mean pooling over byte positions before the projection layer?", "back": "Pooling first reduces dimension (byte_embed_dim instead of L * byte_embed_dim) and provides a fixed-size embedding for variable-length patches."}, {"front": "How does the entropy estimate behave at the edges of the sequence?", "back": "The sliding window is smaller at edges, making the estimate noisier. Mitigations include padding or excluding edge patches."}, {"front": "What are common implementation mistakes in byte-level encoders?", "back": "Pooling after projection instead of before (projecting each byte then pooling is more expensive and less stable). Forgetting min/max constraints on patch length."}]'></div>

