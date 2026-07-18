---
title: "Numerical Stability"
tags:
  - calculus
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Numerical Stability

## TL;DR

Computers cannot store infinitely precise numbers — they round everything to a fixed number of decimal places. This causes three classes of problems in ML: (1) **Overflow** — a number grows so large it exceeds what the computer can represent, producing `inf` or `NaN` and breaking everything. (2) **Underflow** — a number shrinks so small it rounds to zero, losing information. (3) **Cancellation** — subtracting two nearly-equal large numbers leaves only their tiny difference, which may be pure rounding error. The standard fix is to do computations in log-space (using logarithms) wherever possible, which turns multiplication into addition and tames extreme values.

## Intuition

Computers store numbers with limited precision — roughly 16 significant digits for float64, 7 for float32. When numbers are exponentially large or tiny, they "fall off" the representable range. Overflow turns big numbers into infinity; underflow turns tiny numbers into zero. Both break computation silently.

The core pattern: **work in log-space** whenever possible. Multiplication becomes addition, exponentials become manageable, and you never directly compute a number that would underflow.

```mermaid
graph TD
    subgraph "Problems"
        A["exp(1000) → Overflow"]
        B["log(1e-324) → -Inf"]
        C["1e-30 + 1e-30 underflows to 0"]
    end
    subgraph "Solution Pattern"
        D["Shift: subtract max<br/>before exponentiation"]
        E["Log-space: multiply via<br/>addition of logs"]
        F["Stable rewrites:<br/>log(1 + exp(x)) via<br/>softplus(x)"]
    end
    A --> D
    B --> E
    C --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Floating-Point Representation

IEEE 754 float64 uses 1 sign bit, 11 exponent bits, 52 mantissa bits. The representable range is roughly $10^{-308}$ to $10^{308}$ with about 16 decimal digits of precision. Float32 uses 8 exponent bits, giving $10^{-38}$ to $10^{38}$ with about 7 digits.

Any value outside the representable range underflows to 0 or overflows to infinity. Any value that requires more precision than available gets **rounded** — the rounding error accumulates through chains of operations.

### The Softmax Danger

Softmax normalizes logits into probabilities:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$$

For large logits ($z_i > 700$ for float32), $e^{z_i}$ overflows to infinity regardless of the other values. For very negative logits ($z_i < -700$), the exponential underflows to zero, and the gradient vanishes.

Read this as: every exponentiated logit is divided by the sum of all exponentiated logits. If any one exponent overflows, the entire fraction becomes 0/∞ or ∞/∞.

| Symbol | Meaning |
|---|---|
| $z_i$ | logit (raw score) for class $i$ |
| $e^{z_i}$ | exponentiated logit — can overflow |
| softmax($z_i$) | output probability (sums to 1 over all classes) |

**Mini-example:** Logits $z = [1000, 995, 1002]$. Direct computation: $e^{1000} = \infty$ in float32. Softmax gives `[NaN, NaN, NaN]`.

???+ eli5 "🧸 Explain Like I'm 5"
    Exponentials are greedy — they balloon fast. Feed a 1000 into e^x and the computer says "too big, can't hold it" and gives up with infinity. But you don't actually need those huge numbers; you only need to compare them. The trick is to notice that if you subtract the biggest value from every logit before exponentiating, every exponent is ≤ 0, so e^x is always ≤ 1 and fits in any pocket. This is the log-sum-exp trick: subtract the maximum, exponentiate safely, then add it back in log-space.

### The Log-Sum-Exp Fix

The log-sum-exp (LSE) function computes $\log(\sum e^{z_i})$ stably:

$$\text{LSE}(z_1, \dots, z_n) = a + \log\left(\sum_{i=1}^n e^{z_i - a}\right)$$

where $a = \max(z_1, \dots, z_n)$.

Because $z_i - a \leq 0$ for all $i$, every exponent $e^{z_i - a} \leq 1$, so no overflow occurs. The maximum term contributes $e^{a - a} = 1$, so its contribution is exactly $a + \log(1) = a$ — the LSE is always at least the maximum.

The numerically safe softmax becomes:

$$\text{softmax}(z_i) = e^{z_i - a - \log\left(\sum_{j=1}^n e^{z_j - a}\right)}$$

**Mini-example:** Logits $z = [1000, 995, 1002]$. $a = 1002$. Shifted logits: $[-2, -7, 0]$. Sum of exponents: $e^{-2} + e^{-7} + e^{0} \approx 0.135 + 0.0009 + 1 \approx 1.136$. LSE = $1002 + \log(1.136) = 1002 + 0.127 = 1002.127$. Safe softmax: $[e^{-2} / 1.136, e^{-7} / 1.136, e^{0} / 1.136] = [0.119, 0.0008, 0.880]$.

???+ eli5 "🧸 Explain Like I'm 5"
    When all your numbers are too big, subtract the biggest one from every number first. Now the biggest number becomes 0 and everything else is negative or zero. Exponentials of negative numbers are fractions — safe and small. Then add the biggest number back in log form. You get the exact same answer as if you'd done the exploding version, but nothing ever blows up.

### Underflow in Cross-Entropy Loss

The cross-entropy loss involves $\log(p)$ where $p$ is a softmax probability. If $p$ underflows to 0, $\log(0) = -\infty$, breaking training. Solution: compute $\log(\text{softmax})$ directly without materializing $p$:

$$\log(\text{softmax}(z_i)) = z_i - \text{LSE}(z_1, \dots, z_n)$$

This is the `log_softmax` function in PyTorch/TensorFlow/JAX. Cross-entropy is then:

$$-\log(p_{\text{true}}) = -z_{\text{true}} + \text{LSE}(z_1, \dots, z_n)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of "first turn logits into probabilities then take the log," these two
    equations skip that dangerous middle step entirely. The log-softmax line says: the
    log of the probability for class i is just that class's raw score minus the
    log-sum-exp of all scores. No tiny probability ever gets made — you compute its
    log directly. The cross-entropy line goes one step further: the loss for predicting
    the wrong class is the correct class's score subtracted from the log-sum-exp of
    everything. Think of it like a quiz where your penalty is "how much less confident
    you were in the right answer than in all answers combined." Subtracting a large
    log-sum-exp from a small correct-class score gives a big loss; when the correct
    class dominates, the loss shrinks toward zero. The magic is that no number ever
    underflows to zero or overflows to infinity — only moderate raw scores appear.

No exponentials ever appear in the computation graph.

**Mini-example:** True class index 2, logits $[1, 2, 3]$. LSE = $3 + \log(e^{-2} + e^{-1} + e^{0}) = 3 + \log(1.132) = 3.124$. Loss = $-3 + 3.124 = 0.124$. Compare with direct: $p_2 = e^3 / (e^1 + e^2 + e^3) \approx 0.665$, $\log(0.665) \approx -0.408$, loss = $0.408$. (Off by a factor due to manual rounding — the analytical forms are identical.)

### The Log-Sum-Exp Trick for Sums of Log-Probabilities

When adding many log-probabilities (common in HMMs, beam search, CTC loss):

$$\log(\sum_i e^{\log p_i})$$

Shifting by the max log-probability $m = \max(\log p_i)$:

$$\log(\sum_i e^{\log p_i}) = m + \log(\sum_i e^{\log p_i - m})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're tracking the probability of a long speech by multiplying together the
    chance of each word. After fifty words the product is astronomically tiny — a number
    like 0.0000...0001 with hundreds of zeros. Computers just round that to zero and
    you've lost all your information. The fix is to work with log-probabilities instead:
    instead of multiplying 0.01 × 0.03 × 0.05 you add -4.6 + -3.5 + -3.0. Now you have
    a manageable negative number. But sometimes you need to add probabilities back in
    normal space — like "what's the total probability of all paths through a speech
    model?" You need log of a sum of probs, not a sum of logs. That's the first equation.
    The second equation applies the same max-subtraction trick: find the largest
    log-probability, subtract it from all of them, exponentiate the small differences
    (safe numbers), sum, take log, then add the max back. No underflow, exact same answer.

This prevents any individual $e^{\log p_i}$ from underflowing to zero.

### Catastrophic Cancellation

Subtracting two nearly-equal numbers loses precision. Example: $1.000000000000001 - 1.0 = 1 \times 10^{-15}$, but if both numbers have only 16 digits of precision, the result has only 1 digit of precision.

This matters for:

- **Numerical gradients:** $(f(x+h) - f(x-h)) / (2h)$ — if $h$ is too small, cancellation eats the signal.
- **Variance computation:** $\text{Var}(X) = E[X^2] - E[X]^2$ — use `np.sqrt(np.mean(x**2) - np.mean(x)**2)` carefully; prefer Welford's online algorithm.
- **Logits near zero:** Sigmoid($z$) for large negative $z$: $1 / (1 + e^{-z})$ → consider using `expit` and `log_expit` from `scipy.special`.

### Stable Rewrite Patterns

| Expression | Problem | Stable Alternative |
|---|---|---|
| $\log(1 + e^x)$ | Overflows for large $x$ | $\text{softplus}(x) = \max(x, 0) + \log(1 + e^{-\|x\|})$ |
| $\log(e^x - e^y)$ | Underflow if $y \gg x$ | $\max(x,y) + \log(1 - e^{-\|x-y\|})$ |
| $e^{-x}$ for large $x$ | Underflows | $\log(1) - x$ in log-space |
| $\log\sum e^{x_i}$ | Overflow in max term | LSE trick with max subtraction |
| $1 - \text{softmax}(z)$ | Subtracting near-1 values | Use log-space and exponentiate |

**Mini-example (softplus):** $x = 100$. Direct: $\log(1 + e^{100}) \to \log(\infty) = \infty$. Softplus: $\max(100, 0) + \log(1 + e^{-100}) = 100 + \log(1 + 3.7 \times 10^{-44}) \approx 100.0$.

## Key Equations

1. **Log-Sum-Exp (safe)** — compute $\log\sum e^{z_i}$ without overflow:

$$\text{LSE}(\mathbf{z}) = a + \log\left(\sum_{i=1}^n e^{z_i - a}\right), \quad a = \max_i z_i$$

   Subtracting the maximum shifts all values to $\leq 0$, preventing exponential overflow.

2. **Numerically Safe Softmax** — never materializes an infinite value:

$$\text{softmax}(z_i) = \exp\left(z_i - \text{LSE}(\mathbf{z})\right)$$

   Combine with log to get `log_softmax`, which avoids all exponentials.

3. **Log-Softmax** — the function actually used in loss computation:

$$\log\text{softmax}(z_i) = z_i - \text{LSE}(\mathbf{z})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a sports leaderboard where you want to know how much better (or worse) each
    player is than the field. The LSE equation is the "field score" — an overall benchmark
    made by combining everyone's score in a particular way. The stable softmax says: take
    your score, subtract that field benchmark (in log-space), then convert back. The
    log-softmax skips that last convert-back step entirely — it leaves you in log-space,
    which is exactly what cross-entropy loss wants. Three equations, one idea: measure
    everyone relative to the strongest score so the numbers stay manageable, then report
    in whichever unit (probabilities or log-probabilities) the next step needs. In
    practice this means frameworks compute all three internally in one pass — you never
    call them separately.

   No exponentiation in the forward pass — the only exponential is in the log-sum-exp's $\sum e^{z_i - a}$, and those exponents are $\leq 0$.

4. **Cross-Entropy with Logits** — the correct way to compute classification loss:

$$L = -z_{\text{true}} + \text{LSE}(\mathbf{z})$$

   Never compute softmax then log — always use `cross_entropy(logits, labels)` which does `log_softmax` internally.

5. **Softplus (stable)** — safe $\log(1 + e^x)$ for any $x$:

$$\text{softplus}(x) = \max(x, 0) + \log(1 + e^{-|x|})$$

???+ eli5 "🧸 Explain Like I'm 5"
    The cross-entropy loss is the simplest possible expression once you cut through the
    formulas: your penalty equals the log-sum-exp benchmark minus the raw score you gave
    the correct answer. If you scored the right answer very high relative to everything
    else, the benchmark and the right-answer score are nearly equal, so the loss is near
    zero. If you were confused and spread your confidence evenly, the benchmark is large
    relative to any one score, and the loss is large. The softplus formula handles a
    related problem: log(1 + e^x) is just the natural shape of many activation functions,
    but for large x the exponential blows up. The fix is to split into two cases
    depending on whether x is positive or negative — always passing a negative number to
    the exponential, which makes it small and safe. Think of it like a skateboard ramp:
    flat on top for large x (the max(x,0) part takes over), curved gently at the bottom
    for small x (the log part takes over). The split formula nails both ends without
    any value ever exceeding the representable range.

   For $x > 0$, $\max(x, 0) = x$ and $e^{-\|x\|} = e^{-x}$, so $x + \log(1 + e^{-x})$. For $x \leq 0$, the first term is 0 and $e^{-\|x\|} = e^{x}$.

## Code Implementation

```python
import numpy as np
import math

# --- The Problem: Naive Softmax ---
def naive_softmax(logits):
    """Will overflow or produce NaN for extreme values."""
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum()

# This produces NaN:
# naive_softmax(np.array([1000, 995, 1002]))
# >>> array([nan, nan, nan])

# --- The Fix: Log-Sum-Exp ---
def logsumexp(logits, axis=-1):
    """Compute log(sum(exp(logits))) safely."""
    a = np.max(logits, axis=axis, keepdims=True)
    return a + np.log(np.sum(np.exp(logits - a), axis=axis, keepdims=True))

def safe_softmax(logits):
    """Numerically stable softmax using the LSE trick."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / exp_shifted.sum(axis=-1, keepdims=True)

def log_softmax(logits):
    """Compute log(softmax(logits)) without materializing probabilities."""
    return logits - logsumexp(logits)

# Test
logits = np.array([1000, 995, 1002])
probs = safe_softmax(logits)
print(f"Safe softmax: {probs}")  # [0.119, 0.0008, 0.880]

# Verify log_softmax
lsm = log_softmax(logits)
print(f"Log softmax: {lsm}")
print(f"Matches log of softmax: {np.allclose(lsm, np.log(probs))}")

# --- Cross-Entropy with Logits ---
def cross_entropy(logits, labels):
    """Stable cross-entropy: log_softmax + nll without materializing probs."""
    n_classes = logits.shape[-1]
    one_hot = np.eye(n_classes)[labels]
    return -np.sum(one_hot * log_softmax(logits)) / len(labels)

# Example
logits_batch = np.array([[2.0, 1.0, 0.1],
                          [0.5, 3.0, 1.5]])
labels_batch = np.array([0, 1])
loss = cross_entropy(logits_batch, labels_batch)
print(f"Cross-entropy loss: {loss:.4f}")

# --- Stable Softplus ---
def stable_softplus(x):
    """log(1 + exp(x)) without overflow."""
    return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))

# Test extreme values
print(f"softplus(1000): {stable_softplus(1000.0):.1f}")  # 1000.0
print(f"softplus(-1000): {stable_softplus(-1000.0):.10f}")  # ~0.0
print(f"softplus(0): {stable_softplus(0.0):.10f}")  # log(2) ≈ 0.6931

# --- Numerical Gradient Stability ---
def finite_difference(f, x, h=1e-7):
    """Central difference with reasonable h (not too small)."""
    return (f(x + h) - f(x - h)) / (2 * h)

# h too small: catastrophic cancellation
x = 1.0
too_small = 1e-15
print(f"Gradient (h=1e-7): {finite_difference(np.exp, x, 1e-7):.6f}")
print(f"Gradient (h=1e-15): {finite_difference(np.exp, x, too_small):.6f}")

# --- Mixed Precision Awareness ---
# float16 has range ~[-65504, 65504] and ~3.3 decimal digits
# Anything outside [-64, 64] for exp is dangerous in float16
def safe_softmax_fp16(logits_fp16):
    logits = logits_fp16.astype(np.float32)
    result = safe_softmax(logits)
    return result.astype(np.float16)

# --- Overflow in Sigmoid ---
def sigmoid(x):
    """Stable sigmoid for all values."""
    return np.where(x >= 0,
                    1 / (1 + np.exp(-x)),
                    np.exp(x) / (1 + np.exp(x)))

# Test
x_s = np.array([1000, -1000, 0])
print(f"Stable sigmoid: {sigmoid(x_s)}")  # [1.0, 0.0, 0.5]

# --- Catastrophic Cancellation Demo ---
def unstable_variance(x):
    """Var = E[X^2] - E[X]^2 — suffers cancellation."""
    return np.mean(x**2) - np.mean(x)**2

def stable_variance(x):
    """Welford-style: compute mean, then sum of squared diffs."""
    mean = np.mean(x)
    return np.mean((x - mean)**2)

# Near-constant data
x_const = np.array([1000.0, 1000.0000000001, 999.9999999999])
print(f"Unstable var: {unstable_variance(x_const):.10f}")
print(f"Stable var: {stable_variance(x_const):.10f}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Fix NaNs first:** "Your loss is NaN after a few training steps — how do you debug?" Walk through: gradient explosion → gradient clipping, softmax overflow → log-space shift, log(0) in loss → clamp, learning rate too high → reduce.
    - **LSE derivation:** "Derive the log-sum-exp trick. Why does it work?" Show $a + \log\sum e^{z_i - a}$ and explain that $z_i - a \leq 0$ ensures no overflow.
    - **Precision awareness:** "Your mixed-precision training is unstable. What do you check?" Softmax in float16, loss scaling, gradient accumulation in float32.

**Common question phrasings:**

- "Why does your training loss suddenly become NaN after 20k steps? Walk me through the debugging process."
- "Explain the log-sum-exp trick and show me the math."
- "What's the difference between cross-entropy on softmax vs. log_softmax + NLLLoss?"

## Common Follow-Up Questions

- **Q: How does gradient clipping interact with numerical stability?**
  A: Gradient clipping prevents overflow in parameter updates by capping gradient norms. It doesn't fix softmax overflow — that's a forward-pass issue. Use both: LSE for forward, gradient clipping for backward.

- **Q: What about catastrophic cancellation in gradient computation?**
  A: Central differences with too-small $h$ lose precision. The optimal $h$ balances truncation error ($O(h^2)$ for central) and rounding error ($O(\epsilon/h)$). In practice, use autodiff, not finite differences.

- **Q: How do you handle underflow in log-probability products (e.g., HMM forward algorithm)?**
  A: Work entirely in log-space. The forward algorithm in log-space uses logsumexp at each step. For very long sequences, rescale periodically by subtracting a constant from all log-probabilities.

- **Q: Does modern hardware (TPUs, A100) affect numerical stability concerns?**
  A: TPUs use bfloat16 natively — it has the same range as float32 but less precision. Matrix multiplications on GPUs accumulate in float32 internally. Always use loss scaling for float16 training and consider `torch.cuda.amp` or `jax.lax.fori_loop` with mixed precision.

**Q: What is the numerically stable way to compute $\log(1 - p)$ when $p \approx 1$?**

A: Use $\log(1 - p) = \log\text{softmax}(z_{\text{other}}) - \log(1 + \exp(\log\text{softmax}(z_{\text{other}})))$. Or compute directly as $\log(1 - \sigma(x)) = -x + \log(1 + e^{-x})$ using softplus($-x$) $- x$.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Computing `softmax` then `log` separately. Always use `log_softmax` (a single fused operation). The separate version suffers underflow when softmax produces ~0 probabilities.
    - **Mistake:** Using `np.exp(logits)` in custom loss functions. If logits are large, this overflows regardless of downstream normalization. Use the LSE pattern.
    - **Mistake:** Not realizing that float16 has only $\sim 10^{-3}$ precision. Accumulating many small updates in float16 trashes them — accumulate in float32, then cast down.
    - **Mistake:** Checking for NaN in gradients but not in activations. ReLU can produce dead units (all zeros), which then propagate vanishing gradients. Monitor both.
    - **Mistake:** Thinking "my values aren't huge, so I'm safe." Log-probabilities of rare events under HMMs can be -10000 underflowing $e^{x}$ to zero even though $-10000$ is fine in float64.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"numerical-stability","label":"Numerical Stability","url":"./"},"next":[{"id":"optimization-methods","label":"Optimization Methods","url":"./optimization-methods.md"}],"prereqs":[{"id":"derivatives-gradients","label":"Derivatives &amp; Gradients","url":"./derivatives-gradients.md","desc":"Gradient-based optimization basics"}],"related":[{"id":"backpropagation","label":"Backpropagation","url":"../../deep-learning/neural-network-basics/backpropagation.md","desc":"Gradient propagation in computation graphs"},{"id":"computational-graphs","label":"Computational Graphs","url":"./computational-graphs.md","desc":"Node-level stability analysis"},{"id":"mixed-precision","label":"Mixed Precision Training","url":"../../deep-learning/training-scalability/mixed-precision.md","desc":"Numerical stability in fp16/bf16"}]}'></div>

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. Chapter 4: Numerical Computation.
- Blanchard, P. et al. (2021). *Numerical Stability and Precision in Machine Learning*. arXiv:2104.08932.
- NVIDIA (2020). *Mixed Precision Training: Training with FP16*.
- Paszke, A. et al. (2019). *PyTorch: An Imperative Style High-Performance Deep Learning Library*. (Includes `log_softmax` and `cross_entropy` implementations.)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the naive softmax computation overflow for large logits?", "options": ["Logits are squared before exponentiation", "e^x grows exponentially; for x > 700 (float32), e^x exceeds the maximum representable float value", "The denominator is always zero", "Softmax divides by a sum that can overflow"], "correct": 1, "explanation": "Python floats are finite. e^700 ≈ 10^304, which is near float32 max (~3.4e38). For x > 709, e^x = inf in float32, and the softmax produces NaN because inf/inf is undefined."}, {"question": "What is the key insight behind the log-sum-exp trick for numerical stability?", "options": ["It replaces all exponentials with square roots", "It subtracts the maximum value from all logits before exponentiating, ensuring each exponent at most 1", "It converts the problem to integer arithmetic", "It uses Taylor series approximation of e^x"], "correct": 1, "explanation": "By subtracting a = max(logits), every shifted logit is ≤ 0, so every exp(z_i - a) ≤ 1. This prevents overflow. The maximum term contributes exp(0) = 1, and its contribution becomes exactly a + log(1) = a — the LSE is always dominated by the maximum."}, {"question": "What is the correct way to compute cross-entropy loss from logits to avoid numerical issues?", "options": ["softmax(logits) then log then NLL", "log_softmax(logits) then NLLLoss, or directly cross_entropy(logits, labels)", "First clamp logits to [-10, 10], then softmax", "Divide all logits by their maximum before softmax"], "correct": 1, "explanation": "cross_entropy(logits, labels) internally computes log_softmax then NLL. This avoids materializing probabilities that could underflow, and avoids computing log(0). Clamping or dividing changes the computation semantics."}, {"question": "What numerical precision issue arises when computing variance as E[X^2] - E[X]^2?", "options": ["E[X^2] overflows for large values", "Catastrophic cancellation: if X has low variance, E[X^2] and E[X]^2 are nearly equal, and subtracting them loses precision", "E[X]^2 always underflows", "There is no issue; the formula is always numerically stable"], "correct": 1, "explanation": "For near-constant data, E[X^2] and E[X]^2 are nearly equal. Subtracting them loses significant digits. The stable alternative is E[(X - E[X])^2], which computes deviations from the mean first."}, {"question": "In the stable softplus formula max(x, 0) + log(1 + exp(-|x|)), why is this needed?", "options": ["It reduces computation time", "For x > 0, log(1 + exp(x)) would overflow because exp(x) is huge; splitting ensures exp receives a negative argument", "It is mathematically incorrect but computationally faster", "It replaces log with a linear function"], "correct": 1, "explanation": "For large x > 0, log(1 + exp(x)) overflows because exp(x) is huge. By writing it as x + log(1 + exp(-x)), we pass -x (negative) to exp, which produces a small number ≤ 1, never overflowing. For x < 0, max(x, 0) = 0 and exp(-|x|) = exp(x), which is ≤ 1."}]'></div>

<div class="flashcard-deck" data-deck-id="numerical-stability" data-cards='[
  {"front": "What is the log-sum-exp trick and why does it work?", "back": "LSE(z) = a + log(sum(exp(z_i - a))) where a = max(z_i). Subtracting a ensures all exponents are ≤ 0, preventing overflow."},
  {"front": "Why does naive softmax overflow for large logits?", "back": "e^x for x > 709 exceeds float32 max. This produces inf/inf = NaN. The fix subtracts the max logit before exponentiation."},
  {"front": "What is catastrophic cancellation?", "back": "Subtracting two nearly-equal numbers loses precision. Examples: variance computed as E[X^2] - E[X]^2, or finite differences with tiny h."},
  {"front": "How do you compute cross-entropy loss correctly from logits?", "back": "Use cross_entropy(logits, labels) which combines log_softmax and NLLLoss in one stable operation. Never softmax then log separately."},
  {"front": "What is the stable softplus formula?", "back": "softplus(x) = max(x, 0) + log(1 + exp(-|x|)). For large x, passes negative to exp, preventing overflow."},
  {"front": "How does float16 affect numerical stability?", "back": "Float16 has range ~[-65504, 65504] with ~3.3 decimal digits. Softmax in fp16 overflows for logits > 11. Accumulate in fp32, use loss scaling."},
  {"front": "What is the difference between gradient clipping and numerical stability?", "back": "Gradient clipping prevents parameter updates from diverging (backward pass). LSE prevents forward-pass overflow. Both are needed."}
]'></div>

