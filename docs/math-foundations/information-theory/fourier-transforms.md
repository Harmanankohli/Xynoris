---
title: "Fourier Transforms"
tags:
  - information-theory
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Fourier Transforms

## TL;DR

The Fourier transform answers the question: "What mix of repeating patterns makes up this signal?" Imagine hearing a chord on a piano — the Fourier transform is like identifying which individual notes are being played and how loud each one is. For ML and signal processing, this is useful because: some patterns are much easier to see in "frequency space" than in the raw data, and certain heavy computations (like sliding a filter across an image) become far cheaper when done in frequency space. The FFT (Fast Fourier Transform) is the algorithm that does this decomposition quickly.

## Intuition

Any signal is a sum of sine waves of different frequencies. The Fourier transform figures out how much of each sine wave is present. It's like hearing a chord and identifying the individual notes.

In the time domain, a convolution layer slides a kernel over an image — $O(n^2)$ per position. In the frequency domain, convolution becomes element-wise multiplication: $O(n \log n)$ via the Fast Fourier Transform (FFT). That's the difference between scrolling through a massive spreadsheet vs. just glancing at its summary statistics.

```mermaid
graph LR
    subgraph "Time Domain"
        A["Signal x(t)"]
        B["Convolution: x * h"]
    end
    subgraph "Frequency Domain"
        C["Spectrum X(ω) = F[x(t)]"]
        D["Pointwise: X(ω) · H(ω)"]
    end
    A --> C
    C --> D
    D --> B
    B --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### The Continuous Fourier Transform (CFT)

The CFT transforms a continuous-time signal $x(t)$ into its frequency representation $X(\omega)$:

$$X(\omega) = \int_{-\infty}^{\infty} x(t) e^{-j\omega t} \, dt$$

Read this as: for each frequency $\omega$, multiply the signal by a complex sinusoid $e^{-j\omega t}$ and integrate. If the signal has that frequency component, it aligns with the sinusoid and the integral is large.

The inverse transform reconstructs the signal:

$$x(t) = \frac{1}{2\pi} \int_{-\infty}^{\infty} X(\omega) e^{j\omega t} \, d\omega$$

| Symbol | Meaning |
|---|---|
| $x(t)$ | signal in time |
| $X(\omega)$ | spectrum in frequency |
| $\omega$ | angular frequency ($2\pi f$) |
| $j$ | imaginary unit ($\sqrt{-1}$) |
| $e^{-j\omega t}$ | complex sinusoid = $\cos(\omega t) - j\sin(\omega t)$ |

**Mini-example:** $x(t) = A \cos(\omega_0 t)$. Its Fourier transform is two impulses at $\pm \omega_0$ with height $\pi A$. The cosine is a single note — its frequency content is concentrated at that note.

???+ eli5 "🧸 Explain Like I'm 5"
    You have a noisy jungle recording and want to know which animals are calling. Tap your foot at different speeds — 1 tap per second (1 Hz), 2 taps per second (2 Hz)… When your tapping speed matches an animal's call, the recording gets louder at that spot. The Fourier transform taps at every possible speed and measures the loudness. The result is a bar chart: "you have lots of 1-Hz noise (crickets) and some 5-Hz chirps (birds)."

### The Discrete Fourier Transform (DFT)

For discrete signals $x[n]$ of length $N$:

$$X[k] = \sum_{n=0}^{N-1} x[n] e^{-j\frac{2\pi}{N}kn}, \quad k = 0, 1, \dots, N-1$$

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a paint mixer testing how much of each base colour is in a mystery paint.
    For each base colour k, you hold a spinning colour wheel in front of the paint can and
    measure how much the paint shines back. If the paint contains a lot of that colour,
    the wheel picks up a strong signal; if it doesn't, you get near zero. The formula does
    exactly that: for each frequency slot k, it multiplies the signal (paint) by a
    spinning colour wheel (the complex exponential) and adds everything up. Do this for
    every k from 0 to N-1 and you have a complete colour breakdown — or in signal terms,
    the amplitude and phase at every frequency. The N-1 values cover all frequencies from
    DC (flat, no oscillation) up to the Nyquist limit where the signal can still be told
    apart from its mirror image.

Each $X[k]$ is the amplitude of the frequency component at $\omega_k = 2\pi k / N$.

**Mini-example:** $x = [1, 0, -1, 0]$ (4 samples of a sine wave). $X[0] = 1 + 0 + (-1) + 0 = 0$ (no DC). $X[1] = 1\cdot1 + 0\cdot(-j) + (-1)\cdot(-1) + 0\cdot(j) = 1 + 0 + 1 + 0 = 2$ (positive frequency component). $X[2] = 0$, $X[3] = 2$ (negative frequency).

### The Fast Fourier Transform (FFT)

The DFT is $O(N^2)$ — compute $N$ outputs, each summing $N$ terms. The FFT exploits symmetry in $e^{-j2\pi kn/N}$ to compute the same result in $O(N \log N)$.

**The trick:** Split the DFT into even-index and odd-index samples:

$$X[k] = \sum_{m=0}^{N/2-1} x[2m] e^{-j\frac{2\pi}{N} 2mk} + \sum_{m=0}^{N/2-1} x[2m+1] e^{-j\frac{2\pi}{N} (2m+1)k}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$= \text{DFT}_{\text{even}}[k] + e^{-j\frac{2\pi}{N}k} \cdot \text{DFT}_{\text{odd}}[k]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Suppose you have 8 people to interview about their music tastes. Instead of
    interviewing all 8 together, you split them: the four on even seats go to room A,
    the four on odd seats go to room B. Each group gets its own mini-interview (a smaller
    DFT). Then you combine the two half-sized results. The combining step is cheap because
    the complex exponential "twiddle factor" just rotates the odd group's answers before
    adding. Now each of those half-sized groups can itself be split again — even seats of
    even seats, and so on — until you're interviewing groups of one, which takes zero
    work. This halving-and-combining is why the FFT only needs N times log(N) operations
    instead of N squared. Doubling N multiplies the work by roughly 2, not by 4.

This divide-and-conquer recursion yields $O(N \log N)$. The Cooley-Tukey algorithm — one of the most important algorithms of the 20th century.

**Practical savings:** For $N = 1024$, DFT takes ~1 million operations, FFT takes ~10,000. That's the difference between hours and seconds.

### Convolution Theorem

The Fourier transform turns convolution into multiplication:

$$\mathcal{F}\{x * h\} = \mathcal{F}\{x\} \cdot \mathcal{F}\{h\}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$x * h = \mathcal{F}^{-1}\{\mathcal{F}\{x\} \cdot \mathcal{F}\{h\}\}$$

**Why this matters for deep learning:** Convolutional layers compute cross-correlation (closely related to convolution) $O(K^2 \cdot H \cdot W)$ per layer. With FFT-based convolution, for large kernels:

$$\text{Cost} = O(N \log N) \text{ instead of } O(K^2 N)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Sliding a stamp (filter) across a photo one pixel at a time is like reading a book
    by tracing each letter with your finger — slow but direct. The convolution theorem
    says there's a shortcut: translate both the photo and the stamp into frequency space
    (one FFT each), multiply the two frequency pictures together pixel by pixel, then
    translate back. The answer is identical but the multiply step is blazing fast because
    there's no sliding involved. The cost equation shows the payoff: direct convolution
    scales as kernel-size-squared times image-size; FFT convolution scales as
    image-size times log of image-size. For big kernels like 32×32, the FFT route is
    dozens of times cheaper. For tiny 3×3 kernels, the FFT overhead makes it slower —
    which is why modern CNNs deliberately use small kernels.

where $N = H \cdot W$ and $K$ is kernel size. For $K \geq 7$ or so, FFT convolution wins.

**Mini-example:** Image $256 \times 256$, kernel $32 \times 32$. Direct: $32^2 \cdot 256^2 \approx 67M$ operations. FFT: $256^2 \log(256^2) \approx 256^2 \cdot 16 \approx 1M$ — 67× faster.

### Short-Time Fourier Transform (STFT)

Real signals change over time — music has verses and choruses. STFT windows the signal and applies FFT per window:

$$\text{STFT}\{x(t)\}(\tau, \omega) = \int_{-\infty}^{\infty} x(t) w(t - \tau) e^{-j\omega t} \, dt$$

???+ eli5 "🧸 Explain Like I'm 5"
    The regular Fourier transform tells you which frequencies exist in a whole song —
    but not when they appear. The STFT fixes this by using a sliding spotlight: the
    window w(t - τ) is a short time snippet that shines on the song at moment τ. You
    Fourier-transform just that snippet, note which frequencies are loud, then slide
    the spotlight one step forward and repeat. The result is a 2D picture (a spectrogram)
    with time running left to right, frequency running bottom to top, and brightness
    showing how loud each frequency is at each moment. You can literally see a singer
    going from low notes to high notes as a rising bright stripe. Speech recognition
    systems, music classifiers, and bird-call detectors all learn from these pictures —
    the STFT is the standard way to turn a one-dimensional sound wave into a 2D image
    a neural network can process.

where $w(t)$ is a window function (Hamming, Hann, etc.) that isolates a short segment.

Output is a **spectrogram**: a 2D image with time on one axis, frequency on the other, and magnitude as color/amplitude. Spectrograms are the native input for audio ML models.

### Discrete Cosine Transform (DCT)

The DCT uses only cosine basis functions (no sines), which means it's real-valued:

$$X[k] = \sum_{n=0}^{N-1} x[n] \cos\left(\frac{\pi}{N} (n + 0.5) k\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The regular DFT is like testing how well a signal matches both a sine and a cosine
    wave at each frequency. The DCT only tests against cosines — and that sounds like
    less information, but it's actually a clever trick. Cosines are symmetric: they
    look the same forwards and backwards. By using only cosines, the DCT secretly
    assumes the signal is mirrored at its edges, which means there's no sharp cut-off
    at the boundary that would smear energy across many frequency slots. The practical
    payoff is that most of the energy in a typical image block lands in just the first
    few DCT coefficients (the low-frequency ones). Set the rest to zero and the image
    still looks good — that's JPEG compression. The DFT would spread energy more widely,
    requiring more coefficients to store the same quality, so it compresses worse.

Why use DCT instead of DFT? The DCT implicitly assumes the signal is **evenly extended** at boundaries, which reduces spectral leakage. This is why JPEG uses DCT (type II) — it packs more energy into fewer coefficients than DFT, enabling aggressive quantization.

**Mini-example:** A constant block of pixels (all same value). DFT gives large DC + ripple due to boundary discontinuities. DCT gives only DC — everything else is zero.

## Key Equations

1. **Discrete Fourier Transform** — maps discrete signal to frequency domain:

$$X[k] = \sum_{n=0}^{N-1} x[n] e^{-j\frac{2\pi}{N}kn}$$

   Each coefficient $X[k]$ measures the amplitude and phase of frequency $k/N$.

2. **Inverse DFT** — reconstructs signal from frequency components:

$$x[n] = \frac{1}{N}\sum_{k=0}^{N-1} X[k] e^{j\frac{2\pi}{N}kn}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a recipe and a shopping list as two views of the same dinner. The DFT is
    the shopping list: "I need 200g of frequency 0 (DC offset), 50g of frequency 3
    (a slow ripple), none of frequency 7 (a fast wiggle)." Each X[k] is one ingredient
    and its quantity. The inverse DFT is the cooking step: take each ingredient in its
    measured amount, lay it down as a wave of the right speed, and add them all together
    — you get your original signal back. The division by N at the front corrects for the
    fact that you added N waves instead of one; without it the reconstruction would be N
    times too big. Together the pair proves that frequency space and time space are just
    two languages saying the same thing — you can translate back and forth exactly.

   Dividing by $N$ normalizes the sum of sinusoids back to the original amplitude.

3. **Convolution Theorem** — the key to efficient convolution:

$$\mathcal{F}\{x * h\} = X(\omega) \cdot H(\omega)$$

   Convolution in time = multiplication in frequency. This is why convolutional layers can be accelerated via FFT for large kernels.

4. **Parseval's Theorem** — energy is preserved between domains:

$$\sum_{n=0}^{N-1} |x[n]|^2 = \frac{1}{N} \sum_{k=0}^{N-1} |X[k]|^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    The convolution theorem is why deep learning frameworks can offer FFT-accelerated
    convolution as a drop-in replacement: the output is mathematically identical — just
    computed via multiplies instead of slides. Parseval's theorem is a companion guarantee:
    if you measure the total energy in a signal (sum of squared values) in the time
    domain, then do the same in the frequency domain (sum of squared amplitudes), you get
    the same number. Energy is conserved across the translation — nothing is gained or
    lost. This matters practically because you can check signal integrity after an FFT
    just by comparing energy totals, and it means filtering in frequency space (zeroing
    out coefficients) is a lossless operation on the remaining components.

   Total energy is the same whether computed in time or frequency. This is the audio equivalent of the conservation of energy.

## Code Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftfreq, fft2, ifft2, dct, idct
from scipy.signal import spectrogram
from scipy.ndimage import convolve

# --- Basic DFT and FFT ---
Fs = 1000  # Sampling rate (Hz)
T = 1.0    # Signal duration (s)
N = int(Fs * T)  # Number of samples
t = np.linspace(0, T, N, endpoint=False)

# Composite signal: 5 Hz + 50 Hz + noise
x = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
x += 0.2 * np.random.randn(N)

# Compute FFT
X = fft(x)
freqs = fftfreq(N, 1/Fs)

# Magnitude spectrum (take positive frequencies)
pos_mask = freqs >= 0
freqs_pos = freqs[pos_mask]
magnitude = np.abs(X[pos_mask]) / N * 2  # Normalize

# Find dominant frequencies
peaks = np.argsort(magnitude)[-5:]
print(f"Dominant frequencies: {freqs_pos[peaks]} Hz")  # Should include ~5 and ~50

# --- FFT-based Convolution ---
def fft_convolve(x, h):
    """Convolution via FFT: O(N log N) instead of O(N^2)."""
    n = len(x) + len(h) - 1
    # Compute to next power of 2 for efficient FFT
    n_fft = 2 ** int(np.ceil(np.log2(n)))
    X = fft(x, n_fft)
    H = fft(h, n_fft)
    y = ifft(X * H, n_fft)
    return np.real(y[:n])

# Compare with direct convolution
x_sig = np.random.randn(1000)
h_kernel = np.exp(-np.linspace(-2, 2, 100)**2)  # Gaussian kernel

y_fft = fft_convolve(x_sig, h_kernel)
y_direct = np.convolve(x_sig, h_kernel, mode='full')

print(f"FFT vs direct max diff: {np.max(np.abs(y_fft - y_direct)):.2e}")

# --- 2D FFT Convolution (for images) ---
image = np.random.randn(64, 64)
kernel = np.ones((8, 8)) / 64  # 8x8 box blur

# FFT-based 2D convolution
def fft_convolve_2d(image, kernel):
    pad_size = (image.shape[0] + kernel.shape[0] - 1,
                image.shape[1] + kernel.shape[1] - 1)
    n_fft = 2 ** int(np.ceil(np.log2(pad_size[0])))
    m_fft = 2 ** int(np.ceil(np.log2(pad_size[1])))
    I = fft2(image, (n_fft, m_fft))
    K = fft2(kernel, (n_fft, m_fft))
    result = np.real(ifft2(I * K, (n_fft, m_fft)))
    return result[:pad_size[0], :pad_size[1]]

conv_fft = fft_convolve_2d(image, kernel)
# Compare with scipy's convolve
conv_direct = convolve(image, kernel, mode='full')
print(f"2D FFT vs direct max diff: {np.max(np.abs(conv_fft - conv_direct)):.2e}")

# --- Spectrogram (STFT) ---
np.random.seed(42)
fs = 1000
t_audio = np.linspace(0, 5, 5 * fs)
# Chirp signal: frequency increases over time
chirp = np.sin(2 * np.pi * (10 + 100 * t_audio / 5) * t_audio)

f, t_spec, Sxx = spectrogram(chirp, fs=fs, nperseg=128, noverlap=96)
print(f"Spectrogram shape: {Sxx.shape}")  # (frequencies, time segments)

# --- DCT (JPEG-style compression) ---
block = np.random.randn(8, 8)
dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')  # 2D DCT

# Zero out high-frequency coefficients (compress)
threshold = 0.5
dct_compressed = dct_block * (np.abs(dct_block) > threshold)

# Reconstruct
reconstructed = idct(idct(dct_compressed.T, norm='ortho').T, norm='ortho')
compression_ratio = np.sum(np.abs(dct_block) > threshold) / dct_block.size
print(f"DCT compression ratio: {compression_ratio:.1%} of coefficients kept")

# --- From Scratch: DFT (O(N^2), for demonstration) ---
def dft_naive(x):
    N = len(x)
    X = np.zeros(N, dtype=complex)
    for k in range(N):
        for n in range(N):
            X[k] += x[n] * np.exp(-2j * np.pi * k * n / N)
    return X

x_test = np.array([1.0, 0.0, -1.0, 0.0])
X_naive = dft_naive(x_test)
X_fft = fft(x_test)
print(f"Naive DFT vs FFT: {np.allclose(X_naive, X_fft)}")

# --- From Scratch: FFT (Cooley-Tukey, recursive) ---
def fft_recursive(x):
    """Cooley-Tukey radix-2 FFT."""
    N = len(x)
    if N <= 1:
        return x
    assert N % 2 == 0, "N must be power of 2 for this implementation"

    even = fft_recursive(x[0::2])
    odd = fft_recursive(x[1::2])

    factor = np.exp(-2j * np.pi * np.arange(N) / N)
    return np.concatenate([even + factor[:N//2] * odd,
                           even + factor[N//2:] * odd])

# Test with power-of-2 signal
x_fft_test = np.random.randn(1024)
X1 = fft_recursive(x_fft_test)
X2 = fft(x_fft_test)
print(f"Recursive FFT matches scipy: {np.allclose(X1, X2)}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Convolution theorem:** "How can FFT accelerate convolution in CNNs?" Direct: $O(K^2 N)$. FFT: $O(N \log N)$. For large kernels, FFT dominates. For 1×1 and 3×3 kernels (common in modern CNNs), direct convolution is faster due to overhead.
    - **FFT complexity:** "Explain the Cooley-Tukey FFT algorithm." Split into even and odd indices, recurse. The $O(N \log N)$ comes from $\log N$ levels of $N$ operations each.
    - **Spectrogram interpretation:** "Your audio classifier fails on noisy recordings. How would you preprocess?" Compute spectrogram, apply frequency masking, augment with noise.

**Common question phrasings:**

- "Walk me through the convolution theorem and its practical implications."
- "Why does JPEG use DCT instead of DFT?"
- "Your 2D convolution is too slow. How can FFT help?"

## Common Follow-Up Questions

- **Q: When would you NOT use FFT-based convolution?**
  A: For small kernels (1×1, 3×3, 5×5). The FFT overhead (forward/backward transforms, complex arithmetic) outweighs the savings. Most modern CNNs use small kernels specifically so they can stay in the spatial domain.

- **Q: What is spectral leakage and how do you mitigate it?**
  A: When the signal isn't perfectly periodic within the window, energy at one frequency "leaks" to neighboring frequencies. Window functions (Hann, Hamming, Blackman) taper the edges to reduce leakage at the cost of wider main lobes.

- **Q: How does the Fourier transform relate to convolutions in neural networks?**
  A: Mathematically, convolution layers compute cross-correlation, which is convolution with a flipped kernel. FFT can accelerate this for large kernels. Some architectures (GFNet, FFC) operate directly in the frequency domain via spectral transforms.

- **Q: What's the connection between the Fourier transform and the Laplace transform?**
  A: Fourier uses $e^{-j\omega t}$ (pure sinusoids), while Laplace uses $e^{-st}$ for complex $s$ (exponentially growing/decaying sinusoids). Laplace is more general (includes Fourier on the imaginary axis). Laplace is used for stability analysis of dynamical systems; Fourier is used for signal processing.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Forgetting to account for FFT normalization. Different libraries normalize differently — `numpy.fft.fft` doesn't normalize, `scipy.fft.fft` doesn't either. The inverse handles it. Always check: `ifft(fft(x)) ≈ x`.
    - **Mistake:** Applying FFT to non-power-of-2 signals without zero-padding. The radix-2 FFT works on lengths that are powers of 2. Most modern implementations handle arbitrary lengths, but powers of 2 are still fastest.
    - **Mistake:** Confusing the DFT frequency axis. For a signal sampled at $F_s$ Hz of length $N$, the $k$-th frequency bin is $k \cdot F_s / N$ Hz. The Nyquist limit is $F_s/2$ — frequencies above this are aliased.
    - **Mistake:** Using FFT convolution on images without boundary handling. FFT convolution is circular by default — the image wraps around. Pad with zeros (or reflect) to get linear convolution.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"fourier-transforms","label":"Fourier Transforms","url":"./"},"next":[{"id":"graph-theory-foundations","label":"Graph Theory","url":"./graph-theory-foundations.md"}],"prereqs":[{"id":"entropy-kl-divergence","label":"Entropy &amp; KL Divergence","url":"./entropy-kl-divergence.md","desc":"Signal and information concepts"},{"id":"multivariable-calculus","label":"Multivariable Calculus","url":"../calculus/multivariable-calculus.md","desc":"Complex analysis basics"}],"related":[{"id":"convolution","label":"Convolution","url":"../../deep-learning/neural-network-basics/convolution.md","desc":"CNN operations"},{"id":"audio-deep-learning","label":"Audio Deep Learning","url":"../../deep-learning/multimodal/audio.md","desc":"Spectrograms as model input"},{"id":"signal-processing","label":"Signal Processing","url":"../../ml-system-design/data-engineering/signal-processing.md","desc":"Preprocessing pipelines"}]}'></div>

## References

- Cooley, J. W. & Tukey, J. W. (1965). *An Algorithm for the Machine Calculation of Complex Fourier Series.* (The FFT paper.)
- Oppenheim, A. V. & Schafer, R. W. (1999). *Discrete-Time Signal Processing.* (Comprehensive reference.)
- Brigham, E. O. (1988). *The Fast Fourier Transform and Its Applications.*
- Smith, J. O. (2007). *Mathematics of the Discrete Fourier Transform.*

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the computational complexity advantage of the FFT over the naive DFT?", "options": ["FFT is O(N) vs DFT O(N log N)", "FFT is O(N log N) vs DFT O(N^2) for N-point transforms", "FFT is O(N^2) vs DFT O(N log N)", "They have the same complexity but FFT uses less memory"], "correct": 1, "explanation": "The naive DFT requires O(N^2) operations: N outputs, each summing N terms. The FFT exploits the symmetry of the complex exponential to achieve O(N log N) via divide-and-conquer. For N=1024, this is 1M vs 10K operations."}, {"question": "What does the convolution theorem state?", "options": ["Convolution in time equals convolution in frequency", "Convolution in time equals pointwise multiplication in frequency", "Multiplication in time equals multiplication in frequency", "Convolution and correlation are identical"], "correct": 1, "explanation": "The convolution theorem: F{x * h} = F{x} * F{h}. Convolution in the time/spatial domain corresponds to pointwise multiplication in the frequency domain. This is why FFT can accelerate convolution for large kernels."}, {"question": "Why does JPEG use the Discrete Cosine Transform (DCT) instead of the DFT?", "options": ["DCT is faster to compute", "DCT uses only cosine basis functions and implicitly assumes even extension at boundaries, which reduces spectral leakage and concentrates energy in fewer coefficients", "DCT produces complex outputs that compress better", "DCT is lossless while DFT is lossy"], "correct": 1, "explanation": "The DCT uses only cosine basis functions (real-valued) and implicitly assumes the signal is evenly extended at its boundaries. This avoids the artificial discontinuities that DFT sees, resulting in less spectral leakage. More of the signal energy is concentrated in fewer DCT coefficients, enabling better compression through quantization."}, {"question": "What is a spectrogram and how is it computed?", "options": ["A spectrogram is a 3D plot of the original signal", "A spectrogram is created by computing the Short-Time Fourier Transform (STFT) — applying the FFT to windowed segments of the signal — producing a 2D time-frequency representation", "A spectrogram is the inverse Fourier transform", "A spectrogram is the same as the power spectrum"], "correct": 1, "explanation": "A spectrogram computes the STFT: split the signal into overlapping time windows, multiply each by a window function (Hann, Hamming), compute the FFT of each window, and stack the magnitude spectra as columns. The result is a 2D image: time on x-axis, frequency on y-axis, magnitude as color."}, {"question": "What FFT improvement is needed to handle arbitrary length inputs?", "options": ["Zero-pad to the next power of 2 before applying the radix-2 FFT", "Use the Bluestein&#39;s algorithm which handles any length via convolution", "Both A and B are valid approaches", "FFT cannot handle non-power-of-2 lengths"], "correct": 2, "explanation": "Zero-padding to a power of 2 is the simplest approach but changes the effective frequency bins. Bluestein&#39;s algorithm (also called the chirp Z-transform) handles any length by converting the DFT to a convolution, which can then be computed via FFT. Modern libraries (FFTW, scipy) handle arbitrary lengths efficiently."}]'></div>

<div class="flashcard-deck" data-deck-id="fourier-transforms" data-cards='[
  {"front": "What is the DFT and what does each coefficient represent?", "back": "X[k] = sum x[n] exp(-j 2pi kn / N). Each X[k] is the amplitude and phase of frequency component k * Fs / N Hz in the signal."},
  {"front": "How does the FFT achieve O(N log N) complexity?", "back": "Cooley-Tukey: split DFT into even and odd indices recursively. Each level does O(N) work, and there are log N levels."},
  {"front": "What does the convolution theorem say?", "back": "Convolution in time = pointwise multiplication in frequency: F{x * h} = F{x} * F{h}. Enables O(N log N) convolution."},
  {"front": "What is a spectrogram and how do you compute it?", "back": "STFT applied to sliding windows. Split signal, window, FFT each window, stack magnitude spectra. Time on x, frequency on y."},
  {"front": "Why does JPEG use DCT instead of DFT?", "back": "DCT has no boundary discontinuity (even extension assumption), concentrating energy into fewer coefficients. Better for compression."},
  {"front": "What is the Nyquist frequency?", "back": "The highest frequency representable at sampling rate Fs: Fs/2. Frequencies above Nyquist alias to lower frequencies."},
  {"front": "When would you NOT use FFT for convolution?", "back": "For small kernels (1x1, 3x3, 5x5). FFT overhead (transforms, complex math) exceeds savings. Modern CNNs use small kernels by design."}
]'></div>

