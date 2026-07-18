---
title: "Audio Fundamentals"
tags:
  - speech-audio
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Audio Fundamentals

## TL;DR

Audio is a 1D pressure waveform. Computers record it by **sampling** — measuring amplitude at regular intervals (typically 16kHz–44.1kHz). The **Fourier Transform** decomposes the waveform into its frequency components; the **Short-Time Fourier Transform (STFT)** does this on overlapping windows to produce a time-frequency representation called a spectrogram. The **Mel spectrogram** warps frequency to the perceptual Mel scale, giving more resolution where humans hear best — this is the standard input for nearly all speech models. **MFCCs** compress the Mel spectrogram further via DCT, useful for traditional ASR but less common in deep learning.

## Intuition

Think of audio as a wiggly line — air pressure moving up and down over time. A loud sound is a big wiggle; a high-pitched sound is a fast wiggle. The Fourier Transform is like a prism: white light (the wiggly line) splits into a rainbow of frequencies (the spectrum). But speech changes over time — you need to know *when* a frequency happens, not just *that* it happens. That's the STFT: slice the audio into short chunks, prism each chunk, stack the results.

```mermaid
flowchart LR
    W[Raw Waveform\n1D, 16kHz] --> STFT[STFT\nSliding Window]
    STFT --> SPEC[Complex Spectrogram\nFreq × Time]
    SPEC --> POW[Power Spectrogram\n|X|²]
    POW --> MEL[Mel Filterbank\n80 bands]
    MEL --> LOG[Log Compression\nlog(x + ε)]
    LOG --> LM[Log-Mel Spectrogram\nModel Input]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Deep Dives

### Sampling and Quantization

When you digitize audio, you convert a continuous pressure wave into discrete samples. Two parameters control quality: **sample rate** (how many measurements per second) and **bit depth** (how precise each measurement is).

The **Nyquist Theorem** says you need at least twice the sample rate as the highest frequency you want to capture:

$$f_s \geq 2f_{\text{max}}$$


Read this as: to capture a 20kHz sound (the upper limit of human hearing), you need at least 40kHz sampling. That's why CD audio uses 44.1kHz — a safety margin above Nyquist.

| Symbol | Meaning |
|--------|---------|
| $f_s$ | sample rate (Hz) |
| $f_{\text{max}}$ | highest frequency in the signal |

**Mini-example:** Human speech contains frequencies up to about 8kHz. Nyquist says 16kHz is sufficient — which is why 16kHz is the standard sample rate for speech ML.

???+ eli5 "🧸 Explain Like I'm 5"
    Sampling is like drawing a squiggly line on a graph by connecting dots. If you place dots close together (high sample rate, 44 per thousand heartbeats), you capture every wiggle. If you space them far apart (low sample rate, 8 per thousand), you miss the quick wiggles — high sounds vanish. The Nyquist rule says: place dots at least twice as fast as the fastest wiggle you care about. For speech, that means 16,000 dots per second. For music, you need 44,100.

### The Fourier Transform

The Fourier Transform converts a time-domain signal into its frequency-domain representation. For a continuous signal:

$$\hat{f}(\xi) = \int_{-\infty}^{\infty} f(t) e^{-2\pi i t \xi} \, dt$$


What this means in practice: take your signal, multiply it by sine and cosine waves at every frequency, and sum. If a frequency is present in the signal, the product is large; if not, it cancels out.

| Symbol | Meaning |
|--------|---------|
| $f(t)$ | original time-domain signal |
| $\hat{f}(\xi)$ | frequency-domain representation at frequency $\xi$ |
| $e^{-2\pi i t \xi}$ | complex sinusoid (sine + cosine) at frequency $\xi$ |

For digital audio, we use the **Discrete Fourier Transform (DFT)**:

$$X[k] = \sum_{n=0}^{N-1} x[n] \, e^{-2\pi i k n / N}$$


The **Fast Fourier Transform (FFT)** computes this in $O(N \log N)$ instead of $O(N^2)$. An FFT on 1024 samples takes ~10,000 operations instead of ~1,000,000.

**Mini-example:** A pure 440Hz sine wave sampled at 16kHz for 1024 samples. The FFT output shows a single large peak at bin $k = (440 \times 1024) / 16000 \approx 28$. All other bins near zero.

???+ eli5 "🧸 Explain Like I'm 5"
    The Fourier Transform is a high-speed matching game. You have a secret number sequence (the audio). You also have a big book of pattern cards, each printed with a wavy line at a different speed — slow waves for low sounds, fast waves for high sounds. For each card, you lay it over the secret sequence and check how well they line up. When a card matches a pattern hiding in the secret sequence, the match score is high. The FFT is a clever shortcut that checks all cards at once instead of one-by-one — it's like having a friend who can tell you *which* patterns are hiding just by glancing at the whole book.

### Short-Time Fourier Transform (STFT)

Speech changes constantly. A single FFT of the whole recording tells you the average frequencies — useless for understanding. The STFT applies FFTs to overlapping windows:

$$X(m, k) = \sum_{n=0}^{N-1} x[n + mH] \, w[n] \, e^{-2\pi i k n / N}$$


Operationally, this says: take a window of $N$ samples, apply a window function $w[n]$ (tapering edges to avoid artifacts), compute the FFT, shift the window by $H$ samples (the hop length), repeat.

| Symbol | Meaning |
|--------|---------|
| $m$ | frame index |
| $k$ | frequency bin index |
| $H$ | hop length (samples between frames) |
| $w[n]$ | window function (e.g., Hann window) |
| $N$ | FFT size (window length) |

**Typical parameters:** 25ms window ($N = 400$ at 16kHz), 10ms hop ($H = 160$), 1024-point FFT (zero-padded) → 513 frequency bins per frame.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine watching a movie but only seeing one snapshot per minute — you'd miss the plot. The STFT takes snapshots many times per second. For speech, it takes a 25-millisecond snapshot, then shifts 10 milliseconds forward, takes another, and so on. Each snapshot reveals which frequencies are loud at that moment. Stacking them side-by-side creates a picture called a spectrogram: time runs left to right, frequency runs bottom to top, and brightness shows loudness.

### The Power Spectrogram

From the complex STFT output, we discard phase (for most speech models) and keep magnitude:

$$P(m, k) = |X(m, k)|^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    The STFT gives you a complex number at each (time frame, frequency bin) — it has a
    magnitude and a phase. Phase tells you where the wave is in its cycle, which mostly
    doesn't matter for understanding speech or music content. Magnitude squared gives power:
    how much energy is at that frequency at that moment. The power spectrogram is the resulting
    2D grid — rows are frequency buckets, columns are time frames, and each cell's brightness
    is the energy. It looks like a heatmap. Speech looks like horizontal stripes (vocal
    harmonics); music looks like bright flashes at note frequencies.

Each value represents the energy at frequency $k$ during frame $m$. This is a 2D image: time on the x-axis, frequency on the y-axis, color representing energy. But linear frequency over-represents high frequencies that humans can't distinguish.

### Mel Spectrogram

Human pitch perception is **logarithmic** — we can tell 100Hz from 200Hz easily, but not 10,000Hz from 10,100Hz. The Mel scale captures this:

$$\text{Mel}(f) = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)$$


Read this as: take the linear frequency, scale it so that equal distances on the Mel axis correspond to equal perceptual differences. The breakpoint near 700Hz separates approximately-linear from logarithmic behavior.

We apply triangular filters spaced evenly on the Mel scale, then sum the power spectrogram energy within each filter bank. This collapses the 513 frequency bins into typically 80 Mel bands:

$$X_{\text{mel}}(m, i) = \sum_{k=0}^{N/2} P(m, k) \cdot H_i(k)$$


where $H_i(k)$ is the triangular Mel filter for band $i$.

| Symbol | Meaning |
|--------|---------|
| $H_i(k)$ | triangular filter for Mel band $i$ |
| $i$ | Mel band index (0–79 for 80-band) |
| $P(m, k)$ | power spectrogram |

**Mini-example:** A 1kHz tone maps to Mel(1000) = 2595 × log10(1 + 1000/700) ≈ 1000 Mel. An 8kHz tone maps to Mel(8000) ≈ 2844 Mel. The ratio 8× in frequency becomes 2.8× in Mel, compressing the high range.

???+ eli5 "🧸 Explain Like I'm 5"
    Your ear is amazing at picking apart low rumbles and voices, but two very high whistles sound almost the same. The Mel scale copies this trick: it gives many fine-grained buckets to low sounds and few broad buckets to high sounds. The conversion formula squishes high numbers together and stretches low numbers apart, with a hinge point near 700 Hz. The triangular filters are like mixing buckets of paint — each bucket collects the energy from a range of neighboring frequencies and pours them into one Mel band.

### Log Compression and MFCCs

The final step: take the logarithm to compress the dynamic range (loud sounds vs. quiet sounds span orders of magnitude):

$$X_{\log\text{-mel}}(m, i) = \log(X_{\text{mel}}(m, i) + \epsilon)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Sound volume spans a huge range — a whisper might be 0.001 in energy, a shout might be
    1000. If you feed raw energy values to a neural network, the loud parts dominate and the
    quiet parts become invisible. Taking the log squishes this range: log(0.001) ≈ −7,
    log(1000) ≈ 7 — now everything is in a comfortable range. The ε = 10⁻⁹ is just a tiny
    constant to avoid log(0) — the log of zero is negative infinity, which would break things.
    This is the final step before feeding audio to most speech models.

with $\epsilon = 10^{-9}$ to avoid $\log(0)$.

**MFCCs** (Mel-Frequency Cepstral Coefficients) go one step further: apply the Discrete Cosine Transform (DCT) to decorrelate the Mel bands. The first 13 MFCCs capture the spectral envelope (vocal tract shape), while higher coefficients capture finer detail. Deep learning models typically skip MFCCs and use log-Mel directly.

## Code Implementation

### From Scratch: Spectrogram Computation

```python
import numpy as np
import matplotlib.pyplot as plt

def stft(waveform, n_fft=400, hop_length=160, window='hann'):
    N = len(waveform)
    if window == 'hann':
        win = np.hanning(n_fft)
    else:
        win = np.ones(n_fft)

    frames = []
    for start in range(0, N - n_fft + 1, hop_length):
        segment = waveform[start:start + n_fft] * win
        spectrum = np.fft.rfft(segment, n=n_fft)
        frames.append(spectrum)
    return np.array(frames).T  # shape: [freq_bins, time_frames]

def power_spectrogram(stft_output):
    return np.abs(stft_output) ** 2

def mel_filterbank(n_mels=80, n_fft=400, sr=16000, fmin=0, fmax=8000):
    mel_points = 2595 * np.log10(1 + np.linspace(fmin, fmax, n_mels + 2) / 700)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    filters = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        left = bins[i - 1]
        center = bins[i]
        right = bins[i + 1]
        filters[i - 1, left:center] = np.linspace(0, 1, center - left)
        filters[i - 1, center:right] = np.linspace(1, 0, right - center)
    return filters

def log_mel_spectrogram(waveform, sr=16000, n_mels=80, n_fft=400, hop_length=160):
    S = stft(waveform, n_fft, hop_length)
    P = power_spectrogram(S)
    filters = mel_filterbank(n_mels, n_fft, sr)
    mel = filters @ P
    return np.log(mel + 1e-9)

# Generate a test signal: 440Hz + 880Hz tones
sr = 16000
t = np.linspace(0, 1.0, sr)
signal = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)

mel_spec = log_mel_spectrogram(signal, sr=sr)
print(f"Mel spectrogram shape: {mel_spec.shape}")  # (80, time_frames)

# The two tones produce distinct energy bands in the Mel spectrogram
```

### Using Torchaudio

```python
import torch
import torchaudio

waveform, sample_rate = torchaudio.load("audio.wav")

# Resample to 16kHz if needed
if sample_rate != 16000:
    waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    sample_rate = 16000

# Compute log-Mel spectrogram
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=sample_rate,
    n_mels=80,
    n_fft=400,
    hop_length=160,
    win_length=400,
    power=2.0,  # power spectrogram
)
mel_spec = mel_transform(waveform)  # [channels, n_mels, time]
log_mel = torch.log(mel_spec + 1e-9)
print(f"Log-Mel shape: {log_mel.shape}")

# Compute MFCCs
mfcc_transform = torchaudio.transforms.MFCC(
    sample_rate=sample_rate,
    n_mfcc=13,
    melkwargs={"n_mels": 80, "n_fft": 400, "hop_length": 160},
)
mfccs = mfcc_transform(waveform)
print(f"MFCC shape: {mfccs.shape}")
```

## Interview Angle

- **"Explain the Nyquist Theorem and why 16kHz is standard for speech."** — Nyquist says sample at 2× the highest frequency. Speech maxes out at 8kHz, so 16kHz is sufficient. Music needs 44.1kHz because it goes up to 20kHz.
- **"Why Mel spectrograms instead of raw waveforms?"** — Mel spectrograms compress 16,000 samples/second into 80 × ~100 frames/second, a 200× reduction. They focus resolution on perceptually important frequencies. But they discard phase — raw-waveform models (wav2vec 2.0) can outperform them when phase matters.
- **"What's the difference between a spectrogram and a Mel spectrogram?"** — A spectrogram has linear frequency bins; a Mel spectrogram bins them non-linearly to match human pitch perception. Mel spectrograms are smaller (80 bands vs 513 for a 1024-point FFT) and work better for speech.
- **"Why does the STFT need a window function?"** — Without a window (or with a rectangular window), the sharp edges of each frame create spectral leakage — energy from a single frequency spreads across adjacent bins. Hann windows taper edges smoothly, trading some frequency resolution for cleaner measurements.
- **"When would you use MFCCs instead of log-Mel?"** — MFCCs were standard for GMM-HMM ASR because the DCT decorrelates features (GMMs assume independence). Deep neural networks don't need decorrelated inputs, so log-Mel is preferred. MFCCs still appear in speaker recognition and some phonetics applications.
- **"What happens if you reduce the hop length?"** — More frames per second, better time resolution for transient sounds, but more computation and larger spectrograms. Standard is 10ms (160 samples at 16kHz).

## Common Mistakes

- **Feeding different sample rates to a model.** Whisper expects 16kHz. EnCodec expects 24kHz. If you feed 44.1kHz, you get aliasing or outright failure. Always resample to the model's expected rate.
- **Ignoring channel count.** Stereo audio has two channels. Most speech models expect mono. If you average stereo to mono improperly, phase cancellation can destroy the signal.
- **Using linear spectrograms when Mel works better.** Linear spectrograms over-represent high frequencies. Models trained on Mel spectrograms converge faster and generalize better for speech tasks.
- **Normalizing audio inconsistently.** Peak normalization vs. RMS normalization vs. no normalization all produce different inputs. Match the training pipeline.
- **Assuming STFT parameters are universal.** 25ms window, 10ms hop, 80 Mel bands is the *speech* standard. Music models might use 50ms windows, 256 Mel bands, or CQT (Constant-Q Transform) instead.

## Connections

- **→ [Speech Recognition](../speech-audio/speech-recognition.md):** Mel spectrograms are the input for Whisper, Wav2Vec 2.0, and nearly every ASR model.
- **→ [Text-to-Speech](../speech-audio/text-to-speech.md):** Vocoders reconstruct waveforms from spectrograms; TTS models generate spectrograms from text.
- **→ [Speaker Recognition](../speech-audio/speaker-recognition.md):** Speaker embeddings can be extracted from any of these representations; Mel filterbanks are a common starting point.
- **→ [Audio Language Models](../speech-audio/audio-language-models.md):** Neural codecs replace spectrograms entirely — they compress raw waveforms into discrete tokens.
- **→ [Multimodal Speech & Audio](../../genai/multimodal/speech-audio.md):** The Mel spectrogram section in the overview page shows the full STFT → Mel pipeline.

## References

- [Oppenheim & Schafer, Discrete-Time Signal Processing](https://www.pearson.com/en-us/subject-catalog/p/discrete-time-signal-processing/P200000003467) — The canonical DSP textbook
- [librosa Documentation](https://librosa.org/doc/latest/index.html) — Python audio analysis library
- [Mel Frequency Cepstral Coefficients (MFCCs)](https://practicalcryptography.com/miscellaneous/machine-learning/guide-mel-frequency-cepstral-coefficients-mfccs/) — Practical guide with visual explanations

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "Why is 16kHz the standard sample rate for speech ML?",
    "options": [
      "It is the minimum required by the MP3 audio format",
      "The Nyquist Theorem requires sampling at 2x the max frequency, and speech frequencies go up to ~8kHz",
      "16kHz was chosen arbitrarily by early telecommunication standards",
      "Human hearing cuts off at 8kHz, so 16kHz captures everything humans can hear"
    ],
    "correct": 1,
    "explanation": "The Nyquist Theorem states you need at least twice the highest frequency in the signal. Human speech contains meaningful frequencies up to about 8kHz, so 16kHz sampling is sufficient. Music extends to 20kHz, requiring 44.1kHz."
  },
  {
    "question": "What does the Short-Time Fourier Transform (STFT) add over a regular FFT?",
    "options": [
      "It reduces the computational complexity from O(N log N) to O(N)",
      "It preserves phase information that the FFT discards",
      "It applies the FFT over overlapping windows to capture how frequency content changes over time",
      "It converts the signal from the frequency domain back to the time domain"
    ],
    "correct": 2,
    "explanation": "A single FFT of the entire signal gives average frequency content — useless for time-varying signals like speech. The STFT applies FFTs to overlapping short windows, producing a time-frequency representation (spectrogram) that shows when each frequency occurs."
  },
  {
    "question": "What is the purpose of the Mel scale in audio processing?",
    "options": [
      "To increase the frequency resolution uniformly across all frequencies",
      "To warp the frequency axis so it matches human pitch perception — more resolution at low frequencies, less at high frequencies",
      "To compress the dynamic range of audio signals for storage efficiency",
      "To convert between linear and logarithmic amplitude scales"
    ],
    "correct": 1,
    "explanation": "The Mel scale models human pitch perception: we can easily distinguish 100Hz from 200Hz, but not 10,000Hz from 10,100Hz. The Mel filterbank allocates more bins to low frequencies and fewer to high frequencies, matching how our ears work."
  },
  {
    "question": "Why do deep learning speech models typically use log-Mel spectrograms instead of MFCCs?",
    "options": [
      "MFCCs require more computation to extract than log-Mel spectrograms",
      "Deep neural networks don&#39;t need the decorrelated features that MFCCs provide, and log-Mel preserves more information",
      "MFCCs cannot be computed in real-time while log-Mel can",
      "Log-Mel spectrograms are smaller in size, reducing memory usage"
    ],
    "correct": 1,
    "explanation": "MFCCs apply a DCT to decorrelate Mel bands — useful for GMM-HMM models that assume independent features. Deep neural networks can learn correlations directly, so the extra DCT step discards information without benefit."
  },
  {
    "question": "What is spectral leakage and how do window functions mitigate it?",
    "options": [
      "Spectral leakage is the loss of high frequencies during resampling; window functions fix it by interpolating",
      "Spectral leakage is energy from one frequency spreading into adjacent bins due to frame boundary discontinuities; window functions taper edges to reduce this",
      "Spectral leakage happens when the sample rate is too low; window functions compensate by padding zeros",
      "Spectral leakage occurs in the Mel filterbank when adjacent bands overlap; triangular windows prevent it"
    ],
    "correct": 1,
    "explanation": "When you cut a waveform into frames, the sharp edges create discontinuities that spread energy across the frequency domain. A window function (like Hann) tapers the edges smoothly, reducing spectral leakage at the cost of slightly wider main lobes (less frequency resolution)."
  }
]'></div>

