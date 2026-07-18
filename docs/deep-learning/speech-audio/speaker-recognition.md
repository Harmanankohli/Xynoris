---
title: "Speaker Recognition"
tags:
  - speech-audio
  - "difficulty: intermediate"
  - "company: google"
last_reviewed: 2026-07
---

# Speaker Recognition

## TL;DR

Speaker recognition determines *who* is speaking, not *what* they said. Three tasks exist: **verification** (is this the claimed speaker? 1:1), **identification** (which speaker from a set? 1:N), and **diarization** (who spoke when?). The standard approach extracts a fixed-dimensional **speaker embedding** (x-vector, d-vector) from variable-length speech, then compares embeddings via cosine similarity or a PLDA scoring backend. Modern systems use end-to-end neural architectures with margin-based losses (AM-Softmax, ArcFace) that learn speaker-discriminative embeddings. The frontier is **text-independent, noise-robust, short-utterance** speaker recognition — verifying identity from <1 second of speech in a noisy environment.

## Intuition

Your voice is like your fingerprint — unique to you based on your vocal tract shape, larynx size, and learned speaking habits. Speaker recognition converts voice into a fixed-length vector (embedding) that acts like your vocal ID card. Verification is like checking a passport photo against your face — compare the embedding from the speech to the stored enrollment embedding. The challenge: your voice changes (you have a cold, you're tired, the room is noisy), so the system must be forgiving enough to accept you but strict enough to reject impostors.

```mermaid
flowchart LR
    AUDIO[Speech Audio] --> FE[Feature\nExtractor]
    FE --> EM[Embedding\nModel]
    EM --> EMB[Speaker\nEmbedding]
    EMB --> COMP[Comparison\nCosine / PLDA]
    ENROLL[Enrolled\nSpeaker Embeddings] --> COMP
    COMP --> DECISION[Accept / Reject\nor Top-K Match]

    subgraph Verification
        EMB -->|1:1| COMP
        COMP -->|threshold| DECISION
    end

    subgraph Identification
        EMB -->|1:N| COMP
        COMP -->|argmax| DECISION
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Deep Dives

### Speaker Embedding Extraction

The core of modern speaker recognition is a deep neural network that maps variable-length speech to a fixed-dimensional embedding:

$$\mathbf{e} = f_\theta(\mathbf{X}) \in \mathbb{R}^D$$

???+ eli5 "🧸 Explain Like I'm 5"
    Every person's voice has a unique fingerprint — not just accent and pitch, but subtle
    patterns in how formants are shaped, how transitions between sounds are made. A speaker
    encoder reads your audio frame by frame, then collapses all those frames into a single
    D-dimensional vector e — the "voiceprint." Training pushes vectors from the same speaker
    close together and vectors from different speakers far apart. At inference, you enroll by
    computing your voiceprint and comparing to a stored reference: if the cosine similarity
    is above a threshold, it's you.

In plain terms: take a sequence of acoustic features $\mathbf{X}$ (typically MFCCs or Mel filterbanks), pass them through a neural network, aggregate over time (via mean pooling or attention), and produce a $D$-dimensional vector $\mathbf{e}$ that captures speaker identity.

| Symbol | Meaning |
|--------|---------|
| $\mathbf{X}$ | acoustic feature sequence ($T \times F$) |
| $f_\theta$ | neural network with learnable parameters $\theta$ |
| $\mathbf{e}$ | speaker embedding vector (e.g., 512-D) |
| $D$ | embedding dimension |

### x-Vectors (TDNN)

The x-vector architecture (Snyder et al., 2018) uses a **Time-Delay Neural Network (TDNN)** — a 1D CNN with dilated convolutions that captures long-range temporal dependencies:

```mermaid
flowchart LR
    MFCC[MFCC Features\nT × 23] --> TDNN1[TDNN Layer 1\n5 frames context]
    TDNN1 --> TDNN2[TDNN Layer 2\nFrame t-2, t, t+2]
    TDNN2 --> TDNN3[TDNN Layer 3\nFrame t-3, t, t+3]
    TDNN3 --> TDNN4[TDNN Layer 4\nFrame t-4, t, t+4]
    TDNN4 --> TDNN5[TDNN Layer 5\nFull context]
    TDNN5 --> POOL[Statistics Pooling\nMean + StdDev]
    POOL --> EMBED[Embedding Layer\n512-D]
    EMBED --> CLASS[Speaker Classification\nSoftmax]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Statistics Pooling** aggregates the frame-level outputs into an utterance-level representation. Instead of just averaging, it computes both the mean and standard deviation:

$$\mu = \frac{1}{T} \sum_{t=1}^{T} \mathbf{h}_t, \quad \sigma^2 = \frac{1}{T} \sum_{t=1}^{T} (\mathbf{h}_t - \mu)^2$$

The speaker embedding is then the concatenation of mean and variance — a single vector twice the width of one frame representation ($2H$ dimensions total):

$$\mathbf{e} = [\mu; \sigma^2] \in \mathbb{R}^{2H}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Statistics pooling asks: "given all the frame-level features from this utterance, what
    single vector summarizes the speaker?" Just taking the mean captures the average vocal
    tract shape but misses how variable or consistent the speaker is. The standard deviation
    captures that variability: a speaker who always speaks the same way has low σ; an expressive
    speaker has high σ. By concatenating [mean; variance], you get a vector that captures both
    the central tendency AND the characteristic variability of the voice. This simple pooling
    is what made x-vectors so effective — it's richer than average pooling but trivially
    computed in a single pass over the sequence.

This 2x expansion captures both the "average" and "variation" of the speaker's voice.

| Symbol | Meaning |
|--------|---------|
| $\mathbf{h}_t$ | frame-level output at time $t$ (dimension $H$) |
| $\mu$ | mean vector across time |
| $\sigma^2$ | variance vector across time |

### Margin-Based Losses

Training speaker embeddings requires separating speakers in embedding space. Softmax works but doesn't enforce margin between classes. **Additive Margin Softmax (AM-Softmax)** and **ArcFace** fix this:

$$\mathcal{L}_{\text{AM}} = -\log \frac{e^{s \cdot (\cos \theta_y - m)}}{e^{s \cdot (\cos \theta_y - m)} + \sum_{j \neq y} e^{s \cdot \cos \theta_j}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Standard softmax says: be closer to your correct speaker's centroid than to any other.
    AM-Softmax adds an extra challenge: be margin m closer (in cosine similarity) than the
    threshold. It's like grading on a stricter curve — you not only need to be closest to
    the right speaker, you need to be m units more similar than the minimum passing bar.
    The scale factor s amplifies the differences, making the softmax sharper. This forces
    the learned embeddings to cluster much more tightly per speaker with wider gaps between
    speakers, resulting in better discrimination at inference time — especially for short
    utterances where the margin matters most.

Read this as: standard softmax pushes the embedding toward the correct speaker's centroid. AM-Softmax additionally requires the embedding to be at least margin $m$ closer (in cosine) to the correct centroid than any other centroid. This creates more separated, discriminative embeddings.

| Symbol | Meaning |
|--------|---------|
| $\theta_y$ | angle between embedding and correct class weight |
| $\theta_j$ | angle between embedding and weight of class $j$ |
| $s$ | scale factor (typically 30) |
| $m$ | margin (typically 0.2–0.4) |
| $\cos \theta_y - m$ | penalized similarity — forces larger separation |

**Mini-example:** Embedding makes angle 30° with correct speaker centroid, 50° with wrong one. Cosine similarities: 0.87 (correct), 0.64 (wrong). With margin $m=0.3$, correct becomes $0.87-0.3=0.57$, wrong stays $0.64$. The model is pushed to make the correct angle much smaller than all wrong ones.

### PLDA Scoring (Probabilistic Linear Discriminant Analysis)

PLDA models speaker and channel variability explicitly:

$$P(\mathbf{e}_1, \mathbf{e}_2 \mid H_{\text{same}}) = \mathcal{N}\left(\begin{bmatrix} \mathbf{e}_1 \\ \mathbf{e}_2 \end{bmatrix}; \begin{bmatrix} \mu \\ \mu \end{bmatrix}, \begin{bmatrix} \mathbf{\Sigma}_t & \mathbf{\Sigma}_s \\ \mathbf{\Sigma}_s & \mathbf{\Sigma}_t \end{bmatrix}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    PLDA is a probabilistic model for verifying if two voice samples come from the same
    speaker. Each embedding = speaker identity + recording channel noise. PLDA separates
    these two sources of variation. For two embeddings e_1 and e_2 from the same speaker,
    they share the same speaker factor — modeled by the covariance Σ_s (the off-diagonal
    block). For different speakers, the covariance is Σ_t (within-trial noise only).
    Verification computes a log-likelihood ratio: how much more probable are these two
    embeddings under "same speaker" than "different speakers"? PLDA is a classical approach
    that works especially well when labeled enrollment data is limited.

In plain terms: if two embeddings come from the same speaker, they should share the same speaker factor (strong covariance). If from different speakers, the covariance is weaker. The PLDA likelihood ratio scores the evidence for "same speaker" vs. "different speaker."

### Text-Dependent vs. Text-Independent

| Aspect | Text-Dependent | Text-Independent |
|--------|---------------|-----------------|
| **Requirements** | Same phrase for enrollment and verification | Any speech content |
| **Accuracy** | Higher (content is a known constant) | Lower (must factor out content) |
| **Use case** | Phone unlock ("Hey Siri"), banking | Forensic, passive monitoring |
| **Example system** | GMM-UBM with phrase-specific models | x-vectors, ECAPA-TDNN |

### Diarization: Who Spoke When?

Diarization segments an audio recording into speaker-homogeneous regions:

1. **VAD** → speech segments
2. **Speaker embedding extraction** per segment (every ~1.5s window)
3. **Clustering** (AHC, spectral clustering) to group segments by speaker
4. **Resegmentation** to refine boundaries

State-of-the-art: end-to-end neural diarization (EEND) replaces the pipeline with a single Transformer that directly predicts speaker labels per frame.

### Evaluation Metrics

- **EER** (Equal Error Rate): threshold where false accept rate = false reject rate. Lower is better. State-of-the-art: ~1-2% EER on VoxCeleb1.
- **minDCF** (Minimum Detection Cost Function): weighted cost of false accepts and false rejects. More realistic for applications (false accepts are usually more expensive).
- **DER** (Diarization Error Rate): for diarization — percent of time incorrectly assigned to speaker.

## Code Implementation

### Speaker Embedding with SpeechBrain

```python
from speechbrain.inference.speaker import SpeakerRecognition
import torchaudio

# Load pre-trained model (ECAPA-TDNN)
verification = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb",
)

# Extract speaker embedding
waveform_1, sr_1 = torchaudio.load("speaker_A_enrollment.wav")
embedding_1 = verification.encode_batch(waveform_1)
print(f"Embedding shape: {embedding_1.shape}")  # [1, 1, 192]

waveform_2, sr_2 = torchaudio.load("speaker_A_test.wav")
embedding_2 = verification.encode_batch(waveform_2)

# Compute similarity
score, prediction = verification.verify_files("speaker_A_enrollment.wav", "speaker_A_test.wav")
print(f"Similarity score: {score.item():.4f}")
print(f"Same speaker: {prediction}")

# Cross-speaker comparison
score_diff, _ = verification.verify_files("speaker_A_enrollment.wav", "speaker_B.wav")
print(f"Cross-speaker score: {score_diff.item():.4f}")

# Cosine similarity manually
cos_sim = torch.nn.functional.cosine_similarity(embedding_1, embedding_2)
print(f"Cosine similarity: {cos_sim.item():.4f}")
```

### Speaker Verification from Scratch (Simplified)

```python
import torch
import torch.nn as nn

class ECAPA_TDNN(nn.Module):
    """Simplified ECAPA-TDNN for illustration."""
    def __init__(self, n_mels=80, hidden_dim=512, emb_dim=192, num_speakers=1000):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, hidden_dim, kernel_size=5, padding=2)
        self.res2 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.res3 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )

        # Statistics pooling
        self.fc_mean = nn.Linear(hidden_dim, emb_dim)
        self.fc_std = nn.Linear(hidden_dim, emb_dim)

        # Classification head (for training)
        self.classifier = nn.Linear(emb_dim, num_speakers)

    def forward(self, x):
        # x: [B, n_mels, T]
        x = self.conv1(x).relu()
        x = self.res2(x).relu()
        x = self.res3(x).relu()

        # Statistics pooling
        mean = x.mean(dim=-1)          # [B, H]
        std = x.std(dim=-1)            # [B, H]
        embedding = torch.cat([
            self.fc_mean(mean),
            self.fc_std(std),
        ], dim=-1)  # [B, emb_dim]

        return embedding, self.classifier(embedding)

# Training loop (simplified)
model = ECAPA_TDNN(num_speakers=1000)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

# Each batch: (mel_spec, speaker_id)
for mel, speaker_id in dataloader:
    emb, logits = model(mel)
    loss = criterion(logits, speaker_id)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# At inference: use only the embedding, compare via cosine similarity
model.eval()
with torch.no_grad():
    emb1, _ = model(mel_enroll)  # enrollment
    emb2, _ = model(mel_test)    # test
    similarity = torch.cosine_similarity(emb1, emb2, dim=0)
    accept = similarity > 0.7  # threshold determined on validation set
```

### Diarization with pyannote

```python
from pyannote.audio import Pipeline

# Load pre-trained diarization pipeline
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")

# Run diarization
diarization = pipeline("meeting_audio.wav")

# Print results
for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"{turn.start:.1f}s - {turn.end:.1f}s: {speaker}")

# Get speaker timeline as dictionary
timeline = diarization.for_json()
print(timeline)
```

## Interview Angle

- **"How do speaker embeddings work?"** — A neural network maps variable-length speech to a fixed-dimensional vector. The embedding is trained with a classification loss where each speaker is a class. At inference, we discard the classifier and use the embedding directly — compare via cosine similarity or PLDA.
- **"What's the difference between verification, identification, and diarization?"** — Verification: 1:1 match (is this the claimed person?). Identification: 1:N match (who is this?). Diarization: segmentation (who spoke when?). Verification is the simplest and most common.
- **"How do you train a speaker recognition system?"** — Collect labeled speech data (VoxCeleb, CNCeleb). Extract features (MFCCs or Mel filterbanks). Train a model with margin-based softmax loss (AM-Softmax, ArcFace). Tune the threshold on a held-out set. Evaluate with EER and minDCF.
- **"What makes speaker recognition hard in practice?"** — Channel mismatch (enrollment on iPhone, test on laptop mic), noise, short utterances (<1s), speaker state changes (cold, aging), and voice disguise. Domain adaptation and data augmentation (noise, reverberation) help.
- **"How does PLDA improve over simple cosine scoring?"** — PLDA models speaker variability vs. channel variability statistically. Cosine scoring treats all dimensions equally; PLDA weights dimensions by their speaker-discriminative power. PLDA also provides a calibrated likelihood ratio, not just a similarity score.
- **"Why use margin-based losses for speaker embeddings?"** — Standard softmax produces embeddings that are separable but not necessarily well-separated — speakers near the decision boundary cause errors. Margin losses (AM-Softmax, ArcFace) push embeddings farther from decision boundaries, giving lower EER and better robustness to noise.
- **"How do you handle open-set speaker identification?"** — You can't just add new classifier heads for every new speaker. Instead, compare the test embedding against all enrolled embeddings: if the top match is below a similarity threshold, classify as "unknown." This requires a good threshold tuning process.

## Common Mistakes

- **Using content-based features for speaker recognition.** MFCCs capture vocal tract shape, but they're also influenced by phoneme content — the model might learn to recognize "what was said" instead of "who said it." Text-independent evaluation ensures the model generalizes across phrases.
- **Confusing diarization with speaker recognition.** Diarization segments audio by speaker identity without knowing who the speakers are. It's unsupervised clustering, not identification. You need both: diarization for "who spoke when" then identification for "who is that."
- **Not handling enrollment-test mismatch.** If enrollment is on a high-quality microphone and test is on a phone in a noisy cafe, EER can jump from 2% to 20%. Multi-condition training and channel compensation are essential.
- **Using the wrong threshold for the use case.** Accept too many impostors (low threshold) or reject too many genuine users (high threshold). The threshold should be set based on the relative cost of false accepts vs. false rejects in your specific application.
- **Assuming speaker embeddings are invariant.** Age, health (cold, sore throat), emotional state, and even time of day affect voice characteristics. Periodic re-enrollment and adaptive thresholds mitigate drift.

## Connections

- **→ [Audio Fundamentals](../speech-audio/audio-fundamentals.md):** Speaker recognition uses MFCCs and Mel filterbanks as input, with the same feature extraction pipeline.
- **→ [Speech Recognition](../speech-audio/speech-recognition.md):** ASR focuses on content (speaker-invariant); speaker recognition focuses on identity (content-invariant). They use different architectures but share the frontend.
- **→ [Voice Agents](../speech-audio/voice-agents.md):** Speaker recognition enables personalization ("Hey Siri, who am I?"), voice profiles, and fraud detection in voice agents.
- **→ [Text-to-Speech](../speech-audio/text-to-speech.md):** Speaker embeddings from recognition models are used for voice cloning in TTS. Same embedding, different task.
- **→ [Audio Language Models](../speech-audio/audio-language-models.md):** Audio LMs internally learn speaker representations and could replace dedicated speaker recognition models.
- **→ [Multimodal Speech & Audio](../../genai/multimodal/speech-audio.md):** The overview covers speaker-related topics and references embedding-based approaches.

## References

- [Snyder et al., X-Vectors: Robust DNN Embeddings for Speaker Recognition (2018)](https://www.danielpovey.com/files/2018_icassp_xvectors.pdf) — Original x-vector paper
- [VoxCeleb: A Large-Scale Speaker Identification Dataset (2018)](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/) — Standard benchmark dataset
- [SpeechBrain ECAPA-TDNN Implementation](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) — Pre-trained speaker recognition model
- [pyannote.audio: Neural Building Blocks for Speaker Diarization (2021)](https://github.com/pyannote/pyannote-audio) — Diarization toolkit

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the fundamental difference between speaker verification and speaker identification?",
    "options": [
      "Verification uses deep learning; identification uses traditional methods",
      "Verification is a 1:1 match (is this the claimed speaker?); identification is 1:N (who is this among enrolled speakers?)",
      "Verification requires text-dependent speech; identification is always text-independent",
      "Verification is used for security systems; identification is only used in forensics"
    ],
    "correct": 1,
    "explanation": "Verification answers &#39;is this the claimed person?&#39; — a binary decision comparing one embedding to one enrollment. Identification answers &#39;who is this?&#39; — finding the best match among N enrolled speakers. Verification is generally more accurate because the decision boundary is simpler (1 vs. rest)."
  },
  {
    "question": "What is statistics pooling in the x-vector architecture?",
    "options": [
      "A technique that selects the most informative frames and discards the rest",
      "Computing both the mean and standard deviation across all frame-level outputs, then concatenating them to form an utterance-level representation",
      "Applying PCA to reduce the dimensionality of frame-level features before pooling",
      "Weighted averaging where attention selects which frames to emphasize"
    ],
    "correct": 1,
    "explanation": "Statistics pooling computes per-dimension mean and variance across all time frames, then concatenates them (producing a 2H-dimensional vector from H-dimensional frame features). The mean captures the average speaker characteristic; the variance captures how much it varies — both are informative for speaker identity."
  },
  {
    "question": "Why do margin-based losses (AM-Softmax, ArcFace) improve speaker recognition over standard softmax?",
    "options": [
      "They use a larger model with more parameters, improving capacity",
      "They require less training data by using data augmentation internally",
      "They enforce a minimum angular margin between the embedding and all non-target class centers, creating more separated and discriminative embeddings",
      "They replace the embedding layer with a probabilistic model that handles uncertainty"
    ],
    "correct": 2,
    "explanation": "Standard softmax separates classes at the decision boundary but doesn&#39;t enforce intra-class compactness or inter-class margin. Margin-based losses subtract a penalty term from the target class logit, forcing the embedding to be significantly closer to the correct class centroid than to any wrong one. This reduces EER and improves generalization."
  },
  {
    "question": "What is the difference between text-dependent and text-independent speaker recognition?",
    "options": [
      "Text-dependent requires the same phrase for enrollment and test; text-independent works with any speech content",
      "Text-dependent is always more accurate but harder to deploy",
      "Text-dependent uses text embeddings; text-independent uses audio embeddings",
      "Text-dependent works for single speakers; text-independent works for multiple speakers simultaneously"
    ],
    "correct": 0,
    "explanation": "Text-dependent systems require the user to say a specific phrase (e.g., &#39;Hey Siri&#39;). The known content simplifies the problem — the model compares phonetics + voice. Text-independent systems work with any speech, so they must separate &#39;what&#39; from &#39;who&#39;, which is harder but more flexible for passive monitoring or forensic applications."
  },
  {
    "question": "What is speaker diarization and how does it relate to speaker recognition?",
    "options": [
      "Diarization identifies the exact speaker name; recognition determines if a specific speaker is present",
      "Diarization segments audio into speaker-homogeneous regions (&#39;who spoke when&#39;) without knowing speaker identities; recognition assigns identities to those segments",
      "Diarization improves audio quality by removing non-speech segments; recognition processes the cleaned audio",
      "Diarization is a feature extraction step for recognition models"
    ],
    "correct": 1,
    "explanation": "Diarization answers &#39;who spoke when&#39; — it partitions an audio stream into segments and groups them by speaker identity, but doesn&#39;t know the speakers&#39; names. It typically involves VAD → embedding extraction → clustering. Speaker identification then assigns real-world identities to each cluster by matching against enrollment embeddings."
  }
]'></div>

