---
title: "State Space Models"
tags:
  - genai
  - llm-internals
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# State Space Models

State space models (SSMs) are an emerging alternative to the Transformer architecture for sequence modeling. Unlike attention's quadratic complexity, SSMs use a linear recurrence to process sequences in $O(n)$ time. The Structured State Space Sequence model (S4) introduced a parameterization based on the HiPPO framework that captures long-range dependencies. The selective SSM mechanism in Mamba improves on S4 by making state transitions input-dependent, allowing the model to selectively remember or forget information based on the content. This selection mechanism is analogous to the gating in LSTMs but integrated into the SSM recurrence. Hardware-aware parallel scans (associative scans) enable efficient training despite the recurrent formulation. Mamba-2 further improves training stability and throughput. SSMs are particularly effective for long-context tasks where attention's quadratic memory becomes prohibitive, and they are being adopted in hybrid architectures that combine SSM layers with attention layers.

???+ eli5 "🧸 Explain Like I'm 5"
    Transformers read text by comparing every word to every other word — very powerful but very slow on long texts. State space models (like Mamba) read text more like an RNN: they maintain a compact "memory state" that updates as they read each word, never looking back at the full history. This makes them much faster on long sequences. The clever trick in Mamba is that the memory update rules change based on the content — so the model learns to selectively remember what matters and forget what doesn't.

<!-- Placeholder: Full content to be written covering S4, selective SSM, Mamba architecture, parallel scan, hardware-aware implementation, and comparisons with attention. -->
