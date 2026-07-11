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

<!-- Placeholder: Full content to be written covering S4, selective SSM, Mamba architecture, parallel scan, hardware-aware implementation, and comparisons with attention. -->
