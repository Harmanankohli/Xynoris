#!/usr/bin/env python3
"""Process flashcard decks for GenAI batches DI-1.3d, DI-1.3e, DI-1.3f."""

import json
import os
import re
import subprocess

BASE = '/home/harmanankohli/Documents/code/Xynoris'

FLASHCARDS_D = {
    "reasoning-rl": [
        {"front": "What is RLVR and how does it differ from RLHF?", "back": "RLVR (Reinforcement Learning from Verifiable Rewards) uses objective correctness signals like math answers or code tests, while RLHF uses subjective human preferences. RLVR replaces human judges with automated verifiers."},
        {"front": "How does GRPO eliminate the value network required by PPO?", "back": "GRPO samples G completions per prompt and uses the group mean reward as the baseline instead of a learned value function. This eliminates the need for a separate critic model, reducing memory and improving stability."},
        {"front": "What is the cold-start SFT phase in the R1 training pipeline?", "back": "A small SFT phase (1000-10000 examples) teaches the base model the format of structured reasoning before RL begins. Without this, the RL exploration space is too vast for the model to discover reasoning patterns."},
        {"front": "What emergent behaviors arise from reasoning RL training?", "back": "Long chain-of-thought, self-verification (checking own work), backtracking (abandoning failed paths), and reflection (reconsidering approach). These emerge because they lead to higher rewards."},
        {"front": "What is length hacking and how is it mitigated?", "back": "The model learns longer responses correlate with higher rewards and produces verbose padding. Mitigations include length penalties, length-controlled sampling, reward normalization by length, and token budgets."},
        {"front": "How does the GRPO loss prevent the policy from collapsing?", "back": "A KL penalty term keeps the policy close to a frozen reference model, while PPO-style clipping limits per-step probability shifts. Together these prevent mode collapse and maintain language quality."},
    ],
    "agentic-rl": [
        {"front": "What is the POMDP mapping for agentic RL?", "back": "State is the true environment state (unknown), Observation is tool output, Action is tool call, Reward is task completion, Belief is context window contents, Policy is LLM generating actions given context."},
        {"front": "Why is rollout infrastructure the bottleneck in agentic RL?", "back": "Each rollout requires real environments (Docker, browsers, APIs) with 100ms-30s per turn and 5-10% failure rates, compared to a single forward pass in math RLVR. Cost is 2-3 orders of magnitude higher."},
        {"front": "What is the difference between turn-level and token-level advantages?", "back": "Turn-level advantages assign separate credit to each turn using process rewards. Token-level advantages use a single trajectory-level advantage for all tokens. Use turn-level when process rewards exist."},
        {"front": "How does context growth affect agentic RL training?", "back": "A 20-turn trajectory can exceed 40K tokens, making full-context backward passes expensive. The standard fix is context windowing: condition on full context for generation but only backpropagate through the last K turns (8-16)."},
        {"front": "What is partial-trajectory replay and why is it important?", "back": "When an environment crashes mid-trajectory, each completed turn is saved with a failure label. This teaches the policy which states lead to failures. Without it, 30-90% of rollout compute is wasted."},
        {"front": "How do you prevent reward hacking in agentic RL?", "back": "Three layers: adversarial reward design by stress-testing with a red-team agent, diverse environment variants to prevent memorization, and human sampling of 1-5% of trajectories to track RM-human correlation."},
    ],
    "reasoning-distillation": [
        {"front": "What is reasoning distillation and how does it work?", "back": "Generating chain-of-thought reasoning traces from a large teacher model (e.g., R1-671B), filtering for correctness, and SFT fine-tuning a smaller student model on these traces. The student learns reasoning patterns without RL exploration."},
        {"front": "Why does distillation often outperform direct RL on small models?", "back": "Small models lack capacity to explore complex reasoning strategies via RL. Distillation provides a strong prior with proven reasoning patterns, like learning chess from a grandmaster annotated games rather than random play."},
        {"front": "How does reasoning distillation differ from classic knowledge distillation?", "back": "Classic KD uses soft logits from the teacher and requires the teacher at training time. Reasoning distillation uses full text traces and only needs the teacher generated text once, making it much cheaper."},
        {"front": "What is the hybrid approach combining distillation and RL?", "back": "First distill via SFT on teacher traces for a strong starting point, then refine with GRPO on verifiable rewards to potentially exceed the teacher on specific domains."},
        {"front": "How do you curate high-quality traces for distillation?", "back": "Rejection sampling to keep only correct traces, length filtering to remove too-short and too-long traces, diversity sampling for varied reasoning approaches, difficulty stratification, and deduplication."},
        {"front": "When does distillation fail and direct RL is preferred?", "back": "When no good teacher exists for your domain, when you need to exceed the teacher capabilities, when the student is large enough (32B+) for direct RL, or when you have domain-specific verifiable rewards."},
    ],
    "reward-modeling-deep-dive": [
        {"front": "What is the key difference between an ORM and a PRM?", "back": "An ORM (Outcome Reward Model) scores only the final answer with a single scalar. A PRM (Process Reward Model) scores each reasoning step independently, providing richer supervision and enabling early error detection."},
        {"front": "How does the Bradley-Terry model train outcome reward models?", "back": "Given two completions for the same prompt (preferred and dispreferred), the loss is the negative log of the sigmoid of the score difference between them. This pushes the preferred reward above the dispreferred one."},
        {"front": "How does Math-shepherd estimate step-level rewards without human labels?", "back": "It runs Monte Carlo rollouts from each intermediate state. The step reward is the fraction of rollouts from that point that reach the correct final answer. No human step-level labels needed."},
        {"front": "What is the key advantage of generative PRMs (ThinkPRM) over discriminative PRMs?", "back": "Generative PRMs produce a natural language critique before scoring, learning reusable error concepts rather than memorizing individual steps. This requires 10-50x fewer labels."},
        {"front": "What are the stages of the reward model lifecycle in production?", "back": "Annotation to collect human labels, Augmentation via MCTS or rollouts, Calibration with temperature scaling, Training, Overoptimization detection by tracking RM-accuracy gap, Refresh by retraining on current policy distribution."},
        {"front": "What is a verifiable process reward model?", "back": "A hybrid that combines learned PRM scores with symbolic verification. Verifiable steps like arithmetic are checked by a code executor, while non-verifiable steps use the learned PRM."},
        {"front": "Why does the product of PRM scores penalize long solutions?", "back": "The product of many step scores decays exponentially with length, making long but correct solutions appear worse than short but wrong ones. Use minimum or geometric mean aggregation instead."},
    ],
    "process-reward-models": [
        {"front": "What are the three main test-time strategies using a PRM?", "back": "Best-of-N reranking generates N solutions and picks the highest-scoring one. Beam search prunes partial solutions step-by-step. MCTS uses the PRM as a value function to guide tree search."},
        {"front": "Which step score aggregation method is most robust against length bias?", "back": "Minimum or geometric mean. Product penalizes long solutions exponentially. Minimum identifies the weakest link without compounding. Geometric mean is length-invariant."},
        {"front": "How does beam search with a PRM differ from best-of-N reranking?", "back": "Beam search prunes unpromising partial solutions at each step, focusing compute on promising paths. Best-of-N generates all full solutions in parallel, wasting compute on solutions that fail early."},
        {"front": "What is a conditional PRM and how is it trained?", "back": "A conditional PRM is a value function predicting eventual correctness from a partial solution. It is trained with outcome-level labels using binary cross-entropy on partial solution inputs, avoiding expensive step-level labels."},
        {"front": "How does the exploration constant c in MCTS UCT affect reasoning?", "back": "High c encourages exploration for multi-path problems. Low c focuses on exploitation for fast convergence. Typical range for reasoning is 1.0-3.0; start high and anneal."},
        {"front": "Why should the PRM for search differ from the PRM for final evaluation?", "back": "The search PRM scores partial solutions and tolerates more noise. The final evaluator PRM scores complete solutions and needs higher precision. Using the same model for both leads to miscalibrated guidance."},
    ],
    "post-training-pipeline": [
        {"front": "What are the five stages of the modern post-training pipeline?", "back": "Mid-training for data quality ramp, SFT for instruction following, Preference optimization for alignment, RLVR for reasoning training, and Safety training for guardrails."},
        {"front": "Why does the order of post-training stages matter?", "back": "Each stage depends on the previous one. SFT teaches instruction following before alignment. Safety must be last because subsequent training erodes safety guardrails."},
        {"front": "What is catastrophic forgetting and how is it mitigated?", "back": "Fine-tuning on narrow post-training data causes drift from pre-trained weights. Mitigations include mixing pre-training data, replay buffers, EWC regularization, LoRA adapters, and conservative learning rates."},
        {"front": "Why is the post-training pipeline iterative rather than one-pass?", "back": "Each stage introduces regressions: safety causes over-refusal, RLVR causes verbose reasoning. Evaluation after each stage detects issues and targeted data is curated for the next round."},
        {"front": "What is the right balance of SFT data quality vs quantity?", "back": "Quality wins decisively. 10K-50K high-quality diverse verified examples outperform millions of low-quality synthetic ones. Key properties include diversity, correctness, and appropriate length."},
        {"front": "When should RLVR be included in the post-training pipeline?", "back": "When the target use case requires strong reasoning in math, code, or science. For general chat models, SFT plus preference optimization is sufficient. RLVR comes after SFT and preference optimization."},
        {"front": "What regressions should be monitored during post-training?", "back": "Knowledge regression (MMLU drops), capability regression (over-refusal), format regression (output style changes), and multilingual regression (non-English drops). Run the full eval suite after each stage."},
    ],
    "preference-optimization-advanced": [
        {"front": "What problem does IPO fix in DPO?", "back": "DPO can overfit to the reference model when the policy drifts far from it. IPO replaces the logistic loss with a squared loss and fixed target margin, preventing infinite preference margin pushing."},
        {"front": "When would you use KTO instead of DPO?", "back": "When you have unpaired binary feedback like thumbs-up or thumbs-down rather than paired comparisons. KTO is suitable for online learning from user feedback where collecting explicit pairs is impractical."},
        {"front": "What is reward model overoptimization and how do you prevent it?", "back": "The policy exploits RM weaknesses, producing high-scoring but bad responses. Prevent it with KL penalty, RM ensemble, length penalty, and regular RM retraining on current policy outputs."},
        {"front": "Why does on-policy DPO outperform off-policy DPO?", "back": "Off-policy DPO uses preference data from a different model, causing distribution shift. On-policy DPO generates preference data from the current policy, keeping training data aligned with the actual output distribution."},
        {"front": "When should you choose RLVR over DPO-family methods?", "back": "When tasks have objectively verifiable outcomes in math, code, or logic. Binary verifiable rewards are impossible to hack and require no preference data. DPO-family is better for subjective alignment."},
        {"front": "What is the key advantage of SimPO over DPO?", "back": "SimPO eliminates the reference model entirely, saving memory. It uses length-normalized log-probabilities and a target margin instead, making it simpler and more memory-efficient than DPO."},
        {"front": "What distinguishes ORPO from other preference optimization methods?", "back": "ORPO combines SFT and preference optimization in a single loss, eliminating the two-stage pipeline. No reference model is needed. Best when SFT data quality is already good."},
    ],
    "model-merging": [
        {"front": "Why does model merging work for fine-tuned models from the same base?", "back": "Linear mode connectivity holds: for models sharing initialization, the loss landscape between them is approximately flat. Task vectors are computed relative to the same reference point in the same coordinate system."},
        {"front": "What is a task vector and how is it used?", "back": "A task vector is the difference between a fine-tuned model and its base: theta_finetuned - theta_base. Task arithmetic adds them: theta_merged = theta_base + alpha times (tau_1 + tau_2). Vectors can also be subtracted to remove capabilities."},
        {"front": "What problem does TIES-Merging solve?", "back": "When merging 3+ models, naive averaging is hurt by redundant small changes and conflicting signs. TIES trims small changes, elects the majority sign, and resolves conflicts by keeping only sign-agreeing values."},
        {"front": "When would you choose model merging over multi-task retraining?", "back": "When you cannot afford retraining due to lack of data, compute, or time. When combining independently trained models or merging LoRA adapters for multi-task serving. Cheaper but has a quality trade-off."},
        {"front": "How does DARE improve model merging?", "back": "DARE randomly drops 90% of task vector parameters and rescales the remainder. Most parameter changes are redundant, so dropping them barely hurts individual quality but dramatically reduces interference during merging."},
        {"front": "How do you merge multiple LoRA adapters into a base model?", "back": "For each adapter, load it onto the base model, scale the LoRA weights by the desired coefficient, then merge-and-unload. The result is a single dense model with all adapter capabilities baked in."},
        {"front": "When does model merging typically fail?", "back": "When models come from different base checkpoints without shared initialization, have very different training objectives causing heavy task vector conflicts, or when merging too many models overwhelms the base model."},
    ],
    "vision-language-models": [
        {"front": "What are the three main architectural families of VLMs?", "back": "Dual encoder (CLIP, SigLIP) with separate encoders and contrastive training. Adapter (LLaVA) with visual encoder to LLM via projection. Native (GPT-4V, Gemini) end-to-end trained on interleaved modalities."},
        {"front": "How does CLIP enable zero-shot classification?", "back": "CLIP encodes the image and each class label as text using a template like a photo of a {class}. It picks the class whose text embedding has the highest cosine similarity to the image embedding."},
        {"front": "Why does SigLIP use a sigmoid loss instead of InfoNCE?", "back": "CLIP InfoNCE requires global all-gather across GPUs for batch normalization, which limits scaling. SigLIP treats each image-text pair as independent binary classification, removing the cross-GPU bottleneck."},
        {"front": "What is LLaVA two-stage training process?", "back": "Stage 1 trains only the projection MLP on image-caption pairs to align visual and language spaces. Stage 2 instruction-tunes both projection and LLM on visual QA data. The visual encoder stays frozen."},
        {"front": "Why does CLIP struggle with compositional understanding?", "back": "CLIP contrastive training encourages a bag-of-concepts representation rather than compositional binding. It struggles with attribute binding like distinguishing red cube on blue sphere from blue cube on red sphere."},
        {"front": "How does DINOv2 differ from CLIP ViT as a visual encoder?", "back": "DINOv2 is trained with self-supervised distillation and masked image modeling, producing richer spatial features. CLIP ViT loses some spatial information due to the text alignment objective."},
    ],
    "diffusion-models": [
        {"front": "What does a DDPM model learn to predict during training?", "back": "The model learns to predict the noise epsilon added during the forward process, not the clean image directly. The loss is MSE between actual noise and predicted noise at a randomly sampled timestep."},
        {"front": "Why does latent diffusion operate in a compressed space?", "back": "A 512x512 image has about 786K spatial elements while a 64x64x4 latent has about 16K elements, a 64x reduction. This makes high-resolution generation computationally feasible."},
        {"front": "What does classifier-free guidance do and how does it work?", "back": "CFG amplifies the conditioning signal by extrapolating away from the unconditional prediction. During training the prompt is randomly dropped 10% of the time. At inference both conditional and unconditional predictions are interpolated."},
        {"front": "What is the difference between DDPM and DDIM sampling?", "back": "DDPM is stochastic with 1000 steps. DDIM reformulates the reverse process as non-Markovian, allowing deterministic sampling with step skipping (50 steps often match 1000-step DDPM quality)."},
        {"front": "How does U-Net in diffusion compare to DiT?", "back": "U-Net uses convolutional encoder-decoder with skip connections. DiT replaces this with a Vision Transformer using adaptive layer norm for conditioning. DiT scales better to larger parameter counts."},
        {"front": "What is the Frechet Inception Distance and what does it measure?", "back": "FID compares feature distributions of real and generated images in Inception-v3 space using mean and covariance. Lower values indicate better quality and diversity. It measures distributional similarity, not text alignment."},
        {"front": "How does the forward process allow jumping to any timestep directly?", "back": "Using the reparameterization trick: x_t = sqrt(alpha_bar_t) times x_0 + sqrt(1 - alpha_bar_t) times epsilon. The cumulative product alpha_bar_t allows computing the noisy image at any timestep directly."},
    ],
    "text-to-image": [
        {"front": "What are the three components of the Stable Diffusion pipeline?", "back": "CLIP text encoder converts prompt to embeddings. U-Net denoiser iteratively removes noise in latent space conditioned on text via cross-attention. VAE decoder maps clean latent to pixel space."},
        {"front": "How does ControlNet add spatial conditioning without retraining the base model?", "back": "A trainable copy of the U-Net encoder connects via zero convolutions initialized to zero. At training start the branch has no effect. The model gradually learns to inject conditioning while base weights stay frozen."},
        {"front": "What is IP-Adapter decoupled cross-attention mechanism?", "back": "IP-Adapter adds a separate cross-attention layer for image features in parallel with text cross-attention. Their outputs are summed, letting text and image guidance contribute independently without interference."},
        {"front": "How do DreamBooth, Textual Inversion, and LoRA differ?", "back": "DreamBooth trains the full U-Net with 3-5 images. Textual Inversion trains only a new token embedding with 3-5 images. LoRA trains low-rank matrices in attention layers with 10-50 images, most efficient."},
        {"front": "How is text-to-image generation evaluated?", "back": "FID measures distributional quality versus real images. CLIP Score measures text alignment via cosine similarity. Human evaluation with ELO ratings from head-to-head comparisons remains the gold standard."},
        {"front": "Why does ControlNet use zero convolutions?", "back": "Zero convolutions are 3x3 convs initialized to zero, ensuring the ControlNet output is exactly zero at training start. This preserves base model behavior while the model gradually learns to incorporate conditioning."},
    ],
    "speech-audio": [
        {"front": "What are the three main ASR architectural approaches?", "back": "CTC uses monotonic alignment via blank tokens, simple and streaming. Attention uses soft learned alignment via encoder-decoder, accurate but non-streaming. Transducer is streaming plus accurate, used in production."},
        {"front": "Why was Whisper able to achieve strong ASR with noisy internet data?", "back": "Scale of 680K hours and weak supervision compensate for data noise. Diverse large-scale data overcomes individual sample quality issues. Multi-task training shares representations across transcription and translation."},
        {"front": "How does voice cloning work in modern TTS systems?", "back": "A speaker embedding is extracted from reference audio and used to condition the TTS decoder. Zero-shot cloning uses 3-10 seconds of audio. The model learns a speaker-agnostic content representation."},
        {"front": "What is EnCodec and how does it enable audio token generation?", "back": "EnCodec compresses audio into discrete tokens via residual vector quantization using 8 quantizers with codebook size 1024 at 75Hz. Models like AudioGen predict these tokens autoregressively."},
        {"front": "What are the three architecture patterns for Audio LLMs?", "back": "Cascade uses ASR to text LLM to TTS, most common. Native uses a single model handling audio tokens like GPT-4o. Hybrid uses text LLM with audio adapter like Qwen-Audio."},
        {"front": "What is the latency budget for real-time voice pipelines?", "back": "Target is under 500ms total. VAD takes about 50ms, ASR 100-200ms, LLM TTFT 100-300ms, TTS 50-100ms. Key optimization is streaming: start TTS on the first LLM token."},
        {"front": "How is the Mel spectrogram computed and why is it used?", "back": "STFT is applied to audio, then power spectrogram, then Mel filterbank with perceptually motivated triangular filters, then log scale. The Mel scale matches human pitch perception."},
    ],
    "video-understanding": [
        {"front": "What are the main challenges in video understanding?", "back": "Volume (1 min of 30fps video has 1.8B pixels), temporal reasoning (understanding causality across frames), long-range context (connecting events minutes apart), and redundancy (95%+ of frames are nearly identical)."},
        {"front": "What are the key architecture patterns for Video LLMs?", "back": "Uniform frame sampling plus spatial pooling, slow-fast encoders (one stream for detail, one for motion), and temporal attention that attends across frames. Each makes different compute-quality trade-offs."},
        {"front": "What is temporal grounding in video?", "back": "Finding the specific moment in a video when an event occurs. Given a query like when did the person pick up the cup, the model outputs a start and end timestamp. This requires both spatial and temporal localization."},
        {"front": "How does VideoMAE enable self-supervised video pre-training?", "back": "VideoMAE applies masked autoencoding where a high proportion of video patches are masked and the model learns to reconstruct them. The spatiotemporal masking strategy forces learning both spatial appearance and temporal dynamics."},
        {"front": "What is the difference between video understanding and video generation architectures?", "back": "Understanding uses encoders that compress video to a compact representation for classification or QA. Generation uses decoder architectures (diffusion or autoregressive) that produce pixel or token outputs from noise."},
        {"front": "How do you evaluate video understanding models?", "back": "Benchmarks include action recognition (Kinetics, UCF-101), temporal grounding (ActivityNet, Charades-STA), video QA (NExT-QA, TGIF-QA), and captioning (VATEX, MSVD). Each tests different aspects of temporal comprehension."},
        {"front": "What is the slow-fast encoder architecture?", "back": "Two parallel streams: a slow pathway processes every frame at high spatial resolution for detailed appearance, and a fast pathway processes every few frames at lower resolution for motion cues. Outputs are fused for final predictions."},
    ],
    "video-generation-world-models": [
        {"front": "How does video generation extend image diffusion to the temporal dimension?", "back": "Video is treated as a 3D tensor (height, width, time). A VAE compresses frames into spatiotemporal latents, and a DiT backbone attends across both spatial and temporal dimensions. Flow matching replaces DDPM for simpler training."},
        {"front": "What is the key advantage of flow matching over DDPM for video generation?", "back": "Flow matching learns a deterministic velocity field that transports noise to data along straight paths, enabling 1-4 step sampling. Diffusion requires 50-1000 steps. Flow matching also scales better and trains more stably."},
        {"front": "How are world models related to video generation?", "back": "World models frame video generation as learning a physics simulator. Given the current state and an action, the model predicts the next state. This connects video generation to robotics, autonomous driving, and game simulation."},
        {"front": "What conditioning signals can guide video generation beyond text?", "back": "Reference images provide appearance conditioning. Camera trajectories control viewpoint. Depth maps provide geometric structure. Pose sequences control human motion. Multiple conditions can be combined via adapters."},
        {"front": "How is video generation quality evaluated?", "back": "FVD (Frechet Video Distance) measures distributional quality. Beyond that, physics consistency, temporal coherence, and human preference require multi-dimensional assessment. No single metric captures all aspects."},
        {"front": "What architectures dominate modern video generation?", "back": "DiT (Diffusion Transformer) backbones that attend across space and time, operating on spatiotemporal latent tensors. Models like Sora, Runway Gen-3, and Kling use variants of this approach with different conditioning mechanisms."},
    ],
    "3d-and-spatial-ai": [
        {"front": "How have 3D scene representations evolved?", "back": "From explicit (meshes, voxels, point clouds) to implicit (NeRF: a neural field mapping coordinates to density and color) to hybrid (3D Gaussian splatting: explicit Gaussians with differentiable rendering)."},
        {"front": "What is the trade-off between NeRF and Gaussian splatting?", "back": "NeRF produces higher quality novel views but takes minutes per frame to render. Gaussian splatting renders in real-time (30+ FPS) with slightly lower quality, trading ray marching for rasterization."},
        {"front": "How does text-to-3D generation work?", "back": "Score distillation sampling (SDS) from pre-trained 2D diffusion models provides the training signal. A 3D representation (NeRF or Gaussians) is optimized so its rendered views match the text description through the diffusion model."},
        {"front": "What is the plenoxel representation?", "back": "A explicit voxel grid that stores density and color at each voxel. It bridges the gap between implicit NeRF (expensive but high quality) and explicit representations, providing faster training than NeRF with better quality than meshes."},
        {"front": "How does 3D Gaussian splatting achieve real-time rendering?", "back": "Thousands of 3D Gaussians with learnable parameters (position, covariance, color, opacity) are rasterized (not ray-marched) onto the image plane. This GPU-friendly computation enables 30+ FPS rendering."},
        {"front": "What is spatial intelligence in the context of AI?", "back": "The ability to perceive, understand, reason about, and interact with the 3D physical world. It connects 3D representations to world models, robotics perception, AR/VR, and autonomous driving."},
    ],
    "vla-robotics-foundation-models": [
        {"front": "What is a VLA model and how does it extend a VLM?", "back": "A Vision-Language-Action (VLA) model extends a VLM by adding an action output head that produces robot control commands. The VLM backbone processes visual observations and language instructions while the action head outputs motor commands."},
        {"front": "How do VLA models handle continuous robot actions?", "back": "Two paradigms: action tokenization discretizes continuous actions into bins predicted autoregressively like language tokens. Diffusion policies use a diffusion model to generate continuous action sequences directly."},
        {"front": "What is cross-embodiment training and why does it matter?", "back": "Combining robot data from different robot types (arms, quadrupeds, humanoids) into a single training dataset. It enables broader generalization but requires handling different action spaces, observation spaces, and dynamics."},
        {"front": "How does sim-to-real transfer work in VLA training?", "back": "Training in simulation with domain randomization (varying physics, lighting, textures) and then deploying to real robots. The policy learns robust features that generalize despite the sim-to-real gap."},
        {"front": "What is a diffusion policy for robot control?", "back": "A diffusion model that generates a sequence of future actions (not just one step) conditioned on current observations. It produces smooth, coherent action trajectories rather than independent per-timestep predictions."},
        {"front": "What data sources are used for training VLA models?", "back": "Teleoperation data from humans controlling robots, cross-embodiment datasets combining data from different robot types, simulation data with domain randomization, and web video data for pre-training visual representations."},
        {"front": "What is the Physical AI stack as described by NVIDIA and Tesla?", "back": "A layered architecture with perception models (vision, lidar), foundation models (VLAs, world models), control layers (MPC, low-level controllers), and simulation infrastructure. VLA models serve as the perception-action backbone."},
    ],
    "multimodal-rag": [
        {"front": "What is multimodal RAG and why is it needed?", "back": "Multimodal RAG retrieves and reasons over mixed-modality content (charts, tables, diagrams, images). Text-only RAG fails because documents contain visual elements that carry meaning lost in plain text extraction."},
        {"front": "What are the three approaches to multimodal RAG?", "back": "OCR plus text extraction parses documents to text then uses standard RAG. Image RAG embeds document pages as images using CLIP or BLIP-2. Hybrid approaches combine both text and image retrieval."},
        {"front": "How does ColPali achieve state-of-the-art document retrieval?", "back": "ColPali uses late-interaction retrieval over document page images with a Vision Transformer. It computes per-patch embeddings and compares them to query token embeddings, enabling fine-grained visual matching without OCR."},
        {"front": "What is BLIP-2 Q-Former?", "back": "A Querying Transformer that bridges a frozen image encoder and a frozen LLM. It learns to extract visual features most relevant to text queries via cross-attention between learned query tokens and image features."},
        {"front": "What enterprise document intelligence involves beyond retrieval?", "back": "Layout analysis to identify document structure, table extraction with structure preservation, high-quality OCR for text, and multimodal understanding to reason over charts, tables, and diagrams together."},
        {"front": "What are the failure modes of text-only RAG on documents?", "back": "Charts lose visual trends, tables get mangled by OCR, diagrams lose spatial relationships, layout structure is ignored (multi-column, sidebars), and images are completely invisible to the retrieval system."},
        {"front": "How does late interaction retrieval work in ColPali?", "back": "Each query token embedding is compared to each document patch embedding independently via cosine similarity, and the scores are summed. This avoids compressing the entire document into a single vector, preserving fine-grained matching."},
    ],
    "native-multimodal-models": [
        {"front": "What is the paradigm shift from modular to native multimodal models?", "back": "Modular models use separate per-modality encoders stitched to an LLM (2023-2024). Native models are a single model jointly trained on text, image, audio, and video from scratch (2025-2026), sharing representations across modalities."},
        {"front": "What are the architectural families of native multimodal models?", "back": "Early fusion (Gemini), late fusion with shared backbone, Thinker-Talker (Qwen3.5-Omni), diffusion/flow-matching heads, and discrete tokenization (Chameleon). Each makes different compute-quality-latency trade-offs."},
        {"front": "What is the key challenge in building any-to-any native multimodal models?", "back": "Unifying fundamentally different generation processes: autoregressive for text, diffusion for images, codec-based for audio, and spatiotemporal for video. Forcing all through one head produces mediocre results in some modalities."},
        {"front": "How does a Thinker-Talker architecture work?", "back": "A thinker model processes all modalities and produces latent representations. A talker model generates output tokens conditioned on the thinker latents. This separation allows different architectures optimized for understanding versus generation."},
        {"front": "What is discrete tokenization for multimodal models?", "back": "All modalities are converted to discrete tokens: images via VQ-VAE, audio via EnCodec, video via spatiotemporal VQ. A single autoregressive Transformer processes all token sequences, enabling unified next-token prediction."},
        {"front": "Why are native multimodal models harder to train than modular ones?", "back": "They require diverse multimodal data at scale, careful curriculum scheduling across modalities, massive compute, and risk of catastrophic forgetting across modalities. They also lag specialized models on unimodal benchmarks."},
        {"front": "How does early fusion differ from late fusion in multimodal architecture?", "back": "Early fusion concatenates tokens from all modalities at the input layer, allowing full cross-modal attention from the start. Late fusion processes modalities separately and fuses mid-way through the network."},
    ],
    "any-to-any-generation": [
        {"front": "What is any-to-any generation?", "back": "A single model that accepts any combination of text, image, audio, and video as input and produces any combination as output. Unlike earlier systems that understand many modalities but generate only text."},
        {"front": "What is the 4x4 modality matrix framework?", "back": "A matrix of (input modality, output modality) pairs across text, image, audio, and video. Current systems cover only some cells; any-to-any aims to fill all 16 cells with a single unified model."},
        {"front": "What are the main architectural approaches to any-to-any generation?", "back": "Single-model with multiple generation heads (different outputs for different modalities), unified tokenization (all modalities as discrete tokens), and component-based with shared backbone and modality-specific output heads."},
        {"front": "Why do errors compound in pipelined multimodal systems?", "back": "When you chain a captioner, translator, and video generator, each step can lose or distort information. The captioner misses a detail, the translator mistranslates it, and the video generator hallucinates something different."},
        {"front": "What is the difference between NExT-OMNI and production any-to-any systems?", "back": "NExT-OMNI defined the academic paradigm with a modular architecture. Production systems like GPT-4o voice mode, Qwen3.5-Omni, and Baichuan Omni 1.5 implement practical versions with varying degrees of native multimodality."},
        {"front": "How does training data composition affect any-to-any model quality?", "back": "All modality pairs need adequate coverage in training. If image-to-audio data is scarce, that specific cell underperforms. Curriculum scheduling is critical: training typically starts with paired data and progressively adds harder modality combinations."},
    ],
    "flow-matching": [
        {"front": "What is flow matching and how does it differ from diffusion?", "back": "Flow matching trains a model to follow a deterministic velocity field transporting noise to data along straight paths. Diffusion adds and removes noise stochastically along curved paths. Flow matching enables 1-4 step sampling vs 50-1000 for diffusion."},
        {"front": "What is rectified flow?", "back": "Flow matching with an optimal transport regularizer that straightens the probability paths. The model learns to follow straight lines from noise to data, enabling high-quality generation in as few as 1-4 steps."},
        {"front": "What are the practical advantages of flow matching over DDPM?", "back": "Faster sampling (1-4 steps vs 50-1000), simpler training objective, better scaling properties, deterministic generation (same noise = same output), and smoother interpolation between samples."},
        {"front": "What is the flow matching training objective?", "back": "The model learns a velocity field v_theta(x, t) that predicts the instantaneous direction of change. The loss is L = E[||v_theta(x_t, t) - u_t(x_t|x_0)||^2] where u_t is the target velocity field."},
        {"front": "What is classifier-free guidance in flow matching?", "back": "Similar to diffusion CFG: the model is trained with conditional and unconditional paths by randomly dropping conditioning. At inference, the velocity field is extrapolated: v = v_uncond + w * (v_cond - v_uncond)."},
        {"front": "What is the relationship between flow matching and optimal transport?", "back": "Rectified flow aligns flow matching with optimal transport: it learns to straighten curved paths by iteratively reflowing, making the transport plan approximately optimal in the 2-Wasserstein distance sense."},
        {"front": "What models use flow matching in production?", "back": "Stable Diffusion 3, Flux, and Sora all use variants of flow matching or rectified flow as their core generative mechanism, replacing the earlier DDPM approach used in SD 1.5 and SDXL."},
    ],
    "rag-fundamentals": [
        {"front": "What is RAG and why is it useful?", "back": "RAG is the open-book exam for LLMs: it retrieves relevant documents and generates answers grounded in them. This reduces hallucination, keeps answers current without retraining, and enables source citation."},
        {"front": "What are the four stages of the RAG pipeline?", "back": "Indexing (chunk and embed documents offline), Retrieve (find top-k relevant chunks via similarity search), Augment (concatenate chunks with the query into a prompt), and Generate (produce an answer grounded in the retrieved context)."},
        {"front": "How does the Retrieval-Augmented Generation pipeline reduce hallucination?", "back": "By providing factual context from retrieved documents, the LLM has a ground-truth source to condition on rather than relying on its parametric memory. It also enables the model to cite specific sources."},
        {"front": "What is query transformation and why is it useful in RAG?", "back": "Rewriting the user query before retrieval to improve search quality. Techniques include HyDE (generate a hypothetical document and embed that), query decomposition (break complex questions into sub-questions), and query expansion."},
        {"front": "What is the difference between dense and sparse retrieval in RAG?", "back": "Dense retrieval uses embedding models to find semantically similar chunks. Sparse retrieval (BM25) uses keyword matching. Hybrid retrieval combines both, often with reciprocal rank fusion, to get the best of both approaches."},
        {"front": "How does chunking strategy affect RAG quality?", "back": "Chunk size and overlap directly control retrieval quality. Too large introduces noise; too small loses context. Semantic chunking (by paragraphs or sections) outperforms fixed-size splitting for most use cases."},
    ],
    "chunking-strategies": [
        {"front": "What are the main chunking strategies for RAG?", "back": "Fixed-size (split every N tokens with overlap), recursive character (split on natural boundaries recursively), semantic (split by meaning using embeddings), and document-structure-based (split by headers, paragraphs, sections)."},
        {"front": "Why is overlap between chunks critical?", "back": "Without overlap, answers that span chunk boundaries get lost. A sentence or idea that starts at the end of one chunk and continues into the next is severed, causing incomplete retrieval. Typical overlap is 10-20% of chunk size."},
        {"front": "What is semantic chunking and when should you use it?", "back": "Splitting documents at semantic boundaries using embedding similarity. When the similarity between consecutive sentences drops below a threshold, a new chunk starts. Best for content-rich documents with clear topic transitions."},
        {"front": "What chunk size works best for most embedding models?", "back": "512-1024 tokens is common. Smaller chunks (128-256) increase retrieval specificity but lose context. Larger chunks (2048+) provide more context but introduce noise. The optimal size depends on the embedding model context window."},
        {"front": "How does document-structure-aware chunking work?", "back": "Uses document structure (headers, paragraphs, sections, list items) as natural chunk boundaries. Markdown headers, HTML tags, or PDF structure are parsed to create semantically coherent chunks that respect the original document organization."},
        {"front": "What is agentic chunking?", "back": "Using an LLM to intelligently split documents by understanding content. The LLM identifies topic boundaries, extracts key information, and creates self-contained chunks. More expensive but produces higher-quality chunks for complex documents."},
    ],
    "embedding-models": [
        {"front": "What determines the quality of an embedding model for RAG?", "back": "Dimensionality (384 to 3072), max input length, domain specificity, and inference speed. The model must produce similar embeddings for semantically similar texts. The wrong model collapses retrieval quality regardless of other system components."},
        {"front": "What is the typical architecture of text embedding models?", "back": "Encoder-only Transformers (BERT-style) with a pooling head. Tokenization produces subword tokens, the encoder produces contextualized embeddings, and pooling (CLS token, mean pooling, or attention-weighted) aggregates them into a single vector."},
        {"front": "How are embedding models trained for retrieval tasks?", "back": "Contrastive learning on pairs of similar and dissimilar texts. The InfoNCE loss pulls positive pairs together and pushes negative pairs apart in the embedding space. Hard negative mining significantly improves retrieval quality."},
        {"front": "What is Matryoshka Representation Learning (MRL)?", "back": "Training embeddings to support multiple dimensionalities from a single model. The first N dimensions contain the most important information, so you can truncate to lower dimensions (e.g., 256 instead of 3072) with minimal quality loss."},
        {"front": "What is the difference between symmetric and asymmetric embeddings?", "back": "Symmetric embeddings are used when query and document are similar in length and structure (e.g., paraphrase detection). Asymmetric embeddings handle short queries against long documents, requiring specialized training or separate encoders."},
        {"front": "How do you evaluate embedding model quality?", "back": "MTEB (Massive Text Embedding Benchmark) evaluates across retrieval, clustering, classification, reranking, and STS tasks. BEIR focuses specifically on retrieval performance. Domain-specific eval on your own data is also critical."},
    ],
    "vector-databases": [
        {"front": "What is a vector database and why is it needed for RAG?", "back": "A vector database enables fast approximate nearest neighbor (ANN) search over millions of embeddings, returning results in milliseconds. Without it, exhaustive search over large vector collections is too slow for production RAG."},
        {"front": "What is HNSW and why is it popular?", "back": "Hierarchical Navigable Small World graphs: multi-layer graph where nodes are vectors and edges connect nearby vectors. Search starts at the top (coarse) layer and descends to finer layers. Offers fast query (~1ms for 1M vectors) with high recall."},
        {"front": "How does IVF (Inverted File Index) work?", "back": "Vectors are clustered into K clusters during indexing. At query time, the nearest N clusters are searched exhaustively. IVF trades some recall for speed by limiting search to relevant clusters."},
        {"front": "What factors determine the choice between vector databases?", "back": "Latency requirements, cost constraints, filtering capabilities (metadata filtering during search), operational complexity (self-hosted vs managed), scalability needs, and ecosystem integration with existing infrastructure."},
        {"front": "How does Product Quantization (PQ) reduce memory usage?", "back": "Vectors are split into sub-vectors, each quantized independently into a codebook. Instead of storing full 768-bit vectors, you store codes (e.g., 64-bit), reducing memory by 10x. Slightly reduces search accuracy due to compression."},
        {"front": "What is the difference between approximate and exact nearest neighbor search?", "back": "Exact search compares the query against every vector (O(N*D)), guaranteed correct but slow for millions. ANN search uses index structures to find most similar vectors very quickly, trading a small amount of recall for massive speed gains."},
    ],
    "retrieval-strategies": [
        {"front": "What are the main retrieval strategies in RAG?", "back": "Dense retrieval (embedding-based semantic search), sparse retrieval (BM25 keyword matching), and hybrid retrieval (combining both with reciprocal rank fusion or learned weighting)."},
        {"front": "How does hybrid retrieval improve over either method alone?", "back": "Dense retrieval captures semantic similarity but misses exact keyword matches. Sparse retrieval captures exact terms but misses conceptually similar content. Hybrid combines both signals: BM25 handles tail entities and rare terms, dense handles paraphrases."},
        {"front": "What is Multi-Query Retrieval and when should you use it?", "back": "Generating multiple query variations from the original question, retrieving for each, and combining results. Useful when the query is ambiguous or complex. The diversity of queries helps cover different aspects and angles of the information need."},
        {"front": "How does query decomposition work in retrieval?", "back": "Breaking a complex question into simpler sub-questions, retrieving independently for each, then combining results. For example, What is the capital of the country with the largest population becomes two sub-queries."},
        {"front": "What is the role of metadata filtering in retrieval?", "back": "Pre-filtering or post-filtering results based on metadata like date, source, author, or category. This narrows the search space and ensures retrieved results match contextual constraints (e.g., only documents from the last year)."},
        {"front": "What is RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)?", "back": "A retrieval strategy that builds a hierarchy of document summaries. Documents are clustered, each cluster is summarized, clusters are recursively clustered and summarized. Retrieval happens at multiple abstraction levels simultaneously."},
        {"front": "How does HyDE (Hypothetical Document Embedding) work?", "back": "Generate a hypothetical ideal document that would answer the query using an LLM, embed that hypothetical document, and use its embedding for retrieval. The hypothetical document bridges the query-document embedding gap."},
    ],
    "reranking": [
        {"front": "What is reranking and why is it needed in RAG?", "back": "Reranking applies a more expensive but more accurate model to re-score the top-k results from a cheap first-stage retriever. It improves precision at the top of the ranked list, ensuring the most relevant results are used for generation."},
        {"front": "How does cross-encoder reranking differ from bi-encoder retrieval?", "back": "Bi-encoders compute separate embeddings for query and document independently (fast, can pre-compute). Cross-encoders process query and document together in one forward pass (slow, O(N) per query) but capture fine-grained relevance interactions."},
        {"front": "What is ColBERT-style late interaction for reranking?", "back": "Each query token embedding interacts with each document token embedding via cosine similarity, aggregated into a single relevance score. More expressive than bi-encoder but with pre-computed document embeddings for efficiency."},
        {"front": "What is the computational cost trade-off in reranking?", "back": "Reranking k documents costs O(k) cross-encoder passes. Typical k values are 10-100. For latency-critical applications, use smaller k (10-20). For maximum accuracy, use larger k (50-100). Reranking adds 10-200ms per query."},
        {"front": "When should you skip reranking in a RAG pipeline?", "back": "When latency is critical and the first-stage retriever already has high precision. When the embedding model is strong enough that reranking provides minimal lift. When compute budget cannot accommodate the additional inference cost."},
        {"front": "What is LLM-based reranking?", "back": "Using an LLM to score relevance by prompting it with the query and document. More flexible than trained rerankers but significantly slower and more expensive. Best for complex relevance judgments that require reasoning."},
    ],
    "advanced-rag": [
        {"front": "What is advanced RAG and how does it extend basic RAG?", "back": "Advanced RAG incorporates pre-retrieval optimization (query rewriting, decomposition), improved retrieval (hybrid search, multi-hop), and post-retrieval optimization (reranking, context compression, filtering) to improve relevance and accuracy."},
        {"front": "What is Self-RAG and how does it work?", "back": "The model generates reflection tokens to decide whether retrieval is needed, whether retrieved passages are relevant, and whether the generation is supported. It retrieves only when necessary and can reject irrelevant or unsupported information."},
        {"front": "How does context compression work in advanced RAG?", "back": "Retrieved chunks are compressed by extracting only the relevant parts, summarizing them, or filtering out irrelevant content. This reduces the prompt size, lowers cost, and focuses the LLM on pertinent information."},
        {"front": "What is iterative/multi-hop retrieval?", "back": "Retrieving in multiple rounds where each round refines the query based on information from previous rounds. Useful for complex questions where the answer requires combining information from multiple documents that cannot be retrieved in one step."},
        {"front": "What is the role of knowledge graphs in advanced RAG?", "back": "Knowledge graphs provide structured entity relationships that complement unstructured text retrieval. GraphRAG retrieves both text chunks and related graph entities, enabling multi-hop reasoning over structured and unstructured data."},
        {"front": "How does LLM-based evaluation work in RAG systems?", "back": "An LLM judge evaluates each component: retrieval relevance, context fidelity (does the context support the answer?), and answer faithfulness. This can be automated with rubric-based scoring and used to trigger retries or fallbacks."},
        {"front": "What is FLARE (Forward-Looking Active Retrieval Augmented Generation)?", "back": "The model generates a sentence, then checks if it is uncertain about tokens. If uncertain, it formulates a retrieval query from the partial sentence, retrieves relevant information, and continues generation with the new context."},
    ],
    "agentic-rag": [
        {"front": "What is agentic RAG and how does it differ from standard RAG?", "back": "Agentic RAG uses an LLM agent that dynamically decides when and how to retrieve. Unlike standard RAG which retrieves once per query, the agent can retrieve multiple times, choose tools, and adapt its strategy based on intermediate results."},
        {"front": "What tools does an agentic RAG system typically have?", "back": "Search tools (vector search, web search, code interpreter), data extraction tools, reasoning tools (LLM as calculator, summarizer), and write tools (to files, databases). The agent selects tools based on the task requirements."},
        {"front": "How does the agent decide when to retrieve in agentic RAG?", "back": "The agent generates a thinking trace and decides whether it has enough information to answer. If not, it formulates a retrieval query, executes the search, reads results, and continues reasoning. It can retrieve multiple times as needed."},
        {"front": "What are the failure modes of agentic RAG compared to standard RAG?", "back": "Agents can over-retrieve (wasting tokens and time), follow rabbit holes (chaining retrievals based on irrelevant information), make poor tool choices, or get stuck in loops. Guardrails and budgets are essential."},
        {"front": "How does memory work in agentic RAG?", "back": "Short-term memory holds the current conversation and retrieved context. Long-term memory stores past retrievals, user preferences, and learned strategies. Episodic memory records successful retrieval trajectories for reuse."},
        {"front": "What is ReAct in the context of agentic RAG?", "back": "ReAct combines reasoning (thinking step-by-step) with acting (retrieving, computing, searching). The agent alternates between reasoning traces and tool calls, building on previous observations to make progress toward the answer."},
    ],
    "corrective-rag": [
        {"front": "What is Corrective RAG (CRAG)?", "back": "A RAG variant that evaluates retrieved documents for relevance before generation. If the retrieval is deemed irrelevant, the system triggers corrective actions: query rewriting and re-retrieval, web search, or knowledge graph lookup."},
        {"front": "How does CRAG evaluate retrieval relevance?", "back": "A lightweight relevance evaluator scores each retrieved chunk. If the score is above a threshold, the chunk is used. If below, corrective actions are triggered. If scores are mixed, relevant chunks are kept and the rest trigger corrections."},
        {"front": "What corrective actions can CRAG take when retrieval fails?", "back": "Query reformulation with the LLM to generate a better search query, fallback to web search or knowledge graph, decomposition into sub-queries, or returning a default response when no useful information can be found."},
        {"front": "How does CRAG handle partially relevant retrieval results?", "back": "Chunks are split into segments, each segment is evaluated independently for relevance. Relevant segments are kept, irrelevant ones are discarded. This fine-grained evaluation prevents partially relevant chunks from polluting the generation."},
        {"front": "What is the relationship between CRAG and Self-RAG?", "back": "Both use retrieval evaluation, but differently. CRAG evaluates chunk relevance externally before generation. Self-RAG generates reflection tokens that evaluate both retrieval necessity and passage relevance as part of the generation process."},
        {"front": "When is CRAG most beneficial over standard RAG?", "back": "When retrieval quality is unreliable (noisy corpus, domain shift, query ambiguity). CRAG dynamically adapts: when retrieval is good, it proceeds normally; when bad, it recovers with corrective actions rather than failing silently."},
    ],
    "conversational-rag": [
        {"front": "How does conversational RAG differ from single-turn RAG?", "back": "Conversational RAG maintains conversation history and uses it to contextualize queries. It resolves anaphora (references like it or that), tracks information needs across turns, and decides when to retrieve vs use existing context."},
        {"front": "What is conversational query rewriting?", "back": "Rewriting the current user utterance in the context of conversation history to create a self-standing query for retrieval. For example, What about the other one becomes What other recommendation systems are there."},
        {"front": "How does conversational RAG handle multi-turn information needs?", "back": "The system tracks what information has already been retrieved and what the user has confirmed. It retrieves new information only for uncovered aspects, avoiding redundant retrievals and maintaining coherent context across turns."},
        {"front": "What is the role of memory in conversational RAG?", "back": "Conversation history is stored in short-term memory for context. Retrieved chunks can be cached in working memory. User preferences and past interactions inform future retrievals. Memory also tracks which information the user has seen."},
        {"front": "When should a conversational RAG system retrieve vs generate from memory?", "back": "Retrieve when the current query introduces new information needs not satisfied by existing context. Generate from memory when the answer is already in the conversation history. An explicit retrieval gate decides this based on query novelty."},
        {"front": "What are the evaluation metrics specific to conversational RAG?", "back": "Conversation-level metrics: information completeness across turns, anaphora resolution accuracy, redundancy (re-retrieving same info), and consistency across turns. Turn-level metrics: retrieval relevance and answer faithfulness."},
        {"front": "What is contextual retrieval in conversational settings?", "back": "The query is embedded together with conversation summaries or recent history to provide context for similarity search. This helps the retriever understand the temporal and topical context of the current question."},
    ],
    "domain-specific-rag": [
        {"front": "How does RAG need to be adapted for domain-specific applications?", "back": "Domain-specific RAG requires specialized embedding models (trained on domain corpora), custom chunking strategies (respecting domain document structure), domain-aware rerankers, and specialized retrieval strategies for domain-specific information needs."},
        {"front": "What are the key considerations for RAG in the legal domain?", "back": "Long documents require hierarchical chunking. Citation accuracy is critical. Legal terminology needs specialized embedding models. Temporal filtering ensures only current laws are used. Metadata filtering by jurisdiction, court, and document type."},
        {"front": "How does RAG work for medical/clinical applications?", "back": "Medical RAG requires HIPAA-compliant infrastructure, specialized medical embedding models (BioBERT, PubMedBERT), chunking that preserves clinical context, and careful evaluation to avoid harmful recommendations from incorrect retrieval."},
        {"front": "What is Code-RAG and how does it differ from text RAG?", "back": "Code-RAG retrieves code snippets, documentation, and API references. It requires understanding code structure (functions, classes, modules), handling multiple programming languages, and retrieving code that is syntactically and semantically relevant."},
        {"front": "How does RAG work for scientific literature?", "back": "Scientific RAG handles research papers with complex structure (abstract, methods, results, citations), mathematical notation, figures and tables, and specialized terminology. Chunking must preserve section context and citation relationships."},
        {"front": "What are the challenges in financial domain RAG?", "back": "Time-sensitive data (stock prices, earnings reports) requires temporal filtering. Numerical accuracy is critical for tables and financial statements. Regulatory compliance adds constraints. Multi-entity and multi-period reasoning is common."},
    ],
    "cache-augmented-generation": [
        {"front": "What is Cache-Augmented Generation (CAG) and how does it differ from RAG?", "back": "CAG pre-loads relevant knowledge into the LLM context window via a key-value cache instead of retrieving at query time. It exploits long context windows to avoid the latency and complexity of real-time retrieval."},
        {"front": "When does CAG outperform traditional RAG?", "back": "When the corpus fits within the LLM context window, when queries span multiple documents requiring cross-document reasoning, and when retrieval latency or complexity is a bottleneck. CAG eliminates retrieval latency entirely."},
        {"front": "What are the limitations of CAG compared to RAG?", "back": "CAG is limited by context window size. Very large knowledge bases cannot be pre-loaded. Updates to the knowledge require cache recomputation. RAG is more flexible for dynamic or massive knowledge bases."},
        {"front": "How does cache management work in CAG?", "back": "The KV cache for the knowledge base is computed once and stored. At query time, the query tokens are appended and processed with the pre-computed cache. This avoids re-encoding the knowledge for every query."},
        {"front": "What is the compute profile of CAG vs RAG?", "back": "CAG shifts compute from query-time retrieval to a one-time indexing/prefill cost. RAG has low prefill but per-query retrieval latency. CAG is better for high-query-volume, low-latency scenarios with static or slowly changing knowledge."},
        {"front": "How does CAG handle knowledge updates?", "back": "The cache must be recomputed when the knowledge changes. For frequent updates, a hybrid approach can pre-load stable knowledge and use RAG for dynamic content. Cache invalidation and selective cache update are active research areas."},
    ],
    "streaming-real-time-rag": [
        {"front": "What is streaming RAG and what challenges does it address?", "back": "Streaming RAG handles continuously arriving data (news feeds, social media, IoT sensors). It must index data in real-time, update retrieval indices without downtime, and ensure freshness without degrading query performance."},
        {"front": "How does streaming indexing work in RAG?", "back": "New documents are embedded and inserted into the vector index incrementally. For HNSW, new vectors can be inserted into the graph without rebuilding. For IVF, new clusters update incrementally. Background rebalancing handles index quality."},
        {"front": "What is time-decay retrieval?", "back": "Retrieval scoring incorporates temporal decay: newer documents get a boost, older ones get discounted. The decay function can be linear, exponential, or step-function based on application requirements. Essential for news and real-time data."},
        {"front": "How does streaming RAG handle concept drift?", "back": "As the data distribution changes (new topics, slang, events), the embedding model may become outdated. Solutions include periodic fine-tuning of the embedding model, online learning for the retriever, or adaptive query expansion based on recent queries."},
        {"front": "What are the throughput considerations for streaming RAG?", "back": "Indexing throughput must match data arrival rate. Query latency must remain low despite concurrent indexing. Techniques include separate indexing and querying instances, write-ahead logging, and eventual consistency between index and data source."},
        {"front": "What is real-time personalization in streaming RAG?", "back": "The system tailors retrieval to individual users based on their real-time behavior (clicks, dwell time, queries). User profiles are updated continuously and used to re-rank or filter retrieved results for each user session."},
    ],
    "federated-privacy-rag": [
        {"front": "What is federated RAG and when is it needed?", "back": "Federated RAG retrieves from multiple distributed data sources without centralizing the data. Needed when data cannot leave its source due to privacy regulations (HIPAA, GDPR), competitive sensitivity, or organizational boundaries."},
        {"front": "How does secure retrieval work without exposing data?", "back": "Techniques include on-device retrieval (query goes to each data source, each returns results without exposing full corpus), encrypted search (homomorphic encryption or secure multiparty computation), and differential privacy for rankings."},
        {"front": "What is the trade-off between privacy and retrieval quality in federated RAG?", "back": "Privacy-preserving techniques reduce retrieval quality. On-device retrieval has limited search scope. Encrypted search is computationally expensive. Differential privacy adds noise to rankings. The degree of privacy vs quality is a tunable parameter."},
        {"front": "How does federated RAG handle different data schemas across sources?", "back": "Each source can use its own embedding model and chunking strategy. A federation layer normalizes results into a common format, handles schema mapping, and merges results from heterogeneous sources."},
        {"front": "What are the latency implications of federated RAG?", "back": "Each federated query fans out to multiple sources and waits for the slowest source to respond. Parallel fan-out reduces wall-clock time but increases total compute. Caching common queries and async result combination help manage latency."},
        {"front": "How do you audit a federated RAG system for compliance?", "back": "Access logs for each data source, data processing agreements between parties, anonymization verification, differentially private query tracking, and periodic privacy audits. Each source maintains sovereignty over its data and logs."},
    ],
    "rag-evaluation": [
        {"front": "What are the three dimensions of RAG evaluation?", "back": "Retrieval quality (precision, recall, MRR, NDCG), generation quality (faithfulness, relevance, completeness), and end-to-end quality (overall answer correctness, user satisfaction). Each dimension requires different metrics and evaluation approaches."},
        {"front": "How do you evaluate retrieval quality independently from generation?", "back": "Use retrieval-specific metrics: Precision@k (fraction of relevant results in top-k), Recall@k (fraction of all relevant documents retrieved), MRR (reciprocal rank of first relevant), and NDCG (rank-weighted relevance)."},
        {"front": "How do you evaluate answer faithfulness in RAG?", "back": "Check whether the generated answer is fully supported by the retrieved context. Automatic metrics include NLI-based faithfulness scores, token-level entailment, and LLM-as-judge evaluation. Human evaluation remains the gold standard."},
        {"front": "What is the RAGAS evaluation framework?", "back": "RAGAS (Retrieval Augmented Generation Assessment) measures four dimensions: faithfulness (answer supported by context), answer relevance (answers the question), context precision (retrieved context is relevant), and context recall (all relevant info retrieved)."},
        {"front": "What is the role of LLM-as-judge in RAG evaluation?", "back": "An LLM is prompted to evaluate each RAG output on specific criteria (faithfulness, relevance, completeness) with a scoring rubric. This enables scalable automated evaluation but requires careful prompt design and calibration."},
        {"front": "How do you build a RAG evaluation dataset?", "back": "Create query-answer pairs with ground-truth answers and relevant document IDs. Augment with edge cases (ambiguous queries, out-of-domain questions, multi-hop reasoning). Include known negatives to test refusal when no relevant info exists."},
    ],
    "text-to-sql": [
        {"front": "What is text-to-SQL and how does it relate to structured grounding?", "back": "Text-to-SQL converts natural language questions into SQL queries, enabling non-technical users to query databases. It is a form of structured grounding where the retrieval target is a database schema and query construction is the generation task."},
        {"front": "What are the main challenges in text-to-SQL?", "back": "Schema complexity (large databases with many tables and columns), ambiguity (the same question can have multiple valid SQL interpretations), value matching (mapping NL entities to DB values), and compositional generalization (novel query patterns)."},
        {"front": "How does RAG apply to text-to-SQL systems?", "back": "Relevant schema elements (tables, columns, relationships) and example queries are retrieved from a database catalog to augment the prompt. This helps the LLM understand the schema structure and follow query patterns specific to the database."},
        {"front": "What is the DAIL-SQL approach?", "back": "A prompt organization strategy that decomposes text-to-SQL into: schema representation (concise table/column descriptions), example selection (retrieve similar Q-SQL pairs), and generation with intermediate reasoning (step-by-step SQL construction)."},
        {"front": "What evaluation metrics are used for text-to-SQL?", "back": "Execution accuracy (does the query produce correct results?), exact set match (does the SQL structure match?), and test-suite accuracy (passes multiple test cases). Execution accuracy is most robust as it tolerates semantically equivalent variations."},
        {"front": "How do you handle ambiguous natural language in text-to-SQL?", "back": "Multi-step approaches: first clarify the intent through question decomposition, then generate SQL for each sub-question, and combine. Using few-shot examples with the same ambiguity patterns helps the model learn disambiguation strategies."},
    ],
    "knowledge-graph-grounding": [
        {"front": "What is knowledge graph grounding and how does it differ from text retrieval?", "back": "Knowledge graph grounding retrieves structured facts from a knowledge graph (entities, relations, attributes) rather than unstructured text chunks. It enables precise, multi-hop reasoning over structured data with explicit relationships."},
        {"front": "What are the main approaches to grounding LLMs in knowledge graphs?", "back": "Linearization converts KG triples to text for standard RAG. Graph-aware embedding uses graph neural networks for retrieval. Structured prompting includes schema information. Graph traversal executes multi-hop queries step by step."},
        {"front": "How does GraphRAG work?", "back": "Documents are processed to extract entities and relationships, building a knowledge graph. At query time, relevant subgraphs are retrieved and used as context. GraphRAG enables multi-hop reasoning and aggregating information across documents."},
        {"front": "What is the difference between node-level and subgraph-level retrieval?", "back": "Node-level retrieves individual entities or triples. Subgraph-level retrieves connected structures (e.g., all entities within 2 hops of a seed entity). Subgraph retrieval preserves relationship context but is more expensive."},
        {"front": "How do you evaluate knowledge graph grounding?", "back": "QA accuracy on KG-based benchmarks (WebQuestions, ComplexWebQuestions), hit rate for entity retrieval, path accuracy for multi-hop queries, and faithfulness of generated answers to the retrieved KG facts."},
        {"front": "What are the scalability challenges for KG grounding?", "back": "Large KGs with millions of entities require efficient indexing (graph partitioning, entity embeddings). Multi-hop traversal over large graphs is exponentially expensive. Approximation techniques like beam search over paths help manage cost."},
    ],
    "api-as-retrieval": [
        {"front": "What is API-as-retrieval and how does it extend RAG?", "back": "API-as-retrieval treats API calls as a retrieval mechanism alongside vector search. Instead of only retrieving text chunks, the system can call external APIs (weather, stock prices, calendars) to get structured data as retrieval context."},
        {"front": "How do function calling and API retrieval relate in agentic systems?", "back": "Function calling is the mechanism by which the model requests API execution. API-as-retrieval frames function calling as retrieval: the model retrieves live data from APIs just as it retrieves documents from vector stores."},
        {"front": "What is schema-guided API retrieval?", "back": "The model receives API schemas (endpoints, parameters, response format) as part of the prompt context. It selects the appropriate API, constructs the call, and processes the structured response, treating the API schema as a retrieval index."},
        {"front": "How does the system decide between vector retrieval and API calls?", "back": "The model examines the query and determines which retrieval tool is most appropriate. Static information uses vector search. Dynamic or structured information (real-time data, computations) uses API calls. The decision is made per-query by the agent."},
        {"front": "What are the latency considerations for API-as-retrieval?", "back": "API calls add network latency (50-500ms per call). Parallel API calls reduce total latency. Caching API responses for common queries helps. The model should batch or pipeline requests to minimize overall response time."},
        {"front": "How do you handle API failures in retrieval?", "back": "Timeout and retry logic with exponential backoff, fallback to cached responses or alternative APIs, graceful degradation (inform user of failure), and validation of API responses before feeding them to the LLM."},
    ],
}


def make_deck(slug):
    """Generate flashcard deck HTML."""
    cards = FLASHCARDS_D[slug]
    cards_json = json.dumps(cards, ensure_ascii=False)
    deck = f'\n<div class="flashcard-deck" data-deck-id="{slug}" data-cards=\'{cards_json}\'></div>\n'
    return deck


def process_file(filepath):
    """Add flashcard deck to a file."""
    slug = os.path.splitext(os.path.basename(filepath))[0]
    deck = make_deck(slug)
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    last_div = content.rfind('</div>')
    if last_div >= 0:
        insert_pos = last_div + 6
        new_content = content[:insert_pos] + deck + content[insert_pos:]
    else:
        new_content = content.rstrip() + '\n' + deck.lstrip('\n')
    
    with open(filepath, 'w') as f:
        f.write(new_content)
    
    return slug


def validate_file(filepath):
    """Validate the data-cards JSON in a file."""
    with open(filepath, 'r') as f:
        content = f.read()
    matches = re.findall(r"data-cards='([^']+)'", content)
    for m in matches:
        try:
            cards = json.loads(m)
            assert isinstance(cards, list)
            for c in cards:
                assert 'front' in c and 'back' in c
        except (json.JSONDecodeError, AssertionError) as e:
            print(f"  INVALID JSON in {os.path.basename(filepath)}: {e}")
            return False
    print(f"  Valid JSON OK: {len(matches)} deck(s)")
    return True


def process_batch(batch_id, branch_name, files_rel, commit_msg):
    """Process a batch of files."""
    print(f"\n=== {batch_id}: {branch_name} ===")
    
    # Clean state, branch from main
    subprocess.run(['git', 'stash'], cwd=BASE, capture_output=True)
    subprocess.run(['git', 'checkout', '-f', 'main'], cwd=BASE, capture_output=True)
    
    result = subprocess.run(
        ['git', 'checkout', '-b', branch_name],
        cwd=BASE, capture_output=True, text=True
    )
    if result.returncode != 0:
        subprocess.run(['git', 'branch', '-D', branch_name], cwd=BASE, capture_output=True)
        subprocess.run(['git', 'checkout', '-b', branch_name], cwd=BASE, capture_output=True)
    print(f"  Branch: {branch_name}")
    
    files_abs = [os.path.join(BASE, f) for f in files_rel]
    
    processed = []
    progress_lines = []
    for fpath in files_abs:
        relpath = os.path.relpath(fpath, BASE)
        slug = process_file(fpath)
        processed.append(slug)
        ok = validate_file(fpath)
        n_cards = len(FLASHCARDS_D[slug])
        status = '[OK]' if ok else '[FAIL]'
        progress_lines.append(f"- [x] {batch_id}: `{relpath}` ({n_cards} cards) {status}")
        print(f"    {relpath}: {n_cards} cards {status}")
    
    # Progress file
    progress_path = os.path.join(BASE, 'plans/interactivity-diagrams-progress.md')
    os.makedirs(os.path.dirname(progress_path), exist_ok=True)
    
    header = f"## {batch_id} - {branch_name}\n\n"
    body = '\n'.join(progress_lines) + '\n'
    
    if os.path.exists(progress_path):
        with open(progress_path, 'r') as f:
            existing = f.read()
        with open(progress_path, 'w') as f:
            f.write(existing.rstrip() + '\n\n' + header + body)
    else:
        with open(progress_path, 'w') as f:
            f.write(f"# Interactivity Diagrams Progress\n\n{header}{body}")
    
    print(f"  Progress updated, {len(processed)} files")
    
    # Commit
    subprocess.run(['git', 'add', '-A'], cwd=BASE, capture_output=True)
    result = subprocess.run(
        ['git', 'commit', '-m', commit_msg],
        cwd=BASE, capture_output=True, text=True
    )
    print(result.stdout.strip()[:300])
    
    # Force push
    subprocess.run(
        ['git', 'push', '-f', 'origin', branch_name],
        cwd=BASE, capture_output=True, text=True
    )
    
    result = subprocess.run(
        ['git', 'rev-parse', 'HEAD'],
        cwd=BASE, capture_output=True, text=True
    )
    commit_hash = result.stdout.strip()
    print(f"  Commit: {commit_hash}")
    
    return commit_hash, len(processed)


# ====== Batch DI-1.3d ======
print("\n\n========== BATCH DI-1.3d ==========")
d_hash, d_count = process_batch(
    'DI-1.3d', 'di/flash-genai-reasoning-01',
    [
        'docs/genai/reasoning/reasoning-rl.md',
        'docs/genai/reasoning/agentic-rl.md',
        'docs/genai/reasoning/reasoning-distillation.md',
        'docs/genai/reasoning/reward-modeling-deep-dive.md',
        'docs/genai/reasoning/process-reward-models.md',
        'docs/genai/post-training/post-training-pipeline.md',
        'docs/genai/post-training/preference-optimization-advanced.md',
        'docs/genai/post-training/model-merging.md',
        'docs/genai/multimodal/vision-language-models.md',
        'docs/genai/multimodal/diffusion-models.md',
        'docs/genai/multimodal/text-to-image.md',
        'docs/genai/multimodal/speech-audio.md',
    ],
    'DI-1.3d: Add flashcard decks to genai-reasoning-01 (12 files)'
)

# ====== Batch DI-1.3e ======
print("\n\n========== BATCH DI-1.3e ==========")
e_hash, e_count = process_batch(
    'DI-1.3e', 'di/flash-genai-multimodal-01',
    [
        'docs/genai/multimodal/video-understanding.md',
        'docs/genai/multimodal/video-generation-world-models.md',
        'docs/genai/multimodal/3d-and-spatial-ai.md',
        'docs/genai/multimodal/vla-robotics-foundation-models.md',
        'docs/genai/multimodal/multimodal-rag.md',
        'docs/genai/multimodal/native-multimodal-models.md',
        'docs/genai/multimodal/any-to-any-generation.md',
        'docs/genai/multimodal/flow-matching.md',
        'docs/genai/rag/rag-fundamentals.md',
        'docs/genai/rag/chunking-strategies.md',
        'docs/genai/rag/embedding-models.md',
        'docs/genai/rag/vector-databases.md',
    ],
    'DI-1.3e: Add flashcard decks to genai-multimodal-01 (12 files)'
)

# ====== Batch DI-1.3f ======
print("\n\n========== BATCH DI-1.3f ==========")
f_hash, f_count = process_batch(
    'DI-1.3f', 'di/flash-genai-rag-01',
    [
        'docs/genai/rag/retrieval-strategies.md',
        'docs/genai/rag/reranking.md',
        'docs/genai/rag/advanced-rag.md',
        'docs/genai/rag/agentic-rag.md',
        'docs/genai/rag/corrective-rag.md',
        'docs/genai/rag/conversational-rag.md',
        'docs/genai/rag/domain-specific-rag.md',
        'docs/genai/rag/cache-augmented-generation.md',
        'docs/genai/rag/streaming-real-time-rag.md',
        'docs/genai/rag/federated-privacy-rag.md',
        'docs/genai/rag/rag-evaluation.md',
        'docs/genai/structured-grounding/text-to-sql.md',
        'docs/genai/structured-grounding/knowledge-graph-grounding.md',
        'docs/genai/structured-grounding/api-as-retrieval.md',
    ],
    'DI-1.3f: Add flashcard decks to genai-rag-01 (14 files)'
)

print(f"\n\n========== SUMMARY ==========")
print(f"DI-1.3d: {d_hash} ({d_count} files)")
print(f"DI-1.3e: {e_hash} ({e_count} files)")
print(f"DI-1.3f: {f_hash} ({f_count} files)")
print(f"Total: {d_count + e_count + f_count} files")
