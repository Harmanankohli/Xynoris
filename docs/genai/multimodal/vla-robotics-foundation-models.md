---
title: "VLA & Robotics Foundation Models"
tags:
  - genai
  - multimodal
  - robotics
  - vla
  - vision-language-action
  - foundation-models
  - diffusion-policy
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# VLA & Robotics Foundation Models

## TL;DR

Vision-Language-Action (VLA) models extend vision-language models (VLMs) to robotics by adding an **action output head** that produces robot control commands. The VLM backbone processes visual observations and language instructions; the action head outputs motor commands (joint positions, end-effector poses, or gripper actions). Two dominant action output paradigms exist: **action tokenization** (discretize continuous actions into tokens, predict autoregressively like language) and **diffusion policies** (use a diffusion model to generate continuous action sequences). Training data comes from **teleoperation** (humans controlling robots), **cross-embodiment datasets** (combining data from different robot types), and **sim-to-real** transfer. The "physical AI" stack — as framed by NVIDIA, Tesla, and Figure — positions VLA models as the perception-action backbone of general-purpose robots, analogous to LLMs for text.

## Intuition

A VLA model is like giving a vision-language model hands. A VLM can look at a picture of a messy kitchen and tell you "there's a red cup on the counter." A VLA model can look at the same kitchen and say "move the arm 15cm left, close the gripper, lift 10cm, move right 30cm, open gripper" — it translates perception and language into physical actions.

The fundamental challenge: language tokens are discrete (you pick from a vocabulary), but robot actions are continuous (joint angles, forces, velocities). How do you bridge this gap? Two schools: (1) discretize actions into bins and treat them like tokens, or (2) use a generative model (diffusion) to produce continuous outputs.

## How It Works

### VLA Architecture

```mermaid
flowchart TD
    subgraph Inputs
        IMG["Camera Image(s)"]
        LANG["Language Instruction\n'pick up the red cup'"]
    end
    subgraph Backbone["VLM Backbone"]
        VIT["Vision Encoder\n(SigLIP, DINOv2)"]
        LLM["Language Model\n(Phi, Llama, PaLM)"]
        VIT --> LLM
        LANG --> LLM
    end
    subgraph ActionHead["Action Output"]
        AT["Action Tokenizer\n(discrete bins)"]
        DP["Diffusion Policy\n(continuous)"]
    end
    IMG --> VIT
    LLM --> AT
    LLM --> DP
    AT --> ACT["Robot Actions\n(joint pos, gripper)"]
    DP --> ACT

linkStyle default stroke:#888,stroke-width:1.5px;
```

The backbone is typically a pretrained VLM (e.g., PaLI-X, PaLM-E, or a fine-tuned Llama with vision encoder). The action head is added on top:

| Component | Action Tokenization | Diffusion Policy |
|-----------|-------------------|------------------|
| Output | Discrete tokens (like language) | Continuous action vectors |
| Training | Cross-entropy loss, next-token prediction | Denoising/diffusion loss |
| Inference | Autoregressive sampling | Iterative denoising (10-50 steps) |
| Multi-modality | Requires sampling tricks for multi-modal actions | Naturally handles multi-modal action distributions |
| Precision | Limited by bin resolution | Continuous, sub-millimeter precision |
| Speed | Fast (single pass per token) | Slower (multiple denoising steps) |

### Action Tokenization

Continuous actions are discretized into bins. For a 7-DoF robot arm with gripper:

$$\text{action} = [\theta_1, \theta_2, \ldots, \theta_7, g] \quad \text{(8 continuous values: 7 joint angles + gripper)}$$

Each dimension is binned into $B$ bins (typically 256). The action sequence is tokenized as:

$$\text{tokens} = [\text{bin}(\theta_1), \text{bin}(\theta_2), \ldots, \text{bin}(\theta_7), \text{bin}(g)]$$

???+ eli5 "🧸 Explain Like I'm 5"
    A robot arm has 7 joints that can rotate to different angles (θ₁…θ₇), plus a gripper (open/close).
    Together these 8 numbers fully specify the robot's position. To use a language model for control,
    we convert each continuous angle to a discrete "bin" — like rounding a temperature to the nearest
    degree. With 256 bins per dimension, a full pose becomes a sequence of 8 integers. The language
    model then predicts these integers autoregressively, just like it would predict words in a sentence.
    "Left elbow at bin 134" → "right shoulder at bin 89" → etc. It's translation: real-valued physics
    into the language model's native discrete token vocabulary.

The model predicts these tokens autoregressively, just like language. RT-2 (Robotics Transformer 2) uses this approach, treating actions as "words" in the robot's vocabulary.

**Advantage**: Leverages the full power of language model pretraining — the model already knows how to predict sequences of tokens.

**Limitation**: Discretization introduces quantization error. For fine manipulation (inserting a USB cable), 256 bins may not suffice. Multi-modal action distributions (go left OR right) require special handling (e.g., sampling from the token distribution rather than argmax).

### Diffusion Policies

Instead of discretizing, use a diffusion model to generate continuous action sequences:

1. **Input**: Observation (image + proprioception) and language instruction encoded by the VLM backbone
2. **Diffusion**: Start from random noise in action space, iteratively denoise to produce a sequence of actions (e.g., 16 future timesteps)
3. **Output**: Continuous action trajectory $[\mathbf{a}_t, \mathbf{a}_{t+1}, \ldots, \mathbf{a}_{t+15}]$

```mermaid
flowchart LR
    Obs["Observation\n(image + state)"] --> Enc["VLM Encoder"]
    Lang["Instruction"] --> Enc
    Noise["Random Noise\n(action chunk)"] --> Diff["Denoising\n(10-50 steps)"]
    Enc -->|"conditioning"| Diff
    Diff --> Actions["Action Sequence\na_t, ..., a_t+15"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Advantage**: Handles multi-modal distributions natively (the diffusion model can generate different valid actions for ambiguous situations). Continuous output has no quantization error. Can capture correlations between action dimensions.

**Limitation**: Slower inference (multiple denoising steps). Requires careful design of the conditioning mechanism to integrate with the VLM backbone.

### Training Data Sources

**Teleoperation**: A human controls the robot (via joystick, VR headset, or exoskeleton) while the robot performs tasks. The robot records its observations (cameras, joint encoders) and the human's actions. This produces high-quality, task-directed data but is expensive and slow (~$10-50/hour of robot time).

**Cross-embodiment datasets**: Combine data from different robots (different arm types, different camera setups, different action spaces). This requires:
- **Action space alignment**: Map different robots' actions to a common representation (e.g., end-effector delta poses)
- **Visual domain adaptation**: Handle different camera viewpoints, lighting, and backgrounds
- **Shared embodiment tokens**: Special tokens that indicate which robot is acting

Open X-Embodiment (OXE) is the largest cross-embodiment dataset, combining data from 22 robot embodiments.

**Sim-to-real**: Train in simulation (Isaac Sim, MuJoCo, PyBullet), then transfer to real robots. Key techniques:
- **Domain randomization**: Vary textures, lighting, physics parameters in simulation
- **Sim-to-real transfer**: Fine-tune on a small amount of real data after simulation pretraining
- **Digital twins**: Create a photorealistic simulation of the real environment

### The Physical AI Stack

```mermaid
flowchart TD
    subgraph Perception["Perception Layer"]
        CAM["Cameras, LiDAR, Tactile"]
        ENC["Foundation Model\n(VLM backbone)"]
        CAM --> ENC
    end
    subgraph Planning["Planning Layer"]
        VLA["VLA Model\n(action generation)"]
        WORLD["World Model\n(predict outcomes)"]
        ENC --> VLA
        ENC --> WORLD
        WORLD --> VLA
    end
    subgraph Execution["Execution Layer"]
        CTRL["Low-level Controller\n(joint PD, force control)"]
        ROBOT["Robot Hardware"]
        VLA -->|"high-freq actions"| CTRL
        CTRL --> ROBOT
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**NVIDIA's framing**: The VLA model is the "brain" running on GPU (perception + action planning), while the "body" is the robot's low-level controller running at 1kHz on embedded hardware. The VLA outputs high-level actions (e.g., 5-30 Hz), which the low-level controller interpolates into smooth joint trajectories.

**Tesla Optimus**: End-to-end neural network from cameras to motor commands, trained on teleoperation data from Tesla's fleet. Emphasizes scaling data collection through manufacturing deployment.

**Figure**: General-purpose humanoid robot with VLA backbone. Focuses on natural language instruction and dexterous manipulation.

### How Robotics Interviews Differ

Robotics ML interviews differ from pure NLP/vision interviews:

- **Control theory basics**: PID controllers, state estimation, dynamics models. You don't need to be an expert, but understanding the control stack below the ML model is expected.
- **Real-time constraints**: Latency requirements (VLA must output at 5-30 Hz), safety constraints (collision avoidance), and graceful degradation.
- **Data efficiency**: Real robot data is expensive. Interviewers care about how you handle small datasets, sim-to-real transfer, and data augmentation.
- **Evaluation**: You can't just run a benchmark — real-world evaluation requires physical robots, reproducibility is hard, and metrics are task-specific.
- **Safety**: Unlike text generation, wrong actions can damage hardware or injure people. Safety constraints and human-in-the-loop patterns are critical.

## Key Equations

**Action tokenization — discretization**:

$$\text{bin}(a_i) = \left\lfloor \frac{a_i - a_{\min}}{a_{\max} - a_{\min}} \times B \right\rfloor$$


where $B$ is the number of bins (typically 256) and $[a_{\min}, a_{\max}]$ is the action range.

**Diffusion policy loss**:

$$\mathcal{L} = \mathbb{E}_{t, \boldsymbol{\epsilon}, \mathbf{a}_0} \left[ \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{a}_t, t, \text{obs}, \text{lang}) \|^2 \right]$$


where $\mathbf{a}_t$ is the noisy action chunk, and the model is conditioned on observation and language.

???+ eli5 "🧸 Explain Like I'm 5"
    A diffusion policy turns random twitching into a smooth motion. Think of the robot arm starting with pure jitter (noise) and, step by step, the model cleaning it into a clean reach-and-grab for the cup. It looks at what it sees and what you said, then predicts which **noise** to peel off at each step — the **loss** just compares that guess to the real added noise. Because diffusion keeps several possibilities alive, it can imagine multiple valid grasps and pick the best. That is why it handles tricky, multi-way actions better than a single fixed guess.

**Cross-embodiment alignment**:

$$\mathbf{a}_{\text{aligned}} = T_{\text{emb}}(\mathbf{a}_{\text{raw}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


where $T_{\text{emb}}$ maps robot-specific actions to a shared representation (e.g., end-effector delta pose in a common frame).

## Code Implementation

### VLA Action Tokenization

```python
import torch
import torch.nn as nn

class ActionTokenizer:
    """Discretize continuous robot actions into tokens."""
    def __init__(self, n_bins: int = 256, action_dim: int = 7):
        self.n_bins = n_bins
        self.action_dim = action_dim
        # Per-dimension action ranges (would be computed from dataset)
        self.action_min = torch.full((action_dim,), -1.0)
        self.action_max = torch.full((action_dim,), 1.0)

    def encode(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert continuous actions to token indices."""
        # actions: (batch, action_dim)
        normalized = (actions - self.action_min) / (self.action_max - self.action_min)
        normalized = normalized.clamp(0, 1)
        tokens = (normalized * (self.n_bins - 1)).long()
        return tokens

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Convert token indices back to continuous actions."""
        normalized = tokens.float() / (self.n_bins - 1)
        actions = normalized * (self.action_max - self.action_min) + self.action_min
        return actions


class SimpleVLA(nn.Module):
    """Simplified VLA: VLM backbone + action token head."""
    def __init__(self, vocab_size=32000, action_bins=256, d_model=512, n_actions=7):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead=8, batch_first=True),
            num_layers=6,
        )
        # Action heads: one per action dimension
        self.action_heads = nn.ModuleList([
            nn.Linear(d_model, action_bins) for _ in range(n_actions)
        ])

    def forward(self, input_ids, vision_features=None):
        """
        input_ids: (batch, seq_len) - tokenized text + action tokens
        vision_features: (batch, n_patches, d_model) - optional vision input
        """
        x = self.embedding(input_ids)
        if vision_features is not None:
            x = torch.cat([vision_features, x], dim=1)
        hidden = self.transformer(x)

        # Predict action tokens from the last hidden state
        action_logits = [head(hidden[:, -1]) for head in self.action_heads]
        return torch.stack(action_logits, dim=1)  # (batch, n_actions, n_bins)
```

### Diffusion Policy

```python
class DiffusionPolicy(nn.Module):
    """Diffusion policy for continuous action generation."""
    def __init__(self, obs_dim=512, action_dim=7, action_horizon=16, d_model=256):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim

        # Observation encoder (would be VLM backbone in practice)
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # Noise prediction network (simplified MLP instead of U-Net)
        self.noise_net = nn.Sequential(
            nn.Linear(action_dim * action_horizon + d_model + 1, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, action_dim * action_horizon),
        )

    def forward(self, noisy_actions, t, obs_embedding):
        """
        noisy_actions: (batch, horizon, action_dim)
        t: (batch,) timestep
        obs_embedding: (batch, obs_dim) observation features
        """
        B = noisy_actions.shape[0]
        actions_flat = noisy_actions.reshape(B, -1)
        t_embed = t.float().unsqueeze(-1) / 1000.0
        x = torch.cat([actions_flat, obs_embedding, t_embed], dim=-1)
        noise_pred = self.noise_net(x)
        return noise_pred.reshape(B, self.action_horizon, self.action_dim)

    @torch.no_grad()
    def act(self, obs_embedding, n_steps=20):
        """Generate actions via diffusion denoising."""
        B = obs_embedding.shape[0]
        device = obs_embedding.device

        # Start from noise
        actions = torch.randn(B, self.action_horizon, self.action_dim, device=device)
        dt = 1.0 / n_steps

        for i in range(n_steps):
            t = torch.full((B,), i * dt, device=device)
            noise_pred = self(actions, t, obs_embedding)
            actions = actions - dt * noise_pred  # reverse flow step

        return actions
```

## Interview Angle

- **"How would you design a robot foundation model?"** — Start with a pretrained VLM backbone (vision + language understanding). Add an action output head — either action tokenization (discretize actions into bins, predict like language) or diffusion policy (generate continuous action sequences). Train on a mix of teleoperation data, cross-embodiment datasets, and simulation data. Fine-tune on target robot and task. Deploy with a low-level controller for safety and smoothness.
- **"Action tokenization vs diffusion policy — when would you choose each?"** — Action tokenization leverages language model pretraining directly and is simpler to implement, but suffers from quantization error and struggles with multi-modal action distributions. Diffusion policies handle continuous actions naturally and capture multi-modality, but are slower at inference. For fine manipulation tasks (insertion, assembly), diffusion policies are preferred. For coarse tasks (navigation, pick-and-place), tokenization works well.
- **"How do you handle the scarcity of robot data?"** — Three strategies: (1) Sim-to-real — train in simulation with domain randomization, fine-tune on small real datasets. (2) Cross-embodiment pretrain — combine data from many robot types to learn general manipulation priors. (3) VLM transfer — leverage the pretrained VLM backbone's visual and language understanding, so the action head only needs to learn the motor mapping.
- **"What's the role of the low-level controller?"** — The VLA model outputs high-level actions at 5-30 Hz (e.g., target joint positions or end-effector poses). The low-level controller runs at 1kHz, interpolating between VLA outputs, enforcing joint limits and collision constraints, and providing smooth, safe motion. This separation is critical for safety — the VLA can't be trusted to generate safe trajectories at 1kHz.
- **"How would you evaluate a VLA model?"** — Task success rate on a standardized benchmark (e.g., a manipulation task suite). Generalization to novel objects, layouts, and instructions. Robustness to visual perturbations (lighting, background). Data efficiency (how much teleoperation data is needed). Real-world deployment metrics (cycle time, failure recovery, human intervention rate).

## Common Mistakes

- **Ignoring the sim-to-real gap**: Simulation physics is imperfect. Models trained purely in simulation often fail on real robots due to visual differences (textures, lighting), dynamics differences (friction, deformation), and sensor noise. Domain randomization and real fine-tuning are essential.
- **Treating VLA as pure ML**: Robotics requires systems thinking. The ML model is one component in a stack that includes perception, planning, control, and safety. Ignoring the control layer or safety constraints leads to deployable-looking models that can't actually be used.
- **Over-indexing on language instruction**: Many real robot tasks are better specified by demonstration (show the robot what to do) or goal images (here's what the result should look like). Language is ambiguous ("pick up the cup" — which cup? where? how?).
- **Evaluating only in simulation**: Simulation success doesn't transfer 1:1 to real robots. A model that achieves 95% success in simulation might achieve 60% in reality. Always validate on real hardware.
- **Ignoring latency requirements**: A VLA model that takes 500ms per inference can't control a robot that needs actions at 10Hz. Model optimization (quantization, distillation, early exit) is critical for real-time deployment.

## Connections

- **→ [Vision-Language Models](vision-language-models.md)**: VLA models build on VLM backbones — understanding CLIP, SigLIP, and multimodal fusion is prerequisite.
- **→ [Diffusion Models](diffusion-models.md)**: Diffusion policies use the same denoising principles as image/video diffusion, applied to action sequences.
- **→ [Video Generation & World Models](video-generation-world-models.md)**: World models generate synthetic training data for VLA models via action-conditioned video prediction.
- **→ [Agent Architectures](../agentic-systems/agent-architectures.md)**: VLA models are agents that act in the physical world; the same planning and memory concepts apply.
- **→ [Computer-Use Agents](../agentic-systems/computer-use-agents.md)**: Computer-use agents and VLA models both map perception to actions, but in different domains (GUI vs physical).
- **→ [Agent Architectures](../agentic-systems/agent-architectures.md)**: VLA models are agents that act in the physical world; the same planning, memory, and tool-use concepts apply.

## Knowledge Check

??? question "What is the main architectural difference between a VLM and a VLA model?"
    A VLM outputs text (language tokens). A VLA model adds an action output head that produces robot control commands. The VLM backbone provides visual and language understanding; the action head translates this into motor commands via either action tokenization (discrete bins) or a diffusion policy (continuous actions).

??? question "Why might diffusion policies be preferred over action tokenization for fine manipulation?"
    Diffusion policies produce continuous action outputs with no quantization error, which is critical for fine manipulation (e.g., inserting a pin into a hole requires sub-millimeter precision). They also naturally handle multi-modal action distributions — when multiple valid actions exist (go left or right around an obstacle), the diffusion model can represent both modes without mode collapse.

??? question "What is cross-embodiment training and why is it important?"
    Cross-embodiment training combines data from different robot types (different arm configurations, different action spaces, different cameras) into a single training dataset. This is important because individual robots have limited data; combining data across embodiments lets the model learn general manipulation priors (grasping, pushing, placing) that transfer across robots. The challenge is aligning different action spaces to a common representation.

??? question "Why does the VLA model need a low-level controller?"
    The VLA model runs at 5-30 Hz (limited by GPU inference time and camera frame rate). Real robots need control signals at 1kHz for smooth, safe motion. The low-level controller interpolates between VLA outputs, enforces joint limits and collision constraints, and provides impedance/force control for safe contact. This separation also adds a safety layer — the controller can override unsafe VLA commands.

??? question "How does sim-to-real transfer work for robotics?"
    Train the model in simulation with domain randomization (vary textures, lighting, physics parameters, camera noise) so it learns robust features. Then fine-tune on a small amount of real robot data to bridge the remaining gap. The simulation provides unlimited, cheap data; the real data anchors the model to physical reality. Key challenge: the gap is often in dynamics (friction, deformation) and visual details (reflections, transparency) that are hard to simulate accurately.
<div class="flashcard-deck" data-deck-id="vla-robotics-foundation-models" data-cards='[{"front": "What is a VLA model and how does it extend a VLM?", "back": "A Vision-Language-Action (VLA) model extends a VLM by adding an action output head that produces robot control commands. The VLM backbone processes visual observations and language instructions while the action head outputs motor commands."}, {"front": "How do VLA models handle continuous robot actions?", "back": "Two paradigms: action tokenization discretizes continuous actions into bins predicted autoregressively like language tokens. Diffusion policies use a diffusion model to generate continuous action sequences directly."}, {"front": "What is cross-embodiment training and why does it matter?", "back": "Combining robot data from different robot types (arms, quadrupeds, humanoids) into a single training dataset. It enables broader generalization but requires handling different action spaces, observation spaces, and dynamics."}, {"front": "How does sim-to-real transfer work in VLA training?", "back": "Training in simulation with domain randomization (varying physics, lighting, textures) and then deploying to real robots. The policy learns robust features that generalize despite the sim-to-real gap."}, {"front": "What is a diffusion policy for robot control?", "back": "A diffusion model that generates a sequence of future actions (not just one step) conditioned on current observations. It produces smooth, coherent action trajectories rather than independent per-timestep predictions."}, {"front": "What data sources are used for training VLA models?", "back": "Teleoperation data from humans controlling robots, cross-embodiment datasets combining data from different robot types, simulation data with domain randomization, and web video data for pre-training visual representations."}, {"front": "What is the Physical AI stack as described by NVIDIA and Tesla?", "back": "A layered architecture with perception models (vision, lidar), foundation models (VLAs, world models), control layers (MPC, low-level controllers), and simulation infrastructure. VLA models serve as the perception-action backbone."}]'></div>

