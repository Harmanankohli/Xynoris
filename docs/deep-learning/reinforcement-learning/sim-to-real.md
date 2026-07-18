---
title: "Sim-to-Real Transfer"
tags:
  - reinforcement-learning
  - robotics
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Sim-to-Real Transfer

## TL;DR

**Sim-to-real transfer** is the challenge of training a robot AI in a computer simulation and then deploying it on a real physical robot. The problem: simulations are never perfectly accurate — real-world surfaces have friction, real motors have delays, real sensors have noise that the simulation didn't model. A policy trained in a "perfect" simulation often fails immediately on real hardware. The most effective fix is **domain randomization**: during training, randomly vary every simulation parameter — floor friction, motor strength, sensor noise, object weight — so the policy sees many different "versions" of reality. When it encounters the actual real world, it treats that as just another variation it's seen before. This is how companies like OpenAI trained robot hands to solve Rubik's Cubes.

## Intuition

You learned to ride a bike in a parking lot (simulation). The real road has potholes, gravel patches, wind gusts, and uneven pavement. If you practiced in the same perfect parking lot every time, the first real pothole would throw you off. But if you practiced in parking lots with differently spaced cracks, varying slopes, wet patches, and occasional obstacles, you'd learn a robust balancing strategy that handles potholes without thinking. Domain randomization is that varied practice — it exposes the policy to enough variation that real-world imperfections feel like just another variant the policy has seen.

```mermaid
graph TD
    subgraph "Sim-to-Real Pipeline"
        A["Real System"] --> B["System Identification"]
        B --> C["Simulation Environment"]
        D["Domain Randomization"] --> C
        C --> E["Train RL Policy in Simulation"]
        E --> F["Zero-Shot Transfer to Real"]
        F --> G["Real-World Performance"]
        G -->|"Failure cases"| D
        G -->|"Model mismatch"| B
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### The Reality Gap

The reality gap is the set of differences between simulation and the real world. These include:

| Dimension | Simulator | Real World |
|-----------|-----------|------------|
| Physics | Simplified (e.g., rigid body) | Complex (deformation, friction) |
| Actuators | Ideal torque/velocity | Latency, backlash, saturation |
| Sensors | Perfect readings | Noise, delay, dropouts |
| Dynamics | Stationary | Wear, temperature dependence |
| Timing | Deterministic steps | Variable computation time |

Formally, if the simulator defines MDP $\mathcal{M}_{\text{sim}}$ and the real world defines $\mathcal{M}_{\text{real}}$, the goal is to find a policy $\pi^*$ that maximizes $J_{\text{real}}(\pi) = \mathbb{E}_{\mathcal{M}_{\text{real}}}[R]$ while only having access to $\mathcal{M}_{\text{sim}}$. The expected transfer return $J_{\text{real}}(\pi_{\text{sim}})$ is usually much lower than $J_{\text{sim}}(\pi_{\text{sim}})$.

### Domain Randomization

Domain randomization (DR) trains a policy over a distribution of simulation parameters rather than a single fixed setting. The policy learns to perform well across a wide range of dynamics, making it robust to the specific dynamics of the real world:

$$\pi^* = \arg\max_\pi \mathbb{E}_{\xi \sim \Xi} \left[ \mathbb{E}_{\mathcal{M}_{\text{sim}}(\xi)}[R(\pi)] \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Domain randomization trains a robot policy not on one fixed simulation but on thousands
    of randomly varied simulations — different gravity, friction, motor strength, sensor noise.
    This formula says: find the policy π that gets the best reward on average across ALL these
    varied simulations. ξ is the "simulation knob setting" drawn from a distribution Ξ. By
    optimizing for the average, the policy learns strategies that work across all variants.
    When you deploy to the real world, the real world becomes just another "sample" from this
    distribution — and if the range of simulations is wide enough, the real world falls within
    that range. This is why OpenAI's Rubik's Cube hand and similar systems trained purely in
    simulation and transferred to real hardware.

where $\Xi$ is a distribution over simulation parameters $\xi$ (mass, friction, actuator strength, sensor noise, etc.).

| Symbol | Meaning |
|---|---|
| $\xi$ | simulation parameters sampled from randomization distribution |
| $\Xi$ | randomization distribution over simulation parameters |
| $\mathcal{M}_{\text{sim}}(\xi)$ | simulator with parameters $\xi$ |
| $\pi^*$ | policy robust to the randomization distribution |

Common randomized parameters in robotics:

- **Dynamics**: mass, friction, joint damping, torque limits, center of mass
- **Observations**: sensor noise, latency, dropout, observation delay
- **Appearance**: textures, lighting, camera position (for vision-based policies)
- **Initial conditions**: joint positions, object poses

**Mini-example:** A robot arm trained to push a block. Simulator parameters: friction $\in [0.2, 0.8]$, mass $\in [0.1, 0.5]$ kg, actuator noise $\in [0.0, 0.05]$. Train across 1000 random combinations. In the real world, friction is 0.55 — within the training range, so the policy handles it. Without randomization, the policy trained at friction 0.5 might fail at 0.55 if the dynamics are sensitive.

???+ eli5 "🧸 Explain Like I'm 5"
    Domain randomization is like practicing piano on different pianos — some have heavy keys, some have light keys, some are out of tune. If you only practice on one piano, playing a different one feels weird and you make mistakes. But if you practice on many different pianos, you learn to adapt the pressure you use. By the time you play a concert, no piano surprises you. The randomization is the set of "different pianos" you train on.

### System Identification

System identification (SysID) complements DR by making the simulator match the real world as closely as possible. This is typically done by running calibration trajectories on the real robot and optimizing simulation parameters to match observed behavior:

$$\xi^* = \arg\min_\xi \sum_{t} \| \text{state}_{\text{real}}(t) - \text{state}_{\text{sim}(\xi)}(t) \|^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    System identification asks: what simulation settings make the sim match the real robot?
    The robot executes a known movement (like a standard joint excitation sequence), and you
    record how the real robot moved at each timestep. Then you tune the simulation parameters
    ξ (mass, friction, spring stiffness) until the simulated robot follows the same trajectory.
    The squared error sums up mismatches at every timestep — minimize it and your sim is
    calibrated to reality. This is the foundation of "digital twins": a sim tuned to match
    a specific physical robot, allowing you to test control policies in sim before running
    them on the real machine.

where the robot executes a predefined trajectory (e.g., joint excitation) and the simulation parameters are adjusted to minimize the tracking error.

**Online SysID** goes further by estimating parameters during deployment:

$$\xi_t = \arg\min_\xi \| \text{obs}_t - \text{pred}_{\text{sim}(\xi)}(\text{obs}_{t-1}, a_{t-1}) \|$$

???+ eli5 "🧸 Explain Like I'm 5"
    Online system identification updates the simulation parameters in real time during
    deployment. At each timestep t, the robot took action a_{t-1} from state obs_{t-1}.
    What state did the sim predict? What state did the real robot end up in? The gap between
    them tells you which sim parameters need adjusting. Minimize that gap and you have the
    best current guess for ξ_t (the robot's current physics). If the battery is draining
    (weakening motors), the estimated ξ_t changes to reflect that, and the policy can adapt
    to the degraded actuators in real time rather than failing because reality drifted from
    the original calibration.

This enables the policy to adapt to changing dynamics (e.g., battery drain reducing motor torque).

| Approach | Calibration effort | Robustness | Best for |
|----------|-------------------|------------|----------|
| Domain randomization | Low (set ranges) | High (robust to variation) | Unknown or varying dynamics |
| System identification | High (real trajectories) | Lower (brittle to mismatch) | Known, fixed dynamics |
| Online SysID | Medium (runs online) | Medium | Changing dynamics (battery, wear) |
| Mixed (DR + SysID) | Medium | Highest | Production robotics |

### Domain Randomization Strategies

**Uniform randomization** samples each parameter independently from a uniform range:

$$\xi_i \sim U[a_i, b_i]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The simplest domain randomization strategy draws each physics parameter uniformly from a
    range [a_i, b_i]. For gravity, maybe a_i = 8.5 and b_i = 10.5 m/s² (real gravity is 9.8).
    For friction, maybe [0.3, 0.9]. Each training episode samples a fresh random combination.
    The robot never sees the same sim twice, so it can't memorize the exact physics — it must
    learn robust strategies. The wider the ranges, the more robust the final policy, but also
    the harder the training problem. Too-wide ranges can make learning impossible if the
    policy needs to be very precise under specific physics.

**Randomization schedule**: start with narrow ranges and expand as training progresses. This avoids overwhelming the policy early while building robustness later.

**Automatic domain randomization (ADR)** adapts the randomization ranges dynamically. If the policy performs well at the current extreme, the range expands. If performance drops, the range contracts:

```text
For each parameter ξ_i:
    If policy success rate > threshold at boundary:
        Expand boundary (make randomization harder)
    If policy success rate < threshold at boundary:
        Contract boundary (make randomization easier)
```

ADR was used to train the OpenAI Dactyl hand to solve a Rubik's cube — the randomization ranges automatically grew to cover the real-world variation.

### Domain Adaptation

Domain adaptation aligns the feature representations between simulation and reality. **Pixel-level adaptation** transforms simulated images to look realistic (GAN-based). **Feature-level adaptation** aligns latent representations of simulated and real observations.

### Randomize, Then Optimize

A practical workflow for sim-to-real transfer:

```text
1. System identification: Tune simulator to match real robot dynamics
2. Domain randomization: Add noise and variation to all parameters
3. Train policy in randomized simulation (PPO/SAC)
4. Evaluate on real robot
5. If transfer fails:
   a. Add more randomization to parameters that cause failure
   b. Improve system identification for sensitive dynamics
   c. Add observation noise matching real sensor characteristics
6. Iterate until successful zero-shot deployment
```

## Code Implementation

### Domain Randomized Training in PyBullet

```python
import pybullet as p
import pybullet_data
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DomainRandomizedEnv:
    """PyBullet environment with domain randomization for sim-to-real."""
    def __init__(self, robot_urdf, randomize=True):
        self.robot_urdf = robot_urdf
        self.randomize = randomize

        # Default physics parameters
        self.gravity = -9.81
        self.friction = 0.5
        self.mass_scale = 1.0
        self.motor_noise = 0.0
        self.observation_noise = 0.0
        self.latency_steps = 0

    def randomize_physics(self):
        """Sample randomized physics parameters."""
        if not self.randomize:
            return

        self.gravity = np.random.uniform(-11.0, -8.5)
        self.friction = np.random.uniform(0.2, 1.0)
        self.mass_scale = 10 ** np.random.uniform(-0.2, 0.2)
        self.motor_noise = np.random.uniform(0.0, 0.05)
        self.observation_noise = np.random.uniform(0.0, 0.02)
        self.latency_steps = np.random.randint(0, 3)

    def reset(self):
        """Reset environment with randomization."""
        p.resetSimulation()
        p.setGravity(0, 0, self.gravity)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Load robot
        self.robot = p.loadURDF(
            self.robot_urdf, basePosition=[0, 0, 0.1],
            useFixedBase=False,
            flags=p.URDF_USE_SELF_COLLISION,
        )

        # Randomize link masses
        for j in range(p.getNumJoints(self.robot)):
            link_info = p.getDynamicsInfo(self.robot, j)
            new_mass = link_info[0] * self.mass_scale
            p.changeDynamics(self.robot, j, mass=new_mass)

        # Randomize friction
        for j in range(p.getNumJoints(self.robot)):
            p.changeDynamics(
                self.robot, j,
                lateralFriction=self.friction,
                spinningFriction=self.friction * 0.3,
            )

        # Randomize ground plane friction
        p.loadURDF("plane.urdf")
        p.changeDynamics(
            self.robot, -1,
            lateralFriction=np.random.uniform(0.2, 1.5),
        )

        return self._get_obs()

    def _get_obs(self):
        """Get observation with optional noise."""
        joint_states = p.getJointStates(self.robot, range(p.getNumJoints(self.robot)))
        obs = np.array([js[0] for js in joint_states] + [js[1] for js in joint_states])

        if self.randomize:
            obs += np.random.randn(*obs.shape) * self.observation_noise

        return obs

    def step(self, action):
        """Apply action with motor noise."""
        # Apply motor noise
        if self.randomize:
            action = action + np.random.randn(*action.shape) * self.motor_noise

        # Apply action
        p.setJointMotorControlArray(
            self.robot,
            range(p.getNumJoints(self.robot)),
            p.POSITION_CONTROL,
            targetPositions=action,
        )

        # Simulate latency by stepping multiple times
        for _ in range(self.latency_steps + 1):
            p.stepSimulation()

        obs = self._get_obs()
        reward = self._compute_reward()
        done = self._check_done()
        return obs, reward, done

    def _compute_reward(self):
        """Height-based reward for walking task."""
        pos, _ = p.getBasePositionAndOrientation(self.robot)
        return pos[2]  # Reward for staying upright

    def _check_done(self):
        pos, _ = p.getBasePositionAndOrientation(self.robot)
        return pos[2] < 0.3  # Fallen over


def train_with_domain_randomization(total_steps=100000):
    """Train a policy with domain randomization on a PyBullet robot."""
    env = DomainRandomizedEnv("quadruped/quadruped.urdf", randomize=True)

    # Policy and value networks (simplified)
    obs_dim = 24  # Depends on robot
    action_dim = 8

    policy = nn.Sequential(
        nn.Linear(obs_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, action_dim),
        nn.Tanh(),
    )
    optimizer = optim.Adam(policy.parameters(), lr=3e-4)

    step = 0
    episode_reward = 0

    while step < total_steps:
        # Randomize at episode start
        if step == 0 or done:
            obs = env.reset()
            env.randomize_physics()

        action = policy(torch.FloatTensor(obs)).detach().numpy()
        obs, reward, done = env.step(action)
        episode_reward += reward
        step += 1

        # Training update (simplified — real training uses PPO/SAC)
        # ...

        if step % 1000 == 0:
            print(f"Step {step}, Episode Reward: {episode_reward:.2f}")
            episode_reward = 0

    return policy
```

### Domain Randomization Distribution Wrapper

```python
class RandomizedEnvWrapper:
    """Generic wrapper that randomizes environment parameters on reset."""
    def __init__(self, env, randomization_config):
        self.env = env
        self.config = randomization_config

    def reset(self):
        for param_name, param_range in self.config.items():
            value = np.random.uniform(*param_range)
            self._set_param(param_name, value)
        return self.env.reset()

    def _set_param(self, name, value):
        """Set a specific simulation parameter."""
        if name == 'friction':
            for body in self.env.bodies:
                for link in range(-1, self.env.model.ngeom):
                    self.env.model.geom_friction[link] = value
        elif name == 'mass':
            for body in range(self.env.model.nbody):
                self.env.model.body_mass[body] = value
        elif name == 'gravity':
            self.env.model.opt.gravity[2] = -value
        elif name == 'joint_damping':
            for joint in range(self.env.model.njnt):
                self.env.model.dof_damping[joint] = value
        elif name == 'torso_length':
            self.env.model.body_pos[...]  # body-specific randomization
        # ... additional parameters

    def __getattr__(self, name):
        return getattr(self.env, name)


# Example config
config = {
    'friction': (0.3, 1.2),
    'mass': (0.5, 1.5),
    'gravity': (8.0, 12.0),
    'joint_damping': (0.5, 2.0),
    'motor_strength': (0.8, 1.2),
}

# Wrap existing environment
# wrapped_env = RandomizedEnvWrapper(base_env, config)
```

### Zero-Shot Transfer Test

```python
def test_real_robot(policy, real_env, n_episodes=10):
    """Test a simulation-trained policy on a real robot without fine-tuning."""
    successes = 0

    for ep in range(n_episodes):
        obs = real_env.reset()
        done = False
        episode_reward = 0

        while not done:
            with torch.no_grad():
                obs_t = torch.FloatTensor(obs).unsqueeze(0)
                action = policy(obs_t).squeeze(0).numpy()

            # Safety clip
            action = np.clip(action, -1.0, 1.0)

            obs, reward, done, info = real_env.step(action)
            episode_reward += reward

            if done:
                if info.get('success', False):
                    successes += 1
                print(f"Episode {ep}: Reward={episode_reward:.1f}, "
                      f"Success={info.get('success', False)}")

    print(f"Zero-shot success rate: {successes}/{n_episodes} ({100*successes/n_episodes:.0f}%)")
```

## Interview Angle

1. "What is the reality gap and why does it matter for sim-to-real transfer?" — The reality gap is the discrepancy between simulation and real-world dynamics. Simulations inevitably simplify physics (rigid bodies, perfect actuators, zero latency) that real systems don't satisfy. A policy trained in a perfect simulation exploits simulation-specific quirks and fails in reality. The gap matters because it's the core challenge: you need policies that transfer despite imperfect simulators.

2. "Explain domain randomization and why it's effective for bridging the reality gap." — Domain randomization trains a policy across a distribution of simulation parameters (friction, mass, sensor noise, etc.). The policy learns to perform well across all variations in the training distribution. If the randomization range covers the real-world parameter values, the policy will handle real-world dynamics without adaptation. It works because robust policies generalize: a policy that can walk with friction 0.2–1.0 in simulation will handle friction 0.55 in reality.

3. "Compare domain randomization with system identification for sim-to-real transfer." — SysID makes the simulation match reality as closely as possible (calibrating parameters from real data) — the policy then transfers because the simulator is accurate. DR makes the policy robust to variation — it doesn't need the simulator to be accurate, just for reality to fall within the training distribution. SysID is brittle to unmodeled effects; DR is robust but requires broader training. The best approach combines both: SysID for first-order calibration, DR for robustness to residual error.

4. "How does automatic domain randomization (ADR) work? Give an example from OpenAI's Dactyl." — ADR dynamically adjusts randomization ranges during training. If the policy succeeds near the current boundary of a randomized parameter, the boundary expands. If the policy fails near the boundary, it contracts. For the Dactyl Rubik's cube hand, ADR automatically grew randomization ranges until they covered the observed real-world variation in friction, mass, and object pose. This produced a policy that transferred zero-shot to a physical robot hand.

5. "What are the challenges of deploying RL policies on real robots compared to simulation?" — Safety (exploration can damage hardware), sample efficiency (real-world data is expensive — one hour of robot time costs orders of magnitude more than simulation), latency (inference must be real-time), wear and tear (robot dynamics change as parts wear), and resetting (episodes require manual reset in the real world). Sim-to-real addresses these by training the bulk of the policy in simulation and only deploying the final policy on real hardware.

6. "How would you design a sim-to-real pipeline for a robotic manipulation task?" — (1) Build a high-fidelity simulator (MuJoCo/Bullet) with the robot URDF and task objects. (2) System identification: calibrate mass, friction, damping from real-robot data collection (exciting trajectories). (3) Domain randomization: add distributions around every parameter. (4) Train in simulation with PPO/SAC. (5) Zero-shot test on real robot. (6) If transfer fails, analyze failure modes and add targeted randomization. (7) Optionally, fine-tune on real data with conservative algorithms (avoiding catastrophic forgetting).

7. "What is the sim-to-real gap for vision-based policies? How do you address it?" — The visual appearance gap: simulation renders look artificial (perfect lighting, flat textures, no shadows). This causes vision-based policies to fail on real camera inputs. Solutions: domain randomization on textures and lighting (train with procedurally generated textures), pixel-level domain adaptation (CyCADA, sim-to-real GANs), or feature-level alignment (perceptual losses that match feature distributions between simulated and real images).

8. "Can you fine-tune a simulation-trained policy on a real robot? What are the risks?" — Yes, this is called "real-world fine-tuning." The risk is catastrophic forgetting: if the real-world interaction changes the policy weights too much, it may lose the robust behaviors learned in simulation. Solutions: use conservative algorithms with KL penalties against the frozen simulated policy, freeze early layers and only fine-tune later layers, or use off-policy methods with heavy regularization.

## Common Mistakes & Misconceptions

- **Using unrealistic randomization ranges**: Randomizing from 0 to 100 for friction includes physically impossible values and distracts the policy. Ranges should be grounded in physical measurements of the real system. Too-wide ranges make learning harder; too-narrow ranges don't bridge the gap. Measure real parameters first, then set ranges that encompass those measurements with margin.

- **Randomizing everything independently**: Physical parameters are correlated (e.g., heavier objects usually have higher friction). Independent uniform sampling creates unrealistic combinations. Consider sampling from correlated distributions or using a physics-based parameterization.

- **Forgetting to randomize observation noise and latency**: Many sim-to-real failures come from sensor mismatch, not dynamics mismatch. Real sensors have noise, delays, and occasional dropouts. Include these in the randomization distribution with realistic magnitudes measured from the real sensors.

- **Assuming zero-shot transfer is always possible**: Some tasks require adaptation. If the real dynamics differ along dimensions not covered by randomization (e.g., actuator temperature effects), zero-shot transfer fails. In these cases, online adaptation (SysID during deployment) or real-world fine-tuning is necessary.

- **Testing in simulation after training**: Test-time evaluation in simulation gives an overoptimistic estimate of real-world performance. The simulation is the training distribution — the policy will exploit simulation quirks. Always validate on the real system or on a held-out realistic simulator with different randomization seeds.

- **Not including safety constraints during sim-to-real deployment**: A policy trained in simulation may produce actions that are safe in simulation but cause real damage (e.g., joint limits, torque limits). Always add safety layers (position/velocity clipping, emergency stops) between the policy output and the real robot.

## Connections

- **[PPO](ppo.md)** — PPO is the most common RL algorithm for sim-to-real due to its stability. The clipped objective prevents the policy from changing too much during training, which helps maintain robustness across different randomization seeds.
- **[Actor-Critic Methods](actor-critic-methods.md)** — Most sim-to-real deployments use actor-critic architectures (PPO, SAC). The actor is the policy deployed on real hardware; the critic is discarded after training.
- **[RL Fundamentals](rl-fundamentals.md)** — The MDP framework applies to both simulation and reality. The reality gap means an MDP mismatch between $\mathcal{M}_{\text{sim}}$ and $\mathcal{M}_{\text{real}}$.
- **[Multi-Agent RL](multi-agent-rl.md)** — Multi-agent sim-to-real (e.g., robot swarms, autonomous vehicle fleets) amplifies the reality gap because each agent experiences different dynamics and the interaction between real agents adds complexity.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the \"reality gap\" in sim-to-real transfer?", "options": ["The difference in computation speed between simulation and real robots", "The set of discrepancies between simulation physics and real-world physics that causes simulation-trained policies to fail on real systems", "The gap between training time and deployment time", "The resolution difference between rendered and real camera images"], "correct": 1, "explanation": "The reality gap encompasses all ways that simulation differs from reality: simplified physics (friction, contact, deformation), perfect actuators vs real motor dynamics, noiseless sensors vs real sensors, deterministic timing vs variable computation time. A policy that overfits to simulation-specific dynamics will exploit these differences and fail in reality."}, {"question": "How does domain randomization bridge the reality gap?", "options": ["By making the simulator perfectly match reality through calibration", "By training the policy across a wide distribution of simulation parameters so it learns robust behaviors that work across many dynamics including the real world", "By using a GAN to generate realistic simulated images", "By running the policy many times on the real robot"], "correct": 1, "explanation": "Domain randomization exposes the policy to a wide range of dynamics (varying friction, mass, noise, latency, etc.) during training. The policy learns to perform well across all variations. If the randomization distribution covers the real-world parameter values, the policy transfers without needing the simulator to be perfectly accurate. The policy is robust because it has seen many different dynamics during training."}, {"question": "What is the main advantage of system identification over domain randomization?", "options": ["It requires less computation during training", "It makes the simulator match reality closely, so the policy can be trained in a narrower, more realistic distribution", "It eliminates the need for a simulation", "It works without any real-world data"], "correct": 1, "explanation": "System identification calibrates simulation parameters (mass, friction, damping) using real-world trajectory data, making the simulator more accurate. This allows training in a narrower parameter distribution (less randomization needed) because the simulation better represents reality. The trade-off is that SysID requires real-robot data collection and is brittle to unmodeled effects, while domain randomization is more robust but needs wider training."}, {"question": "What is automatic domain randomization (ADR) and when would you use it?", "options": ["ADR uses a neural network to choose randomization parameters", "ADR dynamically adjusts randomization ranges based on policy performance — expanding ranges when the policy succeeds at boundaries and contracting when it fails", "ADR randomizes the training algorithm itself", "ADR removes randomization as training progresses"], "correct": 1, "explanation": "ADR starts with narrow randomization ranges and automatically expands them when the policy successfully handles the current extremes. This avoids manually tuning randomization ranges — the process self-adjusts to match real-world variation. It was famously used for the Dactyl Rubik&#39;s cube hand where ADR expanded ranges until they covered real-world physics variation, enabling zero-shot transfer."}, {"question": "Why is it risky to fine-tune a simulation-trained policy on a real robot?", "options": ["Real robots are too slow for fine-tuning", "Fine-tuning risks catastrophic forgetting where the policy loses the robust behaviors learned in simulation and overfits to the limited real-world data", "Fine-tuning requires more simulation compute", "Real robots cannot execute neural network policies"], "correct": 1, "explanation": "Real-world data is expensive and limited. If you fine-tune a simulation-trained policy on a small amount of real-world data, the policy may overfit to the specific conditions of that data and forget the broad robustness learned in simulation. This catastrophic forgetting can make the policy worse than the original zero-shot policy. Mitigations include freezing early layers, using KL penalties against the original policy, or using Bayesian updates."}]'></div>

