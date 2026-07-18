---
title: "MCTS & Search"
tags:
  - deep-learning
  - reinforcement-learning
  - mcts
  - search
  - alphago
  - alphazero
  - planning
  - test-time-compute
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# MCTS & Search

## TL;DR

**Monte Carlo Tree Search (MCTS)** is a planning algorithm that figures out the best move by simulating many possible futures. You can't check every possible sequence of moves in a game like Go — there are too many. Instead, MCTS builds a decision tree step by step: it repeatedly picks a promising branch, simulates the game from there, and uses the outcome to update its confidence in that branch. It balances two competing priorities: exploring branches it hasn't tried yet (maybe a move that looks mediocre has a great payoff) vs. focusing on branches that have already looked good. **AlphaGo / AlphaZero** famously used MCTS guided by a neural network to beat human world champions at Go — the neural network provides intuition about which branches are likely good, while MCTS provides systematic lookahead. In 2026, the same idea is used in reasoning models that explore multiple reasoning paths before committing to an answer.

## Intuition

You're playing chess against a friend who thinks 10 moves ahead. You can't do that — but you can simulate. Imagine having a chess board and a clone of your friend at home. You try a move, walk to your friend's house, ask what they'd do, walk back, update the board, and repeat. Do this for every possible move you could make, and you'll find the best one.

MCTS is a smarter version of this. Instead of walking to your friend's house for every possible move, you prioritize the moves that look most promising (exploitation) while occasionally checking moves you haven't explored yet (exploration). You build a search tree one node at a time, focusing compute where it matters most.

!!! tip "Key Insight"
    MCTS separates *planning* from *learning*. The search tree is built at test time (planning), while the policy and value networks are learned from experience. This is why AlphaZero can improve from self-play alone — the MCTS planner provides the training signal, not human data.

## How It Works

### MCTS at Interview Depth

MCTS repeats four phases in a loop until compute runs out:

```mermaid
graph TD
    subgraph MCTSLoop["MCTS Loop"]
        A["1. Selection<br/>Navigate to most promising leaf"] --> B["2. Expansion<br/>Add child node(s)"]
        B --> C["3. Simulation<br/>Roll out to terminal state"]
        C --> D["4. Backup<br/>Update statistics up the tree"]
        D --> A
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

#### Phase 1: Selection

Starting from the root, recursively pick the child with the highest **Upper Confidence Bound for Trees (UCT)**:

$$\text{UCT}(s, a) = Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s, a)}$$


Where:

| Symbol | Meaning |
|--------|---------|
| $Q(s, a)$ | Average reward for taking action $a$ from state $s$ |
| $P(s, a)$ | Prior probability of action $a$ (from policy network) |
| $N(s)$ | Total visits to state $s$ |
| $N(s, a)$ | Times action $a$ was tried from $s$ |
| $c_{\text{puct}}$ | Exploration constant (typically 1.0-5.0) |

$$a^* = \arg\max_a \text{UCT}(s, a)$$


**UCT in plain terms**: Pick the child with the best combination of (a) how good it's been so far, (b) how likely the policy thinks it is, and (c) how rarely you've tried it. The exploration term shrinks as you visit a node more often, so the algorithm initially explores broadly, then converges on the best path.

???+ eli5 "🧸 Explain Like I'm 5"
    You're in a candy store with 10 jars, each holding a different candy you've never tasted. You have time to try only 5 samples. The UCT rule tells you: start with one sample from each jar (exploration). If Jar A's candy was delicious, go back to Jar A a few more times (exploitation). but every 3rd sample, try a jar you haven't visited recently (more exploration). By your 5th sample, you've mostly narrowed down to the 2-3 best jars, but you're still occasionally checking if one of the ignored jars has a hidden gem. This is MCTS — taste broadly, double down on winners, always leave room for surprises.

#### Phase 2: Expansion

When selection reaches a leaf node that isn't terminal, add one or more child nodes representing available actions.

#### Phase 3: Simulation

From the new leaf, play random or policy-guided moves until the game ends. This is the "Monte Carlo" part — a stochastic rollout that estimates the value of the leaf state.

In modern systems (AlphaZero), the simulation phase is replaced by a **value network** that directly outputs the expected outcome without random rollouts. This is much more efficient.

#### Phase 4: Backup

Propagate the simulation result back up the tree, updating visit counts and average rewards for every node on the path:

$$N(s, a) \leftarrow N(s, a) + 1$$

$$Q(s, a) \leftarrow \frac{Q(s, a) \cdot (N(s, a) - 1) + \text{result}}{N(s, a)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    After each simulation, walk back up every node on the path you took and update their
    statistics. First, increment the visit count N(s,a) — this node was tried one more time.
    Then update the running average Q(s,a): take the old average times (N-1) to get the old
    total, add the new result (win=1, lose=0, draw=0.5), divide by the new count N. This is
    just the formula for updating a running average. Over thousands of simulations, Q(s,a)
    converges to the true expected outcome of taking action a from state s.

### Worked Mini-Example: UCT in Action

Suppose we've run 3 simulations from the root state $s_0$ with two possible actions:

| Action | Visits $N(s_0, a)$ | Wins | Avg $Q(s_0, a)$ | Prior $P(s_0, a)$ |
|--------|-------|------|------|--------|
| A | 3 | 2 | 0.67 | 0.5 |
| B | 1 | 1 | 1.0 | 0.5 |

$c_{\text{puct}} = 1.0$, $\sqrt{N(s_0)} = \sqrt{4} = 2.0$.

**UCT for action A**: $0.67 + 1.0 \cdot 0.5 \cdot \frac{2.0}{1 + 3} = 0.67 + 0.25 = 0.92$

**UCT for action B**: $1.0 + 1.0 \cdot 0.5 \cdot \frac{2.0}{1 + 1} = 1.0 + 0.5 = 1.50$

Action B is selected despite having only 1 visit — the exploration bonus is larger. After selecting and simulating B, suppose it loses (result = 0). The updated table:

| Action | Visits | Wins | Avg $Q(s_0, a)$ |
|--------|-------|------|------|
| A | 3 | 2 | 0.67 |
| B | 2 | 1 | 0.50 |

Now **UCT for action A**: $0.67 + 0.25 = 0.92$

**UCT for action B**: $0.50 + 1.0 \cdot 0.5 \cdot \frac{2.0}{1 + 2} = 0.50 + 0.33 = 0.83$

Action A is now preferred — after enough exploration, the higher average Q wins.

### From Leaf to Action

After running $N$ MCTS iterations (typically 800-1600 for AlphaGo, fewer for smaller games), pick the action with the most visits, not the highest Q:

$$\pi_{\text{MCTS}}(s_0) = \arg\max_a N(s_0, a)$$

???+ eli5 "🧸 Explain Like I'm 5"
    After running hundreds of simulations, you don't just pick the action with the highest
    average score — you pick the one you visited most. Why? Because the UCT formula already
    directed more visits toward better actions. The most-visited action is the one the search
    kept returning to, which is a more stable signal than average reward (which can be noisy
    with few visits). Visit counts are the MCTS "vote" — more visits = more confidence.

Visits are a more robust signal than average reward because the UCT exploration penalty naturally reduces visits for poor actions. The visit distribution also serves as the improved policy target for learning.

## Three Generations: AlphaGo → AlphaZero → MuZero

### AlphaGo (2016)

AlphaGo combined three components: a **policy network** (suggest promising moves), a **value network** (evaluate board positions without simulation), and **MCTS** (the planner that combined both). The policy network was trained on human expert games via supervised learning, then refined via RL self-play.

The breakthrough: MCTS with learned policy and value networks was dramatically more efficient than MCTS with random rollouts. AlphaGo's MCTS used the policy network to focus search on promising moves and the value network to evaluate leaf nodes — replacing the entire simulation phase.

**Key limitation**: AlphaGo required human expert data for initial training. It learned Go from human games before improving via self-play.

### AlphaZero (2017)

AlphaZero removed the human dependency entirely. A single neural network outputs both policy (move probabilities) and value (position evaluation) from raw board state. Training is pure self-play: play games against itself using MCTS for move selection, then train the network to predict the MCTS visit distribution (policy target) and the game outcome (value target).

$$\mathcal{L} = (z - v)^2 - \pi^{\text{MCTS}} \cdot \log p + c \cdot \|\theta\|^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    AlphaZero's network has two heads: policy (which move?) and value (who's winning?). The
    loss trains both simultaneously. Term 1: (z−v)² makes the value head predict the actual
    game outcome z — like predicting "did we win?" Term 2: −π^MCTS · log p makes the policy
    head match the MCTS visit distribution — the search figured out a smarter move distribution
    than the network alone could, so we teach the network to imitate the search. Over time the
    network becomes so good that its policy suggestions make MCTS even sharper, which makes the
    target even better, in a self-improving loop. Term 3: L2 weight decay prevents overfitting.

Where $z$ is the game outcome, $v$ is the predicted value, $\pi^{\text{MCTS}}$ is the search policy (visit proportions), and $p$ is the network's policy prediction. The policy loss drives the network to match MCTS — the student learns from the search.

AlphaZero achieved superhuman performance in Go, chess, and shogi — three games with different rules, board sizes, and branching factors — from a single algorithm. No human data, no game-specific heuristics, just self-play + MCTS.

### MuZero (2019)

MuZero removed the final human-coded component: the **rules of the game**. AlphaZero needed to know legal moves and transition dynamics (board state after a move). MuZero learns a **learned dynamics model** from experience: given a state and action, it predicts the next state, the reward, and whether the episode has terminated.

$$h_t = f_\theta(h_{t-1}, a_t)$$

???+ eli5 "🧸 Explain Like I'm 5"
    AlphaZero still needed to know the game rules — which moves are legal, what happens after
    each move. MuZero learns this from experience: a learned function f_θ takes the current
    hidden state h_{t-1} and an action a_t, and predicts the next hidden state h_t, the
    immediate reward, and whether the game is over. This happens entirely in an internal latent
    space — not real game states, but whatever abstract representation helps predict outcomes.
    MuZero then runs MCTS in this imaginary space, planning with its learned world model
    instead of the real simulator. No rules required — just observations and actions.

The dynamics function $f_\theta$ operates in a latent representation space, not the raw observation space. MuZero plans in this latent space using MCTS, without ever seeing the true environment dynamics.

This is significant because it opens planning to domains where the rules aren't fully known — robotics, strategy games with hidden information, and (in 2026) LLM reasoning where the "dynamics" are the model's own generation process.

## 2026 Relevance: MCTS Over Thoughts

The hottest application of MCTS in 2026 isn't games — it's **verifier-guided tree search over LLM reasoning**. The idea: treat each reasoning step as an action, the partial reasoning chain as a state, and a process reward model (PRM) as the value function.

```mermaid
graph TD
    subgraph MCTS_over_Thoughts["MCTS Over Thoughts"]
        ROOT["Problem statement"] --> S1A["Step: compute x<br/>PRM score: 0.6"]
        ROOT --> S1B["Step: compute y<br/>PRM score: 0.4"]
        S1A --> S2A["Step: substitute x<br/>PRM score: 0.8"]
        S1A --> S2B["Step: factor x<br/>PRM score: 0.3"]
        S2A --> S3A["Step: solve for z<br/>PRM score: 0.9 ✓"]
        S1B --> S2C["Step: rearrange y<br/>PRM score: 0.5"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

The mapping is exact:

| MCTS Concept | LLM Reasoning Equivalent |
|-------------|-------------------------|
| State | Partial reasoning chain (prefix of tokens) |
| Action | Next reasoning step (a sentence or equation) |
| Policy | LLM proposing the next step |
| Value / Simulation | PRM scoring the partial chain |
| Terminal | Final answer + verifier check |

This application combines everything in one diagram: test-time compute scaling (search over reasoning paths), process reward models (the value function), and MCTS (the search algorithm). It's the dominant 2026 interview question combining RL, search, and LLMs.

The practical benefit: MCTS over thoughts explores multiple reasoning paths, backtracks from dead ends, and focuses compute on the most promising chains — exactly what AlphaZero did for chess, now applied to math problems and code generation.

## Code Implementation

### MCTS on Tic-Tac-Toe

```python
import math
from collections import defaultdict

import numpy as np


class TicTacToe:
    """Simple tic-tac-toe with numpy. No dependencies."""

    def __init__(self):
        self.board = np.zeros((3, 3), dtype=int)
        self.current_player = 1  # 1 = X, -1 = O

    def get_legal_moves(self):
        return [(r, c) for r in range(3) for c in range(3)
                if self.board[r, c] == 0]

    def apply_move(self, move):
        r, c = move
        self.board[r, c] = self.current_player
        self.current_player = -self.current_player

    def undo_move(self, move):
        r, c = move
        self.board[r, c] = 0
        self.current_player = -self.current_player

    def check_winner(self):
        for p in [1, -1]:
            for i in range(3):
                if all(self.board[i, :] == p) or all(self.board[:, i] == p):
                    return p
            if all(self.board.diagonal() == p) or \
               all(np.fliplr(self.board).diagonal() == p):
                return p
        if len(self.get_legal_moves()) == 0:
            return 0  # draw
        return None  # game ongoing

    def clone(self):
        new = TicTacToe()
        new.board = self.board.copy()
        new.current_player = self.current_player
        return new


class MCTSNode:
    """Node in the MCTS tree."""

    def __init__(self, state: TicTacToe, parent=None, action=None, prior=1.0):
        self.state = state
        self.parent = parent
        self.action = action
        self.prior = prior
        self.visits = 0
        self.total_value = 0.0
        self.children = {}

    @property
    def value(self):
        return self.total_value / self.visits if self.visits > 0 else 0.0

    def is_fully_expanded(self):
        return len(self.children) == len(self.state.get_legal_moves())

    def best_child(self, c_puct: float = 1.4):
        log_parent_visits = math.log(self.visits + 1)

        def uct(child):
            explore = c_puct * child.prior * math.sqrt(
                log_parent_visits / (1 + child.visits)
            )
            return child.value + explore

        return max(self.children.values(), key=uct)


def mcts_search(
    root_state: TicTacToe,
    num_simulations: int = 1000,
    c_puct: float = 1.4,
) -> tuple:
    """Run MCTS and return the best action from the root.

    Uses uniform priors (no policy network) and random rollouts
    (no value network) to keep the implementation self-contained.
    A production system replaces both with learned networks.
    """
    root = MCTSNode(root_state)

    for _ in range(num_simulations):
        node = root

        # Phase 1: Selection — traverse to a leaf
        while node.children and node.is_fully_expanded():
            node = node.best_child(c_puct)

        # Phase 2: Expansion — add unvisited child
        legal_moves = node.state.get_legal_moves()
        if not node.children:
            for move in legal_moves:
                prior = 1.0 / len(legal_moves)
                child_state = node.state.clone()
                child_state.apply_move(move)
                node.children[move] = MCTSNode(
                    child_state, parent=node, action=move, prior=prior
                )

        # Pick an unvisited child if any remain
        unvisited = [m for m in legal_moves if m not in node.children]
        if unvisited and node is not root:
            move = np.random.choice(len(unvisited))
            prior = 1.0 / len(legal_moves)
            child_state = node.state.clone()
            child_state.apply_move(unvisited[move])
            node = MCTSNode(
                child_state, parent=node, action=unvisited[move], prior=prior
            )
            node.parent.children[unvisited[move]] = node

        # Phase 3: Simulation — random rollout
        sim_state = node.state.clone()
        while sim_state.check_winner() is None:
            legal = sim_state.get_legal_moves()
            sim_state.apply_move(legal[np.random.randint(len(legal))])

        result = sim_state.check_winner()
        # Value from perspective of current player at root
        value = 0.0
        if result == root_state.current_player:
            value = 1.0
        elif result == -root_state.current_player:
            value = -1.0
        # Draw = 0.0

        # Phase 4: Backup — propagate up the tree
        while node is not None:
            node.visits += 1
            node.total_value += value
            value = -value  # flip perspective for opponent
            node = node.parent

    # Return the action with the most visits
    best_move = max(root.children.items(), key=lambda x: x[1].visits)
    return best_move[0]


def print_board(board):
    symbols = {0: ".", 1: "X", -1: "O"}
    for r in range(3):
        print(" ".join(symbols[board[r, c]] for c in range(3))


if __name__ == "__main__":
    game = TicTacToe()
    print("Initial board:")
    print_board(game.board)
    print()

    while True:
        winner = game.check_winner()
        if winner is not None:
            if winner == 1:
                print("X wins!")
            elif winner == -1:
                print("O wins!")
            else:
                print("Draw!")
            break

        if game.current_player == 1:
            # MCTS plays as X
            move = mcts_search(game, num_simulations=500)
            print(f"MCTS plays: {move}")
        else:
            # Random opponent plays as O
            legal = game.get_legal_moves()
            move = legal[np.random.randint(len(legal))]
            print(f"Random plays: {move}")

        game.apply_move(move)
        print_board(game.board)
        print()
```

The MCTS node holds visit counts and total value, updated during backup. The best UCT child is selected at each traversal step. After all simulations, the most-visited root action is returned.

This implementation uses uniform priors (no policy network) and random rollouts (no value network). A production system like AlphaZero replaces both with learned neural networks: the policy network provides informative priors $P(s, a)$, and the value network replaces the rollout with a direct evaluation. These changes dramatically reduce the number of simulations needed (800 for AlphaGo vs 1000+ for this toy).

## Interview Angle

- **"Explain UCT's explore-exploit term."** — UCT has two additive terms. The exploitation term is $Q(s, a)$ — the average reward observed so far for taking action $a$ from state $s$. The exploration term is $c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s, a)}$. This shrinks as $N(s, a)$ grows (the more you've tried an action, the less you need to explore it) and grows with the parent visit count $\sqrt{N(s)}$ (the more you've visited the parent, the more confident you should be about exploring its children). The prior $P(s, a)$ biases exploration toward actions the policy thinks are good.

- **"How does AlphaZero improve without human games?"** — AlphaZero starts from random play and generates all its training data through self-play. At each move, it runs MCTS to select the action, and the MCTS visit distribution becomes the policy training target. The game outcome becomes the value training target. The network learns to predict what MCTS would do — which means each iteration of self-play produces better training data for the next network, which in turn improves MCTS, which produces better training data. This positive feedback loop, combined with the regularizing effect of the neural network (it can't memorize every position, so it must generalize), drives improvement from zero human knowledge to superhuman performance.

- **"Map MCTS onto LLM reasoning search."** — State = partial reasoning chain (prefix of tokens). Action = next reasoning step. Policy = the LLM's next-token / next-step prediction. Value/Simulation = PRM scoring the partial chain or a verifier checking the eventual answer. Selection = UCT over partial reasoning chains, favoring those with high PRM scores and low visit counts. Expansion = generating a new reasoning step. Backup = propagating the verifier result back to earlier steps. The key insight: LLMs already do a greedy version of this (chain-of-thought selects one path). MCTS over thoughts does the principled multi-path version.

- **"What's the difference between AlphaGo, AlphaZero, and MuZero in one sentence each?"** — AlphaGo used supervised learning from human games + RL + MCTS with separate policy and value networks. AlphaZero removed human data by training from pure self-play with a single network outputting both policy and value. MuZero removed the game rules by learning a dynamics model that predicts future states in a latent space.

- **"When would you use MCTS vs beam search for LLM reasoning?"** — Beam search keeps the top-k candidates at each step, pruning aggressively. MCTS allocates compute adaptively — exploring promising branches more deeply and cutting unpromising ones early. Use beam search when the step-level quality signal is weak and you need breadth. Use MCTS when you have a strong PRM (step-level signal) and the search space is highly variable in difficulty (some paths need much deeper exploration than others).

- **"Why does MCTS work for planning but not supervised learning?"** — MCTS builds a search tree at test time, adapting to each specific state. Supervised learning averages across all states. When the optimal action depends on subtle state features (which it does in chess, Go, and multi-step reasoning), test-time search outperforms any fixed policy. The trade-off: MCTS is expensive (thousands of simulations per decision) but more accurate. The AlphaZero trick is to use MCTS to generate training data for a policy network that learns to approximate the search — getting the best of both.

- **"How does the exploration constant $c_{\text{puct}}$ affect MCTS behavior?"** — A high $c_{\text{puct}}$ (e.g., 5.0) forces exploration: the algorithm visits many branches shallowly before converging. A low $c_{\text{puct}}$ (e.g., 0.5) causes early convergence on the first promising path, potentially missing better moves. In practice, $c_{\text{puct}}$ is tuned on a validation set. For LLM reasoning, higher $c_{\text{puct}}$ is often better because the search space has many plausible-looking dead ends — you need enough exploration to avoid local optima.

- **"What makes MuZero's learned dynamics model a breakthrough?"** — MuZero learns to plan in domains where the rules aren't known or are too complex to code. The dynamics model operates in a latent representation — it predicts future hidden states, not raw observations. This means it works for robotics (physics is hard to model exactly), strategy games with hidden information, and any domain with stochastic transitions. For LLM reasoning, a MuZero-like approach would learn a model of "what happens if I add this reasoning step" without explicitly modeling token probabilities.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Confusing MCTS with pure Monte Carlo simulation. MCTS uses simulation as one phase but also maintains a directed search tree with visit counts and values. Random rollouts alone (no tree, no UCT) is just Monte Carlo estimation — much weaker.
    - **Mistake:** Using Q directly for action selection instead of visit counts. After running MCTS, the number of visits to each child is a more robust signal than the average value — visit counts integrate both exploration and exploitation through the UCT formula.
    - **Mistake:** Not tuning $c_{\text{puct}}$. The exploration constant is the single most impactful hyperparameter. Start with $c_{\text{puct}} = 1.0$ and validate on a small set — increase if search is too narrow, decrease if it's too shallow.
    - **Mistake:** Thinking MCTS replaces the policy/value network. MCTS amplifies them — a weak policy makes search expensive (more simulations needed), but no amount of search fixes a fundamentally wrong value function.
    - **Mistake:** Overlooking the backup phase. Propagating results back up the tree is what makes MCTS sample-efficient — each simulation updates every node on the path, not just the leaf. Without this, you'd need exponentially more simulations.
    - **Mistake:** Applying MCTS with a PRM as a hard filter instead of a soft value. A PRM scoring partial chains should guide exploration (via UCT), not cut branches deterministically. Hard pruning causes systematic bias toward the first good-looking path.

## Connections

- **→ [Policy Gradient Methods](policy-gradient-methods.md)**: MCTS provides an alternative to policy gradients for decision-making — test-time planning vs. training-time optimization.
- **→ [RL Fundamentals](rl-fundamentals.md)**: MCTS is a model-based RL method. Compare with model-free methods (Q-learning, policy gradients) — the trade-off is sample efficiency vs. asymptotic performance.
- **→ [Test-Time Compute Scaling](../../genai/reasoning/test-time-compute.md)**: MCTS over thoughts is the most compute-intensive form of test-time compute scaling. The hierarchy goes: CoT → self-consistency → best-of-N → beam search → MCTS.
- **→ [Process Reward Models](../../genai/reasoning/process-reward-models.md)**: PRMs are the value function for MCTS over reasoning — they provide the step-level scores that UCT needs for the $Q(s, a)$ term.
- **→ [Reasoning RL](../../genai/reasoning/reasoning-rl.md)**: RLVR trains the policy that proposes actions during MCTS expansion, and the PRM that scores them.
- **→ [Multi-Armed Bandits](multi-armed-bandits.md)**: UCT is a tree-structured extension of the UCB bandit algorithm. The exploration term in UCT derives directly from bandit theory.

## Knowledge Check

??? question "What are the four phases of the MCTS loop in order?"
    Selection (navigate to the most promising leaf), Expansion (add child nodes), Simulation (roll out to terminal state), Backup (propagate results up the tree). In modern AlphaZero-style MCTS, the Simulation phase is replaced by a value network evaluation.

??? question "How does UCT balance exploration and exploitation?"
    The UCT formula has two additive terms: $Q(s, a)$ (exploitation — how good has this action been) and $c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s, a)}$ (exploration — how rarely has this action been tried, weighted by policy prior). As $N(s, a)$ grows, the exploration term shrinks, shifting from exploration to exploitation.

??? question "What's the key difference between AlphaGo, AlphaZero, and MuZero?"
    AlphaGo required supervised learning from human data plus separate policy and value networks. AlphaZero removed human data — pure self-play with a single network. MuZero removed the game rules — learning a dynamics model that predicts future states in latent space, enabling planning without known transition dynamics.

??? question "Why does MCTS use visit counts rather than average Q for action selection?"
    Visit counts integrate both exploration and exploitation through the UCT selection process. A child with high average Q but few visits might be lucky (exploration penalty still active). Visit counts are a more robust indicator of true value after many simulations because the exploration bonus naturally reduces visits for overestimated actions.

??? question "How does MCTS over reasoning steps relate to chain-of-thought prompting?"
    Chain-of-thought is greedy MCTS with one simulation (no branching, no backtracking, no exploration). MCTS over thoughts does the principled search version: branching at each step, scoring branches with a PRM, backtracking from unpromising paths, and exploring multiple reasoning trajectories. The cost is 10-100× more compute per problem, but the accuracy gain grows with problem difficulty.

<div class="flashcard-deck" data-deck-id="mcts-and-search" data-cards='[
  {"front": "What are the four phases of the MCTS loop in order?", "back": "Selection (navigate to most promising leaf), Expansion (add child nodes), Simulation (roll out to terminal or use value network), Backup (propagate results up the tree)."},
  {"front": "How does UCT balance exploration and exploitation?", "back": "UCT has two additive terms: Q(s,a) for exploitation and c_puct times P(s,a) times sqrt(N(s))/(1+N(s,a)) for exploration, which shrinks as the action is visited more."},
  {"front": "What is the key difference between AlphaGo, AlphaZero, and MuZero?", "back": "AlphaGo used supervised learning from human games. AlphaZero removed human data with pure self-play. MuZero removed the game rules by learning a dynamics model in latent space."},
  {"front": "Why does MCTS use visit counts rather than average Q for action selection?", "back": "Visit counts integrate both exploration and exploitation through UCT. A high-Q child with few visits might be lucky, while visit counts are more robust after many simulations."},
  {"front": "How does MCTS over reasoning steps relate to chain-of-thought prompting?", "back": "Chain-of-thought is greedy MCTS with one simulation. MCTS over thoughts does principled multi-path search with branching, PRM scoring, and backtracking."},
  {"front": "What is the role of the exploration constant c_puct?", "back": "It controls the explore-exploit tradeoff. High values force broader exploration; low values cause early convergence on the first promising path."},
  {"front": "How does MuZero learned dynamics model enable planning without known rules?", "back": "MuZero learns a dynamics function in latent space that predicts future hidden states, rewards, and termination, enabling planning in domains where rules are unknown."}
]'></div>
