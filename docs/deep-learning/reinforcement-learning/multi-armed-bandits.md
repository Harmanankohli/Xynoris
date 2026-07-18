---
title: "Multi-Armed Bandits"
tags:
  - deep-learning
  - reinforcement-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Multi-Armed Bandits

## TL;DR

The **multi-armed bandit** is the simplest possible version of the RL explore-vs-exploit dilemma. Imagine a row of slot machines (bandits), each with a different unknown payout rate. You want to maximize your total winnings. You have two choices: keep pulling the machine that's worked best so far (**exploit**), or try other machines to find out if they're better (**explore**). Pull too often to exploit: you might be stuck with a mediocre machine. Explore too much: you waste pulls on bad machines. Bandit algorithms solve this systematically — they're used in ad selection, recommendation ranking, and A/B testing to find the best option while minimizing the cost of experimenting.

## Intuition

Imagine walking into a food court with 10 restaurants you've never tried. You could eat at the one with the longest line (exploitation), try a random one (exploration), or use a strategy that tries each restaurant enough times to estimate quality, then picks the best. The multi-armed bandit formalizes this problem.

The key tension: pure exploitation (always pick the current best) might miss a restaurant that's actually better but you haven't tried enough. Pure exploration (random picks) wastes meals on bad restaurants. Good strategies balance both.

## How It Works

### Problem Setup

- $K$ arms, each with unknown reward distribution $R_i$
- At each round $t$, you pull one arm $A_t$ and observe reward $R_t$
- Goal: minimize **cumulative regret** — the difference between always pulling the optimal arm and your actual choices

**Regret definition:**

$$\text{Regret}(T) = T \cdot \mu^* - \sum_{t=1}^{T} \mu_{A_t}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Regret measures how much reward you missed by not always pulling the best slot machine.
    T·μ* is what you'd earn after T pulls if you always played the best machine (knowing in
    advance which one it is — the oracle benchmark). The sum is what you actually earned across
    your T pulls with your strategy. The difference is your "regret": the opportunity cost of
    exploring bad machines or not knowing which is best yet. A good algorithm has sublinear
    regret — the average regret per round shrinks toward zero as T grows, meaning the algorithm
    learns fast enough to keep up with the oracle.

where $\mu^* = \max_i \mu_i$ is the optimal arm's mean reward and $\mu_{A_t}$ is the mean of the arm you pulled.

???+ eli5 "🧸 Explain Like I'm 5"
    Bandits are a guessing game with a scoreboard that counts your wasted coins. You have **K** slot machines, each paying at a hidden rate, and **T** coins to spend. **Regret(T)** measures the money you left on the table: the earnings from always pulling the best machine (**T · μ\***, where **μ\*** is the best arm's average payout) minus what you actually earned from the arms **μ_{Aₜ}** you pulled. A perfect player has zero regret. The catch is you can't know the best machine without trying, so even the smartest strategy must spend at least O(log T) regret — a small but unavoidable cost of learning.
Lower regret = better strategy. The theoretical lower bound (Lai-Robbins) is $O(\log T)$ regret for any consistent strategy.

```mermaid
graph TD
    A["Round t"] --> B["Choose arm A_t"]
    B --> C["Observe reward R_t"]
    C --> D["Update knowledge"]
    D --> E["Regret += μ* - μ_{A_t}"]
    E --> A

    F["Goal: minimize total regret over T rounds"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### $\epsilon$-Greedy

The simplest strategy: with probability $\epsilon$, pull a random arm; otherwise, pull the arm with the highest observed average reward.

**With fixed $\epsilon$**: Regret grows linearly because you keep exploring forever. Pulling a random arm $10\%$ of the time means $10\%$ of rounds are wasted on suboptimal arms.

**With decaying $\epsilon$**: Start with $\epsilon = 1$ (explore everything), decay over time. Converges to exploitation as estimates improve. Common schedule: $\epsilon_t = \min(1, \frac{cK}{d^2 t})$ where $c$ is a constant and $d$ is the minimum gap between arm means.

**Strengths**: Simple, no distributional assumptions, easy to implement.
**Weaknesses**: Doesn't distinguish between "never tried" and "tried many times, mediocre."

### Upper Confidence Bound (UCB)

UCB implements **optimism in the face of uncertainty**: for each arm, maintain an upper confidence bound on its mean reward, and always pull the arm with the highest bound.

$$A_t = \arg\max_i \left[\hat{\mu}_i + \sqrt{\frac{2 \ln t}{N_i(t)}}\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    UCB gives each slot machine a "hopeful score" — its average payout so far plus a bonus for
    how uncertain you are about it. The bonus √(2 ln t / N_i) grows large when you've pulled
    that arm rarely (small N_i) and shrinks when you've pulled it many times. Early on, you'll
    explore because all bonuses are large. Over time, well-explored arms have tiny bonuses so
    only their true average matters. The algorithm is "optimistic" — it assumes an under-explored
    arm might be hiding a great payout, so it keeps checking. Mathematically, this gives O(log T)
    regret, which is near-optimal.

where $\hat{\mu}_i$ is the observed mean reward of arm $i$ and $N_i(t)$ is the number of times arm $i$ has been pulled.

**Why it works**: The confidence bound $\sqrt{\frac{2 \ln t}{N_i(t)}}$ is large for arms that haven't been tried much (high uncertainty) and small for well-tried arms. UCB automatically explores uncertain arms — if an arm hasn't been tried, its bound is high, so it gets pulled. Once it's been tried enough, the bound shrinks and the true mean dominates.

???+ eli5 "🧸 Explain Like I'm 5"
    Be optimistic about what you haven't tried yet. **μ̂ᵢ** is how good you remember restaurant **i** being, but one lucky meal isn't proof, so UCB adds an uncertainty bonus **√(2 ln t / Nᵢ(t))**. That bonus is huge when you've visited few times (**Nᵢ(t)** small) and shrinks once you know the place well. The arm it actually pulls is **argmaxᵢ** of the combined score, so a never-tried spot gets a big bonus while your hundred-visit favorite gets almost none. As data piles up the bonus fades and the true average takes over, naturally steering you to genuinely good arms and yielding **O(log T)** regret.
**Regret**: $O(\log T)$ — matches the Lai-Robbins lower bound.

```mermaid
graph LR
    subgraph "UCB Decision"
        A["Arm 1: μ̂ = 0.8, N = 100"] --> D["UCB = 0.8 + 0.3 = 1.1"]
        B["Arm 2: μ̂ = 0.6, N = 10"] --> E["UCB = 0.6 + 0.9 = 1.5"]
        C["Arm 3: μ̂ = 0.9, N = 50"] --> F["UCB = 0.9 + 0.5 = 1.4"]
    end
    D --> G["Pull Arm 2 (highest UCB)"]
    E --> G
    F --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Thompson Sampling (Bayesian)

Thompson sampling maintains a posterior distribution over each arm's mean reward and samples from it to make decisions.

**For Bernoulli bandits** (binary rewards: success/failure):

1. Start with a Beta(1, 1) prior for each arm (uniform over [0, 1]).
2. After pulling arm $i$ and observing reward $r \in \{0, 1\}$:
   - Success: $\alpha_i \leftarrow \alpha_i + 1$
   - Failure: $\beta_i \leftarrow \beta_i + 1$
3. To choose an arm: sample $\theta_i \sim \text{Beta}(\alpha_i, \beta_i)$ for each arm, pull $\arg\max_i \theta_i$.

**Worked example** — 3 arms, 10 rounds:

```text
Initial priors: Beta(1,1) for all arms

Round 1: Sample θ = [0.72, 0.31, 0.55] → Pull arm 1 → reward = 1 (success)
  Update: arm 1 → Beta(2, 1)

Round 2: Sample θ = [0.85, 0.44, 0.21] → Pull arm 1 → reward = 1
  Update: arm 1 → Beta(3, 1)

Round 3: Sample θ = [0.61, 0.78, 0.33] → Pull arm 2 → reward = 0 (failure)
  Update: arm 2 → Beta(1, 2)

...after 100 rounds:
  Arm 1: Beta(52, 10)  — mean ≈ 0.84, concentrated
  Arm 2: Beta(12, 40)  — mean ≈ 0.23, concentrated
  Arm 3: Beta(8, 12)   — mean ≈ 0.40, uncertain

Thompson sampling naturally shifts pulls toward arm 1 as evidence accumulates.
```

**Strengths**: Naturally balances exploration and exploitation. No tuning parameters. Works well in practice. Easy to extend to contextual settings.
**Weaknesses**: Requires specifying a prior (though Beta(1,1) is usually fine for Bernoulli).

### Comparison

| Method | Exploration mechanism | Regret | Tuning | Best for |
|--------|----------------------|--------|--------|----------|
| $\epsilon$-greedy | Random with probability $\epsilon$ | $O(T^{2/3})$ to $O(\log T)$ | $\epsilon$ schedule | Quick prototyping |
| UCB | Optimism (upper confidence) | $O(\log T)$ | None | Stationary rewards |
| Thompson sampling | Sample from posterior | $O(\log T)$ | Prior | Non-stationary, practical systems |

### Contextual Bandits

In many real problems, you have features (context) that inform the decision. A contextual bandit observes a context $x_t$ before choosing an arm.

**LinUCB**: Assume the reward for arm $i$ in context $x_t$ is linear: $r_{t,i} = x_t^T \theta_i + \epsilon$. Maintain a ridge regression estimate for each arm:

$$A_t = \arg\max_i \left[x_t^T \hat{\theta}_i + \alpha \sqrt{x_t^T A_i^{-1} x_t}\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    LinUCB extends UCB to the case where each user arrives with a feature vector x_t (age,
    location, past behavior). For each arm i, θ_i is the learned weight vector: the predicted
    reward is x_t·θ̂_i — a linear model. The bonus term α·√(x_t^T A_i^{-1} x_t) captures
    uncertainty in that prediction for this specific user context. A_i^{-1} is the covariance
    of the regression — large in directions the arm hasn't been explored in for users like this.
    So the algorithm picks the arm that has the best predicted reward plus an uncertainty bonus
    tailored to this user's context, combining contextual personalization with exploration.

where $A_i = X_i^T X_i + I$ is the regularized design matrix for arm $i$.

???+ eli5 "🧸 Explain Like I'm 5"
    Contextual bandits know the customer before taking the order. The **context xₜ** (age, mood, time) describes who's in front of you, every dish is an **arm**, and **θ̂ᵢ** stores what you've learned about who likes dish **i**. So **xₜᵀ θ̂ᵢ** estimates how much this customer will enjoy it. For a customer type you've rarely seen, that estimate is shaky, so LinUCB adds a safety margin **α √(xₜᵀ Aᵢ⁻¹ xₜ)** that's large when **Aᵢ** (past customer-feature data for dish **i**) is small. The full score **xₜᵀ θ̂ᵢ + α √(xₜᵀ Aᵢ⁻¹ xₜ)** balances 'probably good' against 'might be a new discovery' — exactly how recommender systems work.
This is what powers contextual recommendation: the "context" is user features, the "arms" are items to recommend, and the model learns which items work best for which user types.

### Where Bandits Appear in Industry

**Ad selection**: Each ad is an arm. The context is user features. The reward is click or conversion. Bandits adapt to changing ad performance in real-time, unlike batch-trained models.

**Content ranking**: Showing different content types (articles, videos, ads) in a feed. The bandit learns which content types engage each user segment.

**Dynamic pricing**: Each price point is an arm. The reward is revenue. The context includes demand signals, competitor pricing, and user willingness-to-pay.

**Cold-start recommendations**: New items have no interaction history. A bandit can systematically explore new items to gather data, rather than ignoring them.

**A/B test acceleration**: Instead of running a fixed-split A/B test for weeks, a bandit gradually shifts traffic toward the better variant, reducing the cost of experimentation.

## Code Implementation

### Thompson Sampling vs $\epsilon$-Greedy: Regret Comparison

```python
import numpy as np

class BernoulliBandit:
    """K-armed bandit with Bernoulli rewards."""
    def __init__(self, true_probs):
        self.true_probs = np.array(true_probs)
        self.n_arms = len(true_probs)
        self.best_arm = np.argmax(true_probs)

    def pull(self, arm):
        return float(np.random.random() < self.true_probs[arm])


def thompson_sampling(bandit, T=5000):
    """Thompson sampling with Beta-Bernoulli conjugate prior."""
    K = bandit.n_arms
    alpha = np.ones(K)  # Beta prior α
    beta = np.ones(K)   # Beta prior β
    regrets = []
    pulls = np.zeros(K)

    for t in range(T):
        # Sample from posterior
        theta = np.random.beta(alpha, beta)
        arm = np.argmax(theta)

        # Pull arm
        reward = bandit.pull(arm)
        pulls[arm] += 1

        # Update posterior
        if reward > 0:
            alpha[arm] += 1
        else:
            beta[arm] += 1

        # Record regret
        regret = bandit.true_probs[bandit.best_arm] - bandit.true_probs[arm]
        regrets.append(regret)

    return np.cumsum(regrets), pulls


def epsilon_greedy(bandit, T=5000, epsilon=0.1):
    """Epsilon-greedy with fixed epsilon."""
    K = bandit.n_arms
    counts = np.zeros(K)
    rewards = np.zeros(K)
    regrets = []

    for t in range(T):
        if np.random.random() < epsilon:
            arm = np.random.randint(K)
        else:
            # Break ties randomly
            max_reward = rewards / np.maximum(counts, 1)
            arm = np.random.choice(np.where(max_reward == max_reward.max())[0])

        reward = bandit.pull(arm)
        counts[arm] += 1
        rewards[arm] += reward

        regret = bandit.true_probs[bandit.best_arm] - bandit.true_probs[arm]
        regrets.append(regret)

    return np.cumsum(regrets), counts


def ucb1(bandit, T=5000):
    """UCB1 algorithm."""
    K = bandit.n_arms
    counts = np.zeros(K)
    rewards = np.zeros(K)
    regrets = []

    # Pull each arm once
    for arm in range(K):
        reward = bandit.pull(arm)
        counts[arm] += 1
        rewards[arm] += reward
        regret = bandit.true_probs[bandit.best_arm] - bandit.true_probs[arm]
        regrets.append(regret)

    for t in range(K, T):
        # UCB1: mean + exploration bonus
        ucb_values = rewards / counts + np.sqrt(2 * np.log(t) / counts)
        arm = np.argmax(ucb_values)

        reward = bandit.pull(arm)
        counts[arm] += 1
        rewards[arm] += reward

        regret = bandit.true_probs[bandit.best_arm] - bandit.true_probs[arm]
        regrets.append(regret)

    return np.cumsum(regrets), counts


# Run comparison
np.random.seed(42)
true_probs = [0.1, 0.3, 0.5, 0.7, 0.9]
bandit = BernoulliBandit(true_probs)
T = 5000

ts_regrets, ts_pulls = thompson_sampling(bandit, T)
eg_regrets, eg_pulls = epsilon_greedy(bandit, T, epsilon=0.1)
ucb_regrets, ucb_pulls = ucb1(bandit, T)

print(f"True arm probabilities: {true_probs}")
print(f"Best arm: {bandit.best_arm} (p={true_probs[bandit.best_arm]})")
print()
print(f"Thompson Sampling — Final regret: {ts_regrets[-1]:.1f}, Pulls: {ts_pulls.astype(int)}")
print(f"Epsilon-Greedy    — Final regret: {eg_regrets[-1]:.1f}, Pulls: {eg_pulls.astype(int)}")
print(f"UCB1              — Final regret: {ucb_regrets[-1]:.1f}, Pulls: {ucb_pulls.astype(int)}")
```

## Interview Angle

**What interviewers ask:**

1. "When would you use a bandit instead of an A/B test?" — A/B tests fix the traffic split (50/50) for the entire experiment, wasting traffic on the worse variant. Bandits adapt: they shift traffic toward the better variant over time, reducing regret during the experiment. Use bandits when the cost of showing the worse option is high (ad revenue, user engagement). Use A/B tests when you need rigorous statistical significance (regulatory decisions, causal claims) or when you're measuring long-term effects that bandits can't capture quickly.

2. "UCB vs Thompson sampling — when would you pick each?" — UCB is deterministic and has strong theoretical guarantees for stationary problems. Thompson sampling is randomized, naturally handles non-stationary rewards (by using a sliding window or decayed counts), and tends to perform better in practice. Thompson sampling is also easier to extend to contextual settings. In production, Thompson sampling is more common because it's simpler to implement correctly and adapts naturally.

3. "How do you handle non-stationary bandits?" — The reward distribution changes over time (e.g., user preferences shift). Solutions: (a) sliding window — only use the last $W$ observations; (b) exponential decay — weight recent observations more heavily; (c) change-point detection — reset the model when a change is detected. Thompson sampling adapts naturally if you use a discount factor on the Beta parameters.

4. "What's the cold-start problem and how do bandits help?" — New items (ads, products, content) have no interaction data, so a batch model can't rank them. A bandit systematically explores new items by giving them occasional traffic, building estimates quickly. This is better than random exploration because the bandit stops exploring items that are clearly bad and focuses on promising ones.

5. "How do you go from a bandit to a full recommendation system?" — Contextual bandits are the bridge. The "context" is user features, the "arms" are items, and the reward is engagement. LinUCB learns a linear model per arm. In practice, you'd replace the linear model with a neural network (neural contextual bandit) and combine it with a ranking model — the bandit handles exploration while the ranking model handles exploitation.

6. "Explain the regret of $\epsilon$-greedy." — With fixed $\epsilon$, you pull a random arm $\epsilon$ of the time, incurring constant regret per random pull. Over $T$ rounds: regret $\approx \epsilon T \Delta$ where $\Delta$ is the gap between the best and average arm. This is linear regret — you never stop paying for exploration. Decaying $\epsilon$ (like $\epsilon_t \propto 1/\sqrt{t}$) achieves $O(\sqrt{T})$ regret; UCB and Thompson sampling achieve $O(\log T)$.

**What they look for:**

- Can you articulate the explore/exploit tradeoff clearly?
- Do you know when bandits beat A/B tests and vice versa?
- Can you explain UCB and Thompson sampling without just reciting formulas?
- Do you understand how bandits fit into production systems?

## Common Mistakes & Misconceptions

- **Thinking bandits replace A/B tests entirely**: Bandits optimize for cumulative reward during the experiment. A/B tests optimize for statistical certainty about which variant is better. If you need a confident decision (regulatory, causal claims), use an A/B test. If you need to minimize cost during experimentation, use a bandit.
- **Forgetting that UCB assumes stationary rewards**: UCB's confidence bounds shrink as $N_i(t)$ grows. If the true mean changes, the bound becomes misleading. Use sliding-window UCB or Thompson sampling with decay for non-stationary problems.
- **Confusing contextual bandits with full RL**: Contextual bandits have no state transitions — the context at time $t$ doesn't depend on your action at time $t-1$. Full RL has sequential state transitions. This distinction matters for choosing the right algorithm.
- **Not considering the exploration budget**: In production, exploration has real costs (showing bad ads, recommending irrelevant content). Set an exploration budget — e.g., explore on 5% of traffic — rather than using unconstrained algorithms.
- **Assuming Thompson sampling needs complex Bayesian machinery**: For Bernoulli bandits, the posterior is just a Beta distribution updated with simple counting. It's one of the simplest Bayesian algorithms to implement.

## Connections

- **[RL Fundamentals](rl-fundamentals.md)** — Bandits are single-state MDPs. The Q-value of an arm is just its expected reward: $Q(a) = \mathbb{E}[R \mid A = a]$.
- **[Policy Gradient Methods](policy-gradient-methods.md)** — Policy gradient methods can solve bandits too, but they're overkill — bandit algorithms are simpler and have better guarantees.
- **[Bandits & Exploration in Production](../../ml-system-design/recommendation-systems/bandits-and-exploration.md)** — System design treatment of how exploration works in real ranking systems, including off-policy evaluation and position bias.
- **[A/B Testing](../../ml-system-design/model-serving/ab-testing.md)** — The alternative to bandits for experimentation. Know when to use each.
- **[Feed Ranking](../../ml-system-design/recommendation-systems/feed-ranking.md)** — Production recommendation systems that use bandit-style exploration for content discovery.

## Where to go next

- Continue your journey with [RL Fundamentals](rl-fundamentals.md)
- Explore [Policy Gradient Methods](policy-gradient-methods.md)
- See [Contextual Bandits in Production](../../ml-system-design/recommendation-systems/bandits-and-exploration.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is cumulative regret in the multi-armed bandit setting?", "options": ["The total reward collected over T rounds", "The difference between always pulling the optimal arm and the actual total reward: T·μ* - Σμ_{A_t}", "The number of times a suboptimal arm was pulled", "The variance of the reward estimates"], "correct": 1, "explanation": "Regret measures the opportunity cost of not knowing the optimal arm. It’’’s the gap between the best possible total reward (always pulling the optimal arm) and the actual total reward. Lower regret means the algorithm learned the optimal arm faster."}, {"question": "How does UCB balance exploration and exploitation?", "options": ["By randomly choosing between exploring and exploiting with probability ε", "By maintaining upper confidence bounds and always pulling the arm with the highest bound, which naturally favors uncertain arms", "By using Thompson sampling with a Beta prior", "By alternating between exploration and exploitation phases"], "correct": 1, "explanation": "UCB adds an exploration bonus (confidence bound) to each arm’’’s mean estimate. Arms with fewer pulls have larger uncertainty, so their bounds are higher. This optimism in the face of uncertainty naturally drives exploration toward under-tried arms."}, {"question": "In Thompson sampling for Bernoulli bandits, what distribution is used as the posterior for each arm?", "options": ["Normal distribution", "Beta distribution", "Gamma distribution", "Dirichlet distribution"], "correct": 1, "explanation": "For Bernoulli bandits, the Beta distribution is the conjugate prior. Starting from Beta(1,1), each success increments α and each failure increments β. Sampling from the posterior Beta(α,β) and pulling the arm with the highest sample implements Thompson sampling."}, {"question": "When should you use a bandit instead of an A/B test?", "options": ["When you need rigorous statistical significance for regulatory decisions", "When the cost of showing the worse variant is high and you want to minimize regret during the experiment", "When you have only one variant to test", "When the experiment duration is very short"], "correct": 1, "explanation": "Bandits minimize regret during experimentation by shifting traffic toward the better variant over time. A/B tests fix the traffic split. Use bandits when showing the worse option costs real money (ads, engagement). Use A/B tests when you need confident causal claims."}, {"question": "What is the key difference between a contextual bandit and a standard multi-armed bandit?", "options": ["Contextual bandits have more arms", "Contextual bandits observe feature vectors (context) before choosing an arm, allowing personalized decisions", "Contextual bandits use Thompson sampling while standard bandits use UCB", "Contextual bandits can pull multiple arms simultaneously"], "correct": 1, "explanation": "In a contextual bandit, the agent observes a context vector x_t (e.g., user features) before choosing an arm. This allows the decision to be personalized — the best arm can depend on the context. Standard bandits have no context; the best arm is the same for all rounds."}]'></div>

<div class="flashcard-deck" data-deck-id="multi-armed-bandits" data-cards='[
  {"front": "What is cumulative regret in multi-armed bandits?", "back": "Cumulative regret is the difference between always pulling the optimal arm and your actual total reward: T*u* - sum(u_{A_t}). Lower regret means the algorithm learned faster."},
  {"front": "How does UCB balance exploration and exploitation?", "back": "UCB maintains an upper confidence bound for each arm and always pulls the arm with the highest bound. Arms with fewer pulls have larger uncertainty bonuses, so they get explored automatically."},
  {"front": "What distribution is the posterior for Bernoulli Thompson sampling?", "back": "The Beta distribution. Starting from Beta(1,1), each success increments alpha and each failure increments beta. The arm with the highest sampled value is pulled."},
  {"front": "When should you use a bandit instead of an A/B test?", "back": "Use bandits when the cost of showing a worse option is high (ad revenue, engagement) and you want to minimize regret during the experiment. Use A/B tests when you need rigorous statistical significance."},
  {"front": "How do contextual bandits extend standard bandits?", "back": "Contextual bandits observe features (context) before choosing an arm. LinUCB assumes linear rewards: x_t^T * theta_i + alpha * sqrt(x_t^T * A_i^{-1} * x_t). This powers recommendation systems."},
  {"front": "What is the Lai-Robbins lower bound on regret?", "back": "Any consistent strategy has regret at least O(log T). UCB and Thompson sampling both achieve this optimal rate, while fixed-epsilon-greedy achieves linear regret."},
  {"front": "How do you handle non-stationary bandit problems?", "back": "Use sliding windows (last W observations), exponential decay weighting, or change-point detection. Thompson sampling adapts naturally with a discount factor on Beta parameters."}
]'></div>

