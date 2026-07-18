---
title: "Bandits & Exploration in Production"
tags:
  - ml-system-design
  - recommendation-systems
  - bandits-and-exploration
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Bandits & Exploration in Production

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Cold-Start Strategies](cold-start-strategies.md)

## TL;DR

Production ranking systems face an inherent explore/exploit tension: the model can only learn about items it shows, so it keeps showing the same popular items and never discovers hidden gems. Randomly mixing in unexplored items wastes user impressions and hurts engagement. This page covers how real systems handle exploration intelligently: correcting for position bias (top results always get more clicks regardless of quality), setting exploration budgets, and measuring whether exploration actually discovered something better. The key insight: exploration in production is a system design problem involving business trade-offs, not just a choice between algorithms on a whiteboard.

## Intuition

Imagine you're a restaurant recommender. You have 10,000 restaurants but your model has only been trained on the 500 that users have clicked on. The other 9,500 might include hidden gems — but your model will never recommend them because it has no data. This is the **cold-start feedback loop**: the model only learns about items it shows, and it only shows items it already knows about.

Breaking this loop requires deliberate exploration: showing items you're uncertain about to gather data. But in production, every exploration decision has a cost — showing a bad recommendation means a worse user experience, lost engagement, and potentially lost revenue. The system design challenge is to explore efficiently: learn as much as possible from as few "risky" impressions as possible.

## How It Works

### Position Bias

Users don't treat all positions equally. The first result in a search page gets far more clicks than the fifth, regardless of relevance. This means a naive click signal is confounded by position: an item shown at position 1 gets clicks even if it's mediocre.

**Inverse Propensity Scoring (IPS) for position bias:**

$$\hat{R}_{\text{unbiased}} = \frac{1}{N} \sum_{i=1}^{N} \frac{r_i}{p(\text{position}_i)}$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $p(\text{position}_i)$ is the probability of showing item $i$ at its position under the logging policy.

In practice, you model the position bias $P(\text{click} \mid \text{item}, \text{position})$ separately from the item quality $P(\text{click} \mid \text{item})$, often using a position-specific click model:

$$P(\text{click} \mid \text{item}, \text{pos}) = P(\text{examine} \mid \text{pos}) \cdot P(\text{click} \mid \text{item})$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A top placement earns clicks regardless of quality, so clicks are tangled up with position. Think of the first item on a search page: it gets clicked mostly because everyone looks there first — not because it's best. That is position bias. The formula **P(click | item, pos) = P(examine | pos) · P(click | item)** splits each click into two parts: did the user even glance at that slot (**P(examine | pos)**), and given they saw it, was it relevant (**P(click | item)**)? Separating the two lets you compare items fairly instead of rewarding ones that merely sat at the top. Without this correction, your ranking model learns to exploit position rather than true quality, locking the feedback loop in place.

```mermaid
graph LR
    A["Item quality"] --> C["Click?"]
    B["Position bias"] --> D["Examine?"]
    D --> C
    style B fill:#f96

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Practical estimation**: Log the position of every impression. Train a position-specific examination model on historical data (position 1 has ~100% examination, position 10 has ~30%). Divide observed CTR by the examination probability to get position-unbiased relevance scores.

### Exploration Budget

In production, you can't explore freely — every impression has opportunity cost. The **exploration budget** controls what fraction of traffic is used for exploration vs. exploitation.

| Strategy | Exploration Rate | When to Use |
|----------|-----------------|-------------|
| Fixed budget | 5-10% of traffic | Stable systems, simple to implement |
| Thompson sampling | Implicit (adapts) | Dynamic, self-regulating |
| Decay budget | High early → low over time | New features, new items |
| Per-request budget | Vary by confidence | Sophisticated systems |

**Practical approach**: Run the main ranking model on 90% of traffic (exploitation). On the remaining 10%, use a bandit or randomized policy to explore. The exploration traffic's data feeds back into the next model retrain.

**Budget allocation across items**: Not all items need equal exploration. New items with no data need more exploration. Popular items with millions of impressions need almost none. Allocate exploration budget inversely proportional to confidence:

$$\text{exploration rate}_i \propto \frac{1}{\sqrt{N_i + 1}}$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $N_i$ is the number of impressions for item $i$.

???+ eli5 "🧸 Explain Like I'm 5"
    Exploration spends impressions wisely: you want to learn about uncertain items without wasting good slots. Picture a daily budget of "show this item" slots. A brand-new restaurant with zero reviews needs a few shows to learn if it's good; a pizza place with a million reviews is already proven, so spending slots on it is wasteful. The rule: give items with very few past impressions a larger share of the exploration budget, and give proven items a smaller share. This gives new items a fair chance to prove themselves while proven items keep serving reliably.

### Off-Policy Evaluation (OPE)

Before deploying a new exploration policy, you want to estimate its performance using historical data collected under the old policy. This is **off-policy evaluation**.

**Direct Method (DM)**: Train a reward model $\hat{r}(x, a)$ on logged data, then evaluate the new policy by predicting rewards:

$$\hat{V}_{\text{DM}} = \frac{1}{N} \sum_{i=1}^{N} \hat{r}(x_i, \pi_{\text{new}}(x_i))$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

Pros: Low variance. Cons: High bias if the reward model is wrong.

**Inverse Propensity Scoring (IPS)**: Re-weight logged rewards by the ratio of new to old policy probabilities:

$$\hat{V}_{\text{IPS}} = \frac{1}{N} \sum_{i=1}^{N} \frac{\pi_{\text{new}}(a_i \mid x_i)}{\pi_{\text{old}}(a_i \mid x_i)} r_i$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

Pros: Unbiased (if support condition holds). Cons: High variance when policies differ a lot.

**Self-Normalized IPS (SNIPS)**: Normalizes the weights to sum to 1, reducing variance:

$$\hat{V}_{\text{SNIPS}} = \frac{\sum_{i=1}^{N} w_i r_i}{\sum_{i=1}^{N} w_i} \quad \text{where } w_i = \frac{\pi_{\text{new}}(a_i \mid x_i)}{\pi_{\text{old}}(a_i \mid x_i)}$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

Biased but much lower variance than vanilla IPS. Often the practical choice.

**Doubly Robust (DR)**: Combines DM and IPS:

$$\hat{V}_{\text{DR}} = \frac{1}{N} \sum_{i=1}^{N} \left[\hat{r}(x_i, \pi_{\text{new}}(x_i)) + \frac{\pi_{\text{new}}(a_i \mid x_i)}{\pi_{\text{old}}(a_i \mid x_i)} (r_i - \hat{r}(x_i, a_i))\right]$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

Pros: Consistent if *either* the reward model *or* the propensity model is correct (hence "doubly robust"). This is the standard in production.

???+ eli5 "🧸 Explain Like I'm 5"
    Off-policy evaluation lets you estimate how well a new recommendation policy would perform — without actually rolling it out to users yet. You use data collected when the old policy was running. Three approaches: **Direct Method** — train a model that predicts "how much would this user have engaged if we'd shown them this item?" then use that model to estimate the new policy's performance. Simple but biased if the model is wrong. **IPS (Importance weighting)** — adjust old observed rewards by how differently the new policy would have behaved vs. the old one. Unbiased but noisy when the two policies differ a lot. **Doubly Robust** — combine both: use the direct model's predictions, then correct them where you have real observed data. Even if one of the two components is wrong, the estimate stays approximately correct. That safety net is why production teams prefer it.

| Estimator | Bias | Variance | Requires |
|-----------|------|----------|---------|
| Direct Method | High (model-dependent) | Low | Reward model |
| IPS | Low (unbiased) | High | Logging policy probabilities |
| SNIPS | Low | Medium | Logging policy probabilities |
| Doubly Robust | Low | Medium | Both |

```mermaid
graph TD
    A["Historical logged data"] --> B["Train reward model r̂(x,a)"]
    A --> C["Compute propensity weights"]
    B --> D["Direct Method: predict rewards under new policy"]
    C --> E["IPS: reweight observed rewards"]
    B --> F["Doubly Robust: combine both"]
    C --> F
    D --> G["Estimated value of new policy"]
    E --> G
    F --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Logging Policy

For OPE to work, you need to log the probability of each action taken. This means your exploration policy must be **logged**: for every impression, record $\pi_{\text{old}}(a \mid x)$ — the probability that the item was shown.

**Common logging policies:**

- **Uniform random**: $\pi_{\text{old}}(a \mid x) = 1/|A|$. Simple but wasteful.
- **Softmax over model scores**: $\pi_{\text{old}}(a \mid x) \propto \exp(\text{score}(x, a) / \tau)$. Temperature $\tau$ controls exploration.
- **Production policy with stochasticity**: The production model is deterministic, but you add noise: $\pi_{\text{old}}(a \mid x) = (1 - \epsilon) \cdot \mathbb{1}[a = \pi^*(x)] + \epsilon / |A|$.

**Critical**: always log the propensity $\pi_{\text{old}}(a \mid x)$ alongside the reward. Without it, you can't do off-policy evaluation. This is a one-way door — you can't retroactively add propensities to old data.

**What to log per impression:**

```json
{
  "request_id": "abc123",
  "user_features": { ... },
  "candidate_items": [101, 102, 103, ...],
  "model_scores": { "101": 0.82, "102": 0.75, ... },
  "shown_item": 101,
  "propensity": 0.65,
  "position": 1,
  "user_action": "click",
  "reward": 1.0
}
```

### Incrementality

The ultimate question in production systems: did this item *cause* the conversion, or would the user have converted anyway?

**Incremental effect** = $P(\text{convert} \mid \text{shown}) - P(\text{convert} \mid \text{not shown})$

This is a causal quantity — you can't observe both outcomes for the same user. Methods to estimate it:

**Randomized holdout**: Show the item to 90% of users, hide it from 10%. Compare conversion rates. This is the gold standard but costs you the holdout group's conversions.

**Ghost ads**: In the control group, reserve the ad slot but show a placeholder (or nothing). This measures the ad's incremental effect without showing competing ads. The control group sees the same number of "slots" but no actual ad content.

**Bandit-based incrementality**: Use a bandit to randomize exposure at the user level. The bandit's exploration naturally creates treatment and control groups, and the regret-minimization objective aligns with maximizing incremental revenue.

**Budget-constrained incrementality**: If you have a fixed ad budget, the question isn't "does this ad work?" but "does this ad work *better than the marginal dollar spent elsewhere*?" Incremental ROAS (return on ad spend) compares the revenue lift to the cost of the treatment.

```mermaid
graph TD
    A["User request"] --> B{"Randomize"}
    B -->|"90%"| C["Show item (treatment)"]
    B -->|"10%"| D["Don't show (control)"]
    C --> E["Record conversion"]
    D --> E
    E --> F["Incremental effect = P(conv|shown) - P(conv|not shown)"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Putting It Together: Production Exploration Pipeline

```mermaid
graph TB
    A["Online serving"] --> B["Ranking model scores items"]
    B --> C{"Exploration decision"}
    C -->|"90% traffic"| D["Exploit: use model ranking"]
    C -->|"10% traffic"| E["Explore: bandit/randomized ranking"]
    D --> F["Log: item, position, click, propensity"]
    E --> F
    F --> G["Offline: OPE with DR estimator"]
    G --> H["Evaluate new exploration policy"]
    H -->|"Better"| I["Deploy new policy"]
    H -->|"Worse"| J["Keep current policy"]
    I --> A
    F --> K["Retrain model on exploration data"]
    K --> B

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Retraining loop**: Exploration data feeds into model retraining. New items get impressions through exploration, accumulate interaction data, and become candidates for exploitation. This is how the feedback loop is broken — exploration creates the data that enables better exploitation.

## Interview Angle

**What interviewers ask:**

1. "How do you handle the cold-start problem for new items?" — Use a bandit to systematically explore new items. Give new items a small exploration budget (e.g., 5% of impressions). Thompson sampling naturally allocates more exploration to promising new items and less to clearly bad ones. Combine with content-based features (item metadata) so the model can make reasonable initial predictions before any interactions. Log propensities for off-policy evaluation.

2. "How do you evaluate a new ranking model offline before deploying it?" — Use off-policy evaluation. Collect logged data with propensity scores under the current policy. Evaluate the new policy using doubly-robust estimation, which combines a reward model with IPS reweighting. If OPE shows improvement, run an A/B test to confirm. OPE is not a substitute for A/B testing, but it filters out clearly bad ideas cheaply.

3. "What's the difference between exploration and randomization?" — Randomization is a subset of exploration. Random exploration ($\epsilon$-greedy) is unstructured — it doesn't use what you've learned. Intelligent exploration (UCB, Thompson sampling) targets uncertainty — it explores items you're least confident about. In production, intelligent exploration is much more efficient: you learn more per impression.

4. "How do you measure if an ad actually caused a conversion?" — This is the incrementality question. The gold standard is a randomized holdout: show the ad to 90% of users, hide it from 10%, compare conversion rates. The difference is the incremental effect. Ghost ads (reserving the slot but not showing the ad) are a more sophisticated variant. Bandit-based approaches randomize exposure at the user level, creating natural treatment/control groups.

5. "Why can't you just use A/B tests for everything?" — A/B tests have fixed traffic splits, so they waste traffic on the worse variant during the experiment. They also require large sample sizes for statistical significance, which can take weeks. Bandits adapt in real-time, reducing the cost of experimentation. But A/B tests give you rigorous causal estimates; bandits optimize cumulative reward. The choice depends on whether you need a confident decision or fast optimization.

**What they look for:**

- Understanding that exploration is a system design problem, not just an algorithm
- Knowledge of position bias and how it confounds click signals
- Familiarity with OPE estimators and their tradeoffs
- Practical awareness of exploration budgets and logging requirements

## Common Mistakes & Misconceptions

- **Ignoring position bias**: Click signals are confounded by position. An item at position 1 gets clicks regardless of quality. If you don't correct for this, your model learns to exploit position bias rather than true relevance.
- **Not logging propensities**: If you don't log $\pi_{\text{old}}(a \mid x)$, you can't do off-policy evaluation. This is a one-way door — you can't retroactively add propensities to old data.
- **Using IPS when the policies differ a lot**: IPS has high variance when $\pi_{\text{new}} / \pi_{\text{old}}$ is large. Use doubly robust or self-normalized IPS instead.
- **Exploring without a budget**: Unconstrained exploration can severely degrade user experience. Always cap exploration at a fixed percentage of traffic.
- **Confusing click-through rate with satisfaction**: High CTR doesn't mean high satisfaction. Clickbait has high CTR but low satisfaction. Use downstream metrics (time spent, return visits, conversions) for true evaluation.

## Code Implementation

### Off-Policy Evaluation with Doubly Robust Estimator

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

def generate_logging_data(n=5000, seed=42):
    """Simulate logged data from an old policy."""
    np.random.seed(seed)
    # User features
    X = np.random.randn(n, 5)
    # Old policy: softmax over random scores (logged propensities)
    old_scores = X @ np.random.randn(5, 10)  # 10 items
    old_probs = np.exp(old_scores) / np.exp(old_scores).sum(axis=1, keepdims=True)
    # Sample actions under old policy
    actions = np.array([np.random.choice(10, p=p) for p in old_probs])
    propensities = old_probs[np.arange(n), actions]
    # Simulated reward (depends on features and action)
    true_rewards = (X[:, 0] * 0.5 + (actions == 3).astype(float) * 0.3 +
                    np.random.randn(n) * 0.1)
    return X, actions, true_rewards, propensities, old_probs


def doubly_robust_ope(X, actions, rewards, old_probs, new_policy_fn, reward_model=None):
    """
    Doubly Robust off-policy evaluation.
    new_policy_fn: function(X) -> action_probs (n x n_actions)
    """
    n = len(X)
    new_probs = new_policy_fn(X)
    n_actions = new_probs.shape[1]

    # If no reward model provided, train one
    if reward_model is None:
        reward_model = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42)
        # One-hot encode actions for the reward model
        X_aug = np.column_stack([X, np.eye(n_actions)[actions]])
        reward_model.fit(X_aug, rewards)

    # Predict rewards under new policy for each action
    predicted_rewards = np.zeros((n, n_actions))
    for a in range(n_actions):
        X_action = np.column_stack([X, np.eye(n_actions)[np.full(n, a)]])
        predicted_rewards[:, a] = reward_model.predict(X_action)

    # Expected reward under new policy (Direct Method)
    dm_value = np.mean(np.sum(new_probs * predicted_rewards, axis=1))

    # IPS correction for observed actions
    old_prop = old_probs[np.arange(n), actions]
    new_prop = new_probs[np.arange(n), actions]
    weight = new_prop / np.clip(old_prop, 0.001, 1.0)

    # Predicted reward for the observed action
    predicted_observed = predicted_rewards[np.arange(n), actions]

    # Doubly Robust
    dr_values = (
        np.sum(new_probs * predicted_rewards, axis=1) +
        weight * (rewards - predicted_observed)
    )
    dr_value = np.mean(dr_values)

    # IPS only
    ips_value = np.mean(weight * rewards)

    return dm_value, ips_value, dr_value


# Run
X, actions, rewards, propensities, old_probs = generate_logging_data(n=5000)

# New policy: greedy on a simple score function
def new_policy(X):
    scores = X @ np.random.randn(5, 10)  # Different scoring
    probs = np.exp(scores * 2) / np.exp(scores * 2).sum(axis=1, keepdims=True)
    return probs

dm, ips, dr = doubly_robust_ope(X, actions, rewards, old_probs, new_policy)

print(f"Direct Method estimate:   {dm:.4f}")
print(f"IPS estimate:             {ips:.4f}")
print(f"Doubly Robust estimate:   {dr:.4f}")
print(f"Naive mean reward:        {rewards.mean():.4f}")
```

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does position bias matter for training a ranking model?", "options": ["It makes the model slower at inference time", "It confounds item quality with position effects — items at position 1 get clicks regardless of relevance, so the model learns to exploit position rather than true relevance", "It causes the model to overfit to the training data", "It increases the computational cost of the ranking algorithm"], "correct": 1, "explanation": "Position bias means users examine and click on items at higher positions more often, regardless of item quality. If you don’’t correct for this, the model learns that items shown at position 1 are ’’good’’ — but they got clicks because of their position, not their relevance. This creates a feedback loop where the model keeps showing the same items at position 1."}, {"question": "What is the doubly robust estimator and why is it preferred?", "options": ["It uses two reward models to reduce variance", "It combines a reward model (DM) with IPS reweighting, and is consistent if either the reward model or the propensity model is correct", "It doubles the sample size by reusing data", "It uses both treatment and control data for maximum efficiency"], "correct": 1, "explanation": "The doubly robust estimator combines the direct method (predict rewards with a model) and IPS (reweight observed rewards). It’’s consistent if either the reward model OR the propensity model is correct — you only need one to be right. This makes it more robust than either method alone."}, {"question": "Why must you log propensities alongside rewards?", "options": ["To improve model accuracy during training", "Without propensities, you cannot compute IPS weights for off-policy evaluation — you’’re stuck with only the direct method", "To ensure reproducibility of the exploration policy", "To comply with data privacy regulations"], "correct": 1, "explanation": "IPS and doubly robust estimators require the probability of each action under the logging policy. Without logged propensities, you can only use the direct method (train a reward model), which has higher bias. Propensities are a one-way door — you can’’t add them retroactively."}, {"question": "What is incrementality and how do you measure it?", "options": ["The total number of conversions attributed to an ad", "The causal effect of showing an item — the difference in conversion probability between showing and not showing, measured via randomized holdouts", "The click-through rate divided by the impression count", "The ratio of treated conversions to control conversions"], "correct": 1, "explanation": "Incrementality measures the causal effect: P(convert|shown) - P(convert|not shown). It answers ’’would the user have converted anyway?’’’ The gold standard is a randomized holdout: show the ad to 90% of users, hide from 10%, compare conversion rates. The difference is the incremental effect."}, {"question": "What is the cold-start feedback loop?", "options": ["When new users don’’t engage with the product", "When the model only learns about items it shows, and only shows items it already knows about — new items never get data", "When the model overfits to early user interactions", "When exploration causes the model to degrade over time"], "correct": 1, "explanation": "The cold-start feedback loop occurs because the model can only learn from items it shows. If it never shows a new item (because it has no data on it), it can never learn whether that item is good. Deliberate exploration breaks this loop by giving new items occasional impressions."}]'></div>

<div class="flashcard-deck" data-deck-id="bandits-and-exploration" data-cards='[{"front": "Why does position bias matter for training ranking models?", "back": "Position bias confounds item quality with position effects. Items at position 1 get clicks regardless of relevance, so the model learns to exploit position rather than true quality."}, {"front": "What is the doubly robust estimator and why is it preferred?", "back": "It combines a reward model (Direct Method) with IPS reweighting. It is consistent if either the reward model or the propensity model is correct, making it more robust than either method alone."}, {"front": "Why must propensities be logged alongside rewards?", "back": "Without propensities, IPS weights for off-policy evaluation cannot be computed. This is a one-way door because propensities cannot be retroactively added to historical data."}, {"front": "What is the exploration budget and how is it allocated?", "back": "The exploration budget controls what fraction of traffic is used for exploration. Budget is allocated inversely proportional to confidence: exploration_rate proportional to 1/sqrt(N_i + 1) for item i."}, {"front": "How is incrementality measured for ads and recommendations?", "back": "Incremental effect = P(convert | shown) - P(convert | not shown). Gold standard is randomized holdout (90% treatment, 10% control). Ghost ads reserve the slot showing a placeholder."}, {"front": "What is the difference between random and intelligent exploration?", "back": "Random exploration (epsilon-greedy) is unstructured. Intelligent exploration (UCB, Thompson Sampling) targets uncertainty, exploring items with least confidence for more efficient learning per impression."}, {"front": "What data must be logged per impression for off-policy evaluation?", "back": "Request ID, user features, candidate items, model scores, shown item, propensity (probability of showing), position, user action, and reward value."}]'></div>
