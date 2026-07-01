# LLM-as-Judge

## TL;DR

LLM-as-Judge uses a large language model (typically GPT-4-class) to evaluate outputs from other models. Instead of computing n-gram overlap or training a separate scoring model, you prompt a capable LLM to rate, rank, or critique generated text. It correlates better with human judgment than BLEU/ROUGE but introduces biases like position preference, verbosity bias, and self-preference.

## Intuition

Imagine hiring an expert editor to grade student essays instead of using a word-matching rubric. The editor understands meaning, nuance, and quality — but might unconsciously prefer longer essays, favor certain writing styles, or be biased toward their own writing patterns.

LLM-as-Judge is the same tradeoff: dramatically more capable of evaluating quality than surface metrics, but with its own systematic biases that you must understand and mitigate.

## How It Works

### Basic Setup

1. **Choose a judge model**: A strong model (GPT-4, Claude, etc.) that is not the model being evaluated. The judge should be strictly more capable than the system under test.

2. **Design the evaluation prompt**: Include the task description, evaluation criteria (rubric), the input/query, and one or more outputs to evaluate.

3. **Parse the judgment**: Extract a score, ranking, or structured critique from the judge's response.

### Evaluation Modes

**Pointwise scoring**: Rate a single output on a Likert scale.

```
Rate the following response on a scale of 1-5 for helpfulness, accuracy, and clarity.
[Query] ...
[Response] ...
```

Output: "Helpfulness: 4, Accuracy: 5, Clarity: 4"

**Pairwise comparison**: Choose between two outputs (A vs B) or declare a tie.

```
Given the following query, which response is better?
[Query] ...
[Response A] ...
[Response B] ...
```

Output: "Response A is better because ..."

**Reference-guided**: Compare output against a gold standard.

```
Given the reference answer, rate how well the candidate response covers the key points.
[Query] ...
[Reference] ...
[Candidate] ...
```

### Key Biases to Know

**Position bias**: In pairwise comparisons, judges tend to prefer the response presented first (or second, depending on the model). The fix: run each comparison twice with positions swapped and average the results.

**Verbosity bias**: Longer, more detailed responses are rated higher even when the extra content is low-quality or redundant. The fix: explicitly instruct the judge to penalize verbosity, or control for length.

**Self-preference bias**: Models tend to rate their own outputs higher (or outputs from models of the same family). The fix: use a judge from a different model family than the system under test.

**Limited discrimination on hard cases**: When two outputs are close in quality, the judge may give inconsistent verdicts. The fix: use confidence scores and filter out low-confidence judgments.

**Format bias**: Outputs with nicer formatting (bullet points, headers, bold text) receive higher scores. The fix: normalize formatting before evaluation or instruct the judge to ignore presentation.

### Calibrating the Judge

To improve reliability:

- **Provide a rubric**: Vague instructions ("rate quality") produce noisy results. Specific rubrics ("rate factual accuracy on a 1-5 scale where 3 = mostly correct with minor errors") produce consistent results.
- **Include few-shot examples**: Show the judge 2-3 examples of rated outputs with explanations. This anchors the scale and reduces drift.
- **Chain-of-thought**: Ask the judge to explain its reasoning before giving a score. This forces deliberation and reduces impulsive judgments.
- **Multi-judge aggregation**: Use multiple judges (or the same judge with temperature > 0 sampled multiple times) and take majority vote or average.

### When LLM-as-Judge Works Best

- Evaluating open-ended tasks where reference answers are incomplete (creative writing, open QA, dialogue)
- Comparing two systems in an A/B test (pairwise is more reliable than pointwise)
- Evaluating long-form outputs where BLEU/ROUGE are meaningless
- Tasks requiring reasoning about correctness (code, math, logic)

### When It Fails

- Evaluating factual accuracy (the judge may hallucinate too)
- Domain-specific tasks outside the judge's training data
- Tasks where the ground truth is counterintuitive or adversarial
- When the judge model is not substantially stronger than the evaluated model

## Key Equations

**Win rate (pairwise):**

$$W_A = \frac{\text{count}(A \text{ wins}) + 0.5 \cdot \text{count}(\text{tie})}{\text{count}(\text{total comparisons})}$$

**Inter-annotator agreement (Cohen's $\kappa$ for reliability):**

$$\kappa = \frac{P_o - P_e}{1 - P_e}$$

where $P_o$ is observed agreement and $P_e$ is expected agreement by chance.

**Position-debiased win rate:**

$$W_A^{\text{debiased}} = \frac{1}{2}\left(W_{A,\text{first}} + W_{A,\text{second}}\right)$$

where $W_{A,\text{first}}$ is the win rate when A is shown first.

**Correlation with human judgment (Spearman $\rho$):**

$$\rho = 1 - \frac{6\sum d_i^2}{n(n^2-1)}$$

where $d_i$ is the rank difference between LLM and human ratings for item $i$.

## Code Implementation

```python
import json
from collections import Counter


def pairwise_judge(client, query, response_a, response_b, judge_model="gpt-4"):
    """
    Run position-debiased pairwise comparison.

    Args:
        client: OpenAI-compatible client
        query: the original user query
        response_a, response_b: candidate responses
        judge_model: model to use as judge

    Returns:
        dict with win counts (debiased)
    """
    template = """You are evaluating two responses to the following query.

Query: {query}

Response A:
{response_a}

Response B:
{response_b}

Which response is better? Consider helpfulness, accuracy, and clarity.
First explain your reasoning, then state your verdict as exactly one of:
"A is better", "B is better", or "Tie"."""

    results = []

    # Run both orderings to debias position preference
    for order in [(response_a, response_b, "A", "B"),
                  (response_b, response_a, "B", "A")]:
        resp_1, resp_2, label_1, label_2 = order
        prompt = template.format(
            query=query, response_a=resp_1, response_b=resp_2
        )
        completion = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        verdict = completion.choices[0].message.content
        results.append(_parse_verdict(verdict, label_1, label_2))

    # Aggregate: A wins if it wins in both orders, else tie
    return _aggregate_debiased(results)


def pointwise_scoring(client, query, response, rubric, judge_model="gpt-4"):
    """
    Score a single response on a rubric.

    Args:
        client: OpenAI-compatible client
        query: the original user query
        response: candidate response to score
        rubric: dict mapping criterion names to descriptions
        judge_model: model to use as judge

    Returns:
        dict mapping criterion names to scores
    """
    criteria_text = "\n".join(
        f"- {name}: {desc}" for name, desc in rubric.items()
    )
    prompt = f"""Evaluate the following response on each criterion (1-5 scale).

Query: {query}

Response: {response}

Criteria:
{criteria_text}

For each criterion, provide your score and brief justification.
Then output a JSON object with the scores."""

    completion = client.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"}
    )
    return json.loads(completion.choices[0].message.content)


def _parse_verdict(verdict_text, label_1, label_2):
    """Extract winner from judge response."""
    text = verdict_text.lower()
    if label_1.lower() + " is better" in text:
        return label_1
    elif label_2.lower() + " is better" in text:
        return label_2
    else:
        return "tie"


def _aggregate_debiased(results):
    """Combine two orderings into a debiased result."""
    r1, r2 = results
    if r1 == r2:
        return {"winner": r1, "confidence": "high"}
    else:
        return {"winner": "tie", "confidence": "low"}
```

## Interview Angle

**Common question**: "How would you evaluate a chatbot when you don't have ground truth answers?"

- **Expected answer**: Use LLM-as-Judge with pairwise comparison against a strong baseline. Design a clear rubric (helpfulness, harmlessness, honesty), debias with position swapping, and validate on a human-labeled subset to measure judge-human agreement.
- **Key insight**: Pairwise is more reliable than pointwise. Humans agree more on "which is better" than "how good is this on a 1-5 scale."
- **Bonus points**: Mentioning specific biases (position, verbosity, self-preference) and their mitigations shows you understand the failure modes.

**Common question**: "What's the difference between using BLEU and LLM-as-Judge for summarization?"

- BLEU/ROUGE measure surface overlap with references. LLM-as-Judge evaluates semantic quality, coherence, and factual accuracy without requiring exact-match references.
- BLEU is deterministic and cheap; LLM-as-Judge is stochastic, expensive, and introduces model biases.
- For production, use BLEU/ROUGE for regression testing (fast, cheap) and LLM-as-Judge for quality audits (expensive, thorough).

## Common Follow-Up Questions

1. **"Can the judge be the same model as the one being evaluated?"** — This introduces self-preference bias. The judge should be from a different model family when possible. If you must use the same model, be aware that it may over-rate its own style.

2. **"How do you validate the judge?"** — Compute agreement with human ratings on a labeled subset (typically 100-200 examples). Use Cohen's $\kappa$ or Spearman correlation. If agreement is low ($\kappa < 0.4$), refine the rubric or switch judges.

3. **"Is LLM-as-Judge adversarially robust?"** — No. Models can learn to game the judge by including format patterns (bullet points, bold text, confident tone) that trigger high scores without actual quality. Adversarial evaluation of the judge itself is an open research problem.

4. **"What about cost?"** — A single judge call costs $0.01-$0.10 depending on model and length. For large-scale evaluation, use a smaller judge model for filtering and reserve expensive judges for borderline cases. Alternatively, distill judge decisions into a cheaper scoring model.

5. **"How does this compare to reward models?"** — Reward models (RLHF) are trained pointwise scorers optimized for a specific preference dataset. LLM-as-Judge is a general-purpose evaluator that requires no training. Reward models are faster and cheaper at inference but less flexible and domain-specific.

## Common Mistakes

- **No position debiasing**: Running pairwise comparison in a single order produces systematically biased win rates. Always swap and average.
- **Vague rubrics**: "Rate quality 1-5" produces inconsistent results. Define each scale point explicitly ("3 = factually correct but misses key context").
- **Using the evaluated model as judge**: Self-preference makes this unreliable for comparison but can work for absolute scoring if calibrated.
- **Ignoring temperature**: Temperature 0 gives deterministic but potentially overconfident judgments. Temperature > 0 with multiple samples provides uncertainty estimates.
- **Over-trusting single judgments**: One judge call is a noisy signal. Aggregate over multiple runs or multiple judges for reliability.
- **Not validating against humans**: LLM judges can disagree with human preferences in systematic ways. Always validate on a human-labeled subset before trusting automated judgments at scale.

## Connections

- **RLHF and reward models**: LLM-as-Judge is essentially using a strong model as an implicit reward model. The key difference: RLHF trains a dedicated reward model on preference data; LLM-as-Judge uses the judge's own preferences directly.
- **BLEU / ROUGE**: These are automated reference-based metrics. LLM-as-Judge is reference-free (or reference-guided) and evaluates semantic quality rather than surface overlap.
- **Elo rating**: Pairwise comparisons can be aggregated into Elo ratings (as in Chatbot Arena). This gives a global ranking from many local comparisons.
- **Constitutional AI (CAI)**: Uses an LLM to evaluate and critique its own outputs — a self-judge paradigm. Shares the same biases plus self-preference.
- **Active learning**: LLM-as-Judge can be used to select the most informative examples for human evaluation, focusing human effort on cases where the judge is uncertain.
