---
title: "LLM-as-Judge"
tags:
  - nlp
  - evaluation
  - llm-evaluation
  - "difficulty: advanced"
last_reviewed: 2026-07
---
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

```text
Rate the following response on a scale of 1-5 for helpfulness, accuracy, and clarity.
[Query] ...
[Response] ...
```

Output: "Helpfulness: 4, Accuracy: 5, Clarity: 4"

**Pairwise comparison**: Choose between two outputs (A vs B) or declare a tie.

```text
Given the following query, which response is better?
[Query] ...
[Response A] ...
[Response B] ...
```

Output: "Response A is better because ..."

**Reference-guided**: Compare output against a gold standard.

```text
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

Win rate counts how often a response is preferred, with ties contributing half a win.

$$W_A = \frac{\text{count}(A \text{ wins}) + 0.5 \cdot \text{count}(\text{tie})}{\text{count}(\text{total comparisons})}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to count how often model A wins head-to-head, giving ties half credit. Each comparison produces one win, one loss, or a tie. Ties count as 0.5 wins for both sides, so a perfect record (all wins) gives **W_A = 1** and all losses gives **W_A = 0**. Dividing by **count(total comparisons)** normalizes the score to [0, 1], making it easy to compare models across different evaluation runs with different numbers of comparisons.

This gives a clean 0-to-1 score representing how often model A beats model B in head-to-head comparisons.

**Inter-annotator agreement (Cohen's $\kappa$ for reliability):**

Cohen's $\kappa$ measures agreement between two judges, correcting for the agreement that would happen by chance alone.

$$\kappa = \frac{P_o - P_e}{1 - P_e}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to measure agreement above what random chance would produce. **P_o** is how often two judges actually agreed on the same verdict. **P_e** is how often they would agree if both randomly assigned verdicts based on their individual label frequencies. The formula **(P_o − P_e) / (1 − P_e)** removes baseline luck: when **P_o = P_e** (no better than chance), **κ = 0**; when **P_o = 1** (perfect agreement), **κ = 1**. A **κ > 0.6** indicates substantial agreement, meaning the LLM judge's scores are trustworthy enough to use at scale.

where $P_o$ is observed agreement and $P_e$ is expected agreement by chance. A $\kappa$ above 0.6 indicates substantial agreement and trustworthy LLM judgments.

**Position-debiased win rate:**

This debiasing technique averages win rates across both orderings to cancel out position preference bias.

$$W_A^{\text{debiased}} = \frac{1}{2}\left(W_{A,\text{first}} + W_{A,\text{second}}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to cancel position bias by running each comparison in both orders and averaging. If the judge systematically prefers whatever response appears first, **W_{A,first}** will be inflated by that bias when A goes first, and **W_{A,second}** will be deflated by roughly the same amount when A goes second. Averaging the two — **(W_{A,first} + W_{A,second}) / 2** — makes those errors cancel, leaving only the judge's genuine preference for A's content rather than A's screen position.

where $W_{A,\text{first}}$ is the win rate when A is shown first. Running comparisons in both orders and averaging eliminates the systematic position bias.

**Correlation with human judgment (Spearman $\rho$):**

Spearman's rank correlation measures how well the LLM judge's rankings agree with human rankings, based on rank differences.

$$\rho = 1 - \frac{6\sum d_i^2}{n(n^2-1)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to measure how closely the LLM judge's rankings match human rankings, using rank differences. For each item **i**, **d_i** is the difference between the LLM's rank and the human's rank — large **d_i** means those two rankings strongly disagree on that item. Summing **6 Σ dᵢ²** and dividing by **n(n² − 1)** normalizes the total disagreement for a list of **n** items. Subtracting from 1 flips it to agreement: **ρ = 1** means perfect rank agreement, **ρ = 0** means no correlation at all, and **ρ > 0.8** means the LLM judge reliably reproduces human preference orderings.

where $d_i$ is the rank difference between LLM and human ratings for item $i$. A $\rho$ above 0.8 means the LLM judge reliably reproduces human preference orderings.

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

1. **"Can the judge be the same model as the one being evaluated?"**

   This introduces self-preference bias. The judge should be from a different model family when possible. If you must use the same model, be aware that it may over-rate its own style.

2. **"How do you validate the judge?"**

   Compute agreement with human ratings on a labeled subset (typically 100-200 examples). Use Cohen's $\kappa$ or Spearman correlation. If agreement is low ($\kappa < 0.4$), refine the rubric or switch judges.

3. **"Is LLM-as-Judge adversarially robust?"**

   No. Models can learn to game the judge by including format patterns (bullet points, bold text, confident tone) that trigger high scores without actual quality. Adversarial evaluation of the judge itself is an open research problem.

4. **"What about cost?"**

   A single judge call costs $0.01-$0.10 depending on model and length. For large-scale evaluation, use a smaller judge model for filtering and reserve expensive judges for borderline cases. Alternatively, distill judge decisions into a cheaper scoring model.

5. **"How does this compare to reward models?"**

   Reward models (RLHF) are trained pointwise scorers optimized for a specific preference dataset. LLM-as-Judge is a general-purpose evaluator that requires no training. Reward models are faster and cheaper at inference but less flexible and domain-specific.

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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is pairwise comparison more reliable than pointwise scoring in LLM-as-Judge?", "options": ["Pairwise comparison requires fewer API calls", "Humans (and LLMs) agree more on which of two responses is better than on assigning absolute scores on a Likert scale — relative judgments are easier than absolute ones", "Pairwise comparison is faster to compute", "Pointwise scoring cannot handle long responses"], "correct": 1, "explanation": "Relative comparison (A vs B) is a simpler cognitive task than absolute assessment (rate A on 1-5). Humans show higher inter-annotator agreement on pairwise comparisons, and LLM judges show more consistent results. This is why Chatbot Arena and many evaluation frameworks use pairwise comparison as the primary evaluation mode."}, {"question": "What is position bias in LLM-as-Judge, and how do you mitigate it?", "options": ["Position bias is when the judge prefers responses that appear in a specific position (first or second); mitigate by running each comparison twice with positions swapped and averaging the results", "Position bias is when the judge prefers shorter responses over longer ones", "Position bias only affects pointwise scoring, not pairwise comparison", "Position bias is eliminated by using temperature=0"], "correct": 1, "explanation": "Position bias is the judge&#39;s tendency to prefer the response presented in a particular position (often first, sometimes second depending on the model). The standard mitigation is position swapping: run each comparison in both orderings (A first, then B first) and average the results. This cancels out the systematic bias."}, {"question": "Why should the judge model be from a different model family than the model being evaluated?", "options": ["To reduce API costs by using a cheaper model", "To avoid self-preference bias — models tend to rate their own outputs (or outputs from the same family) higher, skewing results", "To ensure the judge has not seen the evaluation data during training", "Different model families have better calibration for scoring"], "correct": 1, "explanation": "Self-preference bias is a well-documented phenomenon where models tend to rate outputs from the same model family more favorably. Using a judge from a different family (e.g., Claude to judge GPT outputs, or vice versa) reduces this bias and produces more objective evaluations."}, {"question": "What is the primary advantage of LLM-as-Judge over BLEU/ROUGE metrics?", "options": ["LLM-as-Judge is cheaper and faster than BLEU/ROUGE", "LLM-as-Judge evaluates semantic quality, coherence, and factual accuracy without requiring exact-match reference answers, while BLEU/ROUGE only measure surface n-gram overlap", "LLM-as-Judge is deterministic and reproducible", "LLM-as-Judge works for all languages while BLEU/ROUGE only work for English"], "correct": 1, "explanation": "BLEU/ROUGE measure surface-level n-gram overlap with reference answers, which fails for open-ended tasks where multiple valid responses exist. LLM-as-Judge evaluates semantic meaning, coherence, and quality — it can assess whether a response is good even if it uses completely different wording from any reference. The tradeoff is that LLM-as-Judge is stochastic and more expensive."}, {"question": "How do you validate that an LLM judge is trustworthy?", "options": ["Trust the judge&#39;s self-reported confidence scores", "Compute agreement with human ratings on a labeled subset using metrics like Cohen&#39;s kappa or Spearman correlation — if agreement is low, refine the rubric or switch judges", "Use the judge to evaluate its own outputs for consistency", "Run the judge on synthetic test cases with known answers"], "correct": 1, "explanation": "The gold standard for judge validation is measuring agreement with human preferences on a human-labeled subset (typically 100-200 examples). Cohen&#39;s kappa measures inter-rater agreement; Spearman correlation measures ranking consistency. If agreement is low (kappa < 0.4), the rubric needs refinement or a different judge model should be used. This calibration step is essential before trusting automated judgments at scale."}]'></div>

<div class="flashcard-deck" data-deck-id="llm-as-judge" data-cards='[{"front": "Why is pairwise comparison more reliable than pointwise scoring in LLM-as-Judge?", "back": "Relative comparison (A vs B) is a simpler cognitive task. Humans and LLMs agree more on which response is better than on absolute Likert scale scores."}, {"front": "What is position bias in LLM-as-Judge and how do you mitigate it?", "back": "The judge prefers responses in a particular position (first or second). Mitigate by running each comparison twice with positions swapped and averaging."}, {"front": "Why should the judge model be from a different family than the evaluated model?", "back": "To avoid self-preference bias - models tend to rate their own outputs or same-family outputs higher, skewing results."}, {"front": "What is the primary advantage of LLM-as-Judge over BLEU/ROUGE?", "back": "LLM-as-Judge evaluates semantic quality, coherence, and factual accuracy without requiring exact-match references. BLEU/ROUGE only measure surface n-gram overlap."}, {"front": "How do you validate an LLM judge is trustworthy?", "back": "Compute agreement with human ratings on a labeled subset using Cohen kappa or Spearman correlation. If kappa < 0.4, refine rubric or switch judge."}, {"front": "What is the tradeoff of using LLM-as-Judge?", "back": "LLM-as-Judge evaluates semantic quality better than BLEU/ROUGE but is stochastic, more expensive, and can have biases that require careful validation."}]'></div>

