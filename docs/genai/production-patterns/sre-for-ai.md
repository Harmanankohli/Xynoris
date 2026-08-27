---
title: "SRE for AI"
tags:
  - production-patterns
  - serving
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# SRE for AI

SRE practices for LLM APIs, chaos engineering, load testing, and reliability patterns for AI serving infrastructure.

## TL;DR

SRE for AI extends traditional site reliability engineering with AI-specific signals and failure modes. The key SLOs are **latency** (TTFT, TBT, end-to-end), **throughput** (tokens/sec, requests/sec), **quality** (output correctness, hallucination rate), and **cost** (cost per request, budget burn rate). The hard problems are non-binary failure detection (a model that returns plausible-sounding wrong answers is worse than one that crashes), load testing that mirrors real prompt distributions, and chaos experiments that surface model-level degradations before they hit users. Treat your LLM API as a critical production service — the same rigor that applies to databases and payment systems applies here.

## Intuition

Traditional SRE monitors a server like a vending machine: it either dispenses the product or it doesn't. The error is binary. AI SRE is like monitoring a pharmacist: they might hand you the right medication, the wrong medication, or a note saying "I can't help with that" — and all three look the same from outside. The "wrong medication" case (hallucination, toxic content, biased output) is the most dangerous because it looks successful but causes harm.

The SRE toolkit expands from "is it up?" and "is it fast?" to include "is it correct?", "is it safe?", and "is it getting worse over time?" Reliability for AI means ensuring not just availability but also quality within acceptable bounds.

## How It Works

### AI-Specific SLOs vs Traditional SLOs

| SLO | Traditional | AI-Specific |
|---|---|---|
| Availability | Server responds (200 OK) | Server responds AND output is valid (parsable JSON, non-empty, within token limit) |
| Latency | P99 response time | P99 TTFT + TBT separately tracked |
| Error rate | 5xx / 4xx responses | Includes quality failures (hallucination detection, refusals, safety violations) |
| Freshness | Data staleness in seconds | Model version age, prompt template drift, knowledge cutoff |
| Capacity | Requests per second | Tokens per second, KV cache utilization |
| Correctness | Assertion-based (pass/fail) | LLM-as-judge scores, embedding distance to reference, human eval sampling |

### The Four Golden Signals for AI

**Latency** — Track TTFT (time to first token) and TBT (time between tokens) separately. A model with low TTFT but high TBT feels slow for long generations. Alert on P95 TTFT > 1s and P95 TBT > 100ms.

**Traffic** — Measure requests/sec AND tokens/sec (input and output). A traffic spike of 10 RPS of 100-token prompts is very different from 10 RPS of 32K-token prompts. Token-based traffic measurement catches this.

**Errors** — Classify errors into three categories:
1. **Infrastructure errors**: 500s, timeouts, connection failures (binary, easy to detect)
2. **Content errors**: Hallucinations, toxic output, incorrect answers (non-binary, need LLM-as-judge)
3. **Safety errors**: Refusals on allowable content, leaked PII, policy violations (need guardrails)

**Saturation** — GPU memory utilization (KV cache consumption), GPU compute utilization (SM occupancy), queue depth. When saturation exceeds 80%, latency starts degrading non-linearly.

### Load Testing for LLM Servers

Standard HTTP load testing tools (wrk, hey) don't capture LLM-specific behaviors. You need to:

1. **Use realistic prompt distributions** — Not all prompts are equally expensive. A 32K-token prompt consumes 100x more compute than a 50-token prompt. Your load test must mirror production prompt length distributions (typically Zipfian).
2. **Model streaming behavior** — Load test with Server-Sent Events (SSE) to measure TTFT separately from total time.
3. **Measure KV cache pressure** — Long generation lengths consume more KV cache. If your load test uses short generations, you won't see OOMs that happen in production.

```mermaid
graph TD
    A[Load Test Config] --> B[Prompt Distribution Sampler]
    B --> C[Concurrent Request Generator]
    C --> D[LLM Server Under Test]
    D --> E[Response Collector]
    E --> F[TTFT Distribution]
    E --> G[TBT Distribution]
    E --> H[Error Classification]
    E --> I[Throughput Measurement]
    F --> J{SLOs Met?}
    G --> J
    H --> J
    I --> J
    J -->|Yes| K[Pass]
    J -->|No| L[Fail - Investigate]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Chaos Engineering for AI

Chaos experiments for AI serving test resilience beyond "kill a pod":

| Experiment | What it tests | Expected system behavior |
|---|---|---|
| Provider failure | Gateway failover to backup provider | Fallback within 5s, no user-facing error |
| Latency injection on one provider | Client-side timeout handling | Automatic retry on alternative provider with exponential backoff |
| Model degradation (add noise to logits) | Quality monitoring detection | Quality score drops below threshold, alert fires, traffic shifts |
| KV cache eviction | Graceful handling of memory pressure | Scheduler preempts oldest requests instead of crashing |
| Rate limit simulation | Backpressure and queue behavior | Queue depth grows, new requests get 429 with Retry-After |
| GPU memory contention | Scheduler fairness under memory pressure | No request starves unfairly, OOM prevented by admission control |

### Incident Response for LLM Deployments

LLM incidents have unique characteristics:

1. **Slow burn**: A model may degrade gradually over days (data drift, prompt drift) rather than failing suddenly. Monitor quality trends, not just threshold alerts.
2. **Silent failures**: The most dangerous failure is a model that returns plausible-sounding wrong answers. Users may not notice but trust erodes over time.
3. **Blameless root cause**: A quality regression may be caused by the training data, the base model update, the prompt template, the retrieval system, or the user's input changing. The incident response must trace the full chain.
4. **Rollback complexity**: Unlike a microservice rollback (swap deployment), model rollback requires downloading different weights. Maintain blue-green model deployments with pre-warmed replicas.

## Key Equations

**SLO burn rate alerting** — Adapted from Google SRE:

$$B = \frac{E_{window}}{SLO_{\text{error budget}} \times \text{window duration}}$$


| Symbol | Meaning |
|---|---|
| $B$ | burn rate (1.0 = consuming budget exactly at SLO rate) |
| $E_{window}$ | actual error rate in the window |
| $SLO_{\text{error budget}}$ | allowed error rate (e.g., 0.001 for 99.9% SLO) |

**Mini-example:** 99.9% SLO means 0.1% error budget. If your actual error rate is 0.5% over 1 hour, burn rate = 0.005 / (0.001 × 1) = 5.0. Alert if burn rate > 2.0 for > 30 minutes.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you have a cookie jar with 100 cookies for the month (your error budget). You're allowed to drop 1 cookie per month (99.9% SLO). If you drop 5 cookies in one day, you're eating through your budget way too fast — that's a burn rate of 5. You need to know this early so you can figure out what's wrong before all 100 cookies are gone. The burn rate alert is the alarm that goes "hey, we're dropping cookies much faster than we planned!"

**Capacity planning for LLM serving**:

$$N_{\text{GPUs}} = \frac{\text{Peak RPS} \times \text{avg tokens per request}}{\text{Max throughput per GPU} \times \text{utilization target}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


**Mini-example:** Peak 100 RPS, avg 500 tokens/request, each H100 handles 2000 tok/s for your model, target 70% utilization: N = (100 × 500) / (2000 × 0.7) = 35.7 → 36 GPUs.

## Code Implementation

### Load Testing with LLM-Specific Metrics

```python
import asyncio
import time
import random
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class LoadTestResult:
    ttft_values: list[float] = field(default_factory=list)
    tbt_values: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    throughput_tokens: list[float] = field(default_factory=list)
    total_duration: float = 0.0

class LLMLoadTester:
    def __init__(self, target_url: str, concurrency: int = 16):
        self.target_url = target_url
        self.concurrency = concurrency
        self.semaphore = asyncio.Semaphore(concurrency)

    async def simulate_request(self, prompt_len: int, gen_len: int) -> dict:
        """Simulate an LLM API call (no real network)."""
        async with self.semaphore:
            start = time.time()

            # Simulate prefill (TTFT scales with prompt length)
            prefill_time = prompt_len * 0.0005 + random.gauss(0.1, 0.02)
            await asyncio.sleep(max(0, prefill_time))
            ttft = time.time() - start

            # Simulate decode (TBT per token)
            tbt_values = []
            for _ in range(gen_len):
                tbt = 0.02 + random.gauss(0.005, 0.002)
                tbt = max(tbt, 0.005)
                await asyncio.sleep(tbt)
                tbt_values.append(tbt)

            total = time.time() - start
            throughput = gen_len / total

            return {
                "ttft": ttft,
                "tbt_values": tbt_values,
                "throughput": throughput,
                "total": total,
            }

    async def run_load_test(self, num_requests: int = 100,
                            prompt_range: tuple = (50, 4000),
                            gen_range: tuple = (10, 1024)) -> LoadTestResult:
        """Run load test with realistic prompt/gen length distribution."""
        # Zipfian-like distribution: mostly short, some very long
        def sample_zipf(min_v: int, max_v: int) -> int:
            # Simple Zipf-like: 80% short (< 20th percentile), 20% long
            if random.random() < 0.8:
                return random.randint(min_v, min_v + (max_v - min_v) // 5)
            return random.randint(min_v + (max_v - min_v) // 5, max_v)

        result = LoadTestResult()
        tasks = []
        for _ in range(num_requests):
            prompt_len = sample_zipf(prompt_range[0], prompt_range[1])
            gen_len = sample_zipf(gen_range[0], gen_range[1])
            tasks.append(self.simulate_request(prompt_len, gen_len))

        start = time.time()
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        result.total_duration = time.time() - start

        for r in responses:
            if isinstance(r, Exception):
                result.errors.append(str(r))
                continue
            result.ttft_values.append(r["ttft"])
            result.tbt_values.extend(r["tbt_values"])
            result.throughput_tokens.append(r["throughput"])

        return result

    def print_report(self, result: LoadTestResult):
        """Print a human-readable load test report."""
        if not result.ttft_values:
            print("All requests failed!")
            return

        def percentile(values, p):
            sorted_v = sorted(values)
            idx = int(len(sorted_v) * p / 100)
            return sorted_v[min(idx, len(sorted_v) - 1)]

        all_tbt = result.tbt_values if result.tbt_values else [0]

        print("=" * 50)
        print("LLM Load Test Report")
        print("=" * 50)
        print(f"Total requests: {len(result.ttft_values) + len(result.errors)}")
        print(f"Successful: {len(result.ttft_values)}")
        print(f"Failed: {len(result.errors)}")
        print(f"Duration: {result.total_duration:.1f}s")
        print(f"Avg throughput: {sum(result.throughput_tokens):.0f} tok/s")
        print()
        print("TTFT (seconds):")
        print(f"  P50: {percentile(result.ttft_values, 50):.3f}")
        print(f"  P95: {percentile(result.ttft_values, 95):.3f}")
        print(f"  P99: {percentile(result.ttft_values, 99):.3f}")
        print(f"  Max: {max(result.ttft_values):.3f}")
        print()
        print("TBT (seconds):")
        print(f"  P50: {percentile(all_tbt, 50):.4f}")
        print(f"  P95: {percentile(all_tbt, 95):.4f}")
        print(f"  Max: {max(all_tbt):.4f}")

# Demo
async def demo_load_test():
    tester = LLMLoadTester("http://llm-server:8000", concurrency=32)
    result = await tester.run_load_test(num_requests=50)
    tester.print_report(result)

asyncio.run(demo_load_test())
```

### SLO Burn Rate Alert Implementation

```python
import time
from collections import deque

class SLOBurnRateAlert:
    def __init__(self, slo_target: float = 0.999, window_seconds: int = 300):
        self.slo_target = slo_target
        self.error_budget = 1 - slo_target
        self.window = deque()  # (timestamp, is_error)
        self.window_seconds = window_seconds

    def record_request(self, is_error: bool):
        now = time.time()
        self.window.append((now, is_error))
        # Remove old entries
        while self.window and now - self.window[0][0] > self.window_seconds:
            self.window.popleft()

    def burn_rate(self) -> float:
        if not self.window:
            return 0.0
        total = len(self.window)
        errors = sum(1 for _, e in self.window if e)
        actual_error_rate = errors / total
        return actual_error_rate / self.error_budget

    def check_alert(self, threshold: float = 2.0) -> str | None:
        rate = self.burn_rate()
        if rate > threshold:
            return f"🚨 High burn rate: {rate:.1f}x (threshold: {threshold}x)"
        return None

# Demo
alerter = SLOBurnRateAlert(slo_target=0.999, window_seconds=60)
print("Simulating traffic with occasional errors...")
for i in range(100):
    is_error = i > 70 and i % 3 == 0  # Spike errors after request 70
    alerter.record_request(is_error)
    alert = alerter.check_alert(threshold=2.0)
    if alert:
        print(f"Request {i+1}: {alert}")
    if i % 20 == 0:
        print(f"Request {i+1}: burn rate = {alerter.burn_rate():.2f}x")
```

## Interview Angle

SRE for AI interviews test your ability to apply production engineering rigor to the unique challenges of LLM serving.

!!! info "What Interviewers Want to Hear"
    - **Non-binary reliability** — LLM reliability isn't just up/down. Quality degradation is the hardest failure mode to detect. Propose automated quality monitoring (LLM-as-judge, embedding similarity).
    - **Load testing realism** — You can't use standard HTTP load testing. Prompt length distributions, streaming response handling, and KV cache pressure must all be modeled.
    - **Chaos engineering for AI** — Beyond killing pods. Inject model-level failures (noise, drift, bias) and test the monitoring system's ability to detect them.
    - **SLO design for AI** — Traditional latency SLOs need expansion: separate SLOs for TTFT and TBT, and a quality SLO (e.g., "99.9% of outputs score above 0.8 on correctness metric").

**Common question phrasings:**

- "Design the SRE framework for a production LLM API serving 100K requests/day."
- "How would you load test an LLM serving system to ensure it handles production traffic?"
- "What chaos experiments would you run on an LLM serving platform?"
- "How do you detect a model that has silently degraded over time?"
- "Design an incident response process for a hallucination outbreak."
- "How would you set SLOs, SLIs, and error budgets for an LLM API?"

## Common Follow-Up Questions

- **Q: How do you measure output quality at scale?**
  A: Multi-layered approach: (1) Automated LLM-as-judge on a sampled subset (10% of traffic), (2) Embedding similarity to reference outputs for known query types, (3) Human evaluation on a stratified sample (e.g., 1000 responses/day), (4) User feedback signals (thumbs up/down, copy/paste rate, follow-up rate).

- **Q: What's the difference between latency SLOs for streaming vs. non-streaming?**
  A: Non-streaming has one latency metric (total response time). Streaming needs two: TTFT (how fast the first token arrives) and TBT (how fast subsequent tokens arrive). A model with fast TTFT but slow TBT feels bad. Set separate SLOs: TTFT P95 < 500ms, TBT P95 < 50ms.

- **Q: How do you handle the "slow burn" of model degradation?**
  A: Track trends, not thresholds. A quality score of 0.85 that was 0.90 last week is a regression even if 0.85 is above the alert threshold. Use moving averages and week-over-week comparisons. Degradation detection should fire at 5% relative drop, not just absolute thresholds.

- **Q: What's the biggest LLM-specific incident you've seen?**
  A: Common patterns: (1) A model fine-tune breaks formatting instructions but generates grammatically correct text — looks fine superficially but breaks downstream parsers. (2) A prompt template change accidentally removes a safety instruction, causing a spike in toxic outputs that was only detected when users complained. (3) A model update improves benchmark scores but changes the output distribution slightly, breaking a downstream classifier that was tuned to the old distribution.

- **Q: How do you run a postmortem for an LLM quality incident?**
  A: Freeze the model version and prompt template. Replay the incident traffic against the frozen model to reproduce. Check: was it the model, the prompt, the retrieval context, or the user input? Investigate the full chain. The mitigation may be a model update, a prompt fix, or a guardrail addition.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using the same SLOs for LLM APIs as for traditional APIs. A 200 OK response with hallucinated content is a failure for AI SRE but success for traditional monitoring. You need content-aware SLOs.
    - **Mistake:** Load testing with uniform-length prompts. Production prompt distributions are Zipfian (80% short, 20% long). Uniform-length tests underestimate KV cache pressure and overestimate throughput.
    - **Mistake:** Only testing with the happy path (high quality, deterministic). Chaos experiments must include model degradation scenarios — what happens when the model starts producing toxic, biased, or nonsensical outputs?
    - **Mistake:** Treating quality monitoring as optional. If you're not measuring output quality, you're running a degraded service without knowing it. Quality monitoring is as important as latency monitoring.
    - **Mistake:** Alerting only on absolute thresholds for quality scores. A score that drops from 0.95 to 0.85 over a week is a slow-burn incident that absolute threshold alerts will miss. Trend-based alerts catch this.

## Connections

- **[Deployment Strategies](deployment-strategies.md)**: Progressive rollouts use SRE-defined gates and metrics. SRE defines the thresholds; deployment automation enforces them.
- **[LLM Observability](llm-observability.md)**: The data source for SLOs, SLIs, and error budgets. Without observability, SRE is flying blind.
- **[AI Gateways](ai-gateways.md)**: The gateway implements provider failover (reliability), rate limiting (saturation control), and cost tracking (budget management).
- **[Cold Start Mitigation](../inference-optimization/cold-start-mitigation.md)**: Cold starts are a common SLO violation source. Warm pools and model preloading are SRE mitigations.
- **[FinOps for LLMs](finops-llms.md)**: Error budgets have a cost dimension. A model that exhausts its error budget is wasting money on bad outputs.

## Knowledge Check

<div class="quiz" data-questions='[
  {"question": "Why do traditional SLOs (availability, latency, error rate) need extension for LLM APIs?", "options": ["They don&#39;t — traditional SLOs work perfectly for LLMs", "Because LLM outputs are non-deterministic and quality failures (hallucinations, toxic content) look like successful requests to traditional monitoring but are failures for the user", "Because LLM APIs have lower traffic than traditional APIs", "Because LLMs only run on GPU, not CPU"], "correct": 1, "explanation": "A hallucination returns a 200 OK with plausible-sounding text. Traditional monitoring sees this as success. AI SRE needs content-aware SLOs that measure output quality, not just response codes. The most dangerous AI failures look successful to standard monitoring but erode user trust."},
  {"question": "What makes LLM load testing different from standard HTTP load testing?", "options": ["LLM load testing uses the same tools but with smaller request volumes", "LLM load testing must model realistic prompt length distributions (Zipfian), measure TTFT/TBT separately via streaming, and account for KV cache pressure — standard load testing tools miss all three", "There is no difference — use wrk or hey with any endpoint", "LLM load testing only needs to test at temperature=0 for determinism"], "correct": 1, "explanation": "Three key differences: (1) Prompt lengths follow a Zipfian distribution — uniform-length tests miss KV cache pressure from long prompts; (2) Streaming requires measuring TTFT and TBT separately, which standard tools don&#39;t support; (3) KV cache consumption grows with generation length, so load tests must use realistic generation lengths to surface OOM conditions."},
  {"question": "What is a &#39;slow burn&#39; incident in LLM serving?", "options": ["A GPU overheating incident that gradually degrades performance", "A gradual degradation in output quality (e.g., quality score dropping from 0.95 to 0.85 over weeks) caused by data drift, prompt drift, or model distribution shift — it&#39;s hard to detect because no single request fails", "A gradual increase in latency due to memory fragmentation", "A slow memory leak in the serving process"], "correct": 1, "explanation": "Slow burn incidents are the most dangerous LLM failure mode. The model doesn&#39;t crash — it just gets gradually worse. Users may not even notice day-to-day, but over weeks the output quality erodes significantly. Trend-based alerts (week-over-week comparison, moving averages) catch this where threshold-based alerts miss it entirely."},
  {"question": "What chaos experiment specifically tests an LLM serving system&#39;s ability to handle quality degradation?", "options": ["Killing a random GPU pod", "Injecting noise into the model logits to simulate quality degradation and verifying that the quality monitoring system detects it and triggers appropriate alerts", "DNS failure simulation", "Network latency injection"], "correct": 1, "explanation": "The most important chaos experiment for AI is injecting model-level failures that don&#39;t crash the system but degrade output quality. Add noise to logits, swap model weights with a degraded version, or corrupt the prompt template. The system should detect this via quality monitoring (LLM-as-judge scores dropping) and trigger alerts or traffic shifting — not just return bad answers silently."},
  {"question": "What is the correct multi-layered approach to LLM output quality monitoring at scale?", "options": ["Only use human evaluation on every response", "Layer 1: LLM-as-judge on a sampled subset (10%); Layer 2: Embedding similarity to reference outputs; Layer 3: Human evaluation on stratified sample; Layer 4: User feedback signals (thumbs, copy rate)", "Only use automated metrics like BLEU and ROUGE", "Monitor only latency — if the server responds fast, quality must be good"], "correct": 1, "explanation": "No single quality monitoring approach scales well enough. LLM-as-judge is fast but imperfect, so sample it across traffic (10%). Embedding similarity works for known query types. Human evaluation catches what automated systems miss (use on a stratified sample). User behavior signals (thumbs down, copy/paste rate, follow-up rate) provide implicit feedback. Together, these four layers cover each others&#39; blind spots."}
]'></div>

<div class="flashcard-deck" data-deck-id="sre-for-ai" data-cards='[
  {"front": "What are the four golden signals for AI SRE?", "back": "Latency (TTFT + TBT), Traffic (tokens/sec), Errors (infrastructure + content + safety), Saturation (GPU memory, compute, queue depth)."},
  {"front": "Why do traditional SLOs fail for LLMs?", "back": "A 200 OK with hallucinated content looks like success to traditional monitoring but is a failure for AI. Content-aware SLOs are required."},
  {"front": "How does LLM load testing differ from standard load testing?", "back": "Must use Zipfian prompt distributions, measure TTFT/TBT via streaming, and model KV cache pressure from generation lengths."},
  {"front": "What is the most important chaos experiment for AI?", "back": "Model-level quality degradation injection (noise in logits, weight corruption) — testing that quality monitoring detects silent failures."},
  {"front": "What is a slow burn incident?", "back": "Gradual quality degradation over days/weeks caused by drift. Trend-based (not threshold) alerts catch it."}
]'></div>

## References

- [Site Reliability Engineering](https://sre.google/books/) — Google SRE books
- [The Four Golden Signals](https://sre.google/sre-book/monitoring-distributed-systems/) — Google SRE
- [Chaos Engineering for AI Systems](https://principlesofchaos.org/) — Principles of Chaos Engineering
- [LLM SRE at Scale](https://www.anthropic.com/research/reliability) — Anthropic
- [Everybody Gets to Be an SRE](https://huyenchip.com/2024/07/25/genai-platform.html) — Chip Huyen

