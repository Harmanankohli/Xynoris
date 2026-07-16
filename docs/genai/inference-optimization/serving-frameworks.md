---
title: Serving Frameworks
tags: [vLLM, TGI, TensorRT-LLM, SGLang, Ollama, serving, inference, benchmarks]
last_reviewed: 2026-07
---

# Serving Frameworks

The software layer between your model and production traffic — each framework makes different tradeoffs between throughput, latency, ease of use, and hardware support.

## TL;DR

**vLLM** is the open-source standard for high-throughput serving with PagedAttention and continuous batching. **TGI** and **TensorRT-LLM** offer strong production alternatives with different hardware and performance tradeoffs. **SGLang** introduces RadixAttention for prefix caching; **Ollama** is the go-to for local deployment. Key metrics include **throughput**, **TTFT**, and **TBT**. The best framework depends on your hardware, latency requirements, and operational complexity tolerance.

## Intuition

Choosing a serving framework is like choosing a car engine. A turbocharged V8 (TensorRT-LLM) gives maximum horsepower but requires specialized tuning and only works with premium fuel (NVIDIA GPUs). A reliable V6 (vLLM) works great for most highway driving with less tuning. A hybrid (SGLang) optimizes for city driving patterns (repeated prefixes). An electric scooter (Ollama) gets you around the neighborhood cheaply.

The right choice depends on where you're driving (production datacenter vs. local dev), how fast you need to go (throughput vs. latency), and how much maintenance you're willing to do (operational complexity).

## How It Works

### Framework Comparison

<div class="comparison-table" data-rows='[
  {"Feature":"Primary use","vLLM":"Production API","TGI":"Production API","TensorRT-LLM":"Max throughput","SGLang":"Structured gen","Ollama":"Local dev"},
  {"Feature":"Batching","vLLM":"Continuous","TGI":"Continuous","TensorRT-LLM":"Continuous","SGLang":"Continuous","Ollama":"Static"},
  {"Feature":"Attention","vLLM":"PagedAttention","TGI":"Paged","TensorRT-LLM":"Fused kernels","SGLang":"RadixAttention","Ollama":"Standard"},
  {"Feature":"Prefix cache","vLLM":"Automatic","TGI":"Manual","TensorRT-LLM":"Automatic","SGLang":"Radix-tree","Ollama":"Limited"},
  {"Feature":"Quantization","vLLM":"GPTQ, AWQ, FP8","TGI":"GPTQ, AWQ, bitsandbytes","TensorRT-LLM":"FP8, INT8, INT4","SGLang":"GPTQ, AWQ","Ollama":"GGUF"},
  {"Feature":"Speculative decode","vLLM":"Yes","TGI":"Yes","TensorRT-LLM":"Yes","SGLang":"Yes","Ollama":"No"},
  {"Feature":"TP/PP","vLLM":"TP, PP","TGI":"TP","TensorRT-LLM":"TP, PP","SGLang":"TP","Ollama":"No"},
  {"Feature":"OpenAI-compatible","vLLM":"Yes","TGI":"Yes","TensorRT-LLM":"Yes","SGLang":"Yes","Ollama":"Yes"},
  {"Feature":"Hardware","vLLM":"NVIDIA, AMD, CPU","TGI":"NVIDIA, CPU","TensorRT-LLM":"NVIDIA only","SGLang":"NVIDIA, AMD","Ollama":"CPU, GPU"},
  {"Feature":"Setup complexity","vLLM":"Low","TGI":"Medium","TensorRT-LLM":"High","SGLang":"Low","Ollama":"Very low"},
  {"Feature":"License","vLLM":"Apache 2.0","TGI":"Apache 2.0","TensorRT-LLM":"Apache 2.0","SGLang":"Apache 2.0","Ollama":"MIT"}
]'></div>

### vLLM

The de facto open-source LLM serving framework. Key innovations:

- **PagedAttention**: KV cache stored in non-contiguous "pages" (like OS virtual memory), eliminating memory fragmentation. Enables 2-4x more concurrent requests than naive contiguous allocation.
- **Continuous batching**: Iteration-level scheduling (Orca-style) with FCFS or priority-based ordering.
- **Prefix caching**: Automatic detection and reuse of shared prompt prefixes across requests.
- **Speculative decoding**: Use a small draft model to propose tokens, verify with the large model in parallel.

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3-70B-Instruct",
    tensor_parallel_size=4,
    gpu_memory_utilization=0.90,
    max_num_seqs=256,
    enable_prefix_caching=True,
)

params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=512)
outputs = llm.generate(["Explain transformers."], params)
```

### TGI (Text Generation Inference)

Hugging Face's production serving solution:

- **Token streaming**: True streaming with Server-Sent Events (SSE)
- **Quantization**: Native support for GPTQ, AWQ, EETQ, bitsandbytes
- **Custom models**: Supports custom model architectures via trust_remote_code
- **Flash attention**: Integrated FlashAttention 2 for efficient attention
- **Watermarking**: Optional output watermarking for AI-generated text detection

```bash
# Docker deployment
docker run --gpus all -p 8080:80 \
    ghcr.io/huggingface/text-generation-inference:latest \
    --model-id meta-llama/Llama-3-8B-Instruct \
    --quantize gptq \
    --max-input-length 4096 \
    --max-total-tokens 8192
```

### TensorRT-LLM

NVIDIA's high-performance inference engine:

- **Graph optimization**: Fuses multiple operations into single GPU kernels (LayerNorm + residual, QKV projection, etc.)
- **FP8 on H100**: Native FP8 inference with minimal quality loss
- **In-flight batching**: NVIDIA's term for continuous batching with optimized scheduling
- **Custom kernels**: Hand-written CUDA kernels for attention, GEMM, and sampling

```bash
# Build and run TensorRT-LLM engine
python build.py --model_dir ./llama3-70b \
    --dtype float16 \
    --use_gpt_attention_plugin float16 \
    --use_gemm_plugin float16 \
    --output_dir ./trt_engine

python run.py --engine_dir ./trt_engine \
    --max_output_len 512 \
    --batch_size 64
```

### SGLang

A framework optimized for structured generation and complex prompting:

- **RadixAttention**: Radix-tree-based KV cache management for automatic prefix sharing across requests
- **Compressed FSM**: Finite state machine for constrained generation (JSON, regex) with minimal overhead
- **Constrained decoding**: Native JSON schema enforcement without post-processing
- **Frontend language**: Python DSL for composing complex LLM workflows

```python
import sglang as sgl

@sgl.function
def multi_turn(s):
    s += sgl.system("You are a helpful assistant.")
    s += sgl.user("What is the capital of France?")
    s += sgl.assistant(sgl.gen("answer1", max_tokens=256))
    s += sgl.user("What is its population?")
    s += sgl.assistant(sgl.gen("answer2", max_tokens=256))

runtime = sgl.Runtime(model_path="meta-llama/Llama-3-8B-Instruct")
state = multi_turn.run(runtime=runtime)
```

### Ollama

The Docker of local LLM deployment:

- **One-command setup**: `ollama run llama3` downloads and serves the model
- **GGUF native**: Runs quantized models efficiently on CPU and GPU
- **Model registry**: Pull models like Docker images (`ollama pull llama3`)
- **API compatible**: OpenAI-compatible API on `localhost:11434`

Beyond general frameworks, single-model specialist engines exist for specific model families. **Colibri** is a pure-C, zero-dependency engine purpose-built for GLM-5.2-class MoE models. It keeps dense layers in RAM and streams expert weights from NVMe on demand, running 700B+ models on consumer hardware with ~25 GB RAM. See [MoE Offloading & Expert Streaming](moe-inference-offloading.md) for a detailed treatment of the approach.

```bash
ollama run llama3:70b --num-gpu 80
# or via API
curl http://localhost:11434/v1/chat/completions \
  -d '{"model":"llama3","messages":[{"role":"user","content":"Hello"}]}'
```

### Benchmarking Methodology

**Key metrics:**

| Metric | Definition | Target (interactive) | Target (batch) |
|--------|-----------|---------------------|----------------|
| **Throughput** | Output tokens/sec (total) | >1000 tok/s | >10K tok/s |
| **TTFT** | Time to first token | <500ms | <2s |
| **TBT** | Time between tokens | <50ms | <100ms |
| **P99 latency** | 99th percentile end-to-end | <5s | <30s |
| **Max QPS** | Queries per second at SLO | Depends on model | Depends on model |

**Benchmarking script (standardized):**

```python
import time, asyncio, aiohttp
from statistics import mean, percentile

async def benchmark(model, prompts, concurrency=32):
    semaphore = asyncio.Semaphore(concurrency)
    results = []

    async def send_request(session, prompt):
        async with semaphore:
            start = time.time()
            first_token_time = None
            tokens = []

            async with session.post("/v1/completions", json={
                "model": model, "prompt": prompt, "max_tokens": 256, "stream": True
            }) as resp:
                async for line in resp.content:
                    if first_token_time is None:
                        first_token_time = time.time() - start
                    tokens.append(line)

            total_time = time.time() - start
            results.append({
                "ttft": first_token_time,
                "tbt": (total_time - first_token_time) / max(len(tokens) - 1, 1),
                "throughput": len(tokens) / total_time,
                "total": total_time,
            })

    async with aiohttp.ClientSession() as session:
        await asyncio.gather(*[send_request(session, p) for p in prompts])

    print(f"TTFT P50: {percentile([r['ttft'] for r in results], 50):.3f}s")
    print(f"TBT P50:  {percentile([r['tbt'] for r in results], 50):.3f}s")
    print(f"Throughput: {sum(r['throughput'] for r in results):.0f} tok/s")
```

### When to Use What

```mermaid
graph TD
    A[Need to serve an LLM] --> B{Production or dev?}
    B -->|Dev/local| C[Ollama]
    B -->|Production| D{NVIDIA only?}
    D -->|Yes| E{Max throughput<br/>or flexibility?}
    D -->|No, multi-hardware| F[vLLM]
    E -->|Max throughput| G[TensorRT-LLM]
    E -->|Flexibility| F
    A --> H{Structured output<br/>critical?}
    H -->|Yes| I[SGLang]
    A --> J{HF ecosystem<br/>integration?}
    J -->|Yes| K[TGI]
```

## Key Equations

**Serving throughput:**

$$\text{Throughput} = \frac{\text{Total tokens generated}}{\text{Wall clock time}} = \frac{\sum_i \text{tokens}_i}{T}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The basic idea is that throughput measures total useful output per unit time, and you raise it by packing more work and keeping the machine busy. Imagine a factory conveyor belt making toy cars: **Throughput** is the total cars off the belt divided by the hours the factory ran. Cram more cars on at once (bigger batch) and keep the belt running non-stop (continuous batching) and you ship more cars per hour — higher throughput.

**Effective cost per token:**

$$\text{Cost/token} = \frac{\text{GPU cost/hour} \times \text{num\_GPUs}}{\text{Throughput (tokens/sec)} \times 3600}$$
<!-- eli5-skip: notation restatement -->

**PagedAttention memory savings:**

$$\text{Memory} = \text{num\_blocks} \times \text{block\_size} \times 2 \times d \times \text{bytes}$$
<!-- eli5-skip: notation restatement -->

vs. contiguous allocation:

$$\text{Memory}_{\text{contiguous}} = \text{max\_seq\_len} \times 2 \times d \times \text{bytes} \times \text{batch\_size}$$
<!-- eli5-skip: notation restatement -->

PagedAttention eliminates internal fragmentation (typically 60-80% waste with contiguous allocation).

**TTFT decomposition:**

$$\text{TTFT} = T_{\text{queue}} + T_{\text{prefill}} + T_{\text{scheduling}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that both latency and memory waste break into a few independent pieces you can attack separately. Walking into a coffee shop, the wait before your first sip has three parts: the queue time, the barista making the drink (prefill), and the hand-off when they call your name (scheduling) — shorten any one and coffee arrives faster. Likewise, PagedAttention replaces one giant reserved block with many small fixed-size pages, killing the 60–80% internal fragmentation of contiguous allocation.

Time-to-first-token decomposes into queue wait, prefill compute, and scheduling overhead.

## Interview Angle

**What interviewers ask:**
- "Compare vLLM and TensorRT-LLM" — vLLM is flexible, multi-hardware, and easy to set up. TensorRT-LLM is faster on NVIDIA hardware but requires engine building per model and is NVIDIA-only. vLLM is the default choice; TRT-LLM is for when you need every last token/sec.
- "What is PagedAttention and why does it matter?" — KV cache stored in fixed-size non-contiguous pages, like virtual memory. Eliminates memory fragmentation from variable-length sequences, enabling 2-4x more concurrent requests and higher throughput.
- "How would you benchmark an LLM serving system?" — Measure throughput (tokens/sec), TTFT, TBT, and P99 latency under varying concurrency. Use streaming responses to separate TTFT from TBT. Test with realistic prompt distributions, not uniform-length inputs.
- "When would you choose SGLang over vLLM?" — When structured generation (JSON, regex) is a primary use case, or when you have many requests sharing common prefixes. RadixAttention's prefix caching is more sophisticated than vLLM's.

**What they look for:**
- Practical experience deploying LLMs (not just training)
- Understanding that serving is a systems problem, not just a model problem
- Ability to reason about latency-throughput tradeoffs

## Common Follow-Up Questions

1. **Can these frameworks serve multiple models?** — vLLM and TGI can serve one model per process (run multiple processes). TensorRT-LLM builds engines per model. Ollama supports multiple models with hot-swapping. SGLang supports model composition within a workflow.
2. **What about speculative decoding?** — All major frameworks support it. A small draft model proposes $k$ tokens; the large model verifies them in one forward pass. Effective when the draft model is 5-10x faster and acceptance rate >70%.
3. **How do you handle rate limiting and auth?** — These frameworks focus on the inference engine. Use a reverse proxy (nginx, Kong) or API gateway in front for rate limiting, auth, and load balancing. vLLM has basic rate limiting built in.
4. **What about non-NVIDIA hardware?** — vLLM supports AMD (ROCm) and has experimental CPU support. SGLang supports AMD. TGI supports CPU. TensorRT-LLM is NVIDIA-only. For Apple Silicon, use Ollama or llama.cpp.

## Common Mistakes

- **Benchmarking with synthetic data**: Uniform-length prompts don't reflect real traffic. Use production prompt distributions (Zipfian lengths, mixed tasks).
- **Ignoring cold start**: First request after deployment is slow (model loading, JIT compilation). TensorRT-LLM engine building can take 30+ minutes. Plan for warm-up requests.
- **Setting `max_num_seqs` too high**: More concurrent requests = higher throughput but higher per-request latency. Find the Pareto-optimal point for your SLO.
- **Not monitoring KV cache utilization**: If KV cache is full, new requests queue. Monitor `gpu_memory_utilization` and cache hit rates.
- **Using the wrong quantization for the framework**: GPTQ works in vLLM/TGI/SGLang. TensorRT-LLM prefers its own FP8/INT8 formats. GGUF only works in llama.cpp/Ollama. Don't assume format portability.

## Connections

- **[Continuous Batching](continuous-batching.md)**: The scheduling innovation that all modern frameworks implement. Understanding the algorithm helps you configure and tune these frameworks.
- **[GPU Memory Management](gpu-memory-management.md)**: Framework configuration (batch size, KV cache budget, quantization) depends on understanding GPU memory anatomy.
- **[Quantization](quantization.md)**: Each framework supports different quantization formats. Choice of quantization method constrains framework choice and vice versa.
- **[Cost Optimization](cost-optimization.md)**: Framework selection directly impacts cost/token. The fastest framework on your hardware gives the lowest cost.
- **[AI Inference Hardware Landscape](inference-hardware-landscape.md)**: Framework performance depends on hardware — GPUs, TPUs, LPUs each have different optimal serving frameworks.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does vLLM&#39;s PagedAttention enable 2-4x more concurrent requests compared to naive contiguous KV cache allocation?", "options": ["By compressing KV cache entries from FP16 to INT8 precision", "By storing KV cache in fixed-size non-contiguous pages, eliminating memory fragmentation from variable-length sequences that wastes 60-80% of allocated memory in contiguous schemes", "By offloading inactive KV cache entries to CPU RAM and loading them back on demand", "By sharing KV cache entries across requests that have similar prompts"], "correct": 1, "explanation": "Without PagedAttention, frameworks pre-allocate contiguous memory for each request&#39;s maximum sequence length, wasting most of it for shorter sequences. PagedAttention uses fixed-size pages (like OS virtual memory) that can be stored non-contiguously, allocating only pages that are actually used. This eliminates internal fragmentation and frees memory for more concurrent requests."}, {"question": "When should you choose SGLang over vLLM for LLM serving?", "options": ["When you need the absolute highest throughput on any hardware", "When structured generation (JSON schema, regex constraints) is a primary use case, as SGLang&#39;s compressed FSM and RadixAttention handle constrained decoding natively with minimal overhead", "When deploying to non-NVIDIA hardware like AMD GPUs", "When you need basic OpenAI-compatible API serving with minimal configuration"], "correct": 1, "explanation": "SGLang&#39;s key differentiators are RadixAttention (radix-tree-based KV cache management for superior prefix sharing) and its compressed finite state machine for constrained generation. These make it ideal when your workload involves many requests sharing common prefixes or requiring structured JSON/regex output — scenarios where it outperforms vLLM significantly."}, {"question": "Why does TensorRT-LLM achieve higher throughput than vLLM on NVIDIA hardware, and what is the tradeoff?", "options": ["TensorRT-LLM uses a fundamentally different attention algorithm; the tradeoff is lower output quality", "TensorRT-LLM fuses operations into single GPU kernels and uses hand-written CUDA, achieving higher throughput, but requires model-specific engine building (30+ minutes) and is NVIDIA-only", "TensorRT-LLM skips safety filtering on outputs, trading safety for speed", "TensorRT-LLM uses larger batch sizes by default with no user configuration needed"], "correct": 1, "explanation": "TensorRT-LLM optimizes inference through graph-level operation fusion (e.g., combining LayerNorm + residual into one kernel) and hand-written CUDA kernels for attention, GEMM, and sampling. This yields the highest throughput on NVIDIA GPUs, but requires building model-specific TRT engines (30+ min compile time), limits you to NVIDIA hardware, and adds operational complexity."}, {"question": "What metric does TTFT (Time To First Token) decompose into, and why does it matter more for interactive applications than TBT?", "options": ["TTFT = queue time + prefill time + scheduling time; it matters because users perceive the initial wait before any output appears as the primary latency signal", "TTFT = model load time + network latency; it matters because it determines total generation quality", "TTFT = tokenization time + embedding lookup time; it is irrelevant for streaming responses", "TTFT = prefill time only; it matters because prefill determines the accuracy of all subsequent tokens"], "correct": 0, "explanation": "TTFT = T_queue + T_prefill + T_scheduling. For interactive applications, users experience the silence before the first token as the most noticeable delay. A low TTFT (target <500ms) makes the system feel responsive. TBT (time between tokens) affects perceived fluency but is typically less noticeable since streaming has begun. Together they define the user&#39;s latency experience."}, {"question": "What is speculative decoding and what condition makes it effective for improving serving throughput?", "options": ["Running the same model twice to verify output correctness; effective when GPU memory allows storing two model copies", "Using a small draft model to propose k tokens that the large model verifies in one parallel forward pass; effective when the draft model is 5-10x faster and acceptance rate exceeds 70%", "Generating multiple candidate responses and selecting the best one; effective when quality metrics are available at inference time", "Caching previous model outputs and replaying them for similar future queries; effective when query similarity is high"], "correct": 1, "explanation": "Speculative decoding uses a fast draft model to propose multiple candidate tokens, then verifies them all in a single forward pass of the larger model. It works well when the draft model is significantly faster (5-10x) and the acceptance rate is high (>70%), meaning the draft model&#39;s predictions are usually correct. When rejected, generation falls back to the large model for that position."}]'></div>

<div class="flashcard-deck" data-deck-id="serving-frameworks" data-cards='[
  {"front": "What is vLLM&#39;s key innovation?", "back": "PagedAttention applies OS-style virtual memory to KV cache, storing it in fixed-size non-contiguous pages to eliminate fragmentation and enable 2-4x more concurrent requests."},
  {"front": "When should you choose SGLang over vLLM?", "back": "SGLang excels at structured generation (JSON schema, regex) with its compressed FSM, and RadixAttention for superior prefix sharing in workloads with common prefixes."},
  {"front": "What is TensorRT-LLM&#39;s advantage and tradeoff?", "back": "Highest throughput on NVIDIA via fused kernels and hand-written CUDA, but requires 30+ min model-specific engine building and is NVIDIA-only."},
  {"front": "What is TTFT and why does it matter?", "back": "Time To First Token = queue time + prefill time + scheduling. It matters most for interactive apps where users perceive the silence before the first token as the primary latency signal."},
  {"front": "What is Ollama best suited for?", "back": "Local deployment of LLMs on personal machines. Supports GGUF formats, easy model management, and a simple REST API for development and testing."},
  {"front": "What metric measures time between generated tokens?", "back": "TBT (Time Between Tokens), also called ITL (Inter-Token Latency). It affects the perceived fluency of streaming responses."}
]'></div>
