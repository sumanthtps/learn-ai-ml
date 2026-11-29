---
id: bits-conv-s5-cheatsheet
title: "Session 5 cheatsheet: efficient models, serving, cost and reliability"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/conversational-ai/session-5/cheatsheet
description: "One-page revision sheet for the rest of the Lecture 3 slides: quadratic attention, state space models, cascades, number formats, KV cache, GPU memory, cost routing, break-even and reliability."
tags: [bits, cheatsheet]
---

**In one line.** Attention is quadratic, so cheaper designs and smaller number formats cut the cost of running a model; then size GPUs from weights plus KV cache, price the workload with routing and caching, and plan for failure.

:::note Source and status
This sheet covers the rest of the Lecture 3 slides. The class recording for it was not available, so statements the lecturer added in class are not included yet. The content comes from the course slides and the chapters of this part. The earlier part is in the [Session 4 cheatsheet](/docs/bits/conversational-ai/session-4/cheatsheet).
:::

## The second part on one page

```mermaid
flowchart LR
    EF["Efficient models<br/>quadratic attention, SSM, cascade, quantization"] --> SV["Serving<br/>KV cache, GPU memory, latency"]
    SV --> CO["Cost<br/>caching, routing, break-even"]
    CO --> RL["Reliability<br/>retries, fallback, breaker, handoff"]
```

## Key terms

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| SSM | Fixed-size state instead of attending to all tokens | $O(n)$ time, lossy recall |
| Cascade | Small model first, validator, large model on failure | 76% saving at 80% small |
| BF16, FP8, INT8, NF4 | Weight formats of 16, 8, 8 and 4 bits | 2, 1, 1 and 0.5 bytes |
| KV cache | Stored keys and values of earlier tokens | Naive $O(n^2)$, cached $O(n)$ |
| Activations | Short-lived forward-pass buffers | 10 to 20% of weights, at most |
| Prefill and decode | All input at once, then one token per step | Prompt length drives prefill |
| Time to first token | Network, queue and prefill together | What the user feels |
| P50 and P99 | Latency under which 50% and 99% of requests fall | Mean hides the tail |
| Prompt caching | Provider reuses the processed static prefix | Static first, query last |
| Break-even | Volume where self-hosting equals API cost | Course rule: 10B tokens a month |
| Circuit breaker | Stops calling a failing dependency | Closed, open, half-open |
| Idempotent action | Doing it twice equals doing it once | Retry never double-charges |

## Formulas and numbers to remember

**State space model.**

$$
\begin{aligned}
h_t &= A \cdot h_{t-1} + B \cdot x_t \\
y_t &= C \cdot h_t + D \cdot x_t
\end{aligned}
$$

- In words: new state is the old state scaled plus the new input.
- Example: with $A = 0.9$ and $B = 0.5$, the state after the first token is 0.5, then $0.45, 0.405, 0.3645, 0.3281$.

**Memory of weights.**

$$
\text{memory} = \text{parameters} \times \text{bytes}\ \text{per}\ \text{weight}
$$

- In words: $7\text{B} \times 4 \ \text{bytes} = 28$ GB in FP32; $7\text{B} \times 0.5 \ \text{bytes} = 3.5$ GB in 4-bit.

**KV cache.**

$$
M_{KV} = 2 \times \text{layers} \times \text{heads} \times d_\text{head} \times \text{seq}\_\text{len} \times \text{batch} \times \text{bytes}
$$

- In words: keys and values for every token of every sequence in the batch.
- Example: Llama 2 7B, 2K context, batch 1: $2 \times 32 \times 32 \times 128 \times 2048 \times 1 \times 2 = 1\,073\,741\,824$ bytes, about 1.07 GB (exactly 1 GiB).

**GPU memory.**

$$
M_\text{total} = M_\text{weights} + M_\text{KV-cache} + M_\text{activation}
$$

- In words: weights are fixed, the other two move with the workload.
- Example: 7B BF16 is 14 GB of weights + KV at 4K about 2 GB + activations about 1 to 2 GB, so $14 + 2 + (1\ \text{to}\ 2)$ is about 17 to 18 GB.

**Cost.**

$$
\begin{aligned}
\text{cost} &= \text{tokens} \times \text{price}\ \text{per}\ 1\text{M} / 1\,000\,000 \\
\text{cascade}\ \text{cost} &= \text{share} \times \text{price}\ \text{ratio} + (1 - \text{share}) \times 1
\end{aligned}
$$

- In words: price each side, weight by traffic share.
- Example: $0.8 \times (1/20) + 0.2 \times 1 = 0.24$ of all-large cost, a 76% saving.

**Break-even.**

$$
\text{tokens}_\text{even} = (\text{fixed}\ \text{monthly}\ \text{cost}) / (\text{API}\ \text{price}\ \text{per}\ \text{token})
$$

- In words: GPU rent plus DevOps, divided by what the API charges.
- Example: one H100 month is $\char36 2.90 \times 730 = \char36 2\,117$. Four GPUs plus \$12,000 DevOps is \$20,468, and against \$2,000 per 1B tokens that is 10.2B tokens a month.

| Topic | Number |
| --- | --- |
| Attention scores | 512: 262K; 2K: 4.2M; 8K: 67M; 128K: 16.4B |
| 96 layers at 128K | about 1.6 trillion scores; one FP16 matrix about 33 GB |
| Attention versus scan ratio | $n / d_\text{state}$: $32\times$ at 512, $2\,048\times$ at 32,768 |
| Naive versus cached K,V work | $n = 100$: 5,050 against 100; $n = 1000$: 500,500 against 1,000 |
| FP32, BF16, FP8 or INT8, 4-bit | 7B: 28, 14, 7, 3.5 GB; 70B: 280, 140, 70, 35 GB |
| Quality kept | BF16 about 99.9%, FP8 about 99.5%, INT8 about 99%, NF4 about 98%, AWQ about 98.5% |
| FP16 versus BF16 | FP16 max ±65,504 (overflow risk); BF16 has FP32's range |
| KV cache, Llama 2 7B MHA | 2K, batch 1: about 1.07 GB; 128K, batch 8: about 550 GB (40.7 times the 13.5 GB weights) |
| GQA, 8 KV heads | 128K, batch 8: about 137 GB, 4 times smaller |
| KV cache against context | 1K 0.5, 2K 1.0, 4K 2.0, 8K 4.0 GiB: linear |
| 175B, BF16, 4,096 tokens, batch 4 | weights 350 + KV 77 + activations 39 = 466 GB |
| 175B GPU fit | $6 \times 80 = 480$ GB (97.1% full, 14 GB spare); $8 \times 80 = 640$ GB (72.8%) |
| 175B in FP8 | $175 + 77 + 39 = 291$ GB; $4 \times 80 = 320$ GB, 29 GB spare |
| Voice latency budget | $300 + 150 + 600 + 200 + 100 = 1\,350$ ms; LLM first token 44.4% |
| Tail latency demo | mean 668 ms, P50 600 ms, P99 4,000 ms |
| Prompt caching, \$3 per 1M, 10K tokens, 100 requests | no cache \$3.00; write \$0.0375 (1.25 times); 99 reads \$0.297 (0.10 times); total \$0.3345, 88.9% saving |
| Cache rules | TTL 5 minutes (1 hour option); minimum prefix 1,024 tokens; reads about 90% off |
| Routing, 80,000 turns per day | large only \$780 per day, \$23,400 per month; small only \$78, \$2,340; 70% small \$288.60, \$8,658 |
| Per-turn price | large \$0.00975, small \$0.000975 (ten times less) |
| Small share sensitivity | 50%: \$12,870; 70%: \$8,658; 90%: \$4,446 per month; 70% saves 63.0% |
| SLM cascade saving | 50% small: 47.5%; 80%: 76.0%; 95%: 90.2%; 80% with 25% rejected: 56.0% (our illustration) |
| Output against input price | about 5 times (4 for DeepSeek and gpt-oss-120b) |
| Cached input discount | 90 to 95% (98% for DeepSeek V4.1-Flash) |
| Self-hosting | H100 about \$2.90 per hour; DevOps \$8K to 12K per month; self-host from about 10B tokens a month |
| Break-even demo | 1 GPU: 5.1 to 7.1B; 4 GPUs: 8.2 to 10.2B tokens a month (assumes 730 hours, input tokens only) |
| Bank case study | budget \$15,000 per month, first reply under 2 seconds |

:::note Correction
The cached-input discount is 95% for most price rows but 98% for DeepSeek V4.1-Flash, and output is 4 times input for DeepSeek and gpt-oss-120b. "About 5 times" and "90 to 95% less" hold for most rows, not all.
:::

## Chapter 1: efficient models and quantization

### In brief and words you will meet

- Attention cost grows with the square of the length; an SSM keeps a fixed-size state and forgets some detail; cascades let a cheap model answer first; fewer bits per weight shrink the model (INT8 halves BF16, 4-bit halves again).
- Hospital analogy: nurse for a cold, specialist for a rare case.
- Terms: quadratic cost, SSM, cascade, fallback, BF16 FP8 INT8 NF4, quantization.
- Model names, sizes, scores and prices are the deck's own (October 2026), not checked elsewhere.

### Transformer's quadratic complexity problem

- Cost $O(n^2 \cdot d)$. Scores per matrix: 512: 262K; 2K: 4.2M; 8K: 67M; 128K: 16.4B (impractical).
- 96 layers at 128K is about 1.6 trillion scores per head. Naive attention at 100K tokens or more is impractical.
- Ways out: FlashAttention cuts memory (compute stays $O(n^2)$); sparse attention and SSMs cut compute. Sources: Dao et al. (2022); Dao (2023); Shah et al. (2024).
- Doubling length quadruples the matrix.

### State space models: linear complexity

- Attention: $O(n^2 \cdot d)$, every token sees all, about 33 GB per head per layer at 128K (FP16), impractical beyond 128K. SSM (Mamba-2): $O(n \cdot d)$, sequential state, constant memory $O(d_\text{state})$, 1M+ tokens.
- $h_t$ hidden state ($d_\text{state} = 16$ in Mamba; 64 to 256 in Mamba-2); $x_t$ input; $A, B, C, D$ learned; Mamba makes $B$, $C$, $\Delta$ input-dependent (selective SSM).
- Trade-off: lossy recall, so hybrids keep a few attention layers. Sources: Gu and Dao (2023); Dao and Gu (2024).

### Model tiering: cascade with fallback

- Router (small) then small model answers, validator checks schema and confidence; pass: reply; fail: large model. Fallback on error, timeout or rate limit: switch model or provider.
- Self-hosting: shrink with distillation, quantization, pruning, ONNX; benchmark before and after. Measure the router: cheap and mostly right. Sources: Chen et al. (2023); Ong et al. (2024).
- Our illustration (not a measurement): 25% rejection with the small call still paid drops the saving from 76% to 56%.

```mermaid
flowchart TB
    R["Request"] --> SM["Small model answers"]
    SM --> V{"Validator"}
    V -->|"pass"| U["Reply"]
    V -->|"invalid or low confidence"| LG["Large model"]
    SM -.->|"error, timeout, rate limit"| FB["Switch model or provider"]
    FB --> LG
    LG --> U
```

### Floating point formats

- Deck title: "Why BF16 won the LLM era". Split into sign, exponent (range), mantissa (precision).

| Format | Sign / exp / mantissa | Notes |
| --- | --- | --- |
| FP32 | 1 / 8 / 23 | Pre-training; $\pm 3.4 \times 10^{38}$; 4 bytes; 70B = 280 GB |
| BF16 | 1 / 8 / 7 | FP32 range, no overflow; inference default on H100, A100; 2 bytes; 70B = 140 GB |
| FP16 | 1 / 5 / 10 | Max $\pm 65\,504$, overflow risk; mixed-precision training with loss scaling |

- FP8 (Hopper and later): E4M3 (weights, activations; 4-bit exponent, 3-bit mantissa; max 448; more precision); E5M2 (gradients; max 57,344; more range). H100 FP8 tensor cores up to 2 times BF16 throughput.
- Sweet spot: BF16 inference default; FP8 on H100-class; NF4 for QLoRA or consumer GPUs. Sources: Micikevicius et al. (2022); NVIDIA (2023).

### Quantization: making models efficient

| Precision | Bits | 7B | 70B | Quality | Speed |
| --- | --- | --- | --- | --- | --- |
| FP32 | 32 | 28 GB | 280 GB | 100% | 1× |
| BF16 | 16 | 14 GB | 140 GB | about 99.9% | 1.5 to 2× |
| FP8 | 8 | 7 GB | 70 GB | about 99.5% | 2 to 3× |
| INT8 | 8 | 7 GB | 70 GB | about 99% | 1 to 1.5× |
| NF4 / GPTQ-4bit | 4 | 3.5 GB | 35 GB | about 98% | 3 to 6× |
| INT4 / AWQ | 4 | 3.5 GB | 35 GB | about 98.5% | 4 to 6× |

- INT8 halves BF16 and is 4 times smaller than FP32 for about 1% loss; 4-bit costs about 1 to 2%. Use FP8 on H100-class, keep BF16 when memory allows.
- Quality and speed columns are slide figures, not measured by the demo.

### Chapter 1 code demos

- Demo 1 attention cost: scores 262,144; 4,194,304; 67,108,864; 16,384,000,000; 96 layers is 1.57 trillion; 128K FP16 matrix 32.8 GB; ratio attention to scan is $n / d_\text{state}$ (32 at 512, 2,048 at 32,768); SSM state 0.5, 0.45, 0.405, 0.3645, 0.3281.
- Demo 2 sizes: INT8 against BF16 is 0.5, against FP32 0.25; cascade saving 47.5%, 76.0%, 90.2% at 50, 80, 95% small share; 56.0% with 25% rejection.

## Chapter 2: serving, cost and reliability

### In brief and words you will meet

- KV cache, GPU memory (weights fixed, KV grows), latency (network, queue, prefill, decode; user feels first token), cost (output about 5 times input, cache reads far less), API first then self-host, reliability planned.
- Restaurant analogy: KV cache is the waiter's notes, GPU memory the kitchen, latency the wait for the first dish, reliability what happens when the oven breaks.
- Terms: KV cache, prefill, decode, time to first token, P50 and P99, prompt caching, routing, break-even, circuit breaker, idempotent action.
- Prices and names are the deck's own (October to November 2026), not checked against vendor pages.

### Why a KV cache is needed

- Tokens are generated one at a time. Naive: each step recomputes K and V of all earlier tokens, $O(n^2)$. With cache: compute only the new K and V, $O(n)$.
- $n$ tokens: naive does $n(n+1)/2$ computations ($n = 100$: 5,050 against 100).
- Only K and V cached: Q changes with each position; K and V are constant once computed. Sources: Pope et al. (2023); Alammar and Grootendorst (2024) ch. 3.

### KV cache: the hidden memory consumer

- Llama 2 7B (MHA): 32 layers, 32 heads, $d_\text{head}$ 128, BF16; weights about 13.5 GB.

| Setting | KV heads | Context | Batch | KV cache |
| --- | --- | --- | --- | --- |
| MHA | 32 | 2K | 1 | about 1.07 GB |
| MHA | 32 | 128K | 8 | about 550 GB |
| GQA | 8 | 128K | 8 | about 137 GB |

- Forgetting the leading 2 halves everything. Sources: Touvron et al. (2023); Ainslie et al. (2023); Kwon et al. (2023).

### GPU memory estimation

- Weights fixed: 7B BF16 = 14 GB; 70B NF4 = 35 GB. KV dynamic: Llama 2 7B at 2K about 1 GB (exact 2.15 GB at 4K). Activations temporary, at most 10 to 20% of weights (1.4 to 2.8 GB for 7B).
- 7B BF16 example: 14 + about 2 + about 1 to 2 = 17 to 18 GB.

```mermaid
flowchart TB
    W["Weights<br/>fixed"] --> T["Total memory"]
    K["KV cache<br/>grows with sequence and batch"] --> T
    A["Activations<br/>10 to 20% of weights"] --> T
    T --> F{"Below GPU memory?"}
    F -->|"yes"| OK["Fits, keep headroom"]
    F -->|"no"| OPT["Quantise, shrink KV cache,<br/>or split across GPUs"]
```

### Hands-on: memory calculation for a 175B model

- Config: 175B, BF16, 4,096 tokens, batch 4, 96 layers, 96 heads, $d_\text{head}$ 128, hidden 12,288.
- Weights 350 GB; KV $2 \times 96 \times 96 \times 128 \times 4096 \times 4 \times 2$ about 77 GB; activations $4 \times 4\,096 \times 12\,288 \times 96 \times 2$ about 39 GB (upper bound); total about 466 GB.
- BF16: $8 \times 80$ GB = 640 GB with tensor parallelism; $6 \times 80$ GB = 480 GB fits with almost no headroom (97.1% full). FP8: 291 GB on $4 \times 80$ GB = 320 GB.
- Not modelled: framework and fragmentation, so 97% is risky. Sources: Brown et al. (2020); Pope et al. (2023).

### Memory-efficient inference at scale (2026)

- FlashAttention-3: tiles attention in on-chip SRAM, 1.5 to 2 times faster than FA-2 on H100, linear memory, enables 8K+ contexts; FlashAttention-4 (2026) targets Blackwell.
- PagedAttention (vLLM): KV in blocks; waste falls from 60 to 80% to under 4%; 2 to 4 times throughput; works with continuous batching; used in vLLM, TGI, TRT-LLM.
- Offloading to CPU or NVMe: fits models beyond GPU memory, much slower (PCIe bound); FlexGen runs 175B on one 16 GB GPU; research and batch only.
- Tensor parallelism: split weight matrices, lower latency, all-reduce every layer, one node of 2 to 8 GPUs on NVLink. Pipeline parallelism: split layers, higher throughput via micro-batching, multi-node, bubbles.
- Recommendation: FlashAttention plus PagedAttention baseline; $\text{TP} = 4$ to $8$ for 70B and larger. Sources: Shah et al. (2024); Kwon et al. (2023); Sheng et al. (2023); Shoeybi et al. (2019); Zadouri et al. (2026).

### Latency: anatomy of a streamed response

- Network and queue, prefill (all input in parallel), first token t1 (time to first token = network + queue + prefill), then decode one token per step with cached K and V.
- Four rules: trim context (longer prompt, longer prefill); report P50 and P99; stream tokens; parallelise independent calls.
- Voice budget: speech recognition 300 + retrieval 150 + LLM first token 600 + speech synthesis 200 + network 100 = 1,350 ms; LLM is 44.4%.
- Tail demo (made-up): 98 at 600 ms and 2 at 4,000 ms give mean 668, P50 600, P99 4,000.

### Token economics: understanding API costs

| Model | Input | Output | Cached | Context |
| --- | --- | --- | --- | --- |
| GPT-6.1 Sol | \$2.00 | \$10.00 | \$0.10 | 1.05M |
| GPT-6 Luna | \$0.10 | \$0.50 | \$0.01 | 1.05M |
| Claude Opus 5.5 | \$4.00 | \$20.00 | \$0.20 | 1M |
| Claude Sonnet 5.5 | \$2.00 | \$10.00 | \$0.10 | 1M |
| Claude Haiku 5.5 | \$0.10 | \$0.50 | \$0.01 | 1M |
| Gemini 4 Argon | \$2.00 (†) | \$10.00 (†) | \$0.10 | 1M |
| DeepSeek V4.1-Flash | \$0.30 | \$1.20 | \$0.006 | 1M |
| gpt-oss-120b | \$0.15 | \$0.60 | N/A | 128K |

- Per 1M tokens, list prices. Output about 5 times input; cache reads 90 to 95% less: cap output, cache prompts.
- Footnotes: GPT-6.x prices rise above 272K-token prompts; Haiku rate is for prompts up to 100K; DeepSeek shown at peak rate; (†) introductory until 30 November 2026, then \$4 in and \$20 out.
- Correction: DeepSeek cached discount is 98%; output is 4 times input for DeepSeek and gpt-oss-120b.

### Prompt caching: up to 90% off repeated input

- Cache static prompts (system prompt, few-shot examples, large documents). TTL 5 minutes default, 1 hour option (Anthropic). Minimum prefix 1,024 tokens. Discount about 90% (Anthropic, GPT-6), 95% (Gemini 4).
- Example at \$3 per 1M: $10\text{K}\ \text{tokens} \times 100 \ \text{requests} = \char36 3.00$ uncached; write \$0.0375 (1.25 times); 99 reads \$0.297; total \$0.33, 89% saving (exact 88.9%).
- Strategy: static content first, query last; any byte change before the breakpoint is a miss, so use fixed versioned templates and no timestamps up front.

### Cost worked example: routing at scale

- 80,000 turns per day; 2,000 input and 250 output tokens; large \$3 in and \$15 out; small \$0.30 in and \$1.50 out (illustrative).
- Large \$780 per day / \$23,400 per month; small \$78 / \$2,340; 70% small \$288.60 / \$8,658 (54.60 + 234.00). Month = day times 30.
- Not modelled: the small model may answer worse. Other levers: caching, output caps, history trimming. Detailed optimisation in L11. Sources: Ong et al. (2024); Chen et al. (2023).

### Self-hosting versus API: break-even analysis

| Factor | Managed API | Self-hosted (vLLM on H100 or B200) |
| --- | --- | --- |
| Upfront | \$0 | Rent \$0; buy \$35 to 40K (H100), \$30 to 50K (B200) |
| Monthly at 1B input tokens | about \$2,000; small tiers \$100 to 300 | about \$1K to 4.5K per H100-month plus DevOps |
| Maintenance | None | DevOps and on-call, often \$8K to 12K per month |
| Scalability | Instant within rate limits | Rent: hours to days; buy: 3 to 7 month lead |
| Privacy | Data sent to vendor | Full control |
| Latency | Variable | Predictable on dedicated GPUs |
| Break-even | Wins at most volumes | 10B tokens a month or more, residency, or custom model |

- GPU rental (October 2026, on demand): H100 about \$2.90 per hour, H200 about \$5.30, B200 about \$8.80.
- Our sketch (730 hours per month, input tokens only): one H100 month \$2,117; 1 GPU 5.1 to 7.1B tokens; 4 GPUs 8.2 to 10.2B; against small tiers 34 to 205B. At 4 GPUs with \$10K DevOps, \$18,468 against API \$20,000 at 10B: self-host cheaper; at 5B, API cheaper.

### Reliability: planning for failure

| Pattern | Meaning |
| --- | --- |
| Timeouts and retries | Bounded retries, backoff and jitter |
| Fallbacks | Second model or provider; cached or templated answer |
| Circuit breakers | Stop calling a failing dependency; recover gradually |
| Graceful degradation | Tool down: answer from knowledge base and say so |
| Safe repeats | Idempotent actions, no double charge |
| Human handoff | Escalate with full context when confidence is low |

- Breaker states (standard pattern from Nygard 2018, added): closed (calls go), open (skipped, fallback), half-open (trial calls). Sources: Nygard (2018); Kleppmann (2017).

```mermaid
flowchart TB
    Q["Request"] --> CALL["Call with timeout"]
    CALL --> OKQ{"Answer in time?"}
    OKQ -->|"yes"| CONF{"Confidence high enough?"}
    OKQ -->|"no"| RETRY{"Retries left?"}
    RETRY -->|"yes"| WAIT["Backoff and jitter, retry"]
    WAIT --> CALL
    RETRY -->|"no"| FB["Fallback model or cached answer"]
    FB --> DEG["Degrade gracefully and say so"]
    CONF -->|"yes"| DONE["Reply"]
    CONF -->|"no"| HO["Human handoff with context"]
    DEG --> DONE
```

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: failures pass a limit
    Open --> HalfOpen: after a wait
    HalfOpen --> Closed: trial call succeeds
    HalfOpen --> Open: trial call fails
```

### Case study: retail bank assistant

| Requirement | Design decision |
| --- | --- |
| Web, app, WhatsApp | Gateway with channel adapters |
| Account information | Authentication first, then tool calls (L4) |
| Policy questions | RAG over policy documents (L6 to L8) |
| Block a lost card | Fixed workflow with explicit confirmation |
| Disputes | Human handoff with conversation summary |
| Budget \$15,000 per month | Router: small model for most turns |
| First reply under 2 seconds | Streaming, timeouts, fallback model |

- A design synthesis of the session. Illustration: 70/30 at \$8,658 fits the budget; 50% small is \$12,870; large only \$23,400 does not.

### Key takeaways

- The LLM is one component; architecture decides reliability, speed, cost.
- Models are stateless: manage state, assemble context deliberately.
- Use the simplest orchestration pattern that works.
- Choose models by measured quality, latency, cost, privacy; route between tiers.
- Size GPUs from weights plus KV cache; quantise and cache prompts to cut cost.
- Plan for failure: timeouts, fallbacks, graceful degradation, human handoff.

### Chapter 2 code demos

- Demo 1 KV: counts 1, 3, 6, 55, 5050, 500500 naive; 1.07 GB = 1.0 GiB; 550 GB = 40.7 times weights; GQA 137 GB, 4.0 times smaller; 0.5, 1.0, 2.0, 4.0 GiB at 1K to 8K.
- Demo 2 memory: 466.0 GB exact; 6 GPUs 97.1% used, 14 GB spare; 8 GPUs 72.8%; FP8 291 GB, 29 GB spare; `math.ceil` for GPU count.
- Demo 3 cost: \$0.00975 per large turn, \$0.000975 per small turn; 63.0% saving at 70%; 50% \$12,870, 90% \$4,446.
- Demo 4: latency budget, P99, break-even (730 hours, 4-GPU setup and latency samples are our assumptions); four H100s serving 10B tokens a month was not checked.
## Compare and choose

**Transformer attention versus SSM**

| | Attention | SSM (Mamba-2) |
| --- | --- | --- |
| Complexity | $O(n^2 \cdot d)$ | $O(n \cdot d)$ |
| Memory per step | Grows with n | Constant $O(d_\text{state})$ |
| Recall | Every token visible | Lossy, so hybrids keep some attention |

**Which number format**

| Situation | Format |
| --- | --- |
| Pre-training | FP32 weights, mixed precision |
| H100 or B200 inference | FP8 |
| A100, memory allows | BF16 |
| A10G, V100 | INT8 |
| Consumer GPU, QLoRA, edge | NF4 or INT4 |

**Parallelism**

| Method | Splits | Notes |
| --- | --- | --- |
| Tensor parallelism | Weight matrices | Lower latency, one node on NVLink, TP 4 to 8 for 70B and larger |
| Pipeline parallelism | Layers | Higher throughput, multi-node, bubbles |

**API versus self-host**

| Choose | When |
| --- | --- |
| Managed API | Default, low or uneven volume |
| Self-host | Data must stay in, steady volume of 10B tokens a month or more, custom model |
## Traps and common mistakes

- Assuming a long context is free → attention cost grows with n squared.
- Quantizing without re-benchmarking → a 1 to 2% average loss can hide a larger drop on your task.
- Sizing a GPU from weights alone → add KV cache and activations, keep headroom (97% full is risky).
- Trusting average latency → report P50 and P99 and time to first token.
- Putting a timestamp at the top of the prompt → any early change is a cache miss; static first, query last.
- Self-hosting for a lower per-token price → DevOps and idle GPUs dominate at low volume.
- Retrying actions blindly → make actions idempotent, bound retries, back off.

## Likely questions

<details>
<summary><strong>Q1.</strong> How much does the attention score matrix grow from 8K to 128K tokens?</summary>

The slide lengths are 8,192 and 128,000, a ratio of 15.6, so the matrix grows about 244 times (16.4B over 67M).

</details>

<details>
<summary><strong>Q2.</strong> Why are only K and V cached, not Q?</summary>

Q belongs to the position being generated and changes every step. K and V describe earlier tokens and never change, so they are computed once.

</details>

<details>
<summary><strong>Q3.</strong> Compute the KV cache of Llama 2 7B at 2K context, batch 1.</summary>

$2 \times 32 \times 32 \times 128 \times 2048 \times 1 \times 2 = 1\,073\,741\,824$ bytes, about 1.07 GB. At 128K and batch 8 it is about 550 GB, and GQA with 8 KV heads cuts that to about 137 GB.

</details>

<details>
<summary><strong>Q4.</strong> How much memory does a 175B model need in BF16 and in FP8?</summary>

BF16: $350 + 77 + 39 = 466$ GB, so $8 \times 80$ GB (or 6 with almost no headroom). FP8: $175 + 77 + 39 = 291$ GB, so $4 \times 80$ GB.

</details>

<details>
<summary><strong>Q5.</strong> Cache reads are 90% cheaper, so why is the example saving 89%?</summary>

The first request is a write at 1.25 times the price (\$0.0375 instead of \$0.03). Total \$0.3345 against \$3.00 is 88.9%.

</details>

<details>
<summary><strong>Q6.</strong> What does 80,000 turns a day cost with 70% on the small model?</summary>

\$288.60 per day, \$8,658 per month, against \$23,400 for large only. With 90% small it falls to \$4,446.

</details>

<details>
<summary><strong>Q7.</strong> When should you self-host instead of using an API?</summary>

For data residency, a steady volume of about 10B tokens a month or more, or a custom model. Otherwise start with an API.

</details>

<details>
<summary><strong>Q8.</strong> Why is P99 reported next to P50?</summary>

A few slow requests vanish in the mean. With 98 at 600 ms and 2 at 4,000 ms the mean is 668 ms and P50 is 600 ms, but P99 is 4,000 ms.

</details>

## Code patterns

**KV cache size**

```python
def kv_bytes(layers, kv_heads, d_head, seq_len, batch, bytes_per):
    return 2 * layers * kv_heads * d_head * seq_len * batch * bytes_per

llama2 = dict(layers=32, kv_heads=32, d_head=128, bytes_per=2)
small = kv_bytes(seq_len=2048, batch=1, **llama2)
print("Llama 2 7B, 2K context, batch 1:", f"{small:,}", "bytes =", round(small / 1e9, 2), "GB =", small / 2**30, "GiB")
```

**Weights in each format, and the cascade saving**

```python
def gigabytes(params_billion, bits):
    return params_billion * 1e9 * (bits / 8) / 1e9

def blended_cost(small_share, small_price_ratio):
    return small_share * small_price_ratio + (1 - small_share) * 1.0

cost = blended_cost(0.8, 1 / 20)
print(f"cascade cost vs all-large: {cost:.2f}, saving {1 - cost:.0%}")
```

**Prompt caching and per-turn price**

```python
def cache_cost(tokens, requests, price_per_m, write_mult=1.25, read_mult=0.10):
    no_cache = tokens * requests * price_per_m / 1e6
    first = tokens * price_per_m * write_mult / 1e6
    rest = tokens * price_per_m * read_mult / 1e6 * (requests - 1)
    return no_cache, first, rest, first + rest

def per_turn(in_tokens, out_tokens, price_in, price_out):
    return in_tokens * price_in / 1e6 + out_tokens * price_out / 1e6
```

## Read more

- [Efficient models and quantization](/docs/bits/conversational-ai/session-5/efficient-models-and-quantization): quadratic attention, SSMs, cascades, number formats and quantization.
- [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability): KV cache, GPU memory, latency, caching, routing cost, break-even and reliability patterns.
- [Choosing models](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) and the [Session 4 cheatsheet](/docs/bits/conversational-ai/session-4/cheatsheet), which these build on.
