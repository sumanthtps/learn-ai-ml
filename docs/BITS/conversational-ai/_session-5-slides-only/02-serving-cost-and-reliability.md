---
id: bits-conv-s5-serving-cost
title: "Running models: KV cache, GPU memory, latency, cost and reliability"
sidebar_label: "2 · Serving, cost and reliability"
sidebar_position: 2
slug: /bits/conversational-ai/session-5/serving-cost-and-reliability
description: "KV cache, GPU memory estimation, latency, token economics, prompt caching, self-hosting break-even, reliability and the bank-assistant case study."
tags: [bits, conversational-ai]
---

**In one line.** A model that answers well is not yet a service you can afford and rely on: the KV cache and the weights decide which GPUs you need, prefill and decode decide how fast the first word appears, token prices and caching decide the bill, and timeouts, fallbacks and human handoff decide what happens when something breaks.

:::tip Before you start
- You should know how attention works and why tokens are generated one at a time: see [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture) and [Choosing models](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts), and why long inputs and small number formats matter: see [Efficient models and quantization](/docs/bits/conversational-ai/session-5/efficient-models-and-quantization).
- You should know what a request does on its way to the model: see [Context assembly and architecture](/docs/bits/conversational-ai/session-4/context-memory-orchestration).
- Reading time about 30 minutes, plus 5 minutes to run the four demos.
- After this chapter you can size the KV cache and the GPU memory of a model, read a streamed response as prefill plus decode, price a workload with routing and caching, compare self-hosting with an API, and list the reliability patterns of a production assistant.
:::

:::note Source and status
This chapter covers the rest of the Lecture 3 slides. The class recording for it was not available, so statements the lecturer added in class are not included yet. The content comes from the course slides and the sources listed at the end. Prices, model names and benchmark figures are the course material's own (the deck is dated October to November 2026) and were not checked against any vendor page.
:::

## In brief

- **KV cache**: the keys and values of every earlier token, kept so that each new token costs one step instead of a full recomputation.
- **GPU memory** is weights plus KV cache plus activations. The weights are fixed, the KV cache grows with context length and batch size.
- **Latency** of a streamed answer is network and queue, then prefill (all input tokens at once), then decode (one token per step). The user feels the time to first token.
- **Cost** is tokens times price. Output tokens cost about five times input tokens, and cached input costs far less, so cap output and cache the static part of the prompt.
- **Self-hosting versus API**: start with an API. Self-host for data residency, a steady high volume or a custom model.
- **Reliability** is planned, not hoped for: bounded retries, fallbacks, circuit breakers, graceful degradation, safe repeats and human handoff.
- **Everyday picture**: a restaurant. The KV cache is the notes the waiter keeps about your table, GPU memory is the size of the kitchen, latency is how long until the first dish arrives, and reliability is what the restaurant does when the oven breaks.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| KV cache | Stored keys and values of earlier tokens, reused at every new step | 1.07 GB for Llama 2 7B at 2K context |
| Prefill | The first phase: all input tokens are processed in parallel | A long prompt makes this phase longer |
| Decode | The second phase: one new token per step, using cached keys and values | Tokens t2, t3, t4 appear one after another |
| Time to first token | Wait from sending the request to the first streamed token | 600 ms for the LLM step of a voice assistant |
| P50 and P99 | The latency that 50% and 99% of requests stay under | One slow request in fifty hides in the average but shows in P99 |
| Prompt caching | The provider reuses the processed static start of your prompt | Cache reads cost about 90% less |
| Routing | Sending each request to a small or a large model | 70% of turns to the small model |
| Break-even | The monthly volume at which two options cost the same | Self-hosting wins above roughly 10B tokens a month, by the course material |
| Circuit breaker | Stops calling a dependency that keeps failing, then tests it gradually | A dead payment tool is skipped for a while |
| Idempotent action | Doing it twice has the same effect as doing it once | A retry never charges the card twice |

## Why a KV cache is needed

- **Problem**: tokens are generated one at a time, and recomputing the keys and values of all earlier tokens at every step costs $O(n^2)$.
- **Without a KV cache (naive)**, each step redoes the work of every earlier step:
  - Token 1, "The": compute $Q_1, K_1, V_1$.
  - Token 2, "cat": compute $Q_1, K_1, V_1$ and $Q_2, K_2, V_2$ (recompute).
  - Token 3, "is": compute $Q_1, K_1, V_1, Q_2, K_2, V_2, Q_3, K_3, V_3$ (recompute all).
  - Token n: recompute everything for tokens $1$ to $n-1$.
  - The cost grows as $O(n^2)$ for $n$ tokens.
- **With a KV cache (optimised)**, each step computes only what is new:
  - Token 1, "The": compute $K_1, V_1$ and cache them.
  - Token 2, "cat": reuse $K_1, V_1$, compute $K_2, V_2$ and cache them.
  - Token 3, "is": reuse $K_1, K_2, V_1, V_2$, compute $K_3, V_3$.
  - Token n: reuse all cached K and V, compute only $K_n, V_n$.
  - Only the new K and V are computed, so the projection work is $O(n)$.

**Course material: the two ways to generate.**

```mermaid
flowchart LR
  subgraph N["Naive"]
    direction TB
    N1["Token 1<br/>compute K1 V1"] --> N2["Token 2<br/>recompute K1 V1<br/>compute K2 V2"]
    N2 --> N3["Token 3<br/>recompute K1 K2 V1 V2<br/>compute K3 V3"]
  end
  subgraph C["With KV cache"]
    direction TB
    C1["Token 1<br/>compute K1 V1<br/>store in cache"] --> C2["Token 2<br/>read K1 V1<br/>compute K2 V2, store"]
    C2 --> C3["Token 3<br/>read K1 K2 V1 V2<br/>compute K3 V3, store"]
  end
```

**Figure: the same three tokens, left without a cache and right with one. Look at the second line of each box: the naive column grows, the cached column always computes one new pair.**

- **Why only K and V are cached**:
  - **Query (Q)** changes with each new token position, so it must be recomputed.
  - **Keys (K) and values (V)** represent the previous context and are constant once computed, so they are computed once and reused for the rest of the sequence.
- **Sources** named for this part: Pope et al. (2023); Alammar and Grootendorst (2024), chapter 3.

## KV cache: the hidden memory consumer

- **The formula**: $M_{KV} = 2 \times \text{layers} \times \text{heads} \times d_\text{head} \times \text{seq}\_\text{len} \times \text{batch}\_\text{size} \times \text{bytes}\_\text{per}\_\text{element}$.
  - In words: two tensors (keys and values) per layer, each with one vector of size $d_\text{head}$ per head per token, for every token of every sequence in the batch, at the stored precision.
- **Example, Llama 2 7B (multi-head attention, MHA)**: 32 layers, 32 attention heads, $d_\text{head}$ 128, BF16 (2 bytes).
- **For a 2K context and batch 1**: $M_{KV} = 2 \times 32 \times 32 \times 128 \times 2048 \times 1 \times 2 = 1\,073\,741\,824$ bytes, about 1.07 GB (exactly 1 GiB). The weights are about 13.5 GB.
- **Scaling warning**: at 128K context and batch 8 the KV cache is about 550 GB, roughly 40 times the weights.
- **Grouped-query attention (GQA)** with 8 KV heads (Llama 3.1 8B) cuts that 4 times, to about 137 GB.
- **Sources** named: Touvron et al. (2023); Ainslie et al. (2023); Kwon et al. (2023).

| Setting | KV heads | Context | Batch | KV cache |
| --- | --- | --- | --- | --- |
| Llama 2 7B, MHA | 32 | 2K | 1 | about 1.07 GB |
| Llama 2 7B, MHA | 32 | 128K | 8 | about 550 GB |
| GQA with 8 KV heads | 8 | 128K | 8 | about 137 GB |

## GPU memory estimation

- **Three components decide whether a model fits on a GPU**: $M_\text{total} = M_\text{weights} + M_\text{KV-cache} + M_\text{activation}$.
- **Model weights are fixed**: $\text{parameters} \times \text{bytes}\_\text{per}\_\text{param}$.
  - 7B in BF16 is $7\text{B} \times 2 = 14$ GB.
  - 70B in NF4 (4-bit, half a byte per parameter) is $70\text{B} \times 0.5 = 35$ GB.
- **KV cache is dynamic**: it grows with sequence length and batch: $2 \times \text{layers} \times \text{heads} \times d_\text{head} \times \text{seq} \times \text{batch} \times 2$ bytes. Llama 2 7B at 2K context is about 1 GB.
- **Activations are temporary**: they exist only during the forward pass, as short-lived buffers reused layer by layer. Rule of thumb: at most 10 to 20% of the weights.
- **Example**: 7B in BF16 (14 GB) plus KV cache at 4K context (about 2 GB) plus activations (about 1 to 2 GB) is about 17 to 18 GB.
- **Sources** named: Pope et al. (2023); Kwon et al. (2023).

**Course material: the fit check.**

```mermaid
flowchart TB
  W["Weights<br/>parameters x bytes per parameter<br/>fixed"] --> T["Total memory"]
  K["KV cache<br/>grows with sequence and batch<br/>dynamic"] --> T
  A["Activations<br/>forward pass only<br/>10 to 20% of weights"] --> T
  T --> F{"Total below GPU memory?"}
  F -->|yes| OK["Fits: leave some headroom"]
  F -->|no| OPT["Quantise, shrink the KV cache,<br/>or split across GPUs"]
```

**Figure: weights are fixed, the KV cache and activations move with the workload. The decision at the end is the one the next section works through.**

## Hands-on: memory calculation for a 175B model

- **Task**: estimate the VRAM to serve a GPT-3-class 175B model.
- **Given configuration**:
  - Parameters: 175B.
  - Precision: BF16 (2 bytes per parameter).
  - Sequence length: 4,096 tokens.
  - Batch size: 4.
  - Layers, heads, $d_\text{head}$: 96, 96, 128.
- **Step 1, model weights**: $175\text{B} \times 2 \ \text{bytes} = 350$ GB.
- **Step 2, KV cache**: $2 \times 96 \times 96 \times 128 \times 4096 \times 4 \times 2$ is about 77 GB.
- **Step 3, activations**: $\text{batch} \times \text{seq} \times \text{hidden} \times \text{layers} \times 2 \ \text{bytes} = 4 \times 4\,096 \times 12\,288 \times 96 \times 2$ is about 39 GB, an upper bound. The hidden size 12,288 is $96 \ \text{heads} \times 128$.
- **Total VRAM required**: $350 + 77 + 39$ is about 466 GB.
- **Practical GPU setup in BF16**:
  - $8 \times$ A100 or H100 80 GB (640 GB) with tensor parallelism.
  - $6 \times 80$ GB (480 GB) also fits, with almost no headroom.
- **With FP8 weights**: $175 + 77 + 39$ is about 291 GB, which fits on $4 \times$ H100 80 GB (320 GB) with little headroom.
- **Source** named: Brown et al. (2020) for the 175B configuration; Pope et al. (2023).

```mermaid
flowchart LR
  C["175B, BF16, 4096 tokens<br/>batch 4, 96 layers"] --> W["Weights<br/>350 GB"]
  C --> K["KV cache<br/>77 GB"]
  C --> A["Activations<br/>39 GB"]
  W --> S["Total<br/>466 GB"]
  K --> S
  A --> S
  S --> G8["8 x 80 GB = 640 GB<br/>tensor parallel"]
  S --> G6["6 x 80 GB = 480 GB<br/>almost no headroom"]
  S --> FP["FP8 weights: 291 GB<br/>4 x 80 GB = 320 GB"]
```

**Figure: the three parts, their sum, and the three GPU setups the course material names.**

## Memory-efficient inference at scale (2026)

- **FlashAttention-3**:
  - Tiles attention into on-chip SRAM (the small, fast memory on the GPU chip).
  - 1.5 to 2 times faster than FlashAttention-2 on H100.
  - Memory is linear in sequence length.
  - Enables long (8K and above) contexts.
  - FlashAttention-4 (2026) targets Blackwell.
- **PagedAttention (vLLM)**:
  - Pages the KV cache in blocks.
  - KV waste falls from 60 to 80% to under 4%.
  - 2 to 4 times higher serving throughput.
  - Works with continuous batching.
  - Used in vLLM, TGI and TRT-LLM.
- **CPU and NVMe offloading**:
  - Spills weights or KV cache to CPU memory or SSD.
  - Fits models beyond GPU memory.
  - Much slower, because it is bound by the PCIe link.
  - FlexGen runs 175B on one 16 GB GPU.
  - For research and batch workloads.
- **Parallelism strategies**:
  - **Tensor parallelism (TP)**: split the weight matrices across GPUs (Megatron-LM style). Lower latency, with an all-reduce (a step where all GPUs combine their partial results) in every layer. Best within one node of 2 to 8 GPUs on NVLink.
  - **Pipeline parallelism (PP)**: split the transformer layers across GPUs, depth-wise. Higher throughput via micro-batching. Suits multi-node setups, and the idle "bubbles" need scheduling.
- **Recommendation**: FlashAttention plus PagedAttention as the baseline; tensor parallelism ($\text{TP} = 4$ to $8$) for 70B and larger.
- **Sources** named: Shah et al. (2024); Kwon et al. (2023); Sheng et al. (2023); Shoeybi et al. (2019); Zadouri et al. (2026).

```mermaid
flowchart TB
  M["Model too big or too slow<br/>for one GPU"] --> B["Baseline:<br/>FlashAttention + PagedAttention"]
  B --> Q{"70B or larger?"}
  Q -->|yes| TP["Tensor parallelism<br/>TP = 4 to 8, one node, NVLink"]
  Q -->|no| ONE["One GPU may be enough"]
  TP --> MN{"More than one node?"}
  MN -->|yes| PP["Add pipeline parallelism<br/>layers split across nodes"]
  MN -->|no| DONE["Serve"]
  B --> OFF["Offloading to CPU or NVMe<br/>only for research and batch work"]
```

**Figure: the recommendation of the course material as a decision path. The pipeline-parallel branch follows the "suits multi-node" remark.**

## Latency: anatomy of a streamed response

- **The timeline of one streamed answer**:
  - **Network and queue**: the request travels and waits for a free slot.
  - **Prefill**: all input tokens are processed in parallel.
  - **First token (t1)**: network, queue and prefill together are the **time to first token**.
  - **Decode**: one token per step (t2, t3, t4, t5 and so on), with the cached keys and values reused.
- **Decode reuses cached keys and values, so each new token needs one forward step.**
- **Four rules**:
  - Longer prompts mean a longer prefill: trim the context.
  - Report P50 and P99, not only averages.
  - Stream tokens to improve perceived speed.
  - Parallelise independent calls.
- **Sources** named: Alammar and Grootendorst (2024), chapter 3; Pope et al. (2023).

```mermaid
flowchart LR
  R["Request sent"] --> NQ["Network + queue"]
  NQ --> P["Prefill<br/>all input tokens in parallel"]
  P --> T1["t1"]
  T1 --> T2["t2"] --> T3["t3"] --> T4["t4"] --> T5["t5"] --> MORE["..."]
  NQ -.- TTFT["Time to first token<br/>network + queue + prefill"]
  P -.- TTFT
  T2 -.- DEC["Decode: one token per step,<br/>cached K and V reused"]
```

**Figure: a streamed response. The dotted labels mark which boxes make up the time to first token and which are decode.**

**Course material: a voice assistant's latency budget.**

| Voice assistant step | ms |
| --- | --- |
| Speech recognition | 300 |
| Retrieval | 150 |
| LLM first token | 600 |
| Speech synthesis, first audio | 200 |
| Network | 100 |
| Total | 1,350 |

```mermaid
flowchart LR
  U["User speaks"] --> A["Speech recognition<br/>300 ms"] --> RT["Retrieval<br/>150 ms"] --> L["LLM first token<br/>600 ms"] --> S["Speech synthesis,<br/>first audio<br/>200 ms"] --> NW["Network<br/>100 ms"] --> H["User hears<br/>1,350 ms in total"]
```

**Figure: the five steps add up to 1,350 ms. The LLM first token is the largest share, which is why trimming the prompt and streaming matter.**

## Token economics: understanding API costs

- **October 2026 pricing, in USD per 1M tokens (list prices), as given in the course material**:

| Model | Input | Output | Cached input | Context |
| --- | --- | --- | --- | --- |
| GPT-6.1 Sol (OpenAI) | \$2.00 | \$10.00 | \$0.10 | 1.05M |
| GPT-6 Luna (OpenAI) | \$0.10 | \$0.50 | \$0.01 | 1.05M |
| Claude Opus 5.5 (Anthropic) | \$4.00 | \$20.00 | \$0.20 | 1M |
| Claude Sonnet 5.5 (Anthropic) | \$2.00 | \$10.00 | \$0.10 | 1M |
| Claude Haiku 5.5 (Anthropic) | \$0.10 | \$0.50 | \$0.01 | 1M |
| Gemini 4 Argon (Google) | \$2.00 (†) | \$10.00 (†) | \$0.10 | 1M |
| DeepSeek V4.1-Flash (API) | \$0.30 | \$1.20 | \$0.006 | 1M |
| gpt-oss-120b (open, via hosts) | \$0.15 | \$0.60 | N/A | 128K |

- **Key observation**: output costs about 5 times input, and cache reads cost 90 to 95% less. So cap the output and cache the prompts.
- **Footnotes of the table**: GPT-6.x prices rise above 272K-token prompts; the Haiku 5.5 rate is for prompts up to 100K tokens; DeepSeek is shown at its peak rate. (†) Introductory until 30 November 2026, then \$4 input and \$20 output.
- **Sources** named: the Anthropic, OpenAI, Google and DeepSeek pricing pages (November 2026).

:::note Correction
Computed from the table's own numbers (demo 3 below), the cached-input discount is 95% for most rows but 98% for DeepSeek V4.1-Flash (\$0.006 against \$0.30), and the output-to-input ratio is 4 for DeepSeek and gpt-oss-120b, not 5. "About 5 times" and "90 to 95% less" hold for most rows, not all. The next section's worked example uses a 90% discount, a round figure for an illustrative \$3 price.
:::

## Prompt caching: up to 90% off repeated input

- **Idea**: reuse repeated context across requests.
- **How it works**:
  - **Cache static prompts**: system prompts, few-shot examples, large documents.
  - **Time to live (TTL)**: 5 minutes by default, with a 1 hour option (Anthropic); it varies by provider.
  - **Minimum prefix**: 1,024 tokens (Claude Sonnet; OpenAI).
  - **Discount**: about 90% on cache reads (Anthropic, OpenAI GPT-6); 95% (Gemini 4).
- **Cost example** (illustrative \$3 per 1M input tokens):
  - Without caching: $10\text{K}\ \text{tokens} \times 100 \ \text{requests} = 1\text{M}\ \text{tokens} \times \char36 3 = \char36 3.00$.
  - With caching, first request (a write, at 1.25 times the price): $10\text{K} \times \char36 3.75 / 1\text{M} = \char36 0.0375$.
  - The next 99 requests: $10\text{K} \times \char36 0.30 / 1\text{M} \times 99 = \char36 0.297$.
  - Total \$0.33, an 89% saving.
- **Optimisation strategies**:
  1. **Prompt structure**: static content first (system prompt, examples, documents), dynamic query last.
  2. **Cache invalidation**: any byte change before the breakpoint is a cache miss. Use fixed, versioned templates and no timestamps up front.
- **Sources** named: Anthropic (2025), prompt-caching docs; OpenAI (2025), prompt-caching guide.

```mermaid
flowchart TB
  REQ["Request:<br/>static prefix + dynamic query"] --> CHK{"Prefix identical to a<br/>cached one, inside the TTL,<br/>and at least 1,024 tokens?"}
  CHK -->|yes| HIT["Cache read<br/>about 0.10 x the input price"]
  CHK -->|no| MISS["Cache write<br/>1.25 x the input price"]
  HIT --> GEN["Process the dynamic query<br/>and generate"]
  MISS --> GEN
```

**Figure: what happens to the static part of a prompt. A single changed byte early in the prefix, such as a timestamp, sends every request down the "no" branch.**

## Cost worked example: routing at scale

- **Setting**: 80,000 turns per day.
- **Assumptions**: 2,000 input and 250 output tokens per turn. Illustrative prices per million tokens: large model \$3 in and \$15 out; small model \$0.30 in and \$1.50 out.

| Option (80,000 turns per day) | Per day | Per month |
| --- | --- | --- |
| Large model only | \$780 | \$23,400 |
| Small model only | \$78 | \$2,340 |
| 70% small, 30% large | \$288.60 | \$8,658 |

- **Further levers**: prompt caching, output caps and history trimming.
- **Detailed cost optimisation** comes in a later lecture of the course (named L11).
- **Sources** named: Ong et al. (2024); Chen et al. (2023). The prices are illustrative.

```mermaid
flowchart LR
  T["80,000 turns per day"] --> RT{"Router"}
  RT -->|"70%: 56,000 turns"| SM["Small model<br/>0.30 in, 1.50 out"]
  RT -->|"30%: 24,000 turns"| LG["Large model<br/>3 in, 15 out"]
  SM --> SUM["Per day: 54.60 + 234.00<br/>= 288.60 dollars"]
  LG --> SUM
```

**Figure: the 70/30 option. The per-day figures are worked out in demo 3 below.**

## Self-hosting versus API: break-even analysis

- **Indicative October 2026 costs; verify current pricing before deciding.**

| Factor | Managed API | Self-hosted (vLLM on H100 or B200) |
| --- | --- | --- |
| Upfront cost | \$0 | Rent: \$0. Buy: \$35 to 40K (H100), \$30 to 50K (B200) |
| Monthly at 1B input tokens | About \$2,000 (Sonnet 5.5 or GPT-6.1 Sol); about \$100 to 300 for small tiers | About \$1K to 4.5K per H100-month, plus DevOps |
| Maintenance | None: SLAs and updates included | DevOps and on-call (often \$8K to 12K per month) |
| Scalability | Instant, within rate limits | Rent: hours to days. Buy: 3 to 7 month lead times |
| Data privacy | Data is sent to the vendor | Full control: on-premises or private VPC |
| Latency | Variable, on shared capacity | Predictable on dedicated GPUs |
| Break-even point | Wins at most volumes | Steady volume of 10B tokens a month or more, data residency, or a custom model |

- **Rule of thumb**: start with APIs; self-host for residency, steady volume or custom models.
- **GPU rental, October 2026 (on-demand)**: H100 about \$2.90 per hour, H200 about \$5.30, B200 about \$8.80.
- **Sources** named: IntuitionLabs (2026); gpuperhour (2026); vendor pricing pages.

```mermaid
flowchart TB
  S["New workload"] --> R{"Data must stay on<br/>your own infrastructure?"}
  R -->|yes| SH["Self-host"]
  R -->|no| C{"Custom or fine-tuned<br/>model needed?"}
  C -->|yes| SH
  C -->|no| V{"Steady volume of<br/>10B tokens a month or more?"}
  V -->|yes| SH
  V -->|no| API["Start with a managed API"]
```

**Figure: the rule of thumb as a decision path. Any one of the three self-hosting reasons is enough, and the default is the API.**

:::note Added for this site
The course material states the 10B tokens a month threshold but not how it was derived. Demo 4 below derives a break-even from the course material's own inputs (H100 at \$2.90 per hour, DevOps at \$8K to 12K per month, API at about \$2,000 per 1B input tokens) plus one assumption of mine: 730 hours in a month. It counts input tokens only and ignores output tokens, utilisation, and the throughput of the GPUs, so it is a sketch, not a quote.
:::

## Reliability: planning for failure

| Pattern | What it means |
| --- | --- |
| Timeouts and retries | Bounded retries with backoff and jitter |
| Fallbacks | A second model or provider; a cached or templated answer |
| Circuit breakers | Stop calling a failing dependency; recover gradually |
| Graceful degradation | If a tool is down, answer from the knowledge base and say so |
| Safe repeats | Make actions idempotent so retries never double-charge |
| Human handoff | Escalate with full context when confidence is low |

- **Sources** named: Nygard (2018); Kleppmann (2017).

**Course material: the six patterns on one request path.** The six patterns are the course material's; putting them in one flow is an illustration.

```mermaid
flowchart TB
  Q["Request"] --> CALL["Call the model or tool<br/>with a timeout"]
  CALL --> OKQ{"Answer in time?"}
  OKQ -->|yes| CONF{"Confidence high enough?"}
  OKQ -->|no| RETRY{"Retries left?"}
  RETRY -->|yes| WAIT["Wait with backoff and jitter<br/>retry (safe: idempotent action)"]
  WAIT --> CALL
  RETRY -->|no| FB["Fallback: second model<br/>or cached or templated answer"]
  FB --> DEG["Graceful degradation:<br/>answer from the knowledge base<br/>and say so"]
  CONF -->|yes| DONE["Reply to the user"]
  CONF -->|no| HO["Human handoff<br/>with full context"]
  DEG --> DONE
```

**Figure: failures take the lower path, doubt takes the handoff. A circuit breaker sits in front of CALL and decides whether to call at all (next diagram).**

```mermaid
stateDiagram-v2
  [*] --> Closed
  Closed --> Open: failures pass a limit
  Open --> HalfOpen: after a wait
  HalfOpen --> Closed: a trial call succeeds
  HalfOpen --> Open: a trial call fails
```

**Figure: a circuit breaker.** Closed means calls go through. Open means calls are skipped and the fallback is used. Half-open lets a few trial calls through, which is the "recover gradually" of the course material.

:::note Added for this site
The three breaker states and their names are the standard pattern from the book the course material cites (Nygard, 2018). The course material itself says only "stop calling a failing dependency; recover gradually".
:::

## Case study: retail bank assistant

| Requirement | Design decision |
| --- | --- |
| Web, app, WhatsApp | Gateway with channel adapters |
| Account information | Authentication first, then tool calls (a later lecture, L4) |
| Policy questions | RAG over policy documents (later lectures L6 to L8) |
| Block a lost card | Fixed workflow with explicit confirmation |
| Disputes | Human handoff with a conversation summary |
| Budget \$15,000 per month | Router: small model for most turns |
| First reply under 2 seconds | Streaming, timeouts, fallback model |

- **Sources** named: Anthropic (2024); Nygard (2018); Ong et al. (2024). This is a design synthesis of the session.

```mermaid
flowchart LR
  CH["Web, app, WhatsApp"] --> GW["Gateway<br/>channel adapters"]
  GW --> AU["Authentication"]
  AU --> RT{"Router"}
  RT -->|"most turns"| SM["Small model<br/>streaming, timeouts,<br/>fallback model"]
  RT -->|"policy question"| RAG["RAG over<br/>policy documents"]
  RT -->|"account information"| TL["Tool calls"]
  RT -->|"block a lost card"| WF["Fixed workflow<br/>explicit confirmation"]
  RT -->|"dispute"| HU["Human handoff<br/>with conversation summary"]
```

**Figure: each requirement of the case study as a branch behind the gateway. Which branch uses the small model and which the large one is not stated, so the diagram does not say.**

## Key takeaways

- The LLM is one component; architecture decides reliability, speed and cost.
- Models are stateless: manage state and assemble context deliberately.
- Use the simplest orchestration pattern that works.
- Choose models by measured quality, latency, cost and privacy, and route between tiers.
- Size GPUs from weights plus KV cache; quantise and cache prompts to cut cost.
- Plan for failure: timeouts, fallbacks, graceful degradation, human handoff.

## Code you can run

:::warning Offline calculators
No GPU, model or provider is used. Each program is arithmetic on the numbers the course material states, so it checks the slide figures rather than measuring real hardware. The price and break-even results are only as good as the stated inputs. Run with the course Python (3.12, standard library only). All outputs below were printed by these programs.
:::

### Demo 1: why the KV cache exists, and how big it is

The first program counts key and value computations with and without a cache, then applies the KV formula to the Llama 2 7B example and its scaling warning.

```python
def projections_naive(n):
    return sum(range(1, n + 1))

def projections_cached(n):
    return n

for n in (1, 2, 3, 10, 100, 1000):
    print(f"n={n:5d}  naive K,V computations={projections_naive(n):7d}  cached={projections_cached(n):5d}")

def kv_bytes(layers, kv_heads, d_head, seq_len, batch, bytes_per):
    return 2 * layers * kv_heads * d_head * seq_len * batch * bytes_per

llama2 = dict(layers=32, kv_heads=32, d_head=128, bytes_per=2)
small = kv_bytes(seq_len=2048, batch=1, **llama2)
print("Llama 2 7B, 2K context, batch 1:", f"{small:,}", "bytes =", round(small / 1e9, 2), "GB =", small / 2**30, "GiB")

big = kv_bytes(seq_len=131072, batch=8, **llama2)
weights = 13.5e9
print("128K context, batch 8:", round(big / 1e9), "GB;", round(big / weights, 1), "x the 13.5 GB weights")

gqa = kv_bytes(seq_len=131072, batch=8, layers=32, kv_heads=8, d_head=128, bytes_per=2)
print("GQA with 8 KV heads:", round(gqa / 1e9), "GB;", big / gqa, "x smaller")

for seq in (1024, 2048, 4096, 8192):
    print("seq", seq, "->", round(kv_bytes(seq_len=seq, batch=1, **llama2) / 2**30, 2), "GiB")
```

```text
n=    1  naive K,V computations=      1  cached=    1
n=    2  naive K,V computations=      3  cached=    2
n=    3  naive K,V computations=      6  cached=    3
n=   10  naive K,V computations=     55  cached=   10
n=  100  naive K,V computations=   5050  cached=  100
n= 1000  naive K,V computations= 500500  cached= 1000
Llama 2 7B, 2K context, batch 1: 1,073,741,824 bytes = 1.07 GB = 1.0 GiB
128K context, batch 8: 550 GB; 40.7 x the 13.5 GB weights
GQA with 8 KV heads: 137 GB; 4.0 x smaller
seq 1024 -> 0.5 GiB
seq 2048 -> 1.0 GiB
seq 4096 -> 2.0 GiB
seq 8192 -> 4.0 GiB
```

**Reading the output**

- **Naive count**: for $n$ tokens the naive method does $1 + 2 + \dots + n$ computations, which is $n(n+1)/2$. At $n = 100$ that is 5,050 against 100 cached. At $n = 1000$ it is 500,500 against 1,000. The gap is the $O(n^2)$ against $O(n)$ of the course material.
- **1,073,741,824 bytes** is the slide figure, and it is exactly 1.0 GiB, which the course material rounds to 1.07 GB (decimal).
- **550 GB and 40.7 times**: at 128K context and batch 8 the cache is about 40 times the 13.5 GB of weights, as the scaling warning says.
- **GQA**: with 8 instead of 32 KV heads the cache is exactly 4.0 times smaller, 137 GB. The KV cache is also linear in context length: doubling the context doubles the cache (0.5, 1.0, 2.0, 4.0 GiB).
- **A wrong value** would show up as a number not divisible by 2: forgetting the leading 2 (keys and values) halves everything.

**Line by line**

- `projections_naive` sums 1..n because step k recomputes k pairs; `projections_cached` is just n.
- `kv_bytes` takes `kv_heads` rather than "heads" so the same function covers MHA (32) and GQA (8).
- `**llama2` unpacks the shared settings so only context length and batch change between calls.

### Demo 2: GPU memory, and the 175B hands-on

The second program rebuilds the slide's 7B and 70B weight sizes, then the 175B hands-on, and checks it against the 6, 8 and 4 GPU setups.

```python
import math

def kv(layers, heads, d_head, seq, batch, bytes_per=2):
    return 2 * layers * heads * d_head * seq * batch * bytes_per

print("7B BF16 weights:", 7e9 * 2 / 1e9, "GB")
print("70B NF4 weights:", 70e9 * 0.5 / 1e9, "GB")
kv_7b_4k = kv(32, 32, 128, 4096, 1) / 1e9
print("Llama 2 7B KV at 4K:", round(kv_7b_4k, 2), "GB")
weights_7b = 14.0
lo = weights_7b + 2 + 1
hi = weights_7b + 2 + 2
print("7B example total:", lo, "to", hi, "GB; activation rule 10-20% of weights =", round(weights_7b * 0.1, 1), "to", round(weights_7b * 0.2, 1), "GB")

params, bytes_per = 175e9, 2
seq, batch = 4096, 4
layers, heads, d_head = 96, 96, 128
hidden = heads * d_head
weights = params * bytes_per
kv_cache = kv(layers, heads, d_head, seq, batch)
activations = batch * seq * hidden * layers * 2
print("hidden size:", hidden)
print("weights GB:", weights / 1e9)
print("KV cache GB:", round(kv_cache / 1e9, 1))
print("activations GB:", round(activations / 1e9, 1))
total = (weights + kv_cache + activations) / 1e9
print("total GB (exact):", round(total, 1), " rounded parts 350+77+39 =", 350 + 77 + 39)

def gpus_needed(gb, per_gpu=80):
    return math.ceil(gb / per_gpu)

print("80 GB GPUs needed, BF16:", gpus_needed(total))
for count in (6, 8):
    cap = count * 80
    print(count, "x 80 GB =", cap, "GB, used", round(total / cap * 100, 1), "%, headroom", round(cap - total, 1), "GB")

fp8 = (175e9 * 1 + kv_cache + activations) / 1e9
print("FP8 total GB:", round(fp8, 1), " slide 175+77+39 =", 175 + 77 + 39)
print("80 GB GPUs needed, FP8:", gpus_needed(fp8), "-> 4 x 80 =", 320, "GB, headroom", round(320 - fp8, 1), "GB")
```

```text
7B BF16 weights: 14.0 GB
70B NF4 weights: 35.0 GB
Llama 2 7B KV at 4K: 2.15 GB
7B example total: 17.0 to 18.0 GB; activation rule 10-20% of weights = 1.4 to 2.8 GB
hidden size: 12288
weights GB: 350.0
KV cache GB: 77.3
activations GB: 38.7
total GB (exact): 466.0  rounded parts 350+77+39 = 466
80 GB GPUs needed, BF16: 6
6 x 80 GB = 480 GB, used 97.1 %, headroom 14.0 GB
8 x 80 GB = 640 GB, used 72.8 %, headroom 174.0 GB
FP8 total GB: 291.0  slide 175+77+39 = 291
80 GB GPUs needed, FP8: 4 -> 4 x 80 = 320 GB, headroom 29.0 GB
```

**Reading the output**

- **Weights**: 14 GB for 7B in BF16 and 35 GB for 70B in NF4, as stated.
- **7B example**: with the KV cache rounded to 2 GB and activations 1 to 2 GB, the total is 17 to 18 GB. The exact KV cache at 4K is 2.15 GB, and the 10 to 20% rule gives 1.4 to 2.8 GB of activations, a little more than the "1 to 2 GB" the course material uses. The answer is still roughly 17 to 20 GB.
- **175B**: weights 350 GB, KV cache 77.3 GB, activations 38.7 GB. The exact total is 466.0 GB and the rounded parts also give 466, so the slide arithmetic holds.
- **BF16 fit**: 6 GPUs of 80 GB is 480 GB, 97.1% full with 14 GB spare, which is the "almost no headroom" warning. 8 GPUs is 72.8% full.
- **FP8**: 291 GB, which needs 4 GPUs of 80 GB (320 GB) with 29 GB spare, a little headroom.
- **Not modelled**: real servers also need room for the framework and for memory fragmentation, so a 97% plan is risky in practice.

**Line by line**

- `hidden = heads * d_head` gives 12,288 without typing it, which confirms the slide's value.
- `activations` uses the slide's upper-bound formula ($\text{batch} \times \text{seq} \times \text{hidden} \times \text{layers} \times 2$), not a measurement.
- `gpus_needed` rounds up with `math.ceil`, because half a GPU cannot be bought.

### Demo 3: caching, routing and the price table

The third program reproduces the prompt-caching example and the routing table from their stated inputs, then varies the share sent to the small model.

```python
def cache_cost(tokens, requests, price_per_m, write_mult=1.25, read_mult=0.10):
    no_cache = tokens * requests * price_per_m / 1e6
    first = tokens * price_per_m * write_mult / 1e6
    rest = tokens * price_per_m * read_mult / 1e6 * (requests - 1)
    return no_cache, first, rest, first + rest

no_cache, first, rest, total = cache_cost(10_000, 100, 3.0)
print("without caching: $%.2f" % no_cache)
print("first request (write): $%.4f" % first)
print("next 99 (read): $%.3f" % rest)
print("with caching: $%.4f, saving %.1f%%" % (total, (1 - total / no_cache) * 100))

def per_turn(in_tokens, out_tokens, price_in, price_out):
    return in_tokens * price_in / 1e6 + out_tokens * price_out / 1e6

large = per_turn(2000, 250, 3.00, 15.00)
small = per_turn(2000, 250, 0.30, 1.50)
turns = 80_000
print("per turn large $%.5f, small $%.6f" % (large, small))

def report(name, daily):
    print("%-22s $%9.2f per day  $%10.2f per month" % (name, daily, daily * 30))

report("large only", large * turns)
report("small only", small * turns)
mix = 0.70 * small * turns + 0.30 * large * turns
report("70% small, 30% large", mix)
for share in (0.5, 0.7, 0.9):
    daily = share * small * turns + (1 - share) * large * turns
    print("small share %.0f%% -> $%.2f per month" % (share * 100, daily * 30))
print("saving vs large only: %.1f%%" % ((1 - mix / (large * turns)) * 100))
```

```text
without caching: $3.00
first request (write): $0.0375
next 99 (read): $0.297
with caching: $0.3345, saving 88.9%
per turn large $0.00975, small $0.000975
large only             $   780.00 per day  $  23400.00 per month
small only             $    78.00 per day  $   2340.00 per month
70% small, 30% large   $   288.60 per day  $   8658.00 per month
small share 50% -> $12870.00 per month
small share 70% -> $8658.00 per month
small share 90% -> $4446.00 per month
saving vs large only: 63.0%
```

**Reading the output**

- **Caching**: \$3.00 without, \$0.0375 for the write and \$0.297 for the 99 reads, \$0.3345 in total, which the slide rounds to \$0.33 and 89% (the exact saving is 88.9%).
- **Routing**: a large-model turn costs \$0.00975 and a small-model turn \$0.000975, exactly ten times less. 80,000 large turns are \$780 per day, \$23,400 per month; small only \$78 and \$2,340; the 70/30 mix \$288.60 and \$8,658. All three match the table.
- **Sensitivity**: the saving is 63.0% at 70% small. At 50% small the bill is \$12,870 per month, at 90% it is \$4,446. The router's share decides the bill, so measure it.
- **Months**: the table's monthly column is the daily column times 30.
- **Not modelled**: the small model's answers may be worse. A router that sends hard turns to the small model saves money and loses quality, which the figures do not show.

**Line by line**

- `cache_cost` takes the write and read multipliers as arguments, 1.25 and 0.10, the values of the slide's example.
- `per_turn` divides by one million because prices are per million tokens.
- The mix is computed as shares of the two daily totals, which is equivalent to the 70% and 30% weighted average of per-turn prices.

### Demo 4: latency budget, tail latency and a break-even sketch

The last program adds up the voice-assistant budget, shows why P99 differs from the mean, and derives the break-even volume from the course material's inputs. The 730 hours per month, the 4-GPU setup and the latency samples are my assumptions, not course figures.

```python
HOURS_PER_MONTH = 730
H100_RATE = 2.90
API_PER_BILLION = {"Sonnet 5.5 / GPT-6.1 Sol": 2000, "small tier (low)": 100, "small tier (high)": 300}
DEVOPS = (8000, 12000)

def selfhost_monthly(gpus, devops):
    return gpus * H100_RATE * HOURS_PER_MONTH + devops

print("one H100 for a month: $%.0f" % (H100_RATE * HOURS_PER_MONTH))
for gpus in (1, 4):
    for devops in DEVOPS:
        fixed = selfhost_monthly(gpus, devops)
        row = []
        for name, price in API_PER_BILLION.items():
            row.append("%s: %.1fB" % (name, fixed / price))
        print("%d GPU, devops $%5d, fixed $%7.0f -> break-even tokens per month  %s" % (gpus, devops, fixed, "; ".join(row)))

print()
for volume in (1, 5, 10, 20):
    api = volume * API_PER_BILLION["Sonnet 5.5 / GPT-6.1 Sol"]
    host = selfhost_monthly(4, 10000)
    print("%2dB tokens/month: API $%6d  self-host (4 GPU, $10K devops) $%.0f  cheaper: %s" % (volume, api, host, "self-host" if host < api else "API"))

print()
steps = {"Speech recognition": 300, "Retrieval": 150, "LLM first token": 600, "Speech synthesis, first audio": 200, "Network": 100}
total = sum(steps.values())
for name, ms in steps.items():
    print("%-30s %4d ms  %4.1f%%" % (name, ms, ms / total * 100))
print("total", total, "ms")

latencies = [600] * 98 + [4000] * 2
ordered = sorted(latencies)
print("mean", sum(latencies) / len(latencies), "P50", ordered[49], "P99", ordered[98], "max", ordered[-1])
```

```text
one H100 for a month: $2117
1 GPU, devops $ 8000, fixed $  10117 -> break-even tokens per month  Sonnet 5.5 / GPT-6.1 Sol: 5.1B; small tier (low): 101.2B; small tier (high): 33.7B
1 GPU, devops $12000, fixed $  14117 -> break-even tokens per month  Sonnet 5.5 / GPT-6.1 Sol: 7.1B; small tier (low): 141.2B; small tier (high): 47.1B
4 GPU, devops $ 8000, fixed $  16468 -> break-even tokens per month  Sonnet 5.5 / GPT-6.1 Sol: 8.2B; small tier (low): 164.7B; small tier (high): 54.9B
4 GPU, devops $12000, fixed $  20468 -> break-even tokens per month  Sonnet 5.5 / GPT-6.1 Sol: 10.2B; small tier (low): 204.7B; small tier (high): 68.2B

 1B tokens/month: API $  2000  self-host (4 GPU, $10K devops) $18468  cheaper: API
 5B tokens/month: API $ 10000  self-host (4 GPU, $10K devops) $18468  cheaper: API
10B tokens/month: API $ 20000  self-host (4 GPU, $10K devops) $18468  cheaper: self-host
20B tokens/month: API $ 40000  self-host (4 GPU, $10K devops) $18468  cheaper: self-host

Speech recognition              300 ms  22.2%
Retrieval                       150 ms  11.1%
LLM first token                 600 ms  44.4%
Speech synthesis, first audio   200 ms  14.8%
Network                         100 ms   7.4%
total 1350 ms
mean 668.0 P50 600 P99 4000 max 4000
```

**Reading the output**

- **Voice budget**: $300 + 150 + 600 + 200 + 100 = 1\,350$ ms. The LLM first token is 44.4% of it, the largest share.
- **Tail latency**: with 98 requests at 600 ms and 2 at 4,000 ms (made-up numbers), the mean is 668 ms and P50 is 600 ms, but P99 is 4,000 ms. The average hides the slow requests that users remember.
- **One H100 for a month**: $\char36 2.90 \times 730 = \char36 2\,117$, inside the \$1K to 4.5K range of the slide.
- **Break-even against a \$2,000-per-billion API**: 5.1 to 7.1 billion tokens a month with one GPU, and 8.2 to 10.2 billion with four GPUs plus DevOps. This lands near the course material's 10B threshold when more than one GPU is needed.
- **Against a small-tier API** (\$100 to 300 per billion), the break-even is 34 to 205 billion tokens a month. Self-hosting rarely beats the cheap tiers, which is why the rule of thumb says to start with an API.
- **Not modelled**: whether four H100s can actually serve 10B tokens a month. Throughput depends on the model and the batch, and the course material does not give it.

**Line by line**

- `selfhost_monthly` is GPU rent plus a fixed DevOps cost, so break-even is that fixed cost divided by the API price per token.
- `ordered[49]` and `ordered[98]` pick the 50th and 99th of 100 sorted values, simple versions of P50 and P99.

## Common mistakes

- **Mistake: sizing a GPU from the weights alone.** It feels right because the model file has a size. The KV cache grows with context and batch, and at long context it can be many times the weights. Add all three terms and keep headroom.
- **Mistake: trusting the average latency.** It feels right because one number is easy to report. A few slow requests are invisible in a mean. Report P50 and P99, and measure time to first token separately from the total.
- **Mistake: putting the changing part of the prompt first.** A timestamp or user name at the top changes the prefix, so every request is a cache miss. Put static content first and the dynamic query last.
- **Mistake: self-hosting because the per-token price looks lower.** It feels right when you compare GPU rent with API prices only. DevOps, on-call and idle GPUs dominate at low volume. Start with the API and self-host for residency, steady volume or a custom model.
- **Mistake: retrying actions blindly.** It feels right because a retry fixes a flaky network. If the action charges a card, a retry can charge twice. Make actions idempotent, bound the retries and back off.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Why are only keys and values cached, not queries?</summary>

A query belongs to the position being generated now and changes at every step, so a stored query would never be reused. Keys and values describe tokens already seen and do not change, so they are computed once and read at every later step.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A 7B model in BF16 needs how much memory for weights? And a 70B model in NF4?</summary>

$7\text{B} \times 2 \ \text{bytes} = 14$ GB. NF4 is 4 bits, half a byte, so $70\text{B} \times 0.5 = 35$ GB.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A voice assistant has to answer within 1,500 ms and its steps total 1,350 ms. Where would you look first to save time, and why?</summary>

The LLM first token is the largest share at 600 ms (44%). Trim the context to shorten prefill, and stream so the user hears something sooner. Independent calls such as retrieval and a second tool can run in parallel instead of one after the other.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Without running code, estimate the monthly cost of 80,000 turns a day if 90% go to the small model. Use the routing example's per-turn prices.</summary>

A small turn costs \$0.000975 and a large turn \$0.00975. The daily cost is $80\,000 \times (0.9 \times 0.000975 + 0.1 \times 0.00975) = 80\,000 \times 0.001853 = \char36 148.20$, so about \$4,446 per month. Demo 3 prints the same figure.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does 466 GB fit on 6 GPUs of 80 GB on paper but 8 GPUs is the practical recommendation?</summary>

$6 \times 80 = 480$ GB leaves 14 GB, 97% full, with almost no headroom for fragmentation, the framework or a longer request. 8 GPUs (640 GB) also match tensor parallelism, which splits work evenly in powers of two, though the course material gives only the headroom reason.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Cache reads cost 90% less, yet the example saves only 89%. Where does the missing percentage go?</summary>

The first request is a cache write at 1.25 times the normal price. That one request costs \$0.0375 instead of \$0.03, and it is paid on top of the 99 cheap reads. Total \$0.3345 against \$3.00 saves 88.9%, not 90%. With more requests per cache lifetime the saving approaches 90%.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The bank assistant must stay under \$15,000 a month. If it had the traffic of the routing example, would it fit, and what would break the budget?</summary>

The 70/30 option costs \$8,658 per month, so it fits with room to spare. At 50% small the bill is \$12,870, still inside, but the large-model-only option at \$23,400 is not. The assumption that breaks the budget is the share routed to the small model, or longer prompts and outputs than 2,000 and 250 tokens. The case study does not state the traffic, so this is an illustration only.

</details>

## Go deeper

The course material lists these sources for this part. They were not opened again for these notes, so check the details in the originals.

- Pope et al. (2023), Efficiently scaling transformer inference, MLSys: KV cache and decode.
- Kwon et al. (2023), PagedAttention (vLLM), SOSP.
- Ainslie et al. (2023), GQA: grouped-query attention, EMNLP.
- Shah et al. (2024), FlashAttention-3, NeurIPS; Zadouri et al. (2026), FlashAttention-4, arXiv:2603.05451.
- Sheng et al. (2023), FlexGen, ICML; Shoeybi et al. (2019), Megatron-LM, arXiv:1909.08053.
- Brown et al. (2020), Language models are few-shot learners, NeurIPS; Touvron et al. (2023), Llama 2, arXiv:2307.09288.
- Ong et al. (2024), RouteLLM, arXiv:2406.18665; Chen, Zaharia and Zou (2023), FrugalGPT, arXiv:2305.05176.
- Nygard (2018), Release It!, 2nd ed.; Kleppmann (2017), Designing Data-Intensive Applications.
- Anthropic (2025), prompt caching and pricing, platform.claude.com; OpenAI (2025), prompt caching guide.
- Anthropic (2024), Building effective agents; Alammar and Grootendorst (2024), Hands-On Large Language Models, chapter 3.
- GPU rental and cost figures: IntuitionLabs (2026); gpuperhour (2026); vendor pricing pages.

## Check yourself

- I can explain why generation without a KV cache costs $O(n^2)$ and with one $O(n)$, and why only K and V are cached.
- I can compute the KV cache size from layers, heads, $d_\text{head}$, sequence length, batch and bytes per element.
- I can estimate GPU memory as weights plus KV cache plus activations, and say how many 80 GB GPUs a 175B model needs in BF16 and FP8.
- I can name FlashAttention, PagedAttention, offloading, tensor parallelism and pipeline parallelism and what each buys.
- I can split a streamed response into network and queue, prefill and decode, and say why P99 matters.
- I can price a workload with routing and prompt caching and say what breaks the saving.
- I can say when to start with an API and when to self-host.
- I can list the six reliability patterns and say what each protects against.

## Where to go next

- Previous: [Efficient models and quantization](/docs/bits/conversational-ai/session-5/efficient-models-and-quantization), for number formats and cascades.
- Back to the overview: [Course map](/docs/bits/conversational-ai/course-map).
- Related: [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques), where the cost of long prompts and examples starts, and [Choosing models](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) for the model tiers that routing chooses between.
