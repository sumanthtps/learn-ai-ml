---
id: bits-llm-ram-s8-phases
title: "Prefill against decode, and internal against external memory fragmentation"
sidebar_label: "4 · Prefill, decode, fragmentation"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/session-8-by-ram/prefill-decode-fragmentation
description: "Sample questions 4 and 5 worked in full: why prefill is compute-bound and decode is memory-bandwidth-bound, the ratio of arithmetic to weight streaming with numbers, and how static allocation causes internal and external fragmentation and out-of-memory errors."
tags: [bits, llm, revision, inference]
---

import Infographic from '@site/src/components/Infographic';
import BitsPrefillDecodeLab from '@site/src/components/viz/BitsPrefillDecodeLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026.

**In one line.** Prefill handles many tokens per pass and is limited by arithmetic, decode handles one token per pass and is limited by memory bandwidth, and reserving a full-length block for every request wastes memory inside blocks and between them.

:::tip Before you start

- [The KV cache by hand](/docs/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache) and [what fits on the GPU](/docs/bits/llm-for-gen-ai/session-6-by-ram/gpu-memory) from Session 6.
- [PagedAttention](/docs/bits/llm-for-gen-ai/session-6-by-ram/paged-attention), the fix for fragmentation.
- Reading time: about 35 minutes. After this chapter you can:
  - explain in two or three lines why prefill is compute-bound and decode is memory-bound;
  - compute the ratio of arithmetic to weight streaming for both phases;
  - define internal and external fragmentation and say how they reduce throughput.

:::

:::note Source and status

- Follows the class of 12 December 2026 from the prefill question to the fragmentation question, with slides 13 and 14 of the sample-question deck and the fragmentation figure of the Session 6 deck.
- Code ran with Python 3.12. The lab was type-checked and cross-checked against the Python numbers. It was not opened in a browser.

:::

## In 30 seconds

- A truck driver who fetches a heavy load once and then unloads many boxes is busy unloading. A driver who fetches the same load to move one box each trip spends the day driving.
- Prefill is the first driver. Decode is the second.
- A car park that gives every car a full-size coach bay wastes space in each bay, and the leftover gaps are too small for a coach.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Prefill | Processing the whole prompt in one forward pass | 6 tokens at once |
| Decode | Producing one new token per forward pass | 1 token at a time |
| Compute-bound | Limited by how fast the chip does arithmetic | Prefill |
| Memory-bandwidth-bound | Limited by how fast data moves from VRAM | Decode |
| Weight streaming | Reading all the weights from VRAM into the compute units | Once per pass |
| Internal fragmentation | Reserved space inside a block that is never used | 3,596 idle slots |
| External fragmentation | Free space scattered in pieces too small to use | 600 + 400 + 300 |

## Background from the Session 6 slides

### Why inference efficiency matters, and the two phases

- Training is a **one-time** cost. Inference is **repeated** many times.
- In training you see all tokens and can parallelise over the sequence. In inference you must generate **sequentially**, so compute is harder to use fully.

<Infographic
  src="/img/bits-llm-ram-s8/s8-two-phase.png"
  alt="A table: prefill processes the entire prompt at once and is compute-bound and parallel across tokens, decode generates one token per step using the keys and values of all previous tokens and is memory-bandwidth-bound and serial per request. Below, a sketch of the prompt Is apple a fruit going through LLM iteration 1, then answer tokens Yes, it, is, EOS through iterations 2, 3 and 4."
  caption="Where to look: 1. the table: Prefill against Decode. 2. the sketch: the prompt goes in together at iteration 1, then one token comes out per iteration."
/>

- The sketch shows the example prompt "Is apple a fruit?". Its four tokens go in together at iteration 1, the **time to first token**. Then each iteration produces one answer token ("Yes", "it", "is", end of sequence), the **time per output token**.

### The GPU and its memory levels

<Infographic
  src="/img/bits-llm-ram-s8/s8-gpu-architecture.png"
  alt="An A100 80GB diagram. On-chip SRAM of about 19 terabytes per second and 40 MB of L2 cache. HBM2e VRAM of 80 GB at 2.0 terabytes per second holding the LLM weights and the KV cache. CPU DRAM at 64 GB per second over PCIe, more than 1 TB. Overflow to the CPU is about 31 times slower."
  caption="Where to look: 1. the arrow marked 2.0 TB/s bottleneck between SRAM and VRAM. 2. the 70B weights box: FP32 280 GB no fit, FP16 140 GB no fit, INT8 70 GB barely, INT4 35 GB fits. 3. the right column: each level is slower and larger."
/>

- On an 80 GB A100 the on-chip SRAM is fast (about 19 TB/s) and tiny (40 MB of L2 cache). The HBM or VRAM is 80 GB at about 2.0 TB/s. CPU memory is over 1 TB but only about 64 GB/s over PCIe.
- Overflowing to the CPU is about $2000 / 64 \approx 31$ times slower than staying in HBM, and about $19000 / 64 \approx 297$ times slower than SRAM.
- **All weights are streamed from HBM on every forward pass.** That is the origin of the decode bottleneck.

### What fills the memory

<Infographic
  src="/img/bits-llm-ram-s8/s8-memory-table.png"
  alt="A table of inference memory for Llama 2 7B, Qwen3-8B and GPT-3 175B: parameters, weights, KV cache, total and what they fit on."
  caption="Where to look: the Total row is weights plus KV cache. The last row says what hardware holds it."
/>

| Component | Llama 2 7B | Qwen3-8B | GPT-3 175B |
| --- | --- | --- | --- |
| Parameters | 7B | 8.2B | 175B |
| Weights | 14.0 GB | 16.4 GB | 350.0 GB |
| KV cache | 2.0 GB | 4.5 GB | 9.0 GB |
| Total | about 16.0 GB | about 20.9 GB | about 359.0 GB |
| Fits on | 1 A100 40 GB | 1 A100 40 GB | 5 A100 80 GB at least |

- Two things dominate GPU memory: **model weights** and the **KV cache**. Weights $=$ number of parameters $\times$ bytes per number.
- Check: $7\text{ B} \times 2 = 14\text{ GB}$ for 16-bit weights.
- A **70B** model: 280 GB in FP32. A 500-token reply means **500 loops**, each a forward pass through billions of operations, streaming all 70B parameters through compute 500 times. So inference is fundamentally memory-bandwidth-bound, which is why quantisation, KV caching and speculative decoding exist.

<Infographic
  src="/img/bits-llm-ram-s8/s8-memory-training-inference.png"
  alt="A chart of memory needed for training (weights, gradients, optimiser states, activations, FP32 master weights) against inference (weights, KV cache, temporary activations in FP16, INT8 or INT4), with three bullet points."
  caption="Where to look: 1. the Training row has four blocks, the Inference row has three. 2. the bullets below say why training needs more."
/>

- Training needs FP32 for the optimiser states, because Adam stores the first and second moments in full precision, even when the forward pass runs in FP16 (mixed precision).
- Training memory is **higher** than inference for the same model.
- Inference drops all of that, and can go lower still with quantisation: FP16 or BF16 for standard serving, INT8 (2 times smaller), INT4 (4 times smaller).

## Sample question 4: why prefill is compute-bound and decode is memory-bound

- The question: the prefill phase is compute-bound and the decode phase is memory-bandwidth-bound, **even on the same model and the same GPU**. Explain in 2 to 3 lines why. Refer to (i) how many tokens are processed per forward pass in each phase and (ii) the ratio of arithmetic to weight streaming.
- The example: a 7-billion-parameter model on one GPU. Use it for prefill and for decode.

### What each phase does

- **Prefill** is the input prompt. The tokens of the prompt can be processed **in parallel**, because the entire prompt is available and there is more than one token.
- **Decode** always generates only the **next token**.
- Example prompt: "compute these numbers using algebraic methods, and I need the sum of two and two". The whole sequence of prompt tokens is passed in prefill. In decode the answer "the answer of this sum is 4" comes out token by token.

### Prefill: weights streamed once

- The entire prompt is processed in **a single forward pass**, with matrix multiplication on all tokens at once.
- The model weights are **streamed from VRAM once**. The arithmetic done with those weights **scales with the number of tokens**.
- So compute is high relative to weight movement. The bottleneck is **arithmetic**: the phase is **compute-bound**. If the chips are slow at arithmetic, it takes longer. If they are fast, it is quicker.
- The high-bandwidth memory is crossed **once**. After that everything is computed in the compute units' SRAM.

### Decode: weights streamed every token

- In decode, **every token** that is created must pass through the HBM layer. The **same full model weights** are streamed from VRAM to SRAM at each step.
- The arithmetic for a single token finishes quickly. The compute units sit **idle**, waiting for the next weight stream.
- So data movement dominates. The phase is **memory-bandwidth-bound**.
- In short: prefill is SRAM or compute-bound. Decode is HBM or memory-bandwidth-bound.
- Two to three lines is exactly the model answer. Do not write more than is necessary.

<Infographic
  src="/img/bits-llm-ram-s8/prefill-decode.svg"
  alt="Two cards. Prefill, six tokens in one pass: streaming weights once takes 2 microseconds, arithmetic takes 6, ratio 3.0, compute-bound. Decode, one token per pass: streaming six times takes 12 microseconds, arithmetic takes 6, ratio 0.5, memory-bandwidth-bound."
  caption="Where to look: 1. the streaming line: once against six times. 2. the arithmetic line: the same 6 microseconds in both. 3. the ratio line decides the label."
/>

### The ratio of arithmetic to weight streaming

- "Resulting ratio of arithmetic to weight streaming" means: how long the arithmetic takes compared with how long it takes to stream the weights.
- In decode the arithmetic happens very fast and the weight streaming happens slowly. The numerator is small and the denominator is large.
- The numbers as originally given, restated:
  - **Prefill, six tokens at once.** The weights stream once, in 2 microseconds. The arithmetic for the six takes about 2 microseconds. Ratio: $2 / 2 = 1$.
  - **Decode, one token per pass.** Each token needs the weights streamed again: 2 microseconds each. For six tokens the streaming is $6 \times 2 = 12$ microseconds. The arithmetic is about 1 microsecond per token, 6 in all. Ratio: $6 / 12 = 0.5$, or 50%.
- The point to deliver: the ratio is about 1 or more in prefill, and well below 1 in decode.

:::note Correction

- The original numbers use two different arithmetic costs: 2 microseconds for six tokens in prefill, but 1 microsecond **per token** in decode. That is not a like-for-like comparison.
- With one cost of 1 microsecond **per token** and 2 microseconds per weight stream: prefill arithmetic is $6 \times 1 = 6$ and the stream is $2$, ratio $3.0$. Decode arithmetic is $6$ and streaming is $12$, ratio $0.5$.
- Either way the conclusion is the same: the ratio is higher in prefill than in decode, and decode falls below 1.
- The name of the GPU in the recording is unreadable. It does not affect the answer.

:::

:::note Added for this site

- A rule of thumb behind the ratio. Each parameter costs about 2 floating-point operations per token and, in 16-bit storage, 2 bytes to read. So decode does about 1 operation per byte read, while prefill with $T$ tokens does about $T$ operations per byte read. GPUs can do many operations per byte, so 1 is memory-bound and large $T$ is compute-bound.

:::

### FlashAttention fits this picture

- Is FlashAttention an extension of this idea? Yes. It reduces the traffic across the same HBM link, so it helps where the link is the limit.

## Sample question 5: internal and external fragmentation

- The setting: a **multi-tenant** LLM inference gateway uses a **traditional static allocation** policy. Every incoming request is pre-allocated **one contiguous chunk** of GPU memory sized for the system's maximum context length, here **4,096 tokens**.
- Without any other optimisation, every new request gets 4,096 tokens' worth of memory.
- The gateway has frequent **out-of-memory rejections**, although the log says the total free GPU memory is enough. For example the log may show 64 GB free in total, and requests are still turned away.
- The question: define the two types of fragmentation under this scheme and explain how they degrade throughput.

<Infographic
  src="/img/bits-llm-ram-s8/s8-fragmentation.png"
  alt="A row of memory slots. Request A has 3 prompt slots, 2 slots for generated tokens and 3 reserved slots, then 2040 slots never used, marked internal fragmentation. After a gap marked external fragmentation comes request B with its own slots."
  caption="Where to look: 1. request A at the left: used slots, reserved slots, and the long run of 2040 unused slots (internal). 2. the gap before request B (external)."
/>

### Internal fragmentation

- When you pre-allocate a contiguous space for each request, you have allotted a full block **assuming the whole token length will be used**.
- In the slide's example, "Artificial Intelligence is ..." is a short query, and the rest of the space is never used.
- Internal fragmentation is **due to the unknown output length**. You do not know how many tokens will be generated, and the model may emit an end-of-sentence token early.
- Model answer: it happens **within a single chunk**. If the request needs only 500 tokens, the memory for the remaining $4096 - 500 = 3{,}596$ tokens is **idle, reserved and unusable** by any other request.
- That is $3596 / 4096 = 87.8\%$ of the block.

### External fragmentation

- The slide labels it as due to **non-uniform per-request maximum lengths**.
- A new request B needs its own contiguous block. If you cannot find that many contiguous slots in the gap, you must start from another place in memory, and the left-over memory goes unused.
- Model answer: it happens **across the global memory pool over time**. Requests of different lengths finish at different times and leave **small scattered pockets** of free memory.
- Even if the total of the pockets is enough for a new request, the request is **rejected with an out-of-memory error**, because no single gap is large enough.
- Example from the Session 6 slides: free gaps of 600, 400 and 300 tokens total 1,300. A new request needs 2,048 **contiguous** slots. The largest gap is 600, so it does not fit.

### How they degrade throughput

- Memory is reserved but idle, so fewer requests fit in the GPU at once.
- Out-of-memory rejections turn away requests that would have fitted if memory were not scattered.
- Fewer requests running together means lower throughput and a GPU that waits.

:::note Correction

- The recording says "2 bytes" and "2048 bytes" at one point where it means **tokens**' worth of cache slots, not bytes. The arithmetic is the same.

:::

### The remedy

- [PagedAttention](/docs/bits/llm-for-gen-ai/session-6-by-ram/paged-attention) stores the cache in fixed-size blocks that need not be contiguous. A request takes the next free block when it grows. That removes both kinds of waste.

## Code you can run

First the two ratios, using one consistent arithmetic cost per token.

```python
def phase(tokens, stream_us, arith_us_per_token):
    prefill_ratio = tokens * arith_us_per_token / stream_us
    decode_ratio = arith_us_per_token / stream_us
    return prefill_ratio, decode_ratio

p, d = phase(6, 2, 1)
print("prefill arithmetic / streaming", p, "decode", d)
print("decode stream time for 6 tokens", 6 * 2, "us, arithmetic", 6 * 1, "us")

reserved, used = 4096, 500
print("internal fragmentation", reserved - used, "tokens idle,", round((reserved - used) / reserved * 100, 1), "percent of the block")
gaps = [600, 400, 300]
print("free in total", sum(gaps), "largest gap", max(gaps), "request needs 2048, fits:", max(gaps) >= 2048)
```

**Reading the output.**

- `prefill arithmetic / streaming 3.0 decode 0.5`: prefill is well above 1, decode below 1.
- `decode stream time for 6 tokens 12 us, arithmetic 6 us`: six separate weight streams.
- `internal fragmentation 3596 tokens idle, 87.8 percent of the block`: the model answer's number.
- `free in total 1300 largest gap 600 request needs 2048, fits: False`: plenty of total memory, no usable gap.

**Line by line.**

- `tokens * arith_us_per_token / stream_us`: prefill does the arithmetic for all tokens against **one** stream.
- `arith_us_per_token / stream_us`: decode does one token's arithmetic against one stream.
- `max(gaps) >= 2048` is the check for contiguity: the largest gap, not the sum, decides.

## Lab: prefill against decode

<BitsPrefillDecodeLab />

**What each control does.**

- **tokens**: the number of tokens processed together in prefill and generated one by one in decode.
- **weight streaming per pass (us)**: time to read all weights once.
- **arithmetic per token (us)**: time to compute one token.
- **show data**: streaming, arithmetic, ratio and the limit for each phase.

**Try it yourself.**

1. Keep the defaults (6 tokens, 2 and 1 microseconds). Prefill streams for 2 and computes for 6, ratio 3.0, compute-bound. Decode streams for 12 and computes for 6, ratio 0.5, memory-bandwidth-bound.
2. Set tokens to 1. Prefill and decode become the same: ratio 0.5. A one-token prompt cannot reuse the weight stream, so prefill loses its advantage.
3. Set tokens to 32 and keep the others. Prefill ratio is 16.0, decode stays at 0.5. Raise arithmetic per token to 2: decode reaches 1.0. A slower chip pushes decode towards compute-bound, but only a prefill with many tokens is far from memory-bound.

## Common mistakes

1. **Saying decode is slow because it does more arithmetic.**
   - It feels right because decode takes longer overall.
   - Instead: decode does less arithmetic per pass. It waits on the weight stream.
2. **Saying prefill streams the weights once per token.**
   - It feels right because decode does.
   - Instead: prefill streams them once for the whole prompt.
3. **Mixing up the two fragmentation types.**
   - It feels right because both waste memory.
   - Instead: internal is unused space inside a reserved block. External is free space scattered between blocks.
4. **Adding the free gaps to decide if a request fits.**
   - It feels right because total free memory is enough.
   - Instead: a contiguous request needs one gap big enough.

## Practice questions

:::note Added for this site

- The class gave questions 4 and 5 and their model answers. These extra questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> In one line, why is decode memory-bandwidth-bound?</summary>

- Each pass handles one token but must stream all the weights from VRAM, so the compute units wait for data.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A request reserves 2,048 slots and uses 200. How many slots are internally fragmented?</summary>

- $2048 - 200 = 1{,}848$ slots.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A prompt of 20 tokens, 3 microseconds per weight stream and 1 microsecond of arithmetic per token. Give the prefill ratio and the decode ratio.</summary>

- Prefill: $20 \times 1 / 3 = 6.67$. Decode: $1 / 3 = 0.33$.
- Prefill is compute-bound, decode memory-bound.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Free gaps of 900, 700 and 500 slots. Can a request that needs 1,500 contiguous slots run?</summary>

- Total free is $2{,}100$, which looks enough.
- The largest gap is $900 < 1500$, so it cannot run. This is external fragmentation.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> What would you change so that both kinds of fragmentation shrink?</summary>

- Use paged allocation: fixed-size cache blocks that need not be contiguous, handed out as a request grows.

</details>

## Go deeper

- The slides credit the figure of fragmentation to a blog post on PagedAttention. It was not re-opened for this page.

## Check yourself

- I can explain prefill and decode in two or three lines with the ratio.
- I can compute both ratios from given times.
- I can define internal and external fragmentation and give the throughput effect.

## Where to go next

- Next: [Sampling, the generation loop and activations](/docs/bits/llm-for-gen-ai/session-8-by-ram/sampling-loop-activations).
- Related: [PagedAttention](/docs/bits/llm-for-gen-ai/session-6-by-ram/paged-attention).
