---
id: bits-llm-s6-bottlenecks
title: "Inference bottlenecks and GPU memory"
sidebar_label: "3 · Bottlenecks"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/session-6/bottlenecks
description: "Why LLM inference is limited by memory and not by arithmetic: a rough GPU architecture, the memory a 7B, 8B, 70B and 175B model needs, the KV cache as a second claim on the same memory, the memory wall, and the map of optimisation techniques."
tags: [bits, llm]
---

import BitsMemoryBudgetLab from '@site/src/components/viz/BitsMemoryBudgetLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter follows class meeting 6 (5 Dec 2026) and the lecture deck "LLM Optimization I", slides 16 to 23.
- Everything the class covered on the inference bottleneck is here, in class order: the KV cache as a memory problem (the cache itself is in the previous chapter), a rough GPU, the memory of a 70B model, the memory wall, training against inference memory, data centres, the memory estimates, serving engines, the summary of problems and the map of techniques.
- Deck content that was not spoken in class is marked "(deck)": the training-against-inference reason (Adam's full-precision states), the three root causes, and the closing note on the best real-world stack. The KV cache size formula and its worked sizes are in the previous chapter; here they are only applied.
- The code, the lab, the Correction notes, the worked example and the practice questions are written for this site.
- Code ran on Python 3.12 with numpy 2.5.5 and pandas 3.1.2 on 5 Dec 2026. The timing block ran on a laptop CPU (Apple M3 Pro), not on a GPU, so only its shape carries over.
- The lab `BitsMemoryBudgetLab` was type-checked and its numbers were cross-checked against the Python below. It was not opened in a browser.
:::

**In one line.** Generating text is limited far more by how fast the weights and the cache can be moved out of memory than by how fast the chip can multiply, and the same memory also has to hold the weights and a cache that keeps growing.

:::tip Before you start

- Two-phase inference and the KV cache ([Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache)).
- One token per forward pass ([Autoregressive generation](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation)).
- Bytes: FP32 is 4 bytes per number, FP16 is 2, INT8 is 1, INT4 is half a byte.

Reading time: about 40 minutes. After this chapter you can:

- compute the memory of a model's weights at any precision, and say whether it fits on a given GPU;
- compute the size of the KV cache from layers, KV heads, head size, sequence length and batch;
- explain why one generated token needs the whole model to be moved once, and what that does to speed;
- name the three root causes and say which family of techniques attacks which one.

:::

## In 30 seconds

- Think of a chef with very fast hands and a pantry down the corridor.
- For every single dish the chef walks to the pantry, carries all the ingredients over, cooks for a moment, and walks back.
- The cooking is fast. The walking is slow, so the chef spends most of the time waiting.
- Inference on a GPU is the same: the multiply units are fast, and fetching the weights from memory is slow.
- To make it worse, the pantry is small, and a growing pile of notes (the KV cache) competes with the ingredients for shelf space.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| VRAM | The GPU's own main memory (video RAM) | 80 GB on an A100 |
| Streaming multiprocessor (SM) | One compute unit of the GPU, where matrix multiplication happens | 108 of them on an A100 |
| On-chip cache | Very small, very fast memory next to the compute units | 40 MB at about 19 TB/s |
| Memory bandwidth | How many bytes per second can move from memory to the compute units | 2 TB/s from VRAM |
| Memory wall | The point where waiting for data, not arithmetic, sets the speed | Decode on a 70B model |
| Precision | How many bytes one stored number uses | FP32 = 4, FP16 = 2, INT8 = 1 |
| Quantisation | Storing numbers in fewer bits to save memory | FP16 to INT8 halves the weights |
| Temporary activations | Short-lived values of a forward pass that also take memory | Held per layer |
| Serving engine | Software that loads a model and runs it for you | vLLM, Ollama |

## Big picture

```mermaid
flowchart TD
  M["A model with N billion weights"] --> A{"Does it fit in<br/>GPU memory?"}
  A -->|"weights + KV cache + temporary values<br/>must all fit in VRAM"| B["Limited memory"]
  A -->|"yes"| C["One token = one pass<br/>over all weights"]
  C --> D["Weights stream from VRAM<br/>to the compute units"]
  D --> E["Memory bandwidth bottleneck"]
  C --> F["500 tokens = 500 passes"]
  F --> G["Computational cost"]
  B --> H["Three root causes"]
  E --> H
  G --> H
  H --> I["Families of techniques<br/>model, attention, KV cache, generation"]
```

## The idea in plain words

- Inference has three costs: memory space, memory traffic and arithmetic.
- Memory space: the weights and the KV cache must sit in the same GPU memory.
- Memory traffic: every new token needs all the weights to travel from VRAM to the compute units.
- Arithmetic: every new token needs a full forward pass, billions of operations.
- Of the three, memory traffic is the bottleneck for generation. The compute units wait.
- Each family of optimisation techniques saves one or more of the three.

## Worked example, step by step

A 70 billion parameter model, on one 80 GB card. Use the illustrative speeds of this chapter: 2 TB/s from VRAM to the compute units.

1. Weights are numbers. Memory is parameters times bytes per number.
   - At FP32 that is 70 billion times 4 bytes, which is 280 GB.
2. Compare each size with the 80 GB card.
   - FP32, 280 GB: does not fit.
   - FP16, 140 GB: does not fit.
   - INT8, 70 GB: fits, with 10 GB left.
   - INT4, 35 GB: fits, with 45 GB left.
3. Take INT8. The 10 GB left must hold the KV cache and the temporary values.
   - Say the cache costs 327,680 bytes per token (an illustrative shape).
   - Then 10 GB holds about 30,517 tokens.
4. Every token streams the 70 GB of weights once.
   - At 2 TB/s that takes 70 GB divided by 2 TB/s, which is 35 ms.
5. A 500-token answer needs 500 passes.
   - 500 times 35 ms is 17.5 s.
   - 500 times 70 GB is 35 TB moved.

$$
\text{weights (GB)} = N_{\text{billions}} \times \text{bytes per weight}, \qquad t_{\text{token}} \ge \frac{\text{bytes moved}}{\text{bandwidth}}
$$

- In words: the memory is the number of weights times the size of one weight, and a token cannot be produced faster than the weights can be carried to the compute units.

```mermaid
flowchart LR
  P["70B weights"] --> Q["x 1 byte (INT8)"]
  Q --> R["70 GB in an 80 GB card"]
  R --> S["10 GB left"]
  S --> T["KV cache + temporary values"]
  R --> U["70 GB / 2 TB/s"]
  U --> V["35 ms per token"]
  V --> W["x 500 tokens = 17.5 s"]
```

## Where the bottleneck comes from

- The KV cache has to be stored, and it is stored in GPU memory.
  - Why it is needed, why training has no such cache, and why it grows are in [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache).
- Storing it creates a new problem: the cache competes for the same memory as the weights.
- To understand that problem, look at a rough GPU.

## A rough GPU architecture

- Take an NVIDIA A100 as the example. It has 80 GB of VRAM.
- The VRAM size is the first number to look at in any GPU.
- Every GPU architecture differs. This is a very high-level picture.
- Compute units are called streaming multiprocessors. An A100 has 108 of them.
- The streaming multiprocessors are the compute units. The giant matrix multiplications happen in them.
- Next to them sits a cache that stores intermediate results. Compare a CPU: it also has L1 and L2 caches built into the chip, and a GPU has the same idea.
- The cache is very small, for example 40 MB. It stays near the compute units, so the data transfer rate is very high, 19 TB/s here.
- Then there is the GPU's own memory, the video RAM or VRAM, for example 80 GB.
- All the figures in this chapter are illustrative examples of the right order of magnitude, not a datasheet.

<Infographic src="/img/bits-llm/s6-bottlenecks-gpu-architecture.png" alt="Rough layout of an NVIDIA A100 80GB SXM: 108 streaming multiprocessors with on-chip memory at about 19 TB/s and 40 MB of L2 cache, a 2.0 TB/s link marked as the bottleneck to 80 GB of HBM2e or VRAM that holds the LLM weights and the KV cache, and CPU DRAM of more than 1 TB reached over PCIe at 64 GB/s, about 31 times slower. A side column shows the memory hierarchy from fastest and smallest to slowest and largest." caption="Where to look: 1. the top box, the compute units and their small fast cache; 2. the arrow marked bottleneck, 2.0 TB/s; 3. the blue box, the 80 GB that must hold weights and cache; 4. the right-hand column, faster and smaller at the top." />

## Can a 70 billion parameter model fit?

- Suppose you pick a 70 billion parameter LLM. Can it be stored in 80 GB of VRAM?
- Reader question: what is "70 billion" in "70 billion parameters"? They are the weights, 70 billion numbers.
- Store the 70 billion numbers in FP32. FP32 means 4 bytes each.
  - 70 billion times 4 bytes is 280 GB.
  - Can it be stored in 80 GB of VRAM? No.
- Check FP16: 70 billion times 2 bytes is 140 GB. It cannot be stored either.
- Now INT8, integer 8 precision: 70 GB. Maybe it can be stored.
- The word "maybe" matters, as the next section shows.
- INT4: shrinking the 70 billion weights to 4-bit precision needs 35 GB. Then it fits.
- Reader question: is there a cost to shrinking to integer 4?
  - Yes. There is a loss of information, a precision loss.

| Precision | Bytes per weight | 70B weights | Fits in 80 GB? |
| --- | --- | --- | --- |
| FP32 | 4 | 280 GB | No |
| FP16 | 2 | 140 GB | No |
| INT8 | 1 | 70 GB | Barely, 10 GB left |
| INT4 | 0.5 | 35 GB | Yes, 45 GB left |

:::note Correction
- A few figures were garbled in the source of this chapter. The values used here are those that the arithmetic gives.
- The 70B FP16 size is 140 GB (70 billion times 2 bytes).
- The 4-bit format is INT4.
- A 7B model at FP16 needing 16 GB in total fits on one A100 with 40 GB.
- The 175B model needs five 80 GB A100 cards, since 359 GB divided by 80 GB is 4.5 and cards come whole.
:::

## The KV cache competes for the same memory

- The memory is not only for the weights. The KV cache also has to be stored in the same 80 GB.
- It competes for the GPU's VRAM.
- It grows as the batch grows, and as the sequence length grows: a longer input prompt means more cache.
- The cache keeps growing with the generation. Prompt plus generation keeps growing, so the KV cache grows dynamically with sequence length.
- Example: the weights are in INT8, taking 70 GB. That accuracy was accepted as good enough.
  - Only 10 GB is left for the KV cache. This is approximate.
  - Some temporary values, the temporary activations, also compete for the same VRAM.
- So the input length has to be limited to what that remaining cache can hold. That is the problem faced here.

## CPU RAM is large but slow

- Every server also has a CPU with ordinary RAM. A server can have a very large one, say 1 TB.
- The catch is speed: data moves from CPU RAM at 64 GB per second.
- The compute happens in the streaming multiprocessors, as matrix multiplication.
- If the weights had to live in CPU RAM, the compute units would have to wait for them. The result is a latency problem.
- The gap in numbers: 2,000 GB/s divided by 64 GB/s is about 31 times slower than VRAM, and 19,000 GB/s divided by 64 GB/s is about 297 times slower than the on-chip cache.
- So set CPU RAM aside and keep the whole LLM in VRAM.

## Every token needs every weight: the memory wall

- Take the case where the entire LLM sits in VRAM, so all the weights are in VRAM.
- Reader question: what happens when one token is produced? All the weights have to be used.
- In the forward pass, all the weights are used in the calculation of the computational graph. So those weights have to be transferred to the compute unit.
- The numbers, as illustrative examples: VRAM to compute unit is 2 TB/s for one token. The compute unit can process 19 TB/s, which is much faster.
- For one token, the entire forward pass is computed.
  - All 70 billion weights have to go to the multiprocessors.
  - That gives one forward pass and one token. Then the GPU waits.
- Reader question: why does it wait?
  - After one token, the token goes back to memory as the next input.
  - The next token needs another forward pass.
- Every token generation performs one forward pass across all 70 billion parameters.
  - Where are those parameters? In VRAM.
  - They have to be read again.
- Reader question: if the weights were already used for the first token, why read them again?
  - The 70 billion weights are in VRAM, and during the computation they are moved to the streaming multiprocessors.
  - The streaming multiprocessors do not hold all 70 billion at once: the on-chip cache is about 40 MB.
- The forward pass is sequential, layer by layer. The weights stream layer by layer.
  - The first layer's weights go to the compute unit and the forward pass runs.
  - Those weights are then discarded so the second layer's weights can arrive.
  - This is a hypothetical picture of the layer-wise streaming.
- Reader question: if all 70 billion weights could fit in the compute unit, why would a VRAM be needed?
  - It would not be needed.
  - They cannot fit, so for every next token all 70 billion weights come to the compute unit again.
- That is the memory bandwidth bottleneck: the data transfer between VRAM and the compute unit.
- It takes time because it is slow. This is a standard computing-system effect.
  - If a memory is physically far from the compute unit, transfer time increases, because signals have to travel.
  - The same applies here.
- That is what the memory bottleneck, the memory wall and the memory bandwidth issue all mean.
- Inference generally has a memory bandwidth issue, not a compute issue. The compute units are waiting: for every layer processed, all its weights have to arrive first.

```mermaid
sequenceDiagram
  participant V as VRAM (80 GB, 2 TB/s)
  participant S as Compute units (fast, waiting)
  V->>S: layer 1 weights
  S->>S: forward pass of layer 1
  Note over S: discard layer 1 weights
  V->>S: layer 2 weights
  S->>S: forward pass of layer 2
  Note over V,S: all layers done, one token out
  S->>V: token goes back as the next input
  V->>S: layer 1 weights again
```

- Where to look: 1. the arrows from VRAM, one set of weights per layer; 2. the note, weights are discarded after use; 3. the last two lines, the next token starts the whole stream again.

## Computing the time per token

:::note Added for this site
- The speeds (2 TB/s and 19 TB/s) and the sizes are the illustrative ones above. The times below are worked out from them for this site.
:::

- Lower bound for one token: bytes moved divided by bandwidth.
- At FP16 the 70B model moves 140 GB. At 2 TB/s that is 70 ms per token.
- At INT8 it is 35 ms, and at INT4 it is 17.5 ms.
- Moving from CPU RAM instead, at 64 GB/s, would be 31 times slower.
- The block "Memory moved per token" below prints these numbers and a timing on a laptop CPU.

## What training has to store

- Reader question: what does training store in GPU memory? Four things.
  - All 70 billion weights.
  - The gradients.
  - The optimiser states.
  - The activations.
- The master weights and the optimiser states are generally stored in FP32, full precision.
- The forward and backward passes are generally run in 16-bit precision. This is known as mixed precision training.
- Reader question: can one A100 with 80 GB of VRAM perform this training? No.
- Training needs multiple GPUs. Training always happens in a distributed manner, and for a few hours or much longer, because of the computation time.
- Training is not an easy task, and is not discussed further here.
- (Deck) The reason in one line: Adam stores its first and second moments in full precision, so training memory is higher than inference memory for the same model.
- (Deck) Inference drops all of that, and can go lower still with quantisation.

<Infographic src="/img/bits-llm/s6-bottlenecks-training-vs-inference-memory.png" alt="Table comparing memory needs. Training needs weights, gradients, optimiser states and activations, with FP32 master weights and optimiser plus FP16 or BF16 for the forward and backward pass, and mixed precision is standard. Inference needs weights, KV cache and temporary activations, in FP16 or BF16 for standard serving, INT8 as quantised at 2 times smaller and INT4 as aggressive quantisation at 4 times smaller, with no gradients or optimiser states." caption="Where to look: 1. the two rows, training above and inference below; 2. the left chips, what must be stored; 3. the right column, the precision of each part." />

## Training is expensive: data centres and cooling

- A small example of what training involves: a research project on a CNN architecture was running on a remote lab, 2,653 seconds into the run and still going.
- That remote lab gives time-shared GPUs, so there is no control over getting the full GPU.
- Now think about LLMs, which are massive in parameters.
  - You cannot train them casually. You need to invest in many GPUs.
  - You need servers, a cooling mechanism (graphics cards heat up under heavy computation), storage, CPUs and RAM.
  - You need the whole cooling unit as well. That adds to the carbon footprint and to the bill.
- Training is a very expensive affair, and only a few can invest in it.
- Reader question: why do data-centre news items keep appearing? Investment in data centres in India, data centres in the ocean, proposals for data centres in space.
  - The first answer is cooling: GPUs need a cooling system.
  - The second is the carbon footprint, which is very large.
- Why are such large data centres needed for AI workloads?
  - GPUs are needed for training.
  - They are needed for inference too, when one LLM serves many customers, as the commercial LLM services do.
  - Every request is a computation in a GPU, and it has to be cooled.
  - People discuss building data centres where there is a natural cooling mechanism.
- Training is something not everyone can do. This course therefore focuses on inference.

:::warning Not confirmed
- The data-centre news items above (India, the ocean, space) were recalled from memory.
- They were not checked against a source for this chapter, so treat them as illustrations of the cooling and energy problem, not as facts.
:::

## What inference stores

- Inference stores the weights, definitely.
- It stores the KV cache.
- It stores some temporary activations.
- It does not store gradients and does not store optimiser states.
- Even if a model was trained in FP32, it can be loaded in different precisions, with definitely some loss of accuracy.
- It has been found that 16-bit precision loses very little accuracy.
- Research continues on reducing it further to 8-bit and 4-bit. That is what quantisation does.
- Reader question: can a 32-bit number become a 16, 8 or 4-bit number by just removing some bits from here and there? No.
- There are quantisation algorithms and a quantisation process that do this properly. They are covered in [MQA, GQA, MLA, quantisation and distillation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression).

## Estimating the memory of a model

- For inference memory, two things are needed: the number of parameters and the size of the data type.
- The size of the data type is, for example, FP16 or BF16 (2 bytes).
- Example 1: a 7 billion parameter model.
  - Weights: 14 GB.
  - KV cache: 2 GB.
  - Total: 16 GB. That fits on one A100 with 40 GB.
- Example 2: Qwen3-8B.
  - It needs approximately 21 GB of VRAM.
  - Any GPU with 40 GB of memory can be used.
- Example 3: GPT-3 with 175 billion parameters.
  - Its weights need 350 GB. The KV cache needs 9 GB.
  - The total is 359 GB just to perform inference.
  - That needs five A100 80 GB GPUs.
- Two main contributors to GPU memory for an LLM: the model weights and the KV cache.

| Component | Llama 2 7B | Qwen3-8B | GPT-3 175B |
| --- | --- | --- | --- |
| Parameters | 7B | 8.2B | 175B |
| Weights (FP16) | 14.0 GB | 16.4 GB | 350.0 GB |
| KV cache (batch 1) | 2.0 GB | 4.5 GB | 9.0 GB |
| Total | about 16.0 GB | about 20.9 GB | about 359.0 GB |
| Fits on | 1 x A100 40 GB | 1 x A100 40 GB | 5 x A100 80 GB minimum |

### Where the KV cache size comes from

- The cache formula, its symbols and the worked sizes are derived in [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache).
- Here it is needed only as a size: bytes = batch $\times$ sequence $\times$ 2 $\times$ layers $\times$ KV heads $\times$ head size $\times$ bytes per value.
- The code below applies it to the three shapes in the table and prints both GB and GiB. The shape table, the 2.25 ratio and the effect of 32 against 8 KV heads are shown once, in that chapter.

## Running models that do not fit

- Reader question: why could GPT-3 not simply be downloaded and run? It needs so many GPUs, and the inference has to be distributed.
- Distributed inference needs library support.
  - Distributed training is fine and common. Distributed inference is harder for a developer.
  - Ray is one simple library that helps perform distributed inference.
  - Doing it with cheaper GPUs means learning such a library.
- A model that does not fit has two routes: larger GPUs with more VRAM, or cheaper GPUs plus a library for distributed inference.
- So there is a trade-off: invest in larger GPUs, or research quantisation and other efficient methods.
  - Many articles show people fitting a larger model onto smaller GPUs.
- There are also serving engines to try.
  - vLLM, for GPU-based serving.
  - Ollama, which lets you download small models, for example 3 to 4 billion parameters at about 3 GB, onto a CPU-based machine.
- A gaming laptop with an RTX 3060-series card has 8 GB or 12 GB of VRAM.
  - A large model cannot be downloaded straight onto a consumer laptop.
  - For that purpose a serving engine is needed.

:::note Correction
- The source line about downloading is garbled. The point of it is that a model of this size cannot be run from a normal download on one machine, because it needs many GPUs.
- No claim about which models have open weights is made here.
- The 3 GB figure is a size for a model of 3 to 4 billion parameters at 8-bit or lower precision: 3 billion weights at 1 byte each is 3 GB.
:::

## The problems, summarised

- Take a 70 billion parameter model. If it is stored in full precision, it needs a very large memory.
- For every token one forward pass is performed. That means billions of calculations.
- If 500 tokens are generated, that is 500 forward passes. It is 500 times as many billions of calculations, and 500 times the model is brought from VRAM to the compute unit.
- And of course the model has to be stored at all.

<Infographic src="/img/bits-llm/s6-bottlenecks-scale-of-problem.png" alt="The scale of the problem. A 70B parameter model needs 280 GB of memory considering only weights in FP32. One forward pass is billions of calculations. 500 tokens means 500 loops. A 500-token response from a 70B model streams 70B parameters through compute 500 times, so inference is fundamentally memory-bandwidth-bound, and techniques like quantisation, KV caching and speculative decoding exist." caption="Where to look: 1. left, the memory of the weights alone; 2. middle, the work of one pass; 3. right, the 500 loops; 4. the box below, the conclusion." />
- Major inference bottleneck: memory bandwidth.
- A summary of the three problems:
  - Limited memory. The weights, KV cache and activations all have to be stored in VRAM.
  - Memory bandwidth. The weights have to be brought to the compute unit.
  - Computational cost. Every forward pass needs many calculations.

<Infographic src="/img/bits-llm/s6-bottlenecks-three-root-causes.png" alt="Three root causes of LLM inference cost. Limited memory (VRAM): weights must fully fit in GPU memory, the KV cache grows with batch times sequence length, activations are held per layer, a 70B model is 140 GB at FP16 before any cache. Memory bandwidth: weights stream from VRAM to compute for every token, decode is bandwidth-bound and not compute-bound, poor kernels cause unnecessary round trips, 70B at FP16 moves 140 GB per forward pass. Computational cost: 500 tokens are 500 serial forward passes, each pass is billions of FLOPs, decode steps cannot be parallelised, repeated prompts waste compute on the same prefill." caption="Where to look: 1. blue, the memory limit; 2. orange, the bandwidth bound, the main one; 3. red, the cost of serial forward passes." />

- (Deck) Quantisation attacks all three at once: smaller weights use less VRAM, transfer faster and need fewer operations.
- (Deck) A best real-world stack combines quantisation, PagedAttention and continuous batching. This is the core of the vLLM and TGI inference engines.
- Each bottleneck has a family of solutions. The next section maps them.

## Techniques mapped to the resource they save

- Many optimisation techniques have been proposed, and they target different problems at different levels.
- The summary table lists the family, the key techniques, what each saves, in which phase it helps, and when it is set.

| Family | Key techniques | Saves | Helps in | Set at |
| --- | --- | --- | --- | --- |
| Model-level | Quantisation, pruning, distillation, weight sharing | VRAM, bandwidth, compute | Train, prefill, decode | Train or load |
| Attention | FlashAttention, sliding window, sparse attention | VRAM, bandwidth, compute | Train, prefill, decode | Train or load |
| KV cache | GQA, MQA, PagedAttention, quantised KV | VRAM, bandwidth | Prefill, decode | Train or runtime |
| Generation | Speculative decoding, multi-token prediction | Bandwidth (trades compute) | Decode | Train or runtime |
| Serving | Continuous batching, parallelism, operator fusion | Per-GPU VRAM, throughput | Train, prefill, decode | Runtime |
| Redundancy | Prefix caching, KV reuse, shared prompt cache | VRAM, bandwidth, compute | Prefill | Runtime |

- "Saves" is the resource, "Helps in" is when it helps, and "Set at" is when you commit to it.
- Model level: quantisation reduces the precision of the model itself, from FP32 or FP16 to INT8 and so on. Then there are pruning, distillation and weight sharing.
  - If you use these techniques you save VRAM, memory bandwidth and compute.
  - They are useful even during training, in the prefill phase and in the decode phase.
- Attention variants: FlashAttention, sliding windows and sparse attention.
  - They help in all three resources and in all phases.
  - They are covered in [PagedAttention and FlashAttention](/docs/bits/llm-for-gen-ai/session-6/paged-flash).
- KV cache optimisation: grouped-query and multi-query attention, PagedAttention and quantised KV.
  - They help in VRAM and bandwidth, but not in compute.
- Generation: multi-token prediction and speculative decoding.
  - They help in bandwidth, in the decode phase.
  - Speculative decoding is the next chapter: [Speculative decoding](/docs/bits/llm-for-gen-ai/session-6/speculative-decoding).
- The last two families, serving and redundancy, are out of scope for this course. The table is a summary.
- VRAM, bandwidth and compute are all important, and they matter in all phases: training, prefill and decode.
- These are the most popular techniques. Research produces many more variants of each.

:::note Correction
- The wording of the attention family and of the last two families is garbled in the source. It is read here as FlashAttention, sliding window and sparse attention, and then serving and redundancy.
- The table lists the six families in the order used here.
:::

## Prefill and decode, once more

- Reader question: what is the prefill phase? It is processing the prompt.
- That is why inference is divided into two phases, prefill and decode.
- That was where the discussion of this class started: [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache).

## Code you can run

The first block computes the weights' memory for four models at four precisions and checks which ones fit in 40 and 80 GB cards. It reproduces the hand numbers of the worked example.

```python
import pandas as pd

BYTES = {"FP32": 4, "FP16": 2, "INT8": 1, "INT4": 0.5}
MODELS = {"Llama 2 7B": 7, "Qwen3-8B": 8.2, "70B model": 70, "GPT-3": 175}

rows = []
for name, billions in MODELS.items():
    row = {"model": name, "params (B)": billions}
    for dtype, size in BYTES.items():
        row[dtype + " GB"] = billions * size
    rows.append(row)
table = pd.DataFrame(rows).set_index("model")
print(table.to_string())

print()
for vram in (40, 80):
    fits = table[[d + " GB" for d in BYTES]] <= vram
    print("fits in", vram, "GB of VRAM (weights only):")
    print(fits.to_string())
    print()

seventy = table.loc["70B model"]
for dtype in ("INT8", "INT4"):
    left = 80 - seventy[dtype + " GB"]
    print("70B at", dtype, "leaves", left, "GB of an 80 GB card for the KV cache and temporary values")
print("shrink factor FP32 to INT4:", seventy["FP32 GB"] / seventy["INT4 GB"])
```

Expected output:

```text
            params (B)  FP32 GB  FP16 GB  INT8 GB  INT4 GB
model                                                     
Llama 2 7B         7.0     28.0     14.0      7.0      3.5
Qwen3-8B           8.2     32.8     16.4      8.2      4.1
70B model         70.0    280.0    140.0     70.0     35.0
GPT-3            175.0    700.0    350.0    175.0     87.5

fits in 40 GB of VRAM (weights only):
            FP32 GB  FP16 GB  INT8 GB  INT4 GB
model                                         
Llama 2 7B     True     True     True     True
Qwen3-8B       True     True     True     True
70B model     False    False    False     True
GPT-3         False    False    False    False

fits in 80 GB of VRAM (weights only):
            FP32 GB  FP16 GB  INT8 GB  INT4 GB
model                                         
Llama 2 7B     True     True     True     True
Qwen3-8B       True     True     True     True
70B model     False    False     True     True
GPT-3         False    False    False    False

70B at INT8 leaves 10.0 GB of an 80 GB card for the KV cache and temporary values
70B at INT4 leaves 45.0 GB of an 80 GB card for the KV cache and temporary values
shrink factor FP32 to INT4: 8.0
```

**Reading the output**

- The 70B row reads 280, 140, 70 and 35 GB, the hand numbers.
- Only INT4 puts a 70B model on a 40 GB card (35 GB), and INT8 and INT4 put it on an 80 GB card.
- GPT-3 fits nowhere in the table, even at INT4, which needs 87.5 GB.
- The INT8 line leaves 10 GB and the INT4 line leaves 45 GB for cache and temporary values.
- A wrong value would be a result that does not scale: halving the bytes must halve the weights, and from FP32 to INT4 the factor is 8.

**Line by line**

- `BYTES` holds INT4 as 0.5, since two 4-bit numbers share one byte.
- `billions * size` is already in GB, because a billion numbers of one byte each is one gigabyte.
- `table[[d + " GB" for d in BYTES]] <= vram` compares every cell with the card size and gives a table of True and False.

The second block computes the KV cache from the formula for the three model shapes, in bytes, in GB and in GiB. It also asks what grouped-query attention is worth.

```python
GIB = 2**30

MODELS = {
    "Llama 2 7B": dict(seq=4096, layers=32, kv_heads=32, head_dim=128, weights_gb=14.0),
    "Qwen3-8B": dict(seq=32768, layers=36, kv_heads=8, head_dim=128, weights_gb=16.4),
    "GPT-3 175B": dict(seq=2048, layers=96, kv_heads=96, head_dim=128, weights_gb=350.0),
}

def kv_bytes(batch, seq, layers, kv_heads, head_dim, bytes_per_value=2):
    return batch * seq * 2 * layers * kv_heads * head_dim * bytes_per_value

by_model = {}
for name, m in MODELS.items():
    size = kv_bytes(1, m["seq"], m["layers"], m["kv_heads"], m["head_dim"])
    by_model[name] = size
    per_token = size // m["seq"]
    print(f"{name:11s} bytes={size:>14,d}  GB={size / 1e9:6.3f}  GiB={size / GIB:5.2f}  per token={per_token:>9,d} B")

print("Qwen3-8B cache over Llama 2 7B cache:", round(by_model["Qwen3-8B"] / by_model["Llama 2 7B"], 3))
print("sequence length ratio:", 32768 / 4096)

print()
for name, m in MODELS.items():
    cache_gib = by_model[name] / GIB
    total = m["weights_gb"] + round(cache_gib, 1)
    cards = -(-total // 80)
    print(f"{name:11s} weights {m['weights_gb']:6.1f} + cache {cache_gib:4.1f} = {total:6.1f} GB, 80 GB cards needed: {int(cards)}")

print()
qwen = MODELS["Qwen3-8B"]
for kv_heads in (32, 8):
    size = kv_bytes(1, qwen["seq"], qwen["layers"], kv_heads, qwen["head_dim"])
    print("Qwen3-8B shape with", kv_heads, "KV heads:", round(size / GIB, 2), "GiB")
```

Expected output:

```text
Llama 2 7B  bytes= 2,147,483,648  GB= 2.147  GiB= 2.00  per token=  524,288 B
Qwen3-8B    bytes= 4,831,838,208  GB= 4.832  GiB= 4.50  per token=  147,456 B
GPT-3 175B  bytes= 9,663,676,416  GB= 9.664  GiB= 9.00  per token=4,718,592 B
Qwen3-8B cache over Llama 2 7B cache: 2.25
sequence length ratio: 8.0

Llama 2 7B  weights   14.0 + cache  2.0 =   16.0 GB, 80 GB cards needed: 1
Qwen3-8B    weights   16.4 + cache  4.5 =   20.9 GB, 80 GB cards needed: 1
GPT-3 175B  weights  350.0 + cache  9.0 =  359.0 GB, 80 GB cards needed: 5

Qwen3-8B shape with 32 KV heads: 18.0 GiB
Qwen3-8B shape with 8 KV heads: 4.5 GiB
```

**Reading the output**

- The caches are 2.15, 4.83 and 9.66 GB, which are exactly 2.00, 4.50 and 9.00 GiB. The ratio of 2.25 between Qwen3-8B and Llama 2 7B, and the 18.0 GiB for 32 KV heads, are explained in [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache).
- The totals read 16.0, 20.9 and 359.0 GB, and the 80 GB card counts are 1, 1 and 5.
- A GPT-3 token costs 4.7 MB of cache. A Qwen3-8B token costs 147 KB, about 32 times less.

**Line by line**

- `kv_bytes` is the formula of the chapter, one factor per argument.
- `-(-total // 80)` rounds up: cards come whole.
- `size // m["seq"]` divides by the sequence length to get the bytes for one token.

The third block turns the bandwidth idea into times, and then measures it on a real matrix. The matrix stands for one layer's weights: one token is a matrix times a vector, and a batch of tokens is a matrix times a matrix.

```python
import time
import numpy as np

WEIGHT_GB = {"FP16": 140.0, "INT8": 70.0, "INT4": 35.0}
VRAM_TBPS = 2.0
CPU_RAM_GBPS = 64.0
SM_TBPS = 19.0

print("one token = one pass over all weights, time >= bytes moved / bandwidth")
for dtype, gb in WEIGHT_GB.items():
    ms = gb / (VRAM_TBPS * 1000) * 1000
    print(f"70B {dtype}: {gb:6.1f} GB / {VRAM_TBPS} TB/s = {ms:5.1f} ms per token, 500 tokens = {ms * 500 / 1000:5.2f} s, data moved = {gb * 500 / 1000:5.1f} TB")

print("CPU RAM slowdown vs VRAM:", round(VRAM_TBPS * 1000 / CPU_RAM_GBPS, 2))
print("CPU RAM slowdown vs on-chip:", round(SM_TBPS * 1000 / CPU_RAM_GBPS, 1))

rng = np.random.default_rng(0)
d = 4096
W = rng.standard_normal((d, d), dtype=np.float32)
mb = W.nbytes / 1e6
print()
print(f"weight matrix {d}x{d} float32 = {mb:.1f} MB")

def best_time(batch, repeats=40):
    X = rng.standard_normal(d, dtype=np.float32) if batch == 1 else rng.standard_normal((d, batch), dtype=np.float32)
    W @ X
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        W @ X
        times.append(time.perf_counter() - t0)
    return min(times)

base = best_time(1)
for batch in (1, 8, 32, 128):
    t = best_time(batch)
    print(f"batch {batch:3d}: {t * 1e3:7.3f} ms total, {t * 1e3 / batch:7.4f} ms per token, speed-up per token {base / (t / batch):6.1f}x")
print(f"batch 1 reads {mb:.1f} MB in {base * 1e3:.3f} ms, which is {mb / 1e3 / base:.0f} GB/s of weights per second")
```

Expected output (the timings are from one run and vary by several per cent from run to run):

```text
one token = one pass over all weights, time >= bytes moved / bandwidth
70B FP16:  140.0 GB / 2.0 TB/s =  70.0 ms per token, 500 tokens = 35.00 s, data moved =  70.0 TB
70B INT8:   70.0 GB / 2.0 TB/s =  35.0 ms per token, 500 tokens = 17.50 s, data moved =  35.0 TB
70B INT4:   35.0 GB / 2.0 TB/s =  17.5 ms per token, 500 tokens =  8.75 s, data moved =  17.5 TB
CPU RAM slowdown vs VRAM: 31.25
CPU RAM slowdown vs on-chip: 296.9

weight matrix 4096x4096 float32 = 67.1 MB
batch   1:   0.662 ms total,  0.6623 ms per token, speed-up per token    1.0x
batch   8:   2.957 ms total,  0.3697 ms per token, speed-up per token    1.8x
batch  32:   2.730 ms total,  0.0853 ms per token, speed-up per token    7.7x
batch 128:   4.893 ms total,  0.0382 ms per token, speed-up per token   17.3x
batch 1 reads 67.1 MB in 0.659 ms, which is 102 GB/s of weights per second
```

**Reading the output**

- At FP16 the 70B model needs 70 ms per token and 35 s for 500 tokens.
- At INT8 it is 35 ms and 17.5 s. At INT4 it is 17.5 ms and 8.75 s.
- The hand numbers match.
- Moving 500 tokens at FP16 means 70 TB of weights crossing the memory link.
- CPU RAM is 31.25 times slower than VRAM, and 296.9 times slower than the on-chip cache. Rounded, these are 31 and 297.
- On this laptop, one token reads a 67 MB matrix in about 0.6 to 0.7 ms, which is about 100 to 110 GB/s. The matrix is large and the arithmetic per byte is tiny, so the time is the time to read it.
- Sharing the read across more tokens helps: per token, the time falls about 1.7 to 1.8 times at batch 8, 7 to 8 times at batch 32 and 16 to 18 times at batch 128. The exact values change a little with every run.

:::warning What this timing does and does not show
- It shows that the cost of a token falls when many tokens share one read of the weights. That is the idea behind batching.
- It does not fall 8 times at batch 8. The library switches from a matrix-vector routine to a matrix-matrix routine, and the batch-8 call takes about 3 ms, roughly 4.5 times the single-token call.
- At batch 128 the total time is about 4.9 ms, roughly 7.5 times the batch-1 time, so the arithmetic itself has started to matter. The memory-bound regime is ending.
- This ran on a laptop CPU. A GPU has different kernels and different limits and was not tested.
:::

**Line by line**

- `time * 1e3` converts seconds to milliseconds.
- `W @ X` is the matrix product, called once before the timer to warm up the library.
- `min(times)` keeps the best of 40 runs, which removes scheduling noise from the measurement.
- `rng.standard_normal(d, ...)` for batch 1 gives a plain vector, so the library picks its matrix-vector routine.

The fourth block fills the budget of the worked example: a 70B model, an 80 GB card, and an illustrative cache shape of 80 layers, 8 KV heads and a head size of 128.

```python
def kv_per_token(layers, kv_heads, head_dim, bytes_per_value):
    return 2 * layers * kv_heads * head_dim * bytes_per_value

VRAM = 80e9
WEIGHTS = {"FP16": 140e9, "INT8": 70e9, "INT4": 35e9}
LAYERS, KV_HEADS, HEAD_DIM = 80, 8, 128

for dtype, w in WEIGHTS.items():
    if w >= VRAM:
        print(dtype, "weights", w / 1e9, "GB: do not fit on one 80 GB card")
        continue
    for kv_bytes in (2, 1):
        per_token = kv_per_token(LAYERS, KV_HEADS, HEAD_DIM, kv_bytes)
        free = VRAM - w
        line = [f"{dtype} weights, free {free / 1e9:4.0f} GB, KV bytes/value {kv_bytes}, {per_token:,} B/token:"]
        for batch in (1, 4, 16):
            line.append(f"batch {batch:2d} -> {int(free // (batch * per_token)):>6,d} tokens")
        print(" ".join(line))

per_token = kv_per_token(LAYERS, KV_HEADS, HEAD_DIM, 2)
free = VRAM - WEIGHTS["INT8"]
print()
for tokens in (1024, 4096, 16384, 30517, 30518):
    used = tokens * per_token
    print(f"{tokens:6d} tokens: cache {used / 1e9:6.3f} GB, left {(free - used) / 1e9:6.3f} GB, fits {used <= free}")
```

Expected output:

```text
FP16 weights 140.0 GB: do not fit on one 80 GB card
INT8 weights, free   10 GB, KV bytes/value 2, 327,680 B/token: batch  1 -> 30,517 tokens batch  4 ->  7,629 tokens batch 16 ->  1,907 tokens
INT8 weights, free   10 GB, KV bytes/value 1, 163,840 B/token: batch  1 -> 61,035 tokens batch  4 -> 15,258 tokens batch 16 ->  3,814 tokens
INT4 weights, free   45 GB, KV bytes/value 2, 327,680 B/token: batch  1 -> 137,329 tokens batch  4 -> 34,332 tokens batch 16 ->  8,583 tokens
INT4 weights, free   45 GB, KV bytes/value 1, 163,840 B/token: batch  1 -> 274,658 tokens batch  4 -> 68,664 tokens batch 16 -> 17,166 tokens

  1024 tokens: cache  0.336 GB, left  9.664 GB, fits True
  4096 tokens: cache  1.342 GB, left  8.658 GB, fits True
 16384 tokens: cache  5.369 GB, left  4.631 GB, fits True
 30517 tokens: cache 10.000 GB, left  0.000 GB, fits True
 30518 tokens: cache 10.000 GB, left -0.000 GB, fits False
```

**Reading the output**

- At INT8 the room is 10 GB. A token of cache costs 327,680 bytes at 16 bits, so one request holds 30,517 tokens, and 16 requests share about 1,907 tokens each.
- Storing the cache in 8 bits doubles each number: 61,035 tokens at batch 1.
- Taking the weights to INT4 leaves 45 GB, which allows 137,329 tokens at batch 1.
- FP16 weights (140 GB) do not fit on one 80 GB card at all, so the code prints a message and moves on.
- The last five lines are the edge.
- At 30,517 tokens the cache is 10.000 GB and still fits. One token more does not.

:::warning The cache shape is not from the source
- No layer count for a 70B model is given in the source. The shape of 80 layers, 8 KV heads and a head size of 128 is a choice made for this example, so the token counts are illustrative.
- Look up the numbers in the configuration of the model you use before trusting a budget.
:::

**Line by line**

- `free // (batch * per_token)` is integer division: how many whole tokens fit in the room that is left.
- The loop over `kv_bytes` in `(2, 1)` compares a 16-bit and an 8-bit cache.
- The `continue` skips the weights that do not fit.

## Lab

- The lab below is one GPU memory budget as a bar: weights, temporary values, KV cache and what is free.
- Press Play to grow the context. The cache takes the room that the weights left, and the bar turns red when it overflows.
- The line below the bar is the cache against the room. The last lines give the memory read per token step and the speed limit it implies.

<BitsMemoryBudgetLab />

**What each control does**

- **Play, Step, Reset and the token slider**: grow the context from 0 to the model's full context in 32 steps.
- **model**: Llama 2 7B, Qwen3-8B and GPT-3 175B use the shapes in the table above. The 70B example uses the illustrative shape.
- **weights stored as**: FP32, FP16, INT8 or INT4. This sets the weights' memory.
- **GPU memory**: 40 GB, 80 GB, or two 80 GB cards.
- **batch**: the number of requests sharing the cache memory and the weights.
- **cache values**: 16-bit or 8-bit numbers in the cache.
- **temporary values**: memory set aside for activations.
- **weights come from**: VRAM at 2 TB/s or CPU RAM at 64 GB/s.

**Try it yourself**

1. Leave the defaults (70B example, INT8, 80 GB, batch 1, 16-bit cache) and move the slider to 4,096 tokens.
   - The weights are 70.0 GB, the cache is 1.34 GB and 8.66 GB are free.
   - One token step reads 71.3 GB: at least 35.7 ms, at most 28.0 tokens per second.
   - Press Play to the end. The status says out of memory at 30,517 tokens, since 32,768 tokens need 10.74 GB of cache against 10 GB of room.
2. Change the weights to FP16.
   - The status says the weights alone need 140.0 GB and do not fit in 80 GB.
   - Set the GPU memory to 2 x 80 GB. The room becomes 20 GB, enough for 61,035 tokens.
   - A token step now takes at least 70 ms with an empty cache. More memory gave room, but not speed.
3. Choose Llama 2 7B, FP16, 40 GB and batch 1.
   - The whole 4,096-token context needs 2.15 GB of cache and fits.
   - Set the batch to 32. The cache would be 68.7 GB, and the status says out of memory at 1,549 tokens.
   - Why: 32 requests each need their own cache.
4. Go back to the defaults, set the slider to 0 and set "weights come from" to CPU RAM.
   - The step takes 1,093.75 ms, which is 31.25 times the 35 ms of VRAM.
   - Same weights, slower road.

## Common mistakes

1. **Counting only the weights.**
   - It feels right because the weights are the "model".
   - Instead: add the KV cache and the temporary values, and remember that the cache grows with batch and sequence length.
2. **Believing a faster chip makes decoding proportionally faster.**
   - It feels right because inference is "a lot of maths".
   - Instead: decoding waits for the weights to arrive. Faster arithmetic does not help while the memory link is the limit.
3. **Thinking an INT8 model that "fits" is ready to serve.**
   - It feels right because the weights are under the card size.
   - Instead: check what is left for the cache. The 70B INT8 example leaves 10 GB, a few tens of thousands of tokens for one request and far fewer for a batch.
4. **Treating CPU RAM as extra VRAM.**
   - It feels right because the server has a terabyte of it.
   - Instead: it is about 31 times slower than VRAM, so the compute units would wait on every pass.
5. **Mixing GB and GiB.**
   - It feels right because the two differ by under 7 per cent.
   - Instead: state the unit, and use one unit throughout a calculation.

## Practice questions

:::note Added for this site
These questions are written for this site. They are not from the class.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How much memory do the weights of a 7B model need at FP16?</summary>

- 7 billion times 2 bytes is 14 GB.
- At INT8 it is 7 GB, and at INT4 it is 3.5 GB.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the two main contributors to GPU memory in inference.</summary>

- The model weights.
- The KV cache.
- Temporary activations also take some memory, but they are the smaller part.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Why does decoding wait on memory and not on arithmetic?</summary>

- One token needs a full forward pass, so all the weights must reach the compute units.
- The link from VRAM is slower than the compute units can work.
- So the compute units idle while they wait for the next layer's weights.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A 70B model is stored in INT8 on an 80 GB card. Its cache costs 327,680 bytes per token. How many tokens fit for one request, and for a batch of 4?</summary>

- The weights take 70 GB, so 10 GB is left.
- One request: 10 billion divided by 327,680 is 30,517 tokens.
- A batch of 4 shares the room: 10 billion divided by $4 \times 327{,}680$ is 7,629 tokens each.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Compute the KV cache of a model with 40 layers, 8 KV heads, a head size of 128, 8,192 tokens, batch 2 and FP16.</summary>

- Bytes: $2 \times 8192 \times 2 \times 40 \times 8 \times 128 \times 2 = 2{,}684{,}354{,}560$.
- That is 2.68 GB, or 2.5 GiB.
- Doubling the batch doubles it, and so does doubling the sequence.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> At 2 TB/s, how long does one token take at least for a 70B model at INT4, and how much data does a 500-token answer move?</summary>

- INT4 weights are 35 GB. 35 GB divided by 2 TB/s is 17.5 ms.
- 500 tokens move 500 times 35 GB, which is 17.5 TB, and take at least 8.75 s.
- This is a lower bound, since it counts only the weights and not the cache.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why did the batch-128 timing not give a 128 times saving per token?</summary>

- Sharing one read of the weights saves memory traffic, not arithmetic.
- At batch 128 the arithmetic had grown to roughly 7.5 times the single-token time, so it was no longer free.
- The saving stops when arithmetic, not data movement, sets the time.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Quantising the weights from FP16 to INT8 saves memory. Name the three resources it saves and give one reason for each.</summary>

- VRAM: the weights take half the bytes.
- Bandwidth: half as many bytes cross the memory link per token.
- Compute: arithmetic on smaller numbers can need fewer operations.
- The cost is a loss of precision, which has to be tested on the task.

</details>

## Go deeper

- The lecture deck "LLM Optimization I", slides 16 to 23, opened 5 Dec 2026.
- The deck's acknowledgement says many slides are adapted from course notes by Zhou, S. (2026), "Transformers in Practice", DeepLearning.AI. That source was not opened for this chapter.
- No external page was opened for this chapter.
- Hardware figures are illustrative. Check a vendor datasheet before relying on them.

## Check yourself

- I can compute the memory of a model's weights at FP32, FP16, INT8 and INT4.
- I can say whether a model fits on a card, and how much room is left for the cache.
- I can compute a KV cache size from layers, KV heads, head size, sequence length and batch.
- I can explain why one token needs the whole model moved once, and why that makes decoding memory-bound.
- I can name the three root causes and the families of techniques that attack them.
- I can explain why batching and quantisation help, and where batching stops helping.

## Where to go next

- Next: [Speculative decoding](/docs/bits/llm-for-gen-ai/session-6/speculative-decoding), a generation trick that saves bandwidth by moving the big model fewer times.
- Related: [PagedAttention and FlashAttention](/docs/bits/llm-for-gen-ai/session-6/paged-flash), which attack the cache and the attention memory traffic, and [MQA, GQA, MLA, quantisation and distillation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression).
