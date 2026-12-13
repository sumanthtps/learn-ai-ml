---
id: bits-llm-ram-s7-costs
title: "Which cost does each method attack? Quadratic attention and the map of fixes"
sidebar_label: "1 · The cost map"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/session-7-by-ram/cost-map
description: "Why attention costs order L squared in training and inference, what softmax attention gives and costs, and which of FlashAttention, sparse attention, MQA, GQA, MLA, PagedAttention and linear attention attacks which cost."
tags: [bits, llm-inference]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 7 · Prof. Prasad P. Ramanathan · 6 December 2026.

**In one line.** Attention costs a number of operations that grows with the square of the sequence length, so every optimisation method is aimed at either that compute cost or the memory cost of the growing KV cache, and each is either exact or approximate.

:::tip Before you start

- [Before you start](/docs/bits/llm-for-gen-ai/session-7-by-ram/before-you-start) for softmax, memory levels and "exact against approximate".
- [The KV cache by hand](/docs/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache) from Session 6.
- Reading time: about 25 minutes. After this chapter you can:
  - explain why attention is quadratic and where that hurts, in training and in inference;
  - say what softmax attention gives you and what it costs;
  - place each method on the cost map and say whether it is exact.

:::

:::note Source and status

- Follows the first part of the class of 6 December 2026 and the slides on quadratic attention and the cost map.
- Only the slides that the class used are drawn on.
- Numbers on this page were computed for this site. No code needs to run here.

:::

## In 30 seconds

- Imagine every guest at a party shaking hands with every other guest. Double the guests and the handshakes roughly quadruple.
- Attention is that party. Each token looks at all earlier tokens, so the work grows with the square of the length.
- Some fixes cut the arithmetic. Others cut the memory of the cache. Some change nothing in the answer and others change it a little.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Quadratic cost | Work that grows with the square of the length $L$ | 6 tokens: 36 pairs |
| Softmax attention | The standard attention with a softmax over all earlier tokens | The gold standard in this class |
| HBM | High-bandwidth memory, the link between VRAM and the compute units | Where decode stalls |
| Exact method | Gives the same numbers as standard attention | FlashAttention |
| Approximate method | Gives different numbers, checked against standard attention | Sparse attention |
| Linear attention | Attention whose cost grows in step with length, not its square | Kimi Delta Attention (KDA) |

## Where Session 7 starts

- Session 6 looked at LLM inference optimisation and the categories under which optimisations fall.
- Session 6 covered **PagedAttention** and **speculative decoding**.
- Session 7 covers **FlashAttention**, **GQA**, **MQA** and then two model-level compression techniques, **quantisation** and **distillation**.
- All of these contribute to inference optimisation.
- The architecture used to generate the next token has spawned a large number of research streams. Each area has half a dozen or a dozen possible solutions, many of them successful. They then get built into the next-generation model.
- The field was largely under wraps until about three or four years ago, when ChatGPT was released. It has since exploded, and it is now part of curricula and courses.
- The table of methods is **not** walked through element by element. Three additional methods are taken up.
- For the remaining methods, the job is to read a model card and understand how a method helps a particular purpose in an enterprise application.

## Quadratic attention

- Any attention computation in a decoder has a cost of order $L^2$.
- If the attention matrix is $L \times L$, the number of computations is of order $L^2$. With 5 or 6 tokens it is $6 \times 6 = 36$.
- That is the minimum needed to generate the 7th token.
- Per token the work is $O(L)$: one new token looks at up to $L$ earlier ones. Across all $L$ tokens it is $O(L^{2})$ in total.
- In words: every token is compared with every token, so doubling the length quadruples the work.

<Infographic
  src="/img/bits-llm-ram-s7/s7-quadratic.png"
  alt="A six-word sequence with a seventh token being generated, and a triangular causal attention matrix whose shaded triangle holds the stored scores."
  caption="Where to look: 1. the row of six words and the new seventh token. 2. the shaded triangle on the right: those are the stored scores."
/>

- Quadratic cost can be a problem in **training** and in **inference**.
- **Training**:
  - Quadratic attention hurts **compute**, because of the $L^2$ work.
  - It hurts **memory**, because the backward pass needs the stored activations.
- **Inference**:
  - Long prompts become hard to process.
  - With a short context, $2^2$, $3^2$ or $4^2$ is easy. At 100 or 1000 tokens, squared, the work becomes huge.
- Quadratic attention makes us unable to process a large number of tokens in the context or the prompt.
- Even with the KV cache, the next-token generation slows down as the context grows. Each new token still attends to every past token.
- In short: context gets limited by quadratic attention, compute and memory both suffer in training.

:::note Added for this site

- Counting only the lower triangle (causal attention), $L = 6$ gives $6 \times 7 / 2 = 21$ scores, and $L = 2000$ gives $2{,}001{,}000$.
- The full square, which is used for the size of the matrix, gives $36$ and $4{,}000{,}000$.

:::

## Why inference efficiency matters

- Training is a **one-time** cost. Inference is **repeated** many times, once for every user request.
- In training (supervised) you see all the tokens, so you can parallelise over the whole sequence with one matrix multiplication.
- In inference you generate **sequentially**. You cannot parallelise over the generation, so it is harder to use the compute fully.
- The two phases, from the Session 6 slides:

| Phase | What happens | Behaviour |
| --- | --- | --- |
| Prefill | The entire prompt is processed at once | Compute-bound, parallel across tokens |
| Decode | One new token per step, using the keys and values of all earlier tokens | Memory-bandwidth-bound, serial per request |

### Three root causes of expensive inference

<Infographic
  src="/img/bits-llm-ram-s7/s7-three-root-causes.png"
  alt="Three cards. Limited memory (VRAM): weights must fit, the KV cache grows with batch times sequence length, a 70B model is 140 GB at FP16 before any cache. Memory bandwidth: weights stream from VRAM for every token, so decode is bandwidth-bound. Computational cost: 500 tokens means 500 serial forward passes, each with billions of operations."
  caption="Where to look: 1. the three cards left to right: memory, bandwidth, compute. 2. the green box at the bottom: each bottleneck has a family of solutions."
/>

- **Limited memory (VRAM)**:
  - the weights must fully fit in GPU memory;
  - the KV cache grows with batch size times sequence length;
  - activations are held per layer during the forward pass;
  - a 70B model needs 140 GB at FP16 before any cache.
- **Memory bandwidth**:
  - the weights stream from VRAM to compute for every token;
  - decode is bandwidth-bound, not compute-bound;
  - poor kernels add unnecessary HBM round trips;
  - 70B parameters at FP16 means 140 GB moved per forward pass.
- **Computational cost**:
  - 500 tokens means 500 serial forward passes;
  - each pass is billions of floating-point operations through all layers;
  - decode steps cannot be parallelised;
  - repeated prompts waste compute on the same prefill.
- The best real-world stack combines **quantisation, PagedAttention and continuous batching**. This is the core of vLLM and TGI serving engines.
- Quantisation attacks all three at once: smaller weights use less VRAM, transfer faster and need fewer operations.

### The optimisation table

- This table is the map of all the families. Not every element of it is walked through.

<Infographic
  src="/img/bits-llm-ram-s7/s7-optimisation-table.png"
  alt="A table with columns Category, Key Techniques, Saves, Phase and Set At. Rows: model-level, attention, KV cache, generation, serving and redundancy."
  caption="Where to look: 1. the Category column. 2. Saves says which resource, Phase says when it helps, Set At says when you commit to it."
/>

| Category | Key techniques | Saves | Phase | Set at |
| --- | --- | --- | --- | --- |
| Model-level | Quantisation, pruning, distillation, weight sharing | VRAM, bandwidth, compute | Train, prefill, decode | Train or load |
| Attention | FlashAttention, sliding window, sparse attention | VRAM, bandwidth, compute | Train, prefill, decode | Train or load |
| KV cache | GQA, MQA, PagedAttention, quantised KV | VRAM, bandwidth | Prefill, decode | Train or runtime |
| Generation | Speculative decoding, multi-token prediction | Bandwidth (trades compute) | Decode | Train or runtime |
| Serving | Continuous batching, parallelism, operator fusion | Per-GPU VRAM, throughput | Train, prefill, decode | Runtime |
| Redundancy | Prefix caching, KV reuse, shared prompt cache | VRAM, bandwidth, compute | Prefill | Runtime |

- Reading the headers: **Saves** is which resource, **Phase** is when it helps, and **Set at** is when you commit to it.
- Session 7 takes up three of these rows in turn: the attention row (FlashAttention), the KV-cache row (MQA, GQA, MLA) and the model-level row (quantisation, distillation).

## What standard softmax attention gives, and what it costs

- Standard softmax attention has a **global context**: every token looks back at all earlier tokens. That is its advantage.
- It can be **parallelised**: all sequence positions are computed at once in one matrix pass. In training this parallelism is used.
- Remember one rule for any optimisation of the attention block: the **gold standard is standard softmax attention**.
- So far, every method in the course has been **exact**. Speculative decoding and PagedAttention never changed the answer.
- Any approximation is measured against softmax attention. The quality of softmax sets the benchmark that every approximation must meet as closely as possible.
- The slide sums it up as pros and cons:

| Pros | Cons |
| --- | --- |
| **Direct global context**: every token looks back at all earlier tokens without losing distant signals | **Quadratic $O(L^{2})$ cost**: doubling the sequence length quadruples the attention arithmetic and the score-matrix memory |
| **Fast parallel training**: computes all sequence positions at once in one matrix pass | **Growing KV cache**: stored keys and values grow linearly with every token, straining VRAM |
| **Top accuracy ceiling**: sets the quality benchmark that faster approximations try to match | **Long-context wall**: runs out of GPU memory past roughly 4K to 8K tokens without tiling as in FlashAttention |
|  | **Memory-bound decode**: generating each new token stalls on reading the whole KV cache from HBM |

- The difficulties of softmax attention:
  - the quadratic cost;
  - the growing KV cache. For each new query you compute $Q_3 K_1$, $Q_3 K_2$, $Q_3 K_3$ and so on, so the cache keeps growing and a wall is hit at long context;
  - in decode, each new token stalls on reading the entire KV cache from high-bandwidth memory.

:::note Correction

- FlashAttention is sometimes described as an approximation of softmax. It is not. **FlashAttention is exact.** Sparse attention and linear attention are the approximate methods.
- The rest of this site follows the corrected version.

:::

## Which method attacks which cost

<Infographic
  src="/img/bits-llm-ram-s7/s7-methods-costs.png"
  alt="A map with a compute cost on the left and a memory and KV cache cost on the right. FlashAttention and sparse attention sit under compute. MQA, GQA, MLA and PagedAttention sit under memory. Linear attention attacks both."
  caption="Where to look: 1. the two top boxes are the two costs. 2. the tags under each method name the phases it helps: Train, Prefill, Decode. 3. the bottom box spans both costs."
/>

- **FlashAttention** is exact. It does the same maths with far fewer memory trips: it cuts HBM input and output, **not** the floating-point operations.
  - It speeds up mostly **prefill**, and not as much **decode**. Decode eases, but not as much as prefill.
  - It also plays a significant role in **training**.
- **Sparse attention** is the approximation of the flash idea: it attends to fewer tokens. There are several schemes: **sliding window** (the simple one), and the learned ones, native sparse attention (NSA) and DeepSeek sparse attention (DSA).
  - It gives gains in **train, prefill and decode**.
- If the problem is the KV cache, the problem is **memory-bound**, and it is usually worse in the **decode** phase.
  - MQA, GQA and multi-head latent attention (MLA) target this. They shrink what gets cached. GQA is used in Llama 3. They mainly speed up decode.
  - PagedAttention, from Session 6, also helps the decode side by cutting waste in the cache.
- **Linear attention**, called Kimi Delta Attention (KDA) or Kimi Linear, solves **both** compute and memory problems. It has linear compute, and a **fixed-size recurrent state replaces the growing cache**. It helps in **train, prefill and decode**.
- Efficiency gains are measured against **full attention**. That is the benchmark: what would the compute be with no optimisation at all.
- Some claims in papers are **yet to be independently verified**. This is an active area of research.

<Infographic
  src="/img/bits-llm-ram-s7/where-the-loss-lives.svg"
  alt="Four cards: FlashAttention is exact, MQA and GQA give a different model, MLA gives a different model, and quantisation is approximate."
  caption="Where to look: the last line says what changed in each case. Only quantisation rounds numbers. GQA, MQA and MLA change the model, not the maths of attention."
/>

## Common mistakes

1. **Calling FlashAttention an approximation.**
   - It feels right because it feels like a shortcut.
   - Instead: it computes exactly the same numbers. "Efficient" here does not mean "approximate".
2. **Thinking FlashAttention removes the quadratic work.**
   - It feels right because it is faster for long prompts.
   - Instead: it keeps the same operations and cuts the memory trips. Chapter 2 shows this.
3. **Mixing up the two costs.**
   - It feels right because both involve attention.
   - Instead: the $L^2$ cost is compute. The growing cache is memory. Different methods target each.
4. **Quoting a paper's quality claim as fact.**
   - It feels right because it is published.
   - Instead: some claims are still waiting for independent checks.

## Practice questions

:::note Added for this site

- The class had no quiz on this part. These questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> Why does a prompt of 100 tokens cost far more than a prompt of 10 tokens in attention?</summary>

- Attention work grows with the square of the length.
- $10^2 = 100$ pairs against $100^2 = 10{,}000$ pairs: ten times the length, a hundred times the work.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name one method that attacks the compute cost and one that attacks the KV-cache cost.</summary>

- Compute: FlashAttention (mainly prefill) or sparse attention.
- KV cache: MQA, GQA, MLA or PagedAttention.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Which of FlashAttention, sparse attention and GQA are exact in the sense of "same numbers as standard attention"?</summary>

- FlashAttention is exact.
- Sparse attention is approximate.
- GQA computes its own attention exactly, but a GQA model is a **different model** from a multi-head one, so its numbers differ. Chapter 3 explains this.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> A claim says a new attention method "beats full attention". What should you check before relying on it?</summary>

- Whether the claim has been verified independently.
- Which phase it helps: train, prefill or decode.
- What it was compared against: full attention is the baseline for efficiency claims.

</details>

## Go deeper

- The course slides credit *Transformers in Practice* (Zhou, 2026, DeepLearning.AI) for many figures. They were not re-opened for this page.
- The course slides cite a Sebastian Raschka article on visual attention variants. It was not re-opened for this page.

## Check yourself

- I can say why attention work grows with the square of the length.
- I can name what quadratic attention hurts in training and in inference.
- I can say which methods are exact and which are approximate.
- I can place a method on the cost map and name the phase it helps.

## Where to go next

- Next: [FlashAttention](/docs/bits/llm-for-gen-ai/session-7-by-ram/flash-attention).
- Related: [PagedAttention](/docs/bits/llm-for-gen-ai/session-6-by-ram/paged-attention) from Session 6.
