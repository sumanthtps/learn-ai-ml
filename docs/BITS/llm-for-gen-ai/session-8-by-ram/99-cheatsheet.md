---
id: bits-llm-ram-s8-reference
title: "Session 8 cheatsheet: mid-semester revision with model answers"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/session-8-by-ram/cheatsheet
description: "One-page revision of Session 8: shape chains, the formulas and numbers of the eight sample questions, a compare table, common traps, byte-pair encoding steps and about twenty likely questions with worked answers."
tags: [bits, llm, revision, cheatsheet]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026.

**In one line.** Most of the paper is shapes and short worked numbers, so for each sample question know the chain of shapes, the one formula, and the one number you must quote.

:::note Added for this site

- Every number is from the six chapters or was recomputed for this site. Quantisation and distillation are outside the mid-semester scope. FlashAttention, MQA, GQA and MLA are inside.

:::

## The session on one page

```mermaid
flowchart TB
  Q1["Q1 Weight tying<br/>shapes, 204.8 M saved"] --> Q2["Q2 Multi-head shapes<br/>d_k = 64, output 6 x 768"]
  Q2 --> Q3["Q3 Scaling laws<br/>5 x 2 and 3.16 x 3.16, 20 tokens per parameter"]
  Q3 --> Q4["Q4 Prefill and decode<br/>ratio 3.0 and 0.5"]
  Q4 --> Q5["Q5 Fragmentation<br/>internal and external"]
  Q5 --> Q6["Q6 Top-k and top-p<br/>count against mass"]
  Q6 --> Q7["Q7 Loop and stop<br/>min(1800, 1696) = 1696"]
  Q7 --> Q8["Q8 Activations<br/>ReLU, GELU, SwiGLU"]
```

## Chapter 1: weight tying

- $E: [V \times d] = [50000 \times 4096]$. Output matrix (tied): $E^{T}: [d \times V]$.
- One-hot $[1 \times V]$ times $E$ is $[1 \times d]$: it selects a row.
- Hidden state $[1 \times d]$ times $E^{T}$ is $[1 \times V]$ logits. Softmax gives probabilities.
- Weights: $50000 \times 4096 = 204{,}800{,}000$. Untied $409.6$ M, tied $204.8$ M, saved about $205$ M.
- Benefit: less memory, one shared semantic space. Cost: higher training and validation loss.
- Generation uses the **last position's** logits, because of causal masking.

## Chapter 2: multi-head shapes

- $d_k = d_v = d / h = 768 / 12 = 64$.
- $W_Q, W_K, W_V$: $[768 \times 64]$ per head. $Q, K, V$: $[6 \times 64]$ per head. Scores: $[6 \times 6]$.
- Concatenate: $[6 \times 768]$. $W_O$: $[768 \times 768]$. Output $A$: $[6 \times 768]$.
- Cost: $h \cdot N^{2} \cdot d_k = N^{2} d$. With numbers: $12 \times 36 \times 64 = 27{,}648 = 36 \times 768$.
- Weights: $4 d^{2} = 2{,}359{,}296$.

## Chapter 3: scaling laws

- 10 times compute. Kaplan: model about 5 times, data about 2 times. Chinchilla: both about $\sqrt{10} = 3.16$ times.
- Rule of thumb: 20 tokens per parameter. $8\text{ B} \times 20 = 160\text{ B}$ tokens. $70\text{ B} \times 20 = 1.4\text{ T}$.
- Llama 3 8B on 15 T tokens: $15000 / 160 = 93.75$ times the optimal.
- Why over-train: a smaller model trained longer is cheaper to serve, so training compute is traded for inference savings.
- Test-time compute: accuracy can also rise by spending compute at inference, for example chain of thought.

## Chapter 4: prefill, decode and fragmentation

- Prefill: many tokens, weights streamed **once**, **compute-bound**. Decode: one token, weights streamed **every step**, **memory-bandwidth-bound**.
- Ratio of arithmetic to weight streaming, 6 tokens, 2 us per stream, 1 us per token: prefill $6 / 2 = 3.0$, decode $6 / 12 = 0.5$.
- Internal fragmentation: unused space **inside** a reserved block. $4096 - 500 = 3596$ idle slots (87.8%).
- External fragmentation: free space **scattered** in pockets. Gaps $600 + 400 + 300 = 1300$ cannot host a request that needs 2048 contiguous.
- Both cut the number of concurrent requests and cause out-of-memory rejections. PagedAttention fixes both.

## Chapter 5: sampling, loop, activations

- Top-k keeps $k$ tokens. Top-p keeps the fewest tokens whose total reaches $p$.
- Peaked ($0.85, 0.08, 0.04$): top-k 3 keeps 3, top-p 0.8 keeps 1, so **top-p is stricter**. Flat (ten at $0.1$): top-k 3 keeps 3, top-p 0.8 keeps 8, so **top-k is stricter**.
- Loop: (1) tokenise with the chat template, (2) compute probabilities, (3) select and append, (4) stop or continue.
- Stop criteria: stop token, `max_new_tokens`, maximum context.
- Maximum new tokens $= \min(\text{max\_new\_tokens},\; \text{window} - \text{prompt}) = \min(1800, 4096 - 2400) = 1696$.
- ReLU: on and off. GELU and Swish: smooth. SwiGLU: $\text{Swish}(W_a x) \odot (W_b x)$, a learned valve.

## Chapter 6: the KV cache, numerically

- $W_Q = I$, $W_K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$, $W_V = \begin{bmatrix} 2 & 0 \\ 1 & 1 \end{bmatrix}$. Prompt "The cat": $x_1 = [1,0]$, $x_2 = [0,1]$. Then "sat": $x_3 = [1,1]$.
- $k_1 = [1,1]$, $v_1 = [2,0]$, $k_2 = [0,1]$, $v_2 = [1,1]$. New row for "sat": $q_3 = [1,1]$, $k_3 = [1,2]$, $v_3 = [3,1]$.
- Scores $[2, 1, 3]$, weights $[0.24, 0.09, 0.67]$, output $[2.58, 0.76]$ (unscaled). With $\sqrt{d_k}$: $[2.436, 0.716]$.
- Only $K$ and $V$ are cached, never queries.
- With cache: compute per token constant, VRAM grows with length and batch, memory-bandwidth-bound. Without: compute grows with length, VRAM minimal, compute-bound.
- Projection rows for $n$ generated tokens: $n(n+1)/2$ without, $n$ with.

## Chapter 7: revision walk

- BPE: split into characters, count adjacent pairs weighted by word counts, merge the best, repeat.
- Corpus hug 10, pug 5, pun 12, bun 4, hugs 5: merge 1 $(u, g) = 20$, merge 2 $(u, n) = 16$, merge 3 $(h, ug) = 15$.
- Input to the model: token embedding **plus** position embedding.
- The paper: numericals and conceptual questions, no objective questions. Revise by redoing each slide example.

## Numbers from the Session 6 slides

- Weights $=$ parameters $\times$ bytes. 7B at FP16: 14 GB, plus 2 GB KV cache: about 16 GB, fits one A100 40 GB.
- GPT-3 175B: 350 GB weights plus 9 GB cache: about 359 GB, needs at least 5 A100 80 GB.
- 70B at FP32 is 280 GB, at FP16 140 GB, at INT8 70 GB, at INT4 35 GB.
- A100 80 GB: HBM 2.0 TB/s, on-chip SRAM about 19 TB/s, CPU link 64 GB/s: spilling to CPU is about 31 times slower.
- A 500-token reply from a 70B model streams the weights 500 times.

## Compare and choose

| Question | One-line answer |
| --- | --- |
| Why is the unembedding the transpose? | $[1 \times d] \times [d \times V]$ must give $[1 \times V]$ |
| Why do heads not raise compute? | Each head is $d / h$ wide, so $h N^{2} (d / h) = N^{2} d$ |
| Kaplan or Chinchilla? | Kaplan: bigger model. Chinchilla: both equally. Still open |
| Why is decode memory-bound? | One token per pass, full weight stream every step |
| Internal or external fragmentation? | Inside the block, or between the blocks |
| Which is stricter, top-k or top-p? | Depends on the shape: peaked favours top-p stricter, flat top-k stricter |
| What binds the generation length? | The smaller of the user's cap and the window left |

<Infographic
  src="/img/bits-llm-ram-s8/weight-tying.svg"
  alt="Three boxes in a row: embedding E, transformer blocks, and unembedding E transpose, with the parameter counts untied and tied underneath."
  caption="Where to look: the shapes in the three boxes and the two green lines."
/>

## Traps

- Writing the unembedding as $[V \times d]$. It must be $[d \times V]$.
- Saying twelve heads cost twelve times as much.
- Saying Chinchilla grows both by ten times. It is $3.16$ each.
- Writing "15 trillion parameters". It is tokens.
- Saying prefill streams the weights once per token.
- Adding the free gaps to decide if a contiguous request fits.
- Reading top-p as "stay below $p$". Keep adding until the total reaches $p$.
- Giving a list "1800, 1696" instead of the single number 1696.
- Saying SwiGLU **adds** the branches. They are multiplied.

## Likely questions

<details>
<summary><strong>Q1 (Easy).</strong> $V = 32000$, $d = 2048$. Shapes of $E$ and the tied output matrix, and the weights saved by tying.</summary>

- $E$: $[32000 \times 2048]$. Output: $[2048 \times 32000]$.
- One matrix has $65{,}536{,}000$ weights. Tying saves that many.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does a one-hot row times $E$ give?</summary>

- The embedding of that token: one row of $E$, shape $[1 \times d]$.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Which position's logits generate the next token?</summary>

- The last position, because causal masking means it has seen every earlier token.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> $N = 10$, $d = 512$, $h = 8$. Give $d_k$, $Q$, the concatenated shape and $W_O$.</summary>

- $d_k = 64$. $Q$: $[10 \times 64]$. Concatenated: $[10 \times 512]$. $W_O$: $[512 \times 512]$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Show that 8 heads cost the same as one head for $N = 10$, $d = 512$.</summary>

- $8 \times 10^{2} \times 64 = 51{,}200$ and $10^{2} \times 512 = 51{,}200$.

</details>

<details>
<summary><strong>Q6 (Easy).</strong> Kaplan against Chinchilla for 10 times compute.</summary>

- Kaplan: model 5 times, data 2 times. Chinchilla: both about 3.16 times.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Compute-optimal tokens for a 13B model, and the ratio if it was trained on 5 T tokens.</summary>

- $13 \times 20 = 260$ B tokens.
- $5000 / 260 = 19.2$ times the optimal.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> Why does modern practice over-train relative to Chinchilla?</summary>

- A smaller model trained longer is cheaper to serve, with lower memory and latency. Extra training compute is traded for inference savings.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> Explain in two lines why prefill is compute-bound and decode is memory-bound.</summary>

- Prefill processes many tokens in one pass with the weights streamed once, so arithmetic dominates.
- Decode processes one token per pass but streams the full weights each step, so memory bandwidth dominates.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> 20 prompt tokens, 3 us per weight stream, 1 us of arithmetic per token. Give both ratios.</summary>

- Prefill $20 / 3 = 6.67$. Decode $1 / 3 = 0.33$.

</details>

<details>
<summary><strong>Q11 (Easy).</strong> Define internal and external fragmentation.</summary>

- Internal: reserved but unused space inside one block, such as $4096 - 500 = 3596$ idle slots.
- External: free memory scattered in pockets too small for a new contiguous request.

</details>

<details>
<summary><strong>Q12 (Medium).</strong> Gaps of 900, 700 and 500 slots. Does a 1,500-slot contiguous request fit?</summary>

- No. Total 2,100 but the largest gap is 900.

</details>

<details>
<summary><strong>Q13 (Medium).</strong> Probabilities $0.5, 0.3, 0.1, 0.05, 0.05$. Tokens kept by top-p with $p = 0.8$, and by top-k with $k = 3$.</summary>

- Top-p: totals 0.5, 0.8: keeps 2. Top-k: keeps 3.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> Construct a distribution where top-p is stricter than top-k, and one where it is the reverse.</summary>

- Peaked $0.85, 0.08, 0.04$: top-p 0.8 keeps 1, top-k 3 keeps 3.
- Flat ten at $0.1$: top-p 0.8 keeps 8, top-k 3 keeps 3.

</details>

<details>
<summary><strong>Q15 (Easy).</strong> List the four steps of the autoregressive loop.</summary>

- Tokenise with the chat template, compute the next-token distribution, select and append a token, stop or continue.

</details>

<details>
<summary><strong>Q16 (Medium).</strong> Window 8192, prompt 6000, `max_new_tokens` 4000. Maximum generated and the binding limit?</summary>

- $\min(8192 - 6000, 4000) = \min(2192, 4000) = 2192$. The window binds.

</details>

<details>
<summary><strong>Q17 (Easy).</strong> Name three stop criteria.</summary>

- A stop token, `max_new_tokens`, the maximum context.

</details>

<details>
<summary><strong>Q18 (Medium).</strong> Why do modern LLMs use SwiGLU instead of ReLU?</summary>

- It is smooth, gives better gradients, and gates the signal: the model learns how much information to pass. ReLU is only an on and off switch.

</details>

<details>
<summary><strong>Q19 (Medium).</strong> Do the first byte-pair merge for hug 10, pug 5, pun 12, bun 4, hugs 5.</summary>

- Count $(u, g) = 10 + 5 + 5 = 20$, the highest. Merge into `ug`.

</details>

<details>
<summary><strong>Q20 (Stretch).</strong> Give one benefit and one cost of weight tying, with a number.</summary>

- Benefit: about 205 million fewer parameters for $V = 50000$, $d = 4096$.
- Cost: published experiments report a higher training and validation loss.

</details>

<details>
<summary><strong>Q21 (Medium).</strong> With $W_K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ and a new token $x = [0, 2]$, give $k$ for the new cache row.</summary>

- $k = [0, 2] \cdot W_K = [0, 2]$.

</details>

<details>
<summary><strong>Q22 (Easy).</strong> Fill in the table: with the KV cache, compute per token, VRAM and bottleneck.</summary>

- Compute per token: constant. VRAM: grows linearly with sequence length and batch size. Bottleneck: memory bandwidth.

</details>

## Code patterns

- Row select: `one_hot @ E` equals `E[token_id]`.
- Logits: `h @ E.T`, then `softmax`.
- Heads: loop `i in range(h)`, `Q = X @ WQ[i]`, attend, `np.concatenate(heads, axis=1) @ WO`.
- Token limit: `min(max_new_tokens, window - prompt)`.
- Top-p: sort descending, add until the total is at least `p`.
- BPE: weight each adjacent pair by the word count, merge the best, recount.

## Read more

- Chapters: [KV cache numerical](/docs/bits/llm-for-gen-ai/session-8-by-ram/kv-cache-numerical), [weight tying](/docs/bits/llm-for-gen-ai/session-8-by-ram/weight-tying), [multi-head shapes](/docs/bits/llm-for-gen-ai/session-8-by-ram/multi-head-shapes), [scaling laws](/docs/bits/llm-for-gen-ai/session-8-by-ram/scaling-laws), [prefill, decode, fragmentation](/docs/bits/llm-for-gen-ai/session-8-by-ram/prefill-decode-fragmentation), [sampling, loop, activations](/docs/bits/llm-for-gen-ai/session-8-by-ram/sampling-loop-activations), [revision walk](/docs/bits/llm-for-gen-ai/session-8-by-ram/revision-walk).
- Back: [Session 7 cheatsheet](/docs/bits/llm-for-gen-ai/session-7-by-ram/cheatsheet).
