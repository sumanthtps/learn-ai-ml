---
id: bits-llm-ram-s7-reference
title: "Session 7 cheatsheet: FlashAttention, KV-sharing, quantisation, distillation"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/session-7-by-ram/cheatsheet
description: "One-page revision of Session 7: the cost map, the online-softmax steps, MHA, MQA, GQA and MLA cache sizes, the symmetric and asymmetric quantisation formulas, distillation, a comparison table, traps and twenty likely questions with worked answers."
tags: [bits, llm-inference, cheatsheet]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 7 · Prof. Prasad P. Ramanathan · 6 December 2026.

**In one line.** Attention costs order $L^2$; FlashAttention is exact and removes memory trips, MQA, GQA and MLA shrink the cache by changing the model, quantisation rounds weights, and distillation trains a small student on a teacher's answers.

:::note Added for this site

- Numbers on this sheet come from the five chapters or were recomputed for this site. Model compression is outside the mid-semester syllabus, as announced on 12 December 2026.

:::

## The session on one page

```mermaid
flowchart TB
  A["Attention cost grows as L squared"] --> B["Compute-bound<br/>train and prefill"]
  A --> C["Memory-bound<br/>KV cache, decode"]
  B --> F["FlashAttention<br/>EXACT, kernel choice"]
  B --> SP["Sparse attention<br/>approximate"]
  C --> G["MQA, GQA<br/>share K and V"]
  C --> M["MLA<br/>compress K and V"]
  C --> P["PagedAttention<br/>manage the cache"]
  A --> LIN["Linear attention KDA<br/>both costs"]
  X["Model compression"] --> Q["Quantisation<br/>fewer bits per weight"]
  X --> D["Distillation<br/>small student"]
```

## Chapter 1: the cost map

- Attention is order $L^2$. Six tokens give $6 \times 6 = 36$ pairs.
- Training: compute hurts, and memory hurts through the backward pass. Inference: long prompts are hard, and decode slows as the cache grows.
- Standard softmax attention is the **gold standard**. It has global context and is parallel.
- Exact: FlashAttention. Approximate: sparse attention, linear attention.
- Which phase: FlashAttention helps prefill most. MQA, GQA, MLA and PagedAttention help decode. Linear attention helps all three.

## Chapter 2: FlashAttention

- Naive flow: load $Q, K$; compute $S$; **write $S$**; reload $S$; softmax to $A$; **write $A$**; reload $A$, $V$; compute $O$.
- $S$ and $A$ are $N \times N$. Moving them wastes memory bandwidth.
- FlashAttention **tiles** $Q, K, V$ into SRAM and keeps **three running values**: maximum $m$, sum $l$, weighted sum $o$.
- Update for a new score $x$ with value $v$:

$$
m' = \max(m, x), \qquad l' = l\,e^{m - m'} + e^{x - m'}, \qquad o' = o\,e^{m - m'} + e^{x - m'}\,v, \qquad \text{output} = o / l
$$

- In words: when the maximum rises, shrink everything stored by $e^{m - m'}$, then add the new term.
- Exact, same floating-point operations, much less HBM traffic. It does **not** cut the $L^2$ compute, shrink the KV cache, avoid special kernels, or touch weights.
- Supported on newer NVIDIA cards (A100, RTX 4090, H100, B200). Check with the framework's attention-implementation setting.
- Accuracy-critical, long context: **FlashAttention**. Out of memory from the $N \times N$ matrix: **FlashAttention**, a kernel change not a model change.
- Worked numbers: scores $2, 1, 3$ with values $[2,0]$, $[1,1]$, $[3,1]$ give $o / l = [2.5752, 0.7553]$.

## Chapter 3: MQA, GQA and MLA

- **MHA**: every head has its own K and V. **MQA**: all heads share one. **GQA**: groups of heads share.
- Cache per token per layer: MHA $2 h\,d_h$, GQA $2 g\,d_h$, MQA $2 d_h$, MLA latent width $r$.
- 8 heads of width 64: MHA 1024, GQA with 2 groups 256 (4 times smaller), MQA 128 (8 times smaller).
- Inside a GQA or MQA model attention is exact. The model is **different** from an MHA model, so values differ slightly. The loss is representational capacity, fixed at **training time**.
- **MLA**: $h \to c_{KV} \to K, V$. Cache only $c_{KV}$. Down-projection and up-projection, the LoRA idea. About 10 times smaller than MHA on the slides. Costs an extra matrix multiply per step and is harder to build.
- DeepSeek introduced MLA. A 30B model on the slides stays with GQA.

## Chapter 4: quantisation

- Symmetric, $b$ bits, highest absolute value $\alpha$:

$$
s = \frac{2^{b-1} - 1}{\alpha}, \qquad q = \operatorname{round}(s\,x), \qquad \hat{x} = q / s
$$

- Asymmetric, minimum $\beta$, maximum $\alpha$:

$$
s = \frac{2^{b} - 1}{\alpha - \beta}, \qquad z = \operatorname{round}(-s\,\beta) - 2^{b-1}, \qquad q = \operatorname{round}(s\,x + z), \qquad \hat{x} = \frac{q - z}{s}
$$

- In words: stretch the range over the integer grid, shift by $z$ so the minimum sits on the lowest code, round, and undo both to come back.
- Worked: $\alpha = 10.8$, $x = -1.95$. Symmetric: $s = 11.76$, $q = -23$, $\hat{x} = -1.96$. Asymmetric with $\beta = -7.59$: $s = 13.86$, $z = -23$, $q = -50$, $\hat{x} = -1.948$.
- Calibration chooses $[\beta, \alpha]$. **PTQ**: quantise a trained model, no retraining, good at 8 bits. **QAT**: train with fake-quantise operators, better at 2 to 4 bits, needs GPU time.
- Weights only (W4A16) or weights plus activations (W8A8). Data types: FP8, NF4.
- 7B weights: 28 GB (FP32), 14 GB (FP16), 7 GB (INT8), 3.5 GB (INT4).

## Chapter 5: distillation

- Teacher answers prompts. Prompt and answer pairs train a **student**. Only the student is served.
- **Response distillation**: cross-entropy on answers, works with closed APIs. **Logit distillation**: match teacher probabilities with KL divergence, needs logits.
- Not the same as speculative decoding: there both models run at serving time and the output is exact.
- Step by step: the teacher gives a rationale and a label, and the student learns both.
- Fit: a narrow, repeated set of tasks. Lowest latency and VRAM. High up-front compute.

## Compare and choose

| Method | Attacks | Exact? | Changes model? | Phase helped |
| --- | --- | --- | --- | --- |
| FlashAttention | HBM traffic of $S$, $A$ | Yes | No, a kernel | Prefill, train, some decode |
| Sparse attention | Compute, memory | No | No | Train, prefill, decode |
| MQA, GQA | KV cache size | Exact inside the model | Yes, trained in | Decode |
| MLA | KV cache size | Exact inside the model | Yes, trained in | Decode |
| PagedAttention | Cache waste | Yes | No | Decode |
| Linear attention (KDA) | Both | No | Yes | Train, prefill, decode |
| Quantisation | Weight memory | No, rounds | No (PTQ) | All |
| Distillation | Model size | No | Yes, a new small model | All |

<Infographic
  src="/img/bits-llm-ram-s7/where-the-loss-lives.svg"
  alt="Four cards: FlashAttention is exact, MQA and GQA give a different model, MLA gives a different model, and quantisation is approximate."
  caption="Where to look: the last line of each card says what changed."
/>

## Traps

- FlashAttention is **not** an approximation. Efficient does not mean approximate.
- FlashAttention does not shrink the KV cache. GQA, MQA and MLA do.
- A GQA model and an MHA model are different models, even though each computes attention exactly.
- In asymmetric mode the integer 0 is not the float 0.0. The zero point is.
- 8-bit PTQ is usually safe. Much lower bit widths need calibration or QAT.
- Distillation is not speculative decoding.
- Logit distillation needs logits and does not work with a closed API.

## Likely questions

<details>
<summary><strong>Q1 (Easy).</strong> Why is attention $O(L^2)$?</summary>

- Every one of $L$ tokens is compared with up to $L$ tokens, so about $L^2$ pairs.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Is FlashAttention exact or approximate?</summary>

- Exact. It gives the same output as standard attention.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Which matrices does FlashAttention avoid writing back to VRAM?</summary>

- The score matrix $S$ and the attention weights $A$, both $N \times N$.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> Name the three running quantities of online softmax.</summary>

- Running maximum, running normalisation sum, running weighted value sum.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A 12,000-token prompt runs out of memory on one GPU, and not because of the KV cache. You cannot change the output. What do you do?</summary>

- Use FlashAttention: a kernel change. The $N \times N$ score matrix is never stored.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Do the online softmax for scores $0, 2$ with values $[1,0]$, $[0,1]$.</summary>

- After key 1: $m = 0$, $l = 1$, $o = [1,0]$.
- Key 2: new maximum 2, scale $e^{-2} = 0.1353$. $l = 1.1353$, $o = [0.1353, 1]$.
- Output $[0.1192, 0.8808]$, the softmax weights.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> For $N = 4096$ and $d_k = 64$, by what ratio does tiling reduce the counted traffic?</summary>

- Ratio $= 1 + N / d_k = 1 + 64 = 65$. This counts only the $S$ and $A$ round trips.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> A model has 16 heads of width 64, 24 layers, 2000 tokens, 2 bytes per number. Give the KV cache for MHA, GQA with 4 groups and MQA.</summary>

- MHA: $2\times 16\times 64 = 2048$ numbers per token per layer. $2048\times 24\times 2000\times 2 = 196{,}608{,}000$ bytes, $187.5$ MiB.
- GQA with 4 groups: $512$ numbers, $46.875$ MiB, 4 times smaller.
- MQA: $128$ numbers, $11.72$ MiB, 16 times smaller.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> Are GQA attention values the same as MHA values? Why or why not?</summary>

- No. They are different models. Inside each, attention is exact.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> How does MLA shrink the cache?</summary>

- It stores one compressed vector $c_{KV}$ of width $r$ and rebuilds K and V by up-projection.

</details>

<details>
<summary><strong>Q11 (Medium).</strong> What is the extra cost of MLA against GQA?</summary>

- An extra matrix multiply per decode step, and a more complex architecture.

</details>

<details>
<summary><strong>Q12 (Medium).</strong> Symmetric 8-bit, $\alpha = 8$. Quantise and rebuild $3.1$.</summary>

- $s = 127 / 8 = 15.875$. $3.1\times 15.875 = 49.21 \to 49$.
- Rebuilt $49 / 15.875 = 3.0866$. Error $0.0134$.

</details>

<details>
<summary><strong>Q13 (Medium).</strong> Asymmetric 8-bit, $\alpha = 6$, $\beta = -2$. Give $s$, $z$ and the code for $1.0$.</summary>

- $s = 255 / 8 = 31.875$. $z = \operatorname{round}(63.75) - 128 = -64$.
- Code $= \operatorname{round}(31.875 - 64) = -32$. Rebuilt $(-32 + 64) / 31.875 = 1.0039$.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> Quantise $-1.95$ with $\alpha = 10.8$, 8 bits, symmetric.</summary>

- $s = 11.76$. $-1.95 \times 11.76 = -22.93 \to -23$. Rebuilt $-1.96$.

</details>

<details>
<summary><strong>Q15 (Medium).</strong> Weight memory of a 70B model at FP16, INT8 and INT4?</summary>

- $140$ GB, $70$ GB and $35$ GB. Weights only.

</details>

<details>
<summary><strong>Q16 (Medium).</strong> PTQ against QAT?</summary>

- PTQ converts a trained model with no retraining and works well at 8 bits. QAT simulates rounding during training and keeps accuracy at 2 to 4 bits.

</details>

<details>
<summary><strong>Q17 (Medium).</strong> What is calibration?</summary>

- Choosing the range $[\beta, \alpha]$ to quantise into, by running real inputs and recording the minimum and maximum.

</details>

<details>
<summary><strong>Q18 (Medium).</strong> Distillation against speculative decoding?</summary>

- Speculative decoding runs a draft and a target at serving time and the output is exact. Distillation trains a small student from recorded teacher answers and serves only the student.

</details>

<details>
<summary><strong>Q19 (Stretch).</strong> Which distillation flavour works with a closed API, and why?</summary>

- Response distillation: it needs only inputs and outputs. Logit distillation needs logits.

</details>

<details>
<summary><strong>Q20 (Stretch).</strong> A hospital model reads 2,000-token histories and accuracy is the only metric. Pick a method and say what to avoid.</summary>

- FlashAttention. Avoid MQA, GQA and sparse or sliding-window attention, which can change or lose long-range links.

</details>

## Code patterns

- Online softmax update: `new_m = max(m, x)`, `scale = exp(m - new_m)`, `l = l*scale + exp(x - new_m)`, `o = o*scale + exp(x - new_m)*v`.
- Symmetric quantise: `scale = (2**(b-1)-1)/alpha`, `q = round(scale*x)`, `back = q/scale`.
- Asymmetric: `scale = (2**b-1)/(alpha-beta)`, `zero = round(-scale*beta) - 2**(b-1)`, `q = round(scale*x + zero)`, `back = (q-zero)/scale`.
- KV numbers per token: `2*heads*dh`, `2*groups*dh`, `2*dh`, `r`.

## Read more

- Chapters: [cost map](/docs/bits/llm-for-gen-ai/session-7-by-ram/cost-map), [FlashAttention](/docs/bits/llm-for-gen-ai/session-7-by-ram/flash-attention), [MQA, GQA, MLA](/docs/bits/llm-for-gen-ai/session-7-by-ram/mqa-gqa-mla), [quantisation](/docs/bits/llm-for-gen-ai/session-7-by-ram/quantisation), [distillation](/docs/bits/llm-for-gen-ai/session-7-by-ram/distillation).
- Next: [Session 8, the revision class](/docs/bits/llm-for-gen-ai/session-8-by-ram/before-you-start).
