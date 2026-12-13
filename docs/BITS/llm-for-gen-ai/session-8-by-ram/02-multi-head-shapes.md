---
id: bits-llm-ram-s8-heads
title: "Multi-head attention shapes: from six tokens of width 768 to a 6 by 768 output"
sidebar_label: "2 · Multi-head shapes"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/session-8-by-ram/multi-head-shapes
description: "Sample question 2 worked in full: the equal-split scheme, the shape of every per-head matrix, concatenation and the output projection, the parameter count, and why splitting into heads keeps the compute the same as one full-width head."
tags: [bits, llm, revision]
---

import Infographic from '@site/src/components/Infographic';
import BitsMhaShapesLab from '@site/src/components/viz/BitsMhaShapesLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026.

**In one line.** Split the model width equally over the heads, project each head to a narrow $Q$, $K$ and $V$, attend, glue the heads back together and project once more, and you must end with the same shape you started with.

:::tip Before you start

- [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review) from Session 4.
- [Weight tying and the head](/docs/bits/llm-for-gen-ai/session-8-by-ram/weight-tying) for the shape-chain habit.
- Reading time: about 30 minutes. After this chapter you can:
  - give $d_k$, the per-head weight shapes and the $Q$, $K$, $V$ shapes for any $N$, $d$ and $h$;
  - state the concatenated shape and the shape of $W_O$;
  - show that $h$ heads of width $d/h$ cost the same as one head of width $d$.

:::

:::note Source and status

- Follows the class of 12 December 2026 from the first mention of the number of heads to the discussion of compute, with slides 8 and 9 of the sample-question deck.
- Code ran with Python 3.12 and NumPy with seeded random weights. The lab was type-checked and cross-checked against the Python numbers. It was not opened in a browser.

:::

## In 30 seconds

- A newsroom has 12 editors reading the same article. Each is assigned one narrow topic, such as numbers or grammar.
- Each editor works on a thin slice of the article, then all notes are pasted side by side and tidied into one report.
- The report has the same layout as the article. That is the shape rule.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| $N$ | Number of tokens in the input | 6 |
| $d$ | Model dimension, the width of each token vector | 768 |
| $h$ | Number of attention heads | 12 |
| $d_k$, $d_v$ | The width of one head's keys and values | $768 / 12 = 64$ |
| Equal split | Each head gets $d / h$ of the width | 64 each |
| Concatenate | Glue the head outputs side by side | $12 \times 64 = 768$ |
| $W_O$ | The output projection after concatenation | $[768 \times 768]$ |

## Sample question 2: multi-head attention shape calculations

- A Transformer LLM has input length $N = 6$, model dimension $d = 768$ and $h = 12$ attention heads. Assume the **standard equal-split scheme** of the original Transformer.
- Remember what heads are for. One way to think about it: one head might take care of numbers, another of grammar, a third of spelling. There are 12 different heads.

### What "equal split" means

- The model dimension is 768, so the embedding matrix has **768 columns**.
- These 768 columns come from **12 heads**. In an equal split each head gets $768 / 12$ columns.
- In the course figure the model width was 4096 and each token was a row of that width. With 12 heads, the 4096 is split: each head contributes 4096 divided by 12. Here it is 768 divided by 12.

### (a) The per-head dimensions

$$
d_k = d_v = \frac{d}{h} = \frac{768}{12} = 64
$$

- In words: each head works on a 64-wide slice of the model dimension.

### (b) Shapes of the projection matrices $W_Q$, $W_K$, $W_V$

- Each head's weights are $[d \times d_k]$:

$$
W_Q^{(i)},\; W_K^{(i)},\; W_V^{(i)} \in \mathbb{R}^{768 \times 64}
$$

- They need **768 rows** so that the multiplication with a 768-wide input is possible. They have **64 columns**, the head width. $W_V$ can also be written $[d \times d_v]$, the same value here.

### (c) Shapes of $Q$, $K$, $V$ for one head

- The input $X$ has $N$ tokens of width $d$: $[6 \times 768]$.
- The slide's own ink shows the same chain: the input matrix $1 \times 768$ per token, times a projection matrix $768 \times 64$, gives a $1 \times 64$ output per token. The projection is a **linear layer**.

<Infographic
  src="/img/bits-llm-ram-s8/s8-heads-ink.png"
  alt="The sample question slide with red handwriting: an input matrix 1 by 768 times a projection matrix 768 by 64 gives 1 by 64 per token, labelled linear layer, with the weight matrices and the shapes of Q, K and V underlined."
  caption="Where to look: 1. the red chain at the top right: 1 by 768 times 768 by 64 equals 1 by 64 per token. 2. the underlined W Q, W K, W V in part (b). 3. the underlined Q, K, V in part (c)."
/>

- After the per-head projection:

$$
Q = X W_Q^{(i)}:\quad [6 \times 768] \times [768 \times 64] = [6 \times 64]
$$

- $K$ and $V$ are the same: each is $[6 \times 64]$.
- The shape depends on the per-head dimension, which is the model dimension divided by the number of heads.

<Infographic
  src="/img/bits-llm-ram-s8/mha-shapes.svg"
  alt="Five boxes in a row: input X of shape 6 by 768, per-head Q K V of shape 6 by 64 with weights 768 by 64, twelve head outputs of 6 by 64, concatenation 6 by 768, and the output projection W O of 768 by 768 giving 6 by 768."
  caption="Where to look: 1. follow the shape under each box: 6 by 768, 6 by 64, 6 by 64, 6 by 768, 6 by 768. 2. the last line gives the cost."
/>

### (d) The concatenated output and $W_O$

- Inside each head attention produces a $[6 \times 6]$ weight matrix. Multiplied by the value matrix $[6 \times 64]$, each head's output is $[N \times d_v] = [6 \times 64]$.
- The 12 head outputs are **concatenated**:

$$
[N \times (h\,d_v)] = [6 \times 768]
$$

- The output projection $W_O$ has shape $[(h\,d_v) \times d] = [768 \times 768]$.

### (e) Final shape, and why compute stays the same

- The multi-head output $A$ is $[6 \times 768] \times [768 \times 768] = [6 \times 768]$:

$$
A \in \mathbb{R}^{N \times d} = [6 \times 768]
$$

- This is **non-negotiable**: six tokens of width 768 go in, so six tokens of width 768 must come out. A simple way to check that the matrices are right is to ask what shape each weight must have to force this.

Why does splitting into heads keep compute about the same? Each head works in a $d/h$ dimensional subspace.

1. Per-head attention cost is of order $N^{2}\, d_k$, because the score matrix is $N \times N$ and each entry is a dot product of length $d_k$.
2. There are $h$ heads, so the total is $h \cdot N^{2} \cdot d_k$.
3. With $d_k = d / h$: $h \cdot N^{2} \cdot (d / h) = N^{2} d$.
4. A single full-width head also costs $N^{2} d$.

- In words: twelve small heads each do one twelfth of the work that a single large head would do, so the total does not grow twelve times.
- Splitting keeps the total floating-point operations comparable and still gives multiple representation subspaces.

With numbers: $12 \times 6^{2} \times 64 = 27{,}648$, and $6^{2} \times 768 = 27{,}648$.

<Infographic
  src="/img/bits-llm-ram-s8/s8-cost-ink.png"
  alt="The slide for parts d and e with the cost expression h times N squared times d over h circled, then equals N squared times d circled in red."
  caption="Where to look: the red circles in the explanation of part (e): h times N squared times d over h, and the result N squared times d."
/>

### Counting the weights

- Per head, $W_Q$, $W_K$ and $W_V$ each hold $768 \times 64 = 49{,}152$ numbers, so $3 \times 49{,}152 = 147{,}456$ per head.
- Twelve heads: $12 \times 147{,}456 = 1{,}769{,}472$.
- $W_O$: $768 \times 768 = 589{,}824$.
- Total: $2{,}359{,}296 = 4 \times 768^{2}$.

:::note Added for this site

- The weight count is not part of the question. It is added so you can check the shape arithmetic: four $d \times d$ matrices' worth, however many heads you use.

:::

## Code you can run

Build the whole path with random weights and print the shape at every stage.

```python
import numpy as np

rng = np.random.default_rng(0)
N, d, h = 6, 768, 12
dk = d // h
X = rng.normal(size=(N, d))
WQ = rng.normal(size=(h, d, dk)) * 0.02
WK = rng.normal(size=(h, d, dk)) * 0.02
WV = rng.normal(size=(h, d, dk)) * 0.02
WO = rng.normal(size=(h * dk, d)) * 0.02

heads = []
for i in range(h):
    Q, K, V = X @ WQ[i], X @ WK[i], X @ WV[i]
    S = Q @ K.T / np.sqrt(dk)
    A = np.exp(S - S.max(axis=1, keepdims=True))
    A = A / A.sum(axis=1, keepdims=True)
    heads.append(A @ V)

print("dk", dk, "W per head", WQ[0].shape, "Q K V", Q.shape, "scores", S.shape, "head output", heads[0].shape)
concat = np.concatenate(heads, axis=1)
out = concat @ WO
print("concatenated", concat.shape, "WO", WO.shape, "output", out.shape)
print("attention weights", WQ.size + WK.size + WV.size + WO.size, "equals 4 d squared", 4 * d * d)
print("cost with heads", h * N * N * dk, "single head", N * N * d)
```

**Reading the output.**

- `dk 64`, `W per head (768, 64)`, `Q K V (6, 64)`: the answers to (a), (b) and (c).
- `scores (6, 6)`: each head's attention matrix is $N \times N$.
- `concatenated (6, 768)`, `WO (768, 768)`, `output (6, 768)`: the answers to (d) and (e). The output shape equals the input shape.
- `attention weights 2359296 equals 4 d squared 2359296`.
- `cost with heads 27648 single head 27648`: the compute argument in numbers.

**Line by line.**

- `h * dk` equals `d`, which is why `WO` is square here.
- `heads.append(A @ V)` keeps each head's $[6 \times 64]$ result. `np.concatenate(..., axis=1)` glues them side by side.

## Lab: change $N$, $d$ and $h$

<BitsMhaShapesLab />

**What each control does.**

- **tokens N**: the number of input tokens.
- **model width d**: 256, 512, 768, 1024 or 4096.
- **heads h**: the number of heads. If $d$ is not divisible by $h$ the lab says the equal split fails.
- **show data**: $d_k$, the weight counts and the two costs.

**Try it yourself.**

1. Keep the defaults ($N = 6$, $d = 768$, $h = 12$). $d_k$ is 64, the output is $6 \times 768$, total weights are 2,359,296 and both costs are 27,648.
2. Set $h$ to 6. $d_k$ doubles to 128, there are half as many heads, but the weights stay 2,359,296 and the cost stays 27,648. The split does not change the total.
3. Set $d$ to 4096 and $h$ to 12. The lab reports that 4096 is not divisible by 12. $4096 / 12 = 341.33$, so the equal split fails. Try $h = 16$ or $8$ instead.

## Common mistakes

1. **Writing $W_Q$ as $[64 \times 768]$.**
   - It feels right because the output is 64 wide.
   - Instead: rows must match the input width, 768. It is $[768 \times 64]$.
2. **Saying 12 heads cost 12 times as much.**
   - It feels right because there are 12 of them.
   - Instead: each head is 12 times narrower, so the total is the same.
3. **Forgetting $W_O$.**
   - It feels right because concatenation already gives $6 \times 768$.
   - Instead: the output projection mixes the heads. It is $[768 \times 768]$.
4. **Letting the output shape change.**
   - It feels right because attention reduces to 64.
   - Instead: the block must return $[N \times d]$, so the next layer can stack on it.

## Practice questions

:::note Added for this site

- The class gave parts (a) to (e). These extra questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> $N = 10$, $d = 512$, $h = 8$. Give $d_k$ and the shape of $Q$ for one head.</summary>

- $d_k = 512 / 8 = 64$. $Q$ is $[10 \times 64]$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Same numbers. Give the concatenated shape and the shape of $W_O$.</summary>

- Concatenated: $[10 \times 512]$. $W_O$: $[512 \times 512]$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> For $d = 512$, $h = 8$, how many weights are in $W_Q$, $W_K$, $W_V$ and $W_O$ together?</summary>

- Per head, three matrices of $512 \times 64 = 32{,}768$: $98{,}304$. Eight heads: $786{,}432$.
- $W_O$: $512 \times 512 = 262{,}144$.
- Total $1{,}048{,}576 = 4 \times 512^{2}$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Show that $h = 8$ heads cost the same as one head for $N = 10$, $d = 512$.</summary>

- With heads: $8 \times 10^{2} \times 64 = 51{,}200$.
- One head: $10^{2} \times 512 = 51{,}200$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why must the output of the attention block have the same shape as its input?</summary>

- The residual connection adds the input to the output, and the next layer expects the same width.
- So $[N \times d]$ in must give $[N \times d]$ out.

</details>

## Go deeper

- The original Transformer paper by Vaswani and others is cited by Vaswani and others for the equal-split scheme. It was not re-opened for this page.

## Check yourself

- I can give $d_k$, $W_Q$, $W_K$, $W_V$, $Q$, $K$ and $V$ shapes for given $N$, $d$, $h$.
- I can state the concatenated shape and $W_O$.
- I can show that the head count does not change the attention cost.

## Where to go next

- Next: [Scaling laws and over-training](/docs/bits/llm-for-gen-ai/session-8-by-ram/scaling-laws).
- Related: [Attention numerical examples](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples).
