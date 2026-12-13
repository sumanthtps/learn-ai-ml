---
id: bits-llm-ram-s7-flash
title: "FlashAttention: tiling, online softmax and why the answer stays exact"
sidebar_label: "2 · FlashAttention"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/session-7-by-ram/flash-attention
description: "Follow one attention step through the GPU memory levels, see why the score and weight matrices make naive attention slow, and how tiling with online softmax avoids them while giving the exact same answer."
tags: [bits, llm-inference, flashattention]
---

import Infographic from '@site/src/components/Infographic';
import BitsOnlineSoftmaxLab from '@site/src/components/viz/BitsOnlineSoftmaxLab';
import BitsFlashTrafficLab from '@site/src/components/viz/BitsFlashTrafficLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 7 · Prof. Prasad P. Ramanathan · 6 December 2026.

**In one line.** FlashAttention computes exactly the same attention as the standard method, but it works on small tiles held in fast SRAM and keeps three running numbers, so the huge score and weight matrices never travel across the memory link.

:::tip Before you start

- [The cost map](/docs/bits/llm-for-gen-ai/session-7-by-ram/cost-map) for why attention is expensive.
- Softmax by hand, and subtracting the maximum, from [Before you start](/docs/bits/llm-for-gen-ai/session-7-by-ram/before-you-start).
- Reading time: about 45 minutes. After this chapter you can:
  - trace one attention step through VRAM and SRAM and name the two wasteful trips;
  - run the online softmax by hand on three scores and get the standard answer;
  - say what FlashAttention is, what it is not, and when to choose it.

:::

:::note Source and status

- Follows the class of 6 December 2026, from the first mention of FlashAttention to the two sample questions and the comparison with PagedAttention. Slides 20 to 29 are used.
- Code ran with Python 3.12 and NumPy. Every printed number below comes from those runs.
- The online-softmax lab is the same lab used in Session 6. Its numbers were re-computed for this page.
- The traffic lab counts only the trips named in this chapter. It is not a measurement of a real kernel.

:::

## In 30 seconds

- A cashier who walks to the stockroom after every single item is slow. One who grabs a basket of items first is quick.
- Naive attention writes two huge tables to slow memory and reads them straight back. FlashAttention keeps small pieces on the fast bench and never writes the tables.
- The cashier's total is the same. So is the attention answer.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| $S$ | The score matrix $QK^{T}/\sqrt{d_k}$ | $N \times N$ numbers |
| $A$ | The attention weights, softmax of $S$ | Each row adds to 1 |
| SRAM | Tiny, very fast memory beside the compute units | Holds one tile |
| Tiling | Cutting the matrices into small blocks that fit in SRAM | A block of keys |
| Online softmax | Softmax computed block by block with running numbers | $m$, $l$ and $o$ |
| Kernel | The GPU program that does the work | Chosen, not written, by you |

## The GPU picture, one token at a time

- The sketches below are adapted from a lecture on Transformers in the DeepLearning.AI course. That course is worth taking: most content is free and well explained.
- Recall the GPU. **VRAM** holds the model and the KV cache. The **HBM layer** is the information highway between VRAM and the **SRAM**, where the compute units sit.
- Whenever $W_Q$, $W_K$ and $W_V$ are applied to a token, the $Q$ matrix is loaded onto as many compute units as there are heads.
- So for every token you apply $QK^{T}$ across multiple heads. You load $Q$ and $K$ from memory onto the compute units.

<Infographic
  src="/img/bits-llm-ram-s7/s7-memory-traffic.png"
  alt="A GPU box with compute units on top, a double-headed arrow for the memory link, and VRAM below holding the LLM weights and the KV cache."
  caption="Where to look: 1. the row of compute units at the top. 2. the yellow bar with the two-way arrow: that is the link every number must cross. 3. the LLM and KV cache boxes in VRAM."
/>

### The naive flow, step by step

1. Load $Q$ and $K$ into the compute units.
2. Compute the score $S = QK^{T} / \sqrt{d_k}$ at each compute unit.
3. **Write all the $S$ values back to VRAM.**
   - Why? The softmax denominator is the sum of $e^{\text{score}}$ over the whole row. That sum can be taken only when every score is available.
   - So the scores are stored in a temporary matrix and reloaded.
4. Load $S$ back into the compute units and apply softmax to get the attention weights $A$.
5. **Write $A$ back to VRAM.**
6. Load $A$ and $V$ into the compute units and multiply them to get the output $O$.
7. Write $O$ to VRAM.

- Intermediate values live in the $S$ and $A$ matrices, which keep getting loaded and stored. **That movement is the biggest bottleneck.**
- Memory bandwidth is wasted reloading $S$ and $A$, because both are huge: of order $N^{2}$.
- Without optimisation, the VRAM holds $Q$, $K$, $V$, then $S$, then $A$, and finally the output.
- So the naive flow has **two** places with room for improvement: the write and reload of $S$, and the write and reload of $A$.

### The naive flow, one slide at a time

Each picture is one step of the flow above. The compute units are at the top, VRAM below, and the yellow bar is the link between them.

<Infographic
  src="/img/bits-llm-ram-s7/s7-flow-1-load-qk.png"
  alt="Each compute unit receives a piece of Q and K from the VRAM boxes."
  caption="Step 1. Load Q and K into the compute units. Where to look: the lines from the Q and K boxes to every compute unit."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-flow-2-score.png"
  alt="Each compute unit now holds Q, K and the score S it just computed, with the formula Q times K transpose over root d k."
  caption="Step 2. Calculate the attention score S. Where to look: every unit now shows Q K and S, and the formula sits at the right."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-flow-3-write-s.png"
  alt="Lines run from every compute unit down to a new S box in VRAM."
  caption="Step 3. Write the score matrix S back to VRAM. S is huge: sequence length squared, N squared."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-flow-4-softmax.png"
  alt="Lines run from the S box in VRAM back up to every compute unit, which now holds S and A."
  caption="Step 4. Load S back into the compute units and apply softmax to get the attention weights A."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-flow-5-write-a.png"
  alt="Lines run from every compute unit down to a new A box in VRAM beside the S box."
  caption="Step 5. Write A back to VRAM. A is also huge: N squared."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-flow-6-load-v.png"
  alt="Lines run from the V box in VRAM to every compute unit, which now holds V, A and O."
  caption="Step 6. Load V (and A) into the compute units to calculate the final output O."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-flow-7-write-o.png"
  alt="Lines run from every compute unit down to a small O box in VRAM."
  caption="Step 7. Write O back to VRAM. O is small: N by d. S and A, by contrast, are N by N."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-s-and-a-quadratic.png"
  alt="A GPU diagram where the S and A boxes in VRAM are outlined in red and labelled N squared."
  caption="Where to look: the red box around S and A. Both are N by N, and the caption says memory bandwidth is wasted reloading them."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-naive-flow.png"
  alt="Three stacked compute-unit panels. The first computes S from Q and K and writes it to VRAM. The second reads S, applies softmax and writes A. The third reads A and V and writes O."
  caption="Where to look: 1. follow the arrows down to the S box and back up. 2. the same for A. 3. only O is the useful result."
/>

## What FlashAttention changes

- FlashAttention **tiles** each of the matrices into small sub-matrices that just fit in SRAM.
- VRAM is huge, but SRAM is much smaller. So take small pieces of $Q$, $K$ and $V$, load them into SRAM, and **keep a running total** of what you compute in the SRAM itself.
- The full matrices cannot live in SRAM, so the intermediate $S$, $A$ and $O$ values are kept in SRAM as **running quantities**, not as full matrices in VRAM.
- Traditional softmax needs all the attention scores. FlashAttention processes attention in **small blocks** and uses a slightly different way to compute softmax, called **online softmax**.
- A tip: to see a numerical example, ask Gemini or ChatGPT for a **two by two** example of flash attention giving the exact same answer as normal softmax. It helps you see it in a quantitative way.

### Three matrix products and one softmax

The slide that sets up what FlashAttention optimises lists everything one compute unit holds: $Q, K, S, A, V, O$.

<Infographic
  src="/img/bits-llm-ram-s7/s7-matmuls.png"
  alt="A stack of compute-unit panels holding the six tiles Q, K, S, A, V and O, with Q, K and V drawn below as tall striped matrices."
  caption="Where to look: 1. the six tiles in one compute unit. 2. the big Q, K and V matrices below, which are n by d."
/>

1. Project each token to $Q$, $K$, $V$, each of shape $n \times d$.
2. $S = Q K^{T} / \sqrt{d}$ has shape $n \times n$: how strongly every query attends to every key.
3. $A = \operatorname{softmax}(S)$ has shape $n \times n$: each row is a probability distribution that sums to 1.
4. $O = A \cdot V$ has shape $n \times d$: a weighted blend of the value vectors.

- Why this matters: $S$ and $A$ are $n \times n$, so they grow quadratically with the sequence length. **Writing them to memory is the cost FlashAttention removes.**
- In words: three matrix products and one softmax, and only the two square matrices hurt.

<Infographic
  src="/img/bits-llm-ram-s7/s7-softmax-scores.png"
  alt="A three by three lower-triangular grid of attention scores s11 to s33 turned into attention weights a11 to a33 by softmax, with the third row highlighted."
  caption="Where to look: the highlighted last row. To normalise a3 you need s31, s32 and s33 together."
/>

### The hack: running quantities

- Normally you need the sum of $e^{\text{score}}$ for the denominator. That is why $S$ and $O$ go back to VRAM.
- The trick: for every block, keep a **current maximum score**, a **running sum** of the softmax denominator, and a **running weighted sum** of the $V$ values.
- You do not store all the score values. You just add up the $e^{\text{score}}$ terms and store **one number**.
- Each new block is loaded into SRAM. Its scores are computed, summed into the earlier stored value and kept right in SRAM.
- The weighted partial multiplication with $V$ is also kept as a running value.

Online softmax, step by step:

1. Process the first key and value block. Calculate attention scores between the query and the current key block.
2. Keep **three running quantities**:
   - the **running maximum**: the largest score seen so far. It keeps one value. Take the first score as the maximum, take the next and replace the old one if it is bigger, and so on;
   - the **running normalisation sum**: all the $e^{\text{score}}$ contributions added up, kept in a register;
   - the **running weighted value sum**: the contributions multiplied by the $V$ vectors.
3. Process the next key and value block. Compute its scores and update the three quantities.
4. If a **larger maximum** appears, adjust the earlier contributions accordingly.
5. Repeat across all key and value blocks.
6. The final output is the normalised weighted sum: the same exact value as with naive softmax.

<Infographic
  src="/img/bits-llm-ram-s7/s7-flash-running.png"
  alt="A compute-unit panel with Q, K, V and O tiles and a table of running values: current max score, running sum of e to the score, and output so far."
  caption="Where to look: the three rows of the table at the right. Those three numbers are all that survive between blocks."
/>

### Worked example by hand

Scores $2, 1, 3$ with values $[2,0]$, $[1,1]$, $[3,1]$.

1. **Standard.** Weights $0.2447$, $0.0900$, $0.6652$. Output $0.2447\times[2,0] + 0.0900\times[1,1] + 0.6652\times[3,1] = [2.5752, 0.7553]$.
2. **After key 1.** $m = 2$, $l = e^{0} = 1$, $o = 1\times[2,0] = [2, 0]$.
3. **After key 2.** Score 1 is below $m$. $p = e^{1-2} = 0.3679$. So $l = 1.3679$ and $o = [2,0] + 0.3679\times[1,1] = [2.3679, 0.3679]$.
4. **After key 3.** Score 3 is a **new maximum**. The old parts shrink by $e^{2-3} = 0.3679$.
   - $l = 1.3679\times 0.3679 + 1 = 1.5032$.
   - $o = [2.3679, 0.3679]\times 0.3679 + [3,1] = [3.8711, 1.1353]$.
5. **Divide.** $o / l = [3.8711, 1.1353] / 1.5032 = [2.5752, 0.7553]$.

- In words: whenever the maximum grows, multiply everything accumulated so far by $e^{\text{old max} - \text{new max}}$. Then the earlier work stays correct.
- The online result equals the standard result. The two softmaxes are **mathematical replicas** of each other: the online form is only cheaper in memory trips.
- No real model uses the naive method of loading the full matrices. The online form is always used.

<Infographic
  src="/img/bits-llm-ram-s7/online-steps.svg"
  alt="A table with three rows for keys 1, 2 and 3 showing the running maximum, running sum and running weighted sum, and the final division giving 2.5752 and 0.7553."
  caption="Where to look: 1. the m column rises only at key 3. 2. the o column at key 3 is the old o times 0.3679 plus the new term. 3. the green line is the final answer."
/>

## What FlashAttention gives, and what it does not

- The KV cache removed redundant computation. Even for a single token's attention there is still a lot of data moving back and forth inside the GPU because of the $S$ and $A$ matrices. That is what is eliminated.
- Q, K and V are split into blocks sized to fit the small fast SRAM. The online softmax is computed. The full $N \times N$ $S$ and $A$ matrices are **never written back** to VRAM through the HBM.
- It has the **same floating-point operations**, **far less HBM traffic**, and is therefore much faster.
- It is **exact**: mathematically identical to standard attention, with no approximation.
- Because memory traffic drops, throughput rises. A **larger context fits** than standard attention could hold. Standard attention might hold only 100 tokens or so in a situation where flash fits far more.
- The biggest practical win: it makes **long context windows (100K tokens and more) feasible at all**. That is a VRAM-capacity limit, not just a speed one.

<Infographic
  src="/img/bits-llm-ram-s7/s7-flash-exact.png"
  alt="Q, K, V and O tiles in VRAM and a GPU panel, with S and A crossed out in red and the text mathematically identical to standard attention."
  caption="Where to look: 1. the red cross over S and A: they are never stored. 2. the headline: the output is identical."
/>

It does **not**:

- remove the quadratic computational complexity;
- shrink the KV-cache growth during autoregressive decoding;
- run without hardware-specific kernels;
- touch any of the model weights.

So FlashAttention is **purely a kernel choice**.

## Using FlashAttention in practice

- When you load a model on the GPU, newer versions support online softmax. FlashAttention is supported only on newer NVIDIA cards: A100 (Ampere), the RTX 4090 series, H100 and B200.
- You do not change the model. You switch on the FlashAttention **GPU kernel**. The only question is whether your framework is using it.
- To check, write a PyTorch or Python command that sets the attention implementation to a label. If it raises an error, it is **not supported**. If it does not, it is supported.
- In practice it happens almost by default on recent GPUs.

<Infographic
  src="/img/bits-llm-ram-s7/s7-flash-practice.png"
  alt="Two panels. Does your GPU support it: A100 Ampere, RTX 40 series and L40 Ada, H100 Hopper FA-3, B200 Blackwell FA-4, older V100 and T4 fall back. Is your framework using it: training, serving and CPU-only advice."
  caption="Where to look: 1. the left panel lists cards by generation. 2. the right panel has three rows: training and fine-tuning, serving, CPU-only."
/>

The two checks in full:

1. **Does your GPU support it?** It needs an NVIDIA **Ampere or newer** card.
   - A100: Ampere. RTX 40-series and L40: Ada. H100: Hopper (FlashAttention-3). B200: Blackwell (FlashAttention-4).
   - **Older cards** such as V100 and T4 have no FlashAttention. The framework **falls back to standard attention**.
2. **Is your framework using it?**
   - **Training and fine-tuning:** PyTorch `scaled_dot_product_attention` selects it automatically, or in Hugging Face set `attn_implementation="flash_attention_2"` (needs fp16 or bf16). Confirm: it **raises an error if unsupported**. A clean load means it is on.
   - **Serving:** vLLM or TensorRT-LLM bundle it, on by default, nothing to build. Confirm: the **startup log names the attention backend** it selected.
   - **CPU only:** no FlashAttention, because it is a CUDA kernel. Instead run llama.cpp or llama-cpp-python with GGUF quantisation for the same memory win.

## How an exam question uses this

### Sample question: accuracy is non-negotiable

- A diagnostic AI for a rare disease reads a **2000-token** patient history. It must capture the exact relationship between **every symptom**, however far apart in the text. Accuracy is the only metric.
- The clues: the window must be as large as possible, and accuracy cannot drop. So **no MQA, GQA** or other approximations.
- Answer: **FlashAttention**. It is exact, it fits a large context, and it gives the same results as standard attention.
- "Efficient" does not mean "approximate". It only tiles the computation into SRAM.
- Avoid approximate variants such as **sparse attention** or **sliding window**: they can miss long-range symptom correlations.
- Linear attention is also out: it never forms the $N \times N$ matrix at all, so it can miss the same long-range links.
- At $N = 2000$ the full matrix is only $2000\times 2000 = 4$ million scores. There is no trade of accuracy for speed worth making.

### Sample question: OOM on a long prompt

- A single A100 runs a **12,000-token** prompt. Standard attention throws an **out-of-memory** error, and **not from the KV cache**. You cannot change the model weights. How do you run the exact model without changing its output?
- Answer: **FlashAttention**. It is the tool of choice because the output cannot change.
- The culprit is the intermediate $N \times N$ score matrix (about $12\text{k} \times 12\text{k}$), which is materialised in HBM and grows quadratically with the sequence length.
- The answer on the slide: FlashAttention gives the same output with attention memory cut from $O(N^{2})$ to $O(N)$.
- FlashAttention is **IO-aware**: it streams $Q$, $K$ and $V$ in blocks through fast SRAM (about 20 MB) with running softmax statistics, so the full matrix is never stored.
- Same floating-point operations, same output. It is a **kernel change, not a model change**.
- If you meet an out-of-memory error from loading everything into VRAM, look at a kernel change, not a model change.
- FlashAttention fixes the **score matrix**. KV-cache growth is a separate problem, solved by GQA, MQA, MLA and PagedAttention.

:::note Added for this site

- For $N = 12{,}000$ one $S$ matrix has $144{,}000{,}000$ entries. At 2 bytes each that is $288{,}000{,}000$ bytes, about $275$ MiB, for **one head in one layer**.

:::

### PagedAttention against FlashAttention

- PagedAttention, from Session 6, divides the memory block into small chunks and keeps an **index** of which logical entries sit in which physical memory. It looks like paged memory in operating systems.
- FlashAttention relies on **online softmax**, not the standard softmax, to avoid using $S$ and $A$ across the HBM bottleneck.
- They are **two distinct things**: one manages where the cache lives, the other changes how attention is computed.

## Code you can run

First do the standard softmax on the three scores, so you have the numbers to match.

```python
import numpy as np

scores = np.array([2.0, 1.0, 3.0])
values = np.array([[2.0, 0.0], [1.0, 1.0], [3.0, 1.0]])

weights = np.exp(scores - scores.max())
weights = weights / weights.sum()
print("weights", weights.round(4))
print("output", (weights @ values).round(4))
```

**Reading the output.**

- `weights [0.2447 0.09 0.6652]` are the three shares. They add to 1.
- `output [2.5752 0.7553]` is the target. Any correct online version must print the same pair.

**Line by line.**

- `scores - scores.max()` is the maximum trick from the prep page. It does not change the weights.

Now the online version, one key at a time, keeping $m$, $l$ and $o$.

```python
import math
import numpy as np

scores = np.array([2.0, 1.0, 3.0])
values = np.array([[2.0, 0.0], [1.0, 1.0], [3.0, 1.0]])

m = -math.inf
l = 0.0
o = np.zeros(2)
for i in range(len(scores)):
    new_m = max(m, scores[i])
    scale = 0.0 if m == -math.inf else math.exp(m - new_m)
    p = math.exp(scores[i] - new_m)
    l = l * scale + p
    o = o * scale + p * values[i]
    m = new_m
    print("after key", i + 1, "m", m, "l", round(l, 4), "o", o.round(4))

print("output", (o / l).round(4))
```

**Reading the output.**

- After key 1: `m 2.0 l 1.0 o [2. 0.]`. The first key sets the maximum.
- After key 2: `l 1.3679 o [2.3679 0.3679]`. The score 1 is not a new maximum, so nothing is rescaled.
- After key 3: `m 3.0 l 1.5032 o [3.8711 1.1353]`. A new maximum arrived, so the older parts were multiplied by `scale`, which is 0.3679.
- `output [2.5752 0.7553]` equals the standard output. If it did not, the `scale` line would be wrong.

**Line by line.**

- `scale` is $e^{\text{old max} - \text{new max}}$. It is 0 at the start because there is nothing to rescale.
- `l * scale + p` and `o * scale + p * values[i]` rescale the old sums, then add the new key.

Now check that block size does not matter, using random data and the full online loop over blocks.

```python
import numpy as np

rng = np.random.default_rng(0)
n, dk = 12, 4
Q = rng.normal(size=(n, dk))
K = rng.normal(size=(n, dk))
V = rng.normal(size=(n, dk))

S = Q @ K.T / np.sqrt(dk)
A = np.exp(S - S.max(axis=1, keepdims=True))
A = A / A.sum(axis=1, keepdims=True)
standard = A @ V

def flash(Q, K, V, block):
    out = np.zeros_like(Q)
    for r in range(len(Q)):
        m, l, o = -np.inf, 0.0, np.zeros(Q.shape[1])
        for start in range(0, len(K), block):
            s = Q[r] @ K[start:start + block].T / np.sqrt(Q.shape[1])
            new_m = max(m, s.max())
            scale = 0.0 if m == -np.inf else np.exp(m - new_m)
            p = np.exp(s - new_m)
            l = l * scale + p.sum()
            o = o * scale + p @ V[start:start + block]
            m = new_m
        out[r] = o / l
    return out

for block in (1, 3, 5, 12):
    print("block", block, "max difference", float(np.abs(flash(Q, K, V, block) - standard).max()))
```

**Reading the output.**

- Every block size prints a maximum difference of about `2.2e-16`. That is floating-point rounding, not a real difference.
- Block 12 is one block, which is ordinary softmax. Block 1 processes one key at a time. They agree.
- A real difference such as `0.01` would mean a bug in the rescaling.

**Line by line.**

- `S` and `A` are built in full only for the reference. The `flash` function never builds them.
- `start:start + block` cuts one tile of keys and values.

Next, the check from the practical section. PyTorch's fused attention call must match the plain formula. On a machine without a GPU it uses a portable kernel, but the maths is the same.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
q = torch.randn(1, 2, 8, 4)
k = torch.randn(1, 2, 8, 4)
v = torch.randn(1, 2, 8, 4)

fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)

scores = q @ k.transpose(-1, -2) / 4 ** 0.5
mask = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(mask, float("-inf"))
manual = torch.softmax(scores, dim=-1) @ v

print("torch", torch.__version__)
print("fused and manual agree:", bool(torch.allclose(fused, manual, atol=1e-6)))
print("largest difference", float((fused - manual).abs().max()))
print("cuda available:", torch.cuda.is_available())
```

**Reading the output.**

- `fused and manual agree: True` with a difference near `1e-7`: the fused call is the same attention, not an approximation.
- `cuda available: False`: this run used the CPU, so it did **not** test FlashAttention itself. On a supported GPU the same call can pick the FlashAttention kernel without any change to your code.

**Line by line.**

- `is_causal=True` applies the causal mask. The manual path builds it with `triu` and sets masked scores to minus infinity.
- The Hugging Face setting `attn_implementation="flash_attention_2"` was not run here, since it needs a GPU and the `flash-attn` package.

Finally, count the numbers that cross the memory link in the two flows.

```python
def moved(n, dk):
    base = 4 * n * dk
    naive = 4 * n * n + base
    return naive, base

for n in (2000, 12000):
    naive, tiled = moved(n, 64)
    print(n, "N squared", n * n, "naive", naive, "tiled", tiled, "ratio", round(naive / tiled, 2))
```

**Reading the output.**

- At $N = 2000$ the naive flow moves $16{,}512{,}000$ numbers and the tiled flow $512{,}000$: a ratio of $32.25$.
- At $N = 12000$ the ratio is $188.5$. The longer the prompt, the bigger the gap.
- The ratio is $1 + N / d_k$. The count includes only the write and read of $S$ and $A$.

:::warning Not verified

- Real FlashAttention kernels read the $K$ and $V$ tiles several times, once per block of queries. This count leaves that out, so it overstates the gain.
- No GPU timing was run. The numbers show the trend described above, not a speed-up for a particular card.

:::

## Lab: step through the online softmax

<BitsOnlineSoftmaxLab />

**What each control does.**

- **Play, Step, Reset**: run the blocks one by one, advance one block, or go back to the start.
- **scores**: choose the score row. The hand example is six scores.
- **block size**: keys per block (1, 2, 3 or 6). Six is one block, which is ordinary softmax.
- **show data**: a table with block maximum, running maximum, correction, $l$ and $o$.

**Try it yourself.**

1. Keep the hand example and block size 2. Press Step three times. The running maximum goes 2, 4, 4. The sum $l$ goes 1.3679, 1.2034, 1.6211. The result is 34.1239, equal to the standard value. In block 2 the correction is 0.1353, because the maximum rose from 2 to 4.
2. Choose "maximum arrives last". Every block raises the maximum, so the correction is 0.1353 twice, and the result is 54.3293. Choose "maximum arrives first": later corrections are 1.0 and the result is 15.6707. The answer depends on the scores, never on block order or size.
3. Choose "huge scores" with block size 2. A plain $e^{1000}$ would overflow, yet the online result is 15.6707 and matches. This is the maximum trick at work.

## Lab: count the trips across the memory link

<BitsFlashTrafficLab />

**What each control does.**

- **tokens N**: the sequence length, from 256 to 16384.
- **head width $d_k$**: 64 or 128.
- **show data**: the counts, the ratio and the size of one $S$ matrix.

**Try it yourself.**

1. Keep the defaults ($N = 2000$, $d_k = 64$). Naive moves 16.51 million numbers, tiled 0.51 million. The ratio is 32.25.
2. Set $N = 12000$. The ratio is 188.5 and one $S$ matrix is 274.7 MiB. Longer prompts gain more.
3. Keep $N = 2000$ and change $d_k$ to 128. The ratio falls to $1 + 2000/128 = 16.63$. A wider head means more of the traffic is the useful $Q$, $K$, $V$, $O$.

## Common mistakes

1. **Believing FlashAttention approximates attention.**
   - It feels right because it sounds like a shortcut.
   - Instead: it is exact. The same operations in a different order, with a running rescale.
2. **Expecting it to shrink the KV cache.**
   - It feels right because both save memory.
   - Instead: it saves memory traffic on $S$ and $A$. The cache is untouched. GQA, MQA and MLA shrink the cache.
3. **Trying to "install" it in the model.**
   - It feels right because other methods change the model.
   - Instead: it is a GPU kernel. Check that your card and framework use it.
4. **Using sparse attention when accuracy is the only metric.**
   - It feels right because it is fast.
   - Instead: choose the exact method.

## Practice questions

:::note Added for this site

- The two sample questions are written up above. These are extra questions written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> Why does naive attention write the score matrix back to VRAM?</summary>

- The softmax denominator needs the sum over the whole row of scores.
- Storing all scores in a temporary matrix is how the naive flow gets that sum.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the three running quantities in online softmax.</summary>

- The running maximum score.
- The running normalisation sum of $e^{\text{score}}$.
- The running weighted sum of the value vectors.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Scores $0, 2$ with values $[1,0]$ and $[0,1]$. Do the online softmax and give the output.</summary>

- After key 1: $m = 0$, $l = 1$, $o = [1, 0]$.
- Key 2 is a new maximum $2$. Scale $= e^{0-2} = 0.1353$. $l = 1\times 0.1353 + 1 = 1.1353$. $o = [1,0]\times 0.1353 + [0,1] = [0.1353, 1]$.
- Output $= o / l = [0.1192, 0.8808]$. These equal the softmax weights $0.1192$ and $0.8808$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A hospital model must keep accuracy exactly and has a 2,000-token history. Which of FlashAttention, GQA and sparse attention do you choose, and why?</summary>

- FlashAttention. It is exact.
- GQA changes the model. Sparse attention can miss long-range links.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> FlashAttention does the same number of operations as standard attention. Why is it faster?</summary>

- On a GPU the limit is often moving numbers across the HBM link, not arithmetic.
- It removes the write and read of the two $N \times N$ matrices, so it spends less time waiting on memory.

</details>

## Go deeper

- The course slides credit *Transformers in Practice* (Zhou, 2026) and cite the FlashAttention paper by Dao and others. These were not re-opened for this page.

## Check yourself

- I can trace the naive flow and name the two trips that FlashAttention removes.
- I can run online softmax by hand and get the standard answer.
- I can list what FlashAttention is not.
- I can pick FlashAttention for an accuracy-critical long-context question.

## Where to go next

- Next: [MQA, GQA and MLA](/docs/bits/llm-for-gen-ai/session-7-by-ram/mqa-gqa-mla).
- Related: [PagedAttention](/docs/bits/llm-for-gen-ai/session-6-by-ram/paged-attention).
