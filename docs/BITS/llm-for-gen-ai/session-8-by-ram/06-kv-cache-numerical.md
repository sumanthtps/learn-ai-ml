---
id: bits-llm-ram-s8-kvnum
title: "The KV cache, numerically: The cat sat, with and without the cache"
sidebar_label: "6 · KV cache numerical"
sidebar_position: 6
slug: /bits/llm-for-gen-ai/session-8-by-ram/kv-cache-numerical
description: "The four-slide KV-cache numerical example worked in full: why keys and values never change, the prefill and one decode step on the prompt The cat, the scores and weights, and the table comparing compute, memory and bottleneck with and without the cache."
tags: [bits, llm, revision, kv-cache]
---

import Infographic from '@site/src/components/Infographic';
import BitsKvCacheStepLab from '@site/src/components/viz/BitsKvCacheStepLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026. Worked example from the course slides "KV Cache: Numerical Example".

**In one line.** Keys and values of old tokens never change, so you store them once, and each new token only needs its own query, key and value: compute per token becomes constant, and the cost moves into memory.

:::tip Before you start

- [The KV cache by hand](/docs/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache) from Session 6, which works the same example with a longer discussion.
- [Multi-head shapes](/docs/bits/llm-for-gen-ai/session-8-by-ram/multi-head-shapes) for the shape habit.
- Reading time: about 25 minutes. After this chapter you can:
  - explain why only the newest token needs a query;
  - redo the example by hand and get the scores 2, 1, 3 and the output $[2.58, 0.76]$;
  - fill the table of compute, memory and bottleneck with and without the cache.

:::

:::note Source and status

- The revision class points back to the numerical examples of the KV cache for revision. This chapter works the supplied four-slide example. It was not discussed in detail in the revision class itself.
- Code ran with Python 3.12 and NumPy. The lab is an existing lab from Session 6; its numbers were re-computed for this page.

:::

## In 30 seconds

- A note-taker who keeps each page of notes does not rewrite old pages when the meeting continues. They write one new page.
- Old tokens' keys and values are those pages.
- The price is the cabinet that holds them, which grows with every new page.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Query $q$ | What this token is looking for | $q_3 = [1,1]$ |
| Key $k$ | What this token contains, used for matching queries | $k_1 = [1,1]$ |
| Value $v$ | The information the token passes forward if matched | $v_1 = [2,0]$ |
| Causal masking | A token attends only to itself and earlier tokens | Never to future ones |
| KV cache | The stored keys and values of all earlier tokens | Two rows, then three |
| Prefill | Processing the prompt and filling the cache | The cat |

## Why the redundant work happens

- The KV cache is a memory optimisation used during inference. It avoids recomputing tokens that were already processed when generating text one token at a time.
- LLMs are autoregressive: one new token per forward pass. Without a cache the model would recalculate the attention representations of the **entire conversation from scratch** at every step.
- In a self-attention layer each input vector $x_i$ is multiplied by three weight matrices $(W_Q, W_K, W_V)$ to give:
  - **Query** $q_i$: what this token is looking for.
  - **Key** $k_i$: what this token contains, used for matching against queries.
  - **Value** $v_i$: the actual information this token passes forward if matched.
- Because of **causal masking**, the key $k_1$ and value $v_1$ of token 1 **never change** when token 2, token 3 or token 100 is added later.
- Only the newest token needs a query to look back at all earlier keys and values.

## The numerical example

- A tiny single-head model with hidden dimension $d = 2$. The prompt is **"The cat"** (two tokens). The model must generate the next words **"sat"** and **"on"**.
- The pre-trained projection matrices:

$$
W_Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad W_K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \quad W_V = \begin{bmatrix} 2 & 0 \\ 1 & 1 \end{bmatrix}
$$

- The slide **omits the $\sqrt{d_k}$ scaling factor** in the attention score, for simplicity.

<Infographic
  src="/img/bits-llm-ram-s8/s8-kv-numerical-prefill.png"
  alt="A slide with the projection matrices, the prefill of the prompt The cat, the computation of q, k and v for each token, and the stored K cache and V cache."
  caption="Where to look: 1. left column: the matrices and the two embeddings. 2. right column: q, k, v for The and for cat, then the K cache and V cache as matrices."
/>

### Phase 1: prefill, the prompt "The cat"

Embeddings: $x_1 = [1, 0]$ for "The" and $x_2 = [0, 1]$ for "cat".

**Step 1: compute $Q$, $K$, $V$ for both tokens.**

1. For "The":
   - $q_1 = [1,0] \cdot W_Q = [1, 0]$
   - $k_1 = [1,0] \cdot W_K = [1, 1]$
   - $v_1 = [1,0] \cdot W_V = [2, 0]$
2. For "cat":
   - $q_2 = [0,1] \cdot W_Q = [0, 1]$
   - $k_2 = [0,1] \cdot W_K = [0, 1]$
   - $v_2 = [0,1] \cdot W_V = [1, 1]$

**Step 2: store $K$ and $V$ in GPU memory, the KV cache.**

$$
K\text{-cache} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \quad V\text{-cache} = \begin{bmatrix} 2 & 0 \\ 1 & 1 \end{bmatrix}
$$

- Row 1 is "The" and row 2 is "cat" in both.

**Step 3: predict the next token.** Use $q_2$ ("cat") against all cached keys $(k_1, k_2)$. The model computes attention and predicts **"sat"**.

### Phase 2: decoding step 1, generating after "sat"

The sequence is now "The", "cat", "sat". The embedding of "sat" is $x_3 = [1, 1]$.

- **Without the KV cache**, the model feeds all three tokens (a $3 \times 2$ matrix) through $W_Q$, $W_K$, $W_V$, recomputing $k_1$, $v_1$, $k_2$, $v_2$ all over again.
- **With the KV cache**, pass only the **single new token** $x_3$, a $1 \times 2$ vector.

<Infographic
  src="/img/bits-llm-ram-s8/s8-kv-numerical-decode.png"
  alt="A slide showing decoding step 1 for the token sat: computing q3, k3 and v3, appending to the caches, then scores 2, 1, 3, softmax weights 0.24, 0.09, 0.67 and the weighted sum of values 2.58, 0.76."
  caption="Where to look: 1. left: only q3, k3, v3 are computed, then appended. 2. right: scores, softmax weights and the weighted sum."
/>

**Step 1: compute only for "sat".**

- $q_3 = [1,1] \cdot W_Q = [1, 1]$
- $k_3 = [1,1] \cdot W_K = [1, 2]$
- $v_3 = [1,1] \cdot W_V = [3, 1]$

**Step 2: append $k_3$ and $v_3$ to the cache.**

$$
K\text{-cache} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 2 \end{bmatrix}, \quad V\text{-cache} = \begin{bmatrix} 2 & 0 \\ 1 & 1 \\ 3 & 1 \end{bmatrix}
$$

**Step 3: attention using only $q_3$ and the cache.**

1. **Scores** $q_3 \cdot K^{T}$: $[1,1] \cdot \begin{bmatrix} 1 & 0 & 1 \\ 1 & 1 & 2 \end{bmatrix} = [2, 1, 3]$.
2. **Softmax weights:** softmax$([2,1,3]) \approx [0.24, 0.09, 0.67]$.
3. **Weighted sum of values:** $0.24\,[2,0] + 0.09\,[1,1] + 0.67\,[3,1] = [2.58, 0.76]$.

**Step 4: output.** The vector $[2.58, 0.76]$ passes through the feed-forward network and the final linear layer to produce the logits. The model predicts **"on"**.

- At the next step, for "on", the model again processes just **one** $1 \times 2$ vector $x_4$. It appends $k_4$ and $v_4$ as **row 4** of the cache and repeats.
- In words: each step costs one new row of projections and one pass of dot products against the cache.

:::note Correction

- The slide leaves out the division by $\sqrt{d_k}$. With the scale, $d_k = 2$, the scores become $[1.414, 0.707, 2.121]$, the weights $[0.284, 0.140, 0.576]$, and the output $[2.436, 0.716]$.
- Either way the cached and uncached results are identical. The cache changes the cost, not the answer.

:::

## The trade-off: compute against memory

<Infographic
  src="/img/bits-llm-ram-s8/s8-kv-tradeoff.png"
  alt="A table comparing without and with KV cache for compute per generated token, GPU VRAM usage and bottleneck, plus a paragraph on the trade-off."
  caption="Where to look: the three rows of the table: compute, memory, bottleneck. The text below says what techniques shrink the cache."
/>

| Metric | Without the KV cache | With the KV cache |
| --- | --- | --- |
| Compute per generated token | Grows linearly with the sequence length ($N \times d$ projections) | **Constant**: a $1 \times d$ projection plus dot products |
| GPU VRAM use | Minimal: only the activations for the current step | **Grows linearly** with sequence length and batch size |
| Bottleneck | **Compute-bound** (floating-point operations) | **Memory-bandwidth-bound** (reading the cache from VRAM) |

- The KV cache turns a **quadratic compute problem** (order $N^{2}$ operations across the whole generation) into a **linear memory problem**.
- For large models the cache can take **tens of gigabytes** of VRAM. That is why modern architectures use GQA, MLA and PagedAttention: to shrink or manage the cache. See [MQA, GQA and MLA](/docs/bits/llm-for-gen-ai/session-7-by-ram/mqa-gqa-mla) and [PagedAttention](/docs/bits/llm-for-gen-ai/session-6-by-ram/paged-attention).

## Code you can run

Redo the whole example, then count how many rows of projections each approach needs.

```python
import numpy as np

WQ = np.array([[1.0, 0.0], [0.0, 1.0]])
WK = np.array([[1.0, 1.0], [0.0, 1.0]])
WV = np.array([[2.0, 0.0], [1.0, 1.0]])
X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

Q, K, V = X @ WQ, X @ WK, X @ WV
print("Q", Q.tolist())
print("K", K.tolist())
print("V", V.tolist())

k_cache = K[:2]
v_cache = V[:2]
x_new = X[2:3]
q3, k3, v3 = x_new @ WQ, x_new @ WK, x_new @ WV
k_cache = np.vstack([k_cache, k3])
v_cache = np.vstack([v_cache, v3])
scores = (q3 @ k_cache.T).ravel()
w = np.exp(scores - scores.max())
w = w / w.sum()
print("scores", scores.tolist(), "weights", w.round(2).tolist(), "output", (w @ v_cache).round(2).tolist())

scaled = scores / np.sqrt(2)
ws = np.exp(scaled - scaled.max())
ws = ws / ws.sum()
print("with the square-root scale", ws.round(3).tolist(), (ws @ v_cache).round(3).tolist())

full = X @ WK
print("cached rows equal rebuilt rows:", bool(np.allclose(k_cache, full)))

for n in (4, 10, 100):
    print("generate", n, "tokens: projection rows without cache", n * (n + 1) // 2, "with cache", n)
```

**Reading the output.**

- `K [[1,1],[0,1],[1,2]]` and `V [[2,0],[1,1],[3,1]]` are the two caches of the slide. `Q` row 3 is $q_3 = [1, 1]$.
- `scores [2.0, 1.0, 3.0] weights [0.24, 0.09, 0.67] output [2.58, 0.76]` are the slide's numbers exactly.
- With the scale: weights `[0.284, 0.14, 0.576]` and output `[2.436, 0.716]`: the correction above.
- `cached rows equal rebuilt rows: True`: appending one row gives the same cache as rebuilding all three.
- For 4 generated tokens, 10 projection rows without the cache and 4 with it. For 100 tokens, $5050$ against $100$: $n(n+1)/2$ against $n$. This is the quadratic against linear difference.

**Line by line.**

- `x_new = X[2:3]` keeps a $1 \times 2$ shape: only the new token goes through the projections.
- `np.vstack` appends the new key and value as the last row of each cache.
- `scores / np.sqrt(2)` is the scale the slide leaves out.

## Lab: step through the cache

<BitsKvCacheStepLab />

**What each control does.**

- **Prompt tokens** sets the prefill length. **Decode steps** sets the number of later rows.
- **Step, Play and Reset** move through the steps.
- **KV cache on** switches between reusing rows and recomputing them.
- **Model size** sets the bytes per token. **Batch** counts independent sequences.
- **Show data** lists the same counts as the picture.

**Try it yourself.**

1. Keep the defaults (four prompt tokens, three decode steps, the cache on). At prefill four rows occupy **2.00 MiB**. Press Step once: five rows, **2.50 MiB**.
2. Go to the last step. The cache has computed **7** rows of projections in all, and **22** with it off ($4 + 5 + 6 + 7$). That is the $n(n+1)/2$ against $n$ pattern, for a prompt that is already four tokens.
3. Set batch to 4 at that first step. The cache rises to **10.00 MiB**: four sequences need four histories. The weights stay shared.

## Common mistakes

1. **Saying the cache also stores queries.**
   - It feels right because $Q$, $K$ and $V$ come together.
   - Instead: only $K$ and $V$ are stored. Old queries are never needed again.
2. **Saying the cache makes attention cost constant.**
   - It feels right because projection cost per token is constant.
   - Instead: the new query still compares with every cached key, so the dot-product work grows with the cache. Projections are constant, reads are not.
3. **Saying the cache reduces VRAM.**
   - It feels right because it is an "optimisation".
   - Instead: it trades compute for memory. VRAM use grows linearly with length and batch size.
4. **Thinking the cache changes the output.**
   - It feels right because the computation is shorter.
   - Instead: the outputs are identical.

## Practice questions

:::note Added for this site

- The slides give one worked example with no questions. These are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> Which of $q$, $k$, $v$ are stored in the cache?</summary>

- Only $k$ and $v$.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> With the same matrices, the next token "on" has embedding $x_4 = [0, 2]$. Give $q_4$, $k_4$, $v_4$ and the new row of each cache.</summary>

- $q_4 = [0,2] \cdot W_Q = [0, 2]$.
- $k_4 = [0,2] \cdot W_K = [0, 2]$. $v_4 = [0,2] \cdot W_V = [2, 2]$.
- Row 4 of the K-cache is $[0, 2]$ and of the V-cache $[2, 2]$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Using that $q_4$ and the four-row K-cache, what are the four scores?</summary>

- K-cache rows: $[1,1]$, $[0,1]$, $[1,2]$, $[0,2]$.
- Scores $= [0\cdot1 + 2\cdot1,\; 0 + 2,\; 0 + 4,\; 0 + 4] = [2, 2, 4, 4]$.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> Fill in: with the cache, compute per token is ___, VRAM grows ___, and the bottleneck is ___.</summary>

- Constant. Linearly with length and batch size. Memory bandwidth.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why does the cache not make decode free of the cost that grows with length?</summary>

- Each new query must still read every cached key and value. That read grows with the context, which is why decode stays memory-bandwidth-bound.

</details>

## Go deeper

- The slides are the four-slide set "KV Cache: Numerical Example". No other source was opened for this page.

## Check yourself

- I can explain why only the newest token needs a query.
- I can redo the example and get the scores 2, 1, 3.
- I can fill the compute, memory and bottleneck table.

## Where to go next

- Next: [The revision walk through Sessions 1 to 7](/docs/bits/llm-for-gen-ai/session-8-by-ram/revision-walk).
- Related: [The KV cache by hand](/docs/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache).
