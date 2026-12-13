---
id: bits-llm-ram-s7-kvheads
title: "MQA, GQA and MLA: sharing or compressing keys and values to shrink the KV cache"
sidebar_label: "3 · MQA, GQA, MLA"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/session-7-by-ram/mqa-gqa-mla
description: "How multi-query, grouped-query and multi-head latent attention shrink the KV cache, why each is exact inside its own model but a different model from multi-head attention, and how to choose between them."
tags: [bits, llm-inference, kv-cache]
---

import Infographic from '@site/src/components/Infographic';
import BitsKvHeadsLab from '@site/src/components/viz/BitsKvHeadsLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 7 · Prof. Prasad P. Ramanathan · 6 December 2026.

**In one line.** Multi-query and grouped-query attention let several query heads share one set of keys and values, and multi-head latent attention stores one small compressed vector instead, so the KV cache shrinks; the attention inside each model is still exact, but the model is different from a multi-head one.

:::tip Before you start

- [FlashAttention](/docs/bits/llm-for-gen-ai/session-7-by-ram/flash-attention) for the exact-against-different distinction.
- [The KV cache by hand](/docs/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache) for what is stored per token.
- Low-rank factors from the [prep page](/docs/bits/llm-for-gen-ai/session-7-by-ram/before-you-start) and [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora).
- Reading time: about 40 minutes. After this chapter you can:
  - draw multi-head, multi-query and grouped-query attention and count the K and V sets in each;
  - say why a GQA model and an MHA model give slightly different attention values;
  - explain how MLA compresses the cache and what it costs.

:::

:::note Source and status

- Follows the class of 6 December 2026 from the end of the FlashAttention discussion up to the break, with slides 30 to 35.
- The extra slides on MLA mathematics, marked "not for exam" on the deck, were not taught and are left out.
- Code ran with Python 3.12 and NumPy. The lab was type-checked and its maths cross-checked against the Python numbers. It was not opened in a browser.

:::

## In 30 seconds

- A big office has eight workers, and each keeps their own filing cabinet for the same project. Sharing cabinets between pairs saves a lot of space.
- Sharing keys and values between query heads does that for the KV cache.
- Compressing the cabinet into a small summary and expanding it when needed saves even more.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| MHA | Multi-head attention: every head has its own K and V | 8 heads, 8 K and 8 V |
| MQA | Multi-query attention: all heads share one K and one V | 8 heads, 1 K and 1 V |
| GQA | Grouped-query attention: heads in a group share K and V | 8 heads, 2 groups |
| MLA | Multi-head latent attention: cache a small compressed vector | $c_{KV}$ |
| Latent | A compressed hidden representation | A short vector of $r$ numbers |
| Down and up projection | Matrices that shrink and then re-expand a vector | $h \to c_{KV} \to K, V$ |

## The standard picture

- In standard attention there are as many **heads** as the model has. For each head a separate **Q, K and V** is learned.
- Head 1 has its own Q, K, V. So do head 2, head 3 and so on.
- Whenever a new embedding enters the Transformer block, it is split into these heads.
- Each head generates an attention matrix. These are combined to give the context: which token has an impact on which other token.

## Multi-query attention (MQA)

- MQA simplifies the work in each head. The idea is simple: instead of independent K and V matrices for each head, **share one K and one V across all heads**.
- Instead of storing as many K and V matrices as there are heads, combine them into **one shared set** used by every attention head. That is far more efficient.
- Independent K and V per head give accuracy that a common K and V may not match. So this is a kind of approximation.
- In MQA every query is multiplied by the **same K and V**. Each head keeps its own queries.

<Infographic
  src="/img/bits-llm-ram-s7/s7-mqa-standard.png"
  alt="Two diagrams side by side. Standard attention: three attention heads each with queries, keys and values. Multi-query attention: three heads with their own queries and one shared keys and values block."
  caption="Where to look: 1. on the left every head has its own queries, keys and values. 2. on the right the keys and values sit in one shared box above the heads."
/>

## Grouped-query attention (GQA)

- Think of a **spectrum**. At one end each head has its own K and V. At the other end all heads share one.
- Somewhere in between, heads 1 and 2 share one K and V, heads 3 and 4 share another, and so on.
- **Group query attention is the trade-off between multi-head and multi-query attention.** It sits between the two extremes.
- For a few attention heads there is a single K and a single V. Then a separate K and V is used for the next group.
- After this choice is made, the attention computation itself is **exact**. The number of K and V projections is simply **reduced**.
- Each query head still computes a **full softmax over the entire sequence**.

<Infographic
  src="/img/bits-llm-ram-s7/s7-gqa.png"
  alt="Grouped-query attention: four attention heads in two groups, each group with its own shared keys and values, and every head with its own queries."
  caption="Where to look: 1. Group 1 and Group 2 boxes each hold one shared K and V. 2. heads 1 and 2 sit under Group 1 and heads 3 and 4 under Group 2. 3. the queries stay separate."
/>

- The loss, compared with multi-head attention, is **representational capacity** that is baked in at **training time**. The model has decided to have only so many K and V matrices.
- It is **not** an inference-time approximation.
- A GQA model and an MHA model are **different models**. For a given GQA model, the attention is exact: nothing is truncated or quantised inside the computation.
- GQA keeps multiple query heads but reduces the number of distinct key and value heads by grouping them. It reduces **KV-cache memory** and lowers **memory-bandwidth pressure** during inference.

## A question that clears up exact and different

### Are FlashAttention and GQA or MQA both "exact"?

- Is it right that both give the exact attention computation?
- There is a subtle difference.
  - FlashAttention and standard attention give the **exact same values**. There is no difference at all.
  - MQA and GQA against standard attention: the two **models** are different.
- The attention computation is not approximated. But the value of the attention you get with MQA or GQA is slightly different, because the K and V values are shared and not unique to each head.
- Illustration: standard attention might give weights 0.11, 0.12, 0.13, and an MQA or GQA model might give 0.111, 0.113 and so on.
- Each one is exact in its own nature. Nothing is truncated or quantised in the computation. Because the K and V values differ, the attention matrices differ slightly.
- **What is the advantage?** The KV cache improves, so larger models can fit. That is right.

### How is quantisation different?

- Quantisation is a method of **model compression**, and it **does** approximate. About three lectures back, quantisation approximated FP32 weights as FP16, BF16 and so on.
- There the values are only an approximation of the original values. That is the distinction. For MQA and GQA the values are computed exactly, but they differ from the standard ones because the model is different.

## Multi-head latent attention (MLA)

- MLA has the **same goal as GQA**: shrink the KV cache. It takes a completely different route.
- The problem: with multi-head attention, **number of heads times the dimension of the head, per token per layer**, gets large at long context. It dominates VRAM.
- GQA shares. **MLA compresses** the representation of K and V into a smaller dimension.
- Recall a method for reducing the dimensions of a matrix, from three or four lectures back: the answer is **LoRA**, low-rank adaptation. LoRA keeps the principal components and reduces the dimensionality.
- MLA is based on that idea: project the matrix into a smaller set of dimensions and still get reasonable accuracy.
- Project into a **compressed KV**, written $c_{KV}$. Whenever you need to compute, use the low-rank matrices. When you need the answer back, **project back up** to the larger dimensions.

<Infographic
  src="/img/bits-llm-ram-s7/s7-mla-trick.png"
  alt="A slide explaining that a big matrix M equals U times V with U thin and V thin, how MLA plugs the down projection and up projection into each slot, and the trade-offs against GQA."
  caption="Where to look: 1. top left: M equals U times V, both thin. 2. bottom left: V is the down-projection, U is the up-projection. 3. right: the trade-offs list."
/>

- **Multi-head attention** stores a full K and a full V per token per layer.
- **Group query attention** has fewer K and V per head. With 2 KV groups on 8 heads, you keep one quarter: it is 4 times smaller.
- **MLA** compresses the original into a smaller matrix. It can be around **10 times smaller** than MHA.
- How it works is the same trick as LoRA: the original matrix $N \times M$ becomes a thinner one. $V$ is the **down-projection** matrix, and $U$ is the **up-projection** matrix. Only the small compressed value is stored.

<Infographic
  src="/img/bits-llm-ram-s7/s7-mla-strategies.png"
  alt="Three strategy boxes. MHA caches full K plus full V and is large. GQA caches fewer K and V heads and is smaller. MLA caches only the compressed latent and is much smaller, about ten times against MHA."
  caption="Where to look: 1. the three boxes left to right: large, smaller, much smaller. 2. the last line of each box names what is cached."
/>

### MLA against GQA

- **Greater compression**: a bigger saving than GQA.
- **Each head keeps its own K and V**: there is no sharing, so representational diversity is preserved. The slide words this as "every head keeps its own" projections, with nothing shared between heads, unlike MQA and GQA.
- **An extra compute step per decode step**: K and V are rebuilt from $c_{KV}$ with a small matrix multiplication. It is small but not free.
- **More complicated to implement**: it is an architecture-level change, not a configuration flag.
- Like GQA, the capacity trade-off is baked in at training time. It is not an inference-time approximation.

:::note Added for this site

- The slides state a saving of about 10 times against MHA. The real figure depends on the latent width $r$. The lab and the code below let you set $r$ and read off the saving.

:::

- The aim of showing all this is **not** to understand all the maths. It is to make the right **choice of model** when faced with alternatives.

### Who uses what

- **DeepSeek**: when it arrived, it made a big claim of doing what ChatGPT does with fewer parameters and faster. One of its key ideas was a **compressed key and value**. MLA was introduced by DeepSeek: instead of many separate K and V values across heads, one compressed key and value is shared across heads.
- Later reports said DeepSeek also used **model distillation** and MLA to reduce compute.
- **Llama 3** uses GQA. **Sarvam**, the Indian sovereign model, sticks with **GQA** at the 30B size. At smaller scale the extra complexity of MLA is not worth it. The larger Sarvam model on the slides appears among the MLA models.

<Infographic
  src="/img/bits-llm-ram-s7/s7-mla-deepseek.png"
  alt="The DeepSeek V3 and R1 architecture on the left with the multi-head latent attention block highlighted, and on the right the inference step of MLA with a compressed key and value next to regular multi-head attention."
  caption="Where to look: 1. the highlighted block on the left is MLA inside the layer. 2. on the right, MLA has one compressed Key and Value box feeding the Key and Value. MHA keeps Query, Key, Value separate."
/>

:::note Correction

- The recording renders the Indian model's name as "SELVAM". The slides name it **Sarvam**.
- The recording says "compressed GQA" and then corrects it to plain GQA. Sarvam 30B uses **GQA**.

:::

## Extra: the MLA arithmetic

:::note Added for this site

- The slides mark this part as **extra, not for the examination**. It is here because it shows the real numbers behind "about 10 times smaller" for DeepSeek's design. Read it for understanding, not for the paper.

:::

### One number MLA shrinks

- The number that matters is the **KV-cache size per token per layer**, the decode bottleneck.
- **MHA** stores K and V for every head, every token, every layer:

$$
\text{cache} = 2\, n_h\, d_h = 2 \times 128 \times 128 = 32{,}768 \text{ numbers per token per layer}
$$

- In words: 128 heads, each with its own K and V of width 128.
- **MLA** caches one small latent vector per token: **576** numbers.
- Ratio: $32768 / 576 = 56.9$. The slide rounds it to "about 55 times smaller", with quality that DeepSeek reports as better, not worse.
- All numbers are the DeepSeek-V2 configuration: 128 heads, each 128 wide.
- Earlier in this chapter the figure was "about 10 times". The two are different statements: about 10 times is the general figure for MLA against MHA, and 56.9 is this particular configuration.

:::note Correction

- The latent in the slide's diagram is **512** wide, and the cache is 576. The extra 64 numbers are not explained on the slide. In the DeepSeek-V2 design they hold a small separate key for position information. Treat 512 as the latent and 576 as what is stored.

:::

### The definition, compress then reconstruct

- The hidden state $h_t$ has width **5,120**. The latent $c_t$ has width **512**.
- **Compress:** $c_t = W^{DKV}\, h_t$, with $W^{DKV}$ of shape $[512 \times 5120]$. Only $c_t$ is cached: one small vector per token.
- **Reconstruct:** $k_t = W^{UK} c_t$ and $v_t = W^{UV} c_t$, with $W^{UK}$ and $W^{UV}$ of shape $[16384 \times 512]$.
- $16384 = 128$ heads $\times$ 128. So $k_t$ and $v_t$ are the full per-head keys and values.
- Each head gets **its own** K and V. Nothing is shared between heads.
- The two up-projection matrices are real learned weights. This is how the model computes K and V **during training**.

### The trick: the up-projection vanishes at inference

- At inference you **never rebuild K**. The score you want is $q^{T} k$. Substitute $k = W^{UK} c$:

$$
\text{score} = q^{T} \left( W^{UK} c \right) = \left( {W^{UK}}^{T} q \right)^{T} c
$$

- In words: move the up-projection to the left, so it multiplies the query instead of the key.
- The product ${W^{UK}}^{T} q$ does **not depend on which past token** $j$ you score against. Compute it **once per query**, then attend that modified query directly against the cached latents $c$. **K is never rebuilt.**

### The same trick for V

1. The output is a weighted blend of values: $o = \sum_j a_j v_j$.
2. Every value is $W^{UV} c_j$, so pull the shared matrix out of the sum: $o = W^{UV} \sum_j a_j c_j$.
3. The output projection $W^{O}$ then glues onto it: $u = \left( W^{O} W^{UV} \right) \sum_j a_j c_j$.

- **Precompute** the product $W^{O} W^{UV}$ once. Attention then computes a weighted sum of the cached latents. **V is never rebuilt either.** Attention runs entirely in the 512-wide latent space.
- This is why the "extra compute per step" of MLA is smaller than it first looks.

### Models that adopted MLA

- DeepSeek V3, R1 and V3.1 and later **normalised the design** after V2 introduced it.
- **Kimi K2** kept the DeepSeek recipe and scaled it up.
- **GLM-5** adopted MLA together with DeepSeek Sparse Attention (from DeepSeek V3.2).
- **Ling 2.5** paired MLA with a linear-attention hybrid.
- **Sarvam** released two models: the 30B stayed with classic GQA, and the 105B switched to MLA.
- Mistral Large 3 also appears among the MLA models on the slides.

## Code you can run

First count how many numbers each scheme stores per token, for the 8-head example.

```python
heads, head_dim, layers, tokens, nbytes = 8, 64, 32, 4096, 2

def numbers_per_token(kind, groups=2, latent=128):
    if kind == "MHA":
        return 2 * heads * head_dim
    if kind == "GQA":
        return 2 * groups * head_dim
    if kind == "MQA":
        return 2 * head_dim
    return latent

base = numbers_per_token("MHA")
for kind in ("MHA", "GQA", "MQA", "MLA"):
    n = numbers_per_token(kind)
    mib = n * layers * tokens * nbytes / 2**20
    print(kind, "numbers per token per layer", n, "smaller by", round(base / n, 2), "cache MiB", mib)
```

**Reading the output.**

- MHA keeps 1024 numbers: $2\times 8\times 64$. That is the baseline, "1.0".
- GQA with 2 groups keeps 256: **4 times** smaller. This is the "8 heads, 2 groups, 4 times smaller" of the slide.
- MQA keeps 128: 8 times smaller.
- MLA with $r = 128$ keeps 128: also 8 times smaller. With $r$ near 102 the saving would be about 10 times.
- The cache sizes (256, 64, 32 and 32 MiB) assume 32 layers, 4096 tokens and 2 bytes per number. They are example settings, not a real model.

**Line by line.**

- The factor `2` counts K and V. MLA stores one latent, with no factor 2.

Now a tiny model of the spectrum: groups equal to heads must reproduce MHA, and fewer groups store fewer numbers.

```python
import numpy as np

rng = np.random.default_rng(1)
heads, dh, tokens = 8, 4, 5
q = rng.normal(size=(heads, dh))

def attend(q, K, V, groups):
    per_group = heads // groups
    out = np.zeros((heads, dh))
    for h in range(heads):
        g = h // per_group
        s = K[:, g, :] @ q[h] / np.sqrt(dh)
        w = np.exp(s - s.max())
        w = w / w.sum()
        out[h] = w @ V[:, g, :]
    return out

K8 = rng.normal(size=(tokens, heads, dh))
V8 = rng.normal(size=(tokens, heads, dh))
mha = attend(q, K8, V8, heads)
gqa = attend(q, K8[:, ::4, :], V8[:, ::4, :], 2)
mqa = attend(q, K8[:, :1, :], V8[:, :1, :], 1)
print("MHA stores", K8.size + V8.size, "numbers")
print("GQA stores", K8[:, ::4, :].size * 2, "numbers")
print("MQA stores", K8[:, :1, :].size * 2, "numbers")
print("MHA and GQA outputs differ by", float(np.abs(mha - gqa).max().round(4)))
print("groups = heads reproduces MHA:", bool(np.allclose(mha, attend(q, K8, V8, 8))))
```

**Reading the output.**

- Stored numbers fall from 320 (MHA) to 80 (GQA, 2 groups) to 40 (MQA): 4 times and 8 times fewer.
- `MHA and GQA outputs differ by 1.9383`. The two are different models here, because they use different K and V. The attention inside each is exact.
- `groups = heads reproduces MHA: True` shows MHA is the end of the spectrum, and MQA is the other end with one group.

**Line by line.**

- `h // per_group` maps a head to its group. With `groups = heads`, each head has its own group.
- `K8[:, ::4, :]` picks heads 0 and 4 as the two shared sets. In a trained GQA model the shared sets are learned, not picked. This only shows the storage and the shapes.

Finally, a toy MLA: cache one small vector and rebuild K and V from it.

```python
import numpy as np

rng = np.random.default_rng(2)
d, r, heads, dh, tokens = 16, 4, 4, 4, 6
X = rng.normal(size=(tokens, d))
W_down = rng.normal(size=(d, r))
W_up_k = rng.normal(size=(r, heads * dh))
W_up_v = rng.normal(size=(r, heads * dh))

cache = X @ W_down
K = cache @ W_up_k
V = cache @ W_up_v

print("cache per token", cache.shape[1], "numbers")
print("full K and V per token", K.shape[1] + V.shape[1], "numbers")
print("saving", (K.shape[1] + V.shape[1]) / cache.shape[1], "times")
print("K rebuilt from the cache has shape", K.shape)
```

**Reading the output.**

- The cache holds 4 numbers per token. Rebuilding gives full K and V of 16 numbers each, so 32 in all: 8 times more.
- The saving here is $32 / 4 = 8$. It depends only on $r$.
- Real models also keep a small extra key for position. This toy leaves it out.

**Line by line.**

- `W_down` is the down-projection. `W_up_k` and `W_up_v` are the up-projections.
- Only `cache` is stored. The two `@` lines are the "extra compute per step" of MLA.

Last, the extra arithmetic: the slide numbers, and a numerical proof of the two tricks on small random matrices.

```python
import numpy as np

n_heads, d_head, latent, hidden = 128, 128, 512, 5120
mha = 2 * n_heads * d_head
print("MHA numbers per token per layer", mha)
print("MLA cached numbers on the slide", 576, "ratio", round(mha / 576, 2))
print("latent only", latent, "ratio", round(mha / latent, 2), "extra beyond the latent", 576 - latent)
print("k and v width", n_heads * d_head)
print("W_DKV shape", (latent, hidden), "weights", latent * hidden)
print("W_UK shape", (n_heads * d_head, latent), "weights", n_heads * d_head * latent)

rng = np.random.default_rng(0)
r, d_k, tokens = 4, 6, 5
W_UK = rng.normal(size=(d_k, r))
W_UV = rng.normal(size=(d_k, r))
W_O = rng.normal(size=(3, d_k))
c = rng.normal(size=(tokens, r))
q = rng.normal(size=d_k)

direct = np.array([q @ (W_UK @ c[j]) for j in range(tokens)])
absorbed = np.array([(W_UK.T @ q) @ c[j] for j in range(tokens)])
print("scores agree:", bool(np.allclose(direct, absorbed)))

a = np.exp(direct - direct.max())
a = a / a.sum()
rebuilt = W_O @ sum(a[j] * (W_UV @ c[j]) for j in range(tokens))
folded = (W_O @ W_UV) @ sum(a[j] * c[j] for j in range(tokens))
print("outputs agree:", bool(np.allclose(rebuilt, folded)))
print("folded matrix shape", (W_O @ W_UV).shape)
```

**Reading the output.**

- `MHA ... 32768` and `ratio 56.89` for 576 cached numbers: the slide's "about 55 times".
- With the 512-wide latent alone the ratio would be exactly `64.0`. The other 64 numbers are the extra position key.
- `W_UK shape (16384, 512)`: 8,388,608 weights. They are fixed after training and cost no cache.
- `scores agree: True`: scoring the modified query against the cached latent gives the same scores as rebuilding K.
- `outputs agree: True`: folding $W^{UV}$ into the output matrix gives the same output as rebuilding V. The folded matrix has the shape of $W^{O}$ by $r$, so it is precomputed once.

**Line by line.**

- `direct` rebuilds each key with `W_UK @ c[j]`. `absorbed` uses `W_UK.T @ q` and never builds a key.
- `rebuilt` rebuilds each value. `folded` sums the latents first and multiplies once.

## Lab: size the cache for each scheme

<BitsKvHeadsLab />

**What each control does.**

- **query heads** and **head width**: the shape of one layer.
- **GQA groups**: how many K and V sets GQA keeps. Only divisors of the head count are allowed.
- **MLA latent width r**: the size of the compressed vector.
- **layers** and **tokens kept**: how far the cache is multiplied.
- **show data**: numbers per token, cache size in MiB and shrink factor.

**Try it yourself.**

1. Keep the defaults. MHA is 256 MiB, GQA with 2 groups is 64 MiB (4 times), MQA is 32 MiB (8 times) and MLA at $r = 128$ is 32 MiB.
2. Raise **tokens kept** from 4096 to 32768. Every bar grows 8 times: MHA reaches 2048 MiB, GQA 512 MiB. The long-context wall is a cache problem.
3. Set **query heads** to 32 and groups to 4. GQA is now 8 times smaller than MHA. Move the **MLA latent width** to 64: MLA is $2\times 32\times 64 / 64 = 64$ times smaller than MHA, but at 64 numbers per token it can hold very little information.

## Common mistakes

1. **Calling GQA an inference-time approximation.**
   - It feels right because K and V are "shared".
   - Instead: the sharing is built in at training. For a given GQA model attention is exact.
2. **Assuming a GQA model and an MHA model give the same attention values.**
   - It feels right because both call attention.
   - Instead: they are different models, so the values differ slightly.
3. **Thinking MLA is free.**
   - It feels right because it is only smaller.
   - Instead: it adds a re-expansion step every decode step and is harder to implement.
4. **Treating MQA, GQA and MLA as speed-ups for prefill.**
   - It feels right because they save time.
   - Instead: they target the KV cache, which hurts decode most.

## Practice questions

:::note Added for this site

- The class had no quiz on this part. These questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> A model has 8 query heads. How many K sets are stored under MHA, GQA with 2 groups and MQA?</summary>

- MHA: 8. GQA: 2. MQA: 1.
- The cache shrinks by 4 times for GQA and 8 times for MQA.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which of MQA, GQA and MLA keeps a separate K and V for every head?</summary>

- MLA keeps separate K and V per head in effect, because each head's K and V are rebuilt from the latent. What is shared is the compressed cache.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why does a GQA model give slightly different attention weights from an MHA model?</summary>

- They are different models. In GQA several heads use the same K and V, which was decided in training.
- The computation inside is exact. The difference comes from the different K and V.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A 32-head model with head width 128 uses GQA with 4 groups. By what factor is the KV cache smaller than MHA?</summary>

- MHA keeps $2\times 32\times 128 = 8192$ numbers per token per layer.
- GQA keeps $2\times 4\times 128 = 1024$.
- The cache is $8192 / 1024 = 8$ times smaller.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> When would you choose GQA over MLA?</summary>

- At smaller scale, when the extra complexity and per-step compute of MLA is not worth the saving.
- This is the choice the 30B model on the slides made.

</details>

## Go deeper

- The course slides cite Sebastian Raschka's article on visual attention variants and the DeepSeek-V2 paper. They were not re-opened for this page.

## Check yourself

- I can draw MHA, MQA and GQA and count K and V sets.
- I can say why GQA is exact in its own model but a different model from MHA.
- I can describe MLA as down-projection, cache the latent, up-projection.
- I can name the cost of MLA against GQA.

## Where to go next

- Next: [Quantisation](/docs/bits/llm-for-gen-ai/session-7-by-ram/quantisation).
- Related: [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora), which MLA borrows from.
