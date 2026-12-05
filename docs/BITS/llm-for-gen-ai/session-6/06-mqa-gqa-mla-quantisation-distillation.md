---
id: bits-llm-s6-attention-variants-compression
title: "MQA, GQA, MLA, quantisation and distillation"
sidebar_label: "6 · Smaller cache, smaller model"
sidebar_position: 6
slug: /bits/llm-for-gen-ai/session-6/attention-variants-compression
description: "How MQA, GQA and MLA shrink the KV cache, how symmetric and asymmetric quantisation round weights to integers, and how distillation teaches a small model from a big one, with hand numbers, runnable code and a lab."
tags: [bits, llm]
---

import BitsQuantRoundLab from '@site/src/components/viz/BitsQuantRoundLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter is built from the lecture slides "LLM Optimization II" (slides 30 to 54). The recording of class meeting 6 (5 Dec 2026) did not reach this part.
- The recording only touches quantisation in passing. Those remarks are in [Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks), and the first section here points to them.
- Everything else is from the slides and is marked "from the slides". Slide claims about other models (the list of MLA adopters, the distilled Llama, DeepSeek and Gemma models, "negligible perplexity loss") were not checked against another source.
- One source was opened for this chapter: the DeepSeek-V2 paper (arXiv:2405.04434, version 5, 19 Jun 2024), opened 5 Dec 2026.
- The code, the practice questions and the Correction and Added notes are written for this site. All code ran with numpy 2.5.5.
- The lab `BitsQuantRoundLab` was type-checked but not opened in a browser for this chapter.
:::

**In one line.** Decoding is limited by memory, so there are two ways to help: make the KV cache smaller (MQA, GQA, MLA) or make the model itself smaller (quantisation, distillation).

:::tip Before you start

- What the KV cache stores and why it grows with every token ([Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache)).
- Why decoding waits on memory, not on arithmetic ([Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks)).
- What a query, a key and a value are in one attention head ([Attention numerical examples](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples)).

Reading time: about 50 minutes. After this chapter you can:

- compute the KV cache per token for MHA, GQA, MQA and MLA from the head counts;
- quantise a small vector by hand with the symmetric and the asymmetric formula and read the error;
- say when distillation, quantisation or a smaller cache is the right fix.

:::

## Where these topics first came up

- Quantisation and the acceleration table were first met in [Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks). They are not repeated here.
- The 70B sizing at 32, 16, 8 and 4 bits, and what is left of an 80 GB card for the KV cache, are in that chapter.
- The point that the cache, the temporary activations and the weights share one memory is in that chapter too.
- The remark that a model trained in 32 bits can be loaded in fewer bits, with a small loss at 16 bits, is in that chapter as well.
- The summary table of acceleration methods, with the four families and what each saves, is in that chapter.
- Unique to this chapter: going from 32 bits to 16, 8 or 4 is not done by removing some bits from here and there. Quantisation algorithms do it, and they are the sections below.

## In 30 seconds

- Imagine a library assistant who has to carry a whole shelf of notes to your desk for every sentence you ask.
- The cure is either to carry thinner notes or to own a shorter shelf.
- Thinner notes: MQA, GQA and MLA keep less per token in the KV cache.
- Shorter shelf: quantisation stores each weight in fewer bits, and distillation trains a smaller model to copy a big one.
- The price is a little accuracy, so you check it each time.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| MQA (multi-query attention) | All query heads share one key head and one value head | 8 query heads, 1 KV head |
| GQA (grouped-query attention) | Query heads are split into groups; each group shares one key head and one value head | 8 query heads, 2 KV heads |
| MLA (multi-head latent attention) | Cache one small latent vector per token and rebuild K and V from it | Cache 512 numbers, not 32,768 |
| Scale (s) | The factor that stretches the float range onto the integer range | s = 127 / 10.8 = 11.76 |
| Zero-point (z) | The integer that stands for 0.0 when the range is not symmetric | z = -23 |
| Calibration | Running real inputs through the model to find the ranges of its activations | 128 to 512 text sequences |
| PTQ and QAT | Post-training quantisation rounds a trained model; quantisation-aware training simulates rounding while training | Round once, or train with rounding noise |
| Teacher and student | The big model that is copied, and the small model that learns from it | A large model and a 1B model |
| Response and logit distillation | The student learns from the teacher's written answers, or from its full probabilities | Text dataset, or KL loss |

## Big picture

```mermaid
flowchart TD
  P["Decode is slow because memory is moved,<br/>not because arithmetic is hard"] --> A["Make the KV cache smaller"]
  P --> B["Make the model smaller"]
  A --> A1["MQA: one shared K and V"]
  A --> A2["GQA: a few shared K and V"]
  A --> A3["MLA: cache one small latent"]
  B --> B1["Quantisation: fewer bits per weight"]
  B --> B2["Distillation: a smaller student"]
  B1 --> C["Check accuracy after each change"]
  B2 --> C
  A1 --> C
  A2 --> C
  A3 --> C
```

- Where to look: 1. the two branches under the top box, cache and model; 2. each leaf is one method in this chapter; 3. every path ends at an accuracy check.

## The idea in plain words

- Attention variants (MQA, GQA, MLA) change how many vectors are cached per token.
- Quantisation changes how many bits each stored number uses.
- Distillation changes how many parameters the model has.
- The three attack different costs, so they can be combined.

## Worked example, step by step

A toy attention layer has 8 query heads and each head is 4 numbers wide.

1. MHA (multi-head attention, one K and one V per head) caches 2 x 8 x 4 = 64 numbers per token.
2. GQA with 2 KV heads caches 2 x 2 x 4 = 16 numbers per token.
3. MQA with 1 KV head caches 2 x 1 x 4 = 8 numbers per token.
4. So the cache shrinks 4 times with GQA and 8 times with MQA.

Now a toy quantisation: the numbers are 10.8 and -1.95, and the target is 8-bit integers.

1. The largest absolute value is 10.8. It must land on the largest integer, 127.
2. The scale is 127 / 10.8 = 11.76.
3. 10.8 becomes round(11.76 x 10.8) = 127.
4. -1.95 becomes round(11.76 x -1.95) = round(-22.932) = -23.
5. Back again: -23 / 11.76 = -1.96. The error is 0.01.

In words: stretch the range onto the integers, round, and divide to come back.

## MQA and GQA (from the slides)

### Standard attention first

- In standard multi-head attention every head has its own queries, keys and values.
- Worked example: with 8 heads you store 8 key vectors and 8 value vectors per token.

<Infographic src="/img/bits-llm/s6-attn-mha.png" alt="Self-attention split into heads: attention head 1 shows separate queries, keys and values, heads 2 and 3 show their own stacks of queries, keys and values, and the heads are combined at the bottom." caption="Where to look: 1. the three attention heads in the middle, each with its own queries, keys and values; 2. the combine box at the bottom. Figure 3-26 of Hands-On Large Language Models (Alammar and Grootendorst), credited on the slide." />

### Multi-query attention

- In multi-query attention (MQA) the keys and the values are shared across all heads.
- Each head keeps its own queries.
- Worked example: 8 query heads, but only 1 key vector and 1 value vector per token. The cache is 8 numbers instead of 64 in the toy layer.

<Infographic src="/img/bits-llm/s6-attn-mqa.png" alt="Multi-query attention: the keys and values are drawn once at the top as shared matrices, and attention heads 1, 2 and 3 each hold only their own queries." caption="Where to look: 1. the 'Shared' keys and values at the top right; 2. the single queries box inside each head. Figure 3-27 of Hands-On Large Language Models, credited on the slide." />

### Grouped-query attention

- Grouped-query attention (GQA) keeps multiple query heads but reduces the number of distinct key and value heads by grouping them.
- Worked example: 4 query heads in 2 groups. Heads 1 and 2 share one K and V, and heads 3 and 4 share another.
- The book's figure caption: GQA gives up a little of the efficiency of MQA in return for a large improvement in quality, by allowing several groups of shared K and V matrices.
- GQA reduces KV-cache memory.
- It lowers memory-bandwidth pressure during inference, because less has to be read per token.

<Infographic src="/img/bits-llm/s6-attn-gqa.png" alt="Grouped-query attention: two groups, each with shared keys and values; group 1 holds attention heads 1 and 2, group 2 holds heads 3 and 4, and every head has its own queries." caption="Where to look: 1. the two group boxes with 'Shared' K and V; 2. the four heads under them, each with its own queries. Figure 3-28 of Hands-On Large Language Models, credited on the slide." />

$$
\text{cache per token per layer} = 2 \cdot n_{kv} \cdot d_h
$$

In words: two vectors (one K, one V) of width $d_h$ for every KV head. MHA has $n_{kv} = n_{heads}$, GQA has a few, MQA has one.

### Is this an approximation? (from the slides)

- MQA and GQA are exact attention computations.
- They reduce the number of K and V projections: one shared K and V in MQA, G groups of K and V in GQA.
- Each query head still computes a full softmax over the entire sequence.
- The "loss" compared with MHA is representational capacity. It is baked in at training time and is not an inference-time approximation.
- A GQA model and an MHA model are simply different models. For a given GQA model, attention is exact.
- The code below shows this: a GQA layer gives bit-for-bit the same output as an MHA layer whose heads have tied K and V.

:::note Added for this site
- Real figures read from the Sarvam 30B picture on the MLA slides: 64 attention heads, 4 KV heads, head dimension 64.
- MHA would cache 2 x 64 x 64 = 8,192 numbers per token per layer. GQA caches 2 x 4 x 64 = 512, which is 16 times fewer.
- The picture shows 19 blocks and a 128k context. If every block caches like this, the FP16 cache for 128k tokens is 38.0 GiB for MHA and 2.375 GiB for GQA.
:::

## Multi-head latent attention (MLA) (from the slides)

### The problem and two strategies

- MLA has the same goal as GQA, which is to shrink the KV cache, but it takes a completely different route.
- The problem both solve: during autoregressive decoding every past token's K and V sit in the KV cache.
- With MHA that is the number of heads times the head dimension, for K and for V, per token per layer. At long contexts it dominates GPU memory.
- Two strategies, one goal:
  - MHA (standard): the hidden state h gives K and V. The cache holds the full K and the full V per token per layer. Large.
  - GQA: h gives K and V shared across head groups. The cache holds fewer K and V heads. Example: 8 heads into 2 KV groups is 4 times smaller. Smaller.
  - MLA (DeepSeek-V2 and V3): h gives a small latent c_KV, which gives K and V. The cache holds only c_KV. K and V are rebuilt on the fly from learned projections. Much smaller.
- GQA shares K and V heads across groups, so there are fewer vectors to cache.
- MLA compresses the hidden state to a small latent c_KV, caches only that, and reconstructs K and V on demand from learned (fixed) up-projection weights.

<Infographic src="/img/bits-llm/s6-attn-mla-strategies.png" alt="Slide titled Multi-head Latent Attention: the problem both solve, a note that GQA shares K and V heads while MLA compresses the hidden state to a latent c_KV, and three boxes for MHA (large cache), GQA (8 heads into 2 KV groups, 4 times smaller) and MLA (only c_KV cached, about 10 times smaller than MHA)." caption="Where to look: 1. the three boxes along the bottom, left to right: large, smaller, much smaller; 2. the blue box at top right that states the difference between GQA and MLA in one sentence." />

### How the compression works

- The general trick is a matrix factorisation: M = U x V.
  - M is a big n x m matrix.
  - U is thin, n x r.
  - V is thin, r x m.
  - r is much smaller than n and m. The bottleneck of width r stores far fewer numbers than M.
- Worked example: M is 6 x 8, so it holds 48 numbers. With r = 2, U is 6 x 2 and V is 2 x 8, which hold 12 + 16 = 28 numbers.

$$
\text{numbers in } U \text{ and } V = r\,(n + m) \quad\text{against}\quad n\,m \text{ in } M
$$

In words: two thin matrices store far fewer numbers than one fat matrix, as long as r is small.

- What MLA puts in each slot:
  - M is the full K and V projection, which is what standard attention computes from h.
  - V is the down-projection from h to c_KV, which compresses to dimension r.
  - U is the up-projection from c_KV to K and V, which reconstructs on demand.
- Cache only c_KV. U is fixed weights learned at training. It adds compute but zero extra cache per token.
- MLA is a KV-cache compression strategy inside attention.

<Infographic src="/img/bits-llm/s6-attn-mla-compression.png" alt="Slide titled MLA: how the compression works. Left: the factorisation M equals U times V with M as n by m and U and V thin with width r, and what MLA plugs into each slot. Right: trade-offs against GQA, greater compression, extra compute to rebuild K and V, more complex to implement." caption="Where to look: 1. the cream box top left, M = U x V; 2. the framed box below it that maps M, V and U to the MLA parts; 3. the plus and minus list on the right." />

### Trade-offs against GQA

- Plus: greater compression. The slide quotes about 10 times smaller than MHA, and often better than GQA at the same quality.
- Plus: no sharing between heads preserves representational diversity.
- Minus: extra compute per step to reconstruct K and V from c_KV. It is a small matrix multiply, but it is not free.
- Minus: more complex to implement. It needs architecture-level changes, not a configuration flag.
- Like GQA, the capacity trade-off is baked in at training time. It is not an inference-time approximation.

:::note Correction
- The slide says every head "keeps its own Q" as the advantage over GQA. In MHA, MQA, GQA and MLA every head has its own query. The sharing in MQA and GQA is of keys and values.
- The advantage is that in MLA every head still gets its own K and V, rebuilt from the shared latent. The later slides (below) say exactly this.
- The figure "about 10 times" depends on the configuration. With the DeepSeek-V2 numbers on the later slides it is 56.9 times, and with the Sarvam 105B numbers in the picture it is 35.6 times (see the code below).
:::

### The architecture picture and who uses it

- Instead of caching full-resolution key and value tensors as in MHA and GQA, MLA stores a latent representation.
- It is essentially a cache compression strategy embedded inside attention.
- Models listed on the slide as using MLA: DeepSeek V2 and V3, Kimi K2, GLM-5, Ling 2.5, Mistral Large 3 and Sarvam 105B.

<Infographic src="/img/bits-llm/s6-attn-mla-vs-mha.jpeg" alt="DeepSeek V3 and R1 architecture on the left with the multi-head latent attention block highlighted; in the middle the MLA path where the input goes through W_dkv into a compressed key and value, then W_uk and W_uv to key and value; on the right regular multi-head attention where W_q, W_k and W_v give query, key and value directly." caption="Where to look: 1. the blue 'Compressed Key and Value' box in the middle panel, which is what gets cached; 2. the extra W_uk and W_uv steps below it; 3. the one-step projections in the right panel. Credited on the slide to Sebastian Raschka." />

### Sarvam 30B stays with GQA

- Sarvam 30B stays with GQA. At a smaller scale the extra complexity of MLA is not worth it.
- Sarvam 105B uses MLA.

<Infographic src="/img/bits-llm/s6-attn-sarvam-gqa-mla.png" alt="Two architecture diagrams side by side. Sarvam 30B uses grouped-query attention with 64 attention heads, 4 KV heads and head dimension 64. Sarvam 105B uses multi-head latent attention with 64 heads, an uncompressed dimension of 20,480 and a compressed latent dimension of 576." caption="Where to look: 1. the dark 'Grouped-query Attention' box on the left with 4 KV heads; 2. the orange 'Multi-Head Latent Attention' box on the right; 3. the 'Uncompressed dim 20,480' and 'Compressed latent dim 576' notes. Credited on the slide to Sebastian Raschka." />

## Model compression (from the slides)

- Classical compression, meaning quantisation and distillation, is model-agnostic.
- It came from the CNN (convolutional neural network) era and applies to any neural network.

## Symmetric quantisation (from the slides)

- In symmetric quantisation the range of the original floating-point values is mapped to a symmetric range around zero in the quantised space.
- So 0 in FP32 is 0 in INT8.
- A common example is absolute maximum (absmax) quantisation.
- Symbols:
  - b is the number of bits we want to quantise to (here 8);
  - $\alpha$ is the highest absolute value, which sets the range of the linear mapping;
  - s is the scale factor.

$$
s = \frac{2^{b-1} - 1}{\alpha}, \qquad x_q = \operatorname{round}(s \cdot x), \qquad \hat{x} = \frac{x_q}{s}
$$

In words: the scale stretches the largest absolute value onto 127, rounding picks the nearest integer, and dividing by s brings the number back.

- Worked example from the slide, with the vector 5.47, 3.08, -7.59, 0, -1.95, -4.57, 10.8:
  1. $\alpha$ = 10.8, the largest absolute value.
  2. $s = 127 / 10.8 = 11.76$.
  3. For -1.95: 11.76 x -1.95 = -22.932, which rounds to -23.
  4. Dequantised: -23 / 11.76 = -1.96.
- The whole vector becomes the codes 64, 36, -89, 0, -23, -54, 127.

<Infographic src="/img/bits-llm/s6-quant-symmetric.png" alt="Symmetric quantisation: the FP32 values 5.47, 3.08, -7.59, 0, -1.95, -4.57 and 10.8 on a line from -alpha to alpha with alpha equal to 10.8, mapped by dotted lines to INT8 values 64, 36, -89, 0, -23, -54 and 127 on a line from -127 to 127. A note says 0 in FP32 equals 0 in INT8." caption="Where to look: 1. the top line, the original values with alpha = 10.8 at both ends; 2. the dotted lines down to the bottom line, the integers; 3. the dead-centre dashed line, where 0 stays 0. Credited on the slide to Maarten Grootendorst's visual guide to quantisation." />

:::note Correction
- The slide's worked line reads "round(11.76 x -1.93) = round(22.932)". The input is -1.95, and the product is -22.932, with its minus sign.
- The slide also says "b = number of bytes". It is the number of bits: 8 bits give the integer range -127 to 127.
:::

## Asymmetric quantisation (from the slides)

- Asymmetric quantisation is not symmetric around zero.
- It maps the minimum value ($\beta$) and the maximum value ($\alpha$) of the float range onto the minimum and maximum of the quantised range.
- A common example is zero-point quantisation.
- The zero-point z is the integer that stands for the float 0.0.

$$
s = \frac{2^{b} - 1}{\alpha - \beta}, \qquad z = \operatorname{round}(-s\,\beta) - 2^{b-1}, \qquad x_q = \operatorname{round}(s \cdot x + z), \qquad \hat{x} = \frac{x_q - z}{s}
$$

In words: stretch the whole span from lowest to highest onto 256 integers, shift so that the lowest value lands on -128, and undo the shift on the way back.

- Worked example from the slide, same vector, so $\beta$ = -7.59 and $\alpha$ = 10.8:
  1. $s = 255 / (10.8 - (-7.59)) = 13.86$.
  2. $z = \operatorname{round}(-13.86 \times -7.59) - 128 = 105 - 128 = -23$.
  3. For -1.95: 13.86 x -1.95 + (-23) = -50.03, which rounds to -50.
  4. Dequantised: (-50 - (-23)) / 13.86 = -1.948.
- The codes are 53, 20, -128, -23, -50, -86, 127.
- Here 0 in FP32 is not 0 in INT8: the float 0.0 is stored as -23 and comes back as exactly 0.0.

<Infographic src="/img/bits-llm/s6-quant-asymmetric.png" alt="Asymmetric quantisation: the FP32 values with lowest value beta equal to -7.59 and highest alpha equal to 10.8 on a line, mapped by dotted lines to INT8 values 53, 20, -128, -23, -50, -86 and 127 on a line from -128 to 127. A note says 0 in FP32 is not 0 in INT8." caption="Where to look: 1. the green -7.59 box, which lands exactly on -128; 2. the cyan 10.8 box, which lands on 127; 3. the dashed line for 0, which now lands on -23 and not on 0." />

## Calibration (from the slides)

- Calibration data is real input that is run through the model layer by layer during quantisation.
- It lets the quantiser observe the dynamic activations and minimise precision loss.
- Calibration is strictly necessary to calculate s and z for activations, because activations are dynamic.
- The scale and zero-point of weights can be calculated statically, straight from the weight matrices.
- Calibration is about choosing the range $[\beta, \alpha]$ you quantise into.
- How it is used: feed about 128 to 512 calibration text sequences into the layer. The quantiser records the minimum and maximum values that the activations produce.

:::note Added for this site
- A value that arrives later and lies outside the recorded range cannot be stored. It is clipped to the nearest end of the range.
- Worked example: calibration saw activations from -3 to 5. A later activation of 7 is stored as if it were 5.
- The lab below shows clipping with a switch, and the code shows when it pays.
:::

- The slide pictures the full round trip on a 3 x 3 block of numbers.
  - Quantise to INT8, then dequantise back to FP32.
  - The quantisation error is the original minus the rebuilt value.

<Infographic src="/img/bits-llm/s6-quant-roundtrip.png" alt="A 3 by 3 block of FP32 values 5.47, 3.08, -7.59, 0, -1.95, -4.57, 10.8, 3.02, -1.92 is quantised to INT8 values 64, 36, -89, 0, -23, -54, 127, 36, -23 and dequantised back to 5.44, 3.06, -7.54, 0, -1.96, -4.59, 10.8, 3.06, -1.96." caption="Where to look: 1. left block, the originals; 2. middle block, the integers (note 3.08 and 3.02 both become 36); 3. right block, the rebuilt numbers. Credited on the slide to Maarten Grootendorst's visual guide to quantisation." />

<Infographic src="/img/bits-llm/s6-quant-error.png" alt="The FP32 original block minus the dequantised block equals the quantisation error block, with errors such as 0.03, 0.02, 0.05, 0, 0.01, 0.02, 0, 0.04 and 0.04." caption="Where to look: 1. the original and rebuilt blocks side by side; 2. the error block on the right, where every error is below 0.05; 3. the zero in the left column that has no error." />

:::note Correction
- The block in the picture shows -7.59 coming back as -7.54, with an error of 0.05. Rounding -89 / 11.76 gives -7.57, so the error is 0.02.
- The signs of the printed errors also change from cell to cell. Read them as sizes: all nine are at most 0.04.
:::

## Post-training quantisation and quantisation-aware training (from the slides)

- Post-training quantisation (PTQ):
  - zero retraining overhead: it converts an already fully trained model to lower bit widths using only a small calibration dataset, so it is fast, cheap and easy to deploy;
  - it is optimal for high precision and preserves accuracy extremely well at 8 bits;
  - it can lose noticeable accuracy at ultra-low bit widths such as 2 or 3 bits.
- Quantisation-aware training (QAT):
  - it simulates noise during training by inserting fake-quantisation operators into the network during training or fine-tuning, so that the weights adapt to the precision loss;
  - it gives superior low-bit accuracy and recovers the most accuracy even at extreme levels such as 2 or 4 bits;
  - it needs significant GPU compute, time and access to the full training data.
- Worked example for "PTQ degrades at low bits": the code below rounds 4,096 random weights. The error roughly doubles for each bit removed.

| Bits | 8 | 6 | 4 | 3 |
| --- | --- | --- | --- | --- |
| Symmetric RMSE (root mean squared error) | 0.0079 | 0.0328 | 0.1440 | 0.3329 |

```mermaid
flowchart LR
  subgraph PTQ["PTQ: round once, after training"]
    T1["Trained model"] --> C1["Calibration data<br/>find ranges"] --> Q1["Integer weights"]
  end
  subgraph QAT["QAT: train with rounding noise"]
    T2["Model plus fake-quantisation operators"] --> W2["Train or fine-tune<br/>on full data"] --> Q2["Integer weights"]
  end
```

- Where to look: 1. the top row is cheap and fast, it needs only calibration data; 2. the bottom row adds a training run and the full data, which is where its extra low-bit accuracy comes from.

## Weight-only and weight-plus-activation quantisation (from the slides)

- Weight-only (W4A16):
  - activations stay in FP16 or BF16, while weights are stored as 4-bit integers;
  - it reduces VRAM use by about 4 times;
  - the slide says perplexity degradation is negligible, and names GPTQ and AWQ.
- Weight plus activation (W8A8):
  - both weights and activations are quantised to 8-bit integers;
  - this speeds up compute on specialised matrix engines;
  - the slide names SmoothQuant.
- Worked example for "about 4 times": 16 bits to 4 bits is 4 times fewer bytes. A 7 billion parameter model goes from 14 GB to 3.5 GB, and a 70 billion parameter model from 140 GB to 35 GB (weights only).

## Formats and where each one is used (from the slides)

- Formats and hardware compatibility:
  - GGUF is a unified file format built for llama.cpp. It is optimised for CPU execution and Apple Silicon, and supports partial offloading to GPUs.
  - NF4 is a 4-bit NormalFloat data type tailored for normally distributed neural-network weights. It is used mostly during QLoRA parameter-efficient fine-tuning.
  - FP8 is a native 8-bit floating-point format, supported in hardware on modern GPUs such as the NVIDIA H100 and H200.
- Deployment strategies:
  - Rapid testing and tuning (bitsandbytes): quantises full-precision models on the fly while loading into VRAM. It is best for fast prototyping and QLoRA fine-tuning, with zero offline preparation.
  - Production GPU serving (AWQ or GPTQ): pre-quantises the weights offline using calibration datasets, for example for vLLM.
  - Local and edge execution (GGUF): a single-file binary format built for llama.cpp. It allows flexible inference across CPU RAM, Apple Silicon and partial GPU memory offloading.

## Knowledge distillation (from the slides)

- The goal is to transfer knowledge from an expensive teacher model, or several, into a smaller student model while retaining its capabilities.
- Self-distillation uses a student of the same size as the teacher, and can still give better performance.
- Worked example: a large teacher has 70 billion parameters, and the student has 1 billion. The student is 70 times smaller to store and to run.

<Infographic src="/img/bits-llm/s6-distill-teacher-student.jpg" alt="Generic teacher-student distillation framework: a large teacher network on the left, a knowledge transfer box in the middle with the labels Distill, Knowledge and Transfer, and a smaller student network on the right. A data store feeds both networks." caption="Where to look: 1. the big network on the left is the teacher; 2. the arrow through the Knowledge box is the transfer; 3. the small network on the right is the student; 4. the data box at the bottom feeds both. Image credited on the slide to Gou et al., 2020." />

### Two flavours (from the slides)

- Concept: a large teacher model produces outputs, or output distributions, that the student learns to mimic.
- The student ends up smaller, cheaper and specialised to the teacher's behaviour on a specific task.
- Response distillation is what most teams actually do:
  - the teacher generates a dataset;
  - the student is fine-tuned on it with the normal cross-entropy loss;
  - no logit access is required, so it works with any teacher, including closed APIs.
- Logit distillation is the classical Hinton method:
  - the student aligns its output token probabilities (logits) with the larger teacher by minimising the KL divergence;
  - it needs open access to the teacher's logits;
  - it is used in research and for creating new small base models.
- Real examples on the slide: Llama-3.2-1B and 3B were distilled from larger Llama models, the DeepSeek-R1-Distill Qwen and Llama variants, and Gemma-2-2B from a larger Gemma.

$$
\mathrm{KL}(p_T \,\|\, p_S) = \sum_i p_T(i)\,\log \frac{p_T(i)}{p_S(i)}
$$

In words: the sum, over every possible next word, of how much more likely the teacher thought it was than the student did, weighted by the teacher. It is 0 only when the two agree.

- Worked example: the teacher gives 0.43, 0.37, 0.15, 0.03, 0.02 to five words, and the student starts at 0.2 for each. KL is 0.41. After training the student matches the teacher and KL is 0.

### Distillation with synthetic data (from the slides)

- Step 1, synthetic data generation: prompts go into the teacher LM, and the outputs are collected. Example prompt: "What is knowledge distillation?" with the teacher's answer, "Knowledge distillation is a technique in machine learning where a smaller model (the student) is trained to mimic the behaviour of a larger model".
- Step 2, supervised fine-tuning (SFT): the prompts and the synthetic data train the student LM, using next-token prediction.
- This was initially popularised by Sequence-Level Knowledge Distillation (EMNLP 2016).

<Infographic src="/img/bits-llm/s6-distill-synthetic-data.png" alt="Distillation using synthetic data. Top row, synthetic data generation: prompts go into the teacher LM and outputs come out. Bottom row, supervised fine-tuning: the prompts and the synthetic data go into the student LM, trained with next-token prediction." caption="Where to look: 1. top row, prompts to teacher to outputs; 2. bottom row, the prompts plus the synthetic data feed the student; 3. the footer credits the idea to Sequence-Level Knowledge Distillation and the slide to Rishabh Agarwal." />

### Distilling step by step (from the slides)

- The overview picture shows how a large model is first prompted for step-by-step reasons (chain-of-thought rationales) as well as labels.
- The generated rationales are then used to train small task-specific models in a multi-task setup.
  - A task prefix is added to the input: a label prefix asks for the label, and a rationale prefix asks for the explanation.
  - The model is trained to output differently for each prefix.

<Infographic src="/img/bits-llm/s6-distill-step-by-step.png" alt="Overview of distilling step-by-step: three kinds of data (a natural-language-inference pair, a multiple-choice question and an arithmetic word problem) go into an LLM that returns a rationale and a label for each; below, a smaller model is trained with a label prefix to output the label and a rationale prefix to output the rationale." caption="Where to look: 1. the grey band at the top, data in, rationale and label out of the LLM; 2. the lower part, the smaller model with two prefixes. Figure 2 of the Distilling Step-by-Step paper, credited on the slide." />

### When to reach for distillation (from the slides)

| Approach | Compute and training cost | Data requirements | Latency and serving overhead | Primary use case |
| --- | --- | --- | --- | --- |
| Prompt engineering | Zero, no model training | Few-shot examples in the system prompt | Higher per-request latency (longer prompt) | Rapid prototyping, format control, basic behavioural guidance |
| RAG (retrieval-augmented generation) | Low: vector embedding and indexing | Domain document corpus, unlabelled | Highest latency: retrieval step plus a bloated context window | Dynamic, real-time or private factual knowledge lookup |
| Supervised fine-tuning (SFT) | Medium to high: GPU training runs | 10^3 to 10^5 labelled instruction-response pairs | Lower latency: allows shorter prompts on domain models | Standardising tone, style and task behaviour without a teacher model |
| Distillation | High: teacher generation plus student training | Large prompt set (sequence) or raw logits (classical) | Lowest latency and VRAM: deploys a compact student | Compressing a heavy, production-proven model into an efficient small one |

## Extra slides, not for the exam: the maths of MLA (from the slides)

### One number MLA shrinks

- The number is the KV-cache size per token per layer, which is the decode bottleneck.
- MHA stores K and V for every head, every token, every layer: $2\,n_h\,d_h = 2 \times 128 \times 128 = 32{,}768$ numbers per token per layer.
- The DeepSeek-V2 configuration has 128 heads, each 128 wide.
- MLA caches one small latent vector per token: 576 numbers. The slide calls this about 55 times smaller, with the same model quality, and in fact better quality as reported by DeepSeek.

:::note Correction
- 32,768 / 576 = 56.9, so the factor is about 57, not 55.
- Why 576 and not 512: the latent is 512 wide, and the DeepSeek-V2 paper (section 2.1.3) adds a separate 64-wide key that carries the rotary position embedding, because RoPE cannot be folded into the shortcut below. 512 + 64 = 576.
- The paper's own comparison: this cache equals that of GQA with 2.25 groups.
:::

### The definition and the inference shortcut

- Definition, used in training (what K and V are):
  - compress: $c_t = W^{DKV} h_t$;
  - up-project the key: $k_t = W^{UK} c_t$;
  - up-project the value: $v_t = W^{UV} c_t$.
- The W matrices are real learned weights.
- Only the latent c (512 wide) is cached.
- At inference a shortcut skips the rebuild: a modified query attends directly against the cached latent, and K and V are never built.

```mermaid
flowchart LR
  H["Hidden state h_t"] -->|"W DKV, compress"| C["Cached latent c_t<br/>512 numbers"]
  C -.->|"W UK and W UV, training only"| KV["Full K and V<br/>skipped at inference"]
  KV -.-> ATT
  Q["Query q"] -->|"W UK transposed times q, once per query"| QM["Modified query"]
  QM --> ATT["Attention against the cached latents"]
  C --> ATT
```

- Where to look: 1. the solid path h to c is cached; 2. the dotted path through K and V is training only; 3. at inference the modified query meets the latent directly.

### Factorisation: compress, then reconstruct

- The dense map from h to K and V is replaced with a bottleneck of width $d_c$ = 512.
- Compress: $c = W^{DKV} h$ squeezes the wide hidden vector into a small latent. c is the only thing cached, one small vector per token.
- Reconstruct: $k = W^{UK} c$ and $v = W^{UV} c$ expand c back into the full per-head keys and values.
- Dimensions on the slide:
  - $h \in \mathbb{R}^{5120}$ is the hidden state;
  - $c \in \mathbb{R}^{512}$ is the latent;
  - $W^{DKV} \in \mathbb{R}^{512 \times 5120}$ is the squeeze;
  - $k, v \in \mathbb{R}^{16384}$ are the full K and V (128 heads times 128);
  - $W^{UK}, W^{UV} \in \mathbb{R}^{16384 \times 512}$ are the up-projections.
- Each head gets its own K and V. Nothing is shared between heads, unlike MQA and GQA.
- Worked example with these sizes: a dense 5120-to-16384 map holds 83,886,080 numbers. Compress and rebuild holds 512 x (5120 + 16384) = 11,010,048, which is 7.6 times fewer.

### The up-projection vanishes for K

- We want the attention score between the current query and a past token j: $\text{score} = q^{\top} k_j$.
- Substitute $k_j = W^{UK} c_j$ and rearrange:

$$
q^{\top}\,(W^{UK} c_j) \;=\; (W^{UK\,\top} q)^{\top}\, c_j
$$

In words: instead of rebuilding every past key, multiply the query once by the transpose of the up-projection, and take dot products with the cached latents.

- The product $W^{UK\,\top} q$ does not depend on which past token j is scored. Compute it once per query.
- K is never rebuilt at inference.
- Worked example with tiny numbers: c = (1, 2), $W^{UK}$ has rows (1, 0), (0, 1), (1, 1), and q = (1, 2, 3).
  - Rebuilt key: $W^{UK} c$ = (1, 2, 3). Score: 1 + 4 + 9 = 14.
  - Modified query: $W^{UK\,\top} q$ = (1 + 3, 2 + 3) = (4, 5). Score against c: 4 + 10 = 14.

### The same trick for V

- The other up-projection ($W^{UV}$) folds into the output projection ($W^{O}$).
- Step 1: the output is a weighted blend of values. $o = \sum_j a_j v_j$, where $a_j$ is the weight on token j and $v_j$ is its value.
- Step 2: every value is $W^{UV} c_j$, so pull the shared W out of the sum, since it does not depend on j: $o = W^{UV} \sum_j a_j c_j$.
- Step 3: the output matrix glues onto W, giving one precomputed matrix:

$$
u = (W^{O} W^{UV}) \sum_j a_j\, c_j
$$

In words: add up the cached latents with the attention weights first, then apply one precomputed matrix.

- Precompute the product $W^{O} W^{UV}$ once.
- Attention then computes a weighted sum of the cached latents. V is never rebuilt either.
- Attention runs entirely in the 512-wide latent space.

### Models adopting MLA (from the slides)

- DeepSeek V3 and R1, V3.1 and later normalised the design after its introduction in V2.
- Kimi K2 kept the DeepSeek recipe and scaled it up.
- GLM-5 adopted MLA together with DeepSeek Sparse Attention (from DeepSeek V3.2).
- Ling 2.5 paired MLA with a linear-attention hybrid.
- Sarvam released two models. The 30B model stayed with classic GQA, and the 105B model switched to MLA.

## Code you can run

Five blocks, each self-contained. Run them with numpy 2.5.5 or later.

### Block 1: GQA is exact, and how much it saves

This block counts the cache for 8, 2 and 1 KV heads and proves that a GQA layer equals an MHA layer with tied K and V.

```python
import numpy as np

def cache_numbers(kv_heads, head_dim):
    return 2 * kv_heads * head_dim

n_heads, head_dim = 64, 64
for name, kv in (("MHA", 64), ("GQA", 4), ("MQA", 1)):
    n = cache_numbers(kv, head_dim)
    print(name, "kv heads", kv, "numbers per token per layer", n, "shrink", 64 // kv)

layers, context, fp16 = 19, 128 * 1024, 2
for name, kv in (("MHA", 64), ("GQA", 4)):
    total = layers * cache_numbers(kv, head_dim) * context * fp16
    print(name, "cache for 128k tokens in FP16:", round(total / 2 ** 30, 3), "GiB")

rng = np.random.default_rng(3)
n_q, n_kv, d, seq = 8, 2, 4, 6
group = n_q // n_kv
q = rng.normal(size=(n_q, d))
k = rng.normal(size=(n_kv, seq, d))
v = rng.normal(size=(n_kv, seq, d))

def attend(q_head, k_head, v_head):
    scores = k_head @ q_head / np.sqrt(d)
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    return weights @ v_head

gqa = np.stack([attend(q[h], k[h // group], v[h // group]) for h in range(n_q)])
k_full = np.repeat(k, group, axis=0)
v_full = np.repeat(v, group, axis=0)
mha_tied = np.stack([attend(q[h], k_full[h], v_full[h]) for h in range(n_q)])
print("cache numbers, GQA:", k.size + v.size, " MHA with the same heads:", k_full.size + v_full.size)
print("max difference between GQA and MHA with tied K,V:", np.abs(gqa - mha_tied).max())

example = np.array([8, 2, 1])
print("8 query heads with 8, 2 and 1 KV heads:", cache_numbers(example, d).tolist())
```

Expected output:

```text
MHA kv heads 64 numbers per token per layer 8192 shrink 1
GQA kv heads 4 numbers per token per layer 512 shrink 16
MQA kv heads 1 numbers per token per layer 128 shrink 64
MHA cache for 128k tokens in FP16: 38.0 GiB
GQA cache for 128k tokens in FP16: 2.375 GiB
cache numbers, GQA: 96  MHA with the same heads: 384
max difference between GQA and MHA with tied K,V: 0.0
8 query heads with 8, 2 and 1 KV heads: [64, 16, 8]
```

**Reading the output**

- With 64 query heads of width 64, MHA caches 8,192 numbers per token per layer. GQA with 4 KV heads caches 512 (16 times fewer) and MQA caches 128 (64 times fewer).
- For the 19-block, 128k-token picture, 38.0 GiB becomes 2.375 GiB. This assumes every block caches this way.
- In the toy layer the cache is 96 numbers against 384 for an MHA layer with the same heads. The last line matches the hand values 64, 16 and 8.
- The maximum difference of 0.0 means GQA is exact attention for its own K and V. Sharing is a design choice made at training time.

**Line by line**

- `np.repeat(k, group, axis=0)` copies each KV head to the query heads of its group. That is what "tied" means.
- `k[h // group]` picks the KV head that query head `h` belongs to. Heads 0 to 3 use KV head 0, heads 4 to 7 use KV head 1.
- `scores.max()` is subtracted before `np.exp` only for numerical safety. It does not change the softmax.

### Block 2: MLA numbers and the absorption shortcut

This block reproduces the MLA cache numbers and checks that the "up-projection vanishes" identity holds, for K and for V.

```python
import numpy as np

mha = 2 * 128 * 128
mla = 512 + 64
print("MHA numbers per token per layer:", mha)
print("MLA numbers per token per layer:", mla, "ratio", round(mha / mla, 1))
print("latent only (512):", round(mha / 512, 1), "times smaller")

layers, context = 60, 4096
fp16 = 2
mha_bytes = mha * layers * context * fp16
mla_bytes = mla * layers * context * fp16
print("60 layers, 4096 tokens, FP16: MHA cache", mha_bytes / 2 ** 30, "GiB, MLA cache", round(mla_bytes / 2 ** 20, 1), "MiB")
print("Sarvam 105B picture: 20480 against 576 is", round(20480 / 576, 1), "times")

n_out, n_in, r = 128 * 128, 5120, 512
dense = n_out * n_in
factored = r * n_in + n_out * r
print("dense K projection:", dense, "numbers; compress then rebuild:", factored, "ratio", round(dense / factored, 1))

print("hand example: a 6 x 8 matrix holds", 6 * 8, "numbers; a rank-2 pair holds", 2 * (6 + 8))
c_hand = np.array([1.0, 2.0])
w_hand = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
q_hand = np.array([1.0, 2.0, 3.0])
print("rebuilt k:", w_hand @ c_hand, "score", q_hand @ (w_hand @ c_hand))
print("absorbed query:", w_hand.T @ q_hand, "score", (w_hand.T @ q_hand) @ c_hand)

rng = np.random.default_rng(11)
d_model, n_heads, d_head, r_small, seq = 24, 4, 6, 5, 7
h = rng.normal(size=(seq, d_model))
w_dkv = rng.normal(size=(r_small, d_model)) / np.sqrt(d_model)
w_uk = rng.normal(size=(n_heads, d_head, r_small)) / np.sqrt(r_small)
w_uv = rng.normal(size=(n_heads, d_head, r_small)) / np.sqrt(r_small)
w_o = rng.normal(size=(d_model, n_heads * d_head)) / np.sqrt(n_heads * d_head)
q = rng.normal(size=(n_heads, d_head))

c = h @ w_dkv.T
print("cache holds", c.shape, "latents instead of", (seq, 2 * n_heads * d_head), "keys and values")

scores_full = np.stack([(c @ w_uk[i].T) @ q[i] for i in range(n_heads)])
q_absorbed = np.stack([w_uk[i].T @ q[i] for i in range(n_heads)])
scores_latent = np.stack([c @ q_absorbed[i] for i in range(n_heads)])
print("max score difference, rebuilt K against absorbed query:", f"{np.abs(scores_full - scores_latent).max():.1e}")

a = np.exp(scores_full - scores_full.max(axis=1, keepdims=True))
a /= a.sum(axis=1, keepdims=True)
out_full = w_o @ np.concatenate([a[i] @ (c @ w_uv[i].T) for i in range(n_heads)])
w_o_heads = [w_o[:, i * d_head:(i + 1) * d_head] @ w_uv[i] for i in range(n_heads)]
out_latent = sum(w_o_heads[i] @ (a[i] @ c) for i in range(n_heads))
print("max output difference, rebuilt V against folded W_O:", f"{np.abs(out_full - out_latent).max():.1e}")
```

Expected output:

```text
MHA numbers per token per layer: 32768
MLA numbers per token per layer: 576 ratio 56.9
latent only (512): 64.0 times smaller
60 layers, 4096 tokens, FP16: MHA cache 15.0 GiB, MLA cache 270.0 MiB
Sarvam 105B picture: 20480 against 576 is 35.6 times
dense K projection: 83886080 numbers; compress then rebuild: 11010048 ratio 7.6
hand example: a 6 x 8 matrix holds 48 numbers; a rank-2 pair holds 28
rebuilt k: [1. 2. 3.] score 14.0
absorbed query: [4. 5.] score 14.0
cache holds (7, 5) latents instead of (7, 48) keys and values
max score difference, rebuilt K against absorbed query: 4.4e-16
max output difference, rebuilt V against folded W_O: 2.2e-16
```

**Reading the output**

- 32,768 / 576 = 56.9. With only the 512-wide latent it would be 64 times. The 64 extra numbers are the RoPE key.
- The 60 layers are from the DeepSeek-V2 paper. If the same model cached full MHA K and V, 4,096 tokens would take 15.0 GiB in FP16. The MLA cache is 270 MiB.
- The hand example agrees with the by-hand arithmetic: 48 against 28 numbers, and score 14 both ways.
- The two random-weight checks differ by about 1e-16, which is floating-point rounding. Rebuilding K and V and absorbing the up-projections are the same computation.
- A value like 1e-3 here would signal a wrong transpose or a wrong head slice.

**Line by line**

- `w_uk[i].T @ q[i]` is the modified query of head `i`: the transpose of the up-projection times the query.
- `w_o[:, i * d_head:(i + 1) * d_head] @ w_uv[i]` is the precomputed product $W^O W^{UV}$ for head `i`. Each head has its own slice of the output matrix.
- `a[i] @ c` is the attention-weighted sum of the cached latents. V is never built on the second path.

### Block 3: the slide's quantisation examples, to the last digit

This block reruns the symmetric and asymmetric examples and prints the 3 x 3 block.

```python
import numpy as np

x = np.array([5.47, 3.08, -7.59, 0.0, -1.95, -4.57, 10.8])

def sym_quant(x, bits):
    alpha = np.abs(x).max()
    s = (2 ** (bits - 1) - 1) / alpha
    q = np.round(s * x).astype(int)
    return s, q, q / s

def asym_quant(x, bits):
    beta, alpha = x.min(), x.max()
    s = (2 ** bits - 1) / (alpha - beta)
    z = int(np.round(-s * beta)) - 2 ** (bits - 1)
    q = np.round(s * x + z).astype(int)
    return s, z, q, (q - z) / s

s, q, back = sym_quant(x, 8)
print("symmetric: s =", round(s, 4))
print("codes   ", q)
print("rebuilt ", back.round(2))
print("error   ", (x - back).round(3), " mean abs", round(float(np.abs(x - back).mean()), 4))

s2, z, q2, back2 = asym_quant(x, 8)
print("asymmetric: s =", round(s2, 4), "z =", z)
print("codes   ", q2)
print("rebuilt ", back2.round(3))
print("error   ", (x - back2).round(3), " mean abs", round(float(np.abs(x - back2).mean()), 4))
print("0.0 becomes code", q2[3], "and returns as", back2[3])

m = np.array([[5.47, 3.08, -7.59], [0, -1.95, -4.57], [10.8, 3.02, -1.92]])
_, qm, bm = sym_quant(m, 8)
print(qm)
print(bm.round(2))
print((m - bm).round(2))

print("symmetric by hand: 11.76 * -1.95 =", round(11.76 * -1.95, 3), "-> code", int(np.round(11.76 * -1.95)), "-> back", round(-23 / 11.76, 4))
print("asymmetric by hand: 13.86 * -1.95 + -23 =", round(13.86 * -1.95 - 23, 3), "-> code", int(np.round(13.86 * -1.95 - 23)), "-> back", round((-50 + 23) / 13.86, 3))
```

Expected output:

```text
symmetric: s = 11.7593
codes    [ 64  36 -89   0 -23 -54 127]
rebuilt  [ 5.44  3.06 -7.57  0.   -1.96 -4.59 10.8 ]
error    [ 0.027  0.019 -0.021  0.     0.006  0.022  0.   ]  mean abs 0.0137
asymmetric: s = 13.8662 z = -23
codes    [  53   20 -128  -23  -50  -86  127]
rebuilt  [ 5.481  3.101 -7.572  0.    -1.947 -4.543 10.818]
error    [-0.011 -0.021 -0.018  0.    -0.003 -0.027 -0.018]  mean abs 0.0138
0.0 becomes code -23 and returns as 0.0
[[ 64  36 -89]
 [  0 -23 -54]
 [127  36 -23]]
[[ 5.44  3.06 -7.57]
 [ 0.   -1.96 -4.59]
 [10.8   3.06 -1.96]]
[[ 0.03  0.02 -0.02]
 [ 0.    0.01  0.02]
 [ 0.   -0.04  0.04]]
symmetric by hand: 11.76 * -1.95 = -22.932 -> code -23 -> back -1.9558
asymmetric by hand: 13.86 * -1.95 + -23 = -50.027 -> code -50 -> back -1.948
```

**Reading the output**

- Both sets of codes equal the slide's: 64, 36, -89, 0, -23, -54, 127 for symmetric, and 53, 20, -128, -23, -50, -86, 127 for asymmetric.
- The mean absolute errors are 0.0137 and 0.0138. On a range that is nearly balanced, neither method wins.
- The float 0.0 is stored as -23 in the asymmetric case and returns as exactly 0.0.
- The by-hand lines match the slide: -22.932 gives -23, then -1.9558 (printed -1.96 on the slide); and -50.027 gives -50, then -1.948.
- The 3 x 3 block differs from the slide's picture in one cell: -7.59 comes back as -7.57, not -7.54.

**Line by line**

- `np.round` rounds exact halves to the nearest even integer. No half-way value occurs in these examples.
- `int(np.round(-s * beta)) - 2 ** (bits - 1)` is the zero-point $z$. Here it is round(105.2) - 128 = -23.
- `(q - z) / s` is dequantisation for the asymmetric case. The symmetric case has z = 0, so it is `q / s`.

### Block 4: which choices matter, on 4,096 weights

This block compares symmetric and asymmetric rounding on balanced data and on one-sided data, then sweeps the clipping range with one outlier present.

```python
import numpy as np

def sym_roundtrip(x, bits, clip=1.0):
    alpha = clip * np.abs(x).max()
    qmax = 2 ** (bits - 1) - 1
    s = qmax / alpha
    q = np.clip(np.round(s * x), -qmax, qmax)
    return q / s

def asym_roundtrip(x, bits, clip=1.0):
    beta, alpha = clip * x.min(), clip * x.max()
    s = (2 ** bits - 1) / (alpha - beta)
    z = np.round(-s * beta) - 2 ** (bits - 1)
    q = np.clip(np.round(s * x + z), -2 ** (bits - 1), 2 ** (bits - 1) - 1)
    return (q - z) / s

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

rng = np.random.default_rng(5)
weights = rng.normal(0, 1, 4096)
activations = np.maximum(rng.normal(0, 1, 4096), 0)
outlier = weights.copy()
outlier[0] = 12.0

print("bits  weights(sym)  weights(asym)  relu(sym)  relu(asym)  outlier(sym)")
for bits in (8, 6, 4, 3):
    row = [rmse(weights, sym_roundtrip(weights, bits)), rmse(weights, asym_roundtrip(weights, bits)),
           rmse(activations, sym_roundtrip(activations, bits)), rmse(activations, asym_roundtrip(activations, bits)),
           rmse(outlier, sym_roundtrip(outlier, bits))]
    print(bits, "   ", "  ".join(f"{v:11.5f}" for v in row))

print("relu data: levels used by symmetric 4-bit:", len(np.unique(np.round(sym_roundtrip(activations, 4) * 1000))),
      "asymmetric 4-bit:", len(np.unique(np.round(asym_roundtrip(activations, 4) * 1000))))
print("ratio sym/asym on relu data at 8 bits:", round(rmse(activations, sym_roundtrip(activations, 8)) / rmse(activations, asym_roundtrip(activations, 8)), 2))

print("clip sweep on the outlier vector, symmetric 4-bit")
for clip in (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1):
    e = rmse(outlier, sym_roundtrip(outlier, 4, clip))
    e_body = rmse(outlier[1:], sym_roundtrip(outlier, 4, clip)[1:])
    print("clip", clip, "alpha", round(clip * 12.0, 2), "rmse all", round(e, 4), "rmse without the outlier", round(e_body, 4))

for params_b in (7, 70):
    print(params_b, "B parameters, GB at 32, 16, 8, 4 bits:", [params_b * bits / 8 for bits in (32, 16, 8, 4)])
```

Expected output:

```text
bits  weights(sym)  weights(asym)  relu(sym)  relu(asym)  outlier(sym)
8         0.00793      0.00776      0.00568      0.00286      0.02749
6         0.03282      0.03116      0.02350      0.01178      0.11116
4         0.14397      0.13129      0.10458      0.04891      0.49205
3         0.33294      0.27476      0.24052      0.10458      0.93170
relu data: levels used by symmetric 4-bit: 8 asymmetric 4-bit: 16
ratio sym/asym on relu data at 8 bits: 1.98
clip sweep on the outlier vector, symmetric 4-bit
clip 1.0 alpha 12.0 rmse all 0.4921 rmse without the outlier 0.4921
clip 0.8 alpha 9.6 rmse all 0.395 rmse without the outlier 0.3933
clip 0.6 alpha 7.2 rmse all 0.302 rmse without the outlier 0.2926
clip 0.5 alpha 6.0 rmse all 0.2633 rmse without the outlier 0.2461
clip 0.4 alpha 4.8 rmse all 0.2287 rmse without the outlier 0.1992
clip 0.3 alpha 3.6 rmse all 0.1982 rmse without the outlier 0.1485
clip 0.25 alpha 3.0 rmse all 0.188 rmse without the outlier 0.1248
clip 0.2 alpha 2.4 rmse all 0.1866 rmse without the outlier 0.111
clip 0.15 alpha 1.8 rmse all 0.2229 rmse without the outlier 0.1558
clip 0.1 alpha 1.2 rmse all 0.3523 rmse without the outlier 0.3093
7 B parameters, GB at 32, 16, 8, 4 bits: [28.0, 14.0, 7.0, 3.5]
70 B parameters, GB at 32, 16, 8, 4 bits: [280.0, 140.0, 70.0, 35.0]
```

**Reading the output**

- Each bit removed roughly doubles the error. Symmetric on weights: 0.0079 at 8 bits, 0.0328 at 6, 0.1440 at 4, 0.3329 at 3.
- On balanced weights asymmetric is only slightly better (0.1313 against 0.1440 at 4 bits). Do not expect a big win.
- On one-sided data (the output of a ReLU, where every value is at least 0) the symmetric grid wastes its negative half. It uses 8 of 16 levels at 4 bits and has twice the error at 8 bits (ratio 1.98).
- One outlier of 12 among 4,096 values lifts the symmetric 4-bit error from 0.144 to 0.492, because the step grows to 12 / 7 = 1.71.
- Clipping the range to 2.4 (clip 0.2) brings the error to 0.1866, which is 2.6 times better than the full range. Clipping to 1.2 is too tight and the error rises again to 0.3523. This is what calibration is for.
- The last two lines are the memory of the weights. They match the class numbers: 280, 140, 70 and 35 GB for 70 billion parameters.

**Line by line**

- `clip * x.min()` and `clip * x.max()` shrink the range symmetrically, and `np.clip` then forces any value outside the range onto the edge code. That is the clipping.
- `outlier[0] = 12.0` plants one huge value among 4,096. The `outlier[1:]` slice measures the error on the rest.
- `len(np.unique(...))` counts how many distinct levels the rounded data actually uses.

:::note Added for this site
- The clip result is for one outlier among 4,096 values. The lab below uses 10 values, where the same clipping does not pay. How rare the outlier is decides the answer.
:::

### Block 5: logit distillation against response distillation

This block trains a student on the whole teacher distribution and compares it with a student that only sees sampled answers. The teacher's five probabilities are invented for the demonstration.

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def kl(p, q):
    return float(np.sum(p * np.log(p / q)))

vocab = ["powerful", "scalable", "complex", "limited", "weak"]
teacher = np.array([0.43, 0.37, 0.15, 0.03, 0.02])
print("teacher:", vocab, teacher.tolist())

print("logit distillation: the student matches the whole distribution")
student_logits = np.zeros(5)
for step in range(301):
    p = softmax(student_logits)
    if step in (0, 10, 50, 100, 300):
        print("step", step, "student", p.round(3).tolist(), "KL", round(kl(teacher, p), 5))
    student_logits -= 1.0 * (p - teacher)

print("response distillation: the student only sees sampled words")
rng = np.random.default_rng(0)
for n in (10, 100, 1000, 100000):
    counts = np.bincount(rng.choice(5, size=n, p=teacher), minlength=5)
    fitted = (counts + 1) / (n + 5)
    print(n, "samples ->", (counts / n).round(3).tolist(), "KL", round(kl(teacher, fitted), 5))
```

Expected output:

```text
teacher: ['powerful', 'scalable', 'complex', 'limited', 'weak'] [0.43, 0.37, 0.15, 0.03, 0.02]
logit distillation: the student matches the whole distribution
step 0 student [0.2, 0.2, 0.2, 0.2, 0.2] KL 0.41065
step 10 student [0.401, 0.339, 0.135, 0.064, 0.06] KL 0.03252
step 50 student [0.428, 0.368, 0.147, 0.032, 0.025] KL 0.00069
step 100 student [0.43, 0.37, 0.15, 0.03, 0.021] KL 3e-05
step 300 student [0.43, 0.37, 0.15, 0.03, 0.02] KL 0.0
response distillation: the student only sees sampled words
10 samples -> [0.3, 0.4, 0.3, 0.0, 0.0] KL 0.10972
100 samples -> [0.38, 0.35, 0.19, 0.04, 0.04] KL 0.02411
1000 samples -> [0.42, 0.375, 0.164, 0.023, 0.018] KL 0.00155
100000 samples -> [0.429, 0.373, 0.148, 0.03, 0.02] KL 3e-05
```

**Reading the output**

- The student starts uniform at 0.2 each, with KL 0.41. After 50 steps it is at 0.00069, and after 300 it matches the teacher.
- The response student sees only words drawn from the teacher. With 10 samples it has never seen "limited" or "weak" (0.0 for both) and has KL 0.11.
- It needs about 1,000 samples to reach KL 0.0016, and 100,000 to match the logit student's 3e-05 after 100 steps.
- This is the price of not having logit access: the same information, but spread over many examples.
- The add-one smoothing in `fitted` is needed only because a word that was never sampled would otherwise have probability 0 and an infinite KL.

**Line by line**

- `p - teacher` is the gradient of the KL loss with respect to the student's logits. In words: push each logit up if the student is too low on that word, and down if too high.
- `rng.choice(5, size=n, p=teacher)` plays the teacher writing n answers. The student only gets the counts.
- `(counts + 1) / (n + 5)` is add-one smoothing over the five words.

## Lab

- The lab shows one small vector on a number line, with the integer grid of the chosen bit width.
- Each original value (top) is joined to its rebuilt value (bottom). Press Play to follow one value at a time through scale, round and rebuild.

<BitsQuantRoundLab />

**What each control does**

- **Play, Step, Reset**: walk through the values one by one. The last two lines under the plot show the current value.
- **Data**: the slide vector, a one-sided set (as after a ReLU) or a set with one outlier of 12.
- **Method**: symmetric (absmax) or asymmetric (zero-point).
- **Bits**: 8, 6, 4 or 3 bits per value.
- **Range kept**: the share of the full range that the grid covers. Below 100% the largest values are clipped and shown in red.
- **Show data**: a table of every value, code, rebuilt value and error.

**Try it yourself**

1. Keep the defaults (slide vector, symmetric, 8 bits, 100%) and press Step until element 5. You get s = 11.7593, and x = -1.95 gives s x = -22.932, code -23, rebuilt -1.9558 and error 0.0058. The mean absolute error over the seven values is 0.0137. These are the hand numbers.
2. Choose the one-sided data and 4 bits. Symmetric uses 7 distinct codes (all non-negative, so the whole negative half of the grid is wasted) and has a mean absolute error of 0.1164. Switch to asymmetric: 10 distinct codes and a mean absolute error of 0.0683, which is 1.7 times better. The zero-point has moved the grid onto the data.
3. Choose the outlier data, symmetric, 4 bits, 100%. The step is 1.7143, only 4 distinct codes are used, and the mean absolute error is 0.4157. Drop the range kept to 40%: the outlier is clipped to 4.8 and turns red, the error on the unclipped values falls from 0.4157 to 0.1921, but the overall mean rises to 0.8929. With 1 outlier in 10 values, clipping costs more than it saves. In Block 4 the same trick pays, because there the outlier is 1 in 4,096.

## Common mistakes

1. **Treating GQA or MQA as an approximation of MHA.**
   - It feels right because it "shares" heads and the cache is smaller.
   - Instead: for a given GQA model the attention is exact. The capacity trade-off was made at training time, so a GQA model and an MHA model are different models.
2. **Quoting one number for how much MLA saves.**
   - It feels right because slides state "about 10 times" or "about 55 times".
   - Instead: compute it from the configuration, 2 x heads x head width against latent width plus the RoPE key. It is 56.9 for DeepSeek-V2 and 35.6 for the Sarvam 105B picture.
3. **Assuming 0.0 is stored as the integer 0.**
   - It feels right because symmetric quantisation does it.
   - Instead: in asymmetric quantisation 0.0 is stored as the zero-point z (here -23) and is recovered exactly when the formula is applied. Read the codes through z.
4. **Using the absolute maximum when the data has an outlier or is one-sided.**
   - It feels right because absmax never clips anything.
   - Instead: calibrate the range on real data, clip rare outliers, and use asymmetric rounding for one-sided activations.
5. **Mixing up quantisation and distillation.**
   - It feels right because both give a "smaller model".
   - Instead: quantisation keeps the same parameters in fewer bits. Distillation trains a different, smaller model, so it needs a training run.

## Practice questions

:::note Added for this site
These questions are written for this site. The recording has no quiz on these topics.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A layer has 64 query heads of width 64. How many numbers does it cache per token for MHA, for GQA with 4 KV heads, and for MQA?</summary>

- MHA: 2 x 64 x 64 = 8,192.
- GQA: 2 x 4 x 64 = 512, which is 16 times fewer.
- MQA: 2 x 1 x 64 = 128, which is 64 times fewer.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A 70 billion parameter model is stored in INT4. How much memory do the weights take?</summary>

- 70 billion x 0.5 byte = 35 GB.
- That matches the class figure. It fits an 80 GB GPU with room for the KV cache, at some cost in accuracy.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Quantise 3.08 with symmetric absmax at 8 bits when the largest absolute value is 10.8. Give the code, the rebuilt value and the error.</summary>

- s = 127 / 10.8 = 11.7593.
- 11.7593 x 3.08 = 36.22, so the code is 36.
- Rebuilt: 36 / 11.7593 = 3.0613. The error is 0.019.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Quantise the same 3.08 with the asymmetric formula, using lowest value -7.59 and highest 10.8, at 8 bits.</summary>

- s = 255 / 18.39 = 13.866, and z = -23.
- 13.866 x 3.08 + (-23) = 19.71, so the code is 20.
- Rebuilt: (20 - (-23)) / 13.866 = 3.101. The error is 0.021.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does symmetric 4-bit quantisation do badly on the output of a ReLU, and what fixes it?</summary>

- A ReLU output is never negative, so only the codes 0 to 7 are used. Half of the grid is wasted.
- At the same bit width the step is twice as large, so the error roughly doubles (ratio 1.98 at 8 bits in the code).
- Use asymmetric rounding, which puts the lowest value on the lowest code and uses all 16 levels.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Is a model with GQA less accurate at inference time because attention is approximate?</summary>

- No. Attention in a GQA model is exact, with a full softmax over the whole sequence for every query head.
- Any quality difference to an MHA model comes from the smaller capacity that was fixed at training time.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> In MLA, why can the up-projection of K be dropped at inference, and what does it cost to keep the cache?</summary>

- The score is $q^{\top} W^{UK} c_j$. Move the matrix to the query: $(W^{UK\,\top} q)^{\top} c_j$.
- The modified query is computed once per query, and then dotted with the cached latents. K is never rebuilt.
- The cache keeps 512 numbers per token for the latent, plus 64 for the RoPE key in DeepSeek-V2, so 576. The extra 64 exist because RoPE cannot be folded in this way.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> A team can only call a closed API for the teacher and cannot see its probabilities. Which distillation flavour can they use, and what does the code suggest about the cost?</summary>

- Response distillation: collect the teacher's answers to many prompts, then fine-tune the student on them with cross-entropy.
- The student never sees the full distribution, only samples, so it needs many examples. In the code, 1,000 samples gave KL 0.0016 and 100,000 gave 3e-05.
- Logit distillation needs the teacher's probabilities, so it is not possible here.

</details>

## Go deeper

- DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", arXiv:2405.04434 (version 5, 19 Jun 2024), opened 5 Dec 2026. Section 2.1 gives the MLA formulas, the 576 cache elements and the 93.3% KV-cache reduction against DeepSeek 67B.
- Named on the slides, not opened for this chapter:
  - Alammar and Grootendorst, Hands-On Large Language Models, chapter 3 (the MHA, MQA and GQA figures);
  - Sebastian Raschka's articles on visual attention variants and recent LLM architectures;
  - Maarten Grootendorst's visual guide to quantisation (the symmetric and asymmetric worked examples);
  - the Hugging Face documentation overview of quantisation;
  - the FlashAttention paper, the mixed-precision training paper, and the Distilling Step-by-Step paper.

## Check yourself

- I can compute the KV cache per token per layer for MHA, GQA, MQA and MLA from head counts and widths.
- I can explain why GQA and MQA attention is exact for a given model.
- I can quantise a vector by hand with the symmetric and the asymmetric formula and check it by dequantising.
- I can say what z is, and why 0.0 is stored as -23 in the slide example.
- I can say what calibration decides and why activations need it but weights do not.
- I can choose between PTQ, QAT, weight-only and weight-plus-activation quantisation for a stated need.
- I can name the two kinds of distillation and what each needs from the teacher.

## Where to go next

- Next: the next class meeting, which has no recording yet.
- Previous: [PagedAttention and FlashAttention](/docs/bits/llm-for-gen-ai/session-6/paged-flash), the other two ways to ease the memory bottleneck.
- Related: [Quantisation and the KV cache in conversational AI](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache), which has a lab on rounding weights to fewer bits, and [Knowledge distillation](/docs/llm-engineering/knowledge-distillation) for the full training recipe.
