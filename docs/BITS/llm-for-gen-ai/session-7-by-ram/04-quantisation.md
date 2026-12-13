---
id: bits-llm-ram-s7-quant
title: "Quantisation: symmetric and asymmetric rounding, calibration, PTQ and QAT"
sidebar_label: "4 · Quantisation"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/session-7-by-ram/quantisation
description: "How quantisation maps floating-point weights to small integers with a scale factor and a zero point, worked by hand on the number minus 1.95, why rounding error appears, and how calibration, post-training quantisation and quantisation-aware training use it."
tags: [bits, llm-inference, quantisation]
---

import Infographic from '@site/src/components/Infographic';
import BitsQuantRoundLab from '@site/src/components/viz/BitsQuantRoundLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 7 · Prof. Prasad P. Ramanathan · 6 December 2026.

**In one line.** Quantisation stores each weight as a small integer plus a shared scale factor, so the model takes less memory, at the price of a small rounding error that you can compute by hand.

:::tip Before you start

- Rounding to integers, from the [prep page](/docs/bits/llm-for-gen-ai/session-7-by-ram/before-you-start).
- [Exact against approximate](/docs/bits/llm-for-gen-ai/session-7-by-ram/cost-map): quantisation is the approximate kind.
- Reading time: about 40 minutes. After this chapter you can:
  - quantise and de-quantise a number with symmetric and asymmetric formulas;
  - explain calibration, post-training quantisation and quantisation-aware training;
  - say what is stored in a quantised model and what you save.

:::

:::note Source and status

- Follows the class of 6 December 2026 after the break, with slides 36 to 41.
- Model compression (quantisation and distillation) is **outside the mid-semester syllabus**, as announced on 12 December 2026. This chapter covers it because it is part of the session, and it may matter for later assessment.
- The deck's quantisation figures were checked by recomputing. Two small rounding slips in one figure are listed in a correction below.
- Code ran with Python 3.12 and NumPy. The lab is an existing lab from Session 6, re-checked here.

:::

## In 30 seconds

- A ruler marked in millimetres measures more finely than one marked in centimetres. Quantisation swaps a fine ruler for a coarse one.
- Each weight is snapped to the nearest mark. You keep only the mark number, which fits in fewer bits.
- The memory drops, the answers shift slightly, and the shift is the rounding error.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Quantisation | Mapping floating-point values to a small integer grid | $-1.95 \to -23$ |
| Scale factor $s$ | How many grid steps per unit | $11.76$ |
| Zero point $z$ | The integer that stands for 0.0 in asymmetric mode | $-23$ |
| De-quantisation | Mapping the integer back to a float | $-23 / 11.76 = -1.96$ |
| Calibration | Choosing the range $[\beta, \alpha]$ to quantise into | Min and max on real data |
| PTQ | Post-training quantisation: quantise a trained model | No retraining |
| QAT | Quantisation-aware training: simulate rounding while training | Fake-quantise operators |

## Model compression, the last two techniques

- The last set of inference-optimisation techniques of the semester is **model compression**.
- There are two methods: **quantisation** and **model distillation**.
- DeepSeek was one of the early model builders to claim distillation as the approach to model building. A model comparable in performance to the best at the time appeared. Later discoveries said they were using **distillation** and probably **MLA** to cut compute.
- Classical compression, quantisation and distillation, is **model-agnostic**. It came from the CNN era and applies to any neural network, not only to Transformers.
- This chapter covers quantisation. The next covers distillation.
- Quantisation has been touched on before. Here is a quick revision with a small addition: **how it works mathematically**.

## Two approaches: symmetric and asymmetric

### Symmetric quantisation

- The range of values is **symmetric around 0**.
- If the weights lie between $-7.59$ and $10.8$, take the **highest absolute value**, $10.8$, and use the range $-10.8$ to $+10.8$. That range is what you quantise.
- In FP32 it holds numbers between $-10.8$ and $10.8$ at fine precision. After quantisation it is a **coarser** representation of the same set.
- This is the **absmax** quantisation. 0 in FP32 is 0 in INT8.
- The slide defines $b$ as the number of bytes to quantise to (8). It means **bits**: 8 bits, the INT8 range from $-127$ to $127$.

<Infographic
  src="/img/bits-llm-ram-s7/s7-quant-symmetric.png"
  alt="A number line from minus 10.8 to plus 10.8 with FP32 values mapped to INT8 codes from minus 127 to 127, plus the formulas for the scale factor, quantisation and de-quantisation, with a worked example giving minus 23 and then minus 1.96."
  caption="Where to look: 1. top: the FP32 values map to the INT8 grid below. 2. right: the scale factor and quantisation, worked. 3. bottom left: the de-quantisation back to a float."
/>

The maths is fairly trivial. With $\alpha$ the highest absolute value and $b$ the number of bits:

$$
s = \frac{2^{b-1} - 1}{\alpha}, \qquad x_{\text{quantised}} = \operatorname{round}(s \cdot x), \qquad x_{\text{dequantised}} = \frac{x_{\text{quantised}}}{s}
$$

- In words: stretch the range so the biggest value lands on the largest code (127 for 8 bits), round to the nearest integer, and divide by the same stretch to come back.

Worked example, step by step. Take $\alpha = 10.8$ and $b = 8$.

1. Scale: $s = (2^{8-1} - 1) / 10.8 = 127 / 10.8 = 11.76$.
2. Quantise $x = -1.95$: $11.76 \times (-1.95) = -22.93$. Rounded: **$-23$**.
3. De-quantise: $-23 / 11.76 = -1.96$.
4. The number was $-1.95$ and came back as $-1.96$. That difference is the **quantisation error**.

:::note Added for this site

- With the scale rounded to $11.76$ as on the slide, the product is $22.932$. With the full scale $11.7593$ it is $22.931$. Both round to $23$.
- The recording says "5.47 becomes 44". The slide's table shows **64**: $5.47 \times 11.76 = 64.3$, which rounds to $64$.

:::

### Asymmetric quantisation

- Now the maximum and minimum **need not be symmetric**. Choose arbitrary values: $\alpha$ the maximum and $\beta$ the minimum.
- The scale factor becomes $s = (2^{b} - 1) / (\alpha - \beta)$.
- A **zero point** $z$ shifts the grid so that the minimum lands on the lowest code.
- The quantised value is $\operatorname{round}(s \cdot x + z)$.

$$
s = \frac{2^{b} - 1}{\alpha - \beta}, \qquad z = \operatorname{round}(-s\,\beta) - 2^{b-1}, \qquad x_{\text{quantised}} = \operatorname{round}(s\,x + z), \qquad x_{\text{dequantised}} = \frac{x_{\text{quantised}} - z}{s}
$$

- In words: stretch the range from $\beta$ to $\alpha$ over all 256 codes, shift by $z$ so that $\beta$ maps to $-128$, round, and undo both steps to come back.

Worked example. Take $\alpha = 10.8$, $\beta = -7.59$, $b = 8$ and $x = -1.95$.

1. Scale: $s = 255 / (10.8 - (-7.59)) = 255 / 18.39 = 13.86$.
2. Zero point: $z = \operatorname{round}(-13.86 \times (-7.59)) - 128 = \operatorname{round}(105.2) - 128 = 105 - 128 = -23$.
3. Quantise: $13.86 \times (-1.95) + (-23) = -27.03 - 23 = -50.03$. Rounded: **$-50$**.
4. De-quantise: $(-50 - (-23)) / 13.86 = -27 / 13.86 = -1.948$.
5. Original $-1.95$, back as $-1.948$. A smaller error than the symmetric $-1.96$ in this case.

<Infographic
  src="/img/bits-llm-ram-s7/s7-quant-asymmetric.png"
  alt="A number line from minus 7.59 to 10.8 with FP32 values mapped to INT8 codes from minus 128 to 127, plus the asymmetric formulas and the worked example giving 13.86, minus 23, minus 50 and minus 1.948."
  caption="Where to look: 1. top: the range now runs from the minimum beta to the maximum alpha. 2. right: scale, zero point and the quantised value. 3. bottom left: de-quantise to minus 1.948."
/>

### The whole matrix, and the error matrix

- Take a matrix of FP32 numbers. **Quantise** it to INT8 and **de-quantise** it back to FP32.
- The rebuilt matrix is slightly different from the original. Subtract the two to get the **quantisation error** matrix.
- Example from the slide: $3.08$ becomes $3.06$ after the round trip.

<Infographic
  src="/img/bits-llm-ram-s7/s7-quant-error.png"
  alt="Three small colour-coded matrices: FP32 original, INT8 codes, and the rebuilt FP32 values, then original minus rebuilt giving the quantisation error matrix."
  caption="Where to look: 1. left: FP32 to INT8 to FP32. 2. right: original minus de-quantised equals the error matrix, with entries of a few hundredths."
/>

:::note Correction

- The slide shows the rebuilt value for $-7.59$ as $-7.54$ and an error of $0.05$. Recomputing with $s = 11.76$ gives code $-89$, rebuilt $-7.57$ and error $0.02$. The other eight entries match the slide.

:::

## Calibration

- You must **choose the range** of $\alpha$ and $\beta$ that you quantise into. That choice is called **calibration**.
- Calibration finds the minimum and maximum values that the quantised numbers will take.
- **Calibration data** is real input pushed through the model layer by layer so the quantiser can observe the activations. It is needed for activations, which change with the input. Weight scales and zero points can be computed directly from the weight matrices.
- In practice you feed a few hundred text sequences (about 128 to 512), record the minimum and maximum that appear, and use them as $\beta$ and $\alpha$.

## When quantisation is applied

### Post-training quantisation (PTQ)

- Training happens in full FP32. Then, for inference, the **fully trained model is converted** to a lower bit width: fast, cheap and easy to deploy.
- There is **no retraining overhead**. You convert an existing fully trained model to a smaller one.
- It preserves accuracy extremely well at **8-bit** precision. It can show noticeable accuracy loss when you go much lower, to 2-bit or 3-bit.

### Quantisation-aware training (QAT)

- The classical method above spawned further research. In QAT you **know** the model will be deployed quantised and that rounding error will appear. So **simulate that error as noise during training**.
- Fake-quantisation operators are inserted into the network during training or fine-tuning. The weights learn to adapt to the precision loss they will meet at run time.
- QAT gives better **low-bit accuracy**. A fairly large model can be quantised to 2-bit or 4-bit with accuracy kept, which plain PTQ would not manage.
- The price: it needs real GPU compute, time and access to full training.

### Other choices

- Keep only the **weights** quantised, or quantise **weights and activations**.
  - Weights only (W4A16): activations stay in FP16 or BF16, weights are 4-bit integers. VRAM drops by about 4 times with little loss in quality.
  - Weights and activations (W8A8): both in 8-bit, to speed up arithmetic on specialised matrix engines.
- Choose the **data type**: FP8, **normal float** (NF4, used in QLoRA) and others.
- **Deployment**: you can quantise a full-precision model **on the fly while loading into VRAM**, which gives fast turnaround for prototyping. With a serving library such as vLLM, which provides PagedAttention, quantisation adds further efficiency. Some frameworks do it with very little code.
- Hardware matters. The slides give a table of formats and a table of deployment strategies.

| Format | What it is | Where it is used |
| --- | --- | --- |
| **GGUF** | A unified file format built for llama.cpp | CPU execution and Apple silicon, with partial offloading to GPUs |
| **NF4** | A 4-bit NormalFloat data type for normally distributed weights | Mainly during QLoRA parameter-efficient fine-tuning |
| **FP8** | A native 8-bit floating-point format | Modern GPUs such as NVIDIA H100 and H200 |

| Deployment strategy | How | Best for |
| --- | --- | --- |
| **Rapid testing and tuning (bitsandbytes)** | Quantises a full-precision model on the fly while loading into VRAM | Fast prototyping and QLoRA fine-tuning, with no offline preparation |
| **Production GPU serving (AWQ or GPTQ)** | Pre-quantises weights offline using calibration data | Serving, for example with vLLM |
| **Local and edge execution (GGUF)** | A single-file binary format for llama.cpp | Flexible inference across CPU RAM, Apple silicon and partial GPU offloading |

- The weight-only schemes on the slide are **GPTQ and AWQ** (W4A16). The weight-and-activation scheme is **SmoothQuant** (W8A8).

## Code you can run

First do the symmetric example for $-1.95$.

```python
alpha = 10.8
bits = 8
scale = (2 ** (bits - 1) - 1) / alpha
x = -1.95
q = round(scale * x)
back = q / scale
print("scale", round(scale, 4))
print("scaled", round(scale * x, 3), "code", q)
print("rebuilt", round(back, 4), "error", round(abs(back - x), 4))
```

**Reading the output.**

- `scale 11.7593` is $127 / 10.8$.
- `scaled -22.931 code -23`: the product is $-22.93$ and rounds to $-23$.
- `rebuilt -1.9559 error 0.0059`: back as $-1.96$ with an error of about $0.006$.

**Line by line.**

- `2 ** (bits - 1) - 1` is 127 for 8 bits: the largest positive code.

Now quantise the whole 3 by 3 matrix and read the error.

```python
import numpy as np

W = np.array([[5.47, 3.08, -7.59],
              [0.0, -1.95, -4.57],
              [10.8, 3.02, -1.92]])

alpha = np.abs(W).max()
scale = 127 / alpha
codes = np.round(scale * W).astype(int)
rebuilt = codes / scale
print("codes")
print(codes)
print("rebuilt")
print(rebuilt.round(2))
print("error")
print((W - rebuilt).round(3))
print("mean absolute error", round(float(np.abs(W - rebuilt).mean()), 4))
```

**Reading the output.**

- The codes are `64 36 -89 / 0 -23 -54 / 127 36 -23`. The largest value $10.8$ gets code $127$, as it must.
- The rebuilt matrix matches the original to about two decimals. For instance $3.08$ comes back as $3.06$.
- The largest error is $0.041$ and the mean absolute error is $0.0192$.

**Line by line.**

- `np.abs(W).max()` is $\alpha$, the highest absolute value.
- `astype(int)` stores the codes as integers. The rebuilt matrix is what the model would actually compute with.

Next the asymmetric version, with the zero point.

```python
import numpy as np

W = np.array([5.47, 3.08, -7.59, 0.0, -1.95, -4.57, 10.8, 3.02, -1.92])
beta, alpha = W.min(), W.max()
scale = 255 / (alpha - beta)
zero = round(-scale * beta) - 128
codes = np.round(scale * W + zero).astype(int)
rebuilt = (codes - zero) / scale
print("scale", round(scale, 3), "zero point", zero)
print("codes", codes.tolist())
print("rebuilt", rebuilt.round(3).tolist())
print("0.0 is stored as", codes[3], "and comes back as", rebuilt[3])
print("mean absolute error", round(float(np.abs(W - rebuilt).mean()), 4))
```

**Reading the output.**

- `scale 13.866 zero point -23`: the slide rounds the scale to 13.86 and gets the same zero point.
- The codes begin `53 20 -128 -23 -50 ...`. The smallest value $-7.59$ lands on $-128$ and the largest $10.8$ on $127$, so the whole grid is used.
- `0.0 is stored as -23`: in asymmetric mode the integer 0 does **not** mean the float 0.0. The zero point does.
- The mean absolute error is $0.0148$, below the symmetric $0.0192$ on the same numbers, because the asymmetric grid fits the data.

**Line by line.**

- `(codes - zero) / scale` undoes the shift and then the stretch.

Finally the memory saving for a 7-billion-parameter model.

```python
params = 7e9
for name, bits in (("FP32", 32), ("FP16 or BF16", 16), ("INT8", 8), ("INT4", 4)):
    print(name, bits, "bits ->", params * bits / 8 / 1e9, "GB")
```

**Reading the output.**

- 28, 14, 7 and 3.5 GB. Each halving of bits halves the weight memory.
- This counts weights only. The KV cache and activations come on top.

<Infographic
  src="/img/bits-llm-ram-s7/quant-memory.svg"
  alt="A table of weight memory for a seven billion parameter model: 28 GB in FP32, 14 GB in FP16 or BF16, 7 GB in INT8 and 3.5 GB in INT4."
  caption="Where to look: the last column halves each row. The table counts weights only."
/>

## Lab: round a vector by hand and in the browser

<BitsQuantRoundLab />

**What each control does.**

- **Play, Step, Reset**: walk through the values one by one. The last two lines under the plot show the current value.
- **Data**: the slide vector, a one-sided set (as after a ReLU) or a set with one outlier of 12.
- **Method**: symmetric (absmax) or asymmetric (zero-point).
- **Bits**: 8, 6, 4 or 3 bits per value.
- **Range kept**: the share of the full range that the grid covers. Below 100% the largest values are clipped and shown in red.
- **Show data**: a table of every value, code, rebuilt value and error.

**Try it yourself.**

1. Keep the defaults (slide vector, symmetric, 8 bits, 100%) and press Step until element 5. You get $s = 11.7593$, and $x = -1.95$ gives $s\,x = -22.932$, code $-23$, rebuilt $-1.9558$ and error $0.0058$. The mean absolute error over the seven values is $0.0137$. These are the hand numbers.
2. Choose the one-sided data and 4 bits. Symmetric uses 7 distinct codes, because the whole negative half is wasted, and has a mean absolute error of $0.1164$. Switch to asymmetric: 10 distinct codes and $0.0683$, which is 1.7 times better.
3. Choose the outlier data, symmetric, 4 bits, 100%. The step is $1.7143$ and only 4 distinct codes are used, so the mean absolute error is $0.4157$. Drop the range kept to 40%: the outlier clips to 4.8 and turns red, but the overall mean error rises to $0.8929$. With 1 outlier in 10 values, clipping costs more than it saves.

## Common mistakes

1. **Believing quantisation keeps the exact values.**
   - It feels right because the model still works.
   - Instead: every weight carries a rounding error. De-quantised values are close, not equal.
2. **Assuming 0.0 is stored as the integer 0.**
   - It feels right because symmetric mode does it.
   - Instead: in asymmetric mode 0.0 is stored as the zero point $z$.
3. **Using the absolute maximum when the data has an outlier.**
   - It feels right because absmax never clips.
   - Instead: one outlier stretches the grid and wastes codes. Calibrate on real data.
4. **Confusing PTQ and QAT.**
   - It feels right because both end in a quantised model.
   - Instead: PTQ converts after training with no retraining. QAT trains with simulated rounding noise.
5. **Counting only the weights.**
   - It feels right because weights are the bulk.
   - Instead: the KV cache and activations also take memory.

## Practice questions

:::note Added for this site

- The class gave worked numbers but no quiz. These questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> Symmetric 8-bit quantisation with $\alpha = 5.08$. What is the scale factor, and what is the code for $x = 1.27$?</summary>

- $s = 127 / 5.08 = 25$.
- Code $= \operatorname{round}(25 \times 1.27) = \operatorname{round}(31.75) = 32$.
- Rebuilt value: $32 / 25 = 1.28$. The error is $0.01$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why does asymmetric quantisation need a zero point?</summary>

- The range is not centred on 0, so the grid must be shifted.
- $z$ is the integer code that stands for 0.0.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the asymmetric parameters for $\alpha = 6$ and $\beta = -2$ with 8 bits.</summary>

- $s = 255 / (6 - (-2)) = 255 / 8 = 31.875$.
- $z = \operatorname{round}(-31.875 \times (-2)) - 128 = \operatorname{round}(63.75) - 128 = 64 - 128 = -64$.
- Check: $x = -2$ gives $31.875 \times (-2) - 64 = -127.75 \to -128$. $x = 6$ gives $191.25 - 64 = 127.25 \to 127$. The full grid is used.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> How much memory do the weights of a 13-billion-parameter model need in FP16 and in INT4?</summary>

- FP16: $13\times 10^{9} \times 2$ bytes $= 26$ GB.
- INT4: $13\times 10^{9} \times 0.5$ bytes $= 6.5$ GB.
- This leaves out the KV cache, activations and any scale factors.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why can PTQ at 4 bits lose accuracy that QAT keeps?</summary>

- PTQ rounds weights that were never trained to expect rounding. At 4 bits there are only 16 levels, so the error is large.
- QAT trains with the rounding noise in place, so the weights settle where rounding hurts least.

</details>

## Go deeper

- The slides cite a visual guide to quantisation by Maarten Grootendorst and the Hugging Face quantisation documentation. They were not re-opened for this page.

## Check yourself

- I can quantise and de-quantise $-1.95$ with the symmetric formulas and get $-23$ and $-1.96$.
- I can do the asymmetric version and get $-50$ and $-1.948$.
- I can say what calibration does and why activations need calibration data.
- I can tell PTQ from QAT.

## Where to go next

- Next: [Knowledge distillation](/docs/bits/llm-for-gen-ai/session-7-by-ram/distillation).
- Related: [LoRA and QLoRA](/docs/bits/llm-for-gen-ai/session-3/lora), where NF4 was introduced.
