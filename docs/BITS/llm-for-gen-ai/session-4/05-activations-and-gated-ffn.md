---
id: bits-llm-s4-activations-glu
title: "Activation functions and the gated feed-forward network"
sidebar_label: "5 · Activations and gated FFN"
sidebar_position: 5
slug: /bits/llm-for-gen-ai/session-4/activations-and-gated-ffn
description: "Why modern LLMs use GELU and SiLU instead of ReLU, how a gated feed-forward layer (SwiGLU, GeGLU) adds a second path that controls the first, why the hidden width shrinks to keep parameters equal, and why attention heads learn different patterns."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 3 (LLM architecture)

**In one line.** Modern LLMs replace the sharp ReLU with the smooth GELU or SiLU, and replace the two-matrix feed-forward layer with a three-matrix gated one in which a learned gate decides, for each dimension, how much of the value passes.

:::tip Before you start

- The feed-forward layer, its two matrices and its hidden width $d_{ff}$ ([Layer norm and feed-forward](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward)).
- Multi-head attention and why the model dimension is split among heads ([Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review)).
- What a gate does in a recurrent network (a number between 0 and 1 that scales another signal).

Reading time: about 35 minutes. After this chapter you can:

- write the GELU and SiLU formulas, say why both avoid the "dying ReLU" problem and which models use which;
- draw a plain and a gated feed-forward layer, name the three matrices and say what the gate does;
- show with arithmetic why the gated layer needs a narrower $d_{ff}$ to keep the parameter count equal.

:::

## In 30 seconds

Think of a water tap. A ReLU is a tap with a sharp corner: closed for every negative reading, then fully proportional. GELU and SiLU round the corner, so the flow changes smoothly. A gated layer goes one step further. It has two taps in a row: one tap (the gate) decides how far the second tap (the value) opens, separately for each of thousands of pipes. The cost is a third weight matrix, so the designers make each pipe set narrower to keep the total number of weights the same.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Activation function | A non-linear function applied to each number after a linear layer | $\max(0, x)$ |
| ReLU | Rectified linear unit: zero for negatives, the number itself for positives | ReLU(-2) = 0 |
| Dying ReLU | A ReLU unit whose input is always negative, so its output and gradient stay zero | A unit stuck at 0 forever |
| GELU | Gaussian error linear unit: $x$ times the chance that a standard Gaussian is below $x$ | GELU(1) = 0.8413 |
| SiLU / Swish | $x$ times the sigmoid of $x$; a cheaper cousin of GELU | SiLU(1) = 0.7311 |
| Gate | A path whose output scales another path | A number in $[0, 1]$ per dimension |
| GLU | Gated linear unit: gate path times value path | $\text{act}(xW) \odot xV$ |
| SwiGLU / GeGLU | A GLU whose gate uses SiLU (Swish) or GELU | Llama uses SwiGLU, Gemma uses GeGLU |
| $d_{ff}$ | The hidden width of the feed-forward layer | 2048 in the original Transformer |

## Big picture

Position encoding comes first in the usual list, but RoPE (rotary position embedding) and mixture of experts are covered in the next chapter, so this chapter starts at the activation functions. The two changes of the day sit inside the feed-forward layer.

```mermaid
flowchart LR
  A["Original FFN<br/>linear, ReLU, linear"] --> B["Smoother activation<br/>GELU or SiLU"]
  B --> C["Gated FFN<br/>SwiGLU or GeGLU"]
  C --> D["Narrower d_ff<br/>same parameter count"]
  C --> E["Heads question<br/>why different patterns"]
```

<Infographic
  src="/img/bits-llm/s4-s29-1.png"
  alt="Curves of ReLU, GELU and Swish between minus 5 and 5. ReLU is zero for negative x and a straight line for positive x with a sharp corner at zero. GELU and Swish follow the same line but round the corner and dip slightly below zero for negative x."
  caption="Look at x = 0: ReLU turns with a sharp corner, GELU and Swish round it and dip a little below zero first"
/>

## The idea in plain words

An activation function is the part of a layer that is not a matrix multiplication. Without it, two linear layers in a row collapse into one linear layer, because a product of matrices is a matrix. The activation breaks that, so the model can learn curved relationships.

There is little new to learn about activation functions. ReLU is already familiar. What changed is which function sits inside a Transformer, and what surrounds it.

## Activation functions in modern LLMs

The points in order, each followed by its explanation:

- **ReLU is $\max(0, x)$, and its graph changes sharply at 0.**
  - A unit with a negative input outputs exactly 0 and passes a gradient of exactly 0. If its input stays negative for every training example, the unit never updates again. That is the dying ReLU problem.
- **Rather than the sharp change, there are leaky ReLU and other ReLU variants.**
  - Leaky ReLU keeps a small slope for negative inputs, so the gradient never reaches exactly zero.
- **In Transformers, the function you see most is GELU, and the Swish function (also written SiLU).**
  - GELU and Swish differ from ReLU, and from each other, in how sharp or smooth the change near zero is. GELU is smoother.
- **GELU multiplies the input $x$ by $\Phi(x)$, the standard Gaussian cumulative distribution function (CDF).**
  - The CDF gives the probability that a standard Gaussian number falls below $x$, so it is a number between 0 and 1.

$$
\text{GELU}(x) = x \, \Phi(x) = \frac{x}{2}\left(1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right)
$$

In words: GELU weights each input by how likely it is to be "large", instead of cutting it off at zero.

- **GELU is more smooth, but more complicated to compute.**
- **GPT-2, GPT-3 and Gemma use GELU.** There is no dying ReLU problem, and the gradients are smooth everywhere. BERT belongs on this list too.
- **A slight variation uses the sigmoid $\sigma(x)$ instead of $\Phi(x)$. That is the Swish or SiLU function.**
  - It is a little less smooth than GELU, but it is a practical choice from the engineering side: it is faster and cheaper to compute.

$$
\text{SiLU}(x) = x \, \sigma(x) = \frac{x}{1 + e^{-x}}
$$

In words: SiLU multiplies the input by a smooth number between 0 and 1 that grows with the input.

- **Llama and the other recent models use the Swish function.** This covers Llama, Qwen, DeepSeek, Mistral, GPT-OSS and Sarvam, and the choice is mostly an engineering preference rather than a dramatic modelling difference.
- **The formulas are shown for understanding only.** The full mathematics of these functions is not needed here.

```mermaid
flowchart TD
  R["ReLU<br/>sharp corner at 0<br/>can die"] --> G["GELU<br/>x times Gaussian CDF<br/>smooth, costlier"]
  R --> S["SiLU or Swish<br/>x times sigmoid<br/>smooth, cheaper"]
  G --> M1["BERT, GPT-2, GPT-3, Gemma"]
  S --> M2["Llama, Qwen, DeepSeek, Mistral, GPT-OSS, Sarvam"]
```

:::note Correction
Swish is "input times sigmoid of the input", written $x \cdot \sigma(x)$. Do not confuse SiLU with SELU, a different function (scaled exponential linear unit) that is not used here.
:::

### Worked example: three activations by hand

Take $x = 1$. We need three numbers.

$$
\begin{aligned}
\text{ReLU}(1) &= \max(0, 1) = 1 \\
\text{SiLU}(1) &= 1 \cdot \sigma(1) = \frac{1}{1 + e^{-1}} = \frac{1}{1.3679} = 0.7311 \\
\text{GELU}(1) &= 1 \cdot \Phi(1) = 0.8413
\end{aligned}
$$

In words: for a positive input all three pass most of it, and GELU and SiLU pass a little less than ReLU. For $x = -1$ ReLU gives exactly 0, but GELU gives $-0.1587$ and SiLU gives $-0.2689$. That small negative dip is the rounded corner in the figure above.

## The feed-forward layer, recalled

First recall the layer: a linear layer one, a linear layer two, and an activation function in between.

- **The original Transformer used ReLU in the feed-forward layer.**
- **Later models such as BERT shifted to the SiLU or GELU version.** The idea is the same: only the activation changes.
- **Today, instead of this feed-forward network, the gated feed-forward network is used.**

In symbols, with $x \in \mathbb{R}^{d}$, $W_1 \in \mathbb{R}^{d \times d_{ff}}$ and $W_2 \in \mathbb{R}^{d_{ff} \times d}$:

$$
\text{FFN}(x) = \text{act}(x W_1)\, W_2
$$

In words: widen the vector from $d$ to $d_{ff}$, apply the activation to each number, then narrow back to $d$.

## The gated feed-forward network

Compare the plain and the gated diagram side by side first. The new layer has a name:

- **It is known as a gated linear unit (GLU).**
- **SwiGLU is a gated linear unit with the Swish function. GeGLU is a gated linear unit with the GELU function.** That is the whole difference between the two names.

A first reading of the gated diagram is that the "value" is not passed through the activation. That is right, but the letter needs care:

- **The letter $V$ here is not the attention value.** There is no query, key and value in this layer. $V$ is only a symbol for another set of weights, and those papers happened to choose that letter.

The gated layer, step by step:

- **The input $x$ goes through $W_1$, as in the original design, and then through the non-linear activation. This path acts like a gate.**
- **The input also goes, directly, through another set of weights $V$.** This path is a simple linear layer: $x$ times $V$, with no non-linear activation.
- **The two paths are multiplied together element by element.** How much of the $V$ path passes ahead is controlled by the gate.
- **A final linear layer $W_2$ follows.**

$$
\text{FFN}_{\text{gated}}(x) = \big(\text{act}(x W_1) \odot x V\big)\, W_2
$$

In words: compute a gate and a value from the same input, multiply them number by number, then project back down. The symbol $\odot$ means element-wise multiplication.

```mermaid
flowchart TD
  X["x"] --> W1["x W1"]
  X --> V["x V (value, linear)"]
  W1 --> ACT["SiLU or GELU<br/>this is the gate"]
  ACT --> M["multiply element by element"]
  V --> M
  M --> W2["W2"]
  W2 --> O["output"]
```

### What the gate is for

What is the role of a gate? Recall the recurrent network (RNN): there a gate either forgets something or controls an input.

- **Dimension by dimension, the gate controls how much input passes through.** The $V$ path is ungated, a plain linear product. The gate path says how much of it goes ahead.
- **The original feed-forward layer is one path.** Its activation is a fixed, per-value filter: the same function applied to each number in the same way.
- **The gated layer has two paths.** One is the gate path, which controls the value path. The $V$ path carries the original content of the token.
- **Across the feature dimension, that is across the hidden vector, the gate decides how much of each number is passed.** The gate is a SiLU gate or a GELU gate, not a ReLU gate.
- **The gate has learnable parameters, so it learns, for each hidden dimension, how much of the value passes.**
- **This is per-dimension feature selection.** Feature selection is implicitly built into the gated layer.
- **This gated feed-forward network is what practically all LLMs use today.** By model: SwiGLU in Llama, Qwen, Mistral, GPT-OSS and DeepSeek (in every expert of its mixture of experts), and GeGLU in Gemma.

### Worked example: one gated forward pass by hand

Let $x = (1, -2, 0.5)$ and a hidden width of 4. The gate weights, value weights and output weights are

$$
W_1 = \begin{bmatrix} 1 & 0 & -1 & 2 \\ 0.5 & 1 & 0 & -1 \\ 0 & -1 & 1 & 0.5 \end{bmatrix},\quad
V = \begin{bmatrix} 2 & 1 & 0 & 1 \\ 0 & 1 & 1 & 1 \\ 1 & 0 & 1 & 2 \end{bmatrix},\quad
W_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 0.5 & -0.5 \end{bmatrix}
$$

Step 1, the gate input. Each entry is a row of $x$ times a column of $W_1$:

$$
xW_1 = (1 - 1 + 0,\; 0 - 2 - 0.5,\; -1 + 0 + 0.5,\; 2 + 2 + 0.25) = (0,\, -2.5,\, -0.5,\, 4.25)
$$

Step 2, the SiLU gate. $\text{SiLU}(0) = 0$, $\text{SiLU}(-2.5) = -0.1896$, $\text{SiLU}(-0.5) = -0.1888$ and $\text{SiLU}(4.25) = 4.1902$.

Step 3, the value path: $xV = (2 + 0 + 0.5,\; 1 - 2 + 0,\; 0 - 2 + 0.5,\; 1 - 2 + 1) = (2.5, -1, -1.5, 0)$.

Step 4, multiply element by element:

$$
(0,\, -0.1896,\, -0.1888,\, 4.1902) \odot (2.5,\, -1,\, -1.5,\, 0) = (0,\, 0.1896,\, 0.2832,\, 0)
$$

Step 5, project with $W_2$: the output is $(0.2832,\; 0.1896 + 0.2832) = (0.2832,\, 0.4728)$.

In words: the first dimension was shut by the gate (gate 0), the fourth was wide open (gate 4.19) but the value there was 0, so nothing passed. Only the dimensions where gate and value are both non-zero contribute. A plain FFN on the same numbers has no such control, and gives $(1.9063,\, -2.4735)$.

## Three matrices instead of two

- **Rather than two matrices, there are now three: $W_1$, $V$ and $W_2$.**
- **The dimensions change.** The exact numbers differ for each model: pick up one model and read its configuration. The plain layer is as $d \to 4d \to d$ and says the value path is called `up_proj`, the gate path `gate_proj` and the last layer `down_proj`.
- **The number of parameters should not grow just because a gate was added.** In the non-gated layer the hidden width is $d_{ff}$. In the gated layer the hidden width is smaller, so the total stays equal.
- **That is why the feed-forward width is shrunk.** The size differs from model to model, so no single number applies.

### Question: how do the parameters stay the same?

It is a design choice, and a counting argument shows it:

- **A plain layer has $W_1$ and $W_2$, each of size $d \times d_{ff}$.** Counting the parameters gives $2 \, d \, d_{ff}$.
- **Adding a third matrix with the same $d_{ff}$ would add parameters.** The goal is to keep the count fixed.
- **Only $d_{ff}$ can be reduced.** The model dimension $d$ cannot change, because it is shared by every layer and by the residual stream. So the hidden width is the only free dimension. With $d_{ff} = 2048$ in the plain case, the gated case uses a smaller value.
- **The three matrices are all learnable.** The learnable parameters are not being reduced. The total count is being held fixed.

With a gated width $d_{ff}'$ the count must satisfy

$$
2\, d\, d_{ff} = 3\, d\, d_{ff}' \quad\Longrightarrow\quad d_{ff}' = \tfrac{2}{3}\, d_{ff}
$$

In words: three matrices of width two-thirds cost the same as two matrices of full width. For $d = 512$ and $d_{ff} = 2048$ this gives $d_{ff}' \approx 1365$, and the counts are $2 \cdot 512 \cdot 2048 = 2{,}097{,}152$ against $3 \cdot 512 \cdot 1365 = 2{,}096{,}640$.

:::note Added for this site
The rule $d_{ff}' = \tfrac{2}{3} d_{ff}$ is the arithmetic that keeps the counts equal, and it follows directly from the counting argument above. Real models round the width to a hardware-friendly number, so their configurations differ slightly from it.
:::

### Question: a plain FFN also has a SiLU or GELU, so is that not a gate too?

A reader would ask: if the gate is GELU or SiLU, then the same function is present in the regular layer, so is it not a gate there as well? The answer:

- **In the plain layer it does not act like a gate.** It acts as a non-linear transformation of the input.
- **The function is the same, but its job is different.** Recall the RNN: the same sigmoid can be an activation, or it can be a gate.
- **In the plain layer everything is processed and passed on.** The result controls nothing else.
- **In the gated layer the processed value controls the other path.** That is why it is called a gate.

Do the dimensions of $W$ change because the layer is split into paths? Yes: the width is segregated across the paths. The dimension numbers are not worked out here, since they become complex and change for every model. The vanilla Transformer is the reference, and anyone interested can open a model configuration and read it.

:::tip What is examined
The intuition to carry away: a gated feed-forward layer has two paths, a gate path that learns per dimension how much of a value path passes, and it uses three matrices with a narrower $d_{ff}$ so that the parameter count stays equal. The exam has no numerical questions on these topics (see the end of this chapter).
:::

## Why different heads learn different patterns

A reader returning to multi-head attention might say: the original paper has several heads, parallelism is one benefit, and each head sees a different slice of the 64 numbers. How does each head end up learning a different pattern? A toy example gives the intuition. The earlier chapter [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review) has the shapes, and this section has the intuition.

- **Take four words: king, queen, apple and orange.** Represent each with a vector of four dimensions, to keep it simple.
- **Give each dimension a meaning.** The first dimension is "living thing", the second "male", the third "food", the fourth "object".
- **King has a high number in "living thing", queen too. Apple is harder to call, and a lower number is fine.** The point is the visualisation.
- **For "food", king and queen have a low number and apple and orange have a high number.**
- **Real embeddings have many more dimensions.** In the original model that is 512. Each dimension stands for a different characteristic of language: king is a word that names a living being, apple is a word that names food.

| Word | Living thing | Male | Food | Object |
| --- | --- | --- | --- | --- |
| king | high | high | low | low |
| queen | high | low | low | low |
| apple | low or mid | low | high | low |
| orange | low or mid | low | high | low |

The qualitative values are a teaching picture and not measured numbers.

Now divide the dimensions among heads:

- **Splitting 512 dimensions into $64 \times 8$ means each head receives a 64-number part of the input.** In the four-dimension example, take four heads, with one dimension going to each head.
- **Then the first head can learn to identify living beings, the second gender, the third food and the fourth whether it is an object.**
- **The projection matrices are learned.** During training, the head learns what it sees.
- **For the word king: the first head's output is high (living), the second head's output is high (male), the third and fourth are low.**
- **The maximum intuition: every head learns different characteristics of the language.**

```mermaid
flowchart LR
  K["king<br/>4 numbers"] --> H1["Head 1<br/>living thing"]
  K --> H2["Head 2<br/>male"]
  K --> H3["Head 3<br/>food"]
  K --> H4["Head 4<br/>object"]
  H1 --> C["concatenate<br/>and project with W_O"]
  H2 --> C
  H3 --> C
  H4 --> C
```

:::note Correction
The four-way split by named property is a teaching picture. In a trained model the heads are not labelled by humans, and a head usually does not receive one clean property. Each head has its own learned projection matrices, so it reads a learned mixture of the whole vector, and what each head ends up specialising in comes from training. The picture is right about the main point: different heads can attend to different patterns because they have different learned projections.
:::

Where do these embeddings come from: from the token embedding of the tokeniser? The answer:

- **The input of the first layer is the token embedding.** For the second layer the input is the output of the first layer, and so on.
- **The token embedding is transformed by every layer.** When the vector reaches a multi-head layer it is divided among the heads, and each head learns some aspect.
- **Context comes after a whole sentence is read.** Take the word bank: the same word has different meanings, and the context from the other words decides which.

### Worked example: head sizes

If $d = 512$ and there are $h = 8$ heads, each head gets $d_k = 512 / 8 = 64$ numbers. Four heads in the toy example would each get 1 of the 4 numbers. Both are the same operation: divide $d$ by $h$.

## What remains of the course, and the exam

Two topics remain: mixture of experts and RoPE (rotary position embedding). They are best read from the slides and revised. This is the most difficult part of the course because it covers architecture, and mathematical detail is kept as small as possible. Those topics are taught in session 5: [mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts) and [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope).

:::tip What is examined
Can the exam have numericals on these topics? No. Sample papers and past papers are available, and the session-8 slides, which are a revision, too. Read them before session 8 so that questions in that session can be focused.
:::

## Code you can run

The blocks use numpy 2.5.5 on CPU, with no downloads, and ran on 2026-11-21. Each takes under a second.

First, the three activations at a few points, and the slope at 0. This shows the sharp corner of ReLU, and the dying-unit effect for negative inputs.

```python
import numpy as np
from math import erf, sqrt, exp

def relu(x):
    return max(0.0, x)

def gelu(x):
    return x * 0.5 * (1 + erf(x / sqrt(2)))

def silu(x):
    return x / (1 + exp(-x))

print("x      ReLU     GELU     SiLU")
for x in [-3, -1, -0.5, 0, 0.5, 1, 3]:
    print(f"{x:>4}  {relu(x):7.4f}  {gelu(x):7.4f}  {silu(x):7.4f}")

h = 1e-6
for name, f in [("ReLU", relu), ("GELU", gelu), ("SiLU", silu)]:
    left = (f(0) - f(-h)) / h
    right = (f(h) - f(0)) / h
    print(f"{name}: slope just left of 0 = {left:.4f}, just right of 0 = {right:.4f}")

for x in [-6, -3, -1]:
    left = (relu(x) - relu(x - h)) / h
    print(f"ReLU slope at {x}: {left:.1f}   GELU slope at {x}: {(gelu(x+h)-gelu(x-h))/(2*h):.5f}   SiLU slope at {x}: {(silu(x+h)-silu(x-h))/(2*h):.5f}")
```

Output:

```text
x      ReLU     GELU     SiLU
  -3   0.0000  -0.0040  -0.1423
  -1   0.0000  -0.1587  -0.2689
-0.5   0.0000  -0.1543  -0.1888
   0   0.0000   0.0000   0.0000
 0.5   0.5000   0.3457   0.3112
   1   1.0000   0.8413   0.7311
   3   3.0000   2.9960   2.8577
ReLU: slope just left of 0 = 0.0000, just right of 0 = 1.0000
GELU: slope just left of 0 = 0.5000, just right of 0 = 0.5000
SiLU: slope just left of 0 = 0.5000, just right of 0 = 0.5000
ReLU slope at -6: 0.0   GELU slope at -6: -0.00000   SiLU slope at -6: -0.01233
ReLU slope at -3: 0.0   GELU slope at -3: -0.01195   SiLU slope at -3: -0.08810
ReLU slope at -1: 0.0   GELU slope at -1: -0.08332   SiLU slope at -1: 0.07233
```

**Reading the output.** The hand values hold: at $x = 1$ GELU is 0.8413 and SiLU is 0.7311. ReLU has two different slopes at 0 (0 on the left, 1 on the right), so its gradient at 0 is not defined. GELU and SiLU both have slope 0.5 on both sides, which is the "smooth gradients everywhere" claim. The surprise is on the negative side. ReLU has slope exactly 0 at $-1$, $-3$ and $-6$, so a unit living there cannot learn. GELU and SiLU keep a small non-zero slope at $-1$ and $-3$, but GELU's slope is already $-0.00000$ at $-6$, so a very negative input still gets almost no gradient. Smooth does not mean immune: the dying problem is reduced, not removed. Also, SiLU at $-1$ has a positive slope (0.07233) while GELU's is negative, because SiLU's dip bottoms out further left. Large errors here, such as a ReLU slope that is not 0 or 1, would point to a bug in the function.

**Line by line.**

- `erf` is the error function. $\Phi(x) = \tfrac{1}{2}(1 + \operatorname{erf}(x / \sqrt{2}))$ is how the Gaussian CDF is built from it.
- `(f(0) - f(-h)) / h` is the slope just left of 0, and `(f(h) - f(0)) / h` the slope just right of 0, with a tiny step $h$.
- The last loop uses a centred difference for GELU and SiLU, which is more accurate for smooth curves, and a one-sided one for ReLU.

Second, the parameter count of a plain and a gated layer, for the original size and for a larger one.

```python
for d in [512, 4096]:
    dff = 4 * d
    plain = 2 * d * dff
    dff_gated = round(dff * 2 / 3)
    gated = 3 * d * dff_gated
    same_width = 3 * d * dff
    print(f"d = {d}, d_ff = 4d = {dff}")
    print(f"  plain 2 x d x d_ff            = {plain:,}")
    print(f"  gated, d_ff' = {dff_gated:>5}        = {gated:,}")
    print(f"  gap                           = {plain - gated:,} ({(plain - gated) / plain:.4%} of plain)")
    print(f"  gated, d_ff kept at {dff:>5}   = {same_width:,} ({same_width / plain:.2f} x plain)")
```

Output:

```text
d = 512, d_ff = 4d = 2048
  plain 2 x d x d_ff            = 2,097,152
  gated, d_ff' =  1365        = 2,096,640
  gap                           = 512 (0.0244% of plain)
  gated, d_ff kept at  2048   = 3,145,728 (1.50 x plain)
d = 4096, d_ff = 4d = 16384
  plain 2 x d x d_ff            = 134,217,728
  gated, d_ff' = 10923        = 134,221,824
  gap                           = -4,096 (-0.0031% of plain)
  gated, d_ff kept at 16384   = 201,326,592 (1.50 x plain)
```

**Reading the output.** With the width cut to two-thirds, the counts match to within 0.03%: 2,097,152 against 2,096,640 for $d = 512$. Without the cut the gated layer would be exactly 1.50 times larger, which is the cost the narrower $d_{ff}$ avoids. The small gap comes from rounding $d_{ff}'$ to a whole number. For $d = 4096$ the rounded width 10,923 makes the gated layer 4,096 numbers larger than the plain one, so the "gap" is negative. A gap of a few thousand in 134 million is negligible, but a gap of 50% would mean the width was not reduced.

**Line by line.**

- `round(dff * 2 / 3)` applies $d_{ff}' = \tfrac{2}{3} d_{ff}$ and rounds to a whole width.
- `3 * d * dff_gated` counts $W_1$, $V$ and $W_2$, each $d \times d_{ff}'$.
- The `same_width` line keeps the old width, to show the 1.5 times growth.

Third, the SwiGLU forward pass of the worked example, to check the hand numbers.

```python
import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

x = np.array([1.0, -2.0, 0.5])
W = np.array([[1.0, 0.0, -1.0, 2.0],
              [0.5, 1.0, 0.0, -1.0],
              [0.0, -1.0, 1.0, 0.5]])
V = np.array([[2.0, 1.0, 0.0, 1.0],
              [0.0, 1.0, 1.0, 1.0],
              [1.0, 0.0, 1.0, 2.0]])
W2 = np.array([[1.0, 0.0],
               [0.0, 1.0],
               [1.0, 1.0],
               [0.5, -0.5]])

gate_pre = x @ W
gate = silu(gate_pre)
value = x @ V
mixed = gate * value
out = mixed @ W2
print("x W        :", np.round(gate_pre, 4))
print("gate silu  :", np.round(gate, 4))
print("value x V  :", np.round(value, 4))
print("gate * val :", np.round(mixed, 4))
print("output     :", np.round(out, 4))

plain = silu(gate_pre) @ W2
print("plain FFN  :", np.round(plain, 4))
```

Output:

```text
x W        : [ 0.   -2.5  -0.5   4.25]
gate silu  : [ 0.     -0.1896 -0.1888  4.1902]
value x V  : [ 2.5 -1.  -1.5  0. ]
gate * val : [0.     0.1896 0.2832 0.    ]
output     : [0.2832 0.4728]
plain FFN  : [ 1.9063 -2.4735]
```

**Reading the output.** Every line equals a step of the hand example. The gate is 0 in dimension 1, and the value is 0 in dimension 4, so those two dimensions contribute nothing, which is the "both must be non-zero" reading. The plain layer, using the same weights for its single path, gives a different answer, $(1.9063, -2.4735)$, because there is nothing multiplying the activated numbers by a second set of numbers. If the gated output equalled the plain output, the second path would be missing.

**Line by line.**

- `x @ W` is the gate input and `x @ V` the value; both read the same $x$.
- `gate * value` is the element-wise product, the $\odot$ of the formula, not a matrix product.
- `silu(gate_pre) @ W2` is the plain layer: activation, then $W_2$, with no value path.

## Common mistakes

1. **Reading $V$ as the attention value.** It feels right because the letter matches, and the diagram also has a "value" label. In the gated layer $V$ is just another weight matrix, and it has nothing to do with queries and keys. Read it as the up-projection.
2. **Saying a gated layer has more parameters.** Three matrices sound like 50% more. The width is cut to two-thirds, so the total stays about the same. Compare with the same width only if you want the 1.5 times figure.
3. **Calling the activation in a plain layer a gate.** The same SiLU appears in both, so it feels like the same thing. In the plain layer nothing else depends on it. A gate is defined by what it controls.
4. **Thinking smooth activations remove dying units completely.** GELU and SiLU keep a gradient near 0, but far on the negative side the gradient is almost zero for both. The printed slope of GELU at $-6$ is zero to five decimals.
5. **Treating the king and queen split as how real heads work.** It is a picture. Real heads read learned mixtures, and the labels are not assigned by anyone.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which function is $x \cdot \sigma(x)$, and why do many models prefer it to GELU?</summary>

It is SiLU, also called Swish. It has almost the same curve as GELU but uses the sigmoid instead of the Gaussian CDF, so it is cheaper and faster to compute. It is a practical engineering choice.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What are the three matrices of a gated feed-forward layer, and which one carries the activation?</summary>

$W_1$ (the gate, with the activation after it), $V$ (the value, linear only) and $W_2$ (the output projection). The activation sits on the $W_1$ path.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A plain layer has $d = 512$ and $d_{ff} = 2048$. What hidden width does a gated layer need to keep the same number of parameters?</summary>

The plain count is $2 \cdot 512 \cdot 2048 = 2{,}097{,}152$. Setting $3 \cdot 512 \cdot d_{ff}' = 2{,}097{,}152$ gives $d_{ff}' = 1365.3$, so about 1365 (the printed count is 2,096,640). Only $d_{ff}$ can change, because $d$ is shared by every layer.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why is SiLU in a plain feed-forward layer not a gate, while SiLU in SwiGLU is?</summary>

A gate is defined by what it controls. In the plain layer the activated numbers go straight to $W_2$. In SwiGLU the activated numbers multiply a second path element by element, so they decide how much of that path passes.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> The printed slope of GELU at $x = -6$ is zero to five decimals. Does that mean GELU has the dying ReLU problem?</summary>

Not in the same way. A ReLU unit has slope exactly 0 on the whole negative side, so it can never recover. GELU has a small non-zero slope on most of the negative side (about $-0.012$ at $-3$), and the slope is nonzero for inputs near zero. For extreme negative inputs the gradient is tiny, so the problem is reduced and not removed.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> In the toy example, one head learns "male" for the king vector. Why is that not literally what a trained head does?</summary>

Each head has learned projection matrices, so it reads a mixture of all input dimensions, not one dimension. What it specialises in is decided by training, and humans do not assign it. The toy example only shows why having several different projections lets heads capture different patterns.

</details>

## Go deeper

Sources for this chapter, titles only:

- Hands-On Large Language Models, Jay Alammar and Maarten Grootendorst, Chapter 3.
- Gaussian Error Linear Units (GELUs).
- Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning.
- GLU Variants Improve Transformer.
- The big LLM architecture comparison, and the LLMs-from-scratch chapter 4, by Sebastian Raschka.

## Check yourself

- I can write GELU and SiLU and say which is cheaper to compute.
- I can explain the dying ReLU problem and why smoother functions reduce it.
- I can draw a gated feed-forward layer and name what $V$ is and is not.
- I can compute the hidden width that keeps a gated layer's parameter count equal to a plain one.
- I can explain with the king, queen, apple and orange example why different heads can learn different patterns.

## Where to go next

Previous: [Layer norm and feed-forward](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward) set up the plain feed-forward layer, and [RMS norm and norm placement](/docs/bits/llm-for-gen-ai/session-4/rms-norm-and-norm-placement) the normalisation around it. Next: [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope) and [mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts) in session 5, where every expert is a gated feed-forward layer like the one in this chapter.
