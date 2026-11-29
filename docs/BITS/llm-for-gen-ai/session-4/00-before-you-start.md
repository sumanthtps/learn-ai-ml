---
id: bits-llm-s4-prereqs
title: "Before you start: attention, normalisation and the Transformer block"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/session-4/before-you-start
description: "The background ideas (matrix shapes, dot products, softmax, mean and variance, skip connections, activation curves, gates, rotations and top-k choice) that make session 4 on the Transformer block easy to follow."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in everyday words and with small numbers, what session 4 takes for granted: how matrix shapes fit together, what a dot product and a softmax do, what mean and variance mean, and why a skip connection helps training.

:::tip Before you start

- Reading time: about 25 minutes. Sessions 1 to 3 should be done first, especially [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings) and [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora).
- After this page you can multiply two matrices and predict the shape of the answer, compute a dot product and a softmax by hand, and normalise a short list of numbers.
- After this page you can say why a skip connection keeps gradients alive and what a gate does to a signal.

:::

:::note Added for this site

The background here is added to support the session. It is not class material, and it will not be examined on its own.

:::

## What the session builds on

Session 4 opens the Transformer block and looks at each part: attention, the feed-forward layer, the normalisation layers, the activation and the position signal.

```mermaid
flowchart LR
  MS["Matrix shapes"] --> AT["Attention and<br/>multi-head"]
  DP["Dot product"] --> AT
  SM["Softmax"] --> AT
  MV["Mean and<br/>variance"] --> LN["LayerNorm and<br/>RMSNorm"]
  SK["Skip connection<br/>and gradient"] --> PL["Pre-norm and<br/>post-norm"]
  LN --> PL
  AC["Activation<br/>curves"] --> GF["Gated<br/>feed-forward"]
  GT["Gate as a<br/>0 to 1 dial"] --> GF
  RT["Rotation"] --> RP["RoPE"]
  TK["Top-k choice"] --> MOE["Mixture of<br/>experts"]
  BIT["Bits and<br/>precision"] --> QL["QLoRA"]
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Matrix shapes | An $a \times b$ matrix times a $b \times c$ matrix gives $a \times c$ | General background |
| Dot product | Multiply matching numbers and add: a measure of how alike two lists are | General background |
| Softmax | Turns any list of scores into positive weights that add to 1 | [Language modelling head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length) |
| Mean, variance, z-score | Centre a list and measure its spread | General background |
| Skip connection and gradient | An add-the-input shortcut gives gradients a direct road back | General background |
| Activation curves | A bend in a curve lets a network learn non-straight patterns | General background |
| Gate | A number between 0 and 1 that scales another signal | General background |
| Rotation | Turning a point by an angle keeps its length | General background |
| Top-k choice | Pick the $k$ largest scores and ignore the rest | General background |
| Bits and precision | Fewer bits per number means less memory and a coarser value | [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora) |

## The ideas, one at a time

### 1. Matrix shapes

A matrix is a table of numbers. Its shape is rows by columns, written $r \times c$. To multiply, the inside sizes must match, and the outside sizes give the answer's shape.

$$
(a \times b)\,(b \times c) = (a \times c)
$$

In words: the columns of the left matrix must equal the rows of the right one, and those two numbers disappear.

Tiny example. A sentence of $n = 4$ tokens, each a list of $d = 3$ numbers, is a $4 \times 3$ table $X$. A weight table $W$ of shape $3 \times 2$ turns each token into 2 numbers.

$$
X W:\; (4 \times 3)(3 \times 2) = (4 \times 2)
$$

In words: the 3s match, so the product is legal, and each of the 4 tokens now has 2 numbers.

The habit to build: when you meet a new equation, write the shape under every symbol. A shape that does not fit means a mistake, and it is the fastest check there is.

### 2. Dot product

The dot product of two equal-length lists multiplies matching entries and adds them.

$$
\begin{bmatrix} 1 & 2 & 3 \end{bmatrix} \cdot \begin{bmatrix} 4 & 0 & 2 \end{bmatrix} = 1 \cdot 4 + 2 \cdot 0 + 3 \cdot 2 = 10
$$

In words: two lists that point the same way give a big dot product, and two lists at right angles give 0.

Attention uses this to ask "how well does this question match that label?". A bigger dot product means a better match.

### 3. Softmax

Softmax turns scores into weights. Take scores $2, 1, 0$.

$$
e^{2} = 7.39,\quad e^{1} = 2.72,\quad e^{0} = 1.00,\quad \text{sum} = 11.11
$$

$$
\text{weights} = \left(\tfrac{7.39}{11.11},\ \tfrac{2.72}{11.11},\ \tfrac{1.00}{11.11}\right) = (0.665,\ 0.245,\ 0.090)
$$

In words: the biggest score gets the biggest share, every weight is positive, and the weights add up to 1. A very large score squashes the others towards 0, which is why scores are scaled down first.

Masking uses this trick. A score set to $-\infty$ gives $e^{-\infty} = 0$, so that position gets weight 0 and is ignored.

### 4. Mean, variance and the z-score

For a list of numbers, the mean $\mu$ is the average and the variance $\sigma^2$ is the average squared distance from the mean. Take $(2, 4, 6)$.

$$
\mu = \frac{2 + 4 + 6}{3} = 4,\qquad \sigma^2 = \frac{(2-4)^2 + (4-4)^2 + (6-4)^2}{3} = \frac{8}{3} = 2.67
$$

The z-score recentres the list to mean 0 and spread 1.

$$
\hat{x}_i = \frac{x_i - \mu}{\sigma}
$$

In words: subtract the average, then divide by the typical distance from it. Here $\sigma = 1.63$, so $(2, 4, 6)$ becomes $(-1.22,\ 0,\ 1.22)$.

A related measure is the root mean square (RMS): square every entry, average them, then take the square root. For $(2, 4, 6)$ the squares are $4, 16, 36$, the average is $18.67$ and the RMS is $4.32$. It measures size and does not subtract the mean.

### 5. Skip connections and the gradient

Training works backwards. The gradient is the signal that says how to change each weight, and it travels from the output back through every layer. Each layer it passes through can shrink it. After many layers the signal can be almost 0, so early layers stop learning. That is the vanishing gradient.

A skip connection adds the layer's input to its output: $y = x + f(x)$. When gradients flow back, the "$x$" part passes straight through with no change, like a motorway beside a town road.

$$
\frac{\partial y}{\partial x} = 1 + \frac{\partial f}{\partial x}
$$

In words: even if the layer's own part shrinks to nearly 0, the "1" keeps the gradient alive.

### 6. Activation curves

A layer that only multiplies and adds can only draw straight lines, and stacking such layers is still a straight line. An activation function bends the line in between so the network can learn curved patterns.

- ReLU: $\max(0, x)$. Negative inputs become 0, positive inputs pass unchanged. It has a sharp corner at 0, and a neuron stuck on the negative side gets no gradient (it "dies").
- Sigmoid: $\sigma(x) = 1 / (1 + e^{-x})$. A smooth S between 0 and 1. At $x = 0$ it is 0.5.
- Smooth cousins of ReLU (GELU and SiLU) round the corner, so the gradient is smooth everywhere.

### 7. A gate is a dial between 0 and 1

A gate is a number between 0 and 1 that multiplies another number. At 0 it blocks the signal, at 1 it lets it all pass, and at 0.5 it halves it. Sigmoid is the usual gate because its output is always in $(0, 1)$.

$$
\text{output} = g \odot v,\qquad g = (0.9,\ 0.1),\ v = (10,\ 10) \;\Rightarrow\; (9,\ 1)
$$

In words: the symbol $\odot$ means multiply entry by entry, so the first value mostly passes and the second is mostly blocked.

Recurrent networks (RNN, LSTM) use gates to decide what to remember and forget. Session 4 uses the same idea inside the feed-forward layer.

### 8. Rotation

Turn the point $(1, 0)$ by 90 degrees about the origin and it lands on $(0, 1)$. In general, rotating $(x, y)$ by angle $\theta$ gives:

$$
\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}
$$

In words: the point moves round a circle, so its length does not change, only its direction.

One fact matters later: if you turn one arrow by $a$ and another by $b$, their dot product depends only on the gap $b - a$, not on $a$ and $b$ separately.

### 9. Top-k choice

"Top-2 of 8" means: look at 8 scores, keep the 2 largest, ignore the other 6. With scores $(0.1, 0.5, 0.05, 0.2, 0.05, 0.05, 0.03, 0.02)$, the top 2 are positions 2 and 4. Only those two are used, and their scores are often rescaled to add to 1.

### 10. Bits and precision

A number stored in 32 bits takes 4 bytes, in 16 bits 2 bytes, in 4 bits half a byte. A model with 7 billion weights needs $7 \times 10^9 \times 4 = 28$ GB at 32 bits and $7 \times 10^9 \times 0.5 = 3.5$ GB at 4 bits. Fewer bits means a coarser value, so the stored number is only close to the original.

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Query, key, value | A question, a label and a content, all made from one token | Token "mat" makes $q$, $k$, $v$ |
| Head | One independent attention pattern working on a slice of the vector | $h = 8$ heads of 64 numbers |
| Residual stream | The running vector each layer adds to | $x \leftarrow x + f(x)$ |
| LayerNorm | Centre and rescale one token's vector | $(2, 4, 6) \to (-1.22, 0, 1.22)$ |
| RMSNorm | Rescale one token's vector by its RMS only | $(2, 4, 6) / 4.32$ |
| Pre-norm, post-norm | Normalise before or after the sublayer | $x + f(\text{Norm}(x))$ |
| Feed-forward layer (FFN) | Two linear layers with a bend between | $d \to 4d \to d$ |
| Gated linear unit (GLU) | A feed-forward layer with a gate path | $\text{act}(xW) \odot xV$ |
| RoPE | Position by rotating queries and keys | Turn by $m\theta$ |
| Mixture of experts (MoE) | Many feed-forward layers, a few used per token | Top-2 of 8 |

## Quick self-test

<details>
<summary><strong>Q1 (Easy).</strong> A matrix $X$ is $5 \times 8$ and $W$ is $8 \times 3$. What is the shape of $XW$?</summary>

The inner sizes (8 and 8) match, so the answer is $5 \times 3$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is $(2, 1) \cdot (3, 4)$?</summary>

$2 \cdot 3 + 1 \cdot 4 = 10$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why does masking set a score to $-\infty$ before the softmax?</summary>

Because $e^{-\infty} = 0$, so that position receives weight 0 and the remaining weights still add to 1.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Normalise $(1, 3)$ with the z-score.</summary>

The mean is 2 and the variance is $((1-2)^2 + (3-2)^2)/2 = 1$, so $\sigma = 1$ and the result is $(-1, 1)$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why does $y = x + f(x)$ help a very deep network learn?</summary>

The derivative is $1 + \partial f / \partial x$. The "1" gives the gradient a direct path to early layers, so it does not vanish even when $f$ contributes almost nothing.

</details>

## Start here

Go to [QLoRA and model merging](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging), the first chapter of the session, then [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review).
