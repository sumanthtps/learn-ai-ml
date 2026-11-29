---
id: bits-llm-s4-layernorm-ffn
title: "Layer normalisation and the feed-forward layer"
sidebar_label: "3 · LayerNorm and FFN"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward
description: "Why every Transformer layer normalises each token's hidden vector, how the z-score with gamma and beta works on a six-number example, what the feed-forward layer adds that attention cannot, why it holds twice the parameters of attention, and the four places where modern LLMs improved on the original design."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 3 (LLM architecture)

**In one line.** Layer normalisation keeps every token's hidden vector at a steady scale (mean 0, variance 1, then a learnable stretch and shift), and the feed-forward layer is the two-layer neural network where each token's features are turned into learned patterns, which is why it holds most of a Transformer's weights.

:::tip Before you start

- Attention, queries, keys, values and the shapes $n \times d$ and $d \times d_k$ ([Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review)).
- Mean, variance and the z-score from basic statistics.
- A two-layer neural network (multi-layer perceptron): input, hidden layer, output.

Reading time: about 40 minutes. After this chapter you can:

- normalise a token vector by hand and say what $\gamma$ and $\beta$ do;
- explain what attention does, what the feed-forward layer does, and why the second needs a non-linearity;
- compute $4d^2$ against $8d^2$ for any model width and say which layer to quantise first.

:::

## In 30 seconds

Think of a class where one student shouts at 90 decibels and another whispers at 10. If you want to compare what they say, you first turn both to the same volume. Layer normalisation does this to each token's list of numbers after every layer, so no number drowns the others. After attention has gathered context, the feed-forward layer is the part that actually learns: it is the same small neural network you know from deep learning, run on every token. Attention is the meeting where tokens exchange information; the feed-forward layer is each token thinking alone about what it heard.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Hidden vector | The list of $d$ numbers that represents one token inside the model | 6 numbers in the figure, 512 in the original Transformer |
| Z-score | Subtract the mean, divide by the standard deviation | $(2,4,6,8)$ becomes $(-1.34,-0.45,0.45,1.34)$ |
| Layer normalisation | A z-score taken across the $d$ numbers of one token | Mean 0, variance 1 for that token |
| $\gamma$, $\beta$ | Learnable scale and shift applied after the z-score | $\gamma = 2$ doubles the spread |
| Feed-forward network (FFN) | Two linear layers with a non-linearity between them, applied to each token | $d \to d_{ff} \to d$ |
| $d_{ff}$ | The width of the hidden layer inside the FFN | 2048 in the original Transformer |
| Non-linearity | A bend, such as ReLU, that lets a network learn curved patterns | $\max(0, x)$ |
| Residual (skip) connection | A line that carries the layer's input around the layer and adds it to the output | The "add" in "add and norm" |

## Big picture

<Infographic
  src="/img/bits-llm/s4-s12-2.png"
  alt="The original Transformer: an encoder stack on the left and a decoder stack on the right, each layer made of a multi-head attention box, a feed-forward box and an add and norm box after each, with positional encoding added to the input embedding"
  caption="Find the two rows of 'Add and Norm' in each stack: one after attention, one after the feed-forward box. This chapter explains those two kinds of box."
/>

```mermaid
flowchart TB
  T["Token vectors<br/>one row per token"] --> ATT["Attention sublayer<br/>mixes information across tokens"]
  ATT --> AN1["Add and norm"]
  AN1 --> FF["Feed-forward sublayer<br/>learns patterns, token by token"]
  FF --> AN2["Add and norm"]
  AN2 --> OUT["Token vectors again<br/>same shape, richer content"]
```

## The idea in plain words

A token's hidden vector is a list of $d$ numbers. After a few layers some numbers can become huge and others tiny. Training then becomes unstable, because the next layer is dominated by the huge ones. The cure is an old trick from machine learning: put all numbers on a common scale. Layer normalisation does it for each token separately, after every sublayer.

The feed-forward layer answers a different question. Attention only mixes token vectors by weighted averages, so on its own it cannot learn a curved decision. The feed-forward layer is a small neural network with a bend in the middle, and it is where that learning happens.

## Worked example, step by step

Take one token with $d = 4$ numbers: $a = (2, 4, 6, 8)$.

1. Mean over the four numbers:

$$
\mu = \frac{2 + 4 + 6 + 8}{4} = 5
$$

2. Distances from the mean: $-3, -1, 1, 3$.

3. Variance, the average squared distance:

$$
\sigma^2 = \frac{(-3)^2 + (-1)^2 + 1^2 + 3^2}{4} = \frac{9 + 1 + 1 + 9}{4} = 5
$$

4. Standard deviation: $\sigma = \sqrt{5} \approx 2.236$.

5. Divide each distance by $\sigma$:

$$
\bar a = \left(\frac{-3}{2.236}, \frac{-1}{2.236}, \frac{1}{2.236}, \frac{3}{2.236}\right) = (-1.342, -0.447, 0.447, 1.342)
$$

6. The new mean is $0$ and the new variance is $1$.

7. Now let $\gamma = 2$ and $\beta = 1$ for every position. The output is $\gamma \bar a + \beta$:

$$
2 \times (-1.342) + 1 = -1.684, \quad 2 \times (-0.447) + 1 = 0.106, \quad 2 \times 0.447 + 1 = 1.894, \quad 2 \times 1.342 + 1 = 3.684
$$

In words: the z-score squeezes the vector to a standard shape, and $\gamma$ and $\beta$ let the model move it back to whatever scale it prefers.

Now the feed-forward sizes, for the original Transformer with $d = 512$ and $d_{ff} = 2048$:

8. Attention has four $d \times d$ matrices, so $4d^2 = 4 \times 512^2 = 1{,}048{,}576$ weights.
9. The FFN has $W_1$ of size $512 \times 2048$ and $W_2$ of size $2048 \times 512$, so $2 \times 512 \times 2048 = 2{,}097{,}152$ weights, twice as many.

## Why do we apply layer normalisation?

- Look at the "Add and Norm" box after the attention layer. Why is it there?
- Several first guesses are common. They are worth meeting because each is a wrong turn many readers take:
  - "To penalise large weights and regularise." No. Layer normalisation does not penalise weights. We do not want to control the weights that are learned automatically, because if we penalise them learning would be hampered.
  - "To overcome overfitting." No, for the same reason: it is not a regulariser.
  - "To convert the output back to 0 to 1." Not exactly. The target is mean 0 and variance 1, not the range 0 to 1.
  - "To normalise the output of masked self-attention." Yes, that is the right place to look.
- Start from what is being normalised. The output of masked self-attention is, for every token, a context-aware representation of that token. So we are only normalising the token's hidden vector.
- Why do it? It is the standard machine learning idea: whenever numbers sit in different ranges, normalise them.
  - Min-max normalisation maps numbers into a fixed range.
  - Standard normalisation, the z-score, makes the mean zero and the variance one.
- The twist here is the direction. We do the z-score across the feature dimension. The token's hidden vector is the set of features, and each of its $d$ numbers is one feature.

### The formula

For one token $x \in \mathbb{R}^{d}$, subtract the mean of its numbers and divide by their standard deviation:

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \sigma = \sqrt{\frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2}, \qquad \bar x = \frac{x - \mu}{\sigma}
$$

In words: add up the $d$ numbers of this one token and divide by $d$ to get the mean; measure how far each number sits from it; scale by that spread.

- $d$ is the number of dimensions. The mean is taken over the dimensions of that one token, not over the tokens of the sentence.
- A small constant $\epsilon$ is added inside the square root in real code, so that a vector of all-equal numbers does not divide by zero. The reference form is

$$
\text{LayerNorm}(a) = \frac{a - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
$$

In words: z-score the vector, multiply each position by its own $\gamma$, then add its own $\beta$. The symbol $\odot$ means multiply position by position.

- After the z-score the vector is multiplied by $\gamma$ and shifted by $\beta$. These are learnable parameters. $\gamma$ is scaling and $\beta$ is shifting, as in earlier deep learning courses.
- The standard implementation therefore has two learnable parameter vectors, $\gamma$ and $\beta$, each with $d$ entries.

### The six-number picture

- The left side of the figure shows one token's hidden representation as six numbers, dimensions one to six, coming out of a layer.
- Each such vector has its own mean and variance. In the picture the layer output has mean 17.47 and a large variance.
- Apply layer normalisation and the same token's values change so that the mean is 0 and the variance is 1. This zero-centred mean and unit variance is what the original Transformer paper introduced.

<Infographic
  src="/img/bits-llm/s4-s14-1.png"
  alt="Two copies of the same six layer outputs, 5.61, 14.32, 0.00, 34.88, 38.70 and 11.29, with mean 17.47 and variance 207.91. On the left, applying LayerNorm gives -0.82, -0.22, -1.21, 1.21, 1.47 and -0.43 with mean 0 and variance 1. On the right, RMSNorm gives 0.25, 0.63, 0.00, 1.54, 1.71 and 0.50"
  caption="Look at the left half only for now: six numbers in, six numbers out, mean 0 and variance 1. The right half is the next chapter."
/>

```mermaid
flowchart LR
  A["Token hidden vector<br/>d numbers"] --> M["Mean and variance<br/>of those d numbers"]
  M --> Z["Subtract mean<br/>divide by std"]
  Z --> G["Multiply by gamma<br/>add beta"]
  G --> O["Normalised vector<br/>same d numbers"]
```

:::note Not covered yet in class
The deck adds three facts that were not spoken. Layer normalisation keeps each token's vector at a stable scale across deep stacks, so training stays stable. It works per token, so it does not depend on batch size or sequence length. This independence of batch size and length is a practical advantage over batch-style normalisation.
:::

## What the feed-forward layer is for

### Attention versus feed-forward

- Back at the Transformer diagram the next box after "Add and Norm" is the feed-forward layer. The question: what is its purpose?
- To see it in the simplest setting, look at a simplified decoder-only architecture, the GPT-3 style. It has multi-head attention, then layer normalisation, then the feed-forward layer.
- What does the attention layer do? It captures the context: for every token it gathers information from the other tokens.
- What does the feed-forward layer do? Think of deep neural networks. A neural network learns patterns, which is why a non-linearity is introduced in the feed-forward network. The first guesses, "maps input to output" and "predicts", are right in spirit: it is where the model learns.
- This feed-forward network is nothing but the classical multi-layer perceptron. Two layers are used.
  - The purpose of a hidden layer is to capture patterns.
  - The non-linearity lets it capture non-linear patterns.
- Without it, there is no way to capture a non-linear pattern. The attention mechanism simply gives the context-aware representation of a token. We also want the network to learn something, and to capture a pattern it has to learn. So we add the feed-forward layer.

### The CNN comparison

- Relate this to a convolutional neural network (CNN). A CNN has convolution layers, and after them there is a feed-forward network.
- What do the convolution layers do? They extract feature vectors from the image: edges, corners and textures. "Edges" and "patterns" are the right first answers. Strictly, they extract features rather than "patterns".
- Then you need a feed-forward network at the end. Think of classical machine learning, where you have well-engineered features in a spreadsheet or CSV file. You pre-process a lot, then give the table to a vanilla neural network, which captures the pattern and predicts.
- In a CNN, convolution layers produce the features from image data. The enriched feature representation goes into a neural network that learns to predict something.
- Here the data is text. The multi-head attention layer extracts features from the text: every token that passes through it comes out as a representation that carries extracted features. But learning still has to happen, so the feed-forward network is where learning happens. This is the classical understanding of a neural network.

```mermaid
flowchart LR
  subgraph CNN["Image model"]
    I1["Image"] --> C1["Convolution layers<br/>extract features"] --> F1["Feed-forward network<br/>learns to predict"]
  end
  subgraph TR["Text model"]
    I2["Tokens"] --> C2["Attention layers<br/>extract features"] --> F2["Feed-forward network<br/>learns patterns"]
  end
```

### Question: what is the last layer of the feed-forward network? A softmax?

In deep neural networks the last layer was often a softmax for classification, or a number for regression. What is the last layer here?

- There is no softmax. The feed-forward network has two linear layers with a non-linearity in between: a first linear layer, the non-linearity, then a second linear layer.
- No softmax is passed here. The final layer is a linear layer.
- The probability over the vocabulary comes much later, in the language-modelling head, not inside each block.

### Question: in a CNN the layer before the classifier is often global average pooling. Could it replace the feed-forward network here?

- Global average pooling (GAP) is still part of the convolution side. After the pooling you add the feed-forward network.
- Not every CNN uses it: in one architecture it is used, in others it is not, so do not think from the GAP point of view. GAP is just one way the features are represented.
- Replacing the feed-forward network in a Transformer with GAP is not something known to have been done. It would be research work: design the architecture and try it.

## The two matrices and the sizes

- The formula for the feed-forward network is

$$
\text{FFN}(x) = \text{ReLU}(x W_1 + b_1)\, W_2 + b_2
$$

In words: multiply the token vector by $W_1$ and add a bias, bend it with ReLU, then multiply by $W_2$ and add a second bias.

- There are two matrices. $W_1$ takes the input from the previous attention layer, so its input size is $d$. The hidden layer has $d_{ff}$ neurons.
- In the original Transformer, $d_{ff} = 2048$. The input layer has 512 neurons and the hidden layer has 2048. What should the output layer have? The same as the input, $d$.
- So the shapes are

$$
W_1 \in \mathbb{R}^{d \times d_{ff}}, \qquad W_2 \in \mathbb{R}^{d_{ff} \times d}
$$

In words: expand from $d$ to the wider $d_{ff}$, then project back to $d$ so that the residual addition still lines up.

- The output layer has no non-linear transformation: it is a linear layer. The whole thing is two linear layers with a non-linearity between them.

```mermaid
flowchart LR
  X["Input<br/>d = 512"] -->|"W1: 512 x 2048"| H["Hidden layer<br/>d_ff = 2048<br/>ReLU"]
  H -->|"W2: 2048 x 512"| Y["Output<br/>d = 512<br/>no activation"]
```

:::note Not covered yet in class
The deck adds that the layer treats every token independently with the same weights at every position: attention mixes information across tokens, then the feed-forward layer transforms each token on its own. The code below checks this: the output for a token does not change when other tokens are swapped around.
:::

### Where are the parameters?

When we say a Transformer has billions of parameters, where do they sit?

- Attention layer: $W_Q$, $W_K$, $W_V$ and $W_O$, each of size $d \times d$. Together

$$
4 \times d \times d = 4d^2
$$

- Feed-forward layer: $W_1$ of size $d \times 4d$ and $W_2$ of size $4d \times d$:

$$
d \times 4d + 4d \times d = 8d^2
$$

In words: the feed-forward layer has twice as many weights as attention.

- Which layer dominates the model weights? Definitely the feed-forward layer. You will see this in every model, although the exact sizes keep changing.
- The numbers $4d$ and $8d^2$ come from the vanilla Transformer, where $d_{ff}$ is four times $d$ ($2048 = 4 \times 512$). The numbers vary between models. What matters is the intuition: which weights are in the attention layer and which are in the feed-forward layer.
- That is the reason feed-forward layers are the main target of quantisation and mixture of experts, which come next.

:::tip What is examined
Be ready to state that the feed-forward layer holds most of the weights ($8d^2$ against $4d^2$ in the original design), and to give $W_1$ as $d \times d_{ff}$ and $W_2$ as $d_{ff} \times d$. Know the reason layer normalisation is used (stable scale, not regularisation).
:::

## Four places to improve the Transformer

- That finishes a quick review of the original Transformer. It is a small architecture, and we have not yet looked at what current LLMs do. Where are the places of improvement?
- First, the **positional encoding**. Which one did the Transformer paper use? The answer: sinusoidal, built from sine and cosine.
- Second, the **normalisation**: the original used layer normalisation.
- Third, the **attention**.
- Fourth, the **feed-forward layer**.
- These four are where improvements are made, and that is what you see in current LLM architectures. Different architectures use different choices.

```mermaid
flowchart TB
  TF["Original Transformer"] --> P["Positional encoding<br/>sinusoidal then RoPE"]
  TF --> N["Normalisation<br/>LayerNorm then RMSNorm and placement"]
  TF --> A["Attention<br/>multi-head then variants"]
  TF --> F["Feed-forward<br/>plain then gated, then MoE"]
```

### Sinusoidal positional encoding

Attention treats the tokens as a set, so the model needs to be told where each token sits. The original Transformer adds a fixed wave-shaped vector to each token's embedding, computed from the position with sines and cosines. The "wave" circle in the diagram next to the embedding box is this addition. Rotary position encoding (RoPE), which replaces it in current models, was deferred to the next class; it is in [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope) and [mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts) in session 5.

## Code you can run

The experiments use NumPy only. They reproduce the six-number picture and the parameter counts printed above. All were run once; the printed output below is from that run.

### Layer normalisation by hand and in code

First we normalise the four-number example, then the six numbers from the figure, then apply $\gamma$ and $\beta$, then multiply the input by ten to see what happens.

```python
import numpy as np

h = np.array([2.0, 4.0, 6.0, 8.0])
h_hat = (h - h.mean()) / np.sqrt(h.var() + 1e-5)
print("hand example:", h.mean(), h.var(), np.round(h_hat, 3))
print()

a = np.array([5.61, 14.32, 0.00, 34.88, 38.70, 11.29])
eps = 1e-5

mu = a.mean()
var = a.var()
a_hat = (a - mu) / np.sqrt(var + eps)

print("mean before:", round(mu, 2), " variance before:", round(var, 2))
print("normalised:", np.round(a_hat, 2))
print("mean after:", round(float(a_hat.mean()), 6) + 0.0, " variance after:", round(a_hat.var(), 4))

gamma = np.array([2.0, 2.0, 2.0, 0.5, 0.5, 0.5])
beta = np.array([1.0, 0.0, 0.0, 0.0, 0.0, -1.0])
out = gamma * a_hat + beta
print("after gamma and beta:", np.round(out, 2))

scaled = 10 * a
s_hat = (scaled - scaled.mean()) / np.sqrt(scaled.var() + eps)
print("same vector times 10, normalised:", np.round(s_hat, 2))
print("difference from the first result:", round(float(np.abs(s_hat - a_hat).max()), 6))
```

Output from the run:

```text
hand example: 5.0 5.0 [-1.342 -0.447  0.447  1.342]

mean before: 17.47  variance before: 207.97
normalised: [-0.82 -0.22 -1.21  1.21  1.47 -0.43]
mean after: 0.0  variance after: 1.0
after gamma and beta: [-0.64 -0.44 -2.42  0.6   0.74 -1.21]
same vector times 10, normalised: [-0.82 -0.22 -1.21  1.21  1.47 -0.43]
difference from the first result: 0.0
```

**Reading the output.**

- The first line equals the by-hand steps 1 to 6: mean 5, variance 5, normalised values $-1.342, -0.447, 0.447, 1.342$.
- The six numbers normalise to $-0.82, -0.22, -1.21, 1.21, 1.47, -0.43$, the same as the figure. The variance here prints as 207.97 while the figure prints 207.91. The figure's inputs are themselves rounded to two decimals, so the small gap is rounding, not a different formula. This was not investigated further.
- Mean 0 and variance 1 after the step confirm the claim. A mean far from 0 or a variance far from 1 would mean the division or the subtraction went over the wrong axis.
- $\gamma$ and $\beta$ change the result freely, so the model is not locked to mean 0 and variance 1. Here the first three positions are doubled and the last three halved.
- Multiplying the whole vector by 10 gives exactly the same normalised vector. This is the useful property: whatever the scale coming out of a layer, the next layer sees the same thing.

**Line by line.**

- `a.var()` is the population variance (divide by $d$), matching the formula above. Using the sample variance (divide by $d-1$) would give slightly different numbers.
- `eps` appears under the root, as in the reference formula. Without it an all-equal vector divides zero by zero.
- `0.0` is added to the rounded mean only so that a tiny negative zero prints as `0.0`.

### The feed-forward layer and the parameter counts

We build a tiny feed-forward network, check that each token is processed alone with the same weights, then count the parameters for two model widths.

```python
import numpy as np

rng = np.random.default_rng(0)

d, d_ff, n = 8, 32, 5
X = rng.normal(size=(n, d))
W1 = rng.normal(size=(d, d_ff)) * 0.3
b1 = np.zeros(d_ff)
W2 = rng.normal(size=(d_ff, d)) * 0.3
b2 = np.zeros(d)

def ffn(x):
    return np.maximum(0, x @ W1 + b1) @ W2 + b2

Y = ffn(X)
print("input shape:", X.shape, " hidden shape:", (X @ W1).shape, " output shape:", Y.shape)

row_by_row = np.stack([ffn(X[i]) for i in range(n)])
print("same result token by token:", np.allclose(Y, row_by_row))

X_swapped = X[[1, 0, 2, 3, 4]]
print("swapping two tokens only swaps two outputs:", np.allclose(ffn(X_swapped), Y[[1, 0, 2, 3, 4]]))

def counts(d, d_ff):
    attn = 4 * d * d
    ffn_p = d * d_ff + d_ff * d
    return attn, ffn_p, ffn_p / attn

print()
print("d     d_ff   attention   ffn         ratio")
for d_, f_ in [(512, 2048), (4096, 16384)]:
    a_, f2, r = counts(d_, f_)
    print(f"{d_:<5} {f_:<6} {a_:<11,} {f2:<11,} {r:.1f}")
print("check with formulas for d = 512:", 4 * 512**2, 8 * 512**2)
```

Output from the run:

```text
input shape: (5, 8)  hidden shape: (5, 32)  output shape: (5, 8)
same result token by token: True
swapping two tokens only swaps two outputs: True

d     d_ff   attention   ffn         ratio
512   2048   1,048,576   2,097,152   2.0
4096  16384  67,108,864  134,217,728 2.0
check with formulas for d = 512: 1048576 2097152
```

**Reading the output.**

- The hidden shape is wider ($32$ against $8$) and the output returns to $8$. This is "expand, then project back", so the residual add works.
- Processing all five tokens at once gives the same numbers as one token at a time, and swapping two tokens only swaps their two outputs. The feed-forward layer never mixes tokens. All mixing comes from attention.
- For $d = 512$ the counts are 1,048,576 and 2,097,152, equal to $4d^2$ and $8d^2$. For $d = 4096$ with $d_{ff} = 4d$ the ratio is still 2.0. If a model uses a different $d_{ff}$, the ratio changes: it is $2 d_{ff} / (4d)$.

**Line by line.**

- `np.maximum(0, ...)` is ReLU: it replaces every negative number by 0, and this is the only non-linearity.
- The counts ignore the bias vectors and attention's possible bias terms, which are tiny next to $d^2$.
- The table counts one layer; a model repeats it dozens of times.

## Common mistakes

1. **"Layer normalisation is regularisation."** It feels right because it makes training smoother and "keeps weights small". It does not penalise the weights or fight overfitting. It rescales activations so each layer sees a steady input. Use dropout or weight decay for regularisation.
2. **Taking the mean over the sentence instead of over the features.** Batch-style thinking says "normalise across examples". Layer normalisation works on one token's $d$ numbers alone, so the result does not depend on the other tokens or on the batch.
3. **"Attention already learns, so the feed-forward layer is optional."** Attention only mixes vectors by weighted averages. The non-linear pattern learning lives in the feed-forward layer, and it holds most of the weights.
4. **Putting softmax at the end of the feed-forward layer.** It looks like a classifier. It is not: the output is a $d$-sized vector fed to the next layer, so the last operation is linear. Softmax appears only at the language-modelling head.
5. **Memorising $d_{ff} = 4d$ as a law.** It is the original design. Later models change the multiplier, and the next chapter shows a gated version that shrinks it so the parameter count stays the same.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Normalise the vector $(2, 4, 6, 8)$ with layer normalisation (ignore $\epsilon$, $\gamma = 1$, $\beta = 0$).</summary>

The mean is $5$ and the variance is $5$, so $\sigma = \sqrt{5} \approx 2.236$. The values are $(-3, -1, 1, 3)/2.236 = (-1.342, -0.447, 0.447, 1.342)$. Their mean is $0$ and variance is $1$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why is "to penalise large weights" the wrong reason for layer normalisation?</summary>

Layer normalisation does not touch the weights. It rescales the layer's output, the token hidden vector, to a steady scale. Penalising weights is regularisation, a different tool.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> What is the shape of $W_1$ and $W_2$ for $d = 512$ and $d_{ff} = 2048$, and why must the output of $W_2$ have size $d$?</summary>

$W_1$ is $512 \times 2048$ and $W_2$ is $2048 \times 512$. The output has size $d$ so that it can be added to the layer's input in the residual connection, and so that the next layer receives the same shape.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A model has $d = 1024$ and $d_{ff} = 4d$. How many weights are in attention and in the feed-forward layer of one block?</summary>

Attention: $4d^2 = 4 \times 1024^2 = 4{,}194{,}304$. Feed-forward: $8d^2 = 8{,}388{,}608$. The feed-forward layer is twice as large, so it is the first target of quantisation.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> In the code, the whole vector was multiplied by 10 and the normalised result did not change. Does the same hold for adding 10 to every number? Why?</summary>

Yes. Adding a constant shifts the mean by that constant and leaves the distances from the mean unchanged, so the z-score is the same. Layer normalisation is unchanged by both a shift and a positive rescaling of the whole vector. It does change when only some positions are scaled.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does a CNN need a feed-forward network after its convolutions, and what is the matching idea in a Transformer block?</summary>

Convolutions turn an image into feature vectors, but something must learn to predict from those features. That is the feed-forward network. In a Transformer, attention extracts context-aware features for each token, and the feed-forward layer is the part that learns patterns from them.

</details>

## Go deeper

Titles from the course deck's reference list. They were not re-opened for this chapter.

- Attention Is All You Need (the original Transformer, 2017).
- Layer Normalization (the paper that introduced normalising across the feature dimension).
- Hands-On Large Language Models, chapter 3.
- The "LLMs from scratch" chapter 4 pages on normalisation and the feed-forward layer.

## Check yourself

- I can compute the mean, variance and normalised values of a short token vector by hand.
- I can say what $\gamma$ and $\beta$ do and why they are learnable.
- I can explain what attention does and what the feed-forward layer does.
- I can give the shapes of $W_1$ and $W_2$ and count $4d^2$ against $8d^2$.
- I can name the four places where current LLMs improved on the original Transformer.

## Where to go next

Next: [RMSNorm and normalisation placement](/docs/bits/llm-for-gen-ai/session-4/rms-norm-and-norm-placement), which simplifies the layer normalisation you just learned and moves it. Previous: [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review). Related: [Activations and the gated feed-forward layer](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn) changes the feed-forward layer itself, and [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings) explains the vectors that are being normalised.
