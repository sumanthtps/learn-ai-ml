---
id: bits-llm-s4-rmsnorm-placement
title: "RMSNorm and where to place the normalisation"
sidebar_label: "4 · RMSNorm and placement"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/session-4/rms-norm-and-norm-placement
description: "How RMSNorm drops the mean and the shift of LayerNorm to save computation, why skip connections exist, and why modern LLMs normalise the input of each sublayer (pre-norm) instead of the output (post-norm), with a depth experiment and the exam sample question."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 3 (LLM architecture)

**In one line.** Current LLMs use RMSNorm, which divides a token vector by its root mean square and skips the mean subtraction, and they put it before each sublayer (pre-norm), so the skip connection stays a clean path for the gradient.

:::tip Before you start

- Layer normalisation, $\gamma$ and $\beta$, and the "add and norm" box ([Layer normalisation and the feed-forward layer](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward)).
- What a gradient is and what the vanishing gradient problem means.
- The idea of a feature scaling step before a model.

Reading time: about 45 minutes. After this chapter you can:

- compute RMSNorm by hand and say what it keeps and what it drops compared with LayerNorm;
- draw post-norm and pre-norm, and say where the gradient travels in each;
- answer the sample question: which normalisation do you choose for a deep decoder and why.

:::

## In 30 seconds

Layer normalisation does two jobs: it moves the numbers to be centred on zero and it squeezes their spread. The second job is the one that keeps training stable, so someone asked whether the first job is needed. RMSNorm keeps only the squeeze, which is cheaper and works as well. The second question is about position. A skip connection is a motorway that lets information, and later the learning signal, drive straight through a deep stack. If the normalisation sits on the motorway, every layer adds a toll booth. So current models move it onto the side road, in front of each sublayer.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| RMS | Root mean square: square every number, average, take the root | $(3,4)$ has RMS $\sqrt{12.5} = 3.54$ |
| RMSNorm | Divide the vector by its RMS, then multiply by a learnable gain $g$ | $(3,4)/3.54 = (0.85, 1.13)$ |
| Gain $g$ | The learnable per-position multiplier of RMSNorm (the role of $\gamma$, with no $\beta$) | One vector of $d$ numbers |
| Skip (residual) connection | A line that adds a layer's input to its output | $x + \text{Sublayer}(x)$ |
| Sublayer | One of the two blocks inside a layer: attention or feed-forward | $\text{Attn}$, $\text{FFN}$ |
| Post-norm | Normalise after the add | $\text{Norm}(x + \text{Sublayer}(x))$ |
| Pre-norm | Normalise the input of the sublayer, inside the side branch | $x + \text{Sublayer}(\text{Norm}(x))$ |
| Vanishing gradient | The learning signal shrinks as it travels back through many layers | Early layers stop learning |

## Big picture

<Infographic
  src="/img/bits-llm/s4-s17-1.png"
  alt="Three decoder diagrams side by side. The original Transformer decoder has LayerNorm after each sublayer and the add, marked post-norm. Llama 3 8B has RMSNorm before the masked grouped-query attention and before the feed-forward layer, marked pre-norm, and a final RMSNorm. OLMo 2 7B has RMSNorm after each layer but inside the residual branch, marked post-norm but inside the residual"
  caption="Follow the skip arrows. In the left diagram they enter a norm box. In the middle diagram they never touch one. In the right diagram the norm is after the layer but still on the side branch."
/>

```mermaid
flowchart LR
  A["LayerNorm<br/>2 statistics, gamma and beta"] -->|"drop the mean and beta"| B["RMSNorm<br/>1 statistic, gain g"]
  C["Post-norm<br/>norm after the add"] -->|"move the norm"| D["Pre-norm<br/>norm before the sublayer"]
  B --> E["Llama 3 8B<br/>RMSNorm and pre-norm"]
  D --> E
```

## The idea in plain words

Two separate changes were made to the original Transformer, and they are independent. The first changes what the normalisation computes: less work per call. The second changes where it sits: off the skip path. A model can use any combination, and the diagram above shows three real ones.

## Worked example, step by step

First RMSNorm on a two-number token $a = (3, 4)$ and gain $g = 1$.

1. Square the numbers: $3^2 = 9$ and $4^2 = 16$.
2. Average the squares:

$$
\frac{9 + 16}{2} = 12.5
$$

3. Take the root: $\text{RMS}(a) = \sqrt{12.5} \approx 3.536$.
4. Divide each number by it:

$$
\bar a = \left(\frac{3}{3.536}, \frac{4}{3.536}\right) = (0.849, 1.131)
$$

5. The new RMS is $1$, but the mean is $0.99$, not $0$. RMSNorm did not centre the vector.

Now LayerNorm on the same two numbers.

6. The mean is $3.5$, the distances are $-0.5$ and $0.5$, the variance is $0.25$, so $\sigma = 0.5$.
7. The result is $(-0.5/0.5, 0.5/0.5) = (-1, 1)$. Mean $0$, variance $1$.

In words: LayerNorm forces the numbers to be centred on zero; RMSNorm only forces their typical size to $1$.

Now the placement, with one number. Let the input be $x = 10$ and the sublayer add $2$.

8. Post-norm: $\text{Norm}(10 + 2) = \text{Norm}(12)$. The $10$ was altered on its way out.
9. Pre-norm: $10 + \text{Sublayer}(\text{Norm}(10))$. The $10$ goes through unchanged, and only the side branch sees the normalised value.

## Replacing LayerNorm with RMSNorm

### What is the problem with LayerNorm?

- Recall what LayerNorm does. It calculates two statistics, $\mu$ and $\sigma^2$, and it has two learnable parameters, $\gamma$ and $\beta$.
- We want to reduce computation and the number of parameters.
- The RMS norm paper stated that only one statistic is needed: the root mean square (RMS).

### The formula

The input is the token representation $a$ after the attention layer. Divide it by the RMS statistic of $a$, then multiply by one learnable parameter $g$:

$$
\text{RMS}(a) = \sqrt{\frac{1}{n}\sum_{i=1}^{n} a_i^2 + \epsilon}, \qquad \bar a_i = \frac{a_i}{\text{RMS}(a)}\, g_i
$$

In words: square every number of the token vector, average the squares across the dimensions, take the root, and divide each number by it. Then multiply position by position by the learnable gain.

- The RMS statistic is simple: take a square across the dimensions, average, and take the root.
- The small $\epsilon$ is a small constant added for numerical stability so that the root is never zero.
- $n$ is the number of dimensions of the token vector ($n = d$, the model dimension).
- RMSNorm is a simplified version of LayerNorm, with fewer trainable parameters: $g$ only, no $\beta$.

### The idea: control the magnitude, do not force a zero mean

- Normalisation is about controlling the magnitude of the numbers. Why force them to have zero mean?
- RMSNorm controls the magnitude of the activations: if one number is very small and one very large, it brings them to a sensible scale. It does not force them to centre around 0.
- When the paper was introduced they ran experiments and found it faster: 7 to 64 percent faster than LayerNorm, because it has fewer operations (there is no mean to compute).
- Almost all LLMs today use RMSNorm. They do not use LayerNorm. When they train, they see there is no need for LayerNorm, and no loss in accuracy has been observed.
- The course deck lists the users: Llama 1 to 3, Mistral, Qwen 2, 2.5 and 3, DeepSeek-V2 and V3, and Gemma. GPT-2 and BERT use LayerNorm.

```mermaid
flowchart TB
  subgraph LN["LayerNorm"]
    L1["Token vector a"] --> L2["mean mu and variance"]
    L2 --> L3["a minus mu, divided by std"]
    L3 --> L4["times gamma, plus beta"]
  end
  subgraph RN["RMSNorm"]
    R1["Token vector a"] --> R2["mean of squares, then root"]
    R2 --> R3["a divided by RMS"]
    R3 --> R4["times g"]
  end
```

### The six-number picture again

- On the right of the figure (the same picture as in the previous chapter) is RMSNorm. The input is a token, then a layer computation, and the layer could be a feed-forward layer, an attention layer or any other layer. Understand this from a general point of view: the result is the token's hidden vector.
- Look at its numbers. One number is 0 and another is 38.70. The mean is 17.47 and the variance is very high: the numbers are on a large scale.
- Apply RMSNorm. The mean and variance end in a reasonable range: the picture shows mean 0.77 and variance 0.41.
- RMSNorm does not make the mean zero and the variance one. The idea is just to normalise the numbers so that they are not in very different ranges.
- That idea is captured with a simpler statistic and just one learnable parameter.

<Infographic
  src="/img/bits-llm/s4-s14-1.png"
  alt="The same six layer outputs, 5.61, 14.32, 0.00, 34.88, 38.70 and 11.29, normalised two ways. LayerNorm on the left gives mean 0 and variance 1. RMSNorm on the right gives 0.25, 0.63, 0.00, 1.54, 1.71 and 0.50, with mean 0.77 and variance 0.41"
  caption="Compare the two output rows: same ordering, same zero at position three, different centring."
/>

## Skip connections

- Turn back to the Transformer for the other change, pre-norm against post-norm. Redraw the "add and norm" part: the multi-head attention box, the input, and the line around the box.
- Why is that line there? What is it called?
  - It is the skip connection, there "to remember the original values".
  - The advantage in the forward pass: the original values are carried on.
  - The advantage in the backward pass: the gradient gets a direct path. The derivatives are not lost, so the vanishing gradient problem can be solved.
- Add and norm means: we have $x$, we have the multi-head attention, then the addition, then the norm.

```mermaid
flowchart LR
  X["Input x"] --> S["Sublayer<br/>attention or FFN"]
  X -->|"skip connection"| ADD["Add"]
  S --> ADD
  ADD --> Y["Output"]
```

## Post-norm against pre-norm

### Post-norm

- Drawn in order: the input $x$, the multi-head attention (any sublayer, attention or feed-forward), then the skip connection adds the original input to the output, and then the sum is passed to the normalisation layer.
- This is called **post-norm**: we are normalising the output of the multi-head attention layer or the feed-forward layer. It is "add first and then norm".
- The original Transformer and BERT used it.
- What is the problem? The idea of the skip connection was to give a clean path to the gradient. Is there a clean, direct path? No: the gradient also has to pass through the normalisation layer. That is the first problem.

:::note Added for this site
A reader may ask whether it is "add and norm" or "norm and add". Both orders exist and have names: post-norm is add first, then norm. Pre-norm, below, normalises first, inside the branch.
:::

### Pre-norm

- Most of today's LLMs use **pre-norm**: normalise the input rather than the output. We normalise the input before giving it to the sublayer for processing, and the output is retained as it is.
- The skip connection changes too. We do not want the normalised input to be added to the output. The skip connection exists to retain the original input as it is. The input is not normalised before adding to the output.
- In the forward pass, the original idea of a skip connection is kept: the input gets forwarded to the deepest layer.
- In the backward pass, it has a clean, direct path.
- In post-norm, all the gradients pass through a normalisation layer during backpropagation, so the gradients are also normalised. There is no direct path for the gradient. This adds to the vanishing gradient problem when we go deeper in a stack.
- That is why the arrangement is called pre-norm, and it is the placement used in current LLMs.

The two equations:

$$
\text{post-norm: } x \leftarrow \text{Norm}\big(x + \text{Sublayer}(x)\big), \qquad \text{pre-norm: } x \leftarrow x + \text{Sublayer}\big(\text{Norm}(x)\big)
$$

In words: post-norm normalises everything after adding, including the carried input. Pre-norm normalises only what goes into the sublayer and leaves the carried input alone.

- Looking at the equations, in post-norm we normalise everything, the input and the sublayer's processed output. In pre-norm we only normalise the input to the sublayer.
- That is the original idea: we do not want to normalise the output, and we do not want to normalise the gradient. We want a clean path for the gradient to flow back.

```mermaid
flowchart TB
  subgraph POST["Post-norm"]
    P0["x"] --> P1["Sublayer"] --> P2["Add"] --> P3["Norm"] --> P4["Output"]
    P0 -->|"skip"| P2
  end
  subgraph PRE["Pre-norm"]
    Q0["x"] --> Q1["Norm"] --> Q2["Sublayer"] --> Q3["Add"] --> Q4["Output"]
    Q0 -->|"skip: untouched"| Q3
  end
```

### The three decoders

- Look at the diagram: the decoder module of the original Transformer. The skip connection enters the add, and then the normalisation: the gradient has to pass through the normalisation layer.
- Normalisation also reduces the scale of the values, so it affects the vanishing gradient problem more as the stack goes deeper.
- **Llama 3 8B.** It does not use layer normalisation: it uses RMSNorm, and it uses pre-norm. The input to the layer is first normalised and then processed. The feed-forward layer is the same: the input is normalised, then processed, rather than normalising the output.
- In the original decoder the output was always normalised. Pre-norm was adopted because it was found better in accuracy or in the training statistics.
- **OLMo 2 7B** (the third diagram). It uses RMSNorm, but after the layer, so it normalises the layer outputs, not the layer inputs. It keeps the normalisation inside the skip connection (the branch).
- The idea: almost all LLMs today have placed normalisation inside the residual branch. There has to be a direct path in the forward pass and in the backward pass. The original idea of the skip connection is retained.
- Two scale parameters, $\gamma_2$ and $\gamma_3$, are not shown in the diagram. When you open a real architecture you will see these differences.
- The deck adds a variant used by Gemma 2 and 3, which normalises both before and after the sublayer, inside the branch:

$$
x \leftarrow x + \text{Norm}\big(\text{Sublayer}(\text{Norm}(x))\big)
$$

In words: normalise the input of the sublayer and also its output, and add the result to the untouched carried input.

- The deck notes that post-norm output is already normalised; some post-norm versions add a final norm anyway.

:::note Correction
The post-norm formula $x \leftarrow x + \text{Norm}(\text{Sublayer}(x))$ in the deck is the "norm inside the residual" arrangement, the one OLMo 2 uses. It is not the original post-norm: that is $\text{Norm}(x + \text{Sublayer}(x))$. The skip stays clean in the first and passes through the norm in the second.
:::

## Questions that came up on placement

### Question: what benefit do we get from normalising the input in Llama 3 and not the output?

- Nothing is done by you here. This is how the architectures were trained: the question is about architecture, not about a step you perform. When you use Llama 3 8B you do not normalise any input yourself.
- Today's LLMs still use the Transformer, but with changes. This is a major change: the input is first normalised and then processed, compared with the original Transformer where the input is processed and then normalised.
- The benefit: it is a design choice. They experimented with pre-norm and post-norm and chose pre-norm. The input to the sublayer is controlled, rather than the output scale. If the input is controlled, the output is controlled as well.

### Question: does normalising and then adding the input back not defeat the purpose of normalisation? The data spread comes back.

- Think from the machine learning point of view. We do feature scaling. We do it on the input, rather than on the output.
- The same idea is adopted here: control the input scales, do not control the output scale. That is pre-norm.
- Normalisation is the scaling process, in other words feature scaling.

:::tip What is examined
This sample question is flagged to be discussed again in the last session. Work through it before the answer in Practice questions. The standard answer is RMSNorm with pre-norm, and you should be able to justify each half.
:::

:::note Not covered yet in class
Position encoding (RoPE) comes next in the architecture tour and was left for the next class: see [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope) in session 5. The table below compares the two placements; it was on the slides and was not read out.

| | Post-norm | Pre-norm |
| --- | --- | --- |
| Used by | Original Transformer, BERT | GPT-2, Llama, Qwen, DeepSeek, Mistral |
| Residual stream | Re-normalised after every layer, so it stays well scaled | Never normalised, each layer only adds to it |
| Gradient path to early layers | Passes through a norm at every layer, so it is rescaled about $N$ times | A pure addition path that arrives intact, a "gradient highway" |
| Training | Large gradients near the output at the start, so it needs a warm-up, and deep stacks diverge easily | Stable without warm-up, tolerates a higher learning rate (Xiong et al., 2020) |
| Weakness | Hard to train when deep | The stream grows with depth, so later layers contribute less, and a final norm is needed before the language-modelling head |

The final norm is needed because the language-modelling head is a linear projection from the stream to the logits. If the size of the stream depends on depth, so does the scale of the logits, which acts like an uncontrolled softmax temperature. A final norm puts the stream back on a fixed scale before the projection.
:::

## Code you can run

The two experiments use NumPy and PyTorch (CPU). The first reproduces the figure's six numbers for LayerNorm and RMSNorm. The second tests the gradient claim.

### LayerNorm against RMSNorm on one vector

We normalise the six numbers from the figure both ways and print what each keeps. We then scale a vector by ten to see that RMSNorm ignores overall size.

```python
import numpy as np

a = np.array([5.61, 14.32, 0.00, 34.88, 38.70, 11.29])
eps = 1e-5

ln = (a - a.mean()) / np.sqrt(a.var() + eps)
rms = np.sqrt(np.mean(a ** 2) + eps)
rn = a / rms

print("input      mean %.2f variance %.2f" % (a.mean(), a.var()))
print("RMS of input:", round(float(rms), 2))
print("LayerNorm  ", np.round(ln, 2), "mean %.2f variance %.2f" % (abs(ln.mean()), ln.var()))
print("RMSNorm    ", np.round(rn, 2), "mean %.2f variance %.2f" % (rn.mean(), rn.var()))
print("RMS of RMSNorm output:", round(float(np.sqrt(np.mean(rn ** 2))), 3))
print("signs preserved by RMSNorm:", bool(np.all(np.sign(rn) == np.sign(a))))

x = np.array([3.0, 4.0])
print("hand example RMS:", round(float(np.sqrt(np.mean(x ** 2))), 3), " normalised:", np.round(x / np.sqrt(np.mean(x ** 2)), 3))

big = np.array([300.0, 400.0, 0.0, -100.0])
print("scaled input, RMSNorm:", np.round(big / np.sqrt(np.mean(big ** 2) + eps), 3))
print("same direction, ten times smaller:", np.round(big / 10 / np.sqrt(np.mean((big / 10) ** 2) + eps), 3))
```

Output from the run:

```text
input      mean 17.47 variance 207.97
RMS of input: 22.65
LayerNorm   [-0.82 -0.22 -1.21  1.21  1.47 -0.43] mean 0.00 variance 1.00
RMSNorm     [0.25 0.63 0.   1.54 1.71 0.5 ] mean 0.77 variance 0.41
RMS of RMSNorm output: 1.0
signs preserved by RMSNorm: True
hand example RMS: 3.536  normalised: [0.849 1.131]
scaled input, RMSNorm: [ 1.177  1.569  0.    -0.392]
same direction, ten times smaller: [ 1.177  1.569  0.    -0.392]
```

**Reading the output.**

- The RMSNorm row is $0.25, 0.63, 0.00, 1.54, 1.71, 0.50$ with mean $0.77$ and variance $0.41$. These are the same numbers as the figure's right-hand side, so the code and the figure agree.
- LayerNorm gives mean $0$ and variance $1$. RMSNorm does not: its mean is $0.77$. What it controls is the RMS, which prints as exactly $1.0$.
- The signs are preserved. LayerNorm moves the numbers across zero ($0.00$ becomes $-1.21$), RMSNorm keeps $0.00$ at $0.00$.
- The hand example matches steps 3 and 4: RMS $3.536$, output $(0.849, 1.131)$.
- Shrinking the vector by ten leaves the RMSNorm output unchanged. If it changed, the code would be dividing by something other than the RMS of this vector.

**Line by line.**

- `np.mean(a ** 2)` is the mean of squares, the statistic RMSNorm needs. There is no mean subtraction and no $\beta$.
- `rms` includes `eps` under the root, matching the reference formula for $\text{RMS}(a)$.
- The variance of the figure's input prints as 207.97 here against 207.91 in the figure, a small rounding gap from the two-decimal inputs.

### Gradient reaching the first layer, post-norm against pre-norm

This experiment stacks 12, 48 and 96 layers with random sublayers and measures how large the gradient is at the input. The sublayer is a random matrix followed by tanh, so it stands in for attention or feed-forward. The loss is a fixed random projection of the final vector, and each number is the average of 20 seeds.

```python
import torch

torch.manual_seed(0)
d = 64

def run(n_layers, placement, seed=0):
    g = torch.Generator().manual_seed(seed)
    mats = [torch.randn(d, d, generator=g) / d ** 0.5 for _ in range(n_layers)]
    x = torch.randn(1, d, generator=g).requires_grad_(True)
    h = x
    for W in mats:
        if placement == "post":
            h = torch.nn.functional.layer_norm(h + torch.tanh(h @ W), (d,))
        else:
            h = h + torch.tanh(torch.nn.functional.layer_norm(h, (d,)) @ W)
    if placement == "pre":
        h = torch.nn.functional.layer_norm(h, (d,))
    v = torch.randn(1, d, generator=g)
    (h * v).sum().backward()
    return x.grad.norm().item()

print("layers   post-norm   pre-norm")
for n in [12, 48, 96]:
    post = sum(run(n, "post", s) for s in range(20)) / 20
    pre = sum(run(n, "pre", s) for s in range(20)) / 20
    print(f"{n:<8} {post:<11.4f} {pre:.4f}")
```

Output from the run (PyTorch 2.15.0 CPU, NumPy 2.5.4 in the same environment):

```text
layers   post-norm   pre-norm
12       11.6778     10.2534
48       23.1817     9.9260
96       43.3861     11.6532
```

**Reading the output.**

- Pre-norm stays near 10 to 12 at every depth: 10.25 at 12 layers, 9.93 at 48, 11.65 at 96. The gradient that arrives at the first layer is about the size of the gradient at the last, which is what a clean identity path predicts.
- Post-norm changes with depth: 11.68, then 23.18, then 43.39. The gradient at the first layer is rescaled by every normalisation it crosses.
- The surprise: the post-norm gradient here grew rather than shrank. "Vanishing" is the textbook word, and the deck also says large gradients appear near the output at the start. What this run shows is the more general point: the post-norm gradient depends on depth, and the pre-norm gradient hardly does.
- A first version of this script used the plain sum of the output as the loss and printed 0.0000 for every row. A normalised vector always sums to zero, so the gradient of that sum is exactly zero. A random projection fixes it. This is a reminder to check that a measurement can move before you trust it.

**What this does not prove.**

- It uses untrained random weights at the start of training only. It says nothing about how training proceeds, the warm-up, or the learning rate.
- The sublayer is a random tanh layer, not attention or a feed-forward layer, the width is 64, and there is no $\gamma$, $\beta$ or final training step.
- It measures one number, the gradient norm at the input. The deck's claim about per-layer gradients near the output at initialisation is not measured here.
- Twenty seeds were averaged, but no spread was reported.

**Line by line.**

- `layer_norm(h, (d,))` is LayerNorm over the $d$ features of the token, with no learnable gain.
- In the post branch the sum `h + tanh(h @ W)` is normalised, so the carried input crosses a norm each layer. In the pre branch only the input of `tanh` is normalised, and `h` is added back untouched.
- `if placement == "pre"` adds the final norm that pre-norm models need before the output.
- `x.grad.norm()` is the size of the gradient that reaches the very first layer's input.

## Common mistakes

1. **"RMSNorm is LayerNorm with a different name."** It feels right because both control scale. RMSNorm never subtracts the mean and has no $\beta$, so its output is not centred (mean 0.77 in the example). Check which one a model's configuration names before you port weights.
2. **Calling any norm inside the residual "pre-norm".** The location is what matters. In OLMo 2 the norm comes after the layer but on the branch, so the skip is still clean; in the original it sits after the add.
3. **Thinking pre-norm means you normalise the inputs of the model.** You do nothing: it is a design of the layers. The norm acts on the hidden vector entering each sublayer.
4. **Expecting RMSNorm to be a big speed-up on its own.** The 7 to 64 percent figure is for the normalisation step in the paper's experiments. A norm is a small part of a whole forward pass.
5. **Forgetting the final norm in pre-norm.** The stream is never normalised, so it grows with depth. A final norm before the language-modelling head puts it back on a fixed scale.

## Practice questions

:::tip What is examined
This sample question was flagged for the last session. Answer it yourself before opening the details.
:::

<details>
<summary><strong>Q1 (Stretch, the sample question).</strong> You are designing a decoder-only LLM with more than 100 layers and want stable training with lower computation. Which normalisation strategy would you choose, and why?</summary>

Choose **RMSNorm with pre-norm placement**.

Why RMSNorm (lower computation):

- It drops LayerNorm's mean subtraction and the bias $\beta$, and rescales by the RMS only: $\bar a_i = \dfrac{a_i}{\text{RMS}(a)}\, g_i$.
- It needs one reduction instead of two, so it is cheaper per call, with comparable quality.

Why pre-norm (stable deep training):

- With $x \leftarrow x + \text{Sublayer}(\text{Norm}(x))$ the skip path is a clean identity, so gradients reach early layers intact.
- It trains without learning-rate warm-up and tolerates higher learning rates, unlike post-norm.

Depth consideration (100 layers or more):

- The residual stream grows with depth, so add a final norm before the language-modelling head.
- Optionally use a hybrid placement (OLMo 2, Gemma 3) for extra stability.

Examples: Llama 3, Qwen, DeepSeek and Mistral all use RMSNorm with pre-norm.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Compute RMSNorm of $(6, 8)$ with $g = 1$ and ignore $\epsilon$.</summary>

$\text{RMS} = \sqrt{(36 + 64)/2} = \sqrt{50} = 7.071$. The output is $(6/7.071, 8/7.071) = (0.849, 1.131)$, the same as for $(3, 4)$: RMSNorm ignores overall scale.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What does LayerNorm compute that RMSNorm does not?</summary>

The mean of the vector, which it subtracts, and the parameter $\beta$, which shifts the result. RMSNorm only divides by the RMS and multiplies by $g$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does the skip connection stay clean in pre-norm but not in post-norm?</summary>

In pre-norm the norm is on the side branch, so the carried input goes to the output through addition only. Its gradient is $1$ along that path. In post-norm the sum passes through a norm, so the gradient along the skip path crosses a norm in every layer.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A colleague says "pre-norm and post-norm give the same output because both normalise." Give one number from the worked example that shows otherwise.</summary>

Take $x = 10$ and a sublayer adding $2$. Post-norm computes $\text{Norm}(12)$, so the original $10$ is changed by the norm. Pre-norm computes $10 + \text{Sublayer}(\text{Norm}(10))$, so the $10$ passes through intact. The outputs are different functions.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> In the depth experiment, post-norm gradients grew with depth instead of vanishing. Does that contradict the class?</summary>

Not directly. The explanation was that in post-norm the gradient goes through a norm at every layer, so there is no direct path, and that this adds to the vanishing gradient problem in deep stacks. The experiment confirms the first part (the gradient depends on depth in post-norm and barely does in pre-norm). It does not confirm the word vanishing: at initialisation with random weights the post-norm gradient grew. The run says nothing about trained models.

</details>

## Go deeper

Titles from the course deck's reference list. They were not re-opened for this chapter.

- Root Mean Square Layer Normalization (the RMSNorm paper).
- Layer Normalization.
- On Layer Normalization in the Transformer Architecture (Xiong et al., 2020, cited in the deck for pre-norm stability).
- The "LLMs from scratch" page on RMSNorm and the architecture comparison article.

## Check yourself

- I can compute LayerNorm and RMSNorm of a short vector by hand and say what each keeps.
- I can say why the skip connection exists in the forward pass and in the backward pass.
- I can write post-norm and pre-norm as equations and draw both.
- I can say which of Llama 3 8B, OLMo 2 7B and the original Transformer uses which placement.
- I can answer the sample question with a choice and two reasons.

## Where to go next

Next: [Activations and the gated feed-forward layer](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn). Previous: [Layer normalisation and the feed-forward layer](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward). Related: [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope) and [mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts) in session 5 covers the position encoding that follows in this architecture tour.
