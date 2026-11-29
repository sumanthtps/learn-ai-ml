---
id: bits-llm-s5-prereqs
title: "Before you start: rotations, softmax with temperature, sampling and routing"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/session-5/before-you-start
description: "The background ideas (2-D rotation with sine and cosine, dot product as similarity, softmax and dividing logits, sorting and cumulative sums, probability sampling, tokens and the context window, top-k routing) that make session 5 on mixture of experts, RoPE and decoding easy to follow."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in everyday words and with tiny numbers, what session 5 takes for granted: turning a point with sine and cosine, a dot product as a similarity score, softmax with a dividing knob, sorting and running totals, drawing a random choice by probability, what a token and a context window are, and picking the top few options.

:::tip Before you start

- Reading time: about 25 minutes. Session 4 should be done first, especially [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review) and [Activations and gated FFN](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn).
- After this page you can rotate a 2-D point by an angle, compute a dot product, and turn scores into probabilities with and without a temperature.
- After this page you can sort a probability list, build its running total, draw a sample from it, and pick the top $k$ options.

:::

:::note Added for this site

- The background here is added to support the session.
- It is not class material, and it will not be examined on its own.
- Every number was computed in Python (numpy 2.5.5, 28 Nov 2026).

:::

## What the session builds on

- Session 5 has three parts: how a model is built with experts and rotary positions, how it runs to produce text, and how the next word is chosen.

```mermaid
flowchart LR
  TOP["Top-k choice"] --> MOE["Mixture of<br/>experts"]
  ROT["Rotation with<br/>sine and cosine"] --> RP["RoPE"]
  DOT["Dot product<br/>as similarity"] --> RP
  TOK["Token and<br/>context window"] --> GEN["Autoregressive<br/>generation"]
  SM["Softmax"] --> DEC["Decoding"]
  TEMP["Dividing logits"] --> TP["Temperature"]
  SRT["Sorting and<br/>running totals"] --> DEC
  SMP["Sampling by<br/>probability"] --> DEC
```

| Prerequisite | One line | Used in |
| --- | --- | --- |
| Rotation | Sine and cosine turn a point by an angle and keep its length | [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope) |
| Dot product | Multiply matching numbers and add: a similarity score | [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope), [Attention examples](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples) |
| Softmax | Turns any scores into positive shares that add to 1 | [Decoding](/docs/bits/llm-for-gen-ai/session-5/decoding) |
| Dividing logits | A divisor flattens or sharpens the shares | [Temperature](/docs/bits/llm-for-gen-ai/session-5/temperature) |
| Sorting and running totals | Order from big to small, then add as you go | [Decoding](/docs/bits/llm-for-gen-ai/session-5/decoding) |
| Sampling | Pick one item with chance equal to its probability | [Decoding](/docs/bits/llm-for-gen-ai/session-5/decoding) |
| Token and context window | The pieces of text a model reads, and how many fit at once | [Generation](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation) |
| Routing (top-$k$) | Score the options, keep the best few | [Mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts) |

## The ideas, one at a time

### 1. Rotating a point with sine and cosine

- Start with the point $(1, 0)$ on a graph. It sits 1 step to the right of the origin.
- Turn it by 90 degrees anticlockwise about the origin. It lands on $(0, 1)$, 1 step up.
- Turn $(1, 0)$ by 30 degrees instead. It lands on $(\cos 30^\circ, \sin 30^\circ) = (0.866, 0.5)$.
- In general, turning $(x, y)$ by an angle $\theta$ gives:

$$
\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}
$$

- In words: each new coordinate is a mix of the old two, using cosine and sine of the angle. The point moves round a circle, so its length does not change, only its direction.
- Tiny check of the length. Take $q = (1, 0.5)$ and turn it by $0.5$ radians (about 28.6 degrees). Its length is $\sqrt{1^2 + 0.5^2} = 1.118$ before and 1.118 after.
- Angles in these notes are in radians. $\pi$ radians is 180 degrees, so $90^\circ$ is about 1.571 radians.

### 2. Dot product as a similarity score

- The dot product of two equal-length lists multiplies matching entries and adds them.
- For $(1, 0)$ and $(0.866, 0.5)$ it is $1 \times 0.866 + 0 \times 0.5 = 0.866$.
- For $(1, 0)$ and $(0, 1)$ it is $1 \times 0 + 0 \times 1 = 0$.
- In words: arrows pointing the same way give a big number, arrows at right angles give 0. The number 0.866 here is exactly the cosine of the 30 degree gap.
- Attention uses it to ask "how well does this query match that key?".
- One fact matters for RoPE. Turn one arrow by $a$ and another by $b$. Their dot product then depends only on the gap $b - a$.
- Tiny check. Take $q = (1, 0.5)$, $k = (0.8, 0.6)$ and $0.5$ radians per position. Put $q$ at position 3 and $k$ at position 2: the score is 1.0612. Put them at positions 5 and 4 (gap still 1): the score is 1.0612 again. Positions 7 and 6: 1.0612.

### 3. Softmax, and what dividing the logits does

- A logit is a raw score before it becomes a probability. Softmax turns logits into probabilities.
- Take logits $2, 1, 0$.

$$
e^{2} = 7.39,\quad e^{1} = 2.72,\quad e^{0} = 1.00,\quad \text{sum} = 11.11
$$

$$
\text{probabilities} = \left(\tfrac{7.39}{11.11},\ \tfrac{2.72}{11.11},\ \tfrac{1.00}{11.11}\right) = (0.665,\ 0.245,\ 0.090)
$$

- In words: the biggest logit gets the biggest share, every share is positive, and the shares add to 1.
- Now divide the logits by a number $T$ before the softmax.
  - $T = 1$: $(0.665, 0.245, 0.090)$, as above.
  - $T = 2$ gives logits $(1, 0.5, 0)$ and probabilities $(0.506, 0.307, 0.186)$. The shares move closer together: flatter.
  - $T = 0.5$ gives logits $(4, 2, 0)$ and probabilities $(0.867, 0.117, 0.016)$. The leader takes almost everything: sharper.
- In words: dividing by a number larger than 1 flattens the choice, and dividing by a number smaller than 1 sharpens it. That number is the temperature, which [Temperature](/docs/bits/llm-for-gen-ai/session-5/temperature) covers.

### 4. Sorting and running totals

- Take eight next-word probabilities for the sentence "The hero opened the chest and found": gold 0.40, a 0.25, treasure 0.15, an 0.10, nothing 0.05, magic 0.03, his 0.015, a dragon 0.005.
- Sorting from biggest to smallest puts the list in the order above.
- A running total (cumulative sum) adds as it goes: $0.40,\ 0.65,\ 0.80,\ 0.90,\ 0.95,\ 0.98,\ 0.995,\ 1.00$.
- In words: the running total after the third word is 0.80, so the first three words cover 80 per cent of the probability.
- Use it to answer "how few words cover at least 80 per cent?". The answer is 3.

### 5. Sampling by probability

- Sampling means picking one item at random, with each item's chance equal to its probability.
- Tiny example with the running totals above. Draw a random number $u$ between 0 and 1.
  - $u$ from 0 to 0.40 picks gold.
  - $u$ from 0.40 to 0.65 picks a.
  - $u$ from 0.65 to 0.80 picks treasure.
- If $u = 0.70$, the pick is treasure.
- In words: the word whose running-total range contains $u$ is the winner, so a word with a wider range is picked more often. Over many draws, gold appears about 40 per cent of the time.
- A fixed random seed makes the draws repeat exactly. That is how the notes make a random experiment reproducible.

### 6. Tokens and the context window

- A token is a piece of text that the model treats as one unit. It can be a whole word, a part of a word, a space or a punctuation mark.
- A made-up illustration: the word "unbelievable" might be cut into 3 tokens, "un", "believ" and "able". Real cuts depend on the tokeniser. See [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization).
- The context window is the largest number of tokens the model can look at in one go: your prompt plus its own reply so far.
- Tiny example. A window of 8 tokens, a prompt of 5 tokens: there is room for at most 3 more tokens.
- In words: if the prompt and reply together reach the limit, the model cannot take in anything more.

### 7. Routing: choosing the top $k$

- "Top-2 of 8" means: score 8 options, keep the 2 with the highest scores, ignore the other 6.
- Take scores $(0.1, 0.5, 0.05, 0.2, 0.05, 0.05, 0.03, 0.02)$. The two largest are 0.5 (option 2) and 0.2 (option 4).
- The two kept scores are often rescaled to add to 1: $0.5 / 0.7 = 0.714$ and $0.2 / 0.7 = 0.286$.
- In words: a router looks at the input, scores every option and passes the input only to the best few. The others do no work for this input.
- The same "keep the best $k$" idea reappears when the model chooses a next word.

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Mixture of experts (MoE) | Many small feed-forward blocks, only a few used per token | Top-2 of 8 |
| Router | A small layer that scores the experts for each token | Scores $(0.1, 0.5, \dots)$ |
| RoPE | Position by rotating queries and keys | Turn by $m\theta$ |
| Autoregressive | One token at a time, each new token joins the input | Reply grows 1, 2, 3 tokens |
| Context window | Most tokens that fit at once | 8 tokens |
| Logit | Raw score before softmax | $(2, 1, 0)$ |
| Greedy decoding | Always take the highest probability | Gold at 0.40 |
| Top-$k$ | Keep only the $k$ best words, then sample | $k = 3$ keeps gold, a, treasure |
| Top-$p$ | Keep the smallest set of words whose total reaches $p$ | $p = 0.80$ keeps 3 words |
| Temperature | A divisor on logits that flattens or sharpens | $T = 2$ flatter, $T = 0.5$ sharper |

## Quick self-test

<details>
<summary><strong>Q1 (Easy).</strong> What does rotating the point $(1, 0)$ by 90 degrees give?</summary>

$(0, 1)$. The length stays 1 and only the direction changes.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is $(2, 1) \cdot (3, 4)$?</summary>

$2 \times 3 + 1 \times 4 = 10$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Logits $(2, 1, 0)$ are divided by 2 before the softmax. Does the top share grow or shrink?</summary>

It shrinks, from 0.665 to 0.506. Dividing by a number larger than 1 flattens the choice.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Probabilities $0.40, 0.25, 0.15, 0.10$ are sorted. What is the running total, and how many words reach at least 0.60?</summary>

The running total is $0.40, 0.65, 0.80, 0.90$. Two words reach 0.65, which is at least 0.60.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A random number $u = 0.30$ is drawn with the ranges from section 5. Which word is picked?</summary>

0.30 is between 0 and 0.40, so the word is gold.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A window is 2,048 tokens and a prompt has 40 tokens. At most how many tokens can the reply have?</summary>

$2048 - 40 = 2008$ tokens.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> In "top-2 of 4" with scores $0.3, 0.1, 0.4, 0.2$, which two are kept and what are the rescaled weights?</summary>

The largest are 0.4 and 0.3. Their sum is 0.7, so the weights are $0.4/0.7 = 0.571$ and $0.3/0.7 = 0.429$.

</details>

## Start here

Go to [Mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts), the first chapter of the session, then [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope). The attention worked examples are the last chapter: [Attention worked examples](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples).
