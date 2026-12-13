---
id: bits-llm-ram-s8-tying
title: "Weight tying and the language-model head: shapes from token to logits"
sidebar_label: "1 · Weight tying"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/session-8-by-ram/weight-tying
description: "Sample question 1 worked in full: the shapes of the embedding and unembedding matrices, how a one-hot vector picks a row, how the hidden state becomes logits and probabilities, what weight tying saves and costs, and which position's logits generate the next token."
tags: [bits, llm, revision]
---

import Infographic from '@site/src/components/Infographic';
import BitsLmHeadLab from '@site/src/components/viz/BitsLmHeadLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026.

**In one line.** The embedding matrix $E$ has one row per vocabulary word, the output layer uses its transpose when the weights are tied, and every step of the question is a matrix shape you can check on paper.

:::tip Before you start

- [Before you start](/docs/bits/llm-for-gen-ai/session-8-by-ram/before-you-start) for the shape arithmetic.
- [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings) and [the language-model head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length) from Sessions 1 and 2.
- Reading time: about 40 minutes. After this chapter you can:
  - state the shape of every matrix from token to probabilities for a given $V$ and $d$;
  - define weight tying, count the parameters it saves and name its cost;
  - say which position's logits produce the next token, and why.

:::

:::note Source and status

- Follows the first hour of the class of 12 December 2026, including the scope announcement, and uses slides 3 to 7 of the sample-question deck.
- Code ran with Python 3.12 and NumPy. The lab is an existing lab from Session 2, re-checked here.

:::

## In 30 seconds

- A hotel has a key cabinet with one hook per room (the embedding). The same cabinet, read the other way round, tells you which room a returned key belongs to (the output layer).
- Weight tying says: use one cabinet for both jobs.
- It halves the hooks, and the system learns a little less well.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Vocabulary $V$ | The number of distinct tokens | 50,000 |
| Model dimension $d$ | The width of each token vector | 4,096 |
| Embedding matrix $E$ | One row per token, $d$ numbers each | $[V \times d]$ |
| Unembedding matrix | Turns a hidden state back into scores per token | $E^{T}$, $[d \times V]$ |
| Logits $u$ | One raw score per vocabulary token | $[1 \times V]$ |
| Weight tying | Using $E^{T}$ as the output matrix | One matrix stored |

## Scope of the paper

- A message from the module coordinator said that quantisation and the other model-compression topics are **not part of the mid-semester**. The coordinator's email was reposted on the course team.
- Restated scope: everything up to and including **GQA, MQA and MLA** is in. Model compression, **quantisation and distillation**, is out.
- The reason: one of the five divisions of the course is running behind and cannot complete that topic.
- The slide numbers quoted aloud refer to another copy of the deck. The rule is by topic.
- **The revision session is fully in scope.** It revises the topics of the first seven lectures and illustrates the kind of questions likely in the mid-semester.

:::note Correction

- The recording renders "weight tying" as "wait time" and "weight time". The topic is **weight tying**.

:::

## Sample question 1: the language-model head, embeddings and weight tying

- The question: an LLM has a vocabulary of $|V| = 50{,}000$ tokens, which in the most naive sense you can think of as 50,000 distinct words. The model dimension is $d = 4{,}096$. The model uses **weight tying** between its input embedding matrix and its output (LM head) projection.

### (a) Shapes of $E$ and the unembedding matrix

- The vocabulary has 50,000 entries and each is projected to a model of dimension 4,096.
- So the embedding matrix has **50,000 rows**, one per word, and **4,096 columns**:

$$
E \in \mathbb{R}^{|V| \times d} = [50{,}000 \times 4{,}096], \qquad E^{T} \in \mathbb{R}^{d \times |V|} = [4{,}096 \times 50{,}000]
$$

- In words: $E$ is "words by features" and its transpose is "features by words".

A quick recap of where this table comes from, using simple word-based tokenisation:

- Each word is a token. The vocabulary gives each token an ID, say alphabetical order: brown, dog, fox and so on.
- A new sentence is split into tokens and each becomes its ID. In the course example, "the" is row 7, "quick" row 6 and "brown" row 0, so the sentence becomes 7, 6, 0.
- Those IDs pick rows of the embedding matrix. In the small course figure the model dimension is only 3, so the table was 50,000 by 3 there. Here the width is 4,096.

<Infographic
  src="/img/bits-llm-ram-s8/weight-tying.svg"
  alt="Three boxes in a row. Embedding E of shape 50,000 by 4,096. Transformer blocks giving a hidden state of shape 1 by 4,096. Unembedding E transpose of shape 4,096 by 50,000 giving logits of shape 1 by 50,000. Below: untied 409.6 million weights, tied 204.8 million."
  caption="Where to look: 1. the three shapes left to right. 2. the two green lines at the bottom: one matrix stored, 204.8 million weights saved."
/>

### (b) One-hot vector times $E$

- Given a one-hot input vector of shape $[1 \times |V|]$ for one token, the operation is **one-hot vector times $E$**.
- For a given token, the vector is very sparse: out of $V$ columns only one holds a 1. If "quick" is the token, its position holds the 1 and everything else is 0.
- Multiply it by $E$:

$$
[1 \times |V|] \times [|V| \times d] = [1 \times d] = [1 \times 4{,}096]
$$

- In words: multiplying by a one-hot vector just **selects the row** of $E$ for that token. The result is that token's $d$-dimensional embedding.

The slide draws it by hand:

<Infographic
  src="/img/bits-llm-ram-s8/s8-onehot.png"
  alt="A handwritten sketch: a one-hot row vector of length V times a V by d matrix equals a 1 by d row, labelled the token embedding for the input token."
  caption="Where to look: 1. the long row on the left, mostly zeros with one 1. 2. the tall matrix in the middle. 3. the short row on the right: the token embedding."
/>

### (c) From the hidden state to probabilities

- After the final Transformer block $L$, the hidden state at position $N$ has shape $[1 \times d]$.
- The operation producing the **logit vector** is the hidden state times $E^{T}$:

$$
u = h^{(L)}_{N} \cdot E^{T}, \qquad [1 \times d] \times [d \times |V|] = [1 \times |V|]
$$

- So $u$ has **50,000 entries**: one score per vocabulary token.
- The function that turns $u$ into probabilities is **softmax**:

$$
y_i = \frac{e^{u_i}}{\sum_j e^{u_j}}
$$

- In words: exponentiate each score and divide by the total, so the 50,000 numbers become probabilities that add to 1.
- Then a decoding rule (greedy, top-k or top-p) picks the next token from $y$.
- The chosen token ID is mapped back to the vocabulary to give the actual word.

### (d) Define weight tying, and one benefit

- Normally the input embedding matrix and the output matrix are **two different matrices**: a $W_{in}$ of shape $50{,}000 \times 4{,}096$ and a $W_{out}$ of shape $4{,}096 \times 50{,}000$. In most commercial models they have no relationship.
- The shapes are exact inverses of each other, or one output could not be made per input.
- **Weight tying**: $W_{out}$ is simply the transpose of $W_{in}$. The same set of numbers is used, in transposed form, for the output.
- So only **one matrix is stored in memory**.

Count the parameters:

1. One matrix: $50{,}000 \times 4{,}096 = 204{,}800{,}000$ weights, about 205 million.
2. Untied: two matrices, $204.8\text{ M} + 204.8\text{ M} = 409.6\text{ M}$.
3. Tied: one matrix, $204.8\text{ M}$.
4. Saving: **$|V| \times d \approx 205$ million parameters**.

- In words: tying halves the parameters of the embedding and output pair.

:::note Correction

- The recording says "204 million". The product is $204.8$ million. The slide's "$\approx 205$ M" is the same number rounded.

:::

The slide lists three benefits:

- A substantial **memory and storage saving**.
- The **same semantic space** is used for reading and for writing tokens, which typically helps generalisation.
- **Faster training and convergence**, because both directions of the mapping are optimised together through shared weights.

And the cost, from a published experiment quoted in the discussion:

- Weight tying almost always results in **worse training performance**: higher **training loss and validation loss**.
- Training or convergence is quicker because there are fewer parameters.
- So there is a trade: fewer parameters and faster convergence, but a higher final error.

:::warning Not confirmed

- A figure of "about 80 to 85 percent of the accuracy" was mentioned for one experiment. No source was named, so it is not repeated as a fact on this site. The reliable statement is the direction: lower memory, higher loss.

:::

### (e) Which position's logits generate the next token?

- During generation, the logits at the **last position** $N$ are used.
- Reason: with **causal masking** in a decoder-only model, the hidden state at position $N$ has already taken in all earlier tokens. It carries the distribution of the next token given all the previous tokens.
- This answer has nothing to do with weight tying. It is a general fact about the language-model head.

## A reader's doubt: does fewer parameters mean faster training or slower?

### Is it a contradiction that tying trains faster and also loses accuracy?

- Claim: tying cuts parameters, so training converges sooner, yet the loss is higher. That seems to contradict a common feeling that tied weights should be harder to train.
- Consider two models. One has 200 million parameters and one has 400 million.
  - The 200 million model may stop improving at an error of 0.1 whether you train it for 100 or 200 epochs.
  - The 400 million model may be at 0.01 after 100 epochs, still improving, and reach about 0.005 after more.
- So the **larger model trains longer** but reaches a **lower error**. The **smaller model stops sooner** but at a **higher error**. That is why a very large model is expected to beat a small one.

### What if the parameter count is held equal?

- Take the objection seriously: suppose 4 input parameters and 4 output parameters without tying, against shared parameters with tying.
- Without tying, changing something on the output side does not disturb the input side, so each can reach its best value separately.
- With tying, changing a weight for the output also changes the input side. Each update affects both jobs, so reaching the same error should take longer.
- The reply: that objection holds when you compare **equal** parameter counts. The statement compares a **halved** parameter count against a full one, where the smaller model plateaus higher.
- Both pictures agree on the direction of the cost: **tying gives a higher loss**.

### Does the output still map to words?

- Yes. Tying changes nothing about the mapping from token IDs to words. The only thing that changes is that $W_{out} = W_{in}^{T}$.

### How should this be treated in the exam?

- Do not get bogged down by the term. Weight tying was an **experiment**: what happens if the output matrix is the transpose of the input matrix? It saves computation and parameters, and loses some accuracy.
- Questions of this kind add a small hypothesis. Interpret what it could mean. The intuition is usually about matrix shapes, and how they bear on parameter count and compute.
- Focus on the diagram of the Transformer blocks and be thorough on the blocks. Then the question becomes easy.
- Questions are written to be analytical, so that grading is simple and nobody needs to write pages to fill an answer sheet.

## Code you can run

First a tiny table with $V = 6$ and $d = 3$ so you can see the numbers. The one-hot row should select one row of $E$.

```python
import numpy as np

V, d = 6, 3
E = np.arange(V * d, dtype=float).reshape(V, d)
one_hot = np.zeros((1, V))
one_hot[0, 2] = 1
embedding = one_hot @ E
print("E shape", E.shape, "one-hot shape", one_hot.shape, "embedding", embedding, "equals row 2:", bool((embedding == E[2]).all()))

h = np.array([[0.1, 0.0, 0.2]])
logits = h @ E.T
print("hidden", h.shape, "E.T", E.T.shape, "logits", logits.shape, logits)
probs = np.exp(logits - logits.max())
probs = probs / probs.sum()
print("probabilities", probs.round(4), "sum", round(float(probs.sum()), 4))

V, d = 50000, 4096
one = V * d
print("one matrix", one, "weights")
print("untied", 2 * one, "tied", one, "saved", one)
print("bf16 megabytes for one matrix", one * 2 / 1e6)
```

**Reading the output.**

- `embedding [[6. 7. 8.]] equals row 2: True`: the one-hot vector selected row 2.
- `logits (1, 6)`: one score per token. `[0.4 1.3 2.2 3.1 4. 4.9]` is the hidden state dotted with each row of $E$, the same matrix read as $E^{T}$.
- The probabilities add to `1.0`. The largest logit, 4.9, gets the largest share, `0.5961`.
- `one matrix 204800000`: the 204.8 million of the slide. Untied is twice that, tied once, saving `204800000`.
- `409.6` megabytes is one matrix in 2-byte numbers. Tying saves that much memory.

**Line by line.**

- `E.T` is the unembedding matrix. No second table exists in the tied case.
- The last block does arithmetic only. It never allocates the 50,000 by 4,096 matrix.

## Lab: tied against separate head

<BitsLmHeadLab />

**What each control does.**

- **h dim 1, 2, 3**: the three numbers of the hidden state.
- **temperature**: divides the logits before softmax.
- **head weights**: "tied to E" or "separate matrix". It changes the parameter count in the last line.
- **show data**: the table of logits and probabilities.

**Try it yourself.**

1. Keep the defaults ($h = [1.0, 0.5, 0.0]$). The probabilities are `dog` 0.478, `fox` 0.281, `brown` 0.111. The last line shows 18 parameters for the tied head ($6 \times 3$). Switch to "separate matrix": 36.
2. Set $h$ to $[0, 0, 1]$. `dog` is still the top token at 0.568. Set $h$ to $[-1, 0, 0]$: now `over` leads at 0.738. The hidden state decides the winner, and the same $E$ rows are used.
3. Raise temperature to 3 and watch the bars flatten. Tying does not change this, since temperature acts after the logits.

## Common mistakes

1. **Writing the unembedding matrix as $[V \times d]$.**
   - It feels right because it is the same matrix.
   - Instead: the output multiplies $[1 \times d]$ on the left, so it must be $[d \times V]$, the transpose.
2. **Saying weight tying makes the model train slower because of shared weights.**
   - It feels right because shared weights interact.
   - Instead: the usual statement is fewer parameters, quicker convergence and a higher final loss.
3. **Using the first position's logits for generation.**
   - It feels right because the first token comes first.
   - Instead: use the last position, which has seen everything before it.
4. **Forgetting softmax.**
   - It feels right because logits look like scores.
   - Instead: logits are raw and need softmax to become probabilities.

## Practice questions

:::note Added for this site

- Part (a) to (e) above is the class's own question. These extra questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> $V = 32{,}000$ and $d = 2{,}048$. State the shapes of $E$ and the output matrix, and the number of weights in $E$.</summary>

- $E$: $[32000 \times 2048]$. Output matrix: $[2048 \times 32000]$.
- Weights in $E$: $32000 \times 2048 = 65{,}536{,}000$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does a one-hot vector times $E$ do?</summary>

- It selects the row of $E$ for that token: the token's embedding.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With weight tying and the numbers of Q1, how many parameters do the embedding and output together use, tied and untied?</summary>

- Untied: $2 \times 65{,}536{,}000 = 131{,}072{,}000$.
- Tied: $65{,}536{,}000$. The saving is $65{,}536{,}000$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> The hidden state has shape $[1 \times 4096]$. Give the operation to logits, the logit shape and the function to probabilities.</summary>

- Multiply by $E^{T}$ of shape $[4096 \times 50000]$ to get $[1 \times 50000]$.
- Apply softmax.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Give one benefit and one cost of weight tying in two lines.</summary>

- Benefit: about 205 million fewer parameters in the example, less memory.
- Cost: published experiments report a higher training and validation loss.

</details>

## Go deeper

- A blog post by Sebastian Raschka is cited for the loss result. It was not re-opened for this page.

## Check yourself

- I can write every shape from one-hot token to probabilities.
- I can compute the parameters saved by weight tying.
- I can explain why the last position's logits are used.

## Where to go next

- Next: [Multi-head attention shapes](/docs/bits/llm-for-gen-ai/session-8-by-ram/multi-head-shapes).
- Related: [the language-model head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length).
