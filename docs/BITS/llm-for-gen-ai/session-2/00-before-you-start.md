---
id: bits-llm-s2-prereqs
title: "Before you start: pre-training, scaling laws and domain adaptation"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/session-2/before-you-start
description: "The background ideas (big numbers, logarithms, softmax, gradient descent, set overlap, power laws and compute) and the session 1 refreshers that make session 2 on pre-training easy to follow."
tags: [bits, prerequisites]
---

**In one line.** This page gives you, in everyday words and with small numbers, the background and the session 1 ideas that session 2 takes for granted.

:::tip Before you start

- Reading time: about 25 minutes. Session 1 should be done first: [Introduction to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms), [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) and [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings).
- After this page you can read numbers such as `5.88e23`, compute a loss from a probability and take one gradient-descent step by hand.
- After this page you can explain overlap between two documents and a straight line on a log-log chart, and you will know the session's vocabulary in advance.

:::

:::note Added for this site

The background here is added to support the session. It is not class material, and it will not be examined on its own.

:::

## What the session builds on

Session 2 asks how a base model is trained, on what data, at what size and at what cost, and how to specialise it for a field.

```mermaid
flowchart LR
  S1["Session 1<br/>tokens, embeddings,<br/>next-token prediction"] --> LH["LM head<br/>and softmax"]
  SM["Softmax"] --> LH
  LG["Logarithms"] --> OBJ["Pre-training<br/>objectives, loss"]
  LH --> OBJ
  GD["Gradient descent<br/>and learning rate"] --> OBJ
  SJ["Set overlap"] --> DATA["Pre-training data"]
  BN["Big numbers"] --> SCL["Scaling laws"]
  PL["Power laws"] --> SCL
  CP["Compute"] --> SCL
  GD --> DA["Domain adaptation"]
  OBJ --> DA
  SCL --> REC["Recipes and costs"]
  DATA --> REC
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Big numbers and scientific notation | `1.4e12` means 1.4 times 10 twelve times over | General background |
| Logarithms and exponentials | The log asks "what power gives this number" | General background |
| Next-token prediction and softmax | A model scores every token, and softmax turns scores into probabilities | [Introduction to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms) |
| Tokens and the embedding table | Text becomes IDs, and IDs pick rows of a table | [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings) |
| Gradient descent and learning rate | Nudge each weight downhill by a small step | General background |
| Set overlap | Shared items divided by all items | General background |
| Power laws and log scales | A straight line when both axes are logarithmic | General background |
| Compute: parameters, FLOPs, GPU-hours | Counting the work and the machine time | General background |

The Transformer itself (attention, encoder and decoder) comes from your deep-learning course, with a refresher in the [NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer).

## The ideas, one at a time

### Big numbers and scientific notation

**In simple words.** Scientists write very large numbers with a power of ten, the way a bank statement says "1.2 million" rather than twelve digits. `1e12` means 1 followed by 12 zeros, and `1.4e12` is 1.4 times that. The letters K, M, B and T stand for thousand, million, billion and trillion.

**A tiny example.** A model with 70B parameters has $70 \times 10^9 = 7 \times 10^{10}$ of them. It trains on 1.4T tokens, which is $1.4 \times 10^{12}$. Divide: $(1.4 \times 10^{12}) / (7 \times 10^{10}) = 20$ tokens for every parameter. Multiply by 6 as a rule of thumb for compute: $6 \times 7 \times 10^{10} \times 1.4 \times 10^{12} = 5.88 \times 10^{23}$.

**Why this session needs it.** Parameters, tokens and compute are all quoted this way in [Scaling Laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws).

**Check yourself.**

<details>
<summary>How many tokens is 15T, written as a power of ten?</summary>

$15 \times 10^{12}$, which is $1.5 \times 10^{13}$.

</details>

### Logarithms and exponentials

**In simple words.** The natural logarithm, written $\ln$, undoes the exponential `exp`. It answers: "e raised to what power gives this number?". For a probability below 1 the log is negative, so we flip the sign and use $-\ln p$. This is a "surprise" score. A sure thing ($p = 1$) scores 0, and a long shot scores a lot.

**A tiny example.** If the model gave the true next token probability 0.5, the loss is $-\ln 0.5 = 0.6931$. At probability 0.25 it is 1.3863, and at 0.9 only 0.1054. Now go back with `exp`: $\exp(1.3863) = 4$. That "4" is called perplexity, the number of equally likely choices the model is torn between.

**Why this session needs it.** Cross-entropy loss and perplexity are built from these two, in [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives).

**Check yourself.**

<details>
<summary>Is the loss bigger when the true token had probability 0.9 or 0.1?</summary>

0.1: its loss is 2.3026, against 0.1054 for 0.9. A lower probability on the truth means a bigger loss.

</details>

### Next-token prediction and softmax (refresher)

**In simple words.** Session 1 showed that a language model, given the tokens so far, gives a probability to every possible next token. The model first produces one raw score (a logit) per vocabulary token. Softmax then turns the scores into positive numbers that sum to 1: raise e to each score, then divide by the total. See [Introduction to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms).

**A tiny example.** Three scores, `[2, 1, 0]`. Raise e to each: 7.389, 2.718 and 1.000, which add up to 11.107. Divide each by 11.107 and you get 0.665, 0.245 and 0.090. They sum to 1, and the biggest score keeps the biggest share.

**Why this session needs it.** The first chapter follows a hidden state through the unembedding matrix and softmax, in [Positional encoding, the language-modelling head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length).

**Check yourself.**

<details>
<summary>Do softmax outputs ever sum to something other than 1?</summary>

No. Dividing by the total forces the sum to be exactly 1.

</details>

### Tokens and the embedding table (refresher)

**In simple words.** The tokenizer splits text into tokens, each with an ID, as in [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization). The embedding table E has one row per vocabulary token, and an ID picks its row, as in [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings). A table of V rows and d columns is "V by d". Multiplying a 1 by d vector by a d by V table gives 1 by V: one score per token.

**A tiny example.** With 6 tokens and $d = 3$, $E$ is $6 \times 3$, which is 18 numbers. A hidden state $h$ of shape $1 \times 3$ times $E$ turned on its side ($3 \times 6$) gives $1 \times 6$, six scores. Reusing $E$ this way instead of a second table is called weight tying, and it saves those 18 numbers.

**Why this session needs it.** The unembedding step reuses E, in [the LM head chapter](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length).

**Check yourself.**

<details>
<summary>E is 100 by 8. What shape is the score row for one hidden state?</summary>

1 by 100: one score for each of the 100 tokens.

</details>

### Gradient descent and the learning rate

**In simple words.** Training adjusts a model's numbers (weights) to make the loss smaller. The gradient says which way is uphill for each weight. You step the opposite way, downhill, by a small amount. The step size is the learning rate. It is like walking down a foggy hill: feel the slope, take a step, repeat.

**A tiny example.** Let the loss be $(w - 5)^2$ and start at $w = 2$. The slope is $2 \times (2 - 5) = -6$, so the loss falls if $w$ rises. With a learning rate of 0.1, the new $w$ is $2 - 0.1 \times (-6) = 2.6$. The next slope is $-4.8$, so $w$ becomes 3.08. The steps shrink as you near the bottom at 5.

**Why this session needs it.** Pre-training and continued pre-training use a learning-rate schedule (small, rising, then falling), in [Domain adaptation and continued pre-training](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation).

**Check yourself.**

<details>
<summary>What happens if the learning rate is set far too large?</summary>

The steps overshoot the bottom and the loss can bounce or grow instead of falling.

</details>

### Set overlap (Jaccard similarity)

**In simple words.** To compare two documents, treat each as a set of its words or phrases. Overlap is the number of shared items divided by the number of different items in both together. It runs from 0 (nothing shared) to 1 (identical). Think of two guest lists: the overlap is how many names appear on both, out of everyone invited to either.

**A tiny example.** Set A holds the items a, b, c and d, and set B holds c, d and e. They share 2 items (c, d). Together they hold 5 different items (a, b, c, d, e). The overlap is $2 / 5 = 0.4$.

**Why this session needs it.** Removing near-duplicate web pages compares such sets, in [Pre-training data pipeline and data annealing](/docs/bits/llm-for-gen-ai/session-2/pre-training-data).

**Check yourself.**

<details>
<summary>Two identical documents have what overlap?</summary>

1: shared and total are the same items, so the ratio is 1.

</details>

### Power laws and log scales

**In simple words.** A power law says that when one thing grows by a fixed factor, another changes by a fixed factor too. On a chart where both axes count in multiples of 10 (a log-log chart), that relationship is a straight line. This is why researchers can fit a line to small experiments and extend it to a big one.

**A tiny example.** Let $y = x^{-0.5}$. At $x = 1$, $y = 1$. At $x = 100$, $y = 0.1$. At $x = 10{,}000$, $y = 0.01$. Every 100 times more $x$ cuts $y$ by 10 times, so equal steps on the log axis give equal drops. In the chapter, loss falls by about 16% for each 10 times more parameters, because $10^{-0.076}$ is 0.839.

**Why this session needs it.** Kaplan's and Chinchilla's scaling laws are power laws, in [Scaling Laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws).

**Check yourself.**

<details>
<summary>In $y = x^{-0.5}$, what is $y$ at $x = 4$?</summary>

The power $-0.5$ means one over the square root: $1 / 2 = 0.5$.

</details>

### Compute: parameters, FLOPs and GPU-hours

**In simple words.** A parameter is one learned number. A FLOP is one floating-point operation, such as one multiply or one add. A GPU is a chip that does many of these at once, and GPU-hours is the number of chips times the hours they ran, like worker-hours on a building site. Costs are quoted in these units.

**A tiny example.** Multiplying a $3 \times 3$ table by a vector of 3 takes 9 multiply-adds. Each multiply-add is 2 FLOPs, so that is 18 FLOPs. A run on 2,048 GPUs for 57 days is $2{,}048 \times 57 \times 24 = 2{,}801{,}664$ GPU-hours, about 2.8 million.

**Why this session needs it.** Compute-optimal training and the Llama 3 and Qwen3 costs are expressed this way, in [Pre-training recipes, costs and what comes out](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes).

**Check yourself.**

<details>
<summary>100 GPUs run for 10 days. How many GPU-hours is that?</summary>

$100 \times 10 \times 24 = 24{,}000$.

</details>

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Pre-training | The first, largest training stage: next-token prediction on a huge corpus | A base model that only continues text |
| Self-supervised learning | The labels are cut out of the input text itself | Input "model", label "learns" |
| Teacher forcing | In training, feed the true previous token, not the model's guess | Position 3 sees the real word 2 |
| Cross-entropy and perplexity | The average of `-ln p` for the true token, and its exponential | Loss 1.3863 gives perplexity 4 |
| De-duplication | Keep one copy of repeated text | The same story on 50 sites |
| Annealing | The last stage: learning rate falls to 0 while the best data is upsampled | Llama 3's final stage |
| Scaling law | A smooth rule for how loss falls as parameters, tokens or compute grow | Loss falls about 16% per 10 times more parameters |
| Compute-optimal | The cheapest split of compute that reaches a given loss | About 20 tokens per parameter |
| Continued pre-training | Keep pre-training an existing model on new text | Llama 3 8B on finance text |
| Catastrophic forgetting | New training overwrites what the model knew | A finance-only model forgets general facts |
| Base model and instruct model | Straight out of pre-training, and after post-training | Qwen3-8B-Base and Llama-3.1-8B-Instruct |

## Quick self-test

<details>
<summary><strong>Q1.</strong> Write 5.88e23 in words.</summary>

5.88 times 10 to the power 23, which is 588 followed by 21 zeros.

</details>

<details>
<summary><strong>Q2.</strong> The true token has probability 0.5. What is the loss?</summary>

$-\ln 0.5 = 0.6931$.

</details>

<details>
<summary><strong>Q3.</strong> Softmax of `[0, 0]` gives what?</summary>

`[0.5, 0.5]`, because both scores are equal and the shares must sum to 1.

</details>

<details>
<summary><strong>Q4.</strong> A learning rate of 0.1 and a slope of -6. By how much does the weight change, and in which direction?</summary>

It rises by 0.6, because the step is minus the learning rate times the slope.

</details>

<details>
<summary><strong>Q5.</strong> Why compare documents as sets before removing duplicates?</summary>

A shared-over-total score tells you how much two documents overlap, so near copies can be flagged.

</details>

<details>
<summary><strong>Q6.</strong> What straight line do power laws make, and why does that help?</summary>

A straight line on log-log axes, so small cheap runs can be extended to a large run.

</details>

<details>
<summary><strong>Q7.</strong> What is the difference between a base model and an instruct model?</summary>

The base model only continues text. The instruct model has had post-training to follow instructions.

</details>

<details>
<summary><strong>Q8.</strong> Why does continued pre-training need replay of general data?</summary>

To stop catastrophic forgetting: a share of old data keeps the loss asking for the old skills.

</details>

## Start here

Begin with [Positional encoding, the language-modelling head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length). When you want a one-page summary of the whole session, open the [session 2 cheatsheet](/docs/bits/llm-for-gen-ai/session-2/cheatsheet).
