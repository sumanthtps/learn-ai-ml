---
id: bits-llm-s3-prereqs
title: "Before you start: fine-tuning and LoRA"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/session-3/before-you-start
description: "The session 2 refreshers and the background ideas (JSON records, weight updates, matrix products, and rank) that make session 3 on fine-tuning and LoRA easy to follow."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in everyday words and with small numbers, what session 3 on fine-tuning takes for granted, including the ideas from sessions 1 and 2.

:::tip Before you start

- Reading time: about 25 minutes. Session 2 should be done first, especially [Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes) and [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation).
- After this page you can multiply a matrix by a vector, say what the rank of a matrix is.
- After this page you can read one training record in JSON form and take a weight-update step by hand.

:::

:::note Added for this site

The background here is added to support the session. It is not class material, and it will not be examined on its own.

:::

## What the session builds on

Session 3 starts from a base model and asks how to change it cheaply: with instruction data, with a small trainable add-on.

```mermaid
flowchart LR
  P2["Session 2<br/>base model and<br/>pre-training"] --> FT["Fine-tuning types"]
  FS["Few-shot prompting"] --> FT
  GD["Weight updates"] --> FT
  FG["Catastrophic<br/>forgetting"] --> FT
  JS["JSON records"] --> IFT["Instruction<br/>fine-tuning"]
  FT --> IFT
  FT --> PEFT["PEFT and<br/>adapters"]
  MV["Matrix times<br/>vector"] --> LORA["LoRA"]
  RK["Rank and<br/>factors"] --> LORA
  PEFT --> LORA
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Few-shot prompting | Show the model examples inside the prompt | General background |
| JSON and JSONL records | One labelled example as named fields, one per line | General background |
| Base model and instruct model | Pre-training gives a text continuer, post-training makes it follow instructions | [Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes) |
| Weights and weight updates | Training nudges numbers; you can also add or average them | [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation) |
| Catastrophic forgetting | New training can overwrite old skills | [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation) |
| Matrix times vector | A table of weights turns an input list into an output list | General background |
| Rank and factors | A big table may hold little information, so two thin tables can rebuild it | General background |

## The ideas, one at a time

### Few-shot prompting and in-context learning

**In simple words.** A new colleague does a task better when you show two finished examples first. A language model works the same way. You put a few worked examples in the prompt, then your real question, and the model copies the pattern with no change to its weights. This is in-context learning.

**A tiny example.** The prompt "Great film: positive. Awful plot: negative. Loved it:" ends where the model should write "positive". The examples took up space in the prompt, and the model forgets them on the next call. If you ask the same thing a thousand times, you pay for those examples a thousand times.

**Why this session needs it.** This limit is the reason to fine-tune, in [Fine-tuning types](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types).

**Check yourself.**

<details>
<summary>Does few-shot prompting change the model's weights?</summary>

No. The examples live only in the prompt, so nothing persists after the call.

</details>

### JSON and JSONL records

**In simple words.** JSON is a way to write a record as named fields, like a form with labelled boxes: `{"name": "Asha", "age": 30}`. JSONL ("JSON lines") puts one such record on each line of a text file, so a program can read a million records one at a time. Quotes surround names and text, and a colon joins each name to its value.

**A tiny example.** One training example for question answering can be the record with three fields: `instruction` ("Answer using only the context."), `input` (a context and a question) and `output` (the answer). A file of two examples is two lines, each a full record. Splitting the record into fields lets you swap in a new model's chat format later without rewriting the data.

**Why this session needs it.** Instruction data is stored this way, in [Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning).

**Check yourself.**

<details>
<summary>A JSONL file has 500 lines. How many records is that?</summary>

500: one record per line.

</details>

### Base model and instruct model (refresher)

**In simple words.** Pre-training teaches a model to continue text from a huge corpus, and the result is a base model. Ask it a question and it may continue with more questions. Post-training then teaches it to follow instructions, and that gives an instruct model. See [Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes) and [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives).

**A tiny example.** Prompt: "What is the capital of France?". A base model may continue "What is the capital of Spain?", because that is what text on a quiz page looks like. An instruct model answers "Paris". Qwen3-8B-Base is an example of a base model and Meta-Llama-3.1-8B-Instruct of an instruct model.

**Why this session needs it.** Fine-tuning is the step that turns one into the other, in [Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning).

**Check yourself.**

<details>
<summary>Which one is trained only to predict the next token on a huge corpus?</summary>

The base model.

</details>

### Weights, weight updates and averaging

**In simple words.** The weights are the numbers a model has learned. Training changes each one by a small step against its gradient: $w_{t+1} = w_t + \Delta w$ (new weight, old weight, change), where the change is minus the learning rate times the gradient. The learning rate is the step size, as in [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation). Because weights are just numbers, you can also add two sets of them or average them.

**A tiny example.** A weight is 0.50, its gradient is 2.0 and the learning rate is 0.1. The change is $-0.1 \times 2.0 = -0.2$, so the new weight is 0.30. Now two fine-tuned models hold 0.2 and 0.6 for the same weight. Their average is $(0.2 + 0.6) / 2 = 0.4$. For a second weight with values 1.0 and 3.0 the average is 2.0.

**Why this session needs it.** Full fine-tuning updates every weight and LoRA stores only the change, in [Fine-tuning types](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types) and [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora). Averaging weights belongs to model merging, in [session 4](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging).

**Check yourself.**

<details>
<summary>The learning rate is 0.01 and the gradient is -4. What is the change in the weight?</summary>

$-0.01 \times (-4) = +0.04$, so the weight rises by 0.04.

</details>

### Catastrophic forgetting (refresher)

**In simple words.** When you train a model hard on new data, it can lose what it knew before, like a student who crams one subject and forgets another. The loss only asks about the new data, so nothing protects the old skills. [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation) showed replay, a careful learning rate and PEFT as three brakes.

**A tiny example.** After training on finance text only, a model that once answered "who is the Prime Minister of India" no longer can. Adding 25 general sequences to every 100 (25% replay) keeps the old loss in the picture.

**Why this session needs it.** Keeping the base weights frozen is the main motivation for adapters and LoRA, in [PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters).

**Check yourself.**

<details>
<summary>Name one way to reduce catastrophic forgetting.</summary>

Replay general data, lower the learning rate, or freeze the base weights and train a small add-on (PEFT).

</details>

### Matrix times vector

**In simple words.** A layer of a network takes an input list $x$ and a table of weights $W$, and produces an output list $h$. Each output number is a row of $W$ multiplied position by position with $x$ and summed. Think of a recipe card: each row says how much of each ingredient goes into one dish.

**A tiny example.** Let $W = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $x = \begin{bmatrix} 5 \\ 6 \end{bmatrix}$. First output: $1 \times 5 + 2 \times 6 = 17$. Second: $3 \times 5 + 4 \times 6 = 39$. So $h = \begin{bmatrix} 17 \\ 39 \end{bmatrix}$. If a second table $\Delta W = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$ also acts on $x$, it gives $\begin{bmatrix} 6 \\ 5 \end{bmatrix}$, and the sum is $\begin{bmatrix} 23 \\ 44 \end{bmatrix}$. That is "$Wx$ plus $\Delta W x$", the form LoRA uses.

**Why this session needs it.** LoRA keeps $W$ frozen and adds the output of a small side path, in [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora).

**Check yourself.**

<details>
<summary>With $W = \begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}$ and $x = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$, what is $h$?</summary>

First: $2 \times 1 + 0 \times 1 = 2$. Second: $0 \times 1 + 3 \times 1 = 3$. So $h = \begin{bmatrix} 2 \\ 3 \end{bmatrix}$.

</details>

### Rank and low-rank factors

**In simple words.** The rank of a table is how many truly different rows it holds. If every other row is just a multiple of one row, the table carries one row's worth of information, and its rank is 1. Such a table can be rebuilt from two thin tables multiplied together, like a multiplication grid built from a column of row-heights and a row of column-widths.

**A tiny example.** Take the $3 \times 3$ table $\begin{bmatrix} 10 & 20 & 30 \\ 20 & 40 & 60 \\ 5 & 10 & 15 \end{bmatrix}$. Row 2 is $2 \times$ row 1 and row 3 is $0.5 \times$ row 1, so the rank is 1. Storing it takes 9 numbers. As a column $\begin{bmatrix} 1 \\ 2 \\ 0.5 \end{bmatrix}$ times a row $\begin{bmatrix} 10 & 20 & 30 \end{bmatrix}$ it takes $3 + 3 = 6$. For a $4096 \times 4096$ table the saving is large: 16,777,216 numbers, against $4096 \times 8 + 8 \times 4096 = 65\,536$ with factors of width 8, which is 0.39%.

**Why this session needs it.** LoRA trains the two thin tables instead of the full one, in [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora).

**Check yourself.**

<details>
<summary>Rows $\begin{bmatrix} 1 & 2 \end{bmatrix}$ and $\begin{bmatrix} 3 & 6 \end{bmatrix}$: what is the rank?</summary>

1, because row 2 is $3 \times$ row 1.

</details>

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Fine-tuning | Train an already pre-trained model further for a purpose | Continued pre-training, full fine-tuning, PEFT |
| SFT and IFT | Training on labelled input-output pairs, and on instruction-response pairs | Llama 2-Chat, Llama 3.1 Instruct |
| Self-Instruct | A model writes new instructions from a few seed tasks | 175 seeds grow to 52K, filtered |
| PEFT | Tune only a small part of the model to save compute and memory | Adapters, LoRA |
| Adapter | A small trainable module inserted into a frozen Transformer | Down-projection, nonlinearity, up-projection, residual |
| LoRA | Learn the weight change as two thin tables | $\Delta W = W_A W_B$ |
| Rank $r$ | The width of the two thin tables | $r = 8$ |

## Quick self-test

<details>
<summary><strong>Q1.</strong> Why does few-shot prompting not replace fine-tuning when the same task runs a million times?</summary>

The examples occupy context on every call and nothing is kept in the weights.

</details>

<details>
<summary><strong>Q2.</strong> A weight is 1.0, its gradient 0.5 and the learning rate 0.2. What is the new weight?</summary>

$1.0 - 0.2 \times 0.5 = 0.9$.

</details>

<details>
<summary><strong>Q3.</strong> $W = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$ and $x = \begin{bmatrix} 7 \\ 8 \end{bmatrix}$. What is $Wx$?</summary>

$\begin{bmatrix} 7 \\ 8 \end{bmatrix}$, because this is the identity table.

</details>

<details>
<summary><strong>Q4.</strong> How many numbers do two thin factors of widths $100 \times 2$ and $2 \times 100$ hold, against the $100 \times 100$ table?</summary>

$200 + 200 = 400$, against 10,000.

</details>

<details>
<summary><strong>Q5.</strong> What does LoRA keep frozen, and what does it train?</summary>

It freezes the original weights and trains only the two small matrices that form the change.

</details>

## Start here

Begin with [Fine-tuning types](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types). When you want a one-page summary of the whole session, open the [session 3 cheatsheet](/docs/bits/llm-for-gen-ai/session-3/cheatsheet).
