---
id: bits-llm-s1-prereqs
title: "Before you start: language models, tokens and embeddings"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/session-1/before-you-start
description: "The background ideas (counting, probability, bytes, vectors, tables, sine and cosine, training) that make the first session on language models, tokenization and embeddings easy to follow."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in everyday words and with small numbers, the background you need so that nothing in session 1 comes as a surprise.

:::tip Before you start

- Reading time: about 20 minutes. You need only school arithmetic.
- After this page you can multiply probabilities, count the most frequent pair in a list, and read a vector and a table of numbers.
- After this page you can say what "training" means and recognise the session's key words before you meet them.

:::

:::note Added for this site

The background on this page is added to support the session. It is not class material, and it will not be examined on its own.

:::

## What the session builds on

Session 1 turns text into numbers and then asks a model to predict the next piece of text. Every step uses one small idea from school mathematics.

```mermaid
flowchart LR
  A["Counting and<br/>frequency"] --> T["Tokenization<br/>and BPE"]
  B["Characters<br/>and bytes"] --> T
  P["Probability"] --> L["Language models<br/>and the chain rule"]
  V["Vectors and<br/>cosine similarity"] --> E["Embeddings"]
  M["Tables and<br/>shapes"] --> E
  S["Sine and cosine"] --> E
  N["Training and<br/>parameters"] --> L
  N --> E
  T --> E
  L --> E
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Counting and frequency | Tally how often things occur and find the most common | General background |
| Probability | A number from 0 to 1 for how likely something is; multiply for "and" | General background |
| Characters and bytes | Text is stored as numbers from 0 to 255 | General background |
| Vectors and cosine similarity | A list of numbers; cosine says how alike two lists point | General background |
| Tables and shapes | A grid of numbers with rows and columns | General background |
| Sine and cosine | Two smooth waves that repeat | General background |
| Training and parameters | A model is a set of numbers adjusted to shrink its error | [NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer) |

## The ideas, one at a time

### Counting and frequency

**In simple words.** Think of a supermarket receipt. You want to know which item you bought most often, so you tally each item. The item with the biggest tally is the most frequent one. A word that appears 10 times in a document has a frequency of 10.

**A tiny example.** A corpus (a collection of text) holds five words with these counts: hug 10, pug 5, pun 12, bun 4, hugs 5. How often do the letters "u" then "g" sit side by side? They do in hug (10), pug (5) and hugs (5), so the pair is seen $10 + 5 + 5 = 20$ times. The pair "u" then "n" is in pun (12) and bun (4), so 16 times. The first pair wins.

**Why this session needs it.** Byte-pair encoding repeatedly merges the most frequent pair, as in [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization).

**Check yourself.**

<details>
<summary>The word "cat" appears 7 times and "cats" 3 times. How often is the pair "a" then "t" seen?</summary>

Both words contain "at", so $7 + 3 = 10$ times.

</details>

### Probability and multiplying probabilities

**In simple words.** A probability is a number from 0 (never) to 1 (always) for how likely something is. A fair coin lands heads with probability 0.5. When two things must both happen, you multiply their probabilities. All the possible outcomes of one choice add up to 1.

**A tiny example.** You guess a three-word sentence. The first word is right with probability 0.5, the second with 1.0 given the first, and the third with 0.4 given the first two. The whole sentence has probability:

$$
0.5 \times 1.0 \times 0.4 = 0.2
$$

which is 0.2. Each step only needs the words before it. Multiplying numbers below 1 always makes the result smaller, so long sentences get very small probabilities.

**Why this session needs it.** The chain rule of a language model is exactly this product, in [Introduction to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms).

**Check yourself.**

<details>
<summary>A next word has probabilities 0.6 and 0.3 for two candidates. What is left for all other words together?</summary>

The probabilities sum to 1, so the rest share $1 - 0.6 - 0.3 = 0.1$.

</details>

### Characters, bytes and numbers behind text

**In simple words.** A computer stores everything as numbers. A byte is one number from 0 to 255 (256 possible values). Each plain English letter fits in one byte. Letters from other scripts, or accented ones, take two or more bytes. Think of a postal code: every address ends up as a short code, and the code is what the machine reads.

**A tiny example.** The letter "m" is stored as the byte 109. The word "hi" is the two bytes 104 and 105. The letter "é" takes two bytes, 195 then 169, so a four-letter word with one "é" is five bytes long.

**Why this session needs it.** Byte-level BPE starts from the 256 byte values, so no text can be "unknown", in [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization).

**Check yourself.**

<details>
<summary>How many different byte values exist?</summary>

256, the numbers 0 to 255.

</details>

### Vectors, dot product and cosine similarity

**In simple words.** A vector is just a list of numbers, such as `[0.9, 0.1]`. Picture a map: two numbers say how far east and how far north. The dot product multiplies matching positions and adds them. Cosine similarity divides the dot product by the lengths of both vectors, so it measures the angle between them. It is near 1 when two lists point the same way and near 0 when they are unrelated.

**A tiny example.** Take cat $[0.9, 0.1]$, dog $[0.8, 0.2]$ and apple $[0.1, 0.9]$. The dot product of cat and dog is $0.9 \times 0.8 + 0.1 \times 0.2 = 0.74$. Each length is the square root of the sum of squares. Dividing gives a cosine of $0.991$, so they are very alike. For cat and apple the dot product is $0.18$ and the cosine is $0.220$.

**Why this session needs it.** An embedding is a vector, and similar words have a high cosine, in [Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings).

**Check yourself.**

<details>
<summary>What is the dot product of $[1, 2]$ and $[3, 4]$?</summary>

$1 \times 3 + 2 \times 4 = 11$.

</details>

### Tables of numbers, rows and shapes

**In simple words.** A matrix is a table of numbers with rows going across and columns going down. Its shape is rows by columns, so a table with 6 rows and 3 columns is "6 by 3". Looking up a row is like finding a name in a phone book by its position: you ask for row 2 and read the numbers on it.

**A tiny example.** A table E has three rows (one per word) and two columns:

$$
E = \begin{bmatrix} 0.1 & 0.2 \\ 0.4 & 0.9 \\ 0.7 & 0.3 \end{bmatrix}
$$

$E$ is $3 \times 2$. The list of row numbers $[1, 2]$ fetches rows 1 and 2, and stacks them into a new table $X$ of shape $2 \times 2$: $[0.4, 0.9]$ over $[0.7, 0.3]$. The number of rows grows with the text length, but the columns stay at 2.

**Why this session needs it.** The embedding layer is a table lookup whose output has one row per token, in [Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings).

**Check yourself.**

<details>
<summary>A table has 50,000 rows and 768 columns. How many numbers does it hold?</summary>

$50\,000 \times 768 = 38\,400\,000$.

</details>

### Sine and cosine as position tags

**In simple words.** Sine and cosine are two smooth waves that rise and fall forever, like the height of a child on a swing. Feed in a number (an angle in radians) and each gives back a value between -1 and 1. Different positions along the wave give different pairs of values, so the pair works as a tag for "where am I".

**A tiny example.** At 0, sine is $0$ and cosine is $1$. At 1, sine is $0.8415$ and cosine is $0.5403$. So the tag for position 0 is $[0, 1]$ and for position 1 is $[0.8415, 0.5403]$. The two tags differ, which is all a position tag has to do.

**Why this session needs it.** The original Transformer builds its positional encoding from sines and cosines, in [Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings).

**Check yourself.**

<details>
<summary>What are the sine and cosine of position 0?</summary>

Sine is 0 and cosine is 1.

</details>

### Training, parameters and the Transformer

**In simple words.** A model is a machine with many adjustable dials called parameters. Training shows the model examples, measures how wrong its answer is, and turns the dials a little to shrink the error. Repeat this millions of times. It is like a cook adjusting salt after each taste.

**A tiny example.** A toy model predicts a bill as $w$ times the number of items. With 3 items the true bill is 12, so the best dial is $w = 4$. If $w = 1$ the model says 3, which is 9 too low, so training raises $w$. A table of 6 words by 3 numbers has 18 parameters, and training adjusts all of them.

**Why this session needs it.** The embedding table and the Transformer are trained together with the language model, as the [NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer) and [Questions and answers](/docs/bits/llm-for-gen-ai/session-1/questions) explain. Attention and the Transformer come from your deep-learning course.

**Check yourself.**

<details>
<summary>A table has 5 rows and 4 columns. How many parameters does it have?</summary>

$5 \times 4 = 20$.

</details>

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Language model | A model that gives a probability to the next token | After "the" it favours "cat" over "banana" |
| Chain rule | Sentence probability is the product of next-token probabilities | $0.5 \times 1.0 \times 0.4 = 0.2$ |
| Token | A piece of text the model reads as one unit | "un" is a subword of "unhappiness" |
| Vocabulary | The full list of tokens a model knows | 50,000 entries, each with an ID |
| BPE | Build the vocabulary by merging the most frequent pair, again and again | u and g become "ug" |
| Merge rule | One learned "glue these two" instruction | (h, ug) becomes "hug" |
| Byte-level BPE | BPE that starts from the 256 byte values | "m" is always byte 109 |
| Token ID | The position of a token in the vocabulary | "fox" is ID 2 |
| Embedding | A vector that captures the meaning of a token | cat is $[0.9, 0.1]$ |
| Positional encoding | Numbers added to say where a token sits | position 1 adds $[0.8415, 0.5403, 0.01, 1.0]$ |

## Quick self-test

<details>
<summary><strong>Q1.</strong> A word appears 12 times and another 4 times, and both contain the pair "u" then "n". How often is the pair seen?</summary>

$12 + 4 = 16$ times.

</details>

<details>
<summary><strong>Q2.</strong> Three next-token steps have probabilities 0.5, 0.5 and 0.2. What is the sentence probability?</summary>

$0.5 \times 0.5 \times 0.2 = 0.05$.

</details>

<details>
<summary><strong>Q3.</strong> Why can a byte-level tokenizer never meet an unknown character?</summary>

Every text is a sequence of bytes, and all 256 byte values are in the starting vocabulary.

</details>

<details>
<summary><strong>Q4.</strong> What does a cosine similarity near 1 between two embeddings suggest?</summary>

The two tokens have similar meanings.

</details>

<details>
<summary><strong>Q5.</strong> A text of 4 tokens is looked up in a table with 3 columns. What shape is the result?</summary>

$4 \times 3$: one row per token, 3 numbers each.

</details>

<details>
<summary><strong>Q6.</strong> Why is a position tag needed at all?</summary>

The model otherwise sees tokens without order, so the same words in a different order would look identical.

</details>

<details>
<summary><strong>Q7.</strong> Is the embedding table fixed by hand or learned?</summary>

It is learned: its numbers are parameters, adjusted during training with the rest of the model.

</details>

## Start here

Begin with [Introduction to LLMs and Generative AI](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms). When you want a one-page summary of the whole session, open the [session 1 cheatsheet](/docs/bits/llm-for-gen-ai/session-1/cheatsheet).
