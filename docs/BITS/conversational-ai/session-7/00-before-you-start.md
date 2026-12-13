---
id: bits-conv-s7-prereqs
title: "Before you start: the small ideas behind hybrid search and RAG"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/conversational-ai/session-7/before-you-start
description: "The background for session 7: cosine in one line, ranks and reciprocal ranks, a natural logarithm, tokens against words, and a vector as a list of numbers, each with a tiny number you can check."
tags: [bits, conversational-ai, prerequisites]
---

**In one line.** This page gives the five small ideas that session 7 takes for granted, each with a number you can check on paper.

:::tip Before you start
- You should have read the session 6 chapters on embeddings and vector search, or know that an embedding is a list of numbers.
- Reading time: about 15 minutes. After this page you can:
  - read a cosine value and say what it tells you;
  - turn a score list into a rank list;
  - compute `1 / (60 + rank)` and a natural logarithm without fear.
:::

## In 30 seconds

- A vector is a list of numbers. Two vectors are close when their cosine is near 1.
- A rank is a position: first, second, third. Fusion adds `1 / (60 + rank)` for each list.
- A natural logarithm shows up in the BM25 rarity score.
- A token is a piece of text a model reads, not always a word.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Vector | A list of numbers | (0.1, 0.5, 0.6) |
| Cosine similarity | How aligned two vectors are, from -1 to 1 | (1, 0) and (1, 1) give 0.707 |
| Rank | A position in a sorted list | The highest score has rank 1 |
| Natural logarithm | The power of e that gives the number | ln(10) = 2.303 |
| Token | A piece of text the model reads | "chunking" may be two tokens |
| Dimension | How many numbers a vector holds | 384 |

## 1. A vector and its cosine

- A vector with two numbers is an arrow on a page. A vector with 384 numbers is the same idea in 384 directions.
- Cosine similarity measures the angle between two arrows, not their length.
- Worked examples:
  1. (1, 2) and (2, 4) point the same way: cosine = **1**.
  2. (1, 0) and (0, 1) are at a right angle: cosine = **0**.
  3. (1, 0) and (-1, 0) point opposite ways: cosine = **-1**.
  4. (1, 0) and (1, 1): the angle is 45 degrees, so cosine = 1 / √2 = **0.7071**.
- In words: 1 means the same direction, 0 means unrelated, -1 means opposite. A sentence search ranks stored sentences by this number.

## 2. A rank is a position

- Sort the documents by score, highest first. The first has rank 1, the second rank 2.
- A document that a list does not return has no rank. It is not rank 0.
- Two different scorers can give very different numbers and the same order. Ranks hide the scale.

## 3. Reciprocal of a rank

- The reciprocal of 61 is 1 / 61 = **0.01639**. The reciprocal of 62 is 0.01613.
- The difference between rank 1 and rank 2 is tiny when the constant 60 is added. That keeps one list from taking over.

## 4. A natural logarithm

- `ln(x)` asks: to what power must e (about 2.718) be raised to give x?
- Tiny numbers: ln(2) = **0.693**, ln(10) = **2.303**, ln(1) = 0.
- A rare word is in few documents, so the ratio inside the logarithm is big and the score is high. A word in every document gives a ratio near 1 and a score near 0.

## 5. Tokens, not words

- A model reads tokens, which are pieces of text. A word may be one token or several.
- Chunk sizes in this session count tokens or characters. The class says it is your choice.
- A 40-word paragraph is about 40 tokens or a few more.

## Check yourself

- I can compute the cosine of (1, 0) and (1, 1).
- I can explain why a missing rank is not rank 0.
- I can say what ln(10) means.

## Where to go next

- Start with [Product quantization and the exact-code problem](/docs/bits/conversational-ai/session-7/product-quantization).
