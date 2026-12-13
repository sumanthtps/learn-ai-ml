---
id: bits-llm-ram-s8-start
title: "Before you start: what the revision class takes for granted"
sidebar_label: "Before you start"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/session-8-by-ram/before-you-start
description: "How to use the Session 8 revision notes: what is inside the mid-semester scope, the shape arithmetic you need, a pencil-and-paper warm-up, and how to answer a numerical or conceptual question."
tags: [bits, llm-inference, prerequisites]
---

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026.

**In one line.** Session 8 is a revision class: it walks through eight sample questions that show the style of the mid-semester paper, then sweeps through Sessions 1 to 7 to point out where the slides already hold worked examples.

:::tip Before you start

- Reading time for this page: about 15 minutes. After it you can:
  - say what is inside and outside the mid-semester scope;
  - multiply two matrices on paper and predict the result shape;
  - follow a numerical answer from the first line to the last.

:::

:::note Added for this site

- The preparation here is added to support the session. It is not class material.
- Class content starts at [Weight tying and the language-model head](/docs/bits/llm-for-gen-ai/session-8-by-ram/weight-tying).

:::

## What is in scope

- The revision class itself is **fully inside** the mid-semester scope. Everything covered in it indicates what the paper will look like.
- Content from Sessions 1 to 7 is in scope, **except model compression**: quantisation and knowledge distillation (see [Session 7, chapters 4 and 5](/docs/bits/llm-for-gen-ai/session-7-by-ram/quantisation)).
- **In scope**: FlashAttention, MQA, GQA and MLA.
- The slide numbers quoted in the recording come from another copy of the deck. Go by topic, not by slide number.

## Shape arithmetic in thirty seconds

- An $a \times b$ matrix times a $b \times c$ matrix gives $a \times c$. The inner numbers must match and then vanish.
- A one-hot row $1 \times 6$ times a $6 \times 3$ table gives $1 \times 3$: it picks one row.
- The transpose swaps rows and columns: $6 \times 3$ becomes $3 \times 6$.
- Check any shape answer by writing the chain: $[1 \times d] \times [d \times V] = [1 \times V]$.

## A warm-up

1. Multiply $[1 \times 4096]$ by $[4096 \times 50000]$. Result: $[1 \times 50000]$.
2. Count weights in a $50000 \times 4096$ table: $50000 \times 4096 = 204{,}800{,}000$.
3. Divide $768$ by $12$: $64$.
4. Take the minimum of $1800$ and $4096 - 2400$: $1696$.

## How to answer

- For a **numerical**: write the formula, substitute, show each step, state the unit, then say what the result means.
- For a **conceptual** question: answer in two or three short lines. The model answers for the sample questions are two to three lines long, so do not write more.
- When a question adds a strange word, find the diagram behind it. Most of the time the question is only about matrix shapes.

## Where to go next

- Start with [Weight tying and the language-model head](/docs/bits/llm-for-gen-ai/session-8-by-ram/weight-tying).
