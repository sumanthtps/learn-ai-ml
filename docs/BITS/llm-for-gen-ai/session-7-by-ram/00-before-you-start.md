---
id: bits-llm-ram-s7-start
title: "Before you start: what Session 7 takes for granted"
sidebar_label: "Before you start"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/session-7-by-ram/before-you-start
description: "The background for Session 7 with tiny worked numbers: softmax and its maximum trick, the GPU memory levels, what exact and approximate mean, rounding to integers, low-rank factors, and teacher and student models."
tags: [bits, llm-inference, prerequisites]
---

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 7 · Prof. Prasad P. Ramanathan · 6 December 2026.

**In one line.** Session 7 finishes the inference-optimisation topic: it makes attention cheaper in memory trips (FlashAttention), shrinks the KV cache (MQA, GQA, MLA) and shrinks the model itself (quantisation, distillation).

:::tip Before you start

- Read the two chapters of Session 6 that this class continues: [the KV cache by hand](/docs/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache) and [what fits on the GPU](/docs/bits/llm-for-gen-ai/session-6-by-ram/gpu-memory).
- Reading time for this page: about 20 minutes. After it you can:
  - do a softmax by hand and say why subtracting the maximum is safe;
  - name the two memory levels inside a GPU and say which one is slow;
  - round a number to an integer grid and measure the error.

:::

:::note Added for this site

- The background here is added to support the session. It is not class material.
- Class content starts at [Which cost does each method attack?](/docs/bits/llm-for-gen-ai/session-7-by-ram/cost-map).

:::

## What the session builds on

```mermaid
flowchart LR
  SM["Softmax by hand"] --> FA["FlashAttention<br/>and online softmax"]
  MEM["VRAM, HBM, SRAM"] --> FA
  KV["KV cache"] --> GQA["MQA, GQA, MLA"]
  LR["Low-rank factors"] --> GQA
  RND["Rounding to integers"] --> Q["Quantisation"]
  TS["Teacher and student"] --> KD["Distillation"]
```

## Softmax by hand, and the maximum trick

- Softmax turns a list of scores into weights that add to 1.
- Take scores $2, 1, 3$.
  1. Exponentiate: $e^{2} = 7.389$, $e^{1} = 2.718$, $e^{3} = 20.086$.
  2. Add them: $30.193$.
  3. Divide each: $0.2447$, $0.0900$, $0.6652$.
- In words: bigger scores get bigger shares, and the shares add to 1.
- The denominator needs **every** score in the row. This is the fact FlashAttention has to work around.
- Subtract the largest score first: scores become $-1, -2, 0$. The weights are the same, because top and bottom shrink by the same factor $e^{3}$.
- In words: subtracting the maximum changes nothing in the answer and stops $e^{1000}$ from overflowing.

## The memory levels inside a GPU

- **VRAM**: large, holds the model weights and the KV cache.
- **HBM link**: the road between VRAM and the compute units. Its speed limits many steps.
- **SRAM**: tiny and very fast, next to the compute units.
- Moving a number across the HBM link costs far more time than doing arithmetic on it.

## Exact and approximate

- An **exact** method gives the same numbers as the plain method. Only the route differs.
- An **approximate** method gives different numbers, and you check how close they are.
- Session 7 sorts every method into one of these two bins. It is the most testable idea of the class.

## Rounding to integers

- Take $-1.95$ and a grid with steps of $1 / 11.76$. Then $-1.95 \times 11.76 = -22.93$, which rounds to $-23$.
- Going back: $-23 / 11.76 = -1.956$. The difference from $-1.95$ is the **rounding error**.
- In words: fewer bits means a coarser grid and a bigger error.

## Low-rank factors

- An $8 \times 8$ matrix has 64 numbers.
- Write it as an $8 \times 2$ matrix times a $2 \times 8$ matrix: $16 + 16 = 32$ numbers.
- This is the idea behind [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora). MLA reuses it for the cache.

## Teacher and student

- A **teacher** is a large model. A **student** is a small model trained to copy it.
- This is different from the draft and target models of [speculative decoding](/docs/bits/llm-for-gen-ai/session-6-by-ram/speculation-and-paging).

## Where to go next

- Start the class: [Which cost does each method attack?](/docs/bits/llm-for-gen-ai/session-7-by-ram/cost-map).
