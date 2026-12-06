---
id: "bits-llm-ram-s6-memory"
title: "What fits on the GPU, and what has to move?"
sidebar_label: "3 · GPU memory and bandwidth"
sidebar_position: 3
slug: "/bits/llm-for-gen-ai/session-6-by-ram/gpu-memory"
description: "Trace memory traffic, count the cards for 175 billion parameters and separate per-user caches from shared weights."
tags: ["bits", "llm-inference"]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 6 · Prof. Prasad P. Ramanathan · 5 December 2026.

## Follow one weight from memory to the arithmetic

- The fox example measured how much time we saved by keeping earlier keys and values. There is a second question. Even with those rows ready, how fast can the GPU get hold of the numbers it needs?
- Start outside the GPU. The CPU has its own main memory (DRAM). Data can travel from the host to the GPU across a connection such as PCI Express (PCIe). Once loaded, the weights can stay in the GPU’s device memory (VRAM).
- Now follow a weight **inside** the GPU. It lives in device memory, travels across the memory interface, reaches fast storage close to the arithmetic units, and is used in a calculation. This trip happens during generation even when the weights were loaded onto the GPU long ago.
- Put the three illustrative bandwidths beside the three places they describe:
  - **64 GB/s** is the example rate for the host connection.
  - **2 TB/s** is the example rate for getting data from device memory to the chip.
  - **19 TB/s** illustrates movement within fast on-chip memory. It measures bytes per second. Arithmetic throughput would have different units.
- Think again of the four-lane road narrowing at a bridge. Widening the road *after* the bridge does little for cars still waiting to cross. Faster arithmetic can likewise leave more units waiting for their next weight.

<Infographic src="/img/bits-llm-ram-s6/bridge.svg" alt="The host link, device memory interface and on-chip path have different bandwidths." caption="Start where the weights already live. Which link must they cross again for the next generated token?" />

## If a card says 80 GB, which part has 80 GB?

- The **80 GB** on the example A100 refers to the capacity of its device memory. That number answers “How much can I keep here?” The rate in **TB/s** answers “How quickly can I read it?” A large store can still take time to read.
- Separate the storage from the components that do multiplication. **High-bandwidth memory (HBM)** is a type of device memory. The GPU has a path from it to faster on-chip storage. **Static RAM (SRAM)** stores data close to the compute units. The compute units perform the arithmetic.
- **But 64 GB/s is slower than 2 TB/s. Why call the second link the bottleneck?** Trace the path of the *next* token. With the model resident on the GPU, its weights have already crossed the host link. The next pass needs to read those weights from GPU memory again.
- **So are the processors actually idle?** They can be. If the on-chip side could consume data at the illustrated 19 TB/s and the next batch arrives at 2 TB/s, it has to wait. If the model is offloaded to the host, trace the host link again because the premise has changed.

## Why change precision between training and inference?

- During training, a model updates its weights. A **gradient** says how a small change to a weight would change the loss. Rounding a small update away, or overflowing a large gradient, can change training. FP32 and FP16 are floating-point formats using 32 and 16 bits per value.
- A difference in a far decimal place illustrates the concern about precision. There is no universal “tenth decimal” rule: what survives rounding depends on the format and the magnitude of the number.
- During inference the model uses the learned weights to generate a result. **Quantisation** represents values with fewer bits. A weight using fewer bytes takes less space and fewer bytes must cross the memory interface. Check the resulting predictions as well as the space saved.

## What has to fit? Work both memory budgets

- Begin with two entries in the budget: **model weights** and **the growing KV cache**. A 7-billion-, 8-billion- or 175-billion-parameter model has a different weight budget even before the first user arrives. Models with trillions of parameters make this distinction more pronounced.
- **7 billion parameters at 16 bits.** Sixteen bits are two bytes. Multiply 7 billion by 2 bytes and the weights occupy **14 GB**. In this example reserve **2 GB** for keys and values together. Add 14 and 2 to get **16 GB**. These are decimal gigabytes.
- A **40 GB A100** has enough capacity for those two entries for the Llama 2 7B example. An **8B** model at the same precision uses **16 GB for weights alone**. That also leaves room on a 40 GB card, but how much cache fits depends on the requests.
- **175 billion parameters at 16 bits.** Multiply 175 by 2 to get **350 GB** of weights. With the example **9 GB** cache, the total is **359 GB**. Four 80 GB devices give 320 GB. Five give 400 GB. Five is the minimum by this arithmetic.
- The calculation assumes weights and cache can be divided across devices. Leave space in an actual deployment for temporary tensors and the runtime. The 2 GB and 9 GB are allowances for two worked examples, not fixed properties of those parameter counts.

<Infographic src="/img/bits-llm-ram-s6/weights.svg" alt="Two memory budgets put the weight bytes and the combined KV-cache allowance beside the available GPU capacity." caption="Cover the cache allowance first and calculate the weights. Then uncover the allowance and count the cards." />

- This is why building and serving large models is infrastructure-intensive. More cards bring purchase cost, electricity demand and heat that a data centre must remove. Training adds further storage and compute demands.
- The comparison with **Moore’s law** raises a practical question: will waiting for the next generation make a larger system cheaper to buy? A trend in transistor density does not promise a lower selling price for the next accelerator. Capacity, power and cooling still belong in the estimate.

## Now count the trips, not just the bytes that fit

- At **FP32**, each parameter takes four bytes. **70 billion × 4 bytes = 280 GB** of weights. Fitting that model solves the capacity question. It still leaves a large set of weights to read during a forward pass.
- Suppose the answer itself is **500 tokens** long. Ordinary autoregressive generation makes 500 dependent next-token decisions. The first can come from prefill. Each later one depends on which token was chosen just before it. A 500-token *prompt* is different: all of its positions are already known.
- Which limit are we facing?
  - **Capacity:** can the weights, active caches and working space fit at the same time?
  - **Bandwidth:** if they fit, can the device move the required bytes quickly enough for a step?
  - **Compute:** once the bytes arrive, can the device perform all the arithmetic in time?
- A larger model changes the weight bill. A longer context expands the cache. More users can keep more caches live at once. Any of the three limits can matter, even though the single-request decode example spends much of its time moving weights.
- To compare optimisations, ask three questions in sequence: **Which resource does it save? During which phase does it help? When must the choice be made?** A model design may be fixed during training, weights may be converted at loading, and a serving engine can make a fresh choice at runtime.
  - KV caching was the first improvement. Paging, like memory management in an operating system, helps place and reuse the available cache space.
  - Grouped-query attention and multi-query attention change how query heads share keys and values. FlashAttention changes how the attention calculation moves data. Quantisation changes the representation. Distillation trains a smaller model to imitate a larger one.
  - The two techniques developed next here are **speculative decoding** and **paged attention**. The other techniques belonged to the follow-on class, moved from 19 December to the evening of 6 December 2026.

## Why reload the weights if they are static?

- Return to a single generated token. The GPU reads weights, computes, and produces a token. **Why can’t it just keep everything in the compute unit and carry on?** The full weight set need not fit in the small, fast storage beside the arithmetic. Old tiles give way to other tiles as computation moves through the layers.
- **But the weights have not changed. What changes for the next calculation?** The input token and its context. The new position produces a new key row and a new value row. Write those into device memory. On the next step, the query needs the previous rows as well as the newly appended ones.
- A **K cache** and a **V cache** are two distinct arrays. Saying “the KV cache” is convenient, but one contains keys used to score matches and the other contains the values to mix.
- **Does the 2 GB allowance belong to each user?** The model weights can be shared across users. Each independent conversation has its own contextual state, so budget for the active sequences. A fresh conversation does not get the previous user’s history.
- **And does 2 GB mean 2 GB for K plus another 2 GB for V?** In the earlier estimate it is the **sum** of both for the example context. This distinction is separate from the question of how many users are active.

## Where to go next

- Continue with [Speculative decoding, from a comma to a corrected word](/docs/bits/llm-for-gen-ai/session-6-by-ram/speculation-and-paging).
