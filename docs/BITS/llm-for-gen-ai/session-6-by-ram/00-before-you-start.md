---
id: "bits-llm-ram-s6-start"
title: "Before you start"
sidebar_label: "Before you start"
sidebar_position: 0
slug: "/bits/llm-for-gen-ai/session-6-by-ram/before-you-start"
description: "Find your place in the five-part reading order and revisit the prerequisite from Session 5 you need."
tags: ["bits", "llm-inference"]
---

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 6 · Prof. Prasad P. Ramanathan · 5 December 2026.

## Before you start

- If you have just finished Session 5, start with [From the next token to the first memory bottleneck](/docs/bits/llm-for-gen-ai/session-6-by-ram/decoding-and-prefill). The five numbered chapters follow the discussion in order. The revision sheet after them collects the exercises.
- If choosing the next token feels unclear, trace one iteration of [autoregressive generation](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation) and compare [greedy, top-k and top-p decoding](/docs/bits/llm-for-gen-ai/session-5/decoding).
- If matrix notation gets in the way, revisit the [Session 5 attention numerical](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples). You will use a query to score keys and use the resulting weights to mix values.

## Follow the class

- [From the next token to the first memory bottleneck](/docs/bits/llm-for-gen-ai/session-6-by-ram/decoding-and-prefill). Why a thesaurus matters to greedy decoding, and why the apple prompt can be processed differently from the answer.
- [Inside the KV cache, one token at a time](/docs/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache). First trace the last row for **The dog bit**. Then build the two caches for **The cat sat**, and check what changes on a real model.
- [What fits on the GPU, and what has to move?](/docs/bits/llm-for-gen-ai/session-6-by-ram/gpu-memory). Put each bandwidth on the correct link. Work from the number of parameters to the number of cards, then resolve what a **2 GB** cache means.
- [Speculative decoding, from a comma to a corrected word](/docs/bits/llm-for-gen-ai/session-6-by-ram/speculation-and-paging). Start with the comma after **However**. Walk through **Paris**, then the **mat** rejection, and answer the questions about what the target actually saves.
- [PagedAttention, the final draft correction and revision questions](/docs/bits/llm-for-gen-ai/session-6-by-ram/paged-attention). Allocate scattered blocks, find the ninth token, and return to the corrected phrase **Actions speak louder than words** before the revision questions.

## Where to go next

- Continue with [From the next token to the first memory bottleneck](/docs/bits/llm-for-gen-ai/session-6-by-ram/decoding-and-prefill).
