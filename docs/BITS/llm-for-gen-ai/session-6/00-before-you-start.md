---
id: bits-llm-s6-prereqs
title: "Before you start: bytes, memory speed, keys and values, probability ratios, blocks, rounding"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/session-6/before-you-start
description: "The background ideas (bytes and precision, memory against speed, keys and values, a probability ratio, memory blocks, a stable softmax, rounding to a grid, teacher and student) that make session 6 on the KV cache, GPU memory, speculative decoding, PagedAttention, FlashAttention, quantisation and distillation easy to follow."
tags: [bits, prerequisites]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** This page explains, with tiny numbers, what session 6 takes for granted: how many bytes a number takes, why moving data can cost more than using it, what keys and values are, a probability ratio and `min(1, ratio)`, memory blocks, a softmax that does not overflow, rounding to a grid, and a teacher that trains a student.

:::tip Before you start

- Reading time: about 30 minutes. Session 5 should be done first, especially [Autoregressive generation](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation) and [Decoding](/docs/bits/llm-for-gen-ai/session-5/decoding).
- After this page you can compute the memory of a model from its parameter count and precision.
- After this page you can turn bytes and bandwidth into a time, and read a ratio of two probabilities as a chance.
- After this page you can round a list of numbers to a small integer grid and measure the error.

:::

:::note Added for this site

- The background here is added to support the session.
- It is not class material, and it will not be examined on its own.
- Every number was computed in Python (numpy 2.5.5, 5 Dec 2026).
- The five pictures come from the lecture deck for the session and are explained in the chapters that use them.

:::

## What the session builds on

- Session 6 has two parts: why generating text is slow and memory-hungry, and the techniques that fix it.

```mermaid
flowchart LR
  BY["Bytes and<br/>precision"] --> BN["Bottlenecks and<br/>GPU memory"]
  SP["Memory against<br/>speed"] --> BN
  KV["Keys and values"] --> KC["KV cache"]
  KC --> BN
  RT["Probability ratio<br/>min(1, q/p)"] --> SD["Speculative<br/>decoding"]
  BL["Memory blocks"] --> PF["PagedAttention and<br/>FlashAttention"]
  SM["Stable softmax"] --> PF
  RD["Rounding to a grid"] --> QD["Quantisation and<br/>distillation"]
  TS["Teacher and student"] --> QD
  BN --> SD
  BN --> PF
  BN --> QD
```

| Prerequisite | One line | Used in |
| --- | --- | --- |
| Bytes and precision | A number takes 4, 2, 1 or half a byte | [Bottlenecks](/docs/bits/llm-for-gen-ai/session-6/bottlenecks), [Quantisation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression) |
| Memory against speed | Time to move data is bytes divided by bandwidth | [Bottlenecks](/docs/bits/llm-for-gen-ai/session-6/bottlenecks) |
| Keys and values | Past tokens give the same keys and values every step | [KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache) |
| Probability ratio | $\min(1, q/p)$ is a chance between 0 and 1 | [Speculative decoding](/docs/bits/llm-for-gen-ai/session-6/speculative-decoding) |
| Memory blocks | Fixed-size pieces waste little | [PagedAttention](/docs/bits/llm-for-gen-ai/session-6/paged-flash) |
| Stable softmax | Subtract the maximum before $e^x$ | [FlashAttention](/docs/bits/llm-for-gen-ai/session-6/paged-flash) |
| Rounding to a grid | Scale, round, scale back | [Quantisation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression) |
| Teacher and student | A small model learns from a big one's probabilities | [Distillation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression) |
| Latency and throughput | Time for one answer against answers per second | all chapters |

## The ideas, one at a time

### 1. Bytes and precision

- A byte is 8 bits. A number stored in FP32 (32-bit floating point) takes 4 bytes.
- FP16 takes 2 bytes. INT8 (8-bit integer) takes 1 byte. INT4 takes half a byte, since two 4-bit numbers share one byte.
- A model with 7 billion weights is 7 billion numbers.
- Memory is the count times the bytes:

$$
\text{memory (GB)} = N_{\text{billions}} \times \text{bytes per number}
$$

- In words: a billion numbers of one byte each is one gigabyte, so billions of numbers times bytes per number is gigabytes.
- For 7 billion weights: FP32 gives 28 GB, FP16 gives 14 GB, INT8 gives 7 GB and INT4 gives 3.5 GB.
- Halving the bytes halves the memory. From FP32 to INT4 the saving is 8 times.
- A small trap: one GB is $10^9$ bytes, and one GiB is $2^{30}$ bytes. The 14 GB of the FP16 model is 13.04 GiB.

### 2. Memory against speed

- A chip has two limits: how fast it can calculate, and how fast it can fetch numbers from memory.
- Memory speed is bandwidth: bytes per second. For example 2 TB/s is 2,000 GB per second.
- Time to move data is bytes divided by bandwidth. Moving 14 GB at 2 TB/s takes $14 / 2 = 7$ ms.
- A handy unit fact: GB divided by TB/s gives milliseconds directly.
- If one token needs all 14 GB moved once, the speed limit is 7 ms per token, about 143 tokens per second.
- In words: if you need every number from the pantry for every dish, the walk to the pantry sets the speed, not the cooking.

### 3. Queries, keys and values, and why they repeat

- In attention, each token makes a query (q), a key (k) and a value (v) by multiplying its vector with three weight matrices.
- A new token's query is compared with the keys of all tokens so far. The scores become weights, and the weights mix the values.
- Tiny example with 2-number vectors. Keys $k_1 = (1,0)$, $k_2 = (0,1)$, $k_3 = (1,1)$, values $v_1 = (2,0)$, $v_2 = (0,2)$, $v_3 = (1,1)$, and a query $q_3 = (1,2)$.
  - Scores $q_3 \cdot k_i$ are $1, 2, 3$.
  - Divide by $\sqrt{2}$: $0.707, 1.414, 2.121$.
  - Softmax gives weights $0.140, 0.284, 0.576$.
  - The output is $0.140 \times (2,0) + 0.284 \times (0,2) + 0.576 \times (1,1) = (0.856, 1.144)$.
- Key fact: $k_1$, $k_2$ and $v_1$, $v_2$ depend only on tokens 1 and 2. They are the same at every later step.
- Counting without a store: to generate 4 tokens you compute keys and values for 1, then 2, then 3, then 4 tokens, which is $1 + 2 + 3 + 4 = 10$ sets. With a store you compute 4 sets.
- For 100 tokens the counts are 5,050 and 100.
- In words: keep what does not change, and compute only the new token's share.

<Infographic src="/img/bits-llm/s6-kv-no-cache.svg" alt="Without a cache, each decoding step recomputes the keys and values of all earlier tokens. Step 1 computes k1 v1. Step 2 computes k1 v1 again and k2 v2. Step 3 repeats k1 v1 and k2 v2 and adds k3 v3. Step 4 repeats k1 to k3 and adds k4 v4. Repeated blocks are dashed red and the only new work is orange. For n generated tokens the work is 1 plus 2 and so on up to n, about n squared over 2, and with a cache it is n." caption="Where to look: 1. the dashed red boxes, repeated work; 2. the single orange box on each row, the only new work; 3. the box on the right, n squared over 2 against n." />

### 4. A probability ratio as a chance

- Two models give a probability to the same word. Call them $p$ (the small model) and $q$ (the big model).
- The ratio $q / p$ says how much more the big model likes the word.
- Example: $p = 0.6$ and $q = 0.3$. The ratio is $0.5$, so the big model likes it half as much.
- A chance cannot be above 1, so cap the ratio: $\min(1, q/p)$.
  - With $p = 0.6$, $q = 0.3$ it is $0.5$. Accept the word half of the time.
  - With $p = 0.6$, $q = 0.9$ the ratio is $1.5$ and the cap makes it $1$. Always accept.
- To act on a chance, draw a random number $u$ between 0 and 1 and accept when $u$ is below the chance. In 100,000 draws with chance 0.5, the accepted share was 0.4999.
- In words: a ratio above 1 means "the big model agrees at least as much", and a ratio below 1 is the share of times to agree.

<Infographic src="/img/bits-llm/s6-spec-draft-target.png" alt="Speculative decoding: a small, cheap draft model guesses the next few tokens, and the large target model checks all the guesses in a single forward pass, keeping the guesses it agrees with and fixing the first one it does not. A 1B parameter draft model is faster and less accurate, a 70B target model is slower and more accurate. After 'However' a small model could predict the comma. In one panel five draft tokens are all ticked, in the other two are ticked and the third is crossed and resampled." caption="Where to look: 1. the two boxes on the lower left, small and big model; 2. the blue text in the middle, the plan; 3. the two panels on the right, all ticked against a cross at the third token." />

### 5. Memory in fixed blocks

- Suppose a request needs space for 10 tokens, and memory is handed out in blocks of 4 tokens.
- It needs $\lceil 10 / 4 \rceil = 3$ blocks, which is 12 slots. Two slots are wasted, 16.7 per cent.
- Compare reserving the maximum length, say 2,048 slots, in one piece in advance. The waste is $(2048 - 10) / 2048 = 99.5$ per cent.
- Blocks need a table that says which block holds which tokens. That is the same idea as pages in an operating system.
- In words: hand out memory in small fixed pieces as it is needed, so the leftover is at most one piece.

<Infographic src="/img/bits-llm/s6-paged-os-analogy.png" alt="Memory management in an operating system compared with the KV cache in vLLM. On the left, processes A and B point to pages of physical memory, page 0 to page 4. On the right, requests A and B point to KV blocks 0 to 4 of the KV cache, in the same pattern." caption="Where to look: 1. the left half, processes sharing pages of physical memory; 2. the right half, requests sharing KV blocks; 3. the matching colours, one owner per block." />

### 6. A softmax that does not overflow

- Softmax turns scores into shares: $\text{softmax}(x)_i = e^{x_i} / \sum_j e^{x_j}$. For $(2, 1, 0)$ the shares are $0.665, 0.245, 0.090$.
- Problem: $e^{1000}$ is too big for a computer number. The naive softmax of $(1000, 1001)$ gives not-a-number.
- Fix: subtract the largest score first. $(1000, 1001)$ becomes $(-1, 0)$, and the shares are $0.269, 0.731$.
- Subtracting the same number from every score does not change the shares.
- In words: only the gaps between scores matter, so measure every score from the biggest one.

### 7. Rounding to a grid

- To store a number in fewer bits, put it on a small grid of whole numbers.
- Recipe, for INT8 (whole numbers from $-127$ to $127$): scale $= \max |w| / 127$, then store $\text{round}(w / \text{scale})$, and read back as stored $\times$ scale.
- Tiny example: weights $0.568, -0.0008, 0.12, -0.31, 0.9$. The largest is $0.9$, so the scale is $0.9 / 127 = 0.00709$.
  - Stored integers: $80, 0, 17, -44, 127$.
  - Read back: $0.5669, 0.0, 0.1205, -0.3118, 0.9$.
  - The largest error is $0.0018$.
- With INT4 (whole numbers from $-7$ to $7$) the scale is $0.9 / 7 = 0.1286$.
  - Stored integers: $4, 0, 1, -2, 7$.
  - Read back: $0.5143, 0.0, 0.1286, -0.2571, 0.9$.
  - The largest error is $0.0537$, 30 times worse.
- In words: fewer grid points means a coarser grid and a bigger rounding error.

<Infographic src="/img/bits-llm/s6-quant-roundtrip.png" alt="A round trip through quantisation. A 3 by 3 grid of FP32 numbers, such as 5.47, 3.08 and minus 7.59, is quantised to INT8 whole numbers such as 64, 36 and minus 89, with 127 for the largest value 10.8, then dequantised back to FP32 values such as 5.44, 3.06 and minus 7.54. Matching numbers share a colour." caption="Where to look: 1. the left grid, original numbers; 2. the middle grid, whole numbers; 3. the right grid, close to the left but not equal, the rounding error." />

### 8. Teacher and student

- A teacher is a big trained model. A student is a small model that we want to train.
- A normal label is one right answer: $(1, 0, 0)$, which means "word 1 is correct".
- A teacher gives a probability for every word, say $(0.7, 0.2, 0.1)$. It says "word 1 is likely, word 2 is possible".
- The student is trained to match the teacher's probabilities, not only the single right answer.
- In words: the teacher's second and third choices tell the student how words relate, which a single label does not.

<Infographic src="/img/bits-llm/s6-distill-teacher-student.jpg" alt="Knowledge distillation: a large teacher model on the left distils knowledge, which is transferred to a smaller student model on the right. Data feeds both models." caption="Where to look: 1. the big network on the left, the teacher; 2. the middle box, knowledge being transferred; 3. the small network on the right, the student; 4. the data box below, shared by both." />

### 9. Latency and throughput

- Latency is how long one request takes to finish.
- Time to first token (TTFT) is the wait until the first generated word appears.
- Time per output token is the gap between later words.
- Throughput is how many tokens per second the whole server produces, across all requests.
- Example: 7 ms per token for one user is 143 tokens per second for that user. A server that handles 16 users together at the same time can make more tokens per second in total, although each user waits a little longer.
- In words: latency is one person's wait, throughput is the whole room's output.

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Prefill | Process the whole prompt at once | 5 prompt tokens in one pass |
| Decode | Make one new token per pass | Token 6, then 7, then 8 |
| KV cache | Stored keys and values of past tokens | $k_1, v_1, k_2, v_2$ kept |
| VRAM | The GPU's own memory | 80 GB |
| Memory bandwidth | Bytes per second from memory | 2 TB/s |
| Draft and target model | A small guesser and a big checker | 1B and 70B |
| Block (page) | A fixed piece of cache memory | 4 tokens |
| Quantisation | Fewer bits per stored number | FP16 to INT8 |
| Distillation | A small model learns from a big one | Teacher and student |

## Quick self-test

<details>
<summary><strong>Q1 (Easy).</strong> How much memory do 13 billion weights take at FP16?</summary>

13 billion times 2 bytes is 26 GB.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How long does moving 20 GB take at 2 TB/s?</summary>

20 GB divided by 2 TB/s is 10 ms.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Generating 5 tokens without a store, how many key-and-value sets are computed in all? And with a store?</summary>

- Without a store: $1 + 2 + 3 + 4 + 5 = 15$ sets.
- With a store: 5 sets.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A small model gives a word probability 0.5 and a big model gives 0.2. With what chance is the word accepted by the rule $\min(1, q/p)$?</summary>

The ratio is $0.2 / 0.5 = 0.4$. The word is accepted with chance 0.4.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A request holds 21 tokens and blocks hold 8 tokens. How many blocks and how many wasted slots?</summary>

- $\lceil 21 / 8 \rceil = 3$ blocks, which is 24 slots.
- The waste is $24 - 21 = 3$ slots.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does subtracting the maximum score not change the softmax shares?</summary>

- Subtracting $m$ multiplies every $e^{x_i}$ by the same factor $e^{-m}$.
- The factor cancels between the top and the bottom of the share.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The weights $0.5, -1.0, 0.25$ are rounded to INT8. What is the scale, and what is stored?</summary>

- The largest absolute value is 1.0, so the scale is $1.0 / 127 = 0.007874$.
- The stored integers are $\text{round}(0.5 / 0.007874) = 64$, $-127$ and $\text{round}(0.25 / 0.007874) = 32$.

</details>

## Start here

Go to [Decoding recap and temperature examples](/docs/bits/llm-for-gen-ai/session-6/decoding-recap), the first chapter of the session, then [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache). The memory chapter is [Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks).
