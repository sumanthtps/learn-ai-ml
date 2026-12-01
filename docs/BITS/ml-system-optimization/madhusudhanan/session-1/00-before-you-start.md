---
id: bits-mlsom-s1-prereqs
title: "Before You Start: Session 1"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/session-1/before-you-start
description: "The small pieces of arithmetic, vocabulary and ideas needed for the first session on ML system optimisation, with tiny examples and one runnable block."
tags: [bits, ml-system-optimization]
---

**In one line.** You need powers and logarithms, fractions, the idea of a vector and a rough feel for a model's size in bytes.

:::note Source and status
- Class of Prof. Madhusudhanan B, 25 October 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Written for this site from what the session uses. Deck: Ses-1 2.pptx, by Praveenkumar Gopagoni.
- Next: [Why optimise ML systems](/docs/bits/mlso-madhusudhanan/session-1/why-optimise).
- Code run with Python 3.12, standard library only.
:::

:::tip Before you start
- Reading time: about 15 minutes.
- After this page you can do the arithmetic the session needs without stopping.
:::

## What you need

- **Powers and logarithms.**
  - $2^{10}=1024$ and $10^{6}$ is a million.
  - $\log_2 n$ asks "how many times can I halve $n$ before I reach 1?"
  - Used in: [Complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency).
- **Fractions and ratios.**
  - A speedup is a ratio of two times. It has no unit.
  - Used in: [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
- **Vectors.**
  - A vector is a list of numbers. The dot product multiplies matching entries and adds.
  - Distance between two vectors uses squares and a square root.
  - Taught in: [Tokens and embeddings](/docs/bits/mlso-madhusudhanan/session-1/tokens-embeddings-llm).
- **Bytes and memory.**
  - One parameter stored in 8 bits takes 1 byte. In 16 bits it takes 2 bytes.
  - $10^{9}$ bytes is 1 GB.
  - Taught in: [Memory, small models and parallelism](/docs/bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism).
- **What a model, a token and a GPU are.** General background.

## Code you can run

The block prints each small fact above.

```python
import math

print("2**10 =", 2 ** 10, " 10**6 =", 10 ** 6)
print("log2(1024) =", math.log2(1024), " log2(1,000,000) =", round(math.log2(1_000_000), 2))
print("sqrt(26) =", round(math.sqrt(26), 3))
print("0.8 / 4 =", 0.8 / 4, " 1 / 0.4 =", 1 / 0.4)
print("1 byte per value, 3e12 values ->", 3e12 / 1e9, "GB")
print("sum of vector [1,2,3] . [4,5,6] =", sum(a * b for a, b in zip([1, 2, 3], [4, 5, 6])))
```

Output:

```text
2**10 = 1024  10**6 = 1000000
log2(1024) = 10.0  log2(1,000,000) = 19.93
sqrt(26) = 5.099
0.8 / 4 = 0.2  1 / 0.4 = 2.5
1 byte per value, 3e12 values -> 3000.0 GB
sum of vector [1,2,3] . [4,5,6] = 32
```

**Reading the output**

- A million halves to 1 in about 20 steps: this is why binary search is fast.
- $0.8/4=0.2$ and $1/0.4=2.5$ are the two steps of the first Amdahl example.
- $3\times10^{12}$ one-byte values are 3000 GB.
- The dot product is $1\cdot4+2\cdot5+3\cdot6=32$.

**Line by line**

- `zip` pairs matching entries of two lists.

## Check yourself

- I can compute $\log_2$ of a power of 2 and estimate it for a million.
- I can convert parameters and bytes per parameter into gigabytes.
- I can compute a dot product and a Euclidean distance.

## Where to go next

- Next: [Why optimise ML systems](/docs/bits/mlso-madhusudhanan/session-1/why-optimise).
