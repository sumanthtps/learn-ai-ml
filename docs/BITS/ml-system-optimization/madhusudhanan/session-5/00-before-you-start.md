---
id: bits-mlsom-s5-prereqs
title: "Before You Start: Clusters, TPUs and Parallel kNN"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/session-5/before-you-start
description: "The small tools session 5 uses: logarithms, time and bandwidth units, speedup, efficiency and Amdahl's law, dot products and counting MACs, squared distance, energy as power times time, and model memory from parameters and bits."
tags: [bits, ml-system-optimization]
---

**In one line.** This session needs only a handful of tools: logarithms, units of time and bandwidth, speedup and efficiency, dot products, squared distances and energy as power times time.

:::note Source and status
- Class of Prof. Madhusudhanan B, 6 December 2026. This class covered the course's fourth deck (`MLSO_Session_4.pptx`), which had been postponed; the decks for the fifth and sixth sessions were also shared, and their topics are covered in [Session 4](/docs/bits/mlso-madhusudhanan/session-4/before-you-start) and in the next class.
- This page prepares for the chapters of that class. The code block was run with Python 3.9.6 (standard library only); every printed number is quoted.
- There was no quiz.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 2 minutes to run the code.
- After this page you can read every formula of the session without stopping.
:::

## In 30 seconds

- The session asks one question: how do clusters, accelerators and parallel algorithms scale machine learning beyond one machine?
- Most answers come down to counting: operations, bytes moved, seconds and joules.
- Everyday example: moving house. The number of boxes is the work, the van's size is the bandwidth, and each trip's drive is the latency.
- Analogy: a factory is limited by its slowest conveyor belt, not by how fast the machines could work.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| $\log_2 N$ | How many doublings reach $N$ | $\log_2 32 = 5$ |
| µs | Microsecond, a millionth of a second | 2 µs of latency |
| GB/s | Gigabytes per second | 50 GB/s moves 50,000 bytes per µs |
| Speedup | Old time divided by new time | 100 s to 25 s is 4 |
| Efficiency | Speedup divided by the number of workers | 4 on 8 nodes is 0.5 |
| Dot product | Multiply pairs and add | $(1,2,3) \cdot (4,5,6) = 32$ |
| MAC | One multiply plus one add into a running total | 24 for a 4 by 3 times 3 by 2 product |
| Joule | Unit of energy: watts times seconds | 5 W for 20 ms = 0.1 J |

## Each tool, with the chapter that uses it

- Logarithms. $\log_2 N$ counts merge rounds and communication steps.
  - Used in [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling) and [Parallel ML Algorithms: k-Nearest Neighbours (kNN)](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn).
- Time and bandwidth. Time to send $m$ bytes is a fixed latency plus $m$ divided by the bandwidth.
  - Used in [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling) and [TPU Generations, Terms and Edge TPUs](/docs/bits/mlso-madhusudhanan/session-5/tpu-generations).
- Speedup, efficiency and Amdahl's law: taught in [Speedup, Amdahl's law and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
  - Amdahl: $S = 1/\big((1 - p) + p/N\big)$; with $p = 0.9$ and $N = 10$, $S = 5.26$.
- Dot products and matrix products. A product of an $a \times b$ and a $b \times c$ matrix needs $a \times b \times c$ MACs.
  - Used in [Tensor Processing Units (TPU)](/docs/bits/mlso-madhusudhanan/session-5/tpu-mac-systolic).
- Squared distance. $(1-4)^2 + (2-6)^2 = 25$; the distance is 5. Ranking by the squared value gives the same order.
  - Used in [Parallel ML Algorithms: k-Nearest Neighbours (kNN)](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn).
- Energy. Energy is power times time: $E = P \times t$.
  - Used in [Emerging CPU Cores, Energy and AI Cores](/docs/bits/mlso-madhusudhanan/session-5/emerging-cores-memory).
- Model memory. Parameters times bits divided by 8 gives bytes: 7 billion 16-bit weights are 14 GB.
  - Used in [Tensor Processing Units (TPU)](/docs/bits/mlso-madhusudhanan/session-5/tpu-mac-systolic).
- Makespan and load balancing: [Balancing and GPU histograms](/docs/bits/mlso-madhusudhanan/session-4/balancing-and-gpu-histograms).

## Code you can run

One block checks every tool with small numbers.

```python
import math

print("log2 of 8, 32, 64:", math.log2(8), math.log2(32), math.log2(64))
print("1 us =", 1e-6, "s; 50 GB/s moves", 50e9 * 1e-6, "bytes in 1 us")
print("speedup 100 s -> 25 s:", 100 / 25, " efficiency on 8 nodes:", 100 / 25 / 8)
p, n = 0.9, 10
print("Amdahl p=0.9, N=10:", round(1 / ((1 - p) + p / n), 2))
print("dot product (1,2,3).(4,5,6):", 1 * 4 + 2 * 5 + 3 * 6)
print("MACs for a 4x3 times 3x2 matrix product:", 4 * 3 * 2)
print("squared distance (1,2) to (4,6):", (1 - 4) ** 2 + (2 - 6) ** 2, " distance:", math.sqrt(25))
print("energy 5 W for 20 ms:", 5 * 0.020, "J")
print("GB in 7 billion 16-bit numbers:", 7e9 * 2 / 1e9)
```

Output:

```text
log2 of 8, 32, 64: 3.0 5.0 6.0
1 us = 1e-06 s; 50 GB/s moves 50000.0 bytes in 1 us
speedup 100 s -> 25 s: 4.0  efficiency on 8 nodes: 0.5
Amdahl p=0.9, N=10: 5.26
dot product (1,2,3).(4,5,6): 32
MACs for a 4x3 times 3x2 matrix product: 24
squared distance (1,2) to (4,6): 25  distance: 5.0
energy 5 W for 20 ms: 0.1 J
GB in 7 billion 16-bit numbers: 14.0
```

**Reading the output.**

- 50 GB/s moves 50,000 bytes in one microsecond: a message of 50 KB costs as much transfer time as 1 µs of latency.
- Speedup 4 on 8 nodes is only 50% efficient.
- A 7-billion-parameter model in 16-bit needs 14 GB for its weights.
- If the MAC count printed 9 or 18, one of the three dimensions was dropped.

**Line by line.**

- `50e9 * 1e-6` is bandwidth times time: bytes moved.
- `7e9 * 2 / 1e9` is parameters times 2 bytes, in gigabytes.

## Check yourself

- I can compute $\log_2 N$, a speedup and an efficiency.
- I can count the MACs of a matrix product and the bytes of a model.
- I can compute a squared distance and an energy in joules.

## Where to go next

- Start with [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
