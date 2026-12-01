---
id: bits-mlso-s3-prereqs
title: "Before Session 3: what you need to know about speedup, units and memory"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/ml-system-optimization/session-3/before-you-start
description: "The prerequisites for the hardware session in plain words: speedup and Amdahl's law, throughput against latency, clock and memory units, matrix multiplication and a few small mathematical tools."
tags: [bits, ml-system-optimization]
---

**In one line.** Session 3 asks which hardware should run a workload; you need speedup, throughput against latency, units of time and memory, and a few small formulas.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Prepares for the class meeting of 15 November 2026 (deck 3, modern hardware architectures).
- The block below was run with Python 3; every printed number is quoted from that run.
- The content is a refresher assembled for these notes.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 3 minutes to run the code.
- After this page you can:
  - compute a speedup and an efficiency from Amdahl's law;
  - convert a clock frequency to a cycle time and a latency to cycles;
  - tell throughput from latency;
  - multiply two small matrices by hand.
:::

## Prerequisites at a glance

| Prerequisite | Where it is taught |
| --- | --- |
| Speedup, efficiency, Amdahl's law | [Session 1 prerequisites](/docs/bits/ml-system-optimization/session-1/before-you-start) |
| Throughput against latency, Little's law | [Session 1 prerequisites](/docs/bits/ml-system-optimization/session-1/before-you-start) |
| Overhead model, roofline, data and task parallelism, block decomposition, all-reduce | [Session 2 prerequisites](/docs/bits/ml-system-optimization/session-2/before-you-start) |
| Units: nanoseconds, GHz, bytes, GB/s | General background (this page) |
| Matrix multiplication by hand | General background (this page) |
| Ceiling, greatest common divisor | General background (this page) |

## Speedup, efficiency and Amdahl's law

- Speedup: old time divided by new time.
- Efficiency: speedup divided by the number of cores used.
- Amdahl's law: with parallel fraction $P$ on $N$ cores,

$$
S(N) = \frac{1}{(1 - P) + P/N}
$$

- In words: the serial part $1 - P$ never shrinks, so it caps the speedup at $1/(1-P)$.
- Worked example, $P = 0.95$, $N = 16$:
  1. Serial part: $0.05$.
  2. Parallel part: $0.95/16 = 0.0594$.
  3. Sum: $0.1094$; speedup $= 1/0.1094 = 9.14$.
  4. Efficiency: $9.14/16 = 0.571$.
- Where it is used here: the multi-core performance model, the power-wall comparison and every "speedup is capped" statement.

## Throughput against latency

- Latency: the time to finish one task.
- Throughput: the number of tasks finished per unit time.
- Worked example: a machine finishes 5 results in 10 s.
  1. Throughput: $5/10 = 0.5$ results per second.
  2. Latency of one result: 2 s.
- A pipeline or a GPU raises throughput without lowering the latency of one task.
- Little's law (from Session 1): the number in flight equals the rate times the latency; the GPU occupancy rule uses it.

## Units you will use

- Time:
  - 1 ns is a billionth of a second;
  - a clock of $f$ hertz has a cycle time $1/f$; a 2 GHz clock has a 0.5 ns cycle.
- Memory:
  - a 32-bit float is 4 bytes;
  - 16 floats make 64 bytes, one cache line;
  - bandwidth in GB/s is gigabytes per second.
- Latency in cycles: multiply a time by the clock; 100 ns at 3 GHz is 300 cycles.
- Where it is used here: cache latencies, DRAM channels and pipeline timing.

## Matrix multiplication by hand

- For $C = AB$, each entry is a row of $A$ times a column of $B$.
- Worked example:
  1. $A = \begin{bmatrix}1&2\\3&4\end{bmatrix}$, $B = \begin{bmatrix}5&6\\7&8\end{bmatrix}$.
  2. $C_{11} = 1 \cdot 5 + 2 \cdot 7 = 19$.
  3. $C_{12} = 1 \cdot 6 + 2 \cdot 8 = 22$.
  4. $C_{21} = 3 \cdot 5 + 4 \cdot 7 = 43$; $C_{22} = 3 \cdot 6 + 4 \cdot 8 = 50$.
- The number of multiply-adds for $n \times n$ matrices is $n^3$ (8 for $n = 2$).
- Where it is used here: tiling on the GPU and arithmetic intensity.

## Two small tools

- Ceiling $\lceil x \rceil$: round up. Blocks needed for 1,000 elements of 256 threads: $\lceil 1000/256 \rceil = 4$.
- Greatest common divisor $\gcd(a, b)$: the largest number dividing both. $\gcd(32, 32) = 32$ and $\gcd(33, 32) = 1$.
- Where it is used here: counting blocks and bank conflicts.

## Code you can run

```python
import math

def amdahl(p, n):
    return 1.0 / ((1.0 - p) + p / n)

print("2 GHz clock: one cycle =", 1 / 2e9 * 1e9, "ns")
print("100 ns at 3 GHz =", 100e-9 * 3e9, "cycles")
print("a float32 is", 4, "bytes; 16 floats =", 16 * 4, "bytes = one 64-byte line")
print("38.4 GB/s x 12 channels =", round(38.4 * 12, 1), "GB/s")

print("Amdahl, P = 0.95, N = 16:", round(amdahl(0.95, 16), 2))
print("efficiency = speedup / N =", round(amdahl(0.95, 16) / 16, 3))

print("throughput: 5 results in 10 s =", 5 / 10, "per second; latency of one result 2 s")
print("ceil(1000 / 256) =", math.ceil(1000 / 256), " gcd(33, 32) =", math.gcd(33, 32), " gcd(32, 32) =", math.gcd(32, 32))

a = [[1, 2], [3, 4]]
b = [[5, 6], [7, 8]]
c = [[sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print("2x2 matrix product:", c, " multiply-adds:", 2 ** 3)
```

```text
2 GHz clock: one cycle = 0.5 ns
100 ns at 3 GHz = 300.0 cycles
a float32 is 4 bytes; 16 floats = 64 bytes = one 64-byte line
38.4 GB/s x 12 channels = 460.8 GB/s
Amdahl, P = 0.95, N = 16: 9.14
efficiency = speedup / N = 0.571
throughput: 5 results in 10 s = 0.5 per second; latency of one result 2 s
ceil(1000 / 256) = 4  gcd(33, 32) = 1  gcd(32, 32) = 32
2x2 matrix product: [[19, 22], [43, 50]]  multiply-adds: 8
```

**Reading the output**

- A 2 GHz clock has a 0.5 ns cycle; 100 ns at 3 GHz is 300 cycles.
- 16 floats of 4 bytes are 64 bytes, one cache line.
- Twelve 38.4 GB/s channels give 460.8 GB/s.
- Amdahl with $P = 0.95$, $N = 16$ gives 9.14, efficiency 0.571.
- 5 results in 10 s: throughput 0.5 per second, latency 2 s.
- $\lceil 1000/256 \rceil = 4$, $\gcd(33, 32) = 1$, $\gcd(32, 32) = 32$.
- The matrix product is $[[19, 22], [43, 50]]$ with 8 multiply-adds, as by hand.

**Line by line**

- `amdahl(p, n)` implements the formula.
- The nested list comprehension is the row-times-column rule.

## Check yourself

- I can compute speedup and efficiency from Amdahl's law.
- I can convert between clock frequency, cycle time and latency in cycles.
- I can separate throughput from latency.
- I can multiply two 2 by 2 matrices by hand.

## Where to go next

- Next: [Multi-core CPUs: the power wall, cores and what is inside a core](/docs/bits/ml-system-optimization/session-3/multicore-cpus).
