---
id: bits-mlsom-s3-prereqs
title: "Before Session 3: units, speedup and weighted averages for the hardware session"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/session-3/before-you-start
description: "The small tools the hardware session uses in plain words: clock cycles and nanoseconds, bytes and bits, Amdahl's law, weighted averages, ceilings and greatest common divisors."
tags: [bits, ml-system-optimization]
---

**In one line.** The hardware session needs only a few small tools: converting cycles to time, bytes to bits, a weighted average and Amdahl's law.

:::note Source and status
- Class of Prof. Madhusudhanan B, 22 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Prepares for the hardware recording (deck `Ses-3.pptx` by Praveenkumar Gopagoni).
- The block below was run with Python 3; every printed number is quoted from that run.
- The content is a refresher written for these notes.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 3 minutes to run the code.
- After this page you can:
  - convert a clock frequency to a cycle time and back;
  - convert bits to bytes and compute a bandwidth;
  - compute a speedup and an efficiency from Amdahl's law;
  - compute a weighted average, the idea behind effective memory access time.
:::

## Prerequisites at a glance

| Prerequisite | Where it is taught |
| --- | --- |
| Speedup, efficiency, Amdahl's law | [Session 1 prerequisites](/docs/bits/mlso-madhusudhanan/session-1/before-you-start) |
| Parallelism: data-level and task-level | [Session 2 prerequisites](/docs/bits/mlso-madhusudhanan/session-2/before-you-start) |
| Units: ns, GHz, bytes, GB/s | General background (this page) |
| Weighted average | General background (this page) |
| Ceiling and greatest common divisor | General background (this page) |

## Clock cycles and time

- A clock of $f$ gigahertz ticks $f \times 10^{9}$ times each second.
- One cycle lasts $1/f$ nanoseconds.
- Worked example: 3 GHz gives $1/3 = 0.333$ ns per cycle.
- In words: a faster clock has a shorter cycle.
- To convert a latency: 300 cycles at 3 GHz is $300 \times 0.333 = 100$ ns, and 100 ns is 300 cycles.

## Bytes, bits and bandwidth

- One byte is 8 bits; capital B is bytes, small b is bits.
- 100 Gb/s is $100/8 = 12.5$ GB/s.
- Bandwidth of a memory channel: data rate times bytes per transfer; 4,800 million transfers of 8 bytes give 38.4 GB/s.

## Amdahl's law

$$
S(N) = \frac{1}{(1 - P) + P/N}
$$

- Here $P$ is the parallel fraction and $N$ the number of cores.
- In words: the serial part $1 - P$ never shrinks, so it caps the speedup at $1/(1-P)$.
- Worked example: $P = 0.95$, $N = 16$: $0.05 + 0.0594 = 0.1094$, so $S = 9.14$; efficiency is $9.14/16 = 0.57$.

## A weighted average

- A weighted average counts each value by how often it occurs.
- Worked example: 80 lookups at 2 ns and 20 lookups at 100 ns give $(80 \times 2 + 20 \times 100)/100 = 21.6$ ns.
- In words: the rare slow lookups dominate the average.

## Ceiling and greatest common divisor

- The ceiling $\lceil x \rceil$ rounds up: $\lceil 1000/8 \rceil = 125$ registers of 8 floats.
- The greatest common divisor $\gcd(a, b)$ is the largest integer dividing both; $\gcd(33, 32) = 1$.

```python
import math

def cycle_ns(ghz):
    return 1 / ghz

for ghz in (1, 2, 3):
    print(f"{ghz} GHz: one cycle is {cycle_ns(ghz):.3f} ns, {ghz * 1e9:.0e} cycles per second")

print()
print("300 cycles at 3 GHz:", round(300 * cycle_ns(3)), "ns")
print("100 ns at 3 GHz:", round(100 / cycle_ns(3)), "cycles")

print()
print("1 byte =", 8, "bits; 100 Gb/s =", 100 / 8, "GB/s")
print("4800 million transfers x 8 bytes =", 4800e6 * 8 / 1e9, "GB/s")

def amdahl(p, n):
    return 1 / ((1 - p) + p / n)

s = amdahl(0.95, 16)
print()
print(f"Amdahl P=0.95, N=16: speedup {s:.2f}, efficiency {s / 16:.2f}")

hits, misses = 80, 20
print()
print("weighted average, 80 hits at 2 ns, 20 misses at 100 ns:", (hits * 2 + misses * 100) / (hits + misses), "ns")
print("ceil(1000 / 8) =", math.ceil(1000 / 8), " gcd(33, 32) =", math.gcd(33, 32))
```

**Reading the output**

- 1, 2 and 3 GHz give cycles of 1.000, 0.500 and 0.333 ns.
- 300 cycles at 3 GHz is 100 ns, and 100 ns is 300 cycles.
- 100 Gb/s is 12.5 GB/s; the DDR5 channel is 38.4 GB/s.
- Amdahl with $P = 0.95$ and $N = 16$: speedup 9.14, efficiency 0.57.
- The weighted average is 21.6 ns, close to the 20 ns that the 20 misses alone would add.

**Line by line**

- `1 / ghz` is the cycle time in nanoseconds.
- `(hits * 2 + misses * 100) / (hits + misses)` is the weighted average.

## Where to go next

- Start with [Which hardware for which algorithm: multi-core CPUs and the power wall](/docs/bits/mlso-madhusudhanan/session-3/multicore-power-wall).
