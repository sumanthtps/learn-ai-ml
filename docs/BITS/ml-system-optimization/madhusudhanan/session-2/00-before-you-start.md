---
id: bits-mlsom-s2-prereqs
title: "Before You Start: What This Session Assumes You Know"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/session-2/before-you-start
description: "The small pieces of maths and vocabulary this session uses: logs, ceilings, sums and maxima, a slope, fractions of time, lists and recursion, vectors and what a queue is."
tags: [bits, ml-system-optimization]
---

**In one line.** This session needs school-level maths (logs, ceilings, a slope), a picture of a list and a recursion, and the habit of writing units on every number.

:::note Source and status
- Class of Prof. Madhusudhanan B, 1 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- This page prepares for the chapters of that class. Decks: Ses-1 2.pptx and Ses-2 2.pptx by Praveenkumar Gopagoni.
- The code block was run with Python 3.12; the printed numbers are the ones quoted.
- Pieces marked "General background" are not taught in this course.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 3 minutes to run the code.
- After this page you can compute a base-2 log, a ceiling, a sum and a maximum, and check a slope by hand.
:::

## Lists, loops and recursion

- A list holds $n$ items. A loop visits them one by one, so its cost grows with $n$.
- A function that calls itself is a recursion. It stops at a base case, for example a list of one element.
- Used in: [Why performance matters](/docs/bits/mlso-madhusudhanan/session-2/complexity).
- General background.

## Big O and the idea of growth

- Big O says how the cost grows with the input size $n$, not how long one run takes.
- Example: $n$ to $2n$ makes $O(n)$ double and $O(n^2)$ quadruple.
- Taught in: [Why performance matters](/docs/bits/mlso-madhusudhanan/session-2/complexity).

## Scalars, vectors, matrices

- A scalar is one number, for example 56.
- A vector is several numbers together, for example 20, 30, 40.
- A matrix is a grid of numbers, and a picture can be stored as one.
- Used in: [Why performance matters](/docs/bits/mlso-madhusudhanan/session-2/complexity) (matrix memory) and [Data-level parallelism](/docs/bits/mlso-madhusudhanan/session-2/data-level-parallelism).
- General background.

## Fractions, percentages and units

- 5 per cent of 300 ms is 15 ms. A fraction $P = 0.8$ means 80 per cent.
- 1 lakh is 100,000, so 12.5 lakh is 1,250,000 rupees.
- Write milliseconds, seconds and minutes on every number. A mix-up of units changes the answer by a factor of 1,000.
- General background.

## Logs, ceilings, sums and maxima

- $\log_2 x$ is the power of 2 that gives $x$. $\log_2 1024 = 10$.
- $\lceil x \rceil$ rounds up. $\lceil 10/4 \rceil = 3$.
- $\sum_i t_i$ adds the $t_i$. $\max_i t_i$ takes the largest. For 5, 3, 2 they give 10 and 5.
- Used in: [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl) and [Data-level parallelism](/docs/bits/mlso-madhusudhanan/session-2/data-level-parallelism).
- General background.

## A slope (derivative)

- The slope of $a/N$ is $-a/N^2$, and the slope of $cN$ is $c$.
- A minimum is where the slope is zero and the second slope is positive.
- Used in: [Parallelization overhead and best N](/docs/bits/mlso-madhusudhanan/session-2/paradigms-overhead).
- General background.

## Speedup, throughput and queues

- Speedup is serial time divided by parallel time. Efficiency is speedup divided by $N$.
- A queue is a line of waiting tasks. More arrivals than the server can finish make it grow.
- Taught in: [Throughput, latency and queues](/docs/bits/mlso-madhusudhanan/session-2/throughput-latency) and [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl).

## Run it

```python
import math

print("log base 2")
for x in [8, 1024, 1_000_000]:
    print(f"log2({x}) = {math.log2(x):.2f}")

print()
print("ceiling and floor")
print("ceil(10 / 4) =", math.ceil(10 / 4), " 10 // 4 =", 10 // 4)

print()
times = [5, 3, 2]
print("sum of", times, "=", sum(times), " max =", max(times), " sum / max =", sum(times) / max(times))

print()
print("slope of T(N) = 285/N + 2(N-1) by a small step")
def T(n):
    return 285 / n + 2 * (n - 1)
for n in [4, 11.94, 20]:
    h = 1e-6
    print(f"N={n:5.2f}  slope = {(T(n + h) - T(n - h)) / (2 * h):7.3f}   formula -285/N^2 + 2 = {-285 / n ** 2 + 2:7.3f}")

print()
print("percent and fraction: 5 percent of 300 ms =", 0.05 * 300, "ms")
print("1 lakh = 100,000; 12.5 lakh =", int(12.5 * 100_000))
```

**Reading the output.**

- $\log_2 1024 = 10.00$ and $\log_2 1{,}000{,}000 = 19.93$.
- $\lceil 10/4 \rceil = 3$, while integer division `10 // 4` gives 2. Take care which one is meant.
- For 5, 3 and 2: sum 10, max 5, ratio 2.0.
- The numeric slope of $285/N + 2(N-1)$ matches $-285/N^2 + 2$: $-15.813$ against $-15.812$ at $N = 4$, and 0.001 at $N = 11.94$, where it is almost zero.

**Line by line.**

- `(T(n + h) - T(n - h)) / (2 * h)` is the slope from two points a tiny distance apart.

## Check yourself

- I can compute $\log_2 1024$, $\lceil 10/4 \rceil$ and a sum and a maximum.
- I can say what a slope of zero means for a curve.
- I can say why units matter.

## Where to go next

- Next: [Why performance matters: time and space complexity](/docs/bits/mlso-madhusudhanan/session-2/complexity).
