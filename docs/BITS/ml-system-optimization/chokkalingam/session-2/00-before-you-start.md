---
id: bits-mlso-s2-prereqs
title: "Before you start: what Session 2 assumes you know"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/ml-system-optimization/session-2/before-you-start
description: "The small pieces of maths and vocabulary Session 2 uses: speedup and efficiency, sums and maxima, log base 2, ceilings, a derivative, merge sort and block matrix products."
tags: [bits, ml-system-optimization]
---

**In one line.** Session 2 needs speedup and efficiency from Session 1, a few pieces of school maths and a picture of merge sort and block matrix products.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- This page prepares for the class meeting of 1 November 2026 (deck 2).
- The one code block was run with Python 3.12 and numpy.
- Pieces marked "General background" are not taught in this course.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 3 minutes to run the code.
- After this page you can compute a speedup, a $\log_2$, a ceiling and a simple derivative by hand.
:::

## Speedup, efficiency and Amdahl's law

- Speedup: $S = T_{\text{serial}} / T_{\text{parallel}}$.
- Efficiency: $E = S / N$ on $N$ processors.
- Example: 100 s on one processor and 25 s on four gives $S = 4$ and $E = 100\%$.
- Amdahl's law: the sequential fraction $1 - P$ limits the speedup.
- Taught in: [Session 1 before you start](/docs/bits/ml-system-optimization/session-1/before-you-start) and the [Session 1 cheatsheet](/docs/bits/ml-system-optimization/session-1/cheatsheet).

## Sums, maxima and the sigma sign

- $\sum_{i=1}^{m} t_i$ means $t_1 + t_2 + \dots + t_m$.
- $\max_i t_i$ means the largest of the $t_i$.
- Example: times 5, 3 and 2 give a sum of 10 and a maximum of 5.
- Used in: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).
- General background.

## Logarithm base 2

- $\log_2 n$ is how many times you halve $n$ to reach 1.
- Examples: $\log_2 8 = 3$ and $\log_2 1024 = 10$.
- It counts the levels of merge sort and the rounds of a combining tree.
- Used in: [Data-level parallelism](/docs/bits/ml-system-optimization/session-2/data-level-parallelism) and [Algorithm-specific parallelism](/docs/bits/ml-system-optimization/session-2/algorithm-specific-and-choosing).
- General background.

## Ceiling and floor

- $\lceil x \rceil$ rounds up to the next whole number; $\lfloor x \rfloor$ rounds down.
- Example: $\lceil 10/4 \rceil = \lceil 2.5 \rceil = 3$.
- It appears when work does not divide evenly across processors.
- Used in: [Data-level parallelism](/docs/bits/ml-system-optimization/session-2/data-level-parallelism).
- General background.

## A derivative and the minimum of a curve

- The derivative $dT/dN$ is the slope of the curve $T(N)$.
- At the lowest point of a smooth curve the slope is zero.
- If the second derivative is positive there, the point is a minimum.
- Example: $f(x) = 285/x + 2(x-1)$ has slope $-285/x^2 + 2$; at $x = 4$ that is $-15.8125$.
- Used in: [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model).
- General background.

## Merge sort in two lines

- Split the list in half, sort each half, then merge by repeatedly taking the smaller front item.
- Taught in: the Session 1 cheatsheet (complexity of recursive algorithms); used in [Algorithm-specific parallelism](/docs/bits/ml-system-optimization/session-2/algorithm-specific-and-choosing).

## Matrix products and blocks

- Entry $(i, j)$ of $C = AB$ is row $i$ of $A$ times column $j$ of $B$.
- Example: $[[1,2],[3,4]] \cdot [[5,6],[7,8]]$ has top-left entry $1 \cdot 5 + 2 \cdot 7 = 19$.
- A big matrix can be cut into blocks, and the same rule applies to the blocks.
- General background.

## Processors, GPUs and threads, in plain words

- A processor (core) runs one stream of instructions.
- A GPU runs one small function, a kernel, on very many threads at once.
- Memory bandwidth is how many bytes per second the memory can deliver.
- The hardware itself is taught in Session 3: see [Session 3 before you start](/docs/bits/ml-system-optimization/session-3/before-you-start).

## Code you can run

- This block checks each prerequisite number above.

```python
import math
import numpy as np

t_serial, t_parallel, n_proc = 100.0, 25.0, 4
speedup = t_serial / t_parallel
print("speedup", speedup, " efficiency", speedup / n_proc)

times = [5, 3, 2]
print("sum", sum(times), " max", max(times))

print("log2(8) =", math.log2(8), " log2(1024) =", math.log2(1024))
print("ceil(10 / 4) =", math.ceil(10 / 4), " floor =", math.floor(10 / 4))

def f(x):
    return 285 / x + 2 * (x - 1)

h = 1e-6
x = 4.0
numeric = (f(x + h) - f(x - h)) / (2 * h)
exact = -285 / x ** 2 + 2
print("numeric slope", round(numeric, 4), " exact slope", exact)
print("sqrt(142.5) =", round(math.sqrt(142.5), 3))

a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])
print("a @ b =", (a @ b).tolist())
print("one entry by hand:", 1 * 5 + 2 * 7)
```

**Reading the output.**

- Speedup 4.0 and efficiency 1.0 for the 100 s and 25 s example.
- The sum is 10 and the maximum is 5.
- $\log_2 8 = 3.0$ and $\log_2 1024 = 10.0$. $\lceil 10/4 \rceil = 3$ and the floor is 2.
- The numeric slope at $x = 4$ is $-15.8125$, equal to the exact slope.
- $\sqrt{142.5} = 11.937$, which Session 2 uses as the best GPU count.
- The matrix product has top-left entry 19, matching the hand calculation.

**Line by line.**

- `(f(x + h) - f(x - h)) / (2 * h)` is the central-difference slope with a tiny step `h`.
- `.tolist()` prints the numpy array as plain lists.

## Check yourself

- I can compute speedup and efficiency from two times.
- I can evaluate $\log_2$, a ceiling and a sum or maximum of a short list.
- I can find where a simple curve has zero slope.

## Where to go next

- Start the session with [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model).
