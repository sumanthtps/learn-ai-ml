---
id: bits-mlsom-s6-prereqs
title: "Before You Start: Kernels, Gradients and Batches"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/session-6/before-you-start
description: "The small tools session 6 uses: powers of ten, bytes per number, dot products and squared distances, the exponential, mean and variance, and speedup, each with a number you can check on paper."
tags: [bits, ml-system-optimization]
---

**In one line.** This session needs a short list of tools: powers of ten, bytes per number, a dot product, a squared distance, $e^{-x}$, a mean and a variance.

:::note Source and status
- Prepares for the class of Prof. Madhusudhanan B on 12 December 2026 (support vector machines, gradient descent and stochastic gradient descent).
- The code block was run with Python 3.9.6 (standard library only); every printed number is quoted.
- There was no quiz.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 1 minute to run the code.
- After this page you can read every formula of the session without stopping.
:::

## In 30 seconds

- The session asks how kernels and gradients split across processors.
- Everyday example: a payroll office. Comparing every employee with every other employee is the kernel. Branches sending totals to head office is the gradient. Polling a few branches is the stochastic gradient.
- Analogy: you can hire more clerks to add, but the single door the paper goes through does not widen.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| $10^{k}$ | A one followed by $k$ zeros | $10^{5} = 100{,}000$ |
| Byte | The unit of memory | FP32 uses 4 bytes |
| Dot product | Multiply pairs, add | $(2,3)\cdot(4,5) = 23$ |
| Squared distance | Sum of squared differences | $(2-4)^2 + (3-5)^2 = 8$ |
| $e^{-x}$ | A number that falls from 1 towards 0 | $e^{-2.5} \approx 0.082$ |
| Variance | Average squared distance from the mean | 5 for 2, 4, 6, 8 |
| Matrix | A table of numbers | $n \times n$ has $n^2$ entries |

## The ideas in plain words

- **Pairs grow as a square.** 10 customers make 45 pairs. 100 make 4,950. Ten times the customers made about 100 times the pairs.
- **Memory is bytes times count.** $10^{8}$ numbers of 8 bytes each is $8 \times 10^{8}$ bytes, 0.8 GB.
- **A dot product measures agreement.** Large when two lists point the same way.
- **A squared distance measures difference.** Zero when the points are identical.
- **$e^{-x}$ turns a distance into a similarity.** Distance 0 gives 1. A large distance gives almost 0.
- **A mean of $n$ noisy numbers is less noisy.** Its variance is the single-number variance divided by $n$.
- **Speedup is old time over new time.** Efficiency divides that by the number of workers.

```python
import math

print("powers of ten: 10^5 customers -> pairs", (10**5) ** 2, "= 10^", int(math.log10((10**5) ** 2)))
print("bytes per number: FP64 8, FP32 4, FP16 2; 10^8 FP64 entries =", 10**8 * 8 / 1e9, "GB")
a, b = (2, 3), (4, 5)
dot = sum(x * y for x, y in zip(a, b))
sq = sum((x - y) ** 2 for x, y in zip(a, b))
print("dot product", dot, " squared distance", sq)
print("e^-2.5 =", round(math.exp(-2.5), 3), " e^0 =", math.exp(0))
xs = [2, 4, 6, 8]
mean = sum(xs) / len(xs)
var = sum((x - mean) ** 2 for x in xs) / len(xs)
print("mean", mean, "variance", var, "std", round(math.sqrt(var), 3))
print("variance of a mean of 4 equal-variance numbers:", var / 4)
print("speedup 100 s -> 25 s:", 100 / 25, " efficiency on 8 workers:", 100 / 25 / 8)
```

Output:

```text
powers of ten: 10^5 customers -> pairs 10000000000 = 10^ 10
bytes per number: FP64 8, FP32 4, FP16 2; 10^8 FP64 entries = 0.8 GB
dot product 23  squared distance 8
e^-2.5 = 0.082  e^0 = 1.0
mean 5.0 variance 5.0 std 2.236
variance of a mean of 4 equal-variance numbers: 1.25
speedup 100 s -> 25 s: 4.0  efficiency on 8 workers: 0.5
```

**Reading the output.**

- $10^{5}$ customers give $10^{10}$ pairs, and $10^{8}$ FP64 entries are 0.8 GB.
- The dot product is 23 and the squared distance is 8, the numbers used in the polynomial kernel example of Session 7.
- $e^{-2.5} = 0.082$ is the RBF value computed in the first chapter.
- Averaging four equal-variance numbers divides the variance by 4: 5 becomes 1.25. This is why a bigger mini-batch is less noisy.
- A speedup of 4 on 8 workers is an efficiency of 0.5.

**Line by line.**

- `zip(a, b)` pairs the coordinates, so the same loop gives the dot product and the squared distance.

## Where to go next

- Start the session: [SVM, the dual and the kernel trick](/docs/bits/mlso-madhusudhanan/session-6/svm-dual-kernel).
- If speedup and efficiency are new: [Speedup, Amdahl's law and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
