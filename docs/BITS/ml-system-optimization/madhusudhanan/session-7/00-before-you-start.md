---
id: bits-mlsom-s7-prereqs
title: "Before You Start: Averages, Distances and Skipping Work"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/session-7/before-you-start
description: "The small tools session 7 uses: an average of points, squared distance, powers of two, the triangle inequality, the variance of a mean, the z-score and Amdahl's law, each with a number you can check on paper."
tags: [bits, ml-system-optimization]
---

**In one line.** This session needs seven small tools: the average of points, squared distance, powers of two, the triangle inequality, the variance of a mean, the z-score and Amdahl's law.

:::note Source and status
- Prepares for the class of Prof. Madhusudhanan B on 13 December 2026 (asynchronous SGD, the critical batch size and parallel k-means).
- The code block was run with Python 3.9.6 (standard library only); every printed number is quoted.
- There was no quiz.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 1 minute to run the code.
- Session 6 first, if you have not read it: [SVM, the dual and the kernel trick](/docs/bits/mlso-madhusudhanan/session-6/svm-dual-kernel).
:::

## In 30 seconds

- Session 7 finishes stochastic gradient descent and then clusters customers around delivery hubs.
- Everyday example: a food-delivery app that places hubs so every customer is close to one.
- Analogy: a hub is a magnet that slides to the middle of the customers it attracts.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Centroid | The average position of a group | $(6, 5.5)$ for $(7,5)$ and $(5,6)$ |
| Squared distance | Sum of squared coordinate differences | $1^2 + 0.5^2 = 1.25$ |
| $2^{N-1}$ | Doubles with every extra point | $2^{9} = 512$ |
| Triangle inequality | A detour is never shorter than the direct path | $10 - 3 = 7$ |
| Variance of a mean | Noise falls as one over the sample size | $100/10 = 10$ |
| Z-score | Distance from the mean in standard deviations | $-1.342$ for 20 |
| Amdahl's law | The sequential share caps the speedup | $3.33$ on 8 workers |

## The ideas in plain words

- **An average of points is a point.** Average each coordinate separately.
- **Distance is measured squared in k-means.** It avoids the square root and punishes far points more.
- **Powers of two explode.** 10 points have 512 ways to split in two; 100 have about $6 \times 10^{29}$.
- **The triangle inequality prunes.** If you are 3 km from a hub and another hub is 10 km from it, that hub is at least 7 km from you.
- **A bigger sample is a steadier average.** The variance of a mean is the single-value variance divided by the sample size.
- **A z-score puts features on one scale.** Subtract the mean, divide by the spread.
- **A sequential part never speeds up.** Amdahl's law turns that into a ceiling.

```python
import math

pts = [(7, 5), (5, 6)]
cx = sum(p[0] for p in pts) / len(pts)
cy = sum(p[1] for p in pts) / len(pts)
print("average of (7, 5) and (5, 6):", (cx, cy))
print("squared distance from (7, 5) to it:", (7 - cx) ** 2 + (5 - cy) ** 2, " plain distance:", round(math.sqrt((7 - cx) ** 2 + (5 - cy) ** 2), 3))
print("2^9 =", 2 ** 9, " 2^99 =", f"{2 ** 99:.2e}")
print("triangle: 10 - 3 =", 10 - 3, "(a detour of 3 km then at most 10 km)")
vals = [20, 30, 40, 50]
m = sum(vals) / 4
s = math.sqrt(sum((v - m) ** 2 for v in vals) / 4)
print("z-score of 20:", round((20 - m) / s, 3))
print("variance of a mean of n values, sigma^2 = 100:", {n: 100 / n for n in (1, 10, 100)})
f, w = 0.2, 8
print("Amdahl, f = 0.2, W = 8:", round(1 / (f + (1 - f) / w), 2))
print("14 operations per point for K = 2, D = 2:", 3 * 2 * 2 + 2)
```

Output:

```text
average of (7, 5) and (5, 6): (6.0, 5.5)
squared distance from (7, 5) to it: 1.25  plain distance: 1.118
2^9 = 512  2^99 = 6.34e+29
triangle: 10 - 3 = 7 (a detour of 3 km then at most 10 km)
z-score of 20: -1.342
variance of a mean of n values, sigma^2 = 100: {1: 100.0, 10: 10.0, 100: 1.0}
Amdahl, f = 0.2, W = 8: 3.33
14 operations per point for K = 2, D = 2: 14
```

**Reading the output.**

- The average of $(7, 5)$ and $(5, 6)$ is $(6, 5.5)$, and the squared distance to it is 1.25.
- $2^{9} = 512$ and $2^{99} \approx 6.34 \times 10^{29}$.
- The triangle bound is 7, the z-score of 20 is $-1.342$ and the variance of a mean falls from 100 to 10 to 1.
- Amdahl with 20% sequential work and 8 workers gives 3.33, and $3KD + K = 14$ for $K = D = 2$.

**Line by line.**

- `math.sqrt(...)` is used only for the plain distance; the squared form needs none.

## Where to go next

- Start the session: [The Kernel Trick by Example and SGD Revisited](/docs/bits/mlso-madhusudhanan/session-7/kernel-trick-sgd-recap).
