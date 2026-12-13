---
id: bits-mlsom-s4-prereqs
title: "Before You Start: Parallel Trees and Forests"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/session-4/before-you-start
description: "The small pieces of maths and background needed for session 4: powers of two and logarithms, running totals, Gini impurity, speedup and efficiency, pairs and the number e."
tags: [bits, ml-system-optimization]
---

**In one line.** Everything in this session uses a few small tools: powers of two, running totals, Gini impurity, speedup, counting pairs and the number $e^{-1}$.

:::note Source and status
- Class of Prof. Madhusudhanan B, 29 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Deck `MLSO_Session_5_new.pptx` ("ML System Optimization, Session 5: Parallel Trees and Forests"). The class read slides 5 to 16; slides 17 to 26 were not reached and are in [From the slides](/docs/bits/mlso-madhusudhanan/session-4/slides-forests-at-scale). An earlier deck file, `29-11-2026.pptx`, held kNN to CNN slides; those notes are kept in the last chapter.
- Code run with Python 3.12.4 and numpy 2.5.5. Every number below is printed by the block.
- General background items link to the nearest chapter that uses them. The recording has no quiz.
:::

:::tip Before you start
- Reading time: about 15 minutes.
- After this page you can read the formulas of the session without stopping.
:::

## In 30 seconds

- A tree splits data again and again, so the number of nodes doubles each level: powers of two.
- A tree is scored by how mixed its groups are: Gini impurity.
- Parallel work is judged by speedup: serial time divided by parallel time.
- Analogy: a relay of runners. The leg lengths add up (work), and the baton hand-overs in order are the span.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Power of two | 2 multiplied by itself | $2^{10} = 1024$ |
| Logarithm base 2 | How many doublings reach a number | $\log_2 256 = 8$ |
| Running total | Sum of the items so far | 1, 2, 2, 3, 3, 3 |
| Gini impurity | $1 - \sum p^2$ | 0.5 for a 50:50 node |
| Speedup | Serial time over parallel time | 40 s to 10 s is 4 |
| Efficiency | Speedup divided by workers | 4 on 8 workers is 0.5 |
| Pair count | $k(k-1)/2$ pairs among $k$ items | 6 pairs for 4 items |
| $e^{-1}$ | About 0.3679 | Chance a row is never drawn |

## Each tool, with a chapter that uses it

- Powers of two and logarithms.
  - A binary tree has $2^{\ell}$ nodes at level $\ell$, and $\log_2 L$ levels for $L$ leaves.
  - Used in [Split search and growth](/docs/bits/mlso-madhusudhanan/session-4/split-search-and-growth) and [Random forest at scale](/docs/bits/mlso-madhusudhanan/session-4/random-forest-at-scale).
- Ceiling.
  - $\lceil 200/32 \rceil = 7$: if work does not divide evenly, someone gets one more.
  - Used in [Partitioning and histograms](/docs/bits/mlso-madhusudhanan/session-4/partitioning-and-histograms).
- Running totals.
  - A running total over a sorted list gives class counts at every cut in one pass.
  - Used in [Split search and growth](/docs/bits/mlso-madhusudhanan/session-4/split-search-and-growth).
- Gini impurity: $G = 1 - \sum_c p_c^2$.
  - A node with 2 of 3 in one class has $G = 1 - 4/9 - 1/9 = 0.444$.
  - General background; used in [Split search and growth](/docs/bits/mlso-madhusudhanan/session-4/split-search-and-growth).
- Speedup and efficiency, and Amdahl's law.
  - Taught in [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
  - Used in [Work, span and Brent](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent).
- Work, span and scheduling.
  - Load balance and makespan: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).
  - Used in [Balancing and GPU histograms](/docs/bits/mlso-madhusudhanan/session-4/balancing-and-gpu-histograms).
- Latency and bandwidth of a message: [Clusters](/docs/bits/ml-system-optimization/session-4/clusters).
- Counting pairs: $k$ items have $k(k-1)/2$ pairs. General background; used for atomic collisions.
- The number $e$: $e^{-1} \approx 0.3679$ is the limit of $(1 - 1/N)^N$. General background; used for the Poisson bootstrap.

```python
import math
import numpy as np

print("powers of two:", [2**i for i in range(11)], " 2^20 =", 2**20)
print("log2 of 256 =", math.log2(256), " log2 of 1024 =", math.log2(1024))
print("ceiling of 200/32 =", math.ceil(200 / 32))
y = np.array([1, 1, 0, 1, 0, 0])
print("running total of", y.tolist(), "=", np.cumsum(y).tolist())
p = 2 / 3
print("Gini of 2 of 3: %.3f" % (1 - p**2 - (1 - p) ** 2))
print("e^-1 = %.4f" % math.exp(-1))
print("pairs among 4 items: 4 * 3 / 2 =", 4 * 3 // 2)
print("speedup with 40 s serial and 10 s parallel:", 40 / 10, " efficiency:", 40 / 10 / 8, "on 8 workers")
```

**Reading the output**

- Powers of two go 1, 2, 4, ..., 1024, and $2^{20} = 1\,048\,576$.
- $\log_2 256 = 8$ and $\log_2 1024 = 10$.
- $\lceil 200/32 \rceil = 7$. The running total of `[1, 1, 0, 1, 0, 0]` is `[1, 2, 2, 3, 3, 3]`.
- Gini for 2 of 3 is 0.444, $e^{-1} = 0.3679$ and 4 items have 6 pairs.
- A job taking 40 s serially and 10 s in parallel has speedup 4, and efficiency 0.5 on 8 workers.

**Line by line**

- `math.ceil(200 / 32)` rounds up, because a fraction of a feature cannot be given to a worker.
- `np.cumsum(y)` is the one-pass running total used by the split search.

## Check yourself

- I can compute $2^{\ell}$, $\log_2 L$, a running total and a Gini value.
- I can compute speedup and efficiency from two times.

## Where to go next

- Start with [Work, span and Brent's theorem](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent).
