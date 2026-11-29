---
id: bits-mlso-s5-prereqs
title: "Before you start: what you need for parallel trees and forests"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/ml-system-optimization/session-5/before-you-start
description: "The small pieces of maths, tree learning and parallel vocabulary you need before the parallel trees and forests chapters."
tags: [bits, ml-system-optimization]
---

**In one line.** Everything in the three chapters rests on a handful of small ideas: ceilings and logarithms, class counts and Gini impurity, a bootstrap sample, and the words work, span and efficiency.

:::note Source and status
- This page belongs to Session 5 (deck 5, parallel trees and forests).
- Session 5 has slides only. There is no recording yet.
- The pages follow the deck's order only. They will be rebuilt in class order when the recording is available.
- Both code blocks were run with Python 3, numpy and the standard library. Every printed number below comes from those runs.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 3 minutes to run the code.
- After this page you can:
  - compute a ceiling, a base-2 logarithm and a running total by hand;
  - compute the Gini impurity of a node;
  - say what a bootstrap sample is and which rows it leaves out;
  - read the words work, span, speedup and efficiency.
:::

## In 30 seconds

- A decision tree asks yes/no questions about a row until it can name a class.
- Training it means choosing the best question at each node.
- Choosing the question means counting classes on each side of a possible split.
- Counting is easy to share among workers; deciding after the count is not.
- Analogy: a team of auditors can each count a pile of invoices, but one manager must read all the totals before choosing the next question.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Sample (row) | One training example | One invoice |
| Feature (column) | One measured property of a sample | Amount, date, vendor |
| Class | The label to predict | Fraud or not fraud |
| Gini impurity | How mixed the classes in a node are | 0.5 for a 50/50 node, 0 for a pure node |
| Histogram | Counts per bin, per class, for one feature | Bin 3 holds 12 samples of class 0 |
| Bootstrap | A same-size sample drawn with replacement | 10 draws from 10 rows |
| Work | Total number of operations | 2 billion checks |
| Span | Longest chain of steps that must run in order | 20 rounds |
| Speedup, efficiency | Old time over new time; speedup divided by workers | 48 h to 2.9 min; 100 percent is perfect |

## Small arithmetic you need

- Ceiling: $\lceil x \rceil$ rounds up. A partly full round still takes a full round.
  - $\lceil 500/128 \rceil = 4$, because $3 \times 128 = 384$ is not enough.
- Logarithm base 2: how many times you can halve a number.
  - $\log_2 8 = 3$ and $\log_2 256 = 8$.
  - A tree of $P$ workers adding totals in pairs needs $\log_2 P$ steps.
- Doubling: a tree level has twice as many nodes as the level above.
  - Level $\ell$ has $2^\ell$ nodes; levels 0 to 3 hold $1 + 2 + 4 + 8 = 15$ nodes.
- Running total (prefix sum, scan): the total of the first $k$ items, for every $k$.
  - For 3, 1, 2 the running totals are 3, 4, 6.
- Units: $1$ ns $= 10^{-9}$ s, $1$ µs $= 10^{-6}$ s, 1 GB $= 10^9$ bytes.

**Worked example.**

1. A job has $6.25 \times 10^7$ updates at 1 ns each.
2. Time $= 6.25 \times 10^7 \times 10^{-9}$ s $= 0.0625$ s.
3. That is 62.5 ms.
- **In words:** multiply the count by the cost of one step, then change units.

## Code you can run: the arithmetic

The block below checks every number in the list above.

```python
import math
import numpy as np

print("ceil(500 / 128) =", math.ceil(500 / 128), " floor =", 500 // 128)
print("log2(8) =", math.log2(8), " log2(256) =", math.log2(256), " log2(1000) = %.2f" % math.log2(1000))
print("2**11 =", 2**11, " sum of 2**l for l=0..3 =", sum(2**l for l in range(4)))
x = np.array([3, 1, 2, 1, 3, 3])
print("bincount:", np.bincount(x).tolist())
print("running sum:", np.cumsum(x).tolist())
print("1 GB = 1e9 bytes; 1.6e9 B / 10e9 B/s = %.2f s" % (1.6e9 / 10e9))
print("1 ns * 6.25e7 = %.1f ms" % (6.25e7 * 1e-9 * 1e3))
```

**Reading the output**

- `ceil(500 / 128) = 4` while the floor is 3: the fourth round is partly empty but still happens.
- `log2(1000)` is 9.97, so a reduction over 1000 workers takes about 10 steps.
- `bincount` counts how often each value 0, 1, 2, 3 appears: zero 0s, two 1s, one 2 and three 3s.
- `cumsum` is the running total used later as the scan.
- 62.5 ms is the per-level time used in the partitioning example.

**Line by line**

- `500 // 128` is integer division; it rounds down, which is the wrong rule for rounds.
- `np.cumsum` returns the whole running-total array in one call.

## Gini impurity and the bootstrap

- Gini impurity of a node with class shares $p_c$:

$$G = 1 - \sum_c p_c^2$$

- **In words:** one minus the chance that two samples drawn from the node have the same class; 0 means pure.
- **Worked example.** Labels 1, 1, 0, 1, 0, 0.
  1. Class 1 has share 3/6 = 0.5 and class 0 has share 0.5.
  2. $G = 1 - 0.25 - 0.25 = 0.5$.
  3. A pure node has $G = 0$.
- **Failure case:** Gini of a very small node swings a lot, so thresholds that isolate one sample look perfect.
- A bootstrap sample draws $n$ rows from $n$ rows with replacement.
  - Some rows appear twice or more; some never appear.
  - The rows that never appear are the out-of-bag rows for that tree.

```python
import numpy as np

labels = np.array([1, 1, 0, 1, 0, 0])
p1 = labels.mean()
print("class-1 share %.3f, Gini = 1 - p1^2 - p0^2 = %.3f" % (p1, 1 - p1**2 - (1 - p1) ** 2))
pure = np.array([1, 1, 1])
print("pure node Gini =", 1 - pure.mean() ** 2 - (1 - pure.mean()) ** 2)

rng = np.random.default_rng(0)
sample = rng.integers(0, 10, 10)
print("bootstrap of 10 row ids:", sample.tolist())
print("rows never drawn:", sorted(set(range(10)) - set(sample.tolist())))
x = np.array([5.0, 1.0, 4.0, 2.0])
order = np.argsort(x)
print("sorted order", order.tolist(), "values", x[order].tolist())
```

**Reading the output**

- Gini of the 3-versus-3 node is 0.500 and of a pure node 0.0.
- In the bootstrap of 10 row ids, row 0 appears three times and rows 4, 7 and 9 never appear.
- `argsort` gives the order that sorts a feature; the next chapter scans labels in that order.

**Line by line**

- `rng.integers(0, 10, 10)` draws with replacement, which is what makes it a bootstrap.
- `set(range(10)) - set(...)` finds the rows that were never drawn.

## Where each idea is used

| Idea | Used in |
| --- | --- |
| Ceiling, logarithm, doubling | All three chapters: rounds, reductions, level sizes |
| Running total (scan) | [Parallel tree building](/docs/bits/ml-system-optimization/session-5/parallel-tree-building) |
| Gini impurity | [Parallel tree building](/docs/bits/ml-system-optimization/session-5/parallel-tree-building) |
| Bootstrap, out-of-bag | [Forests, inference and boosting](/docs/bits/ml-system-optimization/session-5/forests-inference-and-boosting) |
| Work, span, speedup, efficiency | General background from earlier sessions of this course (performance metrics and Amdahl's law); restated in the first chapter |
| Cost of sending data (latency plus size over bandwidth) | General background from earlier sessions (the alpha-beta model); restated where used |

## Common mistakes

- Mistake: treating $\lceil 500/128 \rceil$ as 3.9 workers' worth of time.
  - Why it feels right: division gives 3.9.
  - Do instead: count whole rounds.
- Mistake: reading Gini 0.5 as "50 percent wrong".
  - Why it feels right: the number looks like a percentage.
  - Do instead: treat it as the chance that two draws disagree in a balanced two-class node.
- Mistake: thinking a bootstrap uses a random 63 percent of the rows without repeats.
  - Why it feels right: about 63 percent of rows do appear.
  - Do instead: remember rows can repeat; 63 percent is the share of distinct rows.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A node holds 8 samples of class A and 2 of class B. What is its Gini impurity?</summary>

- Shares are 0.8 and 0.2.
- $G = 1 - 0.64 - 0.04 = 0.32$.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> 300 trees are trained on 128 workers, one tree each per round. How many rounds, and how many workers idle in the last?</summary>

- $\lceil 300/128 \rceil = 3$ rounds.
- Two full rounds train 256 trees; the last trains 44.
- $128 - 44 = 84$ workers idle in round 3.

</details>

<details>
<summary><strong>Q3 (Stretch).</strong> Why does adding up $P$ partial results in pairs take $\log_2 P$ steps, not $P$?</summary>

- Each step halves the number of partial results, and all pairs in a step add at the same time.
- $P = 8$ goes 8, 4, 2, 1: three steps.
- Adding one by one would take 7 steps.

</details>

## Go deeper

- The deck's own reference list is given at the end of each chapter in this session.
- Gini impurity and bootstrap sampling are standard in any decision-tree text; none was re-opened for this page.

## Check yourself

- I can round a division up to whole rounds.
- I can compute Gini impurity for a two-class node.
- I can name which rows a bootstrap leaves out.
- I can say what work and span mean in one sentence each.

## Where to go next

- Next: [Parallel tree building](/docs/bits/ml-system-optimization/session-5/parallel-tree-building).
