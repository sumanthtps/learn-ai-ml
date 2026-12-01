---
id: bits-mlso-s4-prereqs
title: "Before You Start: What Session 4 Assumes"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/ml-system-optimization/session-4/before-you-start
description: "The small set of ideas Session 4 builds on: speedup and efficiency, Amdahl's law, latency and bandwidth, memory levels, MIMD, dot products and matrix multiplication, and distance and voting."
tags: [bits, ml-system-optimization]
---

**In one line.** Session 4 needs a few numbers you can compute with a pencil: speedup, efficiency, a dot product and a distance.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Prepared for class meeting 4 (22 November 2026). Each item below is either linked to the session that teaches it or marked General background.
- The two code blocks were run with Python 3.12.4 and numpy 2.5.5.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 3 minutes to run the code.
- After this page you can compute speedup and efficiency, state Amdahl's limit, take a dot product and a squared distance, and count MACs.
:::

## In 30 seconds

- Parallel work is like painting a fence with friends: more friends help, but handing out brushes and waiting for the slowest friend costs time.
- This session asks where that time goes: messages, memory and merging.
- Analogy: a relay race. The baton pass is communication; the slowest runner decides the finish.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Speedup | Old time divided by new time | 100 s to 30 s is 3.33 |
| Efficiency | Speedup per processor | 3.33 / 4 is 83 percent |
| Amdahl's law | Speedup limit from the serial part | 5 percent serial caps at 20 |
| Latency | Time to start one thing | 2 microseconds |
| Bandwidth | Data moved per second | 50 GB/s |
| Dot product | Sum of pairwise products | 2x1 + 1x4 + 3x2 = 12 |
| Logarithm base 2 | How many halvings | log2 16 is 4 |

## Speedup, efficiency and Amdahl's law

- Where taught: [Session 1](/docs/bits/ml-system-optimization/session-1/before-you-start).
- **Idea**
  - Speedup: $S = T(1)/T(N)$, the single-processor time over the $N$-processor time.
  - Efficiency: $E = S/N$, the share of the ideal speedup achieved.
  - Amdahl's law: with parallel fraction $P$, $S(N) = 1/((1-P) + P/N)$, so $S \le 1/(1-P)$.
- **Worked example**
  1. $T(1) = 100$ s and $T(4) = 30$ s.
  2. $S = 100/30 = 3.33$.
  3. $E = 3.33/4 = 83$ percent.
  4. With $P = 0.95$ the limit is $1/0.05 = 20$, however many processors.
- **In words:** speedup says how much faster; efficiency says how well the processors were used.
- **Failure case:** a high speedup on many processors can hide a low efficiency (Session 4 shows 7.6 on 32 nodes is 24 percent).

## Latency, throughput and load balance

- Where taught: latency and throughput in [Session 1](/docs/bits/ml-system-optimization/session-1/before-you-start); load balance and makespan in [Session 2](/docs/bits/ml-system-optimization/session-2/before-you-start).
- **Idea**
  - Latency: the time to complete or start one operation.
  - Throughput: operations completed per second.
  - Makespan: the finish time of the last task; the slowest processor decides.
- Example: one worker has 100 tasks and another 10; the job finishes at 100, not 55.

## Memory levels, HBM, roofline and MIMD

- Where taught: [Session 3](/docs/bits/ml-system-optimization/session-3/before-you-start).
- **Idea**
  - Memory hierarchy: registers, L1, L2, L3, main memory (DRAM), storage; each level is bigger and slower than the one above.
  - HBM: stacked memory with very high bandwidth, used with GPUs and TPUs.
  - Roofline: performance is the lower of the compute peak and bandwidth times operations per byte.
  - MIMD: multiple instructions on multiple data; each processor runs its own program on its own data.
  - Shared memory: all cores see one address space. Distributed memory (this session) does not.

## Dot product, matrix multiplication and a distance

- Where taught: General background.
- **Idea**
  - Dot product: multiply pairwise and add. Each pair is one MAC (multiply-accumulate).
  - Matrix product: entry $(i, j)$ is row $i$ dotted with column $j$.
  - Squared distance: sum of squared feature gaps.
  - Big-O: $O(nd)$ means work grows in proportion to $n$ times $d$.
- **Worked example**
  1. $w = (2, 1, 3)$, $x = (1, 4, 2)$: $2 + 4 + 6 = 12$, three MACs.
  2. $A = [[1,2],[3,4]]$, $B = [[5,6],[7,8]]$: entry $(0,1) = 1 \times 6 + 2 \times 8 = 22$; a $2 \times 2$ product uses 8 MACs.
  3. Points $(1, 2)$ and $(4, 6)$: $9 + 16 = 25$, distance 5.

## Code you can run: the two prerequisite blocks

- We compute speedup, efficiency and Amdahl values, then a dot product, a matrix entry and a distance.

```python
import math

def speedup(t1, tn):
    return t1 / tn

def efficiency(t1, tn, n):
    return t1 / tn / n

t1, n, tn = 100.0, 4, 30.0
print("speedup:", round(speedup(t1, tn), 2))
print("efficiency:", round(efficiency(t1, tn, n) * 100, 1), "%")

parallel_fraction = 0.95
for n in [4, 64, 10 ** 6]:
    s = 1 / ((1 - parallel_fraction) + parallel_fraction / n)
    print("Amdahl, N =", n, "->", round(s, 2))
print("limit:", round(1 / (1 - parallel_fraction), 1))

print("log2 of 4, 16, 64:", [int(math.log2(v)) for v in (4, 16, 64)])
print("10^6 * 100 =", 10 ** 6 * 100)
```

**Reading the output**

- Speedup 3.33 and efficiency 83.3 percent, as in the example.
- Amdahl with $P = 0.95$: 3.48 on 4 processors, 15.42 on 64, 20.0 for a million. The limit is 20.0.
- `log2` of 4, 16 and 64 is 2, 4 and 6.

**Line by line**

- `1 / ((1 - parallel_fraction) + parallel_fraction / n)` is Amdahl's law.

```python
import numpy as np

w = np.array([2.0, 1.0, 3.0])
x = np.array([1.0, 4.0, 2.0])
print("dot product:", float(w @ x), "=", " + ".join(f"{a}x{b}" for a, b in zip(w, x)))

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
C = A @ B
print("C[0, 1] =", int(C[0, 1]), "= 1x6 + 2x8 =", 1 * 6 + 2 * 8)
print("MACs in a 2x2 product:", 2 * 2 * 2)

p = np.array([1.0, 2.0])
q = np.array([4.0, 6.0])
sq = float(((p - q) ** 2).sum())
print("squared distance:", sq, "distance:", sq ** 0.5)
```

**Reading the output**

- The dot product is 12, entry $C[0,1]$ is 22, and a $2 \times 2$ product uses 8 MACs.
- The squared distance is 25.0 and the distance 5.0; ranking by 25 or by 5 gives the same order.

**Line by line**

- `w @ x` is the dot product; `A @ B` is the matrix product.

## Common mistakes

- Mistake: treating efficiency and speedup as the same.
  - Why it feels right: both rise with more processors at first.
  - Instead: $E = S/N$; report both.
- Mistake: forgetting that nodes cannot see each other's memory.
  - Why it feels right: threads on one machine share memory.
  - Instead: in a cluster, data moves only as messages.
- Mistake: counting a multiply-add as one operation in peak figures.
  - Why it feels right: it is one MAC.
  - Instead: peak figures count two operations per MAC.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> $T(1) = 80$ s, $T(8) = 20$ s. Find $S$ and $E$.</summary>

- $S = 80/20 = 4$.
- $E = 4/8 = 50$ percent.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> What is the Amdahl limit when 10 percent is serial?</summary>

- $1/0.10 = 10$.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Squared distance between $(0, 0)$ and $(3, 4)$?</summary>

- $9 + 16 = 25$.

</details>

## Go deeper

- Session 1 to 3 notes of this course, linked above.

## Check yourself

- I can compute speedup, efficiency and Amdahl's limit.
- I can take a dot product and count the MACs in a matrix product.
- I can compute a squared distance.

## Where to go next

- Next: [Scaling clusters](/docs/bits/ml-system-optimization/session-4/clusters).
