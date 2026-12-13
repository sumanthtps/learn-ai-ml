---
id: bits-mlsom-num-model-paper-1
title: "Model paper 1: mid-semester test (EC-2 style) with solutions"
sidebar_label: "10 · Model paper 1 (mid-sem)"
sidebar_position: 10
slug: /bits/mlso-madhusudhanan/numericals/model-paper-1
description: "A 30-mark, 2-hour model mid-semester paper for ML System Optimization (AIMLCZG516) in the format of the March 2026 EC-2 paper, weighted by topic likelihood, with full solutions and a marking scheme."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** A practice mid-semester paper built like the March 2026 one: 5 questions, 30 marks, 2 hours, more than half numerical.

:::tip Before you start

- Revise [Foundations](/docs/bits/mlso-madhusudhanan/numericals/foundations), [Hardware](/docs/bits/mlso-madhusudhanan/numericals/hardware), [Clusters, TPU, kNN](/docs/bits/mlso-madhusudhanan/numericals/clusters-tpu-knn) and [Trees and forests](/docs/bits/mlso-madhusudhanan/numericals/trees-forests).
- Time yourself: 2 hours, closed book, then mark with the scheme.
- After this paper you can:
  - judge whether you are ready for EC-2;
  - see which topic still costs you marks.

:::

:::note Source and status
- Written for this site. It is not an official paper.
- Format copied from the EC-2 paper of 15 March 2026: 5 questions, marks 6 + 6 + 6 + 7 + 5, lettered sub-parts, 1 to 2 marks each.
- Topics weighted by the mid-semester column of [the exam guide](/docs/bits/mlso-madhusudhanan/numericals/exam-guide): throughput and Little's law, Amdahl, kNN and top-k, forests and scheduling, reductions and message cost, GPU execution.
- Every answer was computed with Python 3.9.6 on 11 December 2026.
:::

## In 30 seconds

- Q1 is GPU and SIMD, mixing theory and short numbers.
- Q2 to Q5 are numericals with one "justify" line each.
- Like a mock driving test: same route as the real one, different traffic.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Marking scheme | Marks per step of an answer | 1 mark formula, 1 mark number |
| Warp efficiency | Useful lane-cycles over all lane-cycles | 45% |
| Free trees | Trees that fit in the last round at no extra time | 84 |

## The idea in plain words

- Each sub-part asks for one formula and one number. Show both.
- State assumptions at the top of each answer, as the paper asks.

### Worked example, step by step

How Q5(a) is marked (1 mark):

1. Steps $= \log_2 2^{24} = 24$ (half mark).
2. Time $= 24 \times 1.5 = 36$ µs (half mark).

$$
T = \log_2 n \cdot t_{step}
$$

- In words: halvings times the time per halving.

## The paper

> **Birla Institute of Technology & Science, Pilani**
> Work Integrated Learning Programmes Division
> Mid-Semester Test (EC-2 Regular), MODEL PAPER 1
> Course No.: AIMLCZG516 · Course Title: ML SYSTEM OPTIMIZATION
> Nature of Exam: Closed Book · Weightage: 30% · Duration: 2 Hours · No. of Questions: 5 · Total: 30 Marks
>
> Note to Students: All parts of a question should be answered consecutively. Each answer should start from a fresh page. Assumptions made if any, should be stated clearly at the beginning of your answer.

**Q1.** [6 Marks] A GPU runs an ML kernel in warps of 32 threads.

- a) Explain the difference between SIMD and SIMT execution, and why SIMT suits element-wise tensor operations. (2 marks)
- b) A warp executes `if (i % 4 == 0) A(); else B();` where A takes 12 cycles and B takes 8 cycles. How many cycles does the warp take, and what is its lane efficiency? (2 marks)
- c) Each thread j reads the FP32 element at index 4j. With 32-byte memory sectors, what fraction of fetched bytes is used? (1 mark)
- d) How many FP32 lanes does a 512-bit SIMD register have, and how many instructions add two vectors of 1 000 000 floats? (1 mark)

**Q2.** [6 Marks] A recommendation service receives 40 000 requests/sec at peak. Each request needs 6 ms of CPU time on one core. Utilisation must stay at or below 75%.

- a) Estimate the minimum number of cores and the throughput capacity required. (2 marks)
- b) Using Little's Law, find the average number of requests in the system and in the queue if the average latency is 80 ms. (2 marks)
- c) A nightly batch-scoring job takes 1 200 s on one core and is 92% parallelisable. Find the speedup and efficiency on 16 cores, the new run time, and the maximum possible speedup. (2 marks)

**Q3.** [6 Marks] A kNN service holds n = 8 × 10⁶ training samples of d = 128 features, sharded evenly over P = 32 workers. Each distance term costs 2 FLOPs; each worker runs at 20 GFLOP/s. k = 10.

- a) Find the distance terms per query and the time per query on one worker and on 32 workers (ideal). (2 marks)
- b) Each worker sends its local top-k to a coordinator; each candidate is 16 bytes. Find the items and bytes sent. (1 mark)
- c) How many rounds does a tree merge need? If instead the coordinator sorts all candidates, give the complexity and the approximate comparisons. (2 marks)
- d) With α = 5 µs and 10 GB/s, find the cost of one worker's message. Is it latency-bound or bandwidth-bound? Justify. (1 mark)

**Q4.** [7 Marks] A random forest of 300 trees is trained with tree-level parallelism.

- a) Each tree takes 1.2 s on one core. The cluster has 4 nodes × 24 cores. The 3.2 GB dataset is first broadcast to every node at 8 GB/s. Find the number of rounds, the total time, the speedup, the efficiency and the number of trees that could be added at no extra time. (4 marks)
- b) Inside one tree, 7 independent subtrees take 8, 7, 6, 5, 4, 3 and 3 s. Schedule them on 3 cores by round-robin (in the given order) and by LPT. Give both makespans, the lower bound and the optimal makespan. (3 marks)

**Q5.** [5 Marks]

- a) An array of n = 2²⁴ values is summed by a parallel tree reduction. Each step takes 1.5 µs. Steps and total time? (1 mark)
- b) Message cost is $t_s + m \cdot t_w$ with $t_s$ = 20 µs and $t_w$ = 1 ns/byte. Find the cost of a 64 KB message and the message size at which the two terms are equal. (2 marks)
- c) A training step on N GPUs takes $T(N) = 10 + 390/N + 1.5(N-1)$ ms. Find the best integer N and the speedup over one GPU. (2 marks)

\*\*\*\*\*\*\*\*\*\*\*

## Solutions and marking scheme

<details>
<summary><strong>Q1 solution (6 marks).</strong></summary>

- (a) SIMD: one instruction drives several data lanes in one vector register, written explicitly by the programmer or compiler. SIMT: each thread is written as scalar code; the GPU groups 32 threads into a warp that issues one instruction for all of them. Element-wise ops apply the same code to every index with no dependence, so warps stay converged. (1 mark each point.)
- (b) Lanes 0, 4, 8, … (8 lanes) run A; 24 lanes run B. The warp runs both paths in turn: $12 + 8 = 20$ cycles (1 mark).
- Useful lane-cycles $8 \times 12 + 24 \times 8 = 288$ of $32 \times 20 = 640$: 45% (1 mark).
- (c) Stride 4 floats = 16 bytes; a 32-byte sector holds 2 used floats: $8/32 = 25\%$ (1 mark).
- (d) $512/32 = 16$ lanes; $\lceil 10^6/16 \rceil = 62\,500$ instructions (1 mark).

</details>

<details>
<summary><strong>Q2 solution (6 marks).</strong></summary>

- Assumptions: one request occupies one core for 6 ms; no batching.
- (a) Busy cores $40\,000 \times 0.006 = 240$ (1 mark). With the 75% cap: $240/0.75 = 320$ cores, capacity $40\,000/0.75 = 53\,333$ requests/s (1 mark).
- (b) $L = \lambda W = 40\,000 \times 0.08 = 3\,200$ requests (1 mark). In service 240; in queue $40\,000 \times 0.074 = 2\,960$ (1 mark).
- (c) $S = 1/(0.08 + 0.92/16) = 1/0.1375 = 7.27$; $E = 45.5\%$; time $1\,200/7.27 = 165$ s (1 mark). $S_{max} = 1/0.08 = 12.5$ (1 mark).

</details>

<details>
<summary><strong>Q3 solution (6 marks).</strong></summary>

- (a) $nd = 1.024 \times 10^9$ terms, $2.048 \times 10^9$ FLOPs (1 mark). One worker: 102.4 ms; 32 workers: 3.2 ms (1 mark).
- (b) $32 \times 10 = 320$ items, $320 \times 16 = 5\,120$ bytes (1 mark).
- (c) Tree merge: $\log_2 32 = 5$ rounds (1 mark). Sort: $O(Pk \log Pk)$, $320 \log_2 320 \approx 2\,663$ comparisons (1 mark).
- (d) $m = 160$ bytes: $5 + 160 \times 0.0001 = 5.016$ µs. Latency-bound: $m^* = \alpha/\beta = 50\,000$ bytes, and 160 B is far below it (1 mark).

</details>

<details>
<summary><strong>Q4 solution (7 marks).</strong></summary>

- (a) Workers $4 \times 24 = 96$. Rounds $\lceil 300/96 \rceil = 4$ (1 mark). Training $4 \times 1.2 = 4.8$ s; broadcast $3.2/8 = 0.4$ s; total 5.2 s (1 mark).
- Serial $300 \times 1.2 = 360$ s; $S = 360/5.2 = 69.2$; $E = 69.2/96 = 72.1\%$ (1 mark).
- Free trees $4 \times 96 - 300 = 84$. Efficiency is lost to the part-filled last round (12 trees on 96 cores) and the broadcast (1 mark).
- (b) Round-robin: P1 = 8 + 5 + 3 = 16, P2 = 7 + 4 = 11, P3 = 6 + 3 = 9; makespan 16 s (1 mark).
- LPT: 8→P1, 7→P2, 6→P3, 5→P3 (11), 4→P2 (11), 3→P1 (11), 3→P1 (14); makespan 14 s (1 mark).
- Lower bound $\max(36/3, 8) = 12$ s; optimum 12 s with {8, 4}, {7, 5}, {6, 3, 3}. LPT is within Graham's $\frac{4}{3} - \frac{1}{9}$ factor: $14 \le 14.67$ (1 mark).

</details>

<details>
<summary><strong>Q5 solution (5 marks).</strong></summary>

- (a) $\log_2 2^{24} = 24$ steps; $24 \times 1.5 = 36$ µs (1 mark).
- (b) 64 KB = 65 536 bytes: $20 + 65.536 = 85.5$ µs (1 mark). Equal terms at $m = t_s/t_w = 20\,000$ bytes (1 mark).
- (c) $N^* = \sqrt{390/1.5} = \sqrt{260} = 16.1$; $T(16) = 56.875$ ms, $T(17) = 56.94$ ms, so N = 16 (1 mark). $T(1) = 400$ ms; $S = 400/56.875 = 7.03$ (1 mark).

</details>

## Code you can run

This script recomputes every answer in the marking scheme.

```python
import math
import numpy as np

amd = lambda P, N: 1 / ((1 - P) + P / N)
print("Q1", 12 + 8, round((8 * 12 + 24 * 8) / (32 * 20), 3), 8 / 32, 512 // 32, math.ceil(1e6 / 16))
busy = 40000 * 0.006
s = amd(0.92, 16)
print("Q2", busy, busy / 0.75, round(40000 / 0.75), 40000 * 0.08, round(40000 * 0.074), round(s, 2), round(s / 16, 3), round(1200 / s), 1 / 0.08)
print("Q3", 8e6 * 128, 2 * 8e6 * 128 / 20e9 * 1e3, 2 * 8e6 * 128 / 20e9 / 32 * 1e3, 320, 320 * 16, math.log2(32), round(320 * math.log2(320)), 5 + 160 * 1e-4)
tot = math.ceil(300 / 96) * 1.2 + 3.2 / 8
print("Q4a", math.ceil(300 / 96), tot, round(360 / tot, 1), round(360 / tot / 96, 3), 4 * 96 - 300)

def lpt(t, P):
    L = np.zeros(P)
    for x in sorted(t, reverse=True):
        L[np.argmin(L)] += x
    return L.tolist()

st = [8, 7, 6, 5, 4, 3, 3]
print("Q4b", [sum(st[i::3]) for i in range(3)], lpt(st, 3), max(sum(st) / 3, max(st)), round((4 / 3 - 1 / 9) * 12, 2))
T = lambda N: 10 + 390 / N + 1.5 * (N - 1)
best = min(range(1, 100), key=T)
print("Q5", 24 * 1.5, 20 + 65536 * 1e-3, 20e-6 / 1e-9, best, T(best), round(T(1) / T(best), 2))
```

**Reading the output.**

- `Q4b [16, 11, 9] [14.0, 11.0, 11.0] 12.0 14.67`: round-robin 16, LPT 14, bound 12, Graham limit 14.67.
- `Q5 36.0 85.536 20000.0 16 56.875 7.03`: matches the scheme.

**Line by line.**

- `sum(st[i::3])` deals tasks round-robin in the given order.
- `min(range(1, 100), key=T)` is the integer check for the best N.

## Common mistakes

- Q1(b): counting only the A path. Both paths run for the whole warp.
- Q2(a): forgetting the 75% cap.
- Q4(a): dividing 300 by 96 without rounding up the rounds.

## Practice questions

:::note Added for this site
- The paper above is the practice. These two checks help you mark yourself.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What total did you get, and which question lost the most marks?</summary>

- Over 21/30 (70%): ready. Under 15: revisit the topic page for your weakest question first.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Redo Q4(a) with 5 nodes instead of 4.</summary>

- 120 workers: $\lceil 300/120 \rceil = 3$ rounds = 3.6 s + 0.4 s = 4.0 s; $S = 90$; $E = 75\%$; free trees 60.

</details>

## Go deeper

- The real EC-2 paper solved in [Past-paper numericals](/docs/bits/mlso-madhusudhanan/numericals/past-papers).

## Check yourself

- I can finish a 30-mark paper in 2 hours.
- I can show formula, numbers, units and a one-line meaning in every numerical.

## Where to go next

- Next: [Model paper 2 (comprehensive)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-2).
- Related: [Exam pattern and likelihood](/docs/bits/mlso-madhusudhanan/numericals/exam-guide).
