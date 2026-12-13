---
id: bits-mlsom-num-model-paper-2
title: "Model paper 2: comprehensive test (EC-3 style) with solutions"
sidebar_label: "11 · Model paper 2 (compre)"
sidebar_position: 11
slug: /bits/mlso-madhusudhanan/numericals/model-paper-2
description: "A 40-mark, 2.5-hour model comprehensive paper for ML System Optimization (AIMLCZG516) in the format of the May 2026 EC-3 paper, weighted by topic likelihood, with full solutions and a marking scheme."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** A practice comprehensive paper built like the May 2026 one: 6 questions, 40 marks, 2.5 hours, heavy on distributed training communication.

:::tip Before you start

- Revise [SVM, GD and SGD](/docs/bits/mlso-madhusudhanan/numericals/svm-gd-sgd), [Distributed K-Means](/docs/bits/mlso-madhusudhanan/numericals/kmeans) and [Past-paper numericals](/docs/bits/mlso-madhusudhanan/numericals/past-papers).
- Time yourself: 2.5 hours, closed book, then mark with the scheme.
- After this paper you can:
  - judge whether you are ready for EC-3;
  - see which communication model still trips you up.

:::

:::note Source and status
- Written for this site. It is not an official paper.
- Format copied from the EC-3 paper of 24 May 2026: 6 questions, marks 10 + 4 + 6 + 8 + 6 + 6, one long scenario question first.
- Topics weighted by the comprehensive column of [the exam guide](/docs/bits/mlso-madhusudhanan/numericals/exam-guide): parameter server and ring all-reduce, SSP, K-Means with Amdahl, SVM at scale, SGD batch size.
- Later-session topics in the real paper (D-SGD, FlexReduce) are not in the Session 1 to 6 decks, so they are not asked here.
- Every answer was computed with Python 3.9.6 on 11 December 2026.
:::

## In 30 seconds

- Q1 and Q4 are the communication questions: 18 of 40 marks.
- Q2 is SSP, Q3 K-Means with Amdahl and Gustafson, Q5 kernel SVM at scale, Q6 SGD batch size and learning rate.
- Like the real paper, about half the marks are numbers and half are "justify".

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Hierarchical all-reduce | Ring inside each node, then across nodes | NVLink then InfiniBand |
| Gustafson speedup | Speedup when the problem grows with p | $0.04 + 0.96p$ |
| Critical batch | Batch beyond which steps barely fall | $B_{noise}$ = 2 048 |

## The idea in plain words

- Always split communication by link: fast inside the node, slow between nodes.
- For Amdahl vs Gustafson, ask whether the problem size is fixed or grows.

### Worked example, step by step

How Q4(b) is marked (2 marks):

1. Ring across 4 nodes: factor $2 \times 3/4 = 1.5$ (half mark).
2. $1.5 \times 2.6 \text{ GB} / 50 \text{ GB/s} = 0.078$ s = 78 ms (1 mark).
3. One line: the inter-node ring is 8× the intra-node one (half mark).

$$
T_{ring} = 2\,\frac{p-1}{p}\,\frac{G}{B}
$$

- In words: the ring factor times bytes over link bandwidth.

## The paper

> **Birla Institute of Technology & Science, Pilani**
> Work Integrated Learning Programmes Division
> End-Semester Test (EC-3 Regular), MODEL PAPER 2
> Course No.: AIMLCZG516 · Course Title: ML SYSTEM OPTIMIZATION
> Nature of Exam: Closed Book · Weightage: 30% · Duration: 2.5 Hours · No. of Questions: 6 · Total: 40 Marks
>
> Note to Students: All parts of a question should be answered consecutively. Each answer should start from a fresh page. Assumptions made if any, should be stated clearly at the beginning of your answer.

**Q1.** [10 Marks] A 2-billion-parameter model is trained with FP16 gradients on 32 workers using a Parameter Server. Every link (worker and server) runs at 25 GB/s.

- a) Differentiate synchronous and asynchronous SGD in terms of staleness, convergence and throughput, with a text timeline for 3 workers. [3M]
- b) Compute the gradient size per worker, and the communication time per step with (i) one PS node, (ii) 8 PS shards, (iii) a ring all-reduce instead. [3M]
- c) One worker is consistently 2.5× slower. Quantify the effect on synchronous throughput and on the asynchronous update rate, and give one mitigation for each mode. [2M]
- d) Recommend PS or ring for this job. State two trade-offs. [2M]

**Q2.** [4 Marks] An SSP job has s = 5 and 8 workers at iterations 40, 43, 38, 45, 41, 44, 39, 42.

- a) Identify $t_{fast}$, $t_{slow}$ and the staleness. Is the system within bounds? What is the highest iteration any worker may run? [2M]
- b) The worker at 38 advances to 41 and the worker at 39 advances to 40. New staleness? May the worker at 45 start iteration 46? [1M]
- c) What does s = 0 reduce to, and what happens as s grows without limit? [1M]

**Q3.** [6 Marks] K-Means on a cluster: N = 2 × 10⁹ points, d = 32, k = 64, one iteration costs $2Nkd$ FLOPs, p = 250 processors at 16 GFLOPS each.

- a) Compute $T_{seq}$ for one iteration. [2M]
- b) Compute the ideal $T_{parallel}$ and speedup. [1M]
- c) With 4% non-parallelisable work, compute the Amdahl speedup at p = 250 and as p → ∞, and the resulting iteration time. [2M]
- d) If the dataset grows in proportion to p, what speedup does Gustafson's law give at p = 250? Why does it differ from (c)? [1M]

**Q4.** [8 Marks] A 1.3-billion-parameter model (FP16 gradients) trains on 4 nodes × 8 GPUs. NVLink: 450 GB/s inside a node. InfiniBand: 50 GB/s between nodes. Forward 0.12 s, backward 0.24 s; local batch 16 sequences per GPU.

- a) Compute the intra-node ring all-reduce time. [2M]
- b) Compute the inter-node ring all-reduce time across the 4 nodes. [2M]
- c) Compute the step time without overlap and with all-reduce overlapped with the backward pass, and the throughput in sequences/second for each. [2M]
- d) Repeat (c) for FP32 gradients. Then estimate a single parameter server at 50 GB/s with FP16 gradients. [2M]

**Q5.** [6 Marks] An RBF SVM is trained on n = 4 × 10⁵ samples with d = 50 features, FP32. Hardware: 4 GPUs, each 80 GB and 25 TFLOP/s effective. Each kernel entry costs 2d FLOPs.

- a) Does the full kernel matrix fit in total GPU memory? Show working. [2M]
- b) How long does computing the unique kernel entries take? What, then, is the bottleneck? [1M]
- c) A cascade SVM uses P = 8 partitions. Memory per partition kernel, and does two per GPU fit? By what factor is one partition's kernel work smaller than the full kernel? [2M]
- d) Random features with D = 1 500: memory of the feature matrix and time to build it on one GPU. [1M]

**Q6.** [6 Marks] Data-parallel SGD with a gradient noise scale $B_{noise}$ = 2 048; $S = S_{min}(1 + B_{noise}/B)$ and $E = E_{min}(1 + B/B_{noise})$.

- a) 8 GPUs with local batch 128. Find S/Smin and E/Emin. Repeat for 32 GPUs at the same local batch, and give the efficiency of the extra GPUs in steps. [3M]
- b) Steps per epoch for n = 10⁶ at both global batches. [1M]
- c) With the linear scaling rule, η₀ = 0.1 works at batch 256. What η at batch 4 096? What else is needed? [1M]
- d) For $J(\theta) = \theta^2$, does gradient descent converge with η = 0.8? With η = 1.2? Justify. [1M]

\*\*\*\*\*\*\*\*\*\*\*

## Solutions and marking scheme

<details>
<summary><strong>Q1 solution (10 marks).</strong></summary>

- Assumptions: FP16 = 2 bytes; every worker pushes and pulls the full gradient each step.
- (a) Sync: barrier every step, staleness 0, convergence as mini-batch SGD, pace of the slowest worker. Async: no barrier, staleness up to about G − 1 = 31 updates, needs a smaller or staleness-aware learning rate, higher throughput (2 marks). Timeline (1 mark):

```text
sync   W1 |==c==|wait|  W2 |===c===|  W3 |==c==|wait|  -> barrier -> update -> next
async  W1 |==c==|u|==c==|u|  W2 |===c===|u|  W3 |==c==|u|==c==|u|  no barrier
```

- (b) $m = 2 \times 10^9 \times 2 = 4$ GB (1 mark). One PS: $2 \times 32 \times 4 / 25 = 10.24$ s. Eight shards: 1.28 s (1 mark). Ring: $2 \times \frac{31}{32} \times \frac{4}{25} = 0.31$ s (1 mark).
- (c) Sync: each step waits 2.5×, throughput $1/2.5 = 40\%$ of normal. Async: $(31 + 0.4)/32 = 98.1\%$ update rate (1 mark). Mitigations: backup workers or rebalancing for sync; staleness-aware learning rate or an SSP bound for async (1 mark).
- (d) Ring: 0.31 s vs 1.28 s even with 8 shards, and no central hot spot, for a dense model (1 mark). Trade-offs: ring needs all workers in lockstep and pays $2(G-1)$ latency steps; PS allows async, sparse and elastic training (1 mark).

</details>

<details>
<summary><strong>Q2 solution (4 marks).</strong></summary>

- (a) $t_{fast} = 45$, $t_{slow} = 38$, staleness 7 > 5: out of bounds (1 mark). Highest allowed iteration $38 + 5 = 43$; workers at 44 and 45 should be blocked (1 mark).
- (b) Iterations become 40, 43, 41, 45, 41, 44, 40, 42: staleness $45 - 40 = 5 = s$, within bounds. Starting 46 would give 6 > 5, so the worker at 45 must wait until the slowest reaches 41 (1 mark).
- (c) s = 0 is bulk synchronous parallel (BSP). As s grows without limit, SSP becomes fully asynchronous (ASP): no waiting, unbounded staleness (1 mark).

</details>

<details>
<summary><strong>Q3 solution (6 marks).</strong></summary>

- (a) $2 \times 2 \times 10^9 \times 64 \times 32 = 8.192 \times 10^{12}$ FLOPs (1 mark); $/1.6 \times 10^{10} = 512$ s (1 mark).
- (b) $512/250 = 2.048$ s; $S = 250$ (1 mark).
- (c) $S(250) = 1/(0.04 + 0.96/250) = 1/0.04384 = 22.8$; $S_\infty = 25$ (1 mark). Iteration time $512/22.8 = 22.4$ s (1 mark).
- (d) $S = 0.04 + 0.96 \times 250 = 240.0$. Amdahl fixes the problem size, so the serial 4% dominates; Gustafson grows the parallel work with p, so the serial share shrinks (1 mark).

</details>

<details>
<summary><strong>Q4 solution (8 marks).</strong></summary>

- Assumptions: $G = 1.3 \times 10^9 \times 2 = 2.6$ GB; hierarchical ring (intra, then inter); 1 GB = $10^9$ B.
- (a) $2 \times \frac78 \times \frac{2.6}{450} = 10.1$ ms (2 marks).
- (b) $2 \times \frac34 \times \frac{2.6}{50} = 78.0$ ms (2 marks).
- (c) Communication 88.1 ms. Serial step $0.36 + 0.0881 = 0.448$ s; throughput $32 \times 16 / 0.448 = 1\,143$ sequences/s (1 mark). Overlap: $0.12 + \max(0.24, 0.088) = 0.36$ s, 1 422 sequences/s; the all-reduce is fully hidden (1 mark).
- (d) FP32: communication 176.2 ms, still below 0.24 s, so the overlapped step stays 0.36 s; the serial step would be 0.536 s (1 mark). Single PS: $2 \times 32 \times 2.6/50 = 3.33$ s, about 38× the hierarchical ring (1 mark).

</details>

<details>
<summary><strong>Q5 solution (6 marks).</strong></summary>

- (a) $4n^2 = 4 \times (4 \times 10^5)^2 = 640$ GB (1 mark). Total memory $4 \times 80 = 320$ GB: 2× too large, does not fit (1 mark).
- (b) Unique entries $n(n+1)/2 = 8 \times 10^{10}$, × 100 FLOPs = $8 \times 10^{12}$ FLOPs, at $10^{14}$ FLOP/s = 0.08 s. Memory, not compute, is the bottleneck (1 mark).
- (c) $n/P = 50\,000$: $50\,000^2 \times 4$ B = 10 GB; two per GPU = 20 GB, fits (1 mark). Work $(n/P)^2 d$ vs $n^2 d$: $P^2 = 64$× smaller (1 mark).
- (d) $nD \times 4$ B = 2.4 GB; building z costs $2nDd = 6 \times 10^{10}$ FLOPs = 2.4 ms at 25 TFLOP/s (1 mark).

</details>

<details>
<summary><strong>Q6 solution (6 marks).</strong></summary>

- (a) 8 GPUs: B = 1 024: $S/S_{min} = 1 + 2 = 3$; $E/E_{min} = 1.5$ (1 mark). 32 GPUs: B = 4 096: $S/S_{min} = 1.5$; $E/E_{min} = 3$ (1 mark). 4× GPUs give 2× fewer steps: 50% step efficiency, and twice the samples (1 mark).
- (b) $\lceil 10^6/1\,024 \rceil = 977$; $\lceil 10^6/4\,096 \rceil = 245$ (1 mark).
- (c) $\eta = 0.1 \times 4\,096/256 = 1.6$, with a gradual warm-up over the first epochs (1 mark).
- (d) Factor $1 - 2\eta$: η = 0.8 gives −0.6, $|{-0.6}| < 1$: converges with oscillation. η = 1.2 gives −1.4: diverges. Limit $\eta < 2/L = 1$ (1 mark).

</details>

## Code you can run

This script recomputes every answer in the marking scheme.

```python
import math

amd = lambda P, N: 1 / ((1 - P) + P / N)
m = 2e9 * 2
print("Q1", m / 1e9, 2 * 32 * m / 25e9, 2 * 32 * m / (8 * 25e9), round(2 * 31 / 32 * m / 25e9, 3), 1 / 2.5, round((31 + 0.4) / 32, 4))
it = [40, 43, 38, 45, 41, 44, 39, 42]
it2 = [40, 43, 41, 45, 41, 44, 40, 42]
print("Q2", max(it), min(it), max(it) - min(it), min(it) + 5, max(it2) - min(it2))
f = 2 * 2e9 * 64 * 32
print("Q3", f, f / 16e9, f / 16e9 / 250, round(amd(0.96, 250), 2), round(f / 16e9 / amd(0.96, 250), 1), round(0.04 + 0.96 * 250, 2))
g = 1.3e9 * 2
a = 2 * 7 / 8 * g / 450e9
b = 2 * 3 / 4 * g / 50e9
c = a + b
print("Q4", round(a * 1e3, 1), round(b * 1e3, 1), round((0.36 + c), 3), round(512 / (0.36 + c)), 0.12 + max(0.24, c), round(512 / 0.36))
print("Q4d", round(2 * c * 1e3, 1), round(0.36 + 2 * c, 3), 0.12 + max(0.24, 2 * c), round(2 * 32 * g / 50e9, 2), round(2 * 32 * g / 50e9 / c))
n = 4e5
print("Q5", 4 * n**2 / 1e9, n * (n + 1) / 2 * 100 / 1e14, 50000**2 * 4 / 1e9, (n**2 * 50) / (50000**2 * 50), n * 1500 * 4 / 1e9, 2 * n * 1500 * 50 / 25e12 * 1e3)
print("Q6", 1 + 2048 / 1024, 1 + 1024 / 2048, 1 + 2048 / 4096, 1 + 4096 / 2048, math.ceil(1e6 / 1024), math.ceil(1e6 / 4096), 0.1 * 4096 / 256, round(1 - 2 * 0.8, 2), round(1 - 2 * 1.2, 2))
```

**Reading the output.**

- `Q1 4.0 10.24 1.28 0.31 0.4 0.9812`: the PS and ring times and the straggler effects.
- `Q4 10.1 78.0 0.448 1143 0.36 1422`: hierarchical ring and both step times.
- `Q4d 176.2 0.536 0.36 3.33 38`: FP32 is still hidden by overlap; a single PS is 38× slower.

**Line by line.**

- `b = 2 * 3 / 4 * g / 50e9` is the 4-node inter-node ring.
- `0.12 + max(0.24, c)` overlaps the all-reduce with the backward pass.

## Common mistakes

- Q1(b): using 2 bytes per parameter but forgetting push and pull (the factor 2).
- Q2(a): computing staleness from the median instead of max minus min.
- Q4: using 50 GB/s for the whole 32-GPU ring instead of a hierarchical ring.
- Q5(a): using 8 bytes per entry when the question says FP32.

## Practice questions

:::note Added for this site
- The paper above is the practice. These two checks help you mark yourself.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What score means you are ready?</summary>

- Over 28/40 (70%): ready. Under 20: redo the topic pages for Q1 and Q4 first; they carry 18 marks.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Redo Q4(c) with InfiniBand at 25 GB/s.</summary>

- Inter-node 156 ms; total 166.1 ms. Serial step 0.526 s (973 sequences/s); overlapped $0.12 + \max(0.24, 0.166) = 0.36$ s, still hidden.

</details>

## Go deeper

- The real EC-3 paper solved in [Past-paper numericals](/docs/bits/mlso-madhusudhanan/numericals/past-papers).
- M. Li et al., "Scaling distributed machine learning with the parameter server", OSDI 2014.

## Check yourself

- I can finish a 40-mark paper in 2.5 hours.
- I can split all-reduce time by link and decide when overlap hides it.
- I can contrast Amdahl and Gustafson with numbers.

## Where to go next

- Back to [Exam pattern and likelihood](/docs/bits/mlso-madhusudhanan/numericals/exam-guide).
- Related: [Model paper 1 (mid-semester)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-1).
