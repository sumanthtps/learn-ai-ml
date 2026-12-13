---
id: bits-mlsom-num-past-papers
title: "Past-paper numericals, solved step by step"
sidebar_label: "1 · Past-paper numericals"
sidebar_position: 1
slug: /bits/mlso-madhusudhanan/numericals/past-papers
description: "Every numerical question from the ML System Optimization mid-semester (15 March 2026) and comprehensive (24 May 2026) papers, with the full question text and a checked step-by-step solution."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** Each question is printed in full as it appeared, then solved line by line, with every number recomputed in code.

:::tip Before you start

- Read [Exam pattern and likelihood](/docs/bits/mlso-madhusudhanan/numericals/exam-guide) for marks and topic weights.
- Know Amdahl's law ([Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency)) and the α–β message model ([Clusters and scaling](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling)).
- Reading time: about 50 minutes. After this page you can:
  - solve every numerical from the 2025-26 papers without notes;
  - spot the unit traps the setters used;
  - explain each answer in one sentence.

:::

:::note Source and status
- Question text is copied from the two papers. Equations in EC-2 Q5 were stored as Word equation fields; they were read from the file and typed back in.
- Solutions are written for this site. Every number was recomputed with Python 3.9.6 and numpy 1.26.4 on 11 December 2026.
- Non-numerical parts of a numerical question get a short model answer so that the question is complete.
:::

## In 30 seconds

- EC-2 had three numerical questions: a fraud-detection capacity plan, a distributed top-k and a short mixed question.
- EC-3 had four: stale synchronous parallel, K-Means with Amdahl, ring all-reduce on 16 GPUs, and the straggler part of a parameter-server question.
- Like a driving test with a fixed route, the questions change the numbers, not the formulas.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Little's law | Items in a system = arrival rate × time each spends | $120\,000 \times 0.15 = 18\,000$ |
| Utilisation | Busy fraction of the servers | 480 busy of 686 cores = 70% |
| Top-k | The k largest (or best) items | 20 best scores |
| Message cost $t_s + m t_w$ | Start-up time plus per-byte time | $50 + 8192 \times 0.002$ µs |
| Staleness | Iteration gap between fastest and slowest worker | $24 - 16 = 8$ |
| Ring all-reduce | Workers in a circle sum a vector, $2(p-1)$ steps | 8 GPUs: 14 steps |

## The idea in plain words

- Every question below is a known formula with new numbers.
- Read the given block carefully. Two questions here hide a unit trap (KB as 1 000 or 1 024; MB and GB/s).

### Worked example, step by step

The smallest one first, EC-2 Q5(b) part 1:

1. $n = 2^{20}$ elements.
2. A pairwise tree halves the count each step: $\log_2 2^{20} = 20$ steps.
3. Each step takes 2.5 µs: $20 \times 2.5 = 50$ µs.

$$
T_{reduce} = \log_2 n \cdot t_{step}
$$

- In words: the number of halvings times the time per halving.

## EC-2 (mid-semester, 15 March 2026)

### EC-2 Q2: Fraud detection capacity plan (6 marks)

> A digital payments platform must run a fraud-detection model for every transaction. During peak hours, the system receives 120,000 transactions/sec. Each inference takes 4 ms CPU time on a single core. The business requires p95 latency < 200 ms, and the platform must not exceed 70% utilization to avoid queue blow-ups during spikes. Design a performance plan for meeting the SLA:
> 1. Estimate the minimum throughput capacity required.
> 2. Using Little's Law, reason about expected queue length if average latency is 150 ms.
> 3. Recommend a scaling strategy (cores/instances) and justify using throughput vs latency reasoning. [6 Marks]

**Solution.**

Assumptions: one inference occupies one core for 4 ms; requests are independent; no batching unless stated.

(1) Minimum capacity (2 marks)

1. One core serves $\mu = 1 / 0.004 = 250$ transactions per second.
2. Cores fully busy at peak: $\lambda / \mu = 120\,000 / 250 = 480$ cores.
3. Utilisation must stay at or below 70%, so capacity must be $\lambda / 0.7 = 171\,429$ transactions per second.
4. Cores needed: $480 / 0.7 = 685.7$, so **686 cores**.

$$
N_{cores} = \frac{\lambda \cdot t_{svc}}{\rho_{max}}
$$

- In words: busy cores at peak divided by the highest allowed busy fraction.

(2) Little's law (2 marks)

1. $L = \lambda W = 120\,000 \times 0.150 = 18\,000$ transactions in the system on average.
2. Of these, $\lambda \times 0.004 = 480$ are being served (one per busy core).
3. The rest wait: $120\,000 \times (0.150 - 0.004) = 17\,520$ in the queue.
4. Meaning: an average latency of 150 ms means 146 ms of it is waiting. The SLA still holds on average, but p95 sits close to 200 ms, so spikes would break it.

(3) Scaling strategy (2 marks)

1. Scale out horizontally. With 32-core instances: $\lceil 686/32 \rceil = 22$ instances = 704 cores, utilisation $480/704 = 68.2\%$.
2. Add one or two spare instances for failures and spikes.
3. Throughput vs latency: adding cores raises throughput and keeps utilisation low; low utilisation keeps queues short, which is what keeps latency low. In an M/M/1 view with 4 ms service, waiting time $W = t_{svc}/(1-\rho)$ is 13.3 ms at $\rho = 0.7$ but 40 ms at 0.9 and 400 ms at 0.99.
4. Micro-batching raises throughput per core but adds the batching window to latency. Keep any window small (a few ms) so p95 stays under 200 ms.

### EC-2 Q3: Distributed top-k (6 marks)

> Given pseudocode
> ```text
> Algorithm DistributedTopK(D, k)
> 1. Partition D across p nodes
> 2. Each node computes local top-k
> 3. Send local top-k to coordinator
> 4. Coordinator merges and selects global top-k
> 5. Return result
> ```
> a) Computation cost per node (big-O)?
> b) Communication cost in number of items sent?
> c) If p=12 and k=20, how many total items are sent to coordinator?
> d) If each item is 32 bytes, compute total bytes sent.
> e) If merge is done by sorting all received candidates, what is merge complexity? [6 Marks]

**Solution.** Let $n = |D|$, so each node holds $n/p$ items.

1. (a) With a size-k min-heap: $O\!\left(\frac{n}{p} \log k\right)$ per node. With a full sort it is $O\!\left(\frac{n}{p}\log\frac{n}{p}\right)$; with quickselect, expected $O(n/p)$.
2. (b) Each node sends k items: $p \cdot k$ items in total, $O(pk)$. It does not depend on n.
3. (c) $12 \times 20 = 240$ items.
4. (d) $240 \times 32 = 7\,680$ bytes (7.5 KiB).
5. (e) Sorting $pk$ candidates: $O(pk \log pk)$. Here $240 \log_2 240 \approx 1\,898$ comparisons. A k-way heap merge would cost $O(k \log p)$ instead.

- Meaning: the coordinator receives 240 items, not n, which is why the pattern scales.

### EC-2 Q5: Operation counts, reduction and message cost (5 marks)

> a. Given: Algorithm A: $O(n \log n)$, Algorithm B: $O(n^2)$. For $n = 10{,}000$: Estimate approximate operation counts. Which algorithm is better? (2 marks)
>
> b. You have $n = 2^{20}$ elements. How many parallel reduction steps are required? If each reduction step takes 2.5 μs, compute total reduction time. Compute cost of sending 8 KB. Message cost model: $\text{Cost} = t_s + m \cdot t_w$, where $t_s = 50\ \mu s$, $t_w = 2\ \text{ns/byte}$. (3 marks) [5 Marks]

**Solution.**

(a)

1. A: $n \log_2 n = 10\,000 \times 13.29 = 132\,877$ operations (about $1.3 \times 10^5$).
2. B: $n^2 = 10^8$ operations.
3. B does about 753 times more work. **A is better** for $n = 10\,000$ and for all larger n.

(b)

1. Reduction steps: $\log_2 2^{20} = 20$.
2. Time: $20 \times 2.5 = 50$ µs.
3. Message of 8 KB, taken as $8 \times 1024 = 8\,192$ bytes: $50 + 8\,192 \times 0.002 = 50 + 16.384 = 66.384$ µs.
4. If 8 KB is read as 8 000 bytes: $50 + 16 = 66$ µs. State which you used.

$$
T_{msg} = t_s + m\,t_w
$$

- In words: a fixed start-up cost, then a cost per byte.
- Meaning: start-up is 75% of this message's cost, so fewer, larger messages are cheaper.

## EC-3 (comprehensive, 24 May 2026)

### EC-3 Q1: Parameter server at scale (10 marks, numerical part c)

> You are deploying a large-scale distributed training pipeline for a 1-billion parameter language model across 64 workers using Parameter Server (PS) architecture.
> a) Differentiate between synchronous SGD and asynchronous SGD in terms of gradient staleness, convergence guarantees, and throughput. Illustrate with a timeline diagram (ASCII/text). [3M]
> b) The PS becomes a bottleneck when all 64 workers push gradients simultaneously. Propose and justify TWO architectural modifications to mitigate this bottleneck. [3M]
> c) A straggler-worker consistently takes 3× longer than others. Analyse the impact on synchronous vs. asynchronous training and recommend a mitigation strategy for each mode. [2M]
> d) Argue whether ring-AllReduce is preferable over a PS architecture for this scale. State the trade-offs clearly. [2M] [10 Marks]

**Solution.**

Assumptions: FP32 gradients, so $m = 10^9 \times 4 = 4$ GB per worker per step.

(a) Model answer

- Sync: all workers wait at a barrier; gradients are fresh (staleness 0); convergence matches mini-batch SGD with batch $G \cdot b$; throughput is set by the slowest worker.
- Async: each worker pushes when ready; gradients are up to $\tau \approx G - 1 = 63$ updates stale; convergence needs a smaller learning rate as staleness grows; throughput is higher because nobody waits.

```text
sync   W1 |==compute==|wait|push|   W2 |==compute====|push|   barrier then update
async  W1 |==compute==|push|==compute==|push|    W2 |==compute====|push|   no barrier
```

(b) Model answer

- Shard the parameters over S server nodes. Server-link traffic falls from $2Gm$ to $2Gm/S$: with one server it is $2 \times 64 \times 4 = 512$ GB per step; with 8 shards, 64 GB per shard.
- Push less: compress gradients (FP16 halves bytes, 1-bit with error feedback cuts them 32×), or aggregate hierarchically inside each node first so each node sends one gradient.

(c) Straggler at 3× (numerical)

1. Sync: each step waits for the slowest worker, so the step takes 3× the normal compute time. Throughput falls to about $1/3$ of normal (if compute dominates).
2. Async: the other 63 workers continue. Update rate is $(63 + 1/3)/64 = 99.0\%$ of normal. The straggler's gradients are about 3× staler than the others'.
3. Mitigation, sync: backup workers (drop the slowest k gradients per step), or rebalance smaller shards to the slow worker.
4. Mitigation, async: staleness-aware learning rate (scale η down by staleness), or a bounded-staleness (SSP) limit so it cannot fall too far behind.

(d) Model answer

- Ring per-link traffic: $2 \cdot \frac{63}{64} \cdot 4 = 7.875$ GB per step, almost independent of the worker count.
- Single-server PS link: 512 GB per step. Ring is better for a dense 1B model at 64 workers.
- Trade-offs: ring needs every worker in sync (a straggler stalls the ring) and has $2(G-1)$ latency steps; PS supports async updates, sparse updates and elastic workers.

### EC-3 Q2: Stale synchronous parallel (4 marks)

> A distributed training job uses Stale Synchronous Parallel (SSP) with K = 6 workers. At a certain point in training the iteration counts of the workers are:
>
> Worker 1: iteration 18, Worker 2: iteration 22, Worker 3: iteration 19, Worker 4: iteration 24, Worker 5: iteration 21, Worker 6: iteration 16
>
> (a) Using the SSP staleness condition $t_{fast} - t_{slow} \le s$, identify $t_{fast}$, $t_{slow}$, and the current staleness. State whether the system is within bounds if s = 6. [2M]
> (b) Worker 4 moves to iteration 28 while Worker 6 stays at 16. Determine the new staleness and state what action the SSP protocol must take. Justify your answer. [1M]
> (c) Explain the convergence trade-off when s is set very large (e.g., s = 50) versus very small (e.g., s = 1) in an SSP system. Which setting behaves closest to pure BSP and which to pure ASP? [1M] [4 Marks]

**Solution.**

1. (a) $t_{fast} = 24$ (Worker 4), $t_{slow} = 16$ (Worker 6), staleness $= 24 - 16 = 8$.
2. $8 > 6$, so the system is **out of bounds**. Worker 4 should already be blocked; the largest iteration any worker may run is $16 + 6 = 22$.
3. (b) New staleness $= 28 - 16 = 12 > 6$. SSP must block Worker 4 (and any worker past iteration 22) until Worker 6 advances to at least $28 - 6 = 22$. Justification: SSP guarantees every worker reads parameters no more than s iterations old; letting Worker 4 run breaks that guarantee and the convergence bound that depends on it.
4. (c) $s = 50$: almost no waiting, high throughput, but gradients can be 50 iterations stale, which slows or destabilises convergence. Closest to ASP. $s = 1$: workers almost never drift, convergence close to BSP, but stragglers stall everyone. $s = 0$ is exactly BSP.

### EC-3 Q3: K-Means on MapReduce (6 marks)

> A K-Means clustering job is run using MapReduce over a large dataset:
>
> | Given | Value |
> | --- | --- |
> | Data points (N) | 4 × 10⁸ |
> | Dimensions (d) | 128 |
> | Clusters (k) | 100 |
> | Processors (p) | 400 |
> | Sequential time per iteration | T_seq = 2 × N × k × d FLOPs |
> | FLOP rate per processor | 20 GFLOPS |
>
> a) Compute T_seq (the sequential time for one iteration) in seconds. [2M]
> b) Assuming perfect data parallelism with no overhead, compute T_parallel and the resulting speedup S. [2M]
> c) Using Amdahl's Law with 5% non-parallelizable overhead, compute the revised maximum speedup at p = 400 and at p → ∞. [2M] [6 Marks]

**Solution.**

1. (a) Work: $2 \times 4\times10^8 \times 100 \times 128 = 1.024 \times 10^{13}$ FLOPs.
2. $T_{seq} = 1.024 \times 10^{13} / (2 \times 10^{10}) = 512$ s.
3. (b) $T_{parallel} = 512 / 400 = 1.28$ s; $S = 512 / 1.28 = 400$ (ideal, efficiency 100%).
4. (c) $S(400) = \dfrac{1}{0.05 + 0.95/400} = \dfrac{1}{0.052375} = 19.09$.
5. $S(\infty) = 1/0.05 = 20$.
6. Meaning: 5% serial work (the centroid reduce and driver work) throws away 95% of the 400 processors.

### EC-3 Q4: Ring all-reduce for ResNet-50 (8 marks)

> A ResNet-50 model is trained on a 16-GPU cluster using ring-AllReduce:
>
> | Given | Value |
> | --- | --- |
> | Total gradient size (G) | 100 MB per iteration |
> | Number of GPUs (p) | 16 |
> | Intra-node bandwidth (NVLink) | 600 GB/s (8 GPUs/node, 2 nodes) |
> | Inter-node bandwidth (InfiniBand) | 25 GB/s |
> | Compute time per iteration | 150 ms |
> | Batch size per GPU | 64 |
>
> a) For intra-node ring-AllReduce (8 GPUs), compute the AllReduce time using T = 2×(p−1)/p × G/B. [2M]
> b) For inter-node ring-AllReduce (2 nodes), compute the communication time using the inter-node bandwidth. [2M]
> c) Compute the total effective throughput (images/second) across all 16 GPUs. Comment on the scaling efficiency compared to a single GPU baseline of 350 images/sec. [2M]
> d) If you switched from ring-AllReduce to a parameter server with 2 PS nodes, estimate the new communication time. Is PS better or worse here? Show working. [2M] [8 Marks]

**Solution.** Units: 1 MB = $10^6$ B and 1 GB/s = $10^9$ B/s.

1. (a) $T = 2 \cdot \frac{7}{8} \cdot \frac{100\times10^6}{600\times10^9} = 1.75 \times 1.667\times10^{-4} = 0.29$ ms.
2. (b) $p = 2$: $T = 2 \cdot \frac{1}{2} \cdot \frac{100\times10^6}{25\times10^9} = 4.0$ ms.
3. (c) Hierarchical all-reduce, no overlap: communication $0.29 + 4.0 = 4.29$ ms; step $150 + 4.29 = 154.29$ ms.
4. Images per step: $16 \times 64 = 1\,024$. Throughput: $1\,024 / 0.15429 = 6\,637$ images/s.
5. Against $16 \times 350 = 5\,600$ images/s ideal, this is 118.5%, above 100%.
6. Comment: the given numbers disagree. 64 images in 150 ms is 426.7 images/s per GPU, faster than the stated 350 baseline. Using the paper's compute time, the efficiency lost to communication is $150 / 154.29 = 97.2\%$. If instead one GPU really does 350 images/s (182.9 ms per step), the step is 187.1 ms, throughput 5 472 images/s and efficiency 97.7%. Either way, scaling is close to linear because the slow inter-node part is only 4 ms.
7. (d) Assume both PS nodes have 25 GB/s links and every worker pushes 100 MB and pulls 100 MB. Bytes through the servers: $2 \times 16 \times 100$ MB = 3.2 GB, shared by 2 servers: $T = 3.2\times10^9 / (2 \times 25\times10^9) = 64$ ms.
8. 64 ms against 4.29 ms: **PS is about 15× worse**, because all traffic funnels into 2 links while the ring spreads it over every link.

:::note Correction
- Part (c) of EC-3 Q4 gives a compute time (150 ms for 64 images) that is faster than its own single-GPU baseline (350 images/s). Write the assumption you use. Both readings are solved above.
:::

## Code you can run

This script recomputes every number on this page.

```python
import math
import numpy as np

lam, svc = 120_000, 0.004
cores = lam * svc / 0.7
print("EC2 Q2 cores", round(cores, 1), "ceil", math.ceil(cores), "capacity", round(lam / 0.7))
print("EC2 Q2 L", lam * 0.150, "queue", round(lam * (0.150 - svc)))
print("EC2 Q2 instances", math.ceil(math.ceil(cores) / 32), "util", round(480 / 704 * 100, 1))
print("EC2 Q2 M/M/1 W ms", [round(svc / (1 - r) * 1e3, 1) for r in (0.7, 0.9, 0.99)])

p, k = 12, 20
print("EC2 Q3 items", p * k, "bytes", p * k * 32, "sort comps", round(p * k * math.log2(p * k)))

n = 10_000
print("EC2 Q5a", round(n * math.log2(n)), n**2, round(n**2 / (n * math.log2(n)), 1))
print("EC2 Q5b steps", int(math.log2(2**20)), "time us", math.log2(2**20) * 2.5)
print("EC2 Q5b msg us", 50 + 8192 * 0.002, 50 + 8000 * 0.002)

print("EC3 Q1 PS GB", 2 * 64 * 4, "ring GB", 2 * 63 / 64 * 4, "async frac", round((63 + 1 / 3) / 64, 4))

it = np.array([18, 22, 19, 24, 21, 16])
print("EC3 Q2", it.max(), it.min(), it.max() - it.min(), "limit", it.min() + 6, "new", 28 - 16)

f = 2 * 4e8 * 100 * 128
amd = lambda P, N: 1 / ((1 - P) + P / N)
print("EC3 Q3 flops", f, "Tseq", f / 20e9, "Tpar", f / 20e9 / 400, "S", round(amd(0.95, 400), 2), 1 / 0.05)

G = 100e6
intra = 2 * 7 / 8 * G / 600e9
inter = 2 * 1 / 2 * G / 25e9
step = 0.150 + intra + inter
print("EC3 Q4 intra ms", round(intra * 1e3, 3), "inter ms", inter * 1e3, "step ms", round(step * 1e3, 2))
print("EC3 Q4 img/s", round(1024 / step), "eff vs 5600", round(1024 / step / 5600, 3), "comm eff", round(0.15 / step, 3))
t1 = 64 / 350
print("EC3 Q4 alt step ms", round((t1 + intra + inter) * 1e3, 1), "img/s", round(1024 / (t1 + intra + inter)), "eff", round(1024 / (t1 + intra + inter) / 5600, 3))
print("EC3 Q4 PS ms", 2 * 16 * G / (2 * 25e9) * 1e3)
```

**Reading the output.**

- `EC2 Q2 cores 685.7 ceil 686 capacity 171429` and `L 18000.0 queue 17520`: the capacity plan.
- `EC2 Q5b msg us 66.384 66.0`: the two readings of 8 KB.
- `EC3 Q3 ... Tseq 512.0 Tpar 1.28 S 19.09 20.0`: matches the hand solution.
- `EC3 Q4 img/s 6637 eff vs 5600 1.185`: the above-100% figure that shows the given numbers clash.
- `EC3 Q4 PS ms 64.0`: the parameter-server estimate.

**Line by line.**

- `lam * svc / 0.7` is busy cores divided by the utilisation cap.
- `it.max() - it.min()` is the SSP staleness.
- `t1 = 64 / 350` is the per-step compute time implied by the 350 images/s baseline.

## Common mistakes

- Answering EC-2 Q2(1) with 480 cores. It feels right because 480 cores carry the load, but the 70% cap is part of the question. Divide by 0.7.
- Counting $n$ items sent in top-k. Only the local winners move: $p \cdot k$.
- Using 25 GB/s for the whole 16-GPU ring. A hierarchical ring uses NVLink inside the node and InfiniBand only for the 2-node step.
- Reporting 118% efficiency without comment. Superlinear here comes from clashing data, not from caching.

## Practice questions

:::note Added for this site
- These questions are variations of the past-paper questions, written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Redo EC-2 Q2(1) for 90 000 transactions/s, 5 ms per inference and a 60% cap.</summary>

- $\mu = 200$ per core; busy cores $= 90\,000/200 = 450$.
- $450 / 0.6 = 750$ cores; capacity $90\,000/0.6 = 150\,000$ transactions/s.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> In EC-2 Q3, p = 16, k = 50 and each item is 48 bytes. Items, bytes and merge comparisons by sorting?</summary>

- Items $16 \times 50 = 800$; bytes $800 \times 48 = 38\,400$.
- Sort: $800 \log_2 800 \approx 800 \times 9.64 = 7\,715$ comparisons.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> SSP with s = 3 and iterations 10, 12, 13, 11. Is it in bounds? What is the largest iteration any worker may start?</summary>

- Staleness $13 - 10 = 3 \le 3$: in bounds.
- Largest allowed: $10 + 3 = 13$, so the worker at 13 must wait before starting 14.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> In EC-3 Q4, the inter-node link is upgraded to 100 GB/s and compute stays 150 ms. New step time and efficiency against compute-only?</summary>

- Inter-node: $100 \times 10^6 / 10^{11} = 1$ ms; intra stays 0.29 ms.
- Step $151.29$ ms; efficiency $150/151.29 = 99.1\%$.

</details>

## Go deeper

- The two papers named in the source note.
- M. Li et al., "Scaling distributed machine learning with the parameter server", OSDI 2014 (cited in the Session 6 deck).

## Check yourself

- I can size a server pool from arrival rate, service time and a utilisation cap.
- I can compute top-k communication in items and bytes.
- I can compute ring all-reduce time and compare it with a parameter server.
- I can apply the SSP condition and say what the protocol does.

## Where to go next

- Next: [Foundations numericals](/docs/bits/mlso-madhusudhanan/numericals/foundations).
- Related: [Model paper 2 (comprehensive)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-2).
