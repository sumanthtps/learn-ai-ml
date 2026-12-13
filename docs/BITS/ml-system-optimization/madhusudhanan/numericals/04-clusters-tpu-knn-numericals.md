---
id: bits-mlsom-num-clusters-tpu-knn
title: "Cluster, TPU and parallel kNN numericals"
sidebar_label: "4 · Clusters, TPU, kNN (Session 4)"
sidebar_position: 4
slug: /bits/mlso-madhusudhanan/numericals/clusters-tpu-knn
description: "All numerical examples from the Session 4 deck of ML System Optimization (the alpha-beta message model, strong and weak scaling, the cluster performance model, TPU peak and ridge points, energy per task, kNN cost and distributed top-k), solved step by step with practice problems."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** At cluster scale, time is compute divided by nodes plus messages that do not divide, and kNN is the first algorithm priced that way.

:::tip Before you start

- [Clusters and scaling](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
- [TPU, MACs and systolic arrays](/docs/bits/mlso-madhusudhanan/session-5/tpu-mac-systolic) and [Parallel kNN](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn).
- Reading time: about 40 minutes. After this page you can:
  - price a message with the α–β model and find the crossover size;
  - find the best node count under strong scaling;
  - estimate kNN query cost and the traffic of a distributed top-k.

:::

:::note Source and status
- Problems are the worked examples of `MLSO_Session_4.pptx`, rewritten as full questions. On this site that deck's class is written up as session 5.
- TPU specifications are the deck's own figures; they were not re-checked against Google's pages today.
- Every number was recomputed with Python 3.9.6 on 11 December 2026.
:::

## In 30 seconds

- A message costs a fixed start-up α plus β per byte. Small messages pay α, big ones pay β.
- Like posting parcels: each trip to the post office costs the same, then weight adds more. Send fewer, heavier parcels.
- kNN does all its work at query time, so its cost is n × d per query, and only k winners per node need to travel.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| α (latency) | Fixed cost per message | 2 µs |
| β | Time per byte, 1/bandwidth | 0.02 ns/B at 50 GB/s |
| Strong scaling | Same problem, more nodes | 100 s job on 8 nodes |
| Weak scaling | Problem grows with nodes | 100 s per node always |
| MAC | Multiply then add into an accumulator | $acc \leftarrow acc + w x$ |
| Top-k merge | Combining each node's k best | 16 × 10 = 160 candidates |

## The idea in plain words

- Add communication to compute: $T = T_{comp}/N + T_{comm}(N)$.
- When $T_{comm}$ grows with N, there is a best N.

### Worked example, step by step

1. α = 2 µs, bandwidth 50 GB/s, so β = 0.02 ns per byte.
2. m = 1 KB: $2 + 1\,000 \times 0.00002 = 2.02$ µs, almost all latency.
3. m = 100 MB: $2 \times 10^{-6} + 10^8 \times 2 \times 10^{-11} = 2.0$ ms, almost all bandwidth.
4. Crossover $m^* = \alpha/\beta = 100$ KB.

$$
T_{msg}(m) = \alpha + \beta m, \qquad m^* = \frac{\alpha}{\beta}
$$

- In words: below $m^*$ the start-up dominates, above it the bytes dominate.

## Topic 9: Communication cost and scaling

**Marks if asked:** 1 to 4. **Chance:** mid-sem 55%, compre 35% (EC-2 Q5b used $t_s + m t_w$).

### Problem 9.1 (The α–β Communication Model)

> α = 2 µs, bandwidth 50 GB/s. Find the time for 1 KB and 100 MB messages and the size where both terms are equal.

**Solution.** 2.02 µs; 2.0 ms; $m^* = 100$ KB (worked above).

### Problem 9.2 (Strong Scaling; Why Efficiency Falls with Scale)

> T(1) = 100 s, $T_{comm}(N) = 2 \log_2 N$ s. Find T, S and E at N = 8, 32 and 64, and the best N.

**Solution.**

1. N = 8: $12.5 + 6 = 18.5$ s, $S = 5.41$, $E = 68\%$.
2. N = 32: $3.125 + 10 = 13.1$ s, $S = 7.62$, $E = 24\%$.
3. N = 64: $1.5625 + 12 = 13.6$ s: slower than at 32.
4. Best: $d/dN(100/N + 2\log_2 N) = 0$ gives $N = 100 \ln 2 / 2 = 34.7$, about 35 nodes.

### Problem 9.3 (Weak Scaling)

> Work per node fixed: T(1) = 100 s, $T(N) = 100 + 2 \log_2 N$. Find the weak-scaling efficiency at N = 64.

**Solution.** $T(64) = 112$ s; $E = 100/112 = 89\%$.

### Problem 9.4 (A Cluster Performance Model)

> 16 nodes, $T_{compute}$ = 100 s in total, $T_{comm}$ = 3 s, and the slowest node has 20% more work. Find the total time, S and E.

**Solution.**

1. Compute per node $100/16 = 6.25$ s; imbalance $0.2 \times 6.25 = 1.25$ s.
2. $T = 6.25 + 3 + 1.25 = 10.5$ s; $S = 100/10.5 = 9.5$; $E = 9.5/16 = 60\%$.

## Topic 10: TPUs and energy

**Marks if asked:** 2 to 3. **Chance:** mid-sem 25%, compre 15%.

### Problem 10.1 (The Systolic Array; First Generation: TPU v1)

> TPU v1 has a 256 × 256 array of 8-bit MACs at 700 MHz. Find its peak in TOPS (one MAC = 2 operations).

**Solution.** $2 \times 65\,536 \times 700 \times 10^6 = 9.18 \times 10^{13} = 92$ TOPS.

### Problem 10.2 (Why Was the TPU Developed?)

> One layer computes Y = XW with 1 000 × 1 000 matrices. MACs per product? With 50 layers and 1 000 inputs per second, what sustained rate is needed?

**Solution.** $1\,000^3 = 10^9$ MACs; $10^9 \times 50 \times 1\,000 = 5 \times 10^{13}$ MAC/s = 100 TOPS: a whole TPU v1.

### Problem 10.3 (TPU Scaling Trends)

> Ridge point = peak ops / bandwidth. Compute it for v1 (92 TOPS, 34 GB/s), v4 (275 TFLOPS, 1 200 GB/s), v7 (4 614 TFLOPS, 7.4 TB/s) and 8i (10 100 TFLOPS, 8 601 GB/s).

**Solution.** About 2 700, 230, 620 and 1 170 operations per byte. HBM brought the ridge down; FP8 and FP4 compute pushed it up again.

### Problem 10.4 (Toward Heterogeneous SoCs; Why Memory Architecture Matters)

> A model runs on a CPU core at 15 W for 40 ms, or on an NPU at 2 W for 10 ms. Energy of each? Also: a DRAM read costs 640 pJ and an FP32 multiply 3.7 pJ (45 nm). Ratio?

**Solution.** CPU $15 \times 0.04 = 600$ mJ; NPU $2 \times 0.01 = 20$ mJ; 30× less. DRAM/multiply $= 640/3.7 = 173$.

### Problem 10.5 (Bus Architecture)

> How much memory can 32, and 48, address lines reach?

**Solution.** $2^{32}$ B = 4 GiB; $2^{48}$ B = 256 TiB.

## Topic 11: Parallel kNN and distributed top-k

**Marks if asked:** 4 to 6. **Chance:** mid-sem 60%, compre 30% (EC-2 Q3).

### Problem 11.1 (Why kNN Becomes Expensive)

> n = 10⁶ training samples, d = 100 features, 2 FLOPs per distance term, 10 GFLOP/s per core. Time per query? For 10⁴ queries on one core and on 16 cores (ideal)?

**Solution.** $10^8$ terms, $2 \times 10^8$ FLOPs, 20 ms per query; 200 s on one core; 12.5 s on 16.

### Problem 11.2 (Parallelizing kNN)

> n = 10⁶, k = 10, P = 16. Distances per processor? Candidates merged? Merge rounds?

**Solution.** $10^6/16 = 62\,500$ distances each; $16 \times 10 = 160$ candidates; $\log_2 16 = 4$ rounds.

### Problem 11.3 (Sequential vs Parallel kNN)

> 20 distances on 4 cores, then 2 merge rounds, each costing about one distance step. Speedup?

**Solution.** Parallel $5 + 2 = 7$ steps against 20: $S = 2.86$, not 4.

### Problem 11.4 (Choosing Hardware for kNN)

> Q = 1 000 queries against n = 10⁶ samples, d = 100, as one GEMM ($2Qnd$ FLOPs). Time on an H100 at 67 TFLOPS and on one CPU core at 10 GFLOP/s?

**Solution.** $2 \times 10^{11}$ FLOPs; 3 ms on the GPU (ideal); 20 s on the core.

$$
T_{kNN} \approx \frac{n d}{P}\,t + T_{merge}(P k)
$$

- In words: distance work divides by P; only $P \cdot k$ candidates are merged.

## Code you can run

This script recomputes every number on this page.

```python
import math
import numpy as np

a, b = 2e-6, 1 / 50e9
print("9.1", a + b * 1e3, a + b * 1e8, a / b)
T = lambda N: 100 / N + 2 * math.log2(N)
for N in (8, 32, 64):
    print("9.2", N, round(T(N), 2), round(100 / T(N), 2), round(100 / T(N) / N, 2))
print("9.2 best", round(100 * math.log(2) / 2, 1), min(range(1, 200), key=T))
print("9.3", 100 + 2 * 6, round(100 / 112, 3))
t = 100 / 16 + 3 + 0.2 * 100 / 16
print("9.4", t, round(100 / t, 2), round(100 / t / 16, 2))
print("10.1", 2 * 256 * 256 * 700e6 / 1e12)
print("10.2", 1000**3, 1e9 * 50 * 1000, 2 * 5e13 / 1e12)
peaks = np.array([92e12, 275e12, 4614e12, 10100e12])
bws = np.array([34e9, 1200e9, 7.4e12, 8601e9])
print("10.3", np.round(peaks / bws).tolist())
print("10.4", 15 * 40, 2 * 10, round(640 / 3.7))
print("10.5", 2**32 / 2**30, 2**48 / 2**40)
print("11.1", 1e6 * 100, 2e8 / 1e10 * 1e3, 1e4 * 0.02, 1e4 * 0.02 / 16)
print("11.2", 1e6 / 16, 16 * 10, math.log2(16))
print("11.3", round(20 / 7, 2))
print("11.4", 2 * 1000 * 1e6 * 100, round(2e11 / 67e12 * 1e3, 2), 2e11 / 1e10)
```

**Reading the output.**

- `9.2 best 34.7 35`: calculus and the integer search agree.
- `9.4 10.5 9.52 0.6`: 60% efficiency, the rest is talking and waiting.
- `10.3 [2706.0, 229.0, 624.0, 1174.0]`: the deck rounds these to 2 700, 230, 630 and 1 170.

**Line by line.**

- `min(range(1, 200), key=T)` checks the best node count by brute force.
- `np.round(peaks / bws)` computes all four ridge points in one line.

## Common mistakes

- Treating α as negligible for small messages. At 1 KB it is 99% of the cost.
- Mixing gigabits and gigabytes. Network links are often quoted in bits: 400 Gb/s is 50 GB/s.
- Sending all n distances to the coordinator. Only the local top-k moves.
- Comparing TPU TOPS across precisions. INT8, BF16, FP8 and FP4 figures are not comparable.

## Practice questions

:::note Added for this site
- These problems are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> α = 10 µs, bandwidth 10 GB/s. Cost of a 1 MB message and the crossover size?</summary>

- $\beta = 10^{-10}$ s/B: $10^{-5} + 10^{6} \times 10^{-10} = 110$ µs.
- $m^* = 10^{-5}/10^{-10} = 10^5$ B = 100 KB.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> T(1) = 200 s, Tcomm = 4 log₂ N s. Best N, its time and efficiency.</summary>

- $N^* = 200 \ln 2/4 = 34.7$; $T(32) = 6.25 + 20 = 26.25$ s, $T(35) = 5.71 + 20.52 = 26.23$ s.
- Best about 35: $S = 7.62$, $E = 22\%$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A systolic array of 128 × 128 MACs at 1 GHz. Peak TOPS? With 600 GB/s memory, the ridge point?</summary>

- $2 \times 16\,384 \times 10^9 = 32.8$ TOPS.
- Ridge $32.8 \times 10^{12}/(600 \times 10^9) = 54.6$ ops per byte.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> kNN with n = 5 × 10⁶, d = 64, P = 32, k = 5, 12-byte candidates. Distances per worker, candidates and bytes to the coordinator, merge rounds.</summary>

- $5 \times 10^6/32 = 156\,250$ distances, each 64-dimensional.
- $32 \times 5 = 160$ candidates, $160 \times 12 = 1\,920$ bytes; $\log_2 32 = 5$ tree rounds.

</details>

## Go deeper

- R. W. Hockney, "The communication challenge for MPP", Parallel Computing, 1994 (α–β model).
- N. P. Jouppi et al., "In-datacenter performance analysis of a tensor processing unit", ISCA 2017.

## Check yourself

- I can price a message and say whether it is latency- or bandwidth-bound.
- I can find the best node count under a log-growing communication term.
- I can compute TPU peak from array size and clock.
- I can compute kNN work and top-k traffic.

## Where to go next

- Next: [Trees and forests numericals](/docs/bits/mlso-madhusudhanan/numericals/trees-forests).
- Related: [Hardware numericals](/docs/bits/mlso-madhusudhanan/numericals/hardware).
