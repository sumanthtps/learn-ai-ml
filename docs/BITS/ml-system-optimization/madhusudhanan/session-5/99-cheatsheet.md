---
id: bits-mlsom-s5-cheatsheet
title: "Cheat Sheet: Clusters, TPUs, Heterogeneous Chips and Parallel kNN"
sidebar_label: "99 · Cheat sheet"
sidebar_position: 99
slug: /bits/mlso-madhusudhanan/session-5/cheatsheet
description: "One-page revision for session 5: the alpha-beta model, strong and weak scaling, efficiency and the cluster time model, TPUs and systolic arrays, TPU generations and ridge points, heterogeneous chips and memory, and parallel kNN, with quick questions."
tags: [bits, ml-system-optimization]
---

**In one line.** At every scale, from a cluster to a TPU to a phone chip, performance is decided by data movement, not arithmetic: keep data close to compute, move it in large batches and divide work evenly.

:::note Source and status
- Class of Prof. Madhusudhanan B, 6 December 2026, with the deck `MLSO_Session_4.pptx`.
- Every number comes from the code in the chapters, run with Python 3.9.6, numpy 2.0.2 and scikit-learn 1.6.1, or from the slides.
- There was no quiz. The questions below are written for this site.
:::

## The session on one page

```mermaid
flowchart LR
  A["Clusters<br/>alpha + beta m<br/>strong vs weak scaling"] --> B["TPUs<br/>MAC, systolic array"]
  B --> C["TPU generations<br/>bandwidth vs compute"]
  C --> D["Heterogeneous chips<br/>E = P x t, memory, buses"]
  D --> E["Parallel kNN<br/>shard, local top-k, merge"]
  A -.->|"communication"| E
```

## Each chapter in brief

- [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
  - Point: memory is private per node, so every share is a message costing $\alpha + \beta m$.
  - Analogy: a lorry trip, fixed start-up plus time per load.
  - Numbers: $m^*$ = 100 KB; strong scaling 18.5 s at 8 nodes, 13.12 s at 32, best about 35; efficiency 68% then 24%.
  - Limit: past the best node count, more nodes are slower.
- [Tensor Processing Units (TPU)](/docs/bits/mlso-madhusudhanan/session-5/tpu-mac-systolic).
  - Point: networks are mostly MACs, so a TPU is a grid of MACs with little control logic.
  - Analogy: a heart pumping data through the grid each beat.
  - Numbers: 65,536 MACs at 700 MHz give 91.75 T ops/s; a 3 by 3 array outputs (30, 36, 42) in 5 cycles.
  - Limit: needs a host CPU; poor at control flow.
- [TPU Generations, Terms and Edge TPUs](/docs/bits/mlso-madhusudhanan/session-5/tpu-generations).
  - Point: compute grew faster than bandwidth, and precision fell from INT8 to FP4.
  - Numbers: bandwidth 34 to 8,601 GB/s (253 times); ridge 2,706 (v1), 229 (v4), 624 (v7), 1,174 (8i).
  - Limit: never compare peaks at different precisions.
- [Emerging CPU Cores, Energy and AI Cores](/docs/bits/mlso-madhusudhanan/session-5/emerging-cores-memory).
  - Point: run each task on the engine with the lowest $P \times t$; data movement dominates energy.
  - Numbers: CPU 600 mJ against NPU 20 mJ; DRAM read about 173 multiplies; LPT makespan 6 h against 7 h.
- [Parallel ML Algorithms: k-Nearest Neighbours (kNN)](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn).
  - Point: distances are independent; merge only local top-k lists.
  - Numbers: $10^8$ terms per query, 20 ms per query on one core; 62,500 per worker, 160 candidates, 4 rounds; 1000 queries as GEMM in 3 ms at 67 TFLOPS.

## Formulas and numbers to remember

| Topic | Formula | Example |
| --- | --- | --- |
| Message time | $T = \alpha + \beta m$ | 2.02 µs for 1 KB, 2002 µs for 100 MB |
| Crossover | $m^* = \alpha/\beta$ | 100 KB at 2 µs and 50 GB/s |
| Strong scaling | $T(N) = T(1)/N + T_{\text{comm}}(N)$ | 18.5 s at $N = 8$ |
| Best $N$ (this model) | $N^* = T(1)\ln 2 / c$ | 34.7 |
| Efficiency | $E = S/N = 1/(1 + N T_{\text{comm}}/T(1))$ | 67.6% at 8, 23.8% at 32 |
| Gustafson | $S = (1 - P) + PN$ | 60.85 at $P = 0.95$, $N = 64$ |
| Amdahl | $S = 1/((1 - P) + P/N)$ | 15.42 at the same point; limit 20 |
| Cluster time | $T_{\text{compute}}/N + T_{\text{comm}} + T_{\text{imbalance}}$ | 6.25 + 3 + 1.25 = 10.5 s |
| TPU peak | $2\, n_{\text{MAC}} f$ | 91.75 T ops/s for v1 |
| Ridge point | $I^* = F_{\text{peak}}/B$ | 2,706 ops per byte for v1 |
| Model memory | parameters × bits / 8 | 600B at FP4 = 300 GB |
| Energy | $E = P \times t$ | 15 W × 40 ms = 600 mJ |
| Address space | $2^n$ bytes | 32 lines = 4 GiB |
| kNN query | $O(n d)$, select $O(n \log k)$ | $10^8$ terms |
| Parallel kNN | $n d / P + k \log_2 P$ | speedup 2.86 for 20 points on 4 cores |
| Distance as GEMM | $\lVert x\rVert^2 + \lVert y\rVert^2 - 2x^\top y$ | 20 to 32 times faster on a CPU |

## Compare

| | Multi-core CPU | GPU | Cluster | TPU |
| --- | --- | --- | --- | --- |
| Memory | Shared | Device memory | Distributed | HBM + on-chip |
| Best for | Task parallelism | Data parallelism | Massive distributed work | Dense tensors |
| Bottleneck | Cache, synchronisation | Memory bandwidth | Network | Bandwidth, supported ops |

## Traps

- Quoting speedup without efficiency (7.6 times on 32 nodes is 24%).
- Sending many tiny messages, each paying $\alpha$.
- Using Amdahl for weak scaling, where Gustafson applies.
- Comparing an FP4 peak with an INT8 peak.
- Counting only weights when sizing a model.
- Mixing MiB ($2^{20}$) and MB ($10^6$).
- Picking the fastest engine instead of the one with the lowest $P \times t$.
- Gathering all kNN distances in one place instead of local top-k lists.

## Quick questions and answers

<details>
<summary><strong>Q1.</strong> What are alpha and beta?</summary>

- $\alpha$ is the latency paid per message.
- $\beta$ is the time per byte, one over the bandwidth.

</details>

<details>
<summary><strong>Q2.</strong> When is a message latency-bound?</summary>

- When it is smaller than $m^* = \alpha/\beta$. Pack small pieces together.

</details>

<details>
<summary><strong>Q3.</strong> Strong scaling or weak scaling: which keeps the problem fixed?</summary>

- Strong scaling. Weak scaling grows the problem with the processors.

</details>

<details>
<summary><strong>Q4.</strong> Why does efficiency fall as nodes are added?</summary>

- Communication, synchronisation, slow workers and network contention grow, while each node's share of work shrinks.

</details>

<details>
<summary><strong>Q5.</strong> Where is the best node count for $T(1)$ = 100 s and $2\log_2 N$ communication?</summary>

- About 35 nodes (34.7 by calculus), at 13.12 s.

</details>

<details>
<summary><strong>Q6.</strong> Give Gustafson's and Amdahl's speedups at P = 0.95 and N = 64.</summary>

- Gustafson 60.85; Amdahl 15.42, with a limit of 20.

</details>

<details>
<summary><strong>Q7.</strong> Split 10.5 s on 16 nodes into its parts.</summary>

- Compute 6.25 s, communication 3 s, imbalance 1.25 s. Efficiency 60%.

</details>

<details>
<summary><strong>Q8.</strong> What does a MAC unit do?</summary>

- `acc = acc + w * x`: one multiply and one add into a running total.

</details>

<details>
<summary><strong>Q9.</strong> In a weight-stationary systolic array, what moves and what stays?</summary>

- Weights stay in the cells. Inputs move right and partial sums move down.

</details>

<details>
<summary><strong>Q10.</strong> How many cycles does an n by n systolic array need for one input vector?</summary>

- $2n - 1$; 5 for $n = 3$.

</details>

<details>
<summary><strong>Q11.</strong> What did TPU v2 add over v1?</summary>

- HBM (16 GB), floating point with bfloat16, and training support; chips could join into pods.

</details>

<details>
<summary><strong>Q12.</strong> Why is TPU v1's ridge point a problem?</summary>

- At 2,706 operations per byte, almost every workload is below it, so the chip waits for its 34 GB/s DDR3.

</details>

<details>
<summary><strong>Q13.</strong> How much memory do 200 billion FP4 parameters need?</summary>

- $200 \times 4 / 8 = 100$ GB.

</details>

<details>
<summary><strong>Q14.</strong> What are P-cores, E-cores and NPUs for?</summary>

- P-cores for fast, latency-sensitive work; E-cores for efficient background work; NPUs for neural-network inference at low power.

</details>

<details>
<summary><strong>Q15.</strong> Why is moving data costly?</summary>

- A DRAM read used about 173 times the energy of a float multiply (45 nm figures), and bandwidth limits speed.

</details>

<details>
<summary><strong>Q16.</strong> What do the three buses carry?</summary>

- Address: where. Control: read, write, interrupt. Data: the values.

</details>

<details>
<summary><strong>Q17.</strong> Name the five functions of a resource manager.</summary>

- Allocation, load balancing, scheduling, memory management, memory optimisation.

</details>

<details>
<summary><strong>Q18.</strong> Why is kNN called embarrassingly parallel?</summary>

- Each distance depends only on the query and one sample, so none waits for another.

</details>

<details>
<summary><strong>Q19.</strong> Does the sharded kNN give the same answer as the serial one?</summary>

- Yes. Each global neighbour is in its own shard's local top-$k$, so the merge finds them all.

</details>

<details>
<summary><strong>Q20.</strong> When should kNN run on a CPU rather than a GPU?</summary>

- For small data, where the fixed cost of copying data to the GPU is larger than the distance work saved.

</details>

## Code patterns

- Price a message: `alpha + m / bandwidth`.
- Strong scaling: `t1 / n + c * math.log2(n)`, then `min(range(1, 129), key=...)` for the best $N$.
- Systolic cell: `partial[i][j] = partial[i-1][j] + W[i][j] * x[i]` at cycle `i + j`.
- Ridge point: `peak_ops / bytes_per_second`.
- LPT: sort tasks descending and give each to the least-loaded worker (`heapq`).
- kNN merge: `heapq.nsmallest(k, left + right)` in a tree of $\log_2 P$ rounds.
- Distance as GEMM: `(Q**2).sum(1)[:, None] + (X**2).sum(1)[None, :] - 2 * Q @ X.T`.

## Read more

- The same deck taught by another lecturer: [Session 4 cheat sheet](/docs/bits/ml-system-optimization/session-4/cheatsheet).
- Back to the [course map](/docs/bits/mlso-madhusudhanan/course-map).
