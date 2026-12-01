---
id: bits-mlso-s4-cheatsheet
title: "Session 4 Cheatsheet: Clusters, TPUs, Heterogeneous Chips and Parallel kNN"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/ml-system-optimization/session-4/cheatsheet
description: "One page of formulas, definitions and numbers for Session 4, followed by quick questions and answers covering every point of the session."
tags: [bits, ml-system-optimization]
---

**In one line.** Everything in Session 4 comes down to this: scale is limited by communication and data movement, so keep data close to compute, move it in large batches and divide work evenly.

:::note Source and status
- Summarises class meeting 4 (22 November 2026) and deck 4; every number is repeated from the chapters, where each was run or read from the deck.
:::

## Formulas and definitions

| Topic | Formula or definition | Example value |
| --- | --- | --- |
| Time split | $T_{total} = T_{computation} + T_{communication}$ | |
| Message cost | $T_{comm} = \alpha + \beta m$ | 2.02 microseconds at 1 KB |
| Crossover | $m^* = \alpha/\beta$ | 100 KB |
| Strong scaling | $T(N) = T(1)/N + T_{comm}(N)$ | 13.1 s at 32 nodes, best near 35 |
| Weak scaling | $T(N) = T_{comp} + T_{comm}(N)$ | 112 s at 64 nodes, 89 percent |
| Gustafson | $S_{scaled} = (1-P) + PN$ | 60.9 at $P=0.95$, $N=64$ |
| Efficiency | $E(N) = S(N)/N = 1/(1 + NT_{comm}/T(1))$ | 68 percent at 8, 24 percent at 32 |
| Cluster model | $T_{total} = T_{compute}/N + T_{comm} + T_{imbalance}$ | 10.5 s, $E = 60$ percent |
| TPU peak | $2 \times n_{MAC} \times f$ | 92 TOPS for v1 |
| Ridge point | $I^* = F_{peak}/B$ | 2,700 (v1), 1,170 (8i) |
| Energy | $E = P \times t$ | 600 mJ against 20 mJ |
| Address space | $2^n$ bytes | 4 GiB at 32 lines |
| Makespan | $T_{completion} = \max(\text{finish times})$ | The slowest decides |
| kNN distance | $\sum_j (x_j - x_{ij})^2$ | Same ranking as Euclidean |
| kNN regression | $\hat{y} = \frac{1}{k}\sum y_i$ | Mean of $k$ |
| kNN cost | $O(nd)$, plus $n\log n$ if fully sorted | $10^8$ terms per query |
| Parallel kNN | $T_{parallel} \approx nd/P$ | 62,500 per processor |
| Top-k merge | $\log_2 P$ rounds, $P \times k$ candidates | 160 candidates, 4 rounds |
| kNN speedup | $20/(5+2)$ | 2.9, not 4 |
| GEMM form | $\lVert x\rVert^2 + \lVert y\rVert^2 - 2x^\top y$ | $2 \times 10^{11}$ FLOPs for 1,000 queries |

## Quick questions and answers

<details>
<summary><strong>Q1.</strong> What is a cluster?</summary>

- A collection of interconnected computing nodes joined by a high-speed network (InfiniBand, Ethernet).
- Each node has CPUs, possibly GPUs, and its own private RAM.

</details>

<details>
<summary><strong>Q2.</strong> Why is cluster memory 'distributed'?</summary>

- Each node's memory is private, $M_1 \neq M_2 \neq \dots \neq M_N$.
- Data moves only as explicit messages over the interconnect.

</details>

<details>
<summary><strong>Q3.</strong> What does MIMD mean?</summary>

- Multiple instructions, multiple data.
- Each processor runs its own instructions on its own data at the same time.

</details>

<details>
<summary><strong>Q4.</strong> State the alpha-beta model.</summary>

- $T_{comm} = \alpha + \beta m$.
- $\alpha$ is latency per message, $\beta$ is time per byte ($1/$bandwidth), $m$ is bytes.

</details>

<details>
<summary><strong>Q5.</strong> What is $m^*$ and its example value?</summary>

- $m^* = \alpha/\beta$, where the two terms are equal.
- $\alpha = 2\ \mu s$, 50 GB/s gives $m^* = 100$ KB; 1 KB costs 2.02 microseconds, 100 MB about 2.0 ms.

</details>

<details>
<summary><strong>Q6.</strong> What do small and large messages pay?</summary>

- Small messages pay latency; send fewer, larger messages (bucket gradients).
- Large messages pay bandwidth; only more bandwidth or less data helps.

</details>

<details>
<summary><strong>Q7.</strong> Define strong scaling.</summary>

- Fixed problem size, more processors.
- Ideal $T(N) = T(1)/N$, $S(N) = N$; real $T(N) = T(1)/N + T_{comm}(N)$.

</details>

<details>
<summary><strong>Q8.</strong> Give the strong-scaling numbers with $T(1)=100$ and $T_{comm}=2\log_2 N$.</summary>

- $N=8$: 18.5 s, $S = 5.4$. $N=32$: 13.1 s, $S = 7.6$. $N=64$: 13.6 s.
- The best node count is about 35, at 13.1 s.

</details>

<details>
<summary><strong>Q9.</strong> Define weak scaling.</summary>

- Processors and problem size grow together; work per processor stays constant.
- Ideal $T(N) \approx T(1)$; real $T(N) = T_{comp} + T_{comm}(N)$.

</details>

<details>
<summary><strong>Q10.</strong> State Gustafson's law and its example.</summary>

- $S_{scaled}(N) = (1-P) + PN$.
- $P = 0.95$, $N = 64$: $0.05 + 60.8 = 60.9$, against the Amdahl limit 20.

</details>

<details>
<summary><strong>Q11.</strong> What is weak-scaling efficiency at 64 nodes in the example?</summary>

- $T = 100 + 2\log_2 64 = 112$ s.
- $100/112 = 89$ percent.

</details>

<details>
<summary><strong>Q12.</strong> Why does efficiency fall as nodes are added?</summary>

- $E(N) = S(N)/N$; more communication, more synchronisation (waiting for the slowest) and more network contention.
- With the model, $E = 1/(1 + N T_{comm}/T(1))$: 68 percent at 8 nodes, 24 percent at 32.

</details>

<details>
<summary><strong>Q13.</strong> State the cluster time model.</summary>

- $T_{total} = T_{compute}/N + T_{comm} + T_{imbalance}$.
- Total compute power $C_{total} = N_{nodes} \times (\text{CPU}_{cores} + \text{GPU}_{cores})$.

</details>

<details>
<summary><strong>Q14.</strong> Work the 16-node example.</summary>

- $100/16 = 6.25$ s per node, $T_{comm} = 3$, $T_{imbalance} = 0.2 \times 6.25 = 1.25$.
- Total 10.5 s, $S = 9.5$, $E = 60$ percent.

</details>

<details>
<summary><strong>Q15.</strong> What is a TPU?</summary>

- Google's specialised accelerator for tensor and matrix work, built around the multiply-accumulate.
- It computes $Y = XW + b$ again and again.

</details>

<details>
<summary><strong>Q16.</strong> What is a MAC and how many does a dot product need?</summary>

- $acc \leftarrow acc + w_i x_i$, one per cycle.
- A dot product of length $n$ takes $n$ MACs.

</details>

<details>
<summary><strong>Q17.</strong> How many MACs in a 1000 by 1000 times 1000 by 1000 product?</summary>

- $10^9$.
- At 50 layers and 1,000 inputs/s that is $5 \times 10^{13}$ MAC/s, about 100 TOPS.

</details>

<details>
<summary><strong>Q18.</strong> Why does a systolic array save memory traffic?</summary>

- Weights stay in the PEs; inputs flow right, partial sums flow down.
- Each value fetched is reused across a row or column of PEs.

</details>

<details>
<summary><strong>Q19.</strong> Compute the TPU v1 peak.</summary>

- $2 \times 65{,}536 \times 0.7$ GHz $\approx 92$ TOPS.
- 256 by 256 INT8 MACs, 700 MHz, 75 W, 28 MiB on chip, 8 GiB DDR3 at 34 GB/s.

</details>

<details>
<summary><strong>Q20.</strong> What limited TPU v1?</summary>

- Memory bandwidth (34 GB/s DDR3).
- Google estimated GDDR5-class memory would have tripled achieved performance.

</details>

<details>
<summary><strong>Q21.</strong> What changed in v2 and v3?</summary>

- v2 (2017): HBM, floating point, bfloat16, training; 16 GB, about 600 GB/s, 45 TFLOPS, pods.
- v3 (2018): 123 TFLOPS, 32 GB at 900 GB/s, liquid cooling at 450 W, pods up to 1,024 chips.

</details>

<details>
<summary><strong>Q22.</strong> What changed in v4 and v5?</summary>

- v4 (2021): 275 TFLOPS, pods of 4,096 chips, optical circuit switches.
- v5 (2023): v5e is cost-efficient (197 TFLOPS BF16, 16 GB); v5p is for LLM training (459 TFLOPS, 95 GB at 2,765 GB/s, 8,960-chip pods).

</details>

<details>
<summary><strong>Q23.</strong> What are Trillium, Ironwood, 8t and 8i?</summary>

- Trillium (v6): about 4.7 times v5e compute, 32 GB at 1,640 GB/s. Ironwood (v7): inference, 4,614 TFLOPS FP8, 192 GB, 9,216-chip pods.
- 8t trains (12.6 PFLOPS FP4, 216 GB); 8i infers (10.1 PFLOPS FP4, 288 GB, 384 MB SRAM).

</details>

<details>
<summary><strong>Q24.</strong> How should TPU figures be compared?</summary>

- Only at the same precision and unit (INT8, BF16, FP8, FP4 differ).
- Bandwidth grew about 250 times from v1 to 8i.

</details>

<details>
<summary><strong>Q25.</strong> What is the ridge point?</summary>

- $I^* = F_{peak}/B$, operations per byte to keep the chip busy.
- v1 2,700; v4 230; v7 630; 8i 1,170.

</details>

<details>
<summary><strong>Q26.</strong> What is an Edge TPU?</summary>

- A small low-power inference ASIC: 4 TOPS at about 2 W, INT8, TensorFlow Lite.
- Pixel Neural Core (2019) and Google Tensor (2021) bring the idea to phones.

</details>

<details>
<summary><strong>Q27.</strong> What is a heterogeneous SoC?</summary>

- A chip with P-cores, E-cores, a GPU and an NPU; the scheduler sends each task to the most efficient engine.
- More cores are not better for every workload.

</details>

<details>
<summary><strong>Q28.</strong> State the energy rule with the example.</summary>

- $E = P \times t$.
- CPU 15 W for 40 ms is 600 mJ; NPU 2 W for 10 ms is 20 mJ, 30 times less (assumed figures).

</details>

<details>
<summary><strong>Q29.</strong> Why is data movement the problem?</summary>

- 45 nm: 8-bit add 0.03 pJ, float multiply 3.7 pJ, SRAM read 5 pJ, DRAM read 640 pJ.
- A DRAM read is about 170 multiplies.

</details>

<details>
<summary><strong>Q30.</strong> Name the buses and the address-width rule.</summary>

- Data (bidirectional), address (CPU outwards), control (bidirectional).
- $n$ lines address $2^n$ bytes: 32 gives 4 GiB, 48 gives 256 TiB.

</details>

<details>
<summary><strong>Q31.</strong> List resource-management functions and the load-balancing objective.</summary>

- Allocation, load balancing, scheduling, memory management, memory optimisation; Slurm and Kubernetes implement them.
- Minimise $\max(T_i)$; $T_{completion} = \max(\text{finish times})$.

</details>

<details>
<summary><strong>Q32.</strong> What is kNN?</summary>

- Supervised, non-parametric, instance-based, lazy learning for classification and regression.
- Training stores data; prediction finds the $k$ nearest and votes (classification) or averages (regression).

</details>

<details>
<summary><strong>Q33.</strong> What are the distance and regression formulas?</summary>

- $d(\mathbf{x}, \mathbf{x}_i) = \sum_j (x_j - x_{ij})^2$, same ranking as Euclidean.
- $\hat{y} = \frac{1}{k}\sum_{i \in N_k(\mathbf{x})} y_i$.

</details>

<details>
<summary><strong>Q34.</strong> What does kNN prediction cost?</summary>

- Distances $O(nd)$; with full sort $O(nd + n\log n)$; with a heap $O(nd + n\log k)$; quickselect expected $O(nd+n)$.
- $n = 10^6$, $d = 100$: $10^8$ terms, 20 ms per query at 10 GFLOP/s.

</details>

<details>
<summary><strong>Q35.</strong> How is kNN parallelised?</summary>

- Shard the data: $T_{parallel} \approx nd/P$; each processor keeps a local top-$k$.
- Merge in $\log_2 P$ rounds; only $P \times k$ candidates move (160 for $n=10^6$, $k=10$, $P=16$, 4 rounds).

</details>

<details>
<summary><strong>Q36.</strong> Why is the kNN speedup 2.9 on 4 cores and not 4?</summary>

- 20 distance steps become 5, plus 2 merge rounds: $20/(5+2) \approx 2.9$.
- The merge does not divide by $P$ (Amdahl).

</details>

<details>
<summary><strong>Q37.</strong> How does a GPU do kNN?</summary>

- $\lVert \mathbf{x}-\mathbf{y} \rVert^2 = \lVert \mathbf{x} \rVert^2 + \lVert \mathbf{y} \rVert^2 - 2\mathbf{x}^\top\mathbf{y}$; the dot products are one $Q \times d$ by $d \times n$ GEMM.
- 1,000 queries: $2 \times 10^{11}$ FLOPs, about 3 ms at 67 TFLOPS against about 20 s on one core.

</details>

## Where to go next

- Chapters: [Scaling clusters](/docs/bits/ml-system-optimization/session-4/clusters), [Tensor Processing Units](/docs/bits/ml-system-optimization/session-4/tpu), [Emerging cores, memory and resource management](/docs/bits/ml-system-optimization/session-4/emerging-cores-memory), [Parallel kNN](/docs/bits/ml-system-optimization/session-4/parallel-knn).
