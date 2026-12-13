---
id: bits-mlsom-num-hardware
title: "Hardware numericals: caches, pipelines, SIMD, GPUs and clusters"
sidebar_label: "3 · Hardware (Session 3)"
sidebar_position: 3
slug: /bits/mlso-madhusudhanan/numericals/hardware
description: "All numerical examples from the Session 3 deck of ML System Optimization (power wall, effective memory access time, DRAM bandwidth, false sharing, oversubscription, pipelines, SIMD lanes, GPU blocks, divergence, coalescing, occupancy, roofline, PCIe offload, memory per parameter, all-reduce and utilisation), solved step by step with practice problems."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** Hardware numericals are short: one formula, two or three numbers, and a sentence on which resource is the bottleneck.

:::tip Before you start

- [Caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
- [Pipelines, SIMD and MIMD](/docs/bits/mlso-madhusudhanan/session-3/pipelines-simd-mimd) and [GPGPUs](/docs/bits/mlso-madhusudhanan/session-3/gpgpus).
- Reading time: about 45 minutes. After this page you can:
  - compute memory access time, pipeline cycles and SIMD instruction counts;
  - decide whether a kernel is compute-bound or memory-bound;
  - decide whether moving work to a GPU pays off.

:::

:::note Source and status
- Problems are the worked examples of `MLSO_Session_3.pptx`, rewritten as full questions. Headings name the slide titles.
- Hardware figures (H100: 132 SMs, 3.35 TB/s HBM3, 67 TFLOPS FP32; DDR5-4800) are the deck's own; they were not re-checked against vendor sheets today.
- Every number was recomputed with Python 3.9.6 on 11 December 2026.
:::

## In 30 seconds

- Most hardware questions ask "where does the time go": compute, memory or the link between them.
- Like a factory: the machines (cores) are fast, but the conveyor belt (memory bandwidth) and the loading dock (PCIe) decide output.
- EC-2 Q1 asked SIMD, MIMD and GPGPU as theory (6 marks). The numbers below are the ones a setter can turn into sub-parts.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| EMAT | Average time per memory access | 1.99 ns at 99% hits |
| Pipeline stage | One step of an instruction, one cycle each | IF, ID, EX, MEM, WB |
| SIMD lanes | Values one vector instruction handles | 8 floats in AVX2 |
| Warp | 32 GPU threads that run in lockstep | 8 warps per 256-thread block |
| Arithmetic intensity | FLOPs per byte moved | vector add: 1 FLOP per 12 B |
| Ridge point | Intensity where compute and memory limits meet | H100: 20 FLOP/byte |

## The idea in plain words

- A resource limit is a ceiling. Find each ceiling and take the lowest.
- Bandwidth ceilings ignore core counts: more cores do not move bytes faster.

### Worked example, step by step

1. Cache 1 ns, memory 100 ns, hit rate 95%.
2. $EMAT = 0.95 \times 1 + 0.05 \times 100 = 5.95$ ns.
3. Six times the 1 ns floor, from just 5% misses.

$$
EMAT = H\,T_{cache} + (1-H)\,T_{memory}
$$

- In words: hits cost the cache time and misses cost the memory time, weighted by how often each happens.

## Topic 8: CPU and GPU hardware

**Marks if asked:** 2 to 4 per sub-part. **Chance:** mid-sem 50%, compre 20% (theory in EC-2 Q1).

### Problem 8.1 (Why Multi-core? The Power Wall)

> With $P_{dyn} \propto f^3$ (voltage proportional to f), what power does a 20% lower clock use? Two cores at 0.8f run code with P = 0.9. What speedup do they give over one core at f?

**Solution.**

1. $0.8^3 = 0.512$: about half the power per core.
2. Two cores at 0.8f: $0.8 \times 1/(0.1 + 0.9/2) = 0.8 \times 1.818 = 1.45$×, not 1.6×.

### Problem 8.2 (Memory Hierarchy Impact)

> (a) $T_{cache}$ = 1 ns, $T_{memory}$ = 100 ns; find EMAT for H = 0.99 and H = 0.95. (b) $T_{L1}$ = 1 ns, $T_{L2}$ = 4 ns, $T_{mem}$ = 100 ns, L1 miss rate 0.05, L2 miss rate 0.2. Find EMAT with and without the L2.

**Solution.**

1. (a) $0.99 + 0.01 \times 100 = 1.99$ ns; $0.95 + 5 = 5.95$ ns.
2. (b) $1 + 0.05 \times (4 + 0.2 \times 100) = 1 + 0.05 \times 24 = 2.2$ ns. Without L2: $1 + 0.05 \times 100 = 6$ ns.

### Problem 8.3 (DRAM Bandwidth Is Shared)

> DDR5-4800 with an 8-byte channel; a 12-channel CPU; one core streams 20 GB/s. Find the channel bandwidth, the socket bandwidth and the core count where a streaming kernel stops scaling.

**Solution.** $4\,800 \times 10^6 \times 8 = 38.4$ GB/s; $12 \times 38.4 = 460.8$ GB/s; $460.8/20 = 23$ cores.

### Problem 8.4 (Cache Coherence and False Sharing)

> How many 8-byte per-thread counters share one 64-byte line?

**Solution.** $64/8 = 8$ threads contend for one line. Pad each counter to its own 64-byte line.

### Problem 8.5 (Thread Scheduling on Multi-core)

> Time slice q = 1 ms, context switch s = 5 µs. Find the useful fraction of core time. Also: 8 loader processes each start one thread per core on an 8-core machine. How many compute threads?

**Solution.** $\eta = q/(q+s) = 1/1.005 = 99.5\%$. Threads: $8 \times 8 = 64$ on 8 cores; set `OMP_NUM_THREADS=1`.

### Problem 8.6 (The Five-Stage Pipeline; Pipeline Speedup and Latency)

> (a) Cycles for 5 instructions in a 5-stage pipeline vs no pipeline. (b) Speedup for n = 5, 100, 1 000. (c) A 5 ns instruction is split into 5 stages of 1 ns plus 0.1 ns register overhead: latency and throughput gain. (d) 20% branches, 5% mispredicted, 15-cycle penalty: CPI.

**Solution.**

1. (a) $k + n - 1 = 9$ cycles against $nk = 25$.
2. (b) $S = nk/(k + n - 1)$: 2.78, 4.81, 4.98.
3. (c) Cycle 1.1 ns; latency $5 \times 1.1 = 5.5$ ns; throughput gain $5/1.1 = 4.5$×.
4. (d) $CPI = 1 + 0.2 \times 0.05 \times 15 = 1.15$.

$$
T_{pipe} = (k + n - 1)\,\tau
$$

- In words: k cycles to fill the pipe, then one result per cycle for the other n − 1.

### Problem 8.7 (Vector Addition: Scalar vs SIMD)

> 256-bit registers, 32-bit floats: lanes? Instructions for 1 000 floats?

**Solution.** $L = 256/32 = 8$; $\lceil 1000/8 \rceil = 125$ instructions.

### Problem 8.8 (GPGPUs: Built for Throughput; SIMT Execution Model)

> (a) Resident threads on an H100 (132 SMs × 2 048). (b) Blocks for n = 10⁶ with 256 threads per block. (c) `if (i % 2 == 0) A(); else B();` with 10-cycle paths: warp efficiency.

**Solution.**

1. (a) $132 \times 2\,048 = 270\,336$ threads.
2. (b) $\lceil 10^6/256 \rceil = 3\,907$ blocks of 8 warps.
3. (c) Both paths run in turn: 20 cycles for 10 cycles of work, 50%.

### Problem 8.9 (Coalescing and Bank Conflicts)

> Efficiency of stride-2 and stride-8 float reads with 32-byte sectors. Bank conflict degree for stride 32 and stride 33 with 32 banks.

**Solution.** Stride 2: 50%; stride ≥ 8: $4/32 = 12.5\%$. Conflicts: $\gcd(32,32) = 32$-way; $\gcd(33,32) = 1$, none.

### Problem 8.10 (Occupancy and Latency Hiding)

> Load latency ℓ = 400 cycles, c = 20 cycles of compute between loads. Warps needed? With 65 536 registers per SM, how many warps fit at r = 64 and r = 128 registers per thread?

**Solution.**

1. Warps needed $\approx \ell / c = 20$, an occupancy of $20/64 = 31\%$.
2. $65\,536/(64 \times 32) = 32$ warps: enough. $65\,536/(128 \times 32) = 16$: fewer than 20, so the SM stalls.

### Problem 8.11 (Memory Bandwidth Considerations: the roofline)

> H100: 67 TFLOPS, 3.35 TB/s. CPU: 5 TFLOPS, 460.8 GB/s. Ridge point of the H100? Gain of a GPU for vector add and for GEMM?

**Solution.**

1. Ridge $67/3.35 = 20$ FLOP/byte.
2. Vector add is memory-bound: gain = bandwidth ratio $3\,350/460.8 = 7.3$×.
3. GEMM is compute-bound: gain = $67/5 = 13.4$×.

$$
F_{attainable} = \min(F_{peak},\ I \cdot B)
$$

- In words: a kernel runs at the lower of peak compute and intensity times bandwidth.

### Problem 8.12 (When Does a GPU Pay Off?)

> PCIe effective 25 GB/s. (a) Vector add, n = 10⁸ FP32 (D = 1.2 GB). (b) GEMM, n = 8 192 (W = 2n³, D = 3n² × 4 B). Compare GPU (transfer + kernel) with CPU.

**Solution.**

1. (a) GPU: $1.2/25 = 48$ ms + $1.2/3\,350 = 0.36$ ms = 48.4 ms. CPU: $1.2/460.8 = 2.6$ ms. CPU 18× faster.
2. (b) $W = 1.1 \times 10^{12}$ FLOPs, D = 805 MB. GPU: 32.2 ms + 16.4 ms = 48.6 ms. CPU at 5 TFLOPS: 220 ms. GPU 4.5× faster.

### Problem 8.13 (Comparing Cluster Types; Communication Between GPUs; Resource Management)

> (a) Memory for mixed-precision Adam training of a 7B model at 16 bytes per parameter. (b) Ring all-reduce of 14 GB FP16 gradients over 8 GPUs at 450 GB/s, and over 8 nodes at 50 GB/s. (c) 1 100 GPU-hours used on 64 GPUs over 24 h: utilisation.

**Solution.**

1. (a) $7 \times 10^9 \times 16 = 112$ GB > 80 GB: needs sharding.
2. (b) $2 \times 7/8 \times 14/450 = 54$ ms; at 50 GB/s, 490 ms (9× longer).
3. (c) $1\,100/(64 \times 24) = 1\,100/1\,536 = 71.6\%$ (the deck rounds to 72%).

## Code you can run

This script recomputes every hardware number on this page.

```python
import math

amd = lambda P, N: 1 / ((1 - P) + P / N)
print("8.1", 0.8**3, round(0.8 * amd(0.9, 2), 3))
print("8.2", 0.99 + 0.01 * 100, 0.95 + 0.05 * 100, 1 + 0.05 * (4 + 0.2 * 100), 1 + 0.05 * 100)
print("8.3", 4800e6 * 8 / 1e9, round(12 * 38.4, 1), round(460.8 / 20, 1))
print("8.4", 64 // 8, "8.5", round(1 / 1.005, 4), 8 * 8)
print("8.6", 5 + 5 - 1, [round(n * 5 / (5 + n - 1), 2) for n in (5, 100, 1000)], round(5 * 1.1, 2), round(5 / 1.1, 2), 1 + 0.2 * 0.05 * 15)
print("8.7", 256 // 32, math.ceil(1000 / 8))
print("8.8", 132 * 2048, math.ceil(1e6 / 256), 10 / 20)
print("8.9", 1 / 2, 4 / 32, math.gcd(32, 32), math.gcd(33, 32))
print("8.10", 400 / 20, round(20 / 64, 3), 65536 // (64 * 32), 65536 // (128 * 32))
print("8.11", 67 / 3.35, round(3350 / 460.8, 1), 67 / 5)
gpu_va = 1.2e9 / 25e9 + 1.2e9 / 3.35e12
cpu_va = 1.2e9 / 460.8e9
n = 8192
gpu_mm = 3 * n * n * 4 / 25e9 + 2 * n**3 / 67e12
cpu_mm = 2 * n**3 / 5e12
print("8.12", round(gpu_va * 1e3, 1), round(cpu_va * 1e3, 1), round(gpu_va / cpu_va, 1), round(gpu_mm * 1e3, 1), round(cpu_mm * 1e3, 1), round(cpu_mm / gpu_mm, 1))
print("8.13", 7e9 * 16 / 1e9, round(2 * 7 / 8 * 14 / 450 * 1e3), round(2 * 7 / 8 * 14 / 50 * 1e3), round(1100 / 1536, 3))
```

**Reading the output.**

- `8.2 1.99 5.95 2.2 6.0`: misses dominate the average.
- `8.12 48.4 2.6 18.6 48.6 219.9 4.5`: vector add loses on the GPU, GEMM wins. The CPU is 18.6× faster on unrounded figures; the deck rounds to 18×.
- `8.13 112.0 54 490 0.716`: a 7B model does not fit one 80 GB GPU.

**Line by line.**

- `gpu_va` adds the PCIe transfer to the kernel time, which is the whole point of Problem 8.12.
- `math.gcd(33, 32)` is the bank-conflict degree after padding a row to 33 words.

## Common mistakes

- Adding cores to a memory-bound kernel. Past $B_{mem}/B_{core}$ cores, nothing improves.
- Forgetting the PCIe copy. A fast kernel can lose to the CPU once the transfer is counted.
- Using $nk$ cycles for a pipeline. That is the unpipelined time; the pipelined time is $k + n - 1$.
- Thinking divergence only costs the "if" path. Both paths run, one after the other, for the whole warp.

## Practice questions

:::note Added for this site
- These problems are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Cache 2 ns, memory 80 ns, hit rate 97%. EMAT?</summary>

- $0.97 \times 2 + 0.03 \times 80 = 1.94 + 2.4 = 4.34$ ns.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A 6-stage pipeline runs 200 instructions. Cycles, unpipelined cycles and speedup?</summary>

- $6 + 200 - 1 = 205$ cycles; unpipelined $1\,200$; speedup $1\,200/205 = 5.85$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> AVX-512 with FP32: lanes, and instructions for 10 000 floats?</summary>

- $512/32 = 16$ lanes; $\lceil 10\,000/16 \rceil = 625$ instructions.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A GPU has 40 TFLOPS and 2 TB/s. A kernel does 4 FLOPs per 8 bytes. Attainable FLOP/s and bottleneck?</summary>

- Intensity 0.5 FLOP/B; ridge $40/2 = 20$.
- $\min(40, 0.5 \times 2) = 1$ TFLOPS: memory-bound, 2.5% of peak.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Moving 2 GB over 16 GB/s PCIe for a kernel of 3 × 10¹¹ FLOPs on a 30 TFLOPS GPU. The CPU does 1 TFLOPS with the data in place. Which is faster?</summary>

- GPU: $2/16 = 125$ ms + $10$ ms = 135 ms.
- CPU: $300$ ms. GPU wins by 2.2×.

</details>

## Go deeper

- S. Williams, A. Waterman and D. Patterson, "Roofline", CACM 2009 (cited in the deck).
- NVIDIA, "H100 Tensor Core GPU Architecture" white paper, 2022 (cited in the deck).

## Check yourself

- I can compute EMAT for one and two cache levels.
- I can compute pipeline cycles, speedup and CPI with branch penalties.
- I can find the roofline ridge point and classify a kernel.
- I can decide whether GPU offload pays after the PCIe copy.

## Where to go next

- Next: [Clusters, TPUs and kNN numericals](/docs/bits/mlso-madhusudhanan/numericals/clusters-tpu-knn).
- Related: [Foundations numericals](/docs/bits/mlso-madhusudhanan/numericals/foundations).
