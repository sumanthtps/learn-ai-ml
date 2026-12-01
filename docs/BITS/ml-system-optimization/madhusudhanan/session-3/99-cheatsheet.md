---
id: bits-mlsom-s3-cheatsheet
title: "Session 3 cheatsheet: multi-core CPUs, caches, pipelines, GPUs and clusters"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/mlso-madhusudhanan/session-3/cheatsheet
description: "One-page formulas and definitions for the hardware session, followed by 28 quick questions with answers."
tags: [bits, ml-system-optimization]
---

**In one line.** Every formula and definition of the hardware session on one page, then quick questions to test recall.

:::note Source and status
- Class of Prof. Madhusudhanan B, 22 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Summarises the six chapters of this session; the numbers are those printed in their code blocks.
- The recording contains no quiz and no poll; the questions below were written for these notes.
:::

## Formulas and definitions

| Topic | Formula or fact | Worked value |
| --- | --- | --- |
| Three limits | Compute, memory, communication | The course beats each in turn |
| Power wall | $P \propto f^{3}$ | 0.8 clock gives 0.512 power |
| Slower cores | $S = r/((1-P) + P/N)$ | $P = 0.9$, $N = 2$, $r = 0.8$: 1.455 |
| Threads | 96 cores with 2 hyper-threads each | 192 threads |
| Cache latency | L1 about 5 cycles, RAM about 300 | 60 times; L2 about 15, 20 times |
| EMAT | $H\,T_c + (1-H)\,T_m$ | $0.8$, 2 ns, 100 ns: 21.6 ns |
| Two levels | $T_{L1} + m_1(T_{L2} + m_2 T_m)$ | 2.2 ns, or 6 ns without L2 |
| DDR5 channel | rate $\times$ 8 B | 38.4 GB/s; 12 channels 460.8 GB/s |
| Bandwidth bound | $S \le B_{\text{mem}}/B_{\text{core}}$ | $460.8/20 = 23$ cores |
| Ring, mesh | Ring about $N/4$ hops; mesh about $\sqrt{N}$ | 64 nodes: 16.25 against 5.33 hops |
| Links | $4\times4$ mesh 24, $8\times8$ mesh 112, ring $N$ | Crossbar $N^2$ = 4,096 |
| Core share | $\min(1, C/T)$ | 4 threads, 2 cores: 0.5 |
| Pipeline | $(k + n - 1)\tau$ against $nk\tau$ | $k = n = 5$: 9 against 25 |
| Pipeline speedup | $nk/(k + n - 1) \to k$ | 2.78 at $n = 5$ |
| CPI | $1 + f_b\, m\, \text{penalty}$ | $1.15$ |
| SIMD lanes | $L = $ register bits / element bits | 256/32 = 8; 1,000 floats need 125 |
| Multi-core model | $(1-P)T_s + PT_s/N + T_{sync} + T_{mem}$ | 15.94 s, speedup 6.27, efficiency 39% |
| H100 threads | 132 SMs $\times$ 2,048 | 270,336 threads, 64 warps per SM |
| Warps needed | $\ell/c$ | $400/20 = 20$, occupancy 31% |
| Coalescing | $1/\min(s, 8)$ | Stride 2: 0.5; stride 8: 0.125 |
| Bank conflicts | $\gcd(s, 32)$ | Stride 32: 32-way; stride 33: 1 |
| PCIe | about 25 GB/s | 18.4 times slower than host DRAM |
| Training memory | about $16$ bytes per parameter | 7B gives 112 GB |
| Ring all-reduce | $2\frac{N-1}{N}\frac{M}{B}$ | 54.4 ms in a node, 490 ms across nodes |
| Utilisation | GPU-hours used / GPU-hours paid | 1,100/1,536 = 72% |

## Quiz

- None: the recording contains no quiz or poll.

## Quick questions

<details>
<summary><strong>Q1.</strong> What are the three limits?</summary>

- Compute, memory and communication.

</details>

<details>
<summary><strong>Q2.</strong> Why did clock speed stop rising?</summary>

- Power grows with the cube of the clock, so heat and energy became too large.

</details>

<details>
<summary><strong>Q3.</strong> Relative power of a 20% slower clock?</summary>

- $0.8^3 = 0.512$.

</details>

<details>
<summary><strong>Q4.</strong> How many threads do two 48-core processors give with hyper-threading?</summary>

- $2 \times 48 \times 2 = 192$.

</details>

<details>
<summary><strong>Q5.</strong> Why keep parallel work with shared data inside one processor?</summary>

- The bus between processors becomes the limit when cores of both processors share data.

</details>

<details>
<summary><strong>Q6.</strong> What does L1I hold, and L1D?</summary>

- L1I holds instructions; L1D holds data.

</details>

<details>
<summary><strong>Q7.</strong> How much slower is RAM than L1?</summary>

- About 60 times (300 against 5 cycles), and 20 times slower than L2.

</details>

<details>
<summary><strong>Q8.</strong> Compute EMAT for hit rate 0.95, cache 1 ns, memory 100 ns.</summary>

- $0.95 + 5 = 5.95$ ns.

</details>

<details>
<summary><strong>Q9.</strong> Peak bandwidth of DDR5-4800 with 12 channels?</summary>

- $12 \times 38.4 = 460.8$ GB/s.

</details>

<details>
<summary><strong>Q10.</strong> How many cores saturate 460.8 GB/s at 20 GB/s per core?</summary>

- 23 cores.

</details>

<details>
<summary><strong>Q11.</strong> What does NUMA mean?</summary>

- Non-uniform memory access: memory attached to the other processor is slower to reach.

</details>

<details>
<summary><strong>Q12.</strong> Why is a mesh the compromise between ring and crossbar?</summary>

- A ring has long paths; a crossbar needs $N^2$ crosspoints; a mesh has about $\sqrt{N}$ hops with few links.

</details>

<details>
<summary><strong>Q13.</strong> What is a stale value?</summary>

- An old value used after another core has updated it; coherence and locks prevent it.

</details>

<details>
<summary><strong>Q14.</strong> Process against thread?</summary>

- A process has its own address space; threads share the process's memory and are cheaper to create and switch.

</details>

<details>
<summary><strong>Q15.</strong> Core share of 4 threads on 2 cores?</summary>

- $\min(1, 2/4) = 0.5$.

</details>

<details>
<summary><strong>Q16.</strong> Cycles for 5 instructions in a 5-stage pipeline?</summary>

- $5 + 5 - 1 = 9$, against 25.

</details>

<details>
<summary><strong>Q17.</strong> Does pipelining reduce the latency of one instruction?</summary>

- No; it raises throughput. Latency can even rise slightly because of register delay.

</details>

<details>
<summary><strong>Q18.</strong> What is branch prediction?</summary>

- Guessing the outcome of a branch early; a wrong guess costs a penalty of cycles.

</details>

<details>
<summary><strong>Q19.</strong> SIMD instructions for 1,000 floats on AVX2?</summary>

- 125.

</details>

<details>
<summary><strong>Q20.</strong> When does SIMD win, and when MIMD?</summary>

- SIMD on uniform work; MIMD on diverse work.

</details>

<details>
<summary><strong>Q21.</strong> What does a barrier do?</summary>

- It makes every worker wait for the slowest one before moving on.

</details>

<details>
<summary><strong>Q22.</strong> Threads of an H100 and the bandwidth ratio to the host?</summary>

- 270,336 threads; $3350/460.8 = 7.27$ times the bandwidth.

</details>

<details>
<summary><strong>Q23.</strong> What is a warp?</summary>

- 32 threads running one instruction together.

</details>

<details>
<summary><strong>Q24.</strong> What is coalescing?</summary>

- Adjacent threads reading adjacent addresses, so the hardware needs fewer memory transactions.

</details>

<details>
<summary><strong>Q25.</strong> Why can a GPU lose on a vector add?</summary>

- The PCIe transfer (about 25 GB/s) takes 48 ms against 2.6 ms for the CPU, since the arithmetic per byte is tiny.

</details>

<details>
<summary><strong>Q26.</strong> Training memory of a 7B model?</summary>

- About 16 bytes per parameter, 112 GB, so at least two 80 GB GPUs.

</details>

<details>
<summary><strong>Q27.</strong> Why is all-reduce across nodes slower?</summary>

- The bandwidth falls from 450 GB/s (NVLink) to 50 GB/s (InfiniBand): 54 ms against 490 ms.

</details>

<details>
<summary><strong>Q28.</strong> What does a resource manager do?</summary>

- It decides which job runs where and when, tracking cores, memory, GPUs and nodes; Slurm and Kubernetes are examples.

</details>

## Where to go next

- Next recording: [Before Session 4](/docs/bits/mlso-madhusudhanan/session-4/before-you-start).
