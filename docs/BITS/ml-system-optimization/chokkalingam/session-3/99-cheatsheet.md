---
id: bits-mlso-s3-cheatsheet
title: "Session 3 cheatsheet: modern hardware architectures"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/ml-system-optimization/session-3/cheatsheet
description: "One-page formulas and definitions for multi-core CPUs, caches, threads, pipelining, SIMD and MIMD, GPUs, clusters and resource management, with quick questions and answers."
tags: [bits, ml-system-optimization]
---

**In one line.** Every formula and definition of Session 3 on one page, then quick questions to test yourself.

:::note Source and status
- Summarises the class meeting of 15 November 2026 and deck 3; the explanations and runnable code are in the five chapters of this session.
- Every number below is the one printed by the code in those chapters.
:::

## Formulas and definitions

| Topic | Formula or fact |
| --- | --- |
| Dynamic power | $P_{\text{dyn}} = \alpha C V^2 f$, and $\propto f^3$ if $V \propto f$ |
| Shared memory | one global address space: $M_{\text{global}} \to \{\text{Core}_1, \ldots, \text{Core}_N\}$ |
| Level times | $t_{L1} < t_{L2} < t_{L3} < t_{\text{DRAM}}$ |
| EMAT | $H T_{\text{cache}} + (1 - H) T_{\text{memory}}$ |
| Two-level EMAT | $T_{L1} + m_1 (T_{L2} + m_2 T_{\text{memory}})$ |
| Channel bandwidth | $B_{\text{channel}} = \text{transfer rate} \times \text{bus width}$ |
| Memory-bound speedup | $S \le \min(N, B_{\text{mem}}/B_{\text{core}})$ |
| Hops | ring $N/4$, mesh $2\sqrt{N}/3$ |
| Variables per line | $k = L/s$ |
| Core share | $\min(1, C/T)$ |
| Switching efficiency | $\eta = q/(q + s)$ |
| Pipeline time | $(k + n - 1)\tau$ against $n k \tau$ |
| Cycle time | $T_{\text{cycle}} = 1/f$ |
| Pipeline speedup | $S(n) = nk/(k + n - 1) \to k$ |
| CPI | $1 + $ stall cycles per instruction |
| SIMD speedup | scalar operations over SIMD operations |
| SIMD lanes | $L = $ register width / element width; $\lceil n/L \rceil$ instructions |
| MIMD result | $R_i = f_i(D_i)$; SIMD: $R_i = I(D_i)$ |
| Amdahl | $S(N) = 1/((1 - P) + P/N)$ |
| Overhead model | $T_{\text{par}} = T_{\text{compute}} + T_{\text{sync}} + T_{\text{mem}}$ |
| Bandwidth ratio | $B_{\text{GPU}}/B_{\text{CPU}} = 3.35/0.4608 \approx 7.3$ |
| Thread index | $i = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}$ |
| Divergence | $T_{\text{warp}} = \sum_p T_p$ |
| Tiled loads | $Q_{\text{naive}} = 2n^3$, $Q_{\text{tiled}} = 2n^3/T$ |
| Coalescing | $\eta = 1/\min(s, 8)$ |
| Bank conflict | $d = \gcd(s, 32)$ |
| Occupancy | active threads / maximum threads; $W \ge \ell/c$; $\lfloor 65536/(32 r) \rfloor$ |
| Roofline | $I = $ FLOPs / bytes; $P = \min(F, I B)$; H100 ridge 20 |
| Offload | $T_{\text{GPU}} = D/B_{\text{link}} + W/F_{\text{GPU}}$ |
| Training memory | about $16 \Phi$ bytes |
| All-reduce | $T_{\text{AR}} = \dfrac{2(N-1)}{N}\dfrac{M}{B}$ |
| Utilisation | $U = \sum_j g_j t_j/(G T)$ |

## Quick questions

<details>
<summary><strong>Q1.</strong> Why did clocks stop rising, and what does a 20% lower clock do?</summary>

- Dynamic power $\alpha C V^2 f$ grows about as $f^3$ when voltage tracks the clock.
- Heat and cooling limits are the power wall; Dennard scaling ended around 2005.
- A 20% lower clock gives $0.8^3 \approx 0.51$ of the power per core.
- Two cores at $0.8f$: power $1.024$, throughput $1.6$, and $1.45$ when $P = 0.9$.

</details>

<details>
<summary><strong>Q2.</strong> What is private and what is shared in a multi-core CPU?</summary>

- Private: registers, ALU, usually L1.
- Shared: L2 or L3, bus, main memory (one address space).

</details>

<details>
<summary><strong>Q3.</strong> What does SMT add?</summary>

- Two hardware threads on one core with separate registers and programme counters.
- They share the front end, execution units and L1; when A stalls, B uses the units.

</details>

<details>
<summary><strong>Q4.</strong> Describe the path of one access.</summary>

- L1I or L1D answers if the line is present; on a miss L2 supplies it and refills L1.
- On an L2 miss the request goes to L3 (the LLC), then RAM.

</details>

<details>
<summary><strong>Q5.</strong> Temporal against spatial locality?</summary>

- Temporal: reuse of the same word soon.
- Spatial: use of neighbours of a word soon; lines of 64 bytes exploit it.

</details>

<details>
<summary><strong>Q6.</strong> EMAT for $H = 0.95$, 1 ns and 100 ns?</summary>

- $0.95 + 0.05 \times 100 = 5.95$ ns; general form $100 - 99H$.

</details>

<details>
<summary><strong>Q7.</strong> EMAT with an L2 ($T_{L1} = 1$, $T_{L2} = 4$, $m_1 = 0.05$, $m_2 = 0.2$)?</summary>

- $1 + 0.05(4 + 0.2 \times 100) = 2.2$ ns; without the L2, 6 ns.

</details>

<details>
<summary><strong>Q8.</strong> Row walk against column walk misses for $n = 4096$?</summary>

- $n^2/16 = 1.05$ million lines against $n^2 = 16.8$ million: 16 times.

</details>

<details>
<summary><strong>Q9.</strong> Peak bandwidth of 12 channels of DDR5-4800?</summary>

- $4800 \times 10^6 \times 8 = 38.4$ GB/s per channel; $\times 12 = 460.8$ GB/s.

</details>

<details>
<summary><strong>Q10.</strong> Speedup bound of a memory-bound kernel?</summary>

- $S \le \min(N, B_{\text{mem}}/B_{\text{core}})$.
- With 460.8 and 20 GB/s: about 23 cores.

</details>

<details>
<summary><strong>Q11.</strong> Ring against mesh hop counts?</summary>

- Ring about $N/4$, mesh about $2\sqrt{N}/3$; for $N = 64$: 16 against 5.33.

</details>

<details>
<summary><strong>Q12.</strong> What is false sharing and its fix?</summary>

- Different variables in one 64-byte line invalidate each other under MESI (Modified, Exclusive, Shared, Invalid).
- Pad each counter to its own line, or accumulate locally and write once.

</details>

<details>
<summary><strong>Q13.</strong> Process against thread?</summary>

- A process has its own memory; threads of one process share it.
- Thread creation and switching are cheaper; failure of a thread may take down the process.

</details>

<details>
<summary><strong>Q14.</strong> The thread life cycle?</summary>

- New, Ready, Running, Blocked, Terminated.
- Wake returns to Ready, never straight to Running.

</details>

<details>
<summary><strong>Q15.</strong> Core share and switching efficiency?</summary>

- Share $= \min(1, C/T)$; efficiency $\eta = q/(q + s)$, 99.5% for 1 ms and 5 microseconds.

</details>

<details>
<summary><strong>Q16.</strong> Pipeline cycles and speedup for $n$ instructions, $k$ stages?</summary>

- $(k + n - 1)$ cycles against $n k$; $S = nk/(k + n - 1)$.
- $n = k = 5$: 9 against 25, speedup 2.8.

</details>

<details>
<summary><strong>Q17.</strong> Does pipelining reduce latency?</summary>

- No: latency rose from 5 to 5.5 ns; throughput rose 4.5 times (one result every 1.1 ns).
- With 20% branches, 5% mispredicted and a 15-cycle penalty, CPI is 1.15.

</details>

<details>
<summary><strong>Q18.</strong> SIMD lanes and instruction count?</summary>

- $L = $ register width over element width; 256 bits over 32 bits gives 8.
- 1,000 floats need $\lceil 1000/8 \rceil = 125$ instructions.
- SIMD: one instruction, many data, lockstep; MIMD: many instructions, independent cores.

</details>

<details>
<summary><strong>Q19.</strong> Multi-core time with overheads ($T_s = 100$, $P = 0.95$, $N = 16$, 2 s sync, 3 s memory)?</summary>

- Amdahl 10.94 s; actual 15.94 s; speedup 6.3, efficiency 39%.

</details>

<details>
<summary><strong>Q20.</strong> Thread index and block count?</summary>

- $i = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$.
- $\lceil 10^6/256 \rceil = 3907$ blocks of 8 warps.

</details>

<details>
<summary><strong>Q21.</strong> Cost of an even/odd branch in a warp?</summary>

- 20 cycles for 10 of work: 50% efficiency; a warp-uniform condition takes one pass.

</details>

<details>
<summary><strong>Q22.</strong> Naive against tiled global loads?</summary>

- $2n^3$ against $2n^3/T$; $T = 32$ gives 32 times less.

</details>

<details>
<summary><strong>Q23.</strong> Coalescing efficiency and bank conflict degree?</summary>

- $\eta = 1/\min(s, 8)$; conflict degree $d = \gcd(s, 32)$.
- Pad rows to 33 words to remove the 32-way conflict.

</details>

<details>
<summary><strong>Q24.</strong> Warps needed to hide latency and how registers limit them?</summary>

- $W \ge \ell/c = 400/20 = 20$ warps, 31% occupancy.
- $\lfloor 65536/(32 r) \rfloor$: $r = 128$ allows 16, too few.

</details>

<details>
<summary><strong>Q25.</strong> The roofline and the H100 ridge point?</summary>

- $P = \min(F, I B)$ with $I$ in FLOP per byte.
- Ridge $= 67/3.35 = 20$ FLOP per byte.

</details>

<details>
<summary><strong>Q26.</strong> When does a GPU pay off?</summary>

- $T_{\text{GPU}} = D/B_{\text{link}} + W/F_{\text{GPU}}$ against $T_{\text{CPU}} = W/F_{\text{CPU}}$.
- Vector add: CPU 2.6 ms against GPU 48.4 ms; GEMM: GPU 48.6 ms against CPU 220 ms.

</details>

<details>
<summary><strong>Q27.</strong> Training memory per parameter and the 7B case?</summary>

- About 16 bytes per parameter: a 7B model needs 112 GB, more than 80 GB.

</details>

<details>
<summary><strong>Q28.</strong> All-reduce time and the node boundary?</summary>

- $T = 2(N-1)/N \cdot M/B$; 54 ms at 450 GB/s against 490 ms at 50 GB/s for 14 GB over 8 GPUs, 9 times longer.
- As $N$ grows it approaches $2M/B$.

</details>

<details>
<summary><strong>Q29.</strong> GPU utilisation and fragmentation?</summary>

- $U = \sum g_j t_j/(G T)$; 1,100 over 1,536 GPU-hours is 72%.
- 12 free GPUs with 3 per node cannot start an 8-GPU job.

</details>

<details>
<summary><strong>Q30.</strong> What does MIG do?</summary>

- Splits an H100 into up to 7 isolated 1g.10gb instances; a 9 GB model alone would leave 89% of memory idle.

</details>

## Where to go next

- Next: [Session 4 prerequisites](/docs/bits/ml-system-optimization/session-4/before-you-start).
- Chapters: [Multi-core CPUs](/docs/bits/ml-system-optimization/session-3/multicore-cpus), [Caches and memory](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects), [Threads and pipelines](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd), [GPGPUs](/docs/bits/ml-system-optimization/session-3/gpgpus), [Clusters and scheduling](/docs/bits/ml-system-optimization/session-3/clusters-and-resource-management).
