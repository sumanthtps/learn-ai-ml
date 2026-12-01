---
id: bits-mlso-s2-cheatsheet
title: "Cheatsheet: parallelization paradigms"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/ml-system-optimization/session-2/cheatsheet
description: "One-page formulas and definitions for data-level, task-level and algorithm-specific parallelism, the overhead model and work and span, with 28 quick questions and answers."
tags: [bits, ml-system-optimization]
---

**In one line.** Every formula and rule of Session 2 on one page, then 28 quick questions.

:::note Source and status
- Summarises the class meeting of 1 November 2026 and deck 2.
- Numbers are the assumed values of the worked examples, not measurements.
:::

## Formulas and definitions

| Topic | Formula or rule | In words |
| --- | --- | --- |
| Speedup, efficiency | $S = T_{\text{serial}}/T_{\text{parallel}}$, $E = S/N$ | How many times faster; share of hardware used |
| Overhead model | $T_{\text{parallel}} = (1-P)T_{\text{serial}} + PT_{\text{serial}}/N + T_{\text{overhead}}$ | Sequential, shrinking and coordination parts |
| Training step | $T(N) = 15 + 285/N + 2(N-1)$ ms | N = 3 gives 114 ms, $S \approx 2.6$ |
| Effect of one more GPU | $\Delta T = 2 - 285/(N(N+1))$ | Helps while $N(N+1) < 142.5$, up to $N = 11$ |
| Best N | $N^* = \sqrt{P\,T_{\text{serial}}/c}$ | $\sqrt{142.5} \approx 11.9$, best integer 12, $T = 60.75$ ms, $S \approx 4.9$ |
| Scaling of $N^*$ | $N^* \propto \sqrt{\text{work}}$ | 4 times the work, 2 times the processors |
| DLP | $C_i = f(A_i, B_i)$, $T_{\text{serial}} = n\,t_{\text{op}}$ | Same operation, independent elements |
| DLP ideal speedup | $S(N) = N$ | Even shares, no overhead |
| DLP uneven | $T = \lceil n/N \rceil t_{\text{op}}$, $S > nN/(n+N)$ | $n=10$, $N=4$: $S = 3.3$, $E = 83\%$ |
| Memory bound | $S \le \min(N, B\,t_{\text{op}}/b)$ | Ceiling 83.3 for 12 bytes, 1 TB/s, 1 ns |
| Parallel sum | $T = (n/N - 1 + \log_2 N)t_{\text{op}}$ | $n=16$, $N=4$: 5 steps, $S = 3$, $E = 75\%$ |
| TLP | $T_{\text{serial}} = \sum t_i$, $T_{\text{parallel}} = \max t_i$ | 5, 3, 2 s: 10 s against 5 s, $S = 2$ |
| Load balance | $\bar t = \frac1m\sum t_i$, $\mathrm{LBR} = \max t_i/\bar t$, $E = 1/\mathrm{LBR}$ | 150/100/50: LBR 1.5, $E = 0.67$ |
| Makespan | $\max_j \sum_{i \in A_j} t_i$ | Busiest processor |
| Schedule bounds | $T_{\text{OPT}} \ge \max(\frac1p\sum t_i, \max t_i)$, greedy $\le 2T_{\text{OPT}}$ | LPT within 4/3 |
| Coordination | $S = \sum t_i/(\max t_i + T_{\text{overhead}})$, $T_{\text{overhead}} = ko$ | 1 s overhead: $S = 1.7$ |
| Merge sort | $T_{\text{serial}} = n\log_2 n$, $T_\infty < 2n$, $S = (\log_2 n)/2$ | $n = 8$: 24 against 16, $S = 1.5$ |
| Work and span | $T_p \ge W/p$, $T_p \ge D$, $T_p \le W/p + D$, $S \le W/D$ | $n = 8$: $W = 24$, $D = 14$ |
| Block matmul | $C_{ij} = \sum_k A_{ik}B_{kj}$ | 8 independent block products |
| Strassen | $T(n) = 7T(n/2) + O(n^2) = \Theta(n^{\log_2 7})$ | Exponent 2.81, 3.8 times fewer at $n = 1024$ |
| Split and combine | $S \le T_{\text{serial}}/T_{\text{combine}}$ | Combine step sets the ceiling |

## Quick questions

<details>
<summary><strong>Q1.</strong> What is the core question of the session?</summary>

- How do we split a computation so that N processors finish it faster than one?

</details>

<details>
<summary><strong>Q2.</strong> What is speedup, with an example?</summary>

- Serial time over parallel time. 100 s on one processor and 25 s on four gives 4.

</details>

<details>
<summary><strong>Q3.</strong> What is efficiency?</summary>

- Speedup divided by N. A speedup of 2 on 4 processors is 50 per cent.

</details>

<details>
<summary><strong>Q4.</strong> What are the three kinds of work in the overhead model?</summary>

- Parallelizable (fraction $P$), sequential ($1-P$) and coordination overhead.

</details>

<details>
<summary><strong>Q5.</strong> When does coordination overhead exist?</summary>

- Only because the work is split. It is zero on one processor and grows with N.

</details>

<details>
<summary><strong>Q6.</strong> What is the 3-GPU step time?</summary>

- $95 + 15 + 4 = 114$ ms, a speedup of about 2.6, not 3.

</details>

<details>
<summary><strong>Q7.</strong> Why did three GPUs not give a speedup of 3?</summary>

- The sequential 15 ms did not shrink and splitting cost 4 ms.

</details>

<details>
<summary><strong>Q8.</strong> When does an extra GPU help in the example?</summary>

- While $N(N+1) < 142.5$, up to $N = 11$. The step from 12 to 13 adds about 0.2 ms.

</details>

<details>
<summary><strong>Q9.</strong> What is the best number of GPUs and why is it not universal?</summary>

- 12, with about 61 ms and $S \approx 4.9$.
- It belongs to the assumed values; latency, bandwidth, message size and topology move it.

</details>

<details>
<summary><strong>Q10.</strong> How do you derive $N^*$?</summary>

- Differentiate $T(N)$, set the derivative to zero, then check the second derivative is positive.
- Result: $N^* = \sqrt{P\,T_{\text{serial}}/c}$.

</details>

<details>
<summary><strong>Q11.</strong> What happens to $N^*$ if the work is four times larger?</summary>

- It only doubles, because of the square root.

</details>

<details>
<summary><strong>Q12.</strong> Define data-level parallelism and give its two conditions.</summary>

- One operation applied independently to many elements.
- Conditions: independence and balanced work.

</details>

<details>
<summary><strong>Q13.</strong> Why are an RNN's time steps not data-parallel?</summary>

- $h_t$ depends on $h_{t-1}$, so the steps form a chain. Matrix products inside a step still are.

</details>

<details>
<summary><strong>Q14.</strong> What is the ideal DLP speedup?</summary>

- $S = N$, independent of $n$ and $t_{\text{op}}$, with equal shares and no overhead.

</details>

<details>
<summary><strong>Q15.</strong> What happens when $n$ is not a multiple of $N$?</summary>

- The largest share sets the time: $\lceil n/N \rceil t_{\text{op}}$. For $n = 10$, $N = 4$: $S = 3.3$ and $E = 83\%$.

</details>

<details>
<summary><strong>Q16.</strong> What caps DLP with one processor per element?</summary>

- Memory bandwidth: $S \le \min(N, B\,t_{\text{op}}/b)$, about 83 in the example.

</details>

<details>
<summary><strong>Q17.</strong> How do you raise a memory-bound ceiling?</summary>

- More bandwidth or higher arithmetic intensity, not more processors.

</details>

<details>
<summary><strong>Q18.</strong> What are the two phases of a parallel sum?</summary>

- Local sums, then a combining tree of $\log_2 N$ rounds.

</details>

<details>
<summary><strong>Q19.</strong> What is the efficiency of summing 1,024 numbers on 1,024 processors?</summary>

- $S = 102.3$, $E = 10\%$, because the tree adds 10 dependent rounds.

</details>

<details>
<summary><strong>Q20.</strong> Serial and parallel time for independent tasks?</summary>

- Serial is the sum of the times; parallel is the maximum.

</details>

<details>
<summary><strong>Q21.</strong> What is the load balance ratio?</summary>

- Slowest time over mean time. It is at least 1, and efficiency is $1/\mathrm{LBR}$.

</details>

<details>
<summary><strong>Q22.</strong> What is makespan, and which rule beats round-robin on 4, 4, 3, 3, 2 hours?</summary>

- Makespan is the busiest processor's finish time.
- LPT gives 6 h; round-robin gives 7 h.

</details>

<details>
<summary><strong>Q23.</strong> What do the schedule bounds say?</summary>

- Optimal time is at least total over $p$ and at least the longest task.
- Any greedy schedule is within 2 times optimal; LPT within 4/3.

</details>

<details>
<summary><strong>Q24.</strong> What is granularity and why does it matter?</summary>

- Task size. Overhead is $k\,o$, so a 1 ms job in 1,000 tasks pays 10 ms.

</details>

<details>
<summary><strong>Q25.</strong> Why does parallel merge sort speed up only by $(\log_2 n)/2$?</summary>

- The merges at each level wait for the level below, and the top merge costs $n$, so $T_\infty < 2n$.

</details>

<details>
<summary><strong>Q26.</strong> Define work, span and parallelism.</summary>

- Work is total cost, span is the longest dependent chain, parallelism is $W/D$.
- Speedup is at most $W/D$.

</details>

<details>
<summary><strong>Q27.</strong> Why does Strassen use 7 products and what does it give?</summary>

- Seven independent products instead of eight, with extra additions.
- Complexity $\Theta(n^{2.81})$ instead of $\Theta(n^3)$.

</details>

<details>
<summary><strong>Q28.</strong> How do you choose between DLP, TLP and ASP?</summary>

- Same operation on many elements: DLP. Several independent tasks: TLP. Recursive or algebraic structure: ASP.
- One training step uses all three.

</details>

## Where to go next

- Back to the chapters: start at [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model).
- Next session: [Session 3 before you start](/docs/bits/ml-system-optimization/session-3/before-you-start).
