---
id: bits-mlsom-s2-cheatsheet
title: "Session Cheatsheet: Metrics, Amdahl, Overhead and Data-Level Parallelism"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/mlso-madhusudhanan/session-2/cheatsheet
description: "One-page formulas and definitions for complexity, throughput, latency, Amdahl's law, the overhead model, data-level parallelism and the slide topics, with quick questions and answers."
tags: [bits, ml-system-optimization]
---

**In one line.** Every formula of this session in one table, then 33 quick questions with short answers.

:::note Source and status
- Class of Prof. Madhusudhanan B, 1 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Summarises the chapters of that class and the deck slides after the class stopped (task-level parallelism, algorithm-specific parallelism, Strassen, comparison). Decks: Ses-1 2.pptx and Ses-2 2.pptx by Praveenkumar Gopagoni.
- The numbers are the ones printed in the chapters' code blocks. The questions are written for this site.
- The recording contained no quiz and no polls, so there is no class quiz section.
:::

## Formulas and definitions

| Topic | Formula or rule | In words |
| --- | --- | --- |
| Time complexity | $O$ worst, $\Omega$ best, $\Theta$ tight | How time grows with $n$ |
| Space complexity | $S(n) = O(n + k + d)$ | Input plus scalars plus recursion stack |
| Throughput | tasks / time | $N$ times single core in the ideal |
| Latency | $T_{\text{finish}} - T_{\text{start}}$ | Time of one task |
| Little's law | $L = \lambda W$ | Tasks in system equal arrival rate times time |
| M/M/1 | $W = 1/(\mu - \lambda)$ | Waiting explodes near full load |
| Speedup | $S = T_{\text{serial}}/T_{\text{parallel}}$ | How many times faster |
| Efficiency | $E = S/N$ | Share of hardware used |
| Amdahl | $S = 1/((1-P) + P/N)$, max $1/(1-P)$ | Serial part sets a ceiling |
| Overhead model | $T = (1-P)T_s + PT_s/N + c(N-1)$ | Fixed, shrinking and growing parts |
| Best $N$ | $N^* = \sqrt{P T_s / c}$ | Check both neighbouring integers |
| DLP | $S = n/\lceil n/N \rceil$; $S \le \min(N, B t_{\text{op}}/b)$ | Busiest worker and memory decide |
| Parallel sum | $S = (n-1)/(n/N - 1 + \log_2 N)$ | Local sums plus a tree |
| TLP | $S = \sum t_i / \max t_i$; $\text{LBR} = \max t_i / \bar t$ | Longest task is the floor |
| Greedy schedule | $T \le \sum t_i/p + \max t_i \le 2T_{\text{OPT}}$ | LPT is within 4/3 |
| Work and span | $W/p \le T_p \le W/p + D$ | Speedup at most $W/D$ |
| Split and combine | $S \le T_{\text{serial}}/T_{\text{combine}}$ | Combine step is the ceiling |
| Strassen | $T(n) = 7T(n/2) + O(n^2) = O(n^{2.81})$ | One fewer product per level |

## Quick questions

<details>
<summary><strong>Q1 (Easy).</strong> What does Big O describe?</summary>

- The worst-case growth of time with input size $n$, independent of hardware.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Give Omega, Theta and Big O for linear search.</summary>

- $\Omega(1)$, $\Theta(n)$ and $O(n)$.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Binary search costs?</summary>

- $O(\log n)$; at most 11 steps for 1,024 sorted numbers.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> Bubble sort 10 elements take 5 s. How long for 30?</summary>

- $O(n^2)$: $5 \times 9 = 45$ s.

</details>

<details>
<summary><strong>Q5 (Easy).</strong> One million items: merge sort against bubble sort at $10^9$ operations per second?</summary>

- About 0.02 s against about 17 minutes (1,000 s); a 10 times faster CPU gives 0.002 s and 1.7 minutes.

</details>

<details>
<summary><strong>Q6 (Easy).</strong> Records double. How does training time change?</summary>

- Linear cost doubles it, $n \log n$ about 2.1 times, quadratic 4 times.

</details>

<details>
<summary><strong>Q7 (Easy).</strong> What is $S(n)$ for space?</summary>

- $S_{\text{input}} + S_{\text{auxiliary}} + S_{\text{stack}} = O(n + k + d)$; keep the dominant term.

</details>

<details>
<summary><strong>Q8 (Easy).</strong> An $n \times n$ matrix of 4-byte numbers at $n = 100{,}000$?</summary>

- 40 GB, over a 16 GB limit, so the job crashes instead of running slowly.

</details>

<details>
<summary><strong>Q9 (Easy).</strong> Throughput of 0.25 s tasks, 100 tasks?</summary>

- $100/25 = 4$ tasks per second.

</details>

<details>
<summary><strong>Q10 (Easy).</strong> Latency of a task starting at 1 s and finishing at 3 s?</summary>

- $3 - 1 = 2$ s.

</details>

<details>
<summary><strong>Q11 (Medium).</strong> Batch of 1 takes 10 ms, batch of 32 takes 40 ms. Compare.</summary>

- Throughput 100 to 800 per second (8 times); latency 10 to 40 ms (4 times).

</details>

<details>
<summary><strong>Q12 (Medium).</strong> State Little's law.</summary>

- $L = \lambda W$; so $W = L/\lambda$. 10 per second times 2 s gives $L = 20$.

</details>

<details>
<summary><strong>Q13 (Medium).</strong> M/M/1 latency?</summary>

- $W = 1/(\mu - \lambda)$; it goes to infinity as $\lambda \to \mu$.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> $\mu = 10$. $W$ at $\lambda = 9$ and 9.9?</summary>

- 1 s and 10 s.

</details>

<details>
<summary><strong>Q15 (Medium).</strong> Define speedup and efficiency.</summary>

- $S = T_{\text{serial}}/T_{\text{parallel}}$ and $E = S/N$.

</details>

<details>
<summary><strong>Q16 (Medium).</strong> What do $S < N$, $S = N$ and $S > N$ mean?</summary>

- Overhead exists; perfect linear speedup; super-linear (rare, cache effects).

</details>

<details>
<summary><strong>Q17 (Medium).</strong> Amdahl's law?</summary>

- $S = 1/((1-P) + P/N)$; maximum $1/(1-P)$.

</details>

<details>
<summary><strong>Q18 (Medium).</strong> $P = 0.8$, $N = 4$?</summary>

- $S = 2.5$, $E = 62.5$ per cent; limit 5.

</details>

<details>
<summary><strong>Q19 (Medium).</strong> Video render 200 min, $P = 0.7$, $N = 8$?</summary>

- $S = 2.58$, time 77.5 min, floor 60 min.

</details>

<details>
<summary><strong>Q20 (Medium).</strong> Efficiency formula in terms of $P$?</summary>

- $E = 1/(N(1-P) + P)$; it falls as $N$ grows.

</details>

<details>
<summary><strong>Q21 (Medium).</strong> Name the three paradigms and a fourth skill.</summary>

- Data-level, task-level, algorithm-specific; choosing a paradigm.

</details>

<details>
<summary><strong>Q22 (Medium).</strong> Why is boosting hard to parallelize?</summary>

- The second pass needs the first pass's error, so $P$ is near 0.

</details>

<details>
<summary><strong>Q23 (Medium).</strong> Write the time with overhead.</summary>

- $T = (1-P)T_s + P T_s/N + T_{\text{overhead}}$.

</details>

<details>
<summary><strong>Q24 (Medium).</strong> Training step $T(N) = 15 + 285/N + 2(N-1)$: best $N$?</summary>

- $N^* = \sqrt{285/2} = 11.9$, so 12, $T = 60.75$ ms, $S = 4.94$.

</details>

<details>
<summary><strong>Q25 (Medium).</strong> Four times the parallel work: how does $N^*$ change?</summary>

- It doubles, because $N^* \propto \sqrt{P T_s}$.

</details>

<details>
<summary><strong>Q26 (Medium).</strong> DLP speedup with equal shares?</summary>

- $S = N$; with $n$ not divisible, $S = n/\lceil n/N \rceil$ (3.33 for $n = 10$, $N = 4$).

</details>

<details>
<summary><strong>Q27 (Stretch).</strong> DLP memory ceiling?</summary>

- $S \le \min(N, B t_{\text{op}}/b)$; 83.3 for 12 bytes, 1 TB/s and 1 ns.

</details>

<details>
<summary><strong>Q28 (Stretch).</strong> Parallel sum of $n$ numbers on $N$ workers?</summary>

- $S = (n-1)/(n/N - 1 + \log_2 N)$; 3.98, 48.7 and 102.3 at $N = 4, 64, 1024$ for $n = 1024$.

</details>

<details>
<summary><strong>Q29 (Stretch).</strong> TLP speedup and the load balance ratio?</summary>

- $S = \sum t_i/\max t_i \le m$; $\text{LBR} = \max t_i/\bar t$, $E = 1/\text{LBR}$.

</details>

<details>
<summary><strong>Q30 (Stretch).</strong> Round-robin against LPT on 4, 4, 3, 3, 2 over 3 GPUs?</summary>

- 7 h against 6 h; lower bound 5.33 h.

</details>

<details>
<summary><strong>Q31 (Stretch).</strong> Merge sort with a sequential merge, $n = 8$, two processors?</summary>

- 24 steps against 16, $S = 1.5$; with unlimited processors $S = \log_2 n / 2$.

</details>

<details>
<summary><strong>Q32 (Stretch).</strong> State the work and span bounds.</summary>

- $T_p \ge W/p$, $T_p \ge D$, $T_p \le W/p + D$; speedup at most $W/D$.

</details>

<details>
<summary><strong>Q33 (Stretch).</strong> How many products does Strassen use and what exponent?</summary>

- 7 instead of 8; $n^{\log_2 7} \approx n^{2.81}$.

</details>

## Where to go next

- Start of the chapters: [Why performance matters](/docs/bits/mlso-madhusudhanan/session-2/complexity).
- Next session: [Session 3 before you start](/docs/bits/mlso-madhusudhanan/session-3/before-you-start).
