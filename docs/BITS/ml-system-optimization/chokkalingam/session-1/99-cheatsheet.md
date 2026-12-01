---
id: bits-mlso-s1-cheatsheet
title: "Session 1 Cheatsheet: Metrics, Complexity, Amdahl's Law"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/ml-system-optimization/session-1/cheatsheet
description: "One-page formulas and definitions for Session 1, followed by 29 quick questions and answers covering complexity, throughput, latency, Little's Law, speedup, Amdahl's Law and efficiency."
tags: [bits, ml-system-optimization]
---

**In one line.** Every formula, rule and worked number of Session 1 on one page, then 29 quick questions to test recall.

:::note Source and status
- Summarises class meeting 1 (25 October 2026) and deck 1, as written up in the three chapters of this session.
- Numbers are the ones printed by the chapter code (Python 3.12.4) or given in the deck. Nothing here was run separately.
:::

## Formulas and definitions

| Topic | Formula or rule | In words |
| --- | --- | --- |
| Big O, $O$ | $T(n)\le c\,f(n)$ for large $n$ | Upper bound, read as worst case |
| Big Omega, $\Omega$ | $T(n)\ge c\,f(n)$ for large $n$ | Lower bound, read as best case |
| Big Theta, $\Theta$ | $T(n)$ grows exactly like $f(n)$ | Tight bound, read as average case |
| Order of growth | $O(1)<O(\log n)<O(n)<O(n\log n)<O(n^2)<O(2^n)<O(n!)$ | Cheapest to dearest |
| Linear search | best $\Omega(1)$, average $\Theta(n)$, worst $O(n)$ | Walk the array |
| Binary search | $\Omega(1)$, $\Theta(\log n)$, $O(\log n)$, sorted input | Halve the range |
| Merge sort | $T(n)=2T(n/2)+O(n)=O(n\log n)$ | Two halves plus a merge |
| Bubble sort | $\Omega(n)$, $\Theta(n^2)$, $O(n^2)$ | Nested passes |
| Space | $S(n)=S_{\text{input}}+S_{\text{auxiliary}}+S_{\text{stack}}$ | Add the three memories |
| Space sum | $S(n)=O(n+k+d)=O(n)$ when $k$ is constant and $d\le n$ | Keep the dominant term |
| Throughput | tasks completed / total time | Work per second |
| Parallel throughput | $N\times$ single-core throughput | Ideal scaling |
| Latency | finish time - start time | Time for one task |
| Little's Law | $L=\lambda W$, so $W=L/\lambda$ | Load = rate times time in system |
| M/M/1 latency | $W=1/(\mu-\lambda)$ | Blows up as $\lambda\to\mu$ |
| Speedup | $S=T_{\text{serial}}/T_{\text{parallel}}$, $S\le N$ | How many times faster |
| Parallel time | $T_{\text{par}}=T_{\text{ser}}[(1-P)+P/N]$ | Sequential in full, parallel divided |
| Amdahl's Law | $S(N)=1/((1-P)+P/N)$ | Speedup from $P$ and $N$ |
| Maximum speedup | $S_{\max}=1/(1-P)$ | Ceiling as $N\to\infty$ |
| Efficiency | $E=S/N=1/(N(1-P)+P)$ | Speedup per processor |

Key numbers to remember:

- Sort $10^6$ items at $10^9$ operations per second: merge sort about 0.02 s, bubble sort about 17 minutes.
- $n\times n$ float32 matrix at $n=100{,}000$: 40 GB, over a 16 GB limit.
- Car and bus: batch 1 gives 10 ms and 100 per second, batch 32 gives 40 ms and 800 per second.
- $P=0.8$, $N=4$: speedup 2.5, efficiency 62.5 percent, ceiling 5.
- $P=0.7$, $N=8$, 200 minutes: speedup 2.58, new time 77.5 minutes, floor 60 minutes.

## Quick questions and answers

<details>
<summary><strong>Q1.</strong> What does time complexity measure?</summary>

- How the execution time grows with the input size $n$.
- It does not depend on the hardware, only on the structure of the algorithm.

</details>

<details>
<summary><strong>Q2.</strong> What do $O$, $\Omega$ and $\Theta$ stand for?</summary>

- $O$: upper bound, used for the worst case.
- $\Omega$: lower bound, used for the best case.
- $\Theta$: tight bound, used for the average case.

</details>

<details>
<summary><strong>Q3.</strong> Are the three symbols the same as the three cases?</summary>

- No. Cases are different inputs. Symbols are bounds on a growth rate.
- Each case can be bounded with any symbol. The pairing is a reading aid.

</details>

<details>
<summary><strong>Q4.</strong> Order $O(n^2)$, $O(1)$, $O(n\log n)$, $O(\log n)$, $O(n)$ from cheapest to dearest.</summary>

- $O(1)$, $O(\log n)$, $O(n)$, $O(n\log n)$, $O(n^2)$.

</details>

<details>
<summary><strong>Q5.</strong> What is the time of linear search in the best, average and worst case?</summary>

- Best $\Omega(1)$ (target first), average $\Theta(n)$, worst $O(n)$.

</details>

<details>
<summary><strong>Q6.</strong> What does binary search need, and what does it cost?</summary>

- A sorted array.
- $O(\log n)$ in the worst case. For $n=4096$ the run printed 13 looks.

</details>

<details>
<summary><strong>Q7.</strong> What is the time of merge sort and why?</summary>

- $O(n\log n)$.
- $T(n)=2T(n/2)+O(n)$ and the Master theorem. Each of the $\log_2 n$ levels costs about $n$.

</details>

<details>
<summary><strong>Q8.</strong> What is the time of reading an array element by its index?</summary>

- $O(1)$. No search is needed.

</details>

<details>
<summary><strong>Q9.</strong> What is the time of two nested loops over $n$ items?</summary>

- $O(n^2)$.

</details>

<details>
<summary><strong>Q10.</strong> Which is faster for $10^6$ items, a 10 times faster CPU running bubble sort or merge sort on the old CPU?</summary>

- Merge sort. About 0.02 s against about 1.7 minutes.

</details>

<details>
<summary><strong>Q11.</strong> What are the three parts of space complexity?</summary>

- Input space, auxiliary space and recursion stack.

</details>

<details>
<summary><strong>Q12.</strong> What is the space of linear search, merge sort, in-place quicksort and matrix multiplication?</summary>

- $O(1)$, $O(n)$, $O(\log n)$ on average, and $O(n^2)$.

</details>

<details>
<summary><strong>Q13.</strong> Why do we write $S(n)=O(n)$ and not $O(n+k+d)$?</summary>

- $n$ grows fastest and dominates. With $n=10^6$, $k=5$, $d=20$ the input is 99.9975 percent of the total.

</details>

<details>
<summary><strong>Q14.</strong> What happens when data does not fit in memory?</summary>

- The job does not run slowly. It crashes with an out-of-memory error.
- This is why ML systems use batching, sparse formats and in-place algorithms.

</details>

<details>
<summary><strong>Q15.</strong> Define throughput and give the sequential example.</summary>

- Tasks completed per unit time.
- 100 tasks at 0.25 s each take 25 s, so 4 tasks per second.

</details>

<details>
<summary><strong>Q16.</strong> Define latency.</summary>

- Time to complete one task from start to finish.
- Task A from 0 s to 2 s and task B from 1 s to 3 s both have a latency of 2 s.

</details>

<details>
<summary><strong>Q17.</strong> Why does a bus have higher throughput and higher latency than a car?</summary>

- It waits to fill, so each person waits longer, but it carries many people per trip.
- Batching in model serving is the same: 8 times the throughput and 4 times the latency in the picture.

</details>

<details>
<summary><strong>Q18.</strong> State Little's Law and solve L = 20, arrival rate 5 per second.</summary>

- $L=\lambda W$, so $W=L/\lambda$.
- $W=20/5=4$ seconds.

</details>

<details>
<summary><strong>Q19.</strong> Which three quantities does Little's Law relate?</summary>

- Concurrency (load in the system), throughput (arrival rate) and response time.

</details>

<details>
<summary><strong>Q20.</strong> What does M/M/1 say about latency near full utilisation?</summary>

- $W=1/(\mu-\lambda)$.
- With $\mu=10$: 1 s at $\lambda=9$ and 10 s at $\lambda=9.9$. As $\lambda\to\mu$ the latency goes to infinity.

</details>

<details>
<summary><strong>Q21.</strong> Does more throughput mean lower latency?</summary>

- No. With fixed resources a higher arrival rate builds a queue and raises the latency.

</details>

<details>
<summary><strong>Q22.</strong> Define speedup and give the 100 s to 30 s example.</summary>

- $S=T_{\text{serial}}/T_{\text{parallel}}$.
- $100/30=3.33$, below the ideal 4, so overhead exists.

</details>

<details>
<summary><strong>Q23.</strong> What do $S=N$, $S<N$ and $S>N$ mean?</summary>

- Perfect linear speedup, parallel overhead, and superlinear speedup (rare, from cache effects).

</details>

<details>
<summary><strong>Q24.</strong> State Amdahl's Law and the meaning of $P$.</summary>

- $S(N)=1/((1-P)+P/N)$.
- $P$ is the fraction that can run in parallel. $1-P$ must run sequentially.

</details>

<details>
<summary><strong>Q25.</strong> Solve $P=0.8$, $N=4$.</summary>

- $S=1/(0.2+0.2)=2.5$.
- In seconds: $20+80/4=40$ s, and $100/40=2.5$.

</details>

<details>
<summary><strong>Q26.</strong> What is the maximum speedup and what does $P=0.9$ give?</summary>

- $S_{\max}=1/(1-P)$.
- $P=0.9$ gives 10. $P=0.8$ gives 5.

</details>

<details>
<summary><strong>Q27.</strong> Why is the 200-minute render at $P=0.7$, $N=8$ not 25 minutes?</summary>

- The 60 minutes of sequential encoding cannot be divided.
- The speedup is 2.58 and the time is 77.5 minutes.

</details>

<details>
<summary><strong>Q28.</strong> Define efficiency, and compute it for a speedup of 3 on 4 processors.</summary>

- $E=S/N$.
- $3/4=0.75$, which is 75 percent.

</details>

<details>
<summary><strong>Q29.</strong> Why does efficiency fall as $N$ grows, and when does it not?</summary>

- $E=1/(N(1-P)+P)$ and the term $N(1-P)$ grows.
- It stays at 1 only when $P=1$.

</details>

## Where to go next

- Start of the next session: [Session 2 prerequisites](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Review the chapters: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity), [Throughput and latency](/docs/bits/ml-system-optimization/session-1/throughput-and-latency), [Speedup, Amdahl and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
