---
id: bits-mlsom-num-foundations
title: "Foundations numericals: metrics, Amdahl, overhead, DLP, TLP and ASP"
sidebar_label: "2 · Foundations (Sessions 1 and 2)"
sidebar_position: 2
slug: /bits/mlso-madhusudhanan/numericals/foundations
description: "All numerical examples from the Session 1 and Session 2 decks of ML System Optimization (complexity, throughput, latency, Little's law, speedup, Amdahl, efficiency, overhead and best N, data-level, task-level and algorithm-specific parallelism), solved step by step, with practice problems and answers."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** Seven topics, one formula family each: count the work, divide what can be divided, and add what cannot.

:::tip Before you start

- [Complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency).
- [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
- [Paradigms, overhead and the best N](/docs/bits/mlso-madhusudhanan/session-2/paradigms-overhead).
- Reading time: about 60 minutes. After this page you can:
  - solve every Session 1 and 2 deck numerical from a blank page;
  - find the best processor count when overhead grows with N;
  - schedule tasks with LPT and bound the result.

:::

:::note Source and status
- Problems are the worked examples of `MLSO_Session_1.pptx` and `MLSO_Session_2.pptx`, rewritten as full exam-style questions. Each heading names the slide title it comes from.
- Solutions and practice problems are written for this site. Every number was recomputed with Python 3.9.6 and numpy 1.26.4 on 11 December 2026.
- Marks and chance are estimates from two papers; see [the exam guide](/docs/bits/mlso-madhusudhanan/numericals/exam-guide).
:::

## In 30 seconds

- Speed questions in this course reduce to one picture: a bar of work split into a part that divides by N and a part that does not.
- Like a restaurant kitchen: more cooks chop faster, but there is one oven (the serial part) and the cooks have to talk (overhead).
- Amdahl prices the oven. The overhead model prices the talking. LPT decides which cook gets which dish.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Speedup $S$ | Serial time over parallel time | $100/30 = 3.33$ |
| Efficiency $E$ | Speedup per processor | $2.5/4 = 62.5\%$ |
| Parallel fraction $P$ | Share of work that can be split | 0.8 |
| Overhead | Time spent only because work was split | 2 ms per extra GPU |
| Makespan | Finish time of the busiest processor | 7 h |
| LPT | Longest task first, to the least-loaded processor | 4, 4, 3, 3, 2 on 3 GPUs |
| Work $W$, span $D$ | Total cost, and the longest dependent chain | 24 and 14 |

## The idea in plain words

- Write the time as serial part + parallel part / N + overhead.
- Speedup is always $T_{serial} / T_{parallel}$, whatever the model.

### Worked example, step by step

1. $T_{serial} = 100$ s with $P = 0.8$: serial part 20 s, parallel part 80 s.
2. On 4 processors: $20 + 80/4 = 40$ s.
3. $S = 100/40 = 2.5$; $E = 2.5/4 = 62.5\%$.

$$
S(N) = \frac{1}{(1-P) + P/N}, \qquad E(N) = \frac{S(N)}{N}
$$

- In words: the serial share never shrinks, so it caps the speedup at $1/(1-P)$.

## Topic 1: Complexity and operation counts

**Marks if asked:** 2. **Chance:** mid-sem 60%, compre 20% (EC-2 Q5a).

### Problem 1.1 (Time complexity: the algorithm matters more than the hardware)

> For $n = 10^6$, estimate the operations of linear search ($O(n)$), binary search ($O(\log n)$), merge sort ($O(n \log n)$) and bubble sort ($O(n^2)$). Which matters more, the algorithm or a 10× faster machine?

**Solution.**

1. Linear: $10^6$. Binary: $\log_2 10^6 = 19.9 \approx 20$.
2. Merge sort: $10^6 \times 19.9 = 1.99 \times 10^7$. Bubble sort: $10^{12}$.
3. Bubble over merge: about $5 \times 10^4$ times more work. A 10× faster machine cannot close a $5 \times 10^4$ gap. The algorithm matters more.

### Problem 1.2 (Space complexity)

> An algorithm uses k = 5 scalar variables, an input of n = 1 000 elements and a recursion depth d = 10. Give S(n) and its Big-O.

**Solution.**

1. $S(n) = O(n + k + d) = 1\,000 + 5 + 10 = 1\,015$ units.
2. k is constant and $d \le n$, so $S(n) = O(n)$.

## Topic 2: Throughput, latency and Little's law

**Marks if asked:** 4 to 6. **Chance:** mid-sem 70%, compre 25% (EC-2 Q2).

### Problem 2.1 (Throughput)

> A CPU processes 1 task every 0.25 s. Find the time for 100 tasks and the throughput. What is the ideal throughput on 8 cores?

**Solution.**

1. Time: $100 \times 0.25 = 25$ s. Throughput: $100/25 = 4$ tasks/s.
2. Ideal 8 cores: $8 \times 4 = 32$ tasks/s.

### Problem 2.2 (Latency)

> Task A starts at 0 s and finishes at 2 s. Task B starts at 1 s and finishes at 3 s. Find each latency and the throughput over the 3 s window.

**Solution.**

1. Latency = finish − start: A = 2 s, B = 2 s.
2. Throughput: 2 tasks in 3 s = 0.67 tasks/s. Overlap raised throughput; latency stayed 2 s.

### Problem 2.3 (Relationship between throughput and latency: Little's law and M/M/1)

> A service receives λ = 200 requests/s and each request spends W = 50 ms in the system. How many requests are in the system? If one server serves μ = 250 requests/s (M/M/1), find W and see what happens as λ approaches μ.

**Solution.**

1. $L = \lambda W = 200 \times 0.05 = 10$ requests.
2. M/M/1: $W = 1/(\mu - \lambda) = 1/50 = 20$ ms.
3. At $\lambda = 240$: $W = 1/10 = 100$ ms. At $\lambda = 249$: 1 000 ms. Latency explodes near saturation.

$$
L = \lambda W, \qquad W_{M/M/1} = \frac{1}{\mu - \lambda}
$$

- In words: more arrivals or longer stays mean more items waiting; near full load the wait grows without bound.

## Topic 3: Speedup, Amdahl, efficiency and Gustafson

**Marks if asked:** 2 to 4. **Chance:** mid-sem 75%, compre 60% (EC-3 Q3c).

### Problem 3.1 (Speedup)

> Single-core time is 100 s; 4-core time is 30 s. Find S and say what it shows.

**Solution.** $S = 100/30 = 3.33 < 4$: there is overhead (communication, synchronisation, imbalance).

### Problem 3.2 (Amdahl's Law: P = 0.8, N = 4)

> P = 0.8, N = 4, total serial time 100 s. Find the parallel time, the speedup and the efficiency.

**Solution.**

1. Serial 20 s; parallel $80/4 = 20$ s; total 40 s.
2. $S = 100/40 = 2.5$. $E = 2.5/4 = 62.5\%$.

:::note Correction
- The deck's efficiency line reads "E(4) = 2.54 / 4". The speedup is 2.5, so $E(4) = 2.5/4 = 0.625$.
:::

### Problem 3.3 (Amdahl's Law: video rendering)

> A video rendering task takes 200 minutes on a single processor. 70% (frame rendering) can be parallelised; 30% (final encoding and synchronisation) is sequential. With N = 8 processors, find the speedup and the new time. Why not 8×?

**Solution.**

1. $S = 1/(0.3 + 0.7/8) = 1/0.3875 = 2.58$.
2. New time: $200/2.58 = 77.5$ min ($60 + 140/8 = 60 + 17.5$).
3. The 60 minutes of encoding cannot shrink; it is 77% of the new time.

### Problem 3.4 (Maximum Speedup)

> Find $S_{max}$ for P = 0.9 and for P = 0.8 (serial time 100 s).

**Solution.** $S_{max} = 1/(1-P)$: P = 0.9 gives 10; P = 0.8 gives $100/20 = 5$.

### Problem 3.5 (Weak Scaling: Gustafson, Session 4 deck)

> P = 0.95, N = 64. Find the scaled speedup and compare with Amdahl's limit.

**Solution.**

1. $S = (1-P) + P N = 0.05 + 0.95 \times 64 = 60.85$.
2. Amdahl for a fixed problem caps at $1/0.05 = 20$. Growing the problem with N is what lets 64 nodes pay off.

## Topic 4: Overhead model and the best number of processors

**Marks if asked:** 3 to 5. **Chance:** mid-sem 35%, compre 15%.

### Problem 4.1 (Parallelization: Splitting Work Across N Processors; Why More Processors Can Make It Slower; Finding the Best Number of Processors)

> One training step on 1 GPU takes 300 ms: 285 ms parallelisable compute and 15 ms sequential host work. The gradient all-reduce costs 2 ms per extra GPU. (a) Find T and S for N = 3. (b) Find the change from 3 to 4 and from 12 to 13 GPUs. (c) Find the optimal N and the best speedup.

**Solution.**

1. Model: $T(N) = 15 + 285/N + 2(N-1)$ ms.
2. (a) $T(3) = 15 + 95 + 4 = 114$ ms; $S = 300/114 = 2.63$.
3. (b) $T(3) - T(4) = 21.75$ ms saved. $T(13) - T(12) = +0.17$ ms: adding the 13th GPU slows the step.
4. (c) $dT/dN = -285/N^2 + 2 = 0$ gives $N^* = \sqrt{142.5} = 11.94$.
5. Integers: $T(11) = 60.91$, $T(12) = 60.75$ ms. Best N = 12, $S = 300/60.75 = 4.94$.

$$
N^* = \sqrt{\frac{P\,T_{serial}}{c}}
$$

- In words: the best count grows only with the square root of the splittable work.

## Topic 5: Data-level parallelism and reductions

**Marks if asked:** 2 to 4. **Chance:** mid-sem 60%, compre 25% (EC-2 Q5b).

### Problem 5.1 (DLP: How Much Faster Does It Get?)

> (a) n = 10⁶ elements, $t_{op}$ = 1 ns, N = 4: find $T_{serial}$, $T_{parallel}$, S. (b) n = 10, N = 4: find S and E.

**Solution.**

1. (a) $T_{serial} = 1$ ms; $T_{parallel} = 0.25$ ms; $S = 4$.
2. (b) The largest share is $\lceil 10/4 \rceil = 3$ elements, so $T = 3 t_{op}$, $S = 10/3 = 3.33$, $E = 83.3\%$.

### Problem 5.2 (DLP at Its Limit: One Processor per Element)

> Each element moves b = 12 bytes; memory bandwidth B = 1 TB/s; $t_{op}$ = 1 ns. Find the speedup ceiling.

**Solution.** $S \le B\,t_{op}/b = 10^{12} \times 10^{-9} / 12 = 83.3$, for any N.

### Problem 5.3 (Summing n Numbers in Parallel)

> Sum n numbers on N processors (N a power of two): local sums then a tree. (a) n = 16, N = 4. (b) n = 1 024 with N = 4, 64, 1 024.

**Solution.**

1. $T_{parallel} = (n/N - 1) + \log_2 N$ additions; serial $n - 1$.
2. (a) $(4 - 1) + 2 = 5$ against 15: $S = 3$, $E = 75\%$.
3. (b) N = 4: $1023/257 = 3.98$, 99.5%. N = 64: $1023/21 = 48.7$, 76.1%. N = 1 024: $1023/10 = 102.3$, 10.0%.

## Topic 6: Task-level parallelism, load balance and scheduling

**Marks if asked:** 3 to 5. **Chance:** mid-sem 45%, compre 30%.

### Problem 6.1 (TLP: Serial Adds, Parallel Takes the Max; The Cost of Coordination)

> Three jobs: evaluation 5 s, export 3 s, upload 2 s, one per processor. Find S. Then add 1 s overhead. Then: a 1 ms job split into 1 000 tasks with 0.01 ms creation cost each.

**Solution.**

1. $T_{serial} = 10$ s, $T_{parallel} = \max = 5$ s, $S = 2$.
2. With overhead: $10/6 = 1.67$.
3. Granularity: $1\,000 \times 0.01 = 10$ ms of overhead for 1 ms of work: too fine.

### Problem 6.2 (Load Balance: When One GPU Gets More Work)

> 300 samples split 150/100/50 over 3 GPUs at 1 ms/sample. Find LBR, idle share and efficiency.

**Solution.** Mean 100 ms, max 150 ms: LBR = 1.5. Idle: $50 + 100 = 150$ of 450 GPU-ms = 33%. $E = 1/1.5 = 0.67$.

### Problem 6.3 (Scheduling More Tasks Than Processors; How Good Can a Schedule Be?)

> Trials of 4, 4, 3, 3, 2 h on 3 GPUs. Find the round-robin and LPT makespans, the lower bound and the greedy upper bound.

**Solution.**

1. Round-robin: GPU1 = 4 + 3 = 7, GPU2 = 4 + 2 = 6, GPU3 = 3. Makespan 7 h.
2. LPT: loads (6, 4, 6). Makespan 6 h.
3. Lower bound: $\max(16/3, 4) = 5.33$ h. Greedy bound: $16/3 + 4 = 9.33$ h.

## Topic 7: Algorithm-specific parallelism, work and span

**Marks if asked:** 2 to 4. **Chance:** mid-sem 35%, compre 20%.

### Problem 7.1 (Parallel Merge Sort, Step by Step; Why Merge Sort Speeds Up Only by O(log n))

> Sorting k elements costs $k \log_2 k$. n = 8 on 2 processors, merge on one. Find S. Then find S with unlimited processors for n = 2²⁰.

**Solution.**

1. $T_{serial} = 8 \times 3 = 24$. $T_2 = 4 \times 2 + 8 = 16$. $S = 1.5$.
2. Unlimited: $T_\infty < 2n$, so $S \approx (n \log_2 n)/(2n) = 20/2 = 10$.

### Problem 7.2 (Work, Span and Parallelism)

> Merge sort, n = 2²⁰, p = 4: use Brent's bound. Then the n = 8 DAG: find W, D and W/D.

**Solution.**

1. $W = 20n$, $D \approx 2n$: $T_4 \le 20n/4 + 2n = 7n$, so $S \ge 20/7 = 2.86$.
2. n = 8: $W = 3 \times 8 = 24$, $D = 2 + 4 + 8 = 14$, $W/D = 1.71$.

$$
\max\!\left(\frac{W}{p}, D\right) \le T_p \le \frac{W}{p} + D
$$

- In words: you can never beat the work shared out or the longest chain, and a greedy scheduler gets within their sum.

### Problem 7.3 (Strassen's Algorithm and Parallelism; The Complexity Advantage)

> For n = 1 024 (10 levels), how many fewer scalar multiplications does Strassen need than the 8-product method?

**Solution.** $(7/8)^{10} = 0.263$, about 3.8× fewer. Check: $n^3 = 1.07 \times 10^9$, $n^{2.81} = 2.8 \times 10^8$.

## Code you can run

This script recomputes every deck number on this page.

```python
import math
import numpy as np

amd = lambda P, N: 1 / ((1 - P) + P / N)
print("1.1", round(1e6 * math.log2(1e6)), round(1e12 / (1e6 * math.log2(1e6))))
print("2.3", 200 * 0.05, 1 / (250 - 200), 1 / (250 - 240), 1 / (250 - 249))
print("3.2", amd(0.8, 4), amd(0.8, 4) / 4)
print("3.3", round(amd(0.7, 8), 3), round(200 / amd(0.7, 8), 1))
print("3.5", 0.05 + 0.95 * 64)

T = lambda N: 15 + 285 / N + 2 * (N - 1)
best = min(range(1, 60), key=T)
print("4.1", T(3), round(300 / T(3), 2), T(3) - T(4), round(T(13) - T(12), 2), round(math.sqrt(142.5), 2), best, round(T(best), 2), round(300 / T(best), 2))

print("5.1", 10 / math.ceil(10 / 4), round(10 / 3 / 4, 3), 1e12 * 1e-9 / 12)
for n, N in ((16, 4), (1024, 4), (1024, 64), (1024, 1024)):
    s = (n - 1) / (n / N - 1 + math.log2(N))
    print("5.3", n, N, round(s, 2), round(s / N * 100, 1))

def schedule(tasks, P, lpt):
    loads = np.zeros(P)
    order = sorted(tasks, reverse=True) if lpt else tasks
    for i, t in enumerate(order):
        j = int(np.argmin(loads)) if lpt else i % P
        loads[j] += t
    return loads.tolist()

tasks = [4, 4, 3, 3, 2]
print("6.3", schedule(tasks, 3, False), schedule(tasks, 3, True), round(max(sum(tasks) / 3, max(tasks)), 2), round(sum(tasks) / 3 + max(tasks), 2))
print("6.2", 150 / 100, round(150 / 450, 3), round(1 / 1.5, 3))
print("7.1", 8 * 3, 4 * 2 + 8, 24 / 16)
print("7.2", round(20 / 7, 2), 24, 14, round(24 / 14, 2))
print("7.3", round((7 / 8) ** 10, 3), 1024**3, round(1024 ** math.log2(7)))
```

**Reading the output.**

- `4.1 114.0 2.63 21.75 0.17 11.94 12 60.75 4.94`: the whole overhead problem in one line.
- `5.3 1024 64 48.71 76.1`: efficiency falls as the tree share grows.
- `6.3 [7.0, 6.0, 3.0] [6.0, 4.0, 6.0] 5.33 9.33`: round-robin, LPT and the two bounds.
- A different makespan would mean ties were broken differently; LPT gives the next task to the least-loaded processor (the first one on a tie).

**Line by line.**

- `min(range(1, 60), key=T)` searches whole GPU counts, which is how an exam answer checks the calculus.
- `np.argmin(loads)` is "least-loaded processor".

## Common mistakes

- Using $S = N$ when the question gives P. Amdahl applies whenever a serial part is stated.
- Stopping at $N^* = 11.94$. Processors are whole numbers; compare $T(11)$ and $T(12)$.
- Forgetting the tree term in a reduction. Local sums alone give $n/N - 1$; the $\log_2 N$ rounds are the part that grows.
- Round-robin in a different order. Deal tasks in the order given, unless the question says sort.

## Practice questions

:::note Added for this site
- These problems are written for this site, in the style of the past papers.
:::

<details>
<summary><strong>Q1 (Easy).</strong> P = 0.6, N = 10. Find S, E and S_max.</summary>

- $S = 1/(0.4 + 0.06) = 2.17$; $E = 21.7\%$.
- $S_{max} = 1/0.4 = 2.5$: ten processors already reach 87% of the ceiling.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A queue has λ = 50 requests/s and L = 4 requests on average. Find W.</summary>

- $W = L/\lambda = 4/50 = 80$ ms.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> T(N) = 20 + 480/N + 3(N − 1) ms. Find the best integer N and the speedup.</summary>

- $N^* = \sqrt{480/3} = \sqrt{160} = 12.65$.
- $T(12) = 20 + 40 + 33 = 93$ ms; $T(13) = 20 + 36.92 + 36 = 92.92$ ms. Best N = 13.
- $T(1) = 500$ ms, so $S = 500/92.92 = 5.38$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Sum n = 4 096 numbers on N = 16 processors. Find T, S and E in addition steps.</summary>

- $T = (256 - 1) + 4 = 259$; serial $4\,095$.
- $S = 4\,095/259 = 15.81$; $E = 98.8\%$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Tasks 6, 5, 4, 3, 3, 2, 1 on 3 processors. Round-robin (given order) and LPT makespans, and the lower bound.</summary>

- Round-robin: P1 = 6 + 3 + 1 = 10, P2 = 5 + 3 = 8, P3 = 4 + 2 = 6. Makespan 10.
- LPT: 6→P1, 5→P2, 4→P3, 3→P3 (7), 3→P2 (8), 2→P1 (8), 1→P3 (8). Makespan 8.
- Lower bound $\max(24/3, 6) = 8$: LPT is optimal here.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> W = 10⁹ operations, D = 10⁴. Bound T_p for p = 1 000 and p = 10⁶, and state the maximum useful p.</summary>

- p = 1 000: $10^6 \le T \le 10^6 + 10^4$.
- p = 10⁶: $\max(10^3, 10^4) = 10^4 \le T \le 1.1 \times 10^4$: span-bound.
- Useful p up to about $W/D = 10^5$.

</details>

## Go deeper

- G. M. Amdahl, AFIPS 1967, and J. L. Gustafson, CACM 1988, both cited in the decks.
- R. L. Graham, "Bounds on multiprocessing timing anomalies", SIAM J. Appl. Math., 1969 (LPT).

## Check yourself

- I can apply Amdahl, efficiency and the Amdahl limit in under two minutes.
- I can find the best processor count when overhead grows linearly.
- I can compute reduction-tree time and efficiency.
- I can schedule tasks by round-robin and LPT and quote the bounds.

## Where to go next

- Next: [Hardware numericals](/docs/bits/mlso-madhusudhanan/numericals/hardware).
- Related: [Past-paper numericals](/docs/bits/mlso-madhusudhanan/numericals/past-papers).
