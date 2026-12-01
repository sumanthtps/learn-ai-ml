---
id: bits-mlso-s1-speedup-amdahl
title: "Speedup, Amdahl's Law and Efficiency"
sidebar_label: "3 · Speedup, Amdahl and efficiency"
sidebar_position: 3
slug: /bits/ml-system-optimization/session-1/speedup-amdahl-efficiency
description: "Why four helpers do not finish four times faster: speedup, Amdahl's Law with worked problems, the maximum speedup, parallel efficiency, and where these ideas show up in everyday systems and in ML systems."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Adding processors speeds up only the part of a job that can be split, so the sequential part sets a ceiling on speedup and drags efficiency down as processors are added.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows class meeting 1 (25 October 2026) and deck 1, from the speedup definition to the end of the deck, plus the end-of-class quiz.
- Previous chapter: [Throughput, latency and Little's Law](/docs/bits/ml-system-optimization/session-1/throughput-and-latency). Next: [Session 2 prerequisites](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Both code blocks were run with Python 3.12.4. Every number in the text matches a printed number or the deck.
- The statement that 64 GPUs at about 7 percent useful matches $P=0.8$ is an addition and is marked.
- The deck gives no measured data from real systems. The two real-world pictures are illustrations of where each metric matters, not benchmarks.
:::

:::tip Before you start
- You should know throughput and latency: see [Throughput, latency and Little's Law](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).
- You should be comfortable with fractions such as $0.8/4=0.2$. General background.
- Reading time: about 40 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - Compute speedup from two timings and say what $S<N$ means.
  - Use Amdahl's Law to find the speedup and the new run time.
  - Find the maximum speedup from the sequential fraction.
  - Compute efficiency and explain why it falls as processors are added.
:::

## In 30 seconds

- Everyday example: preparing a meal. Chopping can be shared between four people. The oven takes 20 minutes however many people help.
- Analogy: a queue at a toll gate. More lanes help until everyone must pass one narrow bridge afterwards.
- The part that can be shared is the parallel part. The part that cannot is the sequential part.
- Speedup is how many times faster the job gets. Efficiency is how well each processor is used.
- The sequential part sets a ceiling on speedup, and the ceiling is lower than most people expect.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Speedup, $S$ | Serial time divided by parallel time | 100 s to 30 s gives 3.33 |
| Ideal speedup | The speedup equal to the number of processors | 4 processors, ideal 4 |
| Overhead | Time lost to communication, synchronisation or imbalance | Waiting for the slowest worker |
| Parallel fraction, $P$ | Share of the work that can run in parallel | $P=0.8$ |
| Sequential fraction, $1-P$ | Share that must run on one processor | 0.2 |
| Amdahl's Law | Speedup limit for a program with a sequential part | $S=1/((1-P)+P/N)$ |
| Maximum speedup, $S_{\max}$ | Limit as $N$ grows without bound | $1/(1-P)$ |
| Efficiency, $E$ | Speedup divided by processors | 62.5 percent |
| Superlinear speedup | Speedup greater than $N$ | Rare, from cache effects |

## Why four helpers do not finish four times faster

<Infographic src="/img/bits-mlso/s1-amdahl-chop-oven-curves.png" alt="Left: a cooking job done alone takes 100 minutes, chopping 80 minutes plus oven 20 minutes. With 4 people sharing the work it takes 40 minutes, chop 20 plus oven 20. Chopping splits across people (the parallel part), the oven still takes 20 minutes however many people help (the sequential part). Speedup is 100 over 40 which is 2.5 times, not 4 times. Right: speedup against number of processors from 0 to 60 for P of 0.5, 0.8, 0.9 and 0.95 with maximum speedups of 2, 5, 10 and 20 times, and a dashed ideal line S equals N. Every curve flattens, so the sequential part sets the ceiling." caption="Left: the oven bar does not shrink. Right: every curve bends away from the dashed ideal line and flattens at its ceiling." />

- Cooking alone takes 100 minutes: chopping 80 and oven 20.
- Four people share the chopping, which falls to 20 minutes. The oven still takes 20.
- The total is 40 minutes. The speedup is $100/40=2.5$, not 4.
- Chopping splits across people. That is the parallel part.
- The oven takes 20 minutes however many people help. That is the sequential part.
- The right-hand curves show the same effect for every $P$. They all flatten, and the sequential part sets the ceiling.

## Speedup

- Speedup measures how much faster a parallel system runs compared with serial execution.

$$
S=\frac{T_{\text{serial}}}{T_{\text{parallel}}}
$$

- In words: the time on one processor divided by the time on $N$ processors.
- $T_{\text{serial}}$ is the execution time on one processor.
- $T_{\text{parallel}}$ is the execution time on $N$ processors.
- **Worked example:**
  1. Single-core time: $T_{\text{serial}}=100$ s.
  2. Four-core time: $T_{\text{parallel}}=30$ s.
  3. $S=100/30=3.33$.
  4. The system is 3.33 times faster using 4 processors.
  5. The ideal speedup for 4 processors would be $S_{\text{ideal}}=4$.
  6. Since $3.33<4$, the system has some overhead.
- Overhead is communication, synchronisation or imbalance.
  - Communication: processors waiting to send or receive data.
  - Synchronisation: processors waiting for each other at a checkpoint.
  - Imbalance: some processors get more work than others.
- The key rule is $S\le N$:
  - If $S=N$: perfect linear speedup.
  - If $S<N$: parallel overhead exists.
  - If $S>N$: superlinear speedup. It is rare, and it comes from cache effects (the split data fits in fast memory that the whole job did not).
- **In words:** speedup tells you how many processors' worth of work you actually got.
- **Failure case:** speedup is only meaningful against the best serial version. Compared with a slow serial baseline, any parallel code looks good.

:::note Correction
A speedup quoted as "5 seconds" is a unit slip. Speedup has no unit. It is a ratio of two times.
:::

## Amdahl's Law

- Amdahl's Law predicts the maximum theoretical speedup of a program when only part of it can be parallelised.
- Assumptions:
  - $P$ is the fraction of the program that can run in parallel.
  - $1-P$ is the fraction that must run sequentially.
  - $N$ is the number of processors.

### The parallel run time

- The total serial time is $T_{\text{serial}}$.
- The sequential portion takes $(1-P)\,T_{\text{serial}}$.
- The parallel portion is divided among $N$ processors and takes:

$$
\frac{P\,T_{\text{serial}}}{N}
$$

- In words: the shareable work is cut into $N$ equal slices and one slice per processor runs at the same time.
- So the total parallel time is:

$$
T_{\text{parallel}}=T_{\text{serial}}\left[(1-P)+\frac{P}{N}\right]
$$

- In words: the sequential part in full, plus the parallel part divided by $N$.

### The speedup

$$
S(N)=\frac{T_{\text{serial}}}{T_{\text{parallel}}}=\frac{1}{(1-P)+\dfrac{P}{N}}
$$

- In words: $T_{\text{serial}}$ cancels, so the speedup depends only on $P$ and $N$.
- The sequential part must always run on a single processor. Adding processors cannot reduce it.
- The parallel part is divided over $N$ processors, so its time falls as $N$ grows.
- Even with $N\to\infty$ the speedup is limited by the sequential fraction.

$$
S_{\max}=\frac{1}{1-P}
$$

- In words: with endless processors the parallel part vanishes and only the sequential part remains.
- **Worked example ($P=0.9$):** $S_{\max}=1/(1-0.9)=1/0.1=10$. Even with unlimited processors, the speedup cannot exceed 10.

### Worked problem 1: $P=0.8$, $N=4$

1. Parallel fraction $P=0.8$, sequential fraction $1-P=0.2$, processors $N=4$.
2. Apply the law: $S(4)=\dfrac{1}{0.2+\frac{0.8}{4}}$.
3. $\dfrac{0.8}{4}=0.2$, so $S(4)=\dfrac{1}{0.2+0.2}$.
4. $S(4)=\dfrac{1}{0.4}=2.5$.
5. Four processors give only $2.5\times$, not $4\times$.

- Why:
  - The 20 percent sequential portion still runs on one processor.
  - Only the 80 percent portion benefits from the parallel run.
  - The sequential part becomes the limiting factor.

**The same problem in seconds**

1. Total serial time is 100 s.
2. Sequential part, 20 percent: 20 s.
3. Parallel part, 80 percent: 80 s.
4. With 4 processors the parallel time is $80/4=20$ s.
5. Total parallel time: $20+20=40$ s.
6. Speedup: $100/40=2.5$.

- **In words:** adding processors improves the performance, but the gain is bounded by the part that cannot be parallelised.

### Worked problem 2: video rendering

1. A video rendering task takes 200 minutes on one processor.
2. 70 percent of the work (frame rendering) can be parallelised, so $P=0.7$.
3. 30 percent (final encoding and synchronisation) is sequential, so $1-P=0.3$.
4. There are $N=8$ processors.
5. Apply the law: $S(8)=\dfrac{1}{0.3+\frac{0.7}{8}}$.
6. $\dfrac{0.7}{8}=0.0875$, so $S(8)=\dfrac{1}{0.3+0.0875}=\dfrac{1}{0.3875}$.
7. $S(8)\approx2.58$.
8. The new execution time is the original time divided by the speedup:

$$
T_{\text{parallel}}=\frac{200}{2.58}\approx77.5\ \text{minutes}
$$

- In words: 200 minutes of work now takes about 77.5 minutes.
- Why not $8\times$?
  - The 70 percent rendering part is divided across the 8 cores.
  - The 30 percent encoding part still runs sequentially. It is not cut by 8.
  - The sequential time is $0.3\times200=60$ minutes, and no number of added processors reduces it.
- In real systems like video rendering, frame processing scales well. The final merge and encoding limit the total speedup.
- This is exactly what Amdahl's Law predicts.
- So even powerful HPC clusters are bounded by their sequential bottleneck.

## Maximum speedup

- Start from the law:

$$
S(N)=\frac{1}{(1-P)+\dfrac{P}{N}}
$$

- To find the maximum possible speedup, take the limit as the number of processors becomes very large:

$$
\lim_{N\to\infty}S(N)
$$

- As $N\to\infty$, the term $P/N\to0$.
- The speedup formula becomes:

$$
S_{\max}=\frac{1}{1-P}
$$

- In words: with infinite processors, the parallel part takes no time at all, and the sequential part is all that is left.
- **Worked example ($P=0.8$, serial time 100 s):**
  1. Parallel part: 80 s. Sequential part: 20 s.
  2. With infinite processors, the parallel part becomes about 0 s.
  3. The sequential part remains 20 s, so the total time is about 20 s.
  4. Speedup: $100/20=5$.
- Even with unlimited processors, the run time cannot fall below 20 seconds, because that portion cannot be parallelised.
- **Failure case:** the law assumes the parallel part splits perfectly and ignores overhead. Real speedup is below the law, never above it.

:::note Correction
The extreme cases are as follows. With $P=0$ nothing can be split and $S(N)=1$ for every $N$. With $P=1$, $1-P=0$, so $S(N)=N$ and there is no ceiling: the speedup is unbounded as $N$ grows. An answer of 0 for either case would not match the formula: a speedup below 1 would mean the program got slower.
:::

## Code you can run: speedup and Amdahl's Law

The next block reproduces the 3.33, the 2.5 and the 2.58 from the worked problems and prints the ceilings from the curve picture.

```python
def speedup(t_serial, t_parallel):
    return t_serial / t_parallel


def amdahl(p, n):
    return 1 / ((1 - p) + p / n)


s = speedup(100, 30)
print("speedup", round(s, 2), "ideal 4, overhead present:", s < 4)
print("12 s to 3 s ->", speedup(12, 3))

print("P=0.8, N=4:", amdahl(0.8, 4))
t_serial = 100
seq = round((1 - 0.8) * t_serial, 6)
par = round(0.8 * t_serial, 6)
t_par = seq + par / 4
print("sequential", seq, "parallel", par, "total", t_par, "speedup", t_serial / t_par)

denominator = round(0.3 + 0.7 / 8, 4)
s8 = amdahl(0.7, 8)
print("render: denominator", denominator, "S(8) =", round(s8, 4))
print("new time", round(200 / s8, 2), "min; also 200 x denominator =", round(200 * denominator, 2), "; serial floor", round(0.3 * 200, 2))

for p in [0.5, 0.8, 0.9, 0.95]:
    print("P", p, "S_max", round(1 / (1 - p), 2), "S(4)", round(amdahl(p, 4), 3), "S(64)", round(amdahl(p, 64), 3), "S(10^9)", round(amdahl(p, 10**9), 3))
print("P=0, N=8:", amdahl(0, 8), " P=1, N=8:", amdahl(1, 8))
```

Output:

```text
speedup 3.33 ideal 4, overhead present: True
12 s to 3 s -> 4.0
P=0.8, N=4: 2.5
sequential 20.0 parallel 80.0 total 40.0 speedup 2.5
render: denominator 0.3875 S(8) = 2.5806
new time 77.5 min; also 200 x denominator = 77.5 ; serial floor 60.0
P 0.5 S_max 2.0 S(4) 1.6 S(64) 1.969 S(10^9) 2.0
P 0.8 S_max 5.0 S(4) 2.5 S(64) 4.706 S(10^9) 5.0
P 0.9 S_max 10.0 S(4) 3.077 S(64) 8.767 S(10^9) 10.0
P 0.95 S_max 20.0 S(4) 3.478 S(64) 15.422 S(10^9) 20.0
P=0, N=8: 1.0 P=1, N=8: 8.0
```

**Reading the output**

- 100 s over 30 s gives 3.33. That is below 4, so overhead exists.
- 12 s over 3 s gives exactly 4. That is the quiz case.
- $P=0.8$, $N=4$ gives 2.5 through the formula and through the seconds route (20 s + 20 s = 40 s).
- The rendering job gives $S(8)=2.5806$ and 77.5 minutes. The serial floor is 60 minutes.
- At 64 processors, $P=0.8$ reaches only 4.706 of its ceiling of 5. $P=0.95$ reaches 15.42 of 20.
- At $N=10^9$ every row reaches its ceiling: 2, 5, 10 and 20, matching the picture labels.
- The last line confirms $P=0$ gives 1 and $P=1$ gives $N$, as in the Correction note.

**Line by line**

- `amdahl(p, n)` is the whole law. Everything else is arithmetic around it.
- `round(..., 6)` removes a floating-point artefact, so the sequential part prints as 20.0 and not 19.999999999999996.
- `amdahl(p, 10**9)` stands in for the limit $N\to\infty$.

## Efficiency

- Efficiency measures how well the processors are used during parallel execution.
- A low efficiency means the processors are mostly idle or wasted, and the job should be reworked.

$$
E(N)=\frac{S(N)}{N}
$$

- In words: the speedup you got, divided by the speedup you would get if every processor were used fully.
- $S(N)$ is the speedup with $N$ processors. $N$ is the number of processors.
- It tells us what fraction of each processor's capacity is effectively used.
- The core-metrics view says the same thing: $\text{Efficiency}=\text{Speedup}/p$, with $p$ processors.

### Efficiency from Amdahl's Law

- Do not take the limit this time. Keep $N$ finite.
- We know $S(N)=\dfrac{1}{(1-P)+P/N}$.
- Substitute into the efficiency:

$$
E(N)=\frac{1}{N\left[(1-P)+\dfrac{P}{N}\right]}
$$

- Multiply $N$ through. The $N$ in front cancels the $N$ under $P$:

$$
E(N)=\frac{1}{N(1-P)+P}
$$

- In words: the denominator is the sequential fraction multiplied by $N$, plus the parallel fraction.

### Worked problem 3: efficiency for $P=0.8$, $N=4$

1. Given $P=0.8$ and $N=4$.
2. The speedup calculated before is $S(4)=2.5$.
3. $E(4)=2.5/4=0.625$.
4. So $E(4)=62.5$ percent.
5. Check with the closed form: $E(4)=\dfrac{1}{4(0.2)+0.8}=\dfrac{1}{1.6}=0.625$.

- Although 4 processors are used, the system achieves only $2.5\times$ speedup.
- Each processor is effectively used 62.5 percent of the time.
- The remaining 37.5 percent is wasted because of the sequential part $(1-P)$ of the code.

:::note Correction
The deck's own line reads $E(4)=2.54/4$ at one point. The speedup is 2.5, so the value is $2.5/4=0.625$.
:::

### Why efficiency is below 1

- The sequential fraction (here $1-P=0.2$) cannot be parallelised.
- Adding processors does not speed up the sequential tasks, so efficiency drops.
- With more processors, efficiency keeps falling. These are diminishing returns.

### Why efficiency decreases as $N$ increases

- Start from $E(N)=\dfrac{1}{N(1-P)+P}$.
- As $N$ increases, the term $N(1-P)$ increases.
- The denominator increases.
- Since efficiency is 1 divided by that number, efficiency decreases.
- The only exception is $P\to1$: the program is almost fully parallelisable, so the term $N(1-P)$ stays small.
- If $P=1$, the denominator is 1 and the efficiency stays at 1 for every $N$.
- If $P\ne1$ and the denominator grows, the efficiency falls.

## Code you can run: efficiency as processors grow

The next block prints speedup and efficiency for rising $N$, checks the closed form, and finds where efficiency reaches 50 percent.

```python
def amdahl(p, n):
    return 1 / ((1 - p) + p / n)


def efficiency(p, n):
    return amdahl(p, n) / n


def efficiency_closed(p, n):
    return 1 / (n * (1 - p) + p)


print("P=0.8, N=4: S", amdahl(0.8, 4), "E", efficiency(0.8, 4), "closed form", efficiency_closed(0.8, 4))
print("wasted share", round(1 - efficiency(0.8, 4), 3))
print("speedup 3 on 4 processors -> E =", 3 / 4 * 100, "%")
print("N, S(N), E(N) for P = 0.8")
for n in [1, 2, 4, 8, 16, 64, 1024]:
    print(n, round(amdahl(0.8, n), 3), round(efficiency(0.8, n), 4))
print("E(N) for P = 1:", [efficiency(1.0, n) for n in [1, 4, 64]])
print("E(N) for P = 0.99:", [round(efficiency(0.99, n), 3) for n in [1, 4, 64, 1024]])
target = 0.5
n = 1
while round(efficiency(0.8, n), 6) > target:
    n += 1
print("first N where E reaches 50% for P=0.8:", n, "E there", round(efficiency(0.8, n), 4))
```

Output:

```text
P=0.8, N=4: S 2.5 E 0.625 closed form 0.625
wasted share 0.375
speedup 3 on 4 processors -> E = 75.0 %
N, S(N), E(N) for P = 0.8
1 1.0 1.0
2 1.667 0.8333
4 2.5 0.625
8 3.333 0.4167
16 4.0 0.25
64 4.706 0.0735
1024 4.981 0.0049
E(N) for P = 1: [1.0, 1.0, 1.0]
E(N) for P = 0.99: [1.0, 0.971, 0.613, 0.089]
first N where E reaches 50% for P=0.8: 6 E there 0.5
```

**Reading the output**

- At $N=4$ the efficiency is 0.625 by both routes. The wasted share is 0.375.
- A speedup of 3 on 4 processors gives 75 percent. That is a quiz case.
- For $P=0.8$ the speedup climbs 1, 1.667, 2.5, 3.333, 4, 4.706, 4.981, never past 5. The efficiency falls 1, 0.83, 0.625, 0.42, 0.25, 0.07, 0.005.
- With 64 processors each one is about 7.35 percent useful. With 1024 it is about 0.49 percent.
- Efficiency reaches 50 percent at $N=6$. Hand check: $1/(6\times0.2+0.8)=1/2=0.5$.
- For $P=1$ the efficiency stays at 1.
- A program that is 99 percent parallel keeps 97 percent efficiency on 4 processors, 61 percent on 64 and only 9 percent on 1024. A tiny sequential share still wins in the end.

**Line by line**

- `efficiency_closed` is the simplified formula $1/(N(1-P)+P)$. It matches `efficiency` to the printed digits, which confirms the algebra.
- `round(..., 6) > target` guards the loop against floating-point noise at exactly 0.5.

:::note Added for this site
The 7.35 percent at $N=64$ for $P=0.8$ is the same size as the "64 GPUs that are each only 7 percent useful" in the ML-systems illustration below. The illustration does not state its $P$, so treat this as a matching number, not as the source of that figure.
:::

## Where these ideas run every day

- These ideas are behind ML models, regression techniques and evaluation, latency and throughput, time complexity, and the queueing models.
- They are in use in everyday life too.

<Infographic src="/img/bits-mlso/s1-everyday-uses.png" alt="Six cards. UPI payments: latency plus throughput, fraud checks must finish before the payment confirms, in milliseconds, while millions of payments arrive every hour across the country. Train ticket booking rush: queueing (Little's Law), when a booking window opens requests arrive far faster than they can be served, utilisation hits about 100 percent and waiting time shoots up. Live cricket streaming: throughput plus scaling out, viewer numbers spike during a big match and platforms add servers so total throughput grows with the crowd instead of crashing. Web search and maps: latency, results must appear almost instantly and every stage of the request has a strict time budget. Food delivery ETAs: time complexity, matching orders to nearby riders and estimating arrival times must be recomputed constantly so the algorithm has to scale with the city. Self-driving and driver assist: hard latency deadlines, detecting a pedestrian a fraction of a second late is a failure, not a slowdown." caption="Each card names the metric in its coloured tag. Match the tag to the chapter it came from." />

- UPI payments:
  - Latency and throughput both matter. A fraud check must finish before the payment confirms, in milliseconds.
  - Millions of payments arrive every hour across the country.
  - The question is how fast a transaction goes from one point to the next.
- Train ticket booking rush: the queueing mechanism of Little's Law applies.
  - When a booking window opens, requests arrive far faster than they can be served.
  - Utilisation hits about 100 percent and the waiting time shoots up.
- Live cricket streaming is mostly about throughput.
  - What is the output, and how fast do we get the relay?
  - Viewer numbers spike during a big match. Platforms add servers so total throughput grows with the crowd instead of crashing.
- Web search and maps are about latency.
  - Results must appear almost instantly.
  - Even small delays make users search less, so every stage of the request has a strict time budget.
  - GPS asks how much time it takes to get from one point to another.
- Food delivery is about time complexity.
  - Matching orders to nearby riders and estimating arrival times must be recomputed constantly.
  - The algorithm has to scale with the city.
- Self-driving and driver-assist vehicles have a hard latency deadline.
  - Detecting a pedestrian a fraction of a second late is a failure, not a slowdown.
  - Latency is a safety limit, not just a comfort target.

### Inside ML systems

<Infographic src="/img/bits-mlso/s1-ml-system-uses.png" alt="Six cards. Chatbots and LLM serving: throughput versus latency, servers batch many users' requests together on one GPU, bigger batches serve more users per GPU but each reply can start a little later. Training on many GPUs: Amdahl's Law, thousands of GPUs train one model but data loading, syncing gradients and saving checkpoints are serial steps that cap the speedup. Large models on one GPU: space complexity, if weights plus activations do not fit in GPU memory the job crashes, hence smaller number formats, sharding and memory-saving tricks. Recommendations: time complexity, comparing every user with every item is far too slow at scale, so systems use approximate search that runs in well under O of n squared. Cloud cost of AI: efficiency, paying for 64 GPUs that are each only 7 percent useful wastes money, teams tune N to keep efficiency high, not just speedup. Voice assistants: end-to-end latency, speech to text to model to speech within a second or so, each stage gets a slice of the latency budget." caption="Same six metrics, now on ML work. Find the matching tag in the earlier chapters." />

- LLM chatbots and large language model (LLM) serving: throughput against latency.
  - Servers batch many users' requests together on one GPU.
  - Bigger batches serve more users per GPU, but each reply can start a little later. This is the bus again.
- Training on many GPUs: Amdahl's Law.
  - Thousands of GPUs train one model, but data loading, syncing gradients and saving checkpoints are serial steps.
  - Those serial steps cap the speedup.
- Large models on one GPU: space complexity.
  - A graphics processing unit (GPU) is a processor built to load and work on much more data at once.
  - In a notebook environment such as Google Colab, a GPU helps when you train a model on a large data set. A normal CPU would take far too long.
  - If the weights plus the activations do not fit in GPU memory, the job crashes. Hence smaller number formats, sharding and memory-saving tricks.
- Recommendations: time complexity.
  - Video platforms are recommendation systems.
  - Comparing every user with every item is far too slow at scale, so systems use approximate search that runs in well under $O(n^2)$.
- Cloud cost of AI: efficiency.
  - Paying for 64 GPUs that are each only 7 percent useful wastes money.
  - Teams tune $N$ to keep efficiency high, not just speedup.
- Voice assistants: end-to-end latency.
  - Speech, then text, then model, then speech, all within a second or so.
  - Each stage gets a slice of the latency budget, so every stage is optimised.
- **In words:** the metrics are the same everywhere. Only the system they describe changes.

### Summary of the chapter

- Time complexity compares algorithms and says how their cost grows. Space complexity says how their memory grows.
- Throughput is tasks per unit time. Latency is the time for one task. Little's Law relates them through the load.
- Speedup is the serial time over the parallel time. Amdahl's Law bounds it by the sequential fraction.
- When the efficiency's denominator grows, efficiency falls unless $P\to1$.
- Work the problems yourself, and look for more problems in outside sources too.

## Common mistakes

1. Expecting $N$ processors to give $N$ times the speed.
   - Why it feels right: the ideal formula says so.
   - Do instead: apply $S=1/((1-P)+P/N)$. With $P=0.8$ and $N=4$ the answer is 2.5.
2. Forgetting that the sequential part never shrinks.
   - Why it feels right: "more machines" sounds like it speeds up everything.
   - Do instead: find the sequential time first. In the rendering job it is 60 minutes, and no machine count goes below it.
3. Reading a high speedup as high efficiency.
   - Why it feels right: both come from the same formula.
   - Do instead: always divide by $N$. A speedup of 4.706 on 64 processors is 7.35 percent efficiency.
4. Treating $S_{\max}=1/(1-P)$ as reachable.
   - Why it feels right: it is the answer to the question "how fast at best?"
   - Do instead: read it as a ceiling. At $N=64$ and $P=0.8$ you have 4.706, below 5.
5. Mixing up the extreme cases.
   - Why it feels right: "no parallel part" sounds like "no speedup at all", which people take as 0.
   - Do instead: $P=0$ gives a speedup of 1 (the same as serial), and $P=1$ gives $S=N$.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What does speedup measure?</summary>

- How much faster the improved (parallel) run is compared with the original (sequential) run.
- It is the ratio of the original time to the new time.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A program takes 12 seconds originally and 3 seconds after optimisation. What is the speedup?</summary>

- $12/3=4$.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What does Amdahl's Law explain?</summary>

- The limit on speedup when only one part of a program can be parallelised.
- The sequential part sets the ceiling.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> According to Amdahl's Law, what is the maximum speedup when the parallelisable fraction is $P=1$?</summary>

- The formula $S_{\max}=1/(1-P)$ has a zero denominator, so there is no ceiling. The speedup is $N$ for $N$ processors and grows without bound.
- It is not 0. A speedup of 0 would mean the program never finishes.
- This is a reading of the formula (see the Correction note above), not a stated fact from the deck.

</details>

<details>
<summary><strong>Q5 (Easy).</strong> What happens to speedup when the sequential portion of a program stays significant?</summary>

- The speedup eventually hits a limit.
- Adding processors beyond that point gains almost nothing.

</details>

<details>
<summary><strong>Q6 (Easy).</strong> In Amdahl's Law, what does $P$ represent?</summary>

- The fraction of the program that can be parallelised.

</details>

<details>
<summary><strong>Q7 (Easy).</strong> How is parallel efficiency commonly calculated?</summary>

- Speedup divided by the number of processors.
- $E=S/N$.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> A parallel system achieves a speedup of 3 on 4 processors. What is its parallel efficiency?</summary>

- $E=3/4=0.75$, which is 75 percent after multiplying by 100.
- The factor of 100 only converts the fraction into a percentage.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> Why might adding more processors fail to produce a proportional speedup?</summary>

- Communication, synchronisation and imbalance add overhead.
- A serial part of the program cannot be split.
- With 100 s going to 30 s on 4 processors, the speedup of 3.33 is below the ideal 4.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> With $P=0.8$ and $N=4$, find the speedup and the efficiency.</summary>

- $S=1/(0.2+0.8/4)=1/0.4=2.5$.
- $E=2.5/4=0.625$, which is 62.5 percent.
- The remaining 37.5 percent is wasted because of the sequential 20 percent.

</details>

<details>
<summary><strong>Q11 (Medium).</strong> A 200-minute render has $P=0.7$ and 8 processors. What is the new run time, and why not 25 minutes?</summary>

- $S(8)=1/(0.3+0.0875)=2.58$, so the time is $200/2.58\approx77.5$ minutes.
- 25 minutes would need an $8\times$ speedup. The 60 minutes of sequential encoding cannot be divided.

</details>

<details>
<summary><strong>Q12 (Stretch).</strong> For $P=0.8$, at what $N$ does the efficiency first fall to 50 percent?</summary>

- Solve $1/(N(0.2)+0.8)=0.5$. Then $0.2N+0.8=2$, so $N=6$.
- The code run printed 6 as well.

</details>

<details>
<summary><strong>Q13 (Stretch).</strong> Why does efficiency fall as $N$ grows, and when does it not?</summary>

- $E(N)=1/(N(1-P)+P)$. The term $N(1-P)$ grows with $N$, so the denominator grows and $E$ falls.
- It does not fall when $P=1$, because then $1-P=0$ and the denominator stays at 1.

</details>

## Go deeper

- Amdahl's Law and its limit are standard results in any parallel computing text. The numbers here come from the deck and from the runs above. No web page was opened for this chapter.
- Related earlier chapter: [Throughput, latency and Little's Law](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).

## Check yourself

- I can compute speedup from two timings and say what $S<N$ means.
- I can use Amdahl's Law to find the speedup and the new run time.
- I can find $S_{\max}$ from the sequential fraction and explain why it is a ceiling.
- I can derive $E(N)=1/(N(1-P)+P)$ from the speedup formula.
- I can explain why efficiency falls as processors are added.
- I can match each everyday or ML example to the metric that matters most for it.

## Where to go next

- Next session: [Session 2 prerequisites](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Related: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
