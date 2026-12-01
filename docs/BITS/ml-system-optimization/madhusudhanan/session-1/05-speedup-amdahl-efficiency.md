---
id: bits-mlsom-s1-speedup-amdahl
title: "Speedup, Amdahl's Law and Efficiency"
sidebar_label: "5 · Speedup, Amdahl, efficiency (slides)"
sidebar_position: 5
slug: /bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency
description: "Why four helpers do not finish four times faster: speedup, Amdahl's Law with worked problems, maximum speedup, efficiency, and where these metrics matter in everyday and ML systems. From the slides, not yet covered in class."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomAmdahlCeilingLab from '@site/src/components/viz/MlsomAmdahlCeilingLab';

**In one line.** Adding processors speeds up only the part of a job that can be split, so the sequential part sets a ceiling on speedup and drags efficiency down.

:::note Source and status
- Class of Prof. Madhusudhanan B, 25 October 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- From the slides, not yet covered in class: this chapter follows deck slides 30 to 46 of Ses-1 2.pptx, by Praveenkumar Gopagoni. The recording ended during the introduction, but it already named Amdahl's law as a topic of the course.
- Previous: [Time and space complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency). Next: [Session 2 prerequisites](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- See also, other set: [Speedup, Amdahl's Law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- Code run with Python 3.12, standard library only. The lab maths was cross-checked against these printed numbers.
- The deck contains no quiz and the recording contained none, so there is no class quiz section in this session.
:::

:::tip Before you start
- You should know throughput and latency: see [Time and space complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency).
- You should be comfortable with fractions such as $0.8/4=0.2$. General background.
- Reading time: about 40 minutes.
- After this chapter you can:
  - Compute speedup from two timings and say what $S<N$ means.
  - Use Amdahl's Law for the speedup, the new run time and the ceiling.
  - Compute efficiency and say why it falls as processors are added.
:::

## In 30 seconds

- Everyday example: cooking. Four people share the chopping, but the oven still takes 20 minutes.
- Analogy: a toll gate with many lanes followed by one narrow bridge.
- The shareable part is the parallel part. The rest is the sequential part.
- Speedup tells how many times faster. Efficiency tells how well each processor is used.
- The sequential part sets the ceiling.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Speedup $S$ | Serial time divided by parallel time | 100 s to 30 s gives 3.33 |
| Overhead | Time lost to communication, synchronisation or imbalance | Waiting for the slowest worker |
| Parallel fraction $P$ | Share of work that can run in parallel | 0.8 |
| Sequential fraction $1-P$ | Share that must run on one processor | 0.2 |
| Amdahl's Law | Speedup limit when only part is parallel | $1/((1-P)+P/N)$ |
| Maximum speedup | Limit as $N\to\infty$ | $1/(1-P)$ |
| Efficiency $E$ | Speedup divided by processors | 62.5 percent |
| Superlinear speedup | Speedup above $N$ | Rare, from cache effects |

## Why four helpers do not finish four times faster

<Infographic src="/img/bits-mlso-m/s1-deck-30-amdahl-chop-oven-curves.png" alt="Left: alone the job takes 100 minutes, chopping 80 plus oven 20. With 4 people sharing it takes 40 minutes, chop 20 plus oven 20. Chopping splits across people, the oven takes 20 minutes however many help. Speedup is 100 over 40, 2.5 times, not 4 times. Right: speedup against the number of processors up to 60 for P of 0.5, 0.8, 0.9 and 0.95, flattening at maxima of 2, 5, 10 and 20 times, with a dashed ideal line S equals N." caption="Left: the oven bar does not shrink. Right: every curve flattens below the dashed ideal line." />

- Alone: chopping 80 minutes plus oven 20 minutes, total 100.
- With four people the chopping falls to 20, the oven stays 20, total 40.
- Speedup is $100/40=2.5$, not 4.
- Every curve on the right flattens: the sequential part sets the ceiling.

## Speedup

- Speedup measures how much faster a parallel system performs compared with serial execution.

$$
S=\frac{T_{\text{serial}}}{T_{\text{parallel}}}
$$

- In words: the time on one processor divided by the time on $N$ processors.
- Example: single-core time 100 s and 4-core time 30 s give $S=100/30=3.33$.
- The system is 3.33 times faster using 4 processors. The ideal for 4 processors would be 4.
- Since $3.33<4$, the system has some overhead: communication, synchronisation and imbalance.
- Important insight: $S\le N$.
  - If $S=N$: perfect linear speedup.
  - If $S<N$: parallel overhead exists.
  - If $S>N$: superlinear speedup, rare, due to cache effects.

## Amdahl's Law

- Amdahl's Law predicts the maximum theoretical speedup of a program when only part of it can be parallelised.
- Assumptions: $P$ is the parallel fraction, $1-P$ the sequential fraction, $N$ the number of processors.
- The sequential portion takes $(1-P)\,T_{\text{serial}}$.
- The parallel portion, divided among $N$ processors, takes $P\,T_{\text{serial}}/N$.

$$
T_{\text{parallel}}=T_{\text{serial}}\left[(1-P)+\frac PN\right]
$$

- In words: the sequential part in full plus the parallel part divided by $N$.

$$
S(N)=\frac{1}{(1-P)+\dfrac PN}
$$

- In words: $T_{\text{serial}}$ cancels, so only $P$ and $N$ matter.
- The sequential part always runs on one processor and cannot shrink by adding processors.
- The parallel part is split over $N$ processors, so its time falls as $N$ rises.
- Even with $N\to\infty$, the sequential fraction limits the speedup.
- Example: $P=0.9$ gives $S_{\max}=1/0.1=10$. Unlimited processors cannot beat 10.

### Worked problem 1: $P=0.8$, $N=4$

1. $S(4)=\dfrac{1}{0.2+\frac{0.8}{4}}$.
2. $\dfrac{0.8}{4}=0.2$, so $S(4)=\dfrac{1}{0.2+0.2}=\dfrac1{0.4}=2.5$.
3. Four processors give only $2.5\times$, not $4\times$.
4. Why: the 20 percent sequential portion still runs on one processor, and only the 80 percent portion benefits.

**In seconds:**

1. Total serial time 100 s: sequential 20 s, parallel 80 s.
2. Parallel time with 4 processors: $80/4=20$ s.
3. Total: $20+20=40$ s. Speedup $100/40=2.5$.

- In words: more processors help, but only up to what the non-parallel part allows.

### Worked problem 2: video rendering

1. A render takes 200 minutes on one processor. Frame rendering is 70 percent parallel: $P=0.7$.
2. Final encoding and synchronisation are 30 percent sequential: $1-P=0.3$. $N=8$.
3. $S(8)=\dfrac{1}{0.3+\frac{0.7}{8}}=\dfrac{1}{0.3+0.0875}=\dfrac1{0.3875}\approx2.58$.
4. New time: $200/2.58\approx77.5$ minutes.
5. Why not $8\times$: the rendering is divided across 8 cores, the 30 percent encoding is not.
6. Sequential time: $0.3\times200=60$ minutes. Adding processors cannot reduce it.
- In real systems, frame processing scales well while the final merge and encoding limit the total.
- Even powerful HPC clusters are bounded by their sequential bottleneck.

## Maximum speedup

- Start from $S(N)=\dfrac{1}{(1-P)+P/N}$ and let the number of processors become very large.
- As $N\to\infty$, the term $P/N\to0$.

$$
S_{\max}=\frac{1}{1-P}
$$

- In words: with endless processors the parallel part takes no time and only the sequential part is left.
- Example: serial time 100 s, $P=0.8$. Parallel part 80 s, sequential part 20 s.
- With infinite processors the parallel part is about 0 s, the total is about 20 s and the speedup is $100/20=5$.
- The run time cannot go below 20 s.

## Code you can run: Amdahl numbers

The block reproduces 3.33, 2.5, the render case, the ceiling and the efficiency table.

```python
def s(p, n):
    return 1 / ((1 - p) + p / n)

print("100 s / 30 s:", round(100 / 30, 2))
print("P=0.8 N=4:", s(0.8, 4), "E", s(0.8, 4) / 4)
print("P=0.9 Smax", 1 / (1 - 0.9))
r = s(0.7, 8)
print("render S(8)", round(r, 4), "time", round(200 / r, 1), "min; serial floor", 0.3 * 200)
print("P=0.8 infinite: ", 100 / 20)
for n in [1, 2, 4, 8, 16, 64]:
    print(n, round(s(0.8, n), 3), round(s(0.8, n) / n, 4))
print("closed form E(4):", 1 / (4 * 0.2 + 0.8))
```

Output:

```text
100 s / 30 s: 3.33
P=0.8 N=4: 2.5 E 0.625
P=0.9 Smax 10.000000000000002
render S(8) 2.5806 time 77.5 min; serial floor 60.0
P=0.8 infinite:  5.0
1 1.0 1.0
2 1.667 0.8333
4 2.5 0.625
8 3.333 0.4167
16 4.0 0.25
64 4.706 0.0735
```

**Reading the output**

- 3.33, 2.5 and 77.5 minutes match the hand numbers. The serial floor is 60.
- $S_{\max}=10$ for $P=0.9$ prints 10.000000000000002, a floating-point artefact of $1-0.9$.
- At $P=0.8$ the speedup climbs 1, 1.667, 2.5, 3.333, 4.0, 4.706 towards 5 while efficiency drops 1, 0.833, 0.625, 0.417, 0.25, 0.0735.
- At 64 processors the speedup reaches only 4.706 of the ceiling 5, and each processor is used 7.35 percent.

**Line by line**

- `s(p, n)` is the whole law.
- The last line checks the closed form $E(N)=1/(N(1-P)+P)$ from the efficiency section; it prints 0.625 as well.

## Lab: the ceiling and the efficiency

<MlsomAmdahlCeilingLab />

**What each control does**

- Play raises the number of processors from 1 to 64.
- Processors $N$ moves the marker to any $N$.
- Parallel share $P$ sets the parallel percentage. The default 80 reproduces $S(4)=2.5$ and efficiency 62.5 percent.

**Try it yourself**

1. Keep $P=80$ and set $N=4$: speedup 2.5, efficiency 62.5 percent. Play to $N=64$: speedup 4.706, efficiency 7.4 percent. The curve flattens at the ceiling 5.
2. Set $P=95$ and $N=4$: speedup 3.478. The ceiling moves to 20, so the curve climbs much longer before it flattens.
3. Set $P=0$: speedup is 1 for every $N$ and efficiency is $1/N$. Nothing is parallel, so nothing helps.

## Efficiency

- Efficiency measures how well the processors are used during parallel execution.

$$
E(N)=\frac{S(N)}{N}
$$

- In words: the speedup you got divided by the speedup you would get if every processor were fully used.
- $S(N)$ is the speedup with $N$ processors and $N$ is the number of processors. In the deck's own wording, efficiency is speedup divided by $p$.
- It says what fraction of each processor's capacity is used.
- Using Amdahl's Law, substitute $S(N)=1/((1-P)+P/N)$:

$$
E(N)=\frac{1}{N\left[(1-P)+\dfrac PN\right]}=\frac{1}{N(1-P)+P}
$$

- In words: the denominator is $N$ times the sequential fraction plus the parallel fraction.

### Worked problem 3: $P=0.8$, $N=4$

1. Speedup calculated before: $S(4)=2.5$.
2. $E(4)=2.5/4=0.625=62.5$ percent.
3. Check: $E(4)=\dfrac1{4(0.2)+0.8}=\dfrac1{1.6}=0.625$.
4. Each processor is used 62.5 percent of the time. The remaining 37.5 percent is wasted because of the sequential part.

:::note Correction
One line of the deck reads $E(4)=2.54/4$. The speedup is 2.5, so the value is $2.5/4=0.625$.
:::

### Why efficiency is below 1 and falls

- The sequential fraction ($1-P=0.2$) cannot be parallelised.
- Adding processors does not speed up sequential tasks, so efficiency drops. These are diminishing returns.
- As $N$ grows, the term $N(1-P)$ grows, the denominator grows, and efficiency falls.
- The exception is $P\to1$: the program is almost fully parallelisable.

## Where these ideas run every day

<Infographic src="/img/bits-mlso-m/s1-deck-45-everyday-uses.png" alt="Six cards. UPI payments: latency and throughput, fraud checks must finish before the payment confirms. Train ticket booking rush: queueing, utilisation hits 100 percent and waiting time shoots up. Live cricket streaming: throughput and scaling out. Web search and maps: latency, each stage has a strict time budget. Food delivery ETAs: time complexity, matching must scale with the city. Self-driving and driver assist: hard latency deadlines, a second late is a failure." caption="Each everyday system leans on one metric from this session." />

- UPI payments: latency and throughput.
- Train ticket rush: queueing (Little's Law).
- Live cricket streaming: throughput and scaling out.
- Web search and maps: latency.
- Food delivery arrival times: time complexity.
- Self-driving and driver assist: hard latency deadlines.

### Inside ML systems

<Infographic src="/img/bits-mlso-m/s1-deck-46-ml-system-uses.png" alt="Six cards. Chatbots and LLM serving: throughput against latency, bigger batches serve more users per GPU but each reply starts a little later. Training on many GPUs: Amdahl's Law, data loading and syncing gradients are serial and cap the speedup. Large models on one GPU: space complexity, weights and activations must fit in GPU memory. Recommendations: time complexity, systems use approximate search. Cloud cost of AI: efficiency, 64 GPUs each only 7 percent useful waste money. Voice assistants: end-to-end latency, each stage gets a slice of the latency budget." caption="The same metrics, inside ML systems." />

- Chatbots and LLM serving: throughput against latency.
- Training on many GPUs: Amdahl's Law.
- Large models on one GPU: space complexity.
- Recommendations: time complexity.
- Cloud cost of AI: efficiency. For $P=0.8$, 64 GPUs give $E=0.0735$, about 7 percent useful (the 7.35 from the printed table).
- Voice assistants: end-to-end latency.

## Common mistakes

- **Expecting $N$ times speedup.**
  - Why it feels right: $N$ workers do $N$ times the work.
  - Do instead: compute $S(N)$ from $P$ first.
- **Quoting speedup in seconds.**
  - Why it feels right: it came from two times.
  - Do instead: speedup is a unitless ratio.
- **Ignoring efficiency when buying hardware.**
  - Why it feels right: more processors always means faster.
  - Do instead: check $E(N)$ so you do not pay for idle processors.
- **Treating Amdahl's ceiling as reachable.**
  - Why it feels right: the formula gives a number.
  - Do instead: remember overhead keeps real speedup below the law.

## Practice questions

:::note Added for this site
There was no quiz in the recording or the deck. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> 12 s on one core and 3 s on four cores: speedup and efficiency?</summary>

1. $S=12/3=4$.
2. $E=4/4=1$, perfect.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the maximum speedup for $P=0.9$?</summary>

- $1/(1-0.9)=10$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> $P=0.5$, $N=4$. Find $S$ and $E$.</summary>

1. $S=1/(0.5+0.125)=1.6$.
2. $E=1.6/4=0.4$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A 120-minute job has $P=0.75$. What is the time on 6 processors?</summary>

1. $T=120\times(0.25+0.75/6)=120\times0.375=45$ minutes.
2. Speedup $120/45=2.67$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why can speedup exceed $N$, and does Amdahl's Law allow it?</summary>

- Splitting the data can make each part fit in cache, which makes each processor faster than the one that held everything.
- The law assumes the same speed per processor, so it does not predict it.

</details>

## Go deeper

- Deck 1 slides 30 to 46 (Ses-1 2.pptx).
- Amdahl's original argument: not opened for this chapter.

## Check yourself

- I can compute speedup, the new run time and the ceiling from $P$ and $N$.
- I can compute efficiency and explain why it falls.
- I can name a system where each metric matters.

## Where to go next

- Next: [Session 2 prerequisites](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- Related, other set: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
