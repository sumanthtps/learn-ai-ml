---
id: bits-mlsom-s2-amdahl
title: "Speedup, Amdahl's Law and Efficiency"
sidebar_label: "3 · Speedup, Amdahl, efficiency"
sidebar_position: 3
slug: /bits/mlso-madhusudhanan/session-2/amdahl
description: "Why four helpers do not finish four times faster: speedup, the serial and parallel parts, Amdahl's law with worked examples, the maximum speedup and why efficiency falls as processors are added."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** The part of a job that cannot be split sets a ceiling on speedup, and every extra processor beyond what the parallel part can use lowers efficiency.

:::note Source and status
- Class of Prof. Madhusudhanan B, 1 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- This chapter follows that class from the oven example to the list of everyday uses of the metrics. Deck: Ses-1 2.pptx by Praveenkumar Gopagoni supplies the formulas, the oven picture and the use-case pictures.
- Every code block was run with Python 3.12 and numpy; the printed numbers are the ones quoted.
- The cost figures (12.5 lakh and 25 lakh a month) are the lecturer's illustration and not a price list.
- Another view of the same topic: [Speedup, Amdahl and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
:::

:::tip Before you start
- You should know throughput and latency: see [Throughput, latency and queues](/docs/bits/mlso-madhusudhanan/session-2/throughput-latency), and fractions and percentages: see [Before you start](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - compute speedup, the ceiling $1/(1-P)$ and efficiency for any $P$ and $N$;
  - explain why 4 processors gave 2.5 times and not 4 times;
  - say why a GPU bill can grow while the speedup hardly does.
:::

## In 30 seconds

- Everyday example: cooking for a party. Four people chop four times faster, but the oven still takes its 20 minutes.
- Speedup is how many times faster the parallel run is than the serial run.
- Amdahl's law says the part that must stay serial limits the gain, however many helpers join.
- Efficiency tells how well the helpers are used, and it keeps falling as more are added.
- Analogy: a restaurant kitchen. More cooks speed up chopping, but plating and the oven stay single-file.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Speedup $S$ | $T_{\text{serial}} / T_{\text{parallel}}$ | 100 s and 30 s give 3.33 |
| Efficiency $E$ | $S / N$, the share of each processor really used | 2.5 on 4 gives 62.5 per cent |
| $P$ | Fraction of the program that can run in parallel | 0.8 |
| $1 - P$ | Fraction that must run serially | 0.2 |
| $N$ | Number of processors | 4 |
| Linear speedup | $S = N$, the ideal | 4 on 4 processors |
| Superlinear speedup | $S > N$, rare | Caused by cache effects |
| Serial component | The oven in the example | 20 min that no helper can shorten |

## The idea of speedup

- Speedup is something one always expects to be linear. It is never so.
- Picture: use an oven to cook potatoes.
  - Chopping 100 kilos of vegetables takes 80 minutes for a single person.
  - The oven then needs 20 minutes. Total alone: 100 minutes.
- With four people chopping, the chopping time is $80/4 = 20$ minutes and the oven time is still 20 minutes. Total 40 minutes.
- The oven time cannot be changed. The oven cannot complete a batch in 5 minutes. That is the **serial component**.
- One could use 4 ovens and load each as soon as enough vegetables are ready. That can be done, but then the ovens must be used efficiently.
- The same applies to computing.
- The parallelizable component here is $P = 80/100 = 0.8$, and the serial component is $0.2$.
- So the speedup is $100/40 = 2.5$ and not 4.

:::note Correction
With 8 people the chopping takes $80/8 = 10$ minutes, so the total is $10 + 20 = 30$ minutes and the speedup is 3.33. A figure of 8 minutes for 8 people does not follow from the numbers.
:::

<Infographic src="/img/bits-mlso-m/s2-amdahl-oven-and-curves.png" alt='Bars for chopping 80 minutes plus oven 20 minutes alone and chop 20 plus oven 20 with four people, next to speedup curves for P equal to 0.5, 0.8, 0.9 and 0.95 that flatten at 2, 5, 10 and 20' caption="Left: the oven example, 100 minutes become 40, speedup 2.5 and not 4. Right: every Amdahl curve flattens at 1/(1-P)." />

### Speedup defined

- $T_{\text{serial}}$ is the execution time on one processor. $T_{\text{parallel}}$ is the execution time on $N$ processors.

$$S = \frac{T_{\text{serial}}}{T_{\text{parallel}}}$$

- In words: how many times shorter the job became.
- Example: a single core takes 100 seconds. With four cores it does not become 25 seconds, because there are other overheads, here 5 seconds, so it takes 30 seconds.
- The system is $100/30 = 3.33$ times faster, but the ideal is 4. How to push 3.33 towards 4 is what the course works on.
- $S$ is always less than or equal to $N$.
  - Reason: a task done by 10 people may finish about twice as fast with 20, but if work exists for only 30 people, giving it to 100 means the other 70 just come and go.
- If $S = N$: perfect speedup. It means every job is independent of the others, every job takes the same time and the system adds no extra cost.
- If $S < N$: there is some parallel overhead (communication, synchronization, imbalance).
- If $S > N$: super-linear speedup. It is rare and caused by cache effects; it is understood better later in the course.

## Amdahl's law

- Amdahl's law is about speedup. It tells what the parallelizable component allows.
- Symbols:
  - $P$ is the fraction of the program that can run in parallel. It lies between 0 and 1.
  - If nothing is parallelizable, $P = 0$.
  - If 20 per cent of the program is parallelizable, $P = 0.2$ and $1 - P = 0.8$ is the fraction that must run sequentially.
- Parallel time:

$$T_{\text{parallel}} = (1 - P)\,T_{\text{serial}} + \frac{P\,T_{\text{serial}}}{N}$$

- In words: the serial part stays whole; the parallel part is shared by $N$ processors.
- Speedup:

$$S(N) = \frac{T_{\text{serial}}}{T_{\text{parallel}}} = \frac{1}{(1 - P) + P/N}$$

- In words: one divided by the serial fraction plus the parallel fraction shared out.
- $(1 - P)$ is the share that runs in serial, and $P/N$ is the share that runs in parallel on $N$ processors.
- If an algorithm is not optimized for parallelization, it most probably runs sequentially.
- Or only 20 per cent might run sequentially. The course builds algorithms in which the parallel part grows. As it grows, the speedup grows.
- If this is not done, even with the compute available the compute just remains idle.

### Maximum speedup

- As $N \to \infty$, $P/N \to 0$:

$$S_{\max} = \lim_{N \to \infty} \frac{1}{(1-P) + P/N} = \frac{1}{1 - P}$$

- In words: with unlimited processors, only the serial fraction is left, and the speedup cannot exceed one over it.
- Example: $P = 0.9$, so 90 per cent is parallelizable and 10 per cent is serial. $S_{\max} = 1/0.1 = 10$.
- Even with unlimited processors the speedup cannot exceed 10.
- If a serial run takes 10 seconds, even with 100 processors it takes about one second.

:::note Correction
With $P = 0.9$ and a 10-second serial job, 100 processors give 1.09 seconds and 10 processors give 1.9 seconds. One second is the limit that is approached, not the time at 10 processors.
:::

- The same limit for $P = 0.8$ with a 100-second job: the parallel part becomes about 0 seconds, the 20 serial seconds remain, so the time cannot go below 20 seconds and the speedup is $100/20 = 5$.
- Someone may say "increase the hardware". The ceiling shows the hardware does not help beyond it.
- Once the maximum is known, research can start on optimizing the algorithm to reach $S_{\max}$.

### Worked example: $P = 0.8$, $N = 4$

1. Parallel fraction $P = 0.8$, sequential fraction $1 - P = 0.2$, $N = 4$.
2. $S = 1 / (0.2 + 0.8/4) = 1/(0.2 + 0.2) = 2.5$.
3. So the speed-up is 2.5 times, not 4. The oven is the serial component and the same logic applies here.
4. Check with times: the total serial time is 100 s, the sequential part is 20 s and the parallel part 80 s.
5. With 4 workers the parallel part takes $80/4 = 20$ s, so the total is $20 + 20 = 40$ s and $S = 100/40 = 2.5$. Same result.

### Worked example: video rendering

- A video rendering task takes 200 minutes on one processor. This is where GPUs started: frame rendering is parallelized. NVIDIA focused on it, and it ended up as matrix multiplication and addition for transformers and neural networks.
- 70 per cent of the work (frame rendering) can be parallelized, so $P = 0.7$. The other 30 per cent (final encoding and synchronization) is sequential.
- With $N = 8$: $S = 1/(0.3 + 0.7/8) = 2.58$, not 8.
- The new time is $200/2.58 = 77.5$ minutes.
- The sequential time is $0.3 \times 200 = 60$ minutes and no number of processors can reduce it.
- The same holds for LLM training: replacing one GPU by 8 GPUs does not give 8 times. The sequential time cannot be reduced.
- The deck has several slides on Amdahl's law (older decks had one) so it can be read later, for example with an open book.

```python
chop, oven = 80, 20
alone = chop + oven
print("alone:", alone, "min")
for people in [4, 8]:
    t = chop / people + oven
    print(f"{people} people chop: {chop / people:.0f} + oven {oven} = {t:.0f} min, speedup {alone / t:.2f}, ideal {people}")

print()
print("single core 100 s; four cores 30 s (extra 5 s overhead beyond 25 s)")
s = 100 / 30
print("speedup", round(s, 2), " efficiency", round(s / 4, 3), " ideal 4")

def amdahl(p, n):
    return 1 / ((1 - p) + p / n)

print()
print("Amdahl, P = 0.8, N = 4")
print("S =", amdahl(0.8, 4))
print("T parallel from 100 s:", 100 * (0.2 + 0.8 / 4), "s")
print("limit as N grows (1/(1-P)):", 1 / 0.2)
print()
print("P = 0.9, serial job of 10 s")
for n in [1, 10, 100, 1000, 10**6]:
    print(f"N={n:8d}  time {10 * (0.1 + 0.9 / n):.4f} s  speedup {amdahl(0.9, n):.3f}")
print("limit:", 1 / 0.1)

print()
print("video rendering, 200 min, P = 0.7, N = 8")
s = amdahl(0.7, 8)
print("speedup", round(s, 2), " new time", round(200 / s, 1), "min  floor", 0.3 * 200, "min")
print("max speedup", round(1 / 0.3, 2))
```

**Reading the output.**

- Alone 100 minutes. Four people: $20 + 20 = 40$ minutes, speedup 2.50 against an ideal 4. Eight people: 30 minutes, speedup 3.33.
- Single core 100 s and four cores 30 s: speedup 3.33 and efficiency 0.833.
- Amdahl with $P = 0.8$, $N = 4$ gives $S = 2.5$, a parallel time of 40 s and a limit of 5.0.
- For $P = 0.9$: 10 processors give 1.9 s and speedup 5.26; 100 give 1.09 s and 9.17; 1,000 give 1.009 s and 9.91; a million give 1.0000 s and 10.000.
- Video rendering: speedup 2.58, new time 77.5 min, floor 60 min, maximum 3.33.
- If $P$ were mistyped as 0.08 the limit would be 1.09, which shows how strongly $P$ drives the ceiling.

**Line by line.**

- `amdahl(p, n)` is the formula $1/((1-P) + P/N)$.
- `10 * (0.1 + 0.9 / n)` is the time of the 10-second job when 90 per cent is shared by $n$ processors.

## Efficiency

- Efficiency measures how well the processors are used during parallel execution.

$$E(N) = \frac{S(N)}{N}$$

- In words: the speedup divided by the number of processors, which is the fraction of each processor's capacity effectively used.
- With Amdahl's law:

$$E(N) = \frac{1}{N(1 - P) + P}$$

- In words: as $N$ grows, the term $N(1-P)$ grows, the denominator grows and the efficiency falls, unless $P \to 1$.
- Example: $P = 0.8$, $N = 4$, $S = 2.5$.
  1. $E = 2.5/4 = 0.625$, which is 62.5 per cent.
  2. Each processor is used at 62.5 per cent. The remaining 37.5 per cent is wasted because of the sequential part.
- Ideally efficiency should be 1 (100 per cent), but that is almost impossible. The aim is to get as close as possible.
- There is always a serial component that cannot be eliminated.
- As the number of processors increases, the efficiency decreases.
- It does not mean that increasing the number of processors increases the efficiency. It will not.
- Why this matters: how effectively the GPU or the CPU is used is read from efficiency.

```python
def amdahl(p, n):
    return 1 / ((1 - p) + p / n)

p = 0.8
print("P = 0.8: speedup S(N) and efficiency E(N) = S/N")
for n in [1, 2, 4, 8, 16, 64, 1024]:
    s = amdahl(p, n)
    print(f"N={n:5d}  S={s:6.3f}  E={s / n:7.4f}")

print()
print("E(N) = 1 / (1 + (N-1)(1-P)), checked against S/N")
for n in [4, 64]:
    print(n, round(1 / (1 + (n - 1) * (1 - p)), 4), round(amdahl(p, n) / n, 4))
```

**Reading the output.**

- For $P = 0.8$: $S = 2.5$ and $E = 0.625$ at $N = 4$; $S = 3.333$ and $E = 0.4167$ at 8; $S = 4.706$ and $E = 0.0735$ at 64; $S = 4.981$ and $E = 0.0049$ at 1,024.
- The closed form $1/(1 + (N-1)(1-P))$ equals $S/N$ at $N = 4$ (0.625) and $N = 64$ (0.0735), so the two efficiency formulas agree.
- Speedup creeps towards 5 while efficiency collapses. At 1,024 processors, less than 1 per cent of the hardware is used.
- A wrong efficiency formula would not match $S/N$.

**Line by line.**

- `1 / (1 + (n - 1) * (1 - p))` is the same as $1/(N(1-P) + P)$ rearranged.
- The list `[1, 2, 4, 8, 16, 64, 1024]` shows the whole range from no parallelism to absurd parallelism.

## Where the four metrics matter

- Think of UPI payments. Latency is important, and so is throughput: over 1 billion transactions happen on UPI every day, from 5 rupees upwards. Even someone begging on the road may use UPI.
- Train ticket booking, live cricket streaming, web search and food delivery are other cases.
- Food delivery expected time of arrival (ETA): an order placed at 7 a.m. is expected to take 45 minutes, but knowing that fewer people dine at that hour, it can arrive in 25 minutes.
  - The ETA depends on external parameters: the crowd in the hotel, the number of people ordering online, the traffic and the availability of the delivery person.
  - Queuing theory comes into this.
- Hard latency deadlines: a self-driving car that must brake automatically works to a deadline or else it hits.
- The whole list of 12 situations, with what to solve in each:

| Situation | What matters |
| --- | --- |
| UPI payments | Latency and throughput |
| Train ticket booking rush | Queuing (Little's law) |
| Live cricket streaming | Throughput and scaling out |
| Web search and maps | Latency |
| Food delivery ETA | Time complexity |
| Self-driving and driver assist | Hard latency deadlines |
| Chatbots and LLM serving | Throughput against latency |
| Training on many GPUs | Amdahl's law: go back to first principles, which components can be serial or parallel |
| Large models on one GPU | Space complexity |
| Recommendations | Time complexity |
| Cloud cost of AI (using cloud GPUs) | Efficiency |
| Voice assistants | End-to-end latency |

- At every stage, the point is to understand what is being solved.

<Infographic src="/img/bits-mlso-m/s2-metrics-everyday-uses.png" alt='Six cards: UPI payments, train ticket booking rush, live cricket streaming, web search and maps, food delivery ETAs and self-driving, each tied to latency, queuing, throughput or time complexity' caption="Everyday systems and the metric that decides them." />

<Infographic src="/img/bits-mlso-m/s2-metrics-in-ml-systems.png" alt='Six cards: chatbots and LLM serving, training on many GPUs, large models on one GPU, recommendations, cloud cost of AI and voice assistants, each tied to a metric' caption="Metrics inside ML systems. For the cloud cost card the lesson is to tune N to keep efficiency high, not just speedup." />

### Efficiency and money

- Efficiency directly translates to cost.
- When buying GPUs in the cloud, efficiency has to be at least 90 per cent.
- Illustration (class numbers): 8 GPUs cost about 12.5 lakh a month and 16 GPUs about 25 lakh. Run those 16 at 50 per cent efficiency and 12.5 lakh is lost.
- Cost against efficiency is revisited with a worked model in [Parallelization overhead and best N](/docs/bits/mlso-madhusudhanan/session-2/paradigms-overhead).

## Does the cache matter here?

- **Reader question.** Does the cache matter in these calculations?
- It is covered when the course reaches the hardware of the CPU: the data that is available when the CPU is computing.
- Until then, treat memory as part of the cost of a task.

## Common mistakes

- **Expecting $N$ processors to give $N$ times.**
  - Why it feels right: the work is split $N$ ways.
  - Do instead: compute $1/((1-P) + P/N)$. At $P = 0.8$ four processors give 2.5.
- **Adding processors to chase speedup.**
  - Why it feels right: speedup still rises.
  - Do instead: look at efficiency too. At 64 processors and $P = 0.8$ the speedup is 4.7 but efficiency is 7 per cent.
- **Reading the ceiling as a hardware limit.**
  - Why it feels right: more hardware seems like the fix.
  - Do instead: the ceiling comes from the serial fraction, so shrink that part of the algorithm.
- **Forgetting overhead.**
  - Why it feels right: Amdahl's formula has no overhead term.
  - Do instead: remember the 100 s job that took 30 s on 4 cores and not 25 s. The extra 5 s is overhead, treated next chapter.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A job takes 100 s on one core and 30 s on four cores. Give the speedup and compare with the ideal.</summary>

- $S = 100/30 = 3.33$. The ideal is 4, so $S < N$ and some overhead exists.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the maximum speedup for $P = 0.9$?</summary>

- $1/(1 - 0.9) = 10$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> $P = 0.8$ and $N = 4$. Find the speedup and the efficiency.</summary>

- $S = 1/(0.2 + 0.2) = 2.5$ and $E = 2.5/4 = 0.625$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A render takes 200 minutes. $P = 0.7$ and $N = 8$. Find the new time.</summary>

- $S = 1/(0.3 + 0.0875) = 2.58$, so the time is $200/2.58 = 77.5$ minutes.
- The floor is $0.3 \times 200 = 60$ minutes.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does efficiency fall as $N$ grows?</summary>

- $E = 1/(N(1-P) + P)$. The term $N(1-P)$ grows with $N$ and the denominator grows.
- Only $P \to 1$ keeps it near 1.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> At what $N$ does a job with $P = 0.8$ reach 90 per cent of its maximum speedup?</summary>

- Target $S = 0.9 \times 5 = 4.5$. Solve $1/(0.2 + 0.8/N) = 4.5$, so $0.2 + 0.8/N = 0.2222$ and $N = 36$.
- Efficiency there is $4.5/36 = 12.5$ per cent. This question is added for this site.

</details>

## Go deeper

- G. M. Amdahl (1967) is the original source of the law. It is cited in the deck and was not re-opened for these notes.
- Change `0.8` to `0.95` in block 2 and see how the efficiency at 64 processors changes.

## Check yourself

- I can compute speedup and say what $S < N$, $S = N$ and $S > N$ mean.
- I can compute Amdahl's speedup and its ceiling from $P$.
- I can compute efficiency by two formulas and show they agree.
- I can explain why higher speedup can still be a worse buy.
- I can pick the metric that matters for a given system.

## Where to go next

- Next: [Parallelization overhead and best N](/docs/bits/mlso-madhusudhanan/session-2/paradigms-overhead).
- Related: [Throughput, latency and queues](/docs/bits/mlso-madhusudhanan/session-2/throughput-latency).
