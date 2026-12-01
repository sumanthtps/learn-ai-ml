---
id: bits-mlso-s2-overhead-model
title: "Parallelization and coordination overhead: why more processors can make it slower"
sidebar_label: "1 · Overhead and best N"
sidebar_position: 1
slug: /bits/ml-system-optimization/session-2/overhead-model
description: "How a workload splits into parallel, sequential and coordination work, why adding GPUs can slow a training step, and how to find the best processor count with one square root."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Splitting a job across N processors shrinks only the parallel part, leaves the sequential part untouched and adds a coordination cost, so the step time falls, bottoms out and then rises again.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- This chapter follows the class meeting of 1 November 2026 and deck 2 (parallelization paradigms), from the opening to the best-processor-count derivation.
- Every block of code was run with Python 3.12 and numpy; the printed numbers are the ones quoted.
- The 300 ms training step, the 2 ms per extra GPU and the 12-GPU optimum are assumed values chosen for clean arithmetic. They are not measurements.
- Nothing here was timed on real GPUs.
:::

:::tip Before you start
- You should know speedup, efficiency and Amdahl's law: see [Session 1 before you start](/docs/bits/ml-system-optimization/session-1/before-you-start) and the [Session 1 cheatsheet](/docs/bits/ml-system-optimization/session-1/cheatsheet).
- You should be comfortable differentiating a simple function: see [Session 2 before you start](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Reading time: about 30 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - compute speedup and efficiency from two timings;
  - split a step time into sequential, parallel and overhead parts;
  - find the processor count beyond which adding hardware hurts, and say why.
:::

## In 30 seconds

- Everyday example: three friends paint a fence. The painting splits three ways. Buying the paint, and agreeing who paints which plank, does not.
- Adding a fourth friend saves a little paint time and costs more talking time.
- Analogy: parallel hardware is a restaurant kitchen. More cooks speed up chopping, but only one person plates the dish and the cooks must talk to each other.
- The honest model has three terms: a fixed sequential part, a parallel part that shrinks as $1/N$, and an overhead that grows with $N$.
- The best processor count sits where one more processor saves exactly as much as it costs.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Speedup $S$ | Time on one processor divided by time on N | 100 s and 25 s give $S = 4$ |
| Efficiency $E$ | Speedup divided by N | $S = 2$ on 4 processors gives $E = 0.5$ |
| Parallelizable fraction $P$ | Share of the work that can be split | $P = 0.95$ |
| Sequential fraction $1 - P$ | Share that N does not change | 15 ms of host-side work |
| Coordination overhead | Cost that exists only because work was split | 2 ms per extra GPU |
| All-reduce | Every GPU sends its gradients and receives the combined result | Gradient sync in training |
| Optimal count $N^*$ | Processor count with the lowest total time | $N^* \approx 11.9$ |
| Marginal saving | Time saved by adding one more processor | 21.8 ms from 3 to 4 GPUs |

## The core question and the four parts

- Core question: how do we split a computation so that N processors finish it faster than one?
- Session 1 gave the vocabulary of performance: throughput, latency, the different kinds of algorithm.
- This session uses that vocabulary to ask how to build parallel work, and what limits the gain.
- The main term to keep in mind is **speedup**.
- The big idea: the structure of a problem (its data, its tasks or the algorithm itself) decides how it can be parallelized. The processor count comes second.

The four parts of the topic:

1. **Data-level parallelism (DLP):** one operation repeated across many data elements.
2. **Task-level parallelism (TLP):** different jobs run concurrently.
3. **Algorithm-specific parallelism (ASP):** the algorithm's own structure decides the split.
4. **Choosing a paradigm:** compare the three and decide which fits a workload.

## Speedup and efficiency, as a reminder

- Speedup is a measure of performance. It tells us how efficient the parallel version is.
- Take a job that needs 100 s on one processor and 25 s on four.
- Speedup $S = T_{\text{serial}} / T_{\text{parallel}} = 100 / 25 = 4$.
- Ideal efficiency is 100 per cent, because $S = 4$ on four processors.
- If another processor set delivers $S = 2$ on four processors, efficiency is $2/4 = 50\%$.

$$S = \frac{T_{\text{serial}}}{T_{\text{parallel}}}, \qquad E = \frac{S}{N}$$

- In words: speedup is how many times faster you got; efficiency is how much of the hardware you actually used.

### A first quick check: which paradigm fits?

**Reader question.** You have 1,000 independent numbers and need the same operation on each. Is that data-level, task-level or algorithm-specific parallelism?

- It is data-level parallelism: the same operation is applied to many independent elements.
- That is the core difference from task-level parallelism. In DLP the same operation is repeated many times. In TLP various operations are performed at the same time.
- A training pipeline where the CPU loads the next batch while the GPU trains on the current batch is task-level parallelism, because two different tasks overlap.
- Sorting by splitting the data into pieces and merging the sorted pieces is algorithm-specific parallelism: the structure of the sorting algorithm exposes the parallelism. It sorts the pieces, then merges them.

## The three kinds of work

- Parallelization divides a workload across N processors running at the same time.
- Ideally it reduces the parallelizable part of the work by a factor of N.
- The time splits into three kinds of work. Amdahl's law (Session 1) gave the first two. Real systems add the third.

| Kind | Symbol | What N does to it |
| --- | --- | --- |
| Parallelizable | fraction $P$ | divides across the N processors |
| Sequential | fraction $1 - P$ | unaffected by N |
| Coordination overhead | $T_{\text{overhead}}$ | exists only because the work is split; zero on one processor, grows with N |

- Amdahl's law tells us how the sequential part limits the speedup.
- The overhead term makes that model more realistic.

$$T_{\text{parallel}} = (1 - P)\,T_{\text{serial}} + \frac{P\,T_{\text{serial}}}{N} + T_{\text{overhead}}$$

- In words: total time is the part that never shrinks, plus the part that shrinks as $1/N$, plus the cost of coordinating.
- $T_{\text{overhead}}$ is the time spent on communication and synchronization between processors. Amdahl's law ignores it and it grows with N.
- The notation $T_{\text{serial}}$, $T_{\text{parallel}}$, $P$, $N$ and $S = T_{\text{serial}} / T_{\text{parallel}}$ is the same as in Session 1.

### Reading the schematic

- Blue is the parallelizable work. As processors are added, the blue part on each processor gets shorter.
- Grey is the sequential work. It does not get shorter when processors are added, and it runs on one processor.
- While the grey part runs, some processors wait and sit idle.
- Red is the coordination overhead. It appears only because the work was divided.
- On one processor the bar is $P\,T_{\text{serial}}$ followed by $(1-P)\,T_{\text{serial}}$.
- On N processors every bar has $P\,T_{\text{serial}}/N$ of blue, and processor 1 alone carries the grey part.

```mermaid
flowchart LR
  A["1 processor<br/>P·T blue + (1-P)·T grey"] --> B["N processors<br/>each: P·T/N blue"]
  B --> C["Processor 1 only:<br/>(1-P)·T grey"]
  B --> D["Everyone:<br/>red overhead"]
  C --> E["Other processors<br/>wait (idle)"]
```

## Worked example: data-parallel training on 3 GPUs

**Setting.**

- One training step on one GPU takes 300 ms.
- 285 ms is forward and backward computation. It can be parallelized.
- 15 ms is host-side work. It stays sequential.
- The gradient all-reduce costs 2 ms per extra GPU.

**Steps for N = 3.**

1. Parallel part: $285 / 3 = 95$ ms.
2. Sequential part: 15 ms, unchanged.
3. There are 2 extra GPUs, so the overhead is $2 \times 2 = 4$ ms.
4. Total: $95 + 15 + 4 = 114$ ms.
5. Speedup: $300 / 114 \approx 2.6$.

- In words: three GPUs gave 2.6 times, not 3 times.
- Why: the sequential 15 ms did not shrink, and splitting itself cost 4 ms.
- Remember one thing: parallelization speeds up the work that can be split, but it cannot remove the sequential part, and splitting has a cost.

:::note Correction
The first pass through this example sometimes quotes the speedup as 2.8 for three GPUs. The correct value is 300 / 114, about 2.6.
:::

## Why more processors can make it slower

- Keep the same problem: $T_{\text{serial}} = 300$ ms with $P = 0.95$, so 285 ms of computation can be divided.
- The sequential part is 15 ms. The overhead is $c(N-1)$ with $c = 2$ ms for every extra GPU.
- Substituting these values into the overhead model gives the step time for any N:

$$T(N) = 15 + \frac{285}{N} + 2(N - 1)\ \text{ms}$$

- In words: a fixed part, a part that shrinks as processors are added, and a part that grows.
- The three terms:
  - 15 ms is the fixed sequential part;
  - $285/N$ is the part that shrinks, so adding processors shrinks it;
  - $2(N-1)$ is the communication overhead, and it grows as processors are added.
- At first, adding a GPU saves a lot of computation time.
- As N gets larger, each extra GPU saves less. The extra communication cost does not disappear just because the saving got smaller.
- Eventually the added cost is greater than the time saved.

### One more GPU: when does it help?

- Adding one GPU changes the step time by

$$\Delta T(N) = T(N+1) - T(N) = 2 - \frac{285}{N(N+1)}$$

- In words: each new GPU always costs 2 ms, and saves $285 / (N(N+1))$ ms of computation.
- Adding a GPU helps while $\Delta T(N) < 0$, that is while $N(N+1) < 142.5$. That holds up to $N = 11$.
- Going from 3 to 4 GPUs saves 21.8 ms. That is a lot.
- Going from 11 to 12 GPUs still helps slightly. Going from 12 to 13 adds about 0.2 ms, so it is slower.
- If you already use 12 GPUs, a 13th changes the time by only 0.2 ms, in the wrong direction.
- So you cannot always add one GPU and reduce the time. What matters is how many GPUs are needed.
- The saving from one more GPU is no longer enough to pay for the added overhead.

### Reading the curve

<Infographic src="/img/bits-mlso/s2-overhead-step-time-curve.png" alt="Line chart of training step time in milliseconds against the number of GPUs from 1 to 40. The curve starts at 300 ms for one GPU, passes 114 ms near three GPUs, reaches a minimum of 61 ms at N equals 12, then rises slowly to 82 ms at 30 GPUs. A dashed line marks a sequential floor of 15 ms." caption="Follow the curve from the left: a steep fall, a minimum at 12 GPUs, then a slow rise. The dashed 15 ms line is the floor no GPU count can beat." />

- The curve falls quickly at first.
- It reaches its minimum around 12 GPUs, at about 61 ms. The speedup there is about 4.9 against the original 300 ms.
- Using 12 GPUs does not give a speedup of 12. The sequential portion and communication costs limit the gain.
- After 12 GPUs the curve rises again, because the growing overhead outweighs the computation saved.
- The time can never fall below the 15 ms sequential portion, however many GPUs are added.
- The number 12 is not a universal recommendation. It is the answer for these simplified values.
- The linear overhead $2(N-1)$ is a simplified model, inspired by ring all-reduce, which takes $2(N-1)$ communication steps. It leaves out the bandwidth part of the real cost.
- In a real system, latency, bandwidth, the network topology and the message size all affect the optimum.
- The rule: adding processors helps only while the computation time saved is greater than the overhead added.
- What matters is the comparison between the benefit and the cost of one more processor.

:::tip Try it on paper
Take the step-time formula above and work out T(N) for a few values of N yourself, then check them against the table printed by the code below.
:::

## Finding the best number of processors

- The previous section found the optimum by checking integers. Now derive it in general.
- Treat N as a continuous variable. Write the model with overhead $c(N-1)$, where $c$ is the overhead per additional processor:

$$T(N) = (1 - P)\,T_{\text{serial}} + \frac{P\,T_{\text{serial}}}{N} + c\,(N - 1)$$

- In words: the same three terms, with the overhead written as a rate times the number of extra processors.

**Step 1. Differentiate with respect to N.**

$$\frac{dT}{dN} = -\frac{P\,T_{\text{serial}}}{N^2} + c$$

- In words: the first term is the saving from one more processor, which falls as $1/N^2$. The second is the constant overhead $c$.

**Step 2. Set the derivative to zero.** The point where time stops decreasing and starts increasing is where $dT/dN = 0$.

$$N^* = \sqrt{\frac{P\,T_{\text{serial}}}{c}}$$

- In words: the best count grows with the square root of the parallel work divided by the cost per processor.

**Step 3. Check that it is a minimum.** Differentiate again (the second derivative):

$$\frac{d^2T}{dN^2} = \frac{2\,P\,T_{\text{serial}}}{N^3} > 0 \quad (N > 0)$$

- In words: the second derivative is positive, so $N^*$ is the unique continuous minimum and not a maximum.
- The calculus is only half of the lesson. The interpretation is the other half.
- Interpretation: at the minimum, the marginal computation saving equals the marginal overhead, $P\,T_{\text{serial}} / N^2 = c$.

**Worked example.**

1. $P\,T_{\text{serial}} = 285$ ms and $c = 2$ ms.
2. $N^* = \sqrt{285/2} = \sqrt{142.5} \approx 11.9$.
3. We cannot use 11.9 GPUs, because the processor count must be an integer. Compare 11 and 12.
4. $T(11) \approx 60.91$ ms and $T(12) = 60.75$ ms. So 12 is slightly better.
5. Speedup at 12: $300 / 60.75 \approx 4.9$.

:::note Correction
The gap between 11 and 12 GPUs is about 0.16 ms, not 20 to 25 ms. The two times are almost equal, and 12 wins by a hair. The large saving in the earlier example (21.8 ms) was for 3 to 4 GPUs.
:::

### Term by term

<Infographic src="/img/bits-mlso/s2-overhead-term-curves.png" alt="Line chart of time in milliseconds against the number of GPUs from 1 to 40, with four curves. The blue parallelizable term falls as 1 over N, the red overhead term rises linearly, the dashed grey sequential term stays flat at 15 ms, and the dark total curve has its minimum near N star about 11.9, marked by a dotted vertical line." caption="Look at where the blue and red lines cross the dotted line: the total is lowest where the falling blue term and the rising red term trade off." />

- The parallelizable term $P\,T_{\text{serial}}/N$ decreases as $1/N$.
- The overhead term $c(N-1)$ increases linearly.
- The sequential term $(1-P)\,T_{\text{serial}}$ is constant.
- The total is lowest where the marginal saving equals the marginal overhead.

### The square-root consequence

- The optimal N grows only with the square root of the parallelizable work.
- If the parallelizable work becomes four times larger while the overhead per processor stays the same, the best processor count only doubles.
- Reason: $N^* \propto \sqrt{P\,T_{\text{serial}}}$, and $\sqrt{4} = 2$.
- A bigger problem does not justify proportionally more processors. Throwing more hardware at a bigger problem does not scale linearly.

import MlsoAmdahlOverheadLab from '@site/src/components/viz/MlsoAmdahlOverheadLab';

## Watch it happen

<MlsoAmdahlOverheadLab />

**What each control does**

- **Play, Step, Reset:** add one GPU per tick, move one GPU, or go back to one GPU.
- **GPUs N:** jump straight to a GPU count.
- **parallel share:** how many of the 300 ms can be split (285 is the default; the rest is sequential).
- **overhead c:** milliseconds of all-reduce cost for each extra GPU (2 is the default).

**Try it yourself**

1. Set N to 4. The step time is 15 + 71.25 + 6 = 92.25 ms, a saving of 21.75 ms against 3 GPUs.
   - Early GPUs help a lot because 285/N falls steeply.
2. Set N to 12, then 13. The time is 60.75 ms, then rises by about 0.17 ms.
   - The saving 285/(N(N+1)) has dropped below the 2 ms overhead.
3. Raise the overhead c to 4 ms and press Play.
   - The best N moves left to about 8, because N* = sqrt(285/4) is about 8.4.

## Code you can run

- Block 1 builds the step time model, reproduces the 114 ms hand result and prints the table that matches the curve. It uses only the standard library.

```python
SERIAL_MS = 15.0
PARALLEL_MS = 285.0
C_MS = 2.0

def step_time(n):
    return SERIAL_MS + PARALLEL_MS / n + C_MS * (n - 1)

t1 = step_time(1)
print("T(1) =", t1)
print("N=3 parts:", round(PARALLEL_MS / 3, 2), SERIAL_MS, C_MS * 2)
print("T(3) =", round(step_time(3), 2), " speedup =", round(t1 / step_time(3), 2))

print()
print(" N   T(N) ms   speedup   change vs N-1")
for n in [1, 2, 3, 4, 6, 8, 11, 12, 13, 16, 24, 40]:
    delta = "" if n == 1 else f"{step_time(n) - step_time(n - 1):+.2f}"
    print(f"{n:2d}  {step_time(n):8.2f}  {t1 / step_time(n):7.2f}  {delta:>9}")

best = min(range(1, 101), key=step_time)
print()
print("best N:", best, " T =", round(step_time(best), 2), " speedup =", round(t1 / step_time(best), 2))
print("3->4 saves", round(step_time(3) - step_time(4), 2), "ms")
print("11->12 changes by", round(step_time(12) - step_time(11), 2), "ms")
print("12->13 changes by", round(step_time(13) - step_time(12), 2), "ms")
helps = [n for n in range(1, 30) if n * (n + 1) < 142.5]
print("adding a GPU helps while N(N+1) < 142.5, i.e. up to N =", max(helps))
print("floor:", SERIAL_MS, " T(1000) =", round(step_time(1000), 2))
```

**Reading the output.**

- $T(3) = 114.00$ ms and the speedup is 2.63. This reproduces the hand result.
- The change column is the cost-benefit of one more GPU. It is $-21.75$ from 3 to 4, so adding the fourth GPU saves 21.75 ms.
- The change is $-0.16$ from 11 to 12 and $+0.17$ from 12 to 13. The sign flips at 12.
- The best integer is 12, with $T = 60.75$ ms and a speedup of 4.94.
- At N = 1000 the step takes 2013.29 ms. Far past the optimum, the overhead dominates completely.
- A wrong model would show the time falling for ever, or the sign flip at the wrong N.

**Line by line.**

- `step_time(n)` is the step-time formula above: the sequential 15 ms, the shrinking term and the overhead.
- `min(range(1, 101), key=step_time)` tries every integer from 1 to 100 and keeps the one with the lowest time.
- `n * (n + 1) < 142.5` is the helps-while condition for one more GPU.

Block 2 uses the closed form, checks the second derivative and shows the square-root scaling.

```python
import math

def best_n(p_t_serial, c):
    return math.sqrt(p_t_serial / c)

def step_time(n, p_t_serial, serial, c):
    return serial + p_t_serial / n + c * (n - 1)

n_star = best_n(285.0, 2.0)
print("N* =", round(n_star, 3))
for n in (11, 12):
    print("T(%d) = %.2f ms" % (n, step_time(n, 285.0, 15.0, 2.0)))
print("S at 12 =", round(300 / step_time(12, 285.0, 15.0, 2.0), 2))

print()
for n in (11.9, 12.0, 1.0, 40.0):
    d2 = 2 * 285.0 / n ** 3
    d1 = -285.0 / n ** 2 + 2.0
    print(f"N={n:5.1f}  dT/dN={d1:+.3f}  d2T/dN2={d2:.4f}")

print()
print("work (ms)   N*    best integer N")
for work in (285.0, 4 * 285.0, 16 * 285.0):
    ns = best_n(work, 2.0)
    ints = range(1, 400)
    bi = min(ints, key=lambda k: step_time(k, work, 15.0, 2.0))
    print(f"{work:8.0f}  {ns:6.2f}  {bi}")

print()
at_star = 285.0 / n_star ** 2
print("saving per extra processor at N*:", round(at_star, 3), " overhead per processor: 2.0")
```

**Reading the output.**

- $N^* = 11.937$, matching $\sqrt{142.5}$. Comparing the integers 11 and 12 gives 12.
- Near $N^*$ the first derivative is almost zero ($-0.013$ at 11.9, $+0.021$ at 12.0). The sign change marks the minimum.
- The second derivative is positive at every N tried, so the stationary point is a minimum.
- Work of 285 ms gives $N^* = 11.94$ and best integer 12.
- Work four times larger (1140 ms) gives $N^* = 23.87$ and best integer 24. That is exactly double.
- Work 16 times larger (4560 ms) gives 47.75 and best integer 48. Sixteen times the work needs only four times the processors.
- At $N^*$ the saving per extra processor, $285/N^{*2}$, is 2.0, equal to the overhead 2.0.
- Failure case: if you forget the square root and scale processors with the work, you would buy 4 times the hardware for 4 times the work and pay for processors that cost more than they save.

**Line by line.**

- `best_n` is the formula $N^* = \sqrt{P\,T_{\text{serial}} / c}$ with the numerator passed in as one number.
- `d1` and `d2` are the first and second derivatives written out by hand.
- `lambda k: step_time(...)` searches integers up to 399, so it finds the true integer optimum for each workload.

## Common mistakes

1. **"More GPUs always means faster."**
   - Why it feels right: each GPU adds compute.
   - What to do: check the sign of $\Delta T(N)$. The 13th GPU in this model makes the step slower.
2. **"The best N is the one the formula prints."**
   - Why it feels right: $N^* = 11.9$ looks exact.
   - What to do: processor counts are integers. Compare the integers on each side of $N^*$.
3. **"Twelve GPUs is the right number for training."**
   - Why it feels right: it was the answer in the worked example.
   - What to do: 12 belongs to these assumed values. Latency, bandwidth, message size and topology move the optimum.
4. **"Four times the work needs four times the processors."**
   - Why it feels right: it sounds proportional.
   - What to do: $N^*$ grows with the square root of the work, so it only doubles.
5. **Forgetting that the sequential part is a floor.**
   - Why it feels right: the curve is falling quickly.
   - What to do: the time can never fall below $(1 - P)\,T_{\text{serial}}$, here 15 ms.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A job takes 100 s on one processor and 25 s on four. What are the speedup and the efficiency?</summary>

- Speedup $= 100 / 25 = 4$.
- Efficiency $= 4 / 4 = 100\%$.
- If the speedup were 2 on four processors, efficiency would be $2/4 = 50\%$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> With the 300 ms step, what is the time and the speedup on 3 GPUs?</summary>

- Parallel part: $285/3 = 95$ ms. Sequential: 15 ms. Overhead: $2 \times 2 = 4$ ms.
- Total $= 114$ ms.
- Speedup $= 300/114 \approx 2.6$, not 3.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why does going from 12 to 13 GPUs make the step slower, while 3 to 4 makes it faster?</summary>

- The saving from the extra GPU is $285 / (N(N+1))$. For 3 to 4 it is $285/12 = 23.75$ ms, against a 2 ms cost, a net saving of 21.75 ms.
- For 12 to 13 it is $285/156 \approx 1.83$ ms, against a 2 ms cost, a net loss of about 0.17 ms.
- The saving falls as $1/N^2$ and the cost stays at 2 ms.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> The parallel work becomes 9 times larger (2565 ms) with the same $c = 2$. What is $N^*$?</summary>

- $N^* = \sqrt{2565/2} = \sqrt{1282.5} \approx 35.8$.
- That is 3 times the old $N^*$ of 11.9, because $\sqrt{9} = 3$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Explain why the best N is where the marginal saving equals the marginal overhead.</summary>

- The derivative $dT/dN$ is the extra cost of one more processor minus the compute time saved.
- Negative means one more processor helps; positive means it hurts.
- At zero the two are equal: $P\,T_{\text{serial}}/N^2 = c$. Solving for N gives the square-root formula.

</details>

## Go deeper

- Amdahl's law (1967) and the ring all-reduce analysis of Patarasuk and Yuan (2009) are the two sources behind this chapter. They are cited in the deck and were not re-opened for these notes.
- Re-run block 1 with a different overhead $c$ and a different parallel fraction $P$, and see how far the optimum moves.

:::note Added for this site
The code blocks, the table of T(N) values and the scaling check (4 times and 16 times the work) were added for these notes. The derivative values near $N^*$ are printed by block 2.
:::

## Check yourself

- I can compute speedup and efficiency from two timings.
- I can split a step time into sequential, parallel and overhead parts.
- I can say why the 13th GPU hurts in this model.
- I can derive $N^* = \sqrt{P\,T_{\text{serial}}/c}$ and explain the second-derivative check.
- I can explain why four times the work needs only twice the processors.

## Where to go next

- Next: [Data-level parallelism](/docs/bits/ml-system-optimization/session-2/data-level-parallelism), where one operation is repeated across many data elements.
- Related: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism) for the overhead term applied to independent tasks.
