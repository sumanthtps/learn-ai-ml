---
id: bits-mlsom-s2-paradigms-overhead
title: "Parallelization Paradigms, Overhead and the Best Number of Processors"
sidebar_label: "4 · Paradigms, overhead, best N"
sidebar_position: 4
slug: /bits/mlso-madhusudhanan/session-2/paradigms-overhead
description: "The three paradigms of parallelism and the fourth skill of choosing one, why splitting work adds coordination overhead, why more GPUs can make a step slower, and how one square root gives the best processor count."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsoAmdahlOverheadLab from '@site/src/components/viz/MlsoAmdahlOverheadLab';

**In one line.** Work can be split by data, by task or by the algorithm's own structure, and every split adds a coordination cost, so the step time falls, bottoms out and then rises again.

:::note Source and status
- Class of Prof. Madhusudhanan B, 1 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- This chapter follows that class after the break: the start of parallelization paradigms, the overhead model, and the best processor count. Deck: Ses-2 2.pptx by Praveenkumar Gopagoni, slides 6 to 17.
- Every code block was run with Python 3.12 and numpy; the printed numbers are the ones quoted.
- The 300 ms step, the 2 ms per extra GPU and the 12-GPU optimum are assumed values chosen for clear arithmetic, not measurements. The lakh figures are the lecturer's illustration.
- The handwritten-style slides (D-Mart, marking, cleaning) contain fragments that cannot be read reliably; only the readable arithmetic is used and the rest is listed under "Fragments not used".
- Another view of the same topic: [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model).
:::

:::tip Before you start
- You should know speedup, efficiency and Amdahl's law: see [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl).
- You should be able to differentiate $a/N + cN$ (a derivative is the slope): see [Before you start](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- Reading time: about 45 minutes, plus 5 minutes to run the code and the lab.
- After this chapter you can:
  - name the three paradigms and what each scales with;
  - split a step time into serial, parallel and overhead parts;
  - find the processor count beyond which adding hardware hurts, and why.
:::

## In 30 seconds

- Everyday example: a supermarket with 10 counters and 200 customers. With 40 counters each has 5 customers, so billing takes 50 minutes instead of 200. But 40 counters need a manager to coordinate them, and that cost grows.
- Parallelization means splitting work across $N$ processes.
- The hard question is how to split: the data, the algorithm, the model?
- Analogy: a kitchen team. Past a certain size, cooks spend more time passing plates than cooking.
- The best size is where one more processor saves exactly as much as it costs.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| DLP (data-level parallelism) | The same operation on different data pieces | Add two vectors piece by piece |
| TLP (task-level parallelism) | Different tasks at the same time on the same data | Mean and median together |
| ASP (algorithm-specific parallelism) | The algorithm's own structure gives the split | Trees of a random forest |
| Worker | A thread, core, GPU or any unit doing the work | One of 10 GPUs |
| $T_{\text{overhead}}$ | Time for communication and synchronization | 2 ms per extra GPU |
| All-reduce | Every GPU sends its gradients and gets the combined result | Gradient sync in training |
| $N^*$ | Processor count with the lowest time | 11.9 |
| Barrier or lock | A point where workers must wait for each other | Two GPUs needing the same data |

## The paradigms of parallelism

- The first topics were throughput, latency, speedup, time and space complexity, Little's law, queuing theory, Amdahl's law and efficiency.
- Now parallelization is the topic, and the first view is the three paradigms plus a fourth skill.

### Data-level parallelism

- Task: find the largest number among 1 billion records.
- A practical version: finding **mule accounts** in the financial domain, such as money moving for terrorism funding or any other activity.
  - Other data would also be needed, because it is mostly someone's SIM card.
  - If a SIM card and an Aadhaar card are compromised, and with a little image processing, a dummy account can be created without the person knowing whose cards are used.
  - Net banking is all online. The first stage needs a way to spoof the facial recognition in e-KYC, and then a bank account exists.
  - A rental agreement with fake data and a wrong address, and the account can be managed and played with.
  - Banks may be trying to catch this. UPI itself has over 1 billion transactions a day, including 5 rupee and 10 rupee ones.
  - The aim is to find the anomalous data in all of that.
- Suppose the algorithm is so well written that it needs only one GPU, and 10 GPUs are available.
- Can the 1 billion records be split by 10 and one share given to each GPU?
- That is **data-level parallelism**. It uses mapping, then a reducer, which comes later.

### Task-level parallelism

- Different tasks use the same data and run concurrently.
- Example: find the mean and the median of the same data at the same time.

### Algorithm-specific parallelism

- Certain components of the algorithm itself run concurrently.
- **Random forest** is the classic example.
  - In scikit-learn the default number of trees is 100.
  - Bagging is the sampling with replacement that creates the data of each tree.
  - Because every tree can be built on its own, the algorithm gives parallelism.
- Another case: the **k-means** algorithm, which forms clusters.
  - With 1 billion records, where does the parallelism come in?
  - K-means today works on **Lloyd's** method. Lloyd's algorithm is the one embedded in so many software packages.
  - Can something beyond Lloyd's algorithm be built? Yes. The assignment in this course is to build one algorithm, or a framework, that improves efficiency.
- Another case: a **boosting** algorithm. (Neural networks are left out here.)
  - The error of the first pass becomes the input of the second pass.
  - So the second pass has to wait for the first pass to complete, and the algorithm is highly serial.
  - Amdahl's law applies: $P$, the fraction that can run in parallel, is almost 0.
  - Can $P$ be raised to 0.3 or 0.4? Yes, and the course teaches how to parallelize boosting.
- History: about 20 years back, when practice started, GPUs were not available. AdaBoost was the gold standard and could not be parallelized.
- Later came LightGBM, XGBoost and others, which are studied in this course.

### The fourth part: choosing a paradigm

- Besides DLP, TLP and ASP there is a fourth component that may not be in any textbook: **choosing a paradigm**.
- Should it be one, two, three, or a combination of one and three?
- This is where skill comes in. It is purposely added as a fourth pillar.
- It is an advanced course:
  - managers should know what to look for and how to guide their engineers;
  - engineers should be able to code it.
- Deck version: the core question is how to split a computation so that $N$ processors finish it faster than one. The big idea is that the structure of a problem (its data, its tasks or the algorithm itself) decides how it can be parallelized.

### Splitting work across $N$ processes

- Parallelization is nothing but splitting work across $N$ processes.
- How to split is the million-dollar question.
  - Split the data?
  - Optimize the algorithm?
  - Keep a model whole, or split the model?
- Splitting the model happens in the transformer architecture. It is also possible in a simple neural network: split the layers, put them across different systems and optimize.
- It sounds difficult, but once one gets into that mode it is easy to parallelize.

<Infographic src="/img/bits-mlso-m/s2-deck-43-paradigm-decision-flow.png" alt='A decision flow: same operation on many data elements gives DLP, several independent tasks gives TLP, recursive or algebraic structure gives ASP; below, one training step mapped onto TLP, DLP plus ASP and DLP plus reduction' caption="The decision flow for choosing a paradigm, which closes the topic. Start from the data question, then tasks, then structure; real workloads mix several." />

## Parallelization overhead

### Adding the third term to Amdahl

- Amdahl's law is extended with a term called the **overhead**.
- When work is parallelized, one worker finishes while another does not. Or one processor finishes its task and passes the baton to the next.
- If the network bandwidth is poor, that adds to the overhead.
- So the overhead has several kinds:
  - communication overheads;
  - compute overheads;
  - memory overheads.
- Also, if two GPUs need the same data, a challenge appears, because there is going to be a barrier or a lock.
- Algorithms such as Hogwild avoid locks.
- Deck version: the time splits into three kinds of work.

| Kind | Symbol | What $N$ does to it |
| --- | --- | --- |
| Parallelizable | fraction $P$ | divides across the $N$ processors |
| Sequential | fraction $1 - P$ | unaffected by $N$ |
| Coordination overhead | $T_{\text{overhead}}$ | exists only because the work is split; zero on one processor, grows with $N$ |

$$T_{\text{parallel}} = (1 - P)\,T_{\text{serial}} + \frac{P\,T_{\text{serial}}}{N} + T_{\text{overhead}}$$

- In words: the part that never shrinks, plus the part that shrinks as $1/N$, plus the cost of coordinating.
- $T_{\text{overhead}}$ is the time spent on communication and synchronization between processors. Amdahl's law ignores it, and it grows with $N$.
- Here communication and synchronization are clubbed together. Going forward the communication may be written separately. It depends on the problem, and the reader should be able to break it down.
- The notation $T_{\text{serial}}$, $T_{\text{parallel}}$, $P$, $N$ and $S = T_{\text{serial}}/T_{\text{parallel}}$ is as in the previous chapter.

<Infographic src="/img/bits-mlso-m/s2-deck-13-one-vs-n-processors.png" alt='One processor runs the parallel part then the serial part; on N processors each starts with a red overhead block, then a shorter blue parallel block, and only the first processor runs the grey serial part while the others are idle' caption="Blue is parallel work, grey is sequential work, red is coordination overhead. Lengths are schematic. Processor 1 alone carries the grey part." />

### Data-parallel training: the picture

- On the right side of the picture is one processor with the serial component, the part of the algorithm that has to run serially: $(1 - P)$.
- The other side has $N$ processes, and the job is distributed over them.
- Somewhere processor 1 may have a serializable component while the others stay idle.
- What could that component be? Perhaps the data is being consolidated and aggregated.

### Why more processors can be slower

- Everyone assumes more processes reduce the time. That is not always so.
- As processors increase, the aim is to have memory almost full, the CPU or GPU running at about 90 per cent efficiency and the bandwidth at about 70 to 75 per cent efficiency.
- Bus standards such as PCI and NVLink (from NVIDIA) are covered later, along with RAM speeds and caches. The aim is to squeeze as much as possible from them.

### Worked example: the 300 ms training step

- Deck setup: one training step on 1 GPU takes 300 ms.
- $P = 0.95$, so $1 - P = 0.05$, and 5 per cent of 300 ms is 15 ms of serial host-side work.
- The remaining 285 ms of forward and backward compute is parallelizable.
- A gradient all-reduce adds 2 ms for each extra GPU, so $T_{\text{overhead}} = c(N - 1)$ with $c = 2$ ms.
- Here the word processor may mean a CPU, a GPU or a TPU, or a thread, the smallest component in a CPU that can work independently.

1. For $N = 3$: $T = 15 + 285/3 + 2 \times 2 = 15 + 95 + 4 = 114$ ms.
2. Speedup $S = 300/114 = 2.6$, not 3.
3. General form:

$$T(N) = 15 + \frac{285}{N} + 2(N - 1)$$

- In words: 15 ms that never changes, 285 over $N$ of computing, and 2 ms for each extra GPU.

4. Adding one GPU changes the step time by

$$\Delta T(N) = T(N+1) - T(N) = 2 - \frac{285}{N(N+1)}$$

- In words: each new GPU always costs 2 ms of overhead and saves $285/(N(N+1))$ ms of compute.
5. Adding a GPU helps while $\Delta T < 0$, that is while $N(N+1) < 142.5$. That holds up to $N = 11$.
6. Example: 3 to 4 GPUs saves 21.75 ms, while 12 to 13 adds about 0.17 ms.

### What does the cost of this look like?

- How much time is saved when going from 3 GPUs to 4? What happens from 8 to 16?
- For training, 8 GPUs cost about 12.5 lakh a month and 16 GPUs about 25 lakh.
- Buy them and run all at 50 per cent efficiency, and 12.5 lakh is lost.
- This is the work of system optimization. It is a strange course: not only hardware optimization, not only software, not only pipeline optimization or algorithmic optimization. Everything is put in one basket.
- It may become slightly overwhelming going forward, but the guidance is there.

```python
SERIAL_MS, PARALLEL_MS, C_MS = 15.0, 285.0, 2.0

def step_time(n):
    return SERIAL_MS + PARALLEL_MS / n + C_MS * (n - 1)

t1 = step_time(1)
print("T(1) =", t1)
print("N=3: 15 + 285/3 + 2*2 =", step_time(3), " speedup", round(t1 / step_time(3), 2))
print()
print(" N    T(N)  speedup  efficiency  T(N)-T(N-1)")
for n in [1, 2, 3, 4, 8, 11, 12, 13, 16, 30]:
    d = "" if n == 1 else f"{step_time(n) - step_time(n - 1):+.2f}"
    print(f"{n:2d}  {step_time(n):7.2f}  {t1 / step_time(n):6.2f}  {t1 / step_time(n) / n:9.2f}  {d:>10}")
best = min(range(1, 101), key=step_time)
print("best N:", best, "T =", round(step_time(best), 2), "speedup", round(t1 / step_time(best), 2))
print("formula for the change: 2 - 285/(N(N+1)) at N=3:", round(2 - 285 / 12, 2), " at N=12:", round(2 - 285 / 156, 3))

print()
print("optimal N* = sqrt(P*Tserial / c)")
n_star = (PARALLEL_MS / C_MS) ** 0.5
print("N* =", round(n_star, 2), " T(11) =", round(step_time(11), 2), " T(12) =", round(step_time(12), 2))
print("second derivative 2*P*T/N^3 at N*:", round(2 * PARALLEL_MS / n_star ** 3, 4))
for scale in [1, 4, 16]:
    print(f"parallel work x{scale:2d}: N* = {(PARALLEL_MS * scale / C_MS) ** 0.5:.2f}")
print("T(1000) =", round(step_time(1000), 1))

print()
print("cost view with an illustrative price: 8 GPUs cost 12.5 lakh a month, 16 cost 25 lakh")
for n, cost in [(8, 12.5), (16, 25.0)]:
    s = t1 / step_time(n)
    print(f"N={n:2d}  T={step_time(n):6.2f} ms  S={s:4.2f}  E={s / n:4.2f}  lakh per unit of speedup={cost / s:4.2f}")
print("running 16 GPUs at 50% efficiency wastes", 25 * 0.5, "lakh a month")
```

**Reading the output.**

- $T(1) = 300$ ms. $T(3) = 114.00$ ms and the speedup is 2.63. This reproduces the hand result.
- The last column is the cost-benefit of one more GPU: $-21.75$ at $N = 4$, $-0.16$ at $N = 12$ and $+0.17$ at $N = 13$. The sign flips at 13, so $N = 12$ is the best integer.
- Best $N$ is 12 with $T = 60.75$ ms and speedup 4.94, while efficiency has fallen to 0.41.
- The formula for the change gives $-21.75$ at $N = 3$ and $+0.173$ at $N = 12$, matching the table.
- $N^* = 11.94$. $T(11) = 60.91$ and $T(12) = 60.75$, so 12 is the better integer.
- The second derivative is positive (0.3351), which confirms the minimum.
- Four times the parallel work moves $N^*$ from 11.94 to 23.87 only: it doubles. Sixteen times gives 47.75.
- At $N = 1000$ the step takes 2,013.3 ms, far worse than one GPU.
- In the cost view with the illustrative prices: 8 GPUs give speedup 4.64 and cost 2.69 lakh per unit of speedup; 16 GPUs give 4.78 and 5.23. The second purchase nearly doubles the price per unit of speedup for 3 per cent more speed.

**Line by line.**

- `step_time(n)` is the three-term formula.
- `min(range(1, 101), key=step_time)` tries each integer from 1 to 100 and keeps the lowest time.
- `(PARALLEL_MS / C_MS) ** 0.5` is the square-root formula derived next.

<Infographic src="/img/bits-mlso-m/s2-overhead-step-time-curve.png" alt='Training step time against number of GPUs: 300 ms at one GPU, 114 ms at three, a minimum of 61 ms at 12 GPUs and 82 ms at 30, with a dashed 15 ms sequential floor' caption="The step time falls steeply, bottoms out at 12 GPUs near 61 ms (speedup about 4.9), then rises slowly. It never goes below the 15 ms sequential floor." />

## Finding the best number of processes

### The derivation

- A formula gives the best number of processes. It is derived with the first-order derivative.
- Start with the model, treating $N$ as continuous, with $c$ the overhead per additional processor:

$$T(N) = (1 - P)\,T_{\text{serial}} + \frac{P\,T_{\text{serial}}}{N} + c(N - 1)$$

- In words: the fixed part, the shrinking part and the growing part.
- Think of Google Maps: going from point A to point B, five kilometres, it says 30 minutes. At the end only the arrival in 30 minutes is seen.
  - But the speed is not constant. There are signals, and there is a free stretch at 80 kilometres per hour.
  - At any moment a small time interval can be taken, and that is where calculus comes in.
- The first-order derivative with respect to $N$:

$$\frac{dT}{dN} = -\frac{P\,T_{\text{serial}}}{N^2} + c$$

- In words: the first term is the saving from one more processor, falling as $1/N^2$; the second is the constant overhead $c$.
- Setting it to zero gives the optimal number:

$$N^* = \sqrt{\frac{P\,T_{\text{serial}}}{c}}$$

- In words: the best $N$ is the square root of the parallel work divided by the overhead per processor.
- The second derivative is $2P\,T_{\text{serial}}/N^3 > 0$ for $N > 0$, so $N^*$ is a minimum.
- Worked: $P\,T_{\text{serial}} = 285$ ms and $c = 2$ ms, so $N^* = \sqrt{142.5} \approx 11.9$.
- $N$ must be an integer. Compare $T(11) \approx 60.91$ and $T(12) = 60.75$: the optimum is $N = 12$, with $S = 300/60.75 \approx 4.9$.
- Term by term: the parallel term falls as $1/N$, the overhead rises linearly, the sequential term is constant. At the minimum $P\,T_{\text{serial}}/N^2 = c$.
- The optimal $N$ grows only with the square root of the parallelizable work. Four times the work justifies only twice the processors.

<Infographic src="/img/bits-mlso-m/s2-overhead-term-curves.png" alt='Curves against number of GPUs: the parallelizable term falling, the overhead rising linearly, the sequential term flat at 15 ms and the total with its minimum near N equal 11.9' caption="Where the blue and red lines cross the total is lowest. Bigger problems move the optimum only by the square root." />

### How far such equations can be solved

- The first-order condition is solved to zero.
- If the equation is quadratic, solving is more challenging than here. A quadratic $aX^2 + bX + c = 0$ gives two outputs $X_1$ and $X_2$, deterministic.
- A third-order polynomial $aX^3 + bX^2 + cX + d = 0$ gives three outputs and can still be solved.
- Up to the fourth order a general formula exists (a Lagrange-style method is named for this).
- Beyond the fourth order approximations must be used, such as the Newton-Raphson method. These are not needed here.
- The second-order information gives the direction. In stochastic gradient descent, positive means moving one way and negative the other.
- A graph shows what happens from 1 GPU to 40 GPUs. There is an optimal place, beyond which more hardware is of no use.

:::note Correction
For polynomials of degree five and higher no general closed-form formula exists, so numerical approximation is used. The reason is not that the problem becomes "non-deterministic": the answers are still well defined.
:::

- The second derivative tells if the stationary point is a minimum. A reader whose calculus has become rusty should refresh it, because it helps in the long run.
- This formula is a simple introduction to finding the best number of processes. There are enough algorithmic challenges beyond it.

```python
def step_time(n, parallel, c):
    return (300 - parallel) + parallel / n + c * (n - 1)

def best(parallel, c):
    return min(range(1, 33), key=lambda n: step_time(n, parallel, c))

print("parallel share, overhead c, N*, best integer N, T(best), speedup")
for parallel, c in [(285, 2), (285, 4), (225, 2), (285, 0.5), (150, 2)]:
    b = best(parallel, c)
    print(f"{parallel:3d} ms  c={c:3}  N*={(parallel / c) ** 0.5:5.2f}  best={b:2d}  T={step_time(b, parallel, c):7.2f}  S={300 / step_time(b, parallel, c):5.2f}")
print("c=4: T(8) =", round(step_time(8, 285, 4), 3), " T(9) =", round(step_time(9, 285, 4), 3))
print("c=2 at N=4:", round(step_time(4, 285, 2), 2), " N=12:", round(step_time(12, 285, 2), 2), " N=13:", round(step_time(13, 285, 2), 2))
```

**Reading the output.**

- Default (285 ms, $c = 2$): $N^* = 11.94$, best 12, $T = 60.75$, speedup 4.94.
- Doubling $c$ to 4: $N^* = 8.44$ and best 8 ($T(8) = 78.625$ against $T(9) = 78.667$), speedup 3.82.
- A parallel share of 225 ms: $N^* = 10.61$, best 11, speedup 2.60. A share of 150 ms: best 9, speedup 1.64.
- Cheaper overhead ($c = 0.5$) moves the optimum to 24 GPUs and the speedup to 7.82.
- A larger serial part hurts more than it first looks: growing the serial part from 15 ms to 75 ms cuts the best speedup from 4.94 to 2.60.

**Line by line.**

- `step_time(n, parallel, c)` takes the parallel share in milliseconds, so the serial part is `300 - parallel`.
- `best` searches integers 1 to 32, the same range as the lab below.

## Watch it happen

<MlsoAmdahlOverheadLab />

**What each control does**

- **Play, Step, Reset:** add one GPU per tick, move by one GPU, or go back to one GPU.
- **GPUs N:** jump straight to a GPU count from 1 to 32.
- **parallel share:** how many of the 300 ms can be split (285 is the default; the rest is sequential).
- **overhead c:** milliseconds of all-reduce cost for each extra GPU (2 is the default).

**Try it yourself**

1. Set N to 4 with the defaults. The step time is 92.25 ms, a saving of 21.75 ms against 3 GPUs.
   - Early GPUs help a lot because $285/N$ falls steeply.
2. Set N to 12, then 13. The time is 60.75 ms and then 60.92 ms, a rise of about 0.17 ms.
   - The saving $285/(N(N+1))$ has dropped below the 2 ms overhead.
3. Raise the overhead c to 4 and press Play.
   - The best N moves left to 8 (78.62 ms), because $N^* = \sqrt{285/4} \approx 8.4$.
4. Set the parallel share to 225 with c back at 2.
   - The best N is 11 and the best speedup falls to 2.60, because the sequential part grew from 15 to 75 ms.

## Worked analogies from the deck

- The deck uses everyday situations to show the same arithmetic. The numbers below are the readable ones.

### Billing counters

- A supermarket has 10 counters and 20 customers at each counter. Billing one customer takes 10 minutes.
- One counter: $10 \times 20 = 200$ minutes, about 3 hours.
- With 40 counters each has 5 customers, so $10 \times 5 = 50$ minutes.
- The question for the reader is the time and the optimization: how many counters are worth opening.

### Marking answer scripts

- Preparing the marking scheme takes 10 minutes and marking 30 scripts takes 90 minutes. One marker: $T = 10 + 90 = 100$ minutes.
- Three markers: $T = 10 + 90/3 = 10 + 30 = 40$ minutes.
- Add 5 minutes of coordination between the markers: $T = 40 + 5 = 45$ minutes.
- Speedup $= 100/45 = 2.22$.

:::note Correction
The slide writes the speedup as 2.25. The division $100/45$ is 2.22.
:::

### Cleaning a flat

- A 2-BHK flat, with a hall, two bedrooms and a kitchen, is cleaned by a team of workers. Tasks named A to F are grouped as hall (A, C), bedrooms (B, E) and kitchen (D, F).
- The table as written, with total time = compute time + coordination time:

| Workers | Compute | Coordination | Total |
| --- | --- | --- | --- |
| 2 | 60 min | 5 min | 65 min |
| 3 | 30 min | 10 min | 40 min |
| 6 | 20 min | 25 min | 45 min |

- The best total is at 3 workers, and 6 workers cost more again, because coordination grows from 5 to 25 minutes.

:::note Correction
If 120 person-minutes of work were split evenly, the compute column would read 60, 40 and 20 minutes. The 30 minutes for three workers does not follow from that split. With 40 minutes the totals are 65, 50 and 45 and six workers would win, so the shape of the table depends on that one number.
:::

```python
print("D-Mart: 1 customer takes 10 min to bill, 200 customers in total")
for counters in [10, 40]:
    per = 200 // counters
    print(f"{counters} counters: {per} customers each -> {10 * per} min")

print()
print("marking: 10 min to prepare the scheme (serial), 90 min of marking, 30 scripts")
t1 = 10 + 90
t3 = 10 + 90 / 3
t3o = t3 + 5
print("one marker:", t1, "min")
print("three markers:", t3, "min; plus 5 min of coordination:", t3o, "min")
print("speedup:", round(t1 / t3o, 3))

print()
print("cleaning table as written: workers, compute, coordination")
for w, comp, coord in [(2, 60, 5), (3, 30, 10), (6, 20, 25)]:
    print(f"{w} workers: {comp} + {coord} = {comp + coord} min")
print("compute column if 120 person-minutes split evenly:", [120 / w for w in (2, 3, 6)])
```

**Reading the output.**

- 10 counters: 200 minutes; 40 counters: 50 minutes.
- Marking: 100 min alone, 40 min with three markers, 45 min with coordination, speedup 2.222.
- The cleaning table reads 65, 40 and 45 minutes, and an even split would give 60, 40 and 20 for the compute column.

**Line by line.**

- `200 // counters` is the customers per counter.
- The last list comprehension prints what an even split of the 120 person-minutes would be.

### Fragments not used

- The handwritten slides also hold fragments: a list of script numbers marked as a 2-minute check, "60 mins --- 45 mins", and the pairs "10 counter, 40 counters ---- time / opti, para". They are not readable as complete statements and are not used.

## Common mistakes

- **Assuming more processors always reduce the time.**
  - Why it feels right: the compute term keeps shrinking.
  - Do instead: add the overhead term. Past $N^* \approx 12$ in the example the time rises.
- **Treating the serial part as the only limit.**
  - Why it feels right: Amdahl's law only has that.
  - Do instead: include $T_{\text{overhead}}$, which grows with $N$.
- **Buying double the GPUs for a bigger problem.**
  - Why it feels right: twice the data, twice the machines.
  - Do instead: $N^*$ follows the square root, so four times the work justifies twice the processors.
- **Rounding $N^*$ without checking.**
  - Why it feels right: 11.9 is 12.
  - Do instead: compare $T(11)$ and $T(12)$, and always check both integers around $N^*$.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which paradigm is: the same operation on 1 billion records split across 10 GPUs?</summary>

- Data-level parallelism. The same operation is repeated on different data pieces.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why is boosting hard to parallelize?</summary>

- The error of pass one is the input of pass two, so each pass waits for the previous one.
- $P$ is near 0, so Amdahl's law gives a very low ceiling.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With $T(N) = 15 + 285/N + 2(N-1)$, compute $T(3)$ and the speedup.</summary>

- $T(3) = 15 + 95 + 4 = 114$ ms and $S = 300/114 = 2.63$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> What are the time and the gain from adding the 13th GPU?</summary>

- $T(13) = 60.92$ ms against $T(12) = 60.75$ ms: it is slower by 0.17 ms.
- $\Delta T = 2 - 285/156 = +0.17$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Find $N^*$ for $P\,T_{\text{serial}} = 285$ ms and $c = 4$ ms, and the best integer.</summary>

- $N^* = \sqrt{285/4} = 8.44$. $T(8) = 78.625$ and $T(9) = 78.667$, so the best integer is 8.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> The parallel work grows 4 times at the same $c$. How does the best $N$ change, and what happens to its efficiency?</summary>

- $N^*$ doubles, from 11.94 to 23.87, because $\sqrt{4} = 2$. This question is added for this site.

</details>

## Go deeper

- Patarasuk and Yuan (2009) on ring all-reduce, behind the $2(N-1)$ step count, as cited in the deck; not re-opened here.
- Change `C_MS` to 0.5 in block 1 and check that the best $N$ moves to 24, as the table in block 3 says.

## Check yourself

- I can tell DLP, TLP and ASP apart with one example each.
- I can write the three-term time with overhead and compute it for any $N$.
- I can derive $N^* = \sqrt{P\,T_{\text{serial}}/c}$ and check the two nearest integers.
- I can say why four times the work needs only twice the processors.
- I can explain why a cheaper-looking larger cluster can cost more per unit of speedup.

## Where to go next

- Next: [Data-level parallelism and the slides to come](/docs/bits/mlso-madhusudhanan/session-2/data-level-parallelism).
- Related: [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl).
