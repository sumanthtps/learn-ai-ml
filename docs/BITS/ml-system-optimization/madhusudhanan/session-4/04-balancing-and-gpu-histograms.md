---
id: bits-mlsom-s4-balancing-gpu-histograms
title: "Balancing Subtrees: LPT Scheduling, and Building Histograms on a GPU"
sidebar_label: "4 · LPT Scheduling and GPU Histograms"
sidebar_position: 4
slug: /bits/mlso-madhusudhanan/session-4/balancing-and-gpu-histograms
description: "Why equal task counts do not mean equal work, how longest-processing-time-first scheduling cuts the makespan of uneven subtrees, and how thousands of GPU threads updating one histogram bin collide, with the expected number of collisions."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

import MlsomCollisionLab from '@site/src/components/viz/MlsomCollisionLab';
import MlsoSchedulingLab from '@site/src/components/viz/MlsoSchedulingLab';

**In one line.** Once a tree is split into independent subtrees of very different sizes, the time is set by the last worker to finish, and on a GPU the many threads that fill one histogram collide on the same bins unless the counts are kept privately and merged.

:::note Source and status
- Class of Prof. Madhusudhanan B, 29 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Deck `MLSO_Session_5_new.pptx` ("ML System Optimization, Session 5: Parallel Trees and Forests"). The class read slides 5 to 16. This chapter covers slides 12 to 14 (Balancing Subtrees: LPT Scheduling, Scheduling Eight Subtrees, Building Histograms on a GPU).
- Code run with Python 3.12.4 and numpy 2.5.5. The eight-subtree example with sizes 9, 7, 6, 5, 5, 4, 3, 3 on three workers is chosen so that round robin gives 17 and the longest-first rule gives 15, the two makespans quoted in class. The sizes themselves are an assumption of the site, because the worked slide was not in the recording.
- The labs `MlsomCollisionLab` (new) and `MlsoSchedulingLab` (existing) were type-checked or reused as they are. The pages were not opened in a browser.
- Not verified: no GPU was used. The collision numbers come from a counting model and a simulation.
- The recording has no quiz.
:::

:::note Correction
- The small scheduling example spoken in class (unit tasks and "5 plus 2 units") could not be reconstructed from the recording. The chapter uses 5, 1, 1, 1, 1, 1 on two workers instead.
- The lower bound on the makespan was spoken in pieces. The correct statement is $C \ge \max\!\big(\max_j w_j,\ \sum_j w_j / P\big)$.
- "Equation" for the bin collision probability was spoken as "second norm". The correct quantity is the sum of the squared bin probabilities, $\sum_b p_b^2$.
:::

:::tip Before you start
- Reading time: about 35 minutes, plus 5 minutes to run the code and use the labs.
- You should know the work and span from [the first chapter](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent) and the histograms from [the third](/docs/bits/mlso-madhusudhanan/session-4/partitioning-and-histograms).
- Load balancing and makespan are also taught in [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).
- After this chapter you can:
  - compute the makespan of a round-robin and a longest-first schedule;
  - state the lower bound on the makespan;
  - compute expected atomic collisions for a warp and for a skewed histogram.
:::

## In 30 seconds

- You manage 8 projects and have 3 engineering teams. Splitting 3, 3, 2 projects sounds fair, but one project may take ten times longer than another.
- Equal numbers of tasks does not mean equal work.
- Giving the biggest projects out first leaves the small ones to fill the gaps, so everyone finishes close together.
- On a GPU there is a second problem: a thousand threads add to the same counter at the same moment. Without care, some additions are lost.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Makespan | Time until the last job finishes | 15 s |
| Lower bound | The best any schedule could do | 14 s |
| Round robin | Give task $i$ to worker $i \bmod P$ | P1, P2, P3, P1 ... |
| LPT | Longest processing time first | Sort big to small |
| Race condition | Result depends on timing of threads | Two writes of 11 |
| Atomic add | Read-modify-write that cannot be split | One thread at a time |
| Warp | A group of 32 GPU threads that run together | $k = 32$ |
| Privatised histogram | Each block keeps its own bins, merged later | Shared memory copy |

## Balancing Subtrees: LPT Scheduling

- After partitioning, the next challenge is how to balance the subtrees.
- Some branches have little depth. Some have a huge depth.
- This is the next million-dollar question. The point is to look at every combination of what can go wrong.
- The first few levels show no problem. Later the independent subtrees may hold very different numbers of samples, because the samples change at each split.
- Equal numbers of assigned tasks do not mean equal workloads.
- Analogy: a manager has 8 projects and 3 engineering teams. Can the projects be distributed equally? The size of each project also matters.

### Idle workers and heterogeneous workers

- When the current load is complete, one processor, say P3, may finish early.
- It then simply waits, for example 5 seconds, for the rest.
- Better: load P3 with more work once it is done.
- The estimate is "finish in $N$ seconds" but P3 finishes faster than P1 and P2.
- If P1, P2 and P3 are identical, only the load size matters.
- If they are heterogeneous, their compute speed must be considered too.

### Makespan

- The makespan is the time taken for the last job to complete in a parallel system.
- It decides the latency. Everything runs in parallel, but one worker still delivers the final output.
- That is why the span matters, and the makespan is a measure of it.
- It cannot be shorter than the largest single task or the shared work:

$$C \;\ge\; \max\!\left(\max_j w_j,\ \ \frac{\sum_j w_j}{P}\right)$$

- $w_j$: processing time of task $j$.
- $P$: number of workers.
- $C$: the makespan.
- In words: no schedule beats the biggest task, and none beats an even split of all the work.
- The aim is to reduce the makespan, as close to this lower bound as possible.
- Scheduling like this was a very hot topic in grid computing. Cloud computing replaced grid as hardware scaled up.
- From the algorithm side the goal is the same: all workers fully utilised.

### Longest Processing Time First (LPT)

<Infographic
  src="/img/bits-mlso-m/s4-lpt-greedy-step.png"
  alt="Bars of current load: P1 at 9 s, P2 at 7 s, P3 at 6 s, and a dashed next task of 5 s joining P3, the least loaded."
  caption="Where to look: 1. the three current loads. 2. the dashed 5 s task goes to P3. 3. large tasks first leave small ones to even out the ends."
/>

<Infographic
  src="/img/bits-mlso-m/s4-lpt-small-vs-large.png"
  alt="Tasks 5, 1, 1, 1, 1, 1 on two processors: small first gives a makespan of 7, large first (LPT) gives 5."
  caption="Where to look: 1. small first leaves the 5 for last: 7. 2. LPT places the 5 first: 5, the optimum."
/>

<Infographic
  src="/img/bits-mlso-m/s4-lpt-cost.png"
  alt="LPT cost: sort tasks in O(k log k), keep a min-heap of P loads, pop the minimum and add a task in O(log P)."
  caption="Where to look: 1. the sort. 2. the heap. 3. the total O(k log k + k log P), small next to building the subtrees."
/>

:::note From the slides
- Slide 12 bounds the optimum and LPT. The optimal makespan satisfies $C^* \ge \max\left(\tfrac{1}{P}\sum_j w_j,\ \max_j w_j\right)$.
- In words: no schedule beats perfect sharing, and no schedule beats the largest single task.
- LPT is within Graham's ratio: $C_{\text{LPT}} \le \left(\tfrac{4}{3} - \tfrac{1}{3P}\right) C^*$, which is 1.22 for $P = 3$ and approaches 1.33 for large $P$.
- In words: LPT is never more than a third worse than the best possible schedule.
:::

- LPT scheduling is a research result: someone studied the problem and gave a rule.
- Rule:
  1. Sort the tasks by duration, longest first.
  2. Give the next task to the processor with the smallest current load.
- Why: a large task given late goes to some processor and takes a long time. A small task given late fits into a gap.
- LPT guarantees a short makespan by giving the longest tasks first.
- Cost: sorting has its own time. The total for $K$ subtrees becomes $K \log K$ for the sort plus $K \log P$ to find the least-loaded worker with a heap. This part may go slightly over your head; the idea is what matters.
- Round robin, for comparison: task 1 goes to P1, task 2 to P2, task 3 to P3, task 4 back to P1, and so on, in the order given.
  - LPT is like round robin on a list sorted from the largest task to the smallest, but it always picks the least-loaded worker.

## Scheduling Eight Subtrees

<Infographic
  src="/img/bits-mlso-m/s4-eight-subtrees-bars.png"
  alt="Bars of loads on P1, P2 and P3: round robin 17, 15, 10; LPT 13, 15, 14; optimal 14, 14, 14."
  caption="Where to look: 1. round robin's 17 s and idle P3. 2. LPT's 15 s. 3. the optimum, 14 s on every processor."
/>

:::note From the slides
- Slide 13 adds the top of the tree: the first 3 levels take 6 s serially and run feature-parallel on 3 cores at 80% efficiency, so $6/(3 \times 0.8) = 2.5$ s.
- Whole-tree speedup $S = (6 + 42)/(2.5 + C)$: round robin $48/19.5 = 2.46$, LPT $48/17.5 = 2.74$, optimum $48/16.5 = 2.91$.
- The optimal split is {9, 5}, {7, 4, 3}, {6, 5, 3}, all 14 s. LPT's 15 s is within its guarantee: $(4/3 - 1/9) \times 14 = 17.1$.
:::

1. Sizes (seconds): 9, 7, 6, 5, 5, 4, 3, 3. Total 42, three workers.
2. Lower bound: $\max(9,\ 42/3) = 14$.
3. Round robin in the given order: P1 gets 9, 5, 3 so $9 + 5 + 3 = 17$. P2 gets 7, 5, 3 so 15. P3 gets 6, 4 so 10. Makespan 17.
4. LPT: take 9 to P1, 7 to P2, 6 to P3. Next 5 goes to the least loaded (P3, load 6), making 11. Next 5 goes to P2 (7), making 12. Next 4 goes to P1 (9), making 13. Next 3 goes to P3 (11), making 14. Last 3 goes to P2 (12), making 15. Makespan 15.
5. The makespan drops from 17 to 15.
6. Makespan can be a time in seconds or just a number; in research it is common to set each task size to a unique number.

- In words: handing out the big pieces first leaves the little pieces to even things out, so the three finish at 13, 15 and 14 instead of 17, 15 and 10.

```python
import heapq
import itertools

def lpt(tasks, p):
    loads = [(0, i) for i in range(p)]
    heapq.heapify(loads)
    assign = [[] for _ in range(p)]
    for w in sorted(tasks, reverse=True):
        load, i = heapq.heappop(loads)
        assign[i].append(w)
        heapq.heappush(loads, (load + w, i))
    return assign

w = [9, 7, 6, 5, 5, 4, 3, 3]
P = 3
rr = [sum(w[i::P]) for i in range(P)]
la = lpt(w, P)
ll = [sum(a) for a in la]
best = min(max(sum(w[i] for i in range(len(w)) if lab[i] == q) for q in range(P)) for lab in itertools.product(range(P), repeat=len(w)))
print("tasks:", w, " total:", sum(w))
print("lower bound max(max w, sum/P) =", max(max(w), sum(w) / P))
print("round robin loads", rr, "makespan", max(rr))
print("LPT assignment", la, "loads", ll, "makespan", max(ll))
print("optimal makespan", best)
small_first = [0] * 2
for t in [1, 1, 1, 1, 1, 5]:
    small_first[small_first.index(min(small_first))] += t
print("tasks 5,1,1,1,1,1 on 2 workers: smallest first", max(small_first), " LPT", max(sum(a) for a in lpt([5, 1, 1, 1, 1, 1], 2)))
print("LPT sort cost for K=8 tasks: K log2 K =", 8 * 3)
```

**Reading the output**

- The lower bound is 14.0. Round-robin loads are 17, 15, 10 (makespan 17).
- LPT gives loads 13, 15, 14 (makespan 15), assigned as [9, 4], [7, 5, 3], [6, 5, 3].
- A brute-force search over all $3^8$ assignments finds an optimal makespan of 14.
- So LPT is 1 above the optimum here, and round robin is 3 above.
- On the tasks 5, 1, 1, 1, 1, 1 with two workers: smallest first gives 7, LPT gives 5.
- Sorting 8 tasks costs about $8 \log_2 8 = 24$ steps.
- Failure case: LPT does not always reach the optimum (here 15 against 14). It is a guarantee of closeness, not of the best.

**Line by line**

- `heapq` keeps the least-loaded worker on top, so each assignment costs $\log P$.
- `itertools.product(range(P), repeat=len(w))` tries every assignment of 8 tasks to 3 workers. It is only feasible for tiny cases.

### Lab: LPT against round robin

<MlsoSchedulingLab />

```python
tasks = [4, 4, 3, 3, 2]
P = 3

def run(order):
    loads = [0] * P
    for t in order:
        g = loads.index(min(loads))
        loads[g] += t
    return loads

rr = [0] * P
for i, t in enumerate(tasks):
    rr[i % P] += t
lpt = run(sorted(tasks, reverse=True))
print("round robin loads:", rr, "makespan", max(rr))
print("LPT loads:", lpt, "makespan", max(lpt))
print("lower bound: max(%d, %.2f) = %.2f" % (max(tasks), sum(tasks) / P, max(max(tasks), sum(tasks) / P)))
```

**Reading the output**

- With tasks 4, 4, 3, 3, 2 hours on three GPUs, round robin gives loads 7, 6, 3 (makespan 7).
- LPT gives loads 6, 4, 6 (makespan 6).
- The lower bound is $\max(4, 16/3) = 5.33$, so 6 is within one hour of it.

**What each control does**

- Play, Step, Reset: place one trial per step.
- Rule: round robin or longest first (LPT).
- The status line shows loads and the makespan so far; the dashed line marks the final makespan.

**Try it yourself**

1. Choose LPT and press Play to the end. The makespan is 6 h.
2. Switch to round robin and play again. The makespan is 7 h and GPU3 only works for 3 h.
3. Compare with the lower bound 5.33 h: LPT misses it by 0.67 h, round robin by 1.67 h.

## Building Histograms on a GPU

<Infographic
  src="/img/bits-mlso-m/s4-gpu-atomic-collisions.png"
  alt="Eight threads t1 to t8 writing to six bins: t1 and t3 both hit bin b2 and t5 and t7 both hit b4, shown in red."
  caption="Where to look: 1. the threads on top. 2. the bins below. 3. the two red bins where atomic adds must take turns."
/>

- Building a histogram saves time significantly.
- In real time, thousands of GPU threads process samples at once, and many may update the same histogram bin.
- Example: a bin holds 10. Two threads both read 10, each adds 1 and each writes 11.
- The correct final value is $10 + 1 + 1 = 12$. One update is lost.
- This is a race condition: the result depends on the order in which threads run.
- The cure is atomic addition.
  - Atomic addition makes the read-modify-write indivisible against competing updates.
  - While one thread is reading and writing the bin, the other cannot update it.
- The cost: contention may serialise the whole group, because the threads queue up.

### How many collisions?

- A warp is a group of 32 threads on a GPU. GPU architecture is covered later.
- Take $k$ threads choosing independently and uniformly among $B$ bins.
- The number of thread pairs is $k(k-1)/2$.
- Each pair picks the same bin with probability $1/B$.
- So the expected number of colliding pairs is

$$E[\text{colliding pairs}] \;=\; \frac{k(k-1)}{2}\cdot\frac{1}{B}$$

- $k$: threads active at once.
- $B$: bins.
- In words: the more threads and the fewer bins, the more pairs land together, and the pairs grow with the square of $k$.
- For a skewed histogram, where bin $b$ is hit with probability $p_b$, replace $1/B$ by $\sum_b p_b^2$.
- Example with 256 bins: 70 percent of the data falls in one bin and the remaining 30 percent is spread over the other 255.
  - $\sum p_b^2 = 0.7^2 + 0.3^2/255 = 0.49 + 0.00035 \approx 0.49$.
  - So about half of all pairs collide.
- Being able to compute this lets you see why a program does not scale and fix the cause.
- Data correctness and feature engineering matter here. Any machine learning algorithm works best when the data is not heavily skewed. Positively or negatively skewed data means contention.

```python
import numpy as np

k, bins = 32, 256
pairs = k * (k - 1) // 2
print("pairs among 32 threads:", pairs)
print("uniform: expected colliding pairs = %d / %d = %.4f" % (pairs, bins, pairs / bins))
sum_p2 = 0.7**2 + 255 * (0.3 / 255) ** 2
print("70 percent in one bin: sum p_i^2 = 0.49 + 0.09/255 = %.5f" % sum_p2)
print("skewed: expected colliding pairs = %d x %.5f = %.2f" % (pairs, sum_p2, pairs * sum_p2))
rng = np.random.default_rng(11)

def simulate(p, rounds=20000):
    total = 0
    for _ in range(rounds):
        counts = np.bincount(rng.choice(bins, size=k, p=p), minlength=bins)
        total += (counts * (counts - 1) // 2).sum()
    return total / rounds

uniform = np.full(bins, 1 / bins)
skew = np.full(bins, 0.3 / 255)
skew[0] = 0.7
print("simulated uniform: %.3f" % simulate(uniform))
print("simulated skewed:  %.2f" % simulate(skew))
counter = 10
reads = [counter, counter]
counter = reads[0] + 1
counter = reads[1] + 1
print("two unsynchronised increments of 10 give", counter, "instead of 12")
```

**Reading the output**

- 32 threads give 496 pairs.
- Uniform over 256 bins: $496 / 256 = 1.9375$ colliding pairs per round.
- 70 percent in one bin: $\sum p_b^2 = 0.49035$, so $496 \times 0.49035 = 243.22$ pairs.
- The simulation (20 000 rounds) gives 1.952 uniform and 243.35 skewed, close to the formulas.
- The skew makes collisions about 126 times worse.
- Two unsynchronised increments of 10 give 11 instead of 12: the lost update.
- Failure case: adding bins does not cure a skewed histogram. With 1024 bins and 70 percent hot the expected pairs are still about 243.

**Line by line**

- `rng.choice(bins, size=k, p=p)` draws the bin of each of the 32 threads from the given probabilities.
- `counts * (counts - 1) // 2` counts the colliding pairs inside each bin.
- `skew[0] = 0.7` puts the hot bin in position 0 and spreads the rest evenly.

<MlsomCollisionLab />

**What each control does**

- Play, Step, Reset: sweep the thread count from 2 to 64.
- Threads $k$: how many threads update the histogram together.
- Bins $B$: number of histogram bins (16, 64, 256, 1024).
- Hot-bin share: percentage of samples in one bin. 0 means uniform.
- The status line shows pairs, skewed and uniform expectations.

**Try it yourself**

1. Keep the default $k = 32$, $B = 256$ and 70 percent. The status shows 243.22 skewed against 1.9375 uniform.
2. Set the hot share to 0. The skewed curve falls onto the uniform one: 1.9375.
3. Set $B = 1024$ with 70 percent hot. The skewed value only moves from 243.22 to 243.08. More bins do not fix a hot bin.
4. Set the hot share to 0 and sweep $k$ to 64: 7.875 pairs, about 4.06 times the value at 32, since pairs grow with $k^2$.

### Privatised histograms

<Infographic
  src="/img/bits-mlso-m/s4-gpu-global-vs-private.png"
  alt="Left: three blocks all updating one histogram in global memory, causing contention. Right: each block updates its own histogram in shared memory, then one merge."
  caption="Where to look: 1. the red single histogram on the left. 2. the per-block histograms on the right. 3. the global HBM versus on-chip shared memory boxes below."
/>

- Privatised histograms use local accumulation followed by merging.
- Split the samples into blocks. Each block accumulates its own counts locally, since subtrees may cross block boundaries.
- Then the local histograms are merged into the global one.
- The GPU worries about concurrency, memory bandwidth and contention.
- Memory levels matter:
  - global memory (HBM) has higher latency;
  - shared memory has lower latency than HBM;
  - private memory is a small cache, the fastest.
- Counting in the fast private memory removes most atomic collisions on the slow global memory.

## Common mistakes

- Mistake: balancing by the number of tasks.
  - Why it feels right: equal counts look fair.
  - Do instead: balance by the sum of work, using LPT or similar.
- Mistake: handing out tasks smallest first.
  - Why it feels right: finish easy ones quickly.
  - Do instead: biggest first. A big task left to the end sets the makespan.
- Mistake: expecting atomics to make a skewed histogram fast.
  - Why it feels right: atomics make it correct.
  - Do instead: correctness and speed differ. Use private histograms and merge them.
- Mistake: adding bins to cure contention.
  - Why it feels right: more bins means fewer collisions for uniform data.
  - Do instead: check the data skew first. A hot bin stays hot.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Define the makespan.</summary>

- The time until the last job finishes in a parallel system.
- It decides the latency of the whole computation.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Tasks of 6, 2, 2 on two workers. Give the lower bound.</summary>

- $\max(6,\ 10/2) = 6$.
- The biggest task sets the bound.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Schedule 8, 6, 5, 4, 3 on two workers with LPT. What is the makespan?</summary>

- 8 to W1, 6 to W2, 5 to W2 (load 6 less than 8), making 11.
- 4 to W1 (8), making 12; 3 to W2 (11), making 14.
- Loads 12 and 14. Makespan 14. The lower bound is $\max(8,\ 26/2) = 13$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Expected colliding pairs for 16 threads uniformly over 64 bins?</summary>

- Pairs: $16 \times 15 / 2 = 120$.
- Expected: $120 / 64 = 1.875$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does a lost update happen without an atomic add?</summary>

- Two threads read the same old value, each adds 1, each writes the same result.
- The second write overwrites the first, so one increment is lost.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A histogram has 80 percent of samples in one of 100 bins and the rest uniform. Compute $\sum p^2$ and the expected pairs for 32 threads.</summary>

- Rest: 20 percent over 99 bins, so each is $0.2/99$.
- $\sum p^2 = 0.64 + 99 \times (0.2/99)^2 = 0.64 + 0.04/99 = 0.6404$.
- Pairs: $496 \times 0.6404 = 317.6$.

</details>

## Go deeper

- Graham's analysis of list scheduling gives the guarantee for LPT. It was not re-opened for these notes.
- Related: [Data-level parallelism](/docs/bits/ml-system-optimization/session-2/data-level-parallelism) and [GPGPUs](/docs/bits/ml-system-optimization/session-3/gpgpus) in the other set.

## Check yourself

- I can compute a round-robin and an LPT makespan.
- I can state and use the lower bound on the makespan.
- I can compute expected collisions for uniform and skewed bins.

## Where to go next

- Next: [Random forest at scale](/docs/bits/mlso-madhusudhanan/session-4/random-forest-at-scale).
- Related: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).
