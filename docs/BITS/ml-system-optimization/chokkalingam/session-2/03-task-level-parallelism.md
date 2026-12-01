---
id: bits-mlso-s2-task-level-parallelism
title: "Task-level parallelism: running different jobs at the same time"
sidebar_label: "3 · Task-level parallelism"
sidebar_position: 3
slug: /bits/ml-system-optimization/session-2/task-level-parallelism
description: "How independent tasks overlap, why parallel time is set by the longest task, how to measure load imbalance and makespan, how greedy scheduling is bounded, and why tiny tasks waste time on coordination."
tags: [bits, ml-system-optimization]
---

**In one line.** With m independent tasks, serial time is the sum of the task times, parallel time is the longest task, and imbalance, scheduling and coordination decide how close you get.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- This chapter follows the class meeting of 1 November 2026 and deck 2 (task-level parallelism), from the definition to the cost of coordination.
- Both code blocks were run with Python 3.12 using only the standard library.
- The task times, GPU loads and overheads are assumed values from the deck.
- The explanation of the greedy upper bound is the deck's argument, written out step by step; the numeric LPT ratio to the lower bound is an added check.
:::

:::tip Before you start
- You should know the overhead term: see [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model).
- You should know the contrast with DLP: see [Data-level parallelism](/docs/bits/ml-system-optimization/session-2/data-level-parallelism).
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - compute serial and parallel time and the speedup for independent tasks;
  - compute the load balance ratio and the efficiency it implies;
  - build round-robin and longest-first schedules and compare their makespans.
:::

## In 30 seconds

- Everyday example: after a training run you must evaluate (5 s), export (3 s) and upload (2 s). Three people do them at once and you wait 5 seconds, not 10.
- The slowest job decides when you are done.
- Analogy: a relay of cooks in a kitchen, each on a different dish; dinner is served when the slowest dish is ready.
- If one person gets far more work, the others finish early and wait.
- If the jobs are tiny, the time spent handing them out can exceed the work itself.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| TLP | Task-level parallelism: different tasks at once | CPU loads batch k+1 while GPU trains on batch k |
| Task | One unit of independent work | Evaluate the model |
| Critical path | The longest chain of work that cannot be split | The 5 s evaluation |
| Load balance ratio (LBR) | Slowest time over mean time | 150 / 100 = 1.5 |
| Makespan | Finish time of the busiest processor | 7 h |
| Round-robin | Deal tasks out in turn, ignoring load | Task i to processor $((i-1) \bmod p) + 1$ |
| LPT | Longest processing time first | Sort descending, give to the least loaded |
| Granularity | How big each task is | 1 ms job in 1,000 pieces is too fine |

## What task-level parallelism is

- Task-level parallelism (TLP) runs different, independent tasks concurrently.
- They run typically as threads or processes on separate cores.
- Unlike DLP, the tasks may execute different code on different data.
- DLP repeats one operation across data. TLP overlaps different jobs. It works best when the tasks can proceed independently.

### Examples in ML systems

- **Inference server:** one thread tokenizes incoming requests, the GPU runs the model on the current batch, and another thread writes responses and logs.
- **Training pipeline:** while the GPU trains on batch $k$, CPU workers load and preprocess batch $k+1$.
- These are two different tasks performed at the same time. That is task-level parallelism.

### Overlap in a training pipeline

| Step | CPU | GPU |
| --- | --- | --- |
| 1 | load 1 | idle |
| 2 | load 2 | train 1 |
| 3 | load 3 | train 2 |
| 4 | load 4 | train 3 |

- From the second step on, loading batch $k+1$ on the CPU overlaps training on batch $k$ on the GPU.
- The loading time is hidden: it leaves the critical path.

### DLP and TLP compared

| | DLP | TLP |
| --- | --- | --- |
| Unit of work | Data element | Distinct task |
| Scales with | Data size $n$ | Number of tasks $m$ |
| Main limit | Data movement | Longest task |

- With $m$ independent tasks, at most $m$ processors can be busy. With only 3 tasks, a 4th processor has nothing to do.
- DLP's parallelism grows with the data size. TLP's is fixed by the number of tasks.

## Serial adds, parallel takes the maximum

- Take $m$ independent tasks with times $t_1, \dots, t_m$. On one processor they run back to back, so their times add:

$$T_{\text{serial}} = \sum_{i=1}^{m} t_i$$

- In words: one processor does them one after another.
- With $p \ge m$ processors, one per task, all tasks start together and the job ends with the longest:

$$T_{\text{parallel}} = \max_i t_i$$

- In words: the slowest task sets the finish time. With 100 tasks, if task 5 is slowest, its time is the total time.

$$S = \frac{\sum_i t_i}{\max_i t_i} \le m$$

- In words: speedup is total work divided by the longest task, and it can never exceed the number of tasks.
- The longest task is indivisible, so it is a floor on the parallel time: the critical path of a set of independent tasks.

**Worked example.** Three jobs after a training run: evaluation (5 s), export (3 s) and upload (2 s).

1. Serial: $5 + 3 + 2 = 10$ s.
2. Parallel: $\max(5, 3, 2) = 5$ s, assuming no overhead.
3. Processors 2 and 3 are idle for 2 s and 3 s.
4. $S = 10/5 = 2$, which is less than 3, because the 5 s job alone is half of the total work.

- Parallel time can never drop below the longest indivisible task.

## Load balance: when one GPU gets more work

- The parallel tasks should be divided as evenly as possible.
- If one GPU gets much more work than the others, the faster GPUs finish early and sit idle.
- The overall completion time is controlled by the busiest processor.
- Good balance keeps the processors busy for roughly the same amount of time.
- With three GPUs, if GPU 1 and GPU 2 get the same load but GPU 3 gets much more, the balance is poor. Divide the tasks about equally and the balance is good.

**Quantities.** With $m$ tasks on $m$ processors the balanced time is the mean task time:

$$\bar t = \frac{1}{m}\sum_{i=1}^{m} t_i$$

- In words: the time the job would take if work were spread perfectly.
- The load balance ratio compares the actual time with that ideal:

$$\mathrm{LBR} = \frac{\max_i t_i}{\bar t} \ge 1$$

- In words: how many times longer than perfect the step takes. LBR = 1 means perfect balance.
- Since $S = \sum t_i / \max t_i = m\bar t / \max t_i$, the efficiency $E = S/m$ is

$$E = \frac{\bar t}{\max_i t_i} = \frac{1}{\mathrm{LBR}}$$

- In words: with as many tasks as processors, efficiency is the reciprocal of the imbalance.

**Worked example.** A batch of 300 samples is split 150, 100 and 50 across 3 GPUs at 1 ms per sample (for instance one GPU received the long sequences).

1. $\bar t = 300/3 = 100$ ms. The step takes $\max t_i = 150$ ms.
2. $\mathrm{LBR} = 150/100 = 1.5$.
3. GPU 1 is idle for 50 ms and GPU 2 for 100 ms: 150 of 450 GPU-ms, one third, wasted per step.
4. $E = 1/1.5 \approx 0.67$.

- Every step runs LBR times longer than a balanced one, and efficiency falls to $1/\mathrm{LBR}$.

## Scheduling more tasks than processors

- A processor has a limit on what it can handle. Suppose only 2 processors exist and there are 10 tasks.
- A scheduler decides which task each processor runs next. This is needed whenever there are more tasks than processors.
- A system schedules more tasks than it has processors to keep processors busy as tasks finish.
- With $m > p$ tasks, a schedule assigns each task to a processor. Let $A_j$ be the set of tasks on processor $j$. The makespan is the finish time of the busiest processor:

$$T_{\text{parallel}} = \max_{1 \le j \le p} \sum_{i \in A_j} t_i$$

- In words: add up each processor's tasks and take the largest total.

**Two assignment rules.**

- **Round-robin:** task $i$ goes to processor $((i-1) \bmod p) + 1$, ignoring the loads. It assigns the tasks in order.
- **Longest processing time first (LPT):** sort tasks by decreasing time and give each to the least-loaded processor. A duration-aware method like this assigns longer tasks to the least-loaded processor.
- The aim is to reduce idle time and finish the tasks soon.

**Worked example.** Five hyperparameter trials of 4, 4, 3, 3 and 2 hours on 3 GPUs.

| Step | Assignment | Loads (GPU1, GPU2, GPU3) |
| --- | --- | --- |
| 1 | 4 h to GPU1 | (4, 0, 0) |
| 2 | 4 h to GPU2 | (4, 4, 0) |
| 3 | 3 h to GPU3 | (4, 4, 3) |
| 4 | 3 h to GPU3 | (4, 4, 6) |
| 5 | 2 h to GPU1 | (6, 4, 6) |

- Round-robin puts 4 and 3 on GPU1, so GPU1 carries 7 h: makespan 7 h.
- LPT balances the loads at 6, 4 and 6 h: makespan 6 h.
- Ties go to the lower-numbered GPU.
- The same hardware finishes an hour earlier purely from better scheduling.

import MlsoSchedulingLab from '@site/src/components/viz/MlsoSchedulingLab';

## Watch the two rules place the tasks

<MlsoSchedulingLab />

**What each control does**

- **Play, Step, Reset:** place the next trial, one per tick.
- **rule:** round-robin deals tasks out in turn; LPT gives the longest remaining task to the least-loaded GPU.

**Try it yourself**

1. Choose round-robin and press Play to the end.
   - GPU1 carries 4 + 3 = 7 h, so the makespan is 7 h.
2. Choose longest first (LPT) and press Play to the end.
   - Loads are 6, 4 and 6 h, so the makespan is 6 h on the same GPUs.
3. Compare with the lower bound of 5.33 h.
   - No whole-task schedule can reach it, because tasks cannot be split.

## How good can a schedule be?

- A schedule is judged by its makespan: the time when the last processor finishes.
- A good schedule keeps the finish time close to the ideal time. If they are nearly equal, the scheduling algorithm is efficient.

### A lower bound for any schedule

$$T_{\text{OPT}} \ge \max\!\left(\frac{1}{p}\sum_i t_i,\ \max_i t_i\right)$$

- In words: no schedule beats the total work spread evenly over $p$ processors, and none beats the longest single task.
- Here $T_{\text{OPT}}$ is the makespan of an optimal schedule.
- These two limits show whether a schedule is good or whether a more efficient one is needed.

:::note Correction
The lower bound is a limit on the best possible finish time. It cannot be below the total work divided by $p$, and it cannot be below the duration of the longest task. The longest task is a floor, not something the time must be less than.
:::

### An upper bound for greedy scheduling

- Greedy rule: whenever a processor becomes free it takes the next task.
- Let task $j$ finish last, starting at $s_j$.

**The argument.**

1. Before $s_j$, every processor was busy. Otherwise task $j$ would have started earlier.
2. So $p\,s_j$ cannot exceed the work of the other tasks:

$$s_j \le \frac{1}{p}\sum_{i \ne j} t_i \le \frac{1}{p}\sum_i t_i$$

3. Add the duration $t_j \le \max t_i$ and apply the lower bound:

$$T_{\text{greedy}} = s_j + t_j \le \frac{1}{p}\sum_i t_i + \max_i t_i \le 2\,T_{\text{OPT}}$$

- In words: greedy is never worse than twice the optimum. This is Graham's 1966 result. LPT tightens it to 4/3 (Graham, 1969).

| Tuning example (16 h, $p = 3$) | Time |
| --- | --- |
| Lower bound | $\max(16/3, 4) = 5.3$ h |
| LPT | 6 h |
| Greedy bound | $16/3 + 4 = 9.3$ h |

## The cost of coordination

- Parallel work has costs beyond computation. Processors may need to communicate, synchronize, wait for a result or schedule a task.
- If tasks are very small, coordination can take more time than the useful work.
- Split the work only when the benefit is greater than the overhead.
- With coordination cost, the parallel time gains the overhead term from the first chapter:

$$T_{\text{parallel}} = \max_i t_i + T_{\text{overhead}}, \qquad S = \frac{\sum_i t_i}{\max_i t_i + T_{\text{overhead}}}$$

- In words: overhead sits in the denominator, so every millisecond of coordination directly lowers the speedup.
- In distributed ML, $T_{\text{overhead}}$ comes from:
  - communication, such as the gradient all-reduce between GPUs;
  - synchronization, such as all GPUs waiting at a barrier before the optimizer step;
  - scheduling and runtime overhead: task creation, worker scheduling, context switching and kernel launches.
- Strictly, only the first two are coordination. The third is the cost of running many tasks at all.

**Worked example.** The three jobs had $S = 10/5 = 2$. Add $T_{\text{overhead}} = 1$ s: $S = 10/6 \approx 1.7$.

### Granularity

- If a master process creates $k$ tasks one after another, each costing $o$:

$$T_{\text{overhead}} = k\,o$$

- In words: the overhead is paid once per task.
- Take a 1 ms job split into $k = 1{,}000$ tasks with $o = 0.01$ ms. The overhead is 10 ms, ten times the work itself.
- Tasks must be coarse enough that their work outweighs their overhead.

## Code you can run

- Block 1 reproduces the serial and parallel times, the load balance ratio and the granularity table.

```python
tasks = {"evaluation": 5.0, "export": 3.0, "upload": 2.0}
times = list(tasks.values())
t_serial = sum(times)
t_parallel = max(times)
print("T_serial =", t_serial, " T_parallel =", t_parallel, " S =", t_serial / t_parallel)
print("idle seconds per processor:", [t_parallel - t for t in times])
print("with 1 s overhead: S =", round(t_serial / (t_parallel + 1.0), 3))
print("4s and 7s tasks: parallel time =", max(4, 7), " serial =", 4 + 7)

print()
loads = [150, 100, 50]
mean = sum(loads) / len(loads)
lbr = max(loads) / mean
print("mean =", mean, " max =", max(loads), " LBR =", lbr, " E =", round(1 / lbr, 3))
idle = [max(loads) - x for x in loads]
print("idle ms:", idle, " share of GPU-ms:", round(sum(idle) / (3 * max(loads)), 3))

print()
print("task time of a 1 ms job split into k tasks, o = 0.01 ms each")
for k in (1, 10, 100, 1000):
    overhead = k * 0.01
    print(f"k={k:5d}  overhead={overhead:7.2f} ms  overhead/work={overhead / 1.0:6.2f}")
```

**Reading the output.**

- $T_{\text{serial}} = 10.0$, $T_{\text{parallel}} = 5.0$ and $S = 2.0$. Idle times are 0, 2 and 3 s.
- With 1 s of overhead, $S = 1.667$.
- The 4 s and 7 s tasks give a parallel time of 7, not 11.
- LBR is 1.5 and efficiency 0.667. Idle times are [0, 50, 100] ms, one third (0.333) of the GPU time.
- Overhead grows from 0.01 ms for 1 task to 10.00 ms for 1,000 tasks, ten times the 1 ms of work.
- A wrong run would show LBR below 1 or a speedup above the task count.

**Line by line.**

- `max(loads) / mean` is the load balance ratio.
- `sum(idle) / (3 * max(loads))` is idle GPU time as a share of all GPU time in the step.
- The loop multiplies `k` by 0.01 ms because overhead is per task.

Block 2 builds both schedules for the five trials and prints the LPT trace and the bounds.

```python
def makespan(assign, times):
    return max(sum(times[i] for i in jobs) for jobs in assign)

def round_robin(times, p):
    assign = [[] for _ in range(p)]
    for i in range(len(times)):
        assign[i % p].append(i)
    return assign

def lpt(times, p):
    assign = [[] for _ in range(p)]
    loads = [0.0] * p
    steps = []
    for i in sorted(range(len(times)), key=lambda k: -times[k]):
        j = loads.index(min(loads))
        assign[j].append(i)
        loads[j] += times[i]
        steps.append((times[i], j + 1, tuple(loads)))
    return assign, steps

times = [4, 4, 3, 3, 2]
p = 3
rr = round_robin(times, p)
print("round-robin loads:", [sum(times[i] for i in jobs) for jobs in rr], " makespan:", makespan(rr, times))
a, steps = lpt(times, p)
for s in steps:
    print("task", s[0], "h -> GPU", s[1], " loads", s[2])
print("LPT loads:", [sum(times[i] for i in jobs) for jobs in a], " makespan:", makespan(a, times))

total = sum(times)
lower = max(total / p, max(times))
greedy_bound = total / p + max(times)
print()
print("total work:", total)
print("lower bound max(total/p, longest):", round(lower, 2))
print("greedy upper bound total/p + longest:", round(greedy_bound, 2))
print("LPT / lower bound:", round(makespan(a, times) / lower, 3), " round-robin / lower bound:", round(makespan(rr, times) / lower, 3))
```

**Reading the output.**

- Round-robin loads are [7, 6, 3], makespan 7.
- The LPT trace matches the table: loads (4,0,0), (4,4,0), (4,4,3), (4,4,6), (6,4,6), makespan 6.
- Total work is 16. The lower bound is 5.33 and the greedy upper bound is 9.33, as in the table.
- LPT is 1.125 times the lower bound and round-robin is 1.312 times.
- The lower bound is not always reachable. Tasks cannot be split and every duration is a whole number of hours, so any makespan is a whole number at least 5.33. That means at least 6 h, and LPT reaches it.
- Failure case: round-robin ignores load and put 4 h and 3 h together.

**Line by line.**

- `loads.index(min(loads))` picks the least-loaded processor, with ties to the lowest index.
- `sorted(range(len(times)), key=lambda k: -times[k])` orders tasks longest first.
- `i % p` in `round_robin` is the zero-based form of $((i-1) \bmod p) + 1$.

## Common mistakes

1. **Adding task times for the parallel time.**
   - Why it feels right: all the work still has to be done.
   - What to do: with a processor per task, take the maximum. The 4 s and 7 s tasks take 7 s, not 11.
2. **Expecting speedup equal to the task count.**
   - Why it feels right: three tasks on three processors.
   - What to do: use $\sum t_i / \max t_i$. Here it is 2, not 3.
3. **Ignoring imbalance.**
   - Why it feels right: the total work is the same.
   - What to do: compute LBR. A 150 / 100 / 50 split wastes a third of the hardware.
4. **Using round-robin for uneven tasks.**
   - Why it feels right: it is fair in count.
   - What to do: use a load-aware rule such as LPT. It saved an hour here.
5. **Splitting into tiny tasks.**
   - Why it feels right: more tasks means more parallelism.
   - What to do: keep each task's work larger than its overhead.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Two independent tasks take 4 s and 7 s. What is the ideal parallel completion time?</summary>

- The tasks run at the same time, so the longest decides: 7 s.
- Do not add them to get 11.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does TLP scale with, and what limits it?</summary>

- It scales with the number of tasks $m$.
- It is limited by the longest task, load imbalance and the task count.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Loads of 150, 100 and 50 ms. Find LBR and efficiency.</summary>

- Mean $= 100$ ms, max $= 150$ ms, $\mathrm{LBR} = 1.5$.
- $E = 1/1.5 \approx 0.67$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why is the 5 s evaluation job a limit on speedup even with unlimited processors?</summary>

- It is indivisible, so parallel time is at least 5 s.
- Total work is 10 s, so $S \le 10/5 = 2$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Show that greedy scheduling is within twice the optimum.</summary>

- Let task $j$ finish last and start at $s_j$. Before $s_j$ all $p$ processors were busy, so $s_j \le \frac{1}{p}\sum t_i$.
- The finish time is $s_j + t_j \le \frac{1}{p}\sum t_i + \max t_i$.
- Each term is at most $T_{\text{OPT}}$ by the lower bound, so the total is at most $2\,T_{\text{OPT}}$.

</details>

## Go deeper

- Graham (1966, 1969) gives the greedy 2-approximation and the LPT 4/3 bound. Hennessy and Patterson, Computer Architecture: A Quantitative Approach, covers thread-level parallelism. They are cited in the deck and were not re-opened for these notes.
- Add a sixth trial of 5 h to block 2 and see whether LPT still reaches the lower bound.

:::note Added for this site
The ratios of each schedule to the lower bound (1.125 and 1.312) and the remark that 5.33 h is unreachable with whole tasks were added for these notes.
:::

## Check yourself

- I can compute serial time, parallel time and speedup for independent tasks.
- I can compute the load balance ratio and the efficiency it implies.
- I can build a round-robin schedule and an LPT schedule and compare their makespans.
- I can state the lower bound and the greedy upper bound for a schedule.
- I can say when splitting into more tasks stops paying off.

## Where to go next

- Next: [Algorithm-specific parallelism and choosing a paradigm](/docs/bits/ml-system-optimization/session-2/algorithm-specific-and-choosing), where the algorithm's own structure decides the split.
- Related: [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model) for the overhead term used here.
