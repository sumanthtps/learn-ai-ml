---
id: bits-mlso-s1-throughput-latency
title: "Throughput, Latency and Little's Law"
sidebar_label: "2 · Throughput and latency"
sidebar_position: 2
slug: /bits/ml-system-optimization/session-1/throughput-and-latency
description: "The difference between work per second and time per task, why batching raises one and hurts the other, how Little's Law links load, rate and waiting time, and why latency explodes near full utilisation."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Throughput is how much work finishes per second, latency is how long one task takes, and Little's Law ties them to the number of tasks waiting inside the system.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows class meeting 1 (25 October 2026) and deck 1, from the car and bus picture through the core-metrics formulas.
- Previous chapter: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity). Next chapter: [Speedup, Amdahl's Law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- All three code blocks were run with Python 3.12.4 and numpy 2.5.5. Printed numbers are quoted as they came out.
- The queue simulation is an addition and is marked as such. It is a model on a computer, not a measurement of a real server.
- The batching numbers in the picture are illustrative, not measured on a real model.
:::

:::tip Before you start
- You should know what an algorithm's growth rate is: see [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
- Reading time: about 30 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - Compute throughput and latency from a task log.
  - Explain why batching can raise throughput and also raise latency.
  - Apply $L=\lambda W$ in either direction.
  - Say why a system near 100 percent utilisation has a very large waiting time.
:::

## In 30 seconds

- Everyday example: a railway ticket window. How many tickets it sells per hour is throughput. How long you wait in the line is latency.
- Analogy: a car leaves at once with one passenger. A bus waits until it has many passengers and then leaves. The bus carries more people per hour, but each person waits longer.
- More arrivals into a fixed machine make the line longer, and a longer line means a longer wait.
- Near full utilisation the wait does not rise gently. It shoots up.
- Low latency does not guarantee high throughput, and the reverse is also true.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Throughput | Tasks finished per unit time | 4 tasks per second |
| Latency | Time from the start of one task to its finish | 2 seconds |
| Batch | Several requests processed together | 32 requests on one GPU pass |
| Arrival rate, $\lambda$ | Tasks arriving per second | 5 requests per second |
| Load, $L$ | Average number of tasks inside the system | 20 requests |
| Residence time, $W$ | Average time a task spends in the system (latency) | 4 seconds |
| Service rate, $\mu$ | The most tasks the server can finish per second | 10 per second |
| Utilisation | Arrival rate divided by service rate, $\lambda/\mu$ | 0.9 means 90 percent busy |
| Saturation | The state where $\lambda$ approaches $\mu$ | The queue grows without limit |

## A car and a bus

<Infographic src="/img/bits-mlso/s1-car-bus-batching.png" alt="Left: a car with 1 seat leaves immediately, trip 10 minutes per person, low latency and low throughput. A bus with 50 seats waits to fill, trip 30 minutes per person, higher latency and huge throughput. Right: the same idea in model serving with illustrative numbers. Latency per request is 10 ms at batch 1 and 40 ms at batch 32. Requests per second are 100 at batch 1 and 800 at batch 32. Batching raises throughput 8 times but each user waits 4 times longer." caption="Compare the left and right halves: the bus is batch 32 and the car is batch 1." />

- The car has one seat and leaves at once. A trip is 10 minutes per person. Latency is low and throughput is low.
- The bus has 50 seats. It cannot run for one person, so the driver or conductor waits for it to fill, and one trip is 30 minutes per person.
- So latency is higher and throughput is higher.
- The same idea runs in model serving. The numbers in the picture are illustrative.
  - Batch 1: 10 ms per request, 100 requests per second.
  - Batch 32: 40 ms per request, 800 requests per second.
  - Batching raises throughput 8 times, but each user waits 4 times longer.
- **In words:** you buy more work per second by making each task wait.
- **Failure case:** if users are few, a batch of 32 never fills, so everyone waits for a bus that does not leave. Real systems cap the wait for a batch.

## Throughput

- Throughput is the number of tasks or operations completed per unit time.
- It measures system-wide productivity.

$$
\text{Throughput}=\frac{\text{Number of tasks completed}}{\text{Total time}}\qquad(\text{tasks per second})
$$

- In words: tasks done, divided by the time it took.
- **Worked example (a sequential system):**
  1. The CPU processes one task every 0.25 seconds.
  2. For 100 tasks the total time is $100\times0.25=25$ seconds.
  3. Throughput $=100/25=4$ tasks per second.
- In a parallel system the throughput can grow with the number of cores.
- The ideal case is linear scaling:

$$
\text{Throughput}_{\text{parallel}}=N\times\text{Throughput}_{\text{single core}}
$$

- In words: $N$ cores do $N$ times the work per second, if nothing gets in the way.
- Here $N$ is the number of cores or processors.
- **Failure case:** the formula is the ideal. The third chapter shows why real systems fall short of it.

## Latency

- Latency is the time taken to complete a single task from start to finish.
- A car ride from point A to point B is the example. The time it takes to get from A to B is the latency.

$$
\text{Latency}=\text{Finish time}-\text{Start time}
$$

- In words: when the task ended, minus when it began (when it arrived, for a task that waits first).
- **Worked example:**
  1. Task A starts at 0 s and finishes at 2 s. Latency $=2-0=2$ s.
  2. Task B starts at 1 s and finishes at 3 s. Latency $=3-1=2$ s.
  3. Both took 2 seconds. They overlapped in time, so the system did two tasks in 3 seconds.
- Low latency is not the same as high throughput. This is especially true in parallel systems, where throughput is $N$ times the single-core throughput regardless of how long one task takes.
- Batch processing can increase throughput while the latency of each task stays high.

## Code you can run: throughput and latency by hand

The next block reproduces the 4 tasks per second, the two 2-second latencies and the batching ratios.

```python
seconds_per_task = 0.25
tasks = 100
total_time = tasks * seconds_per_task
single = tasks / total_time
print("total time", total_time, "s; throughput", single, "tasks/s")
for cores in [1, 2, 4, 8]:
    print(cores, "cores, ideal throughput", cores * single, "tasks/s")

jobs = [("A", 0, 2), ("B", 1, 3)]
for name, start, finish in jobs:
    print("task", name, "latency", finish - start, "s")

batch_latency = {1: 10, 32: 40}
batch_rps = {1: 100, 32: 800}
print("batch 32 vs 1: throughput x", batch_rps[32] / batch_rps[1], "latency x", batch_latency[32] / batch_latency[1])
print("requests in flight L = rate x latency (seconds)")
for b in [1, 32]:
    print("batch", b, "L =", batch_rps[b] * batch_latency[b] / 1000)
```

Output:

```text
total time 25.0 s; throughput 4.0 tasks/s
1 cores, ideal throughput 4.0 tasks/s
2 cores, ideal throughput 8.0 tasks/s
4 cores, ideal throughput 16.0 tasks/s
8 cores, ideal throughput 32.0 tasks/s
task A latency 2 s
task B latency 2 s
batch 32 vs 1: throughput x 8.0 latency x 4.0
requests in flight L = rate x latency (seconds)
batch 1 L = 1.0
batch 32 L = 32.0
```

**Reading the output**

- 100 tasks at 0.25 s each take 25 s. That gives 4 tasks per second, as on the slide.
- The ideal parallel throughput is 4, 8, 16 and 32 tasks per second for 1, 2, 4 and 8 cores. It is just $N\times 4$.
- Both tasks show a latency of 2 s, even though they started at different times.
- Batching: throughput times 8, latency times 4.
- The last two lines apply the law of the next section. At batch 32, $800\times0.04=32$ requests are in flight, which equals the batch size. At batch 1 it is 1.

**Line by line**

- `batch_rps[b] * batch_latency[b] / 1000` converts the latency from milliseconds to seconds before multiplying by the rate.
- The ideal-throughput loop is a model. No real cores are used.

## The relationship: Little's Law

- Little's Law comes from queueing theory. It gives the relationship between throughput and latency.

$$
L=\lambda\cdot W
$$

- In words: the average number of tasks in the system equals the arrival rate times the average time each one stays.
- $L$ is the average number of tasks in the system (the system load).
- $\lambda$ is the arrival rate in tasks per second. It is closely related to throughput.
- $W$ is the average time spent in the system. That is the latency.
- Rearranged:

$$
W=\frac{L}{\lambda}
$$

- In words: latency is the number of tasks inside divided by how fast they arrive.

:::note Correction
$W$ is $L/\lambda$ (tasks in the system divided by the arrival rate). It is not "average task time divided by throughput". In a stable system the throughput equals the arrival rate, because everything that arrives is eventually finished.
:::

- **What happens when the arrival rate rises:**
  1. The arrival rate $\lambda$ goes up.
  2. The system resources stay fixed. The memory, the CPU and the cores do not grow just because more work arrives.
  3. Tasks begin to queue.
  4. The load $L$ rises, and so does the latency $W$.
- **Worked example (the quiz case):**
  1. A system processes 5 requests per second, with an average of 20 requests in the system.
  2. $W=L/\lambda=20/5=4$ seconds.
  3. Check: $\lambda W=5\times4=20=L$.
- Only three quantities are related by Little's Law: concurrency (the number in the system), throughput and response time.
- Accuracy, precision and recall are model-quality metrics. CPU, memory and storage belong to space. Neither group is linked by this law.
- **Failure case:** the law needs a stable system on average. If tasks arrive faster than they can be served for a long time, $L$ never settles.

## Throughput does not shrink latency

- Increasing throughput does not automatically reduce latency.
- Low latency does not mean high throughput either. Each follows its own rule.
- When the utilisation approaches 100 percent:
  - The queue length grows rapidly.
  - The waiting time increases.
  - The latency increases nonlinearly.
- In many queueing models, for example M/M/1 (one server, random arrivals, random service times):

$$
W=\frac{1}{\mu-\lambda}
$$

- In words: the time in the system is the reciprocal of the spare capacity, the service rate minus the arrival rate.
- $\mu$ is the service rate. $\lambda$ is the arrival rate.
- As $\lambda\to\mu$, $W\to\infty$. The latency grows dramatically near saturation.
- **Worked example ($\mu=10$ tasks per second):**
  1. At $\lambda=5$: $W=1/(10-5)=0.2$ s, which is 200 ms.
  2. At $\lambda=9$: $W=1/(10-9)=1$ s. The arrival rate rose 80 percent and the latency rose 5 times.
  3. At $\lambda=9.9$: $W=1/0.1=10$ s.
- **In words:** the last 10 percent of utilisation costs far more waiting than the first 90 percent.
- Real train booking is an example. When a booking window opens, requests arrive faster than they are served, utilisation reaches about 100 percent, and the waiting time shoots up.
- **Failure case:** M/M/1 assumes random arrivals and random service. A system with steady, evenly spaced arrivals queues less at the same utilisation.

## Code you can run: Little's Law and the M/M/1 formula

The next block applies $W=L/\lambda$ and then prints the M/M/1 waiting time for rising arrival rates.

```python
def littles_w(l_tasks, arrival_rate):
    return l_tasks / arrival_rate


print("quiz case: L = 20, lambda = 5 ->", littles_w(20, 5), "s")
print("L = lambda * W check:", 5 * 4)

mu = 10.0
print("mu =", mu, "tasks/s")
print("lambda, utilisation, W = 1/(mu-lambda) in ms, L = lambda*W")
for lam in [1, 5, 8, 9, 9.5, 9.9, 9.99]:
    w = 1 / (mu - lam)
    print(lam, f"{lam / mu:.3f}", round(w * 1000, 1), round(lam * w, 2))

print("lambda >= mu has no steady state:", "W undefined at lambda = 10")
```

Output:

```text
quiz case: L = 20, lambda = 5 -> 4.0 s
L = lambda * W check: 20
mu = 10.0 tasks/s
lambda, utilisation, W = 1/(mu-lambda) in ms, L = lambda*W
1 0.100 111.1 0.11
5 0.500 200.0 1.0
8 0.800 500.0 4.0
9 0.900 1000.0 9.0
9.5 0.950 2000.0 19.0
9.9 0.990 10000.0 99.0
9.99 0.999 100000.0 999.0
lambda >= mu has no steady state: W undefined at lambda = 10
```

**Reading the output**

- The quiz case gives 4 seconds and the check reproduces 20.
- At 10 percent utilisation the latency is 111.1 ms. At 50 percent it is 200 ms. At 90 percent it is 1000 ms.
- From 90 to 99 percent utilisation the latency goes from 1000 ms to 10,000 ms. That is a 10 times jump for 9 more points of utilisation.
- The load $L=\lambda W$ goes 0.11, 1, 4, 9, 19, 99, 999. At 99 percent utilisation the system holds 99 tasks on average. That is the queue growing.
- A wrong value, such as a latency that stays flat, would mean the model had been given spare capacity that does not exist.

**Line by line**

- `1 / (mu - lam)` is the whole model. It raises no error at $\lambda=\mu$ only because the loop never reaches it. The final `print` says so.
- `lam * w` applies Little's Law again, so the third column ties the two formulas together.

## Code you can run: checking the formula by simulation

:::note Added for this site
This block is not from the class. It checks the M/M/1 formula by simulating a queue, so you can see the formula is not just algebra.
:::

The next block simulates a single server with random arrivals and random service times and compares the mean time in the system with $1/(\mu-\lambda)$.

```python
import numpy as np

rng = np.random.default_rng(11)
mu = 10.0
jobs = 200_000
print("lambda, utilisation, simulated mean time in system (ms), formula 1/(mu-lambda) (ms)")
for lam in [5.0, 8.0, 9.0, 9.5]:
    arrivals = np.cumsum(rng.exponential(1 / lam, jobs))
    service = rng.exponential(1 / mu, jobs)
    finish = np.empty(jobs)
    previous = 0.0
    for i in range(jobs):
        start = max(arrivals[i], previous)
        previous = start + service[i]
        finish[i] = previous
    mean_w = (finish - arrivals).mean()
    print(lam, lam / mu, round(mean_w * 1000, 1), round(1000 / (mu - lam), 1))
```

Output:

```text
lambda, utilisation, simulated mean time in system (ms), formula 1/(mu-lambda) (ms)
5.0 0.5 198.5 200.0
8.0 0.8 501.7 500.0
9.0 0.9 1024.8 1000.0
9.5 0.95 1860.1 2000.0
```

**Reading the output**

- At 50 percent and 80 percent utilisation the simulation agrees with the formula within 1 percent: 198.5 against 200, and 501.7 against 500.
- At 95 percent the simulation gives 1860 ms against 2000 ms, 7 percent below. Averages converge slowly near saturation, which probably explains the gap. This was not tested with more seeds.
- All four rows show the same shape. The waiting time doubles from 90 to 95 percent utilisation in the formula (1000 to 2000 ms).
- The simulation is seeded with 11. A different seed gives different digits, with the same pattern.

**Line by line**

- `rng.exponential(1 / lam, jobs)` draws random gaps between arrivals with an average of $1/\lambda$ seconds. `np.cumsum` turns the gaps into arrival times.
- `start = max(arrivals[i], previous)` encodes the queue: a job starts when it has arrived and the server is free, whichever is later.
- `finish - arrivals` is each job's time in the system, waiting plus service.

## Core performance metrics at a glance

- Throughput, with its unit:

$$
\text{Throughput}=\frac{\text{Tasks completed}}{\text{Total time}}\quad(\text{tasks/sec})
$$

- In words: work done per second.
- Latency, with its unit:

$$
\text{Latency}=\text{Task completion time}-\text{Task arrival time}\quad(\text{seconds})
$$

- In words: how long one task spent from arrival to finish.
- Efficiency, in terms of throughput:

$$
\text{Efficiency}=\frac{\text{Throughput}_{\text{actual}}}{\text{Throughput}_{\text{ideal}}}
$$

- In words: how much of the best possible throughput you really get.
- In parallel systems, with $p$ processors, $T_1$ the time on one processor and $T_p$ the time on $p$:

$$
\text{Efficiency}=\frac{\text{Speedup}}{p},\qquad \text{Speedup}=\frac{T_1}{T_p}
$$

- In words: speedup is how many times faster, and efficiency is the speedup per processor.
- These formulas look plain now. Working problems with them is what makes them stick.
- The speedup and efficiency formulas are worked in [the next chapter](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).

## Common mistakes

1. Treating low latency as high throughput.
   - Why it feels right: a fast system sounds like a productive one.
   - Do instead: measure both. A system that does one task very quickly and then idles has low latency and low throughput.
2. Believing more throughput means every user is served faster.
   - Why it feels right: more work per second sounds like less waiting.
   - Do instead: check the queue. Batching raised throughput 8 times and latency 4 times in the picture.
3. Expecting the wait to grow in proportion to the load.
   - Why it feels right: twice the traffic, twice the wait.
   - Do instead: use $1/(\mu-\lambda)$. At 90 percent utilisation the wait was 1000 ms, and at 99 percent it was 10,000 ms.
4. Mixing the units in $L=\lambda W$.
   - Why it feels right: the symbols look simple.
   - Do instead: keep $\lambda$ in tasks per second and $W$ in seconds, so $L$ is a number of tasks.
5. Reading throughput from one task.
   - Why it feels right: one task taking 0.25 s looks like 4 per second.
   - Do instead: it equals 4 per second only for tasks that run one after another on one worker. Two workers at 0.25 s per task give 8 per second.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What does throughput measure in a computing system?</summary>

- The amount of work completed per unit time.
- Example: tasks per second.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does latency measure?</summary>

- The time taken for one operation or request, from start to finish.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> A server processes 1000 requests per second. Which metric does this describe?</summary>

- Throughput.
- It counts how many requests are finished per second. How long each one takes would be latency.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> Which three quantities are related by Little's Law?</summary>

- Concurrency (the number in the system), throughput (arrival rate) and response time (latency).
- Accuracy, precision and recall belong to model quality. CPU, memory and storage belong to space. Neither set is in the law.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A system processes 5 requests per second and has an average of 20 requests in the system. What is the average response time?</summary>

- $W=L/\lambda=20/5=4$ seconds.
- Check by multiplying: $5\times4=20$.

</details>

<details>
<summary><strong>Q6 (Easy).</strong> A CPU finishes one task every 0.25 seconds. What is its throughput over 100 tasks?</summary>

- Total time is $100\times0.25=25$ s, so the throughput is $100/25=4$ tasks per second.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Task A runs from 0 s to 2 s and task B from 1 s to 3 s. What is the latency of each?</summary>

- Both are 2 seconds. Latency is finish time minus start time.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> Why does latency rise when the arrival rate rises on a fixed machine?</summary>

- The resources do not grow with the arrival rate.
- Tasks queue, the load $L$ rises, and by $W=L/\lambda$ the time in the system rises too.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> With $\mu=10$ tasks per second, what is the M/M/1 latency at $\lambda=9$? At $\lambda=9.9$?</summary>

- At $\lambda=9$: $1/(10-9)=1$ second.
- At $\lambda=9.9$: $1/(10-9.9)=10$ seconds.
- A change of 0.9 in the arrival rate multiplies the latency by 10.

</details>

<details>
<summary><strong>Q10 (Stretch).</strong> A model server at batch 1 gives 10 ms and 100 requests per second. At batch 32 it gives 40 ms and 800 requests per second. When is batch 32 the wrong choice?</summary>

- When each user needs an answer under about 10 to 40 ms. A batch of 32 makes every user wait 4 times longer.
- When traffic is so low that a batch of 32 never fills quickly.
- It is the right choice when the total throughput matters more than any one wait, such as an offline job.

</details>

## Go deeper

- Little's Law and the M/M/1 queue are standard results in any queueing theory text. The numbers here come from the deck and from the runs above. No web page was opened for this chapter.
- Related earlier chapter: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).

## Check yourself

- I can compute throughput and latency from a task log.
- I can explain why a bus has more throughput and more latency than a car.
- I can use $W=L/\lambda$ to find the response time from the load and the arrival rate.
- I can say what happens to the latency as the arrival rate approaches the service rate.
- I can write down the four core metric formulas and say what each measures.

## Where to go next

- Next chapter: [Speedup, Amdahl's Law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- Related: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
