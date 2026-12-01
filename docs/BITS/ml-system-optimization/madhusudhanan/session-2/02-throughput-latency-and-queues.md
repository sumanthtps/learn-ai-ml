---
id: bits-mlsom-s2-throughput-latency
title: "Throughput, Latency and Queues"
sidebar_label: "2 · Throughput, latency, queues"
sidebar_position: 2
slug: /bits/mlso-madhusudhanan/session-2/throughput-latency
description: "How batching trades latency for throughput, why low latency does not mean high throughput, and how Little's law and the M/M/1 queue connect the two."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Latency is how long one task takes and throughput is how many tasks finish per second; batching and queues push the two in different directions.

:::note Source and status
- Class of Prof. Madhusudhanan B, 1 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- This chapter follows that class from the bus-and-bike comparison to the M/M/1 formula. Deck: Ses-1 2.pptx by Praveenkumar Gopagoni supplies the slides on throughput, latency, Little's law, the result portal and the batching picture.
- Every code block was run with Python 3.12 and numpy; the printed numbers are the ones quoted.
- The batch timings (10 ms and 40 ms) are illustrative numbers from the deck, not measurements.
- The simulation in block 2 is added for this site (`:::note Added for this site` below).
- Another view of the same topic: [Throughput and latency](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).
:::

:::tip Before you start
- You should know what a task and a queue are, and the idea of a ratio. See [Before you start](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- Reading time: about 30 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - compute throughput and latency from times and counts;
  - explain why batching raises throughput but also latency;
  - use $L = \lambda W$ and $W = 1/(\mu - \lambda)$ to see when a system collapses.
:::

## In 30 seconds

- Everyday example: going to office on your own bike leaves immediately and gives low latency. A bus that waits for 30 people before it starts carries many people but each waits longer.
- Latency is the time for one trip. Throughput is how many people arrive per hour.
- Analogy: board exam results. When results come out everyone logs in at once, a queue forms, and each person waits longer.
- Rule: near full load the waiting time rises very steeply, and the system can collapse.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Throughput | Tasks or operations finished per unit time | 100 tasks in 25 s is 4 tasks per second |
| Latency | Finish time minus start time of one task | Starts at 1 s, ends at 3 s: 2 s |
| Batch size | How many items are processed together | 32 images per step |
| Arrival rate $\lambda$ | Requests arriving per second | 10 per second |
| Service rate $\mu$ | Requests the system can finish per second | 10 per second |
| $L$ | Average number of tasks in the system | 20 |
| $W$ | Average time one task spends in the system | 2 s |
| Bottleneck | The slowest resource | Compute, memory or network bandwidth |

## The bike and the bus

- To go to office, take a bike and go. The latency is low.
- Taking a bus: wait until there are 30 people, because the bus has a rule that it does not start before that. The latency is higher.
- The same logic applies to computing, and this is where **batch size** comes in.
- Deck version: a car (one seat) leaves immediately and the trip takes 10 minutes per person, so latency is low and throughput is low. A bus (50 seats) waits to fill, the trip takes 30 minutes per person, so latency is higher and throughput is huge.

### Batch size in training and serving

- Train a convolutional neural network (CNN) with only one image at a time. This has its own challenges, which are covered later. It may take 10 milliseconds.
- Use a batch size of 32 instead. It means 32 images are computed together and the gradients are averaged. This may take 40 milliseconds.
- The deck's picture shows the same numbers for model serving: latency per request 10 ms against 40 ms, and 100 against 800 requests per second.
- Batching raises throughput 8 times, but each user waits 4 times longer.
- This again adds up to money.

<Infographic src="/img/bits-mlso-m/s2-batch-car-bus-latency-throughput.png" alt='A one-seat car and a fifty-seat bus, beside bars comparing latency of 10 ms and 40 ms and throughput of 100 and 800 requests per second for batch sizes 1 and 32' caption="Batching is the bus: one request leaves at once, a batch of 32 waits and works together. Throughput rises 8 times, latency 4 times." />

:::note Correction
The class recording gives the batch of 32 time as 40 minutes. The deck and the arithmetic of the example show 40 milliseconds, so the notes use milliseconds throughout.
:::

### Find the bottleneck

- The time depends on compute and on memory.
- In parallel systems the network also becomes a bottleneck.
- The question is always which part is the slowest.
- Possible places for the bottleneck:
  - the algorithm;
  - the compute;
  - the memory;
  - the network bandwidth.
- Learning where it is allows the right part to be optimized.

## Throughput

- Latency talks about the time to get an answer, for example the time a Google search takes.
- Throughput is the number of tasks or operations done in a given amount of time.
- Worked example, sequential system: a task takes 0.25 seconds.
  1. 100 tasks take $100 \times 0.25 = 25$ seconds.
  2. Throughput is $100 / 25 = 4$ tasks per second.

$$\text{Throughput} = \frac{\text{tasks completed}}{\text{time}}$$

- In words: how many tasks finish for every second that passes.

### Why parallelize

- Question: can this be parallelized so that the throughput increases?
- Reason: when an LLM or a model is built in an organization, say a chatbot, every chat needs some memory.
- At some point the number of users increases and memory becomes a bottleneck.
- Communication becomes a bottleneck. If a huge amount of compute is needed, compute becomes a bottleneck.
- Parallelizing helps reduce whichever bottleneck is the major problem area.

### Parallel throughput

- With $N$ processing units the ideal throughput is

$$\text{Throughput}_{\text{parallel}} = N \times \text{Throughput}_{\text{single core}}$$

- In words: in the ideal case, $N$ workers deliver $N$ times the work per second.
- A processing unit could be a thread, a CPU core or a GPU core.
- Neural networks are simple multiplication and addition. So GPU algorithms and pipelines have been built to give massive parallelization.

```python
task_s = 0.25
tasks = 100
total = tasks * task_s
print("one worker: 100 tasks take", total, "s -> throughput", tasks / total, "tasks/s")
for workers in [1, 2, 4, 8]:
    print(f"{workers} workers, ideal: {workers * tasks / total:.0f} tasks/s")

print()
print("latency = finish - start")
for name, start, finish in [("A", 0, 2), ("B", 1, 3)]:
    print(name, "latency", finish - start, "s")

print()
print("batching: one image 10 ms, a batch of 32 takes 40 ms")
for b, ms in [(1, 10), (32, 40)]:
    print(f"batch {b:2d}: latency {ms} ms, throughput {b / (ms / 1000):.0f} images/s")
print("throughput ratio", (32 / 0.040) / (1 / 0.010), " latency ratio", 40 / 10)

print()
print("one worker, 2 s per request, five requests arrive together")
wait = 0
for student in range(1, 6):
    print(f"student {student}: wait {wait} s + process 2 s = latency {wait + 2} s")
    wait += 2

print()
print("recommender: 5000 requests/s, each must finish within 0.5 s")
print("requests in flight at once (L = lambda W):", 5000 * 0.5)
```

**Reading the output.**

- One worker finishes 100 tasks of 0.25 s in 25 s, which is 4 tasks per second. Two, four and eight ideal workers give 8, 16 and 32 tasks per second.
- Tasks A and B both have latency 2 s even though they start at different times, so latency is finish minus start.
- Batch 1: 10 ms and 100 images per second. Batch 32: 40 ms and 800 images per second. The throughput ratio is 8.0 and the latency ratio 4.0.
- On the portal example the latencies are 2, 4, 6, 8 and 10 seconds for five requests arriving together.
- Recommender at 5,000 requests per second with a 0.5 s limit: 2,500 requests are in the system at the same time. This line uses $L = \lambda W$ from below and is added for this site.

**Line by line.**

- `b / (ms / 1000)` converts milliseconds to seconds, then divides images by seconds.
- The loop over `student` keeps a running `wait` that grows by 2 seconds for each earlier request.

## Latency

- Latency is the finish time minus the start time of one task.

$$\text{Latency} = T_{\text{finish}} - T_{\text{start}}$$

- In words: how long one task stays in the system, counting any waiting.
- Example: a task starts at time zero and is done at two seconds, so the latency is 2 seconds.
- Example: another task starts after one second and finishes at three seconds, so the latency is $3 - 1 = 2$ seconds.
- **Low latency does not mean high throughput.** Parallel systems have many bottlenecks, so the two can move separately.

### Why latency and throughput are different

- Take batch processing. Instead of processing one image, 32 images are processed at a time.
- The throughput increases. The latency of the first image, the time before its output arrives, may still stay fine or even get worse.
- So the two look related, but they are separate measures.
- The relation between them comes from queuing theory, which is a separate area of research by itself. A few slides are enough here.

## Little's law

- Throughput and latency can be connected through the **average number of tasks in the system**.
- Think of the board exam. The moment results are announced, everybody tries to log into the system.
- Symbols:
  - $L$ is the average number of tasks in the system at that time (the system load);
  - $\lambda$ (lambda) is the arrival rate, the number of requests being received. For results, it is how many hall ticket numbers are submitted in a given time;
  - $W$ is the latency, the average time spent in the system.

$$L = \lambda W \qquad\Longrightarrow\qquad W = \frac{L}{\lambda}$$

- In words: tasks in the system equal arrival rate times time spent. Latency is load divided by arrival rate.
- Worked example: 10 requests arrive per second and each spends 2 seconds in the system.
  1. The average number of concurrent requests is $L = 10 \times 2 = 20$.
  2. Each request has to come into the system, be computed and then go.
- $\lambda$ can change dynamically. Once the exam results are announced, the system is overwhelmed for the next one or two days. Then the rate comes down.
- What happens when the results are requested: the system is processing them, but the queue starts increasing. A longer queue increases the latency.
- The deck puts it as: if $\lambda$ increases while CPU, memory and cores stay fixed, tasks begin to queue, so $L$ increases and with it the latency $W$.

### Where queuing theory is used

- Queuing theory is not used only in computer science.
- It also applies to computer networks, manufacturing systems and server workloads.

### The result portal in numbers

- Suppose processing one result request takes 2 seconds and one worker handles the requests one by one.
- The worker completes one request every 2 seconds.
- Five students arrive together.

| Student | Waiting time | Processing time | Total latency |
| --- | --- | --- | --- |
| 1 | 0 s | 2 s | 2 s |
| 2 | 2 s | 2 s | 4 s |
| 3 | 4 s | 2 s | 6 s |
| 4 | 6 s | 2 s | 8 s |
| 5 | 8 s | 2 s | 10 s |

- Each request needs only 2 seconds of processing, but students wait longer when requests accumulate.
- Throughput is a measure of how much work a system completes. Latency is how long one task takes.
- Units: throughput in requests per second, latency in milliseconds or seconds.

## The M/M/1 queue

- A formula from queuing theory called the **M/M/1 model** links throughput and latency:

$$W = \frac{1}{\mu - \lambda}$$

- In words: the time in the system is the inverse of the spare capacity. Here $\mu$ (mu) is the service rate, the number of requests the system can finish per second.
- As $\lambda$ approaches $\mu$, $W$ becomes infinite.
- So the latency becomes almost infinite. The system gives a result and takes its own sweet time.
- Think of booking a train ticket in a rush: waiting in the queue, biting your fingernails. That is latency.
- At some point the system might collapse.
- The deck states it as: increasing throughput does not automatically reduce latency. As utilization approaches 100 per cent, the queue length grows rapidly, waiting time rises and latency grows non-linearly.

```python
import numpy as np

def littles_law_L(arrival_rate, time_in_system):
    return arrival_rate * time_in_system

print("L = lambda * W")
print("10 requests/s, 2 s each -> L =", littles_law_L(10, 2))
print("latency from L and lambda: W = L / lambda =", 20 / 10)

mu = 10.0
print()
print("M/M/1: W = 1 / (mu - lambda), mu = 10 per second")
for lam in [1, 5, 8, 9, 9.5, 9.9, 9.99]:
    print(f"lambda={lam:5.2f}  utilisation={lam / mu:5.3f}  W={1 / (mu - lam):8.3f} s")

def simulate(lam, mu, n, seed):
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n))
    service = rng.exponential(1 / mu, n)
    finish = 0.0
    total = 0.0
    for a, s in zip(arrivals, service):
        start = max(a, finish)
        finish = start + s
        total += finish - a
    return total / n

print()
print("simulation of 200000 requests (seed 0) against the formula")
for lam in [5, 8, 9]:
    print(f"lambda={lam}: simulated W={simulate(lam, mu, 200000, 0):.3f} s, formula {1 / (mu - lam):.3f} s")
```

**Reading the output.**

- $L = 10 \times 2 = 20$, and $W = L/\lambda = 2.0$ s.
- With $\mu = 10$ per second, $W$ is 0.111 s at $\lambda = 1$, 0.200 s at 5, 0.500 s at 8 and 1.000 s at 9.
- Close to saturation: 2.000 s at $\lambda = 9.5$, 10.000 s at 9.9 and 100.000 s at 9.99. Going from 99 to 99.9 per cent load multiplies the wait by 10.
- The simulation of 200,000 requests gives 0.202, 0.505 and 1.019 s against the formula's 0.200, 0.500 and 1.000 s.
- A wrong formula (for example $W = 1/\mu$) would stay at 0.1 s for every load.

**Line by line.**

- `rng.exponential(1 / lam, n)` draws the random gaps between arrivals, and `rng.exponential(1 / mu, n)` the random service times; both are the "M" (memoryless) parts of M/M/1.
- `start = max(a, finish)` says a request starts when it has arrived and the server is free.
- The loop keeps `finish` for the last request and adds `finish - a` for each request, which is its time in the system.

:::note Added for this site
The simulation block, the 2,500 requests in flight for the recommender and the load comment are not from the class. The M/M/1 formula is assumed to hold for random arrivals and random service times with one server.
:::

:::warning What was not verified
The simulation uses one random seed and 200,000 requests. It supports the formula; it does not prove it. Real systems have several servers, batching and bursts, so the real curve differs.
:::

## The four metrics together

- Metrics met so far, plus those to come in the next chapter:
  - time and space complexity;
  - throughput;
  - latency;
  - speedup and efficiency.
- Speedup comes with Amdahl's law in [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl).
- Efficiency is what exactly the system can do against the actual throughput. Ideally it should be one, but in practice it is not.
- This is one area the course focuses on and tries to improve. When the actual throughput is very low against the ideal throughput, the system is not used efficiently.

## Common mistakes

- **Assuming low latency means high throughput.**
  - Why it feels right: both sound like "fast".
  - Do instead: measure both. Batching raises throughput and latency together.
- **Averaging requests in a queue as if each took the processing time.**
  - Why it feels right: each request needs only 2 seconds of work.
  - Do instead: add the waiting time. The fifth student in the table waits 8 seconds before the 2 seconds of work.
- **Running a server at 99 per cent load to save money.**
  - Why it feels right: the hardware is "fully used".
  - Do instead: look at $W = 1/(\mu - \lambda)$. At 99 per cent the wait is 10 s here against 0.2 s at 50 per cent.
- **Using minutes where the numbers are milliseconds.**
  - Why it feels right: the unit is spoken casually.
  - Do instead: write units on every number, as the batch example needs.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A task takes 0.25 s. What is the throughput of one worker?</summary>

- One task every 0.25 s gives $1/0.25 = 4$ tasks per second.
- 100 tasks take 25 s, which gives the same 4 per second.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A task starts at 1 s and finishes at 3 s. What is its latency?</summary>

- Latency is finish minus start: $3 - 1 = 2$ s.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> One image takes 10 ms alone and a batch of 32 takes 40 ms. Compare latency and throughput.</summary>

- Single image: 10 ms, 100 images per second.
- Batch of 32: 40 ms, 800 images per second.
- Throughput rises 8 times, latency rises 4 times.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> 10 requests arrive each second and each spends 2 seconds in the system. How many are in the system on average?</summary>

- $L = \lambda W = 10 \times 2 = 20$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A server finishes 10 requests per second and receives 9. What is the M/M/1 latency, and what at 9.9?</summary>

- $W = 1/(10 - 9) = 1$ s.
- At 9.9 per second: $1/0.1 = 10$ s.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why can low latency and high throughput not both be read from one number?</summary>

- Throughput counts completed tasks per second. Latency measures the time for a single task.
- A batch system or a long queue can raise throughput while each task waits longer.
- Both are needed, with $L = \lambda W$ linking them through the number of tasks in the system.

</details>

## Go deeper

- Queuing theory textbooks cover Little's law and the M/M/1 queue. The slides cite them without references, and no external source was opened for these notes.
- Run block 2 with $\mu = 20$: the 0.5 s case moves to $\lambda = 18$, so the same utilisation (90 per cent) gives half the wait.

## Check yourself

- I can compute throughput and latency from times and counts.
- I can explain why batching raises throughput and latency together.
- I can use $L = \lambda W$ to find the load or the latency.
- I can compute the M/M/1 latency and say why it explodes near full load.
- I can name four places where a bottleneck can sit.

## Where to go next

- Next: [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl).
- Related: [Why performance matters: time and space complexity](/docs/bits/mlso-madhusudhanan/session-2/complexity).
