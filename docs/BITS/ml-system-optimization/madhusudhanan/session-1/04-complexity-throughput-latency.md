---
id: bits-mlsom-s1-complexity-throughput
title: "Time and Space Complexity, Throughput and Latency"
sidebar_label: "4 · Complexity, throughput, latency (slides)"
sidebar_position: 4
slug: /bits/mlso-madhusudhanan/session-1/complexity-throughput-latency
description: "How execution time and memory grow with input size, how throughput and latency differ, and how Little's Law and queueing link them. From the slides, not yet covered in class."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Time and space complexity say how the cost of an algorithm grows with the input, while throughput and latency measure a running system, and queues tie the two together.

:::note Source and status
- Class of Prof. Madhusudhanan B, 25 October 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- From the slides, not yet covered in class: this chapter follows deck slides 9 to 29 of Ses-1 2.pptx, by Praveenkumar Gopagoni. The recording of 25 October ended during the introduction, before the deck reached slide 9. The deck is the lecturer's own material.
- Previous: [Memory, small models and parallelism](/docs/bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism). Next: [Speedup, Amdahl's Law and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
- See also, other set: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity) and [Throughput and latency](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).
- Code run with Python 3.12, standard library only. The deck's sorting picture says "machine doing about 10 to the 9 simple operations per second"; that is the speed used below.
:::

:::tip Before you start
- You should know what a loop and a recursive call are. General background.
- You should know why cost per token matters: see [Why optimise ML systems](/docs/bits/mlso-madhusudhanan/session-1/why-optimise).
- Reading time: about 45 minutes.
- After this chapter you can:
  - Name the growth rate of linear search, binary search, merge sort and bubble sort.
  - Add input, auxiliary and stack space.
  - Compute throughput and latency for a queue of requests, and state Little's Law.
:::

## In 30 seconds

- Everyday example: finding a name in a printed list. Reading every line is slow. Opening a sorted list in the middle and halving again is fast.
- Analogy: a car and a bus. The car leaves at once. The bus waits, then carries 50.
- Time complexity: how work grows with $n$. Space complexity: how memory grows with $n$.
- Throughput is jobs per second. Latency is seconds per job. Raising one does not automatically improve the other.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Time complexity | How execution time grows with input size $n$ | $O(n)$ |
| Big O | Upper bound, worst case | $O(n^2)$ |
| Omega | Lower bound, best case | $\Omega(1)$ |
| Theta | Tight bound, average case | $\Theta(n\log n)$ |
| Space complexity | How memory grows with $n$ | $O(n)$ |
| Throughput | Tasks completed per unit time | 4 tasks per second |
| Latency | Time for one task, start to finish | 2 seconds |
| Little's Law | Load equals arrival rate times time in system | $L=\lambda W$ |

## Why measure performance at all

<Infographic src="/img/bits-mlso-m/s1-deck-10-why-four-questions.png" alt="Four cards. How does cost grow: data doubles from 1M to 2M rows, does training take 2x or 4x, so time and space complexity. Work per second: 5,000 requests per second at peak, can the servers keep up, so throughput. Time for one: a search over about 100 ms feels slow, so latency. More machines: 8 processors give about 2.6x not 8x, so speedup and Amdahl's Law." caption="Four everyday questions, and the metric that answers each." />

- Four questions, four metrics:
  - How does cost grow? Time and space complexity.
  - How much work per second? Throughput.
  - How long for one request? Latency.
  - What do more machines give? Speedup and Amdahl's Law.
- These metrics turn "it feels slow" into numbers that can be predicted, compared and optimised.

### Agenda of this part

1. Time and space complexity: execution time, input space, auxiliary space, recursion stack.
2. Throughput: sequential systems, parallel systems, scaling.
3. Latency: calculation, sequential examples, relationship with throughput.
4. Speedup (Amdahl's Law): continued in [the next chapter](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).

## Time complexity

- Time complexity measures how the execution time of an algorithm grows with input size $n$.
- It is independent of hardware but depends on the algorithm's structure.
- $T(n)$ is the time taken to process input of size $n$.
- It helps predict performance for large inputs.
- It allows comparison between different algorithms solving the same problem.
- It guides optimisation in high-performance computing.

### Asymptotic notations

- Big O, written $O$: upper bound, worst-case time.

$$
T(n)=O(f(n))\Rightarrow\text{the algorithm takes at most }c\cdot f(n)\text{ time for large }n
$$

- Omega, written $\Omega$: lower bound, best-case time.

$$
T(n)=\Omega(f(n))\Rightarrow\text{the algorithm takes at least }c\cdot f(n)\text{ time for large }n
$$

- Theta, written $\Theta$: tight bound, average-case time.

$$
T(n)=\Theta(f(n))\Rightarrow\text{the algorithm grows exactly like }f(n)
$$

- In words: $O$ is a ceiling, $\Omega$ is a floor, $\Theta$ means the ceiling and the floor have the same shape.

| Algorithm | Best case | Average case | Worst case |
| --- | --- | --- | --- |
| Linear search | $\Omega(1)$ | $\Theta(n)$ | $O(n)$ |
| Binary search | $\Omega(1)$ | $\Theta(\log n)$ | $O(\log n)$ |
| Merge sort | $\Omega(n\log n)$ | $\Theta(n\log n)$ | $O(n\log n)$ |
| Bubble sort | $\Omega(n)$ | $\Theta(n^2)$ | $O(n^2)$ |

### Common growth rates

- $O(1)$: constant time, independent of $n$.
- $O(\log n)$: logarithmic, for example binary search.
- $O(n)$: linear, for example linear search and the sum of an array.
- $O(n\log n)$: log-linear, for example merge sort and quicksort average case.
- $O(n^2)$: quadratic, for example bubble sort and insertion sort.
- $O(2^n)$ and $O(n!)$: exponential and factorial, impractical for large $n$.

### The algorithm matters more than the hardware

<Infographic src="/img/bits-mlso-m/s1-deck-14-growth-curves-sorting.png" alt="Left: operations against input size n from 0 to 60 for O(1), O(log n), O(n), O(n log n) and O(n squared); the quadratic curve rises off the chart first. Right: sorting 1 million items on a machine doing about 10 to the 9 simple operations a second. Merge sort O(n log n), about 2 times 10 to the 7 operations, takes about 0.02 seconds. Bubble sort O(n squared), about 10 to the 12 operations, takes about 17 minutes. A 10x faster CPU turns 17 minutes into about 1.7 minutes. A better algorithm turns it into 0.02 seconds." caption="Right panel: a faster CPU helps bubble sort 10 times. A better algorithm helps it about 50,000 times." />

- Bubble sort of 1 million items: about $10^{12}$ operations, about 17 minutes.
- Merge sort: about $2\times10^{7}$ operations, about 0.02 seconds.
- A 10 times faster CPU turns 17 minutes into about 1.7 minutes.
- A better algorithm turns it into 0.02 seconds.

### Linear and binary search

- Linear search: look for an element in an array of size $n$.
  - $T(n)=$ comparisons made $=n$ in the worst case, so $T(n)=O(n)$.
- Binary search: search a sorted array.
  - $T(n)=1+1+\cdots+1$, once per halving, for $\log_2 n$ halvings, so $T(n)=O(\log n)$.
- **Worked example:** $n=1{,}000{,}000$. Linear search needs up to 1,000,000 comparisons. Binary search needs about $\log_2(10^6)\approx19.9$, so 20.

### Recursive algorithms

- Time complexity can also be defined recursively. Example: merge sort.

$$
T(n)=2\,T\!\left(\frac n2\right)+O(n)
$$

- In words: sort two halves, then merge them in a pass over $n$ items.
- Using the Master Theorem: $T(n)=O(n\log n)$.

## Code you can run: growth of time and memory

The block reproduces the 17-minute and 0.02-second figures, counts search steps, and prints the matrix memory from the next section.

```python
import math

n = 1_000_000
ops_per_sec = 1e9
rows = {"merge sort n log n": n * math.log2(n), "bubble sort n^2": n * n}
for name, ops in rows.items():
    secs = ops / ops_per_sec
    print(name, "ops", f"{ops:.2e}", "seconds", round(secs, 3), "minutes", round(secs / 60, 2))
print("10x faster CPU on bubble sort, minutes:", round(n * n / (10 * ops_per_sec) / 60, 2))

def linear(data, x):
    steps = 0
    for v in data:
        steps += 1
        if v == x:
            break
    return steps

def binary(data, x):
    lo, hi, steps = 0, len(data) - 1, 0
    while lo <= hi:
        steps += 1
        mid = (lo + hi) // 2
        if data[mid] == x:
            break
        if data[mid] < x:
            lo = mid + 1
        else:
            hi = mid - 1
    return steps

for size in [1000, 1_000_000]:
    data = list(range(size))
    print(size, "worst linear", linear(data, size - 1), "worst binary", binary(data, size - 1), "log2 n", round(math.log2(size), 2))

for size in [10_000, 30_000, 50_000, 100_000]:
    print("n", size, "n^2 float32 matrix GB", size * size * 4 / 1e9)

print("space: input n + extra k + stack d with n=1000, k=5, d=10:", 1000 + 5 + 10)
```

Output:

```text
merge sort n log n ops 1.99e+07 seconds 0.02 minutes 0.0
bubble sort n^2 ops 1.00e+12 seconds 1000.0 minutes 16.67
10x faster CPU on bubble sort, minutes: 1.67
1000 worst linear 1000 worst binary 10 log2 n 9.97
1000000 worst linear 1000000 worst binary 20 log2 n 19.93
n 10000 n^2 float32 matrix GB 0.4
n 30000 n^2 float32 matrix GB 3.6
n 50000 n^2 float32 matrix GB 10.0
n 100000 n^2 float32 matrix GB 40.0
space: input n + extra k + stack d with n=1000, k=5, d=10: 1015
```

**Reading the output**

- Merge sort needs $1.99\times10^7$ operations, so 0.02 seconds (the minutes column rounds to 0.0).
- Bubble sort needs $10^{12}$ operations: 1000 seconds, 16.67 minutes, matching "about 17 minutes".
- A 10 times faster CPU gives 1.67 minutes. The better algorithm is far larger a gain: $1000/0.02=50{,}000$ times.
- Worst-case binary search takes 20 steps for a million items, the ceiling of 19.93.
- The matrix memory is 0.4, 3.6, 10 and 40 GB. The deck labels the second bar 4 GB, a rounding of 3.6.
- The input, extra and stack space add up to 1015, which is still $O(n)$.

**Line by line**

- `ops / ops_per_sec` turns an operation count into seconds on the assumed machine.
- `size * size * 4 / 1e9` is $n^2$ numbers of 4 bytes each, in gigabytes (float32, an assumption: the deck does not state the type).

## Space complexity

<Infographic src="/img/bits-mlso-m/s1-deck-17-space-memory-quadratic.png" alt="Bar chart of memory needed in GB against n. n equals 10,000 needs 0.4 GB, 30,000 needs 4 GB, 50,000 needs 10 GB, 100,000 needs 40 GB, with a dashed line at a 16 GB GPU memory limit that the last bar passes. Side note: make n 10 times bigger and memory grows 100 times; when data will not fit, the job crashes with an out-of-memory error; this is why ML systems use batching, sparse formats and in-place algorithms." caption="Will it even fit in memory? The 100,000 bar passes the 16 GB line." />

- Space complexity measures how much memory an algorithm requires relative to input size $n$.
- It includes:
  - Input space: memory needed to store the inputs.
  - Auxiliary space: temporary space used by the algorithm.
  - Function or recursion stack: memory for recursive calls.

$$
S(n)=S_{\text{input}}+S_{\text{auxiliary}}+S_{\text{stack}}
$$

- In words: add the memory of the three parts.
- Why it matters:
  - It helps predict memory requirements for large datasets.
  - It prevents memory overflows in HPC and parallel systems.
  - It guides algorithm selection for memory-constrained systems.
- Why it matters in ML: make $n$ ten times bigger and memory grows 100 times for a quadratic algorithm.
- When data will not fit, the job does not run slowly. It crashes (out-of-memory error).
- This is why ML systems use batching, sparse formats and in-place algorithms.

### Space of four examples

- Linear search: only a few variables for the index and the comparison. $S(n)=O(1)$, constant space.
- Merge sort: an auxiliary array for merging. $S(n)=O(n)$, an extra array of size $n$.
- Quick sort (in place): the recursion stack has depth $\log n$ on average. $S(n)=O(\log n)$.
- Matrix multiplication of two $n\times n$ matrices: $S(n)=O(n^2)$, it stores the output matrix.

### Adding the parts

- If an algorithm uses $k$ scalar variables, each constant space, the total is $O(k)$.
- With $n$ input elements, space grows with the input: $O(n)$.
- With recursion depth $d$, each call uses stack space: $O(d)$.

$$
S(n)=O(n+k+d)
$$

- In words: all these memory uses happen together, so we add them, and in Big O we keep the dominant term.
- If $k$ is constant and $d\le n$, then $S(n)=O(n)$, because $n$ grows fastest and dominates the total.

## Throughput

<Infographic src="/img/bits-mlso-m/s1-deck-20-car-bus-batching.png" alt="Left: a car with 1 seat leaves immediately, a 10 minute trip per person, so low latency and low throughput. A bus with 50 seats waits, then goes, a 30 minute trip per person, so higher latency and huge throughput. Right: model serving with illustrative numbers. Latency per request 10 ms at batch 1 and 40 ms at batch 32. Requests per second 100 at batch 1 and 800 at batch 32. Batching raises throughput 8 times but each user waits 4 times longer." caption="Left: the car and the bus. Right: the same trade in model serving, batch 1 against batch 32." />

- Throughput is the number of tasks or operations completed per unit time.
- It measures system-wide productivity.

$$
\text{Throughput}=\frac{\text{tasks completed}}{\text{time}}
$$

- In words: how much work the system finishes each second.
- Sequential example: a CPU processes 1 task every 0.25 s. For 100 tasks the time is $100\times0.25=25$ s, so throughput is $100/25=4$ tasks per second.
- In parallel systems, throughput can increase with more cores or processors.
- Ideal case, linear scaling:

$$
\text{Throughput}_{\text{parallel}}=N\times\text{Throughput}_{\text{single core}}
$$

- In words: $N$ cores finish $N$ times as many tasks per second, if nothing interferes. $N$ is the number of cores.
- With 4 cores the ideal throughput is $4\times4=16$ tasks per second.

## Latency

- Latency is the time taken to complete a single task from start to finish.

$$
\text{Latency}=\text{Finish time}-\text{Start time}
$$

- In words: how long one task spent from start to end.
- Example: Task A starts at 0 s and finishes at 2 s, latency 2 s. Task B starts at 1 s and finishes at 3 s, latency 2 s.
- Important note: low latency does not mean high throughput, especially in parallel systems.
- Batch processing can raise throughput while the latency of an individual task stays high.

## Relationship between throughput and latency

### Little's Law

- Little's Law comes from queueing theory.

$$
L=\lambda\cdot W
$$

- $L$ is the average number of tasks in the system (the load).
- $\lambda$ is the arrival rate in tasks per second, closely related to throughput.
- $W$ is the average time spent in the system, which is latency.
- Rearranging gives $W=L/\lambda$.
- In words: the number of tasks inside equals the rate they arrive times how long each stays.
- If the arrival rate $\lambda$ rises while the system resources (CPU, memory, cores) stay fixed, tasks begin to queue.
- The load $L$ rises, which in turn raises the latency $W$.

### Increasing throughput does not reduce latency

- Increasing throughput does not automatically reduce latency.
- If utilisation approaches 100 percent:
  - The queue length grows rapidly.
  - The waiting time increases.
  - Latency increases nonlinearly.
- In many queue models, for example M/M/1 (one server, random arrivals and service times):

$$
W=\frac{1}{\mu-\lambda}
$$

- $\mu$ is the service rate.
- As $\lambda\to\mu$, $W\to\infty$.
- In words: latency grows dramatically near saturation.
- Throughput measures how much work completes. Latency measures how long one task takes.

| Metric | Meaning | Typical units |
| --- | --- | --- |
| Throughput | Requests completed per unit time | Requests per second |
| Latency | Time from sending a request to receiving the response | Milliseconds or seconds |

### Example: a college result portal

- Processing one student's result request takes 2 seconds.
- Case 1: one worker handles requests sequentially, so it completes one request every 2 seconds. Throughput is $1/2=0.5$ requests per second.

| Student | Waiting time | Processing time | Total latency |
| --- | --- | --- | --- |
| 1 | 0 s | 2 s | 2 s |
| 2 | 2 s | 2 s | 4 s |
| 3 | 4 s | 2 s | 6 s |
| 4 | 6 s | 2 s | 8 s |
| 5 | 8 s | 2 s | 10 s |

- Although each request needs only 2 seconds of processing, students wait longer as requests accumulate.
- Average latency of the five: $(2+4+6+8+10)/5=6$ s.

## Code you can run: the portal and the queue

The block prints the portal table and the M/M/1 waiting time as arrival rate approaches the service rate.

```python
service = 2
print("requests done per second, one worker:", 1 / service)
print("student, waiting, processing, latency")
total = 0
for i in range(1, 6):
    wait = (i - 1) * service
    lat = wait + service
    total += lat
    print(i, wait, service, lat)
print("average latency of 5:", total / 5)

lam, mu = 0.25, 0.5
w = 1 / (mu - lam)
print("M/M/1 W at lambda 0.25, mu 0.5:", w, "L = lambda*W =", lam * w)
for lam in [0.1, 0.25, 0.4, 0.45, 0.49, 0.499]:
    print("lambda", lam, "W", round(1 / (mu - lam), 2))

print("sequential: 100 tasks at 0.25 s ->", 100 * 0.25, "s; throughput", 100 / (100 * 0.25))
print("4 cores ideal throughput:", 4 * 4)
print("batch 1: 10 ms, 100/s; batch 32: 40 ms, 800/s -> throughput x", 800 / 100, "latency x", 40 / 10)
```

Output:

```text
requests done per second, one worker: 0.5
student, waiting, processing, latency
1 0 2 2
2 2 2 4
3 4 2 6
4 6 2 8
5 8 2 10
average latency of 5: 6.0
M/M/1 W at lambda 0.25, mu 0.5: 4.0 L = lambda*W = 1.0
lambda 0.1 W 2.5
lambda 0.25 W 4.0
lambda 0.4 W 10.0
lambda 0.45 W 20.0
lambda 0.49 W 100.0
lambda 0.499 W 1000.0
sequential: 100 tasks at 0.25 s -> 25.0 s; throughput 4.0
4 cores ideal throughput: 16
batch 1: 10 ms, 100/s; batch 32: 40 ms, 800/s -> throughput x 8.0 latency x 4.0
```

**Reading the output**

- The table equals the slide: latencies 2, 4, 6, 8, 10 s, average 6 s.
- One worker finishes 0.5 requests per second.
- With service rate $\mu=0.5$, arrival rates 0.1, 0.25, 0.4, 0.45, 0.49 and 0.499 give waits 2.5, 4, 10, 20, 100 and 1000 s. Latency explodes as $\lambda\to\mu$.
- At $\lambda=0.25$, $W=4$ and $L=\lambda W=1$: Little's Law holds.
- Batching from 1 to 32 gives 8 times the throughput and 4 times the latency (the illustrative serving numbers).

**Line by line**

- `wait = (i - 1) * service` means student $i$ waits for the $i-1$ before.
- The loop over `lam` re-uses the name for an arrival rate; `mu` stays fixed.

## Core performance metrics

- The deck's summary of the four metrics, used again in the next chapter:
  - Time and space complexity: how cost grows with $n$.
  - Throughput: tasks per unit time.
  - Latency: time for one task.
  - Speedup: $T_1/T_p$, and efficiency: speedup divided by $p$, where $T_1$ is the time on one processor, $T_p$ the time on $p$ processors, and $p$ the number of processors.

## Common mistakes

- **Treating throughput and latency as the same.**
  - Why it feels right: both mean speed.
  - Do instead: remember the bus has higher throughput and higher latency than the car.
- **Reading $O$ as the typical case.**
  - Why it feels right: it is the notation used most.
  - Do instead: remember $O$ is the upper bound; $\Theta$ is the tight bound.
- **Forgetting stack space in recursion.**
  - Why it feels right: the code has no arrays.
  - Do instead: add the depth $d$ of the call stack.
- **Ignoring the knee of the queue curve.**
  - Why it feels right: at 50 percent load latency looks fine.
  - Do instead: plan below the load where $W$ blows up.

## Practice questions

:::note Added for this site
The recording had no quiz and the deck up to this point has none. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the worst-case time of binary search?</summary>

- $O(\log n)$. For $n=1{,}000{,}000$ it is about 20 steps.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A job takes a task from 1 s to 4 s. What is its latency?</summary>

- $4-1=3$ seconds.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A server receives 20 requests per second and each stays 0.5 s. What is the average number in the system?</summary>

1. $L=\lambda W=20\times0.5=10$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A server has service rate 10 per second. What is $W$ at arrival rates 5 and 9.9 per second?</summary>

1. At 5: $W=1/(10-5)=0.2$ s.
2. At 9.9: $W=1/(10-9.9)=10$ s.
3. A small rise in load makes the wait 50 times larger.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> An $n\times n$ float32 matrix with $n=60{,}000$. Does it fit in a 16 GB GPU?</summary>

1. $60{,}000^2=3.6\times10^{9}$ numbers.
2. Times 4 bytes: $14.4$ GB.
3. It fits barely, with $1.6$ GB left. A second matrix would not.

</details>

## Go deeper

- Deck 1 slides 9 to 29 (Ses-1 2.pptx).
- Master Theorem and Little's Law: any algorithms or queueing textbook. None was opened for this chapter.

## Check yourself

- I can state the growth rate of the four classic algorithms.
- I can add input, auxiliary and stack space.
- I can compute throughput, latency and $L=\lambda W$ for a small queue.

## Where to go next

- Next: [Speedup, Amdahl's Law and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
- Related, other set: [Throughput and latency](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).
