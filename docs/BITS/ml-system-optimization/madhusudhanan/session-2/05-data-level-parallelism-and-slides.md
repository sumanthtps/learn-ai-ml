---
id: bits-mlsom-s2-dlp
title: "Data-Level Parallelism, Reductions and the Slides Still to Come"
sidebar_label: "5 · Data-level parallelism and slides"
sidebar_position: 5
slug: /bits/mlso-madhusudhanan/session-2/data-level-parallelism
description: "Same operation on many data elements: independence, ideal and integer-division speedup, the memory ceiling, the sum reduction behind MapReduce, the questions raised at the end of the class, and the slides on task-level, algorithm-specific parallelism and Strassen that follow."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsoSchedulingLab from '@site/src/components/viz/MlsoSchedulingLab';
import MlsoMergeSortLab from '@site/src/components/viz/MlsoMergeSortLab';

**In one line.** When every output depends only on its own inputs, work splits cleanly across workers, and the limits are uneven shares, memory bandwidth and the combining step.

:::note Source and status
- Class of Prof. Madhusudhanan B, 1 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Sections 1 to 6 follow the class from data-level parallelism to the end of the questions. Deck: Ses-2 2.pptx by Praveenkumar Gopagoni, slides 18 to 23 (DLP) and the marriage-card slide 20.
- The last section, "From the slides, not yet covered in class", holds deck slides 25 to 43 (task-level, algorithm-specific parallelism, Strassen, comparison). The class stopped at the start of task-level parallelism, so that section is slides only.
- Every code block was run with Python 3.12 and numpy; the printed numbers are the ones quoted.
- Memory ceiling numbers (12 bytes, 1 TB/s, 1 ns) are assumed values from the deck, not measurements.
- The recording contains no quiz and no polls; practice questions here are written for this site.
- Another view of the same topic: [Data-level parallelism](/docs/bits/ml-system-optimization/session-2/data-level-parallelism), [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism) and [Algorithm-specific parallelism](/docs/bits/ml-system-optimization/session-2/algorithm-specific-and-choosing).
:::

:::tip Before you start
- You should know speedup and the overhead model: see [Parallelization overhead and best N](/docs/bits/mlso-madhusudhanan/session-2/paradigms-overhead).
- You should know ceilings, logs base 2 and sums: see [Before you start](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- Reading time: about 60 minutes, plus 10 minutes to run the code and the labs.
- After this chapter you can:
  - tell when DLP applies and compute its speedup with integer division;
  - say what limits DLP (memory bandwidth, the reduction tree);
  - compute the parallel sum with a combining tree, and state the speedup formulas of the three paradigms.
:::

## In 30 seconds

- Everyday example: printing 100 marriage cards. One printer takes 100 seconds, four printers take 25 each.
- DLP means the same operation on different data, with no output waiting for another.
- Limits: shares may not divide evenly, memory may not feed all workers, and combining the results takes extra rounds.
- Analogy: a relay of clerks stamping forms. Stamping splits perfectly. Counting all the stamped forms at the end does not.
- Big idea: parallelism comes from the data, so the more independent elements, the more workers can be kept busy.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Kernel | A function launched on a GPU that many threads run | One kernel, thousands of threads |
| Independence | Computing one output never needs another output | $C_i = A_i + B_i$ |
| Partition | Cutting the data into blocks, one per worker | 12 elements, 3 workers, 4 each |
| Roofline | Memory bandwidth caps speedup at low operations per byte | Ceiling 83.3 |
| Reduction | Combining many partial results into one | Sum of partial sums |
| MapReduce | Map data to workers, then reduce the results | Sum of 16 numbers on 4 workers |
| Makespan | Finish time of the busiest processor | 7 h or 6 h |
| Critical path | The longest chain of dependent work | The longest task of three |

## 1. Data-level parallelism

- The same operation is repeated on different data elements.
- On a GPU one kernel can launch many threads, and each thread can work independently.
- On a CPU the number of threads is the quantity to look at.
  - A server-class processor can have 32 cores, which means 32 computing elements embedded in one processor.
  - Each is designed by Intel to run two threads, so about 64 parallel computations can run on the CPU.
  - A GPU has tens of thousands.
- Deck definition: DLP applies the same operation independently to many data elements, the idea behind SIMD-style computation. For an operation $f$ on two input arrays:

$$C_i = f(A_i, B_i), \quad i = 1, \dots, n$$

- In words: every output uses the same $f$ on its own pair of inputs.
- One processor doing all $n$ elements, each taking $t_{\text{op}}$, needs

$$T_{\text{serial}} = n \cdot t_{\text{op}}$$

- In words: the time grows linearly with the number of elements.

### Everyday picture: printing marriage cards

- 100 marriage cards at 1 second each take 100 seconds on one printer.
- With 4 printers, 25 cards each take 25 seconds.
- Each card is independent of the others, so the split is clean.
- The slide also has margin fragments (documents such as an Aadhaar or PAN card and a scan limit of 50) that are not readable as a full statement and are not used.

### Condition 1: independence

- The first thing to look at is **independence**.
- From here on the notes use the word **worker** instead of processor, GPU or thread. A worker is the standard word.
- Each worker must have its own data.
- Sometimes the same data is needed by several workers. Then a decision is needed: should the data be replicated?
- Replication brings a memory problem. Whether the memory is online or offline matters: a hard disk is cheaper than RAM.
- With the craze for RAM, memory is becoming a scarce component. Manufacturers prefer to build HBM (high-bandwidth memory, used in GPUs) over RAM for laptops. This is a huge challenge.
- Typical DLP work:
  - vector addition and multiplication;
  - matrix operations, such as matrix addition, element-wise multiplication and regular matrix multiplication.
- Parallelism is achieved using the data. The more independent the elements, the more processors can be kept busy.
- Otherwise a processor waits for data from another system.
- Deck example of a dependency: in an RNN, $h_t = f(W h_{t-1} + U x_t)$ depends on $h_{t-1}$, so its time steps cannot be fully parallelized. The matrix products inside each step are still data-parallel.

### Condition 2: balanced work

- Workers should get approximately equal shares, or the faster ones sit idle waiting for the slowest.

### Worked example: 12 elements, 3 workers

1. Vector addition $C_i = A_i + B_i$ with $n = 12$ and $N = 3$.
2. Each worker gets $n/N = 12/3 = 4$ contiguous elements.
3. P1 computes $C_1$ to $C_4$, P2 computes $C_5$ to $C_8$ and P3 computes $C_9$ to $C_{12}$.
4. Each does the same addition on its own block and never needs another's result, so all 12 additions run at the same time with no synchronization.

```python
import math
import numpy as np

n, workers = 12, 3
a = np.arange(1, n + 1)
b = np.arange(101, 101 + n)
blocks = np.array_split(np.arange(n), workers)
c = np.empty(n, dtype=int)
for w, idx in enumerate(blocks, 1):
    c[idx] = a[idx] + b[idx]
    print(f"P{w}: elements C{idx[0] + 1}..C{idx[-1] + 1} ({len(idx)} elements)")
print("matches one-shot add:", bool((c == a + b).all()))

print()
print("S = n / ceil(n / N)")
for n, workers in [(10, 4), (12, 3), (1_000_000, 4)]:
    t = math.ceil(n / workers)
    s = n / t
    print(f"n={n:,} N={workers}: largest share {t}, S={s:.5f}, E={s / workers:.4f}")
print("lower bound n*N/(n+N) for n=1,000,000, N=4:", round(1_000_000 * 4 / (1_000_004), 5))
shares = [math.ceil(10 / 4) if i < 10 % 4 else 10 // 4 for i in range(4)]
print("shares for n=10, N=4:", shares)

print()
t_op, n = 1e-9, 10 ** 6
print("n=1e6, t_op=1 ns: serial", n * t_op * 1e3, "ms; N=4 parallel", n / 4 * t_op * 1e3, "ms")
```

**Reading the output.**

- The three workers get elements 1 to 4, 5 to 8 and 9 to 12 and the result equals a one-shot addition.
- For $n = 10$ and $N = 4$ the largest share is 3, so $S = 3.333$ and $E = 0.8333$. The shares are 3, 3, 2, 2.
- For $n = 12$ and $N = 3$, $S = 3$ and $E = 1$. For $n = 1{,}000{,}000$ and $N = 4$, $S = 4$ and $E = 1$.
- The lower bound for the million case is 3.99998.
- For $10^6$ elements at 1 ns: serial 1 ms, parallel on 4 workers 0.25 ms.

**Line by line.**

- `np.array_split(np.arange(n), workers)` cuts the index range into nearly equal blocks.
- `c[idx] = a[idx] + b[idx]` is the work of one worker on its block.
- `math.ceil(n / workers)` is the share of the busiest worker.

## 2. How much faster does DLP get?

- Amdahl's law applies here too, with the assumption of infinite bandwidth.
- Communication, signals, synchronization, locks and mutexes are ignored.
- Now the speedup depends only on the first principles of the law.

$$T_{\text{parallel}} = \frac{n}{N}\,t_{\text{op}}, \qquad S = \frac{T_{\text{serial}}}{T_{\text{parallel}}} = N$$

- In words: with equal shares and no overhead the speedup is just $N$, and $n$ and $t_{\text{op}}$ cancel.
- Example: $n = 10^6$ and $t_{\text{op}} = 1$ ns. $T_{\text{serial}} = 1$ ms. On $N = 4$ each does 250,000, so $T_{\text{parallel}} = 0.25$ ms and $S = 4$.

### When $n$ is not a multiple of $N$

- A worked case of integer division: with $n = 10$ and $N = 4$.
- The million-dollar question is how to optimize so that the idle time in the CPU is minimized.
- Some workers get one more element, and the largest share sets the finish time:

$$T_{\text{parallel}} = \lceil n/N \rceil \, t_{\text{op}}$$

- In words: the busiest worker decides the time. $\lceil x \rceil$ is the smallest integer at least $x$.
- Worked: P1 and P2 get 3 elements, P3 and P4 get 2 and then sit idle. $T_{\text{parallel}} = 3\,t_{\text{op}}$, $S = 10/3 = 3.33$ and $E = 83$ per cent.
- Bound: since $\lceil n/N \rceil < n/N + 1$, we have $S > nN/(n + N)$. The loss disappears when $n \gg N$.
- With equal shares and no overhead DLP achieves $S(N) = N$; uneven division matters mainly for small $n/N$.

## 3. Where DLP hits its limit

- Someone may argue: with 1 million records, use 1 million processes. DLP hits its limit.
- Amdahl's law already showed how to find the maximum number of processes, that is, the maximum speedup, for a given problem.
- Here the compute boundary and the memory boundary must be balanced.
  - There should be no bottleneck in compute, and compute should be used at about 90 per cent efficiency.
  - Memory should have very good bandwidth. It needs to store all the data being operated on, and also pass the data to the cache.
- Deck derivation: set $N = n$, one processor per element, then every processor does one operation.

$$T_{\text{parallel}} = t_{\text{op}}, \qquad S = n$$

- In words: in this ideal limit the whole job takes one operation time. It cannot be reached in practice.
- The missing ingredient is memory. Moving $n\,b$ bytes through memory of bandwidth $B$ takes at least $n\,b/B$, where $b$ is the bytes moved per element.

$$T_N \ge \max\left(\frac{n}{N}\,t_{\text{op}},\ \frac{n\,b}{B}\right)$$

- In words: the time is at least the larger of the compute time and the memory time, and the memory time does not depend on $N$.
- Dividing the serial time by this:

$$S \le \min\left(N,\ \frac{B\,t_{\text{op}}}{b}\right)$$

- In words: the speedup is the smaller of the processor-count limit and the memory-bandwidth limit.
- Worked: vector addition reads two 4-byte numbers and writes one, so $b = 12$ bytes. With $B = 1$ TB/s and $t_{\text{op}} = 1$ ns:

$$\frac{B\,t_{\text{op}}}{b} = \frac{10^{12} \times 10^{-9}}{12} \approx 83.3$$

- So $S \le 83.3$ for any $N$. This is the memory-bound regime of the roofline model.
- Below $N = 83$ bandwidth is sufficient and $S \approx N$. Beyond it $S$ stays near 83. A million processors give the same speedup as a hundred.
- Raising the ceiling needs more bandwidth or more operations per byte moved (arithmetic intensity), not more processors.

<Infographic src="/img/bits-mlso-m/s2-dlp-bandwidth-ceiling.png" alt='Log-log plot of speedup against number of processors: the ideal line S equals N and the bandwidth-limited curve that follows it up to N near 83 and then flattens at about 83' caption="Compute-bound up to about 83 processors, memory-bound beyond. The ceiling is B times t_op divided by b." />

## 4. MapReduce and the reduction

- A popular architecture for data-level parallelism is **MapReduce**.
- **Map** maps the data to the processors or workers. **Reduce** consolidates the results.
- The reduce step is the serializable component.
- Combining the outputs into one value, such as a sum or a loss, is a **reduction**. A batch loss needs per-example losses summed, and data-parallel training sums gradient contributions across GPUs.

### Worked example: $n = 16$, $N = 4$

1. Small $n = 16$ is the number of data points and capital $N = 4$ is the number of processes.
2. Each processor adds 4 numbers, in 3 additions (concurrently).
3. In round one, P1 and P2 combine their partial sums, and P3 and P4 combine theirs.
4. One more round combines the two intermediate sums into the total. That is $\log_2 4 = 2$ rounds.
5. The intermediate data occupies memory. For transformers one looks only at input and output, but the memory of the Adam optimizer state is also worth tuning to save memory. The same logic applies.
6. Total: $(3 + 2) = 5$ steps against 15 serial additions, so $S = 3$ and $E = 75$ per cent.

<Infographic src="/img/bits-mlso-m/s2-deck-22-reduction-tree.png" alt='Sixteen numbers split into four groups of four, each added by one processor in 3 additions, then combined in two rounds of a tree into the total' caption="Local sums run in parallel, then a combining tree needs log base 2 of N dependent rounds." />

### The formula

- For $n$ numbers on $N$ workers (a power of two dividing $n$), one addition costs $t_{\text{op}}$. One processor needs $n - 1$ additions.
- Local sums cost $(n/N - 1)\,t_{\text{op}}$. The combining tree takes $\log_2 N$ rounds.

$$T_{\text{parallel}} = \left(\frac{n}{N} - 1 + \log_2 N\right) t_{\text{op}}, \qquad S(N) = \frac{n - 1}{n/N - 1 + \log_2 N}$$

- In words: the local-sum part shrinks as $N$ grows, but the tree part grows.

### The efficiency table for $n = 1024$

| $N$ | $S(N)$ | $E(N)$ |
| --- | --- | --- |
| 4 | 3.98 | 99.5% |
| 64 | 48.7 | 76.1% |
| 1,024 | 102.3 | 10.0% |

- Efficiency came down from 99.5 per cent to 76.1 per cent at 64, and with 1,024 workers it is only 10 per cent.
- So, besides running behind speedup, the efficiency should be looked at too. Efficiency directly translates to cost.
- Compare the earlier cost example: 12.5 lakh a month on 8 GPUs, and the same cluster running at low efficiency.
- If buying GPUs in the cloud, the efficiency should be greater than 90 per cent.
- Even with $N = n$ the speedup is only about $n/\log_2 n$, since the tree adds $\log_2 n$ dependent rounds. For 1,024 numbers that is about 102.

```python
import math

def speedup_roofline(n_workers, b=12, bandwidth=1e12, t_op=1e-9):
    ceiling = bandwidth * t_op / b
    return min(n_workers, ceiling)

print("memory ceiling B*t_op/b with b = 12 bytes, B = 1 TB/s, t_op = 1 ns:", round(1e12 * 1e-9 / 12, 1))
for n in [1, 10, 83, 84, 100, 1000, 10 ** 6]:
    print(f"N={n:8d}  S <= {speedup_roofline(n):6.2f}")

print()
def reduction_speedup(n, workers):
    serial = n - 1
    parallel = (n // workers - 1) + math.log2(workers)
    return serial / parallel, serial, parallel

print("sum of n numbers: S = (n-1) / ((n/N - 1) + log2 N)")
for n, workers in [(16, 4), (1024, 4), (1024, 64), (1024, 1024)]:
    s, ser, par = reduction_speedup(n, workers)
    print(f"n={n:5d} N={workers:5d}  serial {ser:5d} steps  parallel {par:7.1f} steps  S={s:6.2f}  E={s / workers:6.1%}")
print("n / log2 n for n = 1024:", round(1024 / math.log2(1024), 1))

print()
def tree_sum(values, workers):
    parts = [sum(chunk) for chunk in (values[i::workers] for i in range(workers))]
    rounds = 0
    while len(parts) > 1:
        parts = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
        rounds += 1
    return parts[0], rounds

total, rounds = tree_sum(list(range(1, 17)), 4)
print("sum of 1..16 with 4 workers:", total, "in", rounds, "combining rounds")
```

**Reading the output.**

- $b = 12$ bytes gives a memory ceiling of 83.3. $S \le 10$ at $N = 10$, 83 at $N = 83$, 83.33 at 84 and also at 100, 1,000 and a million.
- Sum of 16 numbers on 4 workers: 15 serial steps against 5 parallel, $S = 3.00$, $E = 75.0$ per cent.
- For 1,024 numbers: $N = 4$ gives $S = 3.98$ and $E = 99.5$ per cent; $N = 64$ gives 48.71 and 76.1 per cent; $N = 1024$ gives 102.30 and 10.0 per cent. These match the table above.
- $n/\log_2 n$ is 102.4 for $n = 1024$.
- A real tree sum of 1 to 16 on 4 workers gives 136 in 2 combining rounds.

**Line by line.**

- `values[i::workers]` deals the numbers round-robin to the workers.
- The `while` loop pairs the partial sums and counts rounds until one value remains.

:::warning What was not verified
These counts assume that each addition costs the same and that communication is free. On a real machine the tree rounds also cost network time, so the speedup is lower than shown.
:::

## 5. Where DLP shows up

- DLP works when the result of each element depends only on its own input.
- The three questions to ask: what is the element, what is the operation, and why can the elements be processed independently?

| Application | Element | Operation | Why independent |
| --- | --- | --- | --- |
| Image processing (blur) | Each output pixel | Weighted average of neighbours | Each output is written once and none reads another |
| ReLU activation | Each tensor entry | $\max(0, x)$ | No entry depends on another |
| Batch inference | Each sample in a batch | Forward pass with shared weights | Samples do not interact in the forward pass |
| Gradient reduction | Each gradient position | Sum of partial gradients | Different positions reduce independently |

- ReLU is mentioned because it is one of the most common activation functions in deep neural networks. Today GELU and others are also used.
- Batch inference: when many users query a chatbot, the system takes multiple queries together, batches them and then runs the forward pass.
- Training looks at forward propagation and back propagation. Questions: what share of forward propagation should be saved, and what share can be computed dynamically? These are among the problems studied.
- Gradient reduction is the ultimate goal. The per-position sums are DLP, and combining across GPUs adds the reduction tree above. So an all-reduce is DLP plus a reduction.
- DLP is great when an element's result depends only on its own input.
- If something depends on another output, which comes later, the speedup and efficiency must be raised by other means.

## 6. Questions raised at the end

### Where does the $N - 1$ in the overhead come from?

- **Reader question.** Where did the $N - 1$ in $c(N-1)$ come from?
- It is a modelling choice and is not derived here. On one processor there is nothing to coordinate, so the overhead is zero at $N = 1$, and each extra processor adds $c$.
- The deck connects it to ring all-reduce, which takes $2(N-1)$ communication steps. It is a simplified model; real latency, bandwidth, message size and topology also matter.
- The derivation of such formulas is not covered; the formula can be taken as is.

:::note Correction
In the recording the origin of $N - 1$ is attributed to a named law that cannot be recognised from the audio, and no source is given for it. The notes rely on the deck's own justification, the ring all-reduce step count.
:::

### What counts as overhead?

- **Reader question.** Why is it called overhead, and what is in it?
- The overhead is everything other than the compute time, looked at from the time perspective.
- Four kinds, in practice:
  - compute overhead: the time taken to complete the task;
  - data overhead: the time for the data to become available in the cache;
  - communication overhead: the time to move data from one system to another;
  - synchronization overhead: waiting for data from another processor.
- Also mutexes and locks that stop access to data, and cache misses (the CPU wants data and it is not in the cache).
- A Google search should respond in less than 100 milliseconds. For that, the engineer designing the hardware and the one designing the software have to talk to see where to optimize.
- The word is used because the aim is to see the most that can be pushed in compute.
- It applies to both serial and parallel work, because parallelizing adds more of it.
- Going forward there will be communication overheads, compute overheads and, within compute, serializable and parallelizable overheads.

### Is efficiency only about utilisation?

- **Reader question.** Is efficiency just utilisation?
- Yes, in terms of utilisation, and at the end of the day it is about cost.
- Compute should be used at 90 or 95 per cent, or whatever the organisation's policy is.
- It also applies to memory: if only 512 GB is bought where 1 TB would be ideal because of cost, the question becomes improving the efficiency of memory, the CPU and the bandwidth.
- Network efficiency is improved by not sending data. So the question is how to send a minimal amount of data.

### Does the serial time differ from the parallel part?

- **Reader question.** The serial part is written as $(1 - P)\,T_{\text{serial}}$ and the parallel part with $P$. Are they the same time?
- They can differ. The serial part is a fraction $1 - P$ of the total serial time. The parallel part is divided by the number of processes attached to it.
- The same $T_{\text{serial}}$ is used for both fractions because it is the one-processor time.

### Will CPU and GPU architectures be covered?

- **Reader question.** Will the architectures of the CPU and the GPU be studied?
- Yes. There are sessions on CPU architecture in more detail, on how to parallelize a task on a CPU so that it is fully used, and on the GPU too.
- Over 16 sessions it gets overwhelming, so the more complex material starts after the eighth session.

### Is there hardware-targeted work, such as edge devices?

- **Reader question.** Will there be a hardware-targeted proof of concept, for example for an edge platform, or will it be in a simulator?
- The work is code-centric rather than hardware-centric, focusing on algorithms. Another course, Scalable Machine Learning, is more hardware-centric.
- The code will be profiled and the numbers read, such as the number of cycles.
- Being able to do it on pen and paper matters more. A specification can be given to an AI coding assistant, which will generate code for two GPUs to talk to each other. The course aims at understanding how it works.
- If a hardware-based topic is wanted, such as edge devices, it is welcome as an assignment. The freedom is to work on what the person is passionate about.
- Demonstrations will use the virtual lab provided by the institute.
- Hardware cannot be built, so the work is writing hardware-aware optimization algorithms and software, including LLM inference optimization.

### Do the data-centre investments bring sustainable returns?

- **Reader question.** Will the investment in GPU data centres bring sustainable returns?
- The view given: optimization is the key. Today many are running behind hardware, and there may be a burst of the AI bubble on the hardware and software fronts.
- Data centres have to be redefined to become greener and more sustainable. The energy and water used are high, and the number of jobs per data centre is low because automation is high. This holds even for a 15 MW data centre, not only a gigawatt one.
- Whether it has a social impact is the million-dollar question, but returns will exist.
- How it is financed, as described: companies buy thousands of GPUs, and the GPUs are mapped to customers. A company that only operates data centres for inference may give a three-year contract based on business projections. The GPU vendor may extend a line of credit against that contract. It becomes a cycle in which everyone is happy for now.
- One training cluster of about 300,000 GPUs was mentioned for a large lab.

:::warning Not confirmed
The data-centre financing description and the cluster size are spoken opinions and figures that were not checked against any source for these notes. Treat them as views, not facts.
:::

## From the slides, not yet covered in class

- The class ended at the start of task-level parallelism. Everything below is deck slides 25 to 43, written out with worked numbers from this site.

:::note Added for this site
This section comes from the deck only. The code blocks, the Strassen check, the scheduling trace and the numbers printed from them were added for these notes. The class's own treatment of these topics is not available.
:::

### Task-level parallelism: different jobs at the same time

- Task-level parallelism (TLP) runs different, independent tasks concurrently, typically as threads or processes on separate cores.
- Unlike DLP, the tasks may run different code on different data.
- Examples in ML systems:
  - an inference server: one thread tokenizes incoming requests, the GPU runs the model on the current batch, and another thread writes responses and logs;
  - a training pipeline: while the GPU trains on batch $k$, CPU workers load and preprocess batch $k + 1$.
- From the second step on, loading batch $k+1$ overlaps training on batch $k$, hiding the loading time.

| | DLP | TLP |
| --- | --- | --- |
| Unit of work | Data element | Distinct task |
| Scales with | Data size $n$ | Number of tasks $m$ |
| Main limit | Data movement | Longest task |

- With $m$ independent tasks at most $m$ processors can be busy. With 3 tasks a fourth processor has nothing to do.
- A meeting example on the slide: meeting hall 5 min, enable camera 3 min, handout 2 min, total 10 min serially; in parallel the longest, 5 min.

#### Serial adds, parallel takes the maximum

$$T_{\text{serial}} = \sum_{i=1}^{m} t_i, \qquad T_{\text{parallel}} = \max_i t_i, \qquad S = \frac{\sum_i t_i}{\max_i t_i} \le m$$

- In words: one processor adds the times; with one processor per task the job ends with the longest, which is the critical path of independent tasks.
- Example: test-set evaluation 5 s, model export 3 s and metrics upload 2 s.
  1. Serial: $5 + 3 + 2 = 10$ s. Parallel: $\max(5, 3, 2) = 5$ s.
  2. $S = 2$, not 3, because the 5-second task is half of all the work and cannot be split.
  3. P2 and P3 idle for 2 s and 3 s.

<Infographic src="/img/bits-mlso-m/s2-deck-26-tlp-serial-vs-parallel.png" alt='A single CPU running three tasks in sequence over 10 seconds above three processors running tasks of 5, 3 and 2 seconds side by side, with a vertical line at 5 seconds' caption="One CPU takes 10 s. Three processors finish at 5 s, the length of the longest task." />

#### Load balance

- With $m$ tasks on $m$ processors the balanced time is the mean $\bar t = \sum_i t_i / m$. The load balance ratio compares the actual time with it:

$$\text{LBR} = \frac{\max_i t_i}{\bar t}, \qquad E = \frac{S}{m} = \frac{1}{\text{LBR}}$$

- In words: $\text{LBR} = 1$ is perfect balance, and efficiency is its inverse.
- Example: a batch of 300 samples split 150, 100, 50 over 3 GPUs at 1 ms per sample.
  1. $\bar t = 100$ ms but the step takes 150 ms, so $\text{LBR} = 1.5$ and $E = 0.67$.
  2. GPU1 and GPU2 idle for 50 and 100 ms: 150 of 450 GPU-ms (33 per cent) per step.

#### Scheduling more tasks than processors

- With $m > p$ tasks, a schedule assigns each task to a processor. With $A_j$ the tasks on processor $j$, the makespan is

$$\text{makespan} = \max_j \sum_{i \in A_j} t_i$$

- In words: the finish time of the busiest processor.
- **Round-robin:** task $i$ goes to processor $((i - 1) \bmod p) + 1$, ignoring loads.
- **Longest processing time first (LPT):** sort tasks by decreasing time, give each to the least-loaded processor.
- Example: five tuning trials of 4, 4, 3, 3 and 2 hours on three GPUs.
  - Round-robin loads are 7, 6 and 3 hours, so the makespan is 7 h.
  - LPT trace: 4 to GPU1 gives (4, 0, 0); 4 to GPU2 gives (4, 4, 0); 3 to GPU3 gives (4, 4, 3); 3 to GPU3 gives (4, 4, 6); 2 to GPU1 gives (6, 4, 6). The makespan is 6 h.
- The same hardware finishes an hour earlier purely from better scheduling.
- A slide with a team-leader meeting (tasks A, B, C of 20, 10 and 4 minutes at 12:00, 12:02 and 12:04) uses the same idea of tasks arriving at one processor; its timing is not stated clearly enough to rework.

#### How good can a schedule be?

- Lower bound for any schedule, with $T_{\text{OPT}}$ the optimal makespan:

$$T_{\text{OPT}} \ge \max\left(\frac{\sum_i t_i}{p},\ \max_i t_i\right)$$

- In words: the work must fit on $p$ processors, and no task can be split.
- Greedy upper bound (a free processor takes the next task). Let task $j$ finish last, starting at $s_j$. Before $s_j$ all processors were busy, so

$$s_j \le \frac{\sum_i t_i - t_j}{p}, \qquad T_{\text{greedy}} \le \frac{\sum_i t_i}{p} + \max_i t_i \le 2\,T_{\text{OPT}}$$

- In words: greedy is never worse than twice optimal (Graham, 1966). LPT tightens this to $4/3$ (Graham, 1969).
- Tuning example (16 h, $p = 3$): lower bound $\max(16/3, 4) = 5.33$ h, LPT 6 h, greedy bound $16/3 + 4 = 9.33$ h.

<MlsoSchedulingLab />

**What each control does**

- **Play, Step, Reset:** place the next trial, one per tick.
- **rule:** round-robin deals tasks out in turn; LPT gives the longest remaining task to the least-loaded GPU.

**Try it yourself**

1. Choose round-robin and press Play to the end.
   - GPU1 carries $4 + 3 = 7$ h, the makespan is 7 h and the loads are (7, 6, 3).
2. Choose longest first (LPT) and press Play to the end.
   - The loads are (6, 4, 6) and the makespan is 6 h, on the same GPUs.
3. Compare with the lower bound of 5.33 h.
   - No whole-task schedule reaches it, because tasks cannot be split and 5.33 is not a sum of 4, 4, 3, 3 and 2.

#### The cost of coordination

- With coordination cost the parallel time gains the overhead term:

$$T_{\text{parallel}} = \max_i t_i + T_{\text{overhead}}, \qquad S = \frac{\sum_i t_i}{\max_i t_i + T_{\text{overhead}}}$$

- In words: every millisecond of coordination sits in the denominator and lowers the speedup.
- Sources in distributed ML: communication (gradient all-reduce), synchronization (a barrier before the optimizer step), and scheduling and runtime overhead (task creation, context switching, kernel launches).
- Example: three post-training jobs had $S = 2$. With 1 s of overhead, $S = 10/6 = 1.67$.
- **Granularity.** If a master creates $k$ tasks one after another, each costing $o$, then $T_{\text{overhead}} = k\,o$. A 1 ms job split into $k = 1{,}000$ tasks with $o = 0.01$ ms costs 10 ms of overhead, ten times the work. Tasks must be coarse enough that their work outweighs their overhead.

```python
def tlp(times, overhead=0.0):
    serial = sum(times)
    parallel = max(times) + overhead
    return serial, parallel, serial / parallel

print("evaluation 5 s, export 3 s, upload 2 s")
s, p, sp = tlp([5, 3, 2])
print(f"serial {s} s, parallel {p} s, speedup {sp:.2f}, idle P2 {p - 3} s, idle P3 {p - 2} s")
s, p, sp = tlp([5, 3, 2], overhead=1)
print(f"with 1 s overhead: parallel {p} s, speedup {sp:.2f}")
print("granularity: 1000 tasks x 0.01 ms =", 1000 * 0.01, "ms against a 1 ms job")

print()
loads = [150, 100, 50]
mean = sum(loads) / len(loads)
lbr = max(loads) / mean
idle = sum(max(loads) - x for x in loads)
print(f"loads {loads}: mean {mean:.0f}, max {max(loads)}, LBR {lbr:.2f}, E {1 / lbr:.2f}")
print(f"idle GPU-ms {idle} of {max(loads) * 3} = {idle / (max(loads) * 3):.0%}")

print()
trials = [4, 4, 3, 3, 2]

def round_robin(tasks, p):
    loads = [0] * p
    for i, t in enumerate(tasks):
        loads[i % p] += t
    return loads

def lpt(tasks, p):
    loads = [0] * p
    for t in sorted(tasks, reverse=True):
        loads[loads.index(min(loads))] += t
        print("   place", t, "->", loads)
    return loads

rr = round_robin(trials, 3)
print("round robin loads", rr, "makespan", max(rr))
print("LPT trace")
l = lpt(trials, 3)
print("LPT loads", l, "makespan", max(l))
total, longest = sum(trials), max(trials)
print(f"lower bound max({total}/3, {longest}) = {max(total / 3, longest):.2f}")
print(f"greedy bound {total}/3 + {longest} = {total / 3 + longest:.2f}")
```

**Reading the output.**

- Evaluation, export and upload: serial 10 s, parallel 5.0 s, speedup 2.00; P2 idle 2.0 s and P3 idle 3.0 s; with 1 s overhead speedup 1.67.
- Granularity: 1,000 tasks of 0.01 ms add 10.0 ms against a 1 ms job.
- Loads (150, 100, 50): mean 100, max 150, LBR 1.50, efficiency 0.67, idle 150 of 450 GPU-ms, which is 33 per cent.
- Round robin loads are [7, 6, 3] with makespan 7. LPT places 4, 4, 3, 3, 2 and ends at [6, 4, 6], makespan 6.
- Lower bound 5.33 and greedy bound 9.33, the same as the deck.

**Line by line.**

- `loads.index(min(loads))` finds the least-loaded processor, and ties go to the lower number.
- `sorted(tasks, reverse=True)` is the longest-first ordering of LPT.

### Algorithm-specific parallelism: let the algorithm decide the split

- Consider sorting a 1 TB training log by timestamp across 3 machines.
- Sorting three separate shards is not enough. Their results must be combined into one global order: either merge the sorted shards, or range-partition the data first (the way Spark does).
- **Algorithm-specific parallelism (ASP)** uses the mathematical structure of the algorithm to decide how to split the work and how to combine the partial results.
- DLP and TLP are standard terms in computer architecture. ASP is this course's category for parallelism exposed by algorithm structure, common in scientific computing and signal processing.
- Structures to exploit:
  - recurrence: merge sort solves $T(n) = 2T(n/2) + O(n)$, two independent halves per level;
  - block decomposition: matrix multiplication splits into products of sub-blocks;
  - algebraic independence: output blocks $C_{ij}$ can be computed separately;
  - divide and conquer: the FFT splits a transform into even- and odd-indexed halves.

#### Parallel merge sort, step by step

- Merge sort splits the input in half, sorts each half recursively and merges the results.
- With $n = 8$ numbers on $N = 2$ processors: split into two halves of 4, sort both halves at once (one per processor), then merge on one processor, one step per output element.
- Cost model: sorting $k$ elements costs $k \log_2 k$ steps.

$$T_2(n) = \frac{n}{2}\log_2\frac{n}{2} + n$$

- In words: sort two halves at the same time, then merge $n$ outputs in sequence.
- For $n = 8$: $T_{\text{serial}} = 24$, $T_2 = 8 + 8 = 16$, so $S = 1.5$, not 2.
- Trace on 38, 27, 43, 3, 9, 82, 10, 5: P1 sorts 38, 27, 43, 3 into 3, 27, 38, 43; P2 sorts 9, 82, 10, 5 into 5, 9, 10, 82. The merge compares heads (3 vs 5 gives 3; 27 vs 5 gives 5; 27 vs 9 gives 9 and so on) and ends with 3, 5, 9, 10, 27, 38, 43, 82.
- The halves sort in parallel, but the merge waits for both and runs on one processor.

<MlsoMergeSortLab />

**What each control does**

- **Play, Step, Reset:** show the input, the split, the two halves sorted at the same time, and then one merged output per tick.

**Try it yourself**

1. Press Step twice. Both halves of 4 are sorted at the same time, 8 steps each, so the sort phase costs 8, not 16.
2. Step through the merge. Eight outputs take 8 more steps, one per output, for a total of 16 against 24 serially.
3. Read the speedup at the end: 1.50. The sequential merge is what holds it below 2.

#### Why merge sort speeds up only by $O(\log n)$

- With unlimited processors every pair at every level sorts concurrently, so only the merges take time, each level waiting for the one below:

$$T_\infty(n) = T_\infty(n/2) + n \;<\; 2n, \qquad S = \frac{n \log_2 n}{2n} = \frac{\log_2 n}{2}$$

- In words: the merge times form the geometric series $n + n/2 + n/4 + \dots < 2n$, so the speedup is half the log of $n$.
- Level table: top merge 1 of size $n$ costs $n$; second level 2 of size $n/2$ costs $n/2$; third 4 of size $n/4$ costs $n/4$; total less than $2n$.
- For $n = 2^{20}$, $\log_2 n = 20$ and $S \approx 10$, even with up to $n$ processors.
- Faster parallel sorts also parallelize the merge (Cole, 1988).

#### Work, span and parallelism

- Model a computation as a directed acyclic graph: nodes are operations and edges are dependencies. The work $W$ is the total cost of all nodes. The span $D$ is the cost of the longest path.

$$T_p \ge \frac{W}{p}, \qquad T_p \ge D, \qquad T_p \le \frac{W}{p} + D$$

- In words: you cannot beat work over $p$ or the span, and a good scheduler gets within their sum (Brent's bound). So the speedup is at most the parallelism $W/D$.
- Merge sort: $W = n \log_2 n$ and $D \approx 2n$, so $W/D = (\log_2 n)/2$.
- For $n = 8$ the graph has three merge levels: $W = 3 \times 8 = 24$ and $D = 2 + 4 + 8 = 14$ along the longest path, so $W/D \approx 1.7$.
- With $p = 4$ and $n = 2^{20}$: $W = 20n$, so $T_4 \le 20n/4 + 2n = 7n$ and $S \ge 20/7 \approx 2.9$.

<Infographic src="/img/bits-mlso-m/s2-deck-36-merge-sort-dag.png" alt='A binary tree of merge nodes for n equal 8: eight leaves of size 1, four merge-2 nodes, two merge-4 nodes and one merge-8 node, with the longest path marked in red' caption="Work is the cost of all nodes, 24. Span is the cost of the longest path, 2 + 4 + 8 = 14." />

```python
import math

def merge_sort_trace(xs):
    work = 0
    def rec(a):
        nonlocal work
        if len(a) == 1:
            return a
        mid = len(a) // 2
        left, right = rec(a[:mid]), rec(a[mid:])
        out, i, j = [], 0, 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                out.append(left[i]); i += 1
            else:
                out.append(right[j]); j += 1
        out += left[i:] + right[j:]
        work += len(out)
        return out
    return rec(xs), work

xs = [38, 27, 43, 3, 9, 82, 10, 5]
sorted_xs, work = merge_sort_trace(xs)
print(sorted_xs, "merge work", work)

n = 8
serial = n * math.log2(n)
two = (n / 2) * math.log2(n / 2) + n
print("serial", serial, "two processors", two, "speedup", serial / two)

print()
print("unlimited processors: T(n) = T(n/2) + n, speedup = log2(n) / 2")
for k in [3, 10, 20]:
    n = 2 ** k
    t = sum(n / 2 ** i for i in range(k))
    print(f"n=2^{k}: T_inf={t:.0f} (< 2n={2 * n}), speedup {n * k / t:.2f}, log2(n)/2={k / 2}")

print()
W = 8 * 3
D = 2 + 4 + 8
print("DAG for n=8: W =", W, "D =", D, "W/D =", round(W / D, 2))
n = 2 ** 20
W, D = n * 20, 2 * n
print("n=2^20, p=4: Brent upper bound on time", W / 4 + D, "=", (W / 4 + D) / n, "n; speedup at least", round(W / (W / 4 + D), 2))
print("parallelism ceiling W/D =", W / D)
```

**Reading the output.**

- The traced merge sort returns 3, 5, 9, 10, 27, 38, 43, 82 with merge work 24.
- Two processors: serial 24.0, parallel 16.0, speedup 1.5.
- Unlimited processors: $n = 8$ gives $T_\infty = 14$ and speedup 1.71; $2^{10}$ gives 5.00; $2^{20}$ gives 10.00 and $T_\infty = 2{,}097{,}150 < 2n$.
- DAG: $W = 24$, $D = 14$, $W/D = 1.71$. For $n = 2^{20}$ and $p = 4$ the bound is $7n$, the speedup is at least 2.86 and the parallelism ceiling is 10.0.

**Line by line.**

- `work += len(out)` counts each merge at the size of its output, which is the work $W$.
- `sum(n / 2 ** i for i in range(k))` is the series $n + n/2 + n/4 + \dots$.

#### Matrix multiplication: blocks that never collide

- GPU libraries split $A$ and $B$ into blocks (tiles). Each output block is a sum of block products:

$$C_{ij} = \sum_k A_{ik} B_{kj}, \qquad C_{11} = A_{11}B_{11} + A_{12}B_{21}$$

- In words: an output block needs one block row of $A$ and one block column of $B$.
- A 2 by 2 block grid has 8 block products and none needs another's result.
- With 4 processors, one per output block, each computes two products and adds them locally, so no two write the same block and no locks are needed.
- With 8 processors, one per product, the two products of each block are on different processors and must be added across them.

#### Strassen's algorithm

- Block multiplication needs 8 block products. Strassen's algorithm forms 7 from sums of blocks, at the cost of extra additions:

$$T(n) = 7\,T(n/2) + O(n^2)$$

- In words: seven half-size products plus a quadratic amount of addition.
- The seven products:

$$\begin{aligned} M_1 &= (A_{11} + A_{22})(B_{11} + B_{22}), & M_5 &= (A_{11} + A_{12})B_{22},\\ M_2 &= (A_{21} + A_{22})B_{11}, & M_6 &= (A_{21} - A_{11})(B_{11} + B_{12}),\\ M_3 &= A_{11}(B_{12} - B_{22}), & M_7 &= (A_{12} - A_{22})(B_{21} + B_{22}),\\ M_4 &= A_{22}(B_{21} - B_{11}) \end{aligned}$$

- The output blocks:

$$C_{11} = M_1 + M_4 - M_5 + M_7,\quad C_{12} = M_3 + M_5,\quad C_{21} = M_2 + M_4,\quad C_{22} = M_1 - M_2 + M_3 + M_6$$

- In words: each $M$ is one block multiplication, all seven are independent, and the outputs are built by additions.
- With up to 7 processors the top level takes one product time instead of seven, while the $O(n^2)$ additions remain.
- Seven products and 18 block additions replace 8 products and 4 additions. For $n = 1024$ there are 10 levels and $(7/8)^{10} \approx 0.26$, about 3.8 times fewer scalar multiplications.
- Unrolling: level $i$ has $7^i$ subproblems of size $n/2^i$, each doing $c$ times its size squared in additions.

$$\text{level } i \text{ costs } c\,n^2 \left(\tfrac{7}{4}\right)^i, \qquad \sum_i \approx \Theta\left(n^{\log_2 7}\right) \approx n^{2.81}$$

- In words: each level costs 7/4 times the one above, so the leaves dominate and the sum is $n^{\log_2 7}$. With 8 subproblems it would be $\Theta(n^3)$. This agrees with the Master Theorem.
- For $n = 1024$: $n^3 = 1.07 \times 10^9$ against $n^{2.81} \approx 2.8 \times 10^8$, a 3.8 times saving.

#### The split-and-combine pattern

- Merge sort and Strassen share one pattern: solve independent subproblems in parallel, then combine.

$$T_{\text{parallel}} = \frac{W_{\text{sub}}}{N} + T_{\text{combine}}, \qquad S \le \frac{T_{\text{serial}}}{T_{\text{combine}}}$$

- In words: the combine step does not shrink with $N$ and plays the role of the sequential term in Amdahl's law.

| Algorithm | Parallel subproblems | Combine step |
| --- | --- | --- |
| Merge sort | Sort the two halves | Merge, $O(n)$ |
| Strassen | 7 block products | Block additions, $O(n^2)$ |
| FFT | Even and odd halves | Butterflies, $O(n)$ |

- Caution: not every structured algorithm has a single combine step. In general the whole dependency structure sets the limit, the critical path or span.
- ASP in practice: merge sort sorts halves then merges; the FFT uses a recursive even-odd decomposition; matrix multiplication uses block multiplication and Strassen; numerical PDE solvers decompose the domain so each processor owns a region of the grid.
- Efficiency depends on three things: the number of subproblems (enough to keep processors busy), the combine time (it sets the ceiling), and the granularity (split only while each subproblem outweighs its overhead).

```python
import numpy as np

rng = np.random.default_rng(0)
A = rng.integers(-5, 6, (2, 2))
B = rng.integers(-5, 6, (2, 2))
A11, A12, A21, A22 = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
B11, B12, B21, B22 = B[0, 0], B[0, 1], B[1, 0], B[1, 1]
M1 = (A11 + A22) * (B11 + B22)
M2 = (A21 + A22) * B11
M3 = A11 * (B12 - B22)
M4 = A22 * (B21 - B11)
M5 = (A11 + A12) * B22
M6 = (A21 - A11) * (B11 + B12)
M7 = (A12 - A22) * (B21 + B22)
C = np.array([[M1 + M4 - M5 + M7, M3 + M5], [M2 + M4, M1 - M2 + M3 + M6]])
print("A =", A.tolist(), " B =", B.tolist())
print("Strassen:", C.tolist())
print("numpy   :", (A @ B).tolist(), " equal:", bool((C == A @ B).all()))

print()
print("8 block products per level against 7")
for levels in [1, 5, 10]:
    print(f"levels={levels:2d}  (7/8)^levels = {(7 / 8) ** levels:.3f}")
n = 1024
print("n=1024: n^3 =", f"{n ** 3:.3e}", " n^log2(7) =", f"{n ** np.log2(7):.3e}", " ratio", round(n ** 3 / n ** np.log2(7), 2))
print("exponent log2(7) =", round(np.log2(7), 4))

print()
print("Strassen level costs c*n^2*(7/4)^i, n = 1024, c = 1")
for i in [0, 1, 2, 5, 10]:
    print(f"level {i:2d}: {7 ** i} subproblems of size {n // 2 ** i:4d}, cost {7 ** i * (n // 2 ** i) ** 2:,}")

print()
print("split and combine: T = W_sub/N + T_combine, ceiling = T_serial / T_combine")
W_sub, T_combine = 1000, 100
for N in [1, 4, 16, 1000]:
    t = W_sub / N + T_combine
    print(f"N={N:4d}  T={t:7.1f}  S={(W_sub + T_combine) / t:5.2f}")
print("ceiling", (W_sub + T_combine) / T_combine)
```

**Reading the output.**

- On a random 2 by 2 pair the Strassen result equals numpy's: `[[-18, -30], [15, 15]]`.
- $(7/8)^{\text{levels}}$ is 0.875, 0.513 and 0.263 for 1, 5 and 10 levels. For $n = 1024$: $n^3 = 1.074 \times 10^9$, $n^{\log_2 7} = 2.825 \times 10^8$, ratio 3.8. $\log_2 7 = 2.8074$.
- Level cost grows from 1,048,576 at the top to 282,475,249 at the leaves, so the leaves dominate.
- Split and combine with $W_{\text{sub}} = 1000$ and $T_{\text{combine}} = 100$: $S = 3.14$ at $N = 4$, 6.77 at 16 and 10.89 at 1,000, against a ceiling of 11.0.

**Line by line.**

- `rng.integers(-5, 6, (2, 2))` draws small integer blocks so the check is exact.
- `(C == A @ B).all()` compares Strassen's output to ordinary multiplication.

### Comparing the three paradigms

| Paradigm | Concept | Example | Hardware | Typical limit |
| --- | --- | --- | --- | --- |
| Data-level (DLP) | Same operation on many data elements | Vector addition, image filter | GPUs, SIMD units | Data movement, dependencies |
| Task-level (TLP) | Different tasks run concurrently | Data loading during training | Multi-core CPUs, clusters | Number of tasks, longest task, imbalance |
| Algorithm-specific (ASP) | Parallelism from problem structure | Merge sort, FFT, Strassen | CPUs, GPUs, clusters | Critical path, combine steps, communication |

- DLP scales with data size, TLP with the number of tasks, ASP with the algorithm's structure.
- These are typical limits. Every paradigm can also be limited by memory bandwidth, overhead and dependencies.
- The decision flow is in the picture in [Parallelization overhead and best N](/docs/bits/mlso-madhusudhanan/session-2/paradigms-overhead): same operation on many elements gives DLP, several independent tasks gives TLP, recursive or algebraic structure gives ASP.
- One training step uses all three: CPU workers overlap loading (TLP), GPU kernels apply element-wise operations and tiled matrix products (DLP and ASP), and the interconnect does the gradient all-reduce (DLP plus a reduction).
- They are ways of exposing parallelism, not exclusive categories.

## Common mistakes

- **Assuming DLP always gives speedup $N$.**
  - Why it feels right: the split is clean and no output waits for another.
  - Do instead: check the memory ceiling $B\,t_{\text{op}}/b$ and the reduction cost. Here the ceiling was 83.3.
- **Ignoring integer division on small problems.**
  - Why it feels right: $n/N$ looks fine.
  - Do instead: use $\lceil n/N \rceil$. $n = 10$ on 4 workers gives 3.33, not 4.
- **Running one worker per number in a reduction.**
  - Why it feels right: maximum parallelism.
  - Do instead: look at efficiency. 1,024 workers for 1,024 numbers is 10 per cent efficient.
- **Reading the speedup of a split-and-combine algorithm without the combine step.**
  - Why it feels right: the subproblems divide perfectly.
  - Do instead: add $T_{\text{combine}}$. The ceiling is $T_{\text{serial}}/T_{\text{combine}}$.
- **Scheduling by order of arrival.**
  - Why it feels right: it is simple.
  - Do instead: sort longest first. LPT beat round-robin, 6 h against 7 h.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> 12 elements are shared by 3 workers. How many elements does each get, and what is the speedup with no overhead?</summary>

- Each gets $12/3 = 4$. The speedup is $N = 3$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does DLP need so that all workers stay busy?</summary>

- Independent elements: each result depends only on its own inputs, and the shares are about equal.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> $n = 10$ elements on $N = 4$ workers. Give the speedup and efficiency.</summary>

- The largest share is $\lceil 10/4 \rceil = 3$, so $S = 10/3 = 3.33$ and $E = 3.33/4 = 83$ per cent.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With 12 bytes per element, 1 TB/s and 1 ns per operation, what is the maximum speedup of vector addition?</summary>

- $10^{12} \times 10^{-9}/12 = 83.3$. More than 83 workers do not help.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Sum 1,024 numbers on 64 workers. Give $S$ and $E$.</summary>

- Local sums cost $1024/64 - 1 = 15$ steps and the tree costs $\log_2 64 = 6$ rounds, so 21 steps.
- $S = 1023/21 = 48.7$ and $E = 76.1$ per cent.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why is the all-reduce "DLP plus a reduction" and not pure DLP?</summary>

- Each gradient position is summed independently, which is data-parallel.
- Combining the sums across GPUs needs a reduction tree and communication.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Tasks of 4, 4, 3, 3 and 2 hours run on 3 GPUs. Give the round-robin and LPT makespans and the lower bound.</summary>

- Round-robin loads are 7, 6 and 3 so the makespan is 7 h. LPT loads are 6, 4 and 6 so it is 6 h.
- The lower bound is $\max(16/3, 4) = 5.33$ h.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> For merge sort on $2^{20}$ numbers with a sequential merge, what is the speedup ceiling, and what does Brent's bound give on 4 processors?</summary>

- The ceiling is $\log_2 n/2 = 10$.
- Brent gives $T_4 \le 7n$ and so $S \ge 20/7 \approx 2.9$.

</details>

## Go deeper

- Hillis and Steele (1986) on data-parallel algorithms, Williams, Waterman and Patterson (2009) on the roofline model, Graham (1966, 1969) on scheduling bounds, Cole (1988) on parallel merge sort and Strassen (1969), as cited in the deck. None was re-opened for these notes.
- Change `b` in block 2 to 24 bytes and check that the ceiling halves to 41.67.

## Check yourself

- I can split $n$ elements over $N$ workers and compute the speedup with integer division.
- I can compute the memory-bound ceiling $B\,t_{\text{op}}/b$ and say what raises it.
- I can compute the speedup and efficiency of a parallel sum with a combining tree.
- I can compute the load balance ratio and a makespan for a schedule.
- I can say what limits each of DLP, TLP and ASP.

## Where to go next

- Next: [Session 3 before you start](/docs/bits/mlso-madhusudhanan/session-3/before-you-start), where the same ideas meet real hardware.
- Related: [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl).
