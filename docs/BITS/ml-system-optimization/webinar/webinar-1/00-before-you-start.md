---
id: bits-mlso-web1-prereqs
title: "Before you start: what Webinar 1 assumes you know"
sidebar_label: "Webinar 1 · Before you start"
sidebar_position: 1
slug: /bits/ml-system-optimization/webinar/web1/before-you-start
description: "The small ideas Webinar 1 on concurrency and Dask builds on: wall time, speedup, independent tasks, threads and processes, blocked sums on arrays, a task graph as plain data, and the scikit-learn fit and transform pattern."
tags: [bits, ml-system-optimization, webinar]
---

**In one line.** Webinar 1 needs a feel for speedup, for tasks that wait on each other, for splitting an array into blocks, and for what a thread, a process and a cluster are.

:::note Source and status
- Prepares for Webinar 1 of ML System Optimization (S1-26_AIMLCZG516), held on 26 November 2026, with its 26-slide deck `Webinar_1_concurrency_dask.pptx`.
- The two code blocks were run with Python 3.12.4, NumPy 2.5.5 and Dask 2026.11.0 on one Apple M3 Pro laptop (12 logical cores).
- Pieces marked "General background" are not taught in this course.
- The webinar had no quiz.
:::

:::tip Before you start
- Reading time: about 15 minutes, plus 3 minutes to run the code.
- After this page you can:
  - compute a speedup and an efficiency from two timings;
  - add up the pieces of an array and get the same answer as adding the whole;
  - read a small dependency graph and say which tasks can start first.
:::

## The path of the webinar

```mermaid
flowchart LR
  A["Why parallelism"] --> B["Threads, processes,<br/>the GIL"]
  B --> C["Dask: lazy graph,<br/>collections"]
  C --> D["Scheduler, cluster,<br/>futures, dashboard"]
  D --> E["Dask-ML"]
```

**Diagram.** The five steps of Webinar 1, and the ideas below that each step uses.

## Wall time and CPU time

- Wall time (wall-clock time) is the time on a clock on the wall from the start of a job to its end.
- CPU time is the time the processor actually spent computing for your job.
- A job that only waits (for a network answer, for a file) has a long wall time and almost no CPU time.
- Example: a script sleeps 1 s, then computes for 0.25 s. Wall time 1.25 s, CPU time 0.25 s.
- Used in: [Arrays, delayed, clusters, futures and Dask-ML](/docs/bits/ml-system-optimization/webinar/web1/distributed-futures) (reading `%%time` outputs).
- General background.

## Speedup and efficiency

- Speedup: $S = T_{\text{serial}} / T_{\text{parallel}}$. Efficiency: $E = S / N$ on $N$ workers.
- In words: speedup says how many times faster; efficiency says what share of the workers did useful work.
- Example: 18 s on one worker and 11 s on two give $S = 18/11 = 1.64$ and $E = 1.64/2 = 0.82$.
- Amdahl's law: the part that must run one step after another limits the speedup.
- Taught in: [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).

## Independent tasks and the longest task

- Two tasks are independent when neither needs the result of the other.
- Independent tasks may run at the same time. Dependent tasks must wait.
- With independent tasks of 5, 3 and 2 s, one worker needs 10 s and three workers need 5 s, the longest task.
- Taught in: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).

## Work, span and the critical path

- Work: the total of all task costs. Span (critical path): the longest chain of tasks that depend on each other.
- No number of workers can finish faster than the span, so speedup is at most work divided by span.
- Example: tasks of 2 s and 3 s that can run side by side, then one 4 s task that needs both. Work 9 s, span 3 + 4 = 7 s, speedup at most $9/7 = 1.29$.
- Taught in: [Algorithm-specific parallelism and choosing a paradigm](/docs/bits/ml-system-optimization/session-2/algorithm-specific-and-choosing) (work and span).

## Overhead

- Handing work to a worker costs time: starting it, sending data, collecting results.
- If a task is tiny, the handling can cost more than the task.
- Taught in: [Parallelization and coordination overhead](/docs/bits/ml-system-optimization/session-2/overhead-model).

## Cores, threads and processes

- A core is one unit of a processor that runs one instruction stream at a time.
- A process is a running program with its own memory. A thread is a line of execution inside a process, sharing its memory.
- A cluster is several machines joined by a network that cooperate on one job.
- Taught in: [Multi-core CPUs](/docs/bits/ml-system-optimization/session-3/multicore-cpus), [Threads, pipelines, SIMD and MIMD](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd) and [Clusters and resource management](/docs/bits/ml-system-optimization/session-3/clusters-and-resource-management).

## Arrays and tables: NumPy and pandas

- A NumPy array holds numbers in one block of memory. `x.sum()` adds them, `x.mean()` averages them.
- A pandas DataFrame is a table with named columns. `df.groupby("Origin").DepDelay.mean()` gives one average per group.
- Dask copies both interfaces, so you need these two first.
- General background.

## Blocks: adding pieces gives the same sum

- An array can be cut into pieces. Adding the sum of each piece gives the sum of the whole.
- Each piece can be summed by a different worker, because the pieces do not depend on each other.
- A mean needs more care: the mean of piece means is wrong when the pieces have different sizes. Add the sums and divide by the total count.
- Example: $1+2+3+4 = 10$ equals $(1+2) + (3+4) = 3 + 7$.

```mermaid
flowchart LR
  X["array of 1,000,000"] --> S["cut into 8 pieces"]
  S --> P["8 partial sums<br/>one per piece"]
  P --> T["add the partial sums"]
  T --> R["total"]
```

**Diagram.** Cut, sum each piece, add the sums.

### Code you can run: blocks and partial sums

- The block cuts an array of one million numbers into pieces, adds the pieces and compares with the direct answer.

```python
import time

import numpy as np

x = np.arange(1, 1_000_001, dtype=np.float64)

whole = x.sum()
halves = x[:500_000].sum() + x[500_000:].sum()
print("sum of the whole array:", whole)
print("sum of two halves added:", halves, "same:", whole == halves)

pieces = np.array_split(x, 8)
partial = [p.sum() for p in pieces]
print("8 pieces of", len(pieces[0]), "numbers; partial sums:", [int(v) for v in partial[:3]], "...")
print("sum of partial sums:", sum(partial), "same:", sum(partial) == whole)

mean_whole = x.mean()
mean_blocked = sum(p.sum() for p in pieces) / sum(len(p) for p in pieces)
print("mean from blocks: %.1f, mean directly: %.1f" % (mean_blocked, mean_whole))

wrong = np.mean([p.mean() for p in np.array_split(x[:10], 3)])
right = x[:10].mean()
print("mean of block means on uneven blocks: %.3f, true mean: %.3f" % (wrong, right))
```

**Reading the output.**

```text
sum of the whole array: 500000500000.0
sum of two halves added: 500000500000.0 same: True
8 pieces of 125000 numbers; partial sums: [7812562500, 23437562500, 39062562500] ...
sum of partial sums: 500000500000.0 same: True
mean from blocks: 500000.5, mean directly: 500000.5
mean of block means on uneven blocks: 5.833, true mean: 5.500
```

- Both sums are 500000500000, as the formula $n(n+1)/2$ with $n = 10^6$ gives.
- Eight pieces of 125,000 numbers each give eight partial sums. Adding them gives the same total.
- The mean built from block sums and block sizes matches the direct mean (500000.5).
- The last line is the trap: block sizes 4, 3 and 3 give block means 2.5, 6 and 9, whose plain average is 5.833, not the true 5.5.

**Line by line.**

- `np.array_split(x, 8)` cuts the array into 8 nearly equal pieces (views of the same memory, no copy).
- `sum(p.sum() for p in pieces) / sum(len(p) for p in pieces)` is the correct blocked mean: total over total count.
- `x[:10]` is the first ten numbers, split in 3 so that the sizes are unequal.

## A task graph is only data

- A task graph lists tasks and what each one needs. Nothing runs until someone asks for an answer.
- In Dask a task graph is a plain Python dictionary: a key is a name, a value is either a number or a tuple of a function and the names of its inputs.
- Example: `"z": (add, "x", "y")` means: when `x` and `y` are ready, call `add` on them and call the result `z`.

```mermaid
flowchart LR
  a["a = 1"] --> x["x = inc(a)"]
  b["b = 2"] --> y["y = inc(b)"]
  x --> z["z = add(x, y)"]
  y --> z
```

**Diagram.** The five-entry graph of the next block. An arrow means "needs".

### Code you can run: a graph as a dictionary

- The block builds a five-entry graph, asks for one answer and shows that only the needed tasks run.

```python
from dask import get


def inc(x):
    return x + 1


def add(x, y):
    return x + y


graph = {
    "a": 1,
    "b": 2,
    "x": (inc, "a"),
    "y": (inc, "b"),
    "z": (add, "x", "y"),
}

print("nothing has run yet; the graph is only data with", len(graph), "entries")
print("the recipe for z:", graph["z"][1:], "means: add the results of x and y")
print("running it:", get(graph, "z"))
print("asking for a smaller target runs less work:", get(graph, "x"))

calls = []


def traced(name, value):
    calls.append(name)
    return value


chain = {"p": (traced, "load p", 10), "q": (traced, "load q", 20), "r": (add, "p", "q")}
print("result:", get(chain, "r"), "tasks that ran:", sorted(calls))
```

**Reading the output.**

```text
nothing has run yet; the graph is only data with 5 entries
the recipe for z: ('x', 'y') means: add the results of x and y
running it: 5
asking for a smaller target runs less work: 2
result: 30 tasks that ran: ['load p', 'load q']
```

- Building the dictionary computes nothing. `get(graph, "z")` runs `inc` twice and `add` once, and returns 5.
- Asking for `"x"` alone returns 2 and never touches `y` or `z`.
- In the last graph the tasks `p` and `q` ran, the answer is 10 + 20 = 30, and nothing else ran.

**Line by line.**

- `from dask import get` is the simplest scheduler: it walks the dictionary and runs what is needed.
- The strings `"load p"` and `"load q"` are ordinary values, not keys, so they are passed to `traced` as text.
- `calls` records the tasks that really ran, to show that a graph runs only what the answer needs.

## Fit and transform in scikit-learn

- Many scikit-learn tools learn something from data with `fit` (for example the median of a column) and apply it with `transform`.
- A grid search tries every combination of settings and keeps the best by a score. Cross-validation splits data into $k$ parts and rotates which part is the test set.
- Example: 3 values of one setting and 2 of another give $3 \times 2 = 6$ combinations. With 3 folds that is 18 model fits.
- General background; Webinar 1 shows how Dask-ML runs these on many cores.

## Check yourself

- I can compute speedup and efficiency from two timings.
- I can say why adding pieces of an array gives the same sum, and why averaging piece means can be wrong.
- I can say what work, span and critical path mean.
- I can read `"z": (add, "x", "y")` as a task that waits for `x` and `y`.

## Where to go next

- Start the webinar: [Concurrency, threads, processes and the GIL](/docs/bits/ml-system-optimization/webinar/web1/concurrency).
- Related: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism) for why the longest task decides the finish time.
