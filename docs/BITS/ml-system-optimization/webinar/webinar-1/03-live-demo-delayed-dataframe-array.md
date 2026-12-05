---
id: bits-mlso-web1-demo-collections
title: "Concurrency and Dask, part 3: limits of Dask and the first live demonstration"
sidebar_label: "Webinar 1 · Limits and live demo"
sidebar_position: 4
slug: /bits/ml-system-optimization/webinar/web1/demo-collections
description: "Where Dask does not pay off, then the first half of the live demonstration: the dashboard, lazy dataframes, repeated computation, persist, viewing and running a task graph, and choosing a scheduler, with a task-graph lab."
tags: [bits, ml-system-optimization, webinar]
---

import MlsoTaskGraphLab from '@site/src/components/viz/MlsoTaskGraphLab';

**In one line.** Dask pays off on large data and big graphs, costs more than it saves on tiny jobs, and the live demonstration shows its lazy reads, its dashboard, its task graph and its scheduler choice at work.

:::note Source and status
- Webinar 1 of ML System Optimization (S1-26_AIMLCZG516), held on 26 November 2026, with its 26-slide deck `Webinar_1_concurrency_dask.pptx`.
- This chapter follows the webinar from the limitations of Dask, through the code agenda, to the dataframe and scheduler part of the live demonstration. The next chapter continues with arrays, delayed, clusters, futures and Dask-ML.
- The demonstration used the six notebooks of the Dask tutorial (3-clause BSD licence, Anaconda Inc.). They download NYC flight data at run time, so the blocks here use synthetic flight-like columns with fixed seeds.
- Every block was run with Python 3.12.4, Dask 2026.11.0 and distributed 2026.11.0 on one Apple M3 Pro laptop (12 logical cores). Other jobs shared the machine, so timings are from one run.
- The Graphviz program `dot` is not installed here. Task graphs on this page are drawn by hand and the lab draws its own.
- Checked on 1 December 2026 against the Dask documentation: the scheduling page and the dataframe best-practices page.
- The webinar had no quiz. The practice questions at the end are added for this site.
:::

:::tip Before you start
- You should know the model of lazy evaluation and the client, scheduler and workers: see [Dask: lazy evaluation, collections and schedulers](/docs/bits/ml-system-optimization/webinar/web1/dask-concepts).
- You should know speedup and the critical path: see [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- Reading time: about 45 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - say when Dask costs more than it saves, and show it with a measurement;
  - read a lazy dataframe and avoid its type-guessing trap;
  - compute work, critical path, makespan and speedup of a small task graph for any worker count;
  - choose a scheduler for one `compute` call.
:::

## In 30 seconds

- Everyday example: moving a cup of sugar by hiring a removal van takes longer than carrying the cup. Dask is the van.
- Analogy: a restaurant kitchen with a head chef (scheduler) who reads the whole order list (task graph) before the cooks (workers) start.
- Dask is built for large data and batch work, not for tiny jobs and not for answers in milliseconds.
- A Dask dataframe reads only the start of your files at first. Real reading happens at `compute`.
- The task graph can be inspected before anything runs, and the scheduler can be chosen per call.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Task graph | The plan: tasks and what each waits for | 8 tasks, 9 arrows |
| Critical path | Longest chain of dependent tasks | B, D, F, H = 11 units |
| Makespan | Finish time of the whole graph on a given pool | 11 units on 2 workers |
| Partition | One pandas piece of a Dask dataframe | One CSV file |
| Lazy | Records the work and does it later | `read_csv` reads only the file start |
| `compute()` | Runs the plan and returns real data | `ddf.DepDelay.max().compute()` |
| `persist()` | Runs the plan and keeps the pieces in memory | Next query skips the file read |
| Dashboard | A web page showing workers and tasks live | Task states: waiting, processing, memory |
| Wall time | Elapsed time on a wall clock | 4.1 s start to end |
| Scheduler name | The way tasks are run locally | `threads`, `processes`, `synchronous` |

## The task graph is checked before anything runs

- The execution model has a set of collections. A task graph is created first, and only then is it handed to a scheduler to execute.
- The graph is made before it is executed. That is where lazy computation comes in.
- Because of this, you can look at the graph for bottlenecks, unnecessary data transfer or loops you do not want, before the scheduler is called.
- For a complex pipeline you can render a simple view of its dependencies. That is how you optimise and plan before you run it.

```mermaid
flowchart LR
  W["1. Write code<br/>on collections"] --> G["2. Dask builds<br/>the task graph"]
  G --> I["3. Inspect the graph<br/>bottlenecks, transfers, loops"]
  I --> S["4. Scheduler runs<br/>the graph"]
  S --> R["5. Result"]
```

**Diagram.** The graph is a free checkpoint between writing and running.

- Bottleneck: a step that limits the speed of the whole pipeline.
- A later section works one graph by hand and in a lab, so every term here has numbers.

## Where Dask does not pay off

- So far the positives. The limitations matter just as much.
- Dask is very powerful for large data pipelines and for parallelism. Its API is a subset of the tools it copies, such as pandas and NumPy.
- The deck lists seven limitations:

| Limitation | What it means in practice |
| --- | --- |
| Not a drop-in replacement for all pandas and NumPy APIs | Dask implements a subset. Some calls are missing or behave differently |
| Limited support for complex joins and groupbys | Complex operations may not be fully parallel |
| Debugging is harder | Lazy execution and task graphs hide where an error began |
| Overhead for small datasets | Scheduling costs more than the work |
| Memory management complexity | Workers have memory limits you must plan for |
| Learning curve for distributed setup | Collections, graphs, schedulers and clusters all need learning |
| Incompatibility with some libraries | Not every library works on Dask pieces |

```mermaid
flowchart TD
  Q1{"Does the data fit<br/>in memory comfortably?"} -->|yes| P["Start with pandas<br/>or NumPy"]
  Q1 -->|no| Q2{"Is the job a batch<br/>or analytic job?"}
  Q2 -->|no, needs answers<br/>in milliseconds| N["Dask is the wrong tool"]
  Q2 -->|yes| D["Use Dask"]
  P --> Q3{"Too slow even so?"}
  Q3 -->|yes| D
```

**Diagram.** Reach for Dask when data is large and the job is batch work.

### Very small data

- If the data set is very small, the gain from the scheduler and the distribution is meaningless next to one thread doing the task.
- The Dask documentation (read 1 December 2026) agrees: data that fits in memory is often faster and easier in pandas.

**Worked example.** A group-by mean on a table of $n$ rows, in pandas and in Dask with 4 partitions.

1. Pandas time grows with $n$: a few microseconds of start-up plus a small cost per row.
2. Dask adds a fixed cost per call: build the graph, start threads, collect pieces. That fixed cost is a few milliseconds.
3. For small $n$ the fixed cost dominates. For large $n$ the work is split over cores and the fixed cost is lost in it.

- In words: there is a crossover size below which Dask loses.
- Failure case: more cores never rescue a job whose total time is smaller than Dask's own set-up time.

#### Code you can run: where Dask starts to win

- The block times the same group-by in pandas and in Dask for 1 thousand to 40 million rows, and times the graph build alone.

```python
import time

import dask.dataframe as dd
import numpy as np
import pandas as pd


def best(fn, repeats=3):
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t0)
    return min(runs)


def make(rows, seed=11):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Origin": rng.choice(["JFK", "LGA", "EWR"], rows),
        "DepDelay": rng.normal(9, 25, rows),
    })


if __name__ == "__main__":
    print("rows        pandas      dask(4 parts)  graph build   dask/pandas")
    for rows in (1_000, 100_000, 5_000_000, 40_000_000):
        df = make(rows)
        ddf = dd.from_pandas(df, npartitions=4)
        t_pandas = best(lambda: df.groupby("Origin").DepDelay.mean())
        t_build = best(lambda: ddf.groupby("Origin").DepDelay.mean())
        lazy = ddf.groupby("Origin").DepDelay.mean()
        t_dask = best(lambda: lazy.compute(scheduler="threads"))
        print("%-10d  %.4f s    %.4f s       %.4f s     %.1fx" % (rows, t_pandas, t_dask, t_build, t_dask / t_pandas))
```

**Reading the output.**

```text
rows        pandas      dask(4 parts)  graph build   dask/pandas
1000        0.0002 s    0.0086 s       0.0017 s     51.4x
100000      0.0012 s    0.0084 s       0.0014 s     7.2x
5000000     0.0616 s    0.0314 s       0.0015 s     0.5x
40000000    0.6561 s    0.2056 s       0.0017 s     0.3x
```

- At 1,000 rows pandas takes 0.0002 s and Dask 0.0086 s, which is 51.4 times slower.
- At 100,000 rows Dask is still 7.2 times slower.
- At 5 million rows the order flips: Dask takes 0.5 of the pandas time (0.0314 s against 0.0616 s).
- At 40 million rows Dask takes 0.3 of the pandas time (0.2056 s against 0.6561 s), about 3.2 times faster on 12 cores.
- Building the graph costs about 0.0015 s every time, so the fixed cost is roughly 1.5 ms plus the cost of running the tiny graph.
- A wrong reading would be to conclude that Dask is slow. It is slow only where the work is smaller than its fixed cost.

**Line by line.**

- `best(fn)` repeats a call 3 times and keeps the fastest, so one-off start-up does not decide the result.
- `lazy = ddf.groupby(...)` is built once. The `compute` timing therefore measures running the graph, not building it.
- `dd.from_pandas(df, npartitions=4)` cuts the table into 4 pandas pieces, the partitions.
- `scheduler="threads"` keeps the run in one process, so the measurement is not hidden by process start-up.

### Debugging is harder

- Debugging can be harder with delayed work. Errors do not show up before you actually run it.
- If many tasks are spread out and an error occurs, tracing it back to its source can take a little longer.

**Worked example.** Four strings go through `int(text) * 2`; one is `"oops"`.

1. Building the graph checks nothing, so it succeeds.
2. `compute` runs the tasks, the third one fails, and the error comes back from there.

- In words: the mistake was made when you wrote the code, but the error is reported when you compute.
- Failure case: a long pipeline built in many cells shows its first error far from the line that caused it. Debug with `scheduler="synchronous"`, which runs everything in your own thread, or compute small pieces early.

### Visualisation, learning curve, complex operations and memory

- Visualisation can be somewhat limited, because Dask does not integrate directly into plotting tools. The graph drawing needs the Graphviz program installed.
- There is a learning curve for distributed set-ups: you need to learn the Dask collections, how the task graph works, and how scheduling happens.
- For complex operations Dask may not have full support to do them in parallel.
- Memory can be hard to manage when you run a very large model. Each worker has a memory limit, and a piece bigger than that limit fails.

:::note Added for this site
- The Dask dataframe documentation (read 1 December 2026) says some operations are genuinely hard to do in parallel, with sorting as the example.
- It also says `set_index` works but is slower than in pandas, because it shuffles data between partitions.
- The same page advises about 100 MB per partition, matching the 100 MB to 1 GB range in the webinar.
:::

### Not for real-time, low-latency work

- For event-driven, real-time, low-latency use cases, Dask is not the right tool.
- It is designed for batch and analytical workloads, not for answers needed immediately.

**Worked example.** A web request must be answered in 20 ms.

1. If one Dask submit and fetch costs about 10 ms, half the budget is gone before any work.
2. Batch analytics tolerate that cost: a 10-minute job loses nothing to 10 ms.

#### Code you can run: lazy errors and the price of one task

- The block shows an error that appears only at `compute`, then times a plain call, one Dask task round trip and a batch of 2,000 tasks.

```python
import logging
import time

from dask import delayed
from dask.distributed import Client, LocalCluster


def parse(text):
    return int(text) * 2


def ping(x):
    return x


if __name__ == "__main__":
    values = [delayed(parse)(t) for t in ["4", "7", "oops", "9"]]
    total = delayed(sum)(values)
    print("graph built without any error; type:", type(total).__name__)
    try:
        total.compute(scheduler="threads")
    except ValueError as err:
        print("error appears only at compute:", err)

    t0 = time.perf_counter()
    for i in range(10_000):
        ping(i)
    local_us = (time.perf_counter() - t0) / 10_000 * 1e6

    cluster = LocalCluster(n_workers=1, threads_per_worker=1, dashboard_address=None, silence_logs=logging.CRITICAL)
    client = Client(cluster)
    client.submit(ping, 0).result()
    t0 = time.perf_counter()
    for i in range(200):
        client.submit(ping, i, pure=False).result()
    round_trip_ms = (time.perf_counter() - t0) / 200 * 1e3
    t0 = time.perf_counter()
    batch = client.map(ping, range(2_000), pure=False)
    client.gather(batch)
    throughput_ms = (time.perf_counter() - t0) / 2_000 * 1e3
    print("plain call: %.2f microseconds" % local_us)
    print("one submit + result on a local cluster: %.2f ms" % round_trip_ms)
    print("2000 tasks submitted together: %.3f ms per task" % throughput_ms)
    client.close()
    cluster.close()
```

**Reading the output.**

```text
graph built without any error; type: Delayed
error appears only at compute: invalid literal for int() with base 10: 'oops'
plain call: 0.04 microseconds
one submit + result on a local cluster: 10.29 ms
2000 tasks submitted together: 2.662 ms per task
```

- The graph built without complaint. The `ValueError` for `'oops'` appeared only at `compute`.
- A plain function call costs 0.04 microseconds.
- One `submit` plus `result` on a local cluster costs 10.29 ms: that is the price of a round trip through the scheduler and a worker process.
- When 2,000 tasks go in together the cost falls to 2.662 ms per task, because the round trips overlap.
- The Dask tutorial gives the scheduler overhead as roughly 1 ms per task, and the thread scheduler as about 50 microseconds (docs read 1 December 2026). The higher figures here come from a busy laptop and a process-based cluster.

**Line by line.**

- `silence_logs=logging.CRITICAL` keeps cluster start-up messages out of the output.
- `pure=False` stops Dask from treating equal calls as the same task, so every `submit` really runs.
- `client.submit(ping, 0).result()` before the timing warms the worker up.

## The code agenda

- There are four tasks in the code part:
  1. Load a very large CSV with Dask.
  2. Perform a group-by and aggregations.
  3. Visualise the task graph.
  4. Benchmark against pandas: what did you gain by running the same code with Dask instead of pandas?
- The tutorial files have their own overview and steps.

```mermaid
flowchart LR
  L["1. Load CSV<br/>lazily"] --> G["2. Group by<br/>and aggregate"]
  G --> V["3. Visualise<br/>the graph"]
  V --> B["4. Benchmark<br/>against pandas"]
```

**Diagram.** The four demo tasks in the order they are done.

## The six tutorial notebooks

- There are six notebooks. Some are run in full and for the others only the saved outputs are shown.
  - `00_overview`: what Dask is and a first example.
  - `01_dataframe`: lazy CSV reading, group-by, `visualize`.
  - `02_array`: chunks and a NumPy comparison.
  - `03_dask.delayed`: task graphs for ordinary functions.
  - `04_distributed`: a local cluster, workers and the dashboard.
  - `05_futures`: the futures API and retries.
- Together they show how to use the collections (dataframe, array, delayed), how to run on a distributed set-up and how futures work.
- The overview notebook is covered first.

## Dask in one recap

- Dask is a parallel and distributed computing library that scales the existing ecosystem.
- You can scale to the full capacity of your laptop, spreading work over all threads and cores. Or you can spread work out over a cluster of virtual machines in the cloud.
- Installing it is one line: `pip install "dask[complete]"` (the quotes protect the brackets in some shells). It installs the entire distribution of Dask.
- The installation was done in advance, so there is no wait.
- A Dask dataframe is used by importing the collection: `import dask.dataframe as dd`.

## Client, scheduler, worker and the dashboard

- Three terms matter: the client, the scheduler and the worker. The client is how you interact with Dask.
- The moment you interact, there is a dashboard.
- The dashboard opens whenever you do anything with Dask. It shows what is available right now: the workers, which tasks they run, latencies, memory, CPU, and progress.
- It is native to Dask and shows this in real time across the cluster or network.

**Worked example.** A dashboard snapshot of 8 tasks on 2 workers with one thread each.

1. Six tasks sleep 1 s each, one task sums them, one task always fails.
2. Half a second after submission the scheduler counts: 5 processing, 2 queued, 1 waiting.
3. After the sum finishes the count is: 7 in memory, 1 erred.

- In words: a task moves through states, and the colours on the dashboard are those states.

```mermaid
stateDiagram-v2
  [*] --> waiting: needs inputs
  waiting --> queued: inputs ready, no free worker
  queued --> processing: worker free
  waiting --> processing: inputs ready, worker free
  processing --> memory: finished
  processing --> erred: raised an error
  memory --> [*]: result released
```

**Diagram.** The life of one task, as the dashboard colours show it.

#### Code you can run: the task states behind the colours

- The block runs 8 tasks on a 2-worker local cluster and asks the scheduler for the count of tasks in each state, twice.

```python
import logging
import time
from collections import Counter
from time import sleep

from dask.distributed import Client, LocalCluster


def slow(x):
    sleep(1.0)
    return x


def broken(x):
    raise RuntimeError("this task always fails")


def states(dask_scheduler):
    return dict(Counter(task.state for task in dask_scheduler.tasks.values()))


if __name__ == "__main__":
    cluster = LocalCluster(n_workers=2, threads_per_worker=1, silence_logs=logging.CRITICAL)
    client = Client(cluster)
    jobs = client.map(slow, range(6), pure=False)
    total = client.submit(sum, jobs)
    bad = client.submit(broken, 1)
    sleep(0.5)
    print("half a second in :", client.run_on_scheduler(states))
    total.result()
    sleep(0.2)
    print("after the sum    :", client.run_on_scheduler(states))
    print("failed task status:", bad.status)

    client.close()
    cluster.close()
```

**Reading the output.**

```text
half a second in : {'processing': 5, 'queued': 2, 'waiting': 1}
after the sum    : {'memory': 7, 'erred': 1}
failed task status: error
```

- At half a second 5 tasks are `processing`, which means handed to a worker (two running, others lined up there), and 2 are `queued`, which means the scheduler is holding them back.
- One task is `waiting` for its inputs. That is the sum.
- When the sum is done, 7 results sit in `memory` and the failing task is `erred`. Its future reports status `error`.
- The green of a finished task on the dashboard is `memory`. The in-progress, queued, waiting and error colours are the other names.

**Line by line.**

- `client.run_on_scheduler(states)` runs a function inside the scheduler process. The scheduler's argument `dask_scheduler` is filled in by Dask.
- `Counter(task.state ...)` counts tasks per state.
- `total.result()` waits for the sum, which needs all six slow tasks.

### What a finished run looks like

- Running a notebook of futures shows, on the dashboard, how much data was consumed, which tasks were started and what states they went through.
- Green means completed. Others may be in progress, in memory, queued or waiting. There may also be errors.
- All of it is visible across the cluster, whichever distributed set-up you use: processes on one machine, or different virtual machines.
- It shows the number of tasks, the workers they are on, the state of each, and the memory, CPU and time used per task.
- None of it is configured by you. It is native to Dask.

:::note Added for this site
- The dashboard has separate pages: a status page (task stream, progress, memory), a workers page, a tasks page and a graph page. The dashboard pages are fetched over HTTP in [the previous chapter](/docs/bits/ml-system-optimization/webinar/web1/dask-concepts).
- Dask shows a link to the dashboard when a client starts. The default port is 8787 and Dask picks another when it is busy.
:::

## A lazy dataframe: reading the start of the files

- The collections are shown next. The client shows the actual workers you are going to run on.
- The number of workers and what is to be done is something you give in the client itself. That creates a local cluster.
- Once the client is connected you see the dashboard URL and the status.
- Warnings about a version being changed can be ignored. They only say that something changed between versions.
- To use a dataframe you read files the way pandas does: here a CSV file on local disk.

```mermaid
sequenceDiagram
  participant You
  participant Dask
  participant Files
  You->>Dask: read_csv("*.csv")
  Dask->>Files: read only the start of the first file
  Files-->>Dask: column names and guessed types
  Dask-->>You: lazy frame, 0 rows, 1 partition per file
  You->>Dask: compute() or len()
  Dask->>Files: read every file, one partition each
  Files-->>You: real result
```

**Diagram.** `read_csv` peeks, `compute` reads.

- The output looks much like pandas. But the data has not been loaded.
- The frame has no data. Dask has done just enough to read the start of the file and get the gist of the columns and their types.
- This is what lazy evaluation means: a small first look now, and the loading later.

**Worked example.** Four CSV files of 50,000 rows each. In the first file the column `TailNum` is empty. In the others it holds text such as `N101`.

1. Dask reads the start of the first file. `TailNum` is all empty there, so it is guessed as a number (float).
2. The guess is stored as the type of every partition.
3. When file 2 is read, `N101` cannot be converted to a float, and the read fails.

- In words: the types are decided from a sample and then enforced everywhere.
- Failure case: the failure shows up late, at `len` or `compute`, not at `read_csv`. Pass `dtype={"TailNum": str}` to fix it.

#### Code you can run: a lazy read and its type trap

- The block writes 4 synthetic CSV files, reads them lazily, shows what is known without loading, hits the type error and fixes it.

```python
import os
import tempfile
import time

import dask.dataframe as dd
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
folder = tempfile.mkdtemp()
for i in range(4):
    n = 50_000
    pd.DataFrame({
        "Origin": rng.choice(["JFK", "LGA", "EWR"], n),
        "DepDelay": rng.normal(9, 25, n).round(1),
        "TailNum": [None] * n if i == 0 else rng.choice(["N101", "N202"], n),
    }).to_csv(os.path.join(folder, f"{1990 + i}.csv"), index=False)

pattern = os.path.join(folder, "*.csv")
ddf = dd.read_csv(pattern)
print("partitions:", ddf.npartitions, "(one per file)")
print("rows held by the lazy frame:", len(ddf._meta))
print("types guessed from the start of the first file:")
print(ddf.dtypes.to_string())

t0 = time.perf_counter()
first = ddf.head()
print("head() read %d rows in %.3f s, from the first file only" % (len(first), time.perf_counter() - t0))
try:
    len(ddf)
except ValueError as err:
    print("len() reads every file and failed:", str(err).splitlines()[0])

fixed = dd.read_csv(pattern, dtype={"TailNum": str})
t0 = time.perf_counter()
rows = len(fixed)
print("with dtype given, len() read every file: %d rows in %.3f s" % (rows, time.perf_counter() - t0))
print("tail of the last file:", fixed.tail(2).TailNum.tolist())
print("mean delay per origin:")
print(fixed.groupby("Origin").DepDelay.mean().compute().round(3).sort_index().to_string())
```

**Reading the output.**

```text
partitions: 4 (one per file)
rows held by the lazy frame: 0
types guessed from the start of the first file:
Origin       string
DepDelay    float64
TailNum     float64
head() read 5 rows in 0.100 s, from the first file only
len() reads every file and failed: Mismatched dtypes found in `pd.read_csv`/`pd.read_table`.
with dtype given, len() read every file: 200000 rows in 0.012 s
tail of the last file: ['N101', 'N101']
mean delay per origin:
Origin
EWR    9.006
JFK    9.107
LGA    9.075
```

- 4 partitions, one per file. The lazy frame holds 0 rows.
- The types were guessed from the first file only: `TailNum` is `float64` because that file has no text in it.
- `head()` worked, because it reads only the first partition (5 rows).
- `len()` reads every file and failed with `Mismatched dtypes`. This is the error you would meet in the tutorial's `tail()` call.
- After `dtype={"TailNum": str}` the same `len` read 200,000 rows (4 files of 50,000) and the group-by ran.

**Line by line.**

- `len(ddf._meta)` counts the rows of the empty template Dask keeps. `_meta` is an internal name, used here only to show that it is empty.
- `str(err).splitlines()[0]` keeps the first line of the long message.
- `fixed.tail(2)` takes the last two rows of the last partition.

## Everything is lazy until compute

- Most Dask collections are evaluated lazily. The Dask graph shows the different items, and until you call `.compute()` nothing happens.
- The graph shows the dependencies. When you run `compute`, Dask loads the data and does the operations on the rows.
- After a read, asking to see the raw rows shows them: that is the first real data seen.

## A maximum over many files, and what Dask forgets

- The example reads each file and takes a maximum. With a plain loop in pandas it is: read a file, take its maximum, keep it, then take the maximum of those.
- With Dask you ask `ddf.DepDelay.max()` and call `.compute()`, and you get the same answer.
- Dask removes intermediate results and files as soon as it can: the repeated computation, data loading and distribution are managed by the scheduler.

**Worked example.** Three files with maxima 122.9, 123.4 and 129.2.

1. Per-file maxima: 122.9, 123.4, 129.2.
2. The maximum of those is 129.2.
3. A maximum can be taken piece by piece, because the maximum of the maxima is the maximum of everything.

- In words: Dask does the same two steps for you, in parallel, one task per partition.
- Because intermediate pieces are dropped, a second `compute` must read all the files again.
- `persist()` keeps the pieces in memory, so later queries skip the read. This is useful only when the data fits in memory.

```mermaid
stateDiagram-v2
  [*] --> OnDisk
  OnDisk --> Partitions: compute reads every file
  Partitions --> OnDisk: pieces dropped after the answer
  OnDisk --> InMemory: persist reads once and keeps
  InMemory --> InMemory: later queries reuse the pieces
```

**Diagram.** `compute` drops the pieces, `persist` keeps them.

#### Code you can run: compute forgets, persist remembers

- The block writes 10 CSV files, computes a maximum three times, then persists the data and queries it again.

```python
import os
import tempfile
import time

import dask.dataframe as dd
import numpy as np
import pandas as pd

rng = np.random.default_rng(21)
folder = tempfile.mkdtemp()
for i in range(10):
    pd.DataFrame({
        "Origin": rng.choice(["JFK", "LGA", "EWR"], 200_000),
        "DepDelay": rng.normal(9, 25, 200_000).round(1),
    }).to_csv(os.path.join(folder, f"{i}.csv"), index=False)

pattern = os.path.join(folder, "*.csv")
maxima = [pd.read_csv(os.path.join(folder, name)).DepDelay.max() for name in sorted(os.listdir(folder))]
print("pandas: one maximum per file:", [float(m) for m in maxima[:3]], "...")
print("pandas: maximum of the maxima:", max(maxima))

ddf = dd.read_csv(pattern)
result = ddf.DepDelay.max()
for attempt in (1, 2, 3):
    t0 = time.perf_counter()
    value = result.compute(scheduler="threads")
    print("compute %d: %.1f in %.3f s (every run reads all ten files again)" % (attempt, value, time.perf_counter() - t0))

kept = ddf.persist(scheduler="threads")
for attempt in (1, 2):
    t0 = time.perf_counter()
    value = kept.DepDelay.max().compute(scheduler="threads")
    print("after persist, compute %d: %.1f in %.3f s" % (attempt, value, time.perf_counter() - t0))
print("same maximum as pandas:", value == max(maxima))
```

**Reading the output.**

```text
pandas: one maximum per file: [122.9, 123.4, 129.2] ...
pandas: maximum of the maxima: 129.2
compute 1: 129.2 in 0.125 s (every run reads all ten files again)
compute 2: 129.2 in 0.043 s (every run reads all ten files again)
compute 3: 129.2 in 0.051 s (every run reads all ten files again)
after persist, compute 1: 129.2 in 0.003 s
after persist, compute 2: 129.2 in 0.002 s
same maximum as pandas: True
```

- Per-file maxima start 122.9, 123.4, 129.2 and the maximum of all is 129.2.
- The Dask answer is the same, 129.2.
- The first compute takes 0.125 s. The next two take 0.043 s and 0.051 s. The first includes start-up, and every run reads all ten files again.
- After `persist`, the same query takes 0.003 s and 0.002 s, since the data is in memory.
- A wrong result would be a Dask maximum different from the pandas one.

**Line by line.**

- `ddf.persist(scheduler="threads")` returns a new frame backed by in-memory pieces. It does not change `ddf`, so the result is kept in `kept`.
- `os.listdir(folder)` is sorted for a stable order of files.
- Trust the pattern more than the digits: 0.043 s against 0.003 s is a small job, and the saving grows with file size.

:::note Added for this site
- The Dask documentation (read 1 December 2026) advises using `persist` sparingly, because it works against the query optimiser, and mainly on distributed clusters.
- On a single machine with data that fits in memory, pandas is often simpler.
:::

## Visualising the graph and optimising before you compute

- A call to `.visualize()` shows the graph, as it looks in the diagram of a computation from earlier.
- A pipeline is created with the operations, and the graph shows the logical flow of your functions: a value may be increased step by step, or joined into a new one.
- All this can be understood from the task graph.
- If there is unnecessary looping, unnecessary loading of data or steps you do not want, you optimise it there, before you run `compute`.
- When the picture looks right you call `compute`. The scheduler and the workers do their work automatically and you get the result.
- The difference shows in the CPU time: how much time everything took, and how efficiently the machine or its threads were used.
- Both improve because of the parallel execution through Dask, when the job is big enough.

**Worked example.** The graph used in the lab below has 8 tasks A to H with costs A=2, B=3, C=2, D=4, E=1, F=3, G=2, H=1. A and B feed D; B and C feed E; D and E feed F; E feeds G; F and G feed H.

```mermaid
flowchart LR
  A["A (2)"] --> D["D (4)"]
  B["B (3)"] --> D
  B --> E["E (1)"]
  C["C (2)"] --> E
  D --> F["F (3)"]
  E --> F
  E --> G["G (2)"]
  F --> H["H (1)"]
  G --> H
```

**Diagram.** Eight tasks, nine arrows. An arrow means "needs the result of".

1. Total work: $2+3+2+4+1+3+2+1 = 18$ units.
2. Earliest finish times: A 2, B 3, C 2, D 7, E 4, F 10, G 6, H 11.
3. Critical path: B, D, F, H, so $3+4+3+1 = 11$ units.
4. With 1 worker the run takes 18 units.
5. With 2 workers the finish is 11 units, so speedup is $18/11 = 1.64$ and efficiency is $1.64/2 = 0.82$.

$$S_{\max} = \frac{\text{total work}}{\text{critical path}} = \frac{18}{11} = 1.64$$

- In words: more workers cannot beat the longest chain, so past 2 workers nothing improves.
- Failure case: efficiency falls as workers are added. With 3 workers it is $1.64/3 = 0.55$.

#### Code you can run: the same graph on 1 to 5 workers

- The block simulates a scheduler that, at every time unit, gives each idle worker the first ready task in name order.

```python
COST = {"A": 2, "B": 3, "C": 2, "D": 4, "E": 1, "F": 3, "G": 2, "H": 1}
EDGES = [("A", "D"), ("B", "D"), ("B", "E"), ("C", "E"), ("D", "F"), ("E", "F"), ("E", "G"), ("F", "H"), ("G", "H")]
DEPS = {t: [a for a, b in EDGES if b == t] for t in COST}


def earliest_finish():
    done = {}
    for t in sorted(COST):
        done[t] = max((done[d] for d in DEPS[t]), default=0) + COST[t]
    return done


def simulate(workers):
    start, end, owner = {}, {}, {}
    busy_until = [0] * workers
    t = 0
    while len(end) < len(COST):
        for w in range(workers):
            if busy_until[w] <= t:
                ready = [x for x in sorted(COST) if x not in start and all(d in end and end[d] <= t for d in DEPS[x])]
                if ready:
                    x = ready[0]
                    start[x], end[x], owner[x] = t, t + COST[x], w
                    busy_until[w] = end[x]
        t += 1
    return start, end, owner


work = sum(COST.values())
finish = earliest_finish()
critical = max(finish.values())
print("total work:", work)
print("earliest finish:", finish)
chain = [max(finish, key=finish.get)]
while DEPS[chain[-1]]:
    chain.append(max(DEPS[chain[-1]], key=finish.get))
print("critical path:", critical, "via", "->".join(reversed(chain)), "speedup bound: %.3f" % (work / critical))
for p in range(1, 6):
    s, e, o = simulate(p)
    m = max(e.values())
    print(p, "workers: makespan", m, "speedup %.3f" % (work / m), "efficiency %.3f" % (work / m / p))
s, e, o = simulate(2)
for w in range(2):
    print("worker", w, [(x, s[x], e[x]) for x in sorted(COST) if o[x] == w])
```

**Reading the output.**

```text
total work: 18
earliest finish: {'A': 2, 'B': 3, 'C': 2, 'D': 7, 'E': 4, 'F': 10, 'G': 6, 'H': 11}
critical path: 11 via B->D->F->H speedup bound: 1.636
1 workers: makespan 18 speedup 1.000 efficiency 1.000
2 workers: makespan 11 speedup 1.636 efficiency 0.818
3 workers: makespan 11 speedup 1.636 efficiency 0.545
4 workers: makespan 11 speedup 1.636 efficiency 0.409
5 workers: makespan 11 speedup 1.636 efficiency 0.327
worker 0 [('A', 0, 2), ('C', 2, 4), ('E', 4, 5), ('F', 7, 10), ('G', 5, 7), ('H', 10, 11)]
worker 1 [('B', 0, 3), ('D', 3, 7)]
```

- Total work is 18 and the critical path is 11, along B, D, F, H. The bound is 1.636.
- One worker needs 18. Two workers need 11, which is already the bound, with efficiency 0.818.
- Workers 3, 4 and 5 still need 11 and their efficiencies are 0.545, 0.409 and 0.327.
- With 2 workers, worker 0 runs A, C, E, G, F, H in sequence and worker 1 runs B then D. Worker 1 is busy 7 of the 11 units.
- A wrong run would show a makespan under 11, which no schedule can reach.

**Line by line.**

- `DEPS` turns the edge list into "what each task waits for".
- `earliest_finish` goes in name order, which is a valid order here because every task's inputs come earlier in the alphabet.
- In `simulate`, `end[d] <= t` means an input counts as finished only once its time has passed.
- `t += 1` steps one unit at a time, which works because every cost is a whole number.

:::note Added for this site
- The model counts no scheduling overhead. A real scheduler adds a little per task, as measured above.
- The thread-based measurement of this same graph, with 0.1 s per unit, is in [the previous chapter](/docs/bits/ml-system-optimization/webinar/web1/dask-concepts).
:::

#### Lab: a task graph on a pool of workers

- Press Play to watch the scheduler place the tasks, one time unit per step, then change the worker count.

<MlsoTaskGraphLab />

**What each control does.**

- Play, Pause, Step, Reset: move the clock one unit at a time through the schedule.
- Workers slider (1 to 5): sets the size of the pool. The clock resets when it changes.
- Show data: shows the table of makespan, speedup and efficiency for 1 to 5 workers.
- Circles are tasks. A dashed ring means ready, a thin grey ring means waiting, a solid fill means running, a faded fill means done. Colour shows the worker.
- The lower chart is the schedule, one row per worker. The dashed line marks the critical path.

**Try it yourself.**

1. Set workers to 1 and press Play. The order is A, B, C, D, E, F, G, H and the finish is 18. Speedup 1.00, efficiency 1.00. This reproduces the 18 units printed above.
2. Set workers to 2. The finish is 11, speedup 1.64 and efficiency 0.82. The second row holds only B (0 to 3) and D (3 to 7), so it idles for 4 of the 11 units. The finish line touches the dashed critical-path line.
3. Set workers to 3, then 5. The finish stays at 11. Efficiency falls to 0.55 and 0.33. The third worker runs only C (0 to 2). More workers are idle, not faster.

## Choosing a scheduler for one compute call

- A question comes up: how is the scheduler chosen? The scheduler is chosen by default for you. You can also set it yourself.
- The place to put it is the `compute` call itself: `compute(scheduler="processes")` for example.
- `processes` works like a single-machine pool of processes: the work is spread over different processes on the same machine.
- `single-threaded` is another option. A distributed scheduler is a third.
- With the option set, the client knows which scheduler to use. It overrides the default.
- If you only call `compute`, the default is used.

:::note Correction
- The default is not chosen by looking at the task graph. It depends on the collection: arrays, dataframes and delayed objects default to the thread scheduler, and bags default to processes.
- When a distributed `Client` is open, it takes over as the default for all of them.
- The block below prints this.
:::

```mermaid
flowchart TD
  C["compute() called"] --> E{"scheduler= given?"}
  E -->|yes| U["Use that scheduler"]
  E -->|no| K{"Client open or<br/>config set?"}
  K -->|yes| D["Use the distributed<br/>or configured scheduler"]
  K -->|no| T{"Collection type"}
  T -->|array, dataframe, delayed| TH["Threads"]
  T -->|bag| PR["Processes"]
```

**Diagram.** The order in which Dask picks the scheduler for one `compute`.

#### Code you can run: which scheduler runs what

- The block asks Dask which scheduler it would use for each collection, for each name, inside a config setting and with a client open.

```python
import logging

import dask
import dask.array as da
import dask.bag as db
import dask.dataframe as dd
import pandas as pd
from dask import delayed
from dask.base import get_scheduler
from dask.distributed import Client


def name_of(**kw):
    return get_scheduler(**kw).__module__


if __name__ == "__main__":
    samples = {
        "delayed": delayed(1),
        "array": da.ones(4, chunks=2),
        "dataframe": dd.from_pandas(pd.DataFrame({"a": [1, 2]}), npartitions=1),
        "bag": db.from_sequence([1, 2]),
    }
    print("default scheduler by collection:")
    for label, obj in samples.items():
        print("  %-10s %s" % (label, name_of(collections=[obj])))

    print("named in compute(scheduler=...):")
    for choice in ("threads", "processes", "synchronous", "single-threaded"):
        print("  %-16s %s" % (choice, name_of(scheduler=choice)))

    with dask.config.set(scheduler="processes"):
        print("inside config.set(scheduler='processes'):", name_of(collections=[samples["array"]]))

    with Client(n_workers=2, threads_per_worker=1, dashboard_address=None, silence_logs=logging.CRITICAL):
        print("with a Client open, delayed uses:", name_of(collections=[samples["delayed"]]))
        print("with a Client open, bag uses:    ", name_of(collections=[samples["bag"]]))
        print("an explicit choice still wins:   ", name_of(scheduler="threads", collections=[samples["bag"]]))
```

**Reading the output.**

```text
default scheduler by collection:
  delayed    dask.threaded
  array      dask.threaded
  dataframe  dask.threaded
  bag        dask.multiprocessing
named in compute(scheduler=...):
  threads          dask.threaded
  processes        dask.multiprocessing
  synchronous      dask.local
  single-threaded  dask.local
inside config.set(scheduler='processes'): dask.multiprocessing
with a Client open, delayed uses: distributed.client
with a Client open, bag uses:     distributed.client
an explicit choice still wins:    dask.threaded
```

- Delayed, array and dataframe default to `dask.threaded`. A bag defaults to `dask.multiprocessing`.
- `synchronous` and `single-threaded` are both handled by `dask.local`, in your own thread. They are the debugging choices.
- A config setting changes the default inside its `with` block.
- With a client open, even delayed and bag use `distributed.client`. A scheduler named in `compute` still wins.

**Line by line.**

- `get_scheduler(...)` returns the function Dask would call. Its `__module__` tells which scheduler family it belongs to.
- `dask.config.set(scheduler=...)` as a context manager changes the choice only inside the block.
- `silence_logs=logging.CRITICAL` keeps the cluster messages out of the output.

:::tip
- Threads suit work that waits or that runs in NumPy and pandas, which release the GIL. Processes suit pure Python computation. The previous chapter measures all three on 8 jobs, including the batch-size surprise of the process scheduler.
- The Dask scheduling page (read 1 December 2026) says the thread scheduler has about 50 microseconds of overhead per task.
:::

## Where the first half of the demonstration ends

- The runs shown were earlier runs saved in the notebook, because the kernel needed a reset.
- Each notebook has exercises you can run on your own.
- The dataframe notebook is followed by the array notebook, which uses a different data set.
- The array notebook creates a similar client again, and distributes the array operation across the workers.
- Sums or other floating-point operations on the array are done with a Dask array, not a plain NumPy array.
- The next chapter continues with that array notebook.

## Common mistakes

- **Using Dask on a small table.**
  - Why it feels right: Dask is "faster" and "scales".
  - What to do: measure first. Below a few million rows pandas won in the block above.
- **Reading the first error as the cause.**
  - Why it feels right: the traceback points at `compute`.
  - What to do: the error was set up where the graph was built. Re-run with `scheduler="synchronous"` and compute small pieces.
- **Letting Dask guess types from a sample.**
  - Why it feels right: pandas guesses types too.
  - What to do: pandas reads the whole file. Dask reads the start only, so give `dtype` for columns that are empty at the top.
- **Computing the same lazy result again and again.**
  - Why it feels right: the result looks like a stored value.
  - What to do: each `compute` runs the whole graph and rereads the files. Compute once, or persist data that fits in memory.
- **Adding workers past the width of the graph.**
  - Why it feels right: more workers should mean more speed.
  - What to do: compute work over critical path first. In the lab, 3 workers equal 2.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name three limitations of Dask from the webinar.</summary>

- Overhead for small data sets: the scheduler costs more than the work.
- Harder debugging: errors appear at `compute`, not where the graph was built.
- A learning curve for distributed set-ups, and limited support for some complex operations.
- Also acceptable: memory management, not a full pandas or NumPy replacement, and no fit for real-time low-latency work.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does a Dask dataframe hold right after `read_csv`?</summary>

- Only names and guessed types, from the start of the first file.
- No rows. In the block, the template had 0 rows.
- The data is read at `compute`, `len` or similar.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A graph has tasks P=2, Q=2, R=3 and S=1. P and Q feed R, and R feeds S. Give total work, critical path and the best speedup.</summary>

- Total work: $2+2+3+1 = 8$.
- Critical path: P (or Q), R, S: $2+3+1 = 6$.
- Best speedup: $8/6 = 1.33$. Two workers reach it.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the lab with 4 workers, what is the efficiency and why is it low?</summary>

- Makespan is 11, speedup $18/11 = 1.64$, efficiency $1.64/4 = 0.41$.
- The graph is at most 3 tasks wide at the start and 1 or 2 later. Extra workers have nothing ready to run.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why can `len(ddf)` fail when `ddf.head()` works?</summary>

- `head()` reads only the first partition, whose sample matched the guessed types.
- `len()` reads every file. A later file had text where a number was guessed, so the conversion failed.
- Fix it by giving `dtype` in `read_csv`.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A pandas group-by takes 0.0616 s on 5 million rows. Dask on 4 partitions takes 0.0314 s. What is the speedup and what limits it to far below 12?</summary>

- Speedup: $0.0616/0.0314 = 1.96$.
- Only 4 partitions, so at most 4 tasks run at once. Fixed costs of about 1.5 ms and thread start-up also stay.
- More partitions would give more parallelism, up to the core count.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> You set `scheduler="processes"` and run 8 CPU-bound delayed tasks, but they run on only two processes. What is going on, and what do you check?</summary>

- The process scheduler hands out ready tasks in batches of 6 by default (`chunksize`), so 8 tasks go to 2 workers.
- Set `chunksize=1` and count distinct process ids.
- This is the batch-size surprise measured in the previous chapter.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Give a rule for when `persist` is worth it, using the numbers from the block.</summary>

- Repeated queries cost 0.043 s each without it because they re-read the files. With it they cost 0.003 s.
- It pays when you ask many questions of the same data and the data fits in the memory of the workers.
- It does not pay for a single query, since the one read is paid either way.

</details>

## Go deeper

- Dask documentation, scheduling page: `https://docs.dask.org/en/stable/scheduling.html` (read 1 December 2026).
- Dask documentation, dataframe best practices: `https://docs.dask.org/en/stable/dataframe-best-practices.html` (read 1 December 2026).
- Dask documentation, array best practices: `https://docs.dask.org/en/stable/array-best-practices.html` (read 1 December 2026).
- Course chapters: [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency), [Parallelization and coordination overhead](/docs/bits/ml-system-optimization/session-2/overhead-model) and [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).

## Check yourself

- I can list the limitations of Dask and show one with a measurement.
- I can say what a lazy dataframe holds and why its types may be wrong.
- I can say why a second `compute` rereads the files and what `persist` changes.
- I can compute work, critical path and best speedup of a small task graph.
- I can read the task states on the dashboard.
- I can name the scheduler Dask would use for a collection and how to override it.

## Where to go next

- Next chapter: [Arrays, delayed, clusters, futures and Dask-ML](/docs/bits/ml-system-optimization/webinar/web1/distributed-futures).
- Related: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism) for why the longest task decides the finish time.
