---
id: bits-mlso-web1-dask-concepts
title: "Concurrency and Dask, part 2: lazy evaluation, collections and schedulers"
sidebar_label: "Webinar 1 · Dask concepts"
sidebar_position: 3
slug: /bits/ml-system-optimization/webinar/web1/dask-concepts
description: "How Dask separates describing work from running it: task graphs, the client, scheduler and workers, arrays, dataframes, bags, delayed and futures, data locality, work stealing and priorities, and where it differs from concurrent.futures."
tags: [bits, ml-system-optimization, webinar]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Dask first writes down your work as a graph of small tasks, then a scheduler runs the graph on threads, processes or machines, and it picks where each task runs.

:::note Source and status
- Webinar 1 of ML System Optimization (S1-26_AIMLCZG516), held on 26 November 2026, with its 26-slide deck `Webinar_1_concurrency_dask.pptx`.
- This chapter follows the webinar from the model of lazy evaluation to the comparison with `concurrent.futures` and the two audience questions that follow it. The previous chapter covers the opening; the next one covers the limitations and the live demonstration.
- Every block was run with Python 3.12.4, Dask 2026.11.0, distributed 2026.11.0, NumPy 2.5.5 and pandas 3.1.2 on one Apple M3 Pro laptop (12 logical cores). Other jobs shared the machine, so every timing is from one run; trust the pattern, not the digits.
- All data is synthetic, made inside the blocks, with fixed seeds.
- The webinar's code package (the Dask tutorial notebooks, BSD 3-clause licence, Anaconda Inc.) downloads NYC flight data at run time.
- These blocks use flight-like columns instead.
- Checked against the Dask documentation on 1 December 2026: the best-practices page (per-task overhead, chunk sizes), the Dask against Spark page and the distributed work-stealing page.
- The Graphviz program `dot` is not installed here, so `.visualize()` cannot draw. The task graphs on this page are drawn by hand.
- The webinar had no quiz. The practice questions at the end are added for this site.
:::

:::tip Before you start
- You should know threads, processes and the GIL: see [Concurrency, threads, processes and the GIL](/docs/bits/ml-system-optimization/webinar/web1/concurrency).
- You should know speedup and Amdahl's law: see [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- You should know independent tasks and makespan: see [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).
- Reading time: about 55 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - explain lazy evaluation and read a small task graph for its total work, critical path and best speedup;
  - choose between Dask array, dataframe, bag, delayed and futures for a job;
  - say what the client, scheduler and workers do, and what locality, work stealing and priority change.
:::

## In 30 seconds

- Everyday example: you write down a shopping list of dishes and which depends on which, before you cook anything.
- Then helpers split the work.
- Dask does that for code.
- Analogy: an SQL query planner.
- You say what you want.
- The planner decides the order and the strategy before it touches the data.
- Writing Dask code builds a graph of tasks. Nothing runs until you ask for the result with `.compute()`.
- Big arrays and tables are cut into chunks and partitions. Each piece is processed by a different task, in parallel.
- A scheduler gives pieces to workers, prefers workers that already hold the data, lets idle workers steal tasks and runs urgent tasks first.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Lazy evaluation | Record the work now, run it later | `y = f(x)` returns a handle; no call to `f` yet |
| Task graph | A graph of small tasks with arrows for "needs the result of" | Task D waits for A and B |
| Critical path | The longest chain of tasks that must run one after another | B, D, F, H: 11 units |
| Client | Your program's connection to Dask: sends work, gets results | `client = Client()` |
| Scheduler | The coordinator that gives ready tasks to workers | One per cluster |
| Worker | A thread, process or machine that runs tasks and keeps results | 2 workers with 4 threads each |
| Chunk | One block of a Dask array | A 1000 by 1000 piece of a 4000 by 4000 array |
| Partition | One pandas frame in a Dask dataframe | 250,000 rows |
| Future | A task already running in the background, with a handle for its result | `client.submit(f, 3)` |
| Data locality | Run the task where its input already sits | Avoid copying 16 MB over the network |

## Lazy evaluation: describe first, run later

- The most important concept in Dask is lazy evaluation. Lazy computation is the whole selling point of Dask.
- When you write Dask code, nothing actually executes.
- Dask takes all your operations and creates a **task graph**. It is a directed acyclic graph (DAG: arrows only forward, no loops) of all the operations that will happen, with the data dependencies already connected.
- When you call for execution, Dask already knows the execution plan and how to optimise it. Everything is known because of the task graph.
- Analogy: you write an SQL query with joins, filters and maybe aggregations.
- A query planner works out the most efficient strategy before it executes the query.
- Dask does the same: it works out the most efficient strategy before it does any Python data operation.
- So in Dask there are two things:
  1. describing the work, which makes the task graph;
  2. executing the task graph.
- Keeping those two apart lets Dask parallelise, optimise and scale without you working out all the pieces and coordinating them by hand.

```mermaid
flowchart LR
  W["1. You write code<br/>on Dask collections"] --> G["task graph is built<br/>nothing runs yet"]
  G --> C["2. you call<br/>.compute()"]
  C --> S["scheduler plans<br/>and assigns tasks"]
  S --> K["workers run<br/>the tasks"]
  K --> R["result returns<br/>to your code"]
```

- Figure: step 1 is describing the work, step 2 is executing it.
- Figure: everything before `.compute()` is cheap, because only a plan exists.

:::note Correction
The graph is a directed acyclic graph, not a cyclic one. A cycle would mean a task waits for itself.
:::

<Infographic src="/img/bits-mlso/web1-collections-graph-schedulers.png" alt="Three columns joined by arrows. Left, Collections that create task graphs: Dask Array, Dask DataFrame, Dask Bag, Dask Delayed and Futures. Middle, Task Graph: a dashed box with squares for data and circles for functions joined by arrows. Right, Schedulers that execute task graphs: Single-machine with threads, processes and synchronous, and Distributed." caption="Read left to right: collections create the graph, the graph is the plan, schedulers execute it. The sentence that goes with this picture: Dask separates the code you write from the execution, allowing smart scheduling, parallelism and scaling without rewriting your logic." />

- In three lines:
  - lazy computation using task graphs;
  - schedulers handle optimised task execution;
  - single-threaded or distributed execution.

### A task graph worked by hand

- Take 8 tasks, A to H, with unit costs A=2, B=3, C=2, D=4, E=1, F=3, G=2, H=1.
- An arrow means "needs the result of": A and B feed D; B and C feed E; D and E feed F; E feeds G; F and G feed H.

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

- Figure: arrows run from a task to the tasks that need its result.
- Figure: the longest chain, B then D then F then H, is the critical path used in steps 2 to 4 below.

1. **Total work** is the sum of all costs: $2 + 3 + 2 + 4 + 1 + 3 + 2 + 1 = 18$ units. One worker needs 18 units.
2. **Earliest finish** of each task is its cost plus the latest finish of its inputs:
   - A finishes at 2, B at 3, C at 2;
   - D starts at $\max(2, 3) = 3$ and finishes at 7;
   - E starts at $\max(3, 2) = 3$ and finishes at 4;
   - F starts at $\max(7, 4) = 7$ and finishes at 10;
   - G starts at 4 and finishes at 6;
   - H starts at $\max(10, 6) = 10$ and finishes at 11.
3. **Critical path** is the longest chain: B, D, F, H, which is $3 + 4 + 3 + 1 = 11$ units. No number of workers can finish sooner.
4. **Best speedup** is total work over critical path: $18/11 \approx 1.636$.

$$S_{\max} = \frac{T_1}{T_\infty} = \frac{\text{total work}}{\text{critical path}}$$

- In words: with unlimited workers the finish time is the critical path, so the speedup cannot beat total work divided by that path. It is the same limit Amdahl's law gives for the part that cannot be split; see [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).

#### Code you can run: nothing runs until compute

- The block builds the eight tasks with `dask.delayed`. Each call sleeps for 0.05 s per unit and records its name, so the list `calls` shows exactly when work happens.

```python
import time

from dask import delayed
from dask.core import get_dependencies

calls = []


def work(name, units, *inputs):
    calls.append(name)
    time.sleep(0.05 * units)
    return name


COST = {"A": 2, "B": 3, "C": 2, "D": 4, "E": 1, "F": 3, "G": 2, "H": 1}
DEPS = {"A": [], "B": [], "C": [], "D": ["A", "B"], "E": ["B", "C"],
        "F": ["D", "E"], "G": ["E"], "H": ["F", "G"]}

nodes = {}
for name in "ABCDEFGH":
    inputs = [nodes[d] for d in DEPS[name]]
    nodes[name] = delayed(work)(name, COST[name], *inputs, dask_key_name=name)

print("type of H:", type(nodes["H"]).__name__)
print("calls made after building the graph:", len(calls))
graph = dict(nodes["H"].__dask_graph__())
print("tasks in the graph of H:", len(graph))
for key in sorted(graph):
    print("  ", key, "waits for", sorted(get_dependencies(graph, key)))

result = nodes["H"].compute(scheduler="threads")
print("calls made after compute:", len(calls), " result:", result)
```

**Reading the output.**

```text
type of H: Delayed
calls made after building the graph: 0
tasks in the graph of H: 8
   A waits for []
   B waits for []
   C waits for []
   D waits for ['A', 'B']
   E waits for ['B', 'C']
   F waits for ['D', 'E']
   G waits for ['E']
   H waits for ['F', 'G']
calls made after compute: 8  result: H
```

- After building the graph, `calls` is empty: zero calls have been made. `H` is a `Delayed` object, a handle for work not yet done.
- The graph has 8 tasks, and each one lists what it waits for: D waits for A and B, F for D and E, H for F and G. That is the diagram above.
- After `compute`, 8 calls were made and the value of H came back.

**Line by line.**

- `dask_key_name=name` gives each task a readable key. Without it Dask makes a hashed name.
- `get_dependencies(graph, key)` reads the arrows of the graph without running it. This is how you check a graph before executing it.

#### Code you can run: speedup bound against measurement

- The block times the same graph with 1, 2, 3, 4 and 8 worker threads, using 0.1 s per unit, and compares with the numbers computed by hand.

```python
import time

import dask
from dask import delayed

UNIT = 0.1
COST = {"A": 2, "B": 3, "C": 2, "D": 4, "E": 1, "F": 3, "G": 2, "H": 1}
DEPS = {"A": [], "B": [], "C": [], "D": ["A", "B"], "E": ["B", "C"],
        "F": ["D", "E"], "G": ["E"], "H": ["F", "G"]}


def work(name, units, *inputs):
    time.sleep(UNIT * units)
    return name


def critical_path():
    finish = {}
    for name in "ABCDEFGH":
        start = max([finish[d] for d in DEPS[name]], default=0)
        finish[name] = start + COST[name]
    return max(finish.values())


def greedy_makespan(workers):
    done, free_at, finish = set(), [0] * workers, {}
    remaining = list(COST)
    while remaining:
        ready = [n for n in remaining if all(d in done for d in DEPS[n])]
        name = ready[0]
        slot = min(range(workers), key=lambda i: free_at[i])
        start = max(free_at[slot], max([finish[d] for d in DEPS[name]], default=0))
        finish[name] = start + COST[name]
        free_at[slot] = finish[name]
        done.add(name)
        remaining.remove(name)
    return max(finish.values())


def build():
    nodes = {}
    for name in "ABCDEFGH":
        inputs = [nodes[d] for d in DEPS[name]]
        nodes[name] = delayed(work)(name, COST[name], *inputs, dask_key_name=name)
    return nodes["H"]


total = sum(COST.values())
path = critical_path()
print("total work: %d units = %.1f s" % (total, total * UNIT))
print("critical path: %d units = %.1f s" % (path, path * UNIT))
print("speedup bound total/critical path: %.3f" % (total / path))
serial = None
for workers in (1, 2, 3, 4, 8):
    runs = []
    for _ in range(3):
        with dask.config.set(num_workers=workers):
            start = time.perf_counter()
            build().compute(scheduler="threads")
            runs.append(time.perf_counter() - start)
    took = min(runs)
    serial = serial or took
    model = greedy_makespan(workers)
    print("%d workers: best of 3 %.2f s  speedup %.2f  | greedy model %d units = %.1f s"
          % (workers, took, serial / took, model, model * UNIT))
```

**Reading the output.**

```text
total work: 18 units = 1.8 s
critical path: 11 units = 1.1 s
speedup bound total/critical path: 1.636
1 workers: best of 3 1.82 s  speedup 1.00  | greedy model 18 units = 1.8 s
2 workers: best of 3 1.22 s  speedup 1.49  | greedy model 11 units = 1.1 s
3 workers: best of 3 1.12 s  speedup 1.63  | greedy model 11 units = 1.1 s
4 workers: best of 3 1.11 s  speedup 1.65  | greedy model 11 units = 1.1 s
8 workers: best of 3 1.11 s  speedup 1.64  | greedy model 11 units = 1.1 s
```

- Total work is 18 units, 1.8 s.
- The critical path is 11 units, 1.1 s.
- The bound is 1.636, as computed by hand.
- With 1 worker the run takes 1.82 s, close to 1.8 s.
- With 2 workers it takes 1.22 s, speedup 1.49. The simple greedy model says 1.1 s, so Dask's own task order is slightly worse than the model's.
- With 3, 4 and 8 workers it takes 1.12, 1.11 and 1.11 s: speedup about 1.64, right at the bound. Extra workers add nothing, because the chain B, D, F, H is the limit.
- A wrong run would show a speedup above 1.636, which is impossible.

**Line by line.**

- `greedy_makespan` gives each ready task to the worker that frees first. It is a model, so its times are in whole units.
- `dask.config.set(num_workers=workers)` limits the thread pool. Best of 3 runs removes start-up noise.

:::note Added for this site
- The same graph is the one used by the task-graph lab in [the live demonstration chapter](/docs/bits/ml-system-optimization/webinar/web1/demo-collections): change the worker count there and watch total work, critical path and speedup move.
:::

## Client, scheduler and workers

- Dask can also run in distributed mode, not only on a single machine. Distributed means several machines, or several VMs, to manage.
- In this mode Dask has three roles: a **client**, a **scheduler** and one or more **workers**.

<Infographic src="/img/bits-mlso/web1-client-scheduler-workers.png" alt="A Dask cluster drawn as a dashed box. A Client box on top, labelled submit tasks to be executed, has a two-way arrow to a Scheduler box, labelled the scheduler sends tasks to workers for execution. Three Worker boxes below it are labelled workers compute tasks and store and serve computed results. A note says the scheduler and workers are on the same network." caption="The client is outside the dashed box. The scheduler and the workers are the cluster. Source: the Dask tutorial in the webinar's code package (BSD 3-clause licence)." />

### The client

- The client is your own piece of code: what work you submit and what result you want to retrieve.
- It takes one import and one line.
- That single line spins up a local cluster, because this is distributed mode.
- It starts a scheduler in the background and sets up the workers.
- The call is `Client(threads_per_worker=4, n_workers=2)`.
- It spins up local workers directly from your script.
- By choosing the number of workers and threads per worker you control what resources are allocated and how the distributed system works.
- In short: the client is your program's connection to Dask. It submits work and collects results back.

### The scheduler

- The scheduler is the coordinator. It receives the task graph, works out which tasks can run in parallel, assigns them to workers and tracks completion.
- You do not manage any of the assignment or parallel running yourself. The scheduler does it.

### The workers

- The workers do the actual computation.
- On a local machine a worker could be a thread or a process.
- On a cluster the workers are separate machines.
- In short: workers are end computation machines (thread, process or separate node) that run tasks and report results back.

```mermaid
sequenceDiagram
  participant Cl as Client, your code
  participant Sc as Scheduler
  participant W1 as Worker 1
  participant W2 as Worker 2
  Cl->>Sc: send the task graph
  Sc->>W1: run ready task A
  Sc->>W2: run ready task B
  W1-->>Sc: A done, result kept on worker 1
  W2-->>Sc: B done, result kept on worker 2
  Sc->>W1: run task D, which needs A and B
  W1-->>Sc: D done
  Sc-->>Cl: final result
```

- Figure: the client only talks to the scheduler, and the scheduler talks to the workers.
- Figure: task D goes to a worker that already holds one of its inputs, which is data locality.
- Every array, dataframe or bag operation implicitly builds a task graph. You rarely build one by hand.

### The dashboard URL

- The client also has a dashboard URL. It is seen in the demonstration, but in short it shows which piece of code is running now and what is executing across your workers.
- It is one of the most useful features of Dask: you can see which worker is running which task and how close it is to completion. All these details are native to Dask.

#### Code you can run: a small cluster and its dashboard

- The block starts a cluster of 2 workers with 4 threads each, reads what the scheduler knows and fetches six dashboard pages over HTTP.

```python
import urllib.request

from dask.distributed import Client


def main():
    with Client(n_workers=2, threads_per_worker=4, dashboard_address=":0") as client:
        info = client.scheduler_info()
        workers = info["workers"]
        print("client:", type(client).__name__)
        print("workers:", len(workers))
        print("threads per worker:", [w["nthreads"] for w in workers.values()])
        print("total threads:", sum(w["nthreads"] for w in workers.values()))
        print("memory limit per worker: %.1f GB" % (next(iter(workers.values()))["memory_limit"] / 1e9))
        print("dashboard link ends with:", client.dashboard_link.split("/")[-1])
        base = client.dashboard_link.rsplit("/", 1)[0]
        for page in ("status", "workers", "tasks", "system", "profile", "graph"):
            code = urllib.request.urlopen("%s/%s" % (base, page), timeout=10).status
            print("  dashboard page /%s -> HTTP %d" % (page, code))
        print("a submitted task:", client.submit(sum, [1, 2, 3]).result())


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
client: Client
workers: 2
threads per worker: [4, 4]
total threads: 8
memory limit per worker: 9.7 GB
dashboard link ends with: status
  dashboard page /status -> HTTP 200
  dashboard page /workers -> HTTP 200
  dashboard page /tasks -> HTTP 200
  dashboard page /system -> HTTP 200
  dashboard page /profile -> HTTP 200
  dashboard page /graph -> HTTP 200
a submitted task: 6
```

- 2 workers with 4 threads each make 8 threads. That is what `n_workers=2, threads_per_worker=4` asked for.
- Each worker gets a memory limit: 9.7 GB here.
- A task that needs more would fail on that worker.
- This is why partition size matters, as the next sections show.
- The six dashboard pages (`status`, `workers`, `tasks`, `system`, `profile`, `graph`) all answered with HTTP 200.
- The dashboard is a web server run by the scheduler.
- Open `client.dashboard_link` in a browser to see task streams, progress bars, worker memory and CPU, and the graph.
- A submitted task, `sum([1, 2, 3])`, ran on a worker and returned 6.

**Line by line.**

- `dashboard_address=":0"` asks the operating system for any free port, so two clusters never clash.
- `with ... as client` shuts the cluster down at the end of the block.

## Arrays and dataframes: NumPy and pandas, cut into pieces

- The data operations come next. Dask array and Dask dataframe are the two abstractions used most.
- A Dask array is NumPy, chunked.
- A large array is divided into smaller pieces, each called a **chunk**.
- Each chunk fits in memory, and operations are applied to every chunk in parallel.
- Compare the NumPy code and the Dask array code: they look almost the same. The difference is the chunks, which divide the array into smaller pieces for efficient parallel work.
- A Dask dataframe is pandas, but **partitioned**.
- A large frame is split into partitions.
- Operations such as group by, merge or filters are applied across the partitions in parallel.
- Any operation on a partition is done, and every partition gets the same operation. That is the parallel part for dataframe operations.

<Infographic src="/img/bits-mlso/web1-array-chunks.png" alt="A grid of orange rectangles in four rows and five columns of unequal widths, forming one large array. One rectangle in the second row, last column, is filled with a fine grid. A bracket marks that single filled rectangle as a NumPy Array and a larger bracket marks the whole grid as a Dask Array." caption="One Dask array is a grid of NumPy arrays. The finely gridded block is one chunk, a plain NumPy array that fits in memory." />

<Infographic src="/img/bits-mlso/web1-dataframe-partitions.png" alt="Five dark blue rectangles stacked vertically and labelled January 2016, February 2016, March 2016, April 2016 and May 2016, of different heights. A small bracket on the February block is labelled Pandas DataFrame. A larger bracket over all five blocks is labelled Dask DataFrame." caption="One Dask dataframe is a stack of pandas dataframes. Here each month of data is one partition, and the small bracket is one pandas frame." />

**Worked example.** A large example array is 100,000 by 100,000 with chunks of 1,000 by 1,000.

1. Elements: $100{,}000 \times 100{,}000 = 10^{10}$. At 8 bytes each (float64) that is $8 \times 10^{10}$ bytes, 80 GB.
2. Chunks per side: $100{,}000 / 1{,}000 = 100$. Chunks in all: $100 \times 100 = 10{,}000$.
3. One chunk: $1{,}000 \times 1{,}000 \times 8 = 8$ MB, which fits easily in memory.
4. The NumPy version of the same code uses a 1,000 by 1,000 array, which is 8 MB in total, a single array.

- In words: Dask does not hold the 80 GB at once. It holds a plan of 10,000 chunk tasks and works on a few chunks at a time.

```mermaid
flowchart TD
  A["one 4000 by 4000 array<br/>128 MB"] -->|"cut into 1000 by 1000 pieces"| B["16 chunks<br/>8 MB each"]
  B --> C1["one mean task per chunk<br/>run in parallel"]
  C1 --> D["combine the 16 partial results"]
  D --> E["column means<br/>equal to NumPy"]
```

- Figure: cut the array, run one small task per chunk, then combine the partial results.
- Figure: the same flow holds for a dataframe, with partitions in place of chunks.

#### Code you can run: chunks and a reduction against NumPy

- The block creates the 100,000 by 100,000 array without computing it, then compares a 4000 by 4000 array with NumPy for a cheap reduction and for heavier maths.

```python
import time

import dask.array as da
import numpy as np


def best(fn, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return min(times), out


big = da.random.random((100_000, 100_000), chunks=(1000, 1000))
print("big array, never computed: %.0f GB in %d chunks of %.0f MB"
      % (big.nbytes / 1e9, big.npartitions, np.prod(big.chunksize) * 8 / 1e6))

n = 4000
np_x = np.random.default_rng(0).random((n, n))
x = da.from_array(np_x, chunks=(1000, 1000))

print("array shape:", x.shape, " dtype:", x.dtype, " size: %.0f MB" % (x.nbytes / 1e6))
print("chunks along rows:", x.chunks[0])
print("chunk shape:", x.chunksize, " number of chunks:", x.npartitions,
      " one chunk: %.0f MB" % (np.prod(x.chunksize) * 8 / 1e6))
print("lazy column mean is", type(x.mean(axis=0)).__name__,
      "with", len(x.mean(axis=0).__dask_graph__()), "tasks")

t_np, a = best(lambda: np_x.mean(axis=0))
t_da, b = best(lambda: x.mean(axis=0).compute())
print("cheap reduction  : NumPy %.4f s | Dask %.4f s | max diff %.1e" % (t_np, t_da, np.abs(a - b).max()))

t_np, a = best(lambda: (np.sin(np_x) ** 2 + np.cos(np_x) ** 2).mean())
t_da, b = best(lambda: (da.sin(x) ** 2 + da.cos(x) ** 2).mean().compute())
print("heavier maths    : NumPy %.4f s | Dask %.4f s | speedup %.1fx | diff %.1e" % (t_np, t_da, t_np / t_da, abs(a - b)))
```

**Reading the output.**

```text
big array, never computed: 80 GB in 10000 chunks of 8 MB
array shape: (4000, 4000)  dtype: float64  size: 128 MB
chunks along rows: (1000, 1000, 1000, 1000)
chunk shape: (1000, 1000)  number of chunks: 16  one chunk: 8 MB
lazy column mean is Array with 36 tasks
cheap reduction  : NumPy 0.0027 s | Dask 0.0053 s | max diff 2.9e-15
heavier maths    : NumPy 0.1589 s | Dask 0.0504 s | speedup 3.2x | diff 0.0e+00
```

- The 80 GB array exists only as a plan: 10,000 chunks of 8 MB, and nothing was allocated.
- The 4000 by 4000 array is 128 MB.
- Its 16 chunks are 1000 by 1000, 8 MB each.
- The graph for the column mean has 36 tasks.
- The cheap column mean differs from NumPy by at most 2.9e-15, which is rounding error.
- In this run NumPy took 0.0027 s and Dask 0.0053 s.
- In another run, on a busier machine, the order flipped (NumPy 0.0245 s, Dask 0.0083 s).
- A 2 ms job is too small for either to matter, so draw no conclusion from it.
- The heavier maths ($\sin^2 + \cos^2$, then mean) took 0.1589 s with NumPy and 0.0504 s with Dask, 3.2 times faster, and the results agree exactly. Chunks run on several threads at once, and NumPy releases the GIL while it works.
- A wrong run would show a difference far above 1e-12, or a Dask time that grows with more chunks without any gain.

**Line by line.**

- `x.chunksize` is the largest chunk shape and `x.npartitions` the number of chunks.
- `best(...)` repeats a call three times and keeps the fastest, so start-up costs do not decide the winner.

### The pandas and Dask dataframe pair, run on synthetic files

- The pair is a pandas group-by and its Dask version: read the file with `parse_dates`, group by the hour of the timestamp, take the mean of `value`.
- With Dask the `read_csv` takes a pattern of files, and `.compute()` is added at the end.
- The block writes four small CSV files and runs both versions.

```python
import glob
import os
import tempfile

import dask.dataframe as dd
import numpy as np
import pandas as pd


def main():
    folder = tempfile.mkdtemp()
    rng = np.random.default_rng(0)
    for day in range(4):
        stamps = pd.date_range("2026-01-0%d" % (day + 1), periods=6000, freq="12s")
        frame = pd.DataFrame({"timestamp": stamps, "value": rng.normal(10, 3, len(stamps)).round(3)})
        frame.to_csv(os.path.join(folder, "myfiles.%d.csv" % day), index=False)
    paths = sorted(glob.glob(os.path.join(folder, "myfiles.*.csv")))
    print("files:", len(paths))

    df = pd.concat([pd.read_csv(p, parse_dates=["timestamp"]) for p in paths])
    expected = df.groupby(df.timestamp.dt.hour).value.mean()

    ddf = dd.read_csv(os.path.join(folder, "myfiles.*.csv"), parse_dates=["timestamp"])
    print("Dask partitions:", ddf.npartitions)
    lazy = ddf.groupby(ddf.timestamp.dt.hour).value.mean()
    got = lazy.compute()
    print("hours in result:", len(got), " max difference from pandas: %.1e" % (expected - got.sort_index()).abs().max())
    print(got.sort_index().head(3).round(3).to_string())


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
files: 4
Dask partitions: 4
hours in result: 20  max difference from pandas: 1.8e-15
timestamp
0    10.031
1    10.081
2     9.959
```

- Four files became 4 partitions. One file is one partition by default.
- The result has 20 hours (each file covers the first 20 hours of its day) and matches pandas to 1.8e-15.
- The only visible difference in the code is the file pattern and `.compute()`.

**Line by line.**

- `ddf.timestamp.dt.hour` works on a Dask column just as in pandas, one partition at a time.
- `.sort_index()` is needed on the Dask result because partitions finish in any order.

#### Code you can run: a multi-partition dataframe against pandas

- The block builds 3 million synthetic flight rows, splits them into 12 partitions and compares a group-by mean with pandas. It then repeats the comparison on 10,000 rows.

```python
import time

import dask.dataframe as dd
import numpy as np
import pandas as pd


def make_flights(rows, seed=0):
    rng = np.random.default_rng(seed)
    carriers = np.array(["AA", "DL", "UA", "WN", "B6"])
    origins = np.array(["JFK", "LGA", "EWR"])
    return pd.DataFrame({
        "month": rng.integers(1, 13, rows),
        "carrier": rng.choice(carriers, rows),
        "origin": rng.choice(origins, rows),
        "distance": rng.integers(200, 2800, rows),
        "dep_delay": rng.normal(8, 25, rows).round(1),
    })


def best(fn, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return min(times), out


def main():
    pdf = make_flights(3_000_000)
    print("pandas frame: %d rows, %.0f MB" % (len(pdf), pdf.memory_usage(deep=True).sum() / 1e6))
    ddf = dd.from_pandas(pdf, npartitions=12)
    print("Dask partitions:", ddf.npartitions)
    sizes = ddf.map_partitions(len).compute().tolist()
    print("rows per partition:", sizes)
    print("columns known without loading rows:", list(ddf.columns))

    lazy = ddf.groupby("carrier").dep_delay.mean()
    print("lazy groupby is", type(lazy).__name__)

    t_pd, expected = best(lambda: pdf.groupby("carrier").dep_delay.mean())
    t_dd, got = best(lambda: lazy.compute())
    diff = (expected.sort_index() - got.sort_index()).abs().max()
    print("groupby mean pandas %.4f s | Dask %.4f s | speedup %.1fx | max diff %.1e" % (t_pd, t_dd, t_pd / t_dd, diff))
    print(got.sort_index().round(3).to_string())

    small = pdf.head(10_000)
    sdd = dd.from_pandas(small, npartitions=12)
    t_pd, _ = best(lambda: small.groupby("carrier").dep_delay.mean(), repeat=5)
    t_dd, _ = best(lambda: sdd.groupby("carrier").dep_delay.mean().compute(), repeat=5)
    print("10,000 rows: pandas %.4f s | Dask %.4f s | Dask is %.0fx slower" % (t_pd, t_dd, t_dd / t_pd))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
pandas frame: 3000000 rows, 135 MB
Dask partitions: 12
rows per partition: [250000, 250000, 250000, 250000, 250000, 250000, 250000, 250000, 250000, 250000, 250000, 250000]
columns known without loading rows: ['month', 'carrier', 'origin', 'distance', 'dep_delay']
lazy groupby is Series
groupby mean pandas 0.0452 s | Dask 0.0377 s | speedup 1.2x | max diff 0.0e+00
carrier
AA    7.978
B6    7.975
DL    7.959
UA    7.946
WN    8.024
10,000 rows: pandas 0.0003 s | Dask 0.0304 s | Dask is 118x slower
```

- The frame has 3,000,000 rows (135 MB) and 12 partitions of 250,000 rows each. The columns are known without computing anything.
- `groupby(...).mean()` returned a lazy `Series`. Nothing was calculated before `compute`.
- Pandas took 0.0452 s, Dask 0.0377 s, a speedup of only 1.2.
- The results agree exactly (difference 0.0).
- A group-by mean over five groups is cheap in pandas already, and Dask pays for splitting and combining.
- On 10,000 rows Dask was 118 times slower than pandas: 0.0304 s against 0.0003 s.
- Here the overhead is the whole story.
- This is a case where Dask does not help.
- The five carrier means are all near 8, as the data was made with mean 8.

**Line by line.**

- `ddf.map_partitions(len).compute()` runs `len` on each pandas partition, so it lists the rows per partition.
- `dd.from_pandas(pdf, npartitions=12)` cuts an in-memory frame into 12 partitions. Real data would usually be read from files.

### How big should a chunk or partition be?

- If a partition is too big, it becomes a concern: you cannot hold many in memory, and a worker can run out of memory. The compute happens on the worker, so a request for a partition beyond the worker's memory fails.
- If a partition is too small, scheduling becomes overhead. You have many workers, much management of resources, and many results to collect.
- A rule of thumb: aim for about 100 MB, up to 1 GB, per partition. That keeps many workers busy without risking memory.
- The Dask documentation agrees in spirit: every task costs between 200 microseconds and 1 millisecond of overhead, and for a machine with 100 GB of memory and 10 cores it suggests chunks in the 1 GB range. It gives no single universal size.

**Worked example.** A 100 GB table on a cluster of workers with 8 GB memory each and 4 threads each.

1. With 100 MB partitions: $100{,}000 / 100 = 1{,}000$ partitions. At 1 ms of overhead each, scheduling costs at most 1 s in all.
2. With 1 GB partitions: 100 partitions.
   - Four threads hold four partitions at once: 4 GB, and a step that makes one copy needs about 8 GB.
   - That is the whole memory of the worker, so a step that makes a second copy fails.
3. With 10 MB partitions: 10,000 partitions, at most 10 s of overhead. Not a disaster, but ten times more bookkeeping for no gain.

- In words: pick partitions big enough that task overhead is small next to the work, and small enough that several, plus their intermediate copies, fit in one worker. These are illustrative numbers.

#### Code you can run: too many tiny chunks

- The block uses the same 16 million numbers cut into larger and smaller chunks. It reports the time to build the graph, the time to run it and the cost per task.

```python
import time

import dask.array as da
import numpy as np

np_x = np.random.default_rng(0).random((4000, 4000))
print("%-16s %8s %12s %12s %14s" % ("chunks", "tasks", "build graph", "compute", "per task"))
for side in (1000, 250, 100, 40):
    x = da.from_array(np_x, chunks=(side, side))
    start = time.perf_counter()
    expr = (da.sin(x) ** 2 + da.cos(x) ** 2).mean()
    tasks = len(expr.__dask_graph__())
    t_build = time.perf_counter() - start
    expr.compute()
    runs = []
    for _ in range(2):
        start = time.perf_counter()
        expr.compute()
        runs.append(time.perf_counter() - start)
    t_run = min(runs)
    print("%4d x %-9d %8d %10.4f s %10.4f s %11.1f us" % (side, side, tasks, t_build, t_run, 1e6 * (t_build + t_run) / tasks))

start = time.perf_counter()
np_x.sum()
print("for scale: NumPy sum of the whole array takes %.4f s" % (time.perf_counter() - start))
```

**Reading the output.**

```text
chunks              tasks  build graph      compute       per task
1000 x 1000           117     0.0188 s     0.0383 s       488.3 us
 250 x 250           1877     0.0060 s     0.0687 s        39.8 us
 100 x 100          11739     0.0045 s     0.4767 s        41.0 us
  40 x 40           73364     0.0290 s     2.9232 s        40.2 us
for scale: NumPy sum of the whole array takes 0.0235 s
```

- 1000 by 1000 chunks give 117 tasks. 250 by 250 give 1,877, 100 by 100 give 11,739 and 40 by 40 give 73,364.
- Compute time rises from 0.0383 s to 2.9232 s as tasks multiply. NumPy did the same maths in 0.1589 s in the previous block, so 40 by 40 chunks are about 18 times slower ($2.9232 / 0.1589 \approx 18.4$) than not using Dask at all.
- From 250 by 250 down, the cost is steady near 40 microseconds per task: 39.8, 41.0 and 40.2.
- That figure includes the maths done in the task, so the pure overhead is at most that.
- It is less than the 200 microseconds to 1 millisecond quoted for the distributed scheduler, because these runs use the lighter threaded scheduler.
- Building the graph took only 0.0045 to 0.029 s, small beside the compute time.
- The first row, 488 microseconds per task, comes from a run so short (0.0383 s) that fixed costs dominate. Do not read a per-task cost from it.
- The last line, 0.0235 s, is how long NumPy needs for one plain sum of the whole array. It shows how little work a pass over 128 MB is.

**Line by line.**

- `len(expr.__dask_graph__())` counts tasks in the graph without running it.
- `expr.compute()` is run once before timing to warm the thread pool, then the best of two timed runs is kept.

## Bags: messy records

- There is also Dask Bag. A bag holds anything that does not fit into a table: JSON files, log files, raw text, nested records and any other semi-structured data that does not fit an array or a dataframe.
- It is technically a multiset: an unordered collection where elements can repeat, unlike a Python set.
- It is a parallel collection on which you apply functional operations.
- Example: a bag can hold a JSON-lines file, one line one dictionary. You process all the lines across your cores in parallel.
- Instead of reading the file once, one process works on one slice of the lines.
- A bag supports `map`, `filter`, `fold` and `groupby`: all the functional operations you normally have on a list. Like arrays, these run in parallel.
- A bag is usually used for parsing and cleaning, for any operation you need on irregular data.
- Dask dataframes are better optimised for tabular work.
- A bag is mainly for cleaning because the data is messy.
- You go through all of it to convert it into a formatted schema, regular data, perhaps a dataframe. That conversion step can run in parallel in a bag.
- In short: bags are built for unstructured or semi-structured data.
- They are modelled on Python lists and iterators.
- They are created with `bag.from_sequence()` or `bag.read_text()`, often chained with `.map(json.loads)` or a CSV reader.
- They are lazy until `.compute()`.
- A bag is a common first stop for parsing and cleaning raw records before converting to a Dask dataframe.

**Worked example.** A log file with 20,000 lines, one JSON record per line, and about 1 line in 97 is corrupt text.

1. Parse each line. A corrupt line becomes `None`.
2. Drop the `None` values. $20{,}000 / 97 \approx 206$ lines are lost, so about 19,794 records remain.
3. Count by level.
   - Take the mean of a field.
   - Convert to a dataframe.

#### Code you can run: clean a log with a bag

```python
import json
import random

import dask.bag as db


def make_lines(count, seed=0):
    rng = random.Random(seed)
    levels = ["INFO", "INFO", "INFO", "WARN", "ERROR"]
    services = ["auth", "search", "billing"]
    lines = []
    for i in range(count):
        record = {"id": i, "level": rng.choice(levels), "service": rng.choice(services),
                  "ms": rng.randint(1, 900)}
        if i % 97 == 0:
            lines.append("not json at all")
        else:
            lines.append(json.dumps(record))
    return lines


def parse(line):
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def main():
    lines = make_lines(20_000)
    bag = db.from_sequence(lines, npartitions=4)
    print("partitions:", bag.npartitions, " lazy type:", type(bag).__name__)

    records = bag.map(parse).filter(lambda r: r is not None)
    print("valid records :", records.count().compute())
    print("bad lines     :", len(lines) - records.count().compute())
    print("level counts  :", sorted(records.pluck("level").frequencies().compute()))
    slow = records.filter(lambda r: r["ms"] > 800 and r["level"] == "ERROR")
    print("slow errors   :", slow.count().compute())
    print("mean ms       : %.1f" % records.pluck("ms").mean().compute())

    ddf = records.to_dataframe()
    print("as a Dask DataFrame:", list(ddf.columns), "rows", len(ddf.compute()))

    plain = [parse(l) for l in lines]
    plain = [r for r in plain if r is not None]
    print("plain Python check, valid:", len(plain),
          " mean ms: %.1f" % (sum(r["ms"] for r in plain) / len(plain)))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
partitions: 4  lazy type: Bag
valid records : 19793
bad lines     : 207
level counts  : [('ERROR', 4000), ('INFO', 12036), ('WARN', 3757)]
slow errors   : 439
mean ms       : 450.8
as a Dask DataFrame: ['id', 'level', 'service', 'ms'] rows 19793
plain Python check, valid: 19793  mean ms: 450.8
```

- The bag has 4 partitions and is lazy: its type is `Bag`.
- 19,793 records parsed and 207 lines were corrupt, which together make 20,000. The by-hand estimate of 206 lost lines was close.
- Level counts are ERROR 4,000, INFO 12,036 and WARN 3,757.
- 439 records are errors slower than 800 ms. The mean of the `ms` field is 450.8.
- The last two lines show the same count and mean when calculated with plain Python, so the bag gave the right answer. The bag then converted to a dataframe with 4 columns and 19,793 rows, the next step in the pipeline.

**Line by line.**

- `parse` returns `None` for a bad line, and `filter(lambda r: r is not None)` drops those. This is the usual cleaning pattern.
- `frequencies()` counts distinct values across all partitions and merges the counts.
- Bags use processes by default, so the block needs the `main` guard.

## Delayed: for code that fits no collection

- `dask.delayed` is for code that does not fit an array, a dataframe or a bag. Arbitrary Python functions, custom pipelines or loops with dependencies go here.
- It is an escape hatch.
- Until you call `compute`, none of it executes.
- That is the delay.
- As with the rest of Dask, it first creates the task graph and then submits it to the workers to get the results.
- Dask looks at the graph. Calls that are independent are parallelised automatically.
- In short: wrap a function with `dask.delayed(fn)` or the `@dask.delayed` decorator to defer execution and register it in a task graph.
- Independent calls with no shared dependencies are parallelised automatically.
- Nothing runs until `.compute()`.
- It is the most direct way to parallelise existing Python code with minimal rewriting.
- Use it when you have a sequential pipeline with, say, a very slow step: you do not restructure the existing code. You wrap the pieces and run it at the end.

:::note Correction
- Delayed calls that do not depend on one another run in parallel, as stated above.
- A call that needs the result of another waits for it, and it runs after its inputs finish.
- So a slow dependent step is not automatically parallelised itself, but the independent work around it is.
:::

**Worked example.** Six chains, each a load of 0.2 s followed by a clean of 0.2 s, then one summary.

1. Plain loop: $6 \times (0.2 + 0.2) = 2.4$ s.
2. Delayed with 6 workers: the six chains are independent, so they run side by side.
   - Each chain still has two steps in order: $0.2 + 0.2 = 0.4$ s.
   - The summary waits for all six.
3. Best case about 0.4 s: a speedup of $2.4 / 0.4 = 6$.
4. The graph has 13 tasks: 6 loads, 6 cleans, 1 summary.

#### Code you can run: wrap a loop in delayed

```python
import time

import dask
from dask import delayed


def load(i):
    time.sleep(0.2)
    return list(range(i * 10, i * 10 + 10))


def clean(rows):
    time.sleep(0.2)
    return [r for r in rows if r % 3 != 0]


def summarise(parts):
    return sum(len(p) for p in parts), sum(sum(p) for p in parts)


def run_plain():
    parts = []
    for i in range(6):
        parts.append(clean(load(i)))
    return summarise(parts)


@delayed
def load_d(i):
    return load(i)


@delayed
def clean_d(rows):
    return clean(rows)


def run_delayed():
    parts = [clean_d(load_d(i)) for i in range(6)]
    return delayed(summarise)(parts)


start = time.perf_counter()
plain = run_plain()
t_plain = time.perf_counter() - start

total = run_delayed()
print("built the graph, nothing has run yet:", type(total).__name__)
print("tasks:", len(total.__dask_graph__()))
start = time.perf_counter()
out = total.compute(scheduler="threads", num_workers=6)
t_delayed = time.perf_counter() - start

print("plain loop   : %.2f s -> %s" % (t_plain, plain))
print("delayed      : %.2f s -> %s" % (t_delayed, out))
print("same answer:", plain == out, " speedup %.1fx" % (t_plain / t_delayed))
print("ideal: 6 chains of 0.4 s on 6 workers = 0.4 s, serial = 2.4 s")

wrapped = delayed(sum)([1, 2, 3])
print("delayed(sum)([1, 2, 3]) is", type(wrapped).__name__, "->", wrapped.compute())
```

**Reading the output.**

```text
built the graph, nothing has run yet: Delayed
tasks: 13
plain loop   : 2.43 s -> (40, 1200)
delayed      : 0.68 s -> (40, 1200)
same answer: True  speedup 3.6x
ideal: 6 chains of 0.4 s on 6 workers = 0.4 s, serial = 2.4 s
delayed(sum)([1, 2, 3]) is Delayed -> 6
```

- Building the graph returned a `Delayed` object, with 13 tasks, and nothing had run.
- The plain loop took 2.43 s.
- The delayed version took 0.68 s, a speedup of 3.6.
- The ideal was 0.4 s and a speedup of 6.
- The gap is thread start-up and scheduling.
- Both versions returned `(40, 1200)`, so the answers match.
- `delayed(sum)([1, 2, 3])` is a `Delayed` until `.compute()` gives 6.

**Line by line.**

- `@delayed` on `load_d` and `clean_d` turns each call into a graph node. Passing one node into another draws the arrow.
- `delayed(summarise)(parts)` takes a list of nodes, so the summary depends on all six chains.

## Futures: tasks that start at once

- Dask also has **futures**. They are the equivalent of the Python `concurrent.futures` from the first chapter, but now the scheduler is distributed instead of one machine.
- Futures work across clusters. That means a client, a scheduler and workers.
- Futures start executing in the background the moment `submit` is called, and the call returns immediately.
- This is unlike delayed.
- They are not lazy, and they do not wait to execute at the end.
- The client calls `submit`.
- You get the result with `future.result()`, and that blocks until the task completes.
- Until then it is executing, and the call polls for the task.
- `future.cancel()` cancels the task. `wait` waits for tasks without fetching the result, perhaps because you are waiting on something else.
- `fire_and_forget` submits the task to the worker without tracking it and without waiting for a result. Use it when you do not need the result at all.
- Use futures when you need dynamic, real-time control, where new work is submitted depending on the result of earlier work.
- Conditional logic, such as "if task one is done, do task two", or "if tasks one and two are there, skip three and do four", is not easy to express in dataframe or array APIs. Futures give you that control, with methods to get a result, wait for it, and so on, in parallel.
- In short: futures are Dask's own take on `concurrent.futures`, built into the distributed scheduler and needing a `Client()`.
- `client.submit(fn, *args)` sends a task to the scheduler and returns a `Future` placeholder immediately.
- They are neither fully lazy (like delayed) nor fully eager: the task starts running in the background right away.
- `future.result()` blocks for the answer, `wait()` blocks until it finishes and `cancel()` stops or deletes it.
- They give finer, real-time control over scheduling than the array, dataframe and bag APIs.

```mermaid
stateDiagram-v2
  [*] --> pending: client.submit
  pending --> finished: the task returns a value
  pending --> error: the task raises
  pending --> cancelled: future.cancel
  finished --> [*]: future.result returns the value
  error --> [*]: future.result raises the exception
  cancelled --> [*]
```

- Figure: a future is `pending` from the moment of `submit` until its task ends one of three ways.
- Figure: `result()` is the only call that waits.

**Worked example.** A worker pool of 2 workers with 2 threads each. A task takes 1 s.

1. `submit` returns at once, in microseconds. The task is already running.
2. `result()` waits about 1 s.
3. 8 such tasks on 4 threads take $\lceil 8/4 \rceil = 2$ rounds: 2 s if they split evenly.
4. If one worker gets 5 tasks and the other 3, the first needs $\lceil 5/2 \rceil = 3$ rounds: 3 s.

#### Code you can run: submit, result, wait, cancel, fire and forget

```python
import os
import tempfile
import time

from dask.distributed import Client, LocalCluster, fire_and_forget, get_worker, wait


def slow_square(x):
    time.sleep(1.0)
    return x * x


def slow_where(x):
    time.sleep(1.0)
    return get_worker().address


def marker(path):
    time.sleep(0.5)
    with open(path, "w") as handle:
        handle.write("ran")
    return "done"


def main():
    with LocalCluster(n_workers=2, threads_per_worker=2, dashboard_address=":0") as cluster, Client(cluster) as client:
        print("workers:", len(client.scheduler_info()["workers"]), " threads each: 2")

        start = time.perf_counter()
        future = client.submit(slow_square, 12)
        print("submit returned after %.3f s, status: %s" % (time.perf_counter() - start, future.status))
        time.sleep(0.2)
        print("0.2 s later, status:", future.status)
        value = future.result()
        print("result %d after %.2f s in total, status: %s" % (value, time.perf_counter() - start, future.status))

        several = client.map(slow_where, range(8), pure=False)
        start = time.perf_counter()
        wait(several)
        took = time.perf_counter() - start
        places = client.gather(several)
        counts = sorted(places.count(address) for address in set(places))
        print("wait() on 8 one-second tasks, 4 threads: %.2f s, tasks per worker %s" % (took, counts))

        target = client.submit(slow_square, 99)
        time.sleep(0.1)
        target.cancel()
        time.sleep(0.2)
        print("after cancel(), status:", target.status)

        path = os.path.join(tempfile.mkdtemp(), "flag.txt")
        fire_and_forget(client.submit(marker, path, pure=False))
        print("file exists right after fire_and_forget:", os.path.exists(path))
        time.sleep(1.5)
        print("file exists 1.5 s later:", os.path.exists(path))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
workers: 2  threads each: 2
submit returned after 0.000 s, status: pending
0.2 s later, status: pending
result 144 after 1.02 s in total, status: finished
wait() on 8 one-second tasks, 4 threads: 2.02 s, tasks per worker [4, 4]
after cancel(), status: cancelled
file exists right after fire_and_forget: False
file exists 1.5 s later: True
```

- `submit` returned after 0.000 s with status `pending`. It did not wait for the task.
- 0.2 s later it was still `pending`.
- After `result()` the total was 1.02 s and the status `finished`.
- The value is 144, that is 12 squared.
- `wait()` on 8 one-second tasks over 4 threads took 2.02 s, split 4 and 4: two rounds, as computed by hand.
- In four extra runs of a test script the time was 2.02, 2.66, 3.02 and 3.02 s.
- The 3.02 s runs split the tasks 3 and 5, so the larger share took 3 rounds.
- The scheduler does not always balance perfectly.
- I did not trace the cause further.
- After `cancel()` the status was `cancelled`.
- The `fire_and_forget` task wrote its file after 0.5 s.
- The file did not exist right after submission but existed 1.5 s later.
- The result was never collected.

**Line by line.**

- `pure=False` stops Dask from treating two calls with the same arguments as one task. Without it, identical submissions are merged.
- `get_worker().address` runs inside the task and tells you which worker ran it.

:::note Added for this site
- Retries of a failing task and the dashboard in a long demonstration are covered in [the distributed futures chapter](/docs/bits/ml-system-optimization/webinar/web1/distributed-futures).
:::

## The scheduler in detail

- A distributed Dask has a client and a scheduler, and the scheduler is the important part. It is very dynamic.
- Anything that needs pre-planning is done up front, to obtain the task graph. That work happens in the scheduler.
- As new tasks come in and as new workers become ready, the scheduler keeps assigning work, tracks it, waits for results, and changes the plan, all in real time.
- There are several scheduler back ends.
  - A simple **threaded** scheduler is for one machine.
  - When you create a client and distribute work, it can spread the tasks over separate processes on your own machine.
  - The same kind of scheduler can also be **distributed** across different computers.
- In short: a dynamic task scheduler for generic applications.
- It handles data locality, resilience and work stealing.
- It has 10 ms round-trip latencies and 200 microsecond overheads.
- It is a native Python library respecting Python protocols.
- It is lightweight and well supported.
- The selling point: the scheduler handles data locality, resilience and the distribution of work, and shows you all of it on a dashboard.

### Choosing a scheduler for one compute call

- You can pass the scheduler to `compute`: `scheduler="threads"`, `"processes"` or `"synchronous"`. If you leave it out, Dask picks a default for the collection.

**Worked example.** Eight independent jobs on 8 workers.

1. CPU-bound Python jobs of 0.87 s each (the synchronous time below divided by 8): serial $8 \times 0.87 = 6.96$ s.
   - Threads share the GIL, so about the same.
   - Processes: about 0.87 s plus start-up.
2. Jobs that wait 0.3 s: serial 2.4 s.
   - Threads: 0.3 s.
   - Processes: 0.3 s plus start-up.

#### Code you can run: the schedulers side by side

- The block runs 8 jobs with each scheduler, as CPU work, as waiting and as empty jobs, and counts the processes used.

```python
import os
import time

import dask
from dask import delayed


def cpu_job(n):
    total = 0
    for i in range(n):
        total += i * i
    return os.getpid()


def wait_job(seconds):
    time.sleep(seconds)
    return os.getpid()


def clock(make, **kw):
    start = time.perf_counter()
    pids = dask.compute(*make(), **kw)
    return time.perf_counter() - start, len(set(pids))


def main():
    cpu = lambda: [delayed(cpu_job)(20_000_000) for _ in range(8)]
    wait = lambda: [delayed(wait_job)(0.3) for _ in range(8)]
    nothing = lambda: [delayed(wait_job)(0.0) for _ in range(8)]
    settings = [
        ("synchronous", {"scheduler": "synchronous"}),
        ("threads", {"scheduler": "threads", "num_workers": 8}),
        ("processes", {"scheduler": "processes", "num_workers": 8}),
        ("processes, chunksize 1", {"scheduler": "processes", "num_workers": 8, "chunksize": 1}),
    ]
    print("8 independent jobs; the last column counts distinct processes used by the CPU run")
    print("%-24s %-10s %-10s %-10s %s" % ("scheduler", "CPU-bound", "waiting", "empty", "pids"))
    for label, kw in settings:
        if "chunksize" in kw:
            dask.config.set(chunksize=kw.pop("chunksize"))
        c, pids = clock(cpu, **kw)
        w, _ = clock(wait, **kw)
        e, _ = clock(nothing, **kw)
        print("%-24s %6.2f s   %6.2f s   %6.3f s   %d" % (label, c, w, e, pids))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
8 independent jobs; the last column counts distinct processes used by the CPU run
scheduler                CPU-bound  waiting    empty      pids
synchronous                6.99 s     2.51 s    0.071 s   1
threads                    5.68 s     0.36 s    0.018 s   1
processes                  7.88 s     2.11 s    0.165 s   2
processes, chunksize 1     1.34 s     0.60 s    0.339 s   8
```

- Synchronous runs one job at a time in your own thread: 6.99 s for CPU work, 2.51 s for waiting. Useful for debugging, because errors appear in the normal place.
- Threads: 5.68 s for CPU work, almost no gain, because of the GIL. For waiting, 0.36 s, the same win as in the first chapter.
- Processes with the default settings: 7.88 s for CPU work and 2.11 s for waiting, no better than serial.
- Only 2 processes were used.
- The scheduler hands tasks to workers in batches of 6 by default (`chunksize`), so 8 tasks went to 2 workers.
- Processes with `chunksize` set to 1: 1.34 s for CPU work, 5.2 times faster than synchronous, using 8 processes.
- Waiting takes 0.60 s, because the processes start first.
- The empty jobs show that start-up cost: 0.339 s for 8 empty jobs.
- Lesson: pick the scheduler to match the job, and check how many workers really ran. Threads for waiting and for libraries that release the GIL, processes for Python computation.

**Line by line.**

- `dask.config.set(chunksize=1)` changes the batch size for the rest of the run, so it applies to the last row only.
- Each job returns `os.getpid()`. Counting distinct values shows how many processes did the work.

:::note Added for this site
- The batch size of 6 was read from the Dask source in the installed version (`dask.multiprocessing.get`), where `chunksize` defaults to 6. It is not mentioned in the webinar.
:::

### The dashboard

- Everything the scheduler does is shown on the dashboard, and you see it in the code sample at the end.
- The dashboard is useful in debugging, and whenever you want to see what is happening across your distributed network.
- The task stream shows which worker is working on which task, with a progress bar.
- It shows how much of the work is complete and the utilisation of each worker: memory, CPU and so on. It updates in real time, so you always know what needs attention.
- If a job runs slower than expected, or you think it is stuck, or you suspect some problem, the dashboard is the first place to look. It shows what happened: maybe a worker failed, maybe something else did.
- It gives you an idea of what went wrong before you touch any of your Python code or Dask code. That helps development and debugging.

## Data locality, work stealing and priority

- These are the things needed to do it all automatically and efficiently.

### Data locality

- If a task goes to a worker that does not have its data, the first step is to download the data, then do the work, then return the result.
- If you assign the task to a worker that already has the data, you avoid the download and its network cost.
- Whichever worker has the data gets the task.
- That is handled automatically.
- In short: the scheduler prefers workers that already hold the relevant partitions, which cuts network transfer. The `workers=` argument lets you pin GPU-heavy tasks to specific machines.

```mermaid
flowchart TD
  T["a task is ready to run"] --> Q{"does one worker<br/>already hold its data?"}
  Q -->|"yes"| W["send it to that worker<br/>no copy"]
  Q -->|"no"| L["send it to the least busy worker<br/>and copy the data"]
  W --> P["tasks wait in priority order<br/>priority first, then first in first out"]
  L --> P
  P --> S{"does another worker sit idle<br/>while this queue is long?"}
  S -->|"yes"| ST["that worker steals a waiting task"]
  S -->|"no"| R["tasks run in order"]
```

- Figure: locality picks the worker, priority orders the queue and stealing moves waiting tasks to idle workers.
- Figure: the three rules below are data locality, work stealing and priority.

**Worked example (assumed numbers).**

- A 1 GB partition sits on worker 1.
- The network moves 125 MB per second (a 1 Gbit per second link).
- The task needs 2 s of computing.

1. Run it on a different worker: copy first, $1000 / 125 = 8$ s, then compute 2 s: 10 s.
2. Run it on worker 1: 2 s.
3. Locality saves 8 s of the 10.

- In words: moving data can cost more than the computation, so move the task to the data.

#### Code you can run: the task goes to the data

- The block places a 16 MB array on worker 1 of 3, then submits six tasks that need it, and reports where each ran.

```python
import numpy as np
from dask.distributed import Client, LocalCluster, get_worker


def where(block):
    return get_worker().address


def main():
    with LocalCluster(n_workers=3, threads_per_worker=1, dashboard_address=":0") as cluster, Client(cluster) as client:
        workers = sorted(client.scheduler_info()["workers"])
        index = {address: i for i, address in enumerate(workers)}
        block = client.scatter(np.zeros(2_000_000), workers=[workers[1]])
        print("block of %.0f MB placed on worker 1 of 0, 1, 2" % (2_000_000 * 8 / 1e6))
        print("who_has says worker", [index[h] for h in client.who_has(block)[block.key]])
        ran = [index[client.submit(where, block, pure=False).result()] for _ in range(6)]
        print("6 tasks that need the block ran on workers", ran)


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
block of 16 MB placed on worker 1 of 0, 1, 2
who_has says worker [1]
6 tasks that need the block ran on workers [1, 1, 1, 1, 1, 1]
```

- `who_has` confirms the block lives only on worker 1.
- All six tasks that needed the block ran on worker 1, the worker that had it. Nothing was copied.

**Line by line.**

- `client.scatter(..., workers=[...])` places data on a chosen worker before any task uses it.
- `index` maps a worker address to 0, 1 or 2, so the output does not show changing port numbers.

### Work stealing

- Sometimes one worker is overworked: all tasks go to it, its CPU and memory are heavily used and other workers sit idle.
- Balancing the load across the cluster so tasks go roughly equally to all workers is something Dask already handles.
- From the Dask documentation: idle workers can take tasks queued for an overworked worker.
- The scheduler weighs compute time against the data it would have to move, and it only steals when that is likely to pay off.
- Stealing is transactional so that a task is never run twice.
- In short: work stealing is on by default.
- None of this is something you must define. You can change and tune it, but Dask handles it on its own, in parallel.

**Worked example.** 12 tasks of 0.2 s, all assigned to worker 0 of 3 (each worker has one thread).

1. No stealing: worker 0 runs all 12 in turn: $12 \times 0.2 = 2.4$ s. Workers 1 and 2 are idle.
2. Perfect sharing over 3 workers: $12 / 3 = 4$ tasks each: 0.8 s.
3. Real stealing sits in between, because moving a task takes time.

#### Code you can run: work stealing on and off

- The block pins 12 tasks to worker 0 but allows others to take them, once with stealing off and once on.

```python
import time

import dask
from dask.distributed import Client, LocalCluster, get_worker


def heavy(i):
    time.sleep(0.2)
    return get_worker().address


def main():
    for stealing in (False, True):
        with dask.config.set({"distributed.scheduler.work-stealing": stealing}):
            with LocalCluster(n_workers=3, threads_per_worker=1, dashboard_address=":0") as cluster, Client(cluster) as client:
                workers = sorted(client.scheduler_info()["workers"])
                start = time.perf_counter()
                futures = [client.submit(heavy, i, workers=[workers[0]], allow_other_workers=True, pure=False)
                           for i in range(12)]
                places = client.gather(futures)
                took = time.perf_counter() - start
                counts = [places.count(w) for w in workers]
                print("work stealing %-5s: tasks per worker %s, %.2f s" % (stealing, counts, took))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
work stealing False: tasks per worker [12, 0, 0], 2.47 s
work stealing True : tasks per worker [7, 2, 3], 1.57 s
```

- Stealing off: worker 0 ran all 12 tasks, the other two ran none, and the job took 2.47 s, close to the 2.4 s computed.
- Stealing on: the tasks split 7, 2 and 3, and the job took 1.57 s. That is 1.6 times faster, though not the 0.8 s of perfect sharing, because a task is stolen only when the scheduler sees an idle worker, and stealing takes time.

**Line by line.**

- `workers=[workers[0]], allow_other_workers=True` is a preference, not a restriction: tasks start on worker 0, but others may take them.
- `distributed.scheduler.work-stealing` is the configuration key that turns stealing on or off.

### Priority

- Prioritisation is first in, first out (FIFO) by default. The first task submitted is the first one run.
- If a task is urgent, you can promote it and it moves ahead of the queue.
- Otherwise it is first in, first out.
- That is the default priority.
- In short: Dask is FIFO by default, and a `priority=` argument on `submit()` promotes urgent tasks ahead of the queue.
- All these together make sure the scheduler's dynamic graph and its execution are as close to optimal as possible, across a distributed system, or one system with several threads or processes. They happen in parallel on their own.

**Worked example.** One worker with one thread, 8 jobs of 0.2 s, job 7 submitted last.

1. All priority 0: job 7 finishes last, after $8 \times 0.2 = 1.6$ s of queueing.
2. Job 7 with priority 10: it goes in front of every job still waiting.
3. Jobs already handed to the worker cannot be pulled back, so job 7 gets in front of those still queued, not those already running or prepared.

#### Code you can run: priority

```python
import time

from dask.distributed import Client, LocalCluster


def job(name):
    time.sleep(0.2)
    return name, time.perf_counter()


def finish_order(client, count, urgent_priority):
    blocker = client.submit(time.sleep, 1.0, pure=False)
    time.sleep(0.3)
    futures = []
    for i in range(count):
        priority = urgent_priority if i == count - 1 else 0
        futures.append(client.submit(job, i, priority=priority, pure=False))
        time.sleep(0.05)
    blocker.result()
    done = sorted(client.gather(futures), key=lambda pair: pair[1])
    return [name for name, _ in done]


def main():
    with LocalCluster(n_workers=1, threads_per_worker=1, dashboard_address=":0") as cluster, Client(cluster) as client:
        print("one worker, one thread, 8 jobs numbered 0 to 7 in submission order")
        print("all priority 0       :", finish_order(client, 8, 0))
        print("job 7 at priority 10 :", finish_order(client, 8, 10))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
one worker, one thread, 8 jobs numbered 0 to 7 in submission order
all priority 0       : [1, 0, 2, 3, 4, 5, 6, 7]
job 7 at priority 10 : [1, 0, 7, 2, 3, 4, 5, 6]
```

- With equal priorities the finishing order is 1, 0, 2, 3, 4, 5, 6, 7.
- Jobs 0 and 1 had already been handed to the worker when the rest arrived, and their order between themselves is not guaranteed.
- The rest run first in, first out.
- With job 7 at priority 10, the order is 1, 0, 7, 2, 3, 4, 5, 6.
- Job 7 jumped from last to third.
- It could not pass the two jobs already with the worker.

**Line by line.**

- `time.sleep(0.05)` between submits gives each submit its own place in the queue. Submits made in the same instant may be batched together.
- The first job, `time.sleep(1.0)`, keeps the only thread busy so the others queue up.

## Dask against `concurrent.futures`

- So far this chapter covered Dask and its data options. Next is the difference between `concurrent.futures`, the Python-native way, and Dask, which offers higher-level data collections.
- The feature-level differences:

| Feature | `concurrent.futures` | Dask |
| --- | --- | --- |
| Abstraction level | Low-level task execution (functions) | High-level data collections (arrays, dataframes, bags) |
| Primary use case | Parallel execution of Python functions | Scalable parallel and distributed data analytics |
| Parallelism type | Mostly task parallelism | Both task and data parallelism |
| API style | Manual submission of tasks (`submit`, `map`) | Lazy computation through familiar APIs (pandas-like, NumPy-like) |
| Task graph | No built-in task graph | Builds a DAG of tasks automatically |
| Scheduler | Built in: thread, process | Several: threaded, process, distributed cluster |
| I/O against CPU suitability | Best for I/O-bound (threads), CPU-bound (processes) | Great for CPU-bound, data-parallel workloads |
| Data awareness | Not aware of data structures | Understands partitions, chunks and distributed memory |
| Progress monitoring | Manual (you write logs) | Built-in dashboard with task-level visualisation |
| Scalability | Local machine only | Laptops up to multi-node clusters and clouds |
| Failure recovery | Minimal; exceptions returned per task | Built-in retry and fault tolerance in the distributed scheduler |
| Integration | Works with plain Python functions | Integrates with NumPy, pandas, scikit-learn, XGBoost |
| Real-time task control | Through `Future` objects | Through `dask.distributed` futures |

- Walking down the table in order:
  - **Abstraction.** In Dask you do not write low-level execution functions. You give it arrays, dataframes and bags, and those high-level collections are what it works on.
  - **Use case.** In Dask you always target something parallel, and distributed data pipelines and analytics. In plain Python you mostly want parallel execution of Python functions.
  - **Parallelism type.** Dask supports both data parallelism (the cleaning of the data) and task parallelism (the execution), natively.
  - **Task graph and scheduler.** The task graph and the scheduler are built in, and the scheduler already supports distributed clusters, threads and processes.
  - **Data awareness and scalability.** These are focused on distributed computing: multi-node clusters, and the cloud if you want to scale there.
  - **Integration.** Native integration with NumPy, pandas, scikit-learn and more, with a GPU option as well.
  - **Dashboard.** You also get the dashboard, where you can look at the retries and failed tasks and understand what is happening in the scheduler or running across your cluster.
- This makes Dask the go-to tool for anything where you want to work on a large amount of data in parallel.
- Summary: `concurrent.futures` is a Python tool that parallelises a function call. Dask is a platform that parallelises your entire data pipeline end to end.
- All of that is handled on its own, without you working out the assignment, the scheduling, the data locality or the dashboard by hand.

## Questions from the audience

### How does Dask differ from PySpark?

- Dask is a library. PySpark is based on Apache Spark, which is also a distributed computing engine.
- The difference is mainly that Dask is for Python, while PySpark is the Python route into a system built on Scala or Java.

:::note Correction
- PySpark is the Python interface to Apache Spark.
- Spark itself is mainly written in Scala, and Dask is written in Python.
- The Dask documentation (read on 1 December 2026) lists further differences: Dask DataFrames reuse the pandas API, while Spark DataFrames have their own API, a large SQL subset and a query optimiser.
- Spark uses a Map-Shuffle-Reduce model that optimises uniform jobs well.
- Dask schedules generic tasks, which is more flexible for custom algorithms but lacks those high-level optimisations.
- Both run on one machine or on clusters of about a thousand nodes.
:::

### Does building the graph cost time?

- There is a small latency for creating the graph. It is insignificant compared with what you gain from parallel compute.
- Some computing is needed to make the graph. The difference is that the graph is made before you submit the work, so everything is pre-calculated before the actual execution.
- The latency sits before the submission. If you compare only the actual computation time, it is significantly lower thanks to the parallelism.

**Worked example.** Take the 40 by 40 chunk case from the earlier measurement: 73,364 tasks.

1. Building the graph: 0.0290 s.
2. Running it: 2.9232 s.
3. Build is $0.0290 / 2.9232 \approx 1\%$ of the run.

- In words: building the plan is cheap.
- What can hurt is the number of tasks that must then be run, as the chunk-size table showed.
- For a tiny job such as 10,000 rows the fixed costs are all of it, and Dask was 118 times slower than pandas.

## The task graph comes before execution

- In the execution model: you have a set of collections, and you create the task graph first. Only then do you hand it to a scheduler for execution.
- The task graph is created before it is executed. That is where lazy computation comes in.
- Because of this, you can inspect the graph for bottlenecks, unnecessary data transfer or loops you do not want, before you call the scheduler to execute it.
- For a complex pipeline, you can render a simple view of the different dependencies. That is how you optimise and plan before you execute.
- Without the Graphviz program, you can still read the graph: the block earlier printed each task and what it waits for with `get_dependencies`. The next chapter shows `.visualize()` drawing it.

## Common mistakes

- **Expecting work to start when you write the line.**
  - Why it feels right: in normal Python, the line runs when you write it.
  - Do instead: remember that lazy code does nothing until `.compute()`. Check with a counter, as in the first block.
- **Choosing partitions or chunks by feel.**
  - Why it feels right: smaller pieces look more parallel.
  - Do instead: size them near 100 MB to 1 GB. The 40 by 40 chunks made a 128 MB array far slower than NumPy.
- **Using Dask on small data.**
  - Why it feels right: Dask is the scalable tool.
  - Do instead: stay with pandas or NumPy when the whole job takes milliseconds. Dask was 118 times slower on 10,000 rows.
- **Using the thread scheduler for Python computation.**
  - Why it feels right: threads are the default and they are cheap.
  - Do instead: use processes, or a distributed cluster with processes, and check the number of worker processes that ran.
- **Assuming stealing and priority fix everything.**
  - Why it feels right: they are automatic.
  - Do instead: look at the dashboard. An uneven split of 3 and 5 tasks cost a whole extra round in one run.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are added for practice.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What does Dask do when you write <code>y = f(x)</code> on a Dask collection, and when does the work happen?</summary>

- It records a task in a graph and returns a handle. No work happens.
- The work happens when you call `.compute()` (or `.persist()`), when the scheduler runs the graph.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the three roles in distributed Dask and what each does.</summary>

- Client: your code. It submits work and retrieves results.
- Scheduler: coordinator. It receives the task graph, decides which tasks can run in parallel, assigns them to workers and tracks completion.
- Worker: runs the tasks (a thread, process or machine) and holds the results.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A graph has tasks P=2, Q=2, R=3, S=1. P and Q feed R, and R feeds S. Compute total work, critical path and the best speedup.</summary>

- Total work: $2 + 2 + 3 + 1 = 8$.
- Critical path: P (or Q) then R then S: $2 + 3 + 1 = 6$.
- Best speedup: $8/6 \approx 1.33$. Two workers reach it, because P and Q run side by side.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the measurement, 3, 4 and 8 workers all took about 1.1 s on the 8-task graph. Why does adding workers stop helping?</summary>

- The chain B, D, F, H costs 11 units, 1.1 s. Each task in it needs the one before it, so it cannot be split across workers.
- Total work over critical path is 1.636, so no worker count can beat that.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A 64 GB array is cut into chunks of 16 MB. How many chunks, and is that a good size?</summary>

- $64{,}000 / 16 = 4{,}000$ chunks (using 1 GB as 1,000 MB).
- That is small next to the 100 MB to 1 GB rule of thumb. At 200 microseconds to 1 ms of overhead per task, 4,000 tasks cost at most about 4 s, which is acceptable, but bigger chunks of about 100 MB would cut the task count by six times.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> When would you choose a bag over a dataframe, and delayed over a bag?</summary>

- Bag: the records are irregular (JSON lines, logs, raw text) and need parsing and cleaning first. You can convert to a dataframe afterwards.
- Delayed: the job is arbitrary Python (custom function, loop, pipeline) that fits no collection, and you want independent calls to run in parallel.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A future-based job must submit task C only if task A returned a value above 10, and skip it otherwise. Why are futures the right tool, and why not delayed?</summary>

- A future's result can be read with `result()` while the program runs, so the program can choose what to submit next.
- Delayed builds the whole graph before running anything, so a decision that depends on a result cannot be written into it.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> A task needs a 1 GB partition held by worker 1. Over a 125 MB per second network, compute locality's saving if the task takes 2 s. When does work stealing still move it?</summary>

- Copying takes $1000/125 = 8$ s, so running elsewhere costs $8 + 2 = 10$ s and running on worker 1 costs 2 s. Locality saves 8 s.
- Stealing moves a task only when the wait on the busy worker is longer than the cost of moving. If worker 1's queue is more than about 8 s long, a steal can pay off.

</details>

## Go deeper

- Dask documentation: `https://docs.dask.org`. Best practices page for chunk sizes and per-task overhead; the page comparing Dask with Spark.
- Distributed scheduler documentation: `https://distributed.dask.org`, including the work-stealing page.
- The Dask tutorial notebooks in the webinar's code package: `00_overview.ipynb` to `05_futures.ipynb`.
- Course chapters: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism) for makespan and greedy scheduling, and [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model) for why tiny tasks lose.

## Check yourself

- I can explain lazy evaluation and the two steps, describe and execute.
- I can compute total work, critical path and best speedup for a small graph.
- I can name the client, scheduler and workers and what each does.
- I can cut an array or dataframe into chunks of a sensible size and say what goes wrong with chunks that are too small or too large.
- I can choose between array, dataframe, bag, delayed and futures for a job.
- I can say what data locality, work stealing and priority do, and read the effect in a measurement.
- I can say when Dask is the wrong tool.

## Where to go next

- Next chapter: [Live demonstration: delayed, dataframe and array](/docs/bits/ml-system-optimization/webinar/web1/demo-collections), which starts with the limitations of Dask and then runs the tutorial notebooks.
- Related: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism) for the scheduling ideas behind the scheduler.
