---
id: bits-mlso-web1-cheatsheet
title: "Cheatsheet: concurrency and Dask"
sidebar_label: "Webinar 1 · Cheatsheet"
sidebar_position: 99
slug: /bits/ml-system-optimization/webinar/web1/cheatsheet
description: "One-page definitions, rules and decision guides for Webinar 1 on concurrency, the GIL, concurrent.futures and Dask, with 28 quick questions and answers."
tags: [bits, ml-system-optimization, webinar]
---

**In one line.** Every idea of Webinar 1 on one page: when to use threads, processes or Dask, how Dask plans and runs work, and how it fails and recovers.

:::note Source and status
- Summarises Webinar 1 of ML System Optimization (S1-26_AIMLCZG516), held on 26 November 2026, and its 26-slide deck.
- Timings quoted come from runs on one Apple M3 Pro laptop (12 logical cores) with Python 3.12.4 and Dask 2026.11.0. They are examples, not promises.
- The webinar had no quiz. The questions below are added for this site.
:::

## Formulas and definitions

| Topic | Rule or formula | In words |
| --- | --- | --- |
| Speedup, efficiency | $S = T_1 / T_N$, $E = S / N$ | How many times faster; share of workers kept busy |
| Concurrency | Many tasks in progress, taking turns | One chef minding three dishes |
| Parallelism | Many tasks running at the same instant | Three chefs, three stoves |
| GIL | One thread runs Python bytecode at a time | Threads do not speed up computing; they overlap waiting |
| Thread pool | `ThreadPoolExecutor`: shared memory, GIL applies | For I/O-bound work |
| Process pool | `ProcessPoolExecutor`: own interpreter per worker, data is copied | For CPU-bound work; start-up and copy costs |
| Future | A placeholder for a result that will arrive | `future.result()` waits for it |
| Work, span | Work = sum of task costs; span = longest dependent chain | Critical path |
| Best speedup | $S_{\max} = \text{work}/\text{span}$ | 18/11 = 1.64 for the 8-task graph |
| Makespan | Finish time on a given pool | 18 on 1 worker, 11 on 2 or more |
| Lazy evaluation | Build the task graph first, run on `compute` | Like a query planner |
| Chunk size | Aim for chunks big enough to hide handling and many enough to fill cores | About 100 MB to 1 GB per partition |
| Wall time | Elapsed clock time | Not the same as CPU time |
| Grid search fits | candidates $\times$ folds | $6 \times 3 = 18$ |
| Robust scaling | $(x - \text{median})/(Q_3 - Q_1)$ | Outliers do not squash the rest |

## Three decision guides

```mermaid
flowchart TD
  S["A task to speed up"] --> Q{"Mostly waiting<br/>or mostly computing?"}
  Q -->|waiting: network, disk| T["Threads or coroutines"]
  Q -->|computing in pure Python| P["Processes"]
  Q -->|data too big for one<br/>machine or needs dashboard| D["Dask"]
  T --> A["Coroutines for thousands<br/>of waiting tasks"]
```

**Diagram.** Match the tool to where the time goes.

```mermaid
flowchart LR
  C["Client<br/>your code"] --> S["Scheduler<br/>plans, assigns, tracks"]
  S --> W1["Worker 1"]
  S --> W2["Worker 2"]
  S --> W3["Worker 3"]
  S --> DB["Dashboard<br/>live view"]
```

**Diagram.** The three roles of a Dask cluster, and the dashboard that watches them.

```mermaid
flowchart LR
  W["Write code"] --> G["Task graph<br/>nothing runs"]
  G --> I["Inspect with visualize"]
  I --> R["compute or persist<br/>the scheduler runs it"]
  R --> V["Result"]
```

**Diagram.** Lazy evaluation in three moves: describe, inspect, run.

## Quick questions

<details>
<summary><strong>Q1.</strong> Why does parallelism matter?</summary>

- A plain script uses one core and leaves the others idle (8 or 16 on a laptop, 32 or 64 on a cloud machine).
- Real ML data sets run to gigabytes or terabytes, so sequential work is slow and does not scale.
- Long jobs freeze whatever else waits on them.
- Cloud cost is by the hour, so shorter runs save money.
- Parallelism belongs in the design from the start.

</details>

<details>
<summary><strong>Q2.</strong> How do concurrency and parallelism differ?</summary>

- Concurrency: many tasks progress by taking turns, often on one core.
- Parallelism: tasks run at the same instant on several cores.
- One chef switching between three dishes is concurrency. Three chefs with three stoves is parallelism.

</details>

<details>
<summary><strong>Q3.</strong> What is the GIL and what does it change?</summary>

- The Global Interpreter Lock lets one thread run Python bytecode at a time.
- 8 threads doing computation run one at a time, so there is no speedup.
- Threads still help when the code waits, because waiting does not hold the lock.

</details>

<details>
<summary><strong>Q4.</strong> Thread pool or process pool?</summary>

- Thread pool for I/O-bound work: network calls, database calls, file reads.
- Process pool for CPU-bound work: pure computation such as checking primes.
- The API is the same, so you can often swap them.

</details>

<details>
<summary><strong>Q5.</strong> When is a process pool slower than a plain loop?</summary>

- When tasks are small and fast.
- Starting processes and copying data between them costs more than the work.
- Long-running tasks show the gain.

</details>

<details>
<summary><strong>Q6.</strong> What does `as_completed` return?</summary>

- Futures in the order they finish, not the order you submitted them.
- Wrap `future.result()` in `try` and `except` to handle a task that raised an error.

</details>

<details>
<summary><strong>Q7.</strong> Name the limits of `concurrent.futures`.</summary>

- One machine only: 8 cores means 8 cores.
- No awareness of your data: you split, distribute and reassemble yourself.
- No built-in monitoring: you cannot see which thread failed.
- It does not scale to thousands of tasks across resources or machines.

</details>

<details>
<summary><strong>Q8.</strong> Which model for thousands of waiting tasks?</summary>

- Coroutines (`async` and `await`): the runtime manages large numbers of them more easily than threads.
- Threads are the choice for modest numbers of waiting tasks.

</details>

<details>
<summary><strong>Q9.</strong> What is Dask?</summary>

- A Python-native parallel computing library.
- It works with NumPy, pandas and scikit-learn, and handles the parallel part.
- It runs on all cores of one machine or on a cluster, and supports GPU work.

</details>

<details>
<summary><strong>Q10.</strong> What is lazy evaluation in Dask?</summary>

- Writing Dask code runs nothing. Dask builds a task graph of operations with their dependencies.
- The graph is the execution plan, and the scheduler runs it on `compute`.
- It resembles an SQL query planner picking a strategy before running the query.

</details>

<details>
<summary><strong>Q11.</strong> What are the client, scheduler and workers?</summary>

- Client: your code, which submits work and gets results.
- Scheduler: receives the graph, decides what can run in parallel, assigns tasks and tracks completion.
- Workers: do the computing, as threads, processes or separate machines.

</details>

<details>
<summary><strong>Q12.</strong> What does the dashboard show?</summary>

- Which worker runs which task, and how far along it is.
- Memory and CPU use per worker, updated live.
- Task states: waiting, queued, processing, in memory, erred.
- It is the first place to look when a job is slow or seems stuck.

</details>

<details>
<summary><strong>Q13.</strong> What are a Dask array and a Dask dataframe?</summary>

- A Dask array is NumPy cut into chunks. A Dask dataframe is pandas cut into partitions.
- Operations run on each piece in parallel.
- The code looks almost the same as NumPy and pandas.

</details>

<details>
<summary><strong>Q14.</strong> How big should a partition be?</summary>

- About 100 MB to 1 GB each.
- Too small: scheduling overhead dominates.
- Too big: a worker can run out of memory, and a piece larger than its memory fails.

</details>

<details>
<summary><strong>Q15.</strong> What is a Dask bag for?</summary>

- Messy, semi-structured data: JSON, logs, raw text, nested records.
- It is a parallel multiset with `map`, `filter`, `fold` and `groupby`.
- It is used for cleaning data before turning it into a dataframe.

</details>

<details>
<summary><strong>Q16.</strong> What is `dask.delayed` for?</summary>

- Code that fits no collection: arbitrary functions, custom pipelines, loops with dependencies.
- Nothing runs until `compute`.
- Independent calls are parallelised automatically.
- Put a slow serial step in it so it runs once, at the end.

</details>

<details>
<summary><strong>Q17.</strong> How do futures differ from delayed?</summary>

- Futures start running at once on a distributed cluster. Delayed waits for `compute`.
- They need a `Client`.
- `result()` waits for the answer, `wait()` waits without fetching, `cancel()` stops a task, and `fire_and_forget()` sends a task without tracking it.
- Use them when new work depends on earlier results.

</details>

<details>
<summary><strong>Q18.</strong> What do data locality, work stealing and priority do?</summary>

- Locality: send a task to the worker that already holds the data, so nothing is downloaded.
- Work stealing: idle workers take tasks from an overworked one.
- Priority: first in, first out by default, and an urgent task can be promoted.

</details>

<details>
<summary><strong>Q19.</strong> Dask or `concurrent.futures`?</summary>

- `concurrent.futures` parallelises a function call. Dask parallelises a whole data pipeline.
- Dask adds a task graph, several schedulers, data awareness, a dashboard, retries and cluster scaling.
- Use `concurrent.futures` for small, simple jobs and Dask for large-scale work. Hybrid pipelines combine both.

</details>

<details>
<summary><strong>Q20.</strong> How does Dask differ from PySpark?</summary>

- Dask is a Python library that reuses the pandas and NumPy APIs.
- PySpark is the Python route into Spark, a distributed engine built on Scala and Java.

</details>

<details>
<summary><strong>Q21.</strong> Does building the graph cost time?</summary>

- A little, about 1.5 ms for a small graph in the measurement.
- It is small next to the saving from parallel work.
- The cost to watch is the number of tasks, not the build.

</details>

<details>
<summary><strong>Q22.</strong> When does Dask not pay off?</summary>

- Small data: pandas took 0.0002 s against Dask's 0.0086 s on 1,000 rows. Dask was ahead by 5 million rows.
- Real-time, low-latency or event-driven work: one task round trip cost about 10 ms.
- Also: subset APIs, harder debugging, a learning curve, memory planning, some library incompatibility.

</details>

<details>
<summary><strong>Q23.</strong> How do you choose a scheduler?</summary>

- Pass `scheduler="threads"`, `"processes"` or `"synchronous"` to `compute`, or use a distributed `Client`.
- By default arrays, dataframes and delayed use threads, and bags use processes. An open client takes over.
- Threads for waiting and for NumPy and pandas. Processes for pure Python computing.
- Check that all your workers actually ran.

</details>

<details>
<summary><strong>Q24.</strong> What did the dataframe demonstration show about reading?</summary>

- `read_csv` reads only the start of the files to learn columns and types.
- The data loads at `compute`, `len` and similar.
- Types guessed from the start can be wrong later. Give `dtype` for such columns.
- Each `compute` reads the files again unless you `persist`.

</details>

<details>
<summary><strong>Q25.</strong> What do `visualize` and `compute` do?</summary>

- `visualize` draws the task graph so you can spot waste before running.
- `compute` runs it and returns real data.
- Wall time is the elapsed time, and the dashboard link shows the run.

</details>

<details>
<summary><strong>Q26.</strong> What does a failed or lost task cost?</summary>

- A failed future can be retried by hand or with `retries=n`. Each retry reruns the whole task.
- If a worker dies, its tasks are run again on another worker, so answers survive but time is lost.
- Use `pure=False` for functions whose output is not fixed by their arguments.

</details>

<details>
<summary><strong>Q27.</strong> What does Dask-ML provide?</summary>

- Scikit-learn style tools that run across partitions: `RobustScaler`, `MinMaxScaler`, one-hot encoding, k-fold, `SimpleImputer`.
- Tuning: grid search, random search, incremental search and Hyperband.
- Wrappers: scikit-learn via joblib, XGBoost, PyTorch through Skorch, and Keras or TensorFlow through scikit-learn's wrapper.
- Check approximations: quartiles on a multi-chunk array differed from scikit-learn.

</details>

<details>
<summary><strong>Q28.</strong> What are the take-aways of the webinar?</summary>

- Use `concurrent.futures` for small, simple jobs.
- Use Dask for large-scale distributed work.
- Combine both in hybrid pipelines.
- Dask-ML extends the same scaling model to scikit-learn, XGBoost and PyTorch pipelines.
- Experiment with schedulers, chunk sizes, partitions and workers, and watch the dashboard.

</details>

## Where to go next

- Start of the webinar: [Concurrency, threads, processes and the GIL](/docs/bits/ml-system-optimization/webinar/web1/concurrency).
- Dask concepts: [Dask: lazy evaluation, collections and schedulers](/docs/bits/ml-system-optimization/webinar/web1/dask-concepts).
- Demonstrations: [Limits and live demo](/docs/bits/ml-system-optimization/webinar/web1/demo-collections) and [Futures and Dask-ML](/docs/bits/ml-system-optimization/webinar/web1/distributed-futures).
- Course map: [Webinars overview](/docs/bits/ml-system-optimization/webinar/overview).
