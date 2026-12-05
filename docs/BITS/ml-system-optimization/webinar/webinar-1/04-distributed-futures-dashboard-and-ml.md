---
id: bits-mlso-web1-distributed-futures
title: "Concurrency and Dask, part 4: arrays, delayed, local clusters, futures and Dask-ML"
sidebar_label: "Webinar 1 · Futures and Dask-ML"
sidebar_position: 5
slug: /bits/ml-system-optimization/webinar/web1/distributed-futures
description: "The second half of the live demonstration and the close of the webinar: array chunks against NumPy, wall time, delayed work at the end, a local cluster, futures with retries, a killed worker, and how Dask-ML scales scikit-learn code."
tags: [bits, ml-system-optimization, webinar]
---

**In one line.** Chunk size decides whether a Dask array beats NumPy, delayed keeps the serial tail at the end, a local cluster and futures give real-time control with retries, and Dask-ML moves scikit-learn work onto the same machinery.

:::note Source and status
- Webinar 1 of ML System Optimization (S1-26_AIMLCZG516), held on 26 November 2026, with its 26-slide deck `Webinar_1_concurrency_dask.pptx`.
- This chapter follows the webinar from the array notebook to the closing resources. The previous chapter covers the limitations and the dataframe part of the demonstration.
- The notebooks used belong to the Dask tutorial (3-clause BSD licence, Anaconda Inc.). The blocks here use synthetic data with fixed seeds.
- Every block was run with Python 3.12.4, Dask 2026.11.0, distributed 2026.11.0 and dask-ml 2025.1.0 on one Apple M3 Pro laptop (12 logical cores). Other jobs shared the machine, so timings are from one run.
- One row of the array table gave a different speedup (1.0 times instead of 2.6) in an earlier run on a busier machine. Trust the pattern, not the digits.
- Not run: XGBoost, PyTorch with Skorch, and Keras. Their slide content is written out but its code was not executed.
- The webinar had no quiz. The practice questions at the end are added for this site.
:::

:::tip Before you start
- You should know the client, scheduler and workers: see [Dask: lazy evaluation, collections and schedulers](/docs/bits/ml-system-optimization/webinar/web1/dask-concepts).
- You should know the lazy dataframe and the dashboard: see [Limits of Dask and the first live demonstration](/docs/bits/ml-system-optimization/webinar/web1/demo-collections).
- Reading time: about 50 minutes, plus 6 minutes to run the code.
- After this chapter you can:
  - choose a chunk size and predict the shape of the timing curve;
  - keep a serial step at the end of a delayed pipeline;
  - use futures with retries, and say what happens when a worker dies;
  - say what Dask-ML replaces in a scikit-learn workflow, and where it is approximate.
:::

## In 30 seconds

- Everyday example: counting votes. Splitting the ballots into piles of 500 for 12 helpers is fast. 10,000 piles of 3 ballots drown the helpers in hand-overs.
- Analogy: a loading dock. Too few big crates leave trucks idle, too many tiny crates keep the forklift busy.
- Futures start work at once and hand back a placeholder. Delayed waits for `compute`.
- A failed task can be retried, and a dead worker's tasks are run again elsewhere.
- Dask-ML keeps scikit-learn's style (fit, transform, grid search) but spreads the work over partitions and workers.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Chunk | One NumPy piece of a Dask array | 2,500 by 2,500 numbers = 50 MB |
| `visualize` | Draws the task graph | Needs the Graphviz program |
| Wall time | Elapsed clock time, start to end | 3.10 s |
| CPU time | Time the processor spent computing | 0 s while sleeping |
| Local cluster | Scheduler and workers started on your own machine | `LocalCluster(n_workers=2)` |
| Future | A placeholder for a result being computed | `client.submit(f, 1)` |
| Retry | Run a failed task again | `retries=3` |
| Dask-ML | Dask's scikit-learn style tools | `RobustScaler`, `GridSearchCV` |
| Grid search | Try every combination of settings | 2 by 3 = 6 candidates |
| Imputation | Fill missing values | Mean 10.5 for a gap |

## The array notebook: one pattern for every collection

- The array notebook imports Dask array, does an operation on the data, uses a client that is already set up, and ends with two choices.
- You can visualise the task graph, or you can run `compute` to get the final value.
- The same pattern holds in every notebook, because the operations look alike.

```mermaid
flowchart LR
  I["1. Import<br/>dask.array"] --> O["2. Operate<br/>on the array"]
  O --> C["3. Client<br/>already set up"]
  C --> V["4a. visualize()<br/>see the graph"]
  C --> R["4b. compute()<br/>get the value"]
```

**Diagram.** The four steps shared by the array, dataframe and delayed notebooks.

- The graph viewer can use an engine called Cytoscape. It gives an interactive graph that you can zoom into.
- There is a lot of scope in the individual options. `compute` accepts different schedulers, and `visualize` accepts different engines.
- Each engine has its own look, so choose the one you prefer.

## NumPy against Dask array

- Take the same operation done two ways: with NumPy, and with a Dask array.
- A simple example is a NumPy array with a mean along an axis.
- In the notebook the NumPy run took about 45 seconds of CPU and wall time. The Dask array run took about 15 seconds.
- So the total time falls, and the number of sequential iterations also falls, because most of them run in parallel.
- That is why the run time is shorter and the efficiency higher.
- This holds for the specific data at one chunk size. You can improve it further by changing the chunks, the scheduler or the data, and then find the best setting for your use case.

**Worked example.** A 20,000 by 20,000 array of 8-byte numbers.

1. Size: $20{,}000 \times 20{,}000 \times 8 = 3.2$ GB.
2. With chunks of 2,500 by 2,500: $(20{,}000/2{,}500)^2 = 8 \times 8 = 64$ chunks of $2{,}500 \times 2{,}500 \times 8 = 50$ MB.
3. The mean along axis 0 needs one column-sum per chunk, then adds the sums of the chunks above each other and divides by 20,000.
4. On 12 cores, 64 chunks run in about $64/12 \approx 5.3$ rounds. 16 chunks of 200 MB run in 2 rounds, but the second round has only 4 chunks.
5. With 10,000 chunks of 0.3 MB each, the work per chunk is tiny and the bookkeeping per chunk dominates.

- In words: speedup comes from many chunks, up to the core count, as long as each chunk has enough work to hide its handling.

```mermaid
flowchart TD
  A["20,000 x 20,000 array<br/>3.2 GB"] --> B["Cut into 64 chunks<br/>50 MB each"]
  B --> C1["column sums<br/>of chunk 1"]
  B --> C2["column sums<br/>of chunk 2"]
  B --> C3["... 64 tasks"]
  C1 --> D["add the sums<br/>divide by 20,000"]
  C2 --> D
  C3 --> D
```

**Diagram.** A blocked mean: one task per chunk, then a short combine step.

#### Code you can run: chunk size against NumPy

- The block makes the array in NumPy and in Dask, takes the mean along axis 0, and varies the chunk size.

```python
import time

import dask.array as da
import numpy as np

SIDE = 20_000


def numpy_version():
    rng = np.random.default_rng(5)
    t0 = time.perf_counter()
    x = rng.normal(10, 0.1, size=(SIDE, SIDE))
    made = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = x.mean(axis=0)
    return result, made, time.perf_counter() - t0


def dask_version(chunk):
    x = da.random.normal(10, 0.1, size=(SIDE, SIDE), chunks=(chunk, chunk))
    return x.mean(axis=0).compute(scheduler="threads")


if __name__ == "__main__":
    print("array: %.1f GB of float64" % (SIDE * SIDE * 8 / 1e9))
    reference, made, averaged = numpy_version()
    t_np = made + averaged
    print("NumPy: make the numbers %.2f s + mean %.2f s = %.2f s" % (made, averaged, t_np))
    for chunk in (5_000, 2_500, 1_000, 200):
        t0 = time.perf_counter()
        got = dask_version(chunk)
        t_da = time.perf_counter() - t0
        blocks = (SIDE // chunk) ** 2
        print("chunks %5d x %-5d blocks %5d  one chunk %6.1f MB  %.2f s  speedup %.1fx  mean %.4f" % (
            chunk, chunk, blocks, chunk * chunk * 8 / 1e6, t_da, t_np / t_da, got.mean()))
```

**Reading the output.**

```text
array: 3.2 GB of float64
NumPy: make the numbers 2.38 s + mean 0.72 s = 3.10 s
chunks  5000 x 5000  blocks    16  one chunk  200.0 MB  1.19 s  speedup 2.6x  mean 10.0000
chunks  2500 x 2500  blocks    64  one chunk   50.0 MB  0.89 s  speedup 3.5x  mean 10.0000
chunks  1000 x 1000  blocks   400  one chunk    8.0 MB  0.87 s  speedup 3.6x  mean 10.0000
chunks   200 x 200   blocks 10000  one chunk    0.3 MB  3.91 s  speedup 0.8x  mean 10.0000
```

- NumPy needs 2.38 s to make the numbers and 0.72 s to average them, 3.10 s in all. Most of the time is making the random numbers.
- Chunks of 2,500 and 1,000 give 0.89 s and 0.87 s: speedups of 3.5 and 3.6.
- Chunks of 5,000 (16 chunks) give 2.6 times. Fewer chunks than a few rounds of cores leave cores idle at the end.
- Chunks of 200 (10,000 chunks of 0.3 MB) take 3.91 s, 0.8 times: slower than NumPy.
- The webinar's 45 s against 15 s is a 3 times gain. This machine reaches 3.6 times at best. Different data size and cores explain the gap.
- Dask also made the random numbers in parallel, which is where most of the gain comes from. The mean alone is only 0.72 s of the NumPy total, so it cannot give a large gain by itself.

**Line by line.**

- `da.random.normal(..., chunks=(c, c))` makes each chunk independently, so generation is parallel too.
- `.mean(axis=0).compute(scheduler="threads")` runs one task per chunk on a thread pool. NumPy releases the GIL while it works.
- `got.mean()` is printed to show every run gives the same answer, 10.0000.

:::note Added for this site
- The Dask array documentation (read 1 December 2026) says chunks below about 100 MB are rarely seen, and warns that chunks that are too small cause lots of overhead.
- On this laptop 8 MB to 50 MB chunks did best. The advice is a guide, not a law: measure.
:::

## Wall time

- Wall time is the actual execution time: how long a task took from start to end.
- It is also called wall-clock time, the time on a clock on the wall.
- It differs from CPU time, which counts only the time the processor computed.

#### Code you can run: wall time against CPU time

- The block times a sleep, a busy loop, four sleeps in four threads and four busy loops in four threads.

```python
import time
from concurrent.futures import ThreadPoolExecutor


def busy(n):
    total = 0
    for i in range(n):
        total += i * i
    return total


def waiting(seconds):
    time.sleep(seconds)


def measure(label, fn):
    wall0, cpu0 = time.perf_counter(), time.process_time()
    fn()
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    print("%-28s wall %.2f s   cpu %.2f s" % (label, wall, cpu))


measure("sleep 1 s (waiting)", lambda: waiting(1.0))
measure("busy loop (computing)", lambda: busy(8_000_000))
with ThreadPoolExecutor(4) as pool:
    measure("4 sleeps in 4 threads", lambda: list(pool.map(waiting, [1.0] * 4)))
    measure("4 busy loops in 4 threads", lambda: list(pool.map(busy, [8_000_000] * 4)))
```

**Reading the output.**

```text
sleep 1 s (waiting)          wall 1.01 s   cpu 0.00 s
busy loop (computing)        wall 0.26 s   cpu 0.26 s
4 sleeps in 4 threads        wall 1.01 s   cpu 0.00 s
4 busy loops in 4 threads    wall 1.08 s   cpu 1.07 s
```

- Sleeping 1 s takes 1.01 s of wall time and 0.00 s of CPU time. Waiting costs no CPU.
- A busy loop takes 0.26 s wall and 0.26 s CPU.
- Four sleeps in four threads still take 1.01 s of wall time, so waiting overlaps.
- Four busy loops in four threads take 1.08 s wall and 1.07 s CPU: the GIL ran them one after another, so there was no overlap.

**Line by line.**

- `time.perf_counter()` is a wall clock. `time.process_time()` counts CPU time of the whole process, all threads together.

## Delayed: the serial step goes at the end

- Sometimes an item does not fit the automatic parallel collections. You can delay it and run it later.
- The parallel work happens first. Whatever was delayed happens at the end.
- This is how a non-parallel operation can be done once at the end of the parallel work.
- Doing the non-parallel task over and over, step by step, is significantly less efficient than doing it once on the whole parallelised result.
- The notebook compares the execution times and the graphs of both versions.

**Worked example.** Eight items. Each needs a 0.25 s clean-up. One report step takes 0.4 s once.

1. One after another: $8 \times 0.25 + 0.4 = 2.4$ s.
2. Delayed, with 8 workers: the 8 clean-ups overlap (0.25 s), then the report (0.4 s): 0.65 s.
3. Speedup: $2.4/0.65 = 3.69$.
4. With endless workers the time cannot go under 0.65 s, because clean then report is a chain.

$$S \le \frac{\text{work}}{\text{critical path}} = \frac{2.4}{0.25 + 0.4} = 3.69$$

- In words: the 0.4 s report is the serial part, and it is what Amdahl's law warns about.
- The notebook's small example works the same way. Two 1 s increments can overlap, and the 1 s addition needs both, so 3 s becomes 2 s and not 1 s.

```mermaid
flowchart LR
  C0["clean 0"] --> R["report<br/>0.4 s, runs once"]
  C1["clean 1"] --> R
  C2["clean 2"] --> R
  C7["clean 7"] --> R
  R --> O["result"]
```

**Diagram.** Eight clean-ups run side by side. One report waits for all of them.

#### Code you can run: parallel work first, serial tail last

- The block runs the eight clean-ups and the report one after another, then as a delayed graph.

```python
import time
from time import sleep

import dask
from dask import delayed

CLEAN, REPORT, ITEMS = 0.25, 0.4, 8


def clean(x):
    sleep(CLEAN)
    return x * 2


def report(values):
    sleep(REPORT)
    return sum(values)


t0 = time.perf_counter()
eager = report([clean(x) for x in range(ITEMS)])
t_eager = time.perf_counter() - t0
print("eager: result %d in %.2f s" % (eager, t_eager))

cleaned = [delayed(clean)(x) for x in range(ITEMS)]
final = delayed(report)(cleaned)
delayed(len)([1]).compute()
t0 = time.perf_counter()
lazy = final.compute()
t_lazy = time.perf_counter() - t0
print("delayed: result %d in %.2f s" % (lazy, t_lazy))

serial_work = ITEMS * CLEAN + REPORT
serial_part = REPORT
print("work %.2f s, serial tail %.2f s" % (serial_work, serial_part))
print("measured speedup %.2f, limit with endless workers %.2f, limit from the critical path %.2f" % (t_eager / t_lazy, serial_work / serial_part, serial_work / (CLEAN + REPORT)))
print("critical path of the graph: clean %.2f + report %.2f = %.2f s" % (CLEAN, REPORT, CLEAN + REPORT))
```

**Reading the output.**

```text
eager: result 56 in 2.43 s
delayed: result 56 in 0.66 s
work 2.40 s, serial tail 0.40 s
measured speedup 3.66, limit with endless workers 6.00, limit from the critical path 3.69
critical path of the graph: clean 0.25 + report 0.40 = 0.65 s
```

- The eager run takes 2.43 s and the delayed run takes 0.66 s. Same result, 56.
- The measured speedup is 3.66. The critical path allows 3.69.
- Counting only the report as serial gives a limit of $2.40/0.40 = 6.00$. It is out of reach, because clean then report is a chain of 0.65 s at best.
- A wrong run would show a speedup above 3.69.

**Line by line.**

- `delayed(report)(cleaned)` takes a list of delayed objects. Dask turns the list into inputs of the report task.
- `delayed(len)([1]).compute()` is a warm-up call, so first-call costs are not in the timing.

## A local cluster that mimics the cloud

- Suppose you want to see a distributed set-up but have no cloud virtual machine. You can mimic it with a local cluster.
- The client finds the local cluster, gets its information and builds the same structure of client, scheduler and workers on your own machine, so you can test it.
- The notebook creates a local cluster with the default configuration. It creates a local scheduler and workers, then loads the client for the code.
- The dashboard URL shows what is happening to that cluster: its tasks and workers.
- All of this is visible in a distributed system as well, not just a process-based one. A cluster on different virtual machines would show the same.
- Everything happens through a client. The fundamental idea of Dask is a client, a scheduler and a bunch of workers.

```mermaid
sequenceDiagram
  participant Client
  participant Scheduler
  participant W1 as Worker 1
  participant W2 as Worker 2
  Client->>Scheduler: submit task graph
  Scheduler->>W1: run task A
  Scheduler->>W2: run task B
  W1-->>Scheduler: result of A
  W2-->>Scheduler: result of B
  Scheduler-->>Client: final result
```

**Diagram.** The same three roles run on a laptop or on many machines.

- With no arguments, `LocalCluster()` starts one scheduler and as many workers as it finds cores and memory for.
- You can set the number of workers and threads yourself, and ask the cluster for its logs and its dashboard link.

:::note Added for this site
- The tutorial's `04_distributed` notebook also shows `SSHCluster`, which starts the scheduler on the first host and workers on the others, and `cluster.scale(n)` for clusters that can grow.
- It describes the scheduler listening on port 8786 by default, and a `Nanny` process that restarts a worker killed by the system.
:::

## Futures

- Futures are what you meet in `concurrent.futures`, but with real-time execution and the extra control of a distributed scheduler.
- The documentation and examples are linked in the notebook. You can try them and see what happens when you increase the workers, the partition size or the chunk sizes.
- Each choice gives a different output. You can leave the scheduling to Dask, which does it automatically, or override the settings.
- If you know a given way is best for a data operation, you can choose your own execution method for the pipeline.
- If you know your pipeline, your data, and what would be more efficient, you can set that configuration and tune it your way, by hand.
- The pieces to remember: the client, the workers, the scheduler, the `.visualize()` method and the `.result()` method. They give the submission side and the graph view.

```mermaid
stateDiagram-v2
  [*] --> pending: client.submit
  pending --> finished: result ready
  pending --> error: task raised
  pending --> cancelled: cancel
  error --> pending: retry
  finished --> [*]
```

**Diagram.** The states of one future. A failed one can go back to pending with a retry.

### A task that sometimes fails

:::note Added for this site
- The retries example comes from the futures notebook in the code package. It is not discussed in the recording.
:::

- Imagine a task that fails now and then: a malformed file, or a request that times out.
- With futures the cell returns even when some tasks failed. You inspect each future's status, and retry only the failed ones.
- A shorter way is to set `retries` when you submit or map.
- Set `pure=False` so Dask does not treat calls with equal arguments as one cached task.

**Worked example.** 8 inputs. Inputs 0, 3 and 6 fail on their first 2 attempts and then succeed.

1. Without retries: 3 futures end as errors and 5 finish.
2. A manual retry of input 0 runs it again: it fails on attempt 2, so the status is again an error.
3. A second manual retry is attempt 3 and succeeds, returning 1.
4. With `retries=3`, inputs 0, 3 and 6 run 3 times each (fail, fail, succeed). The other five run once.

- In words: retries trade extra runs for a clean result, and each rerun costs the task's full time again.

#### Code you can run: failed futures and retries

- The block makes inputs 0, 3 and 6 fail twice, shows the error states, retries by hand, then maps again with `retries=3`.

```python
import logging
import os
import tempfile

from dask.distributed import Client, LocalCluster, wait

FOLDER = tempfile.mkdtemp()


def flaky_inc(i, failures=2):
    path = os.path.join(FOLDER, f"attempts-{i}.txt")
    seen = len(open(path).read()) if os.path.exists(path) else 0
    open(path, "a").write("x")
    if i % 3 == 0 and seen < failures:
        raise ValueError(f"input {i} failed on attempt {seen + 1}")
    return i + 1


def attempts(i):
    path = os.path.join(FOLDER, f"attempts-{i}.txt")
    return len(open(path).read()) if os.path.exists(path) else 0


if __name__ == "__main__":
    cluster = LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None, silence_logs=logging.CRITICAL)
    client = Client(cluster)

    futures = client.map(flaky_inc, range(8), pure=False)
    client.gather(futures, errors="skip")
    print("statuses:", [f.status for f in futures])
    print("error of input 0:", repr(futures[0].exception()))

    futures[0].retry()
    wait(futures[0])
    print("after one manual retry:", futures[0].status, "-", futures[0].exception())
    futures[0].retry()
    wait(futures[0])
    print("after a second retry:", futures[0].status, "->", futures[0].result())

    for name in os.listdir(FOLDER):
        os.remove(os.path.join(FOLDER, name))
    safe = client.map(flaky_inc, range(8), retries=3, pure=False)
    total = client.submit(sum, safe)
    print("with retries=3: sum =", total.result(), "expected", sum(i + 1 for i in range(8)))
    print("attempts per input:", [attempts(i) for i in range(8)])
    client.close()
    cluster.close()
```

**Reading the output.**

```text
statuses: ['error', 'finished', 'finished', 'error', 'finished', 'finished', 'error', 'finished']
error of input 0: ValueError('input 0 failed on attempt 1')
after one manual retry: error - input 0 failed on attempt 2
after a second retry: finished -> 1
with retries=3: sum = 36 expected 36
attempts per input: [3, 1, 1, 3, 1, 1, 3, 1]
```

- Statuses show `error` for inputs 0, 3 and 6 and `finished` for the other five.
- The error of input 0 is `ValueError('input 0 failed on attempt 1')`.
- One retry fails again (attempt 2). The second retry finishes and returns 1.
- With `retries=3` the sum is 36, equal to the expected sum of $i+1$ for 0 to 7.
- The attempts are 3 for inputs 0, 3 and 6 and 1 for the others. The cost of a failure is the repeated runs.

**Line by line.**

- Files in a temporary folder count attempts per input, so the failures are the same every run.
- `client.gather(futures, errors="skip")` waits for all and skips failed ones instead of raising.
- `wait(futures[0])` is needed after `retry()` because a retry returns at once.
- `silence_logs=logging.CRITICAL` hides the worker's error messages.

### A worker that dies

:::note Added for this site
- This subsection and its block are added. They show the failure recovery named in the deck's comparison table.
:::

- Failure recovery is one of the points of the deck's comparison table: retry and fault tolerance in the distributed scheduler.
- If a worker process is killed, its running tasks are not lost. The scheduler runs them again elsewhere.

```mermaid
sequenceDiagram
  participant Client
  participant Scheduler
  participant W1 as Worker 1
  participant W2 as Worker 2
  Client->>Scheduler: 4 tasks of 2 s
  Scheduler->>W1: tasks 0 and 2
  Scheduler->>W2: tasks 1 and 3
  Note over W1: process killed at 0.7 s
  Scheduler->>W2: re-run lost tasks
  W2-->>Scheduler: results
  Scheduler-->>Client: all four results
```

**Diagram.** A lost worker costs time, not answers.

#### Code you can run: kill a worker mid-task

- The block starts 4 tasks of 2 s on 2 workers, kills one worker process at 0.7 s and gathers the results.

```python
import logging
import os
import signal
import time
from time import sleep

from dask.distributed import Client, LocalCluster


def slow_square(x):
    sleep(2.0)
    return x * x, os.getpid()


if __name__ == "__main__":
    cluster = LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None, silence_logs=logging.CRITICAL)
    client = Client(cluster)
    before = set(client.run(os.getpid).values())
    print("worker processes before:", len(before))

    t0 = time.perf_counter()
    futures = client.map(slow_square, range(4), pure=False)
    sleep(0.7)
    victim = sorted(before)[0]
    os.kill(victim, signal.SIGKILL)
    print("killed one worker process after 0.7 s")

    results = client.gather(futures)
    elapsed = time.perf_counter() - t0
    print("squares:", [r[0] for r in results], "after %.1f s" % elapsed)
    print("killed pid appears among the finishing processes:", victim in {r[1] for r in results})
    alive = set(client.run(os.getpid).values())
    print("worker processes now:", len(alive), "- the killed one was replaced:", victim not in alive and len(alive) == 2)
    client.close()
    cluster.close()
```

**Reading the output.**

```text
worker processes before: 2
killed one worker process after 0.7 s
squares: [0, 1, 4, 9] after 5.3 s
killed pid appears among the finishing processes: False
worker processes now: 2 - the killed one was replaced: True
```

- Two worker processes existed before. One was killed.
- All four squares came back: 0, 1, 4, 9.
- The run took 5.3 s. Without the kill, 4 tasks of 2 s on 2 workers need about 4 s.
- The killed process id is not among those that finished the work, and two workers exist again afterwards.
- A wrong run would return fewer than four results or hang.

**Line by line.**

- `client.run(os.getpid)` runs a function on every worker and returns each worker's process id.
- `os.kill(victim, signal.SIGKILL)` ends that process at once.
- By default a task may be lost this way up to 3 times before Dask gives up. That setting was read from the installed configuration (`distributed.scheduler.allowed-failures`).

### Fire and forget, and when futures fit

- If you do not need the result at all, you can use `fire_and_forget`. It sends the task to a worker without tracking it or waiting for a result.
- Futures are for dynamic, real-time control, when new work depends on the result of earlier tasks.
- Example: if task 1 is done, start task 2. If tasks 1 and 2 are done, skip task 3 and start task 4.
- This kind of conditional logic is hard to write on dataframe or array interfaces. Futures give it to you.
- The `result`, `wait` and similar calls work with all of this in parallel.
- Submit, result, wait, cancel and fire-and-forget are run in code in [Dask: lazy evaluation, collections and schedulers](/docs/bits/ml-system-optimization/webinar/web1/dask-concepts).

## Things to try, and bigger data

- Try combinations on your own and watch how they change wall time, CPU use and memory.
- That shows how Dask optimises for itself, and how your chunk choices affect it.
- Try larger data. The notebook arrays are small. The more data, the more suitable Dask is, and the clearer the gap to NumPy.
- The block above went from the cheap case to a 3.2 GB array, and Dask went from losing to winning by about 3 times.

## Dask in machine learning

- The last topic is how all this helps in machine learning.
- Dask does parallel computing and has its own collections, such as arrays. It supports GPU instances, and it integrates natively with common tools.
- For PyTorch there is a wrapper called Skorch. It works through the Dask-ML API.
- Most of these are wrappers. You keep your existing code and gain the optimisation and parallelism of Dask.
- That improves efficiency and saves run time, and with it the cost of execution.
- Dask-ML covers preprocessing and cross-validation like scikit-learn's. The difference is that in Dask everything runs in parallel across partitions.
- Tuning also fits. Hyperparameter search is a trade-off: more accuracy, more speed, lower cost, or a deterministic and always-best choice.
- Dask-ML wraps the existing APIs, so you tune with similar functions without changing code much.

```mermaid
flowchart TD
  S["Your scikit-learn code<br/>fit, transform, grid search"] --> W["Dask-ML wrapper<br/>or joblib backend"]
  W --> G["Task graph over<br/>partitions and candidates"]
  G --> K["Dask scheduler"]
  K --> C["Many cores<br/>or many machines"]
```

**Diagram.** Dask-ML keeps your code and moves the work.

### Which library plugs in how

| Library | How Dask connects | Run here |
| --- | --- | --- |
| scikit-learn | Many algorithms use a joblib backend. Dask-ML scales those joblib calls across the cluster | Yes |
| XGBoost | Dask maps XGBoost's master process onto the scheduler and its workers onto Dask workers, hands over the Dask DataFrame, then tears the set-up down | No |
| PyTorch | Through Skorch, a scikit-learn wrapper for PyTorch. Skorch models plug into the Dask-ML API | No |
| Keras and TensorFlow | Supported the same way, through scikit-learn's API wrapper for Keras models | No |

- Net effect: existing model code barely changes. Dask handles the distribution underneath.

### Preprocessing, cross-validation and imputation

- `RobustScaler()` centres on the median and scales by the interquartile range, so outliers do not distort the result.
- `MinMaxScaler()` rescales features into a fixed range, such as 0 to 1. This helps when features have very different units.
- One-hot encoding converts categorical columns into a numeric matrix that models can use.
- K-fold cross-validation splits the data into $k$ parts and rotates which part is the test set over $k$ training runs, then aggregates the scores.
- `SimpleImputer` fills missing values by a strategy: `most_frequent` for categorical columns, `mean` for continuous ones.
- All of these run in parallel across partitions and fit into scikit-learn style pipelines.

**Worked example.** The column 1, 2, 3, 4, 100.

1. Median 3. Quartiles 2 and 4, so the interquartile range is 2.
2. Robust scale: $(x - 3)/2$ gives $-1, -0.5, 0, 0.5, 48.5$. The outlier stays far away but the others are not squeezed.
3. Min-max: $(x - 1)/99$ gives 0, 0.0101, 0.0202, 0.0303, 1. The outlier squeezes the other four into a tiny range.
4. Imputing the gaps in 10, gap, 5, 20, gap, 7 with the mean: the mean of 10, 5, 20, 7 is 10.5, so both gaps become 10.5.
5. 3-fold cross-validation on 12 rows: each test fold has 4 rows and each training set has 8.

$$x' = \frac{x - \text{median}}{Q_3 - Q_1}$$

- In words: subtract the middle value and divide by the spread of the middle half of the data.

#### Code you can run: Dask-ML preprocessing against scikit-learn

- The block scales the column above in Dask and scikit-learn, imputes and one-hot encodes a small frame, and splits 12 rows into 3 folds.

```python
import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask_ml.impute import SimpleImputer
from dask_ml.model_selection import KFold
from dask_ml.preprocessing import Categorizer, MinMaxScaler, OneHotEncoder, RobustScaler
from sklearn.preprocessing import MinMaxScaler as SkMinMax
from sklearn.preprocessing import RobustScaler as SkRobust

x = np.array([[1.0], [2.0], [3.0], [4.0], [100.0]])
dx = da.from_array(x, chunks=(2, 1))
print("robust (dask, 3 chunks):", RobustScaler().fit_transform(dx).compute().ravel().round(4))
whole = da.from_array(x, chunks=(5, 1))
print("robust (dask, 1 chunk):", RobustScaler().fit_transform(whole).compute().ravel().round(4))
print("robust (sklearn):", SkRobust().fit_transform(x).ravel().round(4))
print("min-max (dask):", MinMaxScaler().fit_transform(dx).compute().ravel().round(4))
print("min-max (sklearn):", SkMinMax().fit_transform(x).ravel().round(4))

frame = pd.DataFrame({
    "Origin": ["JFK", "LGA", "EWR", "JFK", "JFK", None],
    "DepDelay": [10.0, np.nan, 5.0, 20.0, np.nan, 7.0],
})
ddf = dd.from_pandas(frame, npartitions=2)
print("partitions:", ddf.npartitions)
filled = SimpleImputer(strategy="mean").fit_transform(ddf[["DepDelay"]]).compute()
print("mean-imputed delay:", filled.DepDelay.round(3).tolist())
common = SimpleImputer(strategy="most_frequent").fit_transform(ddf[["Origin"]]).compute()
print("most-frequent origin:", common.Origin.tolist())

typed = Categorizer().fit_transform(dd.from_pandas(common, npartitions=2))
encoded = OneHotEncoder(sparse_output=False).fit_transform(typed)
print("one-hot columns:", list(encoded.columns))
print(encoded.compute().astype(int).values.tolist())

folds = list(KFold(n_splits=3, shuffle=True, random_state=0).split(da.zeros((12, 1), chunks=(4, 1))))
print("fold test sizes:", [len(test) for _, test in folds], "train sizes:", [len(train) for train, _ in folds])
```

**Reading the output.**

```text
robust (dask, 3 chunks): [-1.     -0.5556 -0.1111  0.3333 43.    ]
robust (dask, 1 chunk): [-1.  -0.5  0.   0.5 48.5]
robust (sklearn): [-1.  -0.5  0.   0.5 48.5]
min-max (dask): [0.     0.0101 0.0202 0.0303 1.    ]
min-max (sklearn): [0.     0.0101 0.0202 0.0303 1.    ]
partitions: 2
mean-imputed delay: [10.0, 10.5, 5.0, 20.0, 10.5, 7.0]
most-frequent origin: ['JFK', 'LGA', 'EWR', 'JFK', 'JFK', 'JFK']
one-hot columns: ['Origin_EWR', 'Origin_JFK', 'Origin_LGA']
[[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]]
fold test sizes: [4, 4, 4] train sizes: [8, 8, 8]
```

- Min-max agrees exactly between Dask and scikit-learn: 0, 0.0101, 0.0202, 0.0303, 1.
- Robust scaling agrees only when the array is one chunk: $-1, -0.5, 0, 0.5, 48.5$.
- With 3 chunks Dask gives $-1, -0.5556, -0.1111, 0.3333, 43$. That is different, because Dask's percentile is approximate (the function is documented as an approximate percentile).
- The mean imputer gives 10.5 for both gaps and the most-frequent imputer fills the empty origin with JFK.
- The one-hot columns are `Origin_EWR`, `Origin_JFK` and `Origin_LGA`.
- Three folds give test sizes 4, 4, 4 and training sizes 8, 8, 8, as computed by hand.

:::note Added for this site
- Approximate quantiles on multi-chunk arrays are the surprise of this chapter. Check a scaler against scikit-learn on a sample before you trust it.
- Dask-ML's source calls `da.percentile` for the quartiles, which the Dask array documentation describes as approximate.
:::

**Line by line.**

- `da.from_array(x, chunks=(2, 1))` cuts 5 rows into chunks of 2, 2 and 1 rows.
- `Categorizer` turns a text column into a categorical type first. `OneHotEncoder` needs that.
- `dd.from_pandas(frame, npartitions=2)` makes a two-partition dataframe.
- `KFold(...).split(...)` returns pairs of training and test indices.

### Hyperparameter tuning

- Grid search evaluates every combination in a defined grid. It is deterministic, but it gets expensive as the grid grows.
- Random search samples combinations from a distribution. It is cheaper, but it can miss the true best.
- Incremental search starts from initial values and adjusts them each iteration. It is efficient when memory, not compute, is the limit.
- Hyperband is a grid search with aggressive early stopping. It cuts off combinations that converge slowly, to save compute and memory.

**Worked example.** A random forest with 2 values of `n_estimators` and 3 of `max_depth`, 3-fold cross-validation.

1. Candidates: $2 \times 3 = 6$.
2. Fits: $6 \times 3 = 18$ (the block prints 18).
3. The 18 fits are independent, so up to 18 can run at once on a large enough pool.
4. A random search of 4 candidates would need $4 \times 3 = 12$ fits.

#### Code you can run: grid search on one core, with joblib on Dask and with Dask-ML

- The block runs the same 18-fit grid with scikit-learn alone, with the Dask joblib backend and with Dask-ML's grid search.

```python
import time

import joblib
from dask.distributed import Client, LocalCluster
from dask_ml.model_selection import GridSearchCV as DaskGrid
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV as SkGrid

if __name__ == "__main__":
    X, y = make_classification(n_samples=4000, n_features=20, n_informative=8, random_state=0)
    grid = {"n_estimators": [40, 80], "max_depth": [4, 8, None]}
    model = RandomForestClassifier(random_state=0)
    fits = len(grid["n_estimators"]) * len(grid["max_depth"]) * 3
    print("candidate fits: %d" % fits)

    t0 = time.perf_counter()
    plain = SkGrid(model, grid, cv=3).fit(X, y)
    t_plain = time.perf_counter() - t0
    print("scikit-learn grid: best %s score %.4f  %.2f s" % (plain.best_params_, plain.best_score_, t_plain))

    cluster = LocalCluster(n_workers=4, threads_per_worker=1, dashboard_address=None)
    client = Client(cluster)
    t0 = time.perf_counter()
    with joblib.parallel_backend("dask"):
        viajoblib = SkGrid(model, grid, cv=3, n_jobs=-1).fit(X, y)
    t_joblib = time.perf_counter() - t0
    print("joblib on dask   : best %s score %.4f  %.2f s" % (viajoblib.best_params_, viajoblib.best_score_, t_joblib))

    t0 = time.perf_counter()
    native = DaskGrid(model, grid, cv=3).fit(X, y)
    t_native = time.perf_counter() - t0
    print("dask-ml grid     : best %s score %.4f  %.2f s" % (native.best_params_, native.best_score_, t_native))
    client.close()
    cluster.close()
```

**Reading the output.**

```text
candidate fits: 18
scikit-learn grid: best {'max_depth': None, 'n_estimators': 80} score 0.9335  4.12 s
joblib on dask   : best {'max_depth': None, 'n_estimators': 80} score 0.9335  1.84 s
dask-ml grid     : best {'max_depth': None, 'n_estimators': 80} score 0.9335  1.46 s
```

- All three give the same best setting (`max_depth` none, `n_estimators` 80) and the same score, 0.9335.
- scikit-learn alone takes 4.12 s. The joblib backend on 4 Dask workers takes 1.84 s (2.2 times faster). Dask-ML's own search takes 1.46 s (2.8 times faster).
- Why Dask-ML's own search came out a little faster than the joblib route was not isolated.
- The speedup is under 4 although 4 workers ran: start-up and communication cost something.
- Only grid search was run. Random search, incremental search and Hyperband were not.

**Line by line.**

- `joblib.parallel_backend("dask")` tells joblib to send its jobs to the Dask client that is open.
- `n_jobs=-1` means "as many as available". With the Dask backend it means the cluster.
- `LocalCluster(n_workers=4, threads_per_worker=1)` gives 4 single-thread workers, so each fit has a core.

## Summary of the webinar

- It started with concurrency and parallelism, and with what Python offers through its pool executors: the thread pool and the process pool.
- Most of it was about Dask: how it helps with large-scale distributed requirements on data.
- Simple or very small data does not benefit from Dask.
- Dask-ML has wrappers for the most popular training pipelines. If you have an existing pipeline, try it in Dask and see whether scaling brings a real gain.
- The collections covered were arrays, dataframes, bags and delayed.
- In the code you can tune the scheduler, the chunk size, the number of partitions and the number of workers.
- Use the dashboard URL of each client to see what happens, and find the combination that works best for you.

The deck's four take-aways:

1. Use `concurrent.futures` for small, simple jobs.
2. Use Dask for large-scale distributed work.
3. Combine both in hybrid pipelines.
4. Dask-ML extends the same scaling model to scikit-learn, XGBoost and PyTorch training pipelines.

```mermaid
flowchart TD
  Q{"Job size and shape"} -->|small, simple| F["concurrent.futures<br/>threads or processes"]
  Q -->|large data or cluster| D["Dask collections<br/>and scheduler"]
  Q -->|both parts| H["Hybrid: pools inside<br/>Dask tasks"]
  D --> M["Dask-ML for<br/>scikit-learn style work"]
```

**Diagram.** Match the tool to the size of the job.

## Resources

- The Dask website and documentation are the first place to read. Dask is open source, and its source code is public.
- The code package has examples to run and learn from.
- The deck lists a book on data engineering for machine learning pipelines (Apress, 2024) and a Dask lecture slide set by a university group.
- Dask documentation: `https://dask.org` (the deck's own link).

## Common mistakes

- **Choosing chunks by habit.**
  - Why it feels right: any chunk size gives the right answer.
  - What to do: aim for chunks big enough to hide their handling, and numerous enough to fill your cores. Test 3 sizes.
- **Putting the serial step first.**
  - Why it feels right: it keeps the code in the order you think.
  - What to do: let all independent work finish first, then run the single serial step once, at the end.
- **Trusting a scaler because it ran.**
  - Why it feels right: the output has the right shape.
  - What to do: compare Dask-ML against scikit-learn on a sample. Robust scaling differed on a 3-chunk array.
- **Retrying a task that is not safe to repeat.**
  - Why it feels right: retries "just work".
  - What to do: use retries only for tasks that give the same effect when run twice. A task that writes or charges something may do it twice.
- **Expecting a 12 times speedup from 12 cores.**
  - Why it feels right: 12 workers should do 12 times the work.
  - What to do: expect less. The best speedup in the array block was 3.6 and in the search 2.8.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is wall time and how does it differ from CPU time?</summary>

- Wall time is the elapsed clock time from start to end of a task.
- CPU time counts only the time the processor spent computing.
- A job that sleeps 1 s has 1 s of wall time and about 0 s of CPU time.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the two things you can do with a Dask object at the end of a notebook.</summary>

- Call `visualize()` to see the task graph.
- Call `compute()` to run it and get the value.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A 10,000 by 10,000 float64 array is cut into 1,000 by 1,000 chunks. How many chunks, and how big is each?</summary>

- Chunks: $(10{,}000/1{,}000)^2 = 100$.
- Each chunk: $1{,}000 \times 1{,}000 \times 8 = 8$ MB.
- The whole array is 800 MB.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Ten items need a 0.2 s clean-up each, then one 0.5 s report. Give the serial time, the parallel time with 10 workers and the speedup.</summary>

- Serial: $10 \times 0.2 + 0.5 = 2.5$ s.
- Parallel: $0.2 + 0.5 = 0.7$ s.
- Speedup: $2.5/0.7 = 3.57$. The 0.5 s report is the serial part.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why did a 3-chunk Dask robust scaler disagree with scikit-learn, while min-max agreed?</summary>

- Min and max are exact over chunks: combine the min of mins and max of maxes.
- Quartiles are not exact over chunks. Dask merges per-chunk estimates, so the percentile is approximate.
- With one chunk the percentile is exact and the two agree.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A grid has 4 values of one setting and 5 of another, with 5-fold cross-validation. How many fits? What if a random search tries 8 candidates?</summary>

- Grid: $4 \times 5 \times 5 = 100$ fits.
- Random search: $8 \times 5 = 40$ fits.
- Hyperband would stop weak candidates early and use fewer.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A worker is killed 0.7 s into 4 tasks of 2 s on 2 workers. Without the failure the run takes 4 s, yet it took 5.3 s. Where did the 1.3 s go?</summary>

- The likely causes, none measured separately:
  - the lost tasks restarted from the beginning, so the 0.7 s of work on them was wasted;
  - the worker process had to be restarted, which takes time;
  - the scheduler re-ran the tasks on whichever worker was free, so the schedule changed.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> When would you pick futures over delayed?</summary>

- When the next task depends on the result of an earlier one, such as "if task 1 is done, start task 2".
- When you want work to start at once and see results as they arrive.
- When you need to cancel or retry single tasks in real time.
- Choose delayed when the whole graph is known up front and you want the scheduler to see all of it first.

</details>

## Go deeper

- Dask documentation: `https://docs.dask.org` (read 1 December 2026). The array and dataframe best-practices pages and the scheduling page are the most useful.
- Dask-ML documentation: the preprocessing, model selection and joblib pages.
- Course chapters: [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency) and [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).

## Check yourself

- I can pick a chunk size and say why too few or too many chunks both lose.
- I can tell wall time from CPU time.
- I can put the serial step at the end of a delayed pipeline and compute its speedup limit.
- I can start a local cluster and say what runs where.
- I can retry failed futures and explain what a killed worker costs.
- I can name what Dask-ML replaces in a scikit-learn workflow and where it is approximate.

## Where to go next

- Back to the [webinars overview](/docs/bits/ml-system-optimization/webinar/overview).
- Related: [Clusters and resource management](/docs/bits/ml-system-optimization/session-3/clusters-and-resource-management) for the machines a Dask cluster runs on.
- Related: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism) for work, span and the longest task.
- Cheatsheet: [Webinar 1 cheatsheet](/docs/bits/ml-system-optimization/webinar/web1/cheatsheet).
