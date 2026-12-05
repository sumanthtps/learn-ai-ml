---
id: bits-mlso-web1-concurrency
title: "Concurrency and Dask, part 1: why parallelism matters, threads, processes and the GIL"
sidebar_label: "Webinar 1 · Concurrency and the GIL"
sidebar_position: 2
slug: /bits/ml-system-optimization/webinar/web1/concurrency
description: "Why one Python script leaves most cores idle, how concurrency differs from parallelism, what the GIL does, and when ThreadPoolExecutor or ProcessPoolExecutor helps, with timings measured on a real machine."
tags: [bits, ml-system-optimization, webinar]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A plain Python script uses one core, so you overlap waiting with threads, run CPU work in separate processes, and reach for Dask when one machine or one function call is not enough.

:::note Source and status
- Webinar 1 of ML System Optimization (S1-26_AIMLCZG516), held on 26 November 2026, with its 26-slide deck `Webinar_1_concurrency_dask.pptx`.
- This chapter covers the opening of the webinar: why parallelism matters, concurrency against parallelism, the GIL, `concurrent.futures`, and the step to Dask. The next chapter continues with Dask itself.
- Every code block was run with Python 3.12.4 on one Apple M3 Pro laptop (12 logical cores: 6 performance and 6 efficiency).
- Other jobs shared the machine, so every timing is from one run and will differ on yours.
- The pattern is what to trust.
- The documentation examples shown in the deck fetch live web pages. The blocks here replace the network with `sleep`, so they run offline and give repeatable timings.
- The webinar had no quiz. The practice questions at the end are added for this site.
:::

:::tip Before you start
- You should know what speedup and efficiency mean: see [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- You should know what a thread is and why cores matter: see [Threads, pipelines, SIMD and MIMD](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd).
- Reading time: about 40 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - explain why a plain Python script leaves most of a machine idle;
  - tell concurrency from parallelism and say which one threads, coroutines and processes give;
  - choose `ThreadPoolExecutor` or `ProcessPoolExecutor` for a task, and predict what the timings will show.
:::

## In 30 seconds

- Everyday example: you must ring 20 offices and each call spends 0.2 s on hold.
- Ringing one after another takes 4 s.
- Starting all 20 calls and handling each answer when it arrives takes about 0.2 s.
- Analogy: one chef minding three dishes (concurrency) against three chefs with three stoves (parallelism).
- A thread helps when your code is waiting. A process helps when your code is computing.
- Python has a lock, the GIL, that lets only one thread run Python code at a time. That is why threads do not speed up computation.
- Processes are heavier to start and need data copied between them, so tiny jobs are faster in a plain loop.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Concurrency | Several tasks in progress, taking turns on shared resources | One chef switching between three dishes |
| Parallelism | Several tasks running at the same instant on different cores | Three chefs, three stoves |
| Thread | A line of execution inside one process; threads share memory | 8 threads fetching 8 pages |
| Process | A separate running program with its own memory and Python interpreter | 8 workers each checking numbers for primes |
| GIL | Global Interpreter Lock: one thread at a time runs Python bytecode | 8 threads computing, 1 running |
| I/O-bound | Mostly waiting on something outside the process | A network call, a disk read, a database query |
| CPU-bound | Mostly computing, no waiting | Checking whether big numbers are prime |
| Executor | An object that takes tasks, runs them on a pool of workers and hands back futures | `ThreadPoolExecutor(max_workers=5)` |
| Future | A placeholder for a result that will arrive later | `future.result()` waits for the answer |
| Serialisation | Turning an object into bytes so it can be sent to another process | `pickle.dumps(array)` |

## Goal and plan

- Webinar 1 of ML System Optimization (MLSO) is about concurrency and Dask.
- What it covers is fundamental to building efficient ML pipelines.
- You may have heard the terms concurrency and parallelism in Python. Dask takes that idea and scales it out to multiple machines (clusters).
- By the end you should have a mental model of:
  - how to scale for large data;
  - why Python in standard mode does not scale well for it;
  - why a single machine is not sufficient in most cases.
- Dask is where you pick up when Python lacks the tools.

### The plan, in order

1. The fundamentals: why parallelism actually matters.
2. The difference between concurrency and parallelism.
   - The two terms often get used interchangeably, but they should not be.
   - The differences come next.
3. The bulk of the session is Dask: what it is, how it is structured, how it executes your work, and how you use it to optimise your own data use cases.

:::note Added for this site
- Dask is an open-source Python library for parallel computing. This chapter and the next explain it from the ground up, so you do not need to know it first.
:::

## Why parallelism matters

- The starting question is simple: why does parallelism matter at all?
- Answers worth keeping:
  - to reduce execution time;
  - to process something faster;
  - to complete multiple tasks;
  - to optimise the usage of resources.
- All of these are correct. The reasons below make each one concrete.

### One script, one core

- Your laptop or desktop probably has 8 or 16 cores. A cloud virtual machine (VM) typically has 32 or 64 CPU cores.
- A simple Python script usually uses only one core. All the other cores in the machine or VM sit idle.
- That shows how much hardware is sitting there unused.

**Worked example.** This machine has 12 logical cores.

1. One busy core out of 12 is $1/12 \approx 8.3\%$ of the hardware.
2. The other 11 cores do nothing while your script runs.
3. On a 64-core cloud VM the same script would use $1/64 \approx 1.6\%$.

- In words: the bigger the machine, the larger the share you waste if the code is single-core.

#### Code you can run: how many cores are idle

- The block prints the Python version, the core count and the start method for new processes, then times a loop on one core.

```python
import multiprocessing
import os
import platform
import time


def spin(n):
    total = 0
    for i in range(n):
        total += i * i
    return total


print("python", platform.python_version())
print("logical cores", os.cpu_count())
print("start method", multiprocessing.get_start_method())

start = time.perf_counter()
spin(5_000_000)
took = time.perf_counter() - start
print("one core busy, 5M loop steps: %.3f s" % took)
print("cores doing nothing while it ran:", os.cpu_count() - 1)
```

**Reading the output.**

```text
python 3.12.4
logical cores 12
start method spawn
one core busy, 5M loop steps: 0.164 s
cores doing nothing while it ran: 11
```

- `logical cores 12` is what the operating system offers. Python runs the loop on one of them and 11 stay idle.
- The loop of 5 million steps took 0.164 s. A plain script does not spread that work over the other cores.
- `start method spawn` means a new worker process starts a fresh interpreter and re-imports your module. That is why the later process examples need a `main` guard.

**Line by line.**

- `os.cpu_count()` counts logical cores, which can be more than the physical cores.
- `multiprocessing.get_start_method()` prints how new processes are created on this system: `spawn` here (the macOS default), `fork` on most Linux systems.

### Data is big, and the rest of the system waits

- Any real ML data set often runs into gigabytes or terabytes.
- If you process it sequentially, that is a huge bottleneck: it is slow and it does not scale.
- A long operation also freezes the background work. Anything else that is needed waits until the sequential execution finishes.

### Cost

- In the cloud you pay by the hour, for the time and resources you consume.
- If you reduce execution or training time, that is a direct cost saving. Optimising resources and saving money are the same goal.

**Worked example (assumed price).** A VM costs \$2 per hour.

1. A job that takes 5 hours costs 5 hours times \$2, which is \$10.
2. If good parallelism brings it to 1 hour, it costs \$2.
3. The saving is \$8, which is 80%.

- In words: with hourly billing, shorter wall-clock time is money saved. The price is only an illustration.

### Part of the design from the start

- From these points, parallelism is not simply an optimisation mechanism. It is not something you think of at the end.
- For anything serious it should be part of your design from the start.
- The common ideas are:
  - overcoming single-threaded limits;
  - processing large data sets efficiently;
  - increasing responsiveness;
  - more efficient data and training pipelines in general.

<Infographic src="/img/bits-mlso/web1-parallelism-in-python.png" alt="Two columns of boxes. The left column, headed Why Parallelism, lists utilise multi-core processors, overcome single-threaded limits, process large datasets efficiently, improve application responsiveness and meet real-time processing needs. The right column, headed Why Parallelism in Python, lists GIL limits threads, supports multiprocessing, facilitates concurrent I/O operations, scales with parallel libraries and handles diverse workloads." caption="Left column: why any program wants parallelism. Right column: what Python offers, with the GIL as the first limit, which the next sections explain." />

## Concurrency against parallelism

- Concurrency and parallelism both have to do with doing multiple things at once. There is still a fundamental difference.

### The chef analogy

- A single chef makes three dishes. They may be stirring one, flipping another and checking on a third.
- At any one moment there is only one action happening, but three dishes are progressing. The chef switches between them intelligently when one of them is waiting.
- A single chef managing three dishes is an analogy for **concurrency**.
- Parallelism means doing multiple things simultaneously: three chefs, each with their own stove and their own dish, at the same time.
- That is **parallelism**.

**Worked example.** Each dish needs 2 minutes of attention and 8 minutes of unattended cooking, 10 minutes in all.

1. One chef doing one dish at a time: $3 \times 10 = 30$ minutes.
2. One chef switching (concurrency): give each dish its 2 minutes of attention at minutes 0 to 2, 2 to 4 and 4 to 6. The last dish then cooks for 8 minutes alone and is ready at minute $6 + 8 = 14$.
3. Three chefs (parallelism): all dishes start at once and finish at minute 10.

- In words: concurrency hides waiting time, so 30 minutes became 14 with one chef.
- Parallelism adds more hands, so it became 10.
- When the work is waiting, the single chef is already close to the three-chef result.

```mermaid
flowchart LR
  subgraph one["Step 1: one chef, one dish at a time"]
    a1["dish 1<br/>0 to 10 min"] --> a2["dish 2<br/>10 to 20 min"] --> a3["dish 3<br/>20 to 30 min"]
  end
  subgraph conc["Step 2: one chef switching (concurrency)"]
    b1["attend dish 1<br/>0 to 2"] --> b2["attend dish 2<br/>2 to 4"] --> b3["attend dish 3<br/>4 to 6"] --> b4["dish 3 cooks alone<br/>ready at 14 min"]
  end
  subgraph par["Step 3: three chefs (parallelism)"]
    c1["three dishes start together<br/>all ready at 10 min"]
  end
```

- Figure: the three boxes match the three numbered steps above, with finish times 30, 14 and 10 minutes.

### The same two ideas in Python

- Concurrency in Python is threading, or async and await. One thread switches between tasks when it hits a wait.
- Parallelism in Python is multiple processes running on multiple cores simultaneously.
- Concurrency means multiple tasks take turns accessing the same shared resources, such as disk or network, on one core. Completing multiple network requests is the common example.
- Parallelism means tasks run simultaneously on multiple cores. That maximises the use of hardware resources.

:::note Correction
- Python offers three models: threads, coroutines (`async` and `await`) and processes.
- Threads and coroutines are concurrency on one core, because only one of them computes at any instant.
- Processes give parallelism, because each has its own interpreter and can use its own core.
- A list of "three components" should name these three.
:::

## The GIL

- Python has the **GIL**, the global interpreter lock.
- It prevents more than one thread from executing Python bytecode (the low-level instructions the interpreter runs) at the same time.
- Even if you use 8 threads, maybe only one is running Python code at any given moment.
- So for any CPU-intensive computation, threads usually do not help. You are better off with actual separate processes.

```mermaid
stateDiagram-v2
  [*] --> WaitLock
  WaitLock: Waiting for the GIL
  Running: Running Python code, holds the GIL
  Blocked: Waiting for network, file or sleep, GIL released
  WaitLock --> Running: gets the GIL
  Running --> Blocked: starts a wait
  Blocked --> WaitLock: the wait ends
  Running --> WaitLock: gives the GIL to another thread
  Running --> [*]: function returns
```

- Figure: only the state Running holds the lock, so eight computing threads take turns.
- Figure: a thread in Blocked holds nothing, which is why threads overlap waiting but not computing.

:::note Clarification
- A thread that is waiting (for a network reply, a file or a sleep) releases the lock, so other threads run meanwhile.
- Some compiled libraries, such as NumPy for large array operations, also release it while they compute.
- The lock only serialises threads that are running Python code.
:::

:::note Added for this site
- Recent Python releases (3.13 and later) offer an optional build without the GIL.
- The timings in this chapter come from the standard build of Python 3.12.4, which has it.
- The no-GIL build was not tested here.
:::

**Worked example.** Eight tasks, each needing 0.4 s of pure Python computation, on a machine with at least 8 cores.

1. Serial: $8 \times 0.4 = 3.2$ s.
2. 8 threads with the GIL: only one thread computes at a time, so about $8 \times 0.4 = 3.2$ s again.
3. 8 processes: each runs on its own core, so about $0.4$ s plus start-up cost.

- In words: with the GIL, threads give no speedup on computation, and processes can give nearly 8 times.

#### Code you can run: the GIL on computation

- The block counts primes below 300,000 eight times, once serially, once on 8 threads and once on 8 processes, and prints the speedups.

```python
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def count_primes(limit):
    count = 0
    for n in range(2, limit):
        k = 2
        while k * k <= n:
            if n % k == 0:
                break
            k += 1
        else:
            count += 1
    return count


def timed(label, run):
    start = time.perf_counter()
    out = run()
    took = time.perf_counter() - start
    print("%-22s %6.2f s  result %s" % (label, took, out))
    return took


def main():
    jobs = [300_000] * 8
    cores = os.cpu_count()
    print("logical cores:", cores, " jobs:", len(jobs))
    serial = timed("serial", lambda: [count_primes(j) for j in jobs][0])
    with ThreadPoolExecutor(max_workers=8) as pool:
        threads = timed("8 threads", lambda: list(pool.map(count_primes, jobs))[0])
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(count_primes, [10] * 8))
        procs = timed("8 processes", lambda: list(pool.map(count_primes, jobs))[0])
    print("threads speedup   %.2fx" % (serial / threads))
    print("processes speedup %.2fx" % (serial / procs))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
logical cores: 12  jobs: 8
serial                   3.18 s  result 25997
8 threads                3.17 s  result 25997
8 processes              0.59 s  result 25997
threads speedup   1.00x
processes speedup 5.37x
```

- The serial run took 3.18 s.
- Eight threads took 3.17 s, a speedup of 1.00.
- The GIL cancelled the extra threads.
- Eight processes took 0.59 s, a speedup of 5.37.
- Efficiency is speedup over workers: $5.37 / 8 = 0.67$.
- The ideal is 8, but this laptop has only 6 performance cores, process start-up costs time, and other programs were running.
- Efficiency is explained in [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- A wrong result would show different counts per method. All three print 25997, so the answers agree.

**Line by line.**

- `pool.map(count_primes, [10] * 8)` runs a trivial job first, so that all eight worker processes are already started before the timer begins. Without it the 8-process time would include their start-up.
- `if __name__ == "__main__"` is required because processes started with `spawn` import your file again. Without the guard each worker would try to start workers of its own.

## The standard answer: `concurrent.futures`

- Python's standard answer to concurrency is the `concurrent.futures` library.
- It is part of the Python standard library and available from Python 3.2 onwards.
- Its core abstraction is the **executor**.
- You submit tasks to the executor. It runs them in parallel and returns **future** objects.
- A future is a placeholder that represents a result that will come sometime later.
- With futures you can wait for them, check on them as they arrive, or handle exceptions and errors as they come.
- The module gives a high-level asynchronous interface. Executor classes manage threads or processes for you.
- There are two executors: `ThreadPoolExecutor` and `ProcessPoolExecutor`.
  - The thread pool is mostly for I/O-bound tasks.
  - The process pool is for CPU-bound tasks.
- They have the same functionality and an identical API, so you can often switch between them.
- Documentation: `https://docs.python.org/3/library/concurrent.futures.html`.

```mermaid
sequenceDiagram
  participant Main as Your code
  participant Ex as Executor
  participant W as Worker
  participant F as Future
  Main->>Ex: submit(f, x)
  Ex-->>Main: returns a Future at once
  Ex->>W: run f(x)
  Main->>F: result() waits here
  W->>F: stores the value or the exception
  F-->>Main: value, or raises the exception
```

- Figure: `submit` returns immediately, and only `result()` waits.
- Figure: the same sequence holds for a thread pool and a process pool.

<Infographic src="/img/bits-mlso/web1-concurrent-futures-docs.png" alt="A screenshot of the Python 3.13.3 documentation page titled concurrent.futures, Launching parallel tasks, marked Added in version 3.2. A side contents list shows Executor Objects, ThreadPoolExecutor, ProcessPoolExecutor and Future Objects." caption="The documentation page for the module. The text says both executors implement the same interface, defined by the abstract Executor class." />

**Worked example.** The same call through either pool.

1. `executor.submit(f, x)` queues one call and returns a future at once.
2. `executor.map(f, xs)` queues one call per item and returns the results in input order.
3. `future.result()` waits for that call and returns its value, or raises the exception the call raised.
4. Swapping `ThreadPoolExecutor` for `ProcessPoolExecutor` changes how the work runs, not these four lines.

## `ThreadPoolExecutor`: overlap the waiting

- The thread pool executor is an `Executor` subclass that uses a pool of threads to execute calls asynchronously. It is best for I/O-bound tasks.
- Use it whenever your task spends most of its time waiting on something: a network request, a database call, or reading a file.
- All of these operations depend on something external to your process. You wait on some other activity before you can proceed.
- The shape of the standard documentation example:
  1. Define a function that fetches a web page.
  2. Create a thread pool with some number of workers.
  3. Submit each URL as a task to the executor.
  4. The executor runs them and gives you the results as they complete.
- In general the pattern is a pool of workers. You submit a task to each worker and you get results as and when each worker finishes.
- The threads share memory, and the GIL applies. Use cases: HTTP requests and file operations.

<Infographic src="/img/bits-mlso/web1-threadpool-example.png" alt="A screenshot of the ThreadPoolExecutor Example from the Python documentation. It imports concurrent.futures and urllib.request, lists five URLs, defines load_url, creates a pool with max_workers equal to 5, submits each URL, loops over as_completed and prints the page size or the exception." caption="The documentation example: submit one call per URL, then collect results with as_completed. The code block below does the same without a network." />

### Why threads help even with the lock

- The threads share memory. In spite of the lock, a thread that is blocked, waiting for a response or for a file, does not hold anything up.
- You are not running the Python code in parallel. You are overlapping the waiting time, all the latency.
- So instead of fetching one URL at a time, you fetch all of them at once.

**Worked example.** Five URLs.

1. Sequentially: fetch URL 1, wait, fetch URL 2, wait, and so on.
2. Concurrently: fire all five requests at once and handle each one when its site loads and gives the data.
3. For 100 URLs, the time difference is a very large saving.
4. With each fetch waiting 0.5 s: sequential is $100 \times 0.5 = 50$ s.
   - With 100 threads it is about $0.5$ s.
   - With 10 threads it is $\lceil 100/10 \rceil \times 0.5 = 5$ s.

- In words: time with $w$ workers is the number of rounds, $\lceil n/w \rceil$, times the wait. More workers means fewer rounds until there is one round.

#### Code you can run: threads on waiting work

- The block simulates a fetch with `sleep(0.2)`, runs 20 of them serially, then with 2, 5, 10 and 20 threads.

```python
import time
from concurrent.futures import ThreadPoolExecutor


def fake_fetch(url_id):
    time.sleep(0.2)
    return url_id, 1000 + url_id


def main():
    urls = list(range(20))
    start = time.perf_counter()
    serial = [fake_fetch(u) for u in urls]
    t_serial = time.perf_counter() - start
    print("serial, 20 waits of 0.2 s: %.2f s" % t_serial)
    for workers in (2, 5, 10, 20):
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            out = list(pool.map(fake_fetch, urls))
        took = time.perf_counter() - start
        print("%2d threads: %.2f s  speedup %.1fx  same answer: %s"
              % (workers, took, t_serial / took, out == serial))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
serial, 20 waits of 0.2 s: 4.15 s
 2 threads: 2.07 s  speedup 2.0x  same answer: True
 5 threads: 0.83 s  speedup 5.0x  same answer: True
10 threads: 0.42 s  speedup 9.9x  same answer: True
20 threads: 0.21 s  speedup 19.7x  same answer: True
```

- Serial is 4.15 s, near the $20 \times 0.2 = 4$ s you expect.
- Two threads take 2.07 s, which is $10 \times 0.2$.
- Five threads take 0.83 s, $4 \times 0.2$.
- Ten take 0.42 s, $2 \times 0.2$.
- Twenty take 0.21 s, one round.
- The speedups, 2.0, 5.0, 9.9 and 19.7, are almost the thread counts.
- Waiting is perfectly overlappable, so even a laptop with 12 cores gets a speedup of 19.7.
- That is more than the core count, because the threads are not using cores while they wait.
- `same answer: True` confirms threads changed only the timing.

**Line by line.**

- `pool.map` returns results in input order, so `out == serial` can compare the lists directly.
- The `with` block waits for all workers and shuts the pool down when the block ends.

### Results as they finish, and errors

- The example uses `as_completed`. It yields futures in the order they finish, because you are waiting on each task to finish, not on the order in which you submitted them.
- So `future.result()` hands you the tasks done by the workers in the order they finish.
- If an exception or error happens in a particular thread, you handle it with a `try` and `except` block, as the snippet shows.

**Worked example.** Five simulated pages with waits of 0.30, 0.10, 0.20 (this one fails), 0.05 and 0.25 s.

1. Submitted order: alpha, bravo, charlie, delta, echo.
2. Finishing order is by wait: delta (0.05), bravo (0.10), charlie (0.20), echo (0.25), alpha (0.30).
3. Total time is the longest wait, 0.30 s. One at a time it would have been $0.30 + 0.10 + 0.20 + 0.05 + 0.25 = 0.90$ s.

- In words: `as_completed` follows the clock, not your list.

#### Code you can run: `as_completed` and errors

```python
import concurrent.futures
import time

PAGES = {
    "alpha.example": (0.30, 102034),
    "bravo.example": (0.10, 95012),
    "charlie.example": (0.20, None),
    "delta.example": (0.05, 68321),
    "echo.example": (0.25, 78943),
}


def load_url(url, timeout):
    delay, size = PAGES[url]
    time.sleep(delay)
    if size is None:
        raise ConnectionError("name or service not known")
    return b"x" * size


def main():
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        future_to_url = {executor.submit(load_url, url, 60): url for url in PAGES}
        for future in concurrent.futures.as_completed(future_to_url):
            url = future_to_url[future]
            try:
                data = future.result()
            except Exception as exc:
                print("%.2f s  %r generated an exception: %s" % (time.perf_counter() - start, url, exc))
            else:
                print("%.2f s  %r page is %d bytes" % (time.perf_counter() - start, url, len(data)))
    print("submitted order:", list(PAGES))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
0.06 s  'delta.example' page is 68321 bytes
0.11 s  'bravo.example' page is 95012 bytes
0.21 s  'charlie.example' generated an exception: name or service not known
0.26 s  'echo.example' page is 78943 bytes
0.31 s  'alpha.example' page is 102034 bytes
submitted order: ['alpha.example', 'bravo.example', 'charlie.example', 'delta.example', 'echo.example']
```

- Completion times are 0.06, 0.11, 0.21, 0.26 and 0.31 s: the waits plus a few hundredths of a second of overhead.
- The order is delta, bravo, charlie, echo, alpha, not the submitted order printed on the last line.
- `charlie.example` raised an error inside its thread. The error did not crash the loop: it came back when `future.result()` was called and the `except` branch printed it.
- All five finished in 0.31 s against 0.90 s one at a time.

**Line by line.**

- `future_to_url` is a dictionary from future to URL. `as_completed` hands back futures, and the dictionary tells you which URL each belongs to.
- `else:` on the `try` runs only when no exception happened.

## `ProcessPoolExecutor`: real parallel computing

- The process pool executor is mostly for CPU-bound tasks.
- CPU-bound means the CPU is actually busy: you are not waiting for external computation, networking or database calls. You are simply computing.
- Pure computation, such as evaluating a mathematical expression or checking whether a large set of numbers is prime, suits a process pool.
- Each task gets a separate operating-system process of its own, and its own CPU core is assigned to it. That is parallelism.
- Back to the chef analogy: each chef has their own stove and their own dish, end to end.
- Each process has its own Python interpreter. It bypasses the GIL, because separate processes do not share one lock.
- The API is similar to the thread pool. It distributes work between the workers and the results come in the order of the input.

<Infographic src="/img/bits-mlso/web1-processpool-example.png" alt="A screenshot of the ProcessPoolExecutor Example from the Python documentation. It lists six large numbers in PRIMES, defines is_prime with a square-root loop, and a main function that zips PRIMES with executor.map of is_prime inside a ProcessPoolExecutor, guarded by if name equals main." caption="The documentation example. The main guard at the bottom is needed because worker processes import the file again." />

#### Code you can run: the documentation's prime check

- The block runs the same six numbers as the documentation example, first one by one and then through the pool, and times each call.

```python
import concurrent.futures
import math
import time

PRIMES = [
    112272535095293,
    112582705942171,
    112272535095293,
    115280095190773,
    115797848077099,
    1099726899285419,
]


def is_prime(n):
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    sqrt_n = int(math.floor(math.sqrt(n)))
    for i in range(3, sqrt_n + 1, 2):
        if n % i == 0:
            return False
    return True


def main():
    each = []
    for n in PRIMES:
        start = time.perf_counter()
        is_prime(n)
        each.append(time.perf_counter() - start)
    t_serial = sum(each)
    start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor() as executor:
        for number, prime in zip(PRIMES, executor.map(is_prime, PRIMES)):
            print("%d is prime: %s" % (number, prime))
    t_pool = time.perf_counter() - start
    print("time of each call:", ["%.2f" % t for t in each])
    print("serial total %.2f s | longest single call %.2f s" % (t_serial, max(each)))
    print("process pool %.2f s | speedup %.2fx" % (t_pool, t_serial / t_pool))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
112272535095293 is prime: True
112582705942171 is prime: True
112272535095293 is prime: True
115280095190773 is prime: True
115797848077099 is prime: True
1099726899285419 is prime: False
time of each call: ['0.14', '0.15', '0.14', '0.14', '0.14', '0.04']
serial total 0.75 s | longest single call 0.15 s
process pool 0.36 s | speedup 2.06x
```

- The five large numbers each take about 0.14 s. The last one is quicker (0.04 s) because it is divisible by a small factor.
- Serial total is 0.75 s. The longest single call is 0.15 s, which is the least the pool could ever take.
- The pool took 0.36 s, a speedup of only 2.06.
- That is $0.36 - 0.15 = 0.21$ s above the floor.
- The extra is process start-up and sending numbers and results between processes.
- Six calls of 0.14 s are too short for the start-up to be small. Larger jobs, as in the earlier block, get closer to the core count.
- The last number prints `False`: it is not prime.

:::note Correction
- The output printed beside the documentation example shows `True` for all six numbers, including the last.
- Run here, the last one, 1099726899285419, is reported `False` because it has a small factor.
- Trust the run, not the old printout.
:::

**Line by line.**

- `zip(PRIMES, executor.map(is_prime, PRIMES))` pairs each number with its answer. `map` returns answers in input order.
- The `executor` is created inside `main`, and the timer for the pool includes starting its processes, since that is part of the real cost.

### The trade-off of processes

- Each process is heavier than a thread, because you are spawning new processes.
- Data has to be passed between processes. With 5 or 6 processes, each may need its data serialised to send it across.
- For small and fast computations, the cost of keeping those processes and moving data between them can outweigh the gain.
- If a task is small and fast, sequential code is genuinely faster than spawning a process and managing it.
- Any long-running task can go into a process pool and you will see noticeable performance gains.
- In short: inter-process communication adds overhead.

```mermaid
flowchart LR
  A["Your process<br/>holds the data"] -->|"1. pickle the argument"| B["bytes sent<br/>to a worker"]
  B -->|"2. unpickle in the worker"| C["worker process<br/>own interpreter, own core"]
  C -->|"3. run the function"| D["result"]
  D -->|"4. pickle the result"| E["bytes sent back"]
  E -->|"5. unpickle in your process"| A
  S["start-up cost:<br/>start the worker once"] -.-> C
```

- Figure: steps 1, 2, 4 and 5 are the cost of moving data, and the dotted box is the one-off start-up.
- Figure: a task must do enough computing in step 3 to pay for all of them.

**Worked example.** 2,000 calls of `x * x + 1`.

1. Each call takes well under a microsecond in a plain loop. The whole loop is a fraction of a millisecond.
2. A thread pool must hand 2,000 items to queues and wake worker threads. That costs more than the work.
3. A process pool must also start processes and pickle (serialise) every argument and result.

#### Code you can run: when the pool is slower

```python
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def tiny(x):
    return x * x + 1


def main():
    data = list(range(2000))
    start = time.perf_counter()
    base = [tiny(x) for x in data]
    t_serial = time.perf_counter() - start
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        out_t = list(pool.map(tiny, data))
    t_threads = time.perf_counter() - start
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=8) as pool:
        out_p = list(pool.map(tiny, data))
    t_procs = time.perf_counter() - start
    print("2000 tiny calls")
    print("serial      %8.5f s" % t_serial)
    print("8 threads   %8.5f s  (%.0fx slower)" % (t_threads, t_threads / t_serial))
    print("8 processes %8.5f s  (%.0fx slower)" % (t_procs, t_procs / t_serial))
    print("answers equal:", base == out_t == out_p)


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
2000 tiny calls
serial       0.00008 s
8 threads    0.01162 s  (150x slower)
8 processes  0.27574 s  (3558x slower)
answers equal: True
```

- The plain loop took 0.00008 s for 2,000 calls.
- Eight threads took 0.01162 s, 150 times slower. Eight processes took 0.27574 s, 3558 times slower.
- The answers are equal. The pools are not wrong, only badly matched to the job size.
- The process pool's 0.27574 s is mostly the cost of starting eight processes and moving 2,000 small items between them. It would stay in this range even if each call did a little more work.

#### Code you can run: what it costs to move data

- The block pickles arrays and a list of strings and times the conversion. Moving an argument to a worker process pays this price in each direction.

```python
import pickle
import time

import numpy as np

rng = np.random.default_rng(0)
for n in (1_000, 1_000_000, 10_000_000):
    arr = rng.random(n)
    start = time.perf_counter()
    blob = pickle.dumps(arr)
    mid = time.perf_counter()
    back = pickle.loads(blob)
    end = time.perf_counter()
    print("%10d floats  %8.2f MB  dumps %7.4f s  loads %7.4f s  equal %s"
          % (n, len(blob) / 1e6, mid - start, end - mid, np.array_equal(arr, back)))

words = ["row%d" % i for i in range(1_000_000)]
start = time.perf_counter()
blob = pickle.dumps(words)
print("1M Python strings %8.2f MB  dumps %7.4f s" % (len(blob) / 1e6, time.perf_counter() - start))
```

**Reading the output.**

```text
      1000 floats      0.01 MB  dumps  0.0000 s  loads  0.0000 s  equal True
   1000000 floats      8.00 MB  dumps  0.0016 s  loads  0.0011 s  equal True
  10000000 floats     80.00 MB  dumps  0.0438 s  loads  0.0119 s  equal True
1M Python strings    11.89 MB  dumps  0.1441 s
```

- One million floats are 8.00 MB: $1{,}000{,}000 \times 8$ bytes. Pickling took 0.0016 s and unpickling 0.0011 s.
- Ten million floats are 80.00 MB: 0.0438 s to pickle and 0.0119 s to unpickle.
- A million Python strings are 11.89 MB and 0.1441 s to pickle. Objects made of many small Python parts cost far more than one flat array of the same size.
- Sending an 80 MB array to each of 8 workers means about 640 MB serialised, plus the copy time through the operating system. A job that does only a little arithmetic per element will never pay that back.

**Line by line.**

- `rng.random(n)` makes `n` 64-bit floats, so the byte count is `n * 8` plus a small header.
- `np.array_equal(arr, back)` checks the round trip lost nothing.

## Choosing between them, and where they stop

- So far there are two ways to be concurrent, from the same library. Each has limits.
- Both run on one machine only.
- With a laptop of 8 cores you can use those 8 cores, and no more.
- You cannot spread across a cluster of VMs.
- In short: not suitable for distributed clusters.
- There is no central awareness of your data. With a very large data frame, say 100 GB, you must work out how to split it to fit your machine, how to distribute each piece, and how to put the results back together.
- That is because `concurrent.futures` knows nothing about your data.
- You put in a task, it runs it on some workers, and you get the result as it comes.
- For a huge data frame you work out the splitting, the managing and the reassembly.
- It is also memory-heavy with large datasets.
- There is no built-in monitoring of any sort.
- The threads and processes run on the CPU with no instrument to troubleshoot which thread went wrong or what happened.
- In short: no native task diagnostics or dashboards.
- It also does not scale when there are thousands of tasks, or many `async` and `await` calls to external resources, especially off a single machine.
- If you want native awareness of data, more visibility into what is happening, and scaling across several machines, that is where Dask comes in.

### Which Python concurrency model?

- For operations that do not involve the CPU but wait on an external resource, such as a network call, use threading or coroutines.
- Coroutines are more efficient with thousands of tasks, because it is easier for the runtime to manage a large number of coroutines than a large number of threads.

```mermaid
flowchart TD
  Q1{"Is the task mostly<br/>waiting or computing?"}
  Q1 -->|"waiting: network, disk, database"| Q2{"How many tasks?"}
  Q2 -->|"up to a few hundred"| T["ThreadPoolExecutor"]
  Q2 -->|"thousands"| C["coroutines (asyncio)"]
  Q1 -->|"computing Python code"| Q3{"Is each task long enough<br/>to pay for start-up and copying?"}
  Q3 -->|"yes"| P["ProcessPoolExecutor"]
  Q3 -->|"no"| L["a plain loop"]
  P --> Q4{"Data too big for one machine,<br/>or you need a dashboard?"}
  T --> Q4
  Q4 -->|"yes"| D["Dask"]
```

- Figure: follow the questions from the top. Each leaf is the tool the measurements in this chapter support.

**Worked example.** 5,000 waits of 0.1 s each.

1. Ideal time with unlimited concurrency: 0.1 s.
2. Threads: 5,000 threads must each be created, given a stack and scheduled by the operating system.
3. Coroutines: 5,000 small objects on one thread, switched by the event loop.

#### Code you can run: threads against coroutines

- The block runs the same waits as threads, then as coroutines on one thread, for 100, 1,000 and 5,000 tasks.

```python
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor


def blocking_wait(i):
    time.sleep(0.1)
    return i


async def coroutine_wait(i):
    await asyncio.sleep(0.1)
    return i


async def run_coroutines(n):
    return await asyncio.gather(*(coroutine_wait(i) for i in range(n)))


def main():
    for n in (100, 1000, 5000):
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as pool:
            a = list(pool.map(blocking_wait, range(n)))
        t_threads = time.perf_counter() - start
        start = time.perf_counter()
        b = asyncio.run(run_coroutines(n))
        t_async = time.perf_counter() - start
        print("%5d waits of 0.1 s: %5d threads %.2f s | %5d coroutines on 1 thread %.2f s | same %s"
              % (n, n, t_threads, n, t_async, a == b))


if __name__ == "__main__":
    main()
```

**Reading the output.**

```text
  100 waits of 0.1 s:   100 threads 0.11 s |   100 coroutines on 1 thread 0.10 s | same True
 1000 waits of 0.1 s:  1000 threads 0.16 s |  1000 coroutines on 1 thread 0.11 s | same True
 5000 waits of 0.1 s:  5000 threads 0.42 s |  5000 coroutines on 1 thread 0.12 s | same True
```

- At 100 tasks both finish in about 0.1 s. Threads are fine at this scale.
- At 1,000 tasks, threads need 0.16 s and coroutines 0.11 s.
- At 5,000 tasks, threads need 0.42 s and coroutines 0.12 s, almost the ideal 0.1 s.
- Thread cost grows with the count.
- Coroutine cost barely moves.
- That is the reason for the rule about thousands of tasks.

**Line by line.**

- `asyncio.gather(*(...))` starts all coroutines and collects their results in order.
- `await asyncio.sleep(0.1)` hands control back to the event loop for 0.1 s. A plain `time.sleep` would block the whole loop.

## Dask in one page

- That brings us to Dask. Dask is a Python-native parallel library, a parallel computing library.
- What makes it different is that it natively integrates with the tools you already know: NumPy, pandas and scikit-learn.
- Dask integrates directly with them and handles the parallelisation while you run those tools.
- On a single machine, it distributes the work over all the available CPU cores.
- On a distributed cluster, for example several VMs in the cloud, the same code runs at a different scale altogether.
- You also have the option to support GPU workloads, when your task is more GPU-heavy than CPU-heavy.
- In short: Dask is a native parallel computing library.
- It integrates seamlessly with your existing tools.
- It handles the parallelisation, using all the cores on one machine or across a distributed cluster of machines.
- The next chapter goes deeper: the model, the features and the methods, so you can relate them to the code of the demonstration at the end.

<Infographic src="/img/bits-mlso/web1-dask-user-interfaces.png" alt="A slide headed User Interfaces. High-Level: Arrays, Parallel NumPy; DataFrames, Parallel Pandas; Bags, Parallel lists (pySpark); Machine Learning, Parallel Scikit-Learn. Low-Level: Delayed, Lazy parallel function evaluation; Futures, Real-time parallel function evaluation." caption="The Dask interfaces in one list. The top four copy tools you know. The bottom two, Delayed and Futures, are for your own functions." />

## Common mistakes

- **Using threads for computation.**
  - Why it feels right: more threads look like more speed.
  - Do instead: for computing, use processes. The GIL gave a speedup of 1.00 for 8 threads in the measurement above.
- **Using a process pool for tiny tasks.**
  - Why it feels right: processes use all the cores.
  - Do instead: batch many items per task, or stay with a loop. The pool was 3558 times slower on 2,000 tiny calls.
- **Forgetting the `main` guard when using processes.**
  - Why it feels right: the code runs fine as a script in other languages.
  - Do instead: put the pool inside `main()` and call it under `if __name__ == "__main__"`. With `spawn`, workers import your file again.
- **Measuring one run and trusting it.**
  - Why it feels right: a timing is a number.
  - Do instead: warm the pool up, repeat, and report the best or the median. These timings came from a busy laptop.
- **Expecting the speedup to equal the core count.**
  - Why it feels right: 8 workers, 8 times faster.
  - Do instead: expect start-up, copying and shared hardware to take their share. The measurement gave 5.37 for 8 processes.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are added for practice.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A script fetches 50 web pages one after another and each takes 0.4 s. How long does it take, and how long with 10 threads?</summary>

- Serial: $50 \times 0.4 = 20$ s.
- With 10 threads there are $\lceil 50/10 \rceil = 5$ rounds of 0.4 s, so about 2 s.
- Fetching is waiting, so threads overlap it even with the GIL.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the difference between concurrency and parallelism in one sentence each, using the chef analogy.</summary>

- Concurrency: one chef moves between three dishes, so one action happens at a time but all dishes progress.
- Parallelism: three chefs with three stoves, so three actions happen at the same instant.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Eight threads computing primes took 3.17 s against 3.18 s serial. Why is there no speedup, and what would you change?</summary>

- The GIL lets only one thread run Python bytecode at a time, so the threads take turns and the total work is unchanged.
- Switch to a `ProcessPoolExecutor`. Each process has its own interpreter and lock, so the work spreads over cores.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With 8 processes, the measured speedup was 5.37. Compute the efficiency and give two reasons it is below 1.</summary>

- Efficiency is $5.37/8 = 0.67$.
- Process start-up and moving data are overhead that a serial run does not pay.
- The machine has 6 performance and 6 efficiency cores, and other programs were running, so the eight workers did not all get a fast core.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why did the prime check on six numbers get only a 2.06 speedup although there were 6 jobs and 12 cores?</summary>

- The jobs are short (about 0.14 s each), so process start-up of about 0.2 s is large next to them.
- The longest single call (0.15 s) is a floor on the pool time. Pool time was 0.36 s, so most of the rest was overhead.
- Longer jobs would hide the overhead and the speedup would rise towards the job count.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why do coroutines beat threads at 5,000 waiting tasks?</summary>

- A thread needs its own stack and is scheduled by the operating system, so thousands of them cost memory and time (0.42 s in the measurement).
- A coroutine is a small object on one thread and the event loop switches between them cheaply (0.12 s).
- Both only help when the tasks wait. Neither speeds up computation.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A job gets 100 GB of data and you use a `ProcessPoolExecutor` with 8 workers. Name three things you must handle yourself that Dask handles.</summary>

- Splitting the data into pieces that fit in memory, and sending each piece to a worker.
- Combining the partial results into one answer.
- Seeing what is running and what failed. The pool has no dashboard.
- Also: running on more than one machine. The pools stay on one machine.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Using the idea of overhead, give a rule for when a process pool is worth it.</summary>

- It is worth it when the work per task is much larger than the cost of starting a process and moving the task's data.
- With $n$ tasks of time $t$ on $w$ workers, parallel time is about $\lceil n/w \rceil t + \text{overhead}$ against serial $n t$.
- If $t$ is 0.14 s and overhead is about 0.2 s, six tasks barely pay back.
- If $t$ is 0.4 s, they do.

</details>

## Go deeper

- Python standard library documentation for `concurrent.futures`: `https://docs.python.org/3/library/concurrent.futures.html` (the pictured page is version 3.13.3).
- Python documentation for `asyncio` and for `multiprocessing`, for coroutines and for process start methods.
- Dask documentation: `https://dask.org`.
- Course chapters: [Throughput and latency](/docs/bits/ml-system-optimization/session-1/throughput-and-latency), [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model) and [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).

## Check yourself

- I can explain why a plain Python script uses one core and what that wastes.
- I can tell concurrency from parallelism with the chef analogy.
- I can say what the GIL stops and what it does not stop.
- I can choose a thread pool or a process pool for a task and predict whether it will speed up.
- I can say what a future is and why `as_completed` returns results in finishing order.
- I can name the limits of `concurrent.futures` that Dask removes.

## Where to go next

- Next chapter: [Dask: lazy evaluation, collections and schedulers](/docs/bits/ml-system-optimization/webinar/web1/dask-concepts).
- Related: [Throughput and latency](/docs/bits/ml-system-optimization/session-1/throughput-and-latency) for why waiting time and compute time are different problems.
