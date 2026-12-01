---
id: bits-mlsom-s3-numa-threads
title: "NUMA, on-chip interconnects, cache coherence and threads"
sidebar_label: "3 · NUMA, coherence, threads"
sidebar_position: 3
slug: /bits/mlso-madhusudhanan/session-3/numa-coherence-threads
description: "Non-uniform memory access, ring and mesh networks on a chip, why cores must agree on one value of shared data, and processes, threads, scheduling and oversubscription with a queue simulation."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Cores on one chip must be wired together, must agree on the latest value of shared data, and must be given threads in a number the hardware can actually run.

:::note Source and status
- Class of Prof. Madhusudhanan B, 22 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Slides: the interconnect, coherence and thread slides of the session deck (`Ses-3.pptx` by Praveenkumar Gopagoni, read from the longer text version of the same deck).
- Every code block was run with Python 3; every printed number is quoted from that run.
- The false-sharing and thread life-cycle material is on the slides and was only touched in passing; it is marked where it appears.
- Related notes of the other set: [Threads, pipelines, SIMD and MIMD](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd).
:::

:::tip Before you start
- You should know caches and memory bandwidth: see [Cores, caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
- You should know speedup: see [Session 1](/docs/bits/mlso-madhusudhanan/session-1/before-you-start).
- Reading time: about 40 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - explain NUMA and why two processors should not share work carelessly;
  - compare ring, mesh and crossbar by links and average distance;
  - explain a stale value and the role of locks;
  - tell a process from a thread and compute the core share of a thread.
:::

## In 30 seconds

- Two processors in a server each own some memory; reaching the other one's memory is slower.
- Everyday example: a Google Maps dot updates every few seconds, so a driver sees where the car was a moment ago; a fighter jet needs updates much faster.
- Analogy: cores on a ring pass data like a relay; on a mesh like city streets; a crossbar would be a private road between every pair, too costly to build.
- A thread is one worker inside a program; more workers than cores only add waiting.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| NUMA | Non-uniform memory access: memory near a core is faster than memory near another | Core of processor 1 reading RAM of processor 2 |
| Ring, mesh, crossbar | Ways to wire cores together | A ring of 8 nodes has 8 links |
| Network on chip | Routers and links inside a processor | A tiny internet on the die |
| Cache coherence | All cores see the latest value of shared data | Core 2 must not read an old value |
| Stale data | An old value used after it was updated | A map dot 10 seconds late |
| Lock, mutex | A guard so that one thread changes data at a time | A key to one room |
| Process | A running program with its own memory | One browser |
| Thread | The smallest unit that runs inside a process | A download inside the browser |

## NUMA and the memory bandwidth ceiling

- Two processors, each with its own cores, communicate through non-uniform memory access (NUMA).
  - That communication can be fast.
- The plot of the bandwidth ceiling: with 96 cores all wanting data, the data has to be pushed by DRAM, and the bandwidth saturates.
  - See the saturation chart in the previous chapter: the idealised limit is about 23 times speedup for an assumed 20 GB/s per core.
- Deck detail: in a two-socket server each CPU has its own controller and DRAM; reaching the other socket's memory crosses an inter-socket link and is slower.
- This is the difference between the motherboards of servers and workstations.
  - A workstation can be called a personal server; a workstation motherboard, a server motherboard and the third type differ in bandwidth and channels.
- With more bandwidth and more channels the server board is more expensive.

## How cores are connected: ring, mesh and crossbar

- How do we connect the cores, and connect memory and the other components with each other?
- The easiest ways are the ring and the mesh network.
- Ring:
  - one of the most popular methods; physically it is a ring and data travels around it;
  - it is great with a small number of nodes;
  - with many nodes data has to travel and travel to reach its destination;
  - with 8 nodes there are 8 links.
- Alternatively, a 2D mesh:
  - popular since 2017 with the Intel Xeon architecture;
  - nowadays a network on chip (NoC) is also used, which acts like a router.
  - Think of a ChatGPT query: it goes through the network to the server and comes back; a NoC does that inside the chip.
- Average distance (hops) for $N$ nodes:
  - for a ring it depends on $N$ divided by four, roughly $N/4$;
  - for a mesh it grows as the square root of $N$.
- Link counts:
  - a $4 \times 4$ mesh has 24 links (count them: rows and columns);
  - an $8 \times 8$ mesh has 112 links.
- Crossbar:
  - a direct connection from every component to every other;
  - today almost impossible to build for many cores, since its crosspoints grow as $N^2$;
  - it may be built for very specific applications, such as a satellite, or a missile system where the core is designed for a fast response;
  - the mesh is the best compromise between the ring and the crossbar.
- Deck extras: the ring bus has been used in Intel client CPUs since 2011; a 64-node crossbar has 4,096 crosspoints.

```python
from collections import deque

def mean_hops(adj):
    total = 0
    pairs = 0
    for src in adj:
        dist = {src: 0}
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        total += sum(dist.values())
        pairs += len(dist) - 1
    return total / pairs

def ring(n):
    return {i: {(i - 1) % n, (i + 1) % n} for i in range(n)}

def mesh(k):
    adj = {}
    for r in range(k):
        for c in range(k):
            nb = set()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < k and 0 <= cc < k:
                    nb.add(rr * k + cc)
            adj[r * k + c] = nb
    return adj

def links(adj):
    return sum(len(v) for v in adj.values()) // 2

print("topology   nodes  links  mean hops")
for name, adj in (("ring 8", ring(8)), ("mesh 4x4", mesh(4)), ("ring 64", ring(64)), ("mesh 8x8", mesh(8))):
    print(f"{name:9s} {len(adj):5d} {links(adj):6d} {mean_hops(adj):10.2f}")
print("crossbar 64 nodes: crosspoints", 64 * 64, "hops 1")
```

**Reading the output**

- Ring of 8: 8 links, average 2.29 hops; $4 \times 4$ mesh: 24 links, 2.67 hops.
- At 64 nodes: ring 64 links with 16.25 hops, which is about $N/4 = 16$; $8 \times 8$ mesh 112 links with 5.33 hops.
- Crossbar of 64: 4,096 crosspoints, 1 hop.
- The mesh holds the hop count to grow like $\sqrt{N}$, so it scales to many cores; at 8 nodes the ring is still as good.
- A wrong value would be a ring hop count that falls with more nodes.

**Line by line**

- `mean_hops` runs a breadth-first search from every node and averages the shortest distances.
- `links` counts each undirected link once by halving the neighbour total.

## Cache coherence: the right data, not the stale data

- Our data must be coherent: an update has to be seen, and must not become stale.
- Analogy 1: tracking your distance on Google Maps while travelling.
  - What you see is not real time: the map may refresh every 3, 5 or 10 seconds.
  - Driving for 10 seconds, the car moves; some simulation can make the dot slide, but the real latitude and longitude update every 10 or 15 seconds.
  - For a flight the update must be faster.
- Analogy 2: a fighter aircraft with another fighter aircraft nearby and a missile to be fired.
  - The split-second decision of the pilot matters, but as the speed grows, the update of the data has to get faster too, or the data becomes stale.
- In cache coherence the right data must be seen by every core:
  - core 1 keeps updating data that core 2 is using;
  - for a couple of cache misses core 1 cannot publish the update, and core 2 does not know it;
  - algorithms can check whether data is stale, so the old value is left and the new one processed;
  - using the old value is using stale data.
- With 48 cores working on one application, stale data is a challenge.
- Why does it happen?
  - A data line has to become free first.
  - So this is called a communication bottleneck.
- The picture: one value is computed on core 0 and another core needs it; if it does not arrive in time there is a problem.
- Writing the data has its own challenge: where, and by whom?
  - The tools are locks and mutexes; the details are not needed here, but know that they are the challenges.

### From the slides: MESI and false sharing

- Coherence protocols such as MESI mark each cached line Modified, Exclusive, Shared or Invalid; before a core writes a shared line, the other copies are invalidated over the interconnect.
- Coherence acts on whole lines of 64 bytes.
  - If threads update different variables in the same line, every write still invalidates the line in the other caches, although no data is really shared: false sharing.
- One line holds $k = L/s$ elements, with $L$ the line size and $s$ the element size.
- In words: the number of threads that can fight over one line is the line size divided by the element size.
- Worked example: 8-byte counters, one per thread, in one array: $k = 64/8 = 8$ threads contend for one line.
- Each update then misses to the interconnect (tens of ns) instead of hitting L1 (about 1 ns).
- Fix: give each counter its own line by padding, or sum locally and write once.

```python
line_bytes = 64
counter_bytes = 8
per_line = line_bytes // counter_bytes
local_ns = 1
remote_ns = 50
print("threads contending for one line:", per_line)
print(f"unpadded update: about {remote_ns} ns, padded update: about {local_ns} ns, ratio {remote_ns / local_ns:.0f}")
padded_bytes = per_line * line_bytes
packed_bytes = per_line * counter_bytes
print("memory used by 8 counters packed:", packed_bytes, "bytes, padded:", padded_bytes, "bytes")
```

**Reading the output**

- 8 threads contend for one line.
- Assuming 50 ns for a contended update and 1 ns for a private one, padding is worth a 50-times faster update (the 50 ns is an assumption within the "tens of ns" of the deck).
- The price: 8 counters take 64 bytes packed but 512 bytes padded.

**Line by line**

- `line_bytes // counter_bytes` is the formula above.
- The two latencies are assumptions, not measurements.

## Processes and threads

- Whenever a program runs, it can be called a process.
- A process can be broken down into subtasks called threads.
- A thread is the smallest unit that can run.
- In a core, especially on Xeon processors, hardware supports hyper-threads: 48 cores can give 96 threads, so each core runs 2 threads concurrently.
- Virtual threads can also be created in software.

### Why many threads help: a cloud example

- In a high-performance cloud server you may run an application that pulls out results based on a roll number.
- People ask from the internet, and their requests go to a queue.
  - If the queue becomes full, the system may crash, depending on the design.
  - Or the waiting time becomes longer, and even then no output arrives: a timeout error.
- With more threads, each thread takes up a request, computes the output and pushes it back.
- A simulation of 1,000 requests arriving 1 ms apart, each taking 20 ms, a patience of 200 ms and a queue limit of 100:

```python
import heapq

def serve(requests, workers, service_ms, patience_ms, queue_limit):
    free_at = [0.0] * workers
    heapq.heapify(free_at)
    starts = []
    served = timed_out = dropped = 0
    last_finish = 0.0
    for i in range(requests):
        arrive = float(i)
        starts = [s for s in starts if s > arrive]
        if len(starts) >= queue_limit:
            dropped += 1
            continue
        earliest = heapq.heappop(free_at)
        start = max(arrive, earliest)
        if start - arrive > patience_ms:
            timed_out += 1
            heapq.heappush(free_at, earliest)
            continue
        finish = start + service_ms
        heapq.heappush(free_at, finish)
        starts.append(start)
        served += 1
        last_finish = max(last_finish, finish)
    return served, timed_out, dropped, last_finish

print("workers  served  timed out  dropped  last finish (ms)")
for workers in (1, 4, 16, 20, 64):
    s, t, d, f = serve(1000, workers, 20.0, 200.0, 100)
    print(f"{workers:7d} {s:7d} {t:10d} {d:8d} {f:17.0f}")
```

**Reading the output**

- With 1 worker only 60 requests are served and 940 time out.
- With 4 workers 240 are served, 760 time out.
- With 16 workers the queue overflows: 900 served, 100 dropped (the crash case).
- With 20 workers all 1,000 are served and the last request finishes at 1,019 ms; 64 workers do no better.
- Twenty is the number of requests in flight: one request per ms times 20 ms of service. Workers beyond that sit idle.

**Line by line**

- `heapq` keeps the time at which each worker becomes free; the earliest free worker takes the next request.
- `starts` holds the start times of accepted jobs; a job whose start is still ahead is still waiting in the queue.
- A timed-out request is not served and does not occupy a worker.

### Process against thread

| Feature | Process | Thread |
| --- | --- | --- |
| Meaning | An independent program | A subset of a process working on one component of it |
| Memory | Has its own address space, locked for the process | Shares the process's memory |
| Creation | Costly | Created extremely fast, on the fly |
| Context switch | Expensive | Cheaper |
| Communication | Inter-process communication, using shared memory | Direct through shared memory |
| Failure | Isolated | May affect the whole process |

- If two threads each need a lot of memory and what the process was given is not sufficient, there will be contention.
- How you write your program efficiently decides how these differences play out.
- In standard CPython the global interpreter lock prevents threads from running Python code fully in parallel; PyTorch data loaders use worker processes for that reason.

### From program to running thread

- The steps below are exactly what happens inside the system.
  1. The program is compiled to an executable and stored on disk.
  2. The user launches it; the operating system loads it into RAM as a process.
  3. The process creates threads; runnable threads join the scheduler's queue.
  4. The scheduler selects the next thread; the CPU runs it.
  5. When the time slice ends, preemption and a context switch swap in another thread.
- It is more like batch processing: the CPU gives a time slice, and the application must use it.
  - Two threads may share one processor, so time sharing is used.
- Preemption means a thread gets a very small slice of time; even if it does not finish, it is thrown out and the next one runs.

<Infographic src="/img/bits-mlso-m/s3-program-to-running-thread.png" alt="Diagram: a program on disk is instantiated as a process in RAM, its threads are collected in a table with priorities, and the scheduler selects one for the CPU" caption="A program becomes a process, its threads are queued, and the scheduler decides which runs. Preemption and a context switch swap threads." />

### Thread life cycle

```mermaid
stateDiagram-v2
  [*] --> New
  New --> Ready: start
  Ready --> Running: dispatch
  Running --> Ready: preempted
  Running --> Blocked: waits for I/O, lock or event
  Blocked --> Ready: wake
  Running --> Terminated: exit
```

- A thread object is created and resources are allocated; once everything is ready it goes to the ready state.
- It runs; preemption sends it back to ready, or it is blocked while waiting for data.
- When everything is done, the thread exits.
- A blocked thread never returns directly to running: it goes to ready first.
- Only a running thread uses a core.

### Questions that came up

- How are threads created?
  - Through separate instructions; many are supported by the operating system itself and by the programming language.
  - In Java you can create threads dynamically and add a priority.
  - The operating system and the language are both optimised for this, in a similar way to matrix work on a GPU.
- Why not simply create thousands of software threads?
  - The hardware thread is the gold standard.
  - Python does not let you create threads freely; in Java you can create 1,000 threads on one core.
  - It is easy, but it is not important; creating many threads on one core is a poor programming paradigm and becomes a bottleneck.
  - A young engineer with no knowledge of the hardware will create many threads; it is finally time slicing, and the delay stays the same.
- Only a running thread uses a core, and that is where the problem starts.
  - It runs on a single core, but it can also use multiple cores; this is how you design it.
  - Systems with 500 threads on a single core do not give credible outcomes.
  - From Amdahl's law this does not work: the thread waits in the ready state to run.
- Can the number of cores be programmed?
  - It can be programmed dynamically: if a core is available, write the program to use several cores.
  - The programming language and operating system take care of most of it today.
- Who decides the number of cores?
  - The physical hardware: a 48-core Xeon limits you to 48 cores and 96 threads.
  - The operating system may need a couple of cores, so one may plan to use, say, 36 cores.
  - Memory also becomes important: hardware limitations are everywhere.

### Core share and oversubscription

- Four threads on two cores: thread 1 runs on core 0, thread 2 on core 1, thread 3 on core 0 and thread 4 on core 1, time sliced.
- The share of a core that each thread gets is

$$
\text{share} = \min\!\left(1, \frac{C}{T}\right)
$$

- Here $C$ is the number of cores and $T$ the number of runnable threads.
- In words: with more threads than cores each thread gets only its fraction of a core, and the operating system does the context switching.
- With time slice $q$ and switch cost $s$ the useful fraction is $q/(q+s)$.

```python
def core_share(threads, cores):
    return min(1, cores / threads)

def round_robin(threads, cores, slices):
    rows = [[] for _ in range(cores)]
    queue = list(range(1, threads + 1))
    for _ in range(slices):
        running = queue[:cores]
        queue = queue[cores:] + running
        for c, t in enumerate(running):
            rows[c].append(f"T{t}")
    return rows

for t, c in ((2, 2), (4, 2), (64, 8)):
    print(f"{t} threads on {c} cores: share per thread {core_share(t, c):.3f}")

print()
for c, row in enumerate(round_robin(4, 2, 4)):
    print(f"core {c}:", " ".join(row))

q, s = 1000, 5
print()
print(f"useful fraction with 1 ms slice and 5 us switch: {q / (q + s):.4f}")
```

**Reading the output**

- 2 threads on 2 cores: share 1.0; 4 threads on 2 cores: 0.5; 64 threads on 8 cores: 0.125.
- The timeline: core 0 alternates T1 and T3, core 1 alternates T2 and T4.
- A 1 ms slice with a 5 microsecond switch keeps 99.5% of core time useful; the refill of the cache costs more.
- Four threads on two cores finish no sooner than two batches of two.

**Line by line**

- `queue[:cores]` are the threads that run in this slice; `queue[cores:] + running` sends them to the back.
- `q / (q + s)` uses microseconds for both terms.

- Deck example of hidden oversubscription: libraries that start one thread per core, called from eight loader processes on an 8-core machine, create 64 compute threads; setting the thread count to one per worker restores $T = C$.
- Beyond the thread: the time to refill the cache.
  - Starting a thread and giving it a time slice does not help if the L1 cache does not have the data; one is back to square one.
- It is not one problem that creates the bottleneck, it is multiple problems; one has to look at the system holistically.
- Libraries exist to take this forward.

### Humans are the bottleneck

- The human is the bottleneck: we need to understand and program the hardware, which is what system-level programming is about.
- Application-level work is being done by cloud services and coding agents, yet this level still matters.
- Why do it on a Xeon if the problem is solved?
  - Many real problems have no ready solution; solutions are built from the problem statement up, using libraries such as AVX.
  - The real problem starts at the edge, where every clock cycle is optimised.
  - Code for satellite processors was written understanding every clock cycle: in space a system cannot afford to crash, and control-alt-delete is not an option.

## Common mistakes

- Mistake: "More threads always means more speed."
  - Why it feels right: each thread is a worker.
  - Instead: only $C$ threads run at once; extra threads wait in the ready queue and add switching.
- Mistake: "Putting cores of both processors on one job is free."
  - Why it feels right: all cores are equal.
  - Instead: the bus between processors becomes the limit; keep sharing work inside one processor.
- Mistake: "Two threads writing different variables cannot slow each other."
  - Why it feels right: no data is shared.
  - Instead: if they sit in one 64-byte line, the line ping-pongs; pad the data.
- Mistake: "The newest data is always visible."
  - Why it feels right: memory looks like one board.
  - Instead: an update must travel; use locks or coherent structures.

## Practice questions

:::note Added for this site
The recording had no quiz; these questions were written for these notes.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How many links does a ring of 8 nodes have, and a 4 by 4 mesh?</summary>

- Ring of 8: 8 links.
- $4 \times 4$ mesh: 24 links.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the core share of each thread with 6 threads on 4 cores?</summary>

- $\min(1, 4/6) = 0.667$ of a core each.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why is a crossbar rarely built for 64 cores?</summary>

- It needs $64 \times 64 = 4{,}096$ crosspoints, growing as $N^2$.
- A mesh needs 112 links and gives about 5.3 hops.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the request simulation, why do 64 workers do no better than 20?</summary>

- One request arrives per ms and each needs 20 ms, so at most 20 are in flight.
- The other 44 workers have nothing to do.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Four cores update eight 8-byte counters in one array, one counter per thread. How would you cut the contention, and what does it cost?</summary>

- Pad each counter to its own 64-byte line, or keep sums in locals and write once.
- Padding takes $8 \times 64 = 512$ bytes instead of 64.
- Local sums cost nothing extra and are usually better.

</details>

## Go deeper

- Hennessy and Patterson, Computer Architecture: A Quantitative Approach (a course reference; not re-opened).
- See also the other set: [Threads, pipelines, SIMD and MIMD](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd).

## Check yourself

- I can explain NUMA and the cost of using both processors for one job.
- I can compare ring, mesh and crossbar by links and hops.
- I can describe a stale value and name locks and mutexes.
- I can compute the core share of a thread and say why oversubscription adds switching, not speed.

## Where to go next

- Next: [Pipelining, SIMD and MIMD](/docs/bits/mlso-madhusudhanan/session-3/pipelines-simd-mimd).
- Related: [Cores, caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
