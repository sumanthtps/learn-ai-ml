---
id: bits-mlso-s3-threads-pipelines
title: "Threads, pipelining, SIMD, MIMD and the multi-core performance model"
sidebar_label: "3 · Threads, pipelines, SIMD"
sidebar_position: 3
slug: /bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd
description: "Threads and their life cycle, scheduling and oversubscription, the five-stage instruction pipeline with speedup and hazards, SIMD and MIMD execution, and an Amdahl model with synchronisation and memory overheads."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Threads share one memory and need a scheduler, pipelines raise throughput but not latency, SIMD does one operation on many data items, MIMD does different operations on different data, and real speedup is capped by the serial part plus synchronisation and memory overheads.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows the class meeting of 15 November 2026 and deck 3, from thread-based programming to the performance model for multi-core.
- Every code block was run with Python 3 and numpy; every printed number is quoted from that run.
- The scheduler timeline and the SIMD loop are simulations written for these notes; the lane counts and instruction counts are the deck's.
:::

:::tip Before you start
- You should know cores, caches and shared memory: see [Multi-core CPUs](/docs/bits/ml-system-optimization/session-3/multicore-cpus).
- You should know Amdahl's law, throughput and latency: see [Session 1 chapters](/docs/bits/ml-system-optimization/session-1/before-you-start).
- You should know data-level and task-level parallelism: see [Session 2 chapters](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Reading time: about 45 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - describe a thread and its five states;
  - compute core share and context-switch efficiency;
  - draw a five-stage pipeline and compute its speedup;
  - compute SIMD lane counts and instruction counts;
  - tell SIMD from MIMD;
  - predict speedup with synchronisation and memory overhead.
:::

## In 30 seconds

- A thread is one path of execution inside a program; threads of one program share its memory.
- Everyday example: two people editing one shared document are two threads of one process; two people with separate copies are two processes.
- Analogy: a pipeline is a car wash with five stations; once full, a car leaves every station-time even though each car still spends five station-times inside.
- SIMD is one instruction shouted to a row of workers who each handle their own item.
- MIMD is each worker following their own instructions.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Thread | Smallest unit of execution the OS schedules | A loader thread |
| Process | Running program with its own memory | One browser tab |
| Context switch | Save one thread's state, restore another's | Time slice ends |
| Oversubscription | More runnable threads than cores | 64 threads on 8 cores |
| Pipeline stage | One step of instruction execution | IF, ID, EX, MEM, WB |
| CPI | Clock cycles per instruction | 1.15 |
| SIMD | Single instruction, multiple data | One add on 8 floats |
| MIMD | Multiple instructions, multiple data | Four cores, four different jobs |
| Lane | One slot of a SIMD register holding one element | 8 lanes in 256 bits |

## Big picture

```mermaid
flowchart TD
  P["Program on disk"] --> PR["Process in RAM"]
  PR --> T["Threads"]
  T --> RQ["Ready queue"]
  RQ --> S["Scheduler"]
  S --> C["Core: pipeline stages"]
  C --> V["SIMD lanes inside the core"]
```

## Thread-based programming

### The idea

- A thread is the smallest unit of execution that the operating system schedules.
- A thread is a set of instructions, one execution path within a program.
- A process may contain one or more threads, so several tasks of one application run concurrently.
- Threads of a process share its address space and resources.
  - This gives efficient communication with low overhead.
- On a multi-core CPU, threads can run simultaneously on different cores.
- Multithreading is common in parallel computing, operating systems and high-performance computing (HPC).

<Infographic src="/img/bits-mlso/s3-threads-in-one-process.png" alt="A circle labelled Process containing two wavy lines labelled Thread 1 and Thread 2, with a time arrow" caption="Thread 1 and Thread 2 run concurrently as independent execution paths inside one process; they share the memory of the process." />

### Threads on a multi-core CPU

- Threads 1 and 2 run concurrently as independent execution paths.
- They share the memory of the process: fast communication and data exchange.
- On a multi-core CPU, core 0 runs thread 1 and core 1 runs thread 2.
- Both use one shared address space: code, heap and globals.
  - The heap is the memory area from which a program allocates memory while it runs.
- Example: in one application, thread 1 downloads file A while thread 2 downloads file B, at the same time.

### Process against thread

| Feature | Process | Thread |
| --- | --- | --- |
| Definition | Independent program | Lightweight unit in a process |
| Memory | Own address space | Shares the process's space |
| Resource sharing | No memory shared | Shares memory, resources |
| Creation cost | High | Low |
| Context switch | Expensive | Faster, cheaper |
| Communication | IPC (inter-process communication) | Shared memory |
| Failure impact | Usually isolated | May affect the whole process |
| Typical usage | Independent apps | Parallel tasks in one app |

- Threads share memory for cheap communication; processes isolate memory for safety.
- In standard (GIL-enabled) CPython, the global interpreter lock (GIL) prevents threads from running Python code fully in parallel.
- PyTorch's DataLoader can use worker processes (`num_workers > 0`) to parallelise data loading and preprocessing.

## From program to running thread

1. Program: source code is compiled into an executable.
2. Storage: the executable is stored on disk (SSD or HDD).
3. Execution: the user launches the program.
4. Loading: the OS loads it from disk into RAM.
5. Process: it becomes a running process with its own memory and resources.
6. Threads: the process creates one or more threads.
7. Ready queue: runnable threads join the scheduler's queue.
8. Scheduling: the scheduler selects the next thread by priority and policy.
9. CPU execution: the thread runs through fetch, decode and execute (first the instruction is fetched, then understood, then carried out).
10. Preemption: the CPU switches when the time slice expires or a higher-priority thread arrives.
    - Preemption means the running thread is stopped temporarily so another can run.
11. Context switch: the current thread's state is saved; the next one's is restored.
12. Completion: the process runs until it finishes or is terminated.

<Infographic src="/img/bits-mlso/s3-program-to-running-thread.png" alt="Diagram: a program on disk is instantiated as a process in RAM, its threads are collected in a table with priorities, and the scheduler selects one for the CPU, with preemption and context switch" caption="Program on disk, instantiated as a process in RAM, threads in a table of pointers and priorities, a scheduler (part of the OS) that selects the next thread. Preemption and a context switch swap threads." />

- The five parts of the picture:
  1. Program: the executable's instructions on disk.
  2. Instantiate: the OS loads it into RAM as a process with its own memory.
  3. Thread table: pointers to runnable threads and their priorities.
  4. Scheduler (part of the OS): selects the next thread; preemption and a context switch swap threads.
  5. Execute: the selected thread runs on the CPU.
- A program becomes a process, its threads are queued, and the scheduler decides which one runs.

## Thread life cycle

- Five states:
  - New: the thread object is created, resources are allocated, not yet started.
  - Ready: in the ready queue, ready to execute, waiting for a CPU.
  - Running: executing instructions on a CPU core.
  - Blocked: waiting for I/O, a lock or an event; also sleeping.
  - Terminated: the thread exits and its resources are released.
- Six transitions:
  1. `start()`: a created thread with allocated resources enters Ready.
  2. Dispatch: the CPU scheduler moves a Ready thread to Running on a core.
  3. Preempt: the time slice ends or a higher-priority thread arrives; back to Ready.
  4. Block: the thread waits for I/O, a lock or an event, or sleeps.
  5. Wake: the resource is available or the event completed; back to Ready, never directly to Running.
  6. Exit: execution finished; the thread terminates and releases its resources.
- Only a Running thread uses a core.
  - A loader thread blocked on a disk read frees its core for compute.
  - That is why data loading can overlap with training (task-level pipelining).
- A thread uses a core only while Running; Ready and Blocked threads consume no CPU time.

## Thread scheduling on multi-core

### The idea

- Thread scheduling assigns runnable threads to the available cores so that the processor is used efficiently.
- Single core: one thread runs at a time; time slicing gives the illusion of concurrency.
- Multi-core: several threads run simultaneously on different cores: true parallelism.
- Load balancing: the work is spread across the cores for full utilisation.
- With $T$ runnable compute-bound threads on $C$ cores, each thread receives on average

$$
\text{core share per thread} = \min\!\left(1,\ \frac{C}{T}\right)
$$

- In words: a thread never gets more than one core, and when threads outnumber cores each gets a fraction.

### Oversubscription

- When $T > C$ (oversubscription), the OS context-switches threads across the cores.
- With time slice $q$ and switch cost $s$, the useful fraction of core time is

$$
\eta = \frac{q}{q + s}
$$

- In words: the share of each slice-plus-switch period that does real work.
- Worked example: $q = 1$ ms, $s = 5\ \mu$s gives $\eta = 1000/1005 \approx 99.5\%$.
- Refilling the caches after a switch costs more than the switch itself.

### Four threads on two cores, time-sliced

1. Core 0 runs T1, then T3, then T1, then T3.
2. Core 1 runs T2, then T4, then T2, then T4.
3. Each thread gets half a core by the formula ($C/T = 2/4$).
4. Four threads finish no sooner than two batches of two.

### Example: hidden oversubscription

- OpenMP-based libraries typically start one thread per core.
- Eight loader processes on an 8-core machine, each calling such a library, create $8 \times 8 = 64$ compute threads.
- Setting `OMP_NUM_THREADS=1` in the workers restores $T = C$.
- Runnable threads beyond the core count add switching, not speed.

```python
LEGAL = {
    ("new", "start"): "ready",
    ("ready", "dispatch"): "running",
    ("running", "preempt"): "ready",
    ("running", "block"): "blocked",
    ("blocked", "wake"): "ready",
    ("running", "exit"): "terminated",
}

state = "new"
for event in ("start", "dispatch", "preempt", "dispatch", "block", "wake", "dispatch", "exit"):
    state = LEGAL[(state, event)]
    print(f"{event:9s} -> {state}")
print("a blocked thread can be dispatched directly:", ("blocked", "dispatch") in LEGAL)

def share(t, c):
    return min(1.0, c / t)

def efficiency(q, s):
    return q / (q + s)

print("T = 4, C = 2: share per thread =", share(4, 2))
print("T = 1, C = 2: share per thread =", share(1, 2))
print("q = 1 ms, s = 5 us: eta =", round(efficiency(1000.0, 5.0) * 100, 1), "%")
print("q = 10 us, s = 5 us: eta =", round(efficiency(10.0, 5.0) * 100, 1), "%")

cores, threads, quanta = 2, ["T1", "T2", "T3", "T4"], 4
queue = list(threads)
for slot in range(quanta):
    running = [queue.pop(0) for _ in range(cores)]
    queue.extend(running)
    print(f"slot {slot + 1}: core 0 runs {running[0]}, core 1 runs {running[1]}")

workers, per_worker = 8, 8
print("hidden oversubscription:", workers * per_worker, "compute threads on", per_worker, "cores")
print("with OMP_NUM_THREADS=1:", workers * 1, "compute threads on", per_worker, "cores")
```

```text
start     -> ready
dispatch  -> running
preempt   -> ready
dispatch  -> running
block     -> blocked
wake      -> ready
dispatch  -> running
exit      -> terminated
a blocked thread can be dispatched directly: False
T = 4, C = 2: share per thread = 0.5
T = 1, C = 2: share per thread = 1.0
q = 1 ms, s = 5 us: eta = 99.5 %
q = 10 us, s = 5 us: eta = 66.7 %
slot 1: core 0 runs T1, core 1 runs T2
slot 2: core 0 runs T3, core 1 runs T4
slot 3: core 0 runs T1, core 1 runs T2
slot 4: core 0 runs T3, core 1 runs T4
hidden oversubscription: 64 compute threads on 8 cores
with OMP_NUM_THREADS=1: 8 compute threads on 8 cores
```

**Reading the output**

- The state machine walks the whole life cycle; `blocked` can only go to `ready`, never straight to `running`.
- Core share with $T = 4$, $C = 2$ is 0.5; with one thread it is capped at 1.0.
- $\eta$ is 99.5% for $q = 1$ ms and $s = 5\ \mu$s, and 66.7% for $q = 10\ \mu$s.
- The line `a blocked thread can be dispatched directly: False` confirms that a woken thread must go through Ready.
- The timeline shows T1 and T2 together, then T3 and T4, repeating: two batches of two.
- Hidden oversubscription: 64 compute threads on 8 cores, restored to 8 by one thread per worker.
- A wrong value would be a share above 1.0.

**Line by line**

- `LEGAL` maps (state, event) to the next state; a missing key means the transition is illegal.
- `queue.pop(0)` takes the next waiting thread; `queue.extend(running)` puts the finished slice at the back, which is round-robin.

**Failure case**

- A shorter time slice improves responsiveness but lowers $\eta$; with $q = 10\ \mu$s and $s = 5\ \mu$s, $\eta$ is only 66.7%.

## Pipelining

### Why pipelining

- Instruction pipelining improves performance by executing several instructions at once, each at a different stage.
- Instead of waiting for one instruction to finish before starting the next, the processor divides execution into stages.
- Different instructions occupy different stages at the same time.
- This exploits instruction-level parallelism (ILP) and raises throughput without duplicating the whole processor.

### Without pipelining

- Each instruction completes all steps before the next begins: I1 completes, then I2, then I3.
- Only one instruction is processed at any instant.
- Result:
  - poor hardware utilisation and idle functional units;
  - lower instruction throughput and longer execution time.

### Executing an instruction

| Stage | Action |
| --- | --- |
| Fetch | Move the next instruction (tracked by the programme counter) to a register |
| Decode | Identify the operator and the data addresses |
| Load | Move data into registers, if needed |
| Execute | Perform the operation |
| Store | Move the result to memory |

- If separate circuitry is built for each stage, and every stage takes the same time, instructions can be pipelined.
- At one cycle per stage, throughput rises from 1 instruction per 5 cycles to 1 per cycle.
- Does turnaround (response) time improve too? The speedup section below answers it.

### The five-stage pipeline

- Modern RISC (reduced instruction set computer) processors divide execution into five stages, separated by pipeline registers:
  1. IF, instruction fetch: read the instruction addressed by the programme counter.
  2. ID, instruction decode: identify the operation and read source registers.
  3. EX, execute: perform the ALU operation or compute an address.
  4. MEM, memory access: load or store data.
  5. WB, write back: write the result to the register file.
- MEM covers both the Load and Store steps of the previous table; WB returns results to registers.

For $n$ instructions in $k$ stages with clock cycle $\tau$:

$$
T_{\text{pipe}} = (k + n - 1)\,\tau, \qquad T_{\text{no pipe}} = n\,k\,\tau
$$

- In words: the first instruction needs $k$ cycles to come out, and each later one adds a single cycle.

### Five instructions in a five-stage pipeline

1. Rows are instructions I1 to I5; columns are clock cycles; each cell is the stage the instruction occupies.
2. Down a column is the overlap: in cycle 5 all five stages work on five different instructions.
3. Along a row: each instruction still spends five cycles, so its own latency is unchanged.
4. The staircase ends in cycle 9, which is $k + n - 1 = 9$, against $n k = 25$ without pipelining.
5. Overlapping the stages turns 25 cycles into 9 for five instructions.

### The pipeline cycle by cycle

| Cycle | Pipeline activity | Status |
| --- | --- | --- |
| 1 | I1 in IF | I1 enters and is fetched; one stage active |
| 2 | I1 in ID, I2 in IF | Two instructions processed at once |
| 3 | I1 in EX, I2 in ID, I3 in IF | Three stages active |
| 4 | I1 in MEM, I2 in EX, I3 in ID, I4 in IF | Almost full |
| 5 | I1 in WB, I2 in MEM, I3 in EX, I4 in ID, I5 in IF | Fully occupied; I1 completes |
| 6 | I2 in WB, I3 in MEM, I4 in EX, I5 in ID | I2 completes |
| 7 | I3 in WB, I4 in MEM, I5 in EX | I3 completes; the pipeline begins to drain |
| 8 | I4 in WB, I5 in MEM | I4 completes |
| 9 | I5 in WB | I5 completes; the pipeline is empty |

- Cycles 1 to 4 are the fill phase: one new instruction enters per cycle.
- Cycle 5 is the full pipeline: all five stages are occupied and I1 completes, the first result after $k = 5$ cycles.
- Cycles 6 to 9 are the drain phase: no new instruction enters; one completes per cycle until the pipeline is empty.
- In long streams the fill and drain happen once, so throughput approaches one instruction per cycle.
- After the fill phase, one instruction completes every clock cycle.

### Pipeline registers and the clock

- Between every two stages sits a pipeline register: a small storage unit.
- Its jobs:
  - store intermediate results;
  - synchronise data between stages;
  - separate combinational logic;
  - let each stage work independently.
- Picture: Logic A, register, Logic B, register, Logic C, register, with one clock wired to all registers.
- How it works:
  1. Combinational logic computes its stage's result from the value in its input register; its delay sets the stage time.
  2. On each clock edge the register captures that result and holds it steady for the next stage.
  3. One clock drives every register, so all stages advance together.
  4. The clock period must exceed the slowest stage plus the register delay.

### Clock cycle time

- A clock cycle is the basic unit of time in which the processor's components perform their tasks, synchronised with the clock signal.
- Each instruction is divided into a sequence of clock cycles.
- Clock cycle time is the duration of one full period between two consecutive clock pulses:

$$
T_{\text{cycle}} = \frac{1}{f}
$$

- $f$: the clock frequency in hertz.
- Example: $f = 2$ GHz gives $T_{\text{cycle}} = 1/(2 \times 10^9) = 0.5$ ns.
- In words: a faster clock means a shorter cycle.
- Each pipeline stage operates within one clock cycle, so reducing the cycle time increases instruction throughput, as long as the slowest stage still fits.
- Registers between stages let the pipeline advance once per clock cycle.

### Pipeline speedup and latency

From the two times above, the speedup of a $k$-stage pipeline for $n$ instructions is

$$
S(n) = \frac{n\,k}{k + n - 1}
$$

- In words: unpipelined cycles divided by pipelined cycles.
- Worked example with $n = 5$, $k = 5$: $S = 25/9 \approx 2.8$.
- As $n$ grows, $S$ approaches $k$: a 5-stage pipeline approaches 5 times and a 10-stage pipeline approaches 10 times.

<Infographic src="/img/bits-mlso/s3-pipeline-speedup-curves.png" alt="Speedup S(n) against number of instructions for k = 5 and k = 10 stages, both rising towards dashed limits of 5 and 10, with n = 5 marked at 2.8" caption="Each curve is S(n) = nk / (k + n - 1); dashed lines mark the limit k. Short streams lose to fill and drain: n = 5 gives only 2.8. Deeper pipelines raise the ceiling but lose more at every stall." />

### Throughput rises, latency does not

- Pipeline registers add delay to every stage.
- Worked example: a 5 ns instruction split into 5 stages of 1 ns plus 0.1 ns register overhead.
  1. The cycle is $1 + 0.1 = 1.1$ ns.
  2. Latency rises to $5 \times 1.1 = 5.5$ ns.
  3. Yet one instruction completes every 1.1 ns instead of every 5 ns.
  4. The throughput gain is $5/1.1 \approx 4.5$ times.
- Without pipelining, three instructions take $3 \times 5 = 15$ ns.
- With pipelining, I3 finishes at $5.5 + 2 \times 1.1 = 7.7$ ns.
- Each pipelined instruction takes longer (5.5 against 5 ns) but starts 1.1 ns after the previous one.
- Definitions:
  - throughput: number of instructions completed per unit time;
  - latency: time taken to complete only one instruction.
- Pipelining raises throughput, not the latency of a single instruction.

### Hazards

- A hazard is a problem that delays pipeline execution.
- Stalls arise from structural, data and control (branch) hazards.
- Clock cycles per instruction (CPI):

$$
\text{CPI} = 1 + \text{stall cycles per instruction}
$$

- With branches: $\text{CPI} = 1 + f_{\text{branch}} \cdot f_{\text{miss}} \cdot \text{penalty}$.
  - $1$: the ideal CPI, one cycle per instruction.
  - $f_{\text{branch}}$: the fraction of instructions that are branches.
  - $f_{\text{miss}}$: the fraction of branches that are mispredicted.
  - penalty: the stall cycles per misprediction.
- Worked example: 20% branches, 5% mispredicted, a 15-cycle penalty: $\text{CPI} = 1 + 0.2 \times 0.05 \times 15 = 1.15$.
- In words: even a small misprediction rate adds 15% to the time per instruction.

```python
STAGES = ["IF", "ID", "EX", "MEM", "WB"]

def schedule(n, k=5):
    rows = []
    for i in range(n):
        row = ["  .  "] * (n + k - 1)
        for s in range(k):
            row[i + s] = f"{STAGES[s]:^5}"
        rows.append(row)
    return rows

n, k = 5, 5
print("cycle   " + " ".join(f"{c + 1:^5}" for c in range(n + k - 1)))
for i, row in enumerate(schedule(n, k)):
    print(f"I{i + 1}      " + " ".join(row))

pipelined = k + n - 1
plain = n * k
print("pipelined cycles k + n - 1 =", pipelined, " unpipelined n*k =", plain)
print("speedup n*k/(k+n-1) =", round(plain / pipelined, 2))

for kk in (5, 10):
    print("k =", kk, [round(m * kk / (kk + m - 1), 2) for m in (1, 5, 20, 100, 10000)])

stage, reg = 1.0, 0.1
cycle = stage + reg
print("cycle:", cycle, "ns   latency:", 5 * cycle, "ns   throughput gain:", round(5.0 / cycle, 2))
print("3 instructions unpipelined:", 3 * 5.0, "ns   pipelined:", round(5 * cycle + 2 * cycle, 1), "ns")
print("2 GHz cycle time:", 1 / 2e9 * 1e9, "ns")
print("CPI:", 1 + 0.2 * 0.05 * 15)
```

```text
cycle     1     2     3     4     5     6     7     8     9  
I1       IF    ID    EX    MEM   WB     .     .     .     .  
I2        .    IF    ID    EX    MEM   WB     .     .     .  
I3        .     .    IF    ID    EX    MEM   WB     .     .  
I4        .     .     .    IF    ID    EX    MEM   WB     .  
I5        .     .     .     .    IF    ID    EX    MEM   WB  
pipelined cycles k + n - 1 = 9  unpipelined n*k = 25
speedup n*k/(k+n-1) = 2.78
k = 5 [1.0, 2.78, 4.17, 4.81, 5.0]
k = 10 [1.0, 3.57, 6.9, 9.17, 9.99]
cycle: 1.1 ns   latency: 5.5 ns   throughput gain: 4.55
3 instructions unpipelined: 15.0 ns   pipelined: 7.7 ns
2 GHz cycle time: 0.5 ns
CPI: 1.15
```

**Reading the output**

- The table is the cycle-by-cycle schedule: I1 leaves in cycle 5 and I5 in cycle 9.
- Pipelined 9 cycles against unpipelined 25: speedup 2.78.
- Speedup for $k = 5$ climbs 1.0, 2.78, 4.17, 4.81, 5.0 as $n$ grows from 1 to 10,000; for $k = 10$ it reaches 9.99.
- With a 1.1 ns cycle, latency is 5.5 ns and the throughput gain is 4.55; three instructions take 7.7 ns instead of 15.0 ns.
- A 2 GHz clock gives 0.5 ns; CPI is 1.15.
- A wrong value would be a speedup above $k$.

**Line by line**

- `row[i + s] = ...` places stage `s` of instruction `i` in cycle `i + s`, which is the staircase.
- `m * kk / (kk + m - 1)` is $S(n)$ with `m` instructions and `kk` stages.

**Failure case**

- With $n = 1$ the speedup is 1.0: a single instruction gains nothing, and a deeper pipeline only loses more at every stall.

import MlsoPipelineLab from '@site/src/components/viz/MlsoPipelineLab';

## Watch the pipeline fill and drain

<MlsoPipelineLab />

**What each control does**

- **Play, Step, Reset:** advance the pipeline one clock cycle.
- **instructions n:** how many instructions flow through (5 by default).

**Try it yourself**

1. Step to cycle 5.
   - All five stages are busy and I1 completes.
2. Play to the end with n = 5.
   - The staircase ends at cycle 9 = k + n - 1, against 25 cycles without a pipeline, a speedup of 2.78.
3. Set n = 1.
   - It takes 5 cycles, the same as no pipeline: overlap helps only when there are many instructions.

## SIMD and MIMD

### SIMD execution model

- Flynn's taxonomy classifies machines by their instruction and data streams.
- SIMD (single instruction, multiple data) executes the same instruction across multiple data elements.
- Key features:
  - suited to data-parallel applications;
  - lockstep execution: all processing elements perform the same operation at the same time.
- Examples of use: vector and matrix operations, image filters, audio processing, scientific computation.
- Hardware support: Intel AVX and Arm NEON vector units.
- GPUs use SIMT (single instruction, multiple threads):
  - threads execute in groups, typically warps on NVIDIA and wavefronts on AMD GPUs;
  - branch divergence can reduce efficiency.
- Picture: one common instruction pool feeds every processing unit (PU) of a vector unit; each PU takes its own element from the data pool.

<Infographic src="/img/bits-mlso/s3-simd-one-instruction-pool.png" alt="SIMD diagram: an instruction pool connected by one line to four processing units in a vector unit, each fed by a line from a data pool" caption="One instruction pool, many PUs: every processing unit of the vector unit receives the same instruction, each with its own element from the data pool. In SIMD, one instruction drives every PU in lockstep." />

### Vector addition: scalar against SIMD

- Given two vectors $A = [a_1\ a_2\ a_3\ a_4]$ and $B = [b_1\ b_2\ b_3\ b_4]$, one SIMD addition performs

$$
C = A + B = [a_1 + b_1,\ a_2 + b_2,\ a_3 + b_3,\ a_4 + b_4]
$$

- Scalar processing: one addition at a time, so 4 additions need 4 separate instructions.
- SIMD processing: all four lanes are added with 1 instruction.

$$
\text{speedup} = \frac{\text{number of scalar operations}}{\text{number of SIMD operations}} = \frac{4}{1} = 4
$$

- In words: the speedup equals the number of lanes, at best.
- So SIMD can theoretically give a 4 times improvement for operations that are fully parallelisable.
- The picture: scalar needs four instruction slots, the SIMD unit needs one.

### Wider registers, more lanes

- A lane is one slot of a SIMD register that holds one data element.
- The number of lanes is

$$
L = \frac{\text{register width}}{\text{element width}}
$$

- Worked example: a 256-bit register and 32-bit elements give $L = 256/32 = 8$ lanes.
- One SIMD instruction then processes all eight elements at once.
- The technologies: NEON, AVX2 and AVX-512 let CPUs process several data elements in a single instruction.
  - 4 FP32 lanes for 128-bit NEON, 8 for AVX2, 16 for AVX-512 (FP32 is a 32-bit floating-point number).
- For $n$ elements the instruction count is

$$
\left\lceil \frac{n}{L} \right\rceil
$$

- In words: round up the number of full register loads.
- Worked example: 1,000 floats with 8 lanes need $\lceil 1000/8 \rceil = 125$ instructions.
- Registers A and B each hold eight 32-bit floats; one `vaddps` adds all eight pairs and writes the eight sums to C.
- SIMD multiplies the work per instruction by the lane count $L$.

### MIMD execution model

- In MIMD (multiple instruction, multiple data), each processor or core can execute different instructions on different data.
- Key features: a flexible and versatile execution model, ideal for task-parallel workloads.
- Examples of use: operating systems, web servers, multithreaded applications.
- Hardware support: multi-core CPUs (Intel, AMD) and heterogeneous platforms such as Arm big.LITTLE.
- Memory organisation:
  - shared memory: multi-core CPUs, where threads communicate through memory;
  - distributed memory: clusters, where nodes exchange messages, for example with MPI.
- Picture: a separate instruction line goes into every PU, and each PU reads its own data.
  - The PUs run independently, with no lockstep.
  - One can branch while another waits for memory.
- Contrast with SIMD: there, one instruction line fed every PU of one vector unit.

<Infographic src="/img/bits-mlso/s3-mimd-own-instruction-streams.png" alt="MIMD diagram: an instruction pool with separate lines into two columns of processing units, and a data pool on the left feeding each unit" caption="MIMD: a separate instruction line into every PU, and each PU reads its own data. The PUs run independently with no lockstep." />

### MIMD: a formal view

- Assume $n$ processors $P_1, \ldots, P_n$.
- Each executes its own instruction $I_1, \ldots, I_n$ on different data $D_1, \ldots, D_n$, producing results $R_1, \ldots, R_n$.
- The independent results form a result vector:

$$
R = \begin{bmatrix} R_1(D_1) \\ R_2(D_2) \\ \vdots \\ R_n(D_n) \end{bmatrix}, \qquad R_i = f_i(D_i)
$$

- $f_i$: the computation run by processor $i$.
- In words: each processor works independently on its own data, and $f_i$ may differ for every processor.
- Example, four cores and four operations:
  - $P_1$ adds $A_1$ and $B_1$;
  - $P_2$ multiplies $A_2$ and $B_2$;
  - $P_3$ subtracts;
  - $P_4$ divides.
- The operations are independent, so all four cores execute simultaneously; one core would run them one after another.
- MIMD runs different functions on different data at the same time.

### SIMD against MIMD

| Aspect | SIMD | MIMD |
| --- | --- | --- |
| Instruction stream | Single | Multiple |
| Data stream | Multiple | Multiple |
| Synchronisation | High (lockstep) | Low (independent threads) |
| Control flow | Less flexible | Highly flexible |
| Hardware examples | Vector units (AVX, NEON) | Multi-core CPUs, clusters |
| Use cases | Matrix operations, signal processing | Web servers, OS-level tasks |
| Efficiency | High for regular data structures | High for diverse workloads |

- SIMD hardware carries data-level parallelism; MIMD carries task-level parallelism.
- GPUs use SIMT, a separate model, covered in the GPU chapter.

### Mathematical representation

- SIMD: a single instruction $I$ is applied to $D_1, \ldots, D_4$ at once:

$$
R_i = I(D_i), \quad i = 1, \ldots, 4
$$

  - $I$ is fetched and decoded once; the lanes apply it to all four data elements in the same cycle.
  - Every result has the form $I(D_i)$: the operation is identical, only the data differ.
- MIMD: instructions $I_1, \ldots, I_4$ operate independently on different data:

$$
R_i = I_i(D_i), \quad i = 1, \ldots, 4
$$

  - Each processor fetches its own $I_i$, so the operations may differ ($+$, $\times$, $-$, $\div$ in the four-core example).
  - No lockstep: each $R_i$ is ready when its own processor finishes.
- SIMD wins on uniform work; MIMD wins on diverse, branchy work.

```python
import math
import numpy as np

def lanes(register_bits, element_bits):
    return register_bits // element_bits

for name, bits in (("NEON", 128), ("AVX2", 256), ("AVX-512", 512)):
    print(f"{name:8s} {bits:3d} bits -> {lanes(bits, 32)} FP32 lanes")

L = lanes(256, 32)
n = 1000
print("instructions for", n, "floats with", L, "lanes:", math.ceil(n / L))
print("scalar instructions:", n, " speedup bound:", n / math.ceil(n / L))

a = np.arange(1, 9, dtype=np.float32)
b = np.arange(10, 90, 10, dtype=np.float32)
c = np.empty_like(a)
for start in range(0, len(a), L):
    c[start:start + L] = a[start:start + L] + b[start:start + L]
print("one vector add over", L, "lanes at a time:", c)
print("matches the element-wise sum:", bool(np.array_equal(c, a + b)))

ops = [np.add, np.multiply, np.subtract, np.divide]
x = np.array([6.0, 6.0, 6.0, 6.0])
y = np.array([2.0, 2.0, 2.0, 2.0])
mimd = [float(op(xi, yi)) for op, xi, yi in zip(ops, x, y)]
simd = np.add(x, y)
print("MIMD: four different operations:", mimd)
print("SIMD: one operation on four data items:", simd)
```

```text
NEON     128 bits -> 4 FP32 lanes
AVX2     256 bits -> 8 FP32 lanes
AVX-512  512 bits -> 16 FP32 lanes
instructions for 1000 floats with 8 lanes: 125
scalar instructions: 1000  speedup bound: 8.0
one vector add over 8 lanes at a time: [11. 22. 33. 44. 55. 66. 77. 88.]
matches the element-wise sum: True
MIMD: four different operations: [8.0, 12.0, 4.0, 3.0]
SIMD: one operation on four data items: [8. 8. 8. 8.]
```

**Reading the output**

- Lane counts: 4, 8 and 16 for 128, 256 and 512 bits.
- 1,000 floats need 125 instructions with 8 lanes; the speedup bound is 8.0 against 1,000 scalar instructions.
- The chunked add gives 11, 22, ... 88, equal to the element-wise sum.
- MIMD gives four different results (8, 12, 4, 3); SIMD gives one result repeated over four data items (8 each).
- A wrong value would be a SIMD speedup bound above the lane count.

**Line by line**

- `register_bits // element_bits` is the lane count.
- `a[start:start + L] + b[start:start + L]` models one vector instruction over $L$ lanes.
- `zip(ops, x, y)` pairs a different operation with each data item, which is MIMD.

**Failure case**

- If the data are not contiguous or the length is not a multiple of $L$, SIMD needs extra instructions (gathers, a tail loop) and the 8 times bound is not reached.

## Performance model for multi-core

### The idea

- If a program has parallel fraction $P$ on $N$ cores, the theoretical speedup is Amdahl's law:

$$
S(N) = \frac{1}{(1 - P) + \dfrac{P}{N}}
$$

- $1 - P$: the sequential part, which cannot be parallelised.
- $P/N$: the parallel part, divided across $N$ cores.
- $N$: the number of CPU cores.
- Real parallel time adds two overheads:

$$
T_{\text{par}} = T_{\text{compute}} + T_{\text{synchronisation}} + T_{\text{memory}}
$$

- $T_{\text{compute}}$: actual useful computation time.
- $T_{\text{synchronisation}}$: waiting for other threads, barriers, locks and coordination.
  - Synchronisation means coordinating threads so they work together correctly without interfering with each other.
- $T_{\text{memory}}$: shared-memory access conflicts, coherence traffic and limited bandwidth.
- In words: real time is the Amdahl time plus the time wasted waiting and moving data.

### Worked example

1. $T_s = 100$ s, $P = 0.95$, $N = 16$.
2. Serial part: $100 \times 0.05 = 5$ s.
3. Parallel part: $95/16 = 5.94$ s.
4. Amdahl time: $5 + 5.94 = 10.94$ s, so $S = 100/10.94 = 9.14$.
5. Add 2 s of synchronisation and 3 s of memory overhead: $10.94 + 5 = 15.94$ s.
6. Actual speedup: $100/15.94 = 6.3$.
7. Efficiency: $6.3/16 = 39\%$.

- The bars of the time breakdown, for $N = 16$:
  - Amdahl: 5 s serial compute plus 5.94 s parallel compute;
  - actual: the same 5 plus 5.94, plus 2 s synchronisation and 3 s memory.
- Adding cores improves performance, but sequential work, synchronisation and memory overhead limit the real speedup.

### Where multi-core CPUs fit

- Effective for task-level parallelism, moderate data parallelism, branch-heavy computation and general-purpose workloads.
- Performance rises with parallel speedup and falls with synchronisation and memory overhead.
- Scalability depends on $P$, synchronisation cost, memory behaviour and cache efficiency.
- On a CPU, speedup is capped by the serial fraction, synchronisation and shared memory bandwidth.

```python
def amdahl_time(ts, p, n):
    return ts * ((1 - p) + p / n)

ts, p, n = 100.0, 0.95, 16
ideal = amdahl_time(ts, p, n)
t_sync, t_mem = 2.0, 3.0
actual = ideal + t_sync + t_mem

print("serial part:", round(ts * (1 - p), 2), " parallel part:", round(ts * p / n, 2))
print("Amdahl time:", round(ideal, 2), "s   speedup:", round(ts / ideal, 2))
print("with overheads:", round(actual, 2), "s   speedup:", round(ts / actual, 2))
print("efficiency:", round(ts / actual / n * 100, 1), "%")

print("cores  speedup (Amdahl)  speedup (with overheads)")
for cores in (1, 2, 4, 8, 16, 32, 64):
    a = ts / amdahl_time(ts, p, cores)
    b = ts / (amdahl_time(ts, p, cores) + t_sync + t_mem)
    print(f"{cores:5d}  {a:16.2f}  {b:24.2f}")
```

```text
serial part: 5.0  parallel part: 5.94
Amdahl time: 10.94 s   speedup: 9.14
with overheads: 15.94 s   speedup: 6.27
efficiency: 39.2 %
cores  speedup (Amdahl)  speedup (with overheads)
    1              1.00                      0.95
    2              1.90                      1.74
    4              3.48                      2.96
    8              5.93                      4.57
   16              9.14                      6.27
   32             12.55                      7.71
   64             15.42                      8.71
```

**Reading the output**

- Serial 5.0 s, parallel 5.94 s, Amdahl time 10.94 s, speedup 9.14.
- With overheads: 15.94 s, speedup 6.27, efficiency 39.2%.
- The sweep: on 64 cores the Amdahl speedup is 15.42 but with the same fixed overheads only 8.71.
- On one core the overheads give 0.95, slower than serial: overhead without parallel gain.
- A wrong value would be a speedup above $1/(1-P) = 20$.

**Line by line**

- `ts * ((1 - p) + p / n)` is Amdahl's time, not speedup.
- The overheads are added as constants; in real programs they often grow with $N$.

**Failure case**

- With fixed 5 s of overheads the curve flattens even faster than Amdahl; if overheads grow with $N$ (more threads, more contention) the speedup can fall as cores are added.

## Common mistakes

- Mistake: "A wake-up puts the thread straight onto a core."
  - Why it feels right: the thread is now able to run.
  - Do instead: wake returns it to Ready; only the scheduler's dispatch makes it Running.
- Mistake: "More threads than cores means more speed."
  - Why it feels right: more workers.
  - Do instead: count runnable threads; extra ones add switching, not speed, as the 64 threads on 8 cores showed.
- Mistake: "Pipelining makes each instruction faster."
  - Why it feels right: the whole program finishes sooner.
  - Do instead: remember latency rose from 5 to 5.5 ns; throughput is what improved.
- Mistake: "A 5-stage pipeline always gives 5 times."
  - Why it feels right: five stages work at once.
  - Do instead: use $S = nk/(k+n-1)$; five instructions give only 2.8, and stalls reduce it further.
- Mistake: "Amdahl alone predicts the speedup."
  - Why it feels right: it is the standard formula.
  - Do instead: add synchronisation and memory overheads; 9.14 became 6.3 in the example.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the five thread states.</summary>

- New, Ready, Running, Blocked, Terminated.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the difference between SIMD and MIMD?</summary>

- SIMD: one instruction, applied to many data items in lockstep.
- MIMD: many instructions, each core running its own on its own data.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Six compute-bound threads run on 4 cores. What is the core share per thread?</summary>

1. $\min(1, C/T) = \min(1, 4/6) = 0.667$.
2. Each thread gets two thirds of a core on average.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A 4-stage pipeline runs 10 instructions. Pipelined cycles, unpipelined cycles and speedup?</summary>

1. Pipelined: $k + n - 1 = 4 + 10 - 1 = 13$.
2. Unpipelined: $n k = 40$.
3. Speedup: $40/13 = 3.08$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A 512-bit register holds 16-bit elements. How many lanes, and how many instructions for 1,000 elements?</summary>

1. Lanes: $512/16 = 32$.
2. Instructions: $\lceil 1000/32 \rceil = 32$.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> $T_s = 60$ s, $P = 0.9$, $N = 8$, 1 s synchronisation, 2 s memory overhead. Find speedup and efficiency.</summary>

1. Serial: $60 \times 0.1 = 6$ s; parallel: $54/8 = 6.75$ s.
2. Amdahl time: $12.75$ s; with overheads: $15.75$ s.
3. Speedup: $60/15.75 = 3.81$.
4. Efficiency: $3.81/8 = 47.6\%$.

</details>

## Go deeper

- Flynn, "Some computer organizations and their effectiveness", IEEE Transactions on Computers, 1972.
- Hennessy and Patterson, Computer Architecture: A Quantitative Approach, 6th edition, 2017: pipelining and hazards.
- Intel 64 and IA-32 Architectures Software Developer's Manual, volume 1: SIMD registers.
- PyTorch documentation, torch.utils.data: DataLoader worker processes.
- These are the sources cited in the deck; they were not re-opened for these notes.

## Check yourself

- I can describe the thread life cycle and the six transitions.
- I can compute core share and context-switch efficiency.
- I can fill in a five-stage pipeline diagram and compute its speedup and CPI.
- I can explain why pipelining raises throughput but not latency.
- I can compute lane counts and instruction counts for SIMD.
- I can predict speedup including synchronisation and memory overhead.

## Where to go next

- Next: [GPGPUs: SIMT, memory hierarchy and bandwidth](/docs/bits/ml-system-optimization/session-3/gpgpus).
- Related: [Caches, memory and interconnects](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects).
