---
id: bits-mlsom-s3-pipelines
title: "Instruction pipelining, SIMD, MIMD and the multi-core performance model"
sidebar_label: "4 · Pipelines, SIMD and MIMD"
sidebar_position: 4
slug: /bits/mlso-madhusudhanan/session-3/pipelines-simd-mimd
description: "The five-stage instruction pipeline with fill phase, speedup and branch prediction; SIMD lanes against MIMD independence; and an Amdahl model with synchronisation barriers and memory overheads."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsoPipelineLab from '@site/src/components/viz/MlsoPipelineLab';

**In one line.** A pipeline overlaps the five steps of many instructions so that one finishes every cycle, SIMD applies one instruction to many data items, MIMD lets each core follow its own instructions, and real speedup pays for serial code, barriers and memory traffic.

:::note Source and status
- Class of Prof. Madhusudhanan B, 22 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Slides: the pipeline, SIMD, MIMD and performance-model slides of the session deck (`Ses-3.pptx` by Praveenkumar Gopagoni, read from the longer text version of the same deck).
- Every code block was run with Python 3 and numpy; the vector timing is on this machine only and is printed.
- The hazard and CPI formula, and the lane arithmetic for AVX-512, are on the slides and were only touched on in passing.
- Related notes of the other set: [Threads, pipelines, SIMD and MIMD](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd).
:::

:::tip Before you start
- You should know cores, caches and threads: see [NUMA, coherence and threads](/docs/bits/mlso-madhusudhanan/session-3/numa-coherence-threads).
- You should know data-level and task-level parallelism: see [Session 2](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- Reading time: about 40 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - draw a five-stage pipeline and compute its cycles and speedup;
  - say why a stall or a mispredicted branch costs cycles;
  - compute SIMD lanes and instruction counts;
  - tell SIMD from MIMD and say which wins on which work;
  - predict a speedup with synchronisation and memory overhead.
:::

## In 30 seconds

- A pipeline works like a car wash with five stations: five cars are in the wash at once, and a clean car leaves every station-time.
- Everyday example: a million numbers to add. Give 10,000 numbers to each of 100 people and everyone does the same job on their own share.
- Analogy: a barrier is the temple gate that stays shut until the whole group has arrived; the last car decides when the group moves.
- SIMD means the same instruction for all; MIMD means each worker has their own instruction.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Pipeline stage | One step of executing an instruction | Fetch, decode, execute |
| Fill phase | The first cycles while the pipeline is not yet full | Cycles 1 to 4 |
| Stall | A cycle in which a stage has nothing useful to do | Waiting for data |
| Branch prediction | Guessing which way an if will go before it is known | Straight or right at a junction |
| SIMD | Single instruction, multiple data | One add on four numbers |
| SIMT | Single instruction, multiple threads (GPU flavour) | Threads of a warp |
| MIMD | Multiple instruction, multiple data | Four cores, four different jobs |
| Barrier | A point where everyone waits for the slowest | Waiting at a meeting point |

## The instruction pipeline

- To add two numbers, the ALU must do the addition, but what is the full cycle?
  1. The first number has to be loaded.
  2. The second number has to be loaded.
  3. The instruction has to be understood: "add these two".
  4. The two numbers are added.
  5. The result is pushed out to memory.
- The registers sit inside the ALU, above the L1 cache.
- The steps by name:
  - Fetch: get the instruction and say what to do next.
  - Decode: identify the operator and the data addresses; "add these two numbers, located at these memory locations".
  - Load: bring the data, if required.
    - Negation loads one value, addition two; to add three numbers, the first two are loaded and added, then the third is loaded and added.
  - Execute: perform the operation.
  - Store: move the result to memory (to the register).
- These are the five components of a typical CPU architecture.

### Can I pipeline this?

- Cycle 1: fetch instruction 1.
- Cycle 2: decode instruction 1, and fetch instruction 2.
- Cycle 3: execute instruction 1, decode instruction 2, fetch instruction 3.
- This is pipeline parallelisation: parallelism at the ALU level itself.
- The stages are: instruction fetch (IF), instruction decode (ID), execute (EX), memory access (MEM), write back (WB).
- With five stages and five instructions, in cycle 9 all five are complete.
  - Done serially it would need $5 \times 5 = 25$ cycles; pipelined, 9 cycles.

For $n$ instructions in $k$ stages with cycle time $\tau$:

$$
T_{\text{pipelined}} = (k + n - 1)\,\tau \qquad T_{\text{serial}} = n k\, \tau
$$

- In words: the first instruction needs $k$ cycles, then every further instruction adds just one.
- Worked example: $k = 5$, $n = 5$ gives $5 + 5 - 1 = 9$ cycles against 25.
- Each "cycle" here is one clock cycle in the picture; a stage may take several clock cycles, which does not matter: it depends on the CPU speed.

### Fill phase, steady state and drain

- After the 5th instruction has entered, every clock cycle completes one instruction.
- The first four cycles are the fill phase: stages come into use one by one.
- At cycle 5 all five stages are busy and instruction 1 completes.
- Cycles 6 to 9 drain the pipeline: no new instruction enters, and one completes per cycle.
- Fill and drain happen once, so on a long stream throughput approaches one instruction per cycle.

```python
STAGES = ["IF", "ID", "EX", "MEM", "WB"]

def staircase(n, stages=STAGES):
    k = len(stages)
    total = k + n - 1
    rows = []
    for i in range(n):
        row = ["  . "] * total
        for s, name in enumerate(stages):
            row[i + s] = f"{name:>4s}"
        rows.append(row)
    return rows, total

rows, total = staircase(5)
print("cycle " + " ".join(f"{c:>4d}" for c in range(1, total + 1)))
for i, row in enumerate(rows, 1):
    print(f"I{i}    " + " ".join(row))

k = len(STAGES)
print()
print("n   pipelined  serial  speedup")
for n in (1, 5, 9, 100, 1000):
    p = k + n - 1
    print(f"{n:<4d}{p:9d}{n * k:8d}{n * k / p:9.2f}")

stage_ns, register_ns = 1.0, 0.1
cycle = stage_ns + register_ns
print()
print(f"latency pipelined: {k * cycle:.1f} ns, unpipelined: {k * stage_ns:.1f} ns")
print(f"one result every {cycle:.1f} ns instead of {k * stage_ns:.1f} ns: {k * stage_ns / cycle:.2f}x throughput")
```

**Reading the output**

- The staircase ends at cycle 9 for five instructions, matching $k + n - 1$.
- Speedup: 1.00 for 1 instruction, 2.78 for 5, 3.46 for 9, 4.81 for 100, 4.98 for 1,000; it approaches $k = 5$.
- Latency does not improve: with 1.1 ns cycles (1 ns stage plus 0.1 ns register), one instruction takes 5.5 ns against 5.0 ns unpipelined, yet a result comes every 1.1 ns, 4.55 times the throughput.
- If the speedup for $n = 1$ printed more than 1.00, fill time would have been forgotten.

**Line by line**

- `row[i + s] = ...` puts stage `s` of instruction `i` in cycle `i + s`: that is the staircase.
- `stage_ns + register_ns` is the cycle time: the slowest stage plus the register delay.

<Infographic src="/img/bits-mlso-m/s3-pipeline-speedup-curves.png" alt="Speedup against number of instructions for 5 and 10 stage pipelines rising towards dashed limits of 5 and 10, with n = 5 marked at 2.8" caption="Speedup S(n) = nk / (k + n - 1) approaches k. Short streams lose to fill and drain: n = 5 gives only 2.8. Deeper pipelines raise the ceiling but lose more at every stall." />

### Why not start everything at the same instant?

- Getting the data in parallel is not difficult; the issue is how to use the hardware effectively.
- If all five instructions started together, how would five fetches reach memory at once?
- Execution happens one at a time, so even if five were fetched together, the execute stage would be the bottleneck.
- The ALU can only do add or a logic operation such as OR, AND or negation.
- The cycle-by-cycle view: five instructions, nine cycles.
- The bottleneck shows up at every stage: logic, then a register, then the next logic, and so on.
- Combinational logic depends on the register in front of it; if the data is not there, nothing happens in the ALU, and that is a cache miss.
- One clock drives every register so that all stages advance together; the cycle must exceed the slowest stage plus register delay.
- The clock period is $1/f$; a 3 GHz clock has a 0.333 ns cycle and 2 GHz has 0.5 ns.
- Registers are separate from the L1 and L2 caches; a core has only a handful of them.

### Speedup of a pipeline

$$
S = \frac{n k}{k + n - 1} \longrightarrow k \quad (n \to \infty)
$$

- In words: with a long stream the speedup approaches the number of stages.
- Use it for any series of computations.
- Stall cycles break the picture: a stall happens when data is not available, or at a branch.

### Branch prediction

- During fetch and decode the CPU also tries to see whether a branch is coming, and what its outcome will be.
- Analogy: you are at a junction on the road to the office; go straight, or turn right for a small detour.
  - It is a binary decision, and a friend tries to predict it: "you will go straight today".
  - That is branch prediction.
- Numbers: 20% of instructions are branches, 5% of those are mispredicted, and each misprediction costs a penalty in clock cycles.
- A 2 GHz system makes a prediction every 0.5 ns.
- Deck formula, with a 15-cycle penalty:

$$
\text{CPI} = 1 + f_{\text{branch}} \cdot m \cdot \text{penalty} = 1 + 0.2 \times 0.05 \times 15 = 1.15
$$

- In words: each instruction costs one cycle plus the average penalty of wrong guesses.

```python
branch_fraction = 0.20
mispredict_fraction = 0.05
penalty_cycles = 15
cpi = 1 + branch_fraction * mispredict_fraction * penalty_cycles
print(f"CPI = {cpi:.2f}")

ghz = 2.0
cycle_ns = 1 / ghz
print(f"cycle time at {ghz} GHz: {cycle_ns} ns")
blink_ms = 100
print(f"cycles in a {blink_ms} ms blink: {blink_ms * 1e-3 / (cycle_ns * 1e-9):.1e}")

for bits, name in ((8, "int8"), (32, "float32")):
    print(f"{name}: a 32-bit register holds {32 // bits} value(s)")
print("a 256-bit register holds", 256 // 32, "float32 or", 256 // 8, "int8")
```

**Reading the output**

- CPI is 1.15: 15% more cycles than the ideal.
- The cycle time at 2 GHz is 0.5 ns; a blink of 100 ms spans $2.0 \times 10^{8}$ cycles.
- A 32-bit register holds one float32 or four int8 values; a 256-bit register holds 8 float32 or 32 int8.
- A misprediction rate ten times higher would push CPI to 2.5, which a changed value of `mispredict_fraction` shows.

**Line by line**

- `32 // bits` is how many values fit in a 32-bit register.
- The 100 ms blink is an assumption of this page.

:::note Correction
- Five instructions in five stages need $5 \times 5 = 25$ cycles unpipelined and $5 + 5 - 1 = 9$ pipelined.
- A blink lasts about 100 ms, which is roughly $2 \times 10^{8}$ cycles at 2 GHz, far more than a figure like "10,000 times faster than a blink"; the point, that the processor predicts at an enormous rate, stands.
- The five-stage list in the lecture (fetch, decode, load, execute, store) is the same pipeline as the deck's IF, ID, EX, MEM, WB.
:::

### Try the pipeline yourself

<MlsoPipelineLab />

**What each control does**

- **Play, Step, Reset:** advance the pipeline one clock cycle.
- **instructions n:** how many instructions flow through; 5 by default.

**Try it yourself**

1. Step to cycle 5 with $n = 5$.
   - All five stages are busy and I1 completes.
2. Play to the end.
   - The staircase ends at cycle 9 against 25, a speedup of 2.78.
3. Set $n = 8$.
   - It ends at cycle 12 against 40, a speedup of 3.33: longer streams get closer to 5.
4. Set $n = 1$.
   - It takes 5 cycles, the same as no pipeline.

## Single instruction, multiple data

- Take 1,000,000 numbers written down, and ask for the average of them.
- The first instruction is add: 1,000,000 numbers have to be added.
- How to parallelise it? Take 100 people and divide the numbers among them.
- The instruction is a single addition; give 1,000 or 10,000 numbers to each person, whose task is to add them.
- That is single instruction, multiple data (SIMD).
- The same applies in hardware:
  - there are processing units, four of them or hundreds;
  - the instruction is the same for all, and the data are given separately.
- Hardware support: Intel AVX and Arm NEON.
  - To use it you have to go down to that level of coding; C coding on the Intel AVX library is the usual way.
- In a GPU the concept of threading is much more embedded, so it is called single instruction, multiple threads (SIMT).
  - A single instruction goes to multiple threads, because a GPU typically does an addition or a multiplication process.
  - SIMT is taken up in the next chapter.
- The key feature of SIMD is that it is for data-parallel applications, in lockstep.
- Examples: vector and matrix operations, image filters, audio processing and scientific computation.

### Register width and lanes

- Question: what is the size of a register?
  - A register can hold several data items at once.
  - If the register is 32 bits wide and each datum is only 8 bits, four of them fit.
  - That is where AVX and NEON help: Intel processors have four FP32 lanes (and more on wider units).
- The number of lanes is

$$
L = \frac{\text{register width}}{\text{element width}}
$$

- In words: the register width divided by the width of one element.
- The instruction count for $n$ elements is $\lceil n/L \rceil$.
- Example: add $A_1 + B_1$, $A_2 + B_2$, $A_3 + B_3$ and $A_4 + B_4$.
  - A scalar system does them one by one: four instructions.
  - SIMD sends them together: one instruction, so the best speedup is 4.
- A single slot adds the four pairs at once.
- Multiplication is a series of addition, so hardware that is built for multiplication is also optimised for the sum.
- GPU history: NVIDIA first designed GPUs only for graphics computation; with the arrival of large language models and deep neural networks the architecture changed.
  - Even today some components handle raster operations, the graphical side, but the chip is now tuned for addition and multiplication.

```python
import math
import time
import numpy as np

def lanes(register_bits, element_bits):
    return register_bits // element_bits

for name, bits in (("NEON 128", 128), ("AVX2 256", 256), ("AVX-512", 512)):
    l = lanes(bits, 32)
    print(f"{name:9s} float32 lanes {l:2d}, 1000 floats need {math.ceil(1000 / l)} instructions")

a = np.arange(1_000_000, dtype=np.float32)
b = np.ones(1_000_000, dtype=np.float32)

t0 = time.perf_counter()
c_loop = [x + y for x, y in zip(a.tolist(), b.tolist())]
t_loop = time.perf_counter() - t0

t0 = time.perf_counter()
c_vec = a + b
t_vec = time.perf_counter() - t0

print()
print("same result:", bool(np.array_equal(np.array(c_loop, dtype=np.float32), c_vec)))
print(f"on this machine: element loop {t_loop * 1000:.1f} ms, vectorised add {t_vec * 1000:.2f} ms, ratio {t_loop / t_vec:.0f}x")

import operator
ops = [operator.add, operator.mul, operator.sub, operator.truediv]
A = [6.0, 6.0, 6.0, 6.0]
B = [3.0, 3.0, 3.0, 3.0]
print("MIMD, four different operations:", [f(x, y) for f, x, y in zip(ops, A, B)])
print("SIMD, one operation on every pair:", [operator.add(x, y) for x, y in zip(A, B)])
```

**Reading the output**

- Lanes for float32: 4 (NEON, 128 bits), 8 (AVX2, 256 bits), 16 (AVX-512, 512 bits).
- 1,000 floats need 250, 125 and 63 instructions: $\lceil 1000/L \rceil$.
- On this machine a million-element add took 57.7 ms as a Python loop and 0.39 ms vectorised, about 146 times; the figures vary from machine to machine and the gap mixes SIMD with interpreter overhead.
- MIMD, four jobs: add, multiply, subtract and divide give 9, 18, 3 and 2; SIMD, one add on every pair, gives 9 four times.
- A slowdown of the vector line would mean the arrays are not contiguous.

**Line by line**

- `register_bits // element_bits` is $L$; `math.ceil(1000 / l)` rounds up the last partial register.
- `a.tolist()` is used so the loop runs on plain Python floats, as the baseline.

<Infographic src="/img/bits-mlso-m/s3-simd-one-instruction-pool.png" alt="SIMD diagram: an instruction pool connected by one line to four processing units in a vector unit, each fed by a line from a data pool" caption="One instruction pool, many processing units: every unit receives the same instruction, each with its own element from the data pool." />

## Multiple instruction, multiple data

- MIMD is much more complex; SIMD and SIMT are very popular.
- Each processor or core can execute different instructions on different data.
  - Different instructions on the same data is also possible, but it causes a stall.
- Operating systems can use the power of MIMD; the GPU architecture is slightly different and optimised for similar work, though it can be tuned for MIMD too.
- Today most multi-core systems, AMD, Intel and ARM, can do MIMD.
- The biggest challenge is memory: how to handle it.
- Distributed memory, as in clusters:
  - ten different computers connected to each other may need to exchange data;
  - they use MPI, the message passing interface;
  - four different programs may run on four different computers and exchange data through such a technique.
- Requirements of MIMD:
  1. A separate line to every processing unit, so that fetch and decode happen independently.
  2. Data available as a contiguous block, so each unit can take its data with minimal latency.
- SIMD is far simpler to operate; MIMD has its own challenges, but there you see true parallelism across different applications.

### The formal view

- There are $P$ processes, say 48: $P_1$ to $P_{48}$; each executes its own instruction.
  - They can be 48 threads on 24 cores; time slicing under Intel is not a concern here.
- Each produces some output; how to manage the outputs is also a challenge.

$$
R_i = f_i(D_i), \qquad R = (R_1, R_2, \ldots, R_n)
$$

- In words: processor $i$ applies its own function $f_i$ to its own data $D_i$, and the results together form a result vector.
- Example with four cores: $P_1$ adds, $P_2$ multiplies, $P_3$ subtracts and $P_4$ divides; the operations are independent, so all four run at once, where one core would run them one after another.

### Load balance: SIMD against MIMD

- With SIMD the work can be divided equally, like the 100 people: easy to handle.
- With MIMD the processor workload efficiency must be looked at, so that all processors are fully utilised.
- In SIMD, processor utilisation is almost the same, assuming a homogeneous environment of identical hardware; it is easy to manage.
- In MIMD, one processor may add, another multiply and a third divide: the addition processor finishes fast and then waits, and that must be avoided.
- At the level of 100 students, someone is fast and someone slow, a heterogeneous environment; managing that is something to learn as the course proceeds.
- A processing unit (PU) can be a thread, a core, a CPU or a GPU: anything with an arithmetic and logic unit.

| Aspect | SIMD | MIMD |
| --- | --- | --- |
| Instruction stream | Single | Multiple |
| Data stream | Multiple | Multiple |
| Synchronisation | High (lockstep) | Low (independent) |
| Control flow | Less flexible | Highly flexible |
| Hardware | Vector units (AVX, NEON) | Multi-core CPUs, clusters |
| Use cases | Matrix operations, signal processing | Web servers, operating-system tasks |

- SIMD wins on uniform work; MIMD wins on diverse work.
- Within this, SIMT is what GPGPUs (general-purpose GPUs) use.

<Infographic src="/img/bits-mlso-m/s3-mimd-own-instruction-streams.png" alt="MIMD diagram: an instruction pool with separate lines into two columns of processing units, and a data pool feeding each unit" caption="MIMD: a separate instruction line into every processing unit, each with its own data, running independently with no lockstep." />

## A performance model for multi-core

- Amdahl's law applies again, with $P$ the parallel part, $P/N$ the part across $N$ cores.
- Two more components must be added: the time to access memory, because memory may be locked for some other operation, and synchronisation.

$$
T_{\text{par}} = (1 - P)\,T_s + \frac{P\,T_s}{N} + T_{\text{sync}} + T_{\text{mem}}
$$

- In words: serial time, parallel time divided by cores, plus waiting at barriers and time lost to shared memory.
- Synchronisation is done with a barrier.
  - Today most temples lock the gate; once the crowd decreases they open the door; everyone waits for the rest.
  - When four or five cars of a family drive, they say "I will wait at this place, you all come down".
  - One may drive very fast and wait; most come at an average time, but there is a straggler.
- The process, core or thread can all be taken as the PU, depending on how the program is written; without threading the unit is the core.
- Worked example: $T_s = 100$ s, $P = 0.95$, $N = 16$, 2 s of synchronisation and 3 s of memory overhead.
  1. Amdahl time: $5 + 95/16 = 10.94$ s.
  2. Add overheads: $10.94 + 2 + 3 = 15.94$ s.
  3. Speedup: $100/15.94 = 6.27$; efficiency: $6.27/16 = 39\%$.
- The blue part is the parallelisation; the other parts are synchronisation and memory, which are easy to overlook.

```python
def amdahl_time(ts, p, n):
    return ts * (1 - p) + ts * p / n

ts, p, n = 100, 0.95, 16
t_amdahl = amdahl_time(ts, p, n)
t_sync, t_mem = 2, 3
t_real = t_amdahl + t_sync + t_mem
print(f"Amdahl time {t_amdahl:.2f} s, speedup {ts / t_amdahl:.2f}")
print(f"with sync and memory: {t_real:.2f} s, speedup {ts / t_real:.2f}, efficiency {ts / t_real / n:.0%}")

arrive = [10.0, 11.0, 12.0, 19.0]
print()
print("four cars reach the meeting point at", arrive)
print("barrier opens at", max(arrive), "after waiting", [max(arrive) - a for a in arrive])
print("idle fraction of core time:", f"{sum(max(arrive) - a for a in arrive) / (len(arrive) * max(arrive)):.1%}")
```

**Reading the output**

- Amdahl alone: 10.94 s and a speedup of 9.14.
- With overheads: 15.94 s, speedup 6.27, efficiency 39%.
- Barrier: the cars arrive at 10, 11, 12 and 19, so the gate opens at 19 and they wait 9, 8, 7 and 0; 31.6% of core time is idle (arrival times are an illustration).
- A speedup above 9.14 would break Amdahl's law.

**Line by line**

- `amdahl_time` is $T_s(1-P) + T_s P/N$.
- The barrier wait of each core is the maximum arrival minus its own arrival.

## Common mistakes

- Mistake: "A pipeline makes each instruction faster."
  - Why it feels right: the whole program finishes sooner.
  - Instead: each instruction still takes $k$ cycles (here 5.5 ns against 5.0); the gain is throughput.
- Mistake: "Five stages give a five times speedup."
  - Why it feels right: five things happen at once.
  - Instead: five instructions give 2.78 because fill and drain cost; only a long stream nears 5.
- Mistake: "SIMD and MIMD are rivals."
  - Why it feels right: they have similar names.
  - Instead: SIMD wins on uniform work, MIMD on diverse work; real chips use both.
- Mistake: "Use all cores and the speedup follows Amdahl."
  - Why it feels right: Amdahl is the formula everyone knows.
  - Instead: add synchronisation and memory time; at $N = 16$ the speedup fell from 9.14 to 6.27.

## Practice questions

:::note Added for this site
The recording had no quiz; these questions were written for these notes.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How many cycles do 10 instructions need in a 5-stage pipeline?</summary>

- $5 + 10 - 1 = 14$ cycles, against $50$ serial.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How many lanes has a 256-bit register for 32-bit floats?</summary>

- $256/32 = 8$ lanes; 1,000 floats need $\lceil 1000/8 \rceil = 125$ instructions.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With 20% branches, 5% of them mispredicted and a 10-cycle penalty, what is the CPI?</summary>

- $1 + 0.2 \times 0.05 \times 10 = 1.10$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does a pipeline not reduce the time of one instruction?</summary>

- The instruction still passes through all $k$ stages, and the registers add delay to each stage.
- The gain is that a new instruction completes every cycle.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> $T_s = 100$ s, $P = 0.9$, $N = 8$, 1 s of synchronisation and 2 s of memory time. Find speedup and efficiency.</summary>

- Amdahl time: $10 + 90/8 = 21.25$ s.
- With overheads: $24.25$ s.
- Speedup: $100/24.25 = 4.12$; efficiency: $4.12/8 = 52\%$.

</details>

## Go deeper

- Hennessy and Patterson, Computer Architecture: A Quantitative Approach, the pipeline chapters (a course reference; not re-opened).
- Intel AVX and Arm NEON reference manuals, for the lane counts (not re-opened for these notes).
- See also the other set: [Threads, pipelines, SIMD and MIMD](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd).

## Check yourself

- I can draw the pipeline staircase for five instructions and count nine cycles.
- I can compute the SIMD instruction count for $n$ elements and $L$ lanes.
- I can say when SIMD wins and when MIMD wins.
- I can add synchronisation and memory time to Amdahl and compute the efficiency.

## Where to go next

- Next: [GPGPUs: SIMT, memory and the PCIe bottleneck](/docs/bits/mlso-madhusudhanan/session-3/gpgpus).
- Related: [NUMA, coherence and threads](/docs/bits/mlso-madhusudhanan/session-3/numa-coherence-threads).
