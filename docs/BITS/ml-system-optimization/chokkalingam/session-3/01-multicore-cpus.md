---
id: bits-mlso-s3-multicore-cpus
title: "Multi-core CPUs: the power wall, cores and what is inside a core"
sidebar_label: "1 · Multi-core CPUs"
sidebar_position: 1
slug: /bits/ml-system-optimization/session-3/multicore-cpus
description: "Why chips moved from faster clocks to more cores, how the power wall and Dennard scaling explain it, how a multi-core CPU is organised, and what each part of a core does."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Clock speed hit a power wall, so chips now get faster by adding cores at moderate clocks, and that pays off only when the software is parallel.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows the class meeting of 15 November 2026 and deck 3 (modern hardware), from the session overview to the inside of a core with simultaneous multithreading.
- Every code block was run with Python 3 and numpy in this session; every printed number is quoted from that run.
- The simultaneous-multithreading timing toy is an added illustration, marked as such below.
- The sources cited in the deck were not re-opened for these notes.
:::

:::tip Before you start
- You should know speedup, Amdahl's law and efficiency: see [Session 1 chapters](/docs/bits/ml-system-optimization/session-1/before-you-start).
- You should know what "parallel fraction" means: see [Session 2 chapters](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Reading time: about 25 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - say why chips stopped getting faster by raising the clock;
  - compute the dynamic power of a slower, wider design;
  - name the parts of a multi-core CPU and of one core;
  - explain what simultaneous multithreading (SMT) adds.
:::

## What the session covers and the core question

- The session asks one question: which hardware should run a given workload, and what limits its performance there?
- Four topics, in this order:
  1. Multi-core CPUs: cores, caches, threads, pipelines, SIMD and MIMD.
  2. General-purpose GPUs (GPGPUs): SIMT execution, memory hierarchy and bandwidth.
  3. GPU and CPU clusters: CPU-only nodes, GPU-accelerated nodes and the networks between them.
  4. Resource management: allocating cores, GPUs and nodes to jobs.
- The big idea of the whole session:
  - Data movement limits performance as much as arithmetic.
  - Workloads run fast where their parallelism and memory traffic match the hardware.
- The order of the chapters:
  - Chapter 1 (this one): cores and the power wall.
  - [Chapter 2](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects): caches, memory, interconnects and false sharing.
  - [Chapter 3](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd): threads, pipelining, SIMD, MIMD and the multi-core performance model.
  - [Chapter 4](/docs/bits/ml-system-optimization/session-3/gpgpus): GPUs.
  - [Chapter 5](/docs/bits/ml-system-optimization/session-3/clusters-and-resource-management): clusters, GPU communication and resource management.

## In 30 seconds

- A multi-core CPU is one chip with several independent processors on it, called cores.
- Everyday example: a kitchen with four cooks can prepare four dishes at once, but a single recipe step that only one cook can do still takes the same time.
- Analogy: instead of one cook working at frantic speed and setting the kitchen on fire, hire several cooks who work at a calm pace.
- The calm pace matters because power grows with the cube of the clock speed, not linearly.
- The catch: extra cores help only the part of the program that can be split up (Amdahl's law).

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Core | One independent processing unit on a chip | A quad-core chip has 4 |
| Clock frequency $f$ | Cycles per second | 1 GHz is a billion cycles per second |
| Power wall | The point where more clock means too much heat and power | Why 5 GHz laptops did not appear |
| Dynamic power | Power spent when transistors switch on and off | $P = \alpha C V^2 f$ |
| Dennard scaling | Smaller transistors keep power density constant | Held until about 2005 |
| Shared-memory model | All cores see one address space | Threads share variables |
| SMT | One core runs two hardware threads | The second thread fills stalls of the first |
| Many-core | 16, 32, 64 or more cores | AI, ML and cloud servers |

## Big picture

```mermaid
flowchart TD
  A["Raise clock f"] --> B["Power grows as f cubed"]
  B --> C["Heat and cooling limit"]
  C --> D["Use more cores at moderate clocks"]
  D --> E["Gain only if software is parallel"]
  E --> F["Amdahl: serial part caps speedup"]
```

## What a multi-core CPU is

- A multi-core CPU is a processor with two or more independent processing units, called cores, on a single chip.
- Each core performs tasks independently, so several operations are processed at the same time.
- Unlike a single-core processor, it gains performance through parallel execution rather than a higher clock speed.
- Computers, smartphones, servers and AI systems rely on it because their applications run many tasks concurrently.

### What multiple cores provide

- Better multitasking: separate applications run on separate cores.
- Higher throughput: more work is completed per unit time.
- Improved responsiveness: background work does not stall the foreground.
- Better energy efficiency: several moderate cores use less power than one very fast core.

### Types by core count

| Type | Cores | Typical applications |
| --- | --- | --- |
| Dual-core | 2 | Basic computing, web browsing, office work, light multitasking |
| Quad-core | 4 | General computing, programming, multimedia, moderate gaming |
| Hexa-core | 6 | Content creation, software development, gaming, data analysis |
| Octa-core | 8 | High-end gaming, video editing, virtualization, scientific computing |
| Many-core | 16, 32, 64 or more | AI, ML, HPC, cloud servers, large simulations, parallel science |

- Each core is an independent processor.
- The core count sets how many tasks can run at once.

## Why multi-core: the power wall

### The idea

- Earlier, manufacturers improved CPU performance mainly by raising the clock frequency (clock speed).
- Clock frequency: the number of processing cycles a CPU performs in one second.
  - Example: 1 gigahertz means 1 billion cycles per second.
- Raising the clock generally raises processing speed, but it also raises power consumption and heat.
- At some point a higher clock becomes impractical:
  - more electrical power is required;
  - more heat is produced;
  - cooling becomes difficult;
  - energy efficiency drops.
- This limit is called the power wall.

### Dennard scaling

- Dennard scaling is a principle published in 1974.
- When transistors become smaller, their voltage and current can also be reduced.
- So power density (power per unit of chip area) stays approximately constant.
- The consequence: manufacturers could put more transistors on a chip without raising the power density.
- Around 2005 the supply voltage stopped falling.
- From then on higher clocks brought more power, more heat and lower energy efficiency, and transistor switching neared physical limits.

### The formula

$$
P_{\text{dyn}} = \alpha\, C\, V^{2} f
$$

- $P_{\text{dyn}}$: dynamic power, the power spent when transistors switch between on and off.
- $\alpha$: the activity factor, the fraction of transistors switching in a cycle.
- $C$: the switched capacitance.
- $V$: the supply voltage.
- $f$: the clock frequency.
- In words: power grows with the square of the voltage and linearly with the clock.

Under the simplified assumption that voltage rises in proportion to $f$:

$$
P_{\text{dyn}} \propto f^{3}
$$

- In words: if voltage must rise with the clock, doubling the clock multiplies power by eight.
- A 20% lower clock cuts the power of one core to about $0.8^3 \approx 0.51$ of the original.
- Real voltage-frequency behaviour depends on the processor and operating point, so $f^3$ is a model, not a law.
- Manufacturers therefore place more cores at moderate clocks on one chip.

### Worked example: same power budget, more throughput

1. Take one core at clock $f$: throughput 1, power 1.
2. Take two cores at $0.8f$:
   - power per core $= 0.8^3 = 0.512$;
   - total power $= 2 \times 0.512 = 1.024$, almost the same budget;
   - throughput $= 2 \times 0.8 = 1.6$.
3. Take four cores at $0.6f$:
   - power per core $= 0.6^3 = 0.216$;
   - total power $= 4 \times 0.216 = 0.864$, less than the budget;
   - throughput $= 4 \times 0.6 = 2.4$.
4. In words: slower and wider gives more throughput for the same or less power.

<Infographic src="/img/bits-mlso/s3-power-same-budget.png" alt="Bar chart comparing relative throughput and relative dynamic power for 1 core at f, 2 cores at 0.8f and 4 cores at 0.6f" caption="Throughput 1.00, 1.60, 2.40 against dynamic power 1.00, 1.02, 0.86. Assumes voltage proportional to f and fully parallel work; throughput is cores times relative clock." />

### When the gain shrinks

- The chart assumes fully parallel work.
- Worked example with parallel fraction $P = 0.9$ (Amdahl's law):
  1. Two cores at $0.8f$ give $0.8 \times \dfrac{1}{0.1 + 0.9/2}$.
  2. The Amdahl factor is $1/0.55 = 1.82$.
  3. Multiply by the clock factor: $0.8 \times 1.82 \approx 1.45$.
  4. Not the $1.6$ of the fully parallel case.
- In words: multi-core pays only for parallel work.
- Takeaway: clock speed hit a power wall, and performance now comes from more cores, if the software is parallel.

### Code you can run: power and throughput

The next block reproduces the three configurations and the Amdahl-adjusted gain.

```python
import numpy as np

def amdahl(p, n):
    return 1.0 / ((1.0 - p) + p / n)

cores = np.array([1, 2, 4])
f_rel = np.array([1.0, 0.8, 0.6])
power_per_core = f_rel ** 3
total_power = cores * power_per_core
throughput = cores * f_rel

print("cores  clock  power/core  total power  throughput  throughput per power")
for c, f, pc, tp, th in zip(cores, f_rel, power_per_core, total_power, throughput):
    print(f"{c:5d}  {f:5.1f}  {pc:10.3f}  {tp:11.3f}  {th:10.2f}  {th / tp:20.2f}")

print("power of one core at 0.8f:", round(0.8 ** 3, 3))

p = 0.9
two_cores = 0.8 * amdahl(p, 2)
print("fully parallel, 2 cores at 0.8f:", 0.8 * 2)
print("with P = 0.9, 2 cores at 0.8f:", round(two_cores, 2))
print("with P = 0.9, 4 cores at 0.6f:", round(0.6 * amdahl(p, 4), 2))
```

```text
cores  clock  power/core  total power  throughput  throughput per power
    1    1.0       1.000        1.000        1.00                  1.00
    2    0.8       0.512        1.024        1.60                  1.56
    4    0.6       0.216        0.864        2.40                  2.78
power of one core at 0.8f: 0.512
fully parallel, 2 cores at 0.8f: 1.6
with P = 0.9, 2 cores at 0.8f: 1.45
with P = 0.9, 4 cores at 0.6f: 1.85
```

**Reading the output**

- The two-core row shows power 1.024 and throughput 1.60: about the same power as one core.
- The four-core row shows power 0.864 and throughput 2.40: less power than one fast core.
- The last column, throughput per unit power, rises from 1.00 to 1.56 to 2.78.
- With $P = 0.9$ the two-core gain falls from 1.6 to 1.45, as computed by hand.
- The four-core gain with $P = 0.9$ is 1.85, well below the 2.40 of fully parallel code.
- A wrong value would be a throughput above the fully parallel one: serial work can never make it larger.

**Line by line**

- `power_per_core = f_rel ** 3` encodes $P \propto f^3$.
- `total_power = cores * power_per_core` adds the power of every core.
- `throughput = cores * f_rel` assumes perfectly parallel work.
- `0.8 * amdahl(p, 2)` multiplies the Amdahl speedup on two cores by the lower clock.

**Failure case**

- The cube law is a simplification.
- If voltage does not fall with the clock, power falls only linearly and the gain from slow, wide designs is smaller.
- Not tested here: real chips, where voltage-frequency curves differ.

## Organisation of a multi-core CPU

### The idea

- A multi-core CPU integrates several independent cores on one chip.
- Each core executes its own instructions independently.
- Each core has:
  - private registers and an ALU (arithmetic logic unit);
  - often a private L1 cache.
- The cores share:
  - the L2 or L3 cache;
  - main memory (RAM).
- The parallel model is therefore a shared-memory model: all cores access the same global address space.

$$
M_{\text{global}} \rightarrow \{\text{Core}_1, \text{Core}_2, \ldots, \text{Core}_N\}
$$

- In words: one global memory is visible to every core.
- This enables thread-based programming with OpenMP or POSIX threads (Pthreads).
- It also gives fast inter-thread communication through shared variables.

### Two processors, four cores

- Processor 1: Core 1 and Core 2, each with its own L1 cache, sharing an L2 cache.
- Processor 2: Core 3 and Core 4, each with its own L1 cache, sharing an L2 cache.
- Both processors connect through a system bus to main memory (DRAM).
- The five parts, numbered as in the layout:
  1. Core: runs its own instruction stream with private registers and ALU.
  2. L1 cache: private per core; serves most loads in about a nanosecond.
  3. Shared L2: the cores of one processor exchange data without leaving the chip.
  4. Bus or interconnect: carries cache misses towards memory and traffic between processors; the exact path depends on the architecture.
  5. Main memory: one address space for all cores.
- Instructions and data stored in the shared L2 are common to both cores of that processor.
- The L1 of each core is private: it holds only what that core uses.
- Cores keep private registers and L1, but share caches, bus and memory.

```mermaid
flowchart TD
  subgraph P1["Processor 1"]
    C1["Core 1<br/>L1"]
    C2["Core 2<br/>L1"]
    L2a["Shared L2"]
    C1 --> L2a
    C2 --> L2a
  end
  subgraph P2["Processor 2"]
    C3["Core 3<br/>L1"]
    C4["Core 4<br/>L1"]
    L2b["Shared L2"]
    C3 --> L2b
    C4 --> L2b
  end
  L2a --> BUS["System bus"]
  L2b --> BUS
  BUS --> MEM["Main memory (DRAM)"]
```

## Inside a CPU core

| Component | Role |
| --- | --- |
| Arithmetic logic unit (ALU) | Arithmetic and logical operations |
| Control unit (CU) | Directs and coordinates instruction execution |
| Registers | Fastest storage for temporary data and instructions |
| Instruction pipeline | Runs instruction stages concurrently for throughput |
| L1 cache | Small, fast, private cache for frequent instructions and data |
| Branch prediction unit | Predicts branch outcomes to minimise pipeline stalls |
| Instruction decoder | Converts machine instructions into internal operations |
| Load/store unit | Transfers data between registers and memory |
| Floating-point unit (FPU) | Executes floating-point arithmetic |

### Core characteristics

- Independent core execution: each core executes its own instruction stream.
- True parallel processing: cores run different programs, processes or threads at the same time.
  - Parallel processing means several threads run simultaneously.
- Simultaneous multithreading (SMT): one core executes two hardware threads concurrently, which improves the use of its execution units.

### One core, two hardware threads (SMT)

- Shared front end: fetch, branch predictor and decoder.
  - Decoding means understanding the instruction.
- Separate per thread: Thread A context and Thread B context, each a set of registers plus a programme counter (PC).
- Shared execution units: ALU, FPU and load/store.
- Shared L1: L1I holds instructions (I for instruction), L1D holds data.
- When A stalls on memory, B keeps the units busy.
- Each core is a complete processor; SMT lets one core run two hardware threads.

:::note Added for this site
- The block below is a toy model, not a measurement.
- Each thread computes for 3 cycles, then stalls for 7 cycles waiting on memory; thread B starts 5 cycles later than A.
- It shows why a second thread raises the use of the execution units.
:::

```python
import numpy as np

def busy_pattern(compute, stall, offset, cycles):
    period = compute + stall
    t = (np.arange(cycles) + offset) % period
    return t < compute

cycles = 1000
compute, stall = 3, 7

a = busy_pattern(compute, stall, 0, cycles)
b = busy_pattern(compute, stall, 5, cycles)

single = a.mean()
smt_slots = a.astype(int) + b.astype(int)
units_busy = np.minimum(smt_slots, 1).mean()
conflicts = (smt_slots == 2).sum()

print("one thread keeps the execution units busy:", round(single * 100, 1), "% of cycles")
print("two threads on one core (SMT):", round(units_busy * 100, 1), "% of cycles")
print("cycles where both threads want the units at once:", int(conflicts))
```

```text
one thread keeps the execution units busy: 30.0 % of cycles
two threads on one core (SMT): 60.0 % of cycles
cycles where both threads want the units at once: 0
```

**Reading the output**

- One thread keeps the execution units busy for 30.0% of cycles (3 of every 10).
- With two threads the busy share doubles to 60.0%.
- The two threads never collide here, so the doubling is exact; real threads do collide, so the gain is smaller.
- A wrong value would be above 100%.

**Line by line**

- `(np.arange(cycles) + offset) % period < compute` marks the cycles in which a thread computes.
- `np.minimum(smt_slots, 1)` counts a cycle as busy if at least one thread uses the units.

**Failure case**

- Two compute-bound threads that never stall gain almost nothing from SMT, because they compete for the same units.

## Common mistakes

- Mistake: "Doubling the cores doubles the speed."
  - Why it feels right: twice the workers.
  - Do instead: apply Amdahl's law; with $P = 0.9$ two cores at $0.8f$ give 1.45, not 1.6.
- Mistake: "A higher clock is always a better chip."
  - Why it feels right: it was true for decades.
  - Do instead: remember power grows about as $f^3$; compare throughput per watt.
- Mistake: "SMT gives me two cores."
  - Why it feels right: the operating system shows two logical CPUs.
  - Do instead: remember the two hardware threads share one set of execution units.
- Mistake: "Cores each have their own copy of memory."
  - Why it feels right: each has its own L1.
  - Do instead: remember RAM and the lower caches form one shared address space.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What is the power wall?</summary>

- The point where raising the clock gives too much power and heat to cool.
- Energy efficiency also falls, so raising the clock stops being practical.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which parts of a multi-core CPU are private to a core, and which are shared?</summary>

- Private: registers, ALU and usually the L1 cache.
- Shared: L2 or L3 cache, the bus and main memory.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Three cores at $0.7f$. What are the total dynamic power and the throughput, relative to one core at $f$?</summary>

1. Power per core: $0.7^3 = 0.343$.
2. Total power: $3 \times 0.343 = 1.029$.
3. Throughput: $3 \times 0.7 = 2.1$.
4. Same power budget, 2.1 times the throughput for fully parallel work.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does the 1.6 of the two-core design become 1.45 when $P = 0.9$?</summary>

- Amdahl on two cores: $1/(0.1 + 0.45) = 1.82$.
- Multiply by the clock factor 0.8: $1.82 \times 0.8 = 1.45$.
- The serial 10% does not shrink with more cores, and the clock is lower.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Under what condition does a slow, wide design lose to one fast core?</summary>

- When the parallel fraction $P$ is low.
- Example: with $P = 0.5$, two cores at $0.8f$ give $0.8 \times 1/(0.5 + 0.25) = 1.07$ for about the same power as one core at $f$.
- That gain is tiny even before synchronisation and memory overheads.
- Also when voltage cannot fall with the clock, so the power saving disappears.

</details>

## Go deeper

- Dennard et al., "Design of ion-implanted MOSFET's with very small physical dimensions", IEEE Journal of Solid-State Circuits, 1974.
- Hennessy and Patterson, Computer Architecture: A Quantitative Approach, 6th edition, 2017.
- Tullsen, Eggers and Levy, "Simultaneous multithreading: maximizing on-chip parallelism", ISCA 1995.
- OpenMP Architecture Review Board, OpenMP Application Programming Interface, version 5.2, November 2021.
- These are the sources cited in the deck; they were not re-opened for these notes.

## Check yourself

- I can write the dynamic power formula and say what each symbol means.
- I can compute the relative power and throughput of $N$ cores at a reduced clock.
- I can explain Dennard scaling and why it ended.
- I can name the parts of a core and say what each does.
- I can explain what SMT shares and what it keeps separate.

## Where to go next

- Next: [Caches, memory and interconnects](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects).
- Related: [Prerequisites for this session](/docs/bits/ml-system-optimization/session-3/before-you-start).
