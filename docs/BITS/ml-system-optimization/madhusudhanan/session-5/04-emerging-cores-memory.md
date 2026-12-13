---
id: bits-mlsom-s5-emerging-cores-memory
title: "Emerging CPU Cores, Energy and AI Cores"
sidebar_label: "4 · Emerging CPU Cores, Energy and AI Cores"
sidebar_position: 4
slug: /bits/mlso-madhusudhanan/session-5/emerging-cores-memory
description: "Why CPUs moved from faster clocks to performance and efficiency cores and NPUs, why energy is power times time, why moving data costs more than computing on it, the three buses, what a resource manager does, and a comparison of CPU, GPU, cluster and TPU."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsoSchedulingLab from '@site/src/components/viz/MlsoSchedulingLab';

**In one line.** Chips now mix several kinds of core and send each task to the engine that spends the least energy on it, because both power and data movement, not arithmetic, set the limits.

:::tip Before you start
- The power wall and multi-core CPUs: [Hardware limits and the power wall](/docs/bits/mlso-madhusudhanan/session-3/multicore-power-wall).
- Caches and the memory hierarchy: [Caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
- Reading time: about 30 minutes, plus 3 minutes to run the code. After this chapter you can:
  - explain why P-cores, E-cores and NPUs share one chip, and compare engines by energy $E = P \times t$;
  - say why a DRAM read costs far more than a multiply, and what the address, data and control buses do;
  - list the five functions of a resource manager and pick a platform by its bottleneck.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 6 December 2026, with the deck `MLSO_Session_4.pptx`, slides 27 to 35.
- Three code blocks were run with Python 3.9.6 (standard library only). Every number is printed by a block or taken from the slides.
- The CPU-versus-NPU energy example uses assumed figures from the slides. The energy-per-operation table is Horowitz's historical 45 nm data (2014), cited on the slides.
- The load-balancing formula and the per-platform table come from slide 34, which was shown but not read out; that section is marked.
:::

## In 30 seconds

- For decades CPUs got faster by raising the clock. Heat stopped that, so chips now add different kinds of core instead.
- Everyday example: a household with a car, a bicycle and walking shoes. You pick the one that gets each trip done with the least fuel.
- Analogy: a scheduler is the person deciding who takes which trip.
- Moving data is the expensive part: one DRAM read costs about as much energy as 173 floating-point multiplies.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| P-core | Performance core: fast, power-hungry | Runs the app you are using |
| E-core | Efficiency core: slower, frugal | Runs background sync |
| NPU | Neural processing unit, a MAC engine for AI on a chip | Phone face unlock |
| SoC | System-on-chip: CPU, GPU, NPU and more on one chip | A phone processor |
| Energy $E$ | Power times time | 2 W for 10 ms = 20 mJ |
| Bus | Shared wires that carry addresses, data or control signals | The address bus |
| Resource manager | Software that allocates and schedules compute, memory and I/O | Slurm, Kubernetes |
| Makespan | Time until the last task finishes | 6 h for three GPUs |

## The big picture

<Infographic
  src="/img/bits-mlso-m/s5-cpu-core-evolution.png"
  alt="Evolution of CPU cores from single-core to multi-core, P-cores, E-cores and heterogeneous, with the key idea that more cores is not better for every workload."
  caption="Where to look: 1. the five stages top to bottom. 2. the description beside each. 3. the key idea box: match the workload to the right core."
/>

## Why CPU Architecture Is Changing

- Moore's law started cracking.
- For years the recipe was: keep increasing the clock, and the chip speeds up.
- Then the focus moved to instructions per cycle (IPC): how many instructions the CPU completes per clock, using the fetch and decode stages seen in the CPU architecture session.
- Other routes: adding more CPU cores, increasing cache size, improving branch prediction and pipelining.
- The biggest challenge is the power wall. As the frequency rises, the power rises too, and so does the heat.
- Today's AI systems need massively parallel computation, so the paradigm is changing, especially in the processors inside newer phones.

### P-cores, E-cores and neural engines

- Modern phones and laptops talk of two kinds of core:
  - P-cores: high-performance cores;
  - E-cores: power-efficient cores.
- A third kind has started to appear: neural processing units (NPUs), sometimes described as neural cores.
- Most decent phones today combine P-cores and E-cores.
- It has been shown repeatedly that just increasing size (more cache, more cores) does not help on its own, and that just increasing the clock frequency does not help either: each brings its own problems.
- So much of today's design goes into power-efficient cores, switched on according to the task.
- Spiking neural networks and neuromorphic computing share the same design goal: how do I save energy?

## Toward Heterogeneous SoCs

<Infographic
  src="/img/bits-mlso-m/s5-cpu-heterogeneous-soc.png"
  alt="From an earlier single-core CPU, to a four-core CPU, to a modern SoC with CPU P and E cores, a GPU and an NPU."
  caption="Where to look: 1. the single core on the left. 2. four identical cores in the middle. 3. the modern SoC with three different engines, and the idea box below: different workloads need different hardware."
/>

- Heterogeneous resources are already here: CPU, GPU and NPU on one chip.
- A scheduler sends each task to the most efficient engine, so that energy is saved.
- The history: a single core became multi-core, and now a combination of different engines.

$$E = P \times t$$

- In words: the energy a task uses is the power drawn times the time it takes.

### Worked example, step by step

The slide's figures are assumed for illustration.

1. An on-device model on a CPU core: 15 W for 40 ms, so $15 \times 0.040 = 0.6$ J, 600 mJ.
2. The same model on an NPU: 2 W for 10 ms, so $2 \times 0.010 = 0.02$ J, 20 mJ.
3. The NPU uses $600/20 = 30$ times less energy. It wins on both factors: lower power and less time, because, like a TPU, it is built around the MAC.
4. The ratio depends on the workload, the hardware and how it is measured. It is not universal.

```mermaid
flowchart TB
  T["Incoming task"] --> S{"Scheduler:<br/>lowest P x t?"}
  S -->|"control, latency-sensitive"| P["CPU P-cores"]
  S -->|"background"| E["CPU E-cores"]
  S -->|"parallel graphics or compute"| G["GPU"]
  S -->|"neural network inference"| N["NPU"]
```

## Emerging CPUs, GPUs and NPUs

| Family | CPU or SoC | CPU architecture | GPU | AI accelerator |
| --- | --- | --- | --- | --- |
| Intel | Core Ultra | P-cores + E-cores | Intel Arc | Intel AI Boost NPU |
| AMD | Ryzen AI | Zen cores | Radeon | XDNA / XDNA 2 NPU |
| Qualcomm | Snapdragon X | Oryon CPU | Adreno | Hexagon NPU |
| Apple | Apple Silicon (M-series) | Performance + efficiency cores | Apple GPU | Neural Engine |
| Google | TPU / Cloud TPU | Host CPU separate | none | TPU |
| NVIDIA | Grace, Tegra, RTX, data centre | Arm CPU (Grace, Tegra) | NVIDIA GPU | Tensor Cores |
| MediaTek | Dimensity | Arm CPU cores | Immortalis / Mali | APU (NPU) |
| Samsung | Exynos | Arm CPU cores | Xclipse | NPU |
| Huawei | Kirin / Ascend | Arm CPU cores | Maleoon | Da Vinci NPU; Ascend for data centres |

- Intel is coming up strongly. Its hardware may be ready before the applications and system software that would let users migrate away from NVIDIA's platform.
- AMD calls its GPUs Radeon; Qualcomm's are Adreno; Apple's GPUs are part of its M-series chips.
- When people think of AI hardware, NVIDIA usually comes to mind first: it holds most of the data-centre GPU market. Google has its TPU.
- The names differ, but the designs converge: general cores for control, a GPU for parallel work and a MAC engine for AI.

:::note Correction
- The garbled names are Adreno (Qualcomm's GPU), not "Arduino", and NPU (neural processing unit), not "NLP".
:::

:::warning Not verified
- NVIDIA's market share was given as about 90% in class. The share depends on what is counted (data-centre AI accelerators, all GPUs, revenue or units) and was not checked.
:::

## Why Memory Architecture Matters

- Memory architecture is critical because bandwidth is the biggest limitation. Even with teraflops of compute, memory remains the bottleneck.
- It is also an energy problem.
- A processor continuously moves data along this path: storage, memory, cache, compute, cache, memory.
- Performance therefore depends on both computation speed and data-movement speed. A fast processor can sit idle if data cannot be supplied quickly enough; a processor is only as effective as its ability to receive the data it needs.
- Every level trades capacity for speed: storage (SSD or HDD) has the highest capacity and the lowest speed; DRAM holds the working data set; cache (L3, L2, L1) is fast and reduces latency, and rewards reuse.
- Moving a byte costs far more energy than computing on it.
- The memory hierarchy is straightforward: hard disk, RAM, cache (L3, L2, L1), then the computation.
  - If data will be reused, it goes back into the cache.
  - If not, it is written back to main memory.

<Infographic
  src="/img/bits-mlso-m/s5-memory-hierarchy.png"
  alt="Memory hierarchy from storage to main memory to cache to the CPU or accelerator, then back through cache to main memory, with capacity and speed notes on each side."
  caption="Where to look: 1. data flows down from storage to compute. 2. results flow back up to main memory. 3. the notes: each level trades capacity for speed."
/>
- DDR5 is current and DDR6 is starting to arrive. Even DDR6 does not reach the speed the compute needs.
- Moving a byte also takes energy.
- Some low-power designs use DDR4 so that the memory can be switched on only when needed, which saves cost.

| Operation (45 nm, historical) | Energy |
| --- | --- |
| 8-bit integer add | 0.03 pJ |
| 32-bit float multiply | 3.7 pJ |
| 32-bit read from an 8 KB SRAM | 5 pJ |
| 32-bit read from DRAM | 640 pJ |

- At 45 nm a DRAM read cost about 173 times a floating-point multiply. Exact ratios differ on modern chips, but moving data still dominates energy.

## Bus Architecture

- The bus connects the parts. PCIe is a popular example of a modern interconnect. Modern chips replace the shared bus with point-to-point links and on-chip interconnects, but the three roles remain.
- There are three buses:
  - the address bus carries the address to be read or written, from the CPU outwards;
  - the control bus carries control signals such as read, write and interrupt;
  - the data bus carries the actual data, in both directions.
- All three connect the CPU, the memory and the input and output devices.
- Without the address bus the CPU could not pick out the right data. Without the control bus nothing would know what to do with it.

<Infographic
  src="/img/bits-mlso/s4-memory-system-bus.png"
  alt="The CPU, memory and input-output blocks all attached to three shared buses: control, address and data."
  caption="Where to look: 1. the three blocks at the top. 2. the control, address and data buses below. 3. every block connects to all three."
/>

:::note Correction
- The control bus carries control signals (read, write, interrupt), not the program's instructions. Instructions travel on the data bus like any other data fetched from memory.
:::

$$\text{addressable memory} = 2^{n}\ \text{bytes}$$

- In words: with $n$ address lines the processor can name $2^n$ different byte addresses.
- One memory read: the CPU puts the address (say `0x1000`) on the address bus, asserts READ on the control bus, and memory returns the value on the data bus.

## Resource Management

<Infographic
  src="/img/bits-mlso-m/s5-resource-manager-flow.png"
  alt="Process A, an AI task and process B all go to one resource manager, which allocates compute (CPU, GPU, NPU), memory (RAM, cache) and I/O (network, storage)."
  caption="Where to look: 1. the three requesters at the top. 2. the resource manager in the middle. 3. the three resource groups and their parts at the bottom."
/>

- How is all this managed? By a resource manager.
- A resource manager manages processes and AI tasks, and makes sure communication and scheduling happen between the CPU, the memory and the I/O.
- Its five functions:
  - allocation;
  - load balancing;
  - scheduling;
  - memory management;
  - memory optimisation, which needs some predictive mechanism to know what data will be needed and what will not.
- For scalability, resource management becomes extremely difficult.
- Load balancing is not only between GPU and CPU. It also balances memory and the communication bottleneck.

<Infographic
  src="/img/bits-mlso/s4-resource-management-functions.png"
  alt="Resource management at the top branching into five functions (allocation, load balancing, scheduling, memory management, memory optimisation), which lead to efficient use, maximum utilisation and performance with efficiency, and finally optimal system performance."
  caption="Where to look: 1. the five function boxes. 2. the three outcomes they produce. 3. the single goal at the bottom."
/>

## Balancing, Scheduling, Memory

:::note From the slides, not covered in class
- This subsection is from slide 34, which was shown but not read out.
:::

$$T_{\text{completion}} = \max(\text{finish time of all tasks})$$

- In words: the job finishes when its last task does, so one slow processor makes everyone wait.

$$\min\ \max(T_1, T_2, \dots, T_N)$$

- In words: the scheduler's objective is to make the largest finishing time as small as possible.

| Function | Multi-core CPU | GPU | CPU/GPU cluster |
| --- | --- | --- | --- |
| Load balancing | Spread threads evenly across cores | Enough even blocks for all SMs | Even data partitions across nodes |
| Scheduling | OS scheduler: fewer idle cores, fewer context switches | Warp schedulers hide memory latency | Job schedulers: fewer idle nodes, less communication delay |
| Memory: minimise | Latency; coherence traffic, false sharing | Global-memory latency via shared memory | Remote access |
| Memory: maximise | Cache hit rate | Coalescing, cache hit rate | Locality of data to compute |
| Memory: avoid | Memory contention | Bandwidth saturation | Network bandwidth saturation |

## Summary: CPU, GPU, Cluster and TPU

| Feature | Multi-core CPU | GPU | Cluster | TPU |
| --- | --- | --- | --- | --- |
| Memory model | Shared | Shared (device memory) | Distributed | HBM + software-managed on-chip memory |
| Best for | Task parallelism | Data parallelism | Massive distributed workloads | Dense tensor operations |
| Bottleneck | Cache and synchronisation | Memory bandwidth | Network communication | Memory bandwidth; supported operations |
| Throughput | Moderate | Very high | Extremely high | Very high for supported workloads |

- A cluster has the highest throughput but the lowest efficiency of the four. Its bottleneck is communication.
- Select the hardware to suit the job. TPU 8t is claimed to be good for training, but GPUs remain the safe bet for training today.
- Each design trades flexibility for throughput, and each is limited by moving data rather than computing on it.

:::note Correction
- "The cluster will have the highest TPU" means the highest throughput.
:::

## Code you can run

The first block compares engines by energy, $P \times t$, including a fast but power-hungry one.

```python
engines = {"CPU core": (15.0, 0.040), "NPU": (2.0, 0.010)}
energy = {}
for name, (watts, seconds) in engines.items():
    energy[name] = watts * seconds
    print(f"{name}: {watts} W x {seconds * 1000:.0f} ms = {energy[name] * 1000:.0f} mJ")
print(f"NPU uses {energy['CPU core'] / energy['NPU']:.0f}x less energy")
fast_but_hungry = 60.0 * 0.006
print(f"a 60 W GPU for 6 ms: {fast_but_hungry * 1000:.0f} mJ, faster than the NPU but {fast_but_hungry / energy['NPU']:.0f}x the energy")
```

Output:

```text
CPU core: 15.0 W x 40 ms = 600 mJ
NPU: 2.0 W x 10 ms = 20 mJ
NPU uses 30x less energy
a 60 W GPU for 6 ms: 360 mJ, faster than the NPU but 18x the energy
```

**Reading the output.**

- 600 mJ against 20 mJ: the slide's 30 times.
- The added GPU line (assumed figures) shows the trap: the fastest engine is not the most frugal. On a battery, the scheduler should pick the NPU even though the GPU finishes first.

**Line by line.**

- `watts * seconds` gives joules; multiplying by 1000 prints millijoules.

The second block reproduces the energy table in units of one multiply, and the memory reachable by 32, 48 and 57 address lines.

```python
pj = {"8-bit integer add": 0.03, "32-bit float multiply": 3.7, "32-bit read, 8 KB SRAM": 5.0, "32-bit read, DRAM": 640.0}
for op, e in pj.items():
    print(f"{op:<24} {e:>7.2f} pJ  = {e / pj['32-bit float multiply']:>7.3f} float multiplies")
units = [(32, 2**30, "GiB"), (48, 2**40, "TiB"), (57, 2**50, "PiB")]
for n, unit, name in units:
    b = 2 ** n
    print(f"{n} address lines: 2^{n} = {b:,} bytes = {b / unit:,.0f} {name}")
```

Output:

```text
8-bit integer add           0.03 pJ  =   0.008 float multiplies
32-bit float multiply       3.70 pJ  =   1.000 float multiplies
32-bit read, 8 KB SRAM      5.00 pJ  =   1.351 float multiplies
32-bit read, DRAM         640.00 pJ  = 172.973 float multiplies
32 address lines: 2^32 = 4,294,967,296 bytes = 4 GiB
48 address lines: 2^48 = 281,474,976,710,656 bytes = 256 TiB
57 address lines: 2^57 = 144,115,188,075,855,872 bytes = 128 PiB
```

**Reading the output.**

- A DRAM read is about 173 multiplies; an on-chip SRAM read only 1.35. Keeping data on chip is the cheapest energy saving there is.
- 32 address lines reach 4 GiB, the old 32-bit limit; 48 lines reach 256 TiB; 57 lines reach 128 PiB.
- If the 32-line answer printed 4.29, it was divided by $10^9$ instead of $2^{30}$.

**Line by line.**

- `e / pj['32-bit float multiply']` expresses each cost in multiplies.
- `2 ** n` is the number of distinct addresses.

The last block balances five jobs (4, 4, 3, 3 and 2 hours) on three GPUs, first in arrival order, then longest first (LPT).

```python
import heapq

def lpt(tasks, workers):
    loads = [(0, w) for w in range(workers)]
    plan = {w: [] for w in range(workers)}
    for t in sorted(tasks, reverse=True):
        load, w = heapq.heappop(loads)
        plan[w].append(t)
        heapq.heappush(loads, (load + t, w))
    return plan

def round_robin(tasks, workers):
    plan = {w: [] for w in range(workers)}
    for i, t in enumerate(tasks):
        plan[i % workers].append(t)
    return plan

tasks = [4, 4, 3, 3, 2]
for name, rule in [("round-robin", round_robin), ("LPT", lpt)]:
    plan = rule(tasks, 3)
    loads = [sum(v) for v in plan.values()]
    span = max(loads)
    print(f"{name:<11} loads {loads} makespan {span} h, average {sum(tasks)/3:.2f} h, efficiency {sum(tasks) / (3 * span):.0%}")
```

Output:

```text
round-robin loads [7, 6, 3] makespan 7 h, average 5.33 h, efficiency 76%
LPT         loads [6, 4, 6] makespan 6 h, average 5.33 h, efficiency 89%
```

**Reading the output.**

- Round-robin leaves one GPU with 7 hours and another with 3: the makespan is 7 h.
- Longest-first gives 6 h, an 89% efficiency. No schedule can beat 6 h here, because two 4-hour jobs and the rest cannot all fit in 5.33 h.
- If LPT printed a worse makespan than round-robin, the tasks were not sorted in descending order.

**Line by line.**

- `heapq.heappop(loads)` always returns the least-loaded GPU.
- `sorted(tasks, reverse=True)` places the longest jobs first, so the small ones fill the gaps at the end.

## Lab: balancing tasks

<MlsoSchedulingLab />

**What each control does.**

- Play, Step, Reset: place one task per step.
- The rule switch: round-robin or longest processing time first (LPT).

**Try it yourself.**

1. With LPT, step through all five tasks. The loads end at 6, 4 and 6 hours: makespan 6 h, as printed.
2. Switch to round-robin and replay. The first GPU gets 4 + 3 = 7 h: the makespan rises to 7 h.
3. Open the table view. The average load is 5.33 h in both cases; only the maximum changes, and that is what the job waits for.

## Common mistakes

- Mistake: picking the fastest engine to save energy.
  - Why it feels right: finishing sooner sounds cheaper.
  - Instead: compare $P \times t$. A 60 W engine that is twice as fast still uses more energy than a 2 W one.
- Mistake: thinking more cores or a higher clock always helps.
  - Why it feels right: it did for decades.
  - Instead: the power wall and memory bandwidth limit both. Match the core to the task.
- Mistake: optimising arithmetic and ignoring data movement.
  - Why it feels right: the maths is what the code is about.
  - Instead: a DRAM read costs about 173 multiplies; keep data in cache or on chip.
- Mistake: balancing only compute.
  - Why it feels right: load balancing sounds like splitting work.
  - Instead: balance memory and communication too.

## Practice questions

:::note Added for this site
- There was no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the difference between a P-core and an E-core?</summary>

- A P-core is built for high performance and draws more power.
- An E-core is built for efficiency and runs background or parallel work with less power.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How many bytes can 36 address lines reach?</summary>

- $2^{36}$ bytes = 64 GiB.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> An NPU draws 3 W for 12 ms; a CPU core draws 12 W for 30 ms. Which uses less energy, and by how much?</summary>

- NPU: $3 \times 0.012 = 36$ mJ. CPU: $12 \times 0.030 = 360$ mJ.
- The NPU uses 10 times less.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A loop reads 1 million 32-bit values from DRAM and does one float multiply per value. Roughly what share of the energy is the multiply?</summary>

- Per value: 640 pJ read, 3.7 pJ multiply.
- Share: $3.7/643.7 \approx 0.6\%$. Nearly all the energy is data movement.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Name the five functions of a resource manager.</summary>

- Allocation, load balancing, scheduling, memory management and memory optimisation.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Tasks of 5, 4, 3, 3 and 3 hours on two GPUs. Give the LPT makespan and the best possible.</summary>

- LPT: 5 to A, 4 to B, 3 to B (7), 3 to A (8), 3 to B (10). Loads 8 and 10: makespan 10 h.
- Best: {5, 4} = 9 and {3, 3, 3} = 9, so 9 h. LPT is close but not always optimal.

</details>

## Go deeper

- M. Horowitz (2014), "Computing's energy problem (and what we can do about it)", the source of the energy table, cited on the slides; not re-opened for these notes.
- The same deck taught by another lecturer: [Emerging cores and memory](/docs/bits/ml-system-optimization/session-4/emerging-cores-memory).

## Check yourself

- I can explain why chips now combine P-cores, E-cores, GPUs and NPUs.
- I can compare engines with $E = P \times t$.
- I can say what the address, data and control buses carry.
- I can list the resource manager's functions and compute a makespan.

## Where to go next

- Next: [Parallel ML Algorithms: k-Nearest Neighbours (kNN)](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn).
- Related: [Clusters and resource management](/docs/bits/mlso-madhusudhanan/session-3/clusters-resource-management).
